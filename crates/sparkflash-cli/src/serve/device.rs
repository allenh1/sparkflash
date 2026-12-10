// Copyright (c) 2026 Hunter L. Allen
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! `sparkflash serve --tp4-rank R --tp4-device CUBINS`: the four-rank device forward with DSpark
//! speculative decoding behind the OpenAI API.
//!
//! Every rank is one process. Each connects the serve control channel first (rank 0's hub waits for
//! every worker's Hello), installs its [`DeviceLink`], and then runs the `tp4-chain` device epoch
//! on its main thread with a position capacity of `--max-model-len` plus one verify block. The
//! epoch's DSpark branch takes the link and serves its requests (`spec::serve`) instead of the
//! harness's one-shot generation, so the weights, the arena and the NCCL communicator are opened
//! once per process and every request starts from row 0.
//!
//! Rank 0 also owns HTTP, the tokenizer and the chat template. Its [`HubLink`] is fed by
//! [`DeviceDriver`] and turns each step's tokens into stream events on the device thread itself:
//! the reasoning channel up to `</think>` when the template opened one, the content channel after
//! it, with the stop strings cut there. The device loop serves several requests at once in
//! scheduler ticks; before each, rank 0 broadcasts the requests that join (each with its sampler,
//! seed included) and the sequences that end there (a stop string matched, or the client left).
//! Every rank runs the same scheduler on those decisions and draws the same counter-based noise,
//! so every rank emits the same tokens and ends every request at the same tick.
//!
//! A rank that dies takes the server down: rank 0 watches every worker's control socket and exits
//! when one closes, and a worker exits when rank 0's closes, instead of waiting in a collective. A
//! loop that fails ends its process too ([`DeviceLink::fail`]), and rank 0's `/health` answers 503
//! once its loop has failed or has gone SPARKFLASH_STALL_SECS without a tick while it has
//! work.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

use futures::StreamExt;
use futures::stream::{self, BoxStream};
use sparkflash_api::Metrics;
use sparkflash_api::engine::InferenceEngine as ApiInferenceEngine;
use sparkflash_api::engine::{
    Capabilities, ClusterStatsSnapshot, EngineEvent, EngineRequest, FinishReason, MAX_SEQ_LEN_ENV,
    MissingCapability,
};
use sparkflash_api::reply::ReasoningIds;
use sparkflash_api::telemetry_types::DSparkStepStats;
use sparkflash_engine::encoding::{HfTokenizerEncoder, TokenizerSeam};
use sparkflash_model::numerics::ConfigKey;

use super::{
    ENGINE_ERROR_CODE, ENGINE_GONE_CODE, EXIT_REFUSED, REFUSED_CODE, RequestTiming, RunSummary,
    ServeOptions, StopBuffer, TP4_CONTROL_TIMEOUT, TP4_TICK_PROMPT_IDS, Tp4ControlFrame,
    Tp4ControlHub, Tp4ControlWorker, Tp4DeviceAdmit, Tp4DeviceImage, Tp4ServeOptions,
    control_frame_bytes, control_pixels_bytes, default_tokenizer, epoch_millis,
    finished_event_with_fabric, load_tokenizer, refused, tp4_cluster_snapshot,
};
use crate::device_link::{DeviceFinish, DeviceJob, DeviceLink, DeviceOutcome, DeviceTick};
use sparkflash_api::VisionImage;
use sparkflash_comm::control::{exit_now, watch_workers};
use sparkflash_model::vision::{ImageGrid as Grid, ImageSpan};

/// Positions kept past `--max-model-len` for the last verify block (k drafts, the draft block and
/// the bonus row), so a request that fills the context still has its rows.
pub(super) const POSITION_HEADROOM: usize = 16;

/// The most positions the device path opens: the model's 1M-token context
/// (`max_position_embeddings`) plus the verify headroom. The radix select scores up to twice that
/// (opt_select_sm121.cu's FAST_MAX_POS).
pub(super) const DEVICE_MAX_POSITIONS: usize = (1 << 20) + POSITION_HEADROOM;

/// The default `--max-model-len`: the whole device capacity less the verify headroom.
pub(super) const DEFAULT_MAX_MODEL_LEN: usize = DEVICE_MAX_POSITIONS - POSITION_HEADROOM;

/// Requests that may wait for the device loop to admit them before a request is refused. The loop
/// admits as many as it has room for (its lanes and its own queue) at every tick.
const DEVICE_JOB_QUEUE: usize = 64;

/// Below this temperature a request is greedy, as in vLLM (`_SAMPLING_EPS`).
const SAMPLING_EPS: f32 = 1e-5;

/// The fabric the device path reports: NCCL over the RoCE rail, plus the TCP control channel.
const DEVICE_FABRIC: &str = "nccl roce tp4 device";

/// Set once a worker has read rank 0's End, so its watchdog does not treat the close that
/// follows as a lost leader.
static LEADER_ENDED: AtomicBool = AtomicBool::new(false);

/// How long a failed loop's process lingers before it exits: rank 0's streams carry the error to
/// their clients, and a worker lets rank 0 report its own failure before the worker's exit closes
/// a control socket under it.
const FAIL_GRACE: Duration = Duration::from_secs(1);

/// How long rank 0's loop may go without a tick while sequences are on it or waiting for it before
/// `/health` reports it stuck: SPARKFLASH_STALL_SECS, 120 s by default. The longest tick (three bulk
/// prefill chunks) takes seconds.
fn stall_after() -> Duration {
    let secs = std::env::var("SPARKFLASH_STALL_SECS")
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|&secs| secs > 0)
        .unwrap_or(120);
    Duration::from_secs(secs)
}

/// Whether rank 0's loop can serve. [`HubLink`] records its ticks and its failure; [`DeviceDriver`]
/// reports them on `/health` and refuses requests while the loop cannot take them.
struct DeviceHealth {
    /// The loop's error: it stopped, and the process is exiting.
    failed: OnceLock<String>,
    epoch: Instant,
    /// When the loop last began a tick or took a request, in ms after `epoch`.
    beat_ms: AtomicU64,
    /// The loop waits for a request: nothing is on the device.
    idle: AtomicBool,
    stall: Duration,
}

impl DeviceHealth {
    fn new(stall: Duration) -> Self {
        Self {
            failed: OnceLock::new(),
            epoch: Instant::now(),
            beat_ms: AtomicU64::new(0),
            idle: AtomicBool::new(true),
            stall,
        }
    }

    /// The loop is making progress; with `idle` it is about to wait for a request.
    fn beat(&self, idle: bool) {
        let ms = u64::try_from(self.epoch.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.beat_ms.store(ms, Ordering::Release);
        self.idle.store(idle, Ordering::Release);
    }

    fn fail(&self, error: &str) {
        let _ = self.failed.set(error.to_owned());
    }

    /// How long the loop has gone without a tick at `now` while it has work, past the stall limit.
    fn stalled(&self, now: Instant) -> Option<Duration> {
        if self.idle.load(Ordering::Acquire) {
            return None;
        }
        let beat = self.epoch + Duration::from_millis(self.beat_ms.load(Ordering::Acquire));
        let quiet = now.saturating_duration_since(beat);
        (quiet > self.stall).then_some(quiet)
    }

    /// Why the loop cannot serve, if it cannot.
    fn check(&self) -> Result<(), String> {
        if let Some(error) = self.failed.get() {
            return Err(format!("the device loop failed: {error}"));
        }
        match self.stalled(Instant::now()) {
            Some(quiet) => Err(format!(
                "the device loop has made no progress for {} s",
                quiet.as_secs()
            )),
            None => Ok(()),
        }
    }
}

/// The device path's flags, parsed only with `--tp4-device`.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceServeOptions {
    /// The kernel cubin directory (the harness's `--cubin-dir` and `--kernel-cubin-dir`).
    pub cubins: PathBuf,
    /// The longest prompt plus completion served; the device capacity is this plus
    /// [`POSITION_HEADROOM`].
    pub max_model_len: usize,
    /// `--memory-utilization`: the share of each node's memory the serve may leave in use, when
    /// the flag names one (it sets SPARKFLASH_MEMORY_UTILIZATION for the epoch).
    pub memory_utilization: Option<f64>,
    /// Where each rank's epoch writes its bind evidence.
    pub evidence_dir: PathBuf,
}

impl DeviceServeOptions {
    /// Builds the options from the flags, or `None` without `--tp4-device`.
    ///
    /// # Errors
    /// A `--max-model-len` of zero, or one whose capacity exceeds [`DEVICE_MAX_POSITIONS`]; a
    /// `--memory-utilization` outside (0, 1].
    pub(super) fn from_cli(
        cubins: Option<PathBuf>,
        max_model_len: Option<usize>,
        memory_utilization: Option<f64>,
        evidence_dir: Option<PathBuf>,
    ) -> Result<Option<Self>, String> {
        let Some(cubins) = cubins else {
            return Ok(None);
        };
        let max_model_len = max_model_len.unwrap_or(DEFAULT_MAX_MODEL_LEN);
        if max_model_len == 0 || max_model_len > DEFAULT_MAX_MODEL_LEN {
            return Err(format!(
                "--max-model-len {max_model_len}: the device path serves 1..={DEFAULT_MAX_MODEL_LEN} tokens ({DEVICE_MAX_POSITIONS} positions, less {POSITION_HEADROOM} for the last verify block)"
            ));
        }
        if let Some(share) = memory_utilization
            && !(share > 0.0 && share <= 1.0)
        {
            return Err(format!(
                "--memory-utilization {share}: the share of each node's memory the serve may \
                 leave in use is in (0, 1]"
            ));
        }
        Ok(Some(Self {
            cubins,
            max_model_len,
            memory_utilization,
            evidence_dir: evidence_dir.unwrap_or_else(|| PathBuf::from(".")),
        }))
    }

    /// The device capacity the epoch opens.
    fn positions(&self) -> usize {
        self.max_model_len + POSITION_HEADROOM
    }

    /// The loadability policy this device run's boot gate must use.
    ///
    /// The gate reads the arm's own kernel directory (`--tp4-device DIR`), not
    /// `SPARKFLASH_CUBINS`: a direct launch that names the directory is a complete
    /// statement of where the run's cubins are, and an operator who passes the flag
    /// should not also have to repeat it in the environment. The launcher exports
    /// `SPARKFLASH_CUBINS` for the same reason, so both routes now answer alike.
    fn availability(&self) -> sparkflash_ops::resolver::Availability {
        sparkflash_ops::resolver::Availability::runtime(true)
    }

    /// The pre-boot plan gate for this device run: resolve the checkpoint at this group's
    /// world against the cubin directory the flag names.
    ///
    /// # Errors
    /// The plan does not open, or a required part has no loadable implementation.
    fn boot_check(&self, checkpoint: Option<&std::path::Path>, world: usize) -> Result<(), String> {
        match checkpoint {
            Some(checkpoint) => {
                super::check_checkpoint_plan(checkpoint, world, self.availability())
            }
            None => Ok(()),
        }
    }
}

/// One admitted request, from the driver to rank 0's link.
struct Pending {
    job: DeviceJob,
    /// The sample logprobs the request asked for; each emitted token's scored row answers them.
    logprobs: sparkflash_api::LogprobsRequest,
    /// Whether the template opened a reasoning block: the output starts in the reasoning channel.
    reasoning: bool,
    skip_special_tokens: bool,
    /// The control tokens the text keeps when special tokens are skipped: the reply format's
    /// markers ([`sparkflash_api::reply::Reply::marker_ids`]).
    markers: Arc<[u32]>,
    stop: Vec<String>,
    enqueued_at: Instant,
    events: tokio::sync::mpsc::UnboundedSender<EngineEvent>,
}

/// The HTTP side of the device path: validates and queues requests for rank 0's device loop.
pub struct DeviceDriver {
    /// The served card's id (the deployment's served id, doc 11 S4).
    model: String,
    jobs: mpsc::SyncSender<Pending>,
    max_tokens: usize,
    max_model_len: usize,
    vocab_size: usize,
    /// The checkpoint's prompt codec: whether a prompt left its thinking block open.
    codec: Arc<dyn sparkflash_model::prompt::PromptCodec>,
    /// The reply format's markers: control tokens every stream's text keeps.
    markers: Arc<[u32]>,
    end_of_sequence: u32,
    /// The end-of-sequence id, then the checkpoint's other turn ends (`Tokens::turn_ends`).
    stop_ids: Vec<u32>,
    cluster: ClusterStatsSnapshot,
    metrics: Arc<Metrics>,
    seeds: RandomState,
    draws: AtomicU64,
    /// Whether the epoch runs the vision tower (the cubin is staged; D59: the vision path).
    vision: bool,
    health: Arc<DeviceHealth>,
}

impl DeviceDriver {
    /// A seed for a request that named none: every request is its own draw.
    fn random_seed(&self) -> u64 {
        let mut hasher = self.seeds.build_hasher();
        hasher.write_u64(self.draws.fetch_add(1, Ordering::Relaxed));
        hasher.finish()
    }
}

/// The first request field the device path cannot honour, if any.
fn unsupported(request: &EngineRequest) -> Option<&'static str> {
    // Sample logprobs are served: a scored request's head gathers each emitted row whole. A
    // prompt's rows are prefill rows, whose head reads only the last one.
    if request.logprobs.wants_prompt() {
        return Some(
            "prompt logprobs are not served on the TP=4 device path: its prefill heads only the prompt's last row",
        );
    }
    if request.repetition_penalty != 1.0
        || request.presence_penalty != 0.0
        || request.frequency_penalty != 0.0
    {
        return Some(
            "repetition, presence and frequency penalties are not served on the TP=4 device path yet",
        );
    }
    None
}

/// Why the prompt's image spans cannot be what the router built (each span in bounds, in order and
/// apart, its length the grid's, every position the tower fills holding the placeholder, and a
/// canvas of the grid's size), if they are not.
///
/// The checks read the span's own layout rather than one model's geometry: a span whose stride is
/// its token width is packed, so only the positions between its two delimiters hold the
/// placeholder; a wider stride has a row for every position. That is the difference between GLM's
/// span and the released tower's, and it is the span that states which one it is.
///
/// A stack with no placeholder (`image_token` None) takes any id in a prompt and no image span.
fn bad_spans(prompt: &[u32], images: &[VisionImage], image_token: Option<u32>) -> Option<String> {
    let Some(image_token) = image_token else {
        return (!images.is_empty())
            .then(|| "the model names no image placeholder, so it takes no image span".to_owned());
    };
    let mut next = 0usize;
    for (index, image) in images.iter().enumerate() {
        let span = &image.span;
        let grid = span.grid;
        let packed = grid.line_stride == grid.n_llm_w;
        if grid.best_height == 0
            || grid.best_width == 0
            || grid.n_llm_h == 0
            || grid.n_llm_w == 0
            || (!packed && grid.line_stride != grid.n_llm_w + 1)
            || span.len() != grid.tokens()
        {
            return Some(format!("image {index}: {grid:?} is not a canvas's grid"));
        }
        if image.pixels.len() != grid.best_height * grid.best_width * 3 {
            return Some(format!(
                "image {index}: {} canvas bytes for a {} x {} canvas",
                image.pixels.len(),
                grid.best_width,
                grid.best_height
            ));
        }
        if span.start < next || span.end() > prompt.len() {
            return Some(format!(
                "image {index}: positions {}..{} overlap the span before it or pass the {}-token prompt",
                span.start,
                span.end(),
                prompt.len()
            ));
        }
        if let Some(offset) = prompt[next..span.start]
            .iter()
            .position(|&id| id == image_token)
        {
            return Some(format!(
                "position {}: the image placeholder outside an image span",
                next + offset
            ));
        }
        let first = span.start + usize::from(packed);
        let last = span.end() - usize::from(packed);
        if prompt[first..last].iter().any(|&id| id != image_token) {
            return Some(format!(
                "image {index}: a position of its span does not hold the placeholder"
            ));
        }
        next = span.end();
    }
    prompt[next..]
        .iter()
        .position(|&id| id == image_token)
        .map(|offset| {
            format!(
                "position {}: the image placeholder outside an image span",
                next + offset
            )
        })
}

impl ApiInferenceEngine for DeviceDriver {
    fn model_id(&self) -> &str {
        &self.model
    }

    /// Each generate call is its own request with its own seed (a fresh draw when the request
    /// named none), so the choices of one response are independent samples.
    fn independent_choices(&self) -> bool {
        true
    }

    fn generate(&self, request: EngineRequest) -> BoxStream<'static, EngineEvent> {
        if let Err(reason) = self.health.check() {
            return refused(&reason, ENGINE_GONE_CODE);
        }
        if !request.vision.is_empty() && !self.vision {
            let missing = MissingCapability::vision();
            return refused(&missing.to_string(), missing.code());
        }
        if let Some(reason) = unsupported(&request) {
            return refused(reason, REFUSED_CODE);
        }
        if let Some(reason) = bad_spans(
            &request.prompt_tokens,
            &request.vision,
            crate::device_link::image_token_id(),
        ) {
            return refused(&reason, REFUSED_CODE);
        }
        let prompt_tokens = request.prompt_tokens.len();
        if prompt_tokens == 0 {
            return refused(
                "the request carries no prompt tokens, and the device forward has nothing to prefill",
                REFUSED_CODE,
            );
        }
        if prompt_tokens >= self.max_model_len {
            return refused(
                &format!(
                    "a prompt of {prompt_tokens} tokens leaves no room in the {}-token device context",
                    self.max_model_len
                ),
                REFUSED_CODE,
            );
        }
        // A structured-output request runs greedy: the mask decides every token, so there is no
        // distribution left to sample from. A process without the vocabulary table cannot mask,
        // and serving the request unconstrained would hand back a document the schema never held.
        let constraint = request.constraint.as_ref().map(|schema| {
            crate::device_link::ConstraintSpec::new(schema.clone(), self.end_of_sequence)
        });
        let constraint = match constraint {
            Some(None) => {
                return refused(
                    "structured output needs the tokenizer's vocabulary table, and this process \
                     has none",
                    REFUSED_CODE,
                );
            }
            spec => spec.flatten().map(std::sync::Arc::new),
        };
        let greedy = request.temperature < SAMPLING_EPS;
        let seed = request.seed.unwrap_or_else(|| self.random_seed());
        let reasoning = request.thinking && self.codec.opens_thinking(&request.prompt_tokens);
        // A teacher-forced request generates exactly its forced tokens, so no stop id cuts it
        // short; the router has already checked that it is greedy and asks for logprobs.
        let forced = !request.forced_tokens.is_empty();
        let job = DeviceJob {
            max_tokens: request.max_tokens.min(self.max_tokens).max(1),
            temperature: if greedy { 0.0 } else { request.temperature },
            top_p: if greedy {
                1.0
            } else {
                request.top_p.clamp(0.0, 1.0)
            },
            top_k: if greedy {
                0
            } else {
                u32::try_from(request.top_k).unwrap_or(0)
            },
            // +0.0 unless it cuts, so a request without min_p admits the frame it did before.
            min_p: if greedy || request.min_p <= 0.0 {
                0.0
            } else {
                request.min_p.min(1.0)
            },
            seed,
            stop_ids: if forced {
                Vec::new()
            } else {
                self.stop_ids.clone()
            },
            prompt: request.prompt_tokens,
            images: request.vision,
            constraint,
            forced_tokens: request.forced_tokens,
            scored: request.logprobs.wants_sample(),
            state_at: None,
            state: None,
        };
        let (events, answers) = tokio::sync::mpsc::unbounded_channel();
        let pending = Pending {
            job,
            logprobs: request.logprobs,
            reasoning,
            skip_special_tokens: request.skip_special_tokens,
            markers: Arc::clone(&self.markers),
            stop: request.stop,
            enqueued_at: Instant::now(),
            events,
        };
        // A request the store may hold a state for is queued once it has been asked.
        let asking = match pool_store(&pending.job) {
            Some(store) => Some((store, pending)),
            None => {
                if let Some(refusal) = enqueue(&self.jobs, &self.metrics, pending) {
                    return refusal;
                }
                None
            }
        };
        let head = stream::once(async move {
            EngineEvent::Started {
                prompt_tokens,
                cached_tokens: 0,
            }
        });
        let answers = stream::unfold((answers, false), |(mut answers, done)| async move {
            if done {
                return None;
            }
            match answers.recv().await {
                Some(event) => {
                    let terminal = matches!(
                        event,
                        EngineEvent::Finished { .. } | EngineEvent::Error { .. }
                    );
                    Some((event, (answers, terminal)))
                }
                None => Some((
                    EngineEvent::Error {
                        message: "the device loop stopped before this request finished".to_owned(),
                        code: ENGINE_GONE_CODE.to_owned(),
                    },
                    (answers, true),
                )),
            }
        });
        let body = head.chain(answers).boxed();
        let Some((store, mut pending)) = asking else {
            return body;
        };
        // The store is asked on a blocking thread of the request's own, before the request is
        // queued: the device loop never waits on the network.
        let (jobs, metrics) = (self.jobs.clone(), Arc::clone(&self.metrics));
        stream::once(async move {
            let prompt = pending.job.prompt.clone();
            let found = tokio::task::spawn_blocking(move || {
                let held = crate::device_link::lanes_hold(&prompt);
                store.resume(&prompt, held).state
            })
            .await
            .ok()
            .flatten();
            if let Some(state) = found {
                pending.job.state_at = Some(state.position);
                pending.job.state = Some(Arc::new(state));
            }
            enqueue(&jobs, &metrics, pending).unwrap_or(body)
        })
        .flatten()
        .boxed()
    }

    fn cluster_stats(&self) -> ClusterStatsSnapshot {
        self.cluster.clone()
    }

    /// Tool calls are parsed from the content by the router; the reasoning channel and the
    /// effort are the chat template's, which renders both into the prompt this path runs. Images
    /// are served when the epoch runs the vision tower.
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            vision: self.vision,
            // The head masks its logits for a constrained row, so `response_format` is a
            // guarantee on this path rather than an instruction (structured output is enforced on every rank, D64). It needs
            // the vocabulary table the tokenizer builds, which every rank installs before it
            // joins the group; a process without one keeps refusing the request.
            // `runtime.constrained = false` turns it back off for a run without a rebuild.
            constrained: crate::device_link::vocabulary().is_some()
                && sparkflash_model::active_profile()
                    .runtime
                    .constrained
                    .unwrap_or(true),
            // Teacher forcing: every rank feeds the forced ids in place of its pick and gathers
            // each row whole for its logprobs (DeviceJob::forced_tokens, DeviceJob::scored).
            forced_decoding: true,
            // The shared Gumbel cut applies min_p on every row (D193: vLLM v1's min_p order): a min_p row takes the
            // host cut over the exchanged candidates, as a top_p or top_k row does.
            min_p: true,
            ..Capabilities::ALL
        }
    }

    fn health(&self) -> Result<(), String> {
        self.health.check()
    }

    fn vocab_size(&self) -> Option<usize> {
        Some(self.vocab_size)
    }
}

/// The streaming detokeniser's state (what `tokenizers::DecodeStream` keeps).
#[derive(Default)]
struct DecodeState {
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
}

/// A request on the device, as rank 0's link streams it.
struct Live {
    pending: Pending,
    started: Instant,
    ttft: Option<Duration>,
    /// Still in the reasoning channel (until `</think>`).
    reasoning: bool,
    /// A `</think>` token has been read, but whether it closes the reasoning channel is not yet
    /// known: the next token decides (see [`Live::emit`]).
    pending_end: bool,
    /// The last character emitted on the reasoning channel, for the inline-code quote test.
    reasoning_tail: Option<char>,
    reasoning_tokens: usize,
    completion_tokens: usize,
    /// The ids streamed so far, for the terminal [EngineEvent::TokenIds].
    ids: Vec<u32>,
    /// The ids before the next scored token, at most four: a logprob token is decoded against them
    /// the way vLLM decodes one ([super::LogprobDecoder]).
    logprob_context: Vec<u32>,
    decode: DecodeState,
    stop: StopBuffer,
    /// The client stopped reading: the rest of the request is not sent.
    closed: bool,
    /// A failure on rank 0 alone (the detokeniser): the request ends with it, the group carries on.
    failed: Option<String>,
}

impl Live {
    fn new(pending: Pending) -> Self {
        let stop = StopBuffer::new(&pending.stop);
        Self {
            reasoning: pending.reasoning,
            pending,
            started: Instant::now(),
            ttft: None,
            pending_end: false,
            reasoning_tail: None,
            reasoning_tokens: 0,
            completion_tokens: 0,
            ids: Vec::new(),
            logprob_context: Vec::new(),
            decode: DecodeState::default(),
            stop,
            closed: false,
            failed: None,
        }
    }

    fn send(&mut self, event: EngineEvent) {
        if !self.closed && self.pending.events.send(event).is_err() {
            self.closed = true;
        }
    }

    /// Decodes one token through the streaming detokeniser, or names the token that failed.
    fn decode_token(
        &mut self,
        token: u32,
        tokenizer: &HfTokenizerEncoder,
    ) -> Result<Option<String>, String> {
        tokenizers::step_decode_stream(
            tokenizer.tokenizer(),
            vec![token],
            self.pending.skip_special_tokens,
            &mut self.decode.ids,
            &mut self.decode.prefix,
            &mut self.decode.prefix_index,
        )
        .map(|piece| {
            // A reply marker is a control token the dialect's response layer frames a call
            // with: it is spelled out where the detokeniser skipped it.
            let marker = (self.pending.skip_special_tokens
                && self.pending.markers.contains(&token))
            .then(|| tokenizer.tokenizer().id_to_token(token))
            .flatten();
            match (piece, marker) {
                (Some(piece), Some(marker)) => Some(piece + &marker),
                (None, marker) => marker,
                (piece, None) => piece,
            }
            .filter(|piece| !piece.is_empty())
        })
        .map_err(|error| format!("the tokenizer could not decode token {token}: {error}"))
    }

    /// Streams one step's tokens; false when the request must end here (a stop string matched,
    /// the client left, or the text could not be decoded).
    ///
    /// A `</think>` token does not by itself close the reasoning channel: the model also writes
    /// the tag inside its reasoning, quoted in inline code. The tag is held until the next token;
    /// a backtick on both sides means it was quoted, and any other neighbour makes it the
    /// channel boundary. The tag itself is recognized by token id, so a plain-text spelling never
    /// matches; only the inline-code test reads the decoded neighbour. The serving loop calls
    /// [`Self::emit_scored`]; this unscored form is the tests'.
    #[cfg(test)]
    fn emit(
        &mut self,
        tokens: &[u32],
        tokenizer: &HfTokenizerEncoder,
        reasoning: Option<ReasoningIds>,
        metrics: &Metrics,
    ) -> bool {
        self.emit_scored(tokens, &[], tokenizer, reasoning, metrics)
    }

    /// [`Self::emit`] with each token's scored row (`scores`, one a token, or none for a request
    /// that asked for no sample logprobs): the token's [EngineEvent::TokenLogprobs] follows its
    /// own delta. A request that asked for logprobs and got no row for a token ends with an error
    /// rather than an answer without them.
    fn emit_scored(
        &mut self,
        tokens: &[u32],
        scores: &[Vec<f32>],
        tokenizer: &HfTokenizerEncoder,
        reasoning: Option<ReasoningIds>,
        metrics: &Metrics,
    ) -> bool {
        let wanted = self.pending.logprobs.wants_sample();
        if wanted != !scores.is_empty() || (wanted && scores.len() != tokens.len()) {
            // The first mismatch names the fault; a later emission's would only echo it.
            self.failed.get_or_insert(format!(
                "the device loop returned {} scored row(s) for {} token(s) of a request that {} \
                 logprobs",
                scores.len(),
                tokens.len(),
                if wanted {
                    "asked for"
                } else {
                    "did not ask for"
                }
            ));
            return false;
        }
        for (index, &token) in tokens.iter().enumerate() {
            // A tick sent ahead runs one more step after the stream ends: its tokens go nowhere.
            if self.stop.matched() || self.failed.is_some() {
                break;
            }
            // Scored before the token joins the context it is decoded against.
            let entry = match scores.get(index) {
                Some(row) => match self.token_logprob(token, row, tokenizer) {
                    Ok(entry) => Some(entry),
                    Err(message) => {
                        self.failed = Some(message);
                        return false;
                    }
                },
                None => None,
            };
            if !self.emit_token(token, tokenizer, reasoning, metrics) {
                return false;
            }
            if let Some(entry) = entry {
                self.send(EngineEvent::TokenLogprobs(Box::new(entry)));
                self.logprob_context.push(token);
                if self.logprob_context.len() > 4 {
                    self.logprob_context.remove(0);
                }
            }
        }
        !(self.stop.matched() || self.closed || self.failed.is_some())
    }

    /// One position's [sparkflash_api::TokenLogprob] from its whole row of raw logits: the
    /// host's own log-softmax and selection ([super::token_logprob]), so a device answer and a
    /// host answer are built by one function.
    fn token_logprob(
        &self,
        token: u32,
        row: &[f32],
        tokenizer: &HfTokenizerEncoder,
    ) -> Result<sparkflash_api::TokenLogprob, String> {
        let decode_ids = |ids: &[u32]| -> Result<String, String> {
            tokenizer.tokenizer().decode(ids, false).map_err(|error| {
                format!(
                    "the tokenizer could not decode {} token id(s): {error}",
                    ids.len()
                )
            })
        };
        let mut decoder = super::LogprobDecoder::new(&decode_ids);
        for &id in &self.logprob_context {
            decoder.push(id);
        }
        let logprobs = super::log_softmax(row);
        let token_string = decoder.decode(token)?;
        super::token_logprob(
            &logprobs,
            token,
            token_string,
            self.pending.logprobs.sample,
            &self.pending.logprobs.token_ids,
            &mut decoder,
        )
    }

    /// Streams one token; false when the request must end here (the text could not be decoded,
    /// or a stop string matched or the client left, which the caller reads).
    fn emit_token(
        &mut self,
        token: u32,
        tokenizer: &HfTokenizerEncoder,
        reasoning: Option<ReasoningIds>,
        metrics: &Metrics,
    ) -> bool {
        self.completion_tokens += 1;
        self.ids.push(token);
        metrics.record_generation_tokens(1);
        if self.ttft.is_none() {
            metrics.observe_time_to_first_token(self.pending.enqueued_at.elapsed().as_secs_f64());
            self.ttft = Some(self.started.elapsed());
        }
        let close = reasoning.filter(|ids| ids.close == token);
        if self.reasoning
            && let Some(close) = close
        {
            self.reasoning_tokens += 1;
            if self.pending_end {
                // Two delimiters with no token between them: the first was quoted, so it is
                // reasoning text, not the channel boundary.
                self.send(EngineEvent::ReasoningDelta(close.close_text.to_owned()));
                self.reasoning_tail = close.close_text.chars().next_back();
            }
            self.pending_end = true;
            return true;
        }
        let mut piece = match self.decode_token(token, tokenizer) {
            Ok(piece) => piece,
            Err(message) => {
                self.failed = Some(message);
                return false;
            }
        };
        if self.pending_end {
            // A delimiter closes the channel only when it is not a quoted tag in inline code:
            // the model writes `</think>` there, with a backtick on either side.
            self.pending_end = false;
            let quoted = self.reasoning_tail == Some('`')
                && piece.as_deref().is_some_and(|text| text.starts_with('`'));
            if quoted {
                // A delimiter is pending only where the format's close was resolved.
                let close_text = reasoning.map_or("", |ids| ids.close_text);
                self.send(EngineEvent::ReasoningDelta(close_text.to_owned()));
                self.reasoning_tail = close_text.chars().next_back();
            } else {
                // The content channel starts after the delimiter, with its own decoder.
                self.reasoning = false;
                self.decode = DecodeState::default();
                piece = match self.decode_token(token, tokenizer) {
                    Ok(piece) => piece,
                    Err(message) => {
                        self.failed = Some(message);
                        return false;
                    }
                };
            }
        }
        if self.reasoning {
            self.reasoning_tokens += 1;
            if let Some(piece) = piece {
                self.reasoning_tail = piece.chars().last();
                self.send(EngineEvent::ReasoningDelta(piece));
            }
        } else {
            // The stop matcher owns the content: it returns what is safe to send now.
            let text = self.stop.push(piece.as_deref());
            if !text.is_empty() {
                self.send(EngineEvent::ContentDelta(text));
            }
        }
        true
    }

    /// The request is over: the held-back text, then the terminal event.
    fn finish(mut self, outcome: Result<&DeviceOutcome, &str>, metrics: &Metrics) {
        let prompt_tokens = self.pending.job.prompt.len();
        let outcome = match (outcome, self.failed.take()) {
            (Err(message), _) => Err(message.to_owned()),
            (Ok(_), Some(message)) => Err(message),
            (Ok(outcome), None) => Ok(*outcome),
        };
        match outcome {
            Ok(outcome) => {
                let tail = self.stop.finish();
                if !tail.is_empty() {
                    self.send(EngineEvent::ContentDelta(tail));
                }
                let finish_reason = match outcome.finish {
                    DeviceFinish::Length if !self.stop.matched() => FinishReason::Length,
                    _ => FinishReason::Stop,
                };
                let timing = RequestTiming::measure(
                    prompt_tokens,
                    self.completion_tokens,
                    Duration::from_secs_f64(outcome.prefill_ms / 1e3),
                    self.ttft,
                    self.started.elapsed(),
                );
                let dspark = DSparkStepStats::from_counts(
                    outcome.steps,
                    outcome.drafts_verified,
                    0,
                    outcome.drafts_accepted,
                );
                println!(
                    "sparkflash serve: device_request epoch_ms={} prompt_tokens={prompt_tokens} cached_tokens={} completion_tokens={} reasoning_tokens={} finish={finish_reason:?} prefill_ms={:.1} ttft_ms={:.1} decode_tok_s={:.2} steps={} accept_length={:.3}",
                    epoch_millis(),
                    outcome.cached_tokens,
                    self.completion_tokens,
                    self.reasoning_tokens,
                    outcome.prefill_ms,
                    timing.ttft_ms,
                    timing.decode_tok_per_s,
                    outcome.steps,
                    dspark.mean_tokens_per_verify_step,
                );
                let mut event = finished_event_with_fabric(
                    prompt_tokens,
                    RunSummary {
                        completion_tokens: self.completion_tokens,
                        finish_reason,
                        timing,
                        dspark,
                        // The driver patches this request's prefix count into the event below.
                        cached_tokens: 0,
                    },
                    DEVICE_FABRIC,
                );
                let ids = std::mem::take(&mut self.ids);
                self.send(EngineEvent::TokenIds(ids));
                if let EngineEvent::Finished { usage, .. } = &mut event {
                    usage.completion_tokens_details.reasoning_tokens = self.reasoning_tokens;
                    usage.prompt_tokens_details.cached_tokens = outcome.cached_tokens;
                    usage.prompt_tokens_details.image_tokens =
                        sparkflash_api::vision::image_tokens(&self.pending.job.images);
                    usage.prompt_cache_hit_tokens = outcome.cached_tokens;
                    usage.prompt_cache_miss_tokens =
                        prompt_tokens.saturating_sub(outcome.cached_tokens);
                }
                self.send(event);
            }
            Err(message) => {
                eprintln!("sparkflash serve: device request failed: {message}");
                self.send(EngineEvent::Error {
                    message,
                    code: ENGINE_ERROR_CODE.to_owned(),
                });
            }
        }
        metrics.request_finished();
    }
}

/// The process's state store, when it is asked for a state of `job`'s prompt: one that takes
/// states up, for a prompt with no image and longer than a page (a shorter state saves nothing).
fn pool_store(job: &DeviceJob) -> Option<Arc<dyn sparkflash_model::state::StateStore>> {
    let store = sparkflash_model::state::installed()?;
    (store.uses().resume
        && job.images.is_empty()
        && job.prompt.len() > sparkflash_model::state::STATE_PAGE_TOKENS)
        .then_some(store)
}

/// Queues `pending` for the device loop: the refusal to stream instead when it cannot be.
fn enqueue(
    jobs: &mpsc::SyncSender<Pending>,
    metrics: &Metrics,
    pending: Pending,
) -> Option<BoxStream<'static, EngineEvent>> {
    metrics.request_enqueued();
    let error = jobs.try_send(pending).err()?;
    metrics.request_enqueue_refused();
    Some(match error {
        mpsc::TrySendError::Full(_) => refused(
            &format!(
                "the device queue is full: {DEVICE_JOB_QUEUE} requests are waiting for the device"
            ),
            REFUSED_CODE,
        ),
        mpsc::TrySendError::Disconnected(_) => refused("the device loop stopped", ENGINE_GONE_CODE),
    })
}

/// The admission every worker runs.
fn admit_frame(seq: u64, job: &DeviceJob) -> Tp4DeviceAdmit {
    Tp4DeviceAdmit {
        seq,
        prompt_ids: job.prompt.clone(),
        max_tokens: u32::try_from(job.max_tokens).unwrap_or(u32::MAX),
        temperature_bits: job.temperature.to_bits(),
        top_p_bits: job.top_p.to_bits(),
        top_k: job.top_k,
        min_p_bits: job.min_p.to_bits(),
        seed: job.seed,
        stop_ids: job.stop_ids.clone(),
        images: job
            .images
            .iter()
            .map(|image| {
                let span = &image.span;
                let narrow = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
                Tp4DeviceImage {
                    start: span.start as u64,
                    n_llm_h: narrow(span.grid.n_llm_h),
                    n_llm_w: narrow(span.grid.n_llm_w),
                    best_height: narrow(span.grid.best_height),
                    best_width: narrow(span.grid.best_width),
                    line_stride: narrow(span.grid.line_stride),
                    key: Tp4DeviceImage::hex_key(&span.key),
                }
            })
            .collect(),
        constraint: job.constraint.as_ref().map(|spec| spec.schema.to_string()),
        forced_tokens: job.forced_tokens.clone(),
        scored: job.scored,
        state_at: job.state_at.map(|at| at as u64),
    }
}

/// The request a worker reads from an admission, with its canvases from `pixels` (the tower
/// rank's, by (sequence, image)); an image without one gets an empty canvas.
///
/// # Errors
/// An image's key is not 64 hex digits.
fn admitted_job(
    admit: Tp4DeviceAdmit,
    pixels: &mut std::collections::HashMap<(u64, u32), Arc<[u8]>>,
) -> Result<(u64, DeviceJob), String> {
    let seq = admit.seq;
    let mut images = Vec::with_capacity(admit.images.len());
    for (index, image) in admit.images.into_iter().enumerate() {
        let key = image
            .key_bytes()
            .map_err(|error| format!("sequence {seq} image {index}: {error}"))?;
        let index = u32::try_from(index).unwrap_or(u32::MAX);
        images.push(VisionImage {
            span: ImageSpan {
                start: image.start as usize,
                grid: Grid {
                    n_llm_h: image.n_llm_h as usize,
                    n_llm_w: image.n_llm_w as usize,
                    best_height: image.best_height as usize,
                    best_width: image.best_width as usize,
                    // The sender's own span layout: a stride of zero is a frame that named none,
                    // and `ImageGrid::stride` then reads the packed width.
                    line_stride: image.line_stride as usize,
                },
                key,
            },
            pixels: pixels
                .remove(&(seq, index))
                .unwrap_or_else(|| Arc::from(&[][..])),
        });
    }
    // The constraint's end id is the request's end-of-sequence id, the one id that appends no
    // bytes and ends the document.
    let end = admit.stop_ids.first().copied().unwrap_or(0);
    // A rank that cannot enforce a schema the group was admitted with must fail the sequence
    // rather than run it unconstrained: every rank has to build the same automaton, so a silent
    // drop here would mask one rank's head while another's stays free, and the collectives after
    // it would disagree (D64: structured output enforced on every rank).
    let constraint = match admit.constraint.as_deref() {
        None => None,
        Some(schema) => {
            let schema: serde_json::Value = serde_json::from_str(schema).map_err(|error| {
                format!("sequence {seq}: the admitted constraint schema is not JSON: {error}")
            })?;
            let spec = crate::device_link::ConstraintSpec::new(schema, end).ok_or_else(|| {
                format!(
                    "sequence {seq}: a constraint schema arrived but this rank has no vocabulary \
                     table, so it cannot enforce it"
                )
            })?;
            Some(std::sync::Arc::new(spec))
        }
    };
    Ok((
        seq,
        DeviceJob {
            constraint,
            prompt: admit.prompt_ids,
            max_tokens: admit.max_tokens as usize,
            temperature: f32::from_bits(admit.temperature_bits),
            top_p: f32::from_bits(admit.top_p_bits),
            top_k: admit.top_k,
            min_p: f32::from_bits(admit.min_p_bits),
            seed: admit.seed,
            stop_ids: admit.stop_ids,
            images,
            forced_tokens: admit.forced_tokens,
            scored: admit.scored,
            state_at: admit
                .state_at
                .map(|at| usize::try_from(at).unwrap_or(usize::MAX)),
            state: None,
        },
    ))
}

/// Rank 0's control frames, each worker's written by a thread of its own. A tick decided ahead
/// ([`DeviceLink::ahead`]) goes out while the workers are still in the tick before it and read
/// nothing; written on the device thread, a frame larger than the sockets hold (a long prompt's
/// admission, an image's canvas) held that thread in the write before it launched the tick's
/// remaining collectives, which the workers waited in: the group deadlocked.
struct ControlWriters {
    /// By worker rank (rank 0's is None): the frames its thread writes, in order.
    queues: Vec<Option<mpsc::Sender<Arc<[u8]>>>>,
    threads: Vec<std::thread::JoinHandle<()>>,
    /// Every rank's writer after shutdown, kept so [Self::end] can still reach the workers.
    streams: Vec<Arc<Mutex<Option<TcpStream>>>>,
}

impl ControlWriters {
    /// Takes the hub's streams over: from here on only these threads write to the workers.
    fn start(hub: Tp4ControlHub) -> Result<Self, String> {
        let mut queues = Vec::new();
        let mut threads = Vec::new();
        let mut streams = Vec::new();
        for (rank, stream) in hub.streams.into_iter().enumerate() {
            let Some(stream) = stream else {
                queues.push(None);
                streams.push(Arc::new(Mutex::new(None)));
                continue;
            };
            let shared =
                Arc::new(Mutex::new(Some(stream.try_clone().map_err(|error| {
                    format!("rank {rank} control clone: {error}")
                })?)));
            let writer_stream = Arc::clone(&shared);
            streams.push(shared);
            let (queue, frames) = mpsc::channel::<Arc<[u8]>>();
            let thread = std::thread::Builder::new()
                .name(format!("sparkflash-ctl-r{rank}"))
                .spawn(move || {
                    use std::io::Write as _;
                    // Rethreaded onto the shared socket so [ControlWriters::end] can reach the
                    // worker after this thread has stopped.
                    let Some(mut stream) = writer_stream.lock().ok().and_then(|mut slot| slot.take()) else {
                        return;
                    };
                    for frame in frames {
                        if let Err(error) = stream.write_all(&frame).and_then(|()| stream.flush()) {
                            eprintln!(
                                "sparkflash serve: rank {rank} control write: {error}; the group cannot serve, exiting"
                            );
                            exit_now(1);
                        }
                    }
                    if let Ok(mut slot) = writer_stream.lock() {
                        *slot = Some(stream);
                    }
                })
                .map_err(|error| format!("rank {rank} control writer: {error}"))?;
            queues.push(Some(queue));
            threads.push(thread);
        }
        Ok(Self {
            queues,
            threads,
            streams,
        })
    }

    /// Ends every worker's epoch: writes an `End` straight down each socket, on no thread that a
    /// queue or a join can have stopped.
    ///
    /// A rank 0 that stops normally (SIGTERM, the driver's queue closed) closes its sockets after
    /// the workers have left the epoch, and a worker's own leader watch treats that close as the
    /// clean end. A rank 0 that is killed stops no other way: its sockets close with it, and every
    /// worker's leader watch does what it is for - ends the worker - taking the group's ranks out
    /// from under whoever restarts it. An operator stopping only rank 0 while the workers keep
    /// running is not something this loop can tell apart from a crash, so the frame is the
    /// difference: a stopped rank 0 says End, and the workers stay up to be led by the next one.
    fn end(&self) {
        use std::io::Write as _;
        let frame = b"end";
        for (rank, slot) in self.streams.iter().enumerate() {
            let Ok(mut slot) = slot.lock() else {
                continue;
            };
            let Some(stream) = slot.as_mut() else {
                continue;
            };
            if let Err(error) = stream.write_all(frame).and_then(|()| stream.flush()) {
                eprintln!(
                    "sparkflash serve: rank {rank} end frame: {error}; the worker will see the close instead"
                );
            }
        }
    }

    /// Queues `frame` for worker `rank`.
    fn send(&self, rank: usize, frame: Arc<[u8]>) -> Result<(), String> {
        self.queues
            .get(rank)
            .and_then(Option::as_ref)
            .ok_or_else(|| format!("control: no worker rank {rank}"))?
            .send(frame)
            .map_err(|_| format!("control: rank {rank}'s writer is gone"))
    }

    /// Queues `frame` for every worker.
    fn broadcast(&self, frame: &Arc<[u8]>) -> Result<(), String> {
        (0..self.queues.len())
            .filter(|&rank| self.queues[rank].is_some())
            .try_for_each(|rank| self.send(rank, Arc::clone(frame)))
    }

    /// Writes every queued frame, then stops the threads.
    fn close(&mut self) {
        self.queues.clear();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

/// Rank 0's link: the driver's queue in, the control broadcast and the stream events out.
struct HubLink {
    control: ControlWriters,
    jobs: mpsc::Receiver<Pending>,
    /// Fired at the first tick: the epoch is open and HTTP may bind.
    ready: Option<mpsc::Sender<()>>,
    tokenizer: HfTokenizerEncoder,
    /// The reply format's reasoning ids: the close splits the reasoning channel.
    reasoning: Option<ReasoningIds>,
    metrics: Arc<Metrics>,
    /// The requests on the device, by sequence id.
    live: std::collections::BTreeMap<u64, Live>,
    /// Sequences whose stream ended early: the next tick cancels them.
    ending: Vec<u64>,
    next_seq: u64,
    /// The next tick, already broadcast by [`DeviceLink::ahead`].
    sent: Option<DeviceTick>,
    health: Arc<DeviceHealth>,
}

impl HubLink {
    /// Takes `pending` onto the device as the next sequence, unless its client already left.
    fn admit(&mut self, pending: Pending, admit: &mut Vec<(u64, DeviceJob)>) {
        self.metrics.request_admitted();
        if pending.events.is_closed() {
            // The client left while the request was queued.
            self.metrics.request_finished();
            return;
        }
        let seq = self.next_seq;
        self.next_seq += 1;
        admit.push((seq, pending.job.clone()));
        self.live.insert(seq, Live::new(pending));
    }

    /// Decides a tick and broadcasts it: `idle` blocks for a request (None: the driver is gone
    /// and every worker was told to leave).
    fn decide(
        &mut self,
        idle: bool,
        room: usize,
        hold_prefill: bool,
    ) -> Result<Option<DeviceTick>, String> {
        if let Some(ready) = self.ready.take() {
            let _ = ready.send(());
        }
        let mut tick = DeviceTick {
            admit: Vec::new(),
            cancel: std::mem::take(&mut self.ending),
            hold_prefill,
        };
        for (&seq, live) in &self.live {
            if live.pending.events.is_closed() && !tick.cancel.contains(&seq) {
                tick.cancel.push(seq);
            }
        }
        let mut ids = 0usize;
        while tick.admit.len() < room && ids < TP4_TICK_PROMPT_IDS {
            let block = idle && tick.admit.is_empty() && tick.cancel.is_empty();
            let pending = if block {
                match self.jobs.recv() {
                    Ok(pending) => {
                        self.health.beat(false);
                        pending
                    }
                    Err(_) => {
                        // The driver is gone: every worker leaves its loop.
                        if let Ok(end) = control_frame_bytes(&Tp4ControlFrame::End) {
                            let _ = self.control.broadcast(&end.into());
                        }
                        self.control.close();
                        return Ok(None);
                    }
                }
            } else {
                match self.jobs.try_recv() {
                    Ok(pending) => pending,
                    Err(_) => break,
                }
            };
            ids += pending.job.prompt.len();
            self.admit(pending, &mut tick.admit);
        }
        // The canvases go to the tower rank ahead of the tick that admits their requests, or to
        // every worker when each rank runs the tower (a width with no exchanged gather).
        let every = crate::device_link::tower_on_every_rank();
        let tower = crate::device_link::tower_rank();
        if every || tower != 0 {
            for (seq, job) in &tick.admit {
                for (index, image) in job.images.iter().enumerate() {
                    let index = u32::try_from(index).unwrap_or(u32::MAX);
                    let frame = control_pixels_bytes(*seq, index, &image.pixels)
                        .map_err(|error| format!("control DevicePixels: {error}"))?;
                    if every {
                        self.control.broadcast(&frame.into())?;
                    } else {
                        self.control.send(tower, frame.into())?;
                    }
                }
            }
        }
        let frame = control_frame_bytes(&Tp4ControlFrame::DeviceTick {
            admit: tick
                .admit
                .iter()
                .map(|(seq, job)| admit_frame(*seq, job))
                .collect(),
            cancel: tick.cancel.clone(),
            hold_prefill,
        })
        .map_err(|error| format!("control DeviceTick: {error}"))?;
        self.control.broadcast(&frame.into())?;
        Ok(Some(tick))
    }
}

impl DeviceLink for HubLink {
    fn tick(
        &mut self,
        idle: bool,
        room: usize,
        hold_prefill: bool,
    ) -> Result<Option<DeviceTick>, String> {
        self.health.beat(idle);
        match self.sent.take() {
            Some(tick) => Ok(Some(tick)),
            None => self.decide(idle, room, hold_prefill),
        }
    }

    fn ahead(&mut self, room: usize, hold_prefill: bool) -> Result<(), String> {
        if self.sent.is_none() {
            self.sent = self.decide(false, room, hold_prefill)?;
        }
        Ok(())
    }

    fn emit(&mut self, seq: u64, tokens: &[u32], scores: &[Vec<f32>], last: bool) {
        let Some(live) = self.live.get_mut(&seq) else {
            return;
        };
        if !live.emit_scored(
            tokens,
            scores,
            &self.tokenizer,
            self.reasoning,
            &self.metrics,
        ) && !last
            && !self.ending.contains(&seq)
        {
            self.ending.push(seq);
        }
    }

    fn finish(&mut self, seq: u64, outcome: Result<&DeviceOutcome, &str>) -> Result<(), String> {
        if let Some(live) = self.live.remove(&seq) {
            live.finish(outcome, &self.metrics);
        }
        self.ending.retain(|&ending| ending != seq);
        Ok(())
    }

    /// `/health` turns 503 and new requests are refused; the requests still on the device and the
    /// ones queued for it get the error; then the process exits (the workers follow when the
    /// control channel closes).
    fn end(&self) {
        self.control.end();
    }

    fn fail(&mut self, error: &str) {
        self.health.fail(error);
        eprintln!(
            "sparkflash serve: device_failure epoch_ms={} the device loop failed, exiting: {error}",
            epoch_millis()
        );
        for (_, live) in std::mem::take(&mut self.live) {
            live.finish(Err(error), &self.metrics);
        }
        while let Ok(pending) = self.jobs.try_recv() {
            self.metrics.request_admitted();
            let _ = pending.events.send(EngineEvent::Error {
                message: format!("the device loop failed: {error}"),
                code: ENGINE_GONE_CODE.to_owned(),
            });
            self.metrics.request_finished();
        }
        std::thread::sleep(FAIL_GRACE);
        exit_now(1);
    }
}

/// A worker's link: the same decisions, read from rank 0.
struct WorkerLink {
    control: Tp4ControlWorker,
    /// The canvases that came ahead of their admissions (the tower rank's), by (sequence, image).
    pixels: std::collections::HashMap<(u64, u32), Arc<[u8]>>,
}

impl DeviceLink for WorkerLink {
    fn tick(
        &mut self,
        _idle: bool,
        _room: usize,
        _hold_prefill: bool,
    ) -> Result<Option<DeviceTick>, String> {
        let rank = self.control.rank;
        let mut frame = self.control.next_frame();
        while let Ok(Tp4ControlFrame::DevicePixels { seq, image, bytes }) = frame {
            let pixels = self
                .control
                .next_pixels(bytes)
                .map_err(|error| format!("rank {rank} control pixels: {error}"))?;
            self.pixels.insert((seq, image), pixels.into());
            frame = self.control.next_frame();
        }
        match frame {
            Ok(Tp4ControlFrame::DeviceTick {
                admit,
                cancel,
                hold_prefill,
            }) => {
                let admit = admit
                    .into_iter()
                    .map(|admit| admitted_job(admit, &mut self.pixels))
                    .collect::<Result<Vec<_>, _>>()?;
                // A canvas is for the tick that admits its request, never a later one.
                if !self.pixels.is_empty() {
                    return Err(format!(
                        "rank {rank}: {} canvases arrived for requests the tick does not admit",
                        self.pixels.len()
                    ));
                }
                Ok(Some(DeviceTick {
                    admit,
                    cancel,
                    hold_prefill,
                }))
            }
            Ok(Tp4ControlFrame::End) => {
                LEADER_ENDED.store(true, Ordering::SeqCst);
                // Here and not after the epoch: releasing the weights takes seconds, and whoever
                // stopped rank 0 is usually about to stop this rank too.
                super::print_exchange_stats();
                Ok(None)
            }
            Ok(Tp4ControlFrame::Error { code, message }) => {
                Err(format!("rank 0 reported {code}: {message}"))
            }
            Ok(other) => Err(format!(
                "rank {} expected DeviceTick or End, got {}",
                self.control.rank,
                other.kind()
            )),
            Err(error) => Err(format!("rank {} control: {error}", self.control.rank)),
        }
    }

    fn emit(&mut self, _seq: u64, _tokens: &[u32], _scores: &[Vec<f32>], _last: bool) {}

    fn finish(&mut self, _seq: u64, _outcome: Result<&DeviceOutcome, &str>) -> Result<(), String> {
        Ok(())
    }

    fn fail(&mut self, error: &str) {
        eprintln!(
            "sparkflash serve: rank {}: the device loop failed, exiting: {error}",
            self.control.rank
        );
        // Rank 0 reports its own failure first; its exit closes the control channel, and the
        // leader watch ends this process then if the grace has not.
        std::thread::sleep(2 * FAIL_GRACE);
        exit_now(1);
    }
}

/// Logs when rank 0's loop stalls and when it moves again, so a stall leaves its time in the log
/// whether or not anything polled `/health`.
fn watch_loop(health: Arc<DeviceHealth>) -> Result<(), String> {
    std::thread::Builder::new()
        .name("sparkflash-watch-loop".to_owned())
        .spawn(move || {
            let mut stalled = false;
            loop {
                std::thread::sleep(Duration::from_secs(5));
                let quiet = health.stalled(Instant::now());
                match (stalled, quiet) {
                    (false, Some(quiet)) => eprintln!(
                        "sparkflash serve: device_stall epoch_ms={} the device loop has made no progress for {} s; /health answers 503",
                        epoch_millis(),
                        quiet.as_secs()
                    ),
                    (true, None) => eprintln!(
                        "sparkflash serve: device_stall epoch_ms={} the device loop moves again",
                        epoch_millis()
                    ),
                    _ => {}
                }
                stalled = quiet.is_some();
            }
        })
        .map_err(|error| format!("loop watch: {error}"))?;
    Ok(())
}

/// The `device-chain` arguments of this rank's serving epoch: the harness's DSpark recipe with a
/// capacity of `positions` and a one-token placeholder prompt (each request brings its own).
fn epoch_args(
    options: &ServeOptions,
    tp4: &Tp4ServeOptions,
    device: &DeviceServeOptions,
) -> Result<Vec<String>, String> {
    let checkpoint = options.checkpoint.as_ref().ok_or(
        "--tp4-device requires --checkpoint DIR: the four ranks serve one released sharded checkpoint",
    )?;
    chain_args(checkpoint, options.tokenizer.clone(), tp4, device)
}

/// The tokenizer a device serve reads: `--tokenizer` when given; else the file the checkpoint
/// ships (`tokenizer.json`, or the `tokenizer-compat/tokenizer.json` a release whose own tokenizer
/// is not a HuggingFace file puts beside it); else the staged reference tokenizer
/// ([`default_tokenizer`]) for a checkpoint directory that carries none.
///
/// Every layout reads its checkpoint's own file first (S7). DeepSeek's used to take the
/// staged file first, which named a model's prompt format in the build; its checkpoints ship the
/// same bytes as the staged file, so its serves read the same vocabulary either way.
fn serve_tokenizer(
    configured: Option<PathBuf>,
    checkpoint: Option<&std::path::Path>,
) -> Result<PathBuf, String> {
    if let Some(path) = configured {
        return Ok(path);
    }
    let own = checkpoint.and_then(|checkpoint| {
        ["tokenizer.json", "tokenizer-compat/tokenizer.json"]
            .iter()
            .map(|name| checkpoint.join(name))
            .find(|path| path.is_file())
    });
    match own {
        Some(path) => Ok(path),
        None => default_tokenizer(),
    }
}

/// [`epoch_args`] for `checkpoint` and `tokenizer` (the default tokenizer when `None`).
fn chain_args(
    checkpoint: &std::path::Path,
    tokenizer: Option<PathBuf>,
    tp4: &Tp4ServeOptions,
    device: &DeviceServeOptions,
) -> Result<Vec<String>, String> {
    let positions = device.positions();
    let cubins = device.cubins.display().to_string();
    let peers = tp4
        .peers
        .iter()
        .map(std::string::ToString::to_string)
        .collect::<Vec<_>>()
        .join(",");
    // The harness's prompt is `ids.len() - positions + 1` tokens long: `positions` ids make a
    // one-token prompt (id 0, the BOS), which the serving loop never runs.
    let ids = vec!["0"; positions].join(",");
    // The Engram n-grams hash the compressed ids of the tokenizer the requests are encoded with.
    let tokenizer = serve_tokenizer(tokenizer, Some(checkpoint))?;
    let args: Vec<String> = [
        "--run-stage",
        "tp4-chain",
        "--checkpoint",
        &checkpoint.display().to_string(),
        "--engram-tokenizer",
        &tokenizer.display().to_string(),
        "--tp-rank",
        &tp4.rank.to_string(),
        "--tp-world-size",
        &tp4.world_size.to_string(),
        "--evidence-dir",
        &device.evidence_dir.display().to_string(),
        "--upload",
        "--comm-peers",
        &peers,
        "--comm-base-port",
        &tp4.base_port.to_string(),
        "--comm-timeout",
        "600",
        "--comm-connect-timeout",
        "300",
        "--decode-steps",
        &positions.to_string(),
        "--cubin-dir",
        &cubins,
        "--loop",
        "--forward",
        "--forward-preflight",
        "--kernel-cubin-dir",
        &cubins,
        "--token-ids",
        &ids,
        "--forward-lean",
    ]
    .iter()
    .map(|arg| (*arg).to_owned())
    .collect();
    Ok(args)
}

/// The environment an epoch reads: drafting on unless the caller said otherwise, and the router
/// bounds max_tokens by the context SPARK_MAX_SEQ_LEN names.
///
/// Drafting is the epoch's default, so SPARKFLASH_DSPARK is set only when the caller named
/// neither switch for `speculation.enabled` (SPARKFLASH_DSPARK or SPARKFLASH_DRAFT). Setting it
/// unconditionally overwrote a caller's `SPARKFLASH_DSPARK=0`, so a "plain" leg drafted with
/// the stack's own drafter and reported its drafted rate as plain (laptop runs l3 and l7).
///
/// # Safety
/// No other thread may read or write the environment while this runs.
unsafe fn epoch_env(device: &DeviceServeOptions) {
    unsafe {
        if std::env::var_os("SPARKFLASH_DSPARK").is_none()
            && std::env::var_os("SPARKFLASH_DRAFT").is_none()
        {
            std::env::set_var("SPARKFLASH_DSPARK", "1");
        }
        std::env::set_var(MAX_SEQ_LEN_ENV, device.max_model_len.to_string());
        if let Some(share) = device.memory_utilization {
            std::env::set_var("SPARKFLASH_MEMORY_UTILIZATION", share.to_string());
        }
    }
}

/// Runs one rank of the device serving group until its epoch ends.
/// The device ledger a profiling run armed, for the comm layer's exits: a rank that loses a
/// worker prints what it measured before it leaves, whichever route reached the exit.
fn print_armed_ledger() {
    sparkflash_kernels::cuda_driver::print_stage_timing_if_armed();
}

pub(super) fn run(
    options: &ServeOptions,
    tp4: &Tp4ServeOptions,
    device: &DeviceServeOptions,
) -> ExitCode {
    // SAFETY: no thread has been started yet, so nothing reads the environment concurrently.
    unsafe { epoch_env(device) };
    sparkflash_comm::control::install_stage_ledger(print_armed_ledger);
    if let Err(message) = device.boot_check(options.checkpoint.as_deref(), tp4.world_size) {
        eprintln!("sparkflash serve: {message}");
        return ExitCode::from(EXIT_REFUSED);
    }
    // The layout's whole profile, after the epoch's environment (doc 11 S3b, D228: a profile states only what the serve applies).
    if let Err(message) = options.deployment.install_profile() {
        eprintln!("sparkflash serve: {message}");
        return ExitCode::from(EXIT_REFUSED);
    }
    let args = match epoch_args(options, tp4, device) {
        Ok(args) => args,
        Err(message) => {
            eprintln!("sparkflash serve: {message}");
            return ExitCode::from(EXIT_REFUSED);
        }
    };
    let control_host = tp4
        .peers
        .first()
        .copied()
        .unwrap_or(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST));
    let control = SocketAddr::new(control_host, tp4.control_port);
    if tp4.rank != 0 {
        let started = (|| -> Result<(), String> {
            // Before the control channel: an admit frame may carry a constraint schema on the
            // first tick, and a rank without the table would have to refuse it (D64: structured output enforced on every rank).
            install_constraint_vocabulary(options)?;
            if let Some(pool) = &options.kv_pool {
                eprintln!(
                    "sparkflash serve: rank {}: kv pool {} is rank 0's; this rank's share of each \
                     state goes through it",
                    tp4.rank, pool.addr
                );
            }
            let rank = u32::try_from(tp4.rank).map_err(|_| "rank does not fit in u32")?;
            let mut worker =
                Tp4ControlWorker::connect(control, rank, tp4.world_size, TP4_CONTROL_TIMEOUT)
                    .map_err(|error| format!("control connect: {error}"))?;
            worker
                .handshake()
                .map_err(|error| format!("control handshake: {error}"))?;
            // Idle time between requests is not a failure; a closed socket is.
            worker
                .stream
                .set_read_timeout(None)
                .map_err(|error| format!("control: {error}"))?;
            sparkflash_comm::control::watch_leader(
                &worker.stream,
                tp4.rank,
                &LEADER_ENDED,
                super::print_exchange_stats,
            )?;
            crate::device_link::install(Box::new(WorkerLink {
                control: worker,
                pixels: std::collections::HashMap::new(),
            }));
            Ok(())
        })();
        if let Err(message) = started {
            eprintln!("sparkflash serve: rank {}: {message}", tp4.rank);
            return ExitCode::from(EXIT_REFUSED);
        }
        return crate::device_chain::run(args.into_iter());
    }
    match start_leader(options, tp4, device, control) {
        Ok(()) => {}
        Err(message) => {
            eprintln!("sparkflash serve: {message}");
            return ExitCode::from(EXIT_REFUSED);
        }
    }
    // Before this process goes: a leader that is stopped leaves its workers running, and they
    // hear it as End rather than as the close that would end them.
    crate::device_link::end_epoch();
    let code = crate::device_chain::run(args.into_iter());
    eprintln!("sparkflash serve: the device loop ended; the server cannot answer, exiting");
    code
}

/// Builds the vocabulary table every rank's structured-output mask reads.
///
/// The table is the checkpoint tokenizer's bytes, so two ranks that load the same tokenizer admit
/// exactly the same ids without exchanging anything. A worker installs it before it connects, since
/// an admit frame can carry a schema on the first tick; rank 0 installs it beside its seam in
/// [`start_leader`].
fn install_constraint_vocabulary(options: &ServeOptions) -> Result<(), String> {
    let tokenizer_path = serve_tokenizer(options.tokenizer.clone(), options.checkpoint.as_deref())?;
    let seam = TokenizerSeam::new(load_tokenizer(&tokenizer_path)?);
    crate::device_link::install_vocabulary(Arc::new(
        sparkflash_api::vocab::TokenBytes::from_codec(&seam, seam.tokenizer().get_vocab_size(true)),
    ));
    Ok(())
}

/// Rank 0 before its epoch: the tokenizer, the workers' handshake, the link, and the HTTP thread
/// that binds once the epoch reaches its serving loop.
fn start_leader(
    options: &ServeOptions,
    tp4: &Tp4ServeOptions,
    device: &DeviceServeOptions,
    control: SocketAddr,
) -> Result<(), String> {
    // The served weights' id, not the released default: the numerics key and the model card name
    // the same checkpoint. A GLM serve here used to announce DeepSeek's registered arithmetic
    // (`deepseek-ai/DeepSeek-V4.1-Flash world=4 ... status=registered`) while answering as GLM.
    let descriptor = crate::serve::served_descriptor(options);
    let numerics = crate::serve::announce_numerics(
        ConfigKey::tp(
            descriptor.id.clone(),
            tp4.world_size,
            options.numerics,
            sparkflash_kernels::images::CUDA_ARCH,
        )
        .describing(options.deployment.description.clone()),
    )?;
    let tokenizer_path = serve_tokenizer(options.tokenizer.clone(), options.checkpoint.as_deref())?;
    let tokenizer = load_tokenizer(&tokenizer_path)?;
    // The prompt codec the served checkpoint names, not this path's own: it is the checkpoint's
    // template that renders the turns and the checkpoint's front end that plans an image. A GLM
    // checkpoint served here used to be rendered with DeepSeek's template and have its images
    // planned as DeepSeek canvases, because the seam was built unconditionally.
    let checkpoint = options
        .checkpoint
        .as_deref()
        .ok_or("--tp4-device requires --checkpoint DIR")?;
    let architecture = sparkflash_model::Architecture::from_checkpoint_dir(checkpoint)
        .map_err(|error| format!("{}: {error}", checkpoint.display()))?;
    let codec = crate::serve::dynamic::codec(checkpoint, &architecture, Some(&tokenizer_path))?;
    let reply = crate::serve::dynamic::checkpoint_reply(codec.as_ref(), &architecture)?;
    // Rank 0 holds the group's state store; its scheduler binds it to the lanes (every rank's
    // share gathered through rank 0) or refuses to serve.
    super::kv_pool::install_group(options, tp4.world_size, checkpoint)?;
    // The vocabulary table a structured-output constraint masks with: built once here from the
    // same tokenizer every rank loads, so every rank admits the same ids.
    crate::device_link::install_vocabulary(Arc::new(
        sparkflash_api::vocab::TokenBytes::from_codec(
            codec.as_ref(),
            tokenizer.tokenizer().get_vocab_size(true),
        ),
    ));
    // The reasoning close and the reply's markers are the format's spellings in this vocabulary
    // (D189): the same ids as the `</think>` and call tags every served model spells today.
    let reasoning = reply.reasoning_ids(|spelling| tokenizer.tokenizer().token_to_id(spelling));
    let special_ids: std::collections::HashMap<String, u32> = tokenizer
        .tokenizer()
        .get_added_tokens_decoder()
        .into_iter()
        .filter(|(_, token)| token.special)
        .map(|(id, token)| (token.content, id))
        .collect();
    let markers: Arc<[u32]> = reply
        .marker_ids(|spelling| special_ids.get(spelling).copied())
        .into();
    // The stop ids are the checkpoint's (doc 11 G1): its first eos_token_id ends a generation
    // and a constraint, and every other id it names ends a turn too. A checkpoint that names
    // none is refused here rather than given a spelling from this build.
    let end_of_sequence = architecture.tokens.end_of_sequence().ok_or_else(|| {
        format!(
            "{}: the checkpoint names no eos_token_id in config.json or generation_config.json, so the device path has no id to stop on",
            checkpoint.display()
        )
    })?;
    let stop_ids = architecture.tokens.turn_ends(end_of_sequence);
    println!(
        "sparkflash serve: it stops on {}",
        stop_ids
            .iter()
            .map(|id| match tokenizer.tokenizer().id_to_token(*id) {
                Some(spelling) => format!("{spelling} (id {id})"),
                None => format!("id {id}"),
            })
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!(
        "sparkflash serve: TP=4 device rank 0/{}: waiting for the workers on control {control}",
        tp4.world_size
    );
    let hub = Tp4ControlHub::start(control, tp4.world_size, TP4_CONTROL_TIMEOUT)
        .map_err(|error| format!("rank 0 control channel: {error}"))?;
    watch_workers(&hub)?;
    let control = ControlWriters::start(hub)?;
    let (jobs, queued) = mpsc::sync_channel(DEVICE_JOB_QUEUE);
    let (ready, readied) = mpsc::channel();
    let metrics = Arc::new(Metrics::new());
    let health = Arc::new(DeviceHealth::new(stall_after()));
    watch_loop(Arc::clone(&health))?;
    crate::device_link::install(Box::new(HubLink {
        control,
        jobs: queued,
        ready: Some(ready),
        tokenizer,
        reasoning,
        metrics: Arc::clone(&metrics),
        live: std::collections::BTreeMap::new(),
        ending: Vec::new(),
        next_seq: 0,
        sent: None,
        health: Arc::clone(&health),
    }));
    let mut cluster = tp4_cluster_snapshot();
    cluster.fabric_mode = DEVICE_FABRIC.to_owned();
    cluster.transport.fabric_mode = DEVICE_FABRIC.to_owned();
    let driver = DeviceDriver {
        model: descriptor.id.clone(),
        jobs,
        // The card's ceiling: the served checkpoint's, not another release's protocol bound.
        max_tokens: options.output_ceiling(descriptor.max_output_tokens),
        max_model_len: device.max_model_len,
        // The checkpoint's own rows: a forced id is bounded by the model served, not DeepSeek's.
        vocab_size: architecture.vocab_size,
        markers,
        codec: Arc::clone(&codec),
        end_of_sequence,
        stop_ids,
        cluster,
        metrics: Arc::clone(&metrics),
        seeds: RandomState::new(),
        draws: AtomicU64::new(0),
        // The plan is not installed here (the epoch installs it): the checkpoint's own values.
        vision: crate::device_link::vision_enabled(
            &device.cubins,
            &super::checkpoint_plan(checkpoint, tp4.world_size)?.0,
        ),
        health,
    };
    // The driver splits the `</think>` channel itself, so a format's layer lifts only the calls
    //; DSML is parsed at the router.
    // The checkpoint's stated defaults and the installed profile's thinking recipe (request, then generation_config, then DeepSeek's, D174; the recipe is DeepSeek's profile data, D192;
    // doc 11 S3b).
    let sampling = super::sampling::served(
        Some(checkpoint),
        &sparkflash_model::active_profile().sampling,
    )?;
    let state = crate::serve::served_state(
        Arc::new(driver),
        crate::serve::Served {
            codec,
            descriptor,
            numerics,
            reply: (reply, sparkflash_api::reply::Layer::CallsOnly),
            sampling,
            metrics: Arc::clone(&metrics),
            // A recorded window replays through the host twin; the parse refuses
            // --device-token-dir beside --tp4-device.
            device_tokens: None,
        },
        options,
    )?;
    let bind = options.bind;
    let boot = Instant::now();
    std::thread::Builder::new()
        .name("sparkflash-http".to_owned())
        .spawn(move || {
            // The epoch fires this at its first request wait; it never fires if the epoch failed.
            if readied.recv().is_err() {
                return;
            }
            println!(
                "sparkflash serve: device_timeline phase=ready epoch_ms={} boot_s={:.1}",
                epoch_millis(),
                boot.elapsed().as_secs_f64()
            );
            let code = crate::serve::serve_router(state, bind);
            // The HTTP side is the server: when it ends (a drain, or a bind failure), so does
            // the process, and the workers follow when the control channel closes.
            exit_now(i32::from(code != ExitCode::SUCCESS));
        })
        .map_err(|error| format!("cannot start the HTTP thread: {error}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkflash_engine::encoding::{load_hf_tokenizer, reference_tokenizer_path};
    use std::net::TcpStream;

    #[test]
    fn a_checkpoint_serves_its_own_tokenizer_whatever_its_layout() {
        // S7: no prompt format takes the staged file first; the flag still wins.
        let dir = tempfile::tempdir().expect("a temporary checkpoint");
        let compat = dir.path().join("tokenizer-compat");
        std::fs::create_dir(&compat).expect("the compat directory");
        std::fs::write(compat.join("tokenizer.json"), "{}").expect("the compat tokenizer");
        assert_eq!(
            serve_tokenizer(None, Some(dir.path())),
            Ok(compat.join("tokenizer.json"))
        );
        std::fs::write(dir.path().join("tokenizer.json"), "{}").expect("the own tokenizer");
        assert_eq!(
            serve_tokenizer(None, Some(dir.path())),
            Ok(dir.path().join("tokenizer.json"))
        );
        let flag = PathBuf::from("/models/elsewhere/tokenizer.json");
        assert_eq!(
            serve_tokenizer(Some(flag.clone()), Some(dir.path())),
            Ok(flag)
        );
    }

    #[test]
    fn a_stopped_leader_tells_its_workers_the_epoch_ended() {
        use std::io::Read as _;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let client = TcpStream::connect(listener.local_addr().expect("address")).expect("connect");
        let (mut worker, _) = listener.accept().expect("accept");
        let hub = Tp4ControlHub {
            streams: vec![None, Some(client)],
            world: 2,
            ready: true,
        };
        let mut control = ControlWriters::start(hub).expect("writers");
        // A stopping leader writes End down the socket itself, after every writer thread has
        // stopped and every queue is gone: the worker hears the epoch's end, not a close.
        control.close();
        control.end();
        let mut got = [0u8; 3];
        worker
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("timeout");
        worker.read_exact(&mut got).expect("the worker reads End");
        assert_eq!(&got, b"end");
    }

    #[test]
    fn a_control_frame_the_sockets_cannot_hold_does_not_wait_for_the_worker() {
        use std::io::Read as _;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let client = TcpStream::connect(listener.local_addr().expect("address")).expect("connect");
        let (mut worker, _) = listener.accept().expect("accept");
        let hub = Tp4ControlHub {
            streams: vec![None, Some(client)],
            world: 2,
            ready: true,
        };
        let mut control = ControlWriters::start(hub).expect("writers");
        // Far more than a loopback socket pair buffers while the worker reads nothing (it is
        // still in the tick before), as a long prompt's admission can be.
        let big: Arc<[u8]> = (0..16u32 << 20).map(|i| (i % 251) as u8).collect();
        let end: Arc<[u8]> = Arc::from(&b"end"[..]);
        control.send(1, Arc::clone(&big)).expect("queued");
        control.broadcast(&end).expect("queued");
        assert!(
            control.send(0, Arc::clone(&end)).is_err(),
            "rank 0 has no writer"
        );
        let read = std::thread::spawn(move || {
            let mut got = vec![0u8; big.len() + 3];
            worker
                .read_exact(&mut got)
                .expect("the worker reads both frames");
            assert!(got[..big.len()] == big[..], "the big frame arrives whole");
            assert_eq!(&got[big.len()..], b"end", "and the frames keep their order");
        });
        // Closing writes what is queued before the threads stop.
        control.close();
        read.join().expect("reader");
    }

    #[test]
    fn health_reports_a_failure_and_a_stall_but_never_an_idle_wait() {
        let health = DeviceHealth::new(Duration::from_secs(120));
        let later = Instant::now() + Duration::from_secs(600);
        assert_eq!(health.check(), Ok(()));
        assert_eq!(
            health.stalled(later),
            None,
            "a loop waiting for a request is not stuck"
        );
        health.beat(false);
        assert_eq!(health.stalled(Instant::now()), None);
        let quiet = health
            .stalled(later)
            .expect("ten quiet minutes with work is a stall");
        assert!(quiet > Duration::from_secs(590), "{quiet:?}");
        health.beat(true);
        assert_eq!(health.stalled(later), None);
        health.fail("CUDA error 700");
        health.fail("a later error");
        assert_eq!(
            health.check(),
            Err("the device loop failed: CUDA error 700".to_owned())
        );
    }

    #[test]
    fn the_capacity_is_bounded_by_the_select_table() {
        let options = DeviceServeOptions::from_cli(Some("cubins".into()), None, None, None)
            .unwrap()
            .unwrap();
        assert_eq!(options.positions(), DEVICE_MAX_POSITIONS);
        assert!(
            DeviceServeOptions::from_cli(
                Some("cubins".into()),
                Some(DEFAULT_MAX_MODEL_LEN + 1),
                None,
                None
            )
            .is_err()
        );
        assert!(DeviceServeOptions::from_cli(Some("cubins".into()), Some(0), None, None).is_err());
        for share in [0.0, -0.5, 1.01, f64::NAN] {
            assert!(
                DeviceServeOptions::from_cli(Some("cubins".into()), None, Some(share), None)
                    .is_err(),
                "{share}"
            );
        }
        let options = DeviceServeOptions::from_cli(Some("cubins".into()), None, Some(0.9), None)
            .unwrap()
            .unwrap();
        assert_eq!(options.memory_utilization, Some(0.9));
        assert_eq!(
            DeviceServeOptions::from_cli(None, Some(5), None, None),
            Ok(None)
        );
    }

    #[test]
    fn an_admission_round_trips_its_sampler() {
        let job = DeviceJob {
            prompt: vec![0, 5, 128_821],
            max_tokens: 64,
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.05,
            seed: u64::MAX - 3,
            stop_ids: vec![1],
            images: Vec::new(),
            constraint: None,
            // Every rank feeds the forced ids and joins the scored row's gather, so both travel.
            forced_tokens: vec![11, 12],
            scored: true,
            state_at: None,
            state: None,
        };
        let frame = Tp4ControlFrame::DeviceTick {
            admit: vec![admit_frame(9, &job)],
            cancel: vec![4],
            hold_prefill: true,
        };
        let wire = serde_json::to_vec(&frame).unwrap();
        let Tp4ControlFrame::DeviceTick {
            admit,
            cancel,
            hold_prefill,
        } = serde_json::from_slice(&wire).unwrap()
        else {
            panic!("not a DeviceTick");
        };
        assert_eq!(cancel, vec![4]);
        assert!(hold_prefill);
        let [admit] = <[Tp4DeviceAdmit; 1]>::try_from(admit).unwrap();
        let mut pixels = std::collections::HashMap::new();
        assert_eq!(admitted_job(admit, &mut pixels), Ok((9, job)));
    }

    /// A frame without min_p is the bytes it was before the field (DeepSeek's admissions do not
    /// change), and a frame from before the field admits with min_p 0.
    #[test]
    fn an_admission_without_min_p_is_the_frame_it_was() {
        let mut job = DeviceJob {
            prompt: vec![0, 5],
            max_tokens: 8,
            temperature: 0.7,
            top_p: 0.95,
            top_k: 0,
            min_p: 0.0,
            seed: 1,
            stop_ids: vec![1],
            images: Vec::new(),
            constraint: None,
            forced_tokens: Vec::new(),
            scored: false,
            state_at: None,
            state: None,
        };
        let wire = serde_json::to_string(&admit_frame(3, &job)).unwrap();
        assert!(!wire.contains("min_p"), "{wire}");
        let mut pixels = std::collections::HashMap::new();
        let admit: Tp4DeviceAdmit = serde_json::from_str(&wire).unwrap();
        assert_eq!(admitted_job(admit, &mut pixels), Ok((3, job.clone())));
        job.min_p = 0.1;
        let wire = serde_json::to_string(&admit_frame(3, &job)).unwrap();
        assert!(wire.contains("min_p_bits"), "{wire}");
        let admit: Tp4DeviceAdmit = serde_json::from_str(&wire).unwrap();
        assert_eq!(admitted_job(admit, &mut pixels), Ok((3, job)));
    }

    /// The released tower's placeholder id (V4.1's `image_token_id`).
    const PLACEHOLDER: u32 = 129_264;

    /// A 42 x 84 canvas of the released tower: one token row of two tokens with its newline, so
    /// the span is 1 + (2 + 1) + 1 positions and every one of them holds the placeholder.
    fn image(start: usize) -> VisionImage {
        VisionImage {
            span: ImageSpan {
                start,
                grid: Grid {
                    n_llm_h: 1,
                    n_llm_w: 2,
                    best_height: 42,
                    best_width: 84,
                    line_stride: 3,
                },
                key: [0xa5; 32],
            },
            pixels: vec![7u8; 42 * 84 * 3].into(),
        }
    }

    /// The same canvas in a packed layout (GLM's): no newline position, so four positions, and
    /// the two delimiters hold the model's own ids rather than the placeholder.
    fn packed_image(start: usize, placeholder: u32) -> (VisionImage, [u32; 4]) {
        let image = VisionImage {
            span: ImageSpan {
                start,
                grid: Grid {
                    n_llm_h: 1,
                    n_llm_w: 2,
                    best_height: 42,
                    best_width: 84,
                    line_stride: 2,
                },
                key: [0xa5; 32],
            },
            pixels: vec![7u8; 42 * 84 * 3].into(),
        };
        (image, [400_001, placeholder, placeholder, 400_002])
    }

    #[test]
    fn an_image_admission_round_trips_its_spans_and_takes_its_canvas() {
        let mut prompt = vec![0, 5];
        prompt.extend([PLACEHOLDER; 5]);
        prompt.push(9);
        let job = DeviceJob {
            prompt,
            max_tokens: 8,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: 1,
            stop_ids: vec![1],
            images: vec![image(2)],
            constraint: None,
            forced_tokens: Vec::new(),
            scored: false,
            state_at: None,
            state: None,
        };
        assert_eq!(bad_spans(&job.prompt, &job.images, Some(PLACEHOLDER)), None);
        let wire = serde_json::to_vec(&admit_frame(3, &job)).unwrap();
        let admit: Tp4DeviceAdmit = serde_json::from_slice(&wire).unwrap();
        // The tower rank: its canvas came ahead of the admission.
        let mut pixels = std::collections::HashMap::new();
        pixels.insert((3, 0), Arc::clone(&job.images[0].pixels));
        assert_eq!(
            admitted_job(admit.clone(), &mut pixels),
            Ok((3, job.clone()))
        );
        assert!(pixels.is_empty());
        // Any other rank: the span without the canvas.
        let (_, other) = admitted_job(admit, &mut pixels).unwrap();
        assert_eq!(other.images[0].span, job.images[0].span);
        assert!(other.images[0].pixels.is_empty());
    }

    #[test]
    fn spans_that_are_not_the_routers_are_refused() {
        let mut prompt = vec![0, 5];
        prompt.extend([PLACEHOLDER; 5]);
        prompt.push(9);
        assert!(
            bad_spans(&prompt, &[image(4)], Some(PLACEHOLDER)).is_some(),
            "past the prompt"
        );
        assert!(
            bad_spans(&prompt, &[image(1)], Some(PLACEHOLDER)).is_some(),
            "a text position"
        );
        assert!(
            bad_spans(&prompt, &[], Some(PLACEHOLDER)).is_some(),
            "a stray placeholder"
        );
        let mut short = image(2);
        short.pixels = vec![0u8; 3].into();
        assert!(
            bad_spans(&prompt, &[short], Some(PLACEHOLDER)).is_some(),
            "the canvas size"
        );
        // A grid whose span length is not the grid's own is refused before any position is read.
        let mut straggle = image(2);
        straggle.span.grid.n_llm_h = 2;
        assert!(
            bad_spans(&prompt, &[straggle], Some(PLACEHOLDER)).is_some(),
            "a span that is not its grid's length"
        );
        let mut two = prompt.clone();
        two.extend([PLACEHOLDER; 5]);
        assert_eq!(
            bad_spans(&two, &[image(2), image(8)], Some(PLACEHOLDER)),
            None
        );
        assert!(
            bad_spans(&two, &[image(8), image(2)], Some(PLACEHOLDER)).is_some(),
            "out of order"
        );
    }

    /// A stack whose description names no placeholder takes every id, 0 included, in a prompt
    /// (the base once read the missing id as 0 and refused a generated 0 fed back), and refuses
    /// an image span by name.
    #[test]
    fn a_stack_with_no_placeholder_takes_every_id() {
        assert_eq!(bad_spans(&[0, 5, 0, 129_264], &[], None), None);
        let mut prompt = vec![0, 5];
        prompt.extend([PLACEHOLDER; 5]);
        assert!(bad_spans(&prompt, &[image(2)], None).is_some());
    }

    /// A packed span is admitted with its delimiters in place, and only its interior is read as
    /// the placeholder: that is GLM's layout, and reading it as the released tower's would refuse
    /// every image the model serves.
    #[test]
    fn a_packed_span_keeps_its_delimiters() {
        const GLM_PLACEHOLDER: u32 = 154_854;
        let (packed, span) = packed_image(2, GLM_PLACEHOLDER);
        let mut prompt = vec![0, 5];
        prompt.extend(span);
        prompt.push(9);
        assert_eq!(
            bad_spans(
                &prompt,
                std::slice::from_ref(&packed),
                Some(GLM_PLACEHOLDER)
            ),
            None
        );
        let mut interior = prompt.clone();
        interior[3] = 7;
        assert!(
            bad_spans(
                &interior,
                std::slice::from_ref(&packed),
                Some(GLM_PLACEHOLDER)
            )
            .is_some(),
            "an interior position that is not the placeholder"
        );
        // The released layout is not this span, and this one is not the released tower's.
        assert!(
            bad_spans(&prompt, &[image(2)], Some(GLM_PLACEHOLDER)).is_some(),
            "a packed span is not the released tower's"
        );
    }
    /// The reference tokenizer the device path uses in production.
    fn tokenizer() -> HfTokenizerEncoder {
        load_hf_tokenizer(&reference_tokenizer_path()).expect("the vendored tokenizer parses")
    }

    /// One admitted request with an open reasoning channel and no stop strings.
    fn live() -> (Live, tokio::sync::mpsc::UnboundedReceiver<EngineEvent>) {
        let (events, answers) = tokio::sync::mpsc::unbounded_channel();
        let job = DeviceJob {
            prompt: vec![0],
            max_tokens: 64,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: 0,
            stop_ids: vec![1],
            images: Vec::new(),
            constraint: None,
            forced_tokens: Vec::new(),
            scored: false,
            state_at: None,
            state: None,
        };
        let pending = Pending {
            job,
            logprobs: sparkflash_api::LogprobsRequest::default(),
            reasoning: true,
            skip_special_tokens: true,
            markers: Arc::from([]),
            stop: Vec::new(),
            enqueued_at: Instant::now(),
            events,
        };
        (Live::new(pending), answers)
    }

    /// Prompt text as the tokenizer's ids.
    fn ids(tokenizer: &HfTokenizerEncoder, text: &str) -> Vec<u32> {
        tokenizer
            .tokenizer()
            .encode(text, false)
            .expect("the reference tokenizer encodes")
            .get_ids()
            .to_vec()
    }

    /// The reasoning and content channels a request has sent so far.
    fn drain(answers: &mut tokio::sync::mpsc::UnboundedReceiver<EngineEvent>) -> (String, String) {
        let mut reasoning = String::new();
        let mut content = String::new();
        while let Ok(event) = answers.try_recv() {
            match event {
                EngineEvent::ReasoningDelta(text) => reasoning.push_str(&text),
                EngineEvent::ContentDelta(text) => content.push_str(&text),
                other => panic!("unexpected stream event: {other:?}"),
            }
        }
        (reasoning, content)
    }

    /// DSML's reasoning ids in the reference vocabulary: the format's close is the `</think>`
    /// id the device split on before the format named it (D189).
    fn deepseek_reasoning(tokenizer: &HfTokenizerEncoder) -> ReasoningIds {
        let reasoning = sparkflash_api::reply::Reply::router_default()
            .reasoning_ids(|spelling| tokenizer.tokenizer().token_to_id(spelling))
            .expect("DSML's reasoning close is one token of the reference vocabulary");
        assert_eq!(
            Some(reasoning.close),
            tokenizer.tokenizer().token_to_id("</think>"),
            "the reference tokenizer spells the delimiter"
        );
        assert_eq!(reasoning.close_text, "</think>");
        reasoning
    }

    #[test]
    fn a_real_delimiter_splits_the_reasoning_from_the_content() {
        let tokenizer = tokenizer();
        let reasoning = deepseek_reasoning(&tokenizer);
        let think_end = reasoning.close;
        let (mut live, mut answers) = live();
        let metrics = Metrics::new();
        assert!(live.emit(
            &ids(&tokenizer, "Weigh the options."),
            &tokenizer,
            Some(reasoning),
            &metrics
        ));
        assert!(live.emit(&[think_end], &tokenizer, Some(reasoning), &metrics));
        assert!(live.emit(
            &ids(&tokenizer, "Use the second one."),
            &tokenizer,
            Some(reasoning),
            &metrics
        ));
        let (reasoning, content) = drain(&mut answers);
        assert_eq!(reasoning, "Weigh the options.");
        assert_eq!(content, "Use the second one.");
    }

    #[test]
    fn a_delimiter_quoted_in_inline_code_does_not_close_the_reasoning() {
        let tokenizer = tokenizer();
        let reasoning = deepseek_reasoning(&tokenizer);
        let think_end = reasoning.close;
        let (mut live, mut answers) = live();
        let metrics = Metrics::new();
        assert!(live.emit(
            &ids(&tokenizer, "The model can write `"),
            &tokenizer,
            Some(reasoning),
            &metrics
        ));
        assert!(live.emit(&[think_end], &tokenizer, Some(reasoning), &metrics));
        assert!(live.emit(
            &ids(&tokenizer, "` inside its reasoning. "),
            &tokenizer,
            Some(reasoning),
            &metrics
        ));
        // The real delimiter: the reasoning tail is a space, not a backtick.
        assert!(live.emit(&[think_end], &tokenizer, Some(reasoning), &metrics));
        assert!(live.emit(
            &ids(&tokenizer, "Done."),
            &tokenizer,
            Some(reasoning),
            &metrics
        ));
        let (reasoning, content) = drain(&mut answers);
        assert_eq!(
            reasoning,
            "The model can write `</think>` inside its reasoning. "
        );
        assert_eq!(content, "Done.");
    }

    #[test]
    fn content_that_starts_with_a_backtick_is_still_content() {
        let tokenizer = tokenizer();
        let reasoning = deepseek_reasoning(&tokenizer);
        let think_end = reasoning.close;
        let (mut live, mut answers) = live();
        let metrics = Metrics::new();
        assert!(live.emit(
            &ids(&tokenizer, "Use "),
            &tokenizer,
            Some(reasoning),
            &metrics
        ));
        assert!(live.emit(&[think_end], &tokenizer, Some(reasoning), &metrics));
        assert!(live.emit(
            &ids(&tokenizer, "`cargo test`"),
            &tokenizer,
            Some(reasoning),
            &metrics
        ));
        let (reasoning, content) = drain(&mut answers);
        assert_eq!(reasoning, "Use ");
        assert_eq!(content, "`cargo test`");
    }

    #[test]
    fn the_boot_gate_reads_the_cubin_directory_the_device_flag_names() {
        // A direct `--tp4-device DIR` launch (the world-1 command) need not also export
        // SPARKFLASH_CUBINS. The gate must take the directory from the flag, or the DeepSeek
        // run-time image is judged unloadable and the run refuses before it opens a cubin.
        // SAFETY: this test is the only reader of the variable in this process.
        unsafe { std::env::remove_var(sparkflash_ops::parts::CUBIN_DIR_ENV) };
        let dir = tempfile::tempdir().expect("a temporary checkpoint");
        std::fs::write(
            dir.path().join(crate::serve::CHECKPOINT_CONFIG_NAME),
            include_str!("../../../sparkflash-forward/tests/fixtures/second-shape/config.json"),
        )
        .expect("the second-shape configuration");
        let device = DeviceServeOptions {
            cubins: PathBuf::from("/nonexistent/cubins-w1"),
            max_model_len: DEFAULT_MAX_MODEL_LEN,
            memory_utilization: None,
            evidence_dir: dir.path().join("evidence"),
        };
        assert!(
            device
                .availability()
                .loadable(sparkflash_kernels::images::Image::Deepseek),
            "the flag's directory makes the DeepSeek image loadable without the environment"
        );
        device.boot_check(Some(dir.path()), 1).expect(
            "the second shape's TP1 plan resolves against the cubins the device flag names",
        );
    }

    #[test]
    fn two_delimiters_side_by_side_keep_the_first_as_reasoning() {
        let tokenizer = tokenizer();
        let reasoning = deepseek_reasoning(&tokenizer);
        let think_end = reasoning.close;
        let (mut live, mut answers) = live();
        let metrics = Metrics::new();
        assert!(live.emit(
            &ids(&tokenizer, "Tail "),
            &tokenizer,
            Some(reasoning),
            &metrics
        ));
        assert!(live.emit(&[think_end], &tokenizer, Some(reasoning), &metrics));
        assert!(live.emit(&[think_end], &tokenizer, Some(reasoning), &metrics));
        assert!(live.emit(
            &ids(&tokenizer, "Body"),
            &tokenizer,
            Some(reasoning),
            &metrics
        ));
        let (reasoning, content) = drain(&mut answers);
        assert_eq!(reasoning, "Tail </think>");
        assert_eq!(content, "Body");
    }
}

/// The DeepSeek base's generated conformance checks: one device epoch at world 1, its walk
/// server driven through [`sparkflash_forward::base_walk::BaseWalk`].
#[cfg(all(test, feature = "cuda"))]
mod base_conformance {
    use super::{DeviceServeOptions, Tp4ServeOptions, chain_args, epoch_env};
    use sparkflash_forward::base_walk::{BaseWalk, CODE, layout};
    use sparkflash_forward::device_link::{WalkRequest, install_walk, take_walk};
    use sparkflash_forward::tp4_forward::{VERIFY_ROWS, prefill_chunk, step_wall};
    use sparkflash_model::TpPlan;
    use sparkflash_model::backend::BackendError;
    use sparkflash_ops::tensor_plan::{ArchitectureTensorPlan, Role};
    use sparkflash_runtime::testing::ArmProfile;
    use sparkflash_runtime::{ArmFixture, DraftBudget, Fixture, FormatRule, Limits};
    use std::path::PathBuf;
    use std::sync::OnceLock;
    use std::sync::mpsc::Sender;

    /// The context the fixture's epoch opens: room for the checks' longest prompt and tokens.
    const CONTEXT: usize = 4_096;

    fn fixture_error(error: impl std::fmt::Display) -> BackendError {
        BackendError::new("fixture", error.to_string())
    }

    /// The directory `name` names; unset is a fixture error naming what writes it.
    fn named(name: &str) -> Result<PathBuf, BackendError> {
        match std::env::var_os(name) {
            Some(path) if !path.is_empty() => Ok(PathBuf::from(path)),
            _ => Err(fixture_error(format!(
                "{name} is unset: the DeepSeek base fixture is a synthetic checkpoint and its \
                 staged cubins, which `scripts/second-shape.py run --device` writes \
                 (SPARKFLASH_CONFORMANCE_CHECKPOINT, SPARKFLASH_CONFORMANCE_CUBINS, and \
                 optionally SPARKFLASH_CONFORMANCE_TOKENIZER)"
            ))),
        }
    }

    /// The walk server of the one epoch a process opens: the chain's plan, profile and link are
    /// the process's, so every fixture is a fresh handle on the same epoch.
    fn epoch() -> Result<Sender<WalkRequest>, BackendError> {
        static EPOCH: OnceLock<Result<Sender<WalkRequest>, String>> = OnceLock::new();
        EPOCH
            .get_or_init(|| open_epoch().map_err(|error| error.message().to_owned()))
            .clone()
            .map_err(fixture_error)
    }

    fn open_epoch() -> Result<Sender<WalkRequest>, BackendError> {
        let checkpoint = named("SPARKFLASH_CONFORMANCE_CHECKPOINT")?;
        let cubins = named("SPARKFLASH_CONFORMANCE_CUBINS")?;
        let tokenizer = std::env::var_os("SPARKFLASH_CONFORMANCE_TOKENIZER").map(PathBuf::from);
        let evidence = std::env::temp_dir().join(format!("sf-base-conf-{}", std::process::id()));
        std::fs::create_dir_all(&evidence).map_err(fixture_error)?;
        let device = DeviceServeOptions {
            cubins: cubins.clone(),
            max_model_len: CONTEXT,
            memory_utilization: None,
            evidence_dir: evidence,
        };
        let tp4 = Tp4ServeOptions {
            rank: 0,
            world_size: 1,
            peers: vec![std::net::Ipv4Addr::LOCALHOST.into()],
            base_port: 29_651,
            control_port: 29_751,
            device: None,
        };
        device
            .boot_check(Some(&checkpoint), 1)
            .map_err(fixture_error)?;
        let args = chain_args(&checkpoint, tokenizer, &tp4, &device).map_err(fixture_error)?;
        let cubins = cubins.display().to_string();
        // SAFETY: the checks run one at a time (`--test-threads=1`) and the epoch's thread has
        // not started; a variable the caller set is left as it is.
        unsafe {
            epoch_env(&device);
            for (name, value) in [
                ("SPARKFLASH_HEAD_SCREEN", "0"),
                ("SPARKFLASH_UNPINNED_SECOND_SHAPE", "1"),
                ("SPARKFLASH_LEAN_HEAD", "1"),
                ("SPARK_COMM_REDUCE", "nccl"),
                ("SPARK_COMM_PEERS", "127.0.0.1"),
                ("SPARKFLASH_CUBINS", cubins.as_str()),
            ] {
                if std::env::var_os(name).is_none() {
                    std::env::set_var(name, value);
                }
            }
        }
        let sender = install_walk();
        std::thread::Builder::new()
            .name("deepseek-base-epoch".to_owned())
            .spawn(move || {
                let code = crate::device_chain::run(args.into_iter());
                eprintln!("deepseek base conformance: the epoch ended ({code:?})");
                // Commands still queued fail rather than wait on a server that never starts.
                drop(take_walk());
            })
            .map_err(fixture_error)?;
        Ok(sender)
    }

    /// The DeepSeek base at world 1 on the checkpoint SPARKFLASH_CONFORMANCE_CHECKPOINT names.
    pub struct DeepSeekBase;

    impl ArmFixture for DeepSeekBase {
        type Walk = BaseWalk;

        fn fixture(world: usize) -> Result<Fixture<BaseWalk>, BackendError> {
            if world > 1 {
                return Err(BackendError::new(
                    "group",
                    "the base opens one device epoch a process; its worlds 2 and 4 are \
                     `scripts/second-shape.py run --device --world 2,4`",
                ));
            }
            let walk = BaseWalk::new(epoch()?)?;
            let checkpoint = named("SPARKFLASH_CONFORMANCE_CHECKPOINT")?;
            let architecture = sparkflash_model::Architecture::from_checkpoint_dir(&checkpoint)
                .map_err(fixture_error)?;
            let moe = architecture
                .first_moe()
                .ok_or_else(|| fixture_error("the checkpoint has no routed-expert layer"))?;
            let tp = TpPlan::new(1, 0).map_err(|error| fixture_error(error.detail))?;
            let tensors =
                ArchitectureTensorPlan::served_and_mtp(&architecture, tp).map_err(fixture_error)?;
            let (bytes, floor) = sparkflash_runtime::token_bytes(
                tensors.rank_bytes(),
                tensors.role_bytes(Role::Experts),
                moe.routed_experts,
                moe.active_experts,
            );
            let bulk_rows = walk.description().bulk_rows;
            let fixture = Fixture::new(
                walk,
                format!("the DeepSeek checkpoint at {}", checkpoint.display()),
                bytes,
                floor,
                FormatRule::classes(&architecture.quantization),
                None,
            );
            // Past twice the bulk path's fewest rows, so a split prompt's halves both take it.
            Ok(match bulk_rows {
                0 => fixture,
                rows => fixture.with_long_prompt(2 * rows + 64),
            })
        }

        fn tick_engine() -> bool {
            true
        }
    }

    /// What the base states: its widest prompt pass, the serving lanes' 32 members, the
    /// released plan's DSpark block of 5 drafts (`plan::draft_depth`) in one verify rows step
    /// at the profile's band model, and the chunks a 5,000-row prompt runs in. The profile's
    /// checks read the layout's kind, so its bytes a row are a placeholder for the epoch's.
    fn stated() -> ArmProfile {
        let limits = Limits::new(prefill_chunk(), 1_048_576).with_members(32);
        ArmProfile::new("deepseek", layout(1, 0), limits)
            .with_code(CODE)
            .drafting(5, DraftBudget::OnePass(VERIFY_ROWS))
            .with_wall(step_wall())
            .prompt(limits, 5_000, &[4_096, 904])
    }

    sparkflash_runtime::conformance!(DeepSeekBase, profile: stated(), rounds);
}
