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

//! Shared axum application state.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::device_token::DeviceTokenSource;
use crate::engine::InferenceEngine;
use crate::metrics::Metrics;
use sparkflash_model::{ModelDescriptor, NumericsIdentity, PromptCodec};

/// The default interval between SSE keep-alive comment frames while an engine stream is idle.
///
/// Fifteen seconds is the conventional proxy-idle cadence for a streaming connection; a comment
/// frame keeps the connection open without adding a JSON event or changing the payload.
pub const DEFAULT_SSE_KEEP_ALIVE: Duration = Duration::from_secs(15);

/// Draws the per-choice sampling seeds for a request that named no seed.
///
/// vLLM's contract for an unseeded request is "sample independently, no reproducibility"; the
/// OpenAI API only promises determinism when the caller passes `seed`. The router therefore has
/// to create the randomness itself for unseeded requests: with n > 1 every choice must be a
/// different draw, not n copies of seed 0 (which is what the reference driver would otherwise
/// generate). A source is a trait so tests can pin the exact draws while production uses
/// process entropy.
pub trait ChoiceSeedSource: Send + Sync {
    /// Returns one fresh seed. Successive calls are expected to differ.
    fn next_seed(&self) -> u64;
}

/// The production seed source: OS-seeded entropy, mixed with a monotone draw counter.
///
/// `std::collections::hash_map::RandomState` is seeded from the OS per process and per instance;
/// hashing the draw counter with those random keys yields a u64 that is neither predictable from
/// the process start time nor repeated across draws. No entropy crate is added for this.
#[derive(Debug, Default)]
pub struct RandomChoiceSeeds;

impl ChoiceSeedSource for RandomChoiceSeeds {
    fn next_seed(&self) -> u64 {
        static DRAW: AtomicU64 = AtomicU64::new(0);
        let random = RandomState::new();
        let mut hasher = random.build_hasher();
        hasher.write_u64(DRAW.fetch_add(1, Ordering::Relaxed));
        hasher.write_u128(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |delta| delta.as_nanos()),
        );
        hasher.finish()
    }
}

/// The browser cross-origin policy the router installs.
///
/// vLLM's server mounts a permissive CORS middleware by default (`access-control-allow-origin:
/// *`, every method, `max-age=600`), so a browser client works against the oracle out of the
/// box. SparkFlash matches that default and keeps an operator override: a listed origin set
/// answers only those origins with an echoed `Access-Control-Allow-Origin` and a `Vary: Origin`,
/// and `None` on [`AppState::with_cors`] removes the layer entirely (the pre-CORS wire bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CorsConfig {
    /// `None` allows any origin (vLLM's default, `*`); `Some(list)` allows only those origins.
    allowed_origins: Option<Vec<String>>,
    /// How long a browser may cache one preflight result, in seconds.
    max_age_secs: u64,
}

impl CorsConfig {
    /// vLLM's default: any origin, `max-age=600`.
    #[must_use]
    pub fn any() -> Self {
        Self {
            allowed_origins: None,
            max_age_secs: 600,
        }
    }

    /// Only these origins are allowed; every other origin gets no CORS headers.
    #[must_use]
    pub fn allow_list(origins: Vec<String>) -> Self {
        Self {
            allowed_origins: Some(origins),
            max_age_secs: 600,
        }
    }

    /// Overrides the preflight cache lifetime.
    #[must_use]
    pub fn with_max_age_secs(mut self, seconds: u64) -> Self {
        self.max_age_secs = seconds;
        self
    }

    /// The allowed origin list; `None` means any origin.
    #[must_use]
    pub fn allowed_origins(&self) -> Option<&[String]> {
        self.allowed_origins.as_deref()
    }

    /// The preflight cache lifetime, in seconds.
    #[must_use]
    pub fn max_age_secs(&self) -> u64 {
        self.max_age_secs
    }
}

/// A deterministic seed source for tests: draws `start, start + 1, start + 2, ...`.
#[derive(Debug)]
pub struct SequentialChoiceSeeds {
    next: AtomicU64,
}

impl SequentialChoiceSeeds {
    /// A source whose first draw is `start`.
    #[must_use]
    pub fn starting_at(start: u64) -> Self {
        Self {
            next: AtomicU64::new(start),
        }
    }
}

impl ChoiceSeedSource for SequentialChoiceSeeds {
    fn next_seed(&self) -> u64 {
        self.next.fetch_add(1, Ordering::Relaxed)
    }
}

/// Everything the handlers share.
///
/// The engine is a trait object so the router is decoupled from the model runtime, and
/// the response-id counter plus the optional fixed clock make responses byte-for-byte
/// reproducible in tests.
#[derive(Clone)]
pub struct AppState {
    /// Model runtime.
    pub engine: Arc<dyn InferenceEngine>,
    /// What this process is serving: id, context, output ceiling, vocabulary and capabilities.
    ///
    /// Defaults to the V4.1 descriptor under the engine's own id, so weight-free tests remain
    /// valid; a real serve installs the selected registry entry.
    model: Arc<ModelDescriptor>,
    /// Prometheus exporter.
    pub metrics: Arc<Metrics>,
    /// Process start time.
    pub started: Instant,
    id_seq: Arc<AtomicU64>,
    fixed_time_unix: Option<u64>,
    max_logprobs: usize,
    sse_keep_alive: Option<Duration>,
    /// The prompt codec every route sizes and tokenizes its prompt through (doc 11 P6).
    codec: Arc<dyn PromptCodec>,
    api_key: Option<Arc<str>>,
    cors: Option<CorsConfig>,
    device_token_source: Option<Arc<dyn DeviceTokenSource>>,
    choice_seeds: Arc<dyn ChoiceSeedSource>,
    draining: Arc<AtomicBool>,
    /// Other model ids this server answers to (a client configured for another provider sends its
    /// own name; Claude Code sends its `ANTHROPIC_DEFAULT_*_MODEL` value).
    model_aliases: Vec<String>,
    /// The checkpoint this process actually loaded, when the caller knows it.
    ///
    /// `/v1/models` reports it as `checkpoint`, so a client can tell which weights answered.
    /// Without it the card echoes only the requested model id, which says nothing about the
    /// weights on disk: a finetune served under the base model's id would look identical.
    served_checkpoint: Option<Arc<str>>,
    /// The build serving these weights: the commit `build.rs` embedded, or an operator override.
    build_id: Option<Arc<str>>,
    /// The numerics identity this process claims (docs/NUMERICS.md), for the card.
    numerics: Option<Arc<NumericsIdentity>>,
    /// The advertised knobs with the values this process resolved, for the card's `settings`.
    settings: Arc<[sparkflash_model::settings::Resolved]>,
    /// The format the served model writes its replies in (doc 11 T1). The router parses DSML
    /// itself and only for a DSML reply; every other format is a layer around [Self::engine].
    reply: crate::reply::Reply,
    /// How a request's unnamed sampling members are filled (the request, then generation_config, then DeepSeek's defaults, D174).
    sampling: Arc<sparkflash_model::SamplingPolicy>,
    /// How a video or audio content part is treated (doc 11 V2): refused by name unless
    /// the operator opts out.
    media: crate::media::MediaPolicy,
}

impl AppState {
    /// Builds state around an engine and the checkpoint's prompt codec, with a fresh metric
    /// registry. The router has no prompt path of its own (doc 11 P6): a test that serves no
    /// checkpoint passes [crate::MockCodec].
    #[must_use]
    pub fn new(engine: Arc<dyn InferenceEngine>, codec: Arc<dyn PromptCodec>) -> Self {
        let model = Arc::new(ModelDescriptor::for_id(engine.model_id()));
        Self {
            engine,
            model,
            metrics: Arc::new(Metrics::new()),
            started: Instant::now(),
            id_seq: Arc::new(AtomicU64::new(0)),
            fixed_time_unix: None,
            max_logprobs: crate::server::DEFAULT_MAX_LOGPROBS,
            sse_keep_alive: Some(DEFAULT_SSE_KEEP_ALIVE),
            codec,
            api_key: None,
            cors: Some(CorsConfig::any()),
            device_token_source: None,
            choice_seeds: Arc::new(RandomChoiceSeeds),
            draining: Arc::new(AtomicBool::new(false)),
            model_aliases: Vec::new(),
            served_checkpoint: None,
            build_id: Some(crate::build::id().into()),
            numerics: None,
            settings: Arc::from(Vec::new()),
            reply: crate::reply::Reply::router_default(),
            sampling: Arc::default(),
            media: crate::media::MediaPolicy::REFUSE,
        }
    }

    /// Treats video and audio content parts under `policy` (doc 11 V2): every serve path
    /// installs [crate::media::MediaPolicy::from_env]; the default refuses them.
    #[must_use]
    pub const fn with_media(mut self, policy: crate::media::MediaPolicy) -> Self {
        self.media = policy;
        self
    }

    /// How video and audio content parts are treated.
    #[must_use]
    pub const fn media(&self) -> crate::media::MediaPolicy {
        self.media
    }

    /// Fills a request's unnamed sampling members from `policy`: the served checkpoint's stated
    /// defaults and its card's thinking recipe (doc 11 G2/G3, D174: sampling defaults: request, generation_config, DeepSeek's).
    ///
    /// Every serve path installs the served model's policy here. A state that installs none
    /// serves the defaults every model shares (temperature 1, top_p 1, top_k 0) with no recipe,
    /// which is vLLM's reading of a request with no checkpoint defaults.
    #[must_use]
    pub fn with_sampling(mut self, policy: Arc<sparkflash_model::SamplingPolicy>) -> Self {
        self.sampling = policy;
        self
    }

    /// The sampling policy requests are resolved with.
    #[must_use]
    pub fn sampling(&self) -> &sparkflash_model::SamplingPolicy {
        &self.sampling
    }

    /// Serves `reply`: the engine is read through its format's layer, and the router parses
    /// DSML only when `reply` is DSML. `layer` says what the engine already splits itself.
    ///
    /// Every serve path names its reply here; a state that names none parses DSML at the router,
    /// as DeepSeek's serving always has.
    #[must_use]
    pub fn with_reply(mut self, reply: crate::reply::Reply, layer: crate::reply::Layer) -> Self {
        self.engine = reply.layer(self.engine, layer);
        self.reply = reply;
        self
    }

    /// The format the served model's replies are read in.
    #[must_use]
    pub fn reply(&self) -> crate::reply::Reply {
        self.reply
    }

    /// Records the checkpoint path this process loaded, for the model card.
    ///
    /// `sparkflash serve` passes its `--checkpoint` argument, so a client sees the snapshot that
    /// actually answered beside the model id it requested.
    ///
    /// Every `AppState` a serve command builds must call this: the reference engine, the host
    /// TP=4 path (`run_tp4`) and the device TP=4 path (`serve/device.rs`) each construct their own
    /// state, and a site that forgets reports the released model id for a served finetune
    /// (vLLM parity only on the same weights, D38; the card names the weights that answered, D61). The build identity needs no such call: [Self::new] starts at the
    /// commit `build.rs` embedded, and [Self::with_build_id] only replaces it when an operator
    /// names one.
    #[must_use]
    pub fn with_served_checkpoint(mut self, checkpoint: Option<String>) -> Self {
        self.served_checkpoint = checkpoint.map(Into::into);
        self
    }

    /// The checkpoint path this process loaded, if the caller declared one.
    #[must_use]
    pub fn served_checkpoint(&self) -> Option<&str> {
        self.served_checkpoint.as_deref()
    }

    /// Records an operator-supplied build identifier (a commit sha or image tag), for the card.
    ///
    /// The default is the commit `build.rs` embedded (with `-dirty` when the tree was dirty at
    /// build time). `None` keeps that default rather than clearing it: the environment variable
    /// this overrides is optional, and a serve path must not lose the build identity by naming no
    /// replacement.
    #[must_use]
    pub fn with_build_id(mut self, build_id: Option<String>) -> Self {
        if let Some(build_id) = build_id {
            self.build_id = Some(build_id.into());
        }
        self
    }

    /// The build identifier the card reports: the embedded commit unless an operator overrode it.
    #[must_use]
    pub fn build_id(&self) -> Option<&str> {
        self.build_id.as_deref()
    }

    /// Records the numerics identity this process serves, for the card's `numerics` member.
    ///
    /// Every serve command resolves one ([NumericsIdentity::resolve_process]) and prints its boot
    /// line before it binds, so `/v1/models` says which declared arithmetic answered, or that
    /// none is registered or an override set at boot withdrew the claim.
    #[must_use]
    pub fn with_numerics(mut self, numerics: NumericsIdentity) -> Self {
        self.numerics = Some(Arc::new(numerics));
        self
    }

    /// The numerics identity, if the serve command resolved one.
    #[must_use]
    pub fn numerics(&self) -> Option<&NumericsIdentity> {
        self.numerics.as_deref()
    }

    /// Records the advertised knobs and the values this process resolved.
    ///
    /// `sparkflash serve` passes [sparkflash_model::settings::resolve] of the profile it applied,
    /// so `/v1/models` reports the daemon's own values beside their defaults and their help text
    /// rather than a client's copy of them.
    #[must_use]
    pub fn with_settings(mut self, settings: Vec<sparkflash_model::settings::Resolved>) -> Self {
        self.settings = Arc::from(settings);
        self
    }

    /// The advertised knobs with their resolved values, which is empty when nothing advertised
    /// one: a weight-free test then renders no `settings` member rather than a made-up default.
    #[must_use]
    pub fn settings(&self) -> &[sparkflash_model::settings::Resolved] {
        &self.settings
    }

    /// Adds model ids this server answers to besides its own descriptor id.
    ///
    /// A client configured for another provider sends its own model name (Claude Code sends the
    /// `ANTHROPIC_DEFAULT_*_MODEL` value), so an alias is what lets one server answer it without
    /// an edit on the client. Matching is case-insensitive.
    #[must_use]
    pub fn with_model_aliases<I, S>(mut self, aliases: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.model_aliases = aliases.into_iter().map(Into::into).collect();
        self
    }

    /// The configured model aliases.
    #[must_use]
    pub fn model_aliases(&self) -> &[String] {
        &self.model_aliases
    }

    /// Installs the selected model descriptor.
    ///
    /// The descriptor is what the HTTP surface reports for context, output ceiling, vocabulary
    /// and the model card. The engine still owns what it can actually execute, so capabilities
    /// remain an engine answer.
    #[must_use]
    pub fn with_model_descriptor(mut self, descriptor: Arc<ModelDescriptor>) -> Self {
        self.model = descriptor;
        self
    }

    /// The selected model descriptor.
    #[must_use]
    pub fn descriptor(&self) -> &ModelDescriptor {
        &self.model
    }

    /// Replaces the exporter so the engine driver and the HTTP surface share one registry.
    ///
    /// `sparkflash serve` builds the exporter before the engine driver, because the driver's
    /// request lifecycle is what feeds the scheduler gauges, the generator counter and the
    /// time-to-first-token histogram. Without this the router would export a second, empty
    /// registry and every one of those families would read zero.
    #[must_use]
    pub fn with_metrics(mut self, metrics: Arc<Metrics>) -> Self {
        self.metrics = metrics;
        self
    }

    /// The prompt codec: the checkpoint's template or dialect, its tokenizer and its image front
    /// end.
    #[must_use]
    pub fn codec(&self) -> &Arc<dyn PromptCodec> {
        &self.codec
    }

    /// Pins the `created`/`created_at` timestamp so tests can assert exact bytes.
    #[must_use]
    pub fn with_fixed_time(mut self, unix_seconds: u64) -> Self {
        self.fixed_time_unix = Some(unix_seconds);
        self
    }

    /// Sets the cap on requested logprobs, vLLM's `--max-logprobs`.
    ///
    /// [`usize::MAX`] means "no cap", which is what `sparkflash serve --max-logprobs -1` passes:
    /// vLLM spells unlimited that way too.
    #[must_use]
    pub fn with_max_logprobs(mut self, max_logprobs: usize) -> Self {
        self.max_logprobs = max_logprobs;
        self
    }

    /// The cap on requested logprobs.
    #[must_use]
    pub fn max_logprobs(&self) -> usize {
        self.max_logprobs
    }

    /// Sets the idle SSE keep-alive interval, or turns the comment frames off with None.
    ///
    /// The engine stream is the only source of SSE events, so a long engine pause is a long
    /// client-visible pause; the keep-alive comment fills it without adding a JSON event.
    #[must_use]
    pub fn with_sse_keep_alive(mut self, interval: Option<Duration>) -> Self {
        self.sse_keep_alive = interval;
        self
    }

    /// The idle SSE keep-alive interval, if comment frames are enabled.
    #[must_use]
    pub fn sse_keep_alive(&self) -> Option<Duration> {
        self.sse_keep_alive
    }

    /// Requires a bearer API key on every route except `/health` and `/metrics`.
    ///
    /// `None` is the default and preserves the pre-task-20 behaviour: the server is open. A key
    /// turns on the middleware in [`crate::server::router`], which answers a missing or wrong
    /// `Authorization: Bearer <key>` with the OpenAI 401 envelope.
    #[must_use]
    pub fn with_api_key(mut self, api_key: Option<String>) -> Self {
        self.api_key = api_key.map(Arc::from);
        self
    }

    /// The bearer API key, when one is configured.
    #[must_use]
    pub fn api_key(&self) -> Option<&str> {
        self.api_key.as_deref()
    }

    /// Sets the browser cross-origin policy, or removes the CORS layer with `None`.
    ///
    /// The default is [`CorsConfig::any`], which is what the reference vLLM server serves; `None`
    /// restores the pre-CORS wire surface (no `access-control-*` headers and no preflight answer).
    #[must_use]
    pub fn with_cors(mut self, cors: Option<CorsConfig>) -> Self {
        self.cors = cors;
        self
    }

    /// The browser cross-origin policy, when the layer is enabled.
    #[must_use]
    pub fn cors(&self) -> Option<&CorsConfig> {
        self.cors.as_ref()
    }

    /// Installs the device-chain token source for the S7/S8 serving scaffold.
    ///
    /// The default is `None`: the router then serves every request from the host twin engine,
    /// exactly as before the scaffold. When a source is installed, a plain (non-streaming or
    /// streaming) completion request may be served from a claimed four-rank device token envelope;
    /// an unclaimed envelope, a missing directory or an advanced request falls back to the engine.
    #[must_use]
    pub fn with_device_token_source(mut self, source: Option<Arc<dyn DeviceTokenSource>>) -> Self {
        self.device_token_source = source;
        self
    }

    /// The device-chain token source, when one is configured.
    #[must_use]
    pub fn device_token_source(&self) -> Option<&Arc<dyn DeviceTokenSource>> {
        self.device_token_source.as_ref()
    }

    /// Replaces the seed source for unseeded choices (tests use a deterministic source).
    #[must_use]
    pub fn with_choice_seeds(mut self, choice_seeds: Arc<dyn ChoiceSeedSource>) -> Self {
        self.choice_seeds = choice_seeds;
        self
    }

    /// Resolves one choice's sampling seed.
    ///
    /// The caller's seed is vLLM's per-choice derivation (`seed + i`), which keeps a seeded
    /// request reproducible and makes its choices distinct draws. An **unseeded** request leaves
    /// `EngineRequest::seed` as None when it asks for one choice (the pre-existing byte-compatible
    /// path), and draws a fresh seed for every choice when it asks for more than one: that is the
    /// difference between n independent samples and n copies of one deterministic stream.
    #[must_use]
    pub fn choice_seed(&self, seed: Option<u64>, choice: usize, n: usize) -> Option<u64> {
        match seed {
            Some(seed) => Some(seed.wrapping_add(choice as u64)),
            None if n > 1 => Some(self.choice_seeds.next_seed()),
            None => None,
        }
    }

    /// Marks the server as draining: readiness reports not-ready, requests already admitted
    /// continue to completion.
    pub fn begin_drain(&self) {
        self.draining.store(true, Ordering::SeqCst);
    }

    /// Whether the drain signal has been received.
    #[must_use]
    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::SeqCst)
    }

    /// The selected model id.
    ///
    /// This is the descriptor's id, which [`Self::new`] synchronises with the engine. A caller
    /// that installs a descriptor explicitly makes that descriptor authoritative.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model.id
    }

    /// The engine's cluster telemetry under the served card's id and window: the router, not
    /// the engine, owns what the model is called and how long a sequence it serves (doc 11 S4).
    #[must_use]
    pub fn cluster_stats(&self) -> crate::engine::ClusterStatsSnapshot {
        let mut snapshot = self.engine.cluster_stats();
        snapshot.model.clone_from(&self.model.id);
        snapshot.max_seq_len = self.max_seq_len();
        snapshot
    }

    /// The maximum sequence length this process serves.
    ///
    /// SPARK_MAX_SEQ_LEN still overrides the descriptor's context, but only within that model's
    /// own window.
    #[must_use]
    pub fn max_seq_len(&self) -> usize {
        crate::engine::max_seq_len_for(self.model.context_tokens)
    }

    /// The output-token ceiling this process advertises.
    #[must_use]
    pub fn max_output_tokens(&self) -> usize {
        self.model.max_output_tokens
    }

    /// Next deterministic response id for the given prefix.
    #[must_use]
    pub fn next_id(&self, prefix: &str) -> String {
        format!(
            "{prefix}{:08x}",
            self.id_seq.fetch_add(1, Ordering::Relaxed)
        )
    }

    /// The shared response-id counter.
    ///
    /// A streaming response generator cannot hold an `&AppState` (the body has to be `'static`),
    /// so it takes the counter instead and formats tool-call ids from it the same way [`Self::next_id`]
    /// does.
    #[must_use]
    pub fn id_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.id_seq)
    }

    /// Current Unix timestamp, or the pinned one in tests.
    #[must_use]
    pub fn now_unix(&self) -> u64 {
        self.fixed_time_unix.unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |delta| delta.as_secs())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::MockEngine;

    #[test]
    fn ids_are_monotonic_and_deterministic() {
        let state = AppState::new(Arc::new(MockEngine::new("m")), Arc::new(crate::MockCodec));
        assert_eq!(state.next_id("chatcmpl-dsv41-"), "chatcmpl-dsv41-00000000");
        assert_eq!(state.next_id("chatcmpl-dsv41-"), "chatcmpl-dsv41-00000001");
    }

    #[test]
    fn fixed_time_overrides_the_wall_clock() {
        let state = AppState::new(Arc::new(MockEngine::new("m")), Arc::new(crate::MockCodec))
            .with_fixed_time(1_700_000_000);
        assert_eq!(state.now_unix(), 1_700_000_000);
    }

    #[test]
    fn the_default_descriptor_takes_its_id_from_the_engine() {
        let state = AppState::new(Arc::new(MockEngine::new("m")), Arc::new(crate::MockCodec));
        assert_eq!(state.model_id(), "m");
        assert_eq!(state.descriptor().id, "m");
        assert_eq!(state.descriptor().context_tokens, 1_048_576);
        assert_eq!(state.max_output_tokens(), 393_216);
    }

    #[test]
    fn the_build_identity_defaults_to_the_embedded_commit_and_an_override_replaces_it() {
        let state = AppState::new(Arc::new(MockEngine::new("m")), Arc::new(crate::MockCodec));
        assert_eq!(state.build_id(), Some(crate::build::id().as_str()));
        // The serve paths pass the optional SPARKFLASH_BUILD_ID override; unset is `None`, which
        // must keep the embedded commit rather than clear it.
        let state = AppState::new(Arc::new(MockEngine::new("m")), Arc::new(crate::MockCodec))
            .with_build_id(None);
        assert_eq!(state.build_id(), Some(crate::build::id().as_str()));
        let state = AppState::new(Arc::new(MockEngine::new("m")), Arc::new(crate::MockCodec))
            .with_build_id(Some("operator-build".to_owned()));
        assert_eq!(state.build_id(), Some("operator-build"));
    }

    #[test]
    fn an_installed_descriptor_drives_context_output_and_id() {
        let descriptor = ModelDescriptor {
            id: "tiny-dense".to_owned(),
            family: "dense".to_owned(),
            model_type: "dense".to_owned(),
            label: "Dense".to_owned(),
            weights_id: "tiny-dense".to_owned(),
            context_tokens: 4096,
            max_output_tokens: 1024,
            vocab_size: Some(32_000),
            capabilities: Default::default(),
        };
        let state = AppState::new(Arc::new(MockEngine::new("m")), Arc::new(crate::MockCodec))
            .with_model_descriptor(Arc::new(descriptor));
        assert_eq!(state.model_id(), "tiny-dense");
        assert_eq!(state.max_seq_len(), 4096);
        assert_eq!(state.max_output_tokens(), 1024);
        assert_eq!(state.descriptor().vocab_size, Some(32_000));
    }
}
