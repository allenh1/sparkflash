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

//! The generated arm checks, and the token that says an arm has them.
//!
//! `conformance!` expands to the checks every arm must have, lifted from Qwen's device tests:
//! whole prompt = chunked = token by token, alone = four at once, a continued turn = cold, a
//! rewound turn = cold, TP 1 = TP 2 = TP 4 agree on tokens, and no unrecorded widening. The
//! macro emits them `#[ignore]`d, because they boot the arm's fixture, and a const list of the
//! checks the arm claims. The token is a compile gate: an arm that invokes it is on the
//! conformance path; the list is checkable on a GPU-less host.
//!
//! # The fixture contract
//!
//! An arm supplies [`WalkFixture`]: `fixture(world)` boots a walk the checks can drive with no
//! served server. A CPU arm returns the toy walk it already has. A device arm returns its
//! synthetic checkpoint: GLM and Qwen write their tiny fixture, Inkling uses [`TinySource`],
//! dense reads the path `scripts/dense-synthetic-checkpoint.py` writes. A fixture the host
//! cannot supply is an error whose code is `fixture` and whose message names what is missing;
//! it never silently passes. A world with no group is an error whose code is `group`, which the
//! TP check reports as a named skip.
//!
//! [`TinySource`]: https://docs.rs/sparkflash-model-inkling2
//!
//! Every check in [`ConformanceCheck::ALL`] must be supported by the arm's declared
//! [`crate::walk::WalkCapabilities`]; [`check_claims`] enforces that without booting anything.

use std::any::Any;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use sparkflash_model::architecture::{Quantization, WeightFormat};
use sparkflash_model::backend::{BackendError, StepOutput};

use crate::group::{GroupWire, TickGroup};
use crate::layout::StateKind;
use crate::runtime::{Runtime, RuntimeSlot};
use crate::walk::{Drafter, HeadRow, Pass, PassMask, Residual, Segment, Segments, Walk};

/// One check the generated arm tests cover.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConformanceCheck {
    /// A prompt run whole, in chunks and a token at a time keeps the same history and answers
    /// the same tokens.
    WholePromptEqualsChunked,
    /// One request alone and four in one walk answer the same tokens.
    AloneEqualsFour,
    /// A continued turn's history and tokens equal a cold turn's.
    ContinuedEqualsCold,
    /// A rewound turn's history and tokens equal a cold turn's.
    RewoundEqualsCold,
    /// TP 1, TP 2 and TP 4 answer the same tokens; a world whose group the host cannot build
    /// is a named skip.
    TpWithinExactness,
    /// No format widened without a record, and bytes per token within the floor.
    NoUnrecordedWidening,
    /// A drafting arm answers the same tokens with and without a draft, including when the
    /// draft is rejected.
    DraftedEqualsPlain,
}

impl ConformanceCheck {
    /// Every check `conformance!` emits, in the order it emits them.
    pub const ALL: [Self; 7] = [
        Self::WholePromptEqualsChunked,
        Self::AloneEqualsFour,
        Self::ContinuedEqualsCold,
        Self::RewoundEqualsCold,
        Self::TpWithinExactness,
        Self::NoUnrecordedWidening,
        Self::DraftedEqualsPlain,
    ];

    /// The name the list and a failure print.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::WholePromptEqualsChunked => "whole prompt = chunked = token by token",
            Self::AloneEqualsFour => "alone = four at once",
            Self::ContinuedEqualsCold => "continued turn = cold",
            Self::RewoundEqualsCold => "rewound turn = cold",
            Self::TpWithinExactness => "TP 1 = TP 2 = TP 4 agree on tokens",
            Self::NoUnrecordedWidening => "no unrecorded widening",
            Self::DraftedEqualsPlain => "drafted = plain",
        }
    }
}

/// Every generated check, including the one only a drafting arm can claim.
pub const CONFORMANCE_CHECKS: &[ConformanceCheck] = &ConformanceCheck::ALL;

/// The checks an arm without a drafter claims: every check but [`ConformanceCheck::DraftedEqualsPlain`].
const NON_DRAFTING_CHECKS: [ConformanceCheck; 6] = [
    ConformanceCheck::WholePromptEqualsChunked,
    ConformanceCheck::AloneEqualsFour,
    ConformanceCheck::ContinuedEqualsCold,
    ConformanceCheck::RewoundEqualsCold,
    ConformanceCheck::TpWithinExactness,
    ConformanceCheck::NoUnrecordedWidening,
];

/// The checks `W` claims: every one, plus drafted-equals-plain when the arm declares a drafter.
///
/// This is the const the `conformance!` macro publishes, so a dense-style arm does not fail a
/// check it has no drafter to run, and a drafting arm cannot leave the check out.
#[must_use]
pub const fn checks_for<W: Walk + ?Sized>() -> &'static [ConformanceCheck] {
    if W::Drafter::PRESENT {
        CONFORMANCE_CHECKS
    } else {
        &NON_DRAFTING_CHECKS
    }
}

/// Whether an arm's declared capabilities can support every check it claims.
///
/// This reads [`Walk::CAPABILITIES`] only: no device, no fixture, no instance.
///
/// # Errors
/// A check the arm claims but its walk cannot take, naming the missing capability.
pub fn check_claims<W: Walk>(claims: &[ConformanceCheck]) -> Result<(), String> {
    let caps = W::CAPABILITIES;
    for &check in claims {
        let supported = match check {
            ConformanceCheck::WholePromptEqualsChunked => caps.passes.contains(PassMask::BULK),
            ConformanceCheck::AloneEqualsFour => caps.segments == Segments::Many,
            ConformanceCheck::ContinuedEqualsCold | ConformanceCheck::RewoundEqualsCold => {
                caps.state != StateKind::None
            }
            ConformanceCheck::TpWithinExactness | ConformanceCheck::NoUnrecordedWidening => true,
            ConformanceCheck::DraftedEqualsPlain => W::Drafter::PRESENT,
        };
        if !supported {
            return Err(format!(
                "{} claims {:?}, which its walk does not declare",
                std::any::type_name::<W>(),
                check
            ));
        }
    }
    Ok(())
}

/// One stored-format class the fixture states, and the arithmetic the walk runs it in.
///
/// A class whose arithmetic differs from its stored format must carry a record; the check
/// refuses an unrecorded widening. The names are the ledger's, not a dtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FormatRule {
    /// The format the checkpoint stores the class in.
    pub stored: &'static str,
    /// The format the walk multiplies it in.
    pub arithmetic: &'static str,
    /// Where a widening is recorded, or `None` when the two formats are equal.
    pub record: Option<&'static str>,
}

impl FormatRule {
    /// A class kept in its stored format.
    #[must_use]
    pub const fn stored(format: &'static str) -> Self {
        Self {
            stored: format,
            arithmetic: format,
            record: None,
        }
    }

    /// A class a checkpoint stores in `format`, kept in that format. The name is the ledger's.
    #[must_use]
    pub const fn of(format: WeightFormat) -> Self {
        Self::stored(match format {
            WeightFormat::Bf16 => "BF16",
            WeightFormat::F32 => "F32",
            WeightFormat::Fp8Tile { .. } => "FP8 E4M3",
            WeightFormat::MxFp8 { .. } => "MX FP8",
            WeightFormat::MxFp8Row { .. } => "MX FP8, row-scaled",
            WeightFormat::NvFp4 { .. } => "NVFP4",
            WeightFormat::MxFp4 { .. } => "MXFP4",
        })
    }

    /// The two classes a checkpoint's quantization states, its dense projections and its
    /// experts, each kept in its stored format: the `formats` of a fixture whose walk widens
    /// nothing.
    #[must_use]
    pub fn classes(quantization: &Quantization) -> Vec<Self> {
        vec![
            Self::of(quantization.dense_format),
            Self::of(quantization.expert_format),
        ]
    }
}

/// The stored bytes a token pass reads at one rank and the floor under them, from the rank's
/// tensor plan: `rank_bytes` in all, `expert_bytes` of them the routed experts'. The floor is
/// every weight that is not an expert's, which a token reads whatever it routes; the pass adds
/// the `top_k` of `experts` experts a row picks. These are [`Fixture::new`]'s two byte counts
/// for a mixture of experts.
#[must_use]
pub fn token_bytes(
    rank_bytes: u128,
    expert_bytes: u128,
    experts: usize,
    top_k: usize,
) -> (u64, u64) {
    let total = u64::try_from(rank_bytes).unwrap_or(u64::MAX);
    let expert = u64::try_from(expert_bytes).unwrap_or(u64::MAX);
    let floor = total.saturating_sub(expert);
    let share = if experts == 0 {
        0
    } else {
        expert.saturating_mul(top_k as u64) / experts as u64
    };
    (floor.saturating_add(share), floor)
}

/// What an arm's fixture is, values the checks read without opening it.
pub struct Fixture<W: Walk> {
    /// The walk the checks drive.
    pub walk: W,
    /// Where the walk came from, printed in the gate's report.
    pub source: String,
    /// The bytes of stored weight a token pass reads in this fixture.
    pub bytes_per_token: u64,
    /// The stored-bytes floor the fixture's plan states for a token pass.
    pub floor_bytes_per_token: u64,
    /// Every stored-format class the fixture's plan carries.
    pub formats: Vec<FormatRule>,
    /// Files, sources or a device handle the walk borrows from, kept alive beside it.
    pub keep: Option<Box<dyn Any>>,
    /// The tick group rank 0's walk steps with, when the fixture is a group's ([`local_group`]):
    /// the checks then drive it as the group's rank 0.
    pub group: Option<TickGroup>,
}

impl<W: Walk> Fixture<W> {
    /// A fixture of `walk` from `source`, with the token-pass bytes and format classes.
    #[must_use]
    pub fn new(
        walk: W,
        source: impl Into<String>,
        bytes_per_token: u64,
        floor_bytes_per_token: u64,
        formats: Vec<FormatRule>,
        keep: Option<Box<dyn Any>>,
    ) -> Self {
        Self {
            walk,
            source: source.into(),
            bytes_per_token,
            floor_bytes_per_token,
            formats,
            keep,
            group: None,
        }
    }

    /// The same fixture as rank 0 of `group`, the tick group its peers mirror.
    #[must_use]
    pub fn in_group(mut self, group: TickGroup) -> Self {
        self.group = Some(group);
        self
    }
}

/// How long a rank of a [`local_group`] has to open its walk and join rank 0.
const LOCAL_GROUP_WAIT: Duration = Duration::from_secs(300);

/// A tensor-parallel group of `world` ranks in this one process, for an arm's
/// [`WalkFixture::fixture`] at TP 2 and TP 4.
///
/// `open(rank)` opens rank `rank`'s walk over the arm's in-process collective; every rank runs
/// it at once, rank 0 on the calling thread and each worker on a thread of its own. The workers
/// mirror rank 0's frames over one lane with the arm's wire, through a control hub on a loopback
/// port, exactly as a served group's workers do over the network, and end when rank 0's group
/// is dropped. Answers rank 0's walk, the group it steps with and the workers to keep alive
/// (the fixture's `keep`).
///
/// # Errors
/// A rank that does not open (its error, by rank), or a control channel that does not form.
pub fn local_group<W, O, G>(
    world: usize,
    open: O,
    wire: G,
) -> Result<(W, TickGroup, Box<dyn Any>), BackendError>
where
    W: Walk,
    O: Fn(usize) -> Result<W, BackendError> + Send + Sync + 'static,
    G: Fn() -> Box<dyn GroupWire> + Send + Sync + 'static,
{
    use std::sync::mpsc;

    use sparkflash_comm::control::{Tp4ControlHub, Tp4ControlWorker};

    // Only a world the group cannot have is code `group`, which the TP check reports as a named
    // skip; a rank that fails to open or join is a failure of the check, never a skip.
    if world < 2 {
        return Err(BackendError::new(
            "group",
            format!("a local group has two ranks or more, not {world}"),
        ));
    }
    let failed = |what: String| BackendError::new("conformance", what);
    let listener = std::net::TcpListener::bind("127.0.0.1:0")
        .map_err(|error| failed(format!("a loopback control port: {error}")))?;
    let address = listener
        .local_addr()
        .map_err(|error| failed(format!("the control port's address: {error}")))?;
    let open = Arc::new(open);
    let wire = Arc::new(wire);
    // Every rank's failure, whether it never joined or its mirror ended early: a check that sees
    // rank 0's step fail reads them back from the kept [LocalGroup].
    let errors: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let reported = |errors: &Arc<Mutex<Vec<String>>>| -> String {
        errors
            .lock()
            .map(|errors| errors.join("; "))
            .unwrap_or_default()
    };
    let mut workers = Vec::with_capacity(world - 1);
    for rank in 1..world {
        let (open, wire, errors) = (Arc::clone(&open), Arc::clone(&wire), Arc::clone(&errors));
        let worker = std::thread::Builder::new()
            .name(format!("local-rank-{rank}"))
            .spawn(move || {
                let fail = |error: String| {
                    if let Ok(mut errors) = errors.lock() {
                        errors.push(format!("rank {rank}: {error}"));
                    }
                };
                let walk = match open(rank) {
                    Ok(walk) => walk,
                    Err(error) => return fail(error.to_string()),
                };
                let runtime = match Runtime::new(walk, 0) {
                    Ok(runtime) => runtime,
                    Err(error) => return fail(error.to_string()),
                };
                let rank_id = u32::try_from(rank).unwrap_or(u32::MAX);
                let mut control =
                    match Tp4ControlWorker::connect(address, rank_id, world, LOCAL_GROUP_WAIT) {
                        Ok(control) => control,
                        Err(error) => return fail(error.to_string()),
                    };
                if let Err(error) = control.handshake() {
                    return fail(error.to_string());
                }
                let wire = wire();
                // The mirror ends when rank 0's group closes the control channel. An error here
                // is this rank leaving the group, and its message is what explains rank 0's
                // step, whose channel has then closed.
                if let Err(error) = crate::mirror_tick_lanes(&mut control, &runtime, &*wire, 1) {
                    fail(error);
                }
            })
            .map_err(|error| failed(format!("rank {rank}'s thread: {error}")))?;
        workers.push(worker);
    }
    let with_workers = |error: String| {
        let detail = reported(&errors);
        if detail.is_empty() {
            failed(error)
        } else {
            failed(format!("{error}; {detail}"))
        }
    };
    // The hub starts in a thread of its own so a rank that fails before it joins ends the wait
    // here rather than at the wait's ceiling: the rank's message arrives while the hub still
    // accepts, and the hub's own timeout closes the thread.
    let (ready, hub) = mpsc::channel();
    let hub_thread = std::thread::Builder::new()
        .name("local-group-hub".to_owned())
        .spawn(move || {
            let _ = ready.send(Tp4ControlHub::start_with_listener(
                listener,
                world,
                LOCAL_GROUP_WAIT,
            ));
        })
        .map_err(|error| failed(format!("the control hub's thread: {error}")))?;
    let hub = loop {
        match hub.try_recv() {
            Ok(started) => break started,
            Err(mpsc::TryRecvError::Disconnected) => {
                return Err(with_workers("the control hub's thread ended".to_owned()));
            }
            Err(mpsc::TryRecvError::Empty) => {
                let detail = reported(&errors);
                if !detail.is_empty() {
                    // The worker's thread is left to its own timeout; the listener closes when
                    // it ends, and no group was formed.
                    drop(hub_thread);
                    return Err(failed(detail));
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        }
    };
    let _ = hub_thread.join();
    // The hub starts before rank 0 opens: a rank-0 failure then drops a live hub, whose
    // channel closes the workers' handshakes at once instead of at the wait's ceiling.
    let hub = hub.map_err(|error| with_workers(format!("the control hub: {error}")))?;
    let walk = match open(0) {
        Ok(walk) => walk,
        Err(error) => {
            drop(hub);
            for worker in workers {
                let _ = worker.join();
            }
            return Err(with_workers(format!("rank 0: {error}")));
        }
    };
    let group = TickGroup::new(Arc::new(Mutex::new(hub)), wire());
    Ok((
        walk,
        group,
        Box::new(LocalGroup {
            _workers: workers,
            errors,
        }),
    ))
}

/// The workers of a [`local_group`], and what they reported: kept alive by the fixture's
/// `keep`, and read by a check whose rank-0 step failed on the closed channel.
pub struct LocalGroup {
    /// The rank threads' handles. They end on their own when rank 0's group closes the control
    /// channel; dropping a handle detaches it.
    _workers: Vec<std::thread::JoinHandle<()>>,
    errors: Arc<Mutex<Vec<String>>>,
}

impl LocalGroup {
    /// What the group's ranks reported, when one ended the group early: the message that
    /// explains a rank-0 step the closed control channel made fail.
    #[must_use]
    pub fn failure(&self) -> Option<String> {
        self.errors
            .lock()
            .ok()
            .map(|errors| errors.join("; "))
            .filter(|detail| !detail.is_empty())
    }
}

/// The fixture contract: the arm supplies a walk the generated checks can boot with no server.
///
/// A fixture the host cannot supply is [`BackendError`] with code `fixture` and a message that
/// names what it needs. A fixture that exists only in a group is code `group`; the TP check
/// reports that as a named skip rather than a pass.
pub trait WalkFixture: Walk {
    /// Boots the arm at `world` ranks and returns the walk with what its checks need.
    ///
    /// # Errors
    /// Code `fixture` when the arm's fixture is not present on this host; code `group` when the
    /// fixture needs ranks this host does not have.
    fn fixture(world: usize) -> Result<Fixture<Self>, BackendError>
    where
        Self: Sized;

    /// Whether the generated checks drive this arm through the tick engine
    /// ([`crate::TickEngine`]) instead of the runtime's own prompt loop.
    ///
    /// An arm that serves on the tick engine says so here, so its generated checks drive the
    /// path it serves on. The checks that drive the runtime's own prompt loop instead leave the
    /// default.
    fn tick_engine() -> bool {
        false
    }
}

/// What the generated checks boot: a walk and its fixture.
///
/// Every [`WalkFixture`] walk is one. A crate whose walk is a type it does not own (an arm on the
/// runtime's [`crate::PlanWalk`], or a family on a host it plugs into) states its fixture on a
/// marker of its own instead, since it cannot implement [`WalkFixture`] for a foreign walk.
pub trait ArmFixture {
    /// The walk the checks drive.
    type Walk: Walk;

    /// As [`WalkFixture::fixture`].
    ///
    /// # Errors
    /// As [`WalkFixture::fixture`].
    fn fixture(world: usize) -> Result<Fixture<Self::Walk>, BackendError>;

    /// As [`WalkFixture::tick_engine`].
    fn tick_engine() -> bool;
}

impl<W: WalkFixture> ArmFixture for W {
    type Walk = W;

    fn fixture(world: usize) -> Result<Fixture<W>, BackendError> {
        <W as WalkFixture>::fixture(world)
    }

    fn tick_engine() -> bool {
        <W as WalkFixture>::tick_engine()
    }
}

/// The answer one generated check gives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckOutcome {
    /// The check ran and held.
    Passed,
    /// The check could not run on this host, for the named reason.
    Skipped(String),
}

/// Runs one generated check.
///
/// Every check boots the arm's [`WalkFixture`]. `drafted = plain` needs no device when the arm's
/// fixture is a CPU walk: it drives the same prompt through the runtime's drafted step and
/// through a plain token loop, and requires the same tokens, rejected draft included.
///
/// The macro emits a test for every check, so a check the arm does not claim — drafted-equals-plain
/// on a walk with no drafter — reports [CheckOutcome::Skipped] without touching a device.
///
/// # Errors
/// The arm's fixture is missing (code `fixture`), or a check ran and the arm disagreed.
pub fn run_check<A: ArmFixture>(check: ConformanceCheck) -> Result<CheckOutcome, BackendError> {
    if check == ConformanceCheck::DraftedEqualsPlain
        && !<<A::Walk as Walk>::Drafter as Drafter<A::Walk>>::PRESENT
    {
        return Ok(CheckOutcome::Skipped(
            "the arm declares no drafter".to_owned(),
        ));
    }
    check_claims::<A::Walk>(&[check]).map_err(|why| BackendError::new("conformance", why))?;
    match check {
        ConformanceCheck::WholePromptEqualsChunked => whole_prompt_equals_chunked::<A>(),
        ConformanceCheck::AloneEqualsFour => alone_equals_four::<A>(),
        ConformanceCheck::ContinuedEqualsCold => continued_equals_cold::<A>(),
        ConformanceCheck::RewoundEqualsCold => rewound_equals_cold::<A>(),
        ConformanceCheck::TpWithinExactness => tp_within_exactness::<A>(),
        ConformanceCheck::NoUnrecordedWidening => no_unrecorded_widening::<A>(),
        ConformanceCheck::DraftedEqualsPlain => drafted_equals_plain::<A>(),
    }
}

/// Runs one check, prints its outcome in the gate's line format, and panics on a failure.
///
/// The generated tests call this, so `onboard-gate.sh` can report per check pass, fail, skip or
/// needs-fixture from the test output instead of treating an `#[ignore]`d test as a pass.
pub fn run_generated<A: ArmFixture>(check: ConformanceCheck) {
    let name = check.name();
    match run_check::<A>(check) {
        Ok(CheckOutcome::Passed) => {
            println!("conformance: {name}: PASS");
        }
        Ok(CheckOutcome::Skipped(reason)) => {
            println!("conformance: {name}: SKIP: {reason}");
        }
        Err(error) if error.code() == "fixture" => {
            println!("conformance: {name}: NEEDS-FIXTURE: {}", error.message());
            panic!("conformance: {name} needs a fixture: {}", error.message());
        }
        Err(error) => {
            println!("conformance: {name}: FAIL: {}", error.message());
            panic!("conformance: {name} failed: {}", error.message());
        }
    }
}

/// How many tokens a check compares.
const CONFORMANCE_TOKENS: usize = 5;

/// The prompt the checks start from.
const CONFORMANCE_PROMPT: [u32; 7] = [7, 9, 11, 13, 15, 17, 19];

/// A second prompt, for the four-at-once check.
const CONFORMANCE_OTHER: [u32; 7] = [23, 29, 31, 37, 41, 43, 47];

/// A third and fourth prompt, for the four-at-once check.
const CONFORMANCE_THIRD: [u32; 7] = [3, 5, 11, 17, 23, 29, 31];

/// A fourth prompt, for the four-at-once check.
const CONFORMANCE_FOURTH: [u32; 7] = [2, 3, 5, 7, 11, 13, 17];

/// The token run a prompt is fed in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PromptMode {
    /// One bulk pass over every prompt row.
    Whole,
    /// Two bulk passes split in the middle.
    Chunked,
    /// One token row a pass.
    Token,
}

/// Whole prompt = chunked = token by token, with the same greedy tokens after the prompt.
fn whole_prompt_equals_chunked<A: ArmFixture>() -> Result<CheckOutcome, BackendError> {
    let fixture = A::fixture(1)?;
    let whole = direct_run(&fixture.walk, &CONFORMANCE_PROMPT, PromptMode::Whole)?;
    let chunked = direct_run(&fixture.walk, &CONFORMANCE_PROMPT, PromptMode::Chunked)?;
    let token = direct_run(&fixture.walk, &CONFORMANCE_PROMPT, PromptMode::Token)?;
    if whole != chunked {
        return Err(disagreement(
            "whole prompt = chunked",
            &whole,
            &chunked,
            &fixture.source,
        ));
    }
    if whole != token {
        return Err(disagreement(
            "chunked = token by token",
            &whole,
            &token,
            &fixture.source,
        ));
    }
    // An arm that serves on the tick engine runs the prompt through it too: the engine's own
    // chunk choices must leave the same tokens the arm's direct chunks do.
    if A::tick_engine() {
        let engine = engine_run(A::fixture(1)?.walk, &CONFORMANCE_PROMPT, CONFORMANCE_TOKENS)?;
        if whole != engine {
            return Err(disagreement(
                "the tick engine = the whole prompt",
                &whole,
                &engine,
                &fixture.source,
            ));
        }
    }
    println!(
        "conformance: whole prompt = chunked = token by token: {} tokens over {}",
        whole.len(),
        fixture.source
    );
    Ok(CheckOutcome::Passed)
}

/// One request alone and four in one runtime answer the same tokens.
fn alone_equals_four<A: ArmFixture>() -> Result<CheckOutcome, BackendError> {
    let fixture = A::fixture(1)?;
    let prompts = [
        CONFORMANCE_PROMPT,
        CONFORMANCE_OTHER,
        CONFORMANCE_THIRD,
        CONFORMANCE_FOURTH,
    ];
    let (alone, together) = if A::tick_engine() {
        let mut alone = Vec::with_capacity(prompts.len());
        for prompt in &prompts {
            alone.push(engine_run(A::fixture(1)?.walk, prompt, CONFORMANCE_TOKENS)?);
        }
        let together = engine_four(fixture.walk, &prompts, CONFORMANCE_TOKENS)?;
        (alone, together)
    } else {
        let runtime = Runtime::new(fixture.walk, 0)?;
        let mut alone = Vec::with_capacity(prompts.len());
        for prompt in &prompts {
            alone.push(runtime_run(&runtime, prompt, CONFORMANCE_TOKENS)?);
        }
        let together = runtime_four(&runtime, &prompts, CONFORMANCE_TOKENS)?;
        (alone, together)
    };
    for (index, (single, four)) in alone.iter().zip(&together).enumerate() {
        if single != four {
            return Err(disagreement(
                &format!("alone = four at once (member {index})"),
                single,
                four,
                &fixture.source,
            ));
        }
    }
    println!(
        "conformance: alone = four at once: four members agree over {}",
        fixture.source
    );
    Ok(CheckOutcome::Passed)
}

/// A continued turn's tokens equal a cold turn's.
fn continued_equals_cold<A: ArmFixture>() -> Result<CheckOutcome, BackendError> {
    let fixture = A::fixture(1)?;
    let (cold, continued) = if A::tick_engine() {
        let cold = engine_run(A::fixture(1)?.walk, &CONFORMANCE_PROMPT, CONFORMANCE_TOKENS)?;
        let mut engine = crate::TickEngine::new(A::fixture(1)?.walk, 1)?;
        let prefix = CONFORMANCE_PROMPT[..4].to_vec();
        let (id, _) = engine_turn(&mut engine, &prefix)?;
        engine.finish(id);
        let (id, first) = engine_turn(&mut engine, &CONFORMANCE_PROMPT)?;
        if engine.history(id) != Some(CONFORMANCE_PROMPT.as_slice()) {
            return Err(BackendError::new(
                "conformance",
                format!(
                    "continued turn = cold: the tick engine kept {:?}, not the prompt",
                    engine.history(id)
                ),
            ));
        }
        let continued = engine_decode(&mut engine, id, first, CONFORMANCE_TOKENS)?;
        (cold, continued)
    } else {
        let runtime = Runtime::new(fixture.walk, 0)?;
        let cold = runtime_run(&runtime, &CONFORMANCE_PROMPT, CONFORMANCE_TOKENS)?;
        let mut slot = runtime.open_slot()?;
        let prefix = CONFORMANCE_PROMPT[..4].to_vec();
        runtime.prefill_slot(&mut slot, &prefix)?;
        let first = runtime.prefill_slot(&mut slot, &CONFORMANCE_PROMPT)?;
        if slot.history() != CONFORMANCE_PROMPT {
            return Err(BackendError::new(
                "conformance",
                format!(
                    "continued turn = cold: the runtime kept {:?}, not the prompt",
                    slot.history()
                ),
            ));
        }
        let continued = decode_slot(&runtime, slot, first, CONFORMANCE_TOKENS)?;
        (cold, continued)
    };
    if cold != continued {
        return Err(disagreement(
            "continued turn = cold",
            &cold,
            &continued,
            &fixture.source,
        ));
    }
    println!(
        "conformance: continued turn = cold: {} tokens over {}",
        cold.len(),
        fixture.source
    );
    Ok(CheckOutcome::Passed)
}

/// A rewound turn's tokens equal a cold turn's.
fn rewound_equals_cold<A: ArmFixture>() -> Result<CheckOutcome, BackendError> {
    let fixture = A::fixture(1)?;
    let changed = [7, 9, 11, 13, 15, 17, 23];
    let (cold, rewound) = if A::tick_engine() {
        let cold = engine_run(A::fixture(1)?.walk, &changed, CONFORMANCE_TOKENS)?;
        let mut engine = crate::TickEngine::new(A::fixture(1)?.walk, 1)?;
        let mut first_turn = CONFORMANCE_PROMPT;
        *first_turn.last_mut().expect("a prompt") = 29;
        let (id, _) = engine_turn(&mut engine, &first_turn)?;
        engine.finish(id);
        let (id, first) = engine_turn(&mut engine, &changed)?;
        if engine.history(id) != Some(changed.as_slice()) {
            return Err(BackendError::new(
                "conformance",
                format!(
                    "rewound turn = cold: the tick engine kept {:?}, not the changed prompt",
                    engine.history(id)
                ),
            ));
        }
        let rewound = engine_decode(&mut engine, id, first, CONFORMANCE_TOKENS)?;
        (cold, rewound)
    } else {
        let runtime = Runtime::new(fixture.walk, 0)?;
        let cold = runtime_run(&runtime, &changed, CONFORMANCE_TOKENS)?;
        let mut slot = runtime.open_slot()?;
        let mut first_turn = CONFORMANCE_PROMPT;
        *first_turn.last_mut().expect("a prompt") = 29;
        runtime.prefill_slot(&mut slot, &first_turn)?;
        let first = runtime.prefill_slot(&mut slot, &changed)?;
        if slot.history() != changed {
            return Err(BackendError::new(
                "conformance",
                format!(
                    "rewound turn = cold: the runtime kept {:?}, not the changed prompt",
                    slot.history()
                ),
            ));
        }
        let rewound = decode_slot(&runtime, slot, first, CONFORMANCE_TOKENS)?;
        (cold, rewound)
    };
    if cold != rewound {
        return Err(disagreement(
            "rewound turn = cold",
            &cold,
            &rewound,
            &fixture.source,
        ));
    }
    println!(
        "conformance: rewound turn = cold: {} tokens over {}",
        cold.len(),
        fixture.source
    );
    Ok(CheckOutcome::Passed)
}

/// TP 1 = TP 2 = TP 4, or a named skip when the host has no group.
fn tp_within_exactness<A: ArmFixture>() -> Result<CheckOutcome, BackendError> {
    let one = A::fixture(1)?;
    let baseline = if A::tick_engine() {
        engine_run(one.walk, &CONFORMANCE_PROMPT, CONFORMANCE_TOKENS)?
    } else {
        let runtime = Runtime::new(one.walk, 0)?;
        runtime_run(&runtime, &CONFORMANCE_PROMPT, CONFORMANCE_TOKENS)?
    };
    let mut compared = vec![1usize];
    for world in [2usize, 4] {
        let fixture = match A::fixture(world) {
            Ok(fixture) => fixture,
            Err(error) if error.code() == "group" => {
                let agreed = if compared.len() > 1 {
                    format!("world(s) {compared:?} agree; ")
                } else {
                    String::new()
                };
                return Ok(CheckOutcome::Skipped(format!(
                    "{agreed}TP {world}: {}",
                    error.message()
                )));
            }
            Err(error) => return Err(error),
        };
        let Fixture {
            walk, group, keep, ..
        } = fixture;
        let run = if A::tick_engine() {
            group_run(walk, group, &CONFORMANCE_PROMPT, CONFORMANCE_TOKENS)
        } else if group.is_some() {
            drop(keep);
            return Err(BackendError::new(
                "conformance",
                format!(
                    "TP {world}: a group's fixture steps on the tick engine; {} says it does not",
                    std::any::type_name::<A::Walk>()
                ),
            ));
        } else {
            let runtime = Runtime::new(walk, 0)?;
            runtime_run(&runtime, &CONFORMANCE_PROMPT, CONFORMANCE_TOKENS)
        };
        let tokens = match run {
            Ok(tokens) => tokens,
            Err(error) => {
                // A rank that left the group fails rank 0's step through the closed channel; its
                // own message is what says why.
                let detail = keep
                    .as_ref()
                    .and_then(|keep| keep.downcast_ref::<LocalGroup>())
                    .and_then(LocalGroup::failure);
                drop(keep);
                return Err(match detail {
                    Some(detail) => {
                        BackendError::new(error.code(), format!("{}; {detail}", error.message()))
                    }
                    None => error,
                });
            }
        };
        // The workers end once rank 0's engine and group are gone.
        drop(keep);
        if tokens != baseline {
            return Err(disagreement(
                &format!("TP 1 = TP {world}"),
                &baseline,
                &tokens,
                &fixture.source,
            ));
        }
        compared.push(world);
    }
    let distinct = baseline
        .iter()
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    println!(
        "conformance: TP within exactness: world(s) {compared:?} agree on {} tokens ({distinct} distinct)",
        baseline.len()
    );
    Ok(CheckOutcome::Passed)
}

/// No stored format widened without a record, and the token pass reads at least its floor.
fn no_unrecorded_widening<A: ArmFixture>() -> Result<CheckOutcome, BackendError> {
    let fixture = A::fixture(1)?;
    let stored = <A::Walk as Walk>::CAPABILITIES.compute.stored;
    if !stored.runs() {
        return Err(BackendError::new(
            "conformance",
            format!(
                "no unrecorded widening: {} declares stored-format arithmetic {stored}",
                std::any::type_name::<A::Walk>()
            ),
        ));
    }
    for rule in &fixture.formats {
        if rule.stored != rule.arithmetic && rule.record.is_none() {
            return Err(BackendError::new(
                "conformance",
                format!(
                    "no unrecorded widening: {} runs {} as {} with no record",
                    std::any::type_name::<A::Walk>(),
                    rule.stored,
                    rule.arithmetic
                ),
            ));
        }
    }
    if fixture.floor_bytes_per_token == 0 {
        return Err(BackendError::new(
            "conformance",
            format!(
                "no unrecorded widening: {}'s fixture states no bytes-per-token floor",
                std::any::type_name::<A::Walk>()
            ),
        ));
    }
    if fixture.bytes_per_token < fixture.floor_bytes_per_token {
        return Err(BackendError::new(
            "conformance",
            format!(
                "no unrecorded widening: a token reads {} bytes, under the {} floor, for {}",
                fixture.bytes_per_token, fixture.floor_bytes_per_token, fixture.source
            ),
        ));
    }
    println!(
        "conformance: no unrecorded widening: {} classes, {} B/token against a {} B floor over {}",
        fixture.formats.len(),
        fixture.bytes_per_token,
        fixture.floor_bytes_per_token,
        fixture.source
    );
    Ok(CheckOutcome::Passed)
}

/// The drafted-equals-plain check over the arm's fixture.
///
/// The drafted side is [`Runtime`]'s step: a prompt, then a fed token a step. The plain side is
/// a second fixture driven a row at a time through [`Walk::walk`] and [`Walk::head`]. The two
/// token runs must be equal, which is the property a rejected draft can break.
fn drafted_equals_plain<A: ArmFixture>() -> Result<CheckOutcome, BackendError> {
    let drafted = A::fixture(1)?;
    if !drafted.walk.drafter().drafts() {
        return Ok(CheckOutcome::Skipped(
            "the arm's drafter is configured off".to_owned(),
        ));
    }
    let plain = A::fixture(1)?;
    let expected = plain_run(&plain.walk, &CONFORMANCE_PROMPT, CONFORMANCE_TOKENS)?;
    let actual = if A::tick_engine() {
        engine_run(drafted.walk, &CONFORMANCE_PROMPT, CONFORMANCE_TOKENS)?
    } else {
        let runtime = Runtime::new(drafted.walk, 0)?;
        runtime_run(&runtime, &CONFORMANCE_PROMPT, CONFORMANCE_TOKENS)?
    };
    if actual != expected {
        return Err(disagreement(
            "drafted = plain",
            &expected,
            &actual,
            &drafted.source,
        ));
    }
    println!(
        "conformance: drafted = plain: {} tokens over {}",
        actual.len(),
        drafted.source
    );
    Ok(CheckOutcome::Passed)
}

/// `tokens` greedy tokens on rank 0 of a group's fixture, through the tick engine: the bit
/// record's group run.
pub(crate) fn group_tokens<W: Walk>(
    walk: W,
    group: Option<TickGroup>,
    prompt: &[u32],
    tokens: usize,
) -> Result<Vec<Option<u32>>, BackendError> {
    group_run(walk, group, prompt, tokens)
}

/// The four conformance prompts stepped together on a fresh fixture, as the arm serves them:
/// the bit record's four-at-once run.
pub(crate) fn four_tokens<A: ArmFixture>(
    tokens: usize,
) -> Result<Vec<Vec<Option<u32>>>, BackendError> {
    let prompts = [
        CONFORMANCE_PROMPT,
        CONFORMANCE_OTHER,
        CONFORMANCE_THIRD,
        CONFORMANCE_FOURTH,
    ];
    let walk = A::fixture(1)?.walk;
    if A::tick_engine() {
        engine_four(walk, &prompts, tokens)
    } else {
        runtime_four(&Runtime::new(walk, 0)?, &prompts, tokens)
    }
}

/// `prompt` and `tokens` greedy tokens on a fresh fixture through the runtime's step, drafted
/// when the arm drafts: the bit record's drafted run.
pub(crate) fn drafted_tokens<A: ArmFixture>(
    prompt: &[u32],
    tokens: usize,
) -> Result<Vec<Option<u32>>, BackendError> {
    let walk = A::fixture(1)?.walk;
    if A::tick_engine() {
        engine_run(walk, prompt, tokens)
    } else {
        runtime_run(&Runtime::new(walk, 0)?, prompt, tokens)
    }
}

/// A failure that names the two token runs.
fn disagreement(
    what: &str,
    left: &[Option<u32>],
    right: &[Option<u32>],
    source: &str,
) -> BackendError {
    BackendError::new(
        "conformance",
        format!("{what} failed over {source}: left {left:?}, right {right:?}"),
    )
}

/// The plain token run: a prompt in `mode`, then a token row a step, headed directly.
fn direct_run<W: Walk>(
    walk: &W,
    prompt: &[u32],
    mode: PromptMode,
) -> Result<Vec<Option<u32>>, BackendError> {
    let mut seq = walk.open()?;
    let mut hidden = match mode {
        PromptMode::Whole => walk.walk(
            &mut [Segment::new(&mut seq, prompt)],
            Pass::bulk(prompt.len()).with_prompt_end(0),
        )?,
        PromptMode::Chunked => {
            let middle = (prompt.len() / 2).max(1).min(prompt.len());
            let (head, tail) = prompt.split_at(middle);
            let mut hidden = walk.walk(
                &mut [Segment::new(&mut seq, head)],
                Pass::bulk(head.len()).with_prompt_end(tail.len()),
            )?;
            if !tail.is_empty() {
                hidden = walk.walk(
                    &mut [Segment::new(&mut seq, tail)],
                    Pass::bulk(tail.len()).with_prompt_end(0),
                )?;
            }
            hidden
        }
        PromptMode::Token => {
            let mut hidden = None;
            for token in prompt {
                hidden = Some(walk.walk(
                    &mut [Segment::new(&mut seq, std::slice::from_ref(token))],
                    Pass::token_rows(),
                )?);
            }
            hidden.ok_or_else(|| {
                BackendError::new("conformance", "an empty prompt leaves no row to head")
            })?
        }
    };
    let row = hidden.rows().saturating_sub(1);
    let step = head_one(walk, &mut seq, &mut hidden, row, None, prompt)?;
    let mut run = vec![step.next_token];
    let mut token = step.next_token;
    while run.len() < CONFORMANCE_TOKENS {
        let Some(fed) = token else {
            break;
        };
        let mut hidden = walk.walk(
            &mut [Segment::new(&mut seq, std::slice::from_ref(&fed))],
            Pass::token_rows(),
        )?;
        let step = head_one(walk, &mut seq, &mut hidden, 0, Some(fed), &[])?;
        token = step.next_token;
        run.push(token);
    }
    Ok(run)
}

/// The plain token run on a second walk, for the drafted comparison.
fn plain_run<W: Walk>(
    walk: &W,
    prompt: &[u32],
    tokens: usize,
) -> Result<Vec<Option<u32>>, BackendError> {
    let mut seq = walk.open()?;
    let mut hidden = walk.walk(
        &mut [Segment::new(&mut seq, prompt)],
        Pass::bulk(prompt.len()).with_prompt_end(0),
    )?;
    let row = hidden.rows().saturating_sub(1);
    let step = head_one(walk, &mut seq, &mut hidden, row, None, prompt)?;
    let mut run = vec![step.next_token];
    let mut token = step.next_token;
    while run.len() < tokens {
        let Some(fed) = token else {
            break;
        };
        let mut hidden = walk.walk(
            &mut [Segment::new(&mut seq, std::slice::from_ref(&fed))],
            Pass::token_rows(),
        )?;
        let step = head_one(walk, &mut seq, &mut hidden, 0, Some(fed), &[])?;
        token = step.next_token;
        run.push(token);
    }
    Ok(run)
}

/// One head row, for a plain run.
fn head_one<W: Walk>(
    walk: &W,
    seq: &mut W::Seq,
    hidden: &mut W::Hidden,
    row: usize,
    token: Option<u32>,
    prompt: &[u32],
) -> Result<StepOutput, BackendError> {
    let mut rows = [match token {
        Some(token) => HeadRow::token(seq, row, token),
        None => HeadRow::prompt(seq, row, prompt),
    }];
    let mut steps = walk.head(hidden, &mut rows)?;
    steps
        .pop()
        .ok_or_else(|| BackendError::new("conformance", "the head answered no step"))
}

/// One prompt through the runtime, then `tokens` greedy tokens.
fn runtime_run<W: Walk>(
    runtime: &Runtime<W>,
    prompt: &[u32],
    tokens: usize,
) -> Result<Vec<Option<u32>>, BackendError> {
    let mut slot = runtime.open_slot()?;
    let first = runtime.prefill_slot(&mut slot, prompt)?;
    decode_slot(runtime, slot, first, tokens)
}

/// `tokens` greedy tokens from an already prompted slot.
fn decode_slot<W: Walk>(
    runtime: &Runtime<W>,
    slot: RuntimeSlot<W>,
    first: StepOutput,
    tokens: usize,
) -> Result<Vec<Option<u32>>, BackendError> {
    let mut run = vec![first.next_token];
    let mut member = [(slot, first.next_token.unwrap_or_default())];
    while run.len() < tokens {
        // A prompt whose first token ends the reply is not stepped again with a made-up token:
        // the run stops where [plain_run] stops.
        let Some(token) = run.last().copied().flatten() else {
            break;
        };
        member[0].1 = token;
        let steps = runtime.step_slots(&mut member)?;
        let next = steps.first().and_then(|step| step.next_token);
        run.push(next);
    }
    Ok(run)
}

/// Four prompts prompted one after another, then stepped together, one token a round.
fn runtime_four<W: Walk>(
    runtime: &Runtime<W>,
    prompts: &[[u32; 7]],
    tokens: usize,
) -> Result<Vec<Vec<Option<u32>>>, BackendError> {
    let mut members = Vec::with_capacity(prompts.len());
    let mut runs: Vec<Vec<Option<u32>>> = vec![Vec::new(); prompts.len()];
    for (index, prompt) in prompts.iter().enumerate() {
        let mut slot = runtime.open_slot()?;
        let first = runtime.prefill_slot(&mut slot, prompt)?;
        runs[index].push(first.next_token);
        members.push((slot, first.next_token.unwrap_or_default()));
    }
    while runs.iter().any(|run| run.len() < tokens) {
        // A member that ended its reply keeps its run as it is; the others keep stepping.
        if runs
            .iter()
            .all(|run| run.last().copied().flatten().is_none())
        {
            break;
        }
        for (member, run) in members.iter_mut().zip(&runs) {
            if let Some(token) = run.last().copied().flatten() {
                member.1 = token;
            }
        }
        let steps = runtime.step_slots(&mut members)?;
        for (run, step) in runs.iter_mut().zip(&steps) {
            if run.len() < tokens && run.last().copied().flatten().is_some() {
                run.push(step.next_token);
            }
        }
    }
    Ok(runs)
}

/// One prompt through the tick engine, then `tokens` greedy tokens. The engine's own protocol:
/// admit, tick until the first step, then feed each step's token and tick until its answer.
fn engine_run<W: Walk>(
    walk: W,
    prompt: &[u32],
    tokens: usize,
) -> Result<Vec<Option<u32>>, BackendError> {
    group_run(walk, None, prompt, tokens)
}

/// [`engine_run`] on rank 0 of `group`, when the fixture is a group's.
fn group_run<W: Walk>(
    walk: W,
    group: Option<TickGroup>,
    prompt: &[u32],
    tokens: usize,
) -> Result<Vec<Option<u32>>, BackendError> {
    let mut engine = crate::TickEngine::new(walk, 1)?;
    if let Some(group) = group {
        engine = engine.with_group(group);
    }
    let (id, first) = engine_turn(&mut engine, prompt)?;
    engine_decode(&mut engine, id, first, tokens)
}

/// A prompt admitted to an engine, ticked until its first step.
fn engine_turn<W: Walk>(
    engine: &mut crate::TickEngine<W>,
    prompt: &[u32],
) -> Result<(crate::RequestId, StepOutput), BackendError> {
    let id = engine.admit(prompt, &[], sparkflash_model::backend::Sampling::default())?;
    loop {
        for event in engine.tick()? {
            match event {
                crate::TickEvent::Prompt { id: got, step } if got == id => return Ok((id, step)),
                crate::TickEvent::Failed { id: got, error } if got == id => return Err(error),
                _ => {}
            }
        }
        if !engine.busy() {
            return Err(BackendError::new(
                "conformance",
                "the tick engine stopped before the prompt's first step",
            ));
        }
    }
}

/// `tokens` greedy tokens from a request whose prompt is in.
fn engine_decode<W: Walk>(
    engine: &mut crate::TickEngine<W>,
    id: crate::RequestId,
    first: StepOutput,
    tokens: usize,
) -> Result<Vec<Option<u32>>, BackendError> {
    let mut run = vec![first.next_token];
    let mut token = first.next_token;
    while run.len() < tokens {
        let Some(fed) = token else {
            break;
        };
        engine.feed(id, fed)?;
        let mut answered = None;
        loop {
            for event in engine.tick()? {
                match event {
                    crate::TickEvent::Decode { id: got, steps } if got == id => {
                        answered = Some(steps);
                    }
                    crate::TickEvent::Failed { id: got, error } if got == id => return Err(error),
                    _ => {}
                }
            }
            if answered.is_some() {
                break;
            }
            if !engine.busy() {
                return Err(BackendError::new(
                    "conformance",
                    "the tick engine stopped before the decode's answer",
                ));
            }
        }
        let steps = answered.unwrap_or_default();
        if steps.is_empty() {
            return Err(BackendError::new(
                "conformance",
                "the tick engine answered a fed row with no step",
            ));
        }
        // The engine appends every held answer's token to the lane before it returns the run, so
        // the next row is the run's last token: every step reaches the token sequence, and only
        // the last is fed back. Feeding the first would duplicate a row the arm already holds.
        token = steps.last().and_then(|step| step.next_token);
        for step in steps {
            if run.len() == tokens {
                break;
            }
            run.push(step.next_token);
        }
    }
    Ok(run)
}

/// Four prompts prompted one after another, then stepped together, one token a round, through
/// the tick engine.
fn engine_four<W: Walk>(
    walk: W,
    prompts: &[[u32; 7]],
    tokens: usize,
) -> Result<Vec<Vec<Option<u32>>>, BackendError> {
    let mut engine = crate::TickEngine::new(walk, prompts.len().max(1))?;
    let mut ids = Vec::with_capacity(prompts.len());
    for prompt in prompts {
        ids.push(engine.admit(prompt, &[], sparkflash_model::backend::Sampling::default())?);
    }
    let mut first: Vec<Option<StepOutput>> = vec![None; prompts.len()];
    while first.iter().any(Option::is_none) {
        for event in engine.tick()? {
            match event {
                crate::TickEvent::Prompt { id, step } => {
                    let index = ids.iter().position(|other| *other == id).ok_or_else(|| {
                        BackendError::new("conformance", "an unknown prompt finished")
                    })?;
                    first[index] = Some(step);
                }
                crate::TickEvent::Failed { error, .. } => return Err(error),
                _ => {}
            }
        }
        if !engine.busy() && first.iter().any(Option::is_none) {
            return Err(BackendError::new(
                "conformance",
                "the tick engine stopped before every prompt's first step",
            ));
        }
    }
    let mut runs: Vec<Vec<Option<u32>>> = vec![Vec::new(); prompts.len()];
    for (index, step) in first.iter().enumerate() {
        runs[index].push(step.as_ref().and_then(|step| step.next_token));
    }
    while runs.iter().any(|run| run.len() < tokens) {
        let mut fed = 0;
        for (index, id) in ids.iter().enumerate() {
            if runs[index].len() >= tokens {
                continue;
            }
            let Some(token) = runs[index].last().copied().flatten() else {
                continue;
            };
            engine.feed(*id, token)?;
            fed += 1;
        }
        if fed == 0 {
            break;
        }
        let mut answered = 0;
        while answered < fed {
            for event in engine.tick()? {
                match event {
                    crate::TickEvent::Decode { id, steps } => {
                        let index = ids.iter().position(|other| *other == id).ok_or_else(|| {
                            BackendError::new("conformance", "an unknown decode answered")
                        })?;
                        if steps.is_empty() {
                            return Err(BackendError::new(
                                "conformance",
                                "the tick engine answered a fed row with no step",
                            ));
                        }
                        // Every step of the run reaches the member's token sequence; the next
                        // feed takes the last one, where the engine's history ends.
                        for step in steps {
                            if runs[index].len() == tokens {
                                break;
                            }
                            runs[index].push(step.next_token);
                        }
                        answered += 1;
                    }
                    crate::TickEvent::Failed { error, .. } => return Err(error),
                    _ => {}
                }
            }
            if !engine.busy() && answered < fed {
                return Err(BackendError::new(
                    "conformance",
                    "the tick engine stopped before every decode's answer",
                ));
            }
        }
    }
    Ok(runs)
}

/// Emit the generated conformance checks for `Arm`: an `#[ignore]`d test a check, and the
/// const list [`check_claims`] can read on a CPU-only host.
///
/// The invocation is the compile gate. The module it creates is called `conformance`, so one
/// arm crate invokes it once, in a test module. The arm must implement [`WalkFixture`] beside
/// the invocation.
///
/// ```ignore
/// sparkflash_runtime::conformance!(MyWalk);
/// ```
///
/// An arm that serves on the tick engine also states its [`ArmProfile`]: its ledger name, its
/// layout, its limits, its budget rule, its wall and the chunks its prompts run in. The second
/// form emits a `profile` module of CPU tests from it: the declared compute rows against the
/// arm's ledger entry, the tick engine's config, and every stated prompt's chunks. The third
/// form is a drafting arm's and adds a `rounds` module: the budget against the verify width,
/// the joint round, the speculative round and the runtime's own rounds. None of them boots a
/// fixture, so they run with the crate's other tests.
///
/// ```ignore
/// sparkflash_runtime::conformance!(MyWalk, profile: my_profile());
/// sparkflash_runtime::conformance!(MyWalk, profile: my_profile(), rounds);
/// ```
///
/// [`ArmProfile`]: crate::testing::ArmProfile
#[macro_export]
macro_rules! conformance {
    (@profile $arm:ty, $profile:expr, $rounds:expr) => {
        /// The arm's stated profile against the runtime, with no device.
        pub mod profile {
            use super::*;

            #[test]
            fn the_declared_compute_rows_are_the_arm_ledger_rows() {
                $crate::testing::check_compute_rows::<<$arm as $crate::ArmFixture>::Walk>(&$profile);
            }

            #[test]
            fn the_generated_checks_drive_the_tick_engine() {
                $crate::testing::check_serving_path::<$arm>(&$profile, $rounds);
            }

            #[test]
            fn the_runtime_ledger_states_every_row_the_walk_declares() {
                $crate::testing::check_ledger::<<$arm as $crate::ArmFixture>::Walk>(&$profile);
            }

            #[test]
            fn the_tick_config_is_the_arms_profile() {
                $crate::testing::check_tick_config(&$profile, $rounds);
            }

            #[test]
            fn the_stated_prompts_run_in_the_stated_chunks() {
                $crate::testing::check_prompt_chunks(&$profile);
            }

            #[test]
            fn a_prompt_that_fits_runs_whole() {
                $crate::testing::check_whole_prompts(&$profile);
            }
        }
    };
    ($arm:ty, profile: $profile:expr) => {
        $crate::conformance!($arm);
        $crate::conformance!(@profile $arm, $profile, false);
    };
    ($arm:ty, profile: $profile:expr, rounds) => {
        $crate::conformance!($arm);
        $crate::conformance!(@profile $arm, $profile, true);

        /// The rounds the runtime runs at the arm's verify width, budget and wall.
        pub mod rounds {
            use super::*;

            #[test]
            fn the_verify_budget_fits_the_verify_width() {
                $crate::testing::check_budget(&$profile);
            }

            #[test]
            fn the_tick_engine_keeps_the_arms_joint_round() {
                $crate::testing::check_joint_round(&$profile);
            }

            #[test]
            fn a_speculative_round_keeps_its_accepted_rows_only() {
                $crate::testing::check_speculative_round(&$profile);
            }

            #[test]
            fn a_lone_member_verifies_its_own_depth_in_one_pass() {
                $crate::testing::check_lone_round(&$profile);
            }

            #[test]
            fn the_members_share_one_verify_pass() {
                $crate::testing::check_shared_round(&$profile);
            }

            #[test]
            fn with_joint_off_each_lane_walks_alone() {
                $crate::testing::check_lone_rounds_with_joint_off(&$profile);
            }
        }
    };
    ($arm:ty) => {
        /// The generated checks and the list this arm claims.
        pub mod conformance {
            use super::*;

            /// The arm this module's checks were generated for.
            pub const ARM: &str = stringify!($arm);

            /// The checks the arm claims; checkable without a device.
            pub const CHECKS: &[$crate::ConformanceCheck] = $crate::checks_for::<<$arm as $crate::ArmFixture>::Walk>();

            #[test]
            fn the_arm_claims_every_generated_check() {
                $crate::check_claims::<<$arm as $crate::ArmFixture>::Walk>(CHECKS).unwrap_or_else(|why| panic!("{}: {why}", ARM));
            }

            #[test]
            #[ignore = "boots the arm's fixture; run scripts/onboard-gate.sh <arm>"]
            fn whole_prompt_equals_chunked() {
                $crate::run_generated::<$arm>($crate::ConformanceCheck::WholePromptEqualsChunked);
            }

            #[test]
            #[ignore = "boots the arm's fixture; run scripts/onboard-gate.sh <arm>"]
            fn alone_equals_four() {
                $crate::run_generated::<$arm>($crate::ConformanceCheck::AloneEqualsFour);
            }

            #[test]
            #[ignore = "boots the arm's fixture; run scripts/onboard-gate.sh <arm>"]
            fn continued_equals_cold() {
                $crate::run_generated::<$arm>($crate::ConformanceCheck::ContinuedEqualsCold);
            }

            #[test]
            #[ignore = "boots the arm's fixture; run scripts/onboard-gate.sh <arm>"]
            fn rewound_equals_cold() {
                $crate::run_generated::<$arm>($crate::ConformanceCheck::RewoundEqualsCold);
            }

            #[test]
            #[ignore = "boots the arm's fixture; run scripts/onboard-gate.sh <arm>"]
            fn tp_one_two_four() {
                $crate::run_generated::<$arm>($crate::ConformanceCheck::TpWithinExactness);
            }

            #[test]
            #[ignore = "boots the arm's fixture; set SPARKFLASH_BITS_RECORD=<dir>"]
            fn bits_equal_the_record() {
                match $crate::record::check_record::<$arm>(ARM) {
                    Ok(report) => println!("record: {}: {report}", ARM),
                    Err(error) => panic!("record: {}: {}", ARM, error.message()),
                }
            }

            #[test]
            #[ignore = "boots the arm's fixture; run scripts/onboard-gate.sh <arm>"]
            fn no_unrecorded_widening() {
                $crate::run_generated::<$arm>($crate::ConformanceCheck::NoUnrecordedWidening);
            }

            #[test]
            #[ignore = "boots the arm's fixture; run scripts/onboard-gate.sh <arm>"]
            fn drafted_equals_plain() {
                $crate::run_generated::<$arm>($crate::ConformanceCheck::DraftedEqualsPlain);
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::walk::Hidden;

    /// A CPU walk whose generated checks go through the tick engine, the path dense serves on.
    ///
    /// It drafts: the model's token is the last row's plus one, so a round's accepted run is the
    /// plain run and returns it in one reply. The token depends on the row it is fed, not on the
    /// row count, which is what makes the run's tokens the check: feeding a stale token draws a
    /// different chain and every later token differs, while a duplicate row alone would not.
    struct TickToy {
        layout: crate::StateLayout,
        limits: crate::Limits,
        drafter: TickDrafter,
    }

    impl TickToy {
        fn new() -> Self {
            const MEMBERS: usize = 8;
            Self {
                layout: crate::StateLayout::new(Vec::new()),
                limits: crate::Limits::new(32, 64).with_members(MEMBERS),
                drafter: TickDrafter { members: MEMBERS },
            }
        }
    }

    #[derive(Default)]
    struct TickSeq {
        rows: Vec<u32>,
        pending: std::collections::VecDeque<(u32, StepOutput)>,
    }

    impl crate::LaneState for TickSeq {
        fn position(&self) -> usize {
            self.rows.len()
        }

        fn checkpoint(&mut self, _at: usize) -> Result<(), BackendError> {
            Ok(())
        }

        fn rewind(&mut self, to: usize) -> Result<(), BackendError> {
            self.rows.truncate(to);
            self.pending.clear();
            Ok(())
        }

        fn room(&self, _positions: usize, _reset: bool) -> bool {
            true
        }
    }

    /// The model's own pick after `token`: the plain path's next token.
    fn pick(token: u32) -> u32 {
        token.wrapping_add(1)
    }

    struct TickDrafter {
        members: usize,
    }

    impl Walk for TickToy {
        type Seq = TickSeq;
        type Hidden = Hidden;
        type Drafter = TickDrafter;
        type Vision = crate::NoVision;

        const CAPABILITIES: crate::WalkCapabilities =
            crate::WalkCapabilities::all(StateKind::Positional);

        fn layout(&self) -> &crate::StateLayout {
            &self.layout
        }

        fn open(&self) -> Result<Self::Seq, BackendError> {
            Ok(TickSeq::default())
        }

        fn limits(&self) -> crate::Limits {
            self.limits
        }

        fn drafter(&self) -> &Self::Drafter {
            &self.drafter
        }

        fn set_sampling(
            &self,
            _seq: &mut Self::Seq,
            _sampling: sparkflash_model::backend::Sampling,
        ) {
        }

        fn walk(
            &self,
            segments: &mut [Segment<'_, Self::Seq>],
            mut pass: Pass<'_>,
        ) -> Result<Hidden, BackendError> {
            let mut rows = 0;
            for segment in segments {
                segment.seq.rows.extend_from_slice(segment.rows);
                rows += segment.rows.len();
            }
            let hidden = Hidden::new(rows);
            if let Some(hook) = pass.hook.take() {
                hook.after_layers(&hidden)?;
            }
            Ok(hidden)
        }

        fn head(
            &self,
            _hidden: &mut Hidden,
            rows: &mut [HeadRow<'_, Self::Seq>],
        ) -> Result<Vec<StepOutput>, BackendError> {
            Ok(rows
                .iter_mut()
                .map(|row| {
                    let token = match &row.input {
                        crate::HeadInput::Verify { rows, row: index } => {
                            pick(rows.get(*index).copied().unwrap_or_default())
                        }
                        crate::HeadInput::Prompt(_) | crate::HeadInput::Token(_) => {
                            row.seq.rows.last().copied().map_or(0, pick)
                        }
                    };
                    StepOutput {
                        logits: Vec::new(),
                        next_token: Some(token),
                        draft: Vec::new(),
                    }
                })
                .collect())
        }
    }

    /// The toy's draft source: the model's own pick after the anchor, then a deliberately wrong
    /// one, so a round keeps the anchor and the first draft and stops at the second.
    impl Drafter<TickToy> for TickDrafter {
        const PRESENT: bool = true;
        type Rows = ();

        fn wall(&self) -> &dyn crate::StepWall {
            struct Wall;
            impl crate::StepWall for Wall {
                fn ms(&self, _seqs: usize, _rows: usize) -> f64 {
                    1.0
                }
            }
            static WALL: Wall = Wall;
            &WALL
        }

        fn open_round(&self, seq: &mut TickSeq, token: u32) -> Result<crate::Draft, BackendError> {
            if let Some((front, _)) = seq.pending.front()
                && *front == token
            {
                let (_, step) = seq.pending.pop_front().expect("the front was read");
                return Ok(crate::Draft::Held(step));
            }
            let drafts = vec![pick(token), token.wrapping_add(7)];
            Ok(crate::Draft::Chain {
                confidence: vec![0.9, 0.8],
                drafts,
            })
        }

        fn verify(
            &self,
            walk: &TickToy,
            segments: &mut [Segment<'_, TickSeq>],
            _depths: &[usize],
        ) -> Result<Vec<Self::Rows>, BackendError> {
            let rows: usize = segments.iter().map(|segment| segment.rows.len()).sum();
            walk.walk(
                segments,
                Pass::verify(rows, crate::OutputConstraint::new(&[], rows)),
            )?;
            Ok(vec![(); segments.len()])
        }

        fn settle(
            &self,
            seq: &mut TickSeq,
            chunk: &[u32],
            _rows: Self::Rows,
        ) -> Result<StepOutput, BackendError> {
            let base = seq.rows.len().saturating_sub(chunk.len());
            let picks: Vec<u32> = chunk.iter().copied().map(pick).collect();
            let kept = sparkflash_model::verdict(chunk, &picks);
            seq.rows.truncate(base + kept);
            for (index, &token) in chunk.iter().enumerate().take(kept).skip(1) {
                seq.pending.push_back((
                    token,
                    StepOutput {
                        logits: Vec::new(),
                        next_token: picks.get(index).copied(),
                        draft: Vec::new(),
                    },
                ));
            }
            Ok(StepOutput {
                logits: Vec::new(),
                next_token: picks.first().copied(),
                draft: Vec::new(),
            })
        }

        fn budget(&self, seqs: usize) -> usize {
            (seqs * 2).min(self.members.saturating_sub(seqs))
        }

        fn ready(&self, seq: &TickSeq, token: u32) -> bool {
            seq.pending
                .front()
                .is_some_and(|(front, _)| *front == token)
        }

        fn give_back(&self, seq: &mut TickSeq, to: usize) -> Result<(), BackendError> {
            seq.rows.truncate(to.min(seq.rows.len()));
            seq.pending.clear();
            Ok(())
        }

        fn speculation(&self, _seq: &TickSeq) -> sparkflash_model::backend::Speculation {
            sparkflash_model::backend::Speculation::default()
        }
    }

    impl WalkFixture for TickToy {
        /// One rank, or a [`local_group`] of toys: the toy sums nothing, so its group checks
        /// the frames and the mirror, not a collective.
        fn fixture(world: usize) -> Result<Fixture<Self>, BackendError> {
            let fixture = |walk, keep| {
                Fixture::new(walk, "the tick engine's CPU toy", 4, 4, Vec::new(), keep)
            };
            if world == 1 {
                return Ok(fixture(Self::new(), None));
            }
            let (walk, group, workers) = local_group(
                world,
                |_| Ok(Self::new()),
                || Box::new(crate::TextWire::new("toy", "the tick toy", 1_024)),
            )?;
            Ok(fixture(walk, Some(workers)).in_group(group))
        }

        fn tick_engine() -> bool {
            true
        }
    }

    #[test]
    fn the_generated_checks_drive_the_tick_engine() {
        for check in [
            ConformanceCheck::WholePromptEqualsChunked,
            ConformanceCheck::AloneEqualsFour,
            ConformanceCheck::ContinuedEqualsCold,
            ConformanceCheck::RewoundEqualsCold,
            ConformanceCheck::NoUnrecordedWidening,
            // The toy drafts, so the engine's decode runs carry held answers and the helpers
            // must feed the run's last token rather than its first.
            ConformanceCheck::DraftedEqualsPlain,
        ] {
            let outcome = run_check::<TickToy>(check)
                .unwrap_or_else(|error| panic!("{}: {}", check.name(), error.message()));
            assert_eq!(outcome, CheckOutcome::Passed, "{}", check.name());
        }
        let tp = run_check::<TickToy>(ConformanceCheck::TpWithinExactness)
            .unwrap_or_else(|error| panic!("TP: {}", error.message()));
        assert_eq!(
            tp,
            CheckOutcome::Passed,
            "TP 2 and TP 4 run as local groups"
        );
    }

    /// A rank that fails before it joins ends the group's wait at once, not at the handshake's
    /// ceiling, and its message is the error the check reads.
    #[test]
    fn a_rank_that_fails_to_open_ends_the_group_wait() {
        let started = std::time::Instant::now();
        let error = match local_group::<TickToy, _, _>(
            2,
            |rank| match rank {
                1 => Err(BackendError::new("conformance", "rank 1 cannot open")),
                _ => Ok(TickToy::new()),
            },
            || Box::new(crate::TextWire::new("toy", "the tick toy", 1_024)),
        ) {
            Ok(_) => panic!("rank 1 fails to open"),
            Err(error) => error,
        };
        assert!(error.message().contains("rank 1"), "{error}");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(30),
            "the group waited {}s for a rank that failed",
            started.elapsed().as_secs()
        );
    }

    #[test]
    fn every_check_has_a_name_and_there_are_seven() {
        assert_eq!(ConformanceCheck::ALL.len(), 7);
        for check in ConformanceCheck::ALL {
            assert!(!check.name().is_empty());
        }
        assert_eq!(CONFORMANCE_CHECKS, &ConformanceCheck::ALL);
    }

    #[test]
    fn a_format_rule_names_an_unrecorded_widening() {
        let rule = FormatRule {
            stored: "FP8 E4M3",
            arithmetic: "BF16",
            record: None,
        };
        assert_ne!(rule.stored, rule.arithmetic);
        let recorded = FormatRule {
            record: Some("docs/engine/04-onboarding.md"),
            ..rule
        };
        assert!(recorded.record.is_some());
        assert_eq!(FormatRule::stored("BF16").arithmetic, "BF16");
    }

    /// The format names are the ledger's, and a quantization states its two classes in order.
    #[test]
    fn a_checkpoints_formats_are_its_dense_and_expert_classes() {
        assert_eq!(
            FormatRule::of(WeightFormat::Bf16),
            FormatRule::stored("BF16")
        );
        let classes = FormatRule::classes(&Quantization::default());
        assert_eq!(classes.len(), 2);
        assert_eq!(
            classes[0],
            FormatRule::of(Quantization::default().dense_format)
        );
        assert_eq!(
            classes[1],
            FormatRule::of(Quantization::default().expert_format)
        );
    }

    /// A token pass reads everything that is not an expert's and its top-k share of the experts.
    #[test]
    fn a_token_pass_reads_the_floor_and_its_share_of_the_experts() {
        assert_eq!(token_bytes(1_000, 800, 8, 2), (400, 200));
        assert_eq!(token_bytes(1_000, 0, 0, 0), (1_000, 1_000), "no experts");
        assert_eq!(token_bytes(100, 300, 4, 1), (75, 0), "the floor saturates");
    }
}
