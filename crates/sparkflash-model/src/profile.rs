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

//! Typed per-model runtime profiles.
//!
//! A model's behaviour is configuration, not a pile of environment switches read at the point of
//! use. A profile is parsed once, validated, printed at boot, and handed to the arm. The
//! environment remains an override, never the only way to reach a behaviour: every override
//! below names a typed field with a documented value domain, an unknown value is refused, and an
//! explicit TOML value wins over the environment.
//!
//! The table [ENV_OVERRIDES] is the complete environment surface this module owns. Arms with
//! switches not listed here keep them as deprecated aliases until their typed field lands; the
//! gate in docs/arm-reference.md section 3 says a new switch must be added here, not read
//! directly.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

/// A profile failure.
#[derive(Debug, thiserror::Error)]
pub enum ProfileError {
    /// The TOML does not parse, or a key or enum value is unknown.
    #[error("profile: {0}")]
    Parse(String),
    /// A typed field is out of range or internally inconsistent.
    #[error("profile: {0}")]
    Invalid(String),
    /// An environment override carries a value the field does not accept.
    #[error("{name}={value:?} is not a valid {field}: {expected}")]
    Env {
        /// The environment variable.
        name: &'static str,
        /// The value found.
        value: String,
        /// The typed field.
        field: &'static str,
        /// The accepted domain.
        expected: &'static str,
    },
    /// A per-model setting name this phase replaced with a neutral one.
    #[error("{name}={value:?} is a per-model setting name; use {replacement}")]
    Refused {
        /// The environment variable.
        name: &'static str,
        /// The value found.
        value: String,
        /// The neutral name that replaces it.
        replacement: &'static str,
    },
    /// A name under a deleted crate's prefix ([RETIRED_PREFIXES]) that no switch reads.
    #[error(
        "{name}={value:?} is a per-model setting name no switch reads (its crate is gone); unset \
         it, or use the shared name for the setting"
    )]
    Unread {
        /// The environment variable.
        name: String,
        /// The value found.
        value: String,
    },
    /// The file could not be read.
    #[error("profile {path}: {source}")]
    Io {
        /// The profile path.
        path: String,
        /// The read error.
        source: std::io::Error,
    },
}

/// The runtime section: sequence width and admission.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RuntimeProfile {
    /// The context window one sequence allocates.
    pub context_tokens: Option<usize>,
    /// Sequences one rank admits.
    pub concurrency: Option<usize>,
    /// The KV budget in gibibytes.
    pub kv_budget_gib: Option<usize>,
    /// Whether the device path runs instead of the host twin.
    pub device: Option<bool>,
    /// Per-lane device memory budget in MiB.
    pub lane_memory_mb: Option<usize>,
    /// The share of a node's memory the serve may leave in use once its lanes are full, in
    /// (0, 1]: unset is [RuntimeProfile::MEMORY_UTILIZATION]. With no `lane_memory_mb`, the
    /// lanes' budget is what this leaves after setup on the tightest rank; with one, a budget
    /// past it is refused when this is set.
    pub memory_utilization: Option<f64>,
    /// Host-memory floor in GiB before the run refuses.
    pub mem_floor_gib: Option<usize>,
    /// Serve constrained output (`false`: report the capability and leave the request to the
    /// grammar the client enforces).
    pub constrained: Option<bool>,
    /// Map the resident arena with mmap registration.
    pub arena_mmap: Option<bool>,
    /// Allocate the arena as host-mapped unified memory.
    pub arena_hostmapped: Option<bool>,
    /// Verify every weight after loading.
    pub verify_weights: Option<bool>,
    /// Directory holding converted rank files, which must hold this rank's file. Unset, the
    /// checkpoint's own home under `~/.cache/sparkflash/converted` is used when it holds one; `""`
    /// serves from the checkpoint ([sparkflash_weights::home::ConvertedHome]).
    pub converted_dir: Option<String>,
    /// Harness multi-row verify width.
    pub rows: Option<usize>,
    /// First position of the multi-row verify.
    pub rows_from: Option<usize>,
    /// Where the section's departure from a [crate::DEFAULTS] entry was measured. Required
    /// when a field below overrides one, refused by name otherwise.
    pub measured: Option<String>,
}

impl RuntimeProfile {
    /// The share of a node's memory a serve leaves in use unless the profile says otherwise
    /// ([Self::memory_utilization]): what is left beside it covers the system and its page cache.
    pub const MEMORY_UTILIZATION: f64 = 0.95;

    /// The share of a node's memory the serve may leave in use: the profile's, else
    /// [Self::MEMORY_UTILIZATION].
    #[must_use]
    pub fn memory_utilization(&self) -> f64 {
        self.memory_utilization.unwrap_or(Self::MEMORY_UTILIZATION)
    }
}

/// Which projection path a bulk prefill takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivationMode {
    /// Quantise activations to FP8.
    Fp8,
    /// Keep each activation as a bf16 head plus a bf16 remainder.
    Split,
    /// Keep activations in bf16.
    Bf16,
}

/// The type a bulk chunk's block-scaled expert walk carries its per-slot rows in between its
/// passes: the activation the gate/up pass hands the down pass, and the down pass's row a slot
/// that the mix sums.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotRows {
    /// f32 rows: the down pass's sums reach the mix unrounded.
    F32,
    /// BF16 rows, half the bytes: a typed activation's value as it is, and each slot's down row
    /// rounded once before the mix (a bit change, D160: no value wider than the producer's).
    Bf16,
}

/// The prefill section.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PrefillProfile {
    /// Whether the bulk prefill path is enabled.
    pub enabled: Option<bool>,
    /// Tokens per layer-major chunk.
    pub chunk: Option<usize>,
    /// Whether a wide chunk takes the tensor cores.
    pub tensor_cores: Option<bool>,
    /// Which activation form the tensor-core GEMMs take.
    pub activation: Option<ActivationMode>,
    /// Whether prefill is exact against the token path.
    pub exact: Option<bool>,
    /// Whether a bulk chunk computes each row to an exact step's bits: its projections keep the
    /// row GEMV's and its all-reduce sums in a step's rank order, so a prompt resumed from a kept
    /// prefix matches the same prompt prefilled whole (NUMERICS §1 item 2, D250). Unset is off; a
    /// walk with no such form refuses it at boot.
    pub row_invariant: Option<bool>,
    /// Whether a request that drafts a block runs its prompt through the bulk chunk. The drafter
    /// keeps one step's target rows, so a chunk runs with it detached and its context starts at
    /// the generation; off, the drafter sees the prompt and the prompt costs a step a token.
    pub drafting_prompt: Option<bool>,
    /// Rows a bulk chunk takes while another sequence decodes.
    pub chunk_busy: Option<usize>,
    /// The column bands a bulk chunk's block-scaled expert walk runs its down pass and mix over,
    /// one after another (unset: 1, whole rows). Output-neutral: each column is the same sum in
    /// the same order at any count; more bands carve less per-slot scratch for more launches.
    pub expert_down_bands: Option<usize>,
    /// The type that walk's per-slot rows travel in between its passes (unset: f32).
    pub expert_slot_rows: Option<SlotRows>,
    /// Steps whose cost the ledger reports apart from steady state.
    pub warmup_steps: Option<usize>,
    /// Exact steps per tick while another sequence decodes.
    pub exact_busy: Option<usize>,
    /// Reader threads for a bulk chunk's Engram reads.
    pub read_threads: Option<usize>,
    /// CTAs the bulk communicator opens.
    pub bulk_ctas: Option<usize>,
    /// Merge the routed rows of a bulk chunk's states.
    pub moe_merge: Option<bool>,
    /// Whether each decoder layer of a split bulk chunk runs its projections, attention and
    /// experts only on the rows the prompt's state still needs from it (on by default).
    pub decoder_stair: Option<bool>,
    /// Shortest uncached prompt the bulk prefill takes.
    pub bulk_min: Option<usize>,
    /// Concurrent bulk chunks.
    pub ways: Option<usize>,
    /// Most of the tick a chunk may take while decoding sequences wait (0.5 by default).
    pub decode_share: Option<f64>,
    /// The longest a prompt may wait for its first token, in milliseconds (200 s by default).
    pub deadline_ms: Option<f64>,
    /// Chunks paired under each other's launches.
    pub pair: Option<usize>,
    /// Warm the first request's kernels before serving.
    pub warmup: Option<bool>,
    /// Rank 0 decides each tick one ahead.
    pub tick_ahead: Option<bool>,
    /// Append a chunk's completed key positions to the persistent packed-key store instead of
    /// re-packing the whole history. Unset is on; `0` restores the re-pack as the A/B arm, which
    /// writes the same bytes by design (docs/performance.md, WS2).
    pub index_pack_append: Option<String>,
    /// Skip the repeated owner-3 pack inside one chunk pass. Only `1` selects the skip; it writes
    /// the same bytes, and it ships off until its fixed arm has a device A/B.
    pub index_pack_dedupe: Option<String>,
    /// Print the packed blocks each chunk asks for. Only `1` selects the log.
    pub index_pack_log: Option<String>,
    /// Checksum the packed store after each pack. Only `1` arms the probe.
    pub index_pack_verify: Option<String>,
    /// Where the section's departure from a [crate::DEFAULTS] entry was measured. Required
    /// when a field below overrides one, refused by name otherwise.
    pub measured: Option<String>,
}

/// The decode section.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DecodeProfile {
    /// Whether a decode step and a speculative verify take the tensor cores, in the form that
    /// computes a row to the same bits at every row count.
    pub tensor_cores: Option<bool>,
}

/// How the routed experts' inputs take the release's activation rules (D127: activations follow the release's recipe).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivationsMode {
    /// The rules the release's quantization groups state (`required_activation_quantization`).
    Release,
    /// Wide activations, no quantizer: the crate's arithmetic before activations followed the release's recipe (D127). Refused on a release
    /// that states no rule, where there is nothing to opt out of.
    Wide,
}

impl ActivationsMode {
    /// The rule each layer's experts run under `mode` (unset is [Self::Release]), from the rules
    /// the release states (`stated`, one a layer): the release's own, or none under
    /// [Self::Wide].
    ///
    /// # Errors
    /// [Self::Wide] on a release that states no rule: there is nothing to opt out of.
    pub fn resolve(
        mode: Option<Self>,
        stated: &[Option<crate::format::ActivationRule>],
    ) -> Result<Vec<Option<crate::format::ActivationRule>>, String> {
        match mode.unwrap_or(Self::Release) {
            Self::Release => Ok(stated.to_vec()),
            Self::Wide if stated.iter().all(Option::is_none) => Err(
                "numerics.activations = \"wide\" (SPARKFLASH_ACTIVATIONS=wide) opts out of the \
                 release's activation rules, but this release states none; unset it"
                    .to_owned(),
            ),
            Self::Wide => Ok(Vec::new()),
        }
    }
}

/// The numerics section: choices that change a model's arithmetic against its release.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NumericsProfile {
    /// The expert activations' rule ([ActivationsMode::Release] by default).
    pub activations: Option<ActivationsMode>,
}

/// The attention-cache representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LatentCacheMode {
    /// Pick from the model's release.
    Auto,
    /// Keep the latent in f32.
    F32,
    /// Keep the released E4M3 latent.
    Fp8,
}

/// The attention section.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AttentionProfile {
    /// The latent-cache representation.
    pub latent_cache: Option<LatentCacheMode>,
    /// Selected tokens per sparse query.
    pub selected_tokens: Option<usize>,
}

/// How the speculator picks the number of drafts a step verifies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DepthMode {
    /// Follow the drafts' probabilities.
    Adaptive,
    /// Verify the whole chain.
    Fixed,
}

/// The speculation section.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SpeculationProfile {
    /// Whether speculation is enabled.
    pub enabled: Option<bool>,
    /// The fixed draft depth, when the request does not choose one.
    pub depth: Option<usize>,
    /// Drafts a greedy request verifies after each token.
    pub drafts: Option<usize>,
    /// How the depth policy picks a step's depth.
    pub depth_policy: Option<DepthMode>,
    /// The fewest drafts a step verifies.
    pub min_depth: Option<usize>,
    /// The MTP fold's scale.
    pub mtp_fold_scale: Option<f32>,
    /// DSpark drafts per step.
    pub dspark_k: Option<usize>,
    /// DSpark generated steps.
    pub dspark_steps: Option<usize>,
    /// Let several sequences share a speculative step.
    pub batch_spec: Option<bool>,
    /// Least calibrated chain probability a shared verify row needs.
    pub batch_spec_floor: Option<f64>,
    /// The shared step's cost model, as `a0,a1,b0,b1[,seq_ms]` (ms: `a0 + a1 * rows` up to 16
    /// rows, `b0 + b1 * rows` above), fit from measured serve step times. The shared row budget
    /// weights expected tokens against it ([`share_rows`]). Four or five non-negative finite
    /// numbers; anything else is refused when the profile is applied.
    pub batch_spec_cost: Option<String>,
    /// The depth policy's per-row cost in milliseconds, as a non-negative finite number: the WS4
    /// A/B override for `StepCost::row_ms`. Unset or empty keeps the engine's 4 ms and anything
    /// else that is not a number is refused; the measured A/B found the decision unchanged, so
    /// this is an instrument, not a default.
    pub row_ms: Option<String>,
    /// Where the section's departure from a [crate::DEFAULTS] entry was measured. Required
    /// when a field above overrides one, refused by name otherwise
    /// ([crate::defaults::check_profile]).
    pub measured: Option<String>,
    /// The drafter ([crate::drafters::pick]): a kind (`dspark`, `dflare`, `mtp`, `dflash2`,
    /// `dfly2`), a directory, or a hub id held in the local cache. A kind word wins over a
    /// directory of that name (write `./mtp` for the directory). Unset, the checkpoint's own stack
    /// drafts. A drafter that is missing, does not fit or is ambiguous is refused by name, as is
    /// one named while drafting is off.
    pub drafter: Option<String>,
    /// The positions a DFlare drafter's full-attention layers read before the block (unset: the
    /// whole context). A window ring holds that many rows a lane instead of one a position, so a
    /// long sequence's drafter state stops growing; the drafter only proposes, so the window
    /// moves acceptance past it, never an emitted token.
    pub draft_window: Option<usize>,
    /// Offer the token that followed a reply's first token last time as the first draft of a
    /// reply's first step, when the drafter's own first draft missed there last time (unset: on).
    /// A draft is verified whoever offers it, so this moves acceptance, never an emitted token.
    pub opening_memo: Option<bool>,
    /// Verify the tokens that followed an earlier occurrence of the history's end in place of the
    /// drafter's, when that copy is expected to beat the drafter ([crate::speculation::Echoes];
    /// unset: off). A copied token is verified as any draft is, so this moves acceptance, never an
    /// emitted token.
    pub echoes: Option<bool>,
    /// Copies of what followed earlier occurrences of the reply's end, drafted with, after or in
    /// place of the drafter's tokens ([crate::copies::CopyParts::parse]: `on`, `all`, `off`, or its
    /// parts by name; unset: off). Takes the place of the suffix search and of `echoes`. A copied token
    /// is verified as any draft is, so this moves acceptance, never an emitted token.
    pub copies: Option<String>,
}

/// Which kernel the drafter's head logits take.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftLogitsKernel {
    /// The CUDA-core form, one sequence's block per row.
    Simt,
    /// The tensor cores with a bf16 activation against the row-scaled FP8 head.
    Bf16,
    /// The tensor cores with the activations as E4M3 codes.
    Fp8,
}

/// The drafter section: which kernel variant each stage of the speculative drafter takes.
///
/// The variants compute the same function on different hardware paths, so a profile pins the one
/// the arm was qualified on; an operator's A/B run moves it through the alias in
/// [ENV_OVERRIDES].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DrafterProfile {
    /// The head-logits kernel.
    pub logits: Option<DraftLogitsKernel>,
    /// Keep the head in whole 128-entry tiles for the tiled copy (`false`: the plain copy).
    pub head_tiled: Option<bool>,
    /// The Markov biases on the tensor cores (`false`: a warp sum per sequence and entry).
    pub markov_mma: Option<bool>,
    /// Sequences one pass's stage kernels serve.
    pub seqs: Option<usize>,
    /// Dedup the routed rows before the shared experts (`false`: one row per occurrence).
    pub moe_dedup: Option<bool>,
    /// Keep the head slice as E4M3 codes and ue8m0 scales (`false`: the bf16 head). A DFlare
    /// drafter's base logits read a block-scaled E4M3 copy of the target's slice.
    pub head_fp8: Option<bool>,
    /// A DFlare drafter's dense matrices as block-scaled E4M3 codes, quantised at load (`false`:
    /// the BF16 the drafter was released in).
    pub weights_fp8: Option<bool>,
    /// The fewest head rows the tensor-core logits serve.
    pub logits_rows: Option<usize>,
    /// Split the seed's main_proj columns over the ranks (`false`: whole on every rank).
    pub seed_split: Option<bool>,
    /// Build the pass's row table (`false`: each block computes its own).
    pub row_table: Option<bool>,
}

impl DrafterProfile {
    /// The fewest head rows the tensor-core logits serve unless the profile says otherwise.
    pub const LOGITS_ROWS: usize = 16;

    /// The head-logits kernel, the tensor-core bf16 form unless the profile says otherwise.
    #[must_use]
    pub fn logits_kernel(&self) -> DraftLogitsKernel {
        self.logits.unwrap_or(DraftLogitsKernel::Bf16)
    }

    /// The fewest head rows the tensor-core logits serve.
    #[must_use]
    pub fn min_logits_rows(&self) -> usize {
        self.logits_rows.unwrap_or(Self::LOGITS_ROWS)
    }

    /// Whether the head copy is tiled. It is unless the profile says otherwise, and naming a
    /// head-logits kernel turns it off: the tensor-core logits path was qualified untiled.
    #[must_use]
    pub fn head_tiled(&self) -> bool {
        self.head_tiled.unwrap_or(self.logits.is_none())
    }

    /// Whether the Markov biases take the tensor cores.
    #[must_use]
    pub fn markov_mma(&self) -> bool {
        self.markov_mma.unwrap_or(true)
    }

    /// Whether the routed rows are deduped before the shared experts.
    #[must_use]
    pub fn moe_dedup(&self) -> bool {
        self.moe_dedup.unwrap_or(true)
    }

    /// Whether the head slice is kept as E4M3 codes and ue8m0 scales.
    #[must_use]
    pub fn head_fp8(&self) -> bool {
        self.head_fp8.unwrap_or(true)
    }

    /// Whether a DFlare drafter's dense matrices are quantised to block-scaled E4M3 at load.
    #[must_use]
    pub fn weights_fp8(&self) -> bool {
        self.weights_fp8.unwrap_or(true)
    }

    /// Whether the seed's main_proj columns split over the ranks.
    #[must_use]
    pub fn seed_split(&self) -> bool {
        self.seed_split.unwrap_or(true)
    }

    /// Whether a pass builds its row table.
    #[must_use]
    pub fn build_row_table(&self) -> bool {
        self.row_table.unwrap_or(true)
    }
}

/// The shared routed-expert plan section.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PlanProfile {
    /// Threads one plan block runs.
    pub threads: Option<usize>,
}

impl PlanProfile {
    /// The block size one plan launch runs unless the profile says otherwise.
    pub const DEFAULT_THREADS: usize = 512;

    /// The plan's block size, held to a warp's granularity and one block's limit.
    ///
    /// The kernel derives every loop bound from `blockDim.x`, so this is a tuning number and
    /// not a fact about the layout: any value in range computes the same plan.
    #[must_use]
    pub fn block_threads(&self) -> u32 {
        self.threads
            .unwrap_or(Self::DEFAULT_THREADS)
            .clamp(32, 1024) as u32
    }
}

/// The sequence-parallel section.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SequenceProfile {
    /// Whether a prefill chunk's hyper-connections run sequence-parallel.
    pub parallel: Option<bool>,
    /// Whether such a chunk overlaps its collectives with the other half.
    pub overlap: Option<bool>,
}

/// The probe the device path runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProbeMode {
    /// No probe.
    Off,
    /// Report non-finite buffers.
    Finite,
    /// Report per-buffer hashes for a line-by-line diff.
    Hash,
    /// Dump the final rows.
    Dump,
}

/// The diagnostics section.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DiagnosticsProfile {
    /// Per-stage device timing.
    pub profile: Option<bool>,
    /// The device probe.
    pub probe: Option<ProbeMode>,
    /// The per-step trace.
    pub trace: Option<bool>,
    /// A trace of the speculative choices.
    pub spec_trace: Option<bool>,
    /// Keep the per-layer evidence chain.
    pub forward_evidence: Option<bool>,
    /// Keep the argmax/embedding gathers on the device exchange.
    pub device_gather: Option<bool>,
    /// Read Engram tables with O_DIRECT.
    pub engram_direct: Option<bool>,
    /// Run the host stages beside the device chain for a diff.
    pub device_diff: Option<bool>,
    /// Warm the mHC seams before the first request.
    pub seam_warm: Option<bool>,
    /// Read back only the last head position's logits.
    pub lean_head: Option<bool>,
    /// The layer arm selector (`device`, `host`, ...).
    pub layer_device: Option<String>,
    /// The CUDA graph mode (`off`, `on`, `report`).
    pub cuda_graph: Option<String>,
    /// Split bulk-prefill mHC seams over the world ranks.
    pub prefill_sp: Option<bool>,
    /// Tiles a segment select spreads over.
    pub seg_blocks: Option<usize>,
    /// Read Engram decode steps through io_uring.
    pub engram_uring: Option<bool>,
    /// Split the mHC seam over ranks.
    pub seam_split: Option<bool>,
    /// Split the rows attention into score/softmax/value kernels.
    pub attn_split: Option<bool>,
    /// Use the staged Engram wkv kernel.
    pub engram_staged: Option<bool>,
    /// Split the Engram output over ranks.
    pub engram_split: Option<bool>,
    /// Use the host-weight ring buffers.
    pub rows_ring: Option<bool>,
    /// Use the grouped rows kernels.
    pub rows_groups: Option<bool>,
    /// Screen the greedy head with the int8 table: score only the entries a bound cannot rule out.
    pub head_screen: Option<bool>,
    /// Run every screened head through the full head as well and refuse a step that differs.
    pub head_screen_check: Option<bool>,
    /// Replicate the embedding table on every rank.
    pub embed_replica: Option<bool>,
    /// Prefetch the wq_b weights.
    pub prefetch_wqb: Option<bool>,
    /// Use the rows select kernel.
    pub rows_select: Option<bool>,
    /// Select together in one kernel.
    pub select_together: Option<bool>,
    /// Score the decode rows' index keys on the tensor cores from a packed copy of each lane's
    /// keys (opt_mma_index_scores_cert), the scalar scorers' scores bit for bit. On by default
    /// where the indexer is the 32-head, 128-wide one with the rows select.
    pub index_mma: Option<bool>,
    /// Score every decode select with the scalar scorer as well and report any score that differs.
    pub index_mma_check: Option<bool>,
    /// Give the multi-row routed kernels (opt_moe_gate_up_dedup, opt_moe_down_dedup) row records of
    /// the expert scale planes, a base byte and two-bit differences a row (decode-math Proposal 1),
    /// built and checked against the raw planes at load. The same scale bytes, fewer read.
    pub moe_scale_records: Option<bool>,
    /// Give the decode's E4M3-activation dense GEMVs seven-bit copies of the planes they read
    /// (decode-math Proposal 3, layout B): groups of eight codes whose exponent fields all have their
    /// top bit set stored in 56 bits, the rest raw. Built after the boot warm-up for every plane it
    /// launched, each read back through the kernels' reader and compared with its plane.
    pub dense_seven_bit: Option<bool>,
    /// Split the decode rows' index select of rows longer than three segments (4096 compressed
    /// positions each) over segments, each keeping its own top-k, then merge (decode-math Proposal 5).
    /// The same positions in the same slots; not for the candidate-source layer.
    pub select_segments: Option<bool>,
    /// Split the decode seams' stream predictor by its rows (decode-math Proposal 2): each rank
    /// reads six of the 24 rows of a seam's mix plane and folds its six mixes, which travel behind
    /// the sublayer's own exchange; the kernel that sums the ranks after it evaluates the
    /// coefficient map. Only where that kernel is the fused rank-sum post (rows under 16 through
    /// the direct exchange); every other seam keeps the whole predictor.
    pub seam_row_split: Option<bool>,
    /// Use the rows indexer kernel.
    pub rows_indexer: Option<bool>,
    /// Use the row-index table.
    pub row_table: Option<bool>,
    /// Reuse a prefix cache.
    pub prefix_cache: Option<bool>,
    /// The fewest shared rows a match on a lane holding a long prefix must have to be reused:
    /// below this the lane is kept for a turn that shares more of it (256 by default; `0` reuses
    /// every match).
    pub prefix_reuse_min_rows: Option<usize>,
    /// Read the next Engram rows ahead.
    pub engram_ahead: Option<bool>,
    /// Skip the decoder on exact prefill steps.
    pub prefill_decoder_skip: Option<bool>,
    /// Install the optional MoE image.
    pub opt_moe: Option<bool>,
    /// Install the optional GEMV image.
    pub opt_gemv: Option<bool>,
    /// Install the optional misc image.
    pub opt_misc: Option<bool>,
    /// Install the optional head image.
    pub opt_head: Option<bool>,
    /// Install the optional router image.
    pub opt_router: Option<bool>,
    /// Install the optional seam image.
    pub opt_seams: Option<bool>,
    /// Install the optional one-shot collective image.
    pub oneshot: Option<bool>,
    /// Install the optional attention image.
    pub opt_attn: Option<bool>,
    /// Keep the attention projections resident on the device.
    pub resident_attention: Option<bool>,
    /// Install the optional select image.
    pub opt_select: Option<bool>,
    /// Use the rank-form select kernel.
    pub select_rank: Option<bool>,
    /// Directory for the phase-1 boundary trace.
    pub boundary_trace: Option<String>,
    /// Directory for the TP4 boundary replay.
    pub tp4_boundary_dir: Option<String>,
    /// Comma-separated positions to trace.
    pub trace_positions: Option<String>,
    /// File for the per-position tap dump.
    pub tap_dump: Option<String>,
    /// File for the router route dump.
    pub route_dump: Option<String>,
    /// Directory for the reduce dump.
    pub reduce_dump: Option<String>,
    /// File for the device-diff dump.
    pub device_diff_dump: Option<String>,
    /// Directory for the rows path's per-layer stream dump of the first prefill.
    pub rows_dump: Option<String>,
    /// Print the setup milestone lines while a wide second shape opens.
    pub setup_trace: Option<bool>,
    /// Generate measurement-only tokens.
    pub generate: Option<bool>,
    /// Print the per-position argmax.
    pub print_argmax: Option<bool>,
    /// Print every group control frame rank 0 sends and each worker replays (`TextWire`).
    pub group_trace: Option<bool>,
    /// Use the L2 prefetch side stream.
    pub l2_prefetch: Option<bool>,
    /// Cache Engram reads.
    pub engram_cache: Option<bool>,
    /// Keep the Engram reader alive across requests.
    pub engram_keepalive: Option<bool>,
    /// Shard the Engram table prefix.
    pub engram_shard: Option<String>,
    /// Read each distinct Engram table entry once per gather.
    pub engram_dedupe: Option<String>,
    /// Run the routed experts once per distinct expert instead of once per routed row. Only `0`
    /// selects the per-row path; both produce the same bits.
    pub moe_dedup: Option<String>,
    /// Rebuild the routed MoE's expert grouping in every dedup block instead of once a stage
    /// call. Only `1` selects the in-block A/B arm; the plan is the same bytes either way.
    pub moe_plan_in_cta: Option<String>,
    /// Have the hoisted plan kernel accumulate its per-band distinct counts and call markers.
    /// Only `1` arms the instrument.
    pub moe_plan_stats: Option<String>,
    /// Dump one step's routed expert ids at this layer (a layer number). Unset dumps nothing.
    pub moe_ids_dump: Option<String>,
    /// Share the TP collectives across layers.
    pub shared_tp: Option<bool>,
    /// Require io_uring rather than falling back.
    pub require_io_uring: Option<bool>,
    /// Enable the vision tower (the neutral `SPARKFLASH_VISION`).
    pub vision: Option<bool>,
    /// Print the per-batch speculative trace.
    pub batch_trace: Option<bool>,
    /// Emit the device trace.
    pub device_trace: Option<bool>,
    /// The device-trace event selection.
    pub device_trace_events: Option<String>,
    /// Run the reference host seam beside the device chain.
    pub seam_ref_host: Option<bool>,
    /// Emit seam debug output.
    pub seam_debug: Option<bool>,
    /// Position the TP4 boundary replay writes.
    pub tp4_boundary_position: Option<usize>,
    /// The tolerance arm named in evidence.
    pub tolerance_arm: Option<String>,
    /// Run the router host twin.
    pub router_twin: Option<bool>,
    /// Force the host head assembly.
    pub head_host_assembly: Option<bool>,
    /// Open a model whose description states arithmetic the device does not run yet at the
    /// arithmetic its crate ran (`described::CRATE_ARITHMETIC`). A named opt-out for
    /// measuring the base against the crate before the bit change; never a default.
    pub crate_arithmetic: Option<bool>,
}

/// How a thinking request samples, and which `generation_config.json` keys the model serves
/// without (doc 11 G3). Only a model whose card states a thinking recipe has one: DeepSeek V4.1's
/// fixes temperature 1.0 and raises top_p to at least 0.95 (deepseek-recipe 0.2, task-63).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SamplingProfile {
    /// The temperature a thinking request samples at; set together with
    /// [Self::thinking_top_p_floor].
    pub thinking_temperature: Option<f32>,
    /// The least top_p a thinking request samples with.
    pub thinking_top_p_floor: Option<f32>,
    /// Whether a thinking request that names a greedy temperature stays greedy (`honour`, the
    /// default) or takes the recipe too (`recipe`).
    pub thinking_greedy: Option<ThinkingGreedy>,
    /// `generation_config.json` keys this model serves without, each a measured or ruled
    /// departure (a key's members go with it); any other key no reader applies refuses the boot.
    pub ignore_generation_keys: Option<Vec<String>>,
}

impl SamplingProfile {
    fn validate(&self) -> Result<(), ProfileError> {
        match (self.thinking_temperature, self.thinking_top_p_floor) {
            (None, None) => {}
            (Some(temperature), Some(floor)) => {
                if !(temperature.is_finite() && temperature > 0.0) {
                    return Err(ProfileError::Invalid(format!(
                        "sampling.thinking_temperature {temperature} is not above 0"
                    )));
                }
                if !(floor > 0.0 && floor <= 1.0) {
                    return Err(ProfileError::Invalid(format!(
                        "sampling.thinking_top_p_floor {floor} is not in (0, 1]"
                    )));
                }
            }
            _ => {
                return Err(ProfileError::Invalid(
                    "sampling.thinking_temperature and sampling.thinking_top_p_floor state one \
                     recipe and are set together or not at all"
                        .to_owned(),
                ));
            }
        }
        Ok(())
    }
}

/// What a thinking recipe does with a request that names a greedy temperature.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingGreedy {
    /// The request stays greedy: a client decision the reference servers honour.
    Honour,
    /// The recipe applies to every thinking request.
    Recipe,
}

/// One model's typed runtime profile.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelProfile {
    /// The registry model the profile configures (`numerics/registry.toml`). The declaration
    /// check (`scripts/numerics.py ci`) reads it to know whose references a changed setting needs
    /// recaptured, and a test holds it to the descriptor `weights` selects.
    pub model: Option<String>,
    /// The model family the profile belongs to, for a mismatch check.
    pub family: Option<String>,
    /// The weights selector.
    pub weights: Option<String>,
    /// Runtime width and admission.
    pub runtime: RuntimeProfile,
    /// Bulk prefill.
    pub prefill: PrefillProfile,
    /// Decode steps and speculative verifies.
    pub decode: DecodeProfile,
    /// Attention caches.
    pub attention: AttentionProfile,
    /// Arithmetic choices against the release.
    pub numerics: NumericsProfile,
    /// Speculation.
    pub speculation: SpeculationProfile,
    /// The speculative drafter's kernel variants.
    pub drafter: DrafterProfile,
    /// Sequence parallelism.
    pub sequence: SequenceProfile,
    /// The shared routed-expert plan.
    pub plan: PlanProfile,
    /// Diagnostics.
    pub diagnostics: DiagnosticsProfile,
    /// Thinking sampling and generation_config keys served without.
    pub sampling: SamplingProfile,
    /// Where the document's departure from a [crate::DEFAULTS] entry was measured, when the
    /// citation is stated once at the root instead of beside the key's section.
    pub measured: Option<String>,
}

/// The profile the process booted with.
///
/// A process serves one model, so its profile is process-wide state after boot. Device code that
/// used to read an environment variable at the point of use reads this typed field instead; the
/// environment is applied once when the profile is installed.
static ACTIVE: OnceLock<ModelProfile> = OnceLock::new();

/// Install the profile this process booted with. The first call wins; a later one is ignored.
pub fn install_active(profile: ModelProfile) {
    let _ = ACTIVE.set(profile);
}

/// Refuses the first of `vars` under a [RETIRED_PREFIXES] prefix that [REFUSED_ENV] does not
/// list (those it lists are refused with their replacement by [ModelProfile::apply_env]).
fn refuse_unread(vars: impl Iterator<Item = (String, String)>) -> Result<(), ProfileError> {
    for (name, value) in vars {
        if RETIRED_PREFIXES
            .iter()
            .any(|prefix| name.starts_with(prefix))
            && !REFUSED_ENV.iter().any(|(refused, _)| *refused == name)
        {
            return Err(ProfileError::Unread { name, value });
        }
    }
    Ok(())
}

/// The installed profile, or the environment-resolved default when no boot installed one.
///
/// # Panics
/// No boot installed a profile and the process environment holds an override the profile
/// refuses: the override is refused rather than ignored. A serve checks the environment when it
/// parses its arguments, so it refuses by message before any read reaches here.
#[must_use]
pub fn active() -> &'static ModelProfile {
    ACTIVE.get_or_init(environment_default)
}

/// The installed profile, or the environment-resolved default, without installing it: a read
/// made before a boot has set its own environment (the serve's flag checks, ahead of the device
/// epoch's speculation switch) must not freeze the process's profile without that switch.
#[must_use]
///
/// # Panics
/// As [active].
pub fn peek() -> ModelProfile {
    ACTIVE.get().cloned().unwrap_or_else(environment_default)
}

/// The default profile with the process environment's overrides; an override the profile
/// refuses stops the process by name instead of being dropped.
fn environment_default() -> ModelProfile {
    let mut profile = ModelProfile::default();
    if let Err(error) = profile.apply_process_env() {
        panic!("the process environment's profile overrides: {error}");
    }
    profile
}

/// The environment overrides this module owns, with the typed field each sets.
///
/// A value the field does not accept is refused rather than silently ignored. These names are
/// aliases: the TOML field is the source of truth and the override exists for an operator's A/B
/// run, not for behaviour a normal boot depends on.
pub const ENV_OVERRIDES: &[(&str, &str)] = &[
    ("SPARK_MAX_SEQ_LEN", "runtime.context_tokens"),
    ("SPARKFLASH_LANES", "runtime.concurrency"),
    ("SPARKFLASH_LANE_MEMORY_MB", "runtime.lane_memory_mb"),
    (
        "SPARKFLASH_MEMORY_UTILIZATION",
        "runtime.memory_utilization",
    ),
    ("SPARKFLASH_MEM_FLOOR_GIB", "runtime.mem_floor_gib"),
    ("SPARKFLASH_CONSTRAINED", "runtime.constrained"),
    ("SPARKFLASH_ARENA_MMAP", "runtime.arena_mmap"),
    ("SPARKFLASH_ARENA_HOSTMAPPED", "runtime.arena_hostmapped"),
    ("SPARKFLASH_VERIFY_WEIGHTS", "runtime.verify_weights"),
    ("SPARKFLASH_CONVERTED_DIR", "runtime.converted_dir"),
    ("SPARKFLASH_ROWS", "runtime.rows"),
    ("SPARKFLASH_ROWS_FROM", "runtime.rows_from"),
    ("SPARKFLASH_PREFILL", "prefill.enabled"),
    ("SPARKFLASH_PREFILL_CHUNK", "prefill.chunk"),
    ("SPARKFLASH_PREFILL_EXACT", "prefill.exact"),
    ("SPARKFLASH_PREFILL_ROW_INVARIANT", "prefill.row_invariant"),
    ("SPARKFLASH_PREFILL_CHUNK_BUSY", "prefill.chunk_busy"),
    ("SPARKFLASH_EXPERT_DOWN_BANDS", "prefill.expert_down_bands"),
    ("SPARKFLASH_EXPERT_SLOT_ROWS", "prefill.expert_slot_rows"),
    ("SPARKFLASH_PREFILL_EXACT_BUSY", "prefill.exact_busy"),
    ("SPARKFLASH_PREFILL_READ_THREADS", "prefill.read_threads"),
    ("SPARKFLASH_BULK_CTAS", "prefill.bulk_ctas"),
    ("SPARKFLASH_PREFILL_MOE_MERGE", "prefill.moe_merge"),
    ("SPARKFLASH_PREFILL_DECODER_STAIR", "prefill.decoder_stair"),
    ("SPARKFLASH_PREFILL_BULK_MIN", "prefill.bulk_min"),
    ("SPARKFLASH_PREFILL_WAYS", "prefill.ways"),
    ("SPARKFLASH_PREFILL_PAIR", "prefill.pair"),
    ("SPARKFLASH_DECODE_SHARE", "prefill.decode_share"),
    ("SPARKFLASH_PREFILL_DEADLINE_MS", "prefill.deadline_ms"),
    ("SPARKFLASH_WARMUP", "prefill.warmup"),
    ("SPARKFLASH_WARMUP_STEPS", "prefill.warmup_steps"),
    ("SPARKFLASH_TICK_AHEAD", "prefill.tick_ahead"),
    ("SPARKFLASH_PREFILL_MMA", "prefill.tensor_cores"),
    ("SPARKFLASH_PREFILL_DRAFTING", "prefill.drafting_prompt"),
    ("SPARKFLASH_PREFILL_ACTIVATION", "prefill.activation"),
    ("SPARKFLASH_THINKING_SAMPLING", "sampling.thinking_greedy"),
    ("SPARKFLASH_DECODE_MMA", "decode.tensor_cores"),
    ("SPARKFLASH_LATENT_CACHE", "attention.latent_cache"),
    ("SPARKFLASH_ACTIVATIONS", "numerics.activations"),
    ("SPARKFLASH_DSPARK", "speculation.enabled"),
    ("SPARKFLASH_DRAFT_DEPTH", "speculation.depth"),
    ("SPARKFLASH_DRAFT_DRAFTS", "speculation.drafts"),
    ("SPARKFLASH_DSPARK_K", "speculation.dspark_k"),
    ("SPARKFLASH_DSPARK_DEPTH", "speculation.depth_policy"),
    ("SPARKFLASH_DSPARK_MIN_DEPTH", "speculation.min_depth"),
    ("SPARKFLASH_DRAFT_POLICY", "speculation.depth_policy"),
    ("SPARKFLASH_DRAFT_MIN_DEPTH", "speculation.min_depth"),
    ("SPARKFLASH_DSPARK_STEPS", "speculation.dspark_steps"),
    ("SPARKFLASH_BATCH_SPEC", "speculation.batch_spec"),
    (
        "SPARKFLASH_BATCH_SPEC_FLOOR",
        "speculation.batch_spec_floor",
    ),
    ("SPARKFLASH_MTP_FOLD", "speculation.mtp_fold_scale"),
    ("SPARKFLASH_DRAFT", "speculation.enabled"),
    ("SPARKFLASH_DRAFTER", "speculation.drafter"),
    ("SPARKFLASH_DRAFT_WINDOW", "speculation.draft_window"),
    ("SPARKFLASH_SPEC_OPENING", "speculation.opening_memo"),
    ("SPARKFLASH_SPEC_ECHOES", "speculation.echoes"),
    ("SPARKFLASH_SPEC_COPIES", "speculation.copies"),
    ("SPARKFLASH_PROF", "diagnostics.profile"),
    ("SPARKFLASH_SEQUENCE_PARALLEL", "sequence.parallel"),
    ("SPARKFLASH_PLAN_THREADS", "plan.threads"),
    ("SPARKFLASH_SEQUENCE_OVERLAP", "sequence.overlap"),
    ("SPARKFLASH_LAYER_DEVICE", "diagnostics.layer_device"),
    ("SPARKFLASH_CUDA_GRAPH", "diagnostics.cuda_graph"),
    ("SPARKFLASH_PREFILL_SP", "diagnostics.prefill_sp"),
    ("SPARKFLASH_SEG_BLOCKS", "diagnostics.seg_blocks"),
    ("SPARKFLASH_ENGRAM_URING", "diagnostics.engram_uring"),
    ("SPARKFLASH_SEAM_SPLIT", "diagnostics.seam_split"),
    ("SPARKFLASH_ATTN_SPLIT", "diagnostics.attn_split"),
    ("SPARKFLASH_ENGRAM_STAGED", "diagnostics.engram_staged"),
    ("SPARKFLASH_ENGRAM_SPLIT", "diagnostics.engram_split"),
    ("SPARKFLASH_ROWS_RING", "diagnostics.rows_ring"),
    ("SPARKFLASH_ROWS_GROUPS", "diagnostics.rows_groups"),
    ("SPARKFLASH_HEAD_SCREEN", "diagnostics.head_screen"),
    (
        "SPARKFLASH_HEAD_SCREEN_CHECK",
        "diagnostics.head_screen_check",
    ),
    ("SPARKFLASH_EMBED_REPLICA", "diagnostics.embed_replica"),
    ("SPARKFLASH_PREFETCH_WQB", "diagnostics.prefetch_wqb"),
    ("SPARKFLASH_ROWS_SELECT", "diagnostics.rows_select"),
    ("SPARKFLASH_SELECT_TOGETHER", "diagnostics.select_together"),
    ("SPARKFLASH_INDEX_MMA", "diagnostics.index_mma"),
    ("SPARKFLASH_INDEX_MMA_CHECK", "diagnostics.index_mma_check"),
    (
        "SPARKFLASH_MOE_SCALE_RECORDS",
        "diagnostics.moe_scale_records",
    ),
    ("SPARKFLASH_DENSE_SEVEN_BIT", "diagnostics.dense_seven_bit"),
    ("SPARKFLASH_SELECT_SEGMENTS", "diagnostics.select_segments"),
    ("SPARKFLASH_SEAM_ROW_SPLIT", "diagnostics.seam_row_split"),
    ("SPARKFLASH_ROWS_INDEXER", "diagnostics.rows_indexer"),
    ("SPARKFLASH_ROW_TABLE", "diagnostics.row_table"),
    ("SPARKFLASH_PREFIX_CACHE", "diagnostics.prefix_cache"),
    (
        "SPARKFLASH_PREFIX_REUSE_MIN_ROWS",
        "diagnostics.prefix_reuse_min_rows",
    ),
    ("SPARKFLASH_ENGRAM_AHEAD", "diagnostics.engram_ahead"),
    (
        "SPARKFLASH_PREFILL_DECODER_SKIP",
        "diagnostics.prefill_decoder_skip",
    ),
    ("SPARKFLASH_OPT_MOE", "diagnostics.opt_moe"),
    ("SPARKFLASH_OPT_GEMV", "diagnostics.opt_gemv"),
    ("SPARKFLASH_OPT_MISC", "diagnostics.opt_misc"),
    ("SPARKFLASH_OPT_HEAD", "diagnostics.opt_head"),
    ("SPARKFLASH_OPT_ROUTER", "diagnostics.opt_router"),
    ("SPARKFLASH_OPT_SEAMS", "diagnostics.opt_seams"),
    ("SPARKFLASH_ONESHOT", "diagnostics.oneshot"),
    ("SPARKFLASH_OPT_ATTN", "diagnostics.opt_attn"),
    (
        "SPARKFLASH_RESIDENT_ATTENTION",
        "diagnostics.resident_attention",
    ),
    ("SPARKFLASH_OPT_SELECT", "diagnostics.opt_select"),
    ("SPARKFLASH_SELECT_RANK", "diagnostics.select_rank"),
    ("SPARKFLASH_BOUNDARY_TRACE", "diagnostics.boundary_trace"),
    (
        "SPARKFLASH_TP4_BOUNDARY_DIR",
        "diagnostics.tp4_boundary_dir",
    ),
    ("SPARKFLASH_TRACE_POSITIONS", "diagnostics.trace_positions"),
    ("SPARKFLASH_TAP_DUMP", "diagnostics.tap_dump"),
    ("SPARKFLASH_ROUTE_DUMP", "diagnostics.route_dump"),
    ("SPARKFLASH_REDUCE_DUMP", "diagnostics.reduce_dump"),
    (
        "SPARKFLASH_DEVICE_DIFF_DUMP",
        "diagnostics.device_diff_dump",
    ),
    ("SPARKFLASH_ROWS_DUMP", "diagnostics.rows_dump"),
    ("SPARKFLASH_SETUP_TRACE", "diagnostics.setup_trace"),
    ("SPARKFLASH_GENERATE", "diagnostics.generate"),
    ("SPARKFLASH_PRINT_ARGMAX", "diagnostics.print_argmax"),
    ("SPARKFLASH_GROUP_TRACE", "diagnostics.group_trace"),
    ("SPARKFLASH_L2_PREFETCH", "diagnostics.l2_prefetch"),
    ("SPARKFLASH_ENGRAM_CACHE", "diagnostics.engram_cache"),
    (
        "SPARKFLASH_ENGRAM_KEEPALIVE",
        "diagnostics.engram_keepalive",
    ),
    ("SPARKFLASH_ENGRAM_SHARD", "diagnostics.engram_shard"),
    ("SPARKFLASH_ENGRAM_DEDUPE", "diagnostics.engram_dedupe"),
    ("SPARKFLASH_MOE_DEDUP", "diagnostics.moe_dedup"),
    ("SPARKFLASH_INDEX_PACK_APPEND", "prefill.index_pack_append"),
    ("SPARKFLASH_INDEX_PACK_DEDUPE", "prefill.index_pack_dedupe"),
    ("SPARKFLASH_INDEX_PACK_LOG", "prefill.index_pack_log"),
    ("SPARKFLASH_INDEX_PACK_VERIFY", "prefill.index_pack_verify"),
    ("SPARKFLASH_MOE_PLAN_INCTA", "diagnostics.moe_plan_in_cta"),
    ("SPARKFLASH_MOE_PLAN_STATS", "diagnostics.moe_plan_stats"),
    ("SPARKFLASH_MOE_IDS_DUMP", "diagnostics.moe_ids_dump"),
    ("SPARKFLASH_SPEC_BATCH_COST", "speculation.batch_spec_cost"),
    ("SPARKFLASH_SPEC_ROW_MS", "speculation.row_ms"),
    ("SPARKFLASH_SHARED_TP", "diagnostics.shared_tp"),
    (
        "SPARKFLASH_REQUIRE_IO_URING",
        "diagnostics.require_io_uring",
    ),
    ("SPARKFLASH_VISION", "diagnostics.vision"),
    ("SPARKFLASH_BATCH_TRACE", "diagnostics.batch_trace"),
    ("SPARKFLASH_SPEC_TRACE", "diagnostics.spec_trace"),
    ("SPARKFLASH_DEVICE_TRACE", "diagnostics.device_trace"),
    (
        "SPARKFLASH_DEVICE_TRACE_EVENTS",
        "diagnostics.device_trace_events",
    ),
    ("SPARKFLASH_SEAM_REF_HOST", "diagnostics.seam_ref_host"),
    ("SPARKFLASH_SEAM_DEBUG", "diagnostics.seam_debug"),
    (
        "SPARKFLASH_TP4_BOUNDARY_POSITION",
        "diagnostics.tp4_boundary_position",
    ),
    ("SPARKFLASH_TOLERANCE_ARM", "diagnostics.tolerance_arm"),
    ("SPARKFLASH_ROUTER_TWIN", "diagnostics.router_twin"),
    (
        "SPARKFLASH_HEAD_HOST_ASSEMBLY",
        "diagnostics.head_host_assembly",
    ),
    (
        "SPARKFLASH_CRATE_ARITHMETIC",
        "diagnostics.crate_arithmetic",
    ),
    (
        "SPARKFLASH_FORWARD_EVIDENCE",
        "diagnostics.forward_evidence",
    ),
    ("SPARKFLASH_DEVICE_GATHER", "diagnostics.device_gather"),
    ("SPARKFLASH_ENGRAM_DIRECT", "diagnostics.engram_direct"),
    ("SPARKFLASH_DEVICE_DIFF", "diagnostics.device_diff"),
    ("SPARKFLASH_SEAM_WARM", "diagnostics.seam_warm"),
    ("SPARKFLASH_LEAN_HEAD", "diagnostics.lean_head"),
    ("SPARKFLASH_PROBE", "diagnostics.probe"),
    ("SPARKFLASH_TRACE", "diagnostics.trace"),
    ("SPARKFLASH_DRAFT_LOGITS_MMA", "drafter.logits"),
    ("SPARKFLASH_DRAFT_HEAD_TILED", "drafter.head_tiled"),
    ("SPARKFLASH_DRAFT_MARKOV_MMA", "drafter.markov_mma"),
    ("SPARKFLASH_DRAFT_SEQS", "drafter.seqs"),
    ("SPARKFLASH_DRAFT_MOE_DEDUP", "drafter.moe_dedup"),
    ("SPARKFLASH_DSPARK_HEAD_FP8", "drafter.head_fp8"),
    ("SPARKFLASH_DRAFT_WEIGHTS_FP8", "drafter.weights_fp8"),
    ("SPARKFLASH_DRAFT_LOGITS_MMA_ROWS", "drafter.logits_rows"),
    ("SPARKFLASH_DRAFT_SEED_SPLIT", "drafter.seed_split"),
    ("SPARKFLASH_DRAFT_TABLE", "drafter.row_table"),
];

/// Per-model setting names phase 2 replaces, and the neutral name that replaces each.
///
/// A process that sets one is refused at boot with a message naming its replacement; the
/// neutral name writes the same typed field, or the switch the base reads at the point of use.
/// GLM's and Inkling's own names have all moved: both families serve on the base, so their
/// per-model spellings are refused in favour of the shared names below (four of GLM's needed a
/// shared name, added to [ENV_OVERRIDES] with that rename). Three Inkling names chose between
/// walks its deleted crate carried and the base has one of; their refusal says to unset the name
/// rather than naming a replacement. The vision switch's neutral name is the [ENV_OVERRIDES]
/// alias for `diagnostics.vision`.
pub const REFUSED_ENV: &[(&str, &str)] = &[
    ("SPARKFLASH_GLM_SPEC", "SPARKFLASH_DRAFT"),
    ("SPARKFLASH_GLM_SPEC_DEPTH", "SPARKFLASH_DRAFT_DEPTH"),
    ("SPARKFLASH_GLM_DRAFTS", "SPARKFLASH_DRAFT_DRAFTS"),
    ("SPARKFLASH_GLM_DRAFT_POLICY", "SPARKFLASH_DRAFT_POLICY"),
    (
        "SPARKFLASH_GLM_DRAFT_MIN_DEPTH",
        "SPARKFLASH_DRAFT_MIN_DEPTH",
    ),
    // Every `SPARKFLASH_GLM_*` name: GLM serves on the base, so its settings are the shared ones
    // and its per-model spelling is refused wherever the profile is read. The shared name writes
    // the same typed field the alias did.
    ("SPARKFLASH_GLM_PREFILL", "SPARKFLASH_PREFILL"),
    ("SPARKFLASH_GLM_PREFILL_CHUNK", "SPARKFLASH_PREFILL_CHUNK"),
    ("SPARKFLASH_GLM_PREFILL_EXACT", "SPARKFLASH_PREFILL_EXACT"),
    (
        "SPARKFLASH_GLM_PREFILL_DRAFTING",
        "SPARKFLASH_PREFILL_DRAFTING",
    ),
    (
        "SPARKFLASH_GLM_PREFILL_ACTIVATION",
        "SPARKFLASH_PREFILL_ACTIVATION",
    ),
    ("SPARKFLASH_GLM_LATENT_CACHE", "SPARKFLASH_LATENT_CACHE"),
    // GLM's attention-cache spelling moved with the arm: the base reads `attention.latent_cache`
    // from the profile, so the per-model name is refused like its siblings above.
    ("SPARKFLASH_GLM_KV_CACHE", "SPARKFLASH_LATENT_CACHE"),
    ("SPARKFLASH_GLM_DFLASH2", "SPARKFLASH_DRAFTER"),
    ("SPARKFLASH_GLM_PROF", "SPARKFLASH_PROF"),
    ("SPARKFLASH_GLM_KV_CACHE", "SPARKFLASH_LATENT_CACHE"),
    ("SPARKFLASH_QWEN4_SPEC", "SPARKFLASH_DRAFT"),
    ("SPARKFLASH_QWEN4_SPEC_DEPTH", "SPARKFLASH_DRAFT_DEPTH"),
    ("SPARKFLASH_QWEN4_DFLASH2_DEPTH", "SPARKFLASH_DRAFT_POLICY"),
    (
        "SPARKFLASH_QWEN4_DFLASH2_MIN_DEPTH",
        "SPARKFLASH_DRAFT_MIN_DEPTH",
    ),
    // The rest of the deleted Qwen crate's `SPARKFLASH_QWEN4_*` names: every Qwen release serves
    // on the base, so each setting has its shared name (doc 11 S3c).
    ("SPARKFLASH_QWEN4_PREFILL_CHUNK", "SPARKFLASH_PREFILL_CHUNK"),
    ("SPARKFLASH_QWEN4_PREFILL_MMA", "SPARKFLASH_PREFILL_MMA"),
    ("SPARKFLASH_QWEN4_MTP_FOLD", "SPARKFLASH_MTP_FOLD"),
    ("SPARKFLASH_QWEN4_DFLASH2", "SPARKFLASH_DRAFTER"),
    ("SPARKFLASH_QWEN4_PROF", "SPARKFLASH_PROF"),
    ("SPARKFLASH_QWEN4_PROBE", "SPARKFLASH_PROBE"),
    ("SPARKFLASH_QWEN4_TRACE", "SPARKFLASH_TRACE"),
    ("SPARKFLASH_QWEN4_SPEC_TRACE", "SPARKFLASH_SPEC_TRACE"),
    // The packed-weights switch is every packing arm's, not the dense route's.
    ("SPARKFLASH_DENSE_WEIGHTS", "SPARKFLASH_WEIGHT_FORM"),
    ("SPARKFLASH_INKLING_DENSE", "SPARKFLASH_WEIGHT_FORM"),
    // Every `SPARKFLASH_INKLING_*` name the deleted crate read: Inkling serves on the base, so
    // its settings are the shared ones and its per-model spelling is refused wherever the profile
    // is read.
    ("SPARKFLASH_INKLING_DRAFT", "SPARKFLASH_DRAFT"),
    ("SPARKFLASH_INKLING_DRAFT_DEPTH", "SPARKFLASH_DRAFT_DEPTH"),
    ("SPARKFLASH_INKLING_DRAFT_POLICY", "SPARKFLASH_DRAFT_POLICY"),
    (
        "SPARKFLASH_INKLING_DRAFT_MIN_DEPTH",
        "SPARKFLASH_DRAFT_MIN_DEPTH",
    ),
    ("SPARKFLASH_INKLING_PREFILL", "SPARKFLASH_PREFILL_EXACT"),
    (
        "SPARKFLASH_INKLING_PREFILL_CHUNK",
        "SPARKFLASH_PREFILL_CHUNK",
    ),
    ("SPARKFLASH_INKLING_MXFP8", "SPARKFLASH_EXPERT_WALK"),
    (
        "SPARKFLASH_INKLING_PLANES",
        "nothing (unset it): the base's expert passes keep both activation planes",
    ),
    (
        "SPARKFLASH_INKLING_ATTENTION",
        "SPARKFLASH_RELATIVE_ATTENTION",
    ),
    ("SPARKFLASH_INKLING_REWIND", "SPARKFLASH_REWIND"),
    ("SPARKFLASH_INKLING_OVERLAP", "SPARKFLASH_SEQUENCE_OVERLAP"),
    ("SPARKFLASH_INKLING_TRACE", "SPARKFLASH_PROF"),
    (
        "SPARKFLASH_INKLING_CONVERTED_DIR",
        "SPARKFLASH_CONVERTED_DIR",
    ),
    ("SPARKFLASH_INKLING_VISION", "SPARKFLASH_VISION"),
    ("SPARKFLASH_INKLING_DRAFT_WINDOW", "SPARKFLASH_DRAFT_WINDOW"),
    (
        "SPARKFLASH_INKLING_RESIDUAL_CHAIN",
        "nothing (unset it): the base's block residual has one walk",
    ),
    // It served a family with a typed pack on the base instead; Qwen3.8 NVFP4, the family it was
    // for, serves on the base by its registration (doc 11 C1), so the switch selects nothing.
    (
        "SPARKFLASH_ON_BASE",
        "nothing (unset it): a family the base serves is served there by its registration",
    ), // The Qwen typed pack's rank-file directory: every Qwen release serves on the base (doc 11
    // C1, C2a, C2b), which reads its rank files from the shared name.
    ("SPARKFLASH_QWEN_CONVERTED_DIR", "SPARKFLASH_CONVERTED_DIR"),
];

/// The per-model prefixes of the crates that are gone (GLM, Qwen and Inkling serve on the base).
/// Every name under them that a crate read is in [REFUSED_ENV] with its shared name; any other
/// name under them names no switch at all, and a process environment holding one is refused
/// rather than ignored (doc 11 S3c): the launcher forwards none of them.
pub const RETIRED_PREFIXES: &[&str] = &[
    "SPARKFLASH_GLM_",
    "SPARKFLASH_QWEN4_",
    "SPARKFLASH_QWEN_",
    "SPARKFLASH_INKLING_",
];

/// Reads and writes one `Option<bool>` field of a [ModelProfile].
type BoolField = fn(&mut ModelProfile) -> &mut Option<bool>;
/// Reads and writes one `Option<usize>` field of a [ModelProfile].
type CountField = fn(&mut ModelProfile) -> &mut Option<usize>;
/// Reads and writes one `Option<f32>` field of a [ModelProfile].
type F32Field = fn(&mut ModelProfile) -> &mut Option<f32>;
/// Reads and writes one `Option<f64>` field of a [ModelProfile].
type F64Field = fn(&mut ModelProfile) -> &mut Option<f64>;
/// Reads and writes one `Option<String>` field of a [ModelProfile].
type TextField = fn(&mut ModelProfile) -> &mut Option<String>;

/// The boolean fields an [ENV_OVERRIDES] alias writes.
const BOOL_FIELDS: &[(&str, BoolField)] = &[
    ("diagnostics.setup_trace", |p| {
        &mut p.diagnostics.setup_trace
    }),
    ("prefill.enabled", |p| &mut p.prefill.enabled),
    ("prefill.exact", |p| &mut p.prefill.exact),
    ("prefill.row_invariant", |p| &mut p.prefill.row_invariant),
    ("prefill.moe_merge", |p| &mut p.prefill.moe_merge),
    ("prefill.decoder_stair", |p| &mut p.prefill.decoder_stair),
    ("prefill.warmup", |p| &mut p.prefill.warmup),
    ("prefill.tick_ahead", |p| &mut p.prefill.tick_ahead),
    ("prefill.tensor_cores", |p| &mut p.prefill.tensor_cores),
    ("prefill.drafting_prompt", |p| {
        &mut p.prefill.drafting_prompt
    }),
    ("decode.tensor_cores", |p| &mut p.decode.tensor_cores),
    ("speculation.enabled", |p| &mut p.speculation.enabled),
    ("speculation.batch_spec", |p| &mut p.speculation.batch_spec),
    ("speculation.opening_memo", |p| {
        &mut p.speculation.opening_memo
    }),
    ("speculation.echoes", |p| &mut p.speculation.echoes),
    ("sequence.parallel", |p| &mut p.sequence.parallel),
    ("sequence.overlap", |p| &mut p.sequence.overlap),
    ("diagnostics.profile", |p| &mut p.diagnostics.profile),
    ("diagnostics.trace", |p| &mut p.diagnostics.trace),
    ("diagnostics.spec_trace", |p| &mut p.diagnostics.spec_trace),
    ("diagnostics.forward_evidence", |p| {
        &mut p.diagnostics.forward_evidence
    }),
    ("diagnostics.device_gather", |p| {
        &mut p.diagnostics.device_gather
    }),
    ("diagnostics.engram_direct", |p| {
        &mut p.diagnostics.engram_direct
    }),
    ("diagnostics.device_diff", |p| {
        &mut p.diagnostics.device_diff
    }),
    ("diagnostics.seam_warm", |p| &mut p.diagnostics.seam_warm),
    ("diagnostics.lean_head", |p| &mut p.diagnostics.lean_head),
    ("diagnostics.prefill_sp", |p| &mut p.diagnostics.prefill_sp),
    ("diagnostics.engram_uring", |p| {
        &mut p.diagnostics.engram_uring
    }),
    ("diagnostics.seam_split", |p| &mut p.diagnostics.seam_split),
    ("diagnostics.attn_split", |p| &mut p.diagnostics.attn_split),
    ("diagnostics.engram_staged", |p| {
        &mut p.diagnostics.engram_staged
    }),
    ("diagnostics.engram_split", |p| {
        &mut p.diagnostics.engram_split
    }),
    ("diagnostics.rows_ring", |p| &mut p.diagnostics.rows_ring),
    ("diagnostics.rows_groups", |p| {
        &mut p.diagnostics.rows_groups
    }),
    ("diagnostics.head_screen", |p| {
        &mut p.diagnostics.head_screen
    }),
    ("diagnostics.head_screen_check", |p| {
        &mut p.diagnostics.head_screen_check
    }),
    ("diagnostics.embed_replica", |p| {
        &mut p.diagnostics.embed_replica
    }),
    ("diagnostics.prefetch_wqb", |p| {
        &mut p.diagnostics.prefetch_wqb
    }),
    ("diagnostics.rows_select", |p| {
        &mut p.diagnostics.rows_select
    }),
    ("diagnostics.select_together", |p| {
        &mut p.diagnostics.select_together
    }),
    ("diagnostics.index_mma", |p| &mut p.diagnostics.index_mma),
    ("diagnostics.index_mma_check", |p| {
        &mut p.diagnostics.index_mma_check
    }),
    ("diagnostics.moe_scale_records", |p| {
        &mut p.diagnostics.moe_scale_records
    }),
    ("diagnostics.dense_seven_bit", |p| {
        &mut p.diagnostics.dense_seven_bit
    }),
    ("diagnostics.select_segments", |p| {
        &mut p.diagnostics.select_segments
    }),
    ("diagnostics.seam_row_split", |p| {
        &mut p.diagnostics.seam_row_split
    }),
    ("diagnostics.rows_indexer", |p| {
        &mut p.diagnostics.rows_indexer
    }),
    ("diagnostics.row_table", |p| &mut p.diagnostics.row_table),
    ("diagnostics.prefix_cache", |p| {
        &mut p.diagnostics.prefix_cache
    }),
    ("diagnostics.engram_ahead", |p| {
        &mut p.diagnostics.engram_ahead
    }),
    ("diagnostics.prefill_decoder_skip", |p| {
        &mut p.diagnostics.prefill_decoder_skip
    }),
    ("diagnostics.opt_moe", |p| &mut p.diagnostics.opt_moe),
    ("diagnostics.opt_gemv", |p| &mut p.diagnostics.opt_gemv),
    ("diagnostics.opt_misc", |p| &mut p.diagnostics.opt_misc),
    ("diagnostics.opt_head", |p| &mut p.diagnostics.opt_head),
    ("diagnostics.opt_router", |p| &mut p.diagnostics.opt_router),
    ("diagnostics.opt_seams", |p| &mut p.diagnostics.opt_seams),
    ("diagnostics.oneshot", |p| &mut p.diagnostics.oneshot),
    ("diagnostics.opt_attn", |p| &mut p.diagnostics.opt_attn),
    ("diagnostics.opt_select", |p| &mut p.diagnostics.opt_select),
    ("diagnostics.resident_attention", |p| {
        &mut p.diagnostics.resident_attention
    }),
    ("runtime.constrained", |p| &mut p.runtime.constrained),
    ("diagnostics.select_rank", |p| {
        &mut p.diagnostics.select_rank
    }),
    ("diagnostics.generate", |p| &mut p.diagnostics.generate),
    ("diagnostics.print_argmax", |p| {
        &mut p.diagnostics.print_argmax
    }),
    ("diagnostics.group_trace", |p| {
        &mut p.diagnostics.group_trace
    }),
    ("diagnostics.l2_prefetch", |p| {
        &mut p.diagnostics.l2_prefetch
    }),
    ("diagnostics.engram_cache", |p| {
        &mut p.diagnostics.engram_cache
    }),
    ("diagnostics.engram_keepalive", |p| {
        &mut p.diagnostics.engram_keepalive
    }),
    ("diagnostics.shared_tp", |p| &mut p.diagnostics.shared_tp),
    ("diagnostics.require_io_uring", |p| {
        &mut p.diagnostics.require_io_uring
    }),
    ("diagnostics.vision", |p| &mut p.diagnostics.vision),
    ("diagnostics.batch_trace", |p| {
        &mut p.diagnostics.batch_trace
    }),
    ("diagnostics.device_trace", |p| {
        &mut p.diagnostics.device_trace
    }),
    ("diagnostics.seam_ref_host", |p| {
        &mut p.diagnostics.seam_ref_host
    }),
    ("diagnostics.seam_debug", |p| &mut p.diagnostics.seam_debug),
    ("diagnostics.router_twin", |p| {
        &mut p.diagnostics.router_twin
    }),
    ("diagnostics.head_host_assembly", |p| {
        &mut p.diagnostics.head_host_assembly
    }),
    ("diagnostics.crate_arithmetic", |p| {
        &mut p.diagnostics.crate_arithmetic
    }),
    ("runtime.arena_mmap", |p| &mut p.runtime.arena_mmap),
    ("runtime.arena_hostmapped", |p| {
        &mut p.runtime.arena_hostmapped
    }),
    ("runtime.verify_weights", |p| &mut p.runtime.verify_weights),
    ("drafter.head_tiled", |p| &mut p.drafter.head_tiled),
    ("drafter.markov_mma", |p| &mut p.drafter.markov_mma),
    ("drafter.moe_dedup", |p| &mut p.drafter.moe_dedup),
    ("drafter.head_fp8", |p| &mut p.drafter.head_fp8),
    ("drafter.weights_fp8", |p| &mut p.drafter.weights_fp8),
    ("drafter.seed_split", |p| &mut p.drafter.seed_split),
    ("drafter.row_table", |p| &mut p.drafter.row_table),
];

/// The count fields an [ENV_OVERRIDES] alias writes.
const COUNT_FIELDS: &[(&str, CountField)] = &[
    ("runtime.context_tokens", |p| &mut p.runtime.context_tokens),
    ("runtime.concurrency", |p| &mut p.runtime.concurrency),
    ("runtime.lane_memory_mb", |p| &mut p.runtime.lane_memory_mb),
    ("runtime.mem_floor_gib", |p| &mut p.runtime.mem_floor_gib),
    ("runtime.rows", |p| &mut p.runtime.rows),
    ("runtime.rows_from", |p| &mut p.runtime.rows_from),
    ("prefill.chunk", |p| &mut p.prefill.chunk),
    ("prefill.chunk_busy", |p| &mut p.prefill.chunk_busy),
    ("prefill.expert_down_bands", |p| {
        &mut p.prefill.expert_down_bands
    }),
    ("prefill.exact_busy", |p| &mut p.prefill.exact_busy),
    ("prefill.read_threads", |p| &mut p.prefill.read_threads),
    ("prefill.bulk_ctas", |p| &mut p.prefill.bulk_ctas),
    ("prefill.bulk_min", |p| &mut p.prefill.bulk_min),
    ("prefill.ways", |p| &mut p.prefill.ways),
    ("prefill.pair", |p| &mut p.prefill.pair),
    ("prefill.warmup_steps", |p| &mut p.prefill.warmup_steps),
    ("speculation.drafts", |p| &mut p.speculation.drafts),
    ("speculation.depth", |p| &mut p.speculation.depth),
    ("speculation.dspark_k", |p| &mut p.speculation.dspark_k),
    ("speculation.dspark_steps", |p| {
        &mut p.speculation.dspark_steps
    }),
    ("speculation.min_depth", |p| &mut p.speculation.min_depth),
    ("speculation.draft_window", |p| {
        &mut p.speculation.draft_window
    }),
    ("diagnostics.seg_blocks", |p| &mut p.diagnostics.seg_blocks),
    ("diagnostics.prefix_reuse_min_rows", |p| {
        &mut p.diagnostics.prefix_reuse_min_rows
    }),
    ("diagnostics.tp4_boundary_position", |p| {
        &mut p.diagnostics.tp4_boundary_position
    }),
    ("drafter.seqs", |p| &mut p.drafter.seqs),
    ("drafter.logits_rows", |p| &mut p.drafter.logits_rows),
    ("plan.threads", |p| &mut p.plan.threads),
];

/// The float fields an [ENV_OVERRIDES] alias writes.
const F32_FIELDS: &[(&str, F32Field)] = &[("speculation.mtp_fold_scale", |p| {
    &mut p.speculation.mtp_fold_scale
})];

/// The double fields an [ENV_OVERRIDES] alias writes.
const F64_FIELDS: &[(&str, F64Field)] = &[
    ("speculation.batch_spec_floor", |p| {
        &mut p.speculation.batch_spec_floor
    }),
    ("prefill.decode_share", |p| &mut p.prefill.decode_share),
    ("runtime.memory_utilization", |p| {
        &mut p.runtime.memory_utilization
    }),
    ("prefill.deadline_ms", |p| &mut p.prefill.deadline_ms),
];

/// The text fields an [ENV_OVERRIDES] alias writes.
const TEXT_FIELDS: &[(&str, TextField)] = &[
    ("runtime.converted_dir", |p| &mut p.runtime.converted_dir),
    ("speculation.drafter", |p| &mut p.speculation.drafter),
    ("speculation.batch_spec_cost", |p| {
        &mut p.speculation.batch_spec_cost
    }),
    ("speculation.row_ms", |p| &mut p.speculation.row_ms),
    ("speculation.copies", |p| &mut p.speculation.copies),
    ("diagnostics.layer_device", |p| {
        &mut p.diagnostics.layer_device
    }),
    ("diagnostics.cuda_graph", |p| &mut p.diagnostics.cuda_graph),
    ("diagnostics.boundary_trace", |p| {
        &mut p.diagnostics.boundary_trace
    }),
    ("diagnostics.tp4_boundary_dir", |p| {
        &mut p.diagnostics.tp4_boundary_dir
    }),
    ("diagnostics.trace_positions", |p| {
        &mut p.diagnostics.trace_positions
    }),
    ("diagnostics.tap_dump", |p| &mut p.diagnostics.tap_dump),
    ("diagnostics.route_dump", |p| &mut p.diagnostics.route_dump),
    ("diagnostics.reduce_dump", |p| {
        &mut p.diagnostics.reduce_dump
    }),
    ("diagnostics.device_diff_dump", |p| {
        &mut p.diagnostics.device_diff_dump
    }),
    ("diagnostics.rows_dump", |p| &mut p.diagnostics.rows_dump),
    ("diagnostics.tolerance_arm", |p| {
        &mut p.diagnostics.tolerance_arm
    }),
    ("diagnostics.engram_shard", |p| {
        &mut p.diagnostics.engram_shard
    }),
    ("diagnostics.engram_dedupe", |p| {
        &mut p.diagnostics.engram_dedupe
    }),
    ("diagnostics.moe_dedup", |p| &mut p.diagnostics.moe_dedup),
    ("prefill.index_pack_append", |p| {
        &mut p.prefill.index_pack_append
    }),
    ("prefill.index_pack_dedupe", |p| {
        &mut p.prefill.index_pack_dedupe
    }),
    ("prefill.index_pack_log", |p| &mut p.prefill.index_pack_log),
    ("prefill.index_pack_verify", |p| {
        &mut p.prefill.index_pack_verify
    }),
    ("diagnostics.moe_plan_in_cta", |p| {
        &mut p.diagnostics.moe_plan_in_cta
    }),
    ("diagnostics.moe_plan_stats", |p| {
        &mut p.diagnostics.moe_plan_stats
    }),
    ("diagnostics.moe_ids_dump", |p| {
        &mut p.diagnostics.moe_ids_dump
    }),
    ("diagnostics.device_trace_events", |p| {
        &mut p.diagnostics.device_trace_events
    }),
];

/// The one refusal for a non-DeepSeek arm whose decode is the row GEMV.
///
/// Every released arm except DeepSeek measured its tensor-core decode under the written speed
/// rule and kept the row GEMV (docs/NUMERICS.md). The message is the same on every arm and cites
/// that arm's report, so an operator reads one shape: `decode.tensor_cores = true` is refused,
/// and unsetting it (or `off`) runs the arithmetic the reference describes.
///
/// # Errors
/// `profile.decode.tensor_cores` is `Some(true)`.
pub fn refuse_tensor_core_decode(
    arm: &str,
    model: &str,
    report: &str,
    profile: &ModelProfile,
) -> Result<(), String> {
    if profile.decode.tensor_cores != Some(true) {
        return Ok(());
    }
    Err(format!(
        "the {arm} arm ({model}) serves its decode on the row GEMV since the speed rule ({report}); \
         the tensor-core decode route is measured and held back. Unset SPARKFLASH_DECODE_MMA, or \
         set it to off, to run the arithmetic the reference describes"
    ))
}

/// One image a stated stack never launches: its switch, what it is, and the profile field that
/// asks for it.
pub type UnreachedImage = (
    &'static str,
    &'static str,
    fn(&ModelProfile) -> Option<bool>,
);

/// The optional images a stated walk never launches: each one's switch, its image, and its field.
///
/// A stated stack's description states its producer's wiring, so every block runs the stated
/// bodies. It decodes, verifies, prefills and drafts on the shared `sparkflash_ops` bodies, and
/// none of these images is launched there; each serves the release's own walk. The one-shot
/// collective (`diagnostics.oneshot`) and its two-shot split are reached through the stated
/// reduce, so they are not listed.
pub const STATED_UNREACHED_IMAGES: &[UnreachedImage] = &[
    ("SPARKFLASH_OPT_MOE", "the opt MoE image", |p| {
        p.diagnostics.opt_moe
    }),
    ("SPARKFLASH_OPT_GEMV", "the opt GEMV image", |p| {
        p.diagnostics.opt_gemv
    }),
    ("SPARKFLASH_OPT_MISC", "the opt misc image", |p| {
        p.diagnostics.opt_misc
    }),
    ("SPARKFLASH_OPT_HEAD", "the opt head image", |p| {
        p.diagnostics.opt_head
    }),
    ("SPARKFLASH_OPT_ROUTER", "the opt router image", |p| {
        p.diagnostics.opt_router
    }),
    ("SPARKFLASH_OPT_SEAMS", "the opt seam image", |p| {
        p.diagnostics.opt_seams
    }),
    ("SPARKFLASH_OPT_ATTN", "the opt attention image", |p| {
        p.diagnostics.opt_attn
    }),
    ("SPARKFLASH_OPT_SELECT", "the opt select image", |p| {
        p.diagnostics.opt_select
    }),
];

/// The one refusal for a stated stack asked to run an image its walk never launches.
///
/// Asking for one of [STATED_UNREACHED_IMAGES] (`= 1`) on a stated stack would be accepted and
/// ignored, so it is refused by name. Turning one off (`= 0`) asks for what the stated walk
/// already does, and is accepted, as `SPARKFLASH_DECODE_MMA=off` is on a row-GEMV arm.
///
/// # Errors
/// One of those fields is `Some(true)`.
pub fn refuse_stated_unreached_images(model: &str, profile: &ModelProfile) -> Result<(), String> {
    let asked: Vec<(&str, &str)> = STATED_UNREACHED_IMAGES
        .iter()
        .filter(|(_, _, field)| field(profile) == Some(true))
        .map(|(name, image, _)| (*name, *image))
        .collect();
    let Some(&(name, image)) = asked.first() else {
        return Ok(());
    };
    let names: Vec<&str> = asked.iter().map(|(name, _)| *name).collect();
    Err(format!(
        "{name}=1 asks for {image}, which {model} never runs: its description states its \
         producer's wiring, so every block runs the stated bodies (asked for: {}). Unset each, or \
         set it to 0, to run what the stated walk runs",
        names.join(", ")
    ))
}

/// The fields whose override value names one of a closed set of variants.
#[cfg(test)]
const ENUM_FIELDS: &[&str] = &[
    "prefill.activation",
    "sampling.thinking_greedy",
    "prefill.expert_slot_rows",
    "attention.latent_cache",
    "numerics.activations",
    "diagnostics.probe",
    "drafter.logits",
    "speculation.depth_policy",
];

impl ModelProfile {
    /// Parse a profile from TOML, refusing unknown keys.
    ///
    /// # Errors
    /// A syntax error, an unknown key or an unknown enum value.
    pub fn from_toml(text: &str) -> Result<Self, ProfileError> {
        let profile: Self =
            toml::from_str(text).map_err(|error| ProfileError::Parse(error.to_string()))?;
        crate::defaults::check_profile(&profile, text)?;
        profile.validate()?;
        Ok(profile)
    }

    /// Read a profile from a file.
    ///
    /// # Errors
    /// A read error, or as [Self::from_toml].
    pub fn load(path: &Path) -> Result<Self, ProfileError> {
        let text = std::fs::read_to_string(path).map_err(|source| ProfileError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_toml(&text)
    }

    /// Refuse an internally inconsistent profile.
    ///
    /// # Errors
    /// A zero width, a chunk that is not a multiple of the 64-token granularity, a draft depth
    /// of zero, a non-positive fold scale, or a cost-model value that is not the shape it names.
    pub fn validate(&self) -> Result<(), ProfileError> {
        if self.runtime.context_tokens == Some(0) {
            return Err(ProfileError::Invalid(
                "runtime.context_tokens is zero".to_owned(),
            ));
        }
        if self.runtime.concurrency == Some(0) {
            return Err(ProfileError::Invalid(
                "runtime.concurrency is zero".to_owned(),
            ));
        }
        if let Some(share) = self.runtime.memory_utilization
            && !(share > 0.0 && share <= 1.0)
        {
            return Err(ProfileError::Invalid(format!(
                "runtime.memory_utilization {share} is not a share of the node's memory in (0, 1]"
            )));
        }
        if let Some(chunk) = self.prefill.chunk
            && (chunk == 0 || !chunk.is_multiple_of(64))
        {
            return Err(ProfileError::Invalid(format!(
                "prefill.chunk {chunk} is not a positive multiple of 64"
            )));
        }
        self.sampling.validate()?;
        if self.speculation.depth == Some(0) {
            return Err(ProfileError::Invalid(
                "speculation.depth is zero".to_owned(),
            ));
        }
        if let Some(scale) = self.speculation.mtp_fold_scale
            && (!scale.is_finite() || scale <= 0.0)
        {
            return Err(ProfileError::Invalid(format!(
                "speculation.mtp_fold_scale {scale} is not a positive finite number"
            )));
        }
        if let Some(text) = self.speculation.copies.as_deref() {
            crate::copies::CopyParts::parse(text).map_err(ProfileError::Invalid)?;
        }
        // The two WS4 model knobs are text so one env value can carry the whole model; an
        // out-of-domain value is refused here rather than silently falling back to the engine's
        // default, which would run the control arm under a name that says otherwise.
        if let Some(text) = self
            .speculation
            .row_ms
            .as_deref()
            .filter(|text| !text.is_empty())
        {
            let value = text.trim().parse::<f64>().map_err(|_| {
                ProfileError::Invalid(format!(
                    "speculation.row_ms {text:?} is not a number of milliseconds"
                ))
            })?;
            if !value.is_finite() || value < 0.0 {
                return Err(ProfileError::Invalid(format!(
                    "speculation.row_ms {text:?} is not a non-negative finite number"
                )));
            }
        }
        if let Some(text) = self
            .speculation
            .batch_spec_cost
            .as_deref()
            .filter(|text| !text.is_empty())
        {
            let parts = text
                .split(',')
                .map(|part| part.trim().parse::<f64>())
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| {
                    ProfileError::Invalid(format!(
                        "speculation.batch_spec_cost {text:?} is not comma-separated milliseconds"
                    ))
                })?;
            if (parts.len() != 4 && parts.len() != 5)
                || parts.iter().any(|ms| !ms.is_finite() || *ms < 0.0)
            {
                return Err(ProfileError::Invalid(format!(
                    "speculation.batch_spec_cost {text:?} needs four or five non-negative finite numbers"
                )));
            }
        }
        Ok(())
    }

    /// Apply environment overrides, refusing values outside a field's domain.
    ///
    /// # Errors
    /// A malformed number, a switch other than 0, 1, off or on, or an unknown probe or activation
    /// name.
    pub fn apply_env(
        &mut self,
        lookup: impl Fn(&str) -> Option<String>,
    ) -> Result<(), ProfileError> {
        let mut refused = None;
        for (name, replacement) in REFUSED_ENV {
            if let Some(value) = lookup(name)
                && refused.is_none()
            {
                refused = Some(ProfileError::Refused {
                    name,
                    value,
                    replacement,
                });
            }
        }
        for (name, _) in ENV_OVERRIDES {
            if let Some(value) = lookup(name) {
                self.apply_one(name, &value)?;
            }
        }
        self.validate()?;
        match refused {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Apply the process environment.
    ///
    /// # Errors
    /// As [Self::apply_env].
    pub fn apply_process_env(&mut self) -> Result<(), ProfileError> {
        self.apply_env(|name| std::env::var(name).ok())?;
        refuse_unread(std::env::vars_os().filter_map(|(name, value)| {
            Some((
                name.into_string().ok()?,
                value.to_string_lossy().into_owned(),
            ))
        }))
    }

    fn apply_one(&mut self, name: &'static str, value: &str) -> Result<(), ProfileError> {
        let field = ENV_OVERRIDES
            .iter()
            .find(|(candidate, _)| *candidate == name)
            .map_or("unknown", |(_, field)| *field);
        if let Some((_, target)) = BOOL_FIELDS
            .iter()
            .find(|(candidate, _)| *candidate == field)
        {
            *target(self) = Some(parse_bool(name, value, field)?);
            return Ok(());
        }
        if let Some((_, target)) = COUNT_FIELDS
            .iter()
            .find(|(candidate, _)| *candidate == field)
        {
            *target(self) = Some(parse_usize(name, value, field)?);
            return Ok(());
        }
        // `sum` is the spelling the Qwen arm has always documented for this switch (it means the
        // plain sum of the hyper-connection streams, a scale of one); anything else is the scale
        // itself. Without this the one value the arm accepts could not pass the typed path at all:
        // it parsed as a float and failed with "a positive number".
        if field == "speculation.mtp_fold_scale" && value == "sum" {
            self.speculation.mtp_fold_scale = Some(1.0);
            return Ok(());
        }
        if let Some((_, target)) = F32_FIELDS.iter().find(|(candidate, _)| *candidate == field) {
            *target(self) = Some(parse_float(name, value, field)?);
            return Ok(());
        }
        if let Some((_, target)) = F64_FIELDS.iter().find(|(candidate, _)| *candidate == field) {
            *target(self) = Some(f64::from(parse_float(name, value, field)?));
            return Ok(());
        }
        if let Some((_, target)) = TEXT_FIELDS
            .iter()
            .find(|(candidate, _)| *candidate == field)
        {
            *target(self) = Some(value.to_owned());
            return Ok(());
        }
        match field {
            "sampling.thinking_greedy" => {
                self.sampling.thinking_greedy = Some(match value {
                    "honour" => ThinkingGreedy::Honour,
                    "recipe" => ThinkingGreedy::Recipe,
                    other => return Err(env_error(name, other, field, "honour or recipe")),
                });
            }
            "prefill.activation" => {
                self.prefill.activation = Some(match value {
                    "fp8" => ActivationMode::Fp8,
                    "split" => ActivationMode::Split,
                    "bf16" => ActivationMode::Bf16,
                    other => return Err(env_error(name, other, field, "fp8, split or bf16")),
                });
            }
            "prefill.expert_slot_rows" => {
                self.prefill.expert_slot_rows = Some(match value {
                    "f32" => SlotRows::F32,
                    "bf16" => SlotRows::Bf16,
                    other => return Err(env_error(name, other, field, "f32 or bf16")),
                });
            }
            "attention.latent_cache" => {
                self.attention.latent_cache = Some(match value {
                    "auto" => LatentCacheMode::Auto,
                    "f32" => LatentCacheMode::F32,
                    "fp8" => LatentCacheMode::Fp8,
                    other => return Err(env_error(name, other, field, "auto, f32 or fp8")),
                });
            }
            "numerics.activations" => {
                self.numerics.activations = Some(match value {
                    "release" => ActivationsMode::Release,
                    "wide" => ActivationsMode::Wide,
                    other => return Err(env_error(name, other, field, "release or wide")),
                });
            }
            "diagnostics.probe" => {
                self.diagnostics.probe = Some(match value {
                    "0" | "off" => ProbeMode::Off,
                    "1" | "finite" => ProbeMode::Finite,
                    "hash" => ProbeMode::Hash,
                    "dump" => ProbeMode::Dump,
                    other => return Err(env_error(name, other, field, "0, 1, hash or dump")),
                });
            }
            "speculation.depth_policy" => {
                self.speculation.depth_policy = Some(match value {
                    "adaptive" | "auto" => DepthMode::Adaptive,
                    "fixed" => DepthMode::Fixed,
                    other => {
                        return Err(env_error(name, other, field, "adaptive or fixed"));
                    }
                });
            }
            "drafter.logits" => {
                self.drafter.logits = Some(match value {
                    "0" | "simt" => DraftLogitsKernel::Simt,
                    "1" | "on" | "bf16" => DraftLogitsKernel::Bf16,
                    "fp8" => DraftLogitsKernel::Fp8,
                    other => {
                        return Err(env_error(name, other, field, "0, bf16 or fp8"));
                    }
                });
            }
            other => return Err(ProfileError::Invalid(format!("no override for {other}"))),
        }
        Ok(())
    }

    /// Render the resolved profile as TOML for the boot log.
    ///
    /// # Errors
    /// A serialization failure, which cannot happen for this plain struct.
    pub fn to_toml(&self) -> Result<String, ProfileError> {
        toml::to_string_pretty(self).map_err(|error| ProfileError::Parse(error.to_string()))
    }

    /// A one-block boot summary: every set field, with its typed value.
    #[must_use]
    pub fn boot_summary(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "sparkflash profile (model={}, family={}, weights={})",
            self.model.as_deref().unwrap_or("-"),
            self.family.as_deref().unwrap_or("-"),
            self.weights.as_deref().unwrap_or("-")
        );
        let mut rows = BTreeMap::new();
        macro_rules! row {
            ($key:literal, $value:expr) => {
                if let Some(value) = $value {
                    rows.insert($key, format!("{value:?}"));
                }
            };
        }
        row!("runtime.context_tokens", self.runtime.context_tokens);
        row!("runtime.concurrency", self.runtime.concurrency);
        row!("runtime.kv_budget_gib", self.runtime.kv_budget_gib);
        row!("runtime.device", self.runtime.device);
        row!("prefill.enabled", self.prefill.enabled);
        row!("prefill.chunk", self.prefill.chunk);
        row!("prefill.tensor_cores", self.prefill.tensor_cores);
        row!("prefill.activation", self.prefill.activation);
        row!(
            "sampling.thinking_temperature",
            self.sampling.thinking_temperature
        );
        row!(
            "sampling.thinking_top_p_floor",
            self.sampling.thinking_top_p_floor
        );
        row!("sampling.thinking_greedy", self.sampling.thinking_greedy);
        row!(
            "sampling.ignore_generation_keys",
            &self.sampling.ignore_generation_keys
        );
        row!("prefill.expert_slot_rows", self.prefill.expert_slot_rows);
        row!("prefill.exact", self.prefill.exact);
        row!("prefill.row_invariant", self.prefill.row_invariant);
        row!("prefill.drafting_prompt", self.prefill.drafting_prompt);
        row!("decode.tensor_cores", self.decode.tensor_cores);
        row!("attention.latent_cache", self.attention.latent_cache);
        row!("numerics.activations", self.numerics.activations);
        row!("attention.selected_tokens", self.attention.selected_tokens);
        row!("speculation.enabled", self.speculation.enabled);
        row!("speculation.depth", self.speculation.depth);
        row!(
            "speculation.mtp_fold_scale",
            self.speculation.mtp_fold_scale
        );
        row!("speculation.drafter", self.speculation.drafter.as_deref());
        row!("drafter.logits", self.drafter.logits);
        row!("drafter.head_tiled", self.drafter.head_tiled);
        row!("drafter.markov_mma", self.drafter.markov_mma);
        row!("drafter.seqs", self.drafter.seqs);
        row!("drafter.moe_dedup", self.drafter.moe_dedup);
        row!("drafter.head_fp8", self.drafter.head_fp8);
        row!("drafter.weights_fp8", self.drafter.weights_fp8);
        row!("drafter.logits_rows", self.drafter.logits_rows);
        row!("drafter.seed_split", self.drafter.seed_split);
        row!("drafter.row_table", self.drafter.row_table);
        row!("sequence.parallel", self.sequence.parallel);
        row!("sequence.overlap", self.sequence.overlap);
        row!("diagnostics.profile", self.diagnostics.profile);
        row!("diagnostics.probe", self.diagnostics.probe);
        row!("diagnostics.trace", self.diagnostics.trace);
        row!("diagnostics.spec_trace", self.diagnostics.spec_trace);
        for (key, value) in rows {
            let _ = writeln!(out, "  {key} = {value}");
        }
        out
    }
}

fn parse_usize(
    name: &'static str,
    value: &str,
    field: &'static str,
) -> Result<usize, ProfileError> {
    value
        .parse()
        .map_err(|_| env_error(name, value, field, "a non-negative integer"))
}

fn parse_float(name: &'static str, value: &str, field: &'static str) -> Result<f32, ProfileError> {
    value
        .parse()
        .map_err(|_| env_error(name, value, field, "a positive number"))
}

fn parse_bool(name: &'static str, value: &str, field: &'static str) -> Result<bool, ProfileError> {
    match value {
        "1" | "true" | "on" => Ok(true),
        "0" | "false" | "off" => Ok(false),
        other => Err(env_error(name, other, field, "0 or 1 (off or on)")),
    }
}

fn env_error(
    name: &'static str,
    value: &str,
    field: &'static str,
    expected: &'static str,
) -> ProfileError {
    ProfileError::Env {
        name,
        value: value.to_owned(),
        field,
        expected,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PROFILE: &str = r#"
family = "qwen4-exp"
weights = "qwen3.8-flash-next-nvfp4"

[runtime]
context_tokens = 262144
concurrency = 2

[prefill]
enabled = true
chunk = 4096
tensor_cores = true
activation = "split"

[attention]
latent_cache = "auto"

[diagnostics]
probe = "hash"
"#;

    #[test]
    fn a_typed_profile_parses_and_prints_every_set_field() {
        let profile = ModelProfile::from_toml(PROFILE).expect("the profile parses");
        assert_eq!(profile.prefill.activation, Some(ActivationMode::Split));
        assert_eq!(profile.diagnostics.probe, Some(ProbeMode::Hash));
        let summary = profile.boot_summary();
        assert!(summary.contains("prefill.chunk = 4096"), "{summary}");
        assert!(summary.contains("diagnostics.probe = Hash"), "{summary}");
    }

    #[test]
    fn a_stated_stack_refuses_the_images_it_never_runs_by_name() {
        let with = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
                .collect();
            let mut profile = ModelProfile::from_toml(PROFILE).expect("the profile parses");
            profile
                .apply_env(|name| {
                    pairs
                        .iter()
                        .find(|(key, _)| key == name)
                        .map(|(_, value)| value.clone())
                })
                .expect("the overrides apply");
            profile
        };
        // Unset, and every image turned off, run what the stated walk runs.
        refuse_stated_unreached_images("m", &with(&[])).expect("nothing asked for");
        let off: Vec<(&str, &str)> = STATED_UNREACHED_IMAGES
            .iter()
            .map(|(name, _, _)| (*name, "0"))
            .collect();
        refuse_stated_unreached_images("m", &with(&off)).expect("off is what runs");
        // Each one asked for is refused, naming its switch and the opt-out.
        for (name, image, _) in STATED_UNREACHED_IMAGES {
            let error = refuse_stated_unreached_images("m", &with(&[(name, "1")])).expect_err(name);
            assert!(
                error.starts_with(&format!("{name}=1 asks for {image}")),
                "{error}"
            );
            assert!(error.contains("set it to 0"), "{error}");
        }
        // Several asked for are all named; the one-shot collective is reached and stays accepted.
        let error = refuse_stated_unreached_images(
            "m",
            &with(&[
                ("SPARKFLASH_OPT_MOE", "1"),
                ("SPARKFLASH_OPT_SELECT", "1"),
                ("SPARKFLASH_ONESHOT", "1"),
            ]),
        )
        .expect_err("two asked for");
        assert!(
            error.contains("asked for: SPARKFLASH_OPT_MOE, SPARKFLASH_OPT_SELECT)"),
            "{error}"
        );
        refuse_stated_unreached_images("m", &with(&[("SPARKFLASH_ONESHOT", "1")]))
            .expect("the one-shot collective is reached");
    }

    /// `scripts/numerics.py ci` asks each arm profile's `model` whose references a changed setting
    /// needs recaptured. This holds that answer to the descriptor the profile's weights select, so
    /// a wrong `model` cannot send the recapture to another model's references.
    #[test]
    fn every_arm_profile_names_the_model_its_weights_select() {
        let crates = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("the crates folder");
        let mut profiles = Vec::new();
        for arm in std::fs::read_dir(crates).expect("the crates folder lists") {
            let arm = arm.expect("a crate").path();
            let is_arm = arm
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("sparkflash-model-"));
            let Ok(config) = std::fs::read_dir(arm.join("config")) else {
                continue;
            };
            if !is_arm {
                continue;
            }
            profiles.extend(
                config
                    .map(|file| file.expect("a profile").path())
                    .filter(|path| {
                        path.extension()
                            .is_some_and(|extension| extension == "toml")
                    }),
            );
        }
        // The profiles that left their crates for `models/profiles`.
        let moved = crates
            .parent()
            .expect("the workspace")
            .join("models/profiles");
        if let Ok(files) = std::fs::read_dir(moved) {
            profiles.extend(
                files
                    .map(|file| file.expect("a profile").path())
                    .filter(|path| {
                        path.extension()
                            .is_some_and(|extension| extension == "toml")
                    }),
            );
        }
        assert!(profiles.len() >= 3, "found only {profiles:?}");
        for path in profiles {
            let shown = path.display();
            let profile =
                ModelProfile::load(&path).unwrap_or_else(|error| panic!("{shown}: {error}"));
            let weights = profile
                .weights
                .as_deref()
                .unwrap_or_else(|| panic!("{shown} names no weights"));
            let descriptor = crate::descriptor::find_model_by_weights(weights)
                .unwrap_or_else(|| panic!("{shown}: no descriptor serves the weights {weights}"));
            assert_eq!(
                profile.model.as_deref(),
                Some(descriptor.id.as_str()),
                "{shown} must name the model its weights {weights} select"
            );
        }
    }

    #[test]
    fn an_unknown_key_is_refused() {
        let error = ModelProfile::from_toml("[runtime]\nconcurreny = 2\n").expect_err("typo");
        assert!(matches!(error, ProfileError::Parse(_)));
    }

    #[test]
    fn an_unknown_enum_value_is_refused() {
        let error = ModelProfile::from_toml("[prefill]\nactivation = \"fp4\"\n")
            .expect_err("unknown activation");
        assert!(matches!(error, ProfileError::Parse(_)));
    }

    #[test]
    fn the_environment_is_an_override_with_a_typed_domain() {
        let mut profile = ModelProfile::from_toml(PROFILE).expect("the profile parses");
        profile
            .apply_env(|name| match name {
                "SPARKFLASH_PREFILL_CHUNK" => Some("2048".to_owned()),
                "SPARKFLASH_PROBE" => Some("dump".to_owned()),
                "SPARKFLASH_DRAFT" => Some("0".to_owned()),
                _ => None,
            })
            .expect("the overrides are valid");
        assert_eq!(profile.prefill.chunk, Some(2048));
        assert_eq!(profile.diagnostics.probe, Some(ProbeMode::Dump));
        assert_eq!(profile.speculation.enabled, Some(false));
    }

    #[test]
    fn an_environment_value_outside_the_domain_is_refused() {
        let mut profile = ModelProfile::default();
        let error = profile
            .apply_env(|name| (name == "SPARKFLASH_PREFILL_MMA").then(|| "yes".to_owned()))
            .expect_err("yes is not a bool");
        assert!(matches!(error, ProfileError::Env { .. }));
    }

    #[test]
    fn a_switch_takes_the_deepseek_spellings_too() {
        let mut profile = ModelProfile::default();
        profile
            .apply_env(|name| (name == "SPARKFLASH_DECODE_MMA").then(|| "off".to_owned()))
            .expect("off is a switch value");
        assert_eq!(profile.decode.tensor_cores, Some(false));
        profile
            .apply_env(|name| (name == "SPARKFLASH_DECODE_MMA").then(|| "on".to_owned()))
            .expect("on is a switch value");
        assert_eq!(profile.decode.tensor_cores, Some(true));
    }

    #[test]
    fn a_zero_or_misaligned_chunk_is_refused() {
        let error = ModelProfile::from_toml("[prefill]\nchunk = 100\n").expect_err("misaligned");
        assert!(matches!(error, ProfileError::Invalid(_)));
    }

    #[test]
    fn the_deepseek_profile_states_the_recipe() {
        let profile = ModelProfile::from_toml(include_str!(
            "../../../models/profiles/deepseek_v41_flash.toml"
        ))
        .expect("DeepSeek's profile");
        assert_eq!(profile.sampling.thinking_temperature, Some(1.0));
        assert_eq!(profile.sampling.thinking_top_p_floor, Some(0.95));
        assert_eq!(profile.sampling.thinking_greedy, None);
    }

    #[test]
    fn a_lone_thinking_value_is_refused() {
        let error = ModelProfile::from_toml("[sampling]\nthinking_temperature = 1.0\n")
            .expect_err("a lone thinking value");
        assert!(matches!(error, ProfileError::Invalid(_)), "{error}");
        let error = ModelProfile::from_toml(
            "[sampling]\nthinking_temperature = 1.0\nthinking_top_p_floor = 1.5\n",
        )
        .expect_err("a floor above 1");
        assert!(
            error.to_string().contains("thinking_top_p_floor"),
            "{error}"
        );
    }

    #[test]
    fn an_unknown_thinking_greedy_value_is_refused() {
        let mut profile = ModelProfile::default();
        let error = profile
            .apply_env(|name| (name == "SPARKFLASH_THINKING_SAMPLING").then(|| "1".to_owned()))
            .expect_err("an unknown value");
        let message = error.to_string();
        assert!(message.contains("honour or recipe"), "{message}");
        profile
            .apply_env(|name| (name == "SPARKFLASH_THINKING_SAMPLING").then(|| "recipe".to_owned()))
            .expect("recipe");
        assert_eq!(
            profile.sampling.thinking_greedy,
            Some(ThinkingGreedy::Recipe)
        );
    }

    /// A value every field of the given kind accepts.
    fn accepted_value(field: &str) -> &'static str {
        if BOOL_FIELDS.iter().any(|(candidate, _)| *candidate == field) {
            "1"
        } else if COUNT_FIELDS
            .iter()
            .any(|(candidate, _)| *candidate == field)
        {
            "64"
        } else if F32_FIELDS.iter().any(|(candidate, _)| *candidate == field)
            || F64_FIELDS.iter().any(|(candidate, _)| *candidate == field)
        {
            "1"
        } else if field == "speculation.copies" {
            "on"
        } else if field == "speculation.row_ms" {
            "1.5"
        } else if field == "speculation.batch_spec_cost" {
            "1,2,3,4"
        } else if TEXT_FIELDS.iter().any(|(candidate, _)| *candidate == field) {
            "set"
        } else {
            match field {
                "prefill.activation" | "attention.latent_cache" | "drafter.logits" => "fp8",
                "prefill.expert_slot_rows" => "bf16",
                "sampling.thinking_greedy" => "recipe",
                "diagnostics.probe" => "hash",
                "numerics.activations" => "wide",
                "speculation.depth_policy" => "fixed",
                other => panic!("{other} has no accepted value"),
            }
        }
    }

    /// Every alias in the table writes a typed field, and every typed field has an alias.
    #[test]
    fn every_override_settles_on_one_typed_field() {
        let named = |field: &str| {
            BOOL_FIELDS
                .iter()
                .map(|(field, _)| *field)
                .chain(COUNT_FIELDS.iter().map(|(field, _)| *field))
                .chain(F32_FIELDS.iter().map(|(field, _)| *field))
                .chain(F64_FIELDS.iter().map(|(field, _)| *field))
                .chain(TEXT_FIELDS.iter().map(|(field, _)| *field))
                .chain(ENUM_FIELDS.iter().copied())
                .filter(move |candidate| *candidate == field)
                .count()
        };
        for (name, field) in ENV_OVERRIDES {
            assert!(!field.is_empty(), "{name} has no field");
            assert_eq!(named(field), 1, "{name} sets {field} twice or not at all");
        }
        for field in BOOL_FIELDS.iter().map(|(field, _)| *field).chain(
            COUNT_FIELDS
                .iter()
                .map(|(field, _)| *field)
                .chain(F32_FIELDS.iter().map(|(field, _)| *field))
                .chain(F64_FIELDS.iter().map(|(field, _)| *field))
                .chain(TEXT_FIELDS.iter().map(|(field, _)| *field))
                .chain(ENUM_FIELDS.iter().copied()),
        ) {
            assert!(
                ENV_OVERRIDES.iter().any(|(_, declared)| *declared == field),
                "{field} has a setter but no alias"
            );
        }
    }

    /// Every alias moves its field: a table entry the applier never reaches would leave the
    /// profile at its default and the arm reading the default where an operator asked otherwise.
    #[test]
    fn every_override_moves_its_field() {
        for (name, field) in ENV_OVERRIDES {
            let value = accepted_value(field);
            let mut profile = ModelProfile::default();
            profile
                .apply_env(|candidate| (candidate == *name).then(|| value.to_owned()))
                .unwrap_or_else(|error| panic!("{name}={value}: {error}"));
            assert_ne!(
                profile,
                ModelProfile::default(),
                "{name} left {field} at its default"
            );
        }
    }

    #[test]
    fn the_neutral_draft_switches_move_the_speculation_fields() {
        for (name, field) in [
            ("SPARKFLASH_DRAFT", "speculation.enabled"),
            ("SPARKFLASH_DRAFT_DEPTH", "speculation.depth"),
            ("SPARKFLASH_DRAFT_DRAFTS", "speculation.drafts"),
            ("SPARKFLASH_DRAFT_POLICY", "speculation.depth_policy"),
            ("SPARKFLASH_DRAFT_MIN_DEPTH", "speculation.min_depth"),
        ] {
            let value = accepted_value(field);
            let mut profile = ModelProfile::default();
            profile
                .apply_env(|candidate| (candidate == name).then(|| value.to_owned()))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_ne!(profile, ModelProfile::default(), "{name} moved nothing");
        }
    }

    #[test]
    fn every_per_model_spec_name_is_refused_with_its_replacement() {
        for (name, replacement) in REFUSED_ENV {
            let mut profile = ModelProfile::default();
            let error = profile
                .apply_env(|candidate| (candidate == *name).then(|| "off".to_owned()))
                .expect_err("a per-model name is refused");
            let text = error.to_string();
            assert!(text.contains(name), "{name}: {text}");
            assert!(
                text.contains(replacement),
                "{name}'s refusal should name {replacement}: {text}"
            );
        }
    }

    #[test]
    fn a_per_model_name_no_switch_reads_is_refused() {
        let vars = |name: &str| std::iter::once((name.to_owned(), "1".to_owned()));
        let error = refuse_unread(vars("SPARKFLASH_GLM_SOMETHING")).expect_err("unread");
        assert!(
            error.to_string().contains("SPARKFLASH_GLM_SOMETHING"),
            "{error}"
        );
        assert!(refuse_unread(vars("SPARKFLASH_INKLING_NEW")).is_err());
        // A listed name is refused by apply_env with its replacement; a shared name passes.
        assert!(refuse_unread(vars("SPARKFLASH_GLM_PROF")).is_ok());
        assert!(refuse_unread(vars("SPARKFLASH_PREFILL_MMA")).is_ok());
        assert!(refuse_unread(vars("SPARKFLASH_QWEN_CONVERTED_DIR")).is_ok());
    }

    /// Every name the deleted Qwen crate read is refused with its shared name, and the shared name
    /// sets the field the alias did (doc 11 S3c).
    #[test]
    fn every_qwen4_alias_is_refused_with_its_shared_name() {
        let shared: Vec<(&str, &str)> = REFUSED_ENV
            .iter()
            .filter(|(name, _)| name.starts_with("SPARKFLASH_QWEN4_"))
            .map(|(name, replacement)| (*name, *replacement))
            .collect();
        assert_eq!(shared.len(), 12, "{shared:?}");
        assert!(
            ENV_OVERRIDES
                .iter()
                .all(|(name, _)| !name.starts_with("SPARKFLASH_QWEN4_")),
            "a SPARKFLASH_QWEN4_ name is still an override"
        );
        for (name, replacement) in shared {
            assert!(
                ENV_OVERRIDES
                    .iter()
                    .any(|(shared, _)| *shared == replacement),
                "{name}'s replacement {replacement} is not a shared override"
            );
        }
    }

    #[test]
    fn the_shared_names_set_the_same_fields_the_aliases_did() {
        let field = |name: &str| {
            ENV_OVERRIDES
                .iter()
                .find(|(candidate, _)| *candidate == name)
                .map(|(_, field)| *field)
        };
        for (name, expected) in [
            ("SPARKFLASH_PREFILL_MMA", "prefill.tensor_cores"),
            ("SPARKFLASH_MTP_FOLD", "speculation.mtp_fold_scale"),
            ("SPARKFLASH_PROBE", "diagnostics.probe"),
            ("SPARKFLASH_TRACE", "diagnostics.trace"),
            ("SPARKFLASH_PREFILL_CHUNK", "prefill.chunk"),
            ("SPARKFLASH_DRAFTER", "speculation.drafter"),
            ("SPARKFLASH_PROF", "diagnostics.profile"),
            ("SPARKFLASH_SPEC_TRACE", "diagnostics.spec_trace"),
        ] {
            assert_eq!(field(name), Some(expected), "{name}");
        }
    }

    /// The Inkling vision switch's per-model name is refused with the neutral switch named: the
    /// replacement is already the [ENV_OVERRIDES] alias for `diagnostics.vision`, which the
    /// base's device path reads.
    #[test]
    fn the_inkling_vision_name_is_refused_with_the_neutral_switch() {
        let mut profile = ModelProfile::default();
        let error = profile
            .apply_env(|name| (name == "SPARKFLASH_INKLING_VISION").then(|| "off".to_owned()))
            .expect_err("the per-model vision name is refused");
        let text = error.to_string();
        assert!(text.contains("SPARKFLASH_INKLING_VISION"), "{text}");
        assert!(
            text.contains("SPARKFLASH_VISION"),
            "the refusal should name the neutral switch: {text}"
        );
    }

    /// A cost-model value that is not the shape the reader parses is refused when the profile is
    /// applied, not silently replaced by the engine's default (which would run the control arm
    /// under the name of the A/B arm).
    #[test]
    fn a_malformed_cost_model_is_refused() {
        for (name, value) in [
            ("SPARKFLASH_SPEC_ROW_MS", "0.75f"),
            ("SPARKFLASH_SPEC_ROW_MS", "nan"),
            ("SPARKFLASH_SPEC_ROW_MS", "-1"),
            ("SPARKFLASH_SPEC_BATCH_COST", "1,2,3"),
            ("SPARKFLASH_SPEC_BATCH_COST", "1,2,3,4,5,6"),
            ("SPARKFLASH_SPEC_BATCH_COST", "1,2,-3,4"),
            ("SPARKFLASH_SPEC_BATCH_COST", "a,b,c,d"),
        ] {
            let mut profile = ModelProfile::default();
            let result =
                profile.apply_env(|candidate| (candidate == name).then(|| value.to_owned()));
            assert!(result.is_err(), "{name}={value} was accepted");
        }
        // The shapes the readers parse are accepted, and an empty value means unset.
        let mut profile = ModelProfile::default();
        profile
            .apply_env(|name| match name {
                "SPARKFLASH_SPEC_ROW_MS" => Some("0.75".to_owned()),
                "SPARKFLASH_SPEC_BATCH_COST" => Some("25.5,2.68,41.8,1.71,1.59".to_owned()),
                _ => None,
            })
            .expect("the fitted model is in domain");
        assert_eq!(profile.speculation.row_ms.as_deref(), Some("0.75"));
        let mut empty = ModelProfile::default();
        empty
            .apply_env(|name| (name == "SPARKFLASH_SPEC_ROW_MS").then(String::new))
            .expect("empty is unset");
    }

    /// The one spelling the Qwen arm accepts for its fold switch reaches the typed field.
    ///
    /// `SPARKFLASH_MTP_FOLD=sum` is what the arm documents, and the field is typed as the
    /// scale itself. Until this was handled, the only value the arm acts on was the one the typed
    /// path refused: it parsed as a float and failed with "a positive number".
    #[test]
    fn the_fold_switch_accepts_the_spelling_the_arm_documents() {
        let mut profile = ModelProfile::default();
        profile
            .apply_env(|name| (name == "SPARKFLASH_MTP_FOLD").then(|| "sum".to_owned()))
            .expect("sum is the arm's own spelling");
        assert_eq!(profile.speculation.mtp_fold_scale, Some(1.0));
        let mut numeric = ModelProfile::default();
        numeric
            .apply_env(|name| (name == "SPARKFLASH_MTP_FOLD").then(|| "0.5".to_owned()))
            .expect("a scale is a number");
        assert_eq!(numeric.speculation.mtp_fold_scale, Some(0.5));
    }

    /// A variant name outside the set a head-logits kernel accepts is refused rather than
    /// silently taking the tensor-core form.
    #[test]
    fn a_drafter_variant_names_one_of_its_kernels() {
        let mut profile = ModelProfile::default();
        profile
            .apply_env(|name| (name == "SPARKFLASH_DRAFT_LOGITS_MMA").then(|| "fp8".to_owned()))
            .expect("fp8 is a head-logits kernel");
        assert_eq!(profile.drafter.logits, Some(DraftLogitsKernel::Fp8));
        assert!(
            !profile.drafter.head_tiled(),
            "a named kernel turns tiling off"
        );
        assert!(
            profile
                .apply_env(|name| (name == "SPARKFLASH_DRAFT_LOGITS_MMA").then(|| "yes".to_owned()))
                .is_err(),
            "yes is not a head-logits kernel"
        );
    }
}
