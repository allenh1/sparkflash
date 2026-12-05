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

//! Pre-converted per-rank checkpoint format (`sparkflash convert`) and fast parallel direct-I/O
//! arena loader.
//!
//! **Attribution:** Pre-converting per-rank weight layouts and loading them via parallel
//! `O_DIRECT` reads for fast (~20-25 s) cold boot on DGX Spark draws on prior art in
//! [`b12x`](https://github.com/local-inference-lab/b12x) (`b12x/loader/_direct.c`) and
//! [NVIDIA Flare](https://github.com/NVIDIA/flare-local-inference) (Apache-2.0; Luke Alonso
//! `@lukealonso`, `@original-el8`, and contributors). See the root `NOTICE` file.
//!
//! Instead of seeking and reading one tensor at a time on one thread, allocating a fresh
//! `Vec<u8>` per tensor, and re-tiling B12x weights and re-digesting on the CPU on every boot,
//! `sparkflash convert` writes one contiguous file per rank (`rank-{rank}-of-{world}.bin`) already
//! in the exact device arena layout:
//!
//! - Dense FP8 weights are already B12x-tiled (`TensorLayout::B12x`).
//! - Routed MoE down-projection (`w2`) weights and scales are held at their stored width (`288`
//!   packed FP4 bytes and `18` E8M0 scale bytes per output row), which the stored-row combine
//!   kernel reads directly. The 640-wide padding the converter once wrote
//!   (`TensorLayout::MoePadded640`) is retired (doc 11 W3a): a file that holds it is refused at
//!   load, by name, and is reconverted.
//! - Scales are stored immediately next to their weights (`foo.weight` followed by `foo.scale`).
//! - A small index (`name -> offset, length, layout, digest`) and `header_hash` + `file_digest`
//!   sit in a 4096-byte-aligned header block at the start of the file.
//!
//! At boot, loading checks the file size plus `header_hash` (a few kilobytes), allocates one
//! contiguous unified/host-mapped slab (or `mmap`s and registers the file with
//! `cuMemHostRegister`), and reads the payload straight into the arena using parallel `O_DIRECT`
//! `pread` in 8-16 MB chunks with 4-8 reads in flight. Full payload re-digesting is an opt-in
//! `--verify-weights` flag.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use sparkflash_engine::safetensors::SafeTensorsSource;
use sparkflash_kernels::cuda_driver::DirectReadReport;
use sparkflash_kernels::mxfp8_ref::b12x_buffer_bytes;
pub use sparkflash_weights::rank_file::{
    CONVERTED_MAGIC, CONVERTED_MANIFEST_NAME, CONVERTED_VERSION, ConvertedPreamble,
    DATA_ALIGN_BYTES, PREAMBLE_BYTES, align_up_page, find_converted_rank_file, rank_file_name,
    read_index,
};
use sparkflash_weights::rank_file::{
    FNV_OFFSET, PayloadDigest, RankFileWriter, data_offset_for, fnv1a, fold_digest, verify_payloads,
};
use sparkflash_weights::tp::TpLayout;

use crate::arena::{
    AllocationMode, ArenaAllocator, ArenaEvidence, ArenaSlice, DIRECT_CHUNK_BYTES,
    DIRECT_CONCURRENCY, GroupArena, ResidentArena, TensorLayout, align_up, b12x_layout, elapsed_ms,
    order_scales_next_to_weights, tile_b12x,
};
use crate::resident::{HeaderEntry, Placement, ResidentGroup, ResidentPlan};

/// Metadata for one tensor stored inside a converted rank file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConvertedTensorEntry {
    /// Checkpoint tensor name.
    pub name: String,
    /// Resident group.
    pub group: ResidentGroup,
    /// Byte offset relative to `data_offset` (and therefore inside the single arena slab).
    pub slab_offset: usize,
    /// Byte offset inside the group's sub-slab (`ArenaSlice::offset`).
    pub group_offset: usize,
    /// Payload length in bytes (tiled or 640-padded when applicable).
    pub bytes: usize,
    /// Unpadded rank shard bytes from the checkpoint plan.
    pub stored_bytes: u64,
    /// Device tensor layout (`Stored`, `B12x`, `MoePadded640` or `PaddedShare`).
    pub layout: TensorLayout,
    /// Safetensors dtype word.
    pub dtype: String,
    /// Full checkpoint stored shape.
    pub stored_shape: Vec<usize>,
    /// Per-rank shard shape (with `[rows, 320]` / `[rows, 20]` for `MoePadded640`).
    pub shard_shape: Vec<usize>,
    /// FNV-1a 64 digest of the stored payload bytes, computed at conversion time.
    pub digest: u64,
}

/// Metadata for one `ResidentGroup` sub-slab inside a converted rank file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConvertedGroupEntry {
    /// Design group.
    pub group: ResidentGroup,
    /// Starting byte offset relative to `data_offset`.
    pub slab_offset: usize,
    /// Group sub-slab size in bytes.
    pub bytes: usize,
    /// Number of tensors in this group.
    pub tensors: usize,
    /// Number of B12x-tiled tensors in this group.
    pub tiled: usize,
    /// FNV-1a 64 digest of the group's tensor digests in layout order.
    pub digest: u64,
}

/// JSON index stored in the header region (`64..64 + index_len`) of a converted rank file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConvertedRankHeader {
    /// Format version (`CONVERTED_VERSION`).
    pub version: u32,
    /// TP rank (`0..world`).
    pub rank: usize,
    /// TP world size.
    pub world: usize,
    /// `ResidentPlan::plan_hash()` of the source plan.
    pub plan_hash: u64,
    /// Total unpadded shard bytes across all resident tensors.
    pub stored_bytes: u64,
    /// Total converted payload bytes (including B12x and 640-wide MoE padding).
    pub payload_bytes: u64,
    /// Total 256-byte-aligned arena bytes (`data_bytes`).
    pub allocated_bytes: u64,
    /// Total 4096-byte-aligned payload bytes on disk (`padded_data_bytes`).
    pub padded_data_bytes: u64,
    /// Byte offset in the file where the contiguous arena data begins (multiple of 4096).
    pub data_offset: u64,
    /// Count of B12x-tiled tensors.
    pub tiled_tensors: usize,
    /// Count of 640-wide padded MoE `w2` tensors. Always 0 from this converter (the padding is
    /// retired, doc 11 W3a); a file with any is refused at load.
    pub padded_moe_tensors: usize,
    /// FNV-1a 64 digest of all tensor digests in slab order.
    pub file_digest: u64,
    /// Group sub-slabs in layout order.
    pub groups: Vec<ConvertedGroupEntry>,
    /// All resident tensors in slab order (with scales immediately adjacent to their weights).
    pub tensors: Vec<ConvertedTensorEntry>,
}

impl ConvertedRankHeader {
    /// FNV-1a 64 over the index with every value that depends on the weights' bytes set to its
    /// placeholder: the tensor and group digests, the file digest and the data offset. Two files
    /// with equal layout digests hold the same tensors in the same places, groups, layouts,
    /// dtypes and shapes; unlike [`ResidentPlan::plan_hash`] it sees B12x tiling, 640 padding and
    /// the group order.
    #[must_use]
    pub fn layout_digest(&self) -> u64 {
        let mut layout = self.clone();
        layout.file_digest = u64::MAX;
        layout.data_offset = DATA_ALIGN_BYTES as u64;
        for tensor in &mut layout.tensors {
            tensor.digest = u64::MAX;
        }
        for group in &mut layout.groups {
            group.digest = u64::MAX;
        }
        // A struct of numbers, strings and enums always serialises.
        serde_json::to_vec(&layout).map_or(u64::MAX, |bytes| fnv1a(&bytes))
    }
}

/// Summary of one converted rank file in `sparkflash-converted-manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConvertedRankSummary {
    /// Rank index (`0..world`).
    pub rank: usize,
    /// World size.
    pub world: usize,
    /// Relative filename (`rank-{rank}-of-{world}.bin`).
    pub file_name: String,
    /// Total file size in bytes (`data_offset + padded_data_bytes`).
    pub file_bytes: u64,
    /// Byte offset where the 4096-aligned arena data starts.
    pub data_offset: u64,
    /// Logical arena bytes (`allocated_bytes`).
    pub allocated_bytes: u64,
    /// Payload bytes before 256-byte inter-tensor alignment padding.
    pub payload_bytes: u64,
    /// Unpadded checkpoint shard bytes.
    pub stored_bytes: u64,
    /// Resident tensor count.
    pub tensors: usize,
    /// B12x-tiled tensor count.
    pub tiled_tensors: usize,
    /// 640-wide padded MoE `w2` tensor count: always 0 (the padding is retired, doc 11 W3a).
    pub padded_moe_tensors: usize,
    /// FNV-1a 64 hash of the serialized index header.
    pub header_hash: String,
    /// FNV-1a 64 digest of the converted file payload.
    pub file_digest: String,
    /// Conversion wall-clock time in milliseconds.
    pub convert_ms: u64,
}

/// Top-level manifest written to `sparkflash-converted-manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConvertedManifest {
    /// Format identifier (`"sparkflash-converted-checkpoint"`).
    pub format: String,
    /// Format version (`1`).
    pub version: u32,
    /// TP world size.
    pub world_size: usize,
    /// Always `false`: a routed `w2` is held at its stored width, and the 640-wide padding the
    /// converter once wrote is retired (doc 11 W3a). Kept so a manifest keeps its shape.
    pub pad_moe_640: bool,
    /// Converted rank summaries.
    pub ranks: Vec<ConvertedRankSummary>,
    /// The checkpoint shards a rank pages at serve time, placed under
    /// [TABLES_DIR](sparkflash_weights::rank_file::TABLES_DIR).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tables: Vec<TableShard>,
}

/// One checkpoint shard placed in a converted directory's
/// [TABLES_DIR](sparkflash_weights::rank_file::TABLES_DIR).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableShard {
    /// The shard's file name, as the checkpoint index names it.
    pub shard: String,
    /// Its length in bytes.
    pub bytes: u64,
    /// `present`, `linked` or `copied` ([Placed](sparkflash_weights::rank_file::Placed)).
    pub placed: String,
}

/// Options for `convert_checkpoint` / `convert_rank`.
#[derive(Debug, Clone)]
pub struct ConvertOptions {
    /// Path to the source safetensors checkpoint directory.
    pub checkpoint_dir: PathBuf,
    /// Directory where `rank-{rank}-of-{world}.bin` and the manifest are written.
    pub output_dir: PathBuf,
    /// TP world size (default 4).
    pub world_size: usize,
    /// Specific ranks to convert (empty means all `0..world_size`).
    pub ranks: Vec<usize>,
    /// Verify the written file digest after writing (default `true`).
    pub verify: bool,
    /// Optional `(done, total, detail)` sink for a longer conversion. The CLI prints these as
    /// `@progress` lines for the web job; library callers leave it unset.
    pub progress: Option<fn(u64, u64, &str)>,
}

impl ConvertOptions {
    /// Default options for converting `checkpoint_dir` into `output_dir` for TP=4.
    #[must_use]
    pub fn new(checkpoint_dir: impl Into<PathBuf>, output_dir: impl Into<PathBuf>) -> Self {
        Self {
            checkpoint_dir: checkpoint_dir.into(),
            output_dir: output_dir.into(),
            world_size: 4,
            ranks: Vec::new(),
            verify: true,
            progress: None,
        }
    }

    /// Returns the sorted list of ranks to convert ([TpLayout::selected_ranks]).
    pub fn selected_ranks(&self) -> Result<Vec<usize>, String> {
        TpLayout::selected_ranks(self.world_size, &self.ranks)
    }
}

/// Options controlling how a converted rank file is loaded at boot.
#[derive(Debug, Clone, Copy)]
pub struct ConvertedLoadOptions {
    /// Allocation mode (`UnifiedSingle`, `HostMappedSingle`, `MmapRegistered`, or `Device`).
    pub mode: AllocationMode,
    /// Chunk size in bytes for parallel `O_DIRECT` / `pread` (default 16 MiB).
    pub chunk_bytes: usize,
    /// Number of concurrent `pread` worker threads in flight (default 8).
    pub concurrency: usize,
    /// Whether to open the converted file with `O_DIRECT` (default `true`).
    pub direct_io: bool,
    /// Whether to re-compute and verify every tensor's FNV-1a digest at boot (`--verify-weights`,
    /// default `false`; boot always checks file size + `header_hash`).
    pub verify_weights: bool,
}

impl Default for ConvertedLoadOptions {
    fn default() -> Self {
        Self {
            mode: AllocationMode::UnifiedSingle,
            chunk_bytes: DIRECT_CHUNK_BYTES,
            concurrency: DIRECT_CONCURRENCY,
            direct_io: true,
            verify_weights: false,
        }
    }
}

/// Evidence returned alongside the `ResidentArena` when loaded from a converted rank file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvertedLoadReport {
    /// Path of the converted file loaded.
    pub path: PathBuf,
    /// Parsed header from the converted file.
    pub header: ConvertedRankHeader,
    /// Header hash verified at boot.
    pub header_hash: u64,
    /// Direct I/O read report (None when loaded via `MmapRegistered`).
    pub read_report: Option<DirectReadReport>,
    /// Whether full payload digest verification (`--verify-weights`) was performed.
    pub weights_verified: bool,
}

/// What a checkpoint's description says about its stored tensors.
#[derive(Default)]
struct DescribedHeader {
    /// The stated rank splits by base name, each with the runs a column split's rows stack when
    /// it states several.
    splits: BTreeMap<String, (crate::shard::ShardRule, Vec<usize>)>,
    /// The class each tensor's layout row states, by the name the plan reads it by
    /// ([described_classes]).
    classes: BTreeMap<String, crate::resident::RowClass>,
    /// The stored formats for the projections that state one (the attention path and the FFN),
    /// dense then expert.
    formats: Option<(
        sparkflash_model::format::StoredFormat,
        sparkflash_model::format::StoredFormat,
    )>,
    /// The routed experts' format by block range, when the description states a joint list
    /// (`quantization.expert_formats`, Inkling's NVFP4 then MXFP8): a block in a range takes its
    /// format over the single expert format.
    expert_ranges: Vec<sparkflash_model::format::BlockPartFormat>,
    /// The tile each tiled expert share is stated in, by base name: an expert split that states
    /// a `tile` gives it to its weight and the weight's block scale (`.scale`), over the split
    /// axis's logical length; a tile run (`tiles`, `tile_rows`) gives it to its own tensor. The
    /// scalars beside them are whole.
    tiles: BTreeMap<String, crate::resident::SplitTile>,
}

/// The stated rank splits, stored formats and share tiles from a checkpoint's description
/// (`config.json` + layout), when `config.json` is present. A bare synthetic fixture without
/// `config.json` gets empty maps and keeps its name rules.
fn described_header_metadata(checkpoint_dir: &Path) -> Result<DescribedHeader, String> {
    use sparkflash_model::architecture::WeightFormat;
    use sparkflash_model::format::{FormatLayout, StoredFormat};
    use sparkflash_model::layout::TensorSplit;

    if !checkpoint_dir.join("config.json").is_file() {
        return Ok(DescribedHeader::default());
    }
    let architecture = sparkflash_model::Architecture::from_checkpoint_dir(checkpoint_dir)
        .map_err(|error| format!("architecture {}: {error}", checkpoint_dir.display()))?;
    let arrange = |format: WeightFormat| -> StoredFormat {
        let stored = format.stored_format();
        if matches!(format, WeightFormat::MxFp8 { .. }) {
            stored.with_layout(FormatLayout::Tile32)
        } else {
            stored
        }
    };
    let dense_format = arrange(architecture.quantization.dense_format);
    let expert_format = arrange(architecture.quantization.expert_format);
    let mut described = DescribedHeader {
        formats: Some((dense_format, expert_format)),
        expert_ranges: architecture.quantization.expert_formats.clone(),
        ..DescribedHeader::default()
    };
    if let Some(tensors) = sparkflash_model::layout::described_tensors(&architecture)
        .map_err(|error| format!("layout {}: {error}", checkpoint_dir.display()))?
    {
        described.classes = classes_of(&tensors)
            .map_err(|error| format!("layout {}: {error}", checkpoint_dir.display()))?;
        for tensor in tensors {
            let base_name = tensor.slot.as_deref().unwrap_or(&tensor.name);
            use crate::resident::ShareKind;
            let axis = match tensor.split {
                TensorSplit::ExpertRows => Some((0, ShareKind::Padded)),
                TensorSplit::ExpertColumns => Some((1, ShareKind::Padded)),
                TensorSplit::TileRows => Some((0, ShareKind::Run)),
                TensorSplit::Tiles => Some((1, ShareKind::Run)),
                _ => None,
            };
            if let (Some((axis, kind)), Some(tile)) = (axis, tensor.tile) {
                let extent = *tensor.shape.get(axis).ok_or_else(|| {
                    format!(
                        "layout {}: {} splits axis {axis} and its shape is {:?}",
                        checkpoint_dir.display(),
                        tensor.name,
                        tensor.shape
                    )
                })?;
                let tile = crate::resident::SplitTile {
                    axis,
                    extent,
                    tile,
                    kind,
                };
                described.tiles.insert(base_name.to_owned(), tile);
                // A padded share's block scale shares its weight's tile; a run's scale states
                // its own (a tile of one block).
                if kind == ShareKind::Padded
                    && let Some(stem) = base_name.strip_suffix(".weight")
                {
                    described.tiles.insert(format!("{stem}.scale"), tile);
                }
            }
            // A key/value split's rows are whole heads (a scale plane's, whole heads of blocks):
            // a rank reads the heads its query heads read, a count under the world shared.
            // A block-scale plane's rows are blocks the heads' rows may share (doc 09 D142).
            if let (TensorSplit::KvRows, Some(heads), Some(&extent)) =
                (tensor.split, tensor.kv_heads, tensor.shape.first())
            {
                let tile = match (tensor.tile, tensor.kv_head_rows) {
                    (Some(block), Some(head_rows)) => crate::resident::SplitTile {
                        axis: 0,
                        extent,
                        tile: block,
                        kind: ShareKind::HeadBlocks { heads, head_rows },
                    },
                    _ => crate::resident::SplitTile {
                        axis: 0,
                        extent,
                        tile: extent / heads,
                        kind: ShareKind::Heads,
                    },
                };
                described.tiles.insert(base_name.to_owned(), tile);
            }
            let Some(rule) = crate::shard::ShardRule::stated(tensor.split) else {
                continue;
            };
            described
                .splits
                .insert(base_name.to_owned(), (rule, tensor.sections.clone()));
        }
    }
    Ok(described)
}

/// The class each tensor of `architecture`'s description states ([crate::resident::RowClass]),
/// by the name the rank-file plan reads it by: its slot, else its name, and a stacked tensor's
/// per-expert slot once per expert. A tower's tensor is [crate::resident::RowClass::Outside]; a
/// tensor in a file of its own (a drafter's) is no name of the checkpoint and has no entry. Empty for an architecture no layout describes, so its
/// every tensor is refused by name.
///
/// # Errors
/// The description does not expand, a row states no class ([crate::resident::layout_class]), or
/// two rows state one name as two classes.
pub fn described_classes(
    architecture: &sparkflash_model::Architecture,
) -> Result<BTreeMap<String, crate::resident::RowClass>, String> {
    let tensors = sparkflash_model::layout::described_tensors(architecture)
        .map_err(|error| error.to_string())?
        .unwrap_or_default();
    classes_of(&tensors)
}

/// [described_classes] over a description's expanded tensors.
fn classes_of(
    tensors: &[sparkflash_model::layout::LayoutTensor],
) -> Result<BTreeMap<String, crate::resident::RowClass>, String> {
    let mut classes = BTreeMap::new();
    for tensor in tensors {
        insert_class(&mut classes, tensor)?;
    }
    // A block-scaled weight's stored companions ([sparkflash_model::layout::SCALE_COMPANIONS])
    // are planned beside it by its row: the block scale cut as its weight, a tensor-wide factor
    // whole in its weight's group. A companion the layout states a row for keeps that row.
    for tensor in tensors {
        use sparkflash_model::layout::LayoutDtype;
        if tensor.file.is_some()
            || !matches!(tensor.dtype, LayoutDtype::Dense | LayoutDtype::Expert)
        {
            continue;
        }
        for name in planned_names(tensor) {
            let Some(base) = name.strip_suffix(".weight") else {
                continue;
            };
            let Some(crate::resident::RowClass::Filed(class)) = classes.get(&name).copied() else {
                continue;
            };
            for (_, read) in sparkflash_model::layout::SCALE_COMPANIONS {
                let companion = match class.rule {
                    Some(_) if read != "scale" && !class.stated => {
                        crate::resident::Classification {
                            rule: Some(crate::shard::ShardRule::Replicated),
                            ..class
                        }
                    }
                    _ => class,
                };
                classes
                    .entry(format!("{base}.{read}"))
                    .or_insert(crate::resident::RowClass::Filed(companion));
            }
        }
    }
    Ok(classes)
}

/// The names the rank-file plan reads `tensor` by: its slot, else its name, once per expert for
/// a per-expert slot.
fn planned_names(tensor: &sparkflash_model::layout::LayoutTensor) -> Vec<String> {
    use sparkflash_model::layout::SlotExperts;
    let base_name = tensor.slot.as_deref().unwrap_or(&tensor.name);
    match tensor.slot_experts {
        Some(SlotExperts::Stacked { experts } | SlotExperts::Shared { experts }) => (0..experts)
            .map(|expert| base_name.replace("{expert}", &expert.to_string()))
            .collect(),
        None => vec![base_name.to_owned()],
    }
}

/// `entries`, each with the class `architecture`'s description states for it
/// ([described_classes]); a name no row states stays [crate::resident::RowClass::NoRow], which
/// the plan refuses by name.
///
/// # Errors
/// As [described_classes].
pub fn with_described_classes(
    architecture: &sparkflash_model::Architecture,
    entries: impl IntoIterator<Item = HeaderEntry>,
) -> Result<Vec<HeaderEntry>, String> {
    let classes = described_classes(architecture)?;
    Ok(entries
        .into_iter()
        .map(|entry| {
            let class = classes.get(&entry.name).copied().unwrap_or_default();
            entry.with_class(class)
        })
        .collect())
}

fn insert_class(
    classes: &mut BTreeMap<String, crate::resident::RowClass>,
    tensor: &sparkflash_model::layout::LayoutTensor,
) -> Result<(), String> {
    // A tensor in a file of its own (a drafter's) is no name of the checkpoint the plan reads: its
    // `norm.weight` is not the model's.
    if tensor.file.is_some() {
        return Ok(());
    }
    let class = crate::resident::RowClass::of(tensor).map_err(|error| error.to_string())?;
    for name in planned_names(tensor) {
        if let Some(other) = classes.insert(name.clone(), class)
            && other != class
        {
            return Err(format!(
                "{name}: two layout rows state it, as {other:?} and {class:?}"
            ));
        }
    }
    Ok(())
}

/// The rank splits and share tiles a checkpoint's description states, by layout slot: what the
/// converter plans each tensor with, so a loader that builds its own header entries plans the
/// shares the conversion wrote. Both maps are empty without `config.json`.
///
/// # Errors
/// The description does not open, or a tiled tensor's split axis is past its shape.
pub fn described_shares(checkpoint_dir: &Path) -> Result<DescribedShares, String> {
    let described = described_header_metadata(checkpoint_dir)?;
    Ok(DescribedShares {
        splits: described.splits,
        tiles: described.tiles,
        classes: described.classes,
    })
}

/// The stated splits and tiles of [described_shares].
#[derive(Debug, Default)]
pub struct DescribedShares {
    /// The stated rank split by slot, each with the runs a column split's rows stack.
    pub splits: BTreeMap<String, (crate::shard::ShardRule, Vec<usize>)>,
    /// The tile each tiled share is stated in (a padded expert share or a tile run).
    pub tiles: BTreeMap<String, crate::resident::SplitTile>,
    /// The class each tensor's layout row states, by the name the plan reads it by
    /// ([described_classes]).
    pub classes: BTreeMap<String, crate::resident::RowClass>,
}

/// The stored format a checkpoint tensor binds as, from its safetensors dtype word: `routed` is
/// the format the plan states for a routed expert tensor (`None` for every other tensor) and
/// `dense` the plan's dense format. A dtype the plan states no format for answers `None`, and the
/// tensor binds as stored bytes.
///
/// Packed E2M1 codes arrive under three words: `F4_E2M1` and `I8` (the released checkpoints), and
/// `U8`, which ModelOpt writes for the same bytes ([sparkflash_weights::nvfp4::NVFP4_STORED_DTYPE]).
/// A `U8` tensor is those codes only when it is routed and its format's values are E2M1; any
/// other `U8` tensor states no format, as before.
#[must_use]
pub fn stored_format(
    dtype: &str,
    routed: Option<sparkflash_model::format::StoredFormat>,
    dense: sparkflash_model::format::StoredFormat,
) -> Option<sparkflash_model::format::StoredFormat> {
    use sparkflash_model::format::{FormatValues, StoredFormat};
    match dtype {
        "F8_E4M3" => Some(routed.unwrap_or(dense)),
        "F4_E2M1" | "I8" => Some(routed.unwrap_or(StoredFormat::MXFP4_ROW_32)),
        word if word == sparkflash_weights::nvfp4::NVFP4_STORED_DTYPE.name() => {
            routed.filter(|format| format.values() == FormatValues::Fp4E2M1)
        }
        "BF16" => Some(StoredFormat::BF16),
        "F32" => Some(StoredFormat::F32),
        _ => None,
    }
}

/// Loads all safetensors headers once from `checkpoint_dir` and returns `(SafeTensorsSource, Vec<HeaderEntry>)`.
pub fn load_checkpoint_headers_once(
    checkpoint_dir: &Path,
) -> Result<(SafeTensorsSource, Vec<HeaderEntry>), String> {
    let index_path = checkpoint_dir.join("model.safetensors.index.json");
    // The source answers to the layout's slots, so its own index is the one to walk.
    let source = sparkflash_model::layout::open_checkpoint_stored(checkpoint_dir, &index_path)
        .map_err(|error| format!("open checkpoint {}: {error}", checkpoint_dir.display()))?;
    source
        .preload_headers()
        .map_err(|error| format!("preload headers in {}: {error}", checkpoint_dir.display()))?;
    let DescribedHeader {
        splits,
        classes,
        formats,
        expert_ranges,
        tiles,
    } = described_header_metadata(checkpoint_dir)?;
    let index = source.index();
    // A stacked tensor is planned by its views' per-expert names; its own name is no slot.
    let mut entries = Vec::with_capacity(index.weight_map.len());
    for name in source.planned_names() {
        let header = source
            .header(name)
            .map_err(|error| format!("{name}: {error}"))?;
        let tensor = header
            .tensor(name)
            .map_err(|error| format!("{name}: {error}"))?;
        let format = formats.and_then(|(dense, expert)| {
            let routed = sparkflash_engine::tensor::routed_weight(name);
            let is_routed = routed.is_some();
            let expert = routed
                .and_then(|weight| weight.block)
                .and_then(|block| expert_ranges.iter().find(|range| range.covers(block)))
                .map_or(expert, |range| range.format);
            stored_format(&tensor.dtype, is_routed.then_some(expert), dense)
        });
        entries.push(
            HeaderEntry::new(name.to_string(), tensor.dtype.clone(), tensor.shape.clone())
                .with_format(format)
                .with_split(splits.get(name).map(|(rule, _)| *rule))
                .with_sections(
                    splits
                        .get(name)
                        .map(|(_, runs)| runs.clone())
                        .unwrap_or_default(),
                )
                .with_tile(tiles.get(name).copied())
                .with_class(classes.get(name).copied().unwrap_or_default())
                .with_stacked(
                    source
                        .stacked_run(name)
                        .map(|(stored, run)| (stored.to_owned(), run)),
                ),
        );
    }
    Ok((source, entries))
}

/// Converts every selected rank in `options` from safetensors into per-rank contiguous files and
/// writes `sparkflash-converted-manifest.json`.
pub fn convert_checkpoint(options: &ConvertOptions) -> Result<ConvertedManifest, String> {
    let ranks = options.selected_ranks()?;
    fs::create_dir_all(&options.output_dir)
        .map_err(|error| format!("create {}: {error}", options.output_dir.display()))?;
    let (source, entries) = load_checkpoint_headers_once(&options.checkpoint_dir)?;
    let table_shards = paged_table_shards(&source, &entries, &ranks, options.world_size)?;
    let mut summaries = Vec::with_capacity(ranks.len());
    for rank in ranks {
        let summary = convert_rank_with_source(
            &source,
            entries.clone(),
            rank,
            options.world_size,
            &options.output_dir,
            options.verify,
            options.progress,
        )?;
        summaries.push(summary);
    }
    let manifest = ConvertedManifest {
        format: "sparkflash-converted-checkpoint".to_string(),
        version: CONVERTED_VERSION,
        world_size: options.world_size,
        pad_moe_640: false,
        ranks: summaries,
        tables: place_table_shards(&source, &table_shards, &options.output_dir)?,
    };
    let manifest_path = options.output_dir.join(CONVERTED_MANIFEST_NAME);
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|error| format!("serialise manifest: {error}"))?;
    fs::write(&manifest_path, manifest_bytes)
        .map_err(|error| format!("write {}: {error}", manifest_path.display()))?;
    Ok(manifest)
}

/// The checkpoint shard files holding the tensors a rank pages from disk at serve time
/// ([Placement::Disk]: the Engram tables and PLE table shards), which the rank file does not
/// carry. The placement is a fact of the tensor's name, so the first selected rank's plan
/// answers for every rank.
fn paged_table_shards(
    source: &SafeTensorsSource,
    entries: &[HeaderEntry],
    ranks: &[usize],
    world: usize,
) -> Result<std::collections::BTreeSet<String>, String> {
    let Some(&rank) = ranks.first() else {
        return Ok(std::collections::BTreeSet::new());
    };
    let plan = ResidentPlan::plan(rank, world, entries.to_vec())
        .map_err(|error| format!("plan rank {rank}/{world}: {error}"))?;
    plan.shards()
        .iter()
        .filter(|planned| planned.placement == Placement::Disk)
        .map(|planned| {
            source
                .index()
                .shard_of(&planned.name)
                .map(str::to_owned)
                .map_err(|error| format!("{}: {error}", planned.name))
        })
        .collect()
}

/// Places each paged-table shard under `output_dir`'s
/// [TABLES_DIR](sparkflash_weights::rank_file::TABLES_DIR) (linked when the checkpoint shares the
/// filesystem, else copied), so the serve pages them from local disk wherever the checkpoint is.
fn place_table_shards(
    source: &SafeTensorsSource,
    shards: &std::collections::BTreeSet<String>,
    output_dir: &Path,
) -> Result<Vec<TableShard>, String> {
    let dir = output_dir.join(sparkflash_weights::rank_file::TABLES_DIR);
    shards
        .iter()
        .map(|shard| {
            let (path, placed) =
                sparkflash_weights::rank_file::place_shard(&source.dir().join(shard), &dir)?;
            let bytes = fs::metadata(&path)
                .map_err(|error| format!("stat {}: {error}", path.display()))?
                .len();
            Ok(TableShard {
                shard: shard.clone(),
                bytes,
                placed: placed.as_str().to_owned(),
            })
        })
        .collect()
}

/// One resident tensor's place in a planned rank file and how its stored bytes become its payload.
pub(crate) struct PlannedSlot {
    name: String,
    group: ResidentGroup,
    stored_bytes: u64,
    layout: TensorLayout,
    b12x: Option<(usize, usize)>,
    fill: Option<crate::resident::ShareFill>,
    payload_bytes: usize,
    dtype: String,
    stored_shape: Vec<usize>,
    shard_shape: Vec<usize>,
}

/// A rank file planned from its [`ResidentPlan`] before any weight byte is read: every tensor's
/// slot, the group order the slab follows, and the header the file will carry with placeholder
/// digests and data offset. [`convert_rank_with_source`] writes exactly this plan, so the planned
/// header's [`ConvertedRankHeader::layout_digest`] is the written file's.
pub struct PlannedRankFile {
    pub(crate) slots: Vec<PlannedSlot>,
    pub(crate) by_group: BTreeMap<ResidentGroup, Vec<usize>>,
    /// The file's index with every digest unknown (`u64::MAX`) and the smallest data offset.
    pub header: ConvertedRankHeader,
}

/// Plans rank `rank` of `world`'s converted file from `plan`: each resident tensor at its stored
/// width, B12x-tiled where the plan tiles it, a padded share at its padded extent.
///
/// # Errors
/// A shard the plan both holds as a padded share and tiles, or one whose bytes do not fit `usize`.
pub fn plan_rank_file(
    plan: &ResidentPlan,
    rank: usize,
    world: usize,
) -> Result<PlannedRankFile, String> {
    let planned_shards = plan.shards();
    let mut raw_slots: Vec<PlannedSlot> = Vec::new();
    for planned in planned_shards {
        if planned.placement != Placement::Resident {
            continue;
        }
        let b12x = b12x_layout(planned).map(|(cols, inner, _block)| (cols, inner));
        if planned.fill.is_some() && b12x.is_some() {
            return Err(format!(
                "{}: a padded share is held in its stored order, and the plan also tiles it",
                planned.name
            ));
        }
        let (layout, payload_bytes, shard_shape) = if let Some(fill) = planned.fill {
            (
                TensorLayout::PaddedShare,
                fill.bytes(),
                planned.shard_shape.clone(),
            )
        } else if let Some((cols, inner)) = b12x {
            (
                TensorLayout::B12x,
                b12x_buffer_bytes(cols, inner),
                planned.shard_shape.clone(),
            )
        } else {
            let len = usize::try_from(planned.shard_bytes)
                .map_err(|_| format!("{}: shard bytes do not fit usize", planned.name))?;
            (TensorLayout::Stored, len, planned.shard_shape.clone())
        };
        raw_slots.push(PlannedSlot {
            name: planned.name.clone(),
            group: planned.group,
            stored_bytes: planned.shard_bytes,
            layout,
            b12x,
            fill: planned.fill,
            payload_bytes,
            dtype: planned.dtype.clone(),
            stored_shape: planned.stored_shape.clone(),
            shard_shape,
        });
    }

    let mut by_group: BTreeMap<ResidentGroup, Vec<usize>> = BTreeMap::new();
    for (idx, slot) in raw_slots.iter().enumerate() {
        by_group.entry(slot.group).or_default().push(idx);
    }
    // Order scales immediately next to their weights inside every group.
    for indices in by_group.values_mut() {
        let local_order =
            order_scales_next_to_weights(indices.len(), |i| raw_slots[indices[i]].name.as_str());
        let reordered: Vec<usize> = local_order.into_iter().map(|i| indices[i]).collect();
        *indices = reordered;
    }

    // Pass 1: compute exact offsets and dummy index structure so we know the exact header size and
    // 4096-byte aligned `data_offset` before streaming the payload bytes.
    let mut group_entries: Vec<ConvertedGroupEntry> = Vec::with_capacity(by_group.len());
    let mut tensor_entries: Vec<ConvertedTensorEntry> = Vec::with_capacity(raw_slots.len());
    let mut slab_cursor = 0usize;
    let mut total_stored_bytes = 0u64;
    let mut total_payload_bytes = 0u64;
    let mut tiled_tensors = 0usize;

    for (group, indices) in &by_group {
        let group_slab_offset = slab_cursor;
        let mut group_offset = 0usize;
        let mut group_tiled = 0usize;
        for &slot_idx in indices {
            let slot = &raw_slots[slot_idx];
            if slot.layout == TensorLayout::B12x {
                group_tiled += 1;
                tiled_tensors += 1;
            }
            total_stored_bytes = total_stored_bytes.saturating_add(slot.stored_bytes);
            total_payload_bytes = total_payload_bytes.saturating_add(slot.payload_bytes as u64);
            tensor_entries.push(ConvertedTensorEntry {
                name: slot.name.clone(),
                group: *group,
                slab_offset: group_slab_offset + group_offset,
                group_offset,
                bytes: slot.payload_bytes,
                stored_bytes: slot.stored_bytes,
                layout: slot.layout,
                dtype: slot.dtype.clone(),
                stored_shape: slot.stored_shape.clone(),
                shard_shape: slot.shard_shape.clone(),
                digest: u64::MAX,
            });
            group_offset = align_up(group_offset + slot.payload_bytes);
        }
        group_entries.push(ConvertedGroupEntry {
            group: *group,
            slab_offset: group_slab_offset,
            bytes: group_offset,
            tensors: indices.len(),
            tiled: group_tiled,
            digest: u64::MAX,
        });
        slab_cursor = align_up(group_slab_offset + group_offset);
    }

    let allocated_bytes = slab_cursor as u64;
    let padded_data_bytes = align_up_page(slab_cursor) as u64;
    let placeholder_header = ConvertedRankHeader {
        version: CONVERTED_VERSION,
        rank,
        world,
        plan_hash: plan.plan_hash(),
        stored_bytes: total_stored_bytes,
        payload_bytes: total_payload_bytes,
        allocated_bytes,
        padded_data_bytes,
        data_offset: DATA_ALIGN_BYTES as u64,
        tiled_tensors,
        padded_moe_tensors: 0,
        file_digest: u64::MAX,
        groups: group_entries,
        tensors: tensor_entries,
    };
    Ok(PlannedRankFile {
        slots: raw_slots,
        by_group,
        header: placeholder_header,
    })
}

/// Converts a single rank into `output_dir/rank-{rank}-of-{world}.bin`.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub fn convert_rank_with_source(
    source: &SafeTensorsSource,
    entries: Vec<HeaderEntry>,
    rank: usize,
    world: usize,
    output_dir: &Path,
    verify: bool,
    progress: Option<fn(u64, u64, &str)>,
) -> Result<ConvertedRankSummary, String> {
    let started = Instant::now();
    let plan = ResidentPlan::plan(rank, world, entries)
        .map_err(|error| format!("plan rank {rank}/{world}: {error}"))?;
    let shard_plan = plan
        .shard_plan()
        .map_err(|error| format!("shard plan rank {rank}/{world}: {error}"))?;

    let PlannedRankFile {
        slots: raw_slots,
        by_group,
        header: placeholder_header,
    } = plan_rank_file(&plan, rank, world)?;
    let mut group_entries = placeholder_header.groups.clone();
    let mut tensor_entries = placeholder_header.tensors.clone();
    let ConvertedRankHeader {
        stored_bytes: total_stored_bytes,
        payload_bytes: total_payload_bytes,
        allocated_bytes,
        padded_data_bytes,
        tiled_tensors,
        padded_moe_tensors,
        ..
    } = placeholder_header;
    let placeholder_json = serde_json::to_vec(&placeholder_header)
        .map_err(|error| format!("serialise header placeholder: {error}"))?;
    let data_offset = data_offset_for(placeholder_json.len());

    fs::create_dir_all(output_dir)
        .map_err(|error| format!("create {}: {error}", output_dir.display()))?;
    let file_name = rank_file_name(rank, world);
    let out_path = output_dir.join(&file_name);
    // Stream each tensor's converted payload sequentially from `data_offset`.
    let mut writer = RankFileWriter::create(&out_path, data_offset)?;

    if let Some(emit) = progress {
        emit(
            0,
            total_payload_bytes,
            &format!("rank {rank}/{world}: reading checkpoint"),
        );
    }
    let max_stored = raw_slots
        .iter()
        .filter_map(|slot| usize::try_from(slot.stored_bytes).ok())
        .max()
        .unwrap_or(0);
    let mut scratch = vec![0u8; max_stored];
    let mut tensor_cursor = 0usize;
    let mut converted_bytes = 0u64;

    for (group_idx, (_group, indices)) in by_group.iter().enumerate() {
        let mut group_digest = FNV_OFFSET;
        for &slot_idx in indices {
            let slot = &raw_slots[slot_idx];
            let entry = &mut tensor_entries[tensor_cursor];
            tensor_cursor += 1;

            let stored_len = usize::try_from(slot.stored_bytes)
                .map_err(|_| format!("{}: stored bytes do not fit usize", slot.name))?;
            shard_plan
                .read_into(source, &slot.name, &mut scratch[..stored_len])
                .map_err(|error| format!("convert read {}: {error}", slot.name))?;
            let raw = &scratch[..stored_len];
            let transformed: Option<Vec<u8>> = if let Some((cols, inner)) = slot.b12x {
                Some(
                    tile_b12x(raw, cols, inner)
                        .map_err(|error| format!("convert tile {}: {error}", slot.name))?,
                )
            } else if let Some(fill) = slot.fill {
                Some(
                    fill.pad(raw)
                        .map_err(|error| format!("convert fill {}: {error}", slot.name))?,
                )
            } else {
                None
            };
            let payload: &[u8] = transformed.as_deref().unwrap_or(raw);
            if payload.len() != entry.bytes {
                return Err(format!(
                    "{}: converted payload is {} bytes, expected {}",
                    slot.name,
                    payload.len(),
                    entry.bytes
                ));
            }
            let slice_digest = writer.put(entry.slab_offset, payload)?;
            entry.digest = slice_digest;
            group_digest = fold_digest(group_digest, slice_digest);
            converted_bytes = converted_bytes.saturating_add(payload.len() as u64);
            // One update per tensor is cheap; the job manager consumes these lines instead of
            // appending them to the bounded log.
            if let Some(emit) = progress {
                emit(
                    converted_bytes.min(total_payload_bytes),
                    total_payload_bytes,
                    &format!(
                        "rank {rank}/{world}: {}/{} tensors",
                        tensor_cursor,
                        raw_slots.len()
                    ),
                );
            }
        }
        group_entries[group_idx].digest = group_digest;
    }

    let file_digest = writer.file_digest();
    let final_header = ConvertedRankHeader {
        version: CONVERTED_VERSION,
        rank,
        world,
        plan_hash: plan.plan_hash(),
        stored_bytes: total_stored_bytes,
        payload_bytes: total_payload_bytes,
        allocated_bytes,
        padded_data_bytes,
        data_offset,
        tiled_tensors,
        padded_moe_tensors,
        file_digest,
        groups: group_entries,
        tensors: tensor_entries,
    };
    let index_bytes = serde_json::to_vec(&final_header)
        .map_err(|error| format!("serialise converted header: {error}"))?;
    let header_hash = writer.finish(
        rank,
        world,
        &index_bytes,
        allocated_bytes,
        padded_data_bytes,
    )?;

    if let Some(emit) = progress {
        emit(
            total_payload_bytes,
            total_payload_bytes,
            &format!("rank {rank}/{world}: verifying"),
        );
    }
    if verify {
        verify_converted_file(&out_path)?;
    }

    let convert_ms = elapsed_ms(started);
    Ok(ConvertedRankSummary {
        rank,
        world,
        file_name,
        file_bytes: data_offset + padded_data_bytes,
        data_offset,
        allocated_bytes,
        payload_bytes: total_payload_bytes,
        stored_bytes: total_stored_bytes,
        tensors: final_header.tensors.len(),
        tiled_tensors,
        padded_moe_tensors,
        header_hash: format!("{header_hash:#018x}"),
        file_digest: format!("{file_digest:#018x}"),
        convert_ms,
    })
}

/// Performs the cheap boot check on a converted rank file: verifies the file size against
/// `data_offset + padded_data_bytes` and verifies `fnv1a(index_bytes) == header_hash`.
///
/// Touching no weight bytes, this finishes in under a millisecond.
pub fn inspect_converted_rank(
    path: &Path,
) -> Result<(ConvertedPreamble, ConvertedRankHeader), String> {
    let (mut preamble, header): (_, ConvertedRankHeader) = read_index(path)?;
    preamble.file_digest = header.file_digest;
    Ok((preamble, header))
}

/// Re-reads and verifies every tensor's FNV-1a digest and the overall `file_digest` of a
/// converted rank file on disk. Called at conversion time and when `--verify-weights` is passed.
pub fn verify_converted_file(path: &Path) -> Result<ConvertedRankHeader, String> {
    let (preamble, header) = inspect_converted_rank(path)?;
    verify_payloads(
        path,
        preamble.data_offset,
        header.tensors.iter().map(|entry| PayloadDigest {
            name: &entry.name,
            offset: entry.slab_offset,
            bytes: entry.bytes,
            digest: entry.digest,
        }),
        header.file_digest,
    )?;
    Ok(header)
}

/// Loads a converted per-rank file into a `ResidentArena`.
///
/// Boot performs the cheap size + `header_hash` check first, makes one contiguous allocation (or
/// `mmap`s and registers the file with `cuMemHostRegister` when `options.mode ==
/// AllocationMode::MmapRegistered`), and reads the payload in parallel 8-16 MB `O_DIRECT` chunks
/// with no CPU re-tiling and no CPU digesting. When `options.verify_weights` is true, it also
/// verifies every tensor digest and `file_digest`.
pub fn load_converted_rank_arena(
    allocator: &mut dyn ArenaAllocator,
    path: &Path,
    expected_rank: usize,
    expected_world: usize,
    expected_plan_hash: u64,
    options: ConvertedLoadOptions,
) -> Result<(ResidentArena, ConvertedLoadReport), String> {
    let (preamble, header) = inspect_converted_rank(path)?;
    if header.rank != expected_rank || header.world != expected_world {
        return Err(format!(
            "{}: converted file is rank {}/{}, but caller requested rank {expected_rank}/{expected_world}",
            path.display(),
            header.rank,
            header.world
        ));
    }
    // A file converted for another plan places other tensors at its offsets: refuse it rather
    // than bind its bytes under this build's names.
    if header.plan_hash != expected_plan_hash {
        return Err(format!(
            "{}: converted for plan {:#018x}, and this build plans {expected_plan_hash:#018x} for \
             rank {expected_rank}/{expected_world}; reconvert (sparkflash convert), or serve from \
             the checkpoint (runtime.converted_dir = \"\", SPARKFLASH_CONVERTED_DIR=\"\")",
            path.display(),
            header.plan_hash
        ));
    }
    // The 640-wide down-projection rows are retired (doc 11 W3a): no kernel reads them now.
    let padded = header
        .tensors
        .iter()
        .filter(|entry| entry.layout == TensorLayout::MoePadded640)
        .count()
        .max(header.padded_moe_tensors);
    if padded > 0 {
        return Err(format!(
            "{}: holds routed down projections padded to the retired 640-wide rows \
             (padded_moe_tensors {padded}); reconvert",
            path.display()
        ));
    }
    let padded_len = usize::try_from(header.padded_data_bytes)
        .map_err(|_| format!("{}: padded_data_bytes does not fit usize", path.display()))?;

    let allocate_started = Instant::now();
    let (base, allocate_ms, upload_ms, read_report) =
        if options.mode == AllocationMode::MmapRegistered {
            let base = allocator.mmap_from_file(path, preamble.data_offset, padded_len)?;
            let alloc_ms = elapsed_ms(allocate_started);
            (base, alloc_ms, 0, None)
        } else {
            let base = allocator.allocate(padded_len).map_err(|error| {
                format!("arena converted single slab ({padded_len} bytes): {error}")
            })?;
            let alloc_ms = elapsed_ms(allocate_started);
            let upload_started = Instant::now();
            let report = allocator.upload_from_file_parallel(
                &base,
                path,
                preamble.data_offset,
                padded_len,
                options.chunk_bytes,
                options.concurrency,
                options.direct_io,
            )?;
            let up_ms = elapsed_ms(upload_started);
            (base, alloc_ms, up_ms, Some(report))
        };

    if options.verify_weights {
        verify_converted_file(path)?;
    }

    let mut slices = BTreeMap::new();
    for entry in &header.tensors {
        slices.insert(
            entry.name.clone(),
            ArenaSlice {
                name: entry.name.clone(),
                group: entry.group,
                ptr: base.offset(entry.slab_offset),
                offset: entry.group_offset,
                bytes: entry.bytes,
                layout: entry.layout,
                digest: entry.digest,
            },
        );
    }
    let groups: Vec<GroupArena> = header
        .groups
        .iter()
        .map(|g| GroupArena {
            group: g.group,
            bytes: g.bytes,
            tensors: g.tensors,
            tiled: g.tiled,
            digest: g.digest,
        })
        .collect();
    let evidence = ArenaEvidence {
        mode: options.mode,
        tensors: header.tensors.len(),
        tiled_tensors: header.tiled_tensors,
        stored_bytes: header.stored_bytes,
        bytes: header.payload_bytes,
        allocated_bytes: header.allocated_bytes,
        allocate_ms,
        upload_ms,
        digest: header.file_digest,
    };
    let arena =
        ResidentArena::from_converted_parts(slices, groups, header.allocated_bytes, evidence);
    let report = ConvertedLoadReport {
        path: path.to_path_buf(),
        header,
        header_hash: preamble.header_hash,
        read_report,
        weights_verified: options.verify_weights,
    };
    Ok((arena, report))
}

#[cfg(test)]
mod tests {
    /// ModelOpt's `U8` codes bind in their routed E2M1 format, as `F4_E2M1` and `I8` do; a `U8`
    /// tensor that is not routed E2M1 codes states no format, and the released words keep theirs.
    #[test]
    fn modelopt_u8_codes_bind_in_their_routed_format() {
        use sparkflash_model::format::StoredFormat;
        let nvfp4 = Some(StoredFormat::NVFP4_FOLDED_16);
        let dense = StoredFormat::FP8_E4M3_TILE_128;
        for word in ["U8", "F4_E2M1", "I8"] {
            assert_eq!(super::stored_format(word, nvfp4, dense), nvfp4, "{word}");
        }
        assert_eq!(super::stored_format("U8", None, dense), None);
        assert_eq!(
            super::stored_format("U8", Some(StoredFormat::FP8_E4M3_TILE_128), dense),
            None
        );
        assert_eq!(
            super::stored_format("I8", None, dense),
            Some(StoredFormat::MXFP4_ROW_32)
        );
        assert_eq!(super::stored_format("F8_E4M3", None, dense), Some(dense));
        assert_eq!(super::stored_format("F8_E4M3", nvfp4, dense), nvfp4);
        assert_eq!(
            super::stored_format("BF16", nvfp4, dense),
            Some(StoredFormat::BF16)
        );
    }

    use super::*;
    use sparkflash_kernels::cuda_driver::Deviceptr;

    #[derive(Default)]
    struct TestAllocator {
        next: u64,
        uploaded: Vec<(u64, Vec<u8>)>,
    }

    impl TestAllocator {
        fn new() -> Self {
            Self {
                next: 0x10_0000,
                uploaded: Vec::new(),
            }
        }
    }

    impl ArenaAllocator for TestAllocator {
        fn allocate(&mut self, bytes: usize) -> Result<Deviceptr, String> {
            let ptr = Deviceptr(self.next);
            self.next += bytes as u64;
            Ok(ptr)
        }

        fn upload(&mut self, destination: &Deviceptr, bytes: &[u8]) -> Result<(), String> {
            self.uploaded.push((destination.0, bytes.to_vec()));
            Ok(())
        }
    }

    fn write_synthetic_checkpoint(dir: &Path) {
        write_synthetic_checkpoint_with(dir, ("F8_E8M0", 72));
    }

    /// The synthetic checkpoint with the down projection's scale plane in `scale` (its dtype and
    /// its stored columns).
    fn write_synthetic_checkpoint_with(dir: &Path, scale: (&str, usize)) {
        // Build a synthetic safetensors shard with:
        // - B12x attention projection (`layers.0.attn.wq_a.weight` [32, 32] F8_E4M3 + `.scale` [1, 1] F8_E8M0)
        // - Routed MoE down projection (`layers.0.ffn.experts.0.w2.weight` [4, 1152] I8 -> [4, 288] per rank -> padded to [4, 320])
        //   and `.w2.scale` [4, 72] F8_E8M0 -> [4, 18] per rank -> padded to [4, 20]
        // - Tail norm (`norm.weight` [32] BF16)
        let tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
            (
                "layers.0.attn.wq_a.scale",
                "F8_E8M0",
                vec![1, 1],
                vec![0x7f],
            ),
            (
                "layers.0.attn.wq_a.weight",
                "F8_E4M3",
                vec![32, 32],
                (0..1024usize).map(|i| (i % 251) as u8).collect(),
            ),
            (
                "layers.0.ffn.experts.0.w2.scale",
                scale.0,
                vec![4, scale.1],
                (0..4 * scale.1).map(|i| ((i % 120) + 1) as u8).collect(),
            ),
            (
                "layers.0.ffn.experts.0.w2.weight",
                "I8",
                vec![4, 1152],
                (0..4 * 1152).map(|i| (i % 253) as u8).collect(),
            ),
            ("norm.weight", "BF16", vec![32], vec![1u8; 64]),
        ];

        write_checkpoint_shards(dir, &[("model-00001-of-00001.safetensors", tensors)]);
        write_released_deepseek_config(dir);
    }

    /// The released DeepSeek configuration, so a synthetic checkpoint under its names is described
    /// as the release is: each tensor planned by the class its layout row states (doc 11 W2).
    fn write_released_deepseek_config(dir: &Path) {
        fs::write(
            dir.join("config.json"),
            include_str!(
                "../../sparkflash-model-deepseek-v41/config/deepseek_v41_flash.released.json"
            ),
        )
        .expect("write config.json");
    }

    /// One tensor of a synthetic shard: name, dtype word, shape, stored bytes.
    type SyntheticTensor<'a> = (&'a str, &'a str, Vec<usize>, Vec<u8>);

    /// Writes each `(shard file, tensors)` pair as a safetensors shard, and one index naming them.
    fn write_checkpoint_shards(dir: &Path, shards: &[(&str, Vec<SyntheticTensor<'_>>)]) {
        let mut weight_map = Vec::new();
        for (shard_name, tensors) in shards {
            fs::write(dir.join(shard_name), shard_bytes(tensors)).expect("write shard");
            weight_map.extend(
                tensors
                    .iter()
                    .map(|(name, ..)| format!("\"{name}\":\"{shard_name}\"")),
            );
        }
        let index_text = format!(
            "{{\"metadata\":{{}},\"weight_map\":{{{}}}}}",
            weight_map.join(",")
        );
        fs::write(dir.join("model.safetensors.index.json"), index_text).expect("write index");
    }

    /// The bytes of one safetensors shard holding `tensors` in order.
    fn shard_bytes(tensors: &[SyntheticTensor<'_>]) -> Vec<u8> {
        let mut header = String::from("{");
        let mut offset = 0u64;
        for (idx, (name, dtype, shape, bytes)) in tensors.iter().enumerate() {
            if idx > 0 {
                header.push(',');
            }
            let begin = offset;
            offset += bytes.len() as u64;
            let shape_text = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_text}],\"data_offsets\":[{begin},{offset}]}}"
            ));
        }
        header.push('}');
        let mut header_bytes = header.into_bytes();
        while (8 + header_bytes.len()) % 8 != 0 {
            header_bytes.push(b' ');
        }
        let mut file_bytes = Vec::new();
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        for (_, _, _, bytes) in tensors {
            file_bytes.extend_from_slice(bytes);
        }
        file_bytes
    }

    /// The synthetic checkpoint's tensors in one shard and an Engram table (layer 1) in a shard
    /// of its own, the way the release keeps its tables apart.
    fn write_checkpoint_with_engram_table(dir: &Path) -> Vec<u8> {
        write_synthetic_checkpoint(dir);
        let index: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(dir.join("model.safetensors.index.json")).expect("index"),
        )
        .expect("index json");
        assert_eq!(index["weight_map"].as_object().map(|m| m.len()), Some(5));
        fs::remove_file(dir.join("model-00001-of-00001.safetensors")).expect("remove shard");
        let table: Vec<u8> = (0..1024usize).map(|i| (i % 249) as u8).collect();
        let main: Vec<SyntheticTensor<'_>> = vec![
            (
                "layers.0.attn.wq_a.scale",
                "F8_E8M0",
                vec![1, 1],
                vec![0x7f],
            ),
            (
                "layers.0.attn.wq_a.weight",
                "F8_E4M3",
                vec![32, 32],
                (0..1024usize).map(|i| (i % 251) as u8).collect(),
            ),
            (
                "layers.0.ffn.experts.0.w2.scale",
                "F8_E8M0",
                vec![4, 72],
                (0..4 * 72).map(|i| ((i % 120) + 1) as u8).collect(),
            ),
            (
                "layers.0.ffn.experts.0.w2.weight",
                "I8",
                vec![4, 1152],
                (0..4 * 1152).map(|i| (i % 253) as u8).collect(),
            ),
            ("norm.weight", "BF16", vec![32], vec![1u8; 64]),
        ];
        let tables: Vec<SyntheticTensor<'_>> = vec![
            (
                "layers.1.engram.embed.scale",
                "F8_E8M0",
                vec![4, 8],
                vec![0x7f; 32],
            ),
            (
                "layers.1.engram.embed.weight",
                "F8_E4M3",
                vec![4, 256],
                table.clone(),
            ),
        ];
        write_checkpoint_shards(
            dir,
            &[
                ("model-00001-of-00002.safetensors", main),
                ("model-00002-of-00002.safetensors", tables),
            ],
        );
        write_released_deepseek_config(dir);
        table
    }

    /// The shards a rank pages at serve time (here the Engram table's) land in the converted
    /// directory's tables (linked on one filesystem), a second convert keeps them, and a source
    /// over the checkpoint opened with them reads the table from there.
    #[test]
    fn conversion_places_the_paged_table_shards_beside_the_rank_files() {
        let ckpt_dir = tempfile::tempdir().expect("ckpt_dir");
        let out_dir = tempfile::tempdir().expect("out_dir");
        let table_bytes = write_checkpoint_with_engram_table(ckpt_dir.path());
        let mut options = ConvertOptions::new(ckpt_dir.path(), out_dir.path());
        options.ranks = vec![0];
        let manifest = convert_checkpoint(&options).expect("convert_checkpoint");
        let table = "model-00002-of-00002.safetensors";
        let stored = fs::metadata(ckpt_dir.path().join(table))
            .expect("shard")
            .len();
        assert_eq!(manifest.tables.len(), 1, "{:?}", manifest.tables);
        assert_eq!(manifest.tables[0].shard, table);
        assert_eq!(manifest.tables[0].bytes, stored);
        assert_eq!(manifest.tables[0].placed, "linked");
        let tables = out_dir
            .path()
            .join(sparkflash_weights::rank_file::TABLES_DIR);
        assert_eq!(
            fs::metadata(tables.join(table)).expect("placed").len(),
            stored
        );
        assert!(!tables.join("model-00001-of-00002.safetensors").exists());

        let again = convert_checkpoint(&options).expect("convert again");
        assert_eq!(again.tables[0].placed, "present");

        let source = SafeTensorsSource::open(
            ckpt_dir.path(),
            &ckpt_dir.path().join("model.safetensors.index.json"),
        )
        .expect("source")
        .with_local_shards(&tables)
        .expect("local shards");
        assert_eq!(source.local_shards().len(), 1);
        assert_eq!(source.shard_path(table), tables.join(table));
        // A local copy of another length than the checkpoint's own is refused, never read.
        let stale = tempfile::tempdir().expect("stale");
        fs::write(stale.path().join(table), b"stale").expect("stale copy");
        let refused = SafeTensorsSource::open(
            ckpt_dir.path(),
            &ckpt_dir.path().join("model.safetensors.index.json"),
        )
        .expect("source")
        .with_local_shards(stale.path());
        assert!(refused.is_err());
        // With the checkpoint's own copy gone, the table still reads from the converted dir.
        fs::remove_file(ckpt_dir.path().join(table)).expect("remove checkpoint table");
        let (file, start, len) = sparkflash_weights::weights::WeightSource::file_region(
            &source,
            "layers.1.engram.embed.weight",
        )
        .expect("a file source")
        .expect("region");
        assert_eq!(len as usize, table_bytes.len());
        let mut read = vec![0u8; table_bytes.len()];
        std::os::unix::fs::FileExt::read_exact_at(&*file, &mut read, start).expect("read placed");
        assert_eq!(read, table_bytes);
    }

    static PROGRESS_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static PROGRESS_DONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    fn record_progress(done: u64, _total: u64, _detail: &str) {
        PROGRESS_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        PROGRESS_DONE.store(done, std::sync::atomic::Ordering::Relaxed);
    }

    #[test]
    fn conversion_reports_progress_and_finishes_at_the_total() {
        PROGRESS_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
        PROGRESS_DONE.store(0, std::sync::atomic::Ordering::Relaxed);
        let ckpt_dir = tempfile::tempdir().expect("ckpt_dir");
        let out_dir = tempfile::tempdir().expect("out_dir");
        write_synthetic_checkpoint(ckpt_dir.path());
        let mut options = ConvertOptions::new(ckpt_dir.path(), out_dir.path());
        options.ranks = vec![0];
        options.progress = Some(record_progress);
        let manifest = convert_checkpoint(&options).expect("convert_checkpoint");
        assert_eq!(manifest.ranks.len(), 1);
        assert!(
            PROGRESS_CALLS.load(std::sync::atomic::Ordering::Relaxed) >= 2,
            "expected at least the start and end reports"
        );
        assert_eq!(
            PROGRESS_DONE.load(std::sync::atomic::Ordering::Relaxed),
            manifest.ranks[0].payload_bytes
        );
    }

    /// An NVFP4 down projection at 2304 columns over four ranks holds the same 288 code bytes a
    /// row as MXFP4's, beside an E4M3 plane of 36 bytes a row: the 640-wide MXFP4 kernel reads
    /// neither, so the pair is stored as read (the scaled experts read 288-byte rows).
    #[test]
    fn an_nvfp4_down_projection_is_not_padded_to_the_mxfp4_row() {
        let ckpt_dir = tempfile::tempdir().expect("ckpt_dir");
        let out_dir = tempfile::tempdir().expect("out_dir");
        write_synthetic_checkpoint_with(ckpt_dir.path(), ("F8_E4M3", 144));
        let mut options = ConvertOptions::new(ckpt_dir.path(), out_dir.path());
        options.ranks = vec![0];
        let manifest = convert_checkpoint(&options).expect("convert_checkpoint");
        assert_eq!(manifest.ranks[0].padded_moe_tensors, 0);
        let (_preamble, header) =
            inspect_converted_rank(&out_dir.path().join("rank-0-of-4.bin")).expect("inspect");
        let moe: Vec<(&str, TensorLayout, &[usize])> = header
            .tensors
            .iter()
            .filter(|t| t.group == ResidentGroup::ExpertsRow)
            .map(|t| (t.name.as_str(), t.layout, t.shard_shape.as_slice()))
            .collect();
        assert_eq!(
            moe,
            vec![
                (
                    "layers.0.ffn.experts.0.w2.weight",
                    TensorLayout::Stored,
                    &[4, 288][..]
                ),
                (
                    "layers.0.ffn.experts.0.w2.scale",
                    TensorLayout::Stored,
                    &[4, 36][..]
                ),
            ]
        );
    }

    /// The plan hash this build plans `ckpt` with at `rank`/`world`: what the serve passes the load.
    fn planned_hash(ckpt: &Path, rank: usize, world: usize) -> u64 {
        let (_source, entries) = load_checkpoint_headers_once(ckpt).expect("the headers");
        ResidentPlan::plan(rank, world, entries)
            .expect("the plan")
            .plan_hash()
    }

    #[test]
    fn a_rank_file_from_another_plan_is_refused_by_name() {
        let ckpt_dir = tempfile::tempdir().expect("ckpt_dir");
        let out_dir = tempfile::tempdir().expect("out_dir");
        write_synthetic_checkpoint(ckpt_dir.path());
        let mut options = ConvertOptions::new(ckpt_dir.path(), out_dir.path());
        options.ranks = vec![0];
        convert_checkpoint(&options).expect("convert_checkpoint");
        let path = out_dir.path().join("rank-0-of-4.bin");
        let hash = planned_hash(ckpt_dir.path(), 0, 4);
        let error = load_converted_rank_arena(
            &mut TestAllocator::new(),
            &path,
            0,
            4,
            hash ^ 1,
            ConvertedLoadOptions::default(),
        )
        .map(|_| ())
        .expect_err("another plan's file is refused");
        for needle in [
            format!("{hash:#018x}"),
            format!("{:#018x}", hash ^ 1),
            "reconvert".to_owned(),
            "serve from the checkpoint".to_owned(),
        ] {
            assert!(error.contains(&needle), "{needle}: {error}");
        }
        load_converted_rank_arena(
            &mut TestAllocator::new(),
            &path,
            0,
            4,
            hash,
            ConvertedLoadOptions::default(),
        )
        .expect("this plan's file loads");
    }

    /// A rank file written with the retired 640-wide down-projection rows is refused at load, by
    /// name, even under this build's plan hash (which cannot see the padding).
    #[test]
    fn a_padded_rank_file_is_refused_by_name() {
        let ckpt_dir = tempfile::tempdir().expect("ckpt_dir");
        let out_dir = tempfile::tempdir().expect("out_dir");
        write_synthetic_checkpoint(ckpt_dir.path());
        let mut options = ConvertOptions::new(ckpt_dir.path(), out_dir.path());
        options.ranks = vec![0];
        convert_checkpoint(&options).expect("convert_checkpoint");
        let path = out_dir.path().join("rank-0-of-4.bin");
        // Forge what the retired converter wrote: the down projection marked 640-padded.
        let (preamble, mut header) = inspect_converted_rank(&path).expect("inspect");
        let w2 = header
            .tensors
            .iter_mut()
            .find(|entry| entry.name == "layers.0.ffn.experts.0.w2.weight")
            .expect("the down projection");
        w2.layout = TensorLayout::MoePadded640;
        let index = serde_json::to_vec(&header).expect("the index");
        let mut bytes = fs::read(&path).expect("read");
        assert!(PREAMBLE_BYTES + index.len() <= DATA_ALIGN_BYTES);
        let forged = ConvertedPreamble {
            index_len: index.len() as u64,
            header_hash: crate::arena::fnv1a(&index),
            ..preamble
        };
        bytes[..PREAMBLE_BYTES].copy_from_slice(&forged.encode());
        bytes[PREAMBLE_BYTES..PREAMBLE_BYTES + index.len()].copy_from_slice(&index);
        fs::write(&path, &bytes).expect("write the forged file");
        let error = load_converted_rank_arena(
            &mut TestAllocator::new(),
            &path,
            0,
            4,
            planned_hash(ckpt_dir.path(), 0, 4),
            ConvertedLoadOptions::default(),
        )
        .map(|_| ())
        .expect_err("a padded file is refused");
        assert!(error.contains("retired 640-wide rows"), "{error}");
        assert!(error.contains("reconvert"), "{error}");
    }

    /// The planned header's layout digest is the written file's, and it sees the B12x choices the
    /// plan hash cannot (doc 11 W0a).
    #[test]
    fn the_layout_digest_of_the_planned_header_equals_the_written_file() {
        let ckpt_dir = tempfile::tempdir().expect("ckpt_dir");
        write_synthetic_checkpoint(ckpt_dir.path());
        let (_source, entries) =
            load_checkpoint_headers_once(ckpt_dir.path()).expect("the synthetic headers");
        let out_dir = tempfile::tempdir().expect("out_dir");
        let mut options = ConvertOptions::new(ckpt_dir.path(), out_dir.path());
        options.ranks = vec![0];
        convert_checkpoint(&options).expect("convert_checkpoint");
        let (_preamble, written) =
            inspect_converted_rank(&out_dir.path().join("rank-0-of-4.bin")).expect("inspect");
        let plan = ResidentPlan::plan(0, 4, entries).expect("the plan");
        let planned = plan_rank_file(&plan, 0, 4).expect("the planned file");
        assert_eq!(written.layout_digest(), planned.header.layout_digest());
        assert_eq!(written.plan_hash, plan.plan_hash());
        let mut untiled = planned.header.clone();
        let tiled = untiled
            .tensors
            .iter_mut()
            .find(|entry| entry.layout == TensorLayout::B12x)
            .expect("a tiled tensor");
        tiled.layout = TensorLayout::Stored;
        assert_eq!(untiled.plan_hash, written.plan_hash);
        assert_ne!(
            untiled.layout_digest(),
            written.layout_digest(),
            "the layout digest sees the tiling"
        );
    }

    #[test]
    fn convert_writes_b12x_and_stored_moe_rows_with_scales_adjacent_and_loads_via_parallel_pread() {
        let ckpt_dir = tempfile::tempdir().expect("ckpt_dir");
        let out_dir = tempfile::tempdir().expect("out_dir");
        write_synthetic_checkpoint(ckpt_dir.path());

        let mut options = ConvertOptions::new(ckpt_dir.path(), out_dir.path());
        options.ranks = vec![0, 1];
        let manifest = convert_checkpoint(&options).expect("convert_checkpoint");
        assert_eq!(manifest.ranks.len(), 2);
        assert_eq!(manifest.ranks[0].tiled_tensors, 1);
        assert_eq!(manifest.ranks[0].padded_moe_tensors, 0);
        assert!(!manifest.pad_moe_640);

        // The fixture's files are pinned byte for byte: the writer is shared with other packs, and
        // a change to what it writes would leave the rank files already on the nodes unreadable.
        // These are the bytes the converter wrote with `--no-pad-moe-640` before the padding was
        // retired (doc 11 W3a).
        for (name, digest) in [
            ("rank-0-of-4.bin", 0x3fb8_48c0_a743_6f70),
            ("rank-1-of-4.bin", 0x392f_7ffb_a31e_e199),
        ] {
            let bytes = fs::read(out_dir.path().join(name)).expect("read the rank file");
            assert_eq!(
                (bytes.len(), crate::arena::fnv1a(&bytes)),
                (8192, digest),
                "{name} is not the bytes this converter has always written"
            );
        }

        let rank0_path = out_dir.path().join("rank-0-of-4.bin");
        let (_preamble, header) = inspect_converted_rank(&rank0_path).expect("inspect rank 0");

        // Verify scales are stored immediately after their weights inside each group.
        let attn_names: Vec<&str> = header
            .tensors
            .iter()
            .filter(|t| t.group == ResidentGroup::AttentionReplicated)
            .map(|t| t.name.as_str())
            .collect();
        assert_eq!(
            attn_names,
            vec!["layers.0.attn.wq_a.weight", "layers.0.attn.wq_a.scale"],
            "scale must immediately follow its weight"
        );

        let moe_entries: Vec<&ConvertedTensorEntry> = header
            .tensors
            .iter()
            .filter(|t| t.group == ResidentGroup::ExpertsRow)
            .collect();
        assert_eq!(moe_entries.len(), 2);
        assert_eq!(moe_entries[0].name, "layers.0.ffn.experts.0.w2.weight");
        assert_eq!(moe_entries[0].layout, TensorLayout::Stored);
        assert_eq!(moe_entries[0].shard_shape, vec![4, 288]);
        assert_eq!(moe_entries[0].bytes, 4 * 288);
        assert_eq!(moe_entries[1].name, "layers.0.ffn.experts.0.w2.scale");
        assert_eq!(moe_entries[1].layout, TensorLayout::Stored);
        assert_eq!(moe_entries[1].shard_shape, vec![4, 18]);
        assert_eq!(moe_entries[1].bytes, 4 * 18);

        // Load into ResidentArena via parallel direct I/O.
        let mut allocator = TestAllocator::new();
        let (arena, report) = load_converted_rank_arena(
            &mut allocator,
            &rank0_path,
            0,
            4,
            planned_hash(ckpt_dir.path(), 0, 4),
            ConvertedLoadOptions {
                chunk_bytes: 4096,
                concurrency: 4,
                verify_weights: true,
                ..ConvertedLoadOptions::default()
            },
        )
        .expect("load converted arena");
        assert!(report.weights_verified);
        assert_eq!(arena.len(), 5);
        assert_eq!(
            arena
                .slice("layers.0.ffn.experts.0.w2.weight")
                .expect("w2 weight")
                .bytes,
            4 * 288
        );
        assert_eq!(
            arena
                .slice("layers.0.ffn.experts.0.w2.scale")
                .expect("w2 scale")
                .bytes,
            4 * 18
        );
    }

    #[test]
    fn w1_glm_ranks_convert_into_base_format_and_load_into_arena() {
        let ckpt_dir = tempfile::tempdir().expect("ckpt_dir");
        let out_dir = tempfile::tempdir().expect("out_dir");
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../sparkflash-model-deepseek-v41/tests/fixtures/glm-tiny/config.json");
        let cfg_text = fs::read_to_string(&fixture).expect("read glm-tiny config");
        fs::write(ckpt_dir.path().join("config.json"), &cfg_text).expect("write config.json");

        // Write one safetensors shard carrying GLM KDA, absorbed MLA, MoE, and head tensors
        // under GLM's HuggingFace checkpoint names so open_checkpoint + described_header_metadata
        // maps every slot, split, and FP8_BLOCK_128 stored format.
        let tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
            (
                "model.language_model.embed_tokens.weight",
                "BF16",
                vec![256, 256],
                vec![1u8; 256 * 256 * 2],
            ),
            (
                "model.language_model.layers.0.self_attn.q_proj.weight",
                "BF16",
                vec![256, 256],
                vec![2u8; 256 * 256 * 2],
            ),
            (
                "model.language_model.layers.0.self_attn.o_proj.weight",
                "BF16",
                vec![256, 256],
                vec![4u8; 256 * 256 * 2],
            ),
            (
                "model.language_model.layers.0.self_attn.q_conv1d.weight",
                "BF16",
                vec![256, 1, 4],
                vec![6u8; 256 * 4 * 2],
            ),
            (
                "model.language_model.layers.0.self_attn.A_log",
                "F32",
                vec![4],
                vec![7u8; 4 * 4],
            ),
            (
                "model.language_model.layers.6.self_attn.q_a_proj.weight",
                "BF16",
                vec![128, 256],
                vec![8u8; 128 * 256 * 2],
            ),
            (
                "model.language_model.layers.6.self_attn.q_b_proj.weight",
                "F8_E4M3",
                vec![512, 128],
                vec![9u8; 512 * 128],
            ),
            (
                "model.language_model.layers.6.self_attn.q_b_proj.weight_scale_inv",
                "F32",
                vec![4, 1],
                vec![3u8; 4 * 4],
            ),
            (
                "model.language_model.layers.6.self_attn.o_proj.weight",
                "F8_E4M3",
                vec![256, 512],
                vec![10u8; 256 * 512],
            ),
            (
                "model.language_model.layers.6.self_attn.o_proj.weight_scale_inv",
                "F32",
                vec![2, 4],
                vec![5u8; 8 * 4],
            ),
            (
                "model.language_model.norm.weight",
                "BF16",
                vec![256],
                vec![11u8; 256 * 2],
            ),
            (
                "lm_head.weight",
                "BF16",
                vec![256, 256],
                vec![12u8; 256 * 256 * 2],
            ),
        ];
        let shard_name = "model-00001-of-00001.safetensors";
        let mut header = String::from("{");
        let mut offset = 0u64;
        for (idx, (name, dtype, shape, bytes)) in tensors.iter().enumerate() {
            if idx > 0 {
                header.push(',');
            }
            let begin = offset;
            offset += bytes.len() as u64;
            let shape_text = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_text}],\"data_offsets\":[{begin},{offset}]}}"
            ));
        }
        header.push('}');
        let mut header_bytes = header.into_bytes();
        while (8 + header_bytes.len()) % 8 != 0 {
            header_bytes.push(b' ');
        }
        let mut file_bytes = Vec::new();
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        for (_, _, _, bytes) in &tensors {
            file_bytes.extend_from_slice(bytes);
        }
        fs::write(ckpt_dir.path().join(shard_name), file_bytes).expect("write shard");
        let mut weight_map = String::new();
        for (idx, (name, _, _, _)) in tensors.iter().enumerate() {
            if idx > 0 {
                weight_map.push(',');
            }
            weight_map.push_str(&format!("\"{name}\":\"{shard_name}\""));
        }
        fs::write(
            ckpt_dir.path().join("model.safetensors.index.json"),
            format!("{{\"metadata\":{{}},\"weight_map\":{{{weight_map}}}}}"),
        )
        .expect("write index");

        let mut options = ConvertOptions::new(ckpt_dir.path(), out_dir.path());
        options.world_size = 4;
        options.ranks = vec![0, 1, 2, 3];
        options.verify = true;
        let manifest = convert_checkpoint(&options).expect("convert glm ranks at world 4");
        assert_eq!(manifest.ranks.len(), 4);
        // FP8_BLOCK_128 weights must stay TensorLayout::Stored (never B12x-tiled).
        assert_eq!(manifest.ranks[0].tiled_tensors, 0);
        assert_eq!(manifest.ranks[0].padded_moe_tensors, 0);

        let rank0_path = out_dir.path().join(rank_file_name(0, 4));
        let (_, header) = inspect_converted_rank(&rank0_path).expect("inspect rank 0");
        let kda_q = header
            .tensors
            .iter()
            .find(|t| t.name == "layers.0.attn.q_proj.weight")
            .expect("kda q_proj");
        assert_eq!(
            kda_q.shard_shape,
            vec![64, 256],
            "kda q_proj splits rows across 4 ranks"
        );
        assert_eq!(kda_q.layout, TensorLayout::Stored);
        let kda_o = header
            .tensors
            .iter()
            .find(|t| t.name == "layers.0.attn.o_proj.weight")
            .expect("kda o_proj");
        assert_eq!(
            kda_o.shard_shape,
            vec![256, 64],
            "kda o_proj splits columns across 4 ranks"
        );
        let a_log = header
            .tensors
            .iter()
            .find(|t| t.name == "layers.0.attn.A_log")
            .expect("kda A_log");
        assert_eq!(
            a_log.shard_shape,
            vec![1],
            "kda a_log splits 1-D vector across 4 ranks"
        );
        let conv = header
            .tensors
            .iter()
            .find(|t| t.name == "layers.0.attn.q_conv1d.weight")
            .expect("kda q_conv1d");
        assert_eq!(
            conv.shard_shape,
            vec![64, 1, 4],
            "kda q_conv1d splits conv rows across 4 ranks"
        );
        let q_a = header
            .tensors
            .iter()
            .find(|t| t.name == "layers.6.attn.wq_a.weight")
            .expect("mla wq_a");
        assert_eq!(q_a.shard_shape, vec![128, 256], "mla wq_a is replicated");

        let mut allocator = TestAllocator::new();
        let (arena, report) = load_converted_rank_arena(
            &mut allocator,
            &rank0_path,
            0,
            4,
            planned_hash(ckpt_dir.path(), 0, 4),
            ConvertedLoadOptions {
                chunk_bytes: 4096,
                concurrency: 2,
                verify_weights: true,
                ..ConvertedLoadOptions::default()
            },
        )
        .expect("load converted GLM rank 0 arena");
        assert!(report.weights_verified);
        assert_eq!(
            arena
                .slice("layers.0.attn.q_proj.weight")
                .expect("slice")
                .bytes,
            64 * 256 * 2
        );
        assert_eq!(
            arena
                .slice("layers.0.attn.o_proj.weight")
                .expect("slice")
                .bytes,
            256 * 64 * 2
        );
        assert_eq!(
            arena
                .slice("layers.6.attn.wo.weight")
                .expect("mla wo")
                .bytes,
            256 * 128
        );
    }
}
