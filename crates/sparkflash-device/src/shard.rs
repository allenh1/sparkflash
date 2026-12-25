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

//! Per-rank sharding of checkpoint tensors: the plan, its verification and the slice reader.
//!
//! A TP rank must read only its own slice of the checkpoint. The file set is 475 GiB, and a rank
//! that materialised a whole row-parallel tensor before slicing it would read four times the
//! bytes it keeps (the w2 expert tensors alone would add roughly 63 GiB per rank). The plan
//! records which stored axis each tensor shards along; [ShardPlan::verify] checks that axis and
//! the per-rank shape against the shard's own header before any read; [ShardPlan::read] turns a
//! tensor into byte ranges - one contiguous range for a row block, one contiguous range per row
//! for a column block - and hands them to the checkpoint reader.
//!
//! Nothing here allocates device memory or does arithmetic, so the whole module is host-testable
//! against a synthetic safetensors container, and the ignored test at the bottom checks the real
//! released checkpoint's layer-0 shapes when a host has it.

use std::collections::BTreeMap;

use sparkflash_engine::WeightError;
use sparkflash_engine::safetensors::SafeTensorsSource;
use sparkflash_engine::weights::WeightSource;
use sparkflash_model::TpPlan;

/// The checkpoint axis a tensor shards along under tensor parallelism.
///
/// The rules mirror the released reference: column-parallel linears split the output axis,
/// row-parallel linears split the input axis, and the replicated tensors are held whole on every
/// rank (docs/archive/build/tp4-design.md section 3 has the per-tensor map).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShardRule {
    /// Every rank holds the whole tensor (the reference's disable_tp / ReplicatedLinear tensors).
    Replicated,
    /// Column-parallel: the output axis (stored axis 0) is split into equal row blocks.
    Column,
    /// Row-parallel: the input axis (stored axis 1) is split into equal column blocks, one
    /// contiguous byte segment per row. A row-parallel tensor also needs the all-reduce after its
    /// GEMM; this module only describes the slice.
    Row,
}

impl ShardRule {
    /// The rule a layout's split states for a whole tensor, or `None` for a split no single rule
    /// states (a key/value, expert, stacked or tiled run, which the plan cuts by its part).
    pub fn stated(split: sparkflash_model::layout::TensorSplit) -> Option<Self> {
        use sparkflash_model::layout::TensorSplit;
        match split {
            TensorSplit::Whole => Some(Self::Replicated),
            TensorSplit::Rows | TensorSplit::Conv | TensorSplit::Vector => Some(Self::Column),
            TensorSplit::Columns => Some(Self::Row),
            TensorSplit::KvRows
            | TensorSplit::ExpertRows
            | TensorSplit::ExpertColumns
            | TensorSplit::ExpertAxis
            | TensorSplit::StackedRows
            | TensorSplit::StackedColumns
            | TensorSplit::Tiles
            | TensorSplit::TileRows => None,
        }
    }

    /// The rule a rank's share of a tensor is cut by under a layout's split: [Self::stated]'s
    /// rule, and for a key/value, expert, stacked or tiled run the axis its runs cut (the first
    /// axis's runs by output rows, the second's by input columns). `None` for `expert_axis`,
    /// whose runs are experts, not a share of one tensor's rows or columns.
    pub fn cut(split: sparkflash_model::layout::TensorSplit) -> Option<Self> {
        use sparkflash_model::layout::TensorSplit;
        Self::stated(split).or(match split {
            TensorSplit::KvRows
            | TensorSplit::ExpertRows
            | TensorSplit::StackedRows
            | TensorSplit::TileRows => Some(Self::Column),
            TensorSplit::ExpertColumns | TensorSplit::StackedColumns | TensorSplit::Tiles => {
                Some(Self::Row)
            }
            _ => None,
        })
    }

    /// A one-word name for evidence files.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Replicated => "replicated",
            Self::Column => "column",
            Self::Row => "row",
        }
    }
}

/// Why a shard plan could not be built, verified or read.
#[derive(Debug, thiserror::Error)]
pub enum ShardError {
    /// The plan does not describe this tensor, or the degree/shape arithmetic is impossible.
    #[error("shard plan: {0}")]
    Plan(String),
    /// The checkpoint reader failed.
    #[error(transparent)]
    Weights(#[from] WeightError),
}

/// One verified tensor slice, as reported before any bytes are read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedTensor {
    /// The checkpoint name.
    pub name: String,
    /// The rule the plan records.
    pub rule: ShardRule,
    /// The dtype word the shard header carries.
    pub dtype: String,
    /// The shape stored on disk (a packed FP4 tensor keeps its packed shape here).
    pub stored_shape: Vec<usize>,
    /// This rank's slice shape.
    pub shard_shape: Vec<usize>,
    /// The bytes this rank will read.
    pub shard_bytes: u64,
    /// The bytes one stored row occupies.
    pub row_bytes: u64,
    /// The number of byte ranges the read will issue.
    pub ranges: usize,
}

/// One rank's slice of a tensor, read from the checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredShard {
    /// The checkpoint name.
    pub name: String,
    /// The rule the plan records.
    pub rule: ShardRule,
    /// The dtype word the shard header carries.
    pub dtype: String,
    /// The shape stored on disk.
    pub stored_shape: Vec<usize>,
    /// This rank's slice shape.
    pub shard_shape: Vec<usize>,
    /// The slice bytes, in stored row-major order.
    pub bytes: Vec<u8>,
    /// The number of byte ranges the read issued.
    pub ranges: usize,
}

/// The slice geometry of one tensor, computed from its header alone.
#[derive(Debug, Clone, Copy)]
struct SliceGeometry {
    shard_bytes: u64,
    stored_bytes: u64,
    row_bytes: u64,
    ranges: usize,
}

/// A rank's sharding plan: one rule per checkpoint tensor name.
#[derive(Debug, Clone)]
pub struct ShardPlan {
    tp_rank: usize,
    tp_world: usize,
    rules: BTreeMap<String, ShardRule>,
    /// The runs a column-parallel tensor's rows stack, when its layout states several
    /// ([Self::insert_sections]): a rank reads its share of each run, in order.
    sections: BTreeMap<String, Vec<usize>>,
    /// The run of whole tiles a tensor's split axis gives this rank, as `(first, count)` in the
    /// tensor's own units, when its share is not the even one ([Self::insert_run]).
    runs: BTreeMap<String, (usize, usize)>,
}

/// A packed BF16 weight as its logical rows: the stored `[rows, row_bytes]` U8 tensor and the
/// escape list the checkpoint holds beside it as `<matrix>.escape`.
///
/// The packed word form is an arrangement of BF16 rows, not another arithmetic
/// ([sparkflash_model::packed_bf16]). A rank's slice of it is a slice of the logical rows, so the
/// plan reads the whole store with its escape list, unpacks it, and cuts the slice from the BF16
/// rows; a Row (inner-axis) slice cannot be cut from the packed words at all.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedWeight {
    /// The escape list's checkpoint name.
    pub escape: String,
    /// The logical rows.
    pub rows: usize,
    /// The logical BF16 columns.
    pub columns: usize,
}

impl PackedWeight {
    /// The escape list's name beside a packed weight's name.
    #[must_use]
    pub fn escape_name(weight: &str) -> Option<String> {
        weight
            .strip_suffix(".weight")
            .map(|base| format!("{base}.escape"))
    }

    /// The packed store behind `name`, when the checkpoint holds its escape list beside it.
    ///
    /// # Errors
    /// [ShardError::Plan] when an escape list sits beside a tensor that is not `[rows, stride]`
    /// U8 with one of the packed form's strides.
    pub fn of(
        dtype: &str,
        shape: &[usize],
        name: &str,
        has_escape: bool,
    ) -> Result<Option<Self>, ShardError> {
        let Some(escape) = Self::escape_name(name).filter(|_| has_escape) else {
            return Ok(None);
        };
        let [rows, stride] = shape else {
            return Err(ShardError::Plan(format!(
                "{name}: a packed BF16 weight (its escape list {escape} beside it) is stored two-dimensional, not {shape:?}"
            )));
        };
        if dtype != "U8" {
            return Err(ShardError::Plan(format!(
                "{name}: a packed BF16 weight (its escape list {escape} beside it) is stored as U8 bytes, not {dtype}"
            )));
        }
        let columns = sparkflash_model::packed_bf16::columns_of_row_bytes(*stride).ok_or_else(|| {
            ShardError::Plan(format!(
                "{name}: a packed row of {stride} bytes is not one of the packed BF16 form's strides"
            ))
        })?;
        Ok(Some(Self {
            escape,
            rows: *rows,
            columns,
        }))
    }

    /// The packed weight behind `name` in a checkpoint.
    ///
    /// # Errors
    /// As [Self::of], and a header read failure.
    pub fn in_source<S: WeightSource + ?Sized>(
        source: &S,
        name: &str,
    ) -> Result<Option<Self>, ShardError> {
        let has_escape = Self::escape_name(name).is_some_and(|escape| source.contains(&escape));
        if !has_escape {
            return Ok(None);
        }
        let spec = source.spec(name)?;
        Self::of(spec.dtype.name(), &spec.shape, name, true)
    }

    /// The logical shape the rows stand for.
    #[must_use]
    pub fn shape(&self) -> Vec<usize> {
        vec![self.rows, self.columns]
    }

    /// The logical BF16 bytes.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        (self.rows * self.columns * 2) as u64
    }

    /// Reads the store and its escape list and unpacks the whole matrix to BF16 rows.
    ///
    /// # Errors
    /// A read failure, or a store and escape list that are not one matrix.
    pub fn unpack<S: WeightSource + ?Sized>(
        &self,
        source: &S,
        name: &str,
    ) -> Result<Vec<u8>, ShardError> {
        let packed = source.read(name)?;
        let escapes = source.read(&self.escape)?;
        if escapes.len() % 4 != 0 {
            return Err(ShardError::Plan(format!(
                "{}: an escape list of {} bytes is not whole u32 entries",
                self.escape,
                escapes.len()
            )));
        }
        let entries: Vec<u32> = escapes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|entry| u32::from_le_bytes(*entry))
            .collect();
        sparkflash_model::packed_bf16::unpack(self.rows, self.columns, &packed, &entries)
            .map_err(|error| ShardError::Plan(format!("{name}: {error}")))
    }

    /// The values of `name` as the plan reads them: a packed BF16 weight unpacked with its escape
    /// list into the BF16 rows it stands for, any other weight as stored. `stated_packed` is
    /// whether the plan reads the weight in the packed layout.
    ///
    /// # Errors
    /// [ShardError::Plan] when the checkpoint and the plan disagree on the packed form (an escape
    /// list the plan does not state, or none where it states one), plus [Self::in_source]'s and
    /// [Self::unpack]'s failures.
    pub fn read_stated<S: WeightSource + ?Sized>(
        source: &S,
        name: &str,
        stated_packed: bool,
    ) -> Result<StatedWeight, ShardError> {
        let packed = Self::in_source(source, name)?;
        if packed.is_some() != stated_packed {
            return Err(ShardError::Plan(format!(
                "{name}: the plan reads it {} but the checkpoint {} beside it",
                if stated_packed { "packed" } else { "as stored" },
                if packed.is_some() {
                    "stores an escape list"
                } else {
                    "has no escape list"
                }
            )));
        }
        match packed {
            Some(packed) => Ok(StatedWeight {
                dtype: sparkflash_engine::dtype::DType::BF16,
                shape: packed.shape(),
                bytes: packed.unpack(source, name)?,
            }),
            None => {
                let spec = source.spec(name)?;
                Ok(StatedWeight {
                    dtype: spec.dtype,
                    shape: spec.shape.clone(),
                    bytes: source.read(name)?,
                })
            }
        }
    }
}

/// A weight's values as the plan reads them, with the dtype and shape those values have
/// ([PackedWeight::read_stated]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatedWeight {
    /// The values' dtype: BF16 for a packed weight's rows, the header's otherwise.
    pub dtype: sparkflash_engine::dtype::DType,
    /// The values' shape: a packed weight's logical rows, the header's otherwise.
    pub shape: Vec<usize>,
    /// The values.
    pub bytes: Vec<u8>,
}

/// The dtype, shape and byte length a planned tensor is sliced by: a packed weight's logical BF16
/// rows, any other tensor's header.
fn logical_header(
    source: &SafeTensorsSource,
    name: &str,
) -> Result<(String, Vec<usize>, u64, Option<PackedWeight>), ShardError> {
    if let Some(packed) = PackedWeight::in_source(source, name)? {
        return Ok((
            "BF16".to_owned(),
            packed.shape(),
            packed.bytes(),
            Some(packed),
        ));
    }
    let header = source.header(name)?;
    let descriptor = header.tensor(name)?;
    Ok((
        descriptor.dtype.clone(),
        descriptor.shape.clone(),
        descriptor.byte_len(),
        None,
    ))
}

impl ShardPlan {
    /// An empty plan for one rank of a TP world.
    ///
    /// # Errors
    /// [ShardError::Plan] when the world is zero or the rank is outside it.
    pub fn new(tp_rank: usize, tp_world: usize) -> Result<Self, ShardError> {
        if tp_world == 0 {
            return Err(ShardError::Plan(
                "a TP plan needs at least one rank".to_owned(),
            ));
        }
        if tp_rank >= tp_world {
            return Err(ShardError::Plan(format!(
                "rank {tp_rank} is outside a TP world of {tp_world}"
            )));
        }
        Ok(Self {
            tp_rank,
            tp_world,
            rules: BTreeMap::new(),
            sections: BTreeMap::new(),
            runs: BTreeMap::new(),
        })
    }

    /// [Self::new] from the shared tensor-parallel plan.
    ///
    /// # Errors
    /// [ShardError::Plan] for a zero world or a rank outside it; [TpPlan] already checked both.
    pub fn from_tp_plan(tp: TpPlan) -> Result<Self, ShardError> {
        Self::new(tp.rank(), tp.world())
    }

    /// The plan for a layer's five attention projections and their scale grids: the set a
    /// 2-rank attention-projection smoke loads.
    ///
    /// The rules are the reference's: wq_a and wkv are the fused replicated projection, wq_b and
    /// wo_a are column-parallel, and wo_b is row-parallel. A scale tensor shards along the axis
    /// its weight does.
    ///
    /// # Errors
    /// [ShardError::Plan] when the rank/world pair is impossible.
    pub fn layer_attention(
        layer: usize,
        tp_rank: usize,
        tp_world: usize,
    ) -> Result<Self, ShardError> {
        let mut plan = Self::new(tp_rank, tp_world)?;
        for (projection, rule) in [
            ("wq_a", ShardRule::Replicated),
            ("wkv", ShardRule::Replicated),
            ("wq_b", ShardRule::Column),
            ("wo_a", ShardRule::Column),
            ("wo_b", ShardRule::Row),
        ] {
            let base = format!("layers.{layer}.attn.{projection}");
            plan.insert(format!("{base}.weight"), rule);
            plan.insert(format!("{base}.scale"), rule);
        }
        Ok(plan)
    }

    /// Adds one rule; a repeated name replaces the earlier rule and returns it.
    pub fn insert(&mut self, name: impl Into<String>, rule: ShardRule) -> Option<ShardRule> {
        self.rules.insert(name.into(), rule)
    }

    /// The rule for a tensor, if the plan names it.
    pub fn rule(&self, name: &str) -> Option<ShardRule> {
        self.rules.get(name).copied()
    }

    /// States that a column-parallel tensor's rows stack `sections` runs (a fused projection's
    /// query, key and value rows), each split evenly over the ranks: a rank's slice is its share
    /// of each run, in order, so its shape is the even split's and only the rows it reads differ.
    /// No sections, or one, is the plain column split.
    pub fn insert_sections(&mut self, name: impl Into<String>, sections: Vec<usize>) {
        let name = name.into();
        if sections.len() > 1 {
            self.sections.insert(name, sections);
        } else {
            self.sections.remove(&name);
        }
    }

    /// The runs a tensor's rows stack, empty when it splits as one run.
    pub fn sections(&self, name: &str) -> &[usize] {
        self.sections.get(name).map_or(&[], Vec::as_slice)
    }

    /// States that this rank's share of a split tensor is `count` rows (a column split) or
    /// columns (a row split) from `first`, a run of whole tiles rather than the even share (an
    /// FP8 expert's 128-wide scale tiles, 2/1/1/1 over four ranks).
    pub fn insert_run(&mut self, name: impl Into<String>, run: Option<(usize, usize)>) {
        let name = name.into();
        match run {
            Some(run) => self.runs.insert(name, run),
            None => self.runs.remove(&name),
        };
    }

    /// The run of whole tiles a tensor's share is, when it is not the even share.
    pub fn run(&self, name: &str) -> Option<(usize, usize)> {
        self.runs.get(name).copied()
    }

    /// The number of tensors the plan describes.
    pub fn len(&self) -> usize {
        self.rules.len()
    }

    /// Whether the plan describes no tensors.
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// This plan's rank.
    pub fn tp_rank(&self) -> usize {
        self.tp_rank
    }

    /// This plan's rank count.
    pub fn tp_world(&self) -> usize {
        self.tp_world
    }

    /// The plan's tensor names and rules, in name order.
    pub fn rules(&self) -> &BTreeMap<String, ShardRule> {
        &self.rules
    }

    /// The verified shape arithmetic for every tensor in the plan.
    ///
    /// This reads headers only: no tensor data is touched, so a wrong plan is refused before a
    /// byte of weights is read and before any device allocation.
    ///
    /// # Errors
    /// [ShardError::Weights] when a tensor or its shard header is missing,
    /// [ShardError::Plan] when the stored shape does not divide into this rank's slice.
    pub fn verify(&self, source: &SafeTensorsSource) -> Result<Vec<VerifiedTensor>, ShardError> {
        let mut verified = Vec::with_capacity(self.rules.len());
        for (name, rule) in &self.rules {
            let (dtype, shape, bytes, _) = logical_header(source, name)?;
            let geometry = self.geometry(name, *rule, &shape, bytes)?;
            let mut shard_shape = shape.clone();
            match rule {
                ShardRule::Replicated => {}
                ShardRule::Column => shard_shape[0] /= self.tp_world,
                ShardRule::Row => shard_shape[1] /= self.tp_world,
            }
            verified.push(VerifiedTensor {
                name: name.clone(),
                rule: *rule,
                dtype,
                stored_shape: shape,
                shard_shape,
                shard_bytes: geometry.shard_bytes,
                row_bytes: geometry.row_bytes,
                ranges: geometry.ranges,
            });
        }
        Ok(verified)
    }

    /// Reads this rank's slice of every tensor in the plan, in name order.
    ///
    /// # Errors
    /// [ShardError::Weights] or [ShardError::Plan] from the header checks or the range read.
    pub fn read_all(&self, source: &SafeTensorsSource) -> Result<Vec<StoredShard>, ShardError> {
        self.rules
            .keys()
            .map(|name| self.read(source, name))
            .collect()
    }

    /// Reads this rank's slice of one planned tensor directly into `dst`, without allocating a
    /// fresh `Vec<u8>`.
    ///
    /// # Errors
    /// [ShardError::Plan] when the plan does not name the tensor, its shape cannot be split, or
    /// `dst.len()` does not match `shard_bytes`; [ShardError::Weights] when the checkpoint read fails.
    pub fn read_into(
        &self,
        source: &SafeTensorsSource,
        name: &str,
        dst: &mut [u8],
    ) -> Result<VerifiedTensor, ShardError> {
        let rule = self
            .rule(name)
            .ok_or_else(|| ShardError::Plan(format!("the plan does not describe {name}")))?;
        let (dtype, shape, bytes, packed) = logical_header(source, name)?;
        let geometry = self.geometry(name, rule, &shape, bytes)?;
        if dst.len() as u64 != geometry.shard_bytes {
            return Err(ShardError::Plan(format!(
                "{name}: destination buffer is {} bytes, expected {} shard bytes",
                dst.len(),
                geometry.shard_bytes
            )));
        }
        let ranges = self.byte_ranges(name, rule, &shape, geometry);
        match packed {
            // The slice is cut from the unpacked rows by the same ranges a stored BF16 tensor
            // of the logical shape is read by.
            Some(packed) => {
                let rows = packed.unpack(source, name)?;
                let mut at = 0usize;
                for (offset, len) in &ranges {
                    let offset = *offset as usize;
                    dst[at..at + len].copy_from_slice(&rows[offset..offset + len]);
                    at += len;
                }
            }
            None => source.read_ranges_into(name, &ranges, dst)?,
        }
        let mut shard_shape = shape.clone();
        match (rule, self.run(name)) {
            (ShardRule::Replicated, _) => {}
            (ShardRule::Column, Some((_, count))) => shard_shape[0] = count,
            (ShardRule::Row, Some((_, count))) => shard_shape[1] = count,
            (ShardRule::Column, None) => shard_shape[0] /= self.tp_world,
            (ShardRule::Row, None) => shard_shape[1] /= self.tp_world,
        }
        Ok(VerifiedTensor {
            name: name.to_owned(),
            rule,
            dtype,
            stored_shape: shape,
            shard_shape,
            shard_bytes: geometry.shard_bytes,
            row_bytes: geometry.row_bytes,
            ranges: geometry.ranges,
        })
    }

    /// Reads this rank's slice of one planned tensor.
    ///
    /// # Errors
    /// [ShardError::Plan] when the plan does not name the tensor or its shape cannot be split,
    /// [ShardError::Weights] when the checkpoint read fails.
    pub fn read(&self, source: &SafeTensorsSource, name: &str) -> Result<StoredShard, ShardError> {
        let rule = self
            .rule(name)
            .ok_or_else(|| ShardError::Plan(format!("the plan does not describe {name}")))?;
        let (_, shape, bytes, _) = logical_header(source, name)?;
        let geometry = self.geometry(name, rule, &shape, bytes)?;
        let len = usize::try_from(geometry.shard_bytes).map_err(|_| {
            ShardError::Plan(format!(
                "{name}: shard bytes {} do not fit usize",
                geometry.shard_bytes
            ))
        })?;
        let mut bytes = vec![0u8; len];
        let verified = self.read_into(source, name, &mut bytes)?;
        Ok(StoredShard {
            name: verified.name,
            rule: verified.rule,
            dtype: verified.dtype,
            stored_shape: verified.stored_shape,
            shard_shape: verified.shard_shape,
            bytes,
            ranges: verified.ranges,
        })
    }

    /// The bytes one slice read takes and the ranges it issues, from the stored shape and byte
    /// length: the header-only plan's numbers for a share it states ([Self::insert_run]).
    ///
    /// # Errors
    /// [ShardError::Plan] when the shape cannot be split as planned.
    pub(crate) fn share_geometry(
        &self,
        name: &str,
        rule: ShardRule,
        stored_shape: &[usize],
        stored_bytes: u64,
    ) -> Result<(u64, usize), ShardError> {
        let geometry = self.geometry(name, rule, stored_shape, stored_bytes)?;
        Ok((geometry.shard_bytes, geometry.ranges))
    }

    /// The shape and byte arithmetic for one slice, from the stored shape and byte length.
    fn geometry(
        &self,
        name: &str,
        rule: ShardRule,
        stored_shape: &[usize],
        stored_bytes: u64,
    ) -> Result<SliceGeometry, ShardError> {
        let tp = self.tp_world as u64;
        let row_bytes = self.row_bytes(name, stored_shape, stored_bytes)?;
        if let Some((first, count)) = self.run(name) {
            let (shard_bytes, ranges) =
                run_geometry(name, rule, stored_shape, row_bytes, (first, count))?;
            return Ok(SliceGeometry {
                shard_bytes,
                stored_bytes,
                row_bytes,
                ranges,
            });
        }
        let (shard_bytes, ranges) = match rule {
            ShardRule::Replicated => (stored_bytes, 1),
            ShardRule::Column => {
                let rows = stored_shape.first().copied().unwrap_or(0);
                if rows == 0 || !(rows as u64).is_multiple_of(tp) {
                    return Err(ShardError::Plan(format!(
                        "{name}: {rows} stored rows do not divide into {tp} ranks"
                    )));
                }
                let sections = self.sections(name);
                if !sections.is_empty() {
                    if sections.iter().sum::<usize>() != rows {
                        return Err(ShardError::Plan(format!(
                            "{name}: sections {sections:?} do not add up to {rows} stored rows"
                        )));
                    }
                    if let Some(run) = sections
                        .iter()
                        .find(|run| !(**run as u64).is_multiple_of(tp))
                    {
                        return Err(ShardError::Plan(format!(
                            "{name}: a section of {run} rows does not divide into {tp} ranks"
                        )));
                    }
                }
                let per_rank = rows / self.tp_world;
                (row_bytes * per_rank as u64, sections.len().max(1))
            }
            ShardRule::Row => {
                if stored_shape.len() != 2 {
                    return Err(ShardError::Plan(format!(
                        "{name}: a row-parallel tensor must be stored two-dimensional, stored shape {stored_shape:?}"
                    )));
                }
                if !(stored_shape[1] as u64).is_multiple_of(tp) {
                    return Err(ShardError::Plan(format!(
                        "{name}: {} stored columns do not divide into {tp} ranks",
                        stored_shape[1]
                    )));
                }
                if row_bytes % tp != 0 {
                    return Err(ShardError::Plan(format!(
                        "{name}: {row_bytes} bytes per row do not divide into {tp} ranks"
                    )));
                }
                (row_bytes / tp * stored_shape[0] as u64, stored_shape[0])
            }
        };
        Ok(SliceGeometry {
            shard_bytes,
            stored_bytes,
            row_bytes,
            ranges,
        })
    }

    /// The bytes one stored row occupies, from the stored shape and the shard's byte length.
    fn row_bytes(
        &self,
        name: &str,
        stored_shape: &[usize],
        stored_bytes: u64,
    ) -> Result<u64, ShardError> {
        let rows = crate::resident::scalar_rows(stored_shape);
        if rows == 0 || !stored_bytes.is_multiple_of(rows) {
            return Err(ShardError::Plan(format!(
                "{name}: {stored_bytes} stored bytes do not divide into {} rows",
                stored_shape.first().copied().unwrap_or(0)
            )));
        }
        Ok(stored_bytes / rows)
    }

    /// The byte ranges one slice read issues, in slice order.
    fn byte_ranges(
        &self,
        name: &str,
        rule: ShardRule,
        stored_shape: &[usize],
        geometry: SliceGeometry,
    ) -> Vec<(u64, usize)> {
        let rank = self.tp_rank as u64;
        if let Some((first, count)) = self.run(name) {
            return match rule {
                ShardRule::Row => {
                    let column = geometry.row_bytes / stored_shape[1] as u64;
                    (0..stored_shape[0])
                        .map(|row| {
                            (
                                row as u64 * geometry.row_bytes + first as u64 * column,
                                (count as u64 * column) as usize,
                            )
                        })
                        .collect()
                }
                _ => vec![(
                    first as u64 * geometry.row_bytes,
                    (count as u64 * geometry.row_bytes) as usize,
                )],
            };
        }
        match rule {
            ShardRule::Replicated => vec![(0, geometry.stored_bytes as usize)],
            ShardRule::Column if !self.sections(name).is_empty() => {
                // Each run's share, in order: the run's first row plus this rank's offset in it.
                let mut first = 0u64;
                self.sections(name)
                    .iter()
                    .map(|&run| {
                        let share = run as u64 / self.tp_world as u64;
                        let range = (
                            (first + rank * share) * geometry.row_bytes,
                            (share * geometry.row_bytes) as usize,
                        );
                        first += run as u64;
                        range
                    })
                    .collect()
            }
            ShardRule::Column => {
                let at = rank * geometry.shard_bytes;
                vec![(at, geometry.shard_bytes as usize)]
            }
            ShardRule::Row => {
                let per_rank = geometry.row_bytes / self.tp_world as u64;
                let at = rank * per_rank;
                (0..stored_shape[0])
                    .map(|row| (row as u64 * geometry.row_bytes + at, per_rank as usize))
                    .collect()
            }
        }
    }
}

/// A tile run's read: `count` rows from `first` (a column split, one range) or `count` columns
/// from `first` of every row (a row split, one range a row), in the tensor's own units.
fn run_geometry(
    name: &str,
    rule: ShardRule,
    stored_shape: &[usize],
    row_bytes: u64,
    (first, count): (usize, usize),
) -> Result<(u64, usize), ShardError> {
    let refuse = |why: String| Err(ShardError::Plan(format!("{name}: {why}")));
    match rule {
        ShardRule::Replicated => refuse("a whole tensor has no run of tiles".to_owned()),
        ShardRule::Column => {
            let rows = stored_shape.first().copied().unwrap_or(0);
            if count == 0 || first + count > rows {
                return refuse(format!(
                    "rows {first}..{} are not inside {rows}",
                    first + count
                ));
            }
            Ok((row_bytes * count as u64, 1))
        }
        ShardRule::Row => {
            let [rows, columns] = stored_shape else {
                return refuse(format!(
                    "a row-parallel tensor must be stored two-dimensional, stored shape {stored_shape:?}"
                ));
            };
            if count == 0 || first + count > *columns || !row_bytes.is_multiple_of(*columns as u64)
            {
                return refuse(format!(
                    "columns {first}..{} are not inside {columns} of {row_bytes}-byte rows",
                    first + count
                ));
            }
            Ok((
                row_bytes / *columns as u64 * count as u64 * *rows as u64,
                *rows,
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    #[test]
    fn the_stated_rule_of_each_split() {
        use sparkflash_model::layout::TensorSplit;
        for split in TensorSplit::ALL {
            let expected = match split.name() {
                "whole" => Some(ShardRule::Replicated),
                "rows" | "conv" | "vector" => Some(ShardRule::Column),
                "columns" => Some(ShardRule::Row),
                _ => None,
            };
            assert_eq!(ShardRule::stated(split), expected, "{}", split.name());
        }
    }

    #[test]
    fn the_cut_rule_of_each_split() {
        use sparkflash_model::layout::TensorSplit;
        for split in TensorSplit::ALL {
            let expected = match split.name() {
                "whole" => Some(ShardRule::Replicated),
                "rows" | "conv" | "vector" | "kv_rows" | "expert_rows" | "stacked_rows"
                | "tile_rows" => Some(ShardRule::Column),
                "columns" | "expert_columns" | "stacked_columns" | "tiles" => Some(ShardRule::Row),
                "expert_axis" => None,
                other => panic!("{other}: a split this test does not name"),
            };
            assert_eq!(ShardRule::cut(split), expected, "{}", split.name());
        }
    }

    /// Writes a one-shard safetensors container plus its index, and opens the source.
    fn source(dir: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> SafeTensorsSource {
        let shard_name = "model-00001-of-00001.safetensors";
        let mut header = String::from("{");
        let mut offset = 0u64;
        for (index, (name, dtype, shape, bytes)) in tensors.iter().enumerate() {
            if index > 0 {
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
        let mut header = header.into_bytes();
        while (8 + header.len()) % 8 != 0 {
            header.push(b' ');
        }
        let mut file = Vec::new();
        file.extend_from_slice(&(header.len() as u64).to_le_bytes());
        file.extend_from_slice(&header);
        for (_, _, _, bytes) in tensors {
            file.extend_from_slice(bytes);
        }
        std::fs::write(dir.join(shard_name), file).expect("write the synthetic shard");
        let mut weight_map = String::new();
        for (index, (name, _, _, _)) in tensors.iter().enumerate() {
            if index > 0 {
                weight_map.push(',');
            }
            weight_map.push_str(&format!("\"{name}\":\"{shard_name}\""));
        }
        let index_text = format!("{{\"metadata\":{{}},\"weight_map\":{{{weight_map}}}}}");
        let index_path = dir.join("model.safetensors.index.json");
        std::fs::write(&index_path, index_text).expect("write the synthetic index");
        SafeTensorsSource::open(dir, &index_path).expect("open the synthetic source")
    }

    fn fixture() -> (tempfile::TempDir, SafeTensorsSource) {
        let dir = tempfile::tempdir().expect("tempdir");
        let tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
            ("t.col", "F32", vec![4, 3], (0..48u8).collect::<Vec<u8>>()),
            (
                "t.row",
                "F8_E4M3",
                vec![2, 4],
                vec![10, 11, 12, 13, 20, 21, 22, 23],
            ),
            ("t.rep", "BF16", vec![2, 2], vec![1, 2, 3, 4, 5, 6, 7, 8]),
        ];
        let source = source(dir.path(), &tensors);
        (dir, source)
    }

    fn plan(rank: usize) -> ShardPlan {
        let mut plan = ShardPlan::new(rank, 2).expect("plan");
        plan.insert("t.col", ShardRule::Column);
        plan.insert("t.row", ShardRule::Row);
        plan.insert("t.rep", ShardRule::Replicated);
        plan
    }

    /// A 4 x 512 BF16 matrix with words that escape, packed with its escape list beside it.
    fn packed_fixture() -> (tempfile::TempDir, SafeTensorsSource, Vec<u8>) {
        let (rows, columns) = (4usize, 512usize);
        let mut logical = Vec::with_capacity(rows * columns * 2);
        for index in 0..rows * columns {
            // Every 37th word sits far under its step's largest, so the list is not empty.
            let word: u16 = if index % 37 == 0 {
                0x0001
            } else {
                0x3f80 ^ (index as u16 & 0x7f)
            };
            logical.extend_from_slice(&word.to_le_bytes());
        }
        let (packed, escapes) =
            sparkflash_model::packed_bf16::pack(rows, columns, &logical).expect("pack");
        let stride = sparkflash_model::packed_bf16::row_bytes(columns);
        let escape_bytes: Vec<u8> = escapes
            .iter()
            .flat_map(|entry| entry.to_le_bytes())
            .collect();
        let dir = tempfile::tempdir().expect("tempdir");
        let tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
            ("m.weight", "U8", vec![rows, stride], packed),
            (
                "m.escape",
                "U8",
                vec![escape_bytes.len()],
                escape_bytes.clone(),
            ),
        ];
        let source = source(dir.path(), &tensors);
        (dir, source, logical)
    }

    #[test]
    fn a_packed_weight_is_read_as_the_slice_of_its_bf16_rows() {
        let (_dir, source, logical) = packed_fixture();
        let (rows, columns) = (4usize, 512usize);
        for rank in 0..2 {
            for rule in [ShardRule::Replicated, ShardRule::Column, ShardRule::Row] {
                let mut plan = ShardPlan::new(rank, 2).expect("plan");
                plan.insert("m.weight", rule);
                let shard = plan
                    .read(&source, "m.weight")
                    .expect("the packed slice reads");
                assert_eq!(shard.dtype, "BF16");
                assert_eq!(shard.stored_shape, vec![rows, columns]);
                let expected: Vec<u8> = match rule {
                    ShardRule::Replicated => logical.clone(),
                    ShardRule::Column => {
                        logical[rank * 2 * columns * 2..(rank + 1) * 2 * columns * 2].to_vec()
                    }
                    ShardRule::Row => (0..rows)
                        .flat_map(|row| {
                            let at = (row * columns + rank * columns / 2) * 2;
                            logical[at..at + columns].to_vec()
                        })
                        .collect(),
                };
                assert_eq!(shard.bytes, expected, "rank {rank} {rule:?}");
                let verified = plan.verify(&source).expect("verify");
                assert_eq!(verified[0].shard_bytes, expected.len() as u64);
            }
        }
    }

    #[test]
    fn a_stated_read_unpacks_a_packed_weight_and_refuses_a_plan_that_disagrees() {
        let (_dir, source, logical) = packed_fixture();
        let stated =
            PackedWeight::read_stated(&source, "m.weight", true).expect("the packed rows read");
        assert_eq!(stated.dtype, sparkflash_engine::dtype::DType::BF16);
        assert_eq!(stated.shape, vec![4, 512]);
        assert_eq!(stated.bytes, logical);
        let unstated = PackedWeight::read_stated(&source, "m.weight", false)
            .expect_err("an escape list the plan does not state is refused")
            .to_string();
        assert!(unstated.contains("m.weight") && unstated.contains("stores an escape list"));
        let missing = PackedWeight::read_stated(&source, "m.escape", true)
            .expect_err("a packed plan over a tensor with no escape list is refused")
            .to_string();
        assert!(missing.contains("m.escape") && missing.contains("has no escape list"));
    }

    #[test]
    fn column_slices_are_row_blocks_and_row_slices_are_contiguous_row_segments() {
        let (_dir, source) = fixture();
        let rank0 = plan(0);
        let verified = rank0.verify(&source).expect("verify rank 0");
        let col = verified
            .iter()
            .find(|tensor| tensor.name == "t.col")
            .expect("col");
        assert_eq!(col.shard_shape, vec![2, 3]);
        assert_eq!(col.shard_bytes, 24);
        assert_eq!(col.ranges, 1);
        let row = verified
            .iter()
            .find(|tensor| tensor.name == "t.row")
            .expect("row");
        assert_eq!(row.shard_shape, vec![2, 2]);
        assert_eq!(row.shard_bytes, 4);
        assert_eq!(row.row_bytes, 4);
        assert_eq!(row.ranges, 2);
        let rep = verified
            .iter()
            .find(|tensor| tensor.name == "t.rep")
            .expect("rep");
        assert_eq!(rep.shard_shape, vec![2, 2]);
        assert_eq!(rep.shard_bytes, 8);

        let slices = rank0.read_all(&source).expect("read rank 0");
        let col_bytes = &slices
            .iter()
            .find(|tensor| tensor.name == "t.col")
            .expect("col")
            .bytes;
        assert_eq!(col_bytes, &(0..24u8).collect::<Vec<u8>>()[..]);
        let row_bytes = &slices
            .iter()
            .find(|tensor| tensor.name == "t.row")
            .expect("row")
            .bytes;
        assert_eq!(row_bytes, &[10, 11, 20, 21]);
        let rep_bytes = &slices
            .iter()
            .find(|tensor| tensor.name == "t.rep")
            .expect("rep")
            .bytes;
        assert_eq!(rep_bytes, &[1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn the_second_rank_takes_the_other_half_of_each_axis() {
        let (_dir, source) = fixture();
        let rank1 = plan(1);
        let slices = rank1.read_all(&source).expect("read rank 1");
        let col = &slices
            .iter()
            .find(|tensor| tensor.name == "t.col")
            .expect("col")
            .bytes;
        assert_eq!(col, &(24..48u8).collect::<Vec<u8>>()[..]);
        let row = &slices
            .iter()
            .find(|tensor| tensor.name == "t.row")
            .expect("row")
            .bytes;
        assert_eq!(row, &[12, 13, 22, 23]);
    }

    #[test]
    fn a_shape_that_does_not_divide_is_refused_before_any_read() {
        let dir = tempfile::tempdir().expect("tempdir");
        let tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
            ("odd.rows", "F8_E4M3", vec![3, 4], vec![0u8; 12]),
            ("odd.cols", "F8_E4M3", vec![2, 3], vec![0u8; 6]),
        ];
        let source = source(
            dir.path(),
            &[
                ("odd.rows", "F8_E4M3", vec![3, 4], vec![0u8; 12]),
                ("odd.cols", "F8_E4M3", vec![2, 3], vec![0u8; 6]),
            ],
        );
        let _ = tensors;
        let mut plan = ShardPlan::new(0, 2).expect("plan");
        plan.insert("odd.rows", ShardRule::Column);
        plan.insert("odd.cols", ShardRule::Row);
        let error = plan
            .verify(&source)
            .expect_err("a non-dividing shape must be refused");
        let text = error.to_string();
        assert!(
            text.contains("3 stored rows") || text.contains("3 stored columns"),
            "unexpected refusal: {text}"
        );
    }

    #[test]
    fn a_sectioned_column_reads_each_rank_s_share_of_every_run() {
        // Rows q q k k v v v v (one byte each, the run's letter and its row): two ranks take
        // one q, one k and two v rows each, in order, never the first half of the stack.
        let dir = tempfile::tempdir().expect("tempdir");
        let bytes = vec![0x10, 0x11, 0x20, 0x21, 0x30, 0x31, 0x32, 0x33];
        let source = source(dir.path(), &[("qkv", "U8", vec![8, 1], bytes)]);
        for (rank, want) in [(0, [0x10, 0x20, 0x30, 0x31]), (1, [0x11, 0x21, 0x32, 0x33])] {
            let mut plan = ShardPlan::new(rank, 2).expect("plan");
            plan.insert("qkv", ShardRule::Column);
            plan.insert_sections("qkv", vec![2, 2, 4]);
            let verified = plan.verify(&source).expect("verify");
            assert_eq!(verified[0].shard_shape, vec![4, 1]);
            assert_eq!(verified[0].ranges, 3);
            let slices = plan.read_all(&source).expect("read");
            assert_eq!(slices[0].bytes, want, "rank {rank}");
        }
        // A run the ranks cannot split, or runs that are not the stack, are refused.
        for sections in [vec![1, 3, 4], vec![2, 2, 2]] {
            let mut plan = ShardPlan::new(0, 2).expect("plan");
            plan.insert("qkv", ShardRule::Column);
            plan.insert_sections("qkv", sections.clone());
            assert!(plan.verify(&source).is_err(), "{sections:?}");
        }
    }

    #[test]
    fn an_impossible_rank_or_world_is_refused() {
        assert!(ShardPlan::new(0, 0).is_err());
        assert!(ShardPlan::new(4, 4).is_err());
        assert!(ShardPlan::new(3, 4).is_ok());
    }

    #[test]
    fn the_layer_attention_plan_has_the_reference_rules() {
        let plan = ShardPlan::layer_attention(0, 1, 4).expect("plan");
        assert_eq!(plan.len(), 10);
        assert_eq!(
            plan.rule("layers.0.attn.wq_a.weight"),
            Some(ShardRule::Replicated)
        );
        assert_eq!(
            plan.rule("layers.0.attn.wkv.scale"),
            Some(ShardRule::Replicated)
        );
        assert_eq!(
            plan.rule("layers.0.attn.wq_b.weight"),
            Some(ShardRule::Column)
        );
        assert_eq!(
            plan.rule("layers.0.attn.wo_a.weight"),
            Some(ShardRule::Column)
        );
        assert_eq!(plan.rule("layers.0.attn.wo_b.weight"), Some(ShardRule::Row));
        assert_eq!(plan.rule("layers.0.attn.wo_b.scale"), Some(ShardRule::Row));
    }

    #[test]
    fn a_tensor_the_plan_does_not_name_is_refused() {
        let (_dir, source) = fixture();
        let rank0 = plan(0);
        match rank0.read(&source, "t.missing") {
            Err(ShardError::Plan(_)) => {}
            other => panic!("expected a plan refusal, got {other:?}"),
        }
    }

    /// Reads the released checkpoint's layer-0 attention shapes when the host has it.
    ///
    /// Run with SPARKFLASH_CHECKPOINT pointing at the snapshot directory:
    /// cargo test -p sparkflash-device --lib released_checkpoint -- --ignored --nocapture
    #[test]
    #[ignore = "reads the released checkpoint; set SPARKFLASH_CHECKPOINT to its snapshot directory"]
    fn released_checkpoint_layer_zero_attention_slices_match_the_reference() {
        let Ok(dir) = std::env::var("SPARKFLASH_CHECKPOINT") else {
            panic!("set SPARKFLASH_CHECKPOINT to the snapshot directory");
        };
        let dir = std::path::PathBuf::from(dir);
        let index = dir.join("model.safetensors.index.json");
        let source = SafeTensorsSource::open(&dir, &index).expect("open the released checkpoint");
        for rank in 0..4 {
            let plan = ShardPlan::layer_attention(0, rank, 4).expect("plan");
            let verified = plan
                .verify(&source)
                .expect("verify against the released headers");
            let expected: &[(&str, Vec<usize>)] = &[
                ("layers.0.attn.wq_a.weight", vec![1280, 5120]),
                ("layers.0.attn.wkv.weight", vec![512, 5120]),
                ("layers.0.attn.wq_b.weight", vec![8192, 1280]),
                ("layers.0.attn.wo_a.weight", vec![2048, 4096]),
                ("layers.0.attn.wo_b.weight", vec![5120, 2048]),
                ("layers.0.attn.wq_b.scale", vec![256, 40]),
                ("layers.0.attn.wo_b.scale", vec![160, 64]),
            ];
            for (name, shape) in expected {
                let tensor = verified
                    .iter()
                    .find(|tensor| tensor.name == *name)
                    .unwrap_or_else(|| panic!("{name} missing from the verified plan"));
                assert_eq!(&tensor.shard_shape, shape, "rank {rank} {name}");
            }
        }
    }
}
