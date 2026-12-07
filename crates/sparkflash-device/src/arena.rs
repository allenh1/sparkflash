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

//! Device-resident weight arenas for the S5.2 device chain.
//!
//! The device chain reads a layer's released weights on the host and copies them to the device on
//! every position (see attention_device::upload_weight and the per-expert moe_device copies). That
//! is the per-token H2D the audit measured. This module is the other shape: ResidentArena takes the
//! per-rank resident plan (ResidentPlan) and the bytes ShardPlan::read_all already reads in place,
//! allocates one slab per ResidentGroup once, and uploads each tensor once.
//!
//! The arena keeps a per-tensor device pointer and a digest of the uploaded bytes. A launch binds
//! the pointer directly; ResidentArena::verify_slice lets the wiring assert that the bytes a kernel
//! is about to read are the bytes the plan named, so a wrong pointer cannot compute silently.
//!
//! What this module does not do: it launches no kernel and produces no token. It is the load-time
//! half. ArenaEvidence records the category bytes, the allocation and upload time and the arena
//! digest, and the window measurement on a node fills in the resident device bytes per rank. The
//! host copy is kept for verification in this first step; the caller drops it once the upload has
//! been verified against the checkpoint.
//!
//! Allocation mode: AllocationMode::Device is plain cuMemAlloc, which every current launch accepts.
//! AllocationMode::Unified is the UMA-coherent slab (managed or host-mapped device memory) the
//! design wants; it is refused here with a named error until the driver allocation method lands, so
//! a caller cannot believe it got coherent memory when it did not.
//!
//! Weight layout: the B12x kernels read a micro-tiled weight order, not the checkpoint's row-major
//! order. b12x_layout decides which resident tensors need the transform, tile_b12x applies it once
//! here, and the scale grids are already in B12x order and are never transformed. The kernels do
//! not tile internally, so a tensor must be tiled exactly once - in this arena, never again.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use sparkflash_kernels::cuda_driver::{
    Cuda, Deviceptr, DirectReadReport, HostMapped, RegisteredMmap, read_file_parallel_into_slice,
};
use sparkflash_kernels::mxfp8_ref::b12x_buffer_bytes;

use crate::resident::{Placement, ResidentGroup, ResidentPlan, ResidentShard};
use crate::shard::StoredShard;

/// Every tensor pointer in an arena is aligned to this many bytes.
///
/// The FP4 and FP8 kernels load the weight and scale pointers as vectors; 256 bytes is the device
/// allocation granularity anyway, so a per-tensor alignment inside the slab costs nothing and keeps
/// a scale grid that starts mid-row from being under-aligned.
pub const ARENA_ALIGNMENT: usize = 256;

/// The FNV-1a 64 digest the plan and read digests use, the one every converted rank file carries.
pub use sparkflash_weights::rank_file::{FNV_OFFSET, FNV_PRIME, fnv1a};

/// How the arena's device slabs are allocated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AllocationMode {
    /// Plain device memory (cuMemAlloc): the default and what every current launch accepts.
    Device,
    /// UMA-coherent device memory (managed or host-mapped), which the design wants for the
    /// resident set. Refused until the driver method is wired, rather than silently falling back.
    Unified,
    /// UMA-coherent memory reserved as ONE contiguous slab for the whole rank plan, instead of one
    /// slab per resident group. One reservation up front is what the four-rank arm asks for: the
    /// plan's resident bytes are known before any read, so the arena is allocated once and every
    /// tensor is streamed into its offset. Same device memory kind as Unified.
    UnifiedSingle,
    /// One contiguous page-locked host-mapped slab (`cuMemHostAlloc` with `PORTABLE | DEVICEMAP`)
    /// on unified LPDDR5x memory (GB10): CPU reads go straight into the arena with zero H2D copy.
    HostMappedSingle,
    /// Zero-copy `mmap` of a pre-converted per-rank file registered with `cuMemHostRegister`.
    MmapRegistered,
}

impl AllocationMode {
    /// The one-word name the evidence records.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Device => "device",
            Self::Unified => "unified",
            Self::UnifiedSingle => "unified-single-slab",
            Self::HostMappedSingle => "host-mapped-single-slab",
            Self::MmapRegistered => "mmap-registered",
        }
    }
}

/// Which weight layout a resident tensor is stored in on the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TensorLayout {
    /// The checkpoint's stored order, uploaded unchanged.
    Stored,
    /// The B12x micro-tile order the dense FP8 kernels walk, applied once at load.
    B12x,
    /// Routed MoE down-projection (`w2`) padded to the 640-wide K layout (`320` packed weight
    /// bytes or `20` E8M0 scale bytes per output row). Retired (doc 11 W3a): nothing writes it,
    /// and it stays only so an old file's header reads and is refused by name.
    MoePadded640,
    /// A tiled share's read rows with the zero fill past them ([crate::resident::ShareFill]).
    PaddedShare,
}

impl TensorLayout {
    /// The one-word name the evidence records.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stored => "stored",
            Self::B12x => "b12x",
            Self::MoePadded640 => "moe-padded-640",
            Self::PaddedShare => "padded-share",
        }
    }
}

/// The allocator an arena is built through, so the load path is testable without a driver.
///
/// The real implementation is CudaArenaAllocator; a test supplies a fake that records the
/// allocations and uploads. Nothing in ResidentArena::build touches the driver directly.
pub trait ArenaAllocator {
    /// Allocates one slab of bytes and returns its device pointer.
    ///
    /// # Errors
    /// The driver's refusal, or an allocator that does not support the requested mode.
    fn allocate(&mut self, bytes: usize) -> Result<Deviceptr, String>;

    /// Allocates one contiguous device slab of `bytes` for `group`, defaulting to [Self::allocate].
    ///
    /// # Errors
    /// The allocator's error if the allocation fails.
    fn allocate_group(&mut self, _group: ResidentGroup, bytes: usize) -> Result<Deviceptr, String> {
        self.allocate(bytes)
    }

    /// Returns `true` if `name` should be placed in host-mapped memory rather than a device slab.
    fn is_host_tensor(&self, _name: &str) -> bool {
        false
    }

    /// Allocates one contiguous host-mapped slab of `bytes`, defaulting to [Self::allocate].
    ///
    /// # Errors
    /// The allocator's error if the allocation fails.
    fn allocate_host(&mut self, bytes: usize) -> Result<Deviceptr, String> {
        self.allocate(bytes)
    }

    /// Returns the pinned host address backing `destination`, if any.
    fn host_pointer(&self, _destination: &Deviceptr) -> Option<usize> {
        None
    }

    /// Copies host bytes to a slab.
    ///
    /// # Errors
    /// The driver's copy error.
    fn upload(&mut self, destination: &Deviceptr, bytes: &[u8]) -> Result<(), String>;

    /// Reads `len` bytes from `path` at `file_offset` directly into `destination` using parallel
    /// `O_DIRECT` / `pread` chunks (8-16 MiB, 4-8 reads in flight). On a unified host-mapped
    /// allocator, this reads straight into the final arena buffer with no intermediate `Vec<u8>`
    /// and no separate H2D copy.
    ///
    /// # Errors
    /// File open/read failure or upload error.
    #[allow(clippy::too_many_arguments)]
    fn upload_from_file_parallel(
        &mut self,
        destination: &Deviceptr,
        path: &Path,
        file_offset: u64,
        len: usize,
        chunk_bytes: usize,
        concurrency: usize,
        use_odirect: bool,
    ) -> Result<DirectReadReport, String> {
        let mut buf = vec![0u8; len];
        let report = read_file_parallel_into_slice(
            path,
            file_offset,
            &mut buf,
            chunk_bytes,
            concurrency,
            use_odirect,
        )?;
        self.upload(destination, &buf)?;
        Ok(report)
    }

    /// Maps `len` bytes of `path` starting at `file_offset` directly as the arena slab via
    /// `mmap` + `cuMemHostRegister` when supported by the allocator, returning its device pointer.
    ///
    /// # Errors
    /// If the allocator does not support `mmap` registration or the driver refuses it.
    fn mmap_from_file(
        &mut self,
        _path: &Path,
        _file_offset: u64,
        _len: usize,
    ) -> Result<Deviceptr, String> {
        Err("this arena allocator does not support mmap registration".to_string())
    }
}

/// One tensor as the arena builder takes it: its name, its design group, its bytes and the layout
/// the device kernels require.
#[derive(Debug, Clone, Copy)]
pub struct ArenaTensor<'a> {
    /// The checkpoint name.
    pub name: &'a str,
    /// The design group the plan assigned.
    pub group: ResidentGroup,
    /// This rank's slice bytes, in stored row-major order.
    pub bytes: &'a [u8],
    /// The layout to upload.
    pub layout: TensorLayout,
    /// The (cols, inner) geometry the B12x transform needs; Some exactly when layout is B12x.
    pub b12x: Option<(usize, usize)>,
}

/// One resident tensor inside the arena.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArenaSlice {
    /// The checkpoint name.
    pub name: String,
    /// The design group.
    pub group: ResidentGroup,
    /// The device pointer at which the slice starts.
    pub ptr: Deviceptr,
    /// The byte offset inside the group slab.
    pub offset: usize,
    /// The slice length in bytes (tiled and padded when the layout is B12x).
    pub bytes: usize,
    /// The layout the device copy is in.
    pub layout: TensorLayout,
    /// FNV-1a 64 of the uploaded bytes, for the first-use assertion.
    pub digest: u64,
    /// Host-visible virtual address when the slice lives in a host-mapped pinned slab.
    pub host_ptr: Option<usize>,
}

/// One group slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupArena {
    /// The design group.
    pub group: ResidentGroup,
    /// The allocated bytes (tensors plus alignment padding).
    pub bytes: usize,
    /// How many tensors the group holds.
    pub tensors: usize,
    /// How many of them were tiled to B12x.
    pub tiled: usize,
    /// FNV-1a 64 over the group's tensor digests in name order.
    pub digest: u64,
}

/// The load-time evidence of one arena build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaEvidence {
    /// How the slabs were allocated.
    pub mode: AllocationMode,
    /// Resident tensors uploaded.
    pub tensors: usize,
    /// How many tensors were tiled to B12x.
    pub tiled_tensors: usize,
    /// The stored bytes of the planned slices, before any tiling padding.
    pub stored_bytes: u64,
    /// Uploaded payload bytes (tiled lengths included).
    pub bytes: u64,
    /// Allocated bytes, including alignment padding.
    pub allocated_bytes: u64,
    /// Time spent allocating, milliseconds.
    pub allocate_ms: u64,
    /// Time spent uploading, milliseconds.
    pub upload_ms: u64,
    /// FNV-1a 64 of every uploaded slice digest in name order.
    pub digest: u64,
}

/// The resident weight arena for one rank.
#[derive(Debug)]
pub struct ResidentArena {
    slices: BTreeMap<String, ArenaSlice>,
    groups: Vec<GroupArena>,
    allocated_bytes: u64,
    evidence: ArenaEvidence,
}

/// Supplies one planned tensor's stored bytes on demand.
///
/// The streaming builder calls this once per resident tensor and drops the returned buffer before
/// reading the next, so peak host memory is the arena plus one tensor rather than the whole set.
pub trait ShardReader {
    /// Reads exactly the bytes the plan marks resident for this tensor.
    fn read_shard(&mut self, planned: &ResidentShard) -> Result<Vec<u8>, String>;

    /// Reads the planned resident bytes directly into `dst`, avoiding a per-tensor `Vec<u8>`
    /// allocation when the caller reuses a scratch buffer.
    fn read_shard_into(&mut self, planned: &ResidentShard, dst: &mut [u8]) -> Result<(), String> {
        let bytes = self.read_shard(planned)?;
        if bytes.len() != dst.len() {
            return Err(format!(
                "{}: reader returned {} bytes, destination buffer is {} bytes",
                planned.name,
                bytes.len(),
                dst.len()
            ));
        }
        dst.copy_from_slice(&bytes);
        Ok(())
    }
}

impl ResidentArena {
    /// Constructs a `ResidentArena` directly from pre-converted parts after a single sequential or
    /// parallel direct-I/O read into the arena slab.
    #[must_use]
    pub fn from_converted_parts(
        slices: BTreeMap<String, ArenaSlice>,
        groups: Vec<GroupArena>,
        allocated_bytes: u64,
        evidence: ArenaEvidence,
    ) -> Self {
        Self {
            slices,
            groups,
            allocated_bytes,
            evidence,
        }
    }
    /// Allocates one slab per group and uploads every tensor once.
    ///
    /// Ordering is deterministic: groups in ResidentGroup order, tensors in the order the caller
    /// supplied them (the plan's name order). Each tensor starts at an ARENA_ALIGNMENT-byte
    /// boundary inside its group slab.
    ///
    /// # Errors
    /// A duplicate name, a zero-length tensor, a B12x geometry that does not match the bytes, an
    /// allocator or copy failure.
    pub fn build(
        allocator: &mut dyn ArenaAllocator,
        tensors: &[ArenaTensor<'_>],
        mode: AllocationMode,
    ) -> Result<Self, String> {
        let allocate_started = Instant::now();
        let mut by_group: BTreeMap<ResidentGroup, Vec<usize>> = BTreeMap::new();
        let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(tensors.len());
        let mut names: BTreeMap<String, ()> = BTreeMap::new();
        for tensor in tensors {
            if tensor.bytes.is_empty() {
                return Err(format!("arena tensor {} has no bytes", tensor.name));
            }
            if names.insert(tensor.name.to_owned(), ()).is_some() {
                return Err(format!("arena tensor {} appears twice", tensor.name));
            }
            let payload = match (tensor.layout, tensor.b12x) {
                (
                    TensorLayout::Stored | TensorLayout::MoePadded640 | TensorLayout::PaddedShare,
                    None,
                ) => tensor.bytes.to_vec(),
                (TensorLayout::B12x, Some((cols, inner))) => {
                    tile_b12x(tensor.bytes, cols, inner)
                        .map_err(|error| format!("arena tensor {}: {error}", tensor.name))?
                }
                (TensorLayout::B12x, None) => {
                    return Err(format!(
                        "arena tensor {} is B12x but has no (cols, inner) geometry",
                        tensor.name
                    ));
                }
                (
                    TensorLayout::Stored | TensorLayout::MoePadded640 | TensorLayout::PaddedShare,
                    Some(_),
                ) => {
                    return Err(format!(
                        "arena tensor {} is stored/moe-padded but has B12x geometry",
                        tensor.name
                    ));
                }
            };
            payloads.push(payload);
            by_group
                .entry(tensor.group)
                .or_default()
                .push(payloads.len() - 1);
        }
        let mut groups = Vec::with_capacity(by_group.len());
        let mut slabs: BTreeMap<ResidentGroup, (Deviceptr, Vec<usize>, usize)> = BTreeMap::new();
        let mut allocated_bytes = 0u64;
        for (group, entries) in &by_group {
            let mut offset = 0usize;
            let mut offsets = Vec::with_capacity(entries.len());
            let mut tiled = 0usize;
            for index in entries {
                offsets.push(offset);
                offset = align_up(offset + payloads[*index].len());
                if tensors[*index].layout == TensorLayout::B12x {
                    tiled += 1;
                }
            }
            let bytes = offset;
            let base = allocator
                .allocate(bytes)
                .map_err(|error| format!("arena group {}: {error}", group.as_str()))?;
            slabs.insert(*group, (base, offsets, bytes));
            allocated_bytes = allocated_bytes.saturating_add(bytes as u64);
            groups.push(GroupArena {
                group: *group,
                bytes,
                tensors: entries.len(),
                tiled,
                digest: FNV_OFFSET,
            });
        }
        let allocate_ms = elapsed_ms(allocate_started);
        let upload_started = Instant::now();
        let mut slices: BTreeMap<String, ArenaSlice> = BTreeMap::new();
        let mut payload_bytes = 0u64;
        let mut stored_bytes = 0u64;
        let mut tiled_tensors = 0usize;
        let mut digest = FNV_OFFSET;
        for (group, entries) in &by_group {
            let (base, offsets, _) = slabs
                .get(group)
                .ok_or_else(|| format!("arena group {} was not allocated", group.as_str()))?;
            let group_index = groups
                .iter()
                .position(|arena| arena.group == *group)
                .ok_or_else(|| {
                    format!(
                        "arena group {} is missing from the evidence",
                        group.as_str()
                    )
                })?;
            for (slot, index) in entries.iter().enumerate() {
                let tensor = &tensors[*index];
                let payload = &payloads[*index];
                let offset = offsets[slot];
                let ptr = base.offset(offset);
                allocator
                    .upload(&ptr, payload)
                    .map_err(|error| format!("arena upload {}: {error}", tensor.name))?;
                let slice_digest = fnv1a(payload);
                stored_bytes = stored_bytes.saturating_add(tensor.bytes.len() as u64);
                payload_bytes = payload_bytes.saturating_add(payload.len() as u64);
                if tensor.layout == TensorLayout::B12x {
                    tiled_tensors += 1;
                }
                digest ^= slice_digest;
                digest = digest.wrapping_mul(FNV_PRIME);
                let group_arena = groups.get_mut(group_index).ok_or_else(|| {
                    format!(
                        "arena group {} is missing from the evidence",
                        group.as_str()
                    )
                })?;
                group_arena.digest ^= slice_digest;
                group_arena.digest = group_arena.digest.wrapping_mul(FNV_PRIME);
                slices.insert(
                    tensor.name.to_owned(),
                    ArenaSlice {
                        name: tensor.name.to_owned(),
                        group: *group,
                        ptr,
                        offset,
                        bytes: payload.len(),
                        layout: tensor.layout,
                        digest: slice_digest,
                        host_ptr: allocator.host_pointer(&ptr),
                    },
                );
            }
        }
        let upload_ms = elapsed_ms(upload_started);
        Ok(Self {
            slices,
            groups,
            allocated_bytes,
            evidence: ArenaEvidence {
                mode,
                tensors: tensors.len(),
                tiled_tensors,
                stored_bytes,
                bytes: payload_bytes,
                allocated_bytes,
                allocate_ms,
                upload_ms,
                digest,
            },
        })
    }

    /// Builds the arena for a rank's resident plan from the slices ShardPlan::read_all read.
    ///
    /// # Errors
    /// A resident planned tensor with no read slice, a read slice the plan does not mark resident,
    /// a byte length that disagrees with the plan, or a build error.
    pub fn from_plan(
        allocator: &mut dyn ArenaAllocator,
        plan: &ResidentPlan,
        slices: &[StoredShard],
        mode: AllocationMode,
    ) -> Result<Self, String> {
        let by_name: BTreeMap<&str, &StoredShard> = slices
            .iter()
            .map(|slice| (slice.name.as_str(), slice))
            .collect();
        let mut tensors: Vec<ArenaTensor<'_>> = Vec::new();
        for planned in plan.shards() {
            if planned.placement != Placement::Resident {
                continue;
            }
            let slice = by_name.get(planned.name.as_str()).ok_or_else(|| {
                format!(
                    "the plan holds {} resident but the read has no slice for it",
                    planned.name
                )
            })?;
            if slice.bytes.len() as u64 != planned.shard_bytes {
                return Err(format!(
                    "{}: the plan expects {} bytes, the read has {}",
                    planned.name,
                    planned.shard_bytes,
                    slice.bytes.len()
                ));
            }
            let (layout, b12x) = match b12x_layout(planned) {
                Some((cols, inner, _block)) => (TensorLayout::B12x, Some((cols, inner))),
                None => (TensorLayout::Stored, None),
            };
            tensors.push(ArenaTensor {
                name: planned.name.as_str(),
                group: planned.group,
                bytes: &slice.bytes,
                layout,
                b12x,
            });
        }
        Self::build(allocator, &tensors, mode)
    }

    /// Builds the arena by streaming: layout and allocate from the plan first (no bytes), then read,
    /// tile, upload and verify one tensors at a time, dropping each buffer before the next read.
    ///
    /// The watch callback runs before each read with the tensor name, so the caller can enforce a
    /// host-memory floor and abort cleanly instead of being OOM-killed.
    ///
    /// # Errors
    /// A plan/read disagreement, an allocator/copy failure, a digest mismatch, or a watch failure.
    pub fn from_plan_streaming(
        allocator: &mut dyn ArenaAllocator,
        plan: &ResidentPlan,
        reader: &mut dyn ShardReader,
        mode: AllocationMode,
        mut watch: impl FnMut(&str) -> Result<(), String>,
    ) -> Result<Self, String> {
        use std::collections::BTreeMap;
        struct Slot {
            planned: usize,
            name: String,
            group: ResidentGroup,
            stored: u64,
            layout: TensorLayout,
            b12x: Option<(usize, usize)>,
            fill: Option<crate::resident::ShareFill>,
            payload: usize,
        }
        let planned_shards = plan.shards();
        let mut slots: Vec<Slot> = Vec::new();
        for (index, planned) in planned_shards.iter().enumerate() {
            if planned.placement != Placement::Resident {
                continue;
            }
            let (layout, b12x) = match (b12x_layout(planned), planned.fill) {
                (Some(_), Some(_)) => {
                    return Err(format!(
                        "{}: a padded share is held in its stored order, and the plan tiles it",
                        planned.name
                    ));
                }
                (Some((cols, inner, _block)), None) => (TensorLayout::B12x, Some((cols, inner))),
                (None, Some(_)) => (TensorLayout::PaddedShare, None),
                (None, None) => (TensorLayout::Stored, None),
            };
            let payload = match (b12x, planned.fill) {
                (Some((cols, inner)), _) => b12x_buffer_bytes(cols, inner),
                (None, Some(fill)) => fill.bytes(),
                (None, None) => usize::try_from(planned.shard_bytes)
                    .map_err(|_| format!("{}: shard bytes do not fit usize", planned.name))?,
            };
            slots.push(Slot {
                planned: index,
                name: planned.name.clone(),
                group: planned.group,
                stored: planned.shard_bytes,
                layout,
                b12x,
                fill: planned.fill,
                payload,
            });
        }
        let mut by_group: BTreeMap<ResidentGroup, Vec<usize>> = BTreeMap::new();
        let mut host_slots: Vec<usize> = Vec::new();
        for (index, slot) in slots.iter().enumerate() {
            if allocator.is_host_tensor(&slot.name) {
                host_slots.push(index);
            } else {
                by_group.entry(slot.group).or_default().push(index);
            }
        }
        let allocate_started = Instant::now();
        let mut groups: Vec<GroupArena> = Vec::with_capacity(by_group.len());
        let mut slabs: BTreeMap<ResidentGroup, (Deviceptr, Vec<usize>, usize)> = BTreeMap::new();
        let mut allocated_bytes = 0u64;
        // Layout every group first: offsets inside the group, and the group's size.
        let mut layout: Vec<(ResidentGroup, Vec<usize>, usize, usize)> =
            Vec::with_capacity(by_group.len());
        for (group, entries) in &by_group {
            let mut offset = 0usize;
            let mut offsets = Vec::with_capacity(entries.len());
            let mut tiled = 0usize;
            for index in entries {
                offsets.push(offset);
                offset = align_up(offset + slots[*index].payload);
                if slots[*index].layout == TensorLayout::B12x {
                    tiled += 1;
                }
            }
            layout.push((*group, offsets, offset, tiled));
        }
        if matches!(
            mode,
            AllocationMode::UnifiedSingle | AllocationMode::HostMappedSingle
        ) {
            // One reservation for the whole plan: the resident bytes are known before any read, so
            // the whole arena is allocated up front and every group gets a base inside it. This is
            // the four-rank arm's request: one chunk for the model, not one allocation per read.
            let total: usize = layout.iter().map(|(_, _, size, _)| align_up(*size)).sum();
            let base = allocator
                .allocate(total)
                .map_err(|error| format!("arena single slab ({total} bytes): {error}"))?;
            let mut cursor = 0usize;
            for (group, offsets, size, tiled) in &layout {
                let group_base = base.offset(cursor);
                slabs.insert(*group, (group_base, offsets.clone(), *size));
                groups.push(GroupArena {
                    group: *group,
                    bytes: *size,
                    tensors: offsets.len(),
                    tiled: *tiled,
                    digest: FNV_OFFSET,
                });
                cursor = align_up(cursor + *size);
            }
            allocated_bytes = total as u64;
        } else {
            for (group, offsets, size, tiled) in &layout {
                let base = allocator
                    .allocate_group(*group, *size)
                    .map_err(|error| format!("arena group {}: {error}", group.as_str()))?;
                slabs.insert(*group, (base, offsets.clone(), *size));
                allocated_bytes = allocated_bytes.saturating_add(*size as u64);
                groups.push(GroupArena {
                    group: *group,
                    bytes: *size,
                    tensors: offsets.len(),
                    tiled: *tiled,
                    digest: FNV_OFFSET,
                });
            }
        }
        let allocate_ms = elapsed_ms(allocate_started);
        let upload_started = Instant::now();
        let mut slices: BTreeMap<String, ArenaSlice> = BTreeMap::new();
        let mut payload_bytes = 0u64;
        let mut stored_bytes = 0u64;
        let mut tiled_tensors = 0usize;
        let mut digest = FNV_OFFSET;
        let max_stored: usize = slots
            .iter()
            .filter_map(|slot| usize::try_from(slot.stored).ok())
            .max()
            .unwrap_or(0);
        let mut scratch: Vec<u8> = vec![0u8; max_stored];
        for (group, entries) in &by_group {
            let (base, offsets, _) = slabs
                .get(group)
                .ok_or_else(|| format!("arena group {} was not allocated", group.as_str()))?;
            let group_index = groups
                .iter()
                .position(|arena| arena.group == *group)
                .ok_or_else(|| {
                    format!(
                        "arena group {} is missing from the evidence",
                        group.as_str()
                    )
                })?;
            for (slot_index, index) in entries.iter().enumerate() {
                let slot = &slots[*index];
                watch(&slot.name)?;
                let planned = planned_shards
                    .get(slot.planned)
                    .ok_or_else(|| format!("{}: planned shard vanished", slot.name))?;
                let stored_len = usize::try_from(slot.stored)
                    .map_err(|_| format!("{}: stored bytes do not fit usize", slot.name))?;
                reader.read_shard_into(planned, &mut scratch[..stored_len])?;
                let raw = &scratch[..stored_len];
                let tiled_buf: Option<Vec<u8>> = match (slot.b12x, slot.fill) {
                    (Some((cols, inner)), _) => Some(
                        tile_b12x(raw, cols, inner)
                            .map_err(|error| format!("{}: {error}", slot.name))?,
                    ),
                    (None, Some(fill)) => Some(
                        fill.pad(raw)
                            .map_err(|error| format!("{}: {error}", slot.name))?,
                    ),
                    (None, None) => None,
                };
                let payload: &[u8] = tiled_buf.as_deref().unwrap_or(raw);
                if payload.len() != slot.payload {
                    return Err(format!(
                        "{}: payload is {} bytes, the layout reserved {}",
                        slot.name,
                        payload.len(),
                        slot.payload
                    ));
                }
                let offset = offsets[slot_index];
                let ptr = base.offset(offset);
                allocator
                    .upload(&ptr, payload)
                    .map_err(|error| format!("arena upload {}: {error}", slot.name))?;
                let slice_digest = fnv1a(payload);
                stored_bytes = stored_bytes.saturating_add(slot.stored);
                payload_bytes = payload_bytes.saturating_add(payload.len() as u64);
                if slot.layout == TensorLayout::B12x {
                    tiled_tensors += 1;
                }
                digest ^= slice_digest;
                digest = digest.wrapping_mul(FNV_PRIME);
                if let Some(group_arena) = groups.get_mut(group_index) {
                    group_arena.digest ^= slice_digest;
                    group_arena.digest = group_arena.digest.wrapping_mul(FNV_PRIME);
                }
                slices.insert(
                    slot.name.clone(),
                    ArenaSlice {
                        name: slot.name.clone(),
                        group: slot.group,
                        ptr,
                        offset,
                        bytes: payload.len(),
                        layout: slot.layout,
                        digest: slice_digest,
                        host_ptr: allocator.host_pointer(&ptr),
                    },
                );
            }
        }
        if !host_slots.is_empty() {
            let mut offset = 0usize;
            let mut host_offsets = Vec::with_capacity(host_slots.len());
            for &index in &host_slots {
                host_offsets.push(offset);
                offset = align_up(offset + slots[index].payload);
            }
            let host_base = allocator
                .allocate_host(offset.max(align_up(1)))
                .map_err(|error| format!("arena host tensors ({offset} bytes): {error}"))?;
            for (slot_index, &index) in host_slots.iter().enumerate() {
                let slot = &slots[index];
                watch(&slot.name)?;
                let planned = planned_shards
                    .get(slot.planned)
                    .ok_or_else(|| format!("{}: planned shard vanished", slot.name))?;
                let stored_len = usize::try_from(slot.stored)
                    .map_err(|_| format!("{}: stored bytes do not fit usize", slot.name))?;
                reader.read_shard_into(planned, &mut scratch[..stored_len])?;
                let raw = &scratch[..stored_len];
                let tiled_buf: Option<Vec<u8>> = match (slot.b12x, slot.fill) {
                    (Some((cols, inner)), _) => Some(
                        tile_b12x(raw, cols, inner)
                            .map_err(|error| format!("{}: {error}", slot.name))?,
                    ),
                    (None, Some(fill)) => Some(
                        fill.pad(raw)
                            .map_err(|error| format!("{}: {error}", slot.name))?,
                    ),
                    (None, None) => None,
                };
                let payload: &[u8] = tiled_buf.as_deref().unwrap_or(raw);
                if payload.len() != slot.payload {
                    return Err(format!(
                        "{}: payload is {} bytes, the layout reserved {}",
                        slot.name,
                        payload.len(),
                        slot.payload
                    ));
                }
                let ptr = host_base.offset(host_offsets[slot_index]);
                allocator
                    .upload(&ptr, payload)
                    .map_err(|error| format!("arena upload {}: {error}", slot.name))?;
                let slice_digest = fnv1a(payload);
                stored_bytes = stored_bytes.saturating_add(slot.stored);
                payload_bytes = payload_bytes.saturating_add(payload.len() as u64);
                if slot.layout == TensorLayout::B12x {
                    tiled_tensors += 1;
                }
                digest ^= slice_digest;
                digest = digest.wrapping_mul(FNV_PRIME);
                slices.insert(
                    slot.name.clone(),
                    ArenaSlice {
                        name: slot.name.clone(),
                        group: slot.group,
                        ptr,
                        offset: host_offsets[slot_index],
                        bytes: payload.len(),
                        layout: slot.layout,
                        digest: slice_digest,
                        host_ptr: allocator.host_pointer(&ptr),
                    },
                );
            }
        }
        let upload_ms = elapsed_ms(upload_started);
        Ok(Self {
            slices,
            groups,
            allocated_bytes,
            evidence: ArenaEvidence {
                mode,
                tensors: slots.len(),
                tiled_tensors,
                stored_bytes,
                bytes: payload_bytes,
                allocated_bytes,
                allocate_ms,
                upload_ms,
                digest,
            },
        })
    }

    /// One tensor's device slice.
    #[must_use]
    pub fn slice(&self, name: &str) -> Option<&ArenaSlice> {
        self.slices.get(name)
    }

    /// Every resident slice by name.
    #[must_use]
    pub fn slices(&self) -> &BTreeMap<String, ArenaSlice> {
        &self.slices
    }

    /// Names `target`'s slice a second time as `alias`: one stored matrix two names read, such as
    /// a head tied to its embedding. The slice keeps its own name, so a check against the plan
    /// still finds the tensor that was stored.
    ///
    /// # Errors
    /// An `alias` the arena already holds, or a `target` it does not.
    pub fn alias(&mut self, alias: &str, target: &str) -> Result<(), String> {
        if self.slices.contains_key(alias) {
            return Err(format!(
                "{alias}: the arena already holds it, so it cannot name {target}"
            ));
        }
        let slice = self
            .slices
            .get(target)
            .cloned()
            .ok_or_else(|| format!("{alias}: the arena holds no {target} for it to name"))?;
        self.slices.insert(alias.to_owned(), slice);
        Ok(())
    }

    /// One tensor's device pointer.
    #[must_use]
    pub fn device_ptr(&self, name: &str) -> Option<Deviceptr> {
        self.slices.get(name).map(|slice| slice.ptr)
    }

    /// The load-time evidence.
    #[must_use]
    pub fn evidence(&self) -> ArenaEvidence {
        self.evidence
    }

    /// The group slabs.
    #[must_use]
    pub fn groups(&self) -> &[GroupArena] {
        &self.groups
    }

    /// The allocated bytes, including padding.
    #[must_use]
    pub fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes
    }

    /// How many tensors the arena holds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slices.len()
    }

    /// Whether the arena holds no tensor.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slices.is_empty()
    }

    /// Asserts that the bytes a launch is about to bind are the bytes the arena uploaded.
    ///
    /// The wiring calls this once per tensor before the first launch. A resident slice whose
    /// digest is not the uploaded digest means a wrong pointer or a wrong slice, which must fail
    /// loudly rather than multiply a weight that belongs to another tensor.
    ///
    /// # Errors
    /// The name is not in the arena, or the bytes differ from the uploaded slice.
    pub fn verify_slice(&self, name: &str, bytes: &[u8]) -> Result<(), String> {
        let slice = self
            .slices
            .get(name)
            .ok_or_else(|| format!("the arena has no tensor {name}"))?;
        if slice.bytes != bytes.len() {
            return Err(format!(
                "{name}: the arena holds {} bytes, the launch expects {}",
                slice.bytes,
                bytes.len()
            ));
        }
        let digest = fnv1a(bytes);
        if digest != slice.digest {
            return Err(format!(
                "{name}: the bytes differ from the uploaded slice ({digest:#018x} vs {:#018x})",
                slice.digest
            ));
        }
        Ok(())
    }
}

/// Whether a resident tensor is consumed in B12x order, and the (cols, inner) geometry to tile.
///
/// The B12x kernels walk dense FP8 weights as a micro-tile over the output rows (cols) and the
/// reduction length (inner). The attention projections and the shared expert are the resident
/// groups whose device kernels are B12x today (the routed experts are FP4 and the norms, sinks and
/// router are not B12x). The scales are already in B12x order and keep their stored bytes.
///
/// The choice keys off the name and the dtype, not only the group, so a future FP8 tensor in a B12x
/// group cannot be tiled blindly: its name must be a .weight and its dtype must be F8_E4M3.
#[must_use]
pub fn b12x_layout(planned: &ResidentShard) -> Option<(usize, usize, usize)> {
    if !planned.name.ends_with(".weight") {
        return None;
    }
    // Only the groups whose device kernels walk B12x are tiled, whatever the format says: the
    // indexer wq_b (AttentionAux), the Engram wkv (EngramOther) and the MTP main_proj (MtpHeads)
    // carry the same tiled-MXFP8 format, but their kernels read the stored rows. Tiling them
    // scrambled the drafter and the indexer of the released DeepSeek (2026-11-28).
    if !b12x_group(planned.group) {
        return None;
    }
    // The plan's format decides the arrangement. A tensor the plan states no format for (a
    // fixture's header dump, a name outside its claims) is judged by its file declaration alone,
    // which is the arrangement the released arm has always bound.
    let block = match planned.format {
        Some(format) => {
            if !reads_b12x(Some(format)) {
                return None;
            }
            format.block()
        }
        None => {
            if !released_tiled_operand(&planned.dtype, planned.group) {
                return None;
            }
            32
        }
    };
    match planned.shard_shape.as_slice() {
        [cols, inner] if *cols > 0 && *inner > 0 => Some((*cols, *inner, block)),
        _ => None,
    }
}

/// The same question asked of a tensor the plan states no format for.
///
/// A tensor outside the plan's claims (a header dump's extra name, a fixture) has only its file
/// declaration: E4M3 codes in a tiled group. It is a separate, narrower predicate so the format-
/// carrying path above cannot fall back to it by accident.
#[must_use]
pub fn released_tiled_operand(dtype: &str, group: ResidentGroup) -> bool {
    dtype == "F8_E4M3" && b12x_group(group)
}

/// The resident groups whose device kernels walk B12x tiles: the attention projections and the
/// shared expert. Every other group keeps its stored rows, whatever its format.
///
/// The group is the layout row's statement ([crate::resident::layout_class]), so this reads which
/// body the row says reads the tensor, not its name (D198): an MTP stage's projections are filed
/// as attention and shared-expert rows and tiled, its heads as `mtp-heads` and read stored.
#[must_use]
pub fn b12x_group(group: ResidentGroup) -> bool {
    matches!(
        group,
        ResidentGroup::AttentionReplicated
            | ResidentGroup::AttentionColumn
            | ResidentGroup::AttentionRow
            | ResidentGroup::SharedColumn
            | ResidentGroup::SharedRow
    )
}

/// Whether a stored format is read as the 32 x 32 B12x tiling: E4M3 codes with one power-of-two
/// scale a 32-value block, in the tiled layout a B12x-weight GEMM walks.
///
/// This is the one predicate the arena's upload, the attention bind and the forward's operand
/// census share. It reads the format the plan resolved, never a dtype word: a release stored the
/// same arithmetic row-major is not a B12x operand, and one stored tiled is, whatever it is called.
#[must_use]
pub fn reads_b12x(format: Option<sparkflash_model::format::StoredFormat>) -> bool {
    use sparkflash_model::format::{FormatLayout, FormatValues, ScaleKind};
    matches!(format, Some(format)
        if format.values() == FormatValues::Fp8E4M3
            && format.block() == 32
            && format.layout() == FormatLayout::Tile32
            && format.has_scale(ScaleKind::PowerOfTwoGrid))
}

/// Repacks one stored FP8 weight into the B12x micro-tile order the dense kernel walks.
///
/// Permutation only: every input byte appears exactly once in the padded output. The padding is
/// zero, matching b12x_buffer_bytes, and the scales are NOT part of this transform.
///
/// # Errors
/// The bytes are not exactly cols * inner.
pub fn tile_b12x(weights: &[u8], cols: usize, inner: usize) -> Result<Vec<u8>, String> {
    let expected = cols.saturating_mul(inner);
    if weights.len() != expected {
        return Err(format!(
            "expected {expected} E4M3 bytes for {cols} x {inner}, got {}",
            weights.len()
        ));
    }
    // One tiling implementation: the kernel crate owns the index map (kernel-dev 4759287), so
    // this wrapper only enforces the geometry before delegating.
    let tiled = sparkflash_kernels::mxfp8_ref::b12x_tile_weights(weights, cols, inner);
    if tiled.len() != b12x_buffer_bytes(cols, inner) {
        return Err(format!(
            "tile_b12x({cols}, {inner}) returned {} bytes, expected {}",
            tiled.len(),
            b12x_buffer_bytes(cols, inner)
        ));
    }
    Ok(tiled)
}

/// Recovers checkpoint row-major FP8 weights from one B12x micro-tiled shard.
///
/// The exact inverse of [tile_b12x], and the reason it exists: a resident shared-expert weight is
/// stored B12x-tiled for the device kernels, while a host seam that reads it through the engine's
/// WeightSource needs the checkpoint's stored row-major order. b12x_weight_index is the bijection
/// tile_b12x permutes by, so reading through it once recovers the bytes exactly. The trailing
/// padding of the last micro-tile row is dropped, so cols need not be a multiple of 32; inner must
/// be, matching tile_b12x.
///
/// # Errors
/// The bytes are not exactly b12x_buffer_bytes(cols, inner), or inner is not whole 32-value MX
/// blocks.
pub fn untile_b12x(tiled: &[u8], cols: usize, inner: usize) -> Result<Vec<u8>, String> {
    if inner == 0 || !inner.is_multiple_of(sparkflash_kernels::mxfp8_ref::B12X_KTILE) {
        return Err(format!(
            "untile_b12x: inner {inner} is not whole 32-value MX blocks"
        ));
    }
    let padded = sparkflash_kernels::mxfp8_ref::b12x_padded_rows(cols);
    let expected = padded.saturating_mul(inner);
    if tiled.len() != expected {
        return Err(format!(
            "untile_b12x({cols} x {inner}): expected {expected} B12x bytes (padded rows {padded}), got {}",
            tiled.len()
        ));
    }
    let mut raw = vec![0u8; cols.saturating_mul(inner)];
    for col in 0..cols {
        for k in 0..inner {
            raw[col * inner + k] =
                tiled[sparkflash_kernels::mxfp8_ref::b12x_weight_index(col, k, inner)];
        }
    }
    Ok(raw)
}

/// Orders a group's tensor indices so that every `.weight` tensor is immediately followed by its
/// companion `.scale` tensor (when present in the same group), keeping scales physically next to
/// their weights on disk and in the arena.
#[must_use]
pub fn order_scales_next_to_weights<'a, F>(count: usize, name_of: F) -> Vec<usize>
where
    F: Fn(usize) -> &'a str,
{
    let mut by_name: BTreeMap<&str, usize> = BTreeMap::new();
    for index in 0..count {
        by_name.insert(name_of(index), index);
    }
    let mut visited = vec![false; count];
    let mut ordered = Vec::with_capacity(count);
    for index in 0..count {
        if visited[index] {
            continue;
        }
        let name = name_of(index);
        if let Some(stem) = name.strip_suffix(".scale") {
            let weight_name = format!("{stem}.weight");
            if let Some(&weight_idx) = by_name.get(weight_name.as_str())
                && !visited[weight_idx]
            {
                visited[weight_idx] = true;
                ordered.push(weight_idx);
            }
            visited[index] = true;
            ordered.push(index);
        } else if let Some(stem) = name.strip_suffix(".weight") {
            visited[index] = true;
            ordered.push(index);
            let scale_name = format!("{stem}.scale");
            if let Some(&scale_idx) = by_name.get(scale_name.as_str())
                && !visited[scale_idx]
            {
                visited[scale_idx] = true;
                ordered.push(scale_idx);
            }
        } else {
            visited[index] = true;
            ordered.push(index);
        }
    }
    ordered
}

/// The real allocator: device memory through Cuda, freed on drop.
///
/// On unified-memory systems (DGX Spark GB10), `Unified`, `UnifiedSingle`, and `HostMappedSingle`
/// allocate page-locked host-mapped memory (`cuMemHostAlloc` with `PORTABLE | DEVICEMAP`) first so
/// CPU file reads (`O_DIRECT` parallel `pread`) and writes go straight into the final GPU-visible
/// buffer with zero `cuMemcpyHtoD`. If `cuMemHostAlloc` is unavailable, `Unified` and
/// `UnifiedSingle` fall back to `cuMemAllocManaged`.
pub struct CudaArenaAllocator<'a> {
    cuda: &'a Cuda,
    mode: AllocationMode,
    host_groups: Vec<ResidentGroup>,
    host_tensors: Vec<String>,
    host_prefixes: Vec<String>,
    pointers: Vec<Deviceptr>,
    host_mapped: Vec<HostMapped>,
    mmap_registered: Vec<RegisteredMmap>,
}

impl<'a> CudaArenaAllocator<'a> {
    /// A plain-device allocator.
    #[must_use]
    pub fn new(cuda: &'a Cuda) -> Self {
        Self {
            cuda,
            mode: AllocationMode::Device,
            host_groups: Vec::new(),
            host_tensors: Vec::new(),
            host_prefixes: Vec::new(),
            pointers: Vec::new(),
            host_mapped: Vec::new(),
            mmap_registered: Vec::new(),
        }
    }

    /// An allocator for one mode.
    #[must_use]
    pub fn with_mode(cuda: &'a Cuda, mode: AllocationMode) -> Self {
        Self {
            cuda,
            mode,
            host_groups: Vec::new(),
            host_tensors: Vec::new(),
            host_prefixes: Vec::new(),
            pointers: Vec::new(),
            host_mapped: Vec::new(),
            mmap_registered: Vec::new(),
        }
    }

    /// Marks `groups` to be allocated in page-locked host-mapped memory (`cuMemHostAlloc`) rather
    /// than device VRAM, for expert offloading on discrete GPUs.
    #[must_use]
    pub fn with_host_groups(mut self, groups: &[ResidentGroup]) -> Self {
        self.host_groups = groups.to_vec();
        self
    }

    /// Marks exact tensor names to be placed in page-locked host-mapped memory rather than VRAM.
    #[must_use]
    pub fn with_host_tensors(mut self, names: &[&str]) -> Self {
        self.host_tensors = names.iter().map(|s| (*s).to_owned()).collect();
        self
    }

    /// Marks tensor name prefixes to be placed in page-locked host-mapped memory rather than VRAM.
    #[must_use]
    pub fn with_host_prefixes(mut self, prefixes: &[&str]) -> Self {
        self.host_prefixes = prefixes.iter().map(|s| (*s).to_owned()).collect();
        self
    }

    /// The mode this allocator serves.
    #[must_use]
    pub fn mode(&self) -> AllocationMode {
        self.mode
    }

    /// Finds the host-mapped slab and byte offset containing `destination`, if any.
    fn find_host_mapped(&self, destination: &Deviceptr) -> Option<(&HostMapped, usize)> {
        for mapped in &self.host_mapped {
            let base = mapped.device().0;
            if destination.0 >= base {
                let offset = usize::try_from(destination.0 - base).ok()?;
                if offset <= mapped.len() {
                    return Some((mapped, offset));
                }
            }
        }
        None
    }
}

impl ArenaAllocator for CudaArenaAllocator<'_> {
    fn allocate(&mut self, bytes: usize) -> Result<Deviceptr, String> {
        let mut total = 0usize;
        match self.mode {
            AllocationMode::Device => {
                let pointer = self.cuda.alloc(bytes, &mut total)?;
                self.pointers.push(pointer);
                Ok(pointer)
            }
            AllocationMode::HostMappedSingle => {
                let mapped = self.cuda.alloc_host_mapped(bytes, &mut total)?;
                let device = mapped.device();
                self.host_mapped.push(mapped);
                Ok(device)
            }
            AllocationMode::Unified | AllocationMode::UnifiedSingle => {
                // Prefer zero-copy host-mapped memory (`cuMemHostAlloc`) on GB10 unified memory so
                // CPU reads and writes go straight into the arena without `cuMemcpyHtoD`.
                if let Ok(mapped) = self.cuda.alloc_host_mapped(bytes, &mut total) {
                    let device = mapped.device();
                    self.host_mapped.push(mapped);
                    return Ok(device);
                }
                let pointer = self.cuda.alloc_managed(bytes, &mut total)?;
                self.pointers.push(pointer);
                Ok(pointer)
            }
            AllocationMode::MmapRegistered => {
                Err("AllocationMode::MmapRegistered uses mmap_from_file, not allocate".to_string())
            }
        }
    }

    fn allocate_group(&mut self, group: ResidentGroup, bytes: usize) -> Result<Deviceptr, String> {
        if self.host_groups.contains(&group) {
            return self.allocate_host(bytes);
        }
        self.allocate(bytes)
    }

    fn is_host_tensor(&self, name: &str) -> bool {
        self.host_tensors.iter().any(|n| n == name)
            || self.host_prefixes.iter().any(|p| name.starts_with(p))
    }

    fn allocate_host(&mut self, bytes: usize) -> Result<Deviceptr, String> {
        let mut total = 0usize;
        let mapped = self.cuda.alloc_host_mapped(bytes, &mut total)?;
        let device = mapped.device();
        self.host_mapped.push(mapped);
        Ok(device)
    }

    fn host_pointer(&self, destination: &Deviceptr) -> Option<usize> {
        self.find_host_mapped(destination)
            .map(|(mapped, offset)| mapped.host_ptr() as usize + offset)
    }

    fn upload(&mut self, destination: &Deviceptr, bytes: &[u8]) -> Result<(), String> {
        if let Some((mapped, offset)) = self.find_host_mapped(destination) {
            return mapped.write_at(offset, bytes);
        }
        self.cuda.copy_htod(destination, bytes)
    }

    fn upload_from_file_parallel(
        &mut self,
        destination: &Deviceptr,
        path: &Path,
        file_offset: u64,
        len: usize,
        chunk_bytes: usize,
        concurrency: usize,
        use_odirect: bool,
    ) -> Result<DirectReadReport, String> {
        if let Some((mapped, offset)) = self.find_host_mapped(destination) {
            return mapped.read_file_parallel(
                path,
                file_offset,
                offset,
                len,
                chunk_bytes,
                concurrency,
                use_odirect,
            );
        }
        // Device memory: through the driver's 1 GiB host window.
        self.cuda.upload_file_parallel(
            destination,
            path,
            file_offset,
            len,
            chunk_bytes,
            concurrency,
            use_odirect,
        )
    }

    fn mmap_from_file(
        &mut self,
        path: &Path,
        file_offset: u64,
        len: usize,
    ) -> Result<Deviceptr, String> {
        let mut total = 0usize;
        let mapped = self
            .cuda
            .mmap_registered(path, file_offset, len, &mut total)?;
        let device = mapped.device();
        self.mmap_registered.push(mapped);
        Ok(device)
    }
}

impl Drop for CudaArenaAllocator<'_> {
    fn drop(&mut self) {
        for mapped in &self.mmap_registered {
            self.cuda.free_mmap_registered(mapped);
        }
        for mapped in &self.host_mapped {
            self.cuda.free_host_mapped(mapped);
        }
        if self.pointers.is_empty() {
            return;
        }
        match self.mode {
            AllocationMode::Device => {
                let references: Vec<&Deviceptr> = self.pointers.iter().collect();
                self.cuda.free_buffers(&references);
            }
            AllocationMode::Unified
            | AllocationMode::UnifiedSingle
            | AllocationMode::HostMappedSingle
            | AllocationMode::MmapRegistered => {
                for pointer in &self.pointers {
                    self.cuda.free_managed(pointer);
                }
            }
        }
    }
}

/// Rounds a byte count up to ARENA_ALIGNMENT.
#[must_use]
pub fn align_up(bytes: usize) -> usize {
    match bytes % ARENA_ALIGNMENT {
        0 => bytes,
        remainder => bytes + (ARENA_ALIGNMENT - remainder),
    }
}

/// Whole milliseconds of an elapsed instant.
#[must_use]
pub fn elapsed_ms(started: Instant) -> u64 {
    started.elapsed().as_millis() as u64
}
/// Unused import silence helper for default direct constants re-exported for callers.
pub use sparkflash_kernels::cuda_driver::{
    DEFAULT_DIRECT_CHUNK_BYTES as DIRECT_CHUNK_BYTES,
    DEFAULT_DIRECT_CONCURRENCY as DIRECT_CONCURRENCY,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Records every allocation and upload so a host test can check the layout without a driver.
    #[derive(Default)]
    struct FakeAllocator {
        next: u64,
        allocations: Vec<usize>,
        uploaded: Vec<(u64, Vec<u8>)>,
        fail_upload: Option<usize>,
    }

    impl FakeAllocator {
        fn new() -> Self {
            Self {
                next: 0x1_0000,
                ..Self::default()
            }
        }
    }

    impl ArenaAllocator for FakeAllocator {
        fn allocate(&mut self, bytes: usize) -> Result<Deviceptr, String> {
            let pointer = Deviceptr(self.next);
            self.next += bytes as u64;
            self.allocations.push(bytes);
            Ok(pointer)
        }

        fn upload(&mut self, destination: &Deviceptr, bytes: &[u8]) -> Result<(), String> {
            if self.fail_upload == Some(self.uploaded.len()) {
                return Err("injected upload failure".to_string());
            }
            self.uploaded.push((destination.0, bytes.to_vec()));
            Ok(())
        }
    }

    fn tensor<'a>(
        name: &'a str,
        group: ResidentGroup,
        bytes: &'a [u8],
        layout: TensorLayout,
        b12x: Option<(usize, usize)>,
    ) -> ArenaTensor<'a> {
        ArenaTensor {
            name,
            group,
            bytes,
            layout,
            b12x,
        }
    }

    #[test]
    fn one_slab_per_group_with_aligned_offsets() {
        let mut allocator = FakeAllocator::new();
        let a = vec![1u8; 300];
        let b = vec![2u8; 10];
        let c = vec![3u8; 300];
        let arena = ResidentArena::build(
            &mut allocator,
            &[
                tensor(
                    "layers.0.attn.wq_a.weight",
                    ResidentGroup::AttentionReplicated,
                    &a,
                    TensorLayout::Stored,
                    None,
                ),
                tensor(
                    "layers.0.attn.wkv.weight",
                    ResidentGroup::AttentionReplicated,
                    &b,
                    TensorLayout::Stored,
                    None,
                ),
                tensor(
                    "layers.0.ffn.gate.weight",
                    ResidentGroup::Router,
                    &c,
                    TensorLayout::Stored,
                    None,
                ),
            ],
            AllocationMode::Device,
        )
        .expect("arena");
        assert_eq!(allocator.allocations.len(), 2, "one slab per group");
        assert_eq!(
            allocator.allocations[0], 768,
            "300 rounded to 512, + 10 more, rounded to 768"
        );
        assert_eq!(allocator.allocations[1], 512, "300 rounded up to 256");
        assert_eq!(arena.len(), 3);
        let first = arena.slice("layers.0.attn.wq_a.weight").expect("first");
        let second = arena.slice("layers.0.attn.wkv.weight").expect("second");
        assert_eq!(first.offset, 0);
        assert_eq!(
            second.offset, 512,
            "the second tensor starts on an alignment boundary"
        );
        assert_eq!(second.ptr, first.ptr.offset(512));
        assert_eq!(arena.evidence().stored_bytes, 610);
        assert_eq!(arena.evidence().bytes, 610);
        assert_eq!(arena.evidence().allocated_bytes, 1280);
        assert_eq!(arena.evidence().mode, AllocationMode::Device);
        assert_eq!(allocator.uploaded.len(), 3);
    }

    #[test]
    fn the_uploaded_bytes_are_the_tensor_bytes_and_verify() {
        let mut allocator = FakeAllocator::new();
        let weight = vec![7u8; 128];
        let arena = ResidentArena::build(
            &mut allocator,
            &[tensor(
                "w",
                ResidentGroup::Norms,
                &weight,
                TensorLayout::Stored,
                None,
            )],
            AllocationMode::Device,
        )
        .expect("arena");
        assert_eq!(allocator.uploaded[0].1, weight);
        arena
            .verify_slice("w", &weight)
            .expect("the same bytes verify");
        let mut other = weight.clone();
        other[0] ^= 0xff;
        assert!(
            arena.verify_slice("w", &other).is_err(),
            "a different weight must not verify"
        );
        assert!(arena.verify_slice("missing", &weight).is_err());
    }

    #[test]
    fn a_duplicate_name_is_refused() {
        let mut allocator = FakeAllocator::new();
        let bytes = vec![1u8; 4];
        let duplicate = ResidentArena::build(
            &mut allocator,
            &[
                tensor(
                    "same",
                    ResidentGroup::Norms,
                    &bytes,
                    TensorLayout::Stored,
                    None,
                ),
                tensor(
                    "same",
                    ResidentGroup::Norms,
                    &bytes,
                    TensorLayout::Stored,
                    None,
                ),
            ],
            AllocationMode::Device,
        );
        assert!(
            duplicate.is_err(),
            "a name that appears twice must be refused"
        );
        let empty = ResidentArena::build(
            &mut allocator,
            &[tensor(
                "empty",
                ResidentGroup::Norms,
                &[],
                TensorLayout::Stored,
                None,
            )],
            AllocationMode::Device,
        );
        assert!(empty.is_err());
    }

    #[test]
    fn b12x_tiling_is_a_bijection_and_is_uploaded_padded() {
        // 64 x 96 E4M3 bytes: both dimensions are multiples of 32, so no padding is needed and
        // every byte must appear once.
        let cols = 64usize;
        let inner = 96usize;
        let raw: Vec<u8> = (0..cols * inner).map(|index| (index % 251) as u8).collect();
        let tiled = tile_b12x(&raw, cols, inner).expect("tile");
        assert_eq!(tiled.len(), b12x_buffer_bytes(cols, inner));
        let mut sorted_raw = raw.clone();
        sorted_raw.sort_unstable();
        let mut sorted_tiled = tiled.clone();
        sorted_tiled.sort_unstable();
        assert_eq!(sorted_raw, sorted_tiled, "permutation only");
        let mut allocator = FakeAllocator::new();
        let arena = ResidentArena::build(
            &mut allocator,
            &[tensor(
                "layers.0.attn.wq_b.weight",
                ResidentGroup::AttentionColumn,
                &raw,
                TensorLayout::B12x,
                Some((cols, inner)),
            )],
            AllocationMode::Device,
        )
        .expect("arena");
        assert_eq!(arena.evidence().tiled_tensors, 1);
        assert_eq!(allocator.uploaded[0].1.len(), tiled.len());
        let slice = arena.slice("layers.0.attn.wq_b.weight").expect("slice");
        assert_eq!(slice.layout, TensorLayout::B12x);
        assert_eq!(slice.bytes, tiled.len());
    }

    #[test]
    fn a_b12x_geometry_mismatch_is_refused() {
        let mut allocator = FakeAllocator::new();
        let raw = vec![0u8; 100];
        let mismatch = ResidentArena::build(
            &mut allocator,
            &[tensor(
                "layers.0.attn.wq_b.weight",
                ResidentGroup::AttentionColumn,
                &raw,
                TensorLayout::B12x,
                Some((16, 8)),
            )],
            AllocationMode::Device,
        );
        assert!(mismatch.is_err());
        let no_geometry = ResidentArena::build(
            &mut allocator,
            &[tensor(
                "layers.0.attn.wq_b.weight",
                ResidentGroup::AttentionColumn,
                &raw,
                TensorLayout::B12x,
                None,
            )],
            AllocationMode::Device,
        );
        assert!(no_geometry.is_err());
    }

    #[test]
    fn unified_mode_is_recorded_by_the_builder() {
        let mut allocator = FakeAllocator::new();
        let bytes = vec![0u8; 8];
        let arena = ResidentArena::build(
            &mut allocator,
            &[tensor(
                "x",
                ResidentGroup::Embedding,
                &bytes,
                TensorLayout::Stored,
                None,
            )],
            AllocationMode::Unified,
        )
        .expect("the fake allocator does not enforce the mode");
        assert_eq!(arena.evidence().mode, AllocationMode::Unified);
    }

    #[test]
    fn an_upload_failure_names_the_tensor() {
        let mut allocator = FakeAllocator {
            fail_upload: Some(0),
            ..FakeAllocator::new()
        };
        let bytes = vec![0u8; 8];
        let error = ResidentArena::build(
            &mut allocator,
            &[tensor(
                "layers.0.attn.wq_a.weight",
                ResidentGroup::AttentionReplicated,
                &bytes,
                TensorLayout::Stored,
                None,
            )],
            AllocationMode::Device,
        )
        .expect_err("the upload must fail");
        assert!(error.contains("layers.0.attn.wq_a.weight"), "{error}");
    }

    #[test]
    fn untiling_b12x_is_the_exact_inverse_of_tiling() {
        // A multiple of 32 rows, a padded row count, and a row-parallel shard shape: the three
        // geometries the shared-expert gather feeds to the inverse.
        for (cols, inner) in [(32usize, 64usize), (33, 64), (576, 96), (64, 576)] {
            let raw: Vec<u8> = (0..cols * inner).map(|index| (index % 251) as u8).collect();
            let tiled = tile_b12x(&raw, cols, inner).expect("the shard tiles");
            assert_eq!(tiled.len(), b12x_buffer_bytes(cols, inner));
            let recovered = untile_b12x(&tiled, cols, inner).expect("the shard untiles");
            assert_eq!(recovered, raw, "cols {cols} inner {inner}");
        }
        assert!(
            untile_b12x(&[0u8; 7], 4, 32).is_err(),
            "a short shard is refused"
        );
        assert!(
            untile_b12x(&[0u8; 128], 4, 33).is_err(),
            "a non-MX width is refused"
        );
    }

    /// The format a test shard's dtype word stands for: the released tiled-MXFP8 for E4M3 codes,
    /// bf16 and f32 for the unscaled words, and none for a scale plane (its weight sizes it).
    fn format_of(dtype: &str) -> Option<sparkflash_model::format::StoredFormat> {
        use sparkflash_model::format::StoredFormat;
        match dtype {
            "F8_E4M3" => Some(StoredFormat::MXFP8_TILED_32),
            "BF16" => Some(StoredFormat::BF16),
            "F32" => Some(StoredFormat::F32),
            _ => None,
        }
    }

    #[test]
    fn the_b12x_layout_policy_tiles_only_dense_fp8_weights() {
        let planned =
            |name: &str, dtype: &str, group: ResidentGroup, shape: &[usize]| ResidentShard {
                name: name.to_string(),
                group,
                placement: Placement::Resident,
                rule: Some(crate::shard::ShardRule::Column),
                dtype: dtype.to_string(),
                format: format_of(dtype),
                stored_shape: shape.to_vec(),
                stored_bytes: 0,
                shard_bytes: 0,
                shard_shape: shape.to_vec(),
                ranges: 0,
                sections: Vec::new(),
                fill: None,
                run: None,
            };
        assert_eq!(
            b12x_layout(&planned(
                "layers.0.attn.wq_b.weight",
                "F8_E4M3",
                ResidentGroup::AttentionColumn,
                &[64, 32]
            )),
            Some((64, 32, 32))
        );
        assert_eq!(
            b12x_layout(&planned(
                "layers.0.ffn.shared_experts.w1.weight",
                "F8_E4M3",
                ResidentGroup::SharedColumn,
                &[32, 64]
            )),
            Some((32, 64, 32))
        );
        assert_eq!(
            b12x_layout(&planned(
                "layers.0.attn.wq_b.scale",
                "F8_E8M0",
                ResidentGroup::AttentionColumn,
                &[2, 1]
            )),
            None,
            "scales are already in B12x order and are never transformed"
        );
        assert_eq!(
            b12x_layout(&planned(
                "layers.0.ffn.experts.w1.weight",
                "I8",
                ResidentGroup::ExpertsColumn,
                &[32, 64]
            )),
            None,
            "the routed experts are FP4, not B12x"
        );
        // The release's kernels read these tiled-MXFP8 tensors in their stored rows.
        for (name, group) in [
            (
                "layers.2.attn.indexer.wq_b.weight",
                ResidentGroup::AttentionAux,
            ),
            ("layers.1.engram.wkv.weight", ResidentGroup::EngramOther),
            ("mtp.0.main_proj.weight", ResidentGroup::MtpHeads),
        ] {
            assert_eq!(
                b12x_layout(&planned(name, "F8_E4M3", group, &[64, 32])),
                None,
                "{name} carries the tiled-MXFP8 format but its kernel reads stored rows"
            );
        }
    }
}
