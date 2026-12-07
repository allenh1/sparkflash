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

//! Host-resident routed experts with a dynamic VRAM cache and on-demand PCIe streaming.
//!
//! When `runtime.expert_offload` (`SPARKFLASH_EXPERT_OFFLOAD=1`) is enabled, routed experts
//! (`ResidentGroup::ExpertsColumn` and `ResidentGroup::ExpertsRow`) live in page-locked host
//! memory (`HostMapped`). Before each routed layer launches, the host reads back the router's
//! chosen expert IDs, resolves hits in a global VRAM slot pool, asynchronously copies missing
//! experts from pinned host RAM into VRAM cache or streaming slots, and updates the layer's
//! `[experts][2]` device pointer tables. Kernel arithmetic is bit-identical to all-VRAM execution.

#[cfg(feature = "cuda")]
use std::sync::Mutex;

/// Aligns every per-matrix offset inside a VRAM expert slot to 256 bytes.
pub(super) const SLOT_ALIGN: usize = 256;

/// Default periodic frequency halving interval (in layer dispatches) for [CachePolicy::DecayedLfu].
const DEFAULT_DECAY_INTERVAL: u64 = 1024;

/// Rounds `bytes` up to [SLOT_ALIGN].
#[must_use]
pub(super) const fn align_slot(bytes: usize) -> usize {
    let rem = bytes % SLOT_ALIGN;
    if rem == 0 {
        bytes
    } else {
        bytes + (SLOT_ALIGN - rem)
    }
}

/// Eviction and admission policy for the hot-expert VRAM cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum CachePolicy {
    /// Decayed access frequency with 2-hit admission protection against one-off cold experts and
    /// prefill streaming isolation (default).
    #[default]
    DecayedLfu,
    /// Least-recently-used eviction on decode, with prefill misses isolated to the streaming ring.
    Lru,
    /// Fill cache slots on first access and never evict; all subsequent misses stream transiently.
    Static,
}

impl CachePolicy {
    /// Parses `runtime.expert_cache_policy` (`"lfu"`, `"lru"`, `"static"`).
    ///
    /// # Errors
    /// Returns an error naming the unrecognized policy string.
    pub(super) fn parse(raw: Option<&str>) -> Result<Self, String> {
        match raw.map(str::trim).filter(|s| !s.is_empty()) {
            None | Some("lfu" | "decayed_lfu") => Ok(Self::DecayedLfu),
            Some("lru") => Ok(Self::Lru),
            Some("static") => Ok(Self::Static),
            Some(other) => Err(format!(
                "expert_cache_policy {other:?} is unknown (expected \"lfu\", \"lru\", or \"static\")"
            )),
        }
    }

    #[must_use]
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::DecayedLfu => "lfu",
            Self::Lru => "lru",
            Self::Static => "static",
        }
    }
}

/// Decode streaming ring cap in staged single-stream mode (`48 * 3 MiB = 144 MiB`), leaving
/// `+624 MiB` (`+208` slots on Qwen4-35B-A3B) permanently in hot Decode cache compared to `256`.
pub(super) const DECODE_STAGE_SLOTS: usize = 48;

/// How many `(cache_slots, stage_slots)` fit in `budget_bytes` of VRAM.
///
/// Guarantees `min(stage_slots_cap, max_experts_per_layer, max(64, total_slots / 8))` streaming
/// slots when enough VRAM exists so cold decode misses do not thrash hot cache slots.
///
/// # Errors
/// Returns an error if `budget_bytes` cannot hold even the minimum viable slot count (`min_slots`).
pub(super) fn compute_pool_slots(
    budget_bytes: usize,
    slot_bytes: usize,
    max_experts_per_layer: usize,
    min_slots: usize,
    stage_slots_cap: Option<usize>,
) -> Result<(usize, usize), String> {
    if slot_bytes == 0 {
        return Err("expert_cache: slot_bytes must be positive".to_owned());
    }
    let total_slots = budget_bytes / slot_bytes;
    let required = min_slots.max(1);
    if total_slots < required {
        return Err(format!(
            "expert_cache: {:.2} MiB VRAM budget holds {total_slots} expert slot(s) of {:.2} MiB, \
             below the {required} slot minimum",
            budget_bytes as f64 / (1024.0 * 1024.0),
            slot_bytes as f64 / (1024.0 * 1024.0),
        ));
    }
    let stage_slots = if total_slots <= required {
        total_slots
    } else {
        let cap = stage_slots_cap.unwrap_or(max_experts_per_layer).max(1);
        let target = (total_slots / 8)
            .max(64.min(total_slots / 2))
            .min(max_experts_per_layer.max(1))
            .min(cap);
        target.min(total_slots)
    };
    let cache_slots = total_slots.saturating_sub(stage_slots);
    Ok((cache_slots, stage_slots))
}

#[derive(Debug, Clone, Copy, Default)]
struct ExpertStats {
    freq: u32,
    last_step: u64,
    cached_slot: Option<usize>,
}

/// Assignment for one active expert inside a single layer forward call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ExpertAssignment {
    pub(super) expert: usize,
    pub(super) slot: usize,
    pub(super) needs_copy: bool,
}

/// Result of planning one layer's active experts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct LayerPlan {
    pub(super) assignments: Vec<ExpertAssignment>,
    pub(super) hits: usize,
    pub(super) misses: usize,
}

/// Cumulative telemetry counters for the expert cache.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct CacheStats {
    pub(super) hits: u64,
    pub(super) misses: u64,
    pub(super) promotions: u64,
    pub(super) evictions: u64,
    pub(super) streaming_bypasses: u64,
    pub(super) prefill_overflow_evictions: u64,
    pub(super) bytes_copied: u64,
    pub(super) cache_slots: usize,
    pub(super) stage_slots: usize,
    pub(super) cache_occupied: usize,
}

/// Pure-host slot allocator and hot-expert eviction state machine across all MoE layers.
#[derive(Debug)]
pub(super) struct SlotPlanner {
    policy: CachePolicy,
    cache_slots: usize,
    stage_slots: usize,
    total_slots: usize,
    /// `[layer][expert]` metadata; `layer_experts[l] == 0` for non-MoE layers.
    experts: Vec<Vec<ExpertStats>>,
    /// Resident `(layer, expert)` per hot-cache slot `0..cache_slots`.
    cache_occupants: Vec<Option<(usize, usize)>>,
    step: u64,
    decay_interval: u64,
    /// Round-robin cursor over `cache_slots..total_slots` for streaming slots.
    stage_cursor: usize,
    stats: CacheStats,
}

impl SlotPlanner {
    /// Creates a planner for `layer_expert_counts` (`0` for dense layers) and `(cache_slots, stage_slots)`.
    pub(super) fn new(
        policy: CachePolicy,
        layer_expert_counts: &[usize],
        cache_slots: usize,
        stage_slots: usize,
    ) -> Self {
        let total_slots = cache_slots + stage_slots;
        let experts = layer_expert_counts
            .iter()
            .map(|&n| vec![ExpertStats::default(); n])
            .collect();
        Self {
            policy,
            cache_slots,
            stage_slots,
            total_slots,
            experts,
            cache_occupants: vec![None; cache_slots],
            step: 0,
            decay_interval: DEFAULT_DECAY_INTERVAL,
            stage_cursor: 0,
            stats: CacheStats {
                cache_slots,
                stage_slots,
                ..CacheStats::default()
            },
        }
    }

    /// Re-sizes `(cache_slots, stage_slots)` after freeing/re-allocating the VRAM pool while
    /// preserving access frequency counters and cumulative hit/miss stats.
    pub(super) fn resize(&mut self, cache_slots: usize, stage_slots: usize) {
        self.cache_slots = cache_slots;
        self.stage_slots = stage_slots;
        self.total_slots = cache_slots + stage_slots;
        self.cache_occupants = vec![None; cache_slots];
        self.stage_cursor = 0;
        self.stats.cache_slots = cache_slots;
        self.stats.stage_slots = stage_slots;
        for layer in &mut self.experts {
            for entry in layer {
                entry.cached_slot = None;
            }
        }
    }

    /// Re-sizes `(cache_slots, stage_slots)` inside a fixed-base VRAM arena while preserving
    /// every cached binding in `0 .. cache_slots.min(old_cache_slots)`.
    ///
    /// Returns the `(layer, expert)` pairs evicted from slots `>= keep` so the caller can clear
    /// their stale device pointer-table entries before reusing those slots.
    pub(super) fn resize_preserving_prefix(
        &mut self,
        cache_slots: usize,
        stage_slots: usize,
    ) -> Vec<(usize, usize)> {
        let keep = cache_slots.min(self.cache_occupants.len());
        let mut evicted = Vec::new();
        for &(layer, expert) in self.cache_occupants.iter().skip(keep).flatten() {
            self.experts[layer][expert].cached_slot = None;
            evicted.push((layer, expert));
        }
        self.cache_occupants.truncate(keep);
        if self.cache_occupants.len() < cache_slots {
            self.cache_occupants.resize(cache_slots, None);
        }
        self.cache_slots = cache_slots;
        self.stage_slots = stage_slots;
        self.total_slots = cache_slots + stage_slots;
        self.stage_cursor = 0;
        self.stats.cache_slots = cache_slots;
        self.stats.stage_slots = stage_slots;
        evicted
    }

    #[must_use]
    pub(super) fn stats(&self) -> CacheStats {
        let mut s = self.stats;
        s.cache_occupied = self.cache_occupants.iter().filter(|o| o.is_some()).count();
        s
    }

    pub(super) fn record_copied_bytes(&mut self, bytes: u64) {
        self.stats.bytes_copied = self.stats.bytes_copied.saturating_add(bytes);
    }

    /// Decays all frequency counters by half to adapt to shifting workloads.
    fn decay_frequencies(&mut self) {
        for layer in &mut self.experts {
            for entry in layer {
                entry.freq >>= 1;
            }
        }
    }

    /// Selects a victim slot inside `0..cache_slots` that is not in `pinned`.
    fn pick_victim(&self, pinned: &[bool], min_candidate_freq: Option<u32>) -> Option<usize> {
        let mut best: Option<(usize, u32, u64)> = None;
        for (slot, occupant) in self.cache_occupants.iter().enumerate() {
            if pinned[slot] {
                continue;
            }
            let Some((occ_layer, occ_expert)) = *occupant else {
                return Some(slot);
            };
            let occ = self.experts[occ_layer][occ_expert];
            let replace = match self.policy {
                CachePolicy::Static => false,
                CachePolicy::Lru => best.is_none_or(|(_, _, best_step)| occ.last_step < best_step),
                CachePolicy::DecayedLfu => {
                    if let Some(cand_freq) = min_candidate_freq
                        && occ.freq > cand_freq
                    {
                        false
                    } else {
                        best.is_none_or(|(_, best_freq, best_step)| {
                            (occ.freq, occ.last_step) < (best_freq, best_step)
                        })
                    }
                }
            };
            if replace {
                best = Some((slot, occ.freq, occ.last_step));
            }
        }
        best.map(|(slot, _, _)| slot)
    }

    /// Allocates an unpinned slot in the streaming zone (`cache_slots..total_slots`).
    fn pick_stage_slot(&mut self, pinned: &[bool]) -> Option<usize> {
        if self.stage_slots == 0 {
            return None;
        }
        for attempt in 0..self.stage_slots {
            let offset = (self.stage_cursor + attempt) % self.stage_slots;
            let slot = self.cache_slots + offset;
            if !pinned[slot] {
                self.stage_cursor = (offset + 1) % self.stage_slots;
                return Some(slot);
            }
        }
        None
    }

    /// Evicts `slot` from `cache_occupants` (if occupied) and installs `(layer, expert)`.
    fn install_in_cache(&mut self, slot: usize, layer: usize, expert: usize) {
        if let Some((old_layer, old_expert)) = self.cache_occupants[slot] {
            self.experts[old_layer][old_expert].cached_slot = None;
            self.stats.evictions += 1;
        }
        self.cache_occupants[slot] = Some((layer, expert));
        self.experts[layer][expert].cached_slot = Some(slot);
        self.stats.promotions += 1;
    }

    /// Resolves cache hits and allocates VRAM slots for missing experts in `layer`.
    ///
    /// Guarantees every deduplicated expert in `active_experts` receives a distinct slot in
    /// `0..total_slots` and never evicts another active expert of the same layer call.
    ///
    /// # Errors
    /// Returns an error if `layer` is invalid, an expert ID is out of range, or the pool has
    /// fewer total slots than distinct active experts in this call.
    pub(super) fn plan_layer(
        &mut self,
        layer: usize,
        active_experts: &[usize],
        is_prefill: bool,
    ) -> Result<LayerPlan, String> {
        let expert_count = self
            .experts
            .get(layer)
            .map(Vec::len)
            .ok_or_else(|| format!("expert_cache: invalid layer {layer}"))?;

        let mut unique = Vec::with_capacity(active_experts.len().min(expert_count));
        let mut seen = vec![false; expert_count];
        for &expert in active_experts {
            if expert >= expert_count {
                return Err(format!(
                    "expert_cache: layer {layer} expert {expert} is out of range (0..{expert_count})"
                ));
            }
            if !seen[expert] {
                seen[expert] = true;
                unique.push(expert);
            }
        }
        if unique.len() > self.total_slots {
            return Err(format!(
                "expert_cache: layer {layer} needs {} distinct experts simultaneously, exceeding \
                 the {} VRAM slot capacity",
                unique.len(),
                self.total_slots
            ));
        }

        self.step = self.step.saturating_add(1);
        if self.policy == CachePolicy::DecayedLfu
            && self.decay_interval > 0
            && self.step.is_multiple_of(self.decay_interval)
        {
            self.decay_frequencies();
        }

        let mut pinned = vec![false; self.total_slots];
        let mut assignments = Vec::with_capacity(unique.len());
        let mut miss_experts = Vec::new();
        let mut hits = 0usize;

        // Pass 1: pin all cache hits first so Pass 2 can never evict an active hit.
        for &expert in &unique {
            let entry = &mut self.experts[layer][expert];
            if let Some(slot) = entry.cached_slot {
                pinned[slot] = true;
                entry.freq = entry.freq.saturating_add(1);
                entry.last_step = self.step;
                hits += 1;
                self.stats.hits += 1;
                assignments.push(ExpertAssignment {
                    expert,
                    slot,
                    needs_copy: false,
                });
            } else {
                miss_experts.push(expert);
            }
        }

        // Pass 2: assign VRAM slots (promotion or streaming) for every miss.
        let misses = miss_experts.len();
        for expert in miss_experts {
            self.stats.misses += 1;
            let entry = &mut self.experts[layer][expert];
            entry.last_step = self.step;
            if !is_prefill {
                entry.freq = entry.freq.saturating_add(1);
            } else if entry.freq == 0 {
                // Cap prefill cold bump to 1 so a single prompt sweep never displaces decode-hot experts.
                entry.freq = 1;
            }
            let cand_freq = entry.freq;

            let slot = if !is_prefill && self.cache_slots > 0 {
                if let Some(free) = (0..self.cache_slots).find(|&s| !pinned[s] && self.cache_occupants[s].is_none()) {
                    self.install_in_cache(free, layer, expert);
                    free
                } else {
                    let threshold = match self.policy {
                        CachePolicy::DecayedLfu => Some(cand_freq),
                        CachePolicy::Lru => None,
                        CachePolicy::Static => Some(0),
                    };
                    let promote_slot = if self.policy == CachePolicy::Static {
                        None
                    } else {
                        self.pick_victim(&pinned, threshold)
                    };
                    if let Some(victim_slot) = promote_slot {
                        self.install_in_cache(victim_slot, layer, expert);
                        victim_slot
                    } else if let Some(stage_slot) = self.pick_stage_slot(&pinned) {
                        self.stats.streaming_bypasses += 1;
                        stage_slot
                    } else {
                        // No streaming slots exist (`stage_slots == 0`): evict coldest unpinned slot.
                        let fallback = self
                            .pick_victim(&pinned, None)
                            .ok_or("expert_cache: no unpinned VRAM slot available")?;
                        self.install_in_cache(fallback, layer, expert);
                        fallback
                    }
                }
            } else if let Some(stage_slot) = self.pick_stage_slot(&pinned) {
                self.stats.streaming_bypasses += 1;
                stage_slot
            } else {
                // Emergency overflow when a bulk prefill layer has more misses than streaming slots.
                let overflow = self
                    .pick_victim(&pinned, None)
                    .or_else(|| (0..self.cache_slots).find(|&s| !pinned[s]))
                    .ok_or("expert_cache: no unpinned VRAM slot available for prefill overflow")?;
                if let Some((old_layer, old_expert)) = self.cache_occupants[overflow] {
                    self.experts[old_layer][old_expert].cached_slot = None;
                }
                self.cache_occupants[overflow] = None;
                self.stats.prefill_overflow_evictions += 1;
                overflow
            };

            pinned[slot] = true;
            assignments.push(ExpertAssignment {
                expert,
                slot,
                needs_copy: true,
            });
        }

        Ok(LayerPlan {
            assignments,
            hits,
            misses,
        })
    }
}

/// One matrix's pinned host source for an offloaded routed expert.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy)]
pub(super) struct HostWeightSlice {
    pub(super) host_ptr: usize,
    pub(super) bytes: usize,
}

/// Per-layer host backing and device table metadata registered with [ExpertCache].
#[cfg(feature = "cuda")]
pub(super) struct LayerRegistration {
    pub(super) layer: usize,
    pub(super) weight_slices: Vec<[HostWeightSlice; 3]>,
    pub(super) scale_data: Vec<[Vec<u8>; 3]>,
}

#[cfg(feature = "cuda")]
struct LayerRuntime {
    experts: usize,
    weight_slices: Vec<[HostWeightSlice; 3]>,
    weight_offsets: [usize; 3],
    scale_ptrs: Vec<[sparkflash_kernels::cuda_driver::Deviceptr; 3]>,
    device_tables: [sparkflash_kernels::cuda_driver::Deviceptr; 3],
    shadow_offsets: [usize; 3],
    dirty: bool,
}

#[cfg(feature = "cuda")]
struct ExpertCacheInner {
    layers: Vec<Option<LayerRuntime>>,
    slot_bytes: usize,
    max_experts: usize,
    vram_pool: Option<sparkflash_kernels::cuda_driver::Deviceptr>,
    vram_pool_in_arena: bool,
    vram_pool_bytes: usize,
    planner: Option<SlotPlanner>,
    policy: CachePolicy,
}

/// GPU-backed expert cache with host-pinned backing, fixed VRAM block scales, async DMA side
/// stream, and dynamic VRAM slot allocation.
#[cfg(feature = "cuda")]
pub(super) struct ExpertCache {
    scale_slab: sparkflash_kernels::cuda_driver::Deviceptr,
    shadow_tables: sparkflash_kernels::cuda_driver::HostMapped,
    copy_side: sparkflash_kernels::cuda_driver::SideStream,
    copy_done: sparkflash_kernels::cuda_driver::StreamEvent,
    inner: Mutex<ExpertCacheInner>,
}

#[cfg(feature = "cuda")]
impl ExpertCache {
    /// Builds the host-backing registry, uploads all expert block scales once into VRAM (~7.7 MiB
    /// for Qwen4-35B-A3B), and allocates the per-layer `[experts][2]` pointer tables.
    ///
    /// The large VRAM slot pool (`vram_pool`) is allocated later via [Self::finalize_vram_pool]
    /// once scratch and KV/GDN lane allocations are sized, or lazily on first use.
    pub(super) fn open(
        cuda: &sparkflash_kernels::cuda_driver::Cuda,
        registrations: Vec<LayerRegistration>,
        total_layers: usize,
        policy: CachePolicy,
    ) -> Result<Self, String> {
        use sparkflash_kernels::cuda_driver::Deviceptr;

        let mut max_experts = 0usize;
        let mut slot_bytes = 0usize;
        let mut packed_scales: Vec<u8> = Vec::new();
        let mut scale_offsets: Vec<Option<Vec<[usize; 3]>>> = vec![None; total_layers];
        let mut table_total_bytes = 0usize;

        for reg in &registrations {
            max_experts = max_experts.max(reg.experts_count());
            let mut layer_slot = 0usize;
            for matrix in 0..3 {
                let max_m = reg
                    .weight_slices
                    .iter()
                    .map(|pair| pair[matrix].bytes)
                    .max()
                    .unwrap_or(0);
                layer_slot += align_slot(max_m);
            }
            slot_bytes = slot_bytes.max(layer_slot);
            let mut layer_scales = Vec::with_capacity(reg.weight_slices.len());
            for s_pair in &reg.scale_data {
                let mut offsets = [0usize; 3];
                for (m, bytes) in s_pair.iter().enumerate() {
                    let aligned = align_slot(packed_scales.len());
                    packed_scales.resize(aligned, 0);
                    offsets[m] = packed_scales.len();
                    packed_scales.extend_from_slice(bytes);
                }
                layer_scales.push(offsets);
            }
            scale_offsets[reg.layer] = Some(layer_scales);
            table_total_bytes += 3 * align_slot(reg.weight_slices.len() * 16);
        }

        let scale_slab = if packed_scales.is_empty() {
            cuda.alloc(4, &mut 0)?
        } else {
            let ptr = cuda.alloc(packed_scales.len(), &mut 0)?;
            cuda.copy_htod(&ptr, &packed_scales)?;
            ptr
        };
        let shadow_tables = cuda.alloc_host_mapped(table_total_bytes.max(64), &mut 0)?;
        let copy_side = cuda.side_stream()?;
        let copy_done = cuda.stream_event()?;

        let mut layers: Vec<Option<LayerRuntime>> = (0..total_layers).map(|_| None).collect();
        let mut shadow_cursor = 0usize;
        for reg in registrations {
            let layer = reg.layer;
            let experts = reg.weight_slices.len();
            let mut weight_offsets = [0usize; 3];
            let mut cur = 0usize;
            for matrix in 0..3 {
                let max_m = reg
                    .weight_slices
                    .iter()
                    .map(|pair| pair[matrix].bytes)
                    .max()
                    .unwrap_or(0);
                weight_offsets[matrix] = cur;
                cur += align_slot(max_m);
            }
            let layer_scale_offsets = scale_offsets[layer]
                .as_ref()
                .ok_or_else(|| format!("expert_cache: missing scale offsets for layer {layer}"))?;
            let mut scale_ptrs = Vec::with_capacity(experts);
            for (e, offsets) in layer_scale_offsets.iter().enumerate() {
                let mut ptrs = [Deviceptr(0); 3];
                for m in 0..3 {
                    if !reg.scale_data[e][m].is_empty() {
                        ptrs[m] = scale_slab.offset(offsets[m]);
                    }
                }
                scale_ptrs.push(ptrs);
            }
            let table_bytes = (experts * 16).max(4);
            let mut device_tables = [Deviceptr(0); 3];
            let mut shadow_offsets = [0usize; 3];
            let zero_words = vec![0u8; table_bytes];
            for m in 0..3 {
                let dev_table = cuda.alloc(table_bytes, &mut 0)?;
                cuda.copy_htod(&dev_table, &zero_words)?;
                device_tables[m] = dev_table;
                shadow_offsets[m] = shadow_cursor;
                shadow_tables.write_at(shadow_cursor, &zero_words)?;
                shadow_cursor += align_slot(experts * 16);
            }
            layers[layer] = Some(LayerRuntime {
                experts,
                weight_slices: reg.weight_slices,
                weight_offsets,
                scale_ptrs,
                device_tables,
                shadow_offsets,
                dirty: true,
            });
        }

        eprintln!(
            "expert-cache: registered {} MoE layer(s), {} experts/layer, {:.2} MiB/expert slot, {:.2} MiB scales in VRAM, policy={}",
            layers.iter().filter(|l| l.is_some()).count(),
            max_experts,
            slot_bytes as f64 / (1024.0 * 1024.0),
            packed_scales.len() as f64 / (1024.0 * 1024.0),
            policy.as_str(),
        );

        Ok(Self {
            scale_slab,
            shadow_tables,
            copy_side,
            copy_done,
            inner: Mutex::new(ExpertCacheInner {
                layers,
                slot_bytes,
                max_experts,
                vram_pool: None,
                vram_pool_in_arena: false,
                vram_pool_bytes: 0,
                planner: None,
                policy,
            }),
        })
    }

    /// Returns the three `[experts][2]` device pointer tables for `layer`.
    pub(super) fn layer_tables(
        &self,
        layer: usize,
    ) -> Result<[sparkflash_kernels::cuda_driver::Deviceptr; 3], String> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| "expert_cache: lock poisoned".to_owned())?;
        inner
            .layers
            .get(layer)
            .and_then(|l| l.as_ref())
            .map(|l| l.device_tables)
            .ok_or_else(|| format!("expert_cache: layer {layer} is not registered"))
    }

    /// Allocates the VRAM slot pool from remaining free VRAM after `lanes_reserved_bytes`
    /// (`creatable` lane pool bytes) and `runtime.expert_vram_reserve_mb`.
    pub(super) fn finalize_vram_pool(
        &self,
        cuda: &sparkflash_kernels::cuda_driver::Cuda,
        lanes_reserved_bytes: usize,
    ) -> Result<(), String> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| "expert_cache: lock poisoned".to_owned())?;
        if inner.vram_pool.is_some() {
            return Ok(());
        }
        Self::allocate_pool_locked(cuda, &mut inner, lanes_reserved_bytes, 512)
    }

    /// Shrinks the VRAM pool to a prefill-sized streaming ring (`min_stage_slots`, at least
    /// `max_experts` so any bulk chunk fits), freeing the hot cache VRAM for prefill buffers.
    pub(super) fn shrink_for_prefill(
        &self,
        cuda: &sparkflash_kernels::cuda_driver::Cuda,
        min_stage_slots: usize,
    ) -> Result<(), String> {
        cuda.synchronize()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| "expert_cache: lock poisoned".to_owned())?;
        let stage_slots = min_stage_slots.max(inner.max_experts).max(1);
        if let Some(planner) = inner.planner.as_ref()
            && inner.vram_pool.is_some()
            && planner.cache_slots == 0
            && planner.stage_slots == stage_slots
        {
            return Ok(());
        }
        Self::free_pool_and_clear_tables_locked(cuda, &self.shadow_tables, &mut inner)?;
        Self::install_pool_locked(cuda, &mut inner, 0, stage_slots, "prefill-stream")
    }

    /// Expands the VRAM pool to consume all remaining free VRAM after `lanes_reserved_bytes` and
    /// `default_reserve_mb` (or `runtime.expert_vram_reserve_mb`), used when entering Decode.
    pub(super) fn expand_for_decode(
        &self,
        cuda: &sparkflash_kernels::cuda_driver::Cuda,
        lanes_reserved_bytes: usize,
        default_reserve_mb: usize,
    ) -> Result<(), String> {
        cuda.synchronize()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| "expert_cache: lock poisoned".to_owned())?;
        Self::free_pool_and_clear_tables_locked(cuda, &self.shadow_tables, &mut inner)?;
        Self::allocate_pool_locked(cuda, &mut inner, lanes_reserved_bytes, default_reserve_mb)
    }

    /// Minimum byte span needed at bottom for prefill streaming slots (`min_stage_slots`).
    pub(super) fn min_prefill_bytes(&self, min_stage_slots: usize) -> usize {
        self.inner.lock().map_or(0, |inner| {
            min_stage_slots.max(inner.max_experts).max(1) * inner.slot_bytes
        })
    }

    /// Resizes the expert cache bottom region inside a fixed-base persistent `VramPhaseArena`
    /// for Prefill (`stage_slots >= max_experts`), preserving as many lower hot cache slots
    /// `0..cache_slots` as fit below the prefill top allocations.
    pub(super) fn resize_in_arena_for_prefill(
        &self,
        cuda: &sparkflash_kernels::cuda_driver::Cuda,
        arena: &mut super::phase_arena::VramPhaseArena,
        budget_bytes: usize,
        min_stage_slots: usize,
    ) -> Result<(usize, usize), String> {
        cuda.synchronize()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| "expert_cache: lock poisoned".to_owned())?;
        let stage_need = min_stage_slots.max(inner.max_experts).max(1);
        let total_slots = budget_bytes / inner.slot_bytes;
        if total_slots < stage_need {
            return Err(format!(
                "expert_cache: {:.2} MiB prefill bottom budget holds {total_slots} slots, below \
                 required {stage_need} prefill streaming slots",
                budget_bytes as f64 / (1024.0 * 1024.0),
            ));
        }
        let runtime = &sparkflash_model::active_profile().runtime;
        let max_cache = total_slots - stage_need;
        let cache_slots = if let Some(mb) = runtime.expert_cache_mb {
            ((mb << 20) / inner.slot_bytes)
                .saturating_sub(stage_need)
                .min(max_cache)
        } else {
            max_cache
        };
        Self::install_or_resize_arena_locked(
            cuda,
            &self.shadow_tables,
            &mut inner,
            arena,
            cache_slots,
            stage_need,
            "prefill-arena",
        )?;
        Ok((cache_slots, stage_need))
    }

    /// Expands the expert cache bottom region inside a persistent `VramPhaseArena` to claim
    /// all free space below top Decode allocations with trimmed `DECODE_STAGE_SLOTS`, keeping
    /// any lower hot cache slots intact across `Prefill -> Decode`.
    pub(super) fn expand_in_arena_for_decode(
        &self,
        cuda: &sparkflash_kernels::cuda_driver::Cuda,
        arena: &mut super::phase_arena::VramPhaseArena,
    ) -> Result<(usize, usize), String> {
        cuda.synchronize()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| "expert_cache: lock poisoned".to_owned())?;
        let runtime = &sparkflash_model::active_profile().runtime;
        let avail = arena.available_bottom_with_top(arena.top_bytes());
        let budget_bytes = if let Some(mb) = runtime.expert_cache_mb {
            (mb << 20).min(avail)
        } else {
            avail
        };
        let min_slots = inner.max_experts.clamp(1, 64);
        let (cache_slots, stage_slots) = compute_pool_slots(
            budget_bytes,
            inner.slot_bytes,
            inner.max_experts,
            min_slots,
            Some(DECODE_STAGE_SLOTS),
        )?;
        Self::install_or_resize_arena_locked(
            cuda,
            &self.shadow_tables,
            &mut inner,
            arena,
            cache_slots,
            stage_slots,
            "decode-arena",
        )?;
        Ok((cache_slots, stage_slots))
    }

    fn clear_evicted_entries_locked(
        shadow_tables: &sparkflash_kernels::cuda_driver::HostMapped,
        inner: &mut ExpertCacheInner,
        evicted: &[(usize, usize)],
    ) -> Result<(), String> {
        if evicted.is_empty() {
            return Ok(());
        }
        let zero = [0u8; 16];
        for &(layer, expert) in evicted {
            if let Some(rt) = inner.layers[layer].as_mut() {
                for m in 0..3 {
                    shadow_tables.write_at(rt.shadow_offsets[m] + expert * 16, &zero)?;
                }
                rt.dirty = true;
            }
        }
        Ok(())
    }

    fn install_or_resize_arena_locked(
        cuda: &sparkflash_kernels::cuda_driver::Cuda,
        shadow_tables: &sparkflash_kernels::cuda_driver::HostMapped,
        inner: &mut ExpertCacheInner,
        arena: &mut super::phase_arena::VramPhaseArena,
        cache_slots: usize,
        stage_slots: usize,
        label: &str,
    ) -> Result<(), String> {
        let total_slots = cache_slots + stage_slots;
        let pool_bytes = total_slots * inner.slot_bytes;
        let base_ptr = arena.base_ptr();
        let reuse = inner.vram_pool_in_arena && inner.vram_pool == Some(base_ptr);
        if reuse {
            if let Some(planner) = inner.planner.as_ref()
                && planner.cache_slots == cache_slots
                && planner.stage_slots == stage_slots
                && inner.vram_pool_bytes == pool_bytes
            {
                return Ok(());
            }
            arena.set_bottom_bytes(pool_bytes)?;
            inner.vram_pool_bytes = pool_bytes;
            let (kept, evicted) = if let Some(planner) = inner.planner.as_mut() {
                let old_cache = planner.cache_slots;
                let kept = cache_slots.min(old_cache);
                let evicted = planner.resize_preserving_prefix(cache_slots, stage_slots);
                (kept, evicted)
            } else {
                let counts: Vec<usize> = inner
                    .layers
                    .iter()
                    .map(|l| l.as_ref().map_or(0, |r| r.experts))
                    .collect();
                inner.planner = Some(SlotPlanner::new(
                    inner.policy,
                    &counts,
                    cache_slots,
                    stage_slots,
                ));
                (0, Vec::new())
            };
            let trimmed = evicted.len();
            Self::clear_evicted_entries_locked(shadow_tables, inner, &evicted)?;
            eprintln!(
                "expert-cache ({label}): {:.2} MiB bottom arena ({cache_slots} cache + {stage_slots} \
                 streaming slots; kept_prefix<={kept} trimmed={trimmed}; top={:.2} MiB)",
                pool_bytes as f64 / (1024.0 * 1024.0),
                arena.top_bytes() as f64 / (1024.0 * 1024.0),
            );
            return Ok(());
        }

        Self::free_pool_and_clear_tables_locked(cuda, shadow_tables, inner)?;
        arena.set_bottom_bytes(pool_bytes)?;
        inner.vram_pool = Some(base_ptr);
        inner.vram_pool_in_arena = true;
        inner.vram_pool_bytes = pool_bytes;
        let counts: Vec<usize> = inner
            .layers
            .iter()
            .map(|l| l.as_ref().map_or(0, |r| r.experts))
            .collect();
        if let Some(planner) = inner.planner.as_mut() {
            planner.resize(cache_slots, stage_slots);
        } else {
            inner.planner = Some(SlotPlanner::new(
                inner.policy,
                &counts,
                cache_slots,
                stage_slots,
            ));
        }
        eprintln!(
            "expert-cache ({label}): initialized {:.2} MiB bottom arena ({cache_slots} cache + \
             {stage_slots} streaming slots of {:.2} MiB; top={:.2} MiB)",
            pool_bytes as f64 / (1024.0 * 1024.0),
            inner.slot_bytes as f64 / (1024.0 * 1024.0),
            arena.top_bytes() as f64 / (1024.0 * 1024.0),
        );
        Ok(())
    }

    fn free_pool_and_clear_tables_locked(
        cuda: &sparkflash_kernels::cuda_driver::Cuda,
        shadow_tables: &sparkflash_kernels::cuda_driver::HostMapped,
        inner: &mut ExpertCacheInner,
    ) -> Result<(), String> {
        if let Some(pool) = inner.vram_pool.take()
            && !inner.vram_pool_in_arena
        {
            cuda.free_buffers(&[&pool]);
        }
        inner.vram_pool_in_arena = false;
        inner.vram_pool_bytes = 0;
        for rt in inner.layers.iter_mut().flatten() {
            let table_bytes = (rt.experts * 16).max(4);
            let zeros = vec![0u8; table_bytes];
            for m in 0..3 {
                shadow_tables.write_at(rt.shadow_offsets[m], &zeros)?;
                cuda.copy_htod(&rt.device_tables[m], &zeros)?;
            }
            rt.dirty = false;
        }
        Ok(())
    }

    fn install_pool_locked(
        cuda: &sparkflash_kernels::cuda_driver::Cuda,
        inner: &mut ExpertCacheInner,
        cache_slots: usize,
        stage_slots: usize,
        label: &str,
    ) -> Result<(), String> {
        let total_slots = cache_slots + stage_slots;
        let pool_bytes = total_slots * inner.slot_bytes;
        let pool_ptr = cuda.alloc(pool_bytes, &mut 0)?;
        inner.vram_pool = Some(pool_ptr);
        inner.vram_pool_bytes = pool_bytes;
        if let Some(planner) = inner.planner.as_mut() {
            planner.resize(cache_slots, stage_slots);
        } else {
            let counts: Vec<usize> = inner
                .layers
                .iter()
                .map(|l| l.as_ref().map_or(0, |r| r.experts))
                .collect();
            inner.planner = Some(SlotPlanner::new(
                inner.policy,
                &counts,
                cache_slots,
                stage_slots,
            ));
        }
        let (vram_free, vram_total) = cuda.mem_info()?;
        eprintln!(
            "expert-cache ({label}): allocated {:.2} MiB VRAM pool ({cache_slots} cache slots + \
             {stage_slots} streaming slots of {:.2} MiB; free VRAM now {:.2} / {:.2} MiB)",
            pool_bytes as f64 / (1024.0 * 1024.0),
            inner.slot_bytes as f64 / (1024.0 * 1024.0),
            vram_free as f64 / (1024.0 * 1024.0),
            vram_total as f64 / (1024.0 * 1024.0),
        );
        Ok(())
    }

    fn allocate_pool_locked(
        cuda: &sparkflash_kernels::cuda_driver::Cuda,
        inner: &mut ExpertCacheInner,
        lanes_reserved_bytes: usize,
        default_reserve_mb: usize,
    ) -> Result<(), String> {
        let runtime = &sparkflash_model::active_profile().runtime;
        let (vram_free, vram_total) = cuda.mem_info()?;
        let reserve_bytes = runtime.expert_vram_reserve_mb.unwrap_or(default_reserve_mb) << 20;
        let usable = vram_free
            .saturating_sub(lanes_reserved_bytes)
            .saturating_sub(reserve_bytes);
        let budget_bytes = if let Some(mb) = runtime.expert_cache_mb {
            let asked = mb << 20;
            if asked > vram_free.saturating_sub(lanes_reserved_bytes) {
                return Err(format!(
                    "expert_cache: SPARKFLASH_EXPERT_CACHE_MB={mb} MiB exceeds free VRAM after \
                     lanes ({:.2} MiB free, {:.2} MiB reserved by lanes)",
                    vram_free as f64 / (1024.0 * 1024.0),
                    lanes_reserved_bytes as f64 / (1024.0 * 1024.0),
                ));
            }
            asked
        } else {
            usable
        };
        let min_slots = inner.max_experts.clamp(1, 64);
        let stage_cap = if super::stage_vram_enabled() {
            Some(DECODE_STAGE_SLOTS)
        } else {
            None
        };
        let (cache_slots, stage_slots) = compute_pool_slots(
            budget_bytes,
            inner.slot_bytes,
            inner.max_experts,
            min_slots,
            stage_cap,
        )?;
        Self::install_pool_locked(cuda, inner, cache_slots, stage_slots, "decode")?;
        eprintln!(
            "expert-cache: free VRAM before alloc was {:.2} / {:.2} MiB, lanes reserve {:.2} MiB, \
             reserve {:.2} MiB",
            vram_free as f64 / (1024.0 * 1024.0),
            vram_total as f64 / (1024.0 * 1024.0),
            lanes_reserved_bytes as f64 / (1024.0 * 1024.0),
            reserve_bytes as f64 / (1024.0 * 1024.0),
        );
        Ok(())
    }

    /// Reads back the router's `n * top_k` expert IDs from `indices_dev`, resolves cache hits and
    /// misses for `layer`, queues any required expert weight H2D copies and pointer-table updates
    /// onto `copy_side`, and records `copy_done`.
    ///
    /// Returns `true` if any async H2D copies were queued on `copy_side` (so the caller must invoke
    /// [Self::wait_ready] before launching `stated.expert` / `grouped.body`).
    pub(super) fn prepare_layer(
        &self,
        cuda: &sparkflash_kernels::cuda_driver::Cuda,
        layer: usize,
        indices_dev: sparkflash_kernels::cuda_driver::Deviceptr,
        count: usize,
        is_prefill: bool,
    ) -> Result<bool, String> {
        let mut host_ids = vec![0u8; count * 4];
        // Synchronous D2H on the default run stream guarantees all prior layers' expert kernels
        // have finished before we potentially overwrite any evicted or streaming VRAM slot.
        cuda.copy_dtoh(&mut host_ids, &indices_dev)?;
        let active: Vec<usize> = host_ids
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w) as usize)
            .collect();

        let mut inner = self
            .inner
            .lock()
            .map_err(|_| "expert_cache: lock poisoned".to_owned())?;
        if inner.vram_pool.is_none() {
            Self::allocate_pool_locked(cuda, &mut inner, 0, 512)?;
        }
        let pool_ptr = inner
            .vram_pool
            .ok_or("expert_cache: VRAM pool missing after allocation")?;
        let slot_bytes = inner.slot_bytes;
        let ExpertCacheInner {
            layers, planner, ..
        } = &mut *inner;
        let planner = planner
            .as_mut()
            .ok_or("expert_cache: slot planner missing after allocation")?;
        let plan = planner.plan_layer(layer, &active, is_prefill)?;

        let rt = layers
            .get_mut(layer)
            .and_then(Option::as_mut)
            .ok_or_else(|| format!("expert_cache: layer {layer} is not registered"))?;

        let mut queued_copy = false;
        let mut copied_bytes = 0u64;
        for assignment in &plan.assignments {
            if !assignment.needs_copy {
                continue;
            }
            let expert = assignment.expert;
            let slot_base = pool_ptr.offset(assignment.slot * slot_bytes);
            for m in 0..3 {
                let slice = rt.weight_slices[expert][m];
                let dst = slot_base.offset(rt.weight_offsets[m]);
                if slice.bytes > 0 {
                    // SAFETY: `slice.host_ptr` is a live `HostMapped` address owned by the arena
                    // for the duration of the run; `copy_dtoh` above synchronized prior readers
                    // of `slot_base`, and `wait_ready` fences consumers before they read `dst`.
                    unsafe {
                        cuda.copy_htod_async_pinned_on_side(
                            &self.copy_side,
                            &dst,
                            slice.host_ptr as *const u8,
                            slice.bytes,
                        )?;
                    }
                    copied_bytes += slice.bytes as u64;
                    queued_copy = true;
                }
                let weight_ptr = if slice.bytes > 0 { dst.0 } else { 0 };
                let scale_ptr = rt.scale_ptrs[expert][m].0;
                let mut pair_bytes = [0u8; 16];
                pair_bytes[..8].copy_from_slice(&weight_ptr.to_le_bytes());
                pair_bytes[8..].copy_from_slice(&scale_ptr.to_le_bytes());
                self.shadow_tables
                    .write_at(rt.shadow_offsets[m] + expert * 16, &pair_bytes)?;
            }
            rt.dirty = true;
        }
        if copied_bytes > 0 {
            planner.record_copied_bytes(copied_bytes);
        }

        if rt.dirty {
            let table_bytes = rt.experts * 16;
            for m in 0..3 {
                cuda.copy_htod_async_on_side(
                    &self.copy_side,
                    &rt.device_tables[m],
                    &self.shadow_tables,
                    rt.shadow_offsets[m],
                    table_bytes,
                )?;
            }
            rt.dirty = false;
            queued_copy = true;
        }

        if queued_copy {
            cuda.side_mark(&self.copy_side, &self.copy_done)?;
        }
        Ok(queued_copy)
    }

    /// Orders the default run stream after the queued expert weight & table copies.
    pub(super) fn wait_ready(
        &self,
        cuda: &sparkflash_kernels::cuda_driver::Cuda,
    ) -> Result<(), String> {
        cuda.run_wait(&self.copy_done)
    }

    /// Snapshot of cumulative cache hit/miss/transfer counters.
    #[allow(dead_code)]
    pub(super) fn stats(&self) -> Result<CacheStats, String> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| "expert_cache: lock poisoned".to_owned())?;
        Ok(inner
            .planner
            .as_ref()
            .map_or(CacheStats::default(), SlotPlanner::stats))
    }

    /// Releases CUDA allocations, events, and streams owned by this cache.
    pub(super) fn release(self, cuda: &sparkflash_kernels::cuda_driver::Cuda) {
        if let Ok(inner) = self.inner.into_inner() {
            if let Some(planner) = inner.planner.as_ref() {
                let s = planner.stats();
                if s.hits + s.misses > 0 {
                    let total = s.hits + s.misses;
                    let hit_pct = 100.0 * (s.hits as f64) / (total.max(1) as f64);
                    eprintln!(
                        "expert-cache summary: hits={} misses={} ({hit_pct:.1}% hit), promotions={}, \
                         evictions={}, streaming_bypasses={}, prefill_overflows={}, H2D={:.2} GiB",
                        s.hits,
                        s.misses,
                        s.promotions,
                        s.evictions,
                        s.streaming_bypasses,
                        s.prefill_overflow_evictions,
                        s.bytes_copied as f64 / (1024.0 * 1024.0 * 1024.0),
                    );
                }
            }
            let mut ptrs: Vec<sparkflash_kernels::cuda_driver::Deviceptr> = vec![self.scale_slab];
            if let Some(pool) = inner.vram_pool
                && !inner.vram_pool_in_arena
            {
                ptrs.push(pool);
            }
            for layer in inner.layers.into_iter().flatten() {
                ptrs.extend(layer.device_tables);
            }
            let refs: Vec<&_> = ptrs.iter().collect();
            cuda.free_buffers(&refs);
        } else {
            cuda.free_buffers(&[&self.scale_slab]);
        }
        cuda.destroy_side_stream(&self.copy_side);
        cuda.destroy_event(&self.copy_done);
        cuda.free_host_mapped(&self.shadow_tables);
    }
}

#[cfg(feature = "cuda")]
impl LayerRegistration {
    fn experts_count(&self) -> usize {
        self.weight_slices.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_parses_known_variants() {
        assert_eq!(CachePolicy::parse(None).unwrap(), CachePolicy::DecayedLfu);
        assert_eq!(
            CachePolicy::parse(Some("lfu")).unwrap(),
            CachePolicy::DecayedLfu
        );
        assert_eq!(CachePolicy::parse(Some("lru")).unwrap(), CachePolicy::Lru);
        assert_eq!(
            CachePolicy::parse(Some("static")).unwrap(),
            CachePolicy::Static
        );
        assert!(CachePolicy::parse(Some("bogus")).is_err());
    }

    #[test]
    fn pool_slot_math_sizes_cache_and_streaming_for_5080() {
        // 8 GiB usable VRAM, 3 MiB/expert slot, 256 experts/layer:
        let slot = align_slot(3 * 1024 * 1024);
        let budget = 8usize << 30;
        let (cache, stage) = compute_pool_slots(budget, slot, 256, 64, None).unwrap();
        assert_eq!(stage, 256);
        assert_eq!(cache + stage, budget / slot);
        assert!(cache > 2400);

        let (cache_trimmed, stage_trimmed) =
            compute_pool_slots(budget, slot, 256, 64, Some(DECODE_STAGE_SLOTS)).unwrap();
        assert_eq!(stage_trimmed, DECODE_STAGE_SLOTS);
        assert_eq!(cache_trimmed, cache + (stage - DECODE_STAGE_SLOTS));
    }

    #[test]
    fn resize_preserving_prefix_keeps_lower_hot_slots_intact() {
        let mut planner = SlotPlanner::new(CachePolicy::Lru, &[16], 4, 2);
        planner.plan_layer(0, &[0, 1, 2, 3], false).unwrap();
        assert_eq!(planner.stats().cache_occupied, 4);

        // Shrink from 4 cache slots down to 2 cache + 4 stage: slots 0..2 stay intact, 2..4 evict.
        let evicted = planner.resize_preserving_prefix(2, 4);
        assert_eq!(evicted.len(), 2);
        let keep_hit = planner.plan_layer(0, &[0, 1], false).unwrap();
        assert_eq!(keep_hit.hits, 2);
        assert!(keep_hit.assignments.iter().all(|a| !a.needs_copy));

        // Expand back up to 6 cache + 2 stage: 0..2 are still hot with zero evictions!
        let evicted_on_expand = planner.resize_preserving_prefix(6, 2);
        assert!(evicted_on_expand.is_empty());
        let expand_hit = planner.plan_layer(0, &[0, 1], false).unwrap();
        assert_eq!(expand_hit.hits, 2);
        assert!(expand_hit.assignments.iter().all(|a| !a.needs_copy));
    }

    #[test]
    fn lfu_protects_hot_experts_from_one_off_misses_and_prefill() {
        // 2 layers, 16 experts each, 4 cache slots + 4 streaming slots.
        let mut planner = SlotPlanner::new(CachePolicy::DecayedLfu, &[16, 16], 4, 4);

        // Warm 4 experts in layer 0 so all 4 cache slots are populated with freq = 3.
        for _ in 0..3 {
            let p = planner.plan_layer(0, &[0, 1, 2, 3], false).unwrap();
            assert_eq!(p.assignments.len(), 4);
        }
        assert_eq!(planner.stats().cache_occupied, 4);

        // Single-use cold decode expert 9 (freq = 1 < victim freq 3) must stream without evicting!
        let cold = planner.plan_layer(0, &[0, 9], false).unwrap();
        assert_eq!(cold.hits, 1);
        assert_eq!(cold.misses, 1);
        assert!(cold.assignments[1].slot >= 4, "expected streaming slot");
        assert_eq!(planner.stats().evictions, 0);

        // Bulk prefill sweeping experts 4..12 must also keep 0..3 intact in cache!
        let pre = planner
            .plan_layer(0, &[0, 4, 5, 6, 7], true)
            .unwrap();
        assert_eq!(pre.hits, 1);
        assert_eq!(pre.misses, 4);
        assert_eq!(planner.stats().evictions, 0);

        // Confirm 0, 1, 2, 3 are all still hits!
        let verify = planner.plan_layer(0, &[0, 1, 2, 3], false).unwrap();
        assert_eq!(verify.hits, 4);
        assert_eq!(verify.misses, 0);
        assert!(verify.assignments.iter().all(|a| !a.needs_copy));
    }

    #[test]
    fn recurring_new_expert_promotes_past_cooled_victim() {
        let mut planner = SlotPlanner::new(CachePolicy::DecayedLfu, &[8], 2, 2);
        planner.decay_interval = 4;

        // Experts 0 and 1 start at freq=2.
        planner.plan_layer(0, &[0, 1], false).unwrap();
        planner.plan_layer(0, &[0, 1], false).unwrap();
        // Advance steps past decay interval so 0 & 1 decay to freq=1 (step 4 halves -> 1).
        planner.plan_layer(0, &[0], false).unwrap(); // 0->3, step 3
        planner.plan_layer(0, &[0], false).unwrap(); // step 4 decays: 0->2, 1->0

        // Now expert 5 is accessed twice; it should evict cooled expert 1 (freq=0).
        let first = planner.plan_layer(0, &[5], false).unwrap();
        assert_eq!(first.misses, 1);
        let second = planner.plan_layer(0, &[5], false).unwrap();
        assert_eq!(second.hits, 1, "expert 5 should now be cached in HotCache");
        assert_eq!(planner.stats().evictions, 1);
    }

    #[test]
    fn active_experts_never_evict_each_other_and_deduplicate() {
        let mut planner = SlotPlanner::new(CachePolicy::Lru, &[16], 4, 4);
        let plan = planner.plan_layer(0, &[2, 5, 2, 7, 5, 9], false).unwrap();
        assert_eq!(plan.assignments.len(), 4);
        let mut slots: Vec<usize> = plan.assignments.iter().map(|a| a.slot).collect();
        slots.sort_unstable();
        slots.dedup();
        assert_eq!(slots.len(), 4, "every unique expert must get a distinct slot");
    }

    #[test]
    fn static_policy_never_evicts_after_filling() {
        let mut planner = SlotPlanner::new(CachePolicy::Static, &[8], 2, 2);
        planner.plan_layer(0, &[0, 1], false).unwrap();
        let miss = planner.plan_layer(0, &[2, 3], false).unwrap();
        assert_eq!(miss.misses, 2);
        assert!(miss.assignments.iter().all(|a| a.slot >= 2));
        assert_eq!(planner.stats().evictions, 0);
        let hit = planner.plan_layer(0, &[0, 1], false).unwrap();
        assert_eq!(hit.hits, 2);
    }

    #[test]
    fn resize_clears_slot_bindings_but_keeps_frequency_and_stats() {
        let mut planner = SlotPlanner::new(CachePolicy::DecayedLfu, &[8], 2, 2);
        planner.plan_layer(0, &[0, 1], false).unwrap();
        let before = planner.stats();
        assert_eq!(before.misses, 2);

        planner.resize(4, 4);
        assert_eq!(planner.stats().cache_slots, 4);
        assert_eq!(planner.stats().stage_slots, 4);
        assert_eq!(planner.stats().misses, 2);

        // After resize, old VRAM slots are invalid so re-accessing 0 must copy again, yet freq>0.
        let after = planner.plan_layer(0, &[0], false).unwrap();
        assert_eq!(after.misses, 1);
        assert!(after.assignments[0].needs_copy);
    }
}
