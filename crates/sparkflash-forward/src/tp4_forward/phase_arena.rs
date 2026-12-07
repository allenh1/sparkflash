//! Persistent single-allocation dual-ended VRAM phase arena for single-stream inference.
//!
//! Reserves a single large VRAM block once after setup and partitions it from both ends:
//! - **Bottom (`0..bottom_bytes`)**: persistent `ExpertCache` slots, whose base pointer never
//!   moves so lower hot slots `0..keep_cache` stay resident across `Prefill <-> Decode`.
//! - **Top (`bytes - top_bytes..bytes`)**: phase-transient scratch/weights (`PackedSet` during
//!   Decode; `BF16` dense slab, bulk prefill `RowsState`, and optional `Vision` during Prefill),
//!   reclaimed atomically with zero `cuMemAlloc`/`cuMemFree` churn via [`VramPhaseArena::reset_top`].

#[cfg(feature = "cuda")]
use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr};

pub(super) const ARENA_ALIGN: usize = 256;

#[inline]
pub(super) const fn align_up(bytes: usize) -> usize {
    let rem = bytes % ARENA_ALIGN;
    if rem == 0 {
        bytes
    } else {
        bytes + (ARENA_ALIGN - rem)
    }
}

#[inline]
pub(super) const fn align_down(bytes: usize) -> usize {
    bytes - (bytes % ARENA_ALIGN)
}

#[derive(Debug)]
pub(super) struct VramPhaseArena {
    base: u64,
    bytes: usize,
    bottom_bytes: usize,
    top_bytes: usize,
    owns_allocation: bool,
}

impl VramPhaseArena {
    /// Wraps an already-reserved `[base .. base + bytes)` device region without taking CUDA
    /// ownership (used by unit tests or external allocators).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn from_raw(base: u64, bytes: usize) -> Self {
        Self {
            base,
            bytes: align_down(bytes),
            bottom_bytes: 0,
            top_bytes: 0,
            owns_allocation: false,
        }
    }

    /// Reserves one persistent VRAM arena sized `free - reserve_bytes` via a single `cuMemAlloc`.
    #[cfg(feature = "cuda")]
    pub(super) fn reserve_remaining(cuda: &Cuda, reserve_bytes: usize) -> Result<Self, String> {
        let (free, total) = cuda.mem_info()?;
        let usable = align_down(free.saturating_sub(reserve_bytes));
        if usable == 0 {
            return Err(format!(
                "phase-arena: insufficient free VRAM ({:.2} / {:.2} MiB free, {:.2} MiB reserved)",
                free as f64 / (1024.0 * 1024.0),
                total as f64 / (1024.0 * 1024.0),
                reserve_bytes as f64 / (1024.0 * 1024.0),
            ));
        }
        let ptr = cuda.alloc(usable, &mut 0)?;
        eprintln!(
            "phase-arena: reserved {:.2} MiB persistent VRAM slab (free before {:.2} / {:.2} MiB, \
             headroom {:.2} MiB)",
            usable as f64 / (1024.0 * 1024.0),
            free as f64 / (1024.0 * 1024.0),
            total as f64 / (1024.0 * 1024.0),
            reserve_bytes as f64 / (1024.0 * 1024.0),
        );
        Ok(Self {
            base: ptr.0,
            bytes: usable,
            bottom_bytes: 0,
            top_bytes: 0,
            owns_allocation: true,
        })
    }

    #[cfg(feature = "cuda")]
    pub(super) fn base_ptr(&self) -> Deviceptr {
        Deviceptr(self.base)
    }

    #[allow(dead_code)]
    pub(super) fn total_bytes(&self) -> usize {
        self.bytes
    }

    pub(super) fn top_bytes(&self) -> usize {
        self.top_bytes
    }

    pub(super) fn free_bytes(&self) -> usize {
        self.bytes.saturating_sub(self.bottom_bytes + self.top_bytes)
    }

    /// Maximum bottom byte span available without colliding with `planned_top_bytes` at the top.
    pub(super) fn available_bottom_with_top(&self, planned_top_bytes: usize) -> usize {
        self.bytes.saturating_sub(align_up(planned_top_bytes))
    }

    /// Adjusts the active bottom region (`0..bytes`) in place while preserving the fixed base
    /// pointer and any prefix slots within `[0..bytes.min(old_bottom_bytes))`.
    pub(super) fn set_bottom_bytes(&mut self, bytes: usize) -> Result<u64, String> {
        let aligned = align_up(bytes);
        if aligned + self.top_bytes > self.bytes {
            return Err(format!(
                "phase-arena: bottom request {:.2} MiB collides with {:.2} MiB top allocations \
                 (arena {:.2} MiB)",
                aligned as f64 / (1024.0 * 1024.0),
                self.top_bytes as f64 / (1024.0 * 1024.0),
                self.bytes as f64 / (1024.0 * 1024.0),
            ));
        }
        self.bottom_bytes = aligned;
        Ok(self.base)
    }

    /// Sub-allocates `bytes` downward from the top end of the arena (`256`-byte aligned).
    pub(super) fn alloc_top(&mut self, bytes: usize) -> Result<u64, String> {
        let need = align_up(bytes.max(4));
        if self.bottom_bytes + self.top_bytes + need > self.bytes {
            return Err(format!(
                "phase-arena: top request {:.2} MiB exceeds {:.2} MiB free gap \
                 (bottom {:.2} MiB, top {:.2} MiB, total {:.2} MiB)",
                need as f64 / (1024.0 * 1024.0),
                self.free_bytes() as f64 / (1024.0 * 1024.0),
                self.bottom_bytes as f64 / (1024.0 * 1024.0),
                self.top_bytes as f64 / (1024.0 * 1024.0),
                self.bytes as f64 / (1024.0 * 1024.0),
            ));
        }
        self.top_bytes += need;
        Ok(self.base + (self.bytes - self.top_bytes) as u64)
    }

    /// Reclaims all top allocations in O(1) without touching `bottom_bytes`.
    pub(super) fn reset_top(&mut self) {
        self.top_bytes = 0;
    }

    /// Restores `top_bytes` back to an earlier checkpoint `saved_top_bytes` (`<= self.top_bytes`)
    /// if a batched top allocation failed partway through.
    pub(super) fn rollback_top(&mut self, saved_top_bytes: usize) {
        self.top_bytes = saved_top_bytes.min(self.top_bytes);
    }

    #[cfg(feature = "cuda")]
    pub(super) fn release(self, cuda: &Cuda) {
        if self.owns_allocation && self.base != 0 {
            cuda.free_buffers(&[&Deviceptr(self.base)]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bottom_and_top_do_not_overlap_and_align() {
        let mut arena = VramPhaseArena::from_raw(0x1000_0000, 1024 * 1024 + 17);
        assert_eq!(arena.total_bytes(), 1024 * 1024);

        let bottom = arena.set_bottom_bytes(600 * 1024).unwrap();
        assert_eq!(bottom, 0x1000_0000);

        let t1 = arena.alloc_top(1000).unwrap();
        assert_eq!(t1 % ARENA_ALIGN as u64, 0);
        let t2 = arena.alloc_top(200 * 1024).unwrap();
        assert_eq!(t2 % ARENA_ALIGN as u64, 0);
        assert!(t2 + 200 * 1024 <= t1);
        assert!(t2 >= 0x1000_0000 + 600 * 1024);

        // Overflow rejected cleanly without mutating state.
        let prev_free = arena.free_bytes();
        assert!(arena.alloc_top(300 * 1024).is_err());
        assert_eq!(arena.free_bytes(), prev_free);

        // Reclaim top and verify bottom stays intact while space returns.
        arena.reset_top();
        assert_eq!(arena.free_bytes(), 1024 * 1024 - align_up(600 * 1024));
    }
}
