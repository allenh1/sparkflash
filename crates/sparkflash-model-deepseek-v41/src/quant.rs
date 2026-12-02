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

//! Scalar and block decoders, re-exported from the generic weights crate, and the host
//! reference's one parity switch over them ([set_wide_types]).

use std::sync::atomic::{AtomicBool, Ordering};

pub use sparkflash_weights::quant::*;

/// Whether [bf16_round] keeps its value (the wide type map); off unless a parity capture asks.
static WIDE_TYPES: AtomicBool = AtomicBool::new(false);

/// The host reference's wide-type parity mode (doc 08 rule 2, "the types' share is measured
/// alone"): on, every value this crate would narrow to BF16 stays f32, which is the deleted GLM
/// crate's type map (f32 throughout), while the dynamic FP8 activation quantiser and every other
/// step run as stated. It is process-wide and only `dump-host-logits --types wide` sets it; a rank
/// never does, and nothing in a serve reads it as on.
pub fn set_wide_types(on: bool) {
    WIDE_TYPES.store(on, Ordering::Relaxed);
}

/// Whether the wide-type parity mode is on ([set_wide_types]), for a body in another crate that
/// rounds with its own [sparkflash_weights::quant::bf16_round].
#[must_use]
pub fn wide_types() -> bool {
    WIDE_TYPES.load(Ordering::Relaxed)
}

/// Rounds an f32 to the nearest BF16 value, ties to even, as a bf16 tensor assignment does; the
/// value itself under [set_wide_types].
#[must_use]
pub fn bf16_round(value: f32) -> f32 {
    if WIDE_TYPES.load(Ordering::Relaxed) {
        value
    } else {
        sparkflash_weights::quant::bf16_round(value)
    }
}
