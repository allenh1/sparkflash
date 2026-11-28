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

//! The images the shared kernel stack builds, re-exported for every arm.

pub use sparkflash_kernels::images::{
    Image, block_prefill_cubin, block_routed_experts_cubin, bulk_prefill_cubin, bulk_scan_cubin,
    decode_cubin, dflash2_cubin, relative_stack_cubin, sparse_mla_cubin, token_attention_cubin,
    token_cubin, token_experts_cubin,
};

/// Whether this build carries the Qwen3.8 attention image.
#[must_use]
pub fn qwen4_attn_available() -> bool {
    Image::TokenAttention.available()
}

/// Whether this build carries the Qwen3.8 token image.
#[must_use]
pub fn qwen4_available() -> bool {
    Image::Token.available()
}

/// Whether this build carries the Qwen3.8 tensor-core prefill image.
#[must_use]
pub fn qwen4_prefill_available() -> bool {
    Image::BulkPrefill.available()
}

/// Whether this build carries the Qwen3.8 decode/token routed-expert image.
#[must_use]
pub fn qwen4_moe_available() -> bool {
    Image::TokenExperts.available()
}

/// Whether this build carries the Qwen3.8 linear-attention scan image.
#[must_use]
pub fn qwen4_scan_available() -> bool {
    Image::BulkScan.available()
}

/// Whether this build carries the DFlash 2 drafter image.
#[must_use]
pub fn dflash2_available() -> bool {
    Image::Dflash2.available()
}

/// Whether this build carries the GLM-5.3 bulk-prefill image.
#[must_use]
pub fn block_prefill_available() -> bool {
    Image::BlockPrefill.available()
}

/// Whether this build carries the GLM-5.3 sparse MLA attention image.
#[must_use]
pub fn sparse_mla_available() -> bool {
    Image::SparseMla.available()
}

/// Whether this build carries the GLM-5.3 routed-expert (MoE) image.
#[must_use]
pub fn block_routed_experts_available() -> bool {
    Image::BlockRoutedExperts.available()
}

/// Whether this build carries the GLM-5.3 decode/token image.
#[must_use]
pub fn decode_available() -> bool {
    Image::Decode.available()
}

/// Whether this build carries the relative-attention stack's image (first served by Inkling-2).
#[must_use]
pub fn relative_stack_available() -> bool {
    Image::RelativeStack.available()
}
