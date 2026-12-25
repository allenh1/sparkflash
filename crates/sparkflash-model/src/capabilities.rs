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

//! What a model/engine can serve.
//!
//! This type lives with the model contract rather than the HTTP layer because both a model
//! descriptor and an engine report one. The HTTP layer re-exports it, so existing callers keep
//! using `sparkflash_api::engine::Capabilities`.

/// What an engine can serve beyond plain text.
///
/// Every field defaults to `false`: a channel an engine has not declared is treated as absent,
/// so `GET /v1/models` can never advertise a capability by omission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Capabilities {
    /// Whether the engine can emit tool calls.
    pub tools: bool,
    /// Whether the engine produces a reasoning channel.
    pub thinking: bool,
    /// Whether the engine honours a caller's `reasoning_effort`.
    pub reasoning_effort: bool,
    /// Whether the engine turns prepared images into visual tokens.
    pub vision: bool,
    /// Whether the engine enforces a JSON Schema on the decoder, so `response_format` is a
    /// guarantee rather than an instruction.
    pub constrained: bool,
    /// Whether the engine's generation loop can feed caller-supplied tokens instead of its own
    /// choice (teacher forcing, `forced_tokens`), which is how a numerics comparison scores a
    /// served configuration against a frozen reference sequence (docs/NUMERICS.md §4). A property
    /// of the serving driver, not the model: the driver that implements it declares it.
    pub forced_decoding: bool,
    /// Whether the engine applies `min_p` (the shared Gumbel cut, in vLLM v1's order, D193). An
    /// engine without it refuses a request's `min_p` above zero and a checkpoint's stated one.
    pub min_p: bool,
}

impl Capabilities {
    /// Every text channel a model renders, declared; vision stays opt-in because it depends on the
    /// tower being loaded by the engine. Constrained decoding is the engine's to declare, and
    /// forced decoding the serving driver's: the host driver and the TP drivers add it.
    pub const ALL: Self = Self {
        tools: true,
        thinking: true,
        reasoning_effort: true,
        vision: false,
        constrained: false,
        forced_decoding: false,
        min_p: false,
    };

    /// The same text channels plus vision.
    pub const ALL_WITH_VISION: Self = Self {
        vision: true,
        ..Self::ALL
    };
}
