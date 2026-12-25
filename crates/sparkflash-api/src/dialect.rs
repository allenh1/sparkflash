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

//! The built-in prompt formats a layout can name for a checkpoint that ships no chat template
//! (milestone 6, P1d; D173). Each is today's code for that format, registered by name; the
//! variables are the request controls it reads.

use std::path::Path;
use std::sync::Arc;

use sparkflash_model::{Architecture, PromptCodec};

/// Opens a format's codec over a tokenizer file.
pub type DialectOpener = fn(&Path, &Architecture) -> Result<Arc<dyn PromptCodec>, String>;

/// A built-in prompt format.
#[derive(Clone, Copy)]
pub struct DialectEntry {
    /// The name a layout's `[prompt] dialect` states.
    pub name: &'static str,
    /// The request controls the format reads.
    pub variables: &'static [&'static str],
    pub open: DialectOpener,
}

impl std::fmt::Debug for DialectEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DialectEntry")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

fn open_chatml_segments(
    tokenizer: &Path,
    architecture: &Architecture,
) -> Result<Arc<dyn PromptCodec>, String> {
    Ok(Arc::new(
        crate::qwen_codec::QwenCodec::qwen4_from_path_with_architecture(tokenizer, architecture)?,
    ))
}

/// ChatML turns under the segment protocol (crate::chatml_segments): a reasoning-effort system
/// turn, `tool` turns, and data tokenized apart from the control tokens.
pub const CHATML_SEGMENTS: DialectEntry = DialectEntry {
    name: "chatml-segments",
    variables: &[
        "reasoning_effort",
        "enable_thinking",
        "thinking",
        "preserve_thinking",
        "add_generation_prompt",
    ],
    open: open_chatml_segments,
};

/// The formats this crate registers. DeepSeek's `dsml` lives in its model crate; the serve path
/// adds it.
pub const API_DIALECTS: &[DialectEntry] = &[CHATML_SEGMENTS];
