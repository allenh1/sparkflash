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

//! Where a checkpoint's prompt comes from (milestone 6, P0a; D173).
//!
//! `legacy_codec` is today's choice among the hand-written codecs, moved here from the CLI
//! unchanged: GLM's and ChatML's markers name themselves, and the family's registration declares
//! the rest. DeepSeek's encoder lives in its own crate, so the caller passes its opener.

use std::path::Path;
use std::sync::Arc;

use sparkflash_model::{Architecture, Dialect, PromptCodec};

/// Opens DeepSeek's encoder for a tokenizer file.
pub type DsmlOpener<'a> = &'a dyn Fn(&Path) -> Result<Arc<dyn PromptCodec>, String>;

/// Today's hand-written codec for `tokenizer`, by its markers and the family's declared dialect.
/// Dory is the caller's (D172): a declared Dory dialect is refused here.
pub fn legacy_codec(
    tokenizer: &Path,
    architecture: &Architecture,
    declared: Option<Dialect>,
    dsml: DsmlOpener<'_>,
) -> Result<(Arc<dyn PromptCodec>, Dialect), String> {
    let text = std::fs::read_to_string(tokenizer)
        .map_err(|error| format!("cannot read {}: {error}", tokenizer.display()))?;
    if text.contains(crate::glm_codec::GMASK) && text.contains(crate::glm_codec::SOP) {
        let codec =
            crate::glm_codec::GlmCodec::from_path_with_architecture(tokenizer, architecture)?;
        return Ok((Arc::new(codec), Dialect::Glm));
    }
    if declared == Some(Dialect::Inkling) {
        // The tower's geometry plans the image spans; a checkpoint without one serves text.
        let codec = crate::inkling_codec::InklingCodec::from_path_with_architecture(
            tokenizer,
            architecture,
        )
        .map_err(|error| format!("{}: {error}", tokenizer.display()))?;
        return Ok((Arc::new(codec), Dialect::Inkling));
    }
    if text.contains(crate::qwen_codec::IM_START) && text.contains(crate::qwen_codec::IM_END) {
        if declared == Some(Dialect::Dory) {
            return Err(format!(
                "{}: Dory builds its own codec (D172); the shared codec choice does not serve it",
                tokenizer.display()
            ));
        }
        // Qwen4's release renders its turns in segments, not through Qwen3.8's template: the
        // family's registration says which protocol the checkpoint was trained on.
        if declared == Some(Dialect::Qwen4) {
            let codec = crate::qwen_codec::QwenCodec::qwen4_from_path_with_architecture(
                tokenizer,
                architecture,
            )?;
            return Ok((Arc::new(codec), Dialect::Qwen4));
        }
        let codec =
            crate::qwen_codec::QwenCodec::from_path_with_architecture(tokenizer, architecture)?;
        return Ok((Arc::new(codec), Dialect::Qwen));
    }
    if declared == Some(Dialect::Deepseek) {
        return Ok((dsml(tokenizer)?, Dialect::Deepseek));
    }
    Err(unnamed_tokenizer(tokenizer, &architecture.family))
}

fn unnamed_tokenizer(tokenizer: &Path, family: &str) -> String {
    format!(
        "{} is not a tokenizer this path can name: it carries neither GLM's [gMASK]/<sop> nor ChatML's <|im_start|>/<|im_end|> markers, and the checkpoint family is {:?}. Pass --tokenizer FILE naming a supported tokenizer.json; the raw byte codec is no longer a silent fallback",
        tokenizer.display(),
        family
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn architecture(family: &str) -> Architecture {
        let mut architecture = Architecture::from_value(&serde_json::json!({
            "model_type": "llama",
            "vocab_size": 16,
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "eos_token_id": 1
        }))
        .expect("a tiny llama config");
        architecture.family = family.to_string();
        architecture
    }

    fn tokenizer_file(dir: &Path, markers: &[&str]) -> std::path::PathBuf {
        let added: Vec<_> = markers
            .iter()
            .enumerate()
            .map(|(id, content)| {
                serde_json::json!({"id": id, "content": content, "special": true,
                "single_word": false, "lstrip": false, "rstrip": false, "normalized": false})
            })
            .collect();
        let path = dir.join("tokenizer.json");
        std::fs::write(
            &path,
            serde_json::json!({"added_tokens": added, "model": {"type": "WordLevel",
            "vocab": {"a": 9}, "unk_token": "a"}})
            .to_string(),
        )
        .expect("write tokenizer");
        path
    }

    #[test]
    fn an_unnamed_tokenizer_is_refused_with_todays_text() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = tokenizer_file(dir.path(), &["<s>"]);
        let error = legacy_codec(&path, &architecture("llama"), None, &|_| unreachable!())
            .err()
            .expect("refused");
        assert_eq!(error, unnamed_tokenizer(&path, "llama"));
        assert!(
            error.contains("neither GLM's [gMASK]/<sop> nor ChatML's"),
            "{error}"
        );
    }

    #[test]
    fn a_declared_deepseek_dialect_calls_the_dsml_opener() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = tokenizer_file(dir.path(), &["<s>"]);
        let called = Cell::new(false);
        let opener = |_: &Path| -> Result<Arc<dyn PromptCodec>, String> {
            called.set(true);
            Err("opened".to_string())
        };
        let error = legacy_codec(
            &path,
            &architecture("deepseek_v4"),
            Some(Dialect::Deepseek),
            &opener,
        )
        .err()
        .expect("the stub refuses");
        assert!(called.get());
        assert_eq!(error, "opened");
    }

    #[test]
    fn glm_markers_win_over_a_declared_dialect() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = tokenizer_file(
            dir.path(),
            &[crate::glm_codec::GMASK, crate::glm_codec::SOP],
        );
        // The toy tokenizer is no GLM tokenizer, so the GLM codec refuses it: the opener is never
        // asked.
        let result = legacy_codec(
            &path,
            &architecture("glm"),
            Some(Dialect::Deepseek),
            &|_| unreachable!("GLM's markers name the codec"),
        );
        assert!(result.is_err());
    }

    #[test]
    fn dory_is_refused_here() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = tokenizer_file(
            dir.path(),
            &[crate::qwen_codec::IM_START, crate::qwen_codec::IM_END],
        );
        let error = legacy_codec(
            &path,
            &architecture("dory"),
            Some(Dialect::Dory),
            &|_| unreachable!(),
        )
        .err()
        .expect("refused");
        assert!(error.contains("D172"), "{error}");
    }
}
