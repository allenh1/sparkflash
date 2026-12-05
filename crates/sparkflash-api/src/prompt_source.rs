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

use std::path::{Path, PathBuf};
use std::sync::Arc;

use sha2::{Digest, Sha256};
use sparkflash_model::chat_files::{ChatTemplates, TokenizerConfig};
use sparkflash_model::layout::Layout;
use sparkflash_model::{Architecture, Dialect, PromptCodec};

use crate::chat_template::Clock;
use crate::dialect::DialectEntry;
use crate::template_codec::{TemplateCodec, TemplateOptions};

/// Where a served prompt comes from, for the boot line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Origin {
    /// The checkpoint's own chat template.
    Template {
        file: PathBuf,
        sha256: String,
        variables: Vec<String>,
    },
    /// A built-in format the layout names.
    Dialect { name: String, layout: String },
    /// Today's hand-written codec (transitional).
    Legacy { dialect: Dialect, why: String },
}

impl Origin {
    /// One line naming the prompt's source.
    #[must_use]
    pub fn boot_line(&self) -> String {
        match self {
            Self::Template {
                file,
                sha256,
                variables,
            } => format!(
                "prompt from {} (sha256 {}, reads: {})",
                file.file_name().map_or_else(
                    || file.display().to_string(),
                    |name| name.to_string_lossy().into_owned()
                ),
                &sha256[..12.min(sha256.len())],
                if variables.is_empty() {
                    "-".to_string()
                } else {
                    variables.join(", ")
                }
            ),
            Self::Dialect { name, layout } => {
                format!(
                    "prompt from the {name} format (layout {layout}; the checkpoint ships no chat template)"
                )
            }
            Self::Legacy { dialect, why } => {
                format!("prompt from today's {dialect:?} codec ({why})")
            }
        }
    }
}

/// A served model's prompt codec and where it came from.
pub struct PromptSource {
    pub codec: Arc<dyn PromptCodec>,
    pub origin: Origin,
    /// The reply side's dialect, still today's until the reply layer reads the layout (T1).
    pub dialect: Dialect,
}

/// What [open] reads besides the checkpoint.
pub struct SourceInputs<'a> {
    pub directory: &'a Path,
    pub tokenizer: &'a Path,
    pub architecture: &'a Architecture,
    /// The layout that describes the checkpoint, if any.
    pub layout: Option<&'a Layout>,
    /// The built-in formats a layout may name.
    pub dialects: &'a [DialectEntry],
}

/// The reasoning block's spelling a template's thinking is closed with, when the tokenizer
/// holds both as single tokens. Transitional until the reply layer states it (T3).
const THINK: (&str, &str) = ("<think>", "</think>");

/// Opens a checkpoint's prompt (D173): a layout stating `source = "legacy"` (or no layout, or
/// a layout without a `[prompt]` section, until the dense switch) keeps today's codec; otherwise
/// a template the checkpoint ships builds the prompt, unless the layout ignores it for its
/// dialect; otherwise the layout's dialect; otherwise the checkpoint is refused.
///
/// `legacy` builds today's codec; the reply side's dialect and the image front end still come
/// from it (transitional).
pub fn open(
    inputs: &SourceInputs<'_>,
    legacy: impl FnOnce() -> Result<(Arc<dyn PromptCodec>, Dialect), String>,
) -> Result<PromptSource, String> {
    let prompt = inputs.layout.and_then(|layout| layout.prompt.as_ref());
    let Some(prompt) = prompt.filter(|prompt| !prompt.legacy) else {
        let why = match inputs.layout {
            None => "no layout describes this checkpoint".to_string(),
            Some(layout) if layout.prompt.is_none() => {
                format!("layout {} has no [prompt] section", layout.id)
            }
            Some(layout) => format!("layout {} states source = \"legacy\"", layout.id),
        };
        let (codec, dialect) = legacy()?;
        return Ok(PromptSource {
            codec,
            origin: Origin::Legacy { dialect, why },
            dialect,
        });
    };
    let layout = inputs.layout.expect("a prompt section comes from a layout");
    let (legacy_codec, dialect) = legacy()?;
    let templates =
        ChatTemplates::from_checkpoint_dir(inputs.directory).map_err(|error| error.to_string())?;
    if let Some(templates) = templates.filter(|_| prompt.ignore_template.is_none()) {
        let config = TokenizerConfig::from_checkpoint_dir(inputs.directory)
            .map_err(|error| error.to_string())?;
        let tokenizer = tokenizers::Tokenizer::from_file(inputs.tokenizer)
            .map_err(|error| format!("{}: {error}", inputs.tokenizer.display()))?;
        let delimiters = (tokenizer.token_to_id(THINK.0).is_some()
            && tokenizer.token_to_id(THINK.1).is_some())
        .then(|| (THINK.0.to_string(), THINK.1.to_string()));
        let options = TemplateOptions {
            clock: Clock::System,
            vision: legacy_codec.vision_codec(),
            delimiters,
            keep_specials: dialect == Dialect::Inkling,
            thinking_switch: prompt.thinking.clone(),
            efforts: prompt.effort.clone(),
        };
        let file = templates.file.clone();
        let sha256 = format!(
            "{:x}",
            Sha256::digest(
                std::fs::read(&file).map_err(|error| format!("{}: {error}", file.display()))?
            )
        );
        let codec = TemplateCodec::from_parts(templates, config, tokenizer, options)?;
        codec.check_layout(&layout.id, prompt)?;
        let origin = Origin::Template {
            file,
            sha256,
            variables: codec.variables(),
        };
        return Ok(PromptSource {
            codec: Arc::new(codec),
            origin,
            dialect,
        });
    }
    match &prompt.dialect {
        Some(name) => {
            let entry = inputs.dialects.iter().find(|entry| entry.name == name).ok_or_else(|| {
                format!(
                    "layout {} names the prompt format {name:?}, which is not one of the registered formats: {}",
                    layout.id,
                    inputs.dialects.iter().map(|entry| entry.name).collect::<Vec<_>>().join(", ")
                )
            })?;
            let named = prompt
                .thinking
                .iter()
                .chain(prompt.effort.iter().map(|effort| &effort.variable));
            for variable in named {
                if !entry.variables.contains(&variable.as_str()) {
                    return Err(format!(
                        "layout {} says the prompt format {name:?} reads `{variable}`; it reads only: {}",
                        layout.id,
                        entry.variables.join(", ")
                    ));
                }
            }
            let codec = (entry.open)(inputs.tokenizer, inputs.architecture)?;
            Ok(PromptSource {
                codec,
                origin: Origin::Dialect {
                    name: name.clone(),
                    layout: layout.id.clone(),
                },
                dialect,
            })
        }
        None => Err(format!(
            "{} ships no chat template (searched {}) and its layout {} names no [prompt] dialect",
            inputs.directory.display(),
            sparkflash_model::chat_files::TEMPLATE_FILES.join(", "),
            layout.id
        )),
    }
}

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

    struct Stub(&'static str);

    impl PromptCodec for Stub {
        fn encode_chat(
            &self,
            _: &serde_json::Value,
        ) -> Result<Vec<u32>, sparkflash_model::PromptError> {
            Ok(vec![])
        }
        fn encode_text(&self, _: &str, _: bool) -> Result<Vec<u32>, sparkflash_model::PromptError> {
            Ok(vec![])
        }
        fn decode(&self, _: &[u32]) -> Option<String> {
            Some(self.0.to_string())
        }
        fn token_str(&self, _: u32) -> Option<String> {
            None
        }
    }

    fn open_stub(_: &Path, _: &Architecture) -> Result<Arc<dyn PromptCodec>, String> {
        Ok(Arc::new(Stub("dialect")))
    }

    const STUB_DIALECT: DialectEntry = DialectEntry {
        name: "stub-format",
        variables: &[],
        open: open_stub,
    };

    fn legacy() -> Result<(Arc<dyn PromptCodec>, Dialect), String> {
        Ok((Arc::new(Stub("legacy")), Dialect::Qwen))
    }

    fn layout(prompt: &str) -> Layout {
        Layout::parse(
            "toy.toml",
            &format!("schema = 1\nid = \"toy\"\n[match]\nmodel_types = [\"llama\"]\n{prompt}"),
        )
        .expect("a toy layout")
    }

    /// A checkpoint directory with a word-level tokenizer and, when given, a template.
    fn checkpoint(template: Option<&str>) -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut vocab = std::collections::HashMap::new();
        for (id, word) in ["[UNK]", "hi", "PROBE"].iter().enumerate() {
            vocab.insert((*word).to_string(), id as u32);
        }
        let model = tokenizers::models::wordlevel::WordLevel::builder()
            .vocab(vocab.into_iter().collect())
            .unk_token("[UNK]".into())
            .build()
            .expect("a word-level model");
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::whitespace::WhitespaceSplit,
        ));
        tokenizer
            .save(dir.path().join("tokenizer.json"), false)
            .expect("save tokenizer");
        if let Some(template) = template {
            std::fs::write(dir.path().join("chat_template.jinja"), template).expect("template");
        }
        dir
    }

    fn open_with(dir: &Path, layout: Option<&Layout>) -> Result<PromptSource, String> {
        let architecture = architecture("llama");
        let tokenizer = dir.join("tokenizer.json");
        let inputs = SourceInputs {
            directory: dir,
            tokenizer: &tokenizer,
            architecture: &architecture,
            layout,
            dialects: &[STUB_DIALECT],
        };
        open(&inputs, legacy)
    }

    const TEMPLATE: &str = "{% for m in messages %}{{ m.content }} {% endfor %}";

    #[test]
    fn a_shipped_template_wins_over_a_layout_dialect() {
        let dir = checkpoint(Some(TEMPLATE));
        let source = open_with(
            dir.path(),
            Some(&layout("[prompt]\ndialect = \"stub-format\"\n")),
        )
        .expect("opens");
        assert!(
            matches!(source.origin, Origin::Template { .. }),
            "{:?}",
            source.origin
        );
        assert!(
            source
                .origin
                .boot_line()
                .starts_with("prompt from chat_template.jinja (sha256 ")
        );
        assert_eq!(
            source.dialect,
            Dialect::Qwen,
            "the reply side keeps today's dialect"
        );
    }

    #[test]
    fn ignore_template_keeps_the_dialect() {
        let dir = checkpoint(Some(TEMPLATE));
        let source = open_with(
            dir.path(),
            Some(&layout(
                "[prompt]\ndialect = \"stub-format\"\nignore_template = \"why\"\n",
            )),
        )
        .expect("opens");
        assert_eq!(source.codec.decode(&[]).as_deref(), Some("dialect"));
    }

    #[test]
    fn no_template_uses_the_layout_dialect() {
        let dir = checkpoint(None);
        let source = open_with(
            dir.path(),
            Some(&layout("[prompt]\ndialect = \"stub-format\"\n")),
        )
        .expect("opens");
        assert_eq!(source.codec.decode(&[]).as_deref(), Some("dialect"));
        assert!(
            source
                .origin
                .boot_line()
                .contains("stub-format format (layout toy")
        );
    }

    #[test]
    fn no_template_and_no_dialect_is_refused_naming_the_files_searched() {
        let dir = checkpoint(None);
        let error = open_with(dir.path(), Some(&layout("[prompt]\n")))
            .err()
            .expect("refused");
        assert!(
            error.contains("chat_template.jinja, chat_template.json, tokenizer_config.json"),
            "{error}"
        );
        assert!(error.contains("names no [prompt] dialect"), "{error}");
    }

    #[test]
    fn an_unregistered_dialect_is_refused_naming_the_registered_ones() {
        let dir = checkpoint(None);
        let error = open_with(dir.path(), Some(&layout("[prompt]\ndialect = \"other\"\n")))
            .err()
            .expect("refused");
        assert!(error.contains("\"other\""), "{error}");
        assert!(error.contains("stub-format"), "{error}");
    }

    const EFFORT_TEMPLATE: &str = "{% if reasoning_effort == 'high' %}H {% endif %}\
        {% for m in messages %}{{ m.content }} {% endfor %}";

    #[test]
    fn a_layout_variable_the_template_never_reads_is_refused_at_load() {
        let dir = checkpoint(Some(EFFORT_TEMPLATE));
        let error = open_with(
            dir.path(),
            Some(&layout("[prompt]\nthinking = \"enable_thinking\"\n")),
        )
        .err()
        .expect("refused");
        assert!(
            error.contains("layout toy says the template reads `enable_thinking`"),
            "{error}"
        );
        assert!(error.contains("never reads it"), "{error}");
    }

    #[test]
    fn an_effort_name_absent_from_the_template_text_is_refused_at_load() {
        let dir = checkpoint(Some(EFFORT_TEMPLATE));
        let effort = |names: &str| {
            layout(&format!(
                "[prompt]\n[prompt.effort]\nvariable = \"reasoning_effort\"\nnames = {names}\n"
            ))
        };
        open_with(dir.path(), Some(&effort("[\"high\"]"))).expect("high is spelled");
        let error = open_with(dir.path(), Some(&effort("[\"high\", \"max\"]")))
            .err()
            .expect("refused");
        assert!(error.contains("lists the effort \"max\""), "{error}");
    }

    #[test]
    fn a_dialect_variable_outside_the_dialects_list_is_refused() {
        let dir = checkpoint(None);
        let error = open_with(
            dir.path(),
            Some(&layout(
                "[prompt]\ndialect = \"stub-format\"\nthinking = \"enable_thinking\"\n",
            )),
        )
        .err()
        .expect("refused");
        assert!(
            error.contains("the prompt format \"stub-format\" reads `enable_thinking`"),
            "{error}"
        );
    }

    #[test]
    fn controls_carry_the_template_variables() {
        let dir = checkpoint(Some(EFFORT_TEMPLATE));
        let source = open_with(
            dir.path(),
            Some(&layout(
                "[prompt]\n[prompt.effort]\nvariable = \"reasoning_effort\"\nnames = [\"high\"]\n",
            )),
        )
        .expect("opens");
        let controls = source.codec.controls().expect("a template has controls");
        assert!(controls.variables.contains("reasoning_effort"));
        assert!(controls.variables.contains("messages"));
        assert_eq!(controls.thinking_switch, None);
        assert_eq!(
            controls.efforts.as_ref().map(|effort| effort.names.clone()),
            Some(vec!["high".to_string()])
        );
        assert!(!controls.can_close, "no switch and no reasoning delimiters");
    }

    #[test]
    fn source_legacy_and_no_layout_keep_todays_codec_and_say_so() {
        let dir = checkpoint(Some(TEMPLATE));
        for (layout, why) in [
            (
                Some(layout("[prompt]\nsource = \"legacy\"\n")),
                "states source = \"legacy\"",
            ),
            (Some(layout("")), "has no [prompt] section"),
            (None, "no layout describes this checkpoint"),
        ] {
            let source = open_with(dir.path(), layout.as_ref()).expect("opens");
            assert_eq!(source.codec.decode(&[]).as_deref(), Some("legacy"));
            assert!(
                source.origin.boot_line().contains(why),
                "{}",
                source.origin.boot_line()
            );
        }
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
