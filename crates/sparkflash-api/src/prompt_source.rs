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

//! Where a checkpoint's prompt comes from (D173, doc 11 P6): the chat template the checkpoint
//! ships, or the built-in format its layout names, or a refusal. The hand-written codecs that
//! were chosen from a tokenizer's markers or a family's registration are gone; a template's image
//! span gives the image front end its ids (V1f), and the reply format the template writes says
//! whether a decode keeps special tokens.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use sha2::{Digest, Sha256};
use sparkflash_model::chat_files::{ChatTemplates, TokenizerConfig};
use sparkflash_model::image_processor::{ImageProcessor, SpanShape};
use sparkflash_model::layout::{Layout, LayoutPrompt};
use sparkflash_model::{Architecture, PromptCodec};
use sparkflash_vision::front_end::{FrontEndLimits, ImageFrontEnd};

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
    /// A built-in format the layout names: the checkpoint ships no template, or the layout says
    /// why the one it ships is not used.
    Dialect {
        name: String,
        layout: String,
        ignored_template: Option<String>,
    },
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
            Self::Dialect {
                name,
                layout,
                ignored_template: None,
            } => format!(
                "prompt from the {name} format (layout {layout}; the checkpoint ships no chat template)"
            ),
            Self::Dialect {
                name,
                layout,
                ignored_template: Some(why),
            } => format!(
                "prompt from the {name} format (layout {layout} ignores the shipped chat template: {why})"
            ),
        }
    }
}

/// A served model's prompt codec and where it came from.
pub struct PromptSource {
    pub codec: Arc<dyn PromptCodec>,
    pub origin: Origin,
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
/// holds both as single tokens.
const THINK: (&str, &str) = (
    sparkflash_model::prompt::THINK_OPEN,
    sparkflash_model::prompt::THINK_CLOSE,
);

/// Opens a checkpoint's prompt (D173, doc 11 P6): the template the checkpoint ships builds it,
/// unless its layout ignores the template for a named format; otherwise the layout's named
/// format; otherwise the checkpoint is refused, naming the files searched. A checkpoint no
/// layout describes is read by the same rule: its own template, or a refusal. No hand-written
/// codec is chosen from the tokenizer's markers or the family's name.
///
/// # Errors
/// The template or its tokenizer does not read, the layout's facts disagree with the template,
/// the image front end does not resolve, or nothing builds the prompt.
pub fn open(inputs: &SourceInputs<'_>) -> Result<PromptSource, String> {
    let prompt = inputs.layout.and_then(|layout| layout.prompt.as_ref());
    let templates =
        ChatTemplates::from_checkpoint_dir(inputs.directory).map_err(|error| error.to_string())?;
    let named = prompt.and_then(|prompt| prompt.dialect.as_ref());
    let shipped = templates.is_some();
    if let Some(templates) =
        templates.filter(|_| prompt.is_none_or(|prompt| prompt.ignore_template.is_none()))
    {
        return template_source(inputs, templates, prompt);
    }
    let layout_id = inputs.layout.map_or("-", |layout| layout.id.as_str());
    let Some(name) = named else {
        return Err(match inputs.layout {
            Some(layout) => format!(
                "{} ships no chat template (searched {}) and its layout {} names no [prompt] dialect",
                inputs.directory.display(),
                sparkflash_model::chat_files::TEMPLATE_FILES.join(", "),
                layout.id
            ),
            None => format!(
                "{} ships no chat template (searched {}) and no layout describes it to name a \
                 prompt format",
                inputs.directory.display(),
                sparkflash_model::chat_files::TEMPLATE_FILES.join(", ")
            ),
        });
    };
    let prompt = prompt.expect("a named format comes from a [prompt] section");
    let entry = inputs.dialects.iter().find(|entry| entry.name == name).ok_or_else(|| {
        format!(
            "layout {layout_id} names the prompt format {name:?}, which is not one of the registered formats: {}",
            inputs.dialects.iter().map(|entry| entry.name).collect::<Vec<_>>().join(", ")
        )
    })?;
    let variables = prompt
        .thinking
        .iter()
        .chain(prompt.effort.iter().map(|effort| &effort.variable));
    for variable in variables {
        if !entry.variables.contains(&variable.as_str()) {
            return Err(format!(
                "layout {layout_id} says the prompt format {name:?} reads `{variable}`; it reads only: {}",
                entry.variables.join(", ")
            ));
        }
    }
    let codec = (entry.open)(inputs.tokenizer, inputs.architecture)?;
    Ok(PromptSource {
        codec,
        origin: Origin::Dialect {
            name: name.clone(),
            layout: layout_id.to_owned(),
            ignored_template: prompt.ignore_template.clone().filter(|_| shipped),
        },
    })
}

/// The checkpoint's own template as its prompt: the template's image span gives the front end
/// its placeholder and delimiters (V1f), and the reply format it writes says whether a decode
/// keeps special tokens.
fn template_source(
    inputs: &SourceInputs<'_>,
    templates: ChatTemplates,
    prompt: Option<&LayoutPrompt>,
) -> Result<PromptSource, String> {
    let config = TokenizerConfig::from_checkpoint_dir(inputs.directory)
        .map_err(|error| error.to_string())?;
    let tokenizer = tokenizers::Tokenizer::from_file(inputs.tokenizer)
        .map_err(|error| format!("{}: {error}", inputs.tokenizer.display()))?;
    let delimiters = (tokenizer.token_to_id(THINK.0).is_some()
        && tokenizer.token_to_id(THINK.1).is_some())
    .then(|| (THINK.0.to_string(), THINK.1.to_string()));
    let options = TemplateOptions {
        clock: Clock::System,
        vision: None,
        delimiters,
        keep_specials: false,
        thinking_switch: prompt.and_then(|prompt| prompt.thinking.clone()),
        efforts: prompt.and_then(|prompt| prompt.effort.clone()),
    };
    let file = templates.file.clone();
    let sha256 = format!(
        "{:x}",
        Sha256::digest(
            std::fs::read(&file).map_err(|error| format!("{}: {error}", file.display()))?
        )
    );
    let mut codec = TemplateCodec::from_parts(templates, config, tokenizer.clone(), options)?;
    if let (Some(layout), Some(prompt)) = (inputs.layout, prompt) {
        codec.check_layout(&layout.id, prompt)?;
    }
    if let Some(processor) = inputs.architecture.image_processor.as_ref() {
        let vision = image_front_end(&codec, &tokenizer, processor)?;
        codec = codec.with_vision(Some(Arc::new(vision)));
    }
    let reply = crate::reply::Reply::for_checkpoint(&codec, inputs.architecture)?;
    if reply
        .format()
        .is_some_and(|format| format.keeps_special_tokens)
    {
        codec = codec.keeping_specials();
    }
    let origin = Origin::Template {
        file,
        sha256,
        variables: codec.variables(),
    };
    Ok(PromptSource {
        codec: Arc::new(codec),
        origin,
    })
}

/// The image front end `processor` describes, its placeholder and delimiters the ones the
/// template writes for an image part (doc 11 V1f). A placeholder or delimiter the checkpoint
/// states must be the one the template writes; a checkpoint that states no placeholder takes the
/// template's (the one id of a row span, the middle of an enclosed one).
///
/// # Errors
/// The template writes no image span of the processor's shape, or one that disagrees with the
/// checkpoint's stated ids, or the front end refuses the processor.
fn image_front_end(
    codec: &TemplateCodec,
    tokenizer: &tokenizers::Tokenizer,
    processor: &ImageProcessor,
) -> Result<ImageFrontEnd, String> {
    let written = codec.image_part_ids()?;
    let shape = match &processor.span {
        SpanShape::Rows => "a placeholder alone",
        SpanShape::Enclosed { .. } => "a placeholder between an open and a close delimiter",
    };
    let refuse = |why: String| {
        format!(
            "the image span: the template writes the added tokens {written:?} for an image part, \
             and the image processor states {shape}: {why}"
        )
    };
    // The placeholder is the processor's stated image token, found once among what the template
    // writes; a processor that states none takes the template's lone token, or the middle of
    // three for an enclosed span.
    let at = match processor.image_token {
        Some(stated) => match written.iter().filter(|id| **id == stated).count() {
            1 => written
                .iter()
                .position(|id| *id == stated)
                .expect("counted once"),
            0 => {
                return Err(refuse(format!(
                    "the image token {stated} is not among them"
                )));
            }
            _ => {
                return Err(refuse(format!(
                    "the template writes the image token {stated} more than once"
                )));
            }
        },
        None => match (&processor.span, written.len()) {
            (SpanShape::Rows, 1) | (SpanShape::Enclosed { .. }, 3) => written.len() / 2,
            _ => {
                return Err(refuse(
                    "the processor names no image token and the shapes differ".to_owned(),
                ));
            }
        },
    };
    let beside = match processor.span {
        SpanShape::Rows => None,
        SpanShape::Enclosed { .. } => match (at.checked_sub(1), written.get(at + 1)) {
            (Some(open), Some(close)) => Some((written[open], *close)),
            _ => {
                return Err(refuse(
                    "no delimiter sits on both sides of the image token".to_owned(),
                ));
            }
        },
    };
    let mut processor = processor.clone();
    processor.image_token = Some(written[at]);
    let resolve = |spelling: &str| tokenizer.token_to_id(spelling);
    let front = ImageFrontEnd::new(&processor, &resolve, FrontEndLimits::engine(processor.plan))?;
    if let (Some((open, close)), Some(beside)) = (front.delimiters(), beside)
        && (open, close) != beside
    {
        return Err(refuse(format!(
            "the checkpoint states the delimiters {open} and {close}"
        )));
    }
    Ok(front)
}

#[cfg(test)]
mod tests {
    use super::*;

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
        open_as(dir, layout, &architecture("llama"))
    }

    fn open_as(
        dir: &Path,
        layout: Option<&Layout>,
        architecture: &Architecture,
    ) -> Result<PromptSource, String> {
        let tokenizer = dir.join("tokenizer.json");
        let inputs = SourceInputs {
            directory: dir,
            tokenizer: &tokenizer,
            architecture,
            layout,
            dialects: &[STUB_DIALECT],
        };
        open(&inputs)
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
    }

    #[test]
    fn ignore_template_keeps_the_dialect_and_says_why() {
        let dir = checkpoint(Some(TEMPLATE));
        let source = open_with(
            dir.path(),
            Some(&layout(
                "[prompt]\ndialect = \"stub-format\"\nignore_template = \"why\"\n",
            )),
        )
        .expect("opens");
        assert_eq!(source.codec.decode(&[]).as_deref(), Some("dialect"));
        assert!(
            source
                .origin
                .boot_line()
                .ends_with("(layout toy ignores the shipped chat template: why)"),
            "{}",
            source.origin.boot_line()
        );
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
    fn no_layout_and_no_prompt_section_read_the_template() {
        let dir = checkpoint(Some(TEMPLATE));
        for layout in [Some(layout("")), None] {
            let source = open_with(dir.path(), layout.as_ref()).expect("opens");
            assert!(
                matches!(source.origin, Origin::Template { .. }),
                "{:?}",
                source.origin
            );
        }
    }

    #[test]
    fn no_layout_and_no_template_is_refused_naming_the_files_searched() {
        let dir = checkpoint(None);
        for (layout, says) in [
            (None, "no layout describes it"),
            (Some(layout("")), "its layout toy names no [prompt] dialect"),
        ] {
            let error = open_with(dir.path(), layout.as_ref())
                .err()
                .expect("refused");
            assert!(
                error.contains("ships no chat template (searched chat_template.jinja"),
                "{error}"
            );
            assert!(error.contains(says), "{error}");
        }
    }

    /// Qwen3.6's released description: its image processor encloses the placeholder (248056)
    /// between vision_start (248053) and vision_end (248054).
    fn qwen36() -> Architecture {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/configs/qwen36_35b_a3b_fp8.hf.json"
        );
        Architecture::from_json(&std::fs::read_to_string(path).expect("the description"))
            .expect("the description parses")
    }

    /// A checkpoint whose word-level tokenizer holds Qwen3.6's image ids and whose template
    /// writes `image` for an image part.
    fn image_checkpoint(image: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("tempdir");
        let specials = [
            (248_044, "<|endoftext|>"),
            (248_053, "<|vision_start|>"),
            (248_054, "<|vision_end|>"),
            (248_056, "<|image_pad|>"),
            (248_057, "<|video_pad|>"),
        ];
        // The specials sit in the model's vocabulary at their released ids too: an added token
        // the vocabulary lacks is given the next free id on load.
        let mut vocab = std::collections::HashMap::new();
        vocab.insert("[UNK]".to_string(), 0);
        vocab.insert("look".to_string(), 1);
        for (id, content) in specials {
            vocab.insert(content.to_string(), id);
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
        let mut file: serde_json::Value =
            serde_json::to_value(&tokenizer).expect("the tokenizer serialises");
        file["added_tokens"] = serde_json::json!(specials.map(
            |(id, content)| serde_json::json!({"id": id, "content": content,
                "special": true, "single_word": false, "lstrip": false, "rstrip": false,
                "normalized": false})
        ));
        std::fs::write(dir.path().join("tokenizer.json"), file.to_string()).expect("tokenizer");
        let template = format!(
            "{{% for m in messages %}}{{% if m.content is string %}}{{{{ m.content }}}}\
             {{% else %}}{{% for p in m.content %}}{{% if p.type == 'image' %}}{image}\
             {{% else %}}{{{{ p.text }}}}{{% endif %}}{{% endfor %}}{{% endif %}} {{% endfor %}}"
        );
        std::fs::write(dir.path().join("chat_template.jinja"), template).expect("template");
        dir
    }

    #[test]
    fn the_templates_image_span_gives_the_front_end_its_ids() {
        // The second frames the part as a template may (Inkling writes each part as a message of
        // its own): the span is found by its placeholder, and the framing is the template's.
        for written in [
            "<|vision_start|><|image_pad|><|vision_end|>",
            "<|endoftext|><|vision_start|><|image_pad|><|vision_end|><|endoftext|>",
        ] {
            let dir = image_checkpoint(written);
            let source = open_as(dir.path(), None, &qwen36()).expect("opens");
            let vision = source
                .codec
                .vision_codec()
                .expect("a tower means a front end");
            assert_eq!(vision.image_token_id(), 248_056, "{written}");
        }
    }

    #[test]
    fn an_image_span_the_processor_does_not_describe_is_refused() {
        for (written, says) in [
            ("<|image_pad|>", "no delimiter sits on both sides"),
            (
                "<|vision_start|><|video_pad|><|vision_end|>",
                "the image token 248056 is not among them",
            ),
            ("look", "the image token 248056 is not among them"),
            (
                "<|vision_start|><|image_pad|><|image_pad|><|vision_end|>",
                "more than once",
            ),
            (
                "<|video_pad|><|image_pad|><|vision_end|>",
                "the checkpoint states the delimiters 248053 and 248054",
            ),
        ] {
            let dir = image_checkpoint(written);
            let error = open_as(dir.path(), None, &qwen36())
                .err()
                .unwrap_or_else(|| panic!("{written}: refused"));
            assert!(error.contains("the image span"), "{written}: {error}");
            assert!(error.contains(says), "{written}: {error}");
        }
    }
}
