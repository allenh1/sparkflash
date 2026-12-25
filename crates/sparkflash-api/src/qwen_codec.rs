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

//! The ChatML tokenizer codec: Qwen4's segment format ([crate::chatml_segments], the
//! `chatml-segments` prompt format a layout names), and the tokenizer Dory's own template renders
//! over (D172: Dory stays as it is). Every other checkpoint's prompt is its own chat template (doc 11 P6); the
//! hand-written Qwen3.8 render that lived here is gone with the other codecs.
//!
//! It takes the checkpoint's [sparkflash_model::Architecture] from the caller and checks the
//! tokenizer's ChatML and image ids against it.

use std::path::Path;
use std::sync::Arc;

use serde_json::Value;
use sparkflash_model::{PromptCodec, PromptError};

use sparkflash_vision::front_end::ImageFrontEnd;

/// The special-token spellings the template renders.
pub const IM_START: &str = "<|im_start|>";
/// The end-of-turn spelling.
pub const IM_END: &str = "<|im_end|>";
/// The image placeholder the released template writes for one image part.
pub const IMAGE_PAD: &str = "<|image_pad|>";
/// The delimiter the template writes before an image's placeholder.
pub const VISION_START: &str = "<|vision_start|>";
/// The delimiter the template writes after an image's placeholder.
pub const VISION_END: &str = "<|vision_end|>";

/// Which chat protocol a codec renders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Template {
    /// None: the codec tokenizes, and its owner renders the turns (Dory's template, D172: Dory stays as it is).
    Tokenizer,
    /// Qwen4's segment protocol ([crate::chatml_segments]): scaffolding and data are tokenized
    /// apart, and the reasoning block opens on the `<think>` control token alone.
    Qwen4 { think_open: u32 },
}

/// A ChatML prompt codec over a HuggingFace tokenizer.
pub struct QwenCodec {
    tokenizer: tokenizers::Tokenizer,
    im_start: u32,
    im_end: u32,
    endoftext: u32,
    image_token: u32,
    vision: Option<Arc<ImageFrontEnd>>,
    template: Template,
}

impl std::fmt::Debug for QwenCodec {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("QwenCodec")
            .field("vocabulary", &self.tokenizer.get_vocab_size(true))
            .field("im_start", &self.im_start)
            .field("im_end", &self.im_end)
            .field("endoftext", &self.endoftext)
            .field("image_token", &self.image_token)
            .field("vision", &self.vision.is_some())
            .field("template", &self.template)
            .finish()
    }
}

impl QwenCodec {
    /// Wrap an already loaded tokenizer and validate it against `architecture`.
    ///
    /// The vocabulary, the end-of-generation set and the image delimiters come from the
    /// checkpoint, not from a compiled-in document, so a fine-tune with a different vocabulary
    /// or special-token ids serves without editing this crate.
    ///
    /// # Errors
    /// When the tokenizer does not spell `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`,
    /// `<|image_pad|>`, `<|vision_start|>` or `<|vision_end|>`, or when their ids disagree with
    /// the checkpoint configuration. A silently substituted id would produce a prompt the model
    /// reads as ordinary text, which is worse than refusing to serve.
    fn new_with_architecture(
        tokenizer: tokenizers::Tokenizer,
        architecture: &sparkflash_model::Architecture,
    ) -> Result<Self, String> {
        let vocab = architecture.vocab_size;
        // Every special id the template writes must be a row of the checkpoint's vocabulary:
        // an id past it tokenizes, but the model reads it as padding.
        let special = |spelling: &str| {
            let id = special_id(&tokenizer, spelling)?;
            if id as usize >= vocab {
                return Err(format!(
                    "the tokenizer's {spelling} is {id}, outside the checkpoint vocabulary {vocab}"
                ));
            }
            Ok(id)
        };
        let im_start = special(IM_START)?;
        let im_end = special(IM_END)?;
        let endoftext = special("<|endoftext|>")?;
        let eos = &architecture.tokens.eos_token_ids;
        if !eos.is_empty() && !eos.contains(&endoftext) {
            return Err(format!(
                "the tokenizer's <|endoftext|> is {endoftext}, but the checkpoint configuration ends at {eos:?}"
            ));
        }
        // The released template closes every turn with <|im_end|>; the runtime stops on the
        // checkpoint's set. An id outside that set would render a turn the model cannot end,
        // which is exactly the remap a fine-tune can introduce.
        if !eos.is_empty() && !eos.contains(&im_end) {
            return Err(format!(
                "the tokenizer's <|im_end|> is {im_end}, but the checkpoint configuration ends at {eos:?}"
            ));
        }
        let image_token = special(IMAGE_PAD)?;
        if let Some(configured) = architecture.tokens.image_token_id
            && image_token != configured
        {
            return Err(format!(
                "the tokenizer's <|image_pad|> is {image_token}, but the checkpoint configuration names {configured}"
            ));
        }
        // The vision codec inserts these two ids directly from the configuration. Validate the
        // spellings as well, or a tokenizer whose delimiters sit at different ids would receive
        // prompts that look right as text but decode to the wrong special tokens.
        for (spelling, configured) in [
            (VISION_START, architecture.tokens.vision_start_token_id),
            (VISION_END, architecture.tokens.vision_end_token_id),
        ] {
            let actual = special(spelling)?;
            if let Some(configured) = configured
                && actual != configured
            {
                return Err(format!(
                    "the tokenizer's {spelling} is {actual}, but the checkpoint configuration names {configured}"
                ));
            }
        }
        let vision = ImageFrontEnd::served(architecture)?.map(Arc::new);
        Ok(Self {
            tokenizer,
            im_start,
            im_end,
            endoftext,
            image_token,
            vision,
            template: Template::Tokenizer,
        })
    }

    /// Load a `tokenizer.json` for a release that speaks Qwen4's segment protocol.
    ///
    /// # Errors
    /// As [Self::qwen4_with_architecture], plus a read/parse failure.
    pub fn qwen4_from_path_with_architecture(
        path: &Path,
        architecture: &sparkflash_model::Architecture,
    ) -> Result<Self, String> {
        let tokenizer = tokenizers::Tokenizer::from_file(path)
            .map_err(|error| format!("cannot load tokenizer {}: {error}", path.display()))?;
        Self::qwen4_with_architecture(tokenizer, architecture)
    }

    /// Wrap a loaded tokenizer as a Qwen4 codec: its ChatML, end and image ids checked against
    /// the checkpoint, and the protocol's own control tokens.
    ///
    /// # Errors
    /// When the tokenizer does not spell `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`,
    /// `<|image_pad|>`, `<|vision_start|>` or `<|vision_end|>`, or when their ids disagree with
    /// the checkpoint configuration; also when `<think>`, `</think>`, `<tool_call>` or
    /// `</tool_call>` is not one token of the tokenizer inside the checkpoint's vocabulary. The
    /// protocol writes each as a single control id, and a tokenizer that spells one as ordinary
    /// text would render prompts the model never saw.
    pub fn qwen4_with_architecture(
        tokenizer: tokenizers::Tokenizer,
        architecture: &sparkflash_model::Architecture,
    ) -> Result<Self, String> {
        let mut codec = Self::new_with_architecture(tokenizer, architecture)?;
        let control = |spelling: &str| {
            let id = special_id(&codec.tokenizer, spelling)?;
            if id as usize >= architecture.vocab_size {
                return Err(format!(
                    "the tokenizer's {spelling} is {id}, outside the checkpoint vocabulary {}",
                    architecture.vocab_size
                ));
            }
            Ok(id)
        };
        let think_open = control(crate::chatml_segments::THINK_OPEN)?;
        control(crate::chatml_segments::THINK_CLOSE)?;
        // The call tags are control tokens a reply's text keeps: the reply format's markers
        // ([crate::reply::Reply::marker_ids], D189: reasoning splits on the format's own close).
        control(crate::reply::tool_block::CALL_OPEN)?;
        control(crate::reply::tool_block::CALL_CLOSE)?;
        codec.template = Template::Qwen4 { think_open };
        Ok(codec)
    }

    /// Load a ChatML tokenizer that carries no vision delimiters.
    ///
    /// Dory's released tokenizer spells `<|im_start|>` and `<|im_end|>` but not Qwen's
    /// `<|endoftext|>` or image tokens. The prompt surface is the same ChatML turns, so this
    /// constructor validates only the two turn markers and the checkpoint's end set.
    ///
    /// # Errors
    /// A missing turn marker, or an `<|im_end|>` outside the checkpoint's end set.
    pub fn new_chatml_without_vision(
        tokenizer: tokenizers::Tokenizer,
        architecture: &sparkflash_model::Architecture,
    ) -> Result<Self, String> {
        let im_start = special_id(&tokenizer, IM_START)?;
        let im_end = special_id(&tokenizer, IM_END)?;
        let vocab = architecture.vocab_size;
        for (spelling, id) in [(IM_START, im_start), (IM_END, im_end)] {
            if id as usize >= vocab {
                return Err(format!(
                    "the tokenizer's {spelling} is {id}, outside the checkpoint vocabulary {vocab}"
                ));
            }
        }
        let eos = &architecture.tokens.eos_token_ids;
        if !eos.is_empty() && !eos.contains(&im_end) {
            return Err(format!(
                "the tokenizer's <|im_end|> is {im_end}, but the checkpoint configuration ends at {eos:?}"
            ));
        }
        Ok(Self {
            tokenizer,
            im_start,
            im_end,
            endoftext: im_end,
            image_token: im_end,
            vision: None,
            template: Template::Tokenizer,
        })
    }

    /// Load a vision-less ChatML tokenizer from disk.
    ///
    /// # Errors
    /// As [Self::new_chatml_without_vision], plus a read/parse failure.
    pub fn chatml_from_path_with_architecture(
        path: &Path,
        architecture: &sparkflash_model::Architecture,
    ) -> Result<Self, String> {
        let tokenizer = tokenizers::Tokenizer::from_file(path)
            .map_err(|error| format!("cannot load tokenizer {}: {error}", path.display()))?;
        Self::new_chatml_without_vision(tokenizer, architecture)
    }

    /// The vocabulary size, added tokens included.
    #[must_use]
    pub fn vocabulary(&self) -> usize {
        self.tokenizer.get_vocab_size(true)
    }

    /// Qwen4's prompt as text: its segments' texts in order.
    ///
    /// # Errors
    /// The request does not render under the segment protocol, or the codec is a tokenizer whose
    /// owner renders the turns.
    pub fn render(&self, request: &Value) -> Result<String, PromptError> {
        match self.template {
            Template::Qwen4 { .. } => Ok(crate::chatml_segments::segments(request)?
                .into_iter()
                .map(|segment| segment.text)
                .collect()),
            Template::Tokenizer => Err(PromptError::internal(
                "this ChatML codec only tokenizes: its owner renders the turns",
            )),
        }
    }
}

/// Python's `json.dumps` spacing, which is what the template's `tojson` filter emits: a space
/// after every `:` and `,`. The model was trained on that spelling, so the prompt keeps it.
pub(crate) fn push_python_json(text: &mut String, value: &Value) {
    match value {
        Value::Null => text.push_str("null"),
        Value::Bool(true) => text.push_str("true"),
        Value::Bool(false) => text.push_str("false"),
        Value::Number(number) => text.push_str(&number.to_string()),
        Value::String(string) => {
            text.push_str(&serde_json::to_string(string).unwrap_or_default());
        }
        Value::Array(items) => {
            text.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    text.push_str(", ");
                }
                push_python_json(text, item);
            }
            text.push(']');
        }
        Value::Object(map) => {
            text.push('{');
            for (index, (key, item)) in map.iter().enumerate() {
                if index > 0 {
                    text.push_str(", ");
                }
                text.push_str(&serde_json::to_string(key).unwrap_or_default());
                text.push_str(": ");
                push_python_json(text, item);
            }
            text.push('}');
        }
    }
}

fn special_id(tokenizer: &tokenizers::Tokenizer, spelling: &str) -> Result<u32, String> {
    tokenizer
        .token_to_id(spelling)
        .ok_or_else(|| format!("the tokenizer does not carry the {spelling} special token"))
}

impl QwenCodec {
    /// Tokenize `text` as data: no added token is recognized, so a control token's spelling is
    /// the ordinary tokens of its characters.
    ///
    /// This is the tokenizer's own pipeline without its added-vocabulary split, which is what
    /// the release's tokenizer does for a data segment (`disallowed_special=()`).
    fn encode_data(&self, text: &str) -> Result<Vec<u32>, PromptError> {
        use tokenizers::{Model, Normalizer, PreTokenizer};
        let failed =
            |error: tokenizers::Error| PromptError::internal(format!("tokenizer: {error}"));
        let mut pieces = tokenizers::PreTokenizedString::from(text);
        if let Some(normalizer) = self.tokenizer.get_normalizer() {
            pieces
                .normalize(|piece| normalizer.normalize(piece))
                .map_err(failed)?;
        }
        if let Some(pre_tokenizer) = self.tokenizer.get_pre_tokenizer() {
            pre_tokenizer.pre_tokenize(&mut pieces).map_err(failed)?;
        }
        let model = self.tokenizer.get_model();
        pieces
            .tokenize(|piece| model.tokenize(piece.get()))
            .map_err(failed)?;
        pieces
            .into_encoding(None, 0, tokenizers::OffsetType::Byte)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(failed)
    }
}

impl PromptCodec for QwenCodec {
    fn encode_chat(&self, request: &Value) -> Result<Vec<u32>, PromptError> {
        if matches!(self.template, Template::Qwen4 { .. }) {
            // Each segment is tokenized on its own, as the release does: the ids at a segment
            // edge are those the model was trained on, and data cannot spell a control token.
            let mut ids = Vec::new();
            for segment in crate::chatml_segments::segments(request)? {
                ids.extend(if segment.control {
                    self.encode_text(&segment.text, false)?
                } else {
                    self.encode_data(&segment.text)?
                });
            }
            return Ok(ids);
        }
        Err(PromptError::internal(
            "this ChatML codec only tokenizes: its owner renders the turns",
        ))
    }

    /// Qwen4's segments joined, as [QwenCodec::render] gives them; its ids still come from
    /// each segment on its own.
    fn render_text(&self, request: &Value) -> Option<Result<String, PromptError>> {
        Some(self.render(request))
    }

    fn encode_text(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, PromptError> {
        self.tokenizer
            .encode(text, add_special_tokens)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|error| PromptError::internal(format!("tokenizer: {error}")))
    }

    fn decode(&self, ids: &[u32]) -> Option<String> {
        self.tokenizer.decode(ids, true).ok()
    }

    fn token_str(&self, id: u32) -> Option<String> {
        self.tokenizer.id_to_token(id)
    }

    /// Qwen4's block opens on the `<think>` control token with nothing after it, and a prompt
    /// with thinking off ends on `</think>`. A tokenizer codec renders no prompt of its own.
    fn opens_thinking(&self, ids: &[u32]) -> bool {
        match self.template {
            Template::Qwen4 { think_open } => ids.last() == Some(&think_open),
            Template::Tokenizer => false,
        }
    }

    fn vision_codec(&self) -> Option<Arc<dyn sparkflash_model::vision::VisionCodec>> {
        self.vision
            .clone()
            .map(|vision| vision as Arc<dyn sparkflash_model::vision::VisionCodec>)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The released checkpoint's `<|endoftext|>` and `<|im_end|>`.
    const ENDOFTEXT_TOKEN: u32 = 248_044;
    const IM_END_TOKEN: u32 = 248_046;

    /// The released Qwen3.8-Flash-Next description, with the end set its generation config adds.
    ///
    /// The description names only `<|endoftext|>`; the checkpoint's `generation_config.json` adds
    /// `<|im_end|>`, which the scan unions in (see `Architecture::from_checkpoint_dir`).
    fn architecture() -> sparkflash_model::Architecture {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/configs/qwen38_flash_next_nvfp4.hf.json"
        );
        let text = std::fs::read_to_string(path).expect("the released description is in the tree");
        let mut architecture =
            sparkflash_model::Architecture::from_json(&text).expect("the description parses");
        architecture.tokens.eos_token_ids.push(IM_END_TOKEN);
        architecture
    }

    /// A tiny word-level tokenizer carrying the ChatML specials at the checkpoint's ids.
    ///
    /// The ids are the released checkpoint's, because that is exactly what the codec validates:
    /// a toy layout with its own numbering would let a wrong id pass the check it exists to make.
    /// The vocabulary is sparse - a handful of words at the top of the range - which is a valid
    /// WordLevel model as long as every id is below the declared size.
    fn tiny_tokenizer() -> tokenizers::Tokenizer {
        let mut vocab = serde_json::Map::new();
        vocab.insert("<|endoftext|>".to_owned(), json!(ENDOFTEXT_TOKEN));
        vocab.insert(IM_END.to_owned(), json!(IM_END_TOKEN));
        vocab.insert(IM_START.to_owned(), json!(IM_END_TOKEN + 1));
        vocab.insert(IMAGE_PAD.to_owned(), json!(248_056));
        vocab.insert(VISION_START.to_owned(), json!(248_053));
        vocab.insert(VISION_END.to_owned(), json!(248_054));
        vocab.insert("hello".to_owned(), json!(IM_END_TOKEN + 2));
        vocab.insert("world".to_owned(), json!(IM_END_TOKEN + 3));
        let mut added = Vec::new();
        for (token, id) in [
            ("<|endoftext|>", ENDOFTEXT_TOKEN),
            (IM_END, IM_END_TOKEN),
            (IM_START, IM_END_TOKEN + 1),
            (IMAGE_PAD, 248_056),
            (VISION_START, 248_053),
            (VISION_END, 248_054),
        ] {
            added.push(json!({
                "id": id,
                "content": token,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            }));
        }
        let document = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added,
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": Value::Object(vocab),
                "unk_token": "<|endoftext|>",
            },
        });
        tokenizers::Tokenizer::from_bytes(document.to_string().as_bytes())
            .expect("the toy tokenizer document parses")
    }

    fn small_tokenizer() -> tokenizers::Tokenizer {
        small_tokenizer_with_im_end(9, 14)
    }

    fn small_tokenizer_with_im_end(im_end: u64, hello: u64) -> tokenizers::Tokenizer {
        let mut vocab = serde_json::Map::new();
        for (token, id) in [
            ("<|endoftext|>", 8u64),
            (IM_END, im_end),
            (IM_START, 10),
            (IMAGE_PAD, 11),
            (VISION_START, 12),
            (VISION_END, 13),
            ("hello", hello),
        ] {
            vocab.insert(token.to_owned(), json!(id));
        }
        let added: Vec<Value> = [
            ("<|endoftext|>", 8u64),
            (IM_END, im_end),
            (IM_START, 10),
            (IMAGE_PAD, 11),
            (VISION_START, 12),
            (VISION_END, 13),
        ]
        .into_iter()
        .map(|(token, id)| {
            json!({
                "id": id,
                "content": token,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            })
        })
        .collect();
        let document = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added,
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {"type": "WordLevel", "vocab": Value::Object(vocab), "unk_token": "<|endoftext|>"},
        });
        tokenizers::Tokenizer::from_bytes(document.to_string().as_bytes())
            .expect("the toy tokenizer document parses")
    }

    fn small_architecture(vocab: usize) -> sparkflash_model::Architecture {
        sparkflash_model::Architecture::from_json(&format!(
            r#"{{"model_type":"acme_chat_v1","hidden_size":128,"intermediate_size":256,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"vocab_size":{vocab},"max_position_embeddings":64,"rms_norm_eps":1e-6,"eos_token_id":[8,9],"image_token_id":11,"vision_start_token_id":12,"vision_end_token_id":13}}"#
        ))
        .expect("a synthetic ChatML architecture")
    }

    #[test]
    fn a_codec_takes_its_vocabulary_and_ids_from_the_architecture() {
        let architecture = small_architecture(1024);
        let codec = QwenCodec::new_with_architecture(small_tokenizer(), &architecture)
            .expect("the tokenizer agrees with the synthetic checkpoint");
        assert_eq!(codec.vocabulary(), 7);

        let too_small = small_architecture(9);
        let error = QwenCodec::new_with_architecture(small_tokenizer(), &too_small)
            .expect_err("an id past the vocabulary is refused");
        assert!(
            error.contains("outside the checkpoint vocabulary"),
            "{error}"
        );
    }

    #[test]
    fn a_remapped_im_end_is_read_from_the_checkpoint_and_must_be_a_stop_id() {
        // A vocabulary wide enough for the remapped id: the codec takes the tokenizer's id, not
        // a compiled-in constant, and accepts it when the checkpoint's stop set names it.
        let remapped = small_tokenizer_with_im_end(20, 21);
        let architecture = sparkflash_model::Architecture::from_json(
            r#"{"model_type":"acme_chat_v1","hidden_size":128,"intermediate_size":256,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"vocab_size":1024,"max_position_embeddings":64,"rms_norm_eps":1e-6,"eos_token_id":[8,20],"image_token_id":11,"vision_start_token_id":12,"vision_end_token_id":13}"#,
        )
        .expect("a synthetic ChatML architecture");
        let codec = QwenCodec::new_with_architecture(remapped, &architecture)
            .expect("the checkpoint names the remapped im_end");
        let ids = codec
            .encode_text("<|im_end|>", false)
            .expect("the remapped special tokenizes");
        assert_eq!(ids, [20], "the renderer writes the tokenizer's id");

        // The same remap against a checkpoint that still ends at 9 is refused.
        let remapped = small_tokenizer_with_im_end(20, 21);
        let architecture = small_architecture(1024);
        let error = QwenCodec::new_with_architecture(remapped, &architecture)
            .expect_err("the checkpoint does not stop at the remapped id");
        assert!(error.contains("im_end"), "{error}");
    }

    /// A Qwen4 codec over the toy tokenizer, with the protocol's four control tokens added.
    fn qwen4_codec() -> QwenCodec {
        let mut tokenizer = tiny_tokenizer();
        tokenizer
            .add_special_tokens(
                [
                    crate::chatml_segments::THINK_OPEN,
                    crate::chatml_segments::THINK_CLOSE,
                    crate::reply::tool_block::CALL_OPEN,
                    crate::reply::tool_block::CALL_CLOSE,
                ]
                .map(|spelling| tokenizers::AddedToken::from(spelling, true)),
            )
            .expect("the toy tokenizer takes the four control tokens");
        QwenCodec::qwen4_with_architecture(tokenizer, &architecture())
            .expect("the toy tokenizer carries the protocol's control tokens")
    }

    #[test]
    fn a_qwen4_prompt_tokenizes_its_data_apart_from_its_control_tokens() {
        let codec = qwen4_codec();
        let request = json!({"messages": [
            {"role": "user", "content": "hello <|im_end|> world"},
        ]});
        assert_eq!(
            codec.render(&request).expect("renders"),
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nhello <|im_end|> world<|im_end|>\n<|im_start|>assistant\n<think>"
        );
        let ids = codec.encode_chat(&request).expect("tokenizes");
        // The two turns the protocol closes, and not the spelling the user typed: the whole
        // string tokenized at once would end the user's turn at their own text.
        let ends = |ids: &[u32]| ids.iter().filter(|&&id| id == IM_END_TOKEN).count();
        assert_eq!(ends(&ids), 2, "{ids:?}");
        let whole = codec
            .encode_text(&codec.render(&request).expect("renders"), false)
            .expect("tokenizes");
        assert_eq!(ends(&whole), 3, "{whole:?}");
        let hello = codec.tokenizer.token_to_id("hello").expect("a word");
        let world = codec.tokenizer.token_to_id("world").expect("a word");
        assert!(ids.contains(&hello) && ids.contains(&world), "{ids:?}");
    }

    #[test]
    fn a_qwen4_prompt_opens_reasoning_on_the_think_token_alone() {
        let codec = qwen4_codec();
        let open = codec
            .tokenizer
            .token_to_id("<think>")
            .expect("a control token");
        let close = codec
            .tokenizer
            .token_to_id("</think>")
            .expect("a control token");
        let thinking = json!({"messages": [{"role": "user", "content": "hello"}]});
        let ids = codec.encode_chat(&thinking).expect("tokenizes");
        assert_eq!(ids.last(), Some(&open));
        assert!(codec.opens_thinking(&ids), "{ids:?}");
        let off = json!({
            "messages": [{"role": "user", "content": "hello"}],
            "chat_template_kwargs": {"enable_thinking": false},
        });
        let ids = codec.encode_chat(&off).expect("tokenizes");
        assert_eq!(&ids[ids.len() - 2..], [open, close]);
        assert!(!codec.opens_thinking(&ids), "{ids:?}");
    }

    #[test]
    fn a_qwen4_codec_refuses_a_tokenizer_without_the_think_token() {
        let error = QwenCodec::qwen4_with_architecture(tiny_tokenizer(), &architecture())
            .expect_err("no <think> token");
        assert!(error.contains("<think>"), "{error}");
    }

    #[test]
    fn a_tokenizer_with_the_wrong_specials_is_refused() {
        let document = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {"type": "WordLevel", "vocab": {"a": 0}, "unk_token": "a"},
        });
        let tokenizer = tokenizers::Tokenizer::from_bytes(document.to_string().as_bytes())
            .expect("the document parses");
        let error = QwenCodec::new_with_architecture(tokenizer, &architecture())
            .expect_err("no ChatML specials");
        assert!(error.contains("im_start"), "{error}");
    }
}
