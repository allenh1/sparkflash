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

//! The prompt codec for a checkpoint that ships its own chat template (milestone 6, P1c; D173).
//!
//! The request reaches the template through one mapping, stated in
//! `proof/prompt/request-mapping.json` and read by the proof's producer side
//! (`scripts/producer-render.py`) too: messages, tools and documents as sent, the generation
//! switch, the tokenizer config's special-token strings, a few request members by name, then
//! `chat_template_kwargs`. The rendered text is tokenized without special tokens, as the
//! producer's tooling does. Nothing here names a model.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};

use serde::Deserialize;
use serde_json::{Map, Value, json};
use sparkflash_model::PromptError;
use sparkflash_model::chat_files::{ChatTemplates, TokenizerConfig};
use sparkflash_model::layout::{LayoutEffort, LayoutPrompt};
use sparkflash_model::prompt::{PromptCodec, PromptControls};
use sparkflash_model::vision::VisionCodec;
use tokenizers::Tokenizer;

use crate::chat_template::{ChatTemplate, Clock};

/// The request-to-template mapping, shared with the proof's producer side.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequestMapping {
    pub schema: String,
    pub about: String,
    /// Top-level request members passed to the template under their own names when present.
    pub request_members_as_variables: Vec<String>,
    /// The role a `developer` message takes when the template never names `developer`.
    pub developer_role_without_template_support: String,
    /// Message member aliases: `{alias: member}` copies the alias when the member is absent.
    pub message_aliases: BTreeMap<String, String>,
    pub text_part_types: Vec<String>,
    pub image_part_types: Vec<String>,
}

const MAPPING_TEXT: &str = include_str!("../../../proof/prompt/request-mapping.json");

/// The mapping, parsed once. The file is part of the build, so a malformed one fails every test.
pub static MAPPING: LazyLock<RequestMapping> = LazyLock::new(|| {
    let mapping: RequestMapping =
        serde_json::from_str(MAPPING_TEXT).expect("proof/prompt/request-mapping.json parses");
    assert_eq!(
        mapping.schema, "sparkflash-request-mapping/1",
        "request-mapping.json schema"
    );
    mapping
});

/// How a template reads message content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentFormat {
    /// A list of `{type: text|image}` parts.
    Parts,
    /// One string; text parts are joined with a newline.
    Text,
}

/// What the wiring supplies beside the checkpoint's own files.
#[derive(Clone)]
pub struct TemplateOptions {
    pub clock: Clock,
    /// The image front end, when the checkpoint has vision.
    pub vision: Option<Arc<dyn VisionCodec>>,
    /// The reasoning block's open and close spellings, when replies reason.
    pub delimiters: Option<(String, String)>,
    /// Decode keeps special tokens (a reply layer that reads them as text).
    pub keep_specials: bool,
    /// The template variable that switches thinking off when false, if it has one.
    pub thinking_switch: Option<String>,
    /// The reasoning efforts the layout says the template accepts.
    pub efforts: Option<LayoutEffort>,
}

impl Default for TemplateOptions {
    fn default() -> Self {
        Self {
            clock: Clock::System,
            vision: None,
            delimiters: None,
            keep_specials: false,
            thinking_switch: None,
            efforts: None,
        }
    }
}

/// The ids of the generation prompt with thinking on and off, for closing a turn's thinking in
/// place without re-rendering the conversation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Probe {
    suffix_on: Vec<u32>,
    suffix_off: Option<Vec<u32>>,
    /// The switch changes more than the generation prompt (a re-render is needed).
    off_changes_prefix: bool,
}

struct Compiled {
    template: ChatTemplate,
    format: ContentFormat,
    names_developer: bool,
}

pub struct TemplateCodec {
    tokenizer: Tokenizer,
    file: PathBuf,
    templates: ChatTemplates,
    compiled: BTreeMap<String, Compiled>,
    special: Map<String, Value>,
    config: Option<TokenizerConfig>,
    options: TemplateOptions,
    delimiter_ids: Option<(u32, u32)>,
    probe: Probe,
    controls: PromptControls,
}

impl std::fmt::Debug for TemplateCodec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TemplateCodec")
            .field("file", &self.file)
            .finish_non_exhaustive()
    }
}

fn invalid(message: impl Into<String>) -> PromptError {
    PromptError::invalid(message, Some("messages"), Some("invalid_request_error"))
}

impl TemplateCodec {
    /// Opens the template a checkpoint ships in `dir` with the tokenizer at `tokenizer_path`.
    /// Refuses a checkpoint that ships no template.
    pub fn open(
        dir: &Path,
        tokenizer_path: &Path,
        options: TemplateOptions,
    ) -> Result<Self, String> {
        let templates = ChatTemplates::from_checkpoint_dir(dir)
            .map_err(|error| error.to_string())?
            .ok_or_else(|| {
                format!(
                    "{} ships no chat template (searched {})",
                    dir.display(),
                    sparkflash_model::chat_files::TEMPLATE_FILES.join(", ")
                )
            })?;
        let config =
            TokenizerConfig::from_checkpoint_dir(dir).map_err(|error| error.to_string())?;
        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|error| format!("{}: {error}", tokenizer_path.display()))?;
        Self::from_parts(templates, config, tokenizer, options)
    }

    /// Builds the codec from already-read parts (tests, and checkpoints whose tokenizer is not a
    /// file beside the template).
    pub fn from_parts(
        templates: ChatTemplates,
        config: Option<TokenizerConfig>,
        tokenizer: Tokenizer,
        options: TemplateOptions,
    ) -> Result<Self, String> {
        let mut special = Map::new();
        if let Some(config) = &config {
            for (key, text) in &config.special_tokens {
                special.insert(key.clone(), Value::String(text.clone()));
            }
            if !config.additional_special_tokens.is_empty() {
                special.insert(
                    "additional_special_tokens".to_string(),
                    Value::from(config.additional_special_tokens.clone()),
                );
            }
        }
        let mut compiled = BTreeMap::new();
        let sources = templates
            .default
            .iter()
            .map(|source| ("default".to_string(), source))
            .chain(
                templates
                    .named
                    .iter()
                    .map(|(name, source)| (name.clone(), source)),
            );
        for (name, source) in sources {
            let template = ChatTemplate::compile(source, options.clock)
                .map_err(|error| format!("{} ({name}): {error}", templates.file.display()))?;
            let format = probe_format(&template, &special);
            compiled.insert(
                name,
                Compiled {
                    template,
                    format,
                    names_developer: source.contains("developer"),
                },
            );
        }
        let delimiter_ids = match &options.delimiters {
            None => None,
            Some((open, close)) => {
                let single = |text: &str| -> Result<u32, String> {
                    let ids = tokenizer
                        .encode(text, false)
                        .map_err(|error| format!("tokenizer: {error}"))?
                        .get_ids()
                        .to_vec();
                    match ids.as_slice() {
                        [id] => Ok(*id),
                        _ => Err(format!("the reasoning delimiter {text:?} is not one token")),
                    }
                };
                Some((single(open)?, single(close)?))
            }
        };
        let mut codec = Self {
            file: templates.file.clone(),
            tokenizer,
            templates,
            compiled,
            special,
            config,
            options,
            delimiter_ids,
            probe: Probe::default(),
            controls: PromptControls {
                variables: Default::default(),
                thinking_switch: None,
                efforts: None,
                can_close: false,
            },
        };
        codec.probe = codec.compute_probe().map_err(|error| {
            format!(
                "{}: the generation probe failed: {}",
                codec.file.display(),
                error.message()
            )
        })?;
        let opens = codec.delimiter_ids.map(|(open, _)| open);
        codec.controls = PromptControls {
            variables: codec.variables().into_iter().collect(),
            thinking_switch: codec.options.thinking_switch.clone(),
            efforts: codec.options.efforts.clone(),
            can_close: codec.options.thinking_switch.is_some()
                || (opens.is_some() && codec.probe.suffix_on.last().copied() == opens),
        };
        Ok(codec)
    }

    /// Refuses a layout whose `[prompt]` names a variable no template reads, or an effort name
    /// the template text never spells (P3b). `layout` names the layout in the message.
    pub fn check_layout(&self, layout: &str, prompt: &LayoutPrompt) -> Result<(), String> {
        let variables = self.variables();
        let file = self.file.display();
        let named = prompt
            .thinking
            .iter()
            .chain(prompt.effort.iter().map(|effort| &effort.variable));
        for variable in named {
            if !variables.contains(variable) {
                return Err(format!(
                    "layout {layout} says the template reads `{variable}`; {file} never reads it (it reads: {})",
                    variables.join(", ")
                ));
            }
        }
        if let Some(effort) = &prompt.effort {
            let sources: Vec<&String> = self
                .templates
                .default
                .iter()
                .chain(self.templates.named.values())
                .collect();
            for name in &effort.names {
                let spelled = sources.iter().any(|source| {
                    source.contains(&format!("'{name}'")) || source.contains(&format!("\"{name}\""))
                });
                if !spelled {
                    return Err(format!(
                        "layout {layout} lists the effort {name:?}; {file} never spells it as a quoted value"
                    ));
                }
            }
        }
        Ok(())
    }

    /// The template file in use, for the boot line.
    pub fn file(&self) -> &Path {
        &self.file
    }

    /// Every variable the checkpoint's templates read.
    pub fn variables(&self) -> Vec<String> {
        let variables: std::collections::BTreeSet<&String> = self
            .compiled
            .values()
            .flat_map(|compiled| compiled.template.variables())
            .collect();
        variables.into_iter().cloned().collect()
    }

    fn compute_probe(&self) -> Result<Probe, PromptError> {
        let probe = |generation: bool, switch: Option<bool>| -> Result<Vec<u32>, PromptError> {
            let mut request = serde_json::json!({
                "messages": [{"role": "user", "content": "PROBE"}],
                "add_generation_prompt": generation,
            });
            if let (Some(name), Some(on)) = (&self.options.thinking_switch, switch) {
                request["chat_template_kwargs"] = serde_json::json!({ name.clone(): on });
            }
            self.encode_chat(&request)
        };
        let base = probe(false, None)?;
        let on = probe(true, None)?;
        if !on.starts_with(&base) {
            // The generation prompt rewrites the conversation: nothing can be closed in place.
            return Ok(Probe {
                suffix_on: Vec::new(),
                suffix_off: None,
                off_changes_prefix: true,
            });
        }
        let suffix_on = on[base.len()..].to_vec();
        let (suffix_off, off_changes_prefix) = match &self.options.thinking_switch {
            None => (None, false),
            Some(_) => {
                let off = probe(true, Some(false))?;
                let base_off = probe(false, Some(false))?;
                if off.starts_with(&base) && base_off == base {
                    (Some(off[base.len()..].to_vec()), false)
                } else {
                    (None, true)
                }
            }
        };
        Ok(Probe {
            suffix_on,
            suffix_off,
            off_changes_prefix,
        })
    }

    /// The template's inputs for a request, by the shared mapping.
    fn inputs(
        &self,
        request: &Value,
        images: bool,
    ) -> Result<(String, Map<String, Value>, bool), PromptError> {
        let mapping = &*MAPPING;
        let mut kwargs = match request.get("chat_template_kwargs") {
            None | Some(Value::Null) => Map::new(),
            Some(Value::Object(map)) => map.clone(),
            Some(_) => {
                return Err(PromptError::invalid(
                    "chat_template_kwargs must be an object",
                    Some("chat_template_kwargs"),
                    Some("invalid_request_error"),
                ));
            }
        };
        let tools = request.get("tools").cloned().unwrap_or(Value::Null);
        let has_tools = matches!(&tools, Value::Array(items) if !items.is_empty());
        let requested = match kwargs.remove("chat_template") {
            None | Some(Value::Null) => None,
            Some(Value::String(name)) => Some(name),
            Some(_) => {
                return Err(invalid(
                    "chat_template_kwargs.chat_template must be a string",
                ));
            }
        };
        self.templates
            .select(requested.as_deref(), has_tools)
            .map_err(|error| invalid(error.to_string()))?;
        let name = match requested {
            Some(name) => name,
            None if has_tools && self.compiled.contains_key("tool_use") => "tool_use".to_string(),
            None => "default".to_string(),
        };
        let compiled = self
            .compiled
            .get(&name)
            .ok_or_else(|| invalid(format!("no chat template {name:?}")))?;
        let flag = |kwargs: &mut Map<String, Value>,
                    key: &str,
                    default: bool|
         -> Result<bool, PromptError> {
            let value = kwargs.remove(key).or_else(|| request.get(key).cloned());
            match value {
                None | Some(Value::Null) => Ok(default),
                Some(Value::Bool(flag)) => Ok(flag),
                Some(_) => Err(PromptError::invalid(
                    format!("{key} must be a boolean"),
                    Some("messages"),
                    Some("invalid_request_error"),
                )),
            }
        };
        let add_generation_prompt = flag(&mut kwargs, "add_generation_prompt", true)?;
        let continue_final = flag(&mut kwargs, "continue_final_message", false)?;
        if continue_final && add_generation_prompt {
            return Err(invalid(
                "continue_final_message and add_generation_prompt are not compatible. Use \
                 continue_final_message when you want the model to continue the final message, \
                 and add_generation_prompt when you want to add a header that will prompt it to \
                 start a new assistant message instead.",
            ));
        }
        let mut context = self.special.clone();
        for member in &mapping.request_members_as_variables {
            if let Some(value) = request.get(member).filter(|value| !value.is_null()) {
                context.insert(member.clone(), value.clone());
            }
        }
        context.extend(kwargs);
        let messages = request
            .get("messages")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid("messages must be a list"))?;
        let messages =
            normalise_messages(messages, compiled.format, compiled.names_developer, images)?;
        context.insert("messages".to_string(), Value::Array(messages));
        context.insert("tools".to_string(), tools);
        context.insert(
            "documents".to_string(),
            request.get("documents").cloned().unwrap_or(Value::Null),
        );
        context.insert(
            "add_generation_prompt".to_string(),
            Value::Bool(add_generation_prompt),
        );
        Ok((name, context, continue_final))
    }

    /// The text the template renders for a request: the producer's text, before tokenizing.
    pub fn render_text(&self, request: &Value) -> Result<String, PromptError> {
        self.render(request, self.options.vision.is_some())
    }

    /// `images` places image parts as the template spells them even without a vision front end
    /// (the corpus proof compares text only).
    fn render(&self, request: &Value, images: bool) -> Result<String, PromptError> {
        let (name, context, continue_final) = self.inputs(request, images)?;
        let compiled = &self.compiled[&name];
        let text = compiled.template.render(&context)?;
        if !continue_final {
            return Ok(text);
        }
        let messages = context["messages"]
            .as_array()
            .expect("inputs sets messages");
        let final_text = match messages.last().and_then(|message| message.get("content")) {
            Some(Value::String(text)) => text.clone(),
            Some(Value::Array(parts)) => parts
                .iter()
                .rev()
                .find_map(|part| part.get("text").and_then(Value::as_str))
                .map(str::to_string)
                .ok_or_else(|| invalid("continue_final_message is set but the final message has no text to continue"))?,
            _ => return Err(invalid("continue_final_message is set but the final message has no text to continue")),
        };
        let stripped = final_text.trim();
        let Some(at) = text.rfind(stripped) else {
            return Err(invalid(
                "continue_final_message is set but the final message does not appear in the rendered chat",
            ));
        };
        let left = final_text.trim_start();
        let keep = if text[at..].starts_with(final_text.as_str()) && left.len() == final_text.len()
            || text.get(at..at + left.len()) == Some(final_text.as_str())
        {
            left.len()
        } else {
            stripped.len()
        };
        Ok(text[..at + keep].to_string())
    }

    fn single_id(&self, text: &str) -> Option<u32> {
        self.tokenizer.token_to_id(text)
    }

    /// The codec with `vision` placing its images.
    #[must_use]
    pub fn with_vision(mut self, vision: Option<Arc<dyn VisionCodec>>) -> Self {
        self.options.vision = vision;
        self
    }

    /// The codec decoding with special tokens kept: for a reply format whose parser reads them.
    #[must_use]
    pub fn keeping_specials(mut self) -> Self {
        self.options.keep_specials = true;
        self
    }

    /// The added tokens the template writes for one image part (doc 11 V1f): what a user turn of
    /// an image part and a text part renders beyond the same turn with the text part alone, in
    /// order. The image front end finds its placeholder among these and takes the delimiters
    /// written beside it, so no spelling of them lives in Rust; the rest is the template's
    /// framing of the part (Inkling writes each part as a message of its own).
    ///
    /// # Errors
    /// The template does not place an image part, or the two renders do not tokenize.
    pub fn image_part_ids(&self) -> Result<Vec<u32>, String> {
        let turn = |parts: Value| json!({"messages": [{"role": "user", "content": parts}]});
        let text = json!({"type": "text", "text": "Describe"});
        let image = json!({"type": "image_url", "image_url": {"url": "probe"}});
        let ids = |request: &Value| -> Result<Vec<u32>, String> {
            let text = self
                .render(request, true)
                .map_err(|error| format!("the image probe: {}", error.message()))?;
            self.tokenizer
                .encode(text.as_str(), false)
                .map(|encoding| encoding.get_ids().to_vec())
                .map_err(|error| format!("the image probe: {error}"))
        };
        let without = ids(&turn(json!([text.clone()])))?;
        let with = ids(&turn(json!([image, text])))?;
        let prefix = with
            .iter()
            .zip(&without)
            .take_while(|(a, b)| a == b)
            .count();
        let suffix = with[prefix..]
            .iter()
            .rev()
            .zip(without[prefix..].iter().rev())
            .take_while(|(a, b)| a == b)
            .count();
        // Added tokens, special or not: GLM's placeholder `<|image|>` is an added token the
        // tokenizer does not mark special.
        let added: std::collections::HashSet<u32> = self
            .tokenizer
            .get_added_tokens_decoder()
            .into_keys()
            .collect();
        Ok(with[prefix..with.len() - suffix]
            .iter()
            .copied()
            .filter(|id| added.contains(id))
            .collect())
    }
}

/// Renders every case of a prompt corpus (`proof/prompt/corpus.json`): one JSON object per case,
/// `{id, text, ids}` or `{id, refused}`, in corpus order. Image parts are placed as the template
/// spells them, with or without a vision front end.
pub fn render_corpus(codec: &TemplateCodec, corpus: &Value) -> Result<Vec<Value>, String> {
    let cases = crate::prompt_capture::corpus_cases(corpus)?;
    let mut lines = Vec::with_capacity(cases.len());
    for case in cases {
        let id = case.get("id").cloned().ok_or("a corpus case has no id")?;
        let body = case.get("body").ok_or("a corpus case has no body")?;
        let line = match codec.render(body, true) {
            Ok(text) => {
                let ids = codec
                    .tokenizer
                    .encode(text.as_str(), false)
                    .map_err(|error| format!("tokenizer: {error}"))?
                    .get_ids()
                    .to_vec();
                serde_json::json!({"id": id, "text": text, "ids": ids})
            }
            Err(error) => serde_json::json!({"id": id, "refused": error.message()}),
        };
        lines.push(line);
    }
    Ok(lines)
}

/// Reads content as a list of parts when a list-content probe's text reaches the output on its
/// own; a template that prints the list whole (its Python repr) reads content as text. The
/// producer side (`scripts/producer-render.py`) probes the same way.
fn probe_format(template: &ChatTemplate, special: &Map<String, Value>) -> ContentFormat {
    let mut context = special.clone();
    context.insert(
        "messages".to_string(),
        serde_json::json!([{"role": "user", "content": [{"type": "text", "text": "PROBE"}]}]),
    );
    context.insert("tools".to_string(), Value::Null);
    context.insert("documents".to_string(), Value::Null);
    context.insert("add_generation_prompt".to_string(), Value::Bool(true));
    match template.render(&context) {
        Ok(text) if text.contains("PROBE") && !text.contains("'type'") => ContentFormat::Parts,
        _ => ContentFormat::Text,
    }
}

fn normalise_messages(
    messages: &[Value],
    format: ContentFormat,
    names_developer: bool,
    vision: bool,
) -> Result<Vec<Value>, PromptError> {
    let mapping = &*MAPPING;
    let mut out = Vec::with_capacity(messages.len());
    for message in messages {
        let Value::Object(message) = message else {
            return Err(invalid("each message must be an object"));
        };
        let mut message = message.clone();
        if message.get("role").and_then(Value::as_str) == Some("developer") && !names_developer {
            message.insert(
                "role".to_string(),
                Value::String(mapping.developer_role_without_template_support.clone()),
            );
        }
        for (alias, member) in &mapping.message_aliases {
            if let Some(value) = message.get(alias).cloned()
                && !message.contains_key(member)
            {
                message.insert(member.clone(), value);
            }
        }
        if let Some(Value::Array(calls)) = message.get_mut("tool_calls") {
            for call in calls {
                if let Some(arguments) = call
                    .get_mut("function")
                    .and_then(|f| f.get_mut("arguments"))
                    && let Value::String(text) = arguments
                    && let Ok(parsed) = serde_json::from_str::<Value>(text)
                {
                    *arguments = parsed;
                }
            }
        }
        if let Some(Value::Array(parts)) = message.get("content") {
            let mut texts = Vec::new();
            let mut kept = Vec::new();
            for part in parts {
                let kind = part.get("type").and_then(Value::as_str).unwrap_or_default();
                if mapping.text_part_types.iter().any(|t| t == kind) {
                    let text = part.get("text").and_then(Value::as_str).unwrap_or_default();
                    texts.push(text.to_string());
                    kept.push(serde_json::json!({"type": "text", "text": text}));
                } else if mapping.image_part_types.iter().any(|t| t == kind) {
                    if format == ContentFormat::Text {
                        return Err(invalid(
                            "image content needs a template that reads content parts",
                        ));
                    }
                    if !vision {
                        return Err(invalid(
                            "this model has no vision front end to place an image",
                        ));
                    }
                    kept.push(serde_json::json!({"type": "image"}));
                } else {
                    return Err(invalid(format!(
                        "content part type {kind:?} is not supported"
                    )));
                }
            }
            let content = match format {
                ContentFormat::Parts => Value::Array(kept),
                ContentFormat::Text => Value::String(texts.join("\n")),
            };
            message.insert("content".to_string(), content);
        }
        out.push(Value::Object(message));
    }
    Ok(out)
}

impl PromptCodec for TemplateCodec {
    fn encode_chat(&self, request: &Value) -> Result<Vec<u32>, PromptError> {
        let text = self.render_text(request)?;
        self.tokenizer
            .encode(text, false)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|error| PromptError::internal(format!("tokenizer: {error}")))
    }

    fn render_text(&self, request: &Value) -> Option<Result<String, PromptError>> {
        Some(TemplateCodec::render_text(self, request))
    }

    fn encode_text(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, PromptError> {
        let mut ids = self
            .tokenizer
            .encode(text, add_special_tokens)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|error| PromptError::internal(format!("tokenizer: {error}")))?;
        if add_special_tokens && let Some(config) = &self.config {
            let id = |key: &str| {
                config
                    .special_tokens
                    .get(key)
                    .and_then(|text| self.single_id(text))
            };
            match (config.add_bos_token, id("bos_token")) {
                (Some(true), Some(bos)) if ids.first() != Some(&bos) => ids.insert(0, bos),
                (Some(false), Some(bos)) if ids.first() == Some(&bos) => {
                    ids.remove(0);
                }
                _ => {}
            }
            match (config.add_eos_token, id("eos_token")) {
                (Some(true), Some(eos)) if ids.last() != Some(&eos) => ids.push(eos),
                (Some(false), Some(eos)) if ids.last() == Some(&eos) => {
                    ids.pop();
                }
                _ => {}
            }
        }
        Ok(ids)
    }

    fn decode(&self, ids: &[u32]) -> Option<String> {
        self.tokenizer.decode(ids, !self.options.keep_specials).ok()
    }

    fn token_str(&self, id: u32) -> Option<String> {
        self.tokenizer.id_to_token(id)
    }

    fn close_thinking(&self, ids: &mut Vec<u32>) -> bool {
        let probe = &self.probe;
        if probe.off_changes_prefix
            || probe.suffix_on.is_empty()
            || !ids.ends_with(&probe.suffix_on)
        {
            return false;
        }
        if let Some(off) = &probe.suffix_off {
            if off == &probe.suffix_on {
                return false;
            }
            ids.truncate(ids.len() - probe.suffix_on.len());
            ids.extend_from_slice(off);
            return true;
        }
        // No switch: a generation prompt that ends on the open marker is closed after it.
        match self.delimiter_ids {
            Some((open, close))
                if ids.last() == Some(&open) && self.options.thinking_switch.is_none() =>
            {
                ids.push(close);
                true
            }
            _ => false,
        }
    }

    fn opens_thinking(&self, ids: &[u32]) -> bool {
        let Some((open, close)) = self.delimiter_ids else {
            return false;
        };
        let tail = self.probe.suffix_on.len().max(1);
        let from = ids.len().saturating_sub(tail);
        match ids[from..].iter().rposition(|id| *id == open) {
            Some(at) => !ids[from + at..].contains(&close),
            None => false,
        }
    }

    fn vision_codec(&self) -> Option<Arc<dyn VisionCodec>> {
        self.options.vision.clone()
    }

    fn controls(&self) -> Option<&PromptControls> {
        Some(&self.controls)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tokenizers::AddedToken;
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::WhitespaceSplit;

    /// A toy word-level tokenizer: whitespace-split words, with the markers as added tokens.
    fn tokenizer(words: &[&str], special: &[&str]) -> Tokenizer {
        let mut vocab = std::collections::HashMap::new();
        for (index, word) in special
            .iter()
            .chain(words.iter())
            .chain(["[UNK]"].iter())
            .enumerate()
        {
            vocab.insert((*word).to_string(), index as u32);
        }
        let model = WordLevel::builder()
            .vocab(vocab.into_iter().collect())
            .unk_token("[UNK]".into())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(WhitespaceSplit));
        let _ = tokenizer.add_special_tokens(
            special
                .iter()
                .map(|s| AddedToken::from(*s, true))
                .collect::<Vec<_>>(),
        );
        tokenizer
    }

    fn templates(default: &str, named: &[(&str, &str)]) -> ChatTemplates {
        ChatTemplates {
            origin: sparkflash_model::chat_files::TemplateOrigin::Jinja,
            file: PathBuf::from("chat_template.jinja"),
            default: Some(default.to_string()),
            named: named
                .iter()
                .map(|(n, t)| ((*n).to_string(), (*t).to_string()))
                .collect(),
            skipped: Vec::new(),
        }
    }

    const CHAT: &str = "{% for m in messages %}<{{ m.role }}> {{ m.content }} </{{ m.role }}> {% endfor %}{% if add_generation_prompt %}<assistant> {% if enable_thinking is defined and not enable_thinking %}</think> {% else %}<think> {% endif %}{% endif %}";
    const MARKERS: [&str; 8] = [
        "<user>",
        "</user>",
        "<assistant>",
        "</assistant>",
        "<system>",
        "</system>",
        "<think>",
        "</think>",
    ];
    const WORDS: [&str; 6] = ["hi", "yo", "PROBE", "rule", "a", "b"];

    fn codec(source: &str, options: TemplateOptions) -> TemplateCodec {
        TemplateCodec::from_parts(
            templates(source, &[]),
            None,
            tokenizer(&WORDS, &MARKERS),
            options,
        )
        .unwrap()
    }

    fn ids(codec: &TemplateCodec, text: &str) -> Vec<u32> {
        codec.encode_text(text, false).unwrap()
    }

    #[test]
    fn renders_and_tokenizes_without_special_tokens() {
        let codec = codec(CHAT, TemplateOptions::default());
        let request = json!({"messages": [{"role": "user", "content": "hi"}]});
        assert_eq!(
            codec.render_text(&request).unwrap(),
            "<user> hi </user> <assistant> <think> "
        );
        assert_eq!(
            codec.encode_chat(&request).unwrap(),
            ids(&codec, "<user> hi </user> <assistant> <think>")
        );
    }

    #[test]
    fn developer_folds_to_system_only_when_the_template_does_not_name_developer() {
        let codec = codec(CHAT, TemplateOptions::default());
        let request = json!({"messages": [{"role": "developer", "content": "rule"}], "add_generation_prompt": false});
        assert_eq!(
            codec.render_text(&request).unwrap(),
            "<system> rule </system> "
        );
        let naming = format!("{{# developer #}}{CHAT}");
        let codec = super::tests::codec(&naming, TemplateOptions::default());
        assert_eq!(
            codec.render_text(&request).unwrap(),
            "<developer> rule </developer> "
        );
    }

    #[test]
    fn string_arguments_become_objects_and_reasoning_aliases_reasoning_content() {
        let source = "{% for m in messages %}{% for c in m.tool_calls or [] %}{{ c.function.arguments.city }}{% endfor %}|{{ m.reasoning_content }}{% endfor %}";
        let codec = codec(source, TemplateOptions::default());
        let request = json!({"messages": [{"role": "assistant", "reasoning": "r", "tool_calls": [{"function": {"name": "w", "arguments": "{\"city\": \"Oslo\"}"}}]}], "add_generation_prompt": false});
        assert_eq!(codec.render_text(&request).unwrap(), "Oslo|r");
    }

    #[test]
    fn image_parts_need_a_parts_template_and_vision() {
        let parts = "{% for m in messages %}{% for p in m.content %}{% if p.type == 'text' %}{{ p.text }}{% else %}[img]{% endif %}{% endfor %}{% endfor %}";
        let codec = codec(parts, TemplateOptions::default());
        let image = json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "a"}]}]});
        let error = codec.render_text(&image).unwrap_err();
        assert!(
            error.message().contains("no vision front end"),
            "{}",
            error.message()
        );
        let text_codec = codec_text();
        let error = text_codec.render_text(&image).unwrap_err();
        assert!(
            error.message().contains("reads content parts"),
            "{}",
            error.message()
        );
    }

    fn codec_text() -> TemplateCodec {
        codec(CHAT, TemplateOptions::default())
    }

    #[test]
    fn text_format_template_joins_text_parts() {
        let codec = codec_text();
        let request = json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "input_text", "text": "b"}]}], "add_generation_prompt": false});
        assert_eq!(codec.render_text(&request).unwrap(), "<user> a\nb </user> ");
    }

    #[test]
    fn video_and_unknown_parts_are_refused_by_name() {
        let codec = codec_text();
        let request = json!({"messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "x"}}]}]});
        let error = codec.render_text(&request).unwrap_err();
        assert!(
            error.message().contains("\"video_url\""),
            "{}",
            error.message()
        );
    }

    #[test]
    fn continue_final_message_trims_like_the_producer() {
        let codec = codec_text();
        let request = |content: &str| json!({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": content}], "continue_final_message": true, "add_generation_prompt": false});
        // The template keeps the content's spacing: the cut keeps the trailing space.
        assert_eq!(
            codec.render_text(&request("yo ")).unwrap(),
            "<user> hi </user> <assistant> yo "
        );
        assert_eq!(
            codec.render_text(&request("yo")).unwrap(),
            "<user> hi </user> <assistant> yo"
        );
        let trimming = "{% for m in messages %}[{{ m.content | trim }}]{% endfor %}";
        let codec = super::tests::codec(trimming, TemplateOptions::default());
        let request = json!({"messages": [{"role": "assistant", "content": " yo  "}], "continue_final_message": true, "add_generation_prompt": false});
        assert_eq!(codec.render_text(&request).unwrap(), "[yo");
    }

    #[test]
    fn continue_final_message_with_add_generation_prompt_is_refused() {
        let codec = codec_text();
        let request = json!({"messages": [{"role": "assistant", "content": "yo"}], "continue_final_message": true});
        let error = codec.render_text(&request).unwrap_err();
        assert!(
            error.message().contains("not compatible"),
            "{}",
            error.message()
        );
    }

    #[test]
    fn named_tool_use_template_is_chosen_when_tools_are_sent() {
        let codec = TemplateCodec::from_parts(
            templates(
                "D{{ messages | length }}",
                &[("tool_use", "U{{ tools | length }}")],
            ),
            None,
            tokenizer(&WORDS, &MARKERS),
            TemplateOptions::default(),
        )
        .unwrap();
        let plain = json!({"messages": [{"role": "user", "content": "hi"}]});
        assert_eq!(codec.render_text(&plain).unwrap(), "D1");
        let tools = json!({"messages": [], "tools": [{"type": "function"}]});
        assert_eq!(codec.render_text(&tools).unwrap(), "U1");
        let named = json!({"messages": [], "chat_template_kwargs": {"chat_template": "absent"}});
        let error = codec.render_text(&named).unwrap_err();
        assert!(
            error.message().contains("default, tool_use"),
            "{}",
            error.message()
        );
    }

    #[test]
    fn prompt_plan_accepts_the_codec_consumed_template_keys() {
        let codec = TemplateCodec::from_parts(
            templates(
                "{% for m in messages %}{{ m.role }}:{{ m.content }} {% endfor %}",
                &[("tool_use", "U{{ messages | length }}")],
            ),
            None,
            tokenizer(&WORDS, &MARKERS),
            TemplateOptions::default(),
        )
        .unwrap();
        let reply = crate::reply::Reply::router_default();
        let named = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"chat_template": "tool_use"}
        });
        assert_eq!(
            crate::prompt_plan::chat_prompt(&codec, &named, false, &reply).unwrap(),
            ids(&codec, "U1")
        );
        let continued = json!({
            "model": "m",
            "messages": [{"role": "assistant", "content": "hi"}],
            "chat_template_kwargs": {
                "continue_final_message": true,
                "add_generation_prompt": false
            }
        });
        assert_eq!(
            crate::prompt_plan::chat_prompt(&codec, &continued, false, &reply).unwrap(),
            ids(&codec, "assistant:hi ")
        );
        let no_generation = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"add_generation_prompt": false}
        });
        assert_eq!(
            crate::prompt_plan::chat_prompt(&codec, &no_generation, false, &reply).unwrap(),
            ids(&codec, "user:hi ")
        );
    }

    #[test]
    fn close_thinking_replaces_the_generation_suffix_when_the_switch_only_changes_it() {
        let options = TemplateOptions {
            thinking_switch: Some("enable_thinking".into()),
            delimiters: Some(("<think>".into(), "</think>".into())),
            ..TemplateOptions::default()
        };
        let codec = codec(CHAT, options);
        let request = json!({"messages": [{"role": "user", "content": "hi"}]});
        let mut prompt = codec.encode_chat(&request).unwrap();
        assert!(codec.opens_thinking(&prompt));
        assert!(codec.close_thinking(&mut prompt));
        let off = json!({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"enable_thinking": false}});
        assert_eq!(prompt, codec.encode_chat(&off).unwrap());
        assert!(!codec.opens_thinking(&prompt));
    }

    #[test]
    fn close_thinking_declines_when_the_switch_changes_earlier_text() {
        let source = "{% if enable_thinking is defined and not enable_thinking %}<system> a </system> {% endif %}{% for m in messages %}<user> {{ m.content }} </user> {% endfor %}{% if add_generation_prompt %}<assistant> <think> {% endif %}";
        let options = TemplateOptions {
            thinking_switch: Some("enable_thinking".into()),
            ..TemplateOptions::default()
        };
        let codec = codec(source, options);
        let mut prompt = codec
            .encode_chat(&json!({"messages": [{"role": "user", "content": "hi"}]}))
            .unwrap();
        assert!(!codec.close_thinking(&mut prompt));
    }

    #[test]
    fn close_thinking_appends_the_close_when_the_template_has_no_switch() {
        let source = "{% for m in messages %}<user> {{ m.content }} </user> {% endfor %}{% if add_generation_prompt %}<assistant> <think>{% endif %}";
        let options = TemplateOptions {
            delimiters: Some(("<think>".into(), "</think>".into())),
            ..TemplateOptions::default()
        };
        let codec = codec(source, options);
        let mut prompt = codec
            .encode_chat(&json!({"messages": [{"role": "user", "content": "hi"}]}))
            .unwrap();
        assert!(codec.close_thinking(&mut prompt));
        assert_eq!(
            prompt,
            ids(&codec, "<user> hi </user> <assistant> <think> </think>")
        );
    }

    #[test]
    fn decode_keeps_specials_when_asked() {
        let plain = codec_text();
        let prompt = ids(&plain, "<think> hi");
        assert_eq!(plain.decode(&prompt).unwrap(), "hi");
        let keeping = codec(
            CHAT,
            TemplateOptions {
                keep_specials: true,
                ..TemplateOptions::default()
            },
        );
        assert_eq!(keeping.decode(&prompt).unwrap(), "<think> hi");
    }

    #[test]
    fn kwargs_override_special_token_strings_and_request_members_reach_the_template() {
        let config = TokenizerConfig {
            special_tokens: [("bos_token".to_string(), "<s>".to_string())].into(),
            ..TokenizerConfig::default()
        };
        let codec = TemplateCodec::from_parts(
            templates("{{ bos_token }}|{{ reasoning_effort }}", &[]),
            Some(config),
            tokenizer(&WORDS, &MARKERS),
            TemplateOptions::default(),
        )
        .unwrap();
        let request = json!({"messages": [], "reasoning_effort": "high"});
        assert_eq!(codec.render_text(&request).unwrap(), "<s>|high");
        let request = json!({"messages": [], "reasoning_effort": "high", "chat_template_kwargs": {"bos_token": "B", "reasoning_effort": "low"}});
        assert_eq!(codec.render_text(&request).unwrap(), "B|low");
    }

    #[test]
    fn add_bos_token_rules() {
        let with = |flag: Option<bool>| {
            let config = TokenizerConfig {
                add_bos_token: flag,
                special_tokens: [("bos_token".to_string(), "<system>".to_string())].into(),
                ..TokenizerConfig::default()
            };
            TemplateCodec::from_parts(
                templates(CHAT, &[]),
                Some(config),
                tokenizer(&WORDS, &MARKERS),
                TemplateOptions::default(),
            )
            .unwrap()
        };
        let bos = with(None).single_id("<system>").unwrap();
        assert_eq!(with(Some(true)).encode_text("hi", true).unwrap()[0], bos);
        assert_eq!(
            with(Some(true))
                .encode_text("<system> hi", true)
                .unwrap()
                .iter()
                .filter(|id| **id == bos)
                .count(),
            1
        );
        assert_ne!(with(None).encode_text("hi", true).unwrap()[0], bos);
        assert_ne!(
            with(Some(false)).encode_text("<system> hi", true).unwrap()[0],
            bos
        );
        assert_eq!(with(Some(true)).encode_text("hi", false).unwrap().len(), 1);
    }

    #[test]
    fn the_shared_mapping_parses() {
        assert!(
            MAPPING
                .request_members_as_variables
                .contains(&"reasoning_effort".to_string())
        );
    }
}
