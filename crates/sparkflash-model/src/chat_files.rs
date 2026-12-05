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

//! A checkpoint's chat files, read as they ship: where its chat template lives and what its
//! `tokenizer_config.json` states about special tokens (milestone 6, line P; D173).
//!
//! This module only reads files. It names no model: every fact comes from the checkpoint. The
//! search order and the template choice follow how the producer's tooling finds them (a
//! `chat_template.jinja` first, then `chat_template.json`, then `tokenizer_config.json`'s
//! `chat_template` key), so a checkpoint that ships a template is served with that template.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

/// The files searched for a chat template, in the order searched.
pub const TEMPLATE_FILES: [&str; 3] = [
    "chat_template.jinja",
    "chat_template.json",
    "tokenizer_config.json",
];

/// Which file a checkpoint's chat template came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemplateOrigin {
    /// `chat_template.jinja`, plus any `additional_chat_templates/*.jinja` as named templates.
    Jinja,
    /// `chat_template.json`, whose `chat_template` is a string or a list of `{name, template}`.
    Json,
    /// `tokenizer_config.json`'s `chat_template` key, a string or a list of `{name, template}`.
    TokenizerConfig,
}

impl TemplateOrigin {
    pub fn file_name(self) -> &'static str {
        match self {
            Self::Jinja => TEMPLATE_FILES[0],
            Self::Json => TEMPLATE_FILES[1],
            Self::TokenizerConfig => TEMPLATE_FILES[2],
        }
    }
}

/// A refusal while reading a checkpoint's chat files. Every message names the file, and the key
/// when one is at fault.
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub enum ChatFilesError {
    #[error("{file}: {message}")]
    Read { file: String, message: String },
    #[error("{file}: key {key}: {message}")]
    Key {
        file: String,
        key: String,
        message: String,
    },
    #[error("{0}")]
    Select(String),
}

fn read_error(file: &Path, message: impl std::fmt::Display) -> ChatFilesError {
    ChatFilesError::Read {
        file: file.display().to_string(),
        message: message.to_string(),
    }
}

fn key_error(file: &Path, key: &str, message: impl std::fmt::Display) -> ChatFilesError {
    ChatFilesError::Key {
        file: file.display().to_string(),
        key: key.to_string(),
        message: message.to_string(),
    }
}

/// The chat templates a checkpoint ships: the default one, and any named ones.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatTemplates {
    pub origin: TemplateOrigin,
    /// The file the templates were read from.
    pub file: PathBuf,
    /// The unnamed (or `default`-named) template.
    pub default: Option<String>,
    /// Named templates other than `default`, such as `tool_use`.
    pub named: BTreeMap<String, String>,
    /// Template files present beside the one used, which the search order skipped.
    pub skipped: Vec<PathBuf>,
}

impl ChatTemplates {
    /// Reads the first template source present in `dir`, in [`TEMPLATE_FILES`] order. `Ok(None)`
    /// when the checkpoint ships no template anywhere.
    pub fn from_checkpoint_dir(dir: &Path) -> Result<Option<Self>, ChatFilesError> {
        let mut found: Option<Self> = None;
        let mut skipped = Vec::new();
        for origin in [
            TemplateOrigin::Jinja,
            TemplateOrigin::Json,
            TemplateOrigin::TokenizerConfig,
        ] {
            let file = dir.join(origin.file_name());
            if !file.is_file() {
                continue;
            }
            let read = match origin {
                TemplateOrigin::Jinja => Some(Self::from_jinja(dir, &file)?),
                TemplateOrigin::Json => Some(Self::from_json(&file)?),
                TemplateOrigin::TokenizerConfig => Self::from_tokenizer_config(&file)?,
            };
            match (&found, read) {
                (None, Some(templates)) => found = Some(templates),
                (Some(_), Some(_)) => skipped.push(file),
                _ => {}
            }
        }
        Ok(found.map(|mut templates| {
            templates.skipped = skipped;
            templates
        }))
    }

    fn from_jinja(dir: &Path, file: &Path) -> Result<Self, ChatFilesError> {
        let default = fs::read_to_string(file).map_err(|error| read_error(file, error))?;
        let mut named = BTreeMap::new();
        let extra = dir.join("additional_chat_templates");
        if extra.is_dir() {
            let entries = fs::read_dir(&extra).map_err(|error| read_error(&extra, error))?;
            for entry in entries {
                let path = entry.map_err(|error| read_error(&extra, error))?.path();
                if path.extension().and_then(|e| e.to_str()) != Some("jinja") {
                    continue;
                }
                let Some(name) = path.file_stem().and_then(|s| s.to_str()) else {
                    return Err(read_error(&path, "a template file name that is not UTF-8"));
                };
                let text = fs::read_to_string(&path).map_err(|error| read_error(&path, error))?;
                named.insert(name.to_string(), text);
            }
        }
        Ok(Self {
            origin: TemplateOrigin::Jinja,
            file: file.to_path_buf(),
            default: Some(default),
            named,
            skipped: Vec::new(),
        })
    }

    fn from_json(file: &Path) -> Result<Self, ChatFilesError> {
        let value = read_json(file)?;
        let Some(template) = value.get("chat_template") else {
            return Err(key_error(file, "chat_template", "is missing"));
        };
        let (default, named) = templates_from_value(file, template)?;
        Ok(Self {
            origin: TemplateOrigin::Json,
            file: file.to_path_buf(),
            default,
            named,
            skipped: Vec::new(),
        })
    }

    fn from_tokenizer_config(file: &Path) -> Result<Option<Self>, ChatFilesError> {
        let value = read_json(file)?;
        match value.get("chat_template") {
            None | Some(Value::Null) => Ok(None),
            Some(template) => {
                let (default, named) = templates_from_value(file, template)?;
                Ok(Some(Self {
                    origin: TemplateOrigin::TokenizerConfig,
                    file: file.to_path_buf(),
                    default,
                    named,
                    skipped: Vec::new(),
                }))
            }
        }
    }

    /// The template for a request, chosen as the producer's tooling chooses it: the requested
    /// name; else `tool_use` when the request sends tools and the checkpoint names one; else the
    /// default. Anything else is refused, naming the templates present.
    pub fn select(&self, requested: Option<&str>, tools: bool) -> Result<&str, ChatFilesError> {
        if let Some(name) = requested {
            if name == "default" {
                if let Some(default) = &self.default {
                    return Ok(default);
                }
            }
            return self.named.get(name).map(String::as_str).ok_or_else(|| {
                ChatFilesError::Select(format!(
                    "chat template {name:?} is not in {}; it ships {}",
                    self.file.display(),
                    self.names().join(", ")
                ))
            });
        }
        if tools {
            if let Some(tool_use) = self.named.get("tool_use") {
                return Ok(tool_use);
            }
        }
        self.default.as_deref().ok_or_else(|| {
            ChatFilesError::Select(format!(
                "{} ships no default chat template, only named ones ({}); name one with \
                 chat_template_kwargs or the request's chat_template",
                self.file.display(),
                self.names().join(", ")
            ))
        })
    }

    /// Every template name present: `default` first when there is one, then the named ones.
    pub fn names(&self) -> Vec<String> {
        let mut names = Vec::new();
        if self.default.is_some() {
            names.push("default".to_string());
        }
        names.extend(self.named.keys().cloned());
        names
    }
}

fn read_json(file: &Path) -> Result<Value, ChatFilesError> {
    let text = fs::read_to_string(file).map_err(|error| read_error(file, error))?;
    serde_json::from_str(&text).map_err(|error| read_error(file, format!("not JSON: {error}")))
}

type Templates = (Option<String>, BTreeMap<String, String>);

fn templates_from_value(file: &Path, value: &Value) -> Result<Templates, ChatFilesError> {
    match value {
        Value::String(text) => Ok((Some(text.clone()), BTreeMap::new())),
        Value::Array(entries) => {
            let mut default = None;
            let mut named = BTreeMap::new();
            for (index, entry) in entries.iter().enumerate() {
                let (Some(name), Some(template)) = (
                    entry.get("name").and_then(Value::as_str),
                    entry.get("template").and_then(Value::as_str),
                ) else {
                    return Err(key_error(
                        file,
                        "chat_template",
                        format!("entry {index} is not a {{name, template}} pair of strings"),
                    ));
                };
                if name == "default" {
                    default = Some(template.to_string());
                } else if named
                    .insert(name.to_string(), template.to_string())
                    .is_some()
                {
                    return Err(key_error(
                        file,
                        "chat_template",
                        format!("names {name:?} twice"),
                    ));
                }
            }
            Ok((default, named))
        }
        other => Err(key_error(
            file,
            "chat_template",
            format!(
                "is a {}, not a string or a list of {{name, template}}",
                json_kind(other)
            ),
        )),
    }
}

fn json_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "list",
        Value::Object(_) => "object",
    }
}

/// The special-token names `tokenizer_config.json` may state, as the template sees them.
pub const SPECIAL_TOKEN_KEYS: [&str; 7] = [
    "bos_token",
    "eos_token",
    "unk_token",
    "pad_token",
    "sep_token",
    "cls_token",
    "mask_token",
];

/// What `tokenizer_config.json` states that the prompt needs. Keys it has no use for (such as
/// `added_tokens_decoder`) are not read; a key it reads with a malformed value is refused.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TokenizerConfig {
    /// `None` when absent: absent leaves the tokenizer's own post-processor alone.
    pub add_bos_token: Option<bool>,
    pub add_eos_token: Option<bool>,
    /// The special-token strings stated, by key (`bos_token` and so on).
    pub special_tokens: BTreeMap<String, String>,
    pub additional_special_tokens: Vec<String>,
    pub tokenizer_class: Option<String>,
    pub model_max_length: Option<f64>,
}

impl TokenizerConfig {
    /// Reads `dir/tokenizer_config.json`; `Ok(None)` when the checkpoint ships none.
    pub fn from_checkpoint_dir(dir: &Path) -> Result<Option<Self>, ChatFilesError> {
        let file = dir.join("tokenizer_config.json");
        if !file.is_file() {
            return Ok(None);
        }
        Self::from_value(&file, &read_json(&file)?).map(Some)
    }

    pub fn from_value(file: &Path, value: &Value) -> Result<Self, ChatFilesError> {
        let Value::Object(map) = value else {
            return Err(read_error(file, "is not a JSON object"));
        };
        let flag = |key: &str| -> Result<Option<bool>, ChatFilesError> {
            match map.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::Bool(flag)) => Ok(Some(*flag)),
                Some(other) => Err(key_error(
                    file,
                    key,
                    format!("is a {}, not a boolean", json_kind(other)),
                )),
            }
        };
        let mut special_tokens = BTreeMap::new();
        for key in SPECIAL_TOKEN_KEYS {
            if let Some(text) = token_text(file, key, map.get(key))? {
                special_tokens.insert(key.to_string(), text);
            }
        }
        let additional_special_tokens = match map.get("additional_special_tokens") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(entries)) => {
                let mut texts = Vec::with_capacity(entries.len());
                for entry in entries {
                    match token_text(file, "additional_special_tokens", Some(entry))? {
                        Some(text) => texts.push(text),
                        None => {
                            return Err(key_error(
                                file,
                                "additional_special_tokens",
                                "holds a null entry",
                            ));
                        }
                    }
                }
                texts
            }
            Some(other) => {
                return Err(key_error(
                    file,
                    "additional_special_tokens",
                    format!("is a {}, not a list", json_kind(other)),
                ));
            }
        };
        let tokenizer_class = match map.get("tokenizer_class") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) => Some(text.clone()),
            Some(other) => {
                return Err(key_error(
                    file,
                    "tokenizer_class",
                    format!("is a {}, not a string", json_kind(other)),
                ));
            }
        };
        let model_max_length = match map.get("model_max_length") {
            None | Some(Value::Null) => None,
            Some(Value::Number(number)) => number.as_f64(),
            Some(other) => {
                return Err(key_error(
                    file,
                    "model_max_length",
                    format!("is a {}, not a number", json_kind(other)),
                ));
            }
        };
        Ok(Self {
            add_bos_token: flag("add_bos_token")?,
            add_eos_token: flag("add_eos_token")?,
            special_tokens,
            additional_special_tokens,
            tokenizer_class,
            model_max_length,
        })
    }
}

/// A special token stated as a string, or as an added-token object whose `content` is the text.
fn token_text(
    file: &Path,
    key: &str,
    value: Option<&Value>,
) -> Result<Option<String>, ChatFilesError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(Value::Object(object)) => match object.get("content") {
            Some(Value::String(text)) => Ok(Some(text.clone())),
            _ => Err(key_error(
                file,
                key,
                "is an added-token object without a string content",
            )),
        },
        Some(other) => Err(key_error(
            file,
            key,
            format!("is a {}, not a string or an added token", json_kind(other)),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn write(dir: &Path, name: &str, text: &str) {
        let path = dir.join(name);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, text).unwrap();
    }

    #[test]
    fn jinja_wins_over_json_and_tokenizer_config() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "chat_template.jinja", "J");
        write(
            dir.path(),
            "chat_template.json",
            r#"{"chat_template": "S"}"#,
        );
        write(
            dir.path(),
            "tokenizer_config.json",
            r#"{"chat_template": "T"}"#,
        );
        write(dir.path(), "additional_chat_templates/tool_use.jinja", "U");
        let templates = ChatTemplates::from_checkpoint_dir(dir.path())
            .unwrap()
            .unwrap();
        assert_eq!(templates.origin, TemplateOrigin::Jinja);
        assert_eq!(templates.default.as_deref(), Some("J"));
        assert_eq!(
            templates.named.get("tool_use").map(String::as_str),
            Some("U")
        );
        assert_eq!(
            templates.skipped,
            vec![
                dir.path().join("chat_template.json"),
                dir.path().join("tokenizer_config.json")
            ]
        );
    }

    #[test]
    fn a_tokenizer_config_without_a_template_is_not_a_skipped_source() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "chat_template.jinja", "J");
        write(
            dir.path(),
            "tokenizer_config.json",
            r#"{"eos_token": "</s>"}"#,
        );
        let templates = ChatTemplates::from_checkpoint_dir(dir.path())
            .unwrap()
            .unwrap();
        assert!(templates.skipped.is_empty());
    }

    #[test]
    fn json_template_as_string_and_as_named_list() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "chat_template.json",
            r#"{"chat_template": "S"}"#,
        );
        let templates = ChatTemplates::from_checkpoint_dir(dir.path())
            .unwrap()
            .unwrap();
        assert_eq!(templates.origin, TemplateOrigin::Json);
        assert_eq!(templates.default.as_deref(), Some("S"));

        write(
            dir.path(),
            "chat_template.json",
            r#"{"chat_template": [{"name": "default", "template": "D"}, {"name": "rag", "template": "R"}]}"#,
        );
        let templates = ChatTemplates::from_checkpoint_dir(dir.path())
            .unwrap()
            .unwrap();
        assert_eq!(templates.default.as_deref(), Some("D"));
        assert_eq!(templates.names(), vec!["default", "rag"]);
    }

    #[test]
    fn tokenizer_config_named_templates_select_tool_use_with_tools_else_default() {
        let dir = tempfile::tempdir().unwrap();
        let config = json!({"chat_template": [
            {"name": "default", "template": "D"},
            {"name": "tool_use", "template": "U"}
        ]});
        write(dir.path(), "tokenizer_config.json", &config.to_string());
        let templates = ChatTemplates::from_checkpoint_dir(dir.path())
            .unwrap()
            .unwrap();
        assert_eq!(templates.origin, TemplateOrigin::TokenizerConfig);
        assert_eq!(templates.select(None, true).unwrap(), "U");
        assert_eq!(templates.select(None, false).unwrap(), "D");
        assert_eq!(templates.select(Some("tool_use"), false).unwrap(), "U");
        assert_eq!(templates.select(Some("default"), true).unwrap(), "D");
    }

    #[test]
    fn a_requested_name_that_is_absent_is_refused_naming_the_present_ones() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "chat_template.jinja", "J");
        write(dir.path(), "additional_chat_templates/rag.jinja", "R");
        let templates = ChatTemplates::from_checkpoint_dir(dir.path())
            .unwrap()
            .unwrap();
        let error = templates
            .select(Some("tool_use"), false)
            .unwrap_err()
            .to_string();
        assert!(error.contains("\"tool_use\""), "{error}");
        assert!(error.contains("default, rag"), "{error}");
    }

    #[test]
    fn named_only_templates_refuse_a_request_that_names_none() {
        let dir = tempfile::tempdir().unwrap();
        let config = json!({"chat_template": [{"name": "rag", "template": "R"}]});
        write(dir.path(), "tokenizer_config.json", &config.to_string());
        let templates = ChatTemplates::from_checkpoint_dir(dir.path())
            .unwrap()
            .unwrap();
        let error = templates.select(None, false).unwrap_err().to_string();
        assert!(error.contains("no default chat template"), "{error}");
    }

    #[test]
    fn added_token_object_spellings_read_as_their_content() {
        let file = Path::new("tokenizer_config.json");
        let config = TokenizerConfig::from_value(
            file,
            &json!({
                "bos_token": {"__type": "AddedToken", "content": "<s>", "lstrip": false},
                "eos_token": "</s>",
                "pad_token": null,
                "additional_special_tokens": ["<a>", {"content": "<b>"}]
            }),
        )
        .unwrap();
        assert_eq!(
            config.special_tokens.get("bos_token").map(String::as_str),
            Some("<s>")
        );
        assert_eq!(
            config.special_tokens.get("eos_token").map(String::as_str),
            Some("</s>")
        );
        assert!(!config.special_tokens.contains_key("pad_token"));
        assert_eq!(config.additional_special_tokens, vec!["<a>", "<b>"]);
    }

    #[test]
    fn add_bos_token_absent_is_none_not_false() {
        let file = Path::new("tokenizer_config.json");
        let config = TokenizerConfig::from_value(file, &json!({"add_eos_token": false})).unwrap();
        assert_eq!(config.add_bos_token, None);
        assert_eq!(config.add_eos_token, Some(false));
    }

    #[test]
    fn no_template_anywhere_is_ok_none() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            ChatTemplates::from_checkpoint_dir(dir.path()).unwrap(),
            None
        );
        write(
            dir.path(),
            "tokenizer_config.json",
            r#"{"chat_template": null}"#,
        );
        assert_eq!(
            ChatTemplates::from_checkpoint_dir(dir.path()).unwrap(),
            None
        );
        assert_eq!(
            TokenizerConfig::from_checkpoint_dir(&dir.path().join("absent")).unwrap(),
            None
        );
    }

    #[test]
    fn a_malformed_chat_template_value_is_refused_naming_the_key() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "tokenizer_config.json",
            r#"{"chat_template": 7}"#,
        );
        let error = ChatTemplates::from_checkpoint_dir(dir.path())
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("tokenizer_config.json: key chat_template: is a number"),
            "{error}"
        );

        write(
            dir.path(),
            "tokenizer_config.json",
            r#"{"chat_template": [{"name": "x"}]}"#,
        );
        let error = ChatTemplates::from_checkpoint_dir(dir.path())
            .unwrap_err()
            .to_string();
        assert!(error.contains("entry 0"), "{error}");
    }

    #[test]
    fn a_malformed_read_key_is_refused_naming_it() {
        let file = Path::new("tokenizer_config.json");
        let error = TokenizerConfig::from_value(file, &json!({"add_bos_token": "yes"}))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("key add_bos_token: is a string, not a boolean"),
            "{error}"
        );
        let error = TokenizerConfig::from_value(file, &json!({"eos_token": 2}))
            .unwrap_err()
            .to_string();
        assert!(error.contains("key eos_token"), "{error}");
    }
}
