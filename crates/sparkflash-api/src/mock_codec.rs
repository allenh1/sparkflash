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

//! A byte-level prompt codec for weight-free tests, beside [crate::engine::MockEngine].
//!
//! The router has no prompt path of its own (doc 11 P6): every route sizes and tokenizes its
//! prompt through the [PromptCodec] the server state holds. A test that serves no checkpoint
//! attaches this codec. It writes no model's turn format: each message is its role, a colon and
//! its text, one per line; every byte is one id (`byte + 2`), and id 1 begins a prompt when the
//! caller asks for special tokens.

use serde_json::Value;
use sparkflash_model::{PromptCodec, PromptError};

/// The id that begins a prompt when special tokens are asked for.
pub const MOCK_BEGIN: u32 = 1;

/// The first id a byte takes.
const BYTE_BASE: u32 = 2;

/// A byte-level codec with no turn format of a model's (see the module docs).
#[derive(Debug, Clone, Copy, Default)]
pub struct MockCodec;

impl MockCodec {
    /// One message's text: its string content, or its text parts in order, with any other part
    /// written as its type in brackets.
    fn message_text(message: &Value) -> String {
        let role = message.get("role").and_then(Value::as_str).unwrap_or("");
        let content = match message.get("content") {
            Some(Value::String(text)) => text.clone(),
            Some(Value::Array(parts)) => parts
                .iter()
                .map(|part| match part.get("text").and_then(Value::as_str) {
                    Some(text) => text.to_owned(),
                    None => format!(
                        "[{}]",
                        part.get("type").and_then(Value::as_str).unwrap_or("part")
                    ),
                })
                .collect(),
            _ => String::new(),
        };
        format!("{role}: {content}\n")
    }
}

impl PromptCodec for MockCodec {
    fn encode_chat(&self, request: &Value) -> Result<Vec<u32>, PromptError> {
        let messages = request
            .get("messages")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                PromptError::invalid("messages must be an array", Some("messages"), None)
            })?;
        let text: String = messages.iter().map(Self::message_text).collect();
        self.encode_text(&format!("{text}assistant: "), true)
    }

    fn encode_text(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, PromptError> {
        let begin = add_special_tokens.then_some(MOCK_BEGIN);
        Ok(begin
            .into_iter()
            .chain(text.bytes().map(|byte| u32::from(byte) + BYTE_BASE))
            .collect())
    }

    fn decode(&self, ids: &[u32]) -> Option<String> {
        let bytes = ids
            .iter()
            .filter(|id| **id != MOCK_BEGIN)
            .map(|id| u8::try_from(id.checked_sub(BYTE_BASE)?).ok())
            .collect::<Option<Vec<u8>>>()?;
        String::from_utf8(bytes).ok()
    }

    fn token_str(&self, id: u32) -> Option<String> {
        if id == MOCK_BEGIN {
            return Some("<begin>".to_owned());
        }
        let byte = u8::try_from(id.checked_sub(BYTE_BASE)?).ok()?;
        Some(String::from_utf8_lossy(&[byte]).into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn text_round_trips_and_a_chat_is_its_roles_and_texts() {
        let ids = MockCodec.encode_text("hé", true).unwrap();
        assert_eq!(ids.len(), 4);
        assert_eq!(MockCodec.decode(&ids).as_deref(), Some("hé"));
        let chat = json!({"messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image_url"}]},
        ]});
        let ids = MockCodec.encode_chat(&chat).unwrap();
        assert_eq!(
            MockCodec.decode(&ids).as_deref(),
            Some("system: be brief\nuser: hi[image_url]\nassistant: ")
        );
        assert!(MockCodec.encode_chat(&json!({})).is_err());
    }
}
