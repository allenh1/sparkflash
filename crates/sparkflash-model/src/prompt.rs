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

//! The prompt-codec contract.
//!
//! A model pack owns its tokenizer and chat template. The protocol crate only needs four
//! operations: render a chat request to token ids, tokenize text, decode ids to text, and name one
//! token. This trait keeps the concrete tokenizer and the V4.1 rendering rules in the pack while
//! letting the HTTP surface stay model-agnostic.

use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;

use serde_json::Value;

/// A prompt-codec refusal.
///
/// The optional parameter and code are the OpenAI-shaped fields the HTTP layer reports. They are
/// data rather than an HTTP dependency so the contract stays usable by a non-HTTP caller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptError {
    message: String,
    param: Option<&'static str>,
    code: Option<&'static str>,
    internal: bool,
}

impl PromptError {
    /// A request-shaped refusal.
    #[must_use]
    pub fn invalid(
        message: impl Into<String>,
        param: Option<&'static str>,
        code: Option<&'static str>,
    ) -> Self {
        Self {
            message: message.into(),
            param,
            code,
            internal: false,
        }
    }

    /// A server-side failure, such as a tokenizer that could not encode the prompt.
    #[must_use]
    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            param: None,
            code: None,
            internal: true,
        }
    }

    /// The human-readable refusal.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// The request field the refusal is about, when one applies.
    #[must_use]
    pub fn param(&self) -> Option<&'static str> {
        self.param
    }

    /// The stable machine-readable code, when one applies.
    #[must_use]
    pub fn code(&self) -> Option<&'static str> {
        self.code
    }

    /// Whether the failure is on the server rather than in the request.
    #[must_use]
    pub fn is_internal(&self) -> bool {
        self.internal
    }
}

impl fmt::Display for PromptError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for PromptError {}

/// The role a chat message is rendered under: `developer` folded onto `system`, every other role
/// unchanged.
///
/// OpenAI's newer clients send their instructions as `developer`. A released template with no
/// such role either drops the message (DeepSeek V4.1's encoder in thinking mode) or refuses it
/// (its chat mode, and Inkling's template), so a client loses its instructions or gets a 400.
/// Folding it here keeps that rule in one place for every renderer that has only `system`; a
/// renderer whose template names `developer` itself has no reason to call this.
#[must_use]
pub fn template_role(role: &str) -> &str {
    if role == "developer" { "system" } else { role }
}

/// A chat message's role after [template_role], or None when the message has no string role.
///
/// Renderers read every role through this, including the neighbour and system-prompt checks, so
/// a `developer` message is a `system` message everywhere a template looks at it.
#[must_use]
pub fn message_role(message: &Value) -> Option<&str> {
    message
        .get("role")
        .and_then(Value::as_str)
        .map(template_role)
}

/// What a checkpoint's prompt reads from a request (doc 11, P3b): checked against the layout at
/// load, and used to refuse an option the prompt would ignore (P5b).
#[derive(Debug, Clone, PartialEq)]
pub struct PromptControls {
    /// Every variable the prompt reads, keyword switches included.
    pub variables: BTreeSet<String>,
    /// The variable that switches thinking off when false.
    pub thinking_switch: Option<String>,
    /// The reasoning efforts the prompt accepts, from the layout.
    pub efforts: Option<crate::layout::LayoutEffort>,
    /// A turn's thinking can be closed without a switch (the generation prompt ends on the
    /// reasoning block's opener).
    pub can_close: bool,
}

/// What the HTTP surface needs from a model's prompt handling.
pub trait PromptCodec: Send + Sync {
    /// Render a chat-completion request body and tokenize it.
    ///
    /// The argument is the raw JSON body because a chat template may depend on fields the typed
    /// request view discards, such as arbitrary chat_template_kwargs.
    ///
    /// # Errors
    /// A PromptError when the request does not match the model's template or the tokenizer
    /// fails.
    fn encode_chat(&self, request: &Value) -> Result<Vec<u32>, PromptError>;

    /// The text [PromptCodec::encode_chat] tokenizes for a request, where the codec builds one.
    ///
    /// The reply registry renders a probe conversation through it at load to learn which reply
    /// format the model writes (doc 11 T1). None (the default) is a codec that builds its ids
    /// without a text step of its own.
    fn render_text(&self, request: &Value) -> Option<Result<String, PromptError>> {
        let _ = request;
        None
    }

    /// Tokenize text with the caller's add_special_tokens choice.
    ///
    /// # Errors
    /// A PromptError when the tokenizer fails.
    fn encode_text(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, PromptError>;

    /// Decode ids back to text, or None when the tokenizer cannot.
    fn decode(&self, ids: &[u32]) -> Option<String>;

    /// The string spelling of one vocabulary id, or None when it is outside the vocabulary.
    fn token_str(&self, id: u32) -> Option<String>;

    /// Closes the generation prompt's thinking block in place, for a turn that must not reason,
    /// and says whether it could. The prompt keeps the conversation's own rendered prefix, so a
    /// prefix the server holds still covers it: re-rendering with a template's thinking switch
    /// may change the prior turns and cost the whole prefix cache. The next turn's rendering
    /// writes this turn's empty reasoning, so the close must spell it the same way, or the next
    /// prompt does not extend what the server holds.
    ///
    /// The default turns a trailing `<think>` into `</think>`, DeepSeek V4.1's non-thinking turn
    /// (`<｜Assistant｜></think>`). A model whose template writes an empty reasoning block
    /// differently overrides this. A prompt that does not end on a single-token `<think>` is
    /// left alone, and the server re-renders it with the template's own switch.
    fn close_thinking(&self, ids: &mut Vec<u32>) -> bool {
        let single = |text: &str| match self.encode_text(text, false) {
            Ok(tokens) if tokens.len() == 1 => tokens.first().copied(),
            _ => None,
        };
        let (Some(start), Some(end)) = (single("<think>"), single("</think>")) else {
            return false;
        };
        let Some(last) = ids.last_mut().filter(|last| **last == start) else {
            return false;
        };
        *last = end;
        true
    }

    /// Whether the generation prompt `ids` left a thinking block open, so the reply starts in
    /// the reasoning channel and runs to `</think>`.
    ///
    /// The default reads a prompt that ends on a single-token `<think>` (DeepSeek V4.1's and
    /// GLM's generation prompts). A template that writes more after the marker (Qwen's
    /// `<think>\n`) overrides this, or its reasoning reaches the client as answer text.
    fn opens_thinking(&self, ids: &[u32]) -> bool {
        match self.encode_text("<think>", false) {
            Ok(tokens) if tokens.len() == 1 => ids.last() == tokens.first(),
            _ => false,
        }
    }

    /// The control tokens a reply's text keeps when a request skips special tokens.
    ///
    /// A dialect whose response layer frames a tool call with markers that are control tokens of
    /// its tokenizer (Qwen4's `<tool_call>` and `</tool_call>`) names them here: a reply decoded
    /// without them leaves the layer a bare call body it cannot find, and the call reaches the
    /// client as text. Every other control token is still skipped. Empty by default.
    fn reply_markers(&self) -> Vec<u32> {
        Vec::new()
    }

    /// The model's image front end, when it has vision.
    ///
    /// This lives on the prompt codec because both are model-owned front ends selected together
    /// at startup; a model without vision returns None.
    fn vision_codec(&self) -> Option<Arc<dyn crate::vision::VisionCodec>> {
        None
    }

    /// What the prompt reads from a request. None keeps today's request handling (DeepSeek's
    /// scale), as hand-written codecs and dialects do.
    fn controls(&self) -> Option<&PromptControls> {
        None
    }
}
