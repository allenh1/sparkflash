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

//! Inkling-2's output dialect: a model turn is a run of typed messages.
//!
//! The released template has no `<think>` block and no tool-call wrapper. A model turn is one or
//! more messages, each a role header, a content-type marker, a body and `<|end_message|>`:
//!
//! ```text
//! <|message_model|><|content_thinking|>reasoning<|end_message|>
//! <|message_model|><|content_text|>answer<|end_message|>
//! <|message_model|>lookup<|content_invoke_tool_json|>{"name":"lookup","args":{...}}<|end_message|>
//! <|content_model_end_sampling|>
//! ```
//!
//! The header may carry a name (a tool call's function), and the turn ends at
//! `<|content_model_end_sampling|>`, which the arm stops on before it reaches this layer. Every
//! marker is a special token, so the raw engine stream must keep them (the Inkling codec decodes
//! with special tokens) for this layer to see the structure at all; with them stripped a thinking
//! message and the answer arrive as one undifferentiated string.
//!
//! [`TypedMessagesStreamParser`] turns that stream into reasoning, content and tool calls; text outside
//! any message (a raw completion continuing plain text) is content. The parser holds back only
//! the bytes that could still become a marker, so a marker split across two deltas is never
//! emitted as text. A request with `skip_special_tokens: false` asked for the raw text, markers
//! included, and gets it unparsed.

use std::sync::Arc;

use futures::StreamExt;
use futures::stream::BoxStream;
use serde_json::Value;

use crate::engine::{
    Capabilities, ClusterStatsSnapshot, EngineEvent, EngineRequest, FinishReason, InferenceEngine,
    MissingCapability,
};
use crate::telemetry_types::{DeepSeekSparkRequestStats, OpenAiUsageWithCache};

const MESSAGE_MODEL: &str = "<|message_model|>";
const MESSAGE_USER: &str = "<|message_user|>";
const MESSAGE_SYSTEM: &str = "<|message_system|>";
const MESSAGE_TOOL: &str = "<|message_tool|>";
const CONTENT_TEXT: &str = "<|content_text|>";
const CONTENT_THINKING: &str = "<|content_thinking|>";
const CONTENT_INVOKE_JSON: &str = "<|content_invoke_tool_json|>";
const END_MESSAGE: &str = "<|end_message|>";
const END_SAMPLING: &str = "<|content_model_end_sampling|>";

/// The text that opens a forced call to `function` (an OpenAI function object), or None when its
/// name cannot be written. The name heads the message and is repeated, JSON-escaped, in the call
/// object, so a name that could spell a marker (an angle bracket, a bar) or a line break is
/// refused. There is no opening common to every tool: the message names its tool first.
pub fn forced_call(function: &Value) -> Option<String> {
    let name = function
        .get("name")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty() && !name.contains(['<', '>', '|', '\n', '\r']))?;
    let quoted = serde_json::to_string(name).ok()?;
    Some(format!(
        "{MESSAGE_MODEL}{name}{CONTENT_INVOKE_JSON}{{\"name\":{quoted},\"args\":{{"
    ))
}

/// The content markers that open a body this layer shows as visible text.
const OTHER_CONTENT: &[&str] = &[
    "<|content_invoke_tool_text|>",
    "<|content_xml|>",
    "<|content_tool_error|>",
    "<|content_image|>",
];

/// Every marker the parser acts on, for the held-back tail.
pub(crate) const MARKERS: &[&str] = &[
    MESSAGE_MODEL,
    MESSAGE_USER,
    MESSAGE_SYSTEM,
    MESSAGE_TOOL,
    CONTENT_TEXT,
    CONTENT_THINKING,
    CONTENT_INVOKE_JSON,
    END_MESSAGE,
    END_SAMPLING,
    "<|content_invoke_tool_text|>",
    "<|content_xml|>",
    "<|content_tool_error|>",
    "<|content_image|>",
];

/// One parsed Inkling answer fragment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypedMessagesEvent {
    /// A fragment of a thinking message.
    Reasoning(String),
    /// Visible answer text.
    Content(String),
    /// A complete tool call, with its arguments as the OpenAI JSON string.
    ToolCall {
        /// Position of this call among the answer's calls.
        index: usize,
        /// The function the model named.
        name: String,
        /// The arguments object, serialised as a JSON string.
        arguments: String,
    },
}

/// Where in a turn the stream is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Section {
    /// Outside any message: a raw continuation, shown as content.
    Outside,
    /// After a role marker and before its content marker: the header's name.
    Header,
    /// A thinking body.
    Thinking,
    /// A text body.
    Text,
    /// A JSON tool invocation body, held until the message closes.
    Invoke,
    /// Any other body, shown as content.
    Other,
}

/// Parses one invocation body, `{"name": ..., "args": {...}}`, into the call's name and its
/// arguments as a JSON string.
///
/// The name in the body wins over the header's; a body that is not that object is not a call.
#[must_use]
pub fn parse_invocation(header: &str, body: &str) -> Option<(String, String)> {
    let value: Value = serde_json::from_str(body.trim()).ok()?;
    let object = value.as_object()?;
    let name = object
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or_else(|| header.trim());
    if name.is_empty() {
        return None;
    }
    let arguments = match object.get("args") {
        None | Some(Value::Null) => "{}".to_owned(),
        Some(args @ Value::Object(_)) => serde_json::to_string(args).ok()?,
        Some(_) => return None,
    };
    Some((name.to_owned(), arguments))
}

/// The incremental Inkling answer parser.
#[derive(Debug)]
pub struct TypedMessagesStreamParser {
    section: Section,
    /// Bytes not yet attributed: at most a tail that could still become a marker.
    buffer: String,
    /// The current message's header name.
    header: String,
    /// The current invocation's body.
    invoke: String,
    calls: usize,
    /// Whether an invocation becomes a call; false keeps its text as content (D183: tool calls only when tools were offered).
    lift: bool,
}

impl Default for TypedMessagesStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl TypedMessagesStreamParser {
    /// A parser for one answer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            section: Section::Outside,
            buffer: String::new(),
            header: String::new(),
            invoke: String::new(),
            calls: 0,
            lift: true,
        }
    }

    /// A parser that lifts calls only when `lift` (the request offered tools); otherwise an
    /// invocation stays content, as a decode without special tokens spells it (D183).
    #[must_use]
    pub fn lifting(mut self, lift: bool) -> Self {
        self.lift = lift;
        self
    }

    /// How many complete tool calls the answer has emitted.
    #[must_use]
    pub fn calls(&self) -> usize {
        self.calls
    }

    /// Attributes plain text to the current section.
    fn text(&mut self, text: &str, events: &mut Vec<TypedMessagesEvent>) {
        if text.is_empty() {
            return;
        }
        match self.section {
            Section::Thinking => push(events, TypedMessagesEvent::Reasoning(text.to_owned())),
            Section::Outside | Section::Text | Section::Other => {
                push(events, TypedMessagesEvent::Content(text.to_owned()));
            }
            Section::Header => self.header.push_str(text),
            Section::Invoke => self.invoke.push_str(text),
        }
    }

    /// Applies one complete marker.
    fn marker(&mut self, marker: &str, events: &mut Vec<TypedMessagesEvent>) {
        match marker {
            MESSAGE_MODEL | MESSAGE_USER | MESSAGE_SYSTEM | MESSAGE_TOOL => {
                self.close_invoke(events);
                self.section = Section::Header;
                self.header.clear();
            }
            CONTENT_THINKING => self.section = Section::Thinking,
            CONTENT_TEXT => self.section = Section::Text,
            CONTENT_INVOKE_JSON => {
                self.section = Section::Invoke;
                self.invoke.clear();
            }
            END_MESSAGE | END_SAMPLING => {
                self.close_invoke(events);
                self.section = Section::Outside;
            }
            _ if OTHER_CONTENT.contains(&marker) => self.section = Section::Other,
            _ => {}
        }
    }

    /// Ends an invocation body: a call when it parses, visible text when it does not.
    fn close_invoke(&mut self, events: &mut Vec<TypedMessagesEvent>) {
        if self.section != Section::Invoke {
            return;
        }
        let body = std::mem::take(&mut self.invoke);
        if !self.lift {
            // No tools offered: the invocation is text, as a decode without special tokens
            // spells it (the header's name, then the body).
            push(
                events,
                TypedMessagesEvent::Content(format!("{}{body}", self.header)),
            );
            self.section = Section::Outside;
            return;
        }
        match parse_invocation(&self.header, &body) {
            Some((name, arguments)) => {
                events.push(TypedMessagesEvent::ToolCall {
                    index: self.calls,
                    name,
                    arguments,
                });
                self.calls += 1;
            }
            // A body this arm cannot read stays visible: dropping it would lose the model's
            // answer, and inventing a call is worse.
            None => push(
                events,
                TypedMessagesEvent::Content(format!("{}{CONTENT_INVOKE_JSON}{body}", self.header)),
            ),
        }
        self.section = Section::Outside;
    }

    /// Feeds one engine delta, returning the fragments that are now unambiguous.
    pub fn feed(&mut self, text: &str) -> Vec<TypedMessagesEvent> {
        self.buffer.push_str(text);
        let mut events = Vec::new();
        loop {
            let Some(start) = self.buffer.find("<|") else {
                // A trailing `<` may open the next delta's marker: hold it back.
                let keep = usize::from(self.buffer.ends_with('<'));
                let pending: String = self.buffer.drain(..self.buffer.len() - keep).collect();
                self.text(&pending, &mut events);
                break;
            };
            let before = self.buffer[..start].to_owned();
            self.text(&before, &mut events);
            self.buffer.drain(..start);
            if let Some(marker) = MARKERS
                .iter()
                .find(|marker| self.buffer.starts_with(**marker))
            {
                self.buffer.drain(..marker.len());
                self.marker(marker, &mut events);
                continue;
            }
            if MARKERS
                .iter()
                .any(|marker| marker.starts_with(self.buffer.as_str()))
            {
                // A marker may still be arriving: hold the tail for the next delta.
                break;
            }
            // `<|` that is not a marker is the model's text.
            self.buffer.drain(..2);
            self.text("<|", &mut events);
        }
        events
    }

    /// Flushes the held-back tail at end of stream.
    pub fn finish(&mut self) -> Vec<TypedMessagesEvent> {
        let mut events = Vec::new();
        let pending = std::mem::take(&mut self.buffer);
        self.text(&pending, &mut events);
        if self.section == Section::Invoke {
            // An invocation the stream cut off (a length stop) is not a call.
            let body = std::mem::take(&mut self.invoke);
            push(
                &mut events,
                TypedMessagesEvent::Content(format!("{}{CONTENT_INVOKE_JSON}{body}", self.header)),
            );
            self.section = Section::Outside;
        }
        events
    }
}

/// Appends an event, merging it into the previous one of the same kind.
fn push(events: &mut Vec<TypedMessagesEvent>, event: TypedMessagesEvent) {
    match (events.last_mut(), event) {
        (Some(TypedMessagesEvent::Reasoning(last)), TypedMessagesEvent::Reasoning(text))
        | (Some(TypedMessagesEvent::Content(last)), TypedMessagesEvent::Content(text)) => {
            last.push_str(&text)
        }
        (_, event) => events.push(event),
    }
}

/// Wraps an engine that serves Inkling-2 and splits its typed messages into the API's channels.
pub struct TypedMessagesReplyEngine {
    inner: Arc<dyn InferenceEngine>,
}

impl TypedMessagesReplyEngine {
    /// Wraps an engine serving Inkling-2.
    #[must_use]
    pub fn new(inner: Arc<dyn InferenceEngine>) -> Self {
        Self { inner }
    }

    /// Wraps an engine as a shared trait object.
    #[must_use]
    pub fn layer(inner: Arc<dyn InferenceEngine>) -> Arc<dyn InferenceEngine> {
        Arc::new(Self::new(inner))
    }
}

impl InferenceEngine for TypedMessagesReplyEngine {
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    fn generate(&self, request: EngineRequest) -> BoxStream<'static, EngineEvent> {
        let raw = !request.skip_special_tokens;
        let inner = Arc::clone(&self.inner);
        if raw {
            // The client reads the raw reply: a forced call's opening leads its first text.
            let mut prefix = request.reply_prefix.clone();
            let events = inner.generate(request);
            return Box::pin(events.map(move |event| match event {
                EngineEvent::ContentDelta(text) => {
                    EngineEvent::ContentDelta(super::prefixed(prefix.take(), text))
                }
                other => other,
            }));
        }
        // Every marker is a special token, and the device arm decodes by the request's flag: the
        // inner engine keeps them whatever the client asked, or a thinking message, the answer
        // and a call's JSON arrive here as one string and no reasoning or call is ever seen.
        let mut request = request;
        request.skip_special_tokens = false;
        let lift = request.tools_offered;
        Box::pin(async_stream::stream! {
            let mut parser = TypedMessagesStreamParser::new().lifting(lift);
            // A forced call's opening ends the prompt: the parser reads it ahead of the reply.
            let mut prefix = request.reply_prefix.clone();
            let mut events = inner.generate(request);
            let mut finished: Option<(
                FinishReason,
                OpenAiUsageWithCache,
                Box<DeepSeekSparkRequestStats>,
            )> = None;
            while let Some(event) = events.next().await {
                match event {
                    EngineEvent::ContentDelta(text) => {
                        let text = super::prefixed(prefix.take(), text);
                        for parsed in parser.feed(&text) {
                            yield inkling_engine_event(parsed);
                        }
                    }
                    EngineEvent::Finished {
                        finish_reason,
                        usage,
                        stats,
                    } => finished = Some((finish_reason, usage, stats)),
                    EngineEvent::Error { .. } => {
                        yield event;
                        return;
                    }
                    other => yield other,
                }
            }
            if let Some(prefix) = prefix.take() {
                for parsed in parser.feed(&prefix) {
                    yield inkling_engine_event(parsed);
                }
            }
            for parsed in parser.finish() {
                yield inkling_engine_event(parsed);
            }
            if let Some((finish_reason, usage, stats)) = finished {
                let finish_reason = if parser.calls() > 0 {
                    FinishReason::ToolCalls
                } else {
                    finish_reason
                };
                yield EngineEvent::Finished {
                    finish_reason,
                    usage,
                    stats,
                };
            }
        })
    }

    fn vocab_size(&self) -> Option<usize> {
        self.inner.vocab_size()
    }

    fn independent_choices(&self) -> bool {
        self.inner.independent_choices()
    }

    fn cluster_stats(&self) -> ClusterStatsSnapshot {
        self.inner.cluster_stats()
    }

    fn capabilities(&self) -> Capabilities {
        self.inner.capabilities()
    }

    fn health(&self) -> Result<(), String> {
        self.inner.health()
    }

    fn validate_request(&self, request: &EngineRequest) -> Result<(), MissingCapability> {
        self.inner.validate_request(request)
    }
}

fn inkling_engine_event(event: TypedMessagesEvent) -> EngineEvent {
    match event {
        TypedMessagesEvent::Reasoning(text) => EngineEvent::ReasoningDelta(text),
        TypedMessagesEvent::Content(text) => EngineEvent::ContentDelta(text),
        TypedMessagesEvent::ToolCall {
            index,
            name,
            arguments,
        } => EngineEvent::ToolCallDelta {
            index,
            id: Some(format!("call_{index}")),
            name: Some(name),
            arguments_delta: arguments,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect(events: Vec<TypedMessagesEvent>) -> (String, String, Vec<(usize, String, String)>) {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        for event in events {
            match event {
                TypedMessagesEvent::Reasoning(text) => reasoning.push_str(&text),
                TypedMessagesEvent::Content(text) => content.push_str(&text),
                TypedMessagesEvent::ToolCall {
                    index,
                    name,
                    arguments,
                } => calls.push((index, name, arguments)),
            }
        }
        (reasoning, content, calls)
    }

    fn parse_all(pieces: &[&str]) -> (String, String, Vec<(usize, String, String)>) {
        let mut parser = TypedMessagesStreamParser::new();
        let mut events = Vec::new();
        for piece in pieces {
            events.extend(parser.feed(piece));
        }
        events.extend(parser.finish());
        collect(events)
    }

    #[test]
    fn a_thinking_message_and_a_text_message_split_into_their_channels() {
        let (reasoning, content, calls) = parse_all(&[
            "<|message_model|><|content_thinking|>The user asks for the capital.<|end_message|>",
            "<|message_model|><|content_text|>Paris<|end_message|>",
        ]);
        assert_eq!(reasoning, "The user asks for the capital.");
        assert_eq!(content, "Paris");
        assert!(calls.is_empty());
    }

    #[test]
    fn a_marker_split_across_deltas_is_never_text() {
        let (reasoning, content, _) = parse_all(&[
            "<|message_mo",
            "del|><|content_thi",
            "nking|>hm<|end_mes",
            "sage|><|message_model|><|content_text|>4<|end_message|>",
        ]);
        assert_eq!(reasoning, "hm");
        assert_eq!(content, "4");
    }

    #[test]
    fn a_marker_split_after_its_first_character_is_never_text() {
        // The reply corpus gate (doc 11 T4) streamed one character at a time: a delta ending on
        // the `<` of the next marker was let through as text.
        let (reasoning, content, _) = parse_all(&[
            "<",
            "|message_model|><|content_thinking|>hm<",
            "|end_message|><|message_model|><|content_text|>4<",
            "|end_message|>",
        ]);
        assert_eq!(reasoning, "hm");
        assert_eq!(content, "4");
    }

    #[test]
    fn an_invocation_becomes_a_tool_call() {
        let (_, content, calls) = parse_all(&[
            "<|message_model|><|content_text|>Looking.<|end_message|>",
            "<|message_model|>lookup<|content_invoke_tool_json|>",
            r#"{"name":"lookup","args":{"city":"Paris","n":2}}<|end_message|>"#,
        ]);
        assert_eq!(content, "Looking.");
        assert_eq!(
            calls,
            [(
                0,
                "lookup".to_owned(),
                r#"{"city":"Paris","n":2}"#.to_owned()
            )]
        );
    }

    #[test]
    fn an_unreadable_or_unterminated_invocation_stays_visible() {
        let (_, content, calls) =
            parse_all(&["<|message_model|>f<|content_invoke_tool_json|>not json<|end_message|>"]);
        assert!(calls.is_empty());
        assert_eq!(content, "f<|content_invoke_tool_json|>not json");
        let (_, content, calls) =
            parse_all(&["<|message_model|>f<|content_invoke_tool_json|>{\"name\":"]);
        assert!(calls.is_empty());
        assert_eq!(content, "f<|content_invoke_tool_json|>{\"name\":");
    }

    #[test]
    fn plain_continuation_text_is_content_and_a_literal_bracket_survives() {
        let (reasoning, content, _) = parse_all(&[" Paris. It is <|", "x|> a city"]);
        assert_eq!(reasoning, "");
        assert_eq!(content, " Paris. It is <|x|> a city");
    }

    #[test]
    fn a_stream_cut_inside_the_thinking_stays_reasoning() {
        let (reasoning, content, _) =
            parse_all(&["<|message_model|><|content_thinking|>still thinking"]);
        assert_eq!(reasoning, "still thinking");
        assert_eq!(content, "");
    }

    #[test]
    fn the_adapter_reports_a_call_as_the_finish_reason_and_raw_requests_pass_through() {
        use crate::engine::MockEngine;

        let pieces = [
            "<|message_model|><|content_thinking|>I should look.<|end_message|>",
            "<|message_model|>read<|content_invoke_tool_json|>",
            r#"{"name":"read","args":{"path":"src/lib.rs"}}<|end_message|>"#,
        ];
        let engine = MockEngine::new("inkling")
            .content(&pieces)
            .with_finish_reason(FinishReason::Stop);
        let engine = TypedMessagesReplyEngine::new(Arc::new(engine));
        let request = crate::engine::test_request("inkling", true);
        let events = futures::executor::block_on(engine.generate(request).collect::<Vec<_>>());
        let mut reasoning = String::new();
        let mut calls = Vec::new();
        let mut finish = None;
        for event in events {
            match event {
                EngineEvent::ReasoningDelta(text) => reasoning.push_str(&text),
                EngineEvent::ToolCallDelta {
                    name,
                    arguments_delta,
                    ..
                } => calls.push((name, arguments_delta)),
                EngineEvent::Finished { finish_reason, .. } => finish = Some(finish_reason),
                _ => {}
            }
        }
        assert_eq!(reasoning, "I should look.");
        assert_eq!(
            calls,
            [(
                Some("read".to_owned()),
                r#"{"path":"src/lib.rs"}"#.to_owned()
            )]
        );
        assert_eq!(finish, Some(FinishReason::ToolCalls));

        let engine = MockEngine::new("inkling").content(&pieces);
        let engine = TypedMessagesReplyEngine::new(Arc::new(engine));
        let mut request = crate::engine::test_request("inkling", true);
        request.skip_special_tokens = false;
        let events = futures::executor::block_on(engine.generate(request).collect::<Vec<_>>());
        let raw: String = events
            .into_iter()
            .filter_map(|event| match event {
                EngineEvent::ContentDelta(text) => Some(text),
                _ => None,
            })
            .collect();
        assert_eq!(raw, pieces.concat());
    }

    /// An engine that decodes as the device arm does: special tokens dropped when the request
    /// asks for that, so the markers reach the layer only if it asked for them.
    struct ByTheFlag(crate::engine::MockEngine);

    impl InferenceEngine for ByTheFlag {
        fn model_id(&self) -> &str {
            self.0.model_id()
        }

        fn generate(&self, request: EngineRequest) -> BoxStream<'static, EngineEvent> {
            let skip = request.skip_special_tokens;
            Box::pin(self.0.generate(request).map(move |event| {
                match event {
                    EngineEvent::ContentDelta(text) if skip => EngineEvent::ContentDelta(
                        MARKERS
                            .iter()
                            .fold(text, |text, marker| text.replace(marker, "")),
                    ),
                    other => other,
                }
            }))
        }

        fn cluster_stats(&self) -> ClusterStatsSnapshot {
            self.0.cluster_stats()
        }
    }

    #[test]
    fn the_adapter_asks_the_engine_for_its_markers() {
        let pieces = [
            "<|message_model|><|content_thinking|>I should look.<|end_message|>",
            "<|message_model|><|content_text|>Looking.<|end_message|>",
            "<|message_model|>read<|content_invoke_tool_json|>",
            r#"{"name":"read","args":{"path":"src/lib.rs"}}<|end_message|>"#,
        ];
        let engine = crate::engine::MockEngine::new("inkling")
            .content(&pieces)
            .with_finish_reason(FinishReason::Stop);
        let engine = TypedMessagesReplyEngine::new(Arc::new(ByTheFlag(engine)));
        let request = crate::engine::test_request("inkling", true);
        assert!(request.skip_special_tokens);
        let events = futures::executor::block_on(engine.generate(request).collect::<Vec<_>>());
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
        for event in events {
            match event {
                EngineEvent::ReasoningDelta(text) => reasoning.push_str(&text),
                EngineEvent::ContentDelta(text) => content.push_str(&text),
                EngineEvent::ToolCallDelta { name, .. } => calls.push(name),
                _ => {}
            }
        }
        assert_eq!(reasoning, "I should look.");
        assert_eq!(content, "Looking.");
        assert_eq!(calls, [Some("read".to_owned())]);
    }
}
