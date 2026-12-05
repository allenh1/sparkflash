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

//! The reply probe: what a model's own prompt writes for one assistant turn.

use serde_json::{Value, json};
use sparkflash_model::prompt::PromptCodec;

use super::{ParsedCall, ReplyError, ReplyFormat};

/// The probe's tool name: no template spells it unless the conversation does.
pub(super) const TOOL: &str = "sparkflash_probe";
const REASONING: &str = "probe reasoning";
const CONTENT: &str = "probe content";

fn tools() -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": TOOL,
            "description": "Reply format probe.",
            "parameters": {
                "type": "object",
                "properties": {"probe_key": {"type": "string"}},
                "required": ["probe_key"],
            },
        },
    }])
}

/// The probe's tool, as an OpenAI function object.
pub(super) fn function() -> Value {
    tools()[0]["function"].clone()
}

fn arguments() -> Value {
    json!({"probe_key": "probe value"})
}

/// The generation prompt for the probe's user turn, and the conversation with the assistant's
/// turn written out; with reasoning or without.
fn requests(reasoning: bool) -> (Value, Value) {
    let kwargs = json!({"thinking": reasoning, "enable_thinking": reasoning});
    let user = json!({"role": "user", "content": "probe question"});
    let mut assistant = json!({
        "role": "assistant",
        "content": CONTENT,
        "tool_calls": [{
            "id": "call_probe",
            "type": "function",
            "function": {"name": TOOL, "arguments": arguments().to_string()},
        }],
    });
    if reasoning {
        assistant["reasoning_content"] = Value::from(REASONING);
    }
    let generation = json!({
        "messages": [user.clone()],
        "tools": tools(),
        "chat_template_kwargs": kwargs.clone(),
    });
    let mut written_kwargs = kwargs;
    written_kwargs["add_generation_prompt"] = Value::Bool(false);
    let written = json!({
        "messages": [user, assistant],
        "tools": tools(),
        "chat_template_kwargs": written_kwargs,
    });
    (generation, written)
}

/// The longest common prefix of two strings, on a character boundary.
fn common_prefix(left: &str, right: &str) -> usize {
    left.char_indices()
        .zip(right.chars())
        .find(|((_, a), b)| a != b)
        .map_or_else(|| left.len().min(right.len()), |((at, _), _)| at)
}

/// One assistant turn as the model's own prompt writes it (doc 11 T4): the generation prompt
/// for the turns before it, and the text the written turn adds past that prompt, cut at the first
/// stop as the engine stops there. That text is what the model was trained to reply.
#[derive(Debug, Clone)]
pub struct WrittenTurn {
    /// The generation prompt's text.
    pub generation: String,
    /// The reply: the turn past the generation prompt, cut at the first stop.
    pub reply: String,
}

impl WrittenTurn {
    /// The turn from the generation prompt's text and the written conversation's text.
    fn from_texts(generation: String, written: &str, stops: &[String]) -> Self {
        let mut reply = &written[common_prefix(&generation, written)..];
        if let Some(at) = stops
            .iter()
            .filter_map(|stop| reply.find(stop.as_str()))
            .min()
        {
            reply = &reply[..at];
        }
        Self {
            reply: reply.to_owned(),
            generation,
        }
    }

    /// Renders assistant message `turn` of `request` (an OpenAI chat body) through `codec`: the
    /// generation prompt for the messages before it, then those messages with it written out.
    /// `stops` are the spellings generation stops on ([super::stop_spellings]).
    ///
    /// # Errors
    ///
    /// The codec's refusal of either render, or a codec that builds no text.
    pub fn render(
        codec: &dyn PromptCodec,
        request: &Value,
        turn: usize,
        stops: &[String],
    ) -> Result<Self, String> {
        let messages = request
            .get("messages")
            .and_then(Value::as_array)
            .ok_or("the request has no messages")?;
        if messages
            .get(turn)
            .and_then(|message| message.get("role"))
            .and_then(Value::as_str)
            != Some("assistant")
        {
            return Err(format!("message {turn} is not an assistant turn"));
        }
        let mut generation = request.clone();
        generation["messages"] = Value::Array(messages[..turn].to_vec());
        let mut written = request.clone();
        written["messages"] = Value::Array(messages[..=turn].to_vec());
        if !written
            .get("chat_template_kwargs")
            .is_some_and(Value::is_object)
        {
            written["chat_template_kwargs"] = json!({});
        }
        written["chat_template_kwargs"]["add_generation_prompt"] = Value::Bool(false);
        let render = |request: &Value| -> Result<String, String> {
            codec
                .render_text(request)
                .ok_or_else(|| "the prompt builds its ids without a text step".to_owned())?
                .map_err(|error| error.to_string())
        };
        Ok(Self::from_texts(
            render(&generation)?,
            &render(&written)?,
            stops,
        ))
    }

    /// Whether `format` reads this reply from inside a reasoning block, and the text it reads.
    ///
    /// The reply starts inside a reasoning block when the generation prompt ends on the
    /// format's open spelling; a prompt that leaves the open to the reply has it read there.
    #[must_use]
    pub fn reading(&self, format: &ReplyFormat) -> (bool, &str) {
        let reply = self.reply.as_str();
        if let Some((open, _)) = format.think {
            if self.generation.trim_end().ends_with(open) {
                return (true, reply);
            }
            if let Some(rest) = reply.trim_start().strip_prefix(open) {
                return (true, rest);
            }
        }
        (false, reply)
    }
}

/// A probe's result: the reply the prompt writes for the probe turn.
#[derive(Debug)]
pub(super) struct Probe {
    /// The probe turn as the prompt writes it.
    turn: WrittenTurn,
    /// Whether the prompt kept the probe's reasoning.
    kept_reasoning: bool,
}

impl Probe {
    /// Renders the probe through `codec`, with reasoning, or without it when the prompt refuses
    /// reasoning in history.
    pub(super) fn run(codec: &dyn PromptCodec, stops: &[String]) -> Result<Self, ReplyError> {
        let render = |request: &Value| -> Result<String, String> {
            codec
                .render_text(request)
                .ok_or(())
                .map_err(|()| String::new())?
                .map_err(|error| error.to_string())
        };
        let (generation, written) = requests(true);
        if codec.render_text(&generation).is_none() {
            return Err(ReplyError::NoTextRender);
        }
        let first = render(&generation).and_then(|g| render(&written).map(|w| (g, w)));
        let (generation, written) = match first {
            Ok(texts) => texts,
            Err(with_reasoning) => {
                let (generation, written) = requests(false);
                render(&generation)
                    .and_then(|g| render(&written).map(|w| (g, w)))
                    .map_err(|without| {
                        ReplyError::RenderFailed(format!(
                            "with reasoning: {with_reasoning}; without: {without}"
                        ))
                    })?
            }
        };
        let turn = WrittenTurn::from_texts(generation, &written, stops);
        Ok(Self {
            kept_reasoning: turn.reply.contains(REASONING),
            turn,
        })
    }

    /// Whether the prompt writes the probe's call at all.
    pub(super) fn writes_the_call(&self) -> bool {
        self.turn.reply.contains(TOOL)
    }

    /// The reply text, for a refusal.
    pub(super) fn reply(&self) -> &str {
        &self.turn.reply
    }

    /// Whether `format` parses the probe's call back exactly, with its reasoning when the
    /// prompt kept it ([WrittenTurn::reading]).
    pub(super) fn matches(&self, format: &ReplyFormat) -> bool {
        let (thinking, reply) = self.turn.reading(format);
        let parsed = (format.parse)(reply, thinking);
        let call = ParsedCall {
            name: TOOL.to_owned(),
            arguments: arguments(),
        };
        parsed.calls == [call] && (!self.kept_reasoning || parsed.reasoning.trim() == REASONING)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use sparkflash_model::prompt::PromptError;

    use super::super::Reply;
    use super::*;

    /// A codec whose text is canned: the generation prompt, then the written turn.
    struct Canned {
        generation: String,
        written: String,
        /// Refuse a request that carries reasoning in history.
        refuse_reasoning: bool,
        seen: Mutex<usize>,
    }

    impl Canned {
        fn new(generation: &str, written: &str) -> Self {
            Self {
                generation: generation.to_owned(),
                written: written.to_owned(),
                refuse_reasoning: false,
                seen: Mutex::new(0),
            }
        }
    }

    impl PromptCodec for Canned {
        fn encode_chat(&self, _: &Value) -> Result<Vec<u32>, PromptError> {
            Ok(Vec::new())
        }
        fn render_text(&self, request: &Value) -> Option<Result<String, PromptError>> {
            *self.seen.lock().expect("lock") += 1;
            let messages = request["messages"].as_array().expect("messages");
            if self.refuse_reasoning
                && messages
                    .iter()
                    .any(|message| message.get("reasoning_content").is_some())
            {
                return Some(Err(PromptError::invalid(
                    "no reasoning in history",
                    None,
                    None,
                )));
            }
            Some(Ok(if messages.len() == 1 {
                self.generation.clone()
            } else {
                self.written.clone()
            }))
        }
        fn encode_text(&self, _: &str, _: bool) -> Result<Vec<u32>, PromptError> {
            Ok(Vec::new())
        }
        fn decode(&self, _: &[u32]) -> Option<String> {
            None
        }
        fn token_str(&self, id: u32) -> Option<String> {
            (id == 7).then(|| "<eos>".to_owned())
        }
    }

    struct Silent;

    impl PromptCodec for Silent {
        fn encode_chat(&self, _: &Value) -> Result<Vec<u32>, PromptError> {
            Ok(Vec::new())
        }
        fn encode_text(&self, _: &str, _: bool) -> Result<Vec<u32>, PromptError> {
            Ok(Vec::new())
        }
        fn decode(&self, _: &[u32]) -> Option<String> {
            None
        }
        fn token_str(&self, _: u32) -> Option<String> {
            None
        }
    }

    const FUNCTION_CALL: &str = "<tool_call>\n<function=sparkflash_probe>\n<parameter=probe_key>\nprobe value\n</parameter>\n</function>\n</tool_call>";

    fn function_turn() -> Canned {
        Canned::new(
            "<user>probe question<assistant><think>\n",
            &format!(
                "<user>probe question<assistant><think>\nprobe reasoning\n</think>\n\nprobe content\n{FUNCTION_CALL}<eos>\n"
            ),
        )
    }

    #[test]
    fn the_probe_takes_the_one_format_that_parses_the_call() {
        let reply = Reply::choose(&function_turn(), &[7], None).expect("a format");
        assert_eq!(reply.name(), "tool_call_function");
    }

    #[test]
    fn the_probe_cuts_the_reply_at_the_first_stop() {
        let codec = Canned::new(
            "<user>probe question<assistant><think>",
            "<user>probe question<assistant><think>probe reasoning</think>probe content\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"sparkflash_probe\">\n<｜DSML｜ parameter name=\"probe_key\" string=\"true\">probe value</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls><eos>",
        );
        assert_eq!(
            Reply::choose(&codec, &[7], None).expect("dsml").name(),
            "dsml"
        );
        // Without its stop the end-of-turn text follows the call block, which DSML refuses.
        assert!(matches!(
            Reply::choose(&codec, &[], None),
            Err(ReplyError::NoFormatMatched { .. })
        ));
    }

    #[test]
    fn the_probe_refuses_when_no_format_matches() {
        let codec = Canned::new("<a>", "<a>call sparkflash_probe(probe_key='probe value')");
        let refused = Reply::choose(&codec, &[], None).expect_err("no format");
        assert_eq!(
            refused.to_string(),
            "no reply format parses the model's probe tool call back (tried dsml, \
             tool_call_arg_key, tool_call_function, typed_messages); its reply renders as \
             \"call sparkflash_probe(probe_key='probe value')\""
        );
    }

    #[test]
    fn the_probe_rejects_a_reasoning_mismatch() {
        // The reasoning is written after the open the generation prompt does not end on, and
        // its close is spelled otherwise: the call parses but the reasoning does not.
        let codec = Canned::new(
            "<assistant>",
            &format!("<assistant><reason>probe reasoning</reason>probe content\n{FUNCTION_CALL}"),
        );
        assert!(matches!(
            Reply::choose(&codec, &[], None),
            Err(ReplyError::NoFormatMatched { .. })
        ));
    }

    #[test]
    fn a_layout_pick_must_be_one_of_the_matches() {
        assert_eq!(
            Reply::choose(&function_turn(), &[7], Some("tool_call_function"))
                .expect("named")
                .name(),
            "tool_call_function"
        );
        assert_eq!(
            Reply::choose(&function_turn(), &[7], Some("dsml"))
                .expect_err("dsml does not parse it"),
            ReplyError::NamedNotMatched {
                name: "dsml".to_owned(),
                matched: "tool_call_function".to_owned(),
            }
        );
        assert!(matches!(
            Reply::choose(&function_turn(), &[7], Some("hermes")),
            Err(ReplyError::Unknown(_))
        ));
    }

    #[test]
    fn a_prompt_that_never_writes_the_call_is_plain() {
        let codec = Canned::new("<user>q<assistant>", "<user>q<assistant>probe content<eos>");
        assert_eq!(
            Reply::choose(&codec, &[7], None).expect("plain").name(),
            "plain"
        );
        assert!(matches!(
            Reply::choose(&codec, &[7], Some("dsml")),
            Err(ReplyError::NamedNotMatched { .. })
        ));
    }

    /// A call is forced only where the model's own prompt opens its call as the format's
    /// forced opening does: a template that writes the call in a spelling the parser reads but
    /// the forced opening does not start (here a blank line after the function tag) keeps its
    /// format, and a forced tool_choice is refused by name.
    #[test]
    fn a_call_is_forced_only_where_the_template_opens_it_that_way() {
        let function = json!({
            "name": "f",
            "parameters": {"type": "object", "properties": {}, "required": []},
        });
        let reply = Reply::choose(&function_turn(), &[7], None).expect("a format");
        assert_eq!(
            reply.forced_call(&function).as_deref(),
            Ok("<tool_call>\n<function=f>\n")
        );
        assert_eq!(reply.open_call(), Ok("<tool_call>\n<function="));

        let loose = FUNCTION_CALL.replace("sparkflash_probe>\n", "sparkflash_probe>\n\n");
        let codec = Canned::new(
            "<user>probe question<assistant>",
            &format!("<user>probe question<assistant>probe content\n{loose}<eos>"),
        );
        let reply = Reply::choose(&codec, &[7], None).expect("the parser still reads it");
        assert_eq!(reply.name(), "tool_call_function");
        assert!(
            matches!(
                reply.forced_call(&function),
                Err(super::super::ForceError::Unverified { .. })
            ),
            "{:?}",
            reply.forced_call(&function)
        );
        assert!(matches!(
            reply.open_call(),
            Err(super::super::ForceError::Unverified { .. })
        ));
        assert_eq!(
            Reply::plain().forced_call(&function),
            Err(super::super::ForceError::Plain)
        );
    }

    #[test]
    fn the_probe_retries_without_reasoning_after_a_render_error() {
        let mut codec = Canned::new(
            "<user>probe question<assistant>",
            &format!("<user>probe question<assistant>probe content\n{FUNCTION_CALL}<eos>"),
        );
        codec.refuse_reasoning = true;
        assert_eq!(
            Reply::choose(&codec, &[7], None).expect("a format").name(),
            "tool_call_function"
        );
    }

    #[test]
    fn a_codec_without_a_text_step_is_refused_by_name() {
        assert_eq!(
            Reply::choose(&Silent, &[], None).expect_err("no text"),
            ReplyError::NoTextRender
        );
    }

    #[test]
    fn the_common_prefix_stops_on_a_character_boundary() {
        // é and è share their first byte; the prefix stops before either.
        assert_eq!(common_prefix("aé", "aè"), 1);
        assert_eq!(common_prefix("<｜A｜>x", "<｜B｜>x"), "<｜".len());
        assert_eq!(common_prefix("ab", "abc"), 2);
    }
}
