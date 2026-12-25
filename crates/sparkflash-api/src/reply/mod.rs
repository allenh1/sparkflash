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

//! Reply parsers, named by the format a model writes its reply in, and the registry that picks
//! a model's format at load.
//!
//! A model's raw output carries its reasoning, its answer and its tool calls in one text stream;
//! each format here splits that stream back into the engine's reasoning, content and tool-call
//! events. A format is a grammar, not a model: several models may write the same one.
//!
//! * [dsml]: DeepSeek's `<｜DSML｜ calls>` blocks, parsed at the router.
//! * [tool_call_arg_key][]: `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`.
//! * [tool_call_function][]: `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`.
//! * [typed_messages]: typed model messages with a JSON invocation body.
//!
//! [tool_block] is the `<tool_call>` block framing the two `tool_call_*` formats share.
//!
//! No model names its format in Rust. [Reply::choose] renders one probe conversation through the
//! model's own prompt (its template, or its dialect) and keeps the format that parses the probe's
//! reasoning and tool call back; a layout's `[reply] format` only settles a tie (doc 11 T1).

pub mod dsml;
pub mod plain;
mod probe;

pub use probe::WrittenTurn;
pub mod tool_block;
pub mod tool_call_arg_key;
pub mod tool_call_function;
pub mod typed_messages;

use std::sync::Arc;

use serde_json::Value;
use sparkflash_model::prompt::PromptCodec;
use thiserror::Error;

use crate::engine::InferenceEngine;

use self::tool_block::{CALL_CLOSE, CALL_OPEN};

/// The reasoning block's spellings, which the model crate states once.
pub use sparkflash_model::prompt::{THINK_CLOSE, THINK_OPEN};

/// A whole reply split into the channels the API exposes.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Parsed {
    /// The reasoning channel.
    pub reasoning: String,
    /// Visible answer text.
    pub content: String,
    /// Tool calls, in the order the reply wrote them.
    pub calls: Vec<ParsedCall>,
}

/// One tool call of a [Parsed] reply.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedCall {
    /// The function's name.
    pub name: String,
    /// The arguments, as JSON (a string when the format's text was not JSON).
    pub arguments: Value,
}

impl ParsedCall {
    fn new(name: String, arguments: &str) -> Self {
        let arguments =
            serde_json::from_str(arguments).unwrap_or_else(|_| Value::String(arguments.to_owned()));
        Self { name, arguments }
    }
}

/// One reply format: its grammar's spellings and its whole-reply parse.
///
/// The engine layer a format's replies are read by: it wraps the base engine, and the flag says
/// the wrapped engine already splits the reasoning channel (`Layer::CallsOnly`).
pub type EngineLayer = fn(Arc<dyn InferenceEngine>, bool) -> Arc<dyn InferenceEngine>;

#[derive(Debug)]
pub struct ReplyFormat {
    /// The name a layout's `[reply] format` and the boot line use.
    pub name: &'static str,
    /// The reasoning block's open and close spellings, when the format has one.
    pub think: Option<(&'static str, &'static str)>,
    /// The spellings the format's parser acts on, which a decoded reply must keep.
    pub markers: &'static [&'static str],
    /// Whether the parser reads every special token of the reply (its markers are the turn's
    /// structure), so the host decode keeps special tokens rather than skipping them.
    pub keeps_special_tokens: bool,
    /// Whether the router parses this format (DSML) rather than a layer around the engine.
    pub at_router: bool,
    /// Parses a whole reply; `thinking` says the reply starts inside an open reasoning block.
    pub parse: fn(&str, bool) -> Parsed,
    /// Parses a reply streamed in `pieces`, through the format's stream parser, as served
    /// (doc 11 T4); refuses where that parser refuses the stream. Concatenated, the pieces
    /// must parse as [Self::parse] parses their whole text.
    pub stream: fn(&[&str], bool) -> Result<Parsed, String>,
    /// The engine layer that reads this format's replies, or None where the router parses them.
    /// The flag says the wrapped engine already splits the reasoning channel ([Layer::CallsOnly]).
    pub layer: Option<EngineLayer>,
    /// The text that opens a forced call to one function (an OpenAI function object), or None
    /// when the function's name cannot be written in this format (doc 11 T2).
    pub forced_call: fn(&Value) -> Option<String>,
    /// The text that opens a call to any offered tool (`tool_choice` "required"), or None when
    /// the format names the tool before anything every call shares.
    pub open_call: Option<&'static str>,
}

/// The spellings of the ids generation stops on, as `codec` writes them: where a written turn's
/// reply ends ([WrittenTurn]).
#[must_use]
pub fn stop_spellings(codec: &dyn PromptCodec, stops: &[u32]) -> Vec<String> {
    stops
        .iter()
        .filter_map(|id| codec.token_str(*id))
        .filter(|spelling| !spelling.is_empty())
        .collect()
}

/// `text` with a forced call's opening in front of it, when there is one still to read.
pub(crate) fn prefixed(prefix: Option<String>, text: String) -> String {
    match prefix {
        Some(prefix) => prefix + &text,
        None => text,
    }
}

/// The names of `function`'s required parameters, in the schema's order.
pub(crate) fn required_parameters(function: &Value) -> Vec<&str> {
    function
        .get("parameters")
        .and_then(|parameters| parameters.get("required"))
        .and_then(Value::as_array)
        .map(|required| required.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default()
}

/// What the engine a reply layer wraps already does with the reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layer {
    /// The engine streams the raw reply: the layer splits reasoning, content and calls.
    Full,
    /// The engine splits the reasoning channel itself (the device driver closes it on the
    /// `</think>` id): the layer lifts only the calls out of the content. A format whose
    /// reasoning is not a `</think>` channel (typed messages) still takes its full layer.
    CallsOnly,
}

fn layer_arg_key(engine: Arc<dyn InferenceEngine>, calls_only: bool) -> Arc<dyn InferenceEngine> {
    if calls_only {
        tool_call_arg_key::ArgKeyReplyEngine::calls(engine)
    } else {
        tool_call_arg_key::ArgKeyReplyEngine::layer(engine)
    }
}

fn layer_function(engine: Arc<dyn InferenceEngine>, calls_only: bool) -> Arc<dyn InferenceEngine> {
    if calls_only {
        tool_call_function::FunctionReplyEngine::calls(engine)
    } else {
        tool_call_function::FunctionReplyEngine::layer(engine)
    }
}

fn layer_typed_messages(
    engine: Arc<dyn InferenceEngine>,
    _calls_only: bool,
) -> Arc<dyn InferenceEngine> {
    typed_messages::TypedMessagesReplyEngine::layer(engine)
}

/// Every reply format the server parses.
pub static FORMATS: [ReplyFormat; 4] = [
    ReplyFormat {
        name: "dsml",
        think: Some((THINK_OPEN, THINK_CLOSE)),
        markers: &[],
        keeps_special_tokens: false,
        at_router: true,
        parse: parse_dsml,
        stream: stream_dsml,
        layer: None,
        forced_call: dsml::forced_call,
        open_call: Some(dsml::OPEN_CALL),
    },
    ReplyFormat {
        name: "tool_call_arg_key",
        think: Some((THINK_OPEN, THINK_CLOSE)),
        markers: &[CALL_OPEN, CALL_CLOSE],
        keeps_special_tokens: false,
        at_router: false,
        parse: parse_arg_key,
        stream: stream_arg_key,
        layer: Some(layer_arg_key),
        forced_call: tool_call_arg_key::forced_call,
        open_call: Some(tool_call_arg_key::OPEN_CALL),
    },
    ReplyFormat {
        name: "tool_call_function",
        think: Some((THINK_OPEN, THINK_CLOSE)),
        markers: &[CALL_OPEN, CALL_CLOSE],
        keeps_special_tokens: false,
        at_router: false,
        parse: parse_function,
        stream: stream_function,
        layer: Some(layer_function),
        forced_call: tool_call_function::forced_call,
        open_call: Some(tool_call_function::OPEN_CALL),
    },
    ReplyFormat {
        name: "typed_messages",
        think: None,
        markers: typed_messages::MARKERS,
        keeps_special_tokens: true,
        at_router: false,
        parse: parse_typed_messages,
        stream: stream_typed_messages,
        layer: Some(layer_typed_messages),
        forced_call: typed_messages::forced_call,
        open_call: None,
    },
];

/// DSML has no reasoning grammar of its own: the reasoning block is closed by `</think>` ahead
/// of the answer, as the device splits it.
fn parse_dsml(text: &str, thinking: bool) -> Parsed {
    let (reasoning, rest) = if thinking {
        match text.find(THINK_CLOSE) {
            Some(index) => (&text[..index], &text[index + THINK_CLOSE.len()..]),
            None => (text, ""),
        }
    } else {
        ("", text)
    };
    let mut parsed = Parsed {
        reasoning: reasoning.to_owned(),
        content: rest.to_owned(),
        calls: Vec::new(),
    };
    if let Some(completion) = dsml::parse_completion(rest) {
        parsed.content = completion.content;
        parsed.calls = completion
            .tool_calls
            .into_iter()
            .map(|call| ParsedCall::new(call.name, &call.arguments))
            .collect();
    }
    parsed
}

/// DSML streamed as the router reads it: the reasoning ends at the first `</think>` (the
/// device's split), and the rest goes piece by piece through the router's DSML stream parser.
fn stream_dsml(pieces: &[&str], thinking: bool) -> Result<Parsed, String> {
    use dsml::{StreamToolEvent, ToolCallStreamParser};
    let mut parsed = Parsed::default();
    let mut parser = ToolCallStreamParser::new();
    let mut held = String::new();
    let mut reasoning = thinking;
    let mut events = Vec::new();
    let refused = |refusal: dsml::StreamToolRefusal| refusal.message;
    for piece in pieces {
        let piece = if reasoning {
            held.push_str(piece);
            let Some(index) = held.find(THINK_CLOSE) else {
                continue;
            };
            reasoning = false;
            parsed.reasoning = held[..index].to_owned();
            held.split_off(index + THINK_CLOSE.len())
        } else {
            (*piece).to_owned()
        };
        events.extend(parser.feed(&piece).map_err(refused)?);
    }
    if reasoning {
        parsed.reasoning = held;
    }
    events.extend(parser.finish().map_err(refused)?);
    let mut arguments: Vec<String> = Vec::new();
    for event in events {
        match event {
            StreamToolEvent::Content(text) => parsed.content.push_str(&text),
            StreamToolEvent::CallStart { index, name } => {
                if index != parsed.calls.len() {
                    return Err(format!("call {index} started out of order"));
                }
                parsed.calls.push(ParsedCall {
                    name,
                    arguments: Value::Null,
                });
                arguments.push(String::new());
            }
            StreamToolEvent::ArgumentsDelta {
                index,
                arguments_delta,
            } => arguments
                .get_mut(index)
                .ok_or_else(|| format!("arguments for call {index} before its start"))?
                .push_str(&arguments_delta),
        }
    }
    for (call, text) in parsed.calls.iter_mut().zip(arguments) {
        call.arguments = ParsedCall::new(String::new(), &text).arguments;
    }
    Ok(parsed)
}

fn parse_arg_key(text: &str, thinking: bool) -> Parsed {
    stream_arg_key(&[text], thinking).unwrap_or_default()
}

fn stream_arg_key(pieces: &[&str], thinking: bool) -> Result<Parsed, String> {
    use tool_call_arg_key::{ArgKeyEvent, ArgKeyStreamParser};
    let mut parser = ArgKeyStreamParser::new(thinking);
    let mut events: Vec<ArgKeyEvent> = pieces.iter().flat_map(|piece| parser.feed(piece)).collect();
    events.extend(parser.finish());
    let mut parsed = Parsed::default();
    for event in events {
        match event {
            ArgKeyEvent::Reasoning(text) => parsed.reasoning.push_str(&text),
            ArgKeyEvent::Content(text) => parsed.content.push_str(&text),
            ArgKeyEvent::ToolCall {
                name, arguments, ..
            } => parsed.calls.push(ParsedCall::new(name, &arguments)),
        }
    }
    Ok(parsed)
}

fn stream_function(pieces: &[&str], thinking: bool) -> Result<Parsed, String> {
    use tool_call_function::{FunctionEvent, FunctionStreamParser};
    let mut parser = FunctionStreamParser::new(thinking);
    let mut events: Vec<FunctionEvent> =
        pieces.iter().flat_map(|piece| parser.feed(piece)).collect();
    events.extend(parser.finish());
    let mut parsed = Parsed::default();
    for event in events {
        match event {
            FunctionEvent::Reasoning(text) => parsed.reasoning.push_str(&text),
            FunctionEvent::Content(text) => parsed.content.push_str(&text),
            FunctionEvent::ArgumentFragment {
                name, arguments, ..
            } => parsed.calls.push(ParsedCall::new(name, &arguments)),
        }
    }
    Ok(parsed)
}

fn parse_function(text: &str, thinking: bool) -> Parsed {
    let completion = tool_call_function::parse_completion(text, thinking);
    Parsed {
        reasoning: completion.reasoning,
        content: completion.content,
        calls: completion
            .tool_calls
            .into_iter()
            .map(|call| ParsedCall::new(call.name, &call.arguments))
            .collect(),
    }
}

/// Typed messages mark their reasoning with a message type, so `thinking` does not apply.
fn parse_typed_messages(text: &str, thinking: bool) -> Parsed {
    stream_typed_messages(&[text], thinking).unwrap_or_default()
}

fn stream_typed_messages(pieces: &[&str], _thinking: bool) -> Result<Parsed, String> {
    use typed_messages::{TypedMessagesEvent, TypedMessagesStreamParser};
    let mut parser = TypedMessagesStreamParser::new();
    let mut events: Vec<TypedMessagesEvent> =
        pieces.iter().flat_map(|piece| parser.feed(piece)).collect();
    events.extend(parser.finish());
    let mut parsed = Parsed::default();
    for event in events {
        match event {
            TypedMessagesEvent::Reasoning(text) => parsed.reasoning.push_str(&text),
            TypedMessagesEvent::Content(text) => parsed.content.push_str(&text),
            TypedMessagesEvent::ToolCall {
                name, arguments, ..
            } => parsed.calls.push(ParsedCall::new(name, &arguments)),
        }
    }
    Ok(parsed)
}

/// Why a model's reply format could not be settled. Each refuses the load by name.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ReplyError {
    /// The model's prompt builds no text the probe can read.
    #[error(
        "the model's prompt builds its ids without a text step, so its reply format cannot be \
         probed; the serve path must name the format"
    )]
    NoTextRender,
    /// The probe conversation could not be rendered, with or without reasoning.
    #[error("the model's prompt refused the reply probe: {0}")]
    RenderFailed(String),
    /// The model writes its probe call in no format the server parses.
    #[error(
        "no reply format parses the model's probe tool call back (tried {tried}); its reply \
         renders as {reply:?}"
    )]
    NoFormatMatched {
        /// Every format tried.
        tried: String,
        /// The probe's reply text.
        reply: String,
    },
    /// More than one format parses the probe, and the layout names none.
    #[error(
        "the model's probe reply parses as {matched}; the layout's [reply] format must name one"
    )]
    Ambiguous {
        /// The formats that parsed the probe.
        matched: String,
    },
    /// The layout names a format the probe did not match.
    #[error(
        "the layout's [reply] format = {name:?} does not parse the model's probe reply (it \
         parses as {matched})"
    )]
    NamedNotMatched {
        /// The format the layout names.
        name: String,
        /// The formats that parsed the probe, or "none".
        matched: String,
    },
    /// A name that is no reply format.
    #[error("{0:?} is not a reply format (known: {known})", known = known_formats())]
    Unknown(String),
}

fn known_formats() -> String {
    FORMATS
        .iter()
        .map(|format| format.name)
        .collect::<Vec<_>>()
        .join(", ")
}

/// A model's reply format, or plain text for a model whose prompt never writes a tool call.
#[derive(Debug, Clone, Copy)]
pub struct Reply {
    format: Option<&'static ReplyFormat>,
    /// Whether a plain reply refuses a request that offers tools (the default; the waiver is
    /// SPARKFLASH_IGNORE_UNAPPLIED_OPTIONS).
    refuse_tools: bool,
    /// Why a call cannot be forced in this reply, when the model's own prompt does not open its
    /// call the way the format's forced prefix does (checked by the probe at load).
    unforced: Option<&'static str>,
}

/// Why `tool_choice` cannot force a call in a model's reply format.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ForceError {
    /// The model's prompt never writes a call.
    #[error("this model's chat template never writes a tool call, so none can be forced")]
    Plain,
    /// The model's own prompt does not open its call as the format's forced prefix does.
    #[error(
        "this model's chat template does not open its tool call the way a forced {format} call \
         would ({why}), so the call is not forced"
    )]
    Unverified {
        /// The format's name.
        format: &'static str,
        /// What the probe found.
        why: &'static str,
    },
    /// The function's name cannot be written in the format.
    #[error(
        "its name holds a character the {format} call syntax reserves, so it cannot be written \
         into a forced tool call"
    )]
    Unwritable {
        /// The format's name.
        format: &'static str,
    },
    /// The format names the tool before anything every call shares.
    #[error(
        "a {format} call names its tool before anything every tool's call shares, so \
         \"required\" with several tools cannot be forced; name one function in tool_choice"
    )]
    NoOpenCall {
        /// The format's name.
        format: &'static str,
    },
}

impl Reply {
    /// The format named `name`.
    ///
    /// # Errors
    ///
    /// [ReplyError::Unknown] for a name no format has.
    pub fn named(name: &str) -> Result<Self, ReplyError> {
        FORMATS
            .iter()
            .find(|format| format.name == name)
            .map(|format| Self {
                format: Some(format),
                refuse_tools: true,
                unforced: None,
            })
            .ok_or_else(|| ReplyError::Unknown(name.to_owned()))
    }

    /// Plain text: no format lifts tool calls.
    #[must_use]
    pub const fn plain() -> Self {
        Self {
            format: None,
            refuse_tools: true,
            unforced: None,
        }
    }

    /// The format a model writes, learned from its own prompt.
    ///
    /// The codec renders a probe conversation (a user turn, then an assistant turn with
    /// reasoning, an answer and one tool call) and the generation prompt for the same user turn;
    /// the text the first adds past the second, cut at the first `stops` id's spelling as the
    /// engine stops there, is the reply. Every format parses it, and the ones that give back
    /// exactly the probe's call (and its reasoning, when the prompt kept it) match. One match
    /// is the model's format; several need `layout_pick` to name one; none refuses. A prompt
    /// that never writes the probe call is plain text.
    ///
    /// # Errors
    ///
    /// A [ReplyError] naming why no single format could be taken.
    pub fn choose(
        codec: &dyn PromptCodec,
        stops: &[u32],
        layout_pick: Option<&str>,
    ) -> Result<Self, ReplyError> {
        let probe = probe::Probe::run(codec, &stop_spellings(codec, stops))?;
        if !probe.writes_the_call() {
            return match layout_pick {
                Some(name) => Err(ReplyError::NamedNotMatched {
                    name: name.to_owned(),
                    matched: "none: the prompt never writes a tool call".to_owned(),
                }),
                None => Ok(Self::plain()),
            };
        }
        let matched: Vec<&'static ReplyFormat> = FORMATS
            .iter()
            .filter(|format| probe.matches(format))
            .collect();
        let names = |formats: &[&ReplyFormat]| {
            if formats.is_empty() {
                "none".to_owned()
            } else {
                formats
                    .iter()
                    .map(|format| format.name)
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        };
        if let Some(name) = layout_pick {
            Self::named(name)?;
            return matched
                .iter()
                .find(|format| format.name == name)
                .map(|format| Self::probed(format, &probe))
                .ok_or_else(|| ReplyError::NamedNotMatched {
                    name: name.to_owned(),
                    matched: names(&matched),
                });
        }
        match matched.as_slice() {
            [] => Err(ReplyError::NoFormatMatched {
                tried: known_formats(),
                reply: probe.reply().to_owned(),
            }),
            [format] => Ok(Self::probed(format, &probe)),
            _ => Err(ReplyError::Ambiguous {
                matched: names(&matched),
            }),
        }
    }

    /// `format`, with whether the model's own prompt opens its call the way the format's forced
    /// prefixes do: the probe's call is written by the model's template, so a forced opening
    /// that it does not contain would start a call the model was never trained to write.
    fn probed(format: &'static ReplyFormat, probe: &probe::Probe) -> Self {
        let reply = probe.reply();
        let unforced = match (format.forced_call)(&probe::function()) {
            None => Some("the probe tool's name cannot be written"),
            Some(prefix) if !reply.contains(&prefix) => {
                Some("its probe call does not contain the forced opening of the probe tool")
            }
            Some(_) if format.open_call.is_some_and(|open| !reply.contains(open)) => {
                Some("its probe call does not contain the forced opening of any tool")
            }
            Some(_) => None,
        };
        Self {
            format: Some(format),
            refuse_tools: true,
            unforced,
        }
    }

    fn forcing(&self) -> Result<&'static ReplyFormat, ForceError> {
        let format = self.format.ok_or(ForceError::Plain)?;
        match self.unforced {
            Some(why) => Err(ForceError::Unverified {
                format: format.name,
                why,
            }),
            None => Ok(format),
        }
    }

    /// The text that opens a forced call to `function` (an OpenAI function object), in this
    /// model's format.
    ///
    /// # Errors
    ///
    /// [ForceError] when this model's calls cannot be forced or the name cannot be written.
    pub fn forced_call(&self, function: &Value) -> Result<String, ForceError> {
        let format = self.forcing()?;
        (format.forced_call)(function).ok_or(ForceError::Unwritable {
            format: format.name,
        })
    }

    /// The text that opens a call to any offered tool (`tool_choice` "required").
    ///
    /// # Errors
    ///
    /// [ForceError] when this model's calls cannot be forced or the format has no such opening.
    pub fn open_call(&self) -> Result<&'static str, ForceError> {
        let format = self.forcing()?;
        format.open_call.ok_or(ForceError::NoOpenCall {
            format: format.name,
        })
    }

    /// The format a checkpoint's replies are read in: [Self::choose] over `codec`, stopping where
    /// the checkpoint's generation stops (its `eos_token_id`s, `generation_config.json`'s
    /// included), with the layout that describes the checkpoint settling a tie.
    ///
    /// # Errors
    ///
    /// The checkpoint's configuration or layouts do not read, or no single format matches.
    pub fn for_checkpoint(
        codec: &dyn PromptCodec,
        architecture: &sparkflash_model::Architecture,
    ) -> Result<Self, String> {
        let layout = sparkflash_model::layout::matching(architecture)
            .map_err(|error| format!("the reply format: {error}"))?;
        Self::choose(
            codec,
            &architecture.tokens.eos_token_ids,
            layout
                .as_ref()
                .and_then(|layout| layout.reply_format.as_deref()),
        )
        .map_err(|error| format!("the reply format: {error}"))
    }

    /// The format's name, or "plain".
    #[must_use]
    pub fn name(&self) -> &'static str {
        self.format.map_or("plain", |format| format.name)
    }

    /// The format, or None for plain text.
    #[must_use]
    pub fn format(&self) -> Option<&'static ReplyFormat> {
        self.format
    }

    /// Whether the router parses this reply (DSML).
    #[must_use]
    pub fn at_router(&self) -> bool {
        self.format.is_some_and(|format| format.at_router)
    }

    /// `engine` read through this format's layer; the engine itself where the router parses the
    /// reply (DSML). A plain reply claims no tools and refuses a request that offers them
    /// ([plain::PlainReplyEngine]) unless [Self::waiving_the_tools_refusal] waived that.
    #[must_use]
    pub fn layer(
        &self,
        engine: Arc<dyn InferenceEngine>,
        layer: Layer,
    ) -> Arc<dyn InferenceEngine> {
        match self.format {
            None => plain::PlainReplyEngine::layer(engine, self.refuse_tools),
            Some(format) => match format.layer {
                Some(wrap) => wrap(engine, layer == Layer::CallsOnly),
                None => engine,
            },
        }
    }

    /// This reply with a plain reply's tools refusal waived: offered tools are served and any
    /// call text stays in the content (the SPARKFLASH_IGNORE_UNAPPLIED_OPTIONS opt-out).
    #[must_use]
    pub const fn waiving_the_tools_refusal(mut self) -> Self {
        self.refuse_tools = false;
        self
    }

    /// DeepSeek's DSML, parsed at the router: the reply of a server that names no other.
    #[must_use]
    pub fn router_default() -> Self {
        Self {
            format: FORMATS.iter().find(|format| format.at_router),
            refuse_tools: true,
            unforced: None,
        }
    }

    /// The spellings a decoded reply must keep for the format's parser.
    #[must_use]
    pub fn markers(&self) -> &'static [&'static str] {
        self.format.map_or(&[], |format| format.markers)
    }

    /// The format's reasoning spellings as the vocabulary's ids (doc 11 T3), for a decoder that
    /// splits the reasoning channel by id; `token_to_id` is the tokenizer's own lookup.
    ///
    /// None where the reply has no reasoning block, or where the close is not one token of this
    /// vocabulary: such a decoder does not split by id, as a checkpoint without a `</think>`
    /// token is served today (D189: reasoning splits on the format's own close). The open is None where it alone is not one token.
    #[must_use]
    pub fn reasoning_ids(&self, token_to_id: impl Fn(&str) -> Option<u32>) -> Option<ReasoningIds> {
        let (open_text, close_text) = self.format?.think?;
        Some(ReasoningIds {
            open: token_to_id(open_text),
            close: token_to_id(close_text)?,
            open_text,
            close_text,
        })
    }

    /// The ids of the format's markers that are special tokens of this vocabulary: the ids a
    /// decode that skips special tokens must still keep for the format's parser (D189: reasoning splits on the format's own close).
    /// `special_id` names a spelling's id only where the tokenizer marks it special; a marker
    /// that is ordinary text survives the skip and needs no id.
    #[must_use]
    pub fn marker_ids(&self, special_id: impl Fn(&str) -> Option<u32>) -> Vec<u32> {
        self.markers()
            .iter()
            .filter_map(|marker| special_id(marker))
            .collect()
    }
}

/// A format's reasoning spellings resolved to one vocabulary's ids ([Reply::reasoning_ids]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReasoningIds {
    /// The id of the reasoning block's open, when it is one token.
    pub open: Option<u32>,
    /// The id of the reasoning block's close.
    pub close: u32,
    /// The open's spelling.
    pub open_text: &'static str,
    /// The close's spelling: the text a quoted close is passed on as.
    pub close_text: &'static str,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn function(name: &str, required: &[&str]) -> Value {
        let properties: serde_json::Map<String, Value> = required
            .iter()
            .map(|key| ((*key).to_owned(), serde_json::json!({"type": "string"})))
            .collect();
        serde_json::json!({
            "name": name,
            "parameters": {"type": "object", "properties": properties, "required": required},
        })
    }

    /// Each format opens a forced call in its own call syntax, the one required parameter
    /// included; several leave the first to the model.
    #[test]
    fn each_format_opens_a_forced_call_in_its_own_syntax() {
        let one = function("read_file", &["path"]);
        let two = function("read_file", &["path", "mode"]);
        assert_eq!(
            tool_call_arg_key::forced_call(&one).as_deref(),
            Some("<tool_call>read_file<arg_key>path</arg_key><arg_value>")
        );
        assert_eq!(
            tool_call_arg_key::forced_call(&two).as_deref(),
            Some("<tool_call>read_file")
        );
        assert_eq!(
            tool_call_function::forced_call(&one).as_deref(),
            Some("<tool_call>\n<function=read_file>\n<parameter=path>\n")
        );
        assert_eq!(
            tool_call_function::forced_call(&two).as_deref(),
            Some("<tool_call>\n<function=read_file>\n")
        );
        assert_eq!(
            typed_messages::forced_call(&one).as_deref(),
            Some(
                "<|message_model|>read_file<|content_invoke_tool_json|>\
                 {\"name\":\"read_file\",\"args\":{"
            )
        );
    }

    /// A name the format's call syntax reserves a character of is not written: a named
    /// tool_choice is refused, and a parameter name is left to the model.
    #[test]
    fn unwritable_names_are_refused_by_each_format() {
        for name in ["a<b", "a>b", "a\nb", ""] {
            let tool = function(name, &[]);
            assert_eq!(tool_call_arg_key::forced_call(&tool), None, "{name:?}");
            assert_eq!(tool_call_function::forced_call(&tool), None, "{name:?}");
            assert_eq!(typed_messages::forced_call(&tool), None, "{name:?}");
        }
        assert_eq!(tool_call_function::forced_call(&function("a=b", &[])), None);
        assert_eq!(typed_messages::forced_call(&function("a|b", &[])), None);
        assert_eq!(
            tool_call_function::forced_call(&function("f", &["a=b"])).as_deref(),
            Some("<tool_call>\n<function=f>\n")
        );
        let reply = Reply::named("tool_call_function").expect("format");
        assert_eq!(
            reply.forced_call(&function("a=b", &[])),
            Err(ForceError::Unwritable {
                format: "tool_call_function"
            })
        );
    }

    /// Typed messages name the tool first, so "required" over several tools has no opening.
    #[test]
    fn typed_messages_have_no_opening_shared_by_every_tool() {
        let reply = Reply::named("typed_messages").expect("format");
        assert_eq!(
            reply.open_call(),
            Err(ForceError::NoOpenCall {
                format: "typed_messages"
            })
        );
        assert!(reply.forced_call(&function("lookup", &[])).is_ok());
    }

    fn call() -> ParsedCall {
        ParsedCall {
            name: "f".to_owned(),
            arguments: serde_json::json!({"k": "v"}),
        }
    }

    #[test]
    fn every_format_parses_its_own_call() {
        let replies = [
            (
                "dsml",
                "r</think>c\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"k\" string=\"true\">v</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
            ),
            (
                "tool_call_arg_key",
                "r</think>c<tool_call>f<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>",
            ),
            (
                "tool_call_function",
                "r\n</think>\n\nc\n<tool_call>\n<function=f>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>",
            ),
            (
                "typed_messages",
                "<|message_model|><|content_thinking|>r<|end_message|><|message_model|><|content_text|>c<|end_message|><|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{\"k\":\"v\"}}<|end_message|>",
            ),
        ];
        for (name, text) in replies {
            let format = Reply::named(name)
                .expect("a format")
                .format()
                .expect("not plain");
            let parsed = (format.parse)(text, true);
            assert_eq!(parsed.calls, [call()], "{name}: {parsed:?}");
            assert_eq!(parsed.reasoning.trim(), "r", "{name}: {parsed:?}");
            for other in FORMATS.iter().filter(|other| other.name != name) {
                assert_ne!(
                    (other.parse)(text, true).calls,
                    [call()],
                    "{} parsed {name}'s call",
                    other.name
                );
            }
        }
    }

    #[test]
    fn an_unknown_name_is_refused_with_the_known_formats() {
        let refused = Reply::named("hermes").expect_err("no such format");
        assert_eq!(
            refused.to_string(),
            "\"hermes\" is not a reply format (known: dsml, tool_call_arg_key, tool_call_function, typed_messages)"
        );
        assert_eq!(Reply::plain().name(), "plain");
        assert!(!Reply::plain().at_router());
        assert!(Reply::named("dsml").expect("dsml").at_router());
        assert!(Reply::named("dsml").expect("dsml").markers().is_empty());
    }

    /// A vocabulary lookup over `(spelling, id)` pairs.
    fn vocabulary(pairs: &'static [(&'static str, u32)]) -> impl Fn(&str) -> Option<u32> {
        move |spelling| {
            pairs
                .iter()
                .find(|(known, _)| *known == spelling)
                .map(|(_, id)| *id)
        }
    }

    #[test]
    fn reasoning_ids_resolve_by_spelling() {
        let ids = vocabulary(&[(THINK_OPEN, 7), (THINK_CLOSE, 8)]);
        for name in ["dsml", "tool_call_arg_key", "tool_call_function"] {
            let reasoning = Reply::named(name)
                .expect("a format")
                .reasoning_ids(&ids)
                .unwrap_or_else(|| panic!("{name} has a reasoning block"));
            assert_eq!(
                reasoning,
                ReasoningIds {
                    open: Some(7),
                    close: 8,
                    open_text: "<think>",
                    close_text: "</think>",
                },
                "{name}"
            );
        }
        // Typed messages have no reasoning block, and a plain reply none to split.
        assert_eq!(
            Reply::named("typed_messages")
                .expect("typed messages")
                .reasoning_ids(&ids),
            None
        );
        assert_eq!(Reply::plain().reasoning_ids(&ids), None);
    }

    #[test]
    fn a_close_that_is_not_one_token_is_not_split_by_id() {
        let reply = Reply::named("tool_call_function").expect("function");
        assert_eq!(reply.reasoning_ids(vocabulary(&[(THINK_OPEN, 7)])), None);
        let open_split = reply
            .reasoning_ids(vocabulary(&[(THINK_CLOSE, 8)]))
            .expect("the close is a token");
        assert_eq!((open_split.open, open_split.close), (None, 8));
    }

    #[test]
    fn special_markers_keep_only_special_tokens() {
        // Qwen4 marks its call tags special; Qwen3.8 and GLM keep them as ordinary added text.
        let special = vocabulary(&[(CALL_OPEN, 248_058), (CALL_CLOSE, 248_059)]);
        let function = Reply::named("tool_call_function").expect("function");
        assert_eq!(function.marker_ids(&special), [248_058, 248_059]);
        assert!(function.marker_ids(vocabulary(&[])).is_empty());
        assert!(
            Reply::named("dsml")
                .expect("dsml")
                .marker_ids(&special)
                .is_empty()
        );
        assert!(Reply::plain().marker_ids(&special).is_empty());
    }
}
