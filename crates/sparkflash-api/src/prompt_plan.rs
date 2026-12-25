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

//! The chat route's prompt: a request body to the ids the engine prefills (milestone 6, PT1).
//!
//! `/v1/chat/completions`, `/tokenize` and the prompt proof (`prompt_capture`) all go through
//! here, so the ids the proof records are the ids the server prefills.

use serde_json::Value;
use sparkflash_model::PromptCodec;
use sparkflash_model::prompt::PromptControls;

use crate::error::ApiError;
use crate::reasoning::ReasoningSpec;
use crate::schema::ChatCompletionRequest;
use crate::server::{
    ToolPolicy, constraint_schema, invalid_body, prompt_codec_error,
    refuse_unenforceable_response_format, resolve_reasoning, resolve_tool_policy,
};

/// What the template is given and what is done to its ids.
#[derive(Debug, Clone)]
pub struct PromptPlan {
    /// The body the template reads: the request as sent, less the tools when none are offered.
    pub raw: Value,
    /// Whether the turn reasons, after suppression.
    pub thinking: bool,
    /// The turn would reason but its output is forced (a schema or a forced call).
    pub suppress_thinking: bool,
    /// Text seeded after the prompt to force a tool call.
    pub forced_prefix: Option<String>,
}

/// `tool_choice: "none"` removes the tools from the rendered template instead of merely ignoring
/// the parsed call: vLLM's chat utils do not add a tool list the model is told not to use, and a
/// prompt carrying tools changes what the model writes even when the caller forbade calls.
pub(crate) fn strip_unoffered_tools(raw: Option<&mut Value>, tools_offered: bool) {
    if !tools_offered && let Some(map) = raw.and_then(Value::as_object_mut) {
        map.remove("tools");
        map.remove("tool_choice");
    }
}

/// The forced call's arguments are written after the seeded prefix, while the schema requires
/// the continuation to be the response_format document: the document would close the sequence
/// inside an unterminated tool-call block, which parses as neither.
pub(crate) fn refuse_schema_with_forced_call(
    schema_enforced: bool,
    policy: &ToolPolicy,
) -> Result<(), ApiError> {
    if schema_enforced && policy.forced_prefix.is_some() {
        return Err(ApiError::invalid_request(
            "response_format json_object/json_schema cannot be combined with a tool_choice that \
             forces a call: the call's arguments are not the response_format document",
            Some("response_format".to_owned()),
            Some("unsupported_parameter".to_owned()),
        ));
    }
    Ok(())
}

/// Guided decoding and forced tool calls emit directly into the visible content/tool channel
/// without a reasoning block on this turn. The conversation's rendered prefix stays unchanged so
/// the KV cache still matches prior turns; the trailing thinking tag is closed on the encoded
/// prompt (`chat_prompt_ids`), or the turn is re-rendered without thinking where the codec builds
/// it differently (DeepSeek's encoder, D185). Returns whether thinking was suppressed.
pub(crate) fn suppress_thinking(
    spec: &mut ReasoningSpec,
    schema_enforced: bool,
    policy: &ToolPolicy,
) -> bool {
    let suppress = spec.thinking && (schema_enforced || policy.forced_prefix.is_some());
    if suppress {
        spec.thinking = false;
    }
    suppress
}

/// The request's thinking switches the server itself acts on (it closes the turn's thinking when
/// one is false), so a template that does not read them still honours them where it can close.
const SERVER_THINKING_KEYS: [&str; 2] = ["enable_thinking", "thinking"];

/// The template selection and generation flags the template codec consumes before it renders
/// (`TemplateCodec::inputs`); they are not template variables, so a template that does not name
/// them still reads them from the request.
const CODEC_CONSUMED_KEYS: [&str; 3] = [
    "chat_template",
    "add_generation_prompt",
    "continue_final_message",
];

/// Refuses a request option the checkpoint's template would ignore (doc 11 P5b): a
/// `chat_template_kwargs` key it never reads, a thinking switch where the template has none and
/// a turn's thinking cannot be closed, and `documents` where the template does not read them.
/// Without controls (DeepSeek's dialect and today's codecs) nothing changes.
pub(crate) fn check_template_kwargs(
    body: &Value,
    controls: Option<&PromptControls>,
) -> Result<(), ApiError> {
    let Some(controls) = controls else {
        return Ok(());
    };
    let reads = || {
        controls
            .variables
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(", ")
    };
    let switchable = controls.thinking_switch.is_some() || controls.can_close;
    let refuse = |param: String, message: String| {
        Err(ApiError::invalid_request(
            message,
            Some(param),
            Some("unsupported_parameter".to_owned()),
        ))
    };
    if let Some(kwargs) = body.get("chat_template_kwargs").and_then(Value::as_object) {
        for key in kwargs.keys() {
            if controls.variables.contains(key)
                || (switchable && SERVER_THINKING_KEYS.contains(&key.as_str()))
                || CODEC_CONSUMED_KEYS.contains(&key.as_str())
            {
                continue;
            }
            return refuse(
                format!("chat_template_kwargs.{key}"),
                format!(
                    "chat_template_kwargs.{key} has no effect: this checkpoint's chat template does not read `{key}` (it reads: {})",
                    reads()
                ),
            );
        }
    }
    if !switchable
        && body
            .get("enable_thinking")
            .is_some_and(|value| !value.is_null())
    {
        return refuse(
            "enable_thinking".to_owned(),
            format!(
                "enable_thinking has no effect: this checkpoint's chat template has no thinking switch and its prompt does not end on a reasoning block that could be closed (it reads: {})",
                reads()
            ),
        );
    }
    if !controls.variables.contains("documents")
        && body.get("documents").is_some_and(|value| !value.is_null())
    {
        return refuse(
            "documents".to_owned(),
            format!(
                "documents has no effect: this checkpoint's chat template does not read `documents` (it reads: {})",
                reads()
            ),
        );
    }
    Ok(())
}

pub(crate) fn refuse_empty_messages(request: &ChatCompletionRequest) -> Result<(), ApiError> {
    if request.messages.is_empty() {
        return Err(ApiError::invalid_request(
            "\"messages\" must be a non-empty array",
            Some("messages".to_owned()),
            Some("invalid_messages".to_owned()),
        ));
    }
    Ok(())
}

/// The ids for a plan: the template's ids, thinking closed in place when the turn does not reason,
/// a re-render with the template's thinking switches off when it cannot be closed in place, then
/// the forced prefix.
pub fn chat_prompt_ids(seam: &dyn PromptCodec, plan: &PromptPlan) -> Result<Vec<u32>, ApiError> {
    let mut ids = seam.encode_chat(&plan.raw).map_err(prompt_codec_error)?;
    let closed = !plan.thinking && seam.close_thinking(&mut ids);
    if !closed && (plan.suppress_thinking || (!plan.thinking && seam.opens_thinking(&ids))) {
        // The turn does not reason but its thinking was not closed in place (the prompt did not
        // end on the opening think tag, or the codec builds a turn without thinking differently,
        // as DeepSeek's encoder does, D185): re-render with the template's own thinking switch,
        // which costs the turn's prefix cache but keeps the prompt well formed. Both switches are
        // set over the client's other kwargs: the template reasons when either is true, and a
        // top-level reasoning_effort fills in enable_thinking when it is absent.
        if let Some(object) = plan.raw.as_object() {
            let mut restated = object.clone();
            let mut kwargs = restated
                .get("chat_template_kwargs")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            kwargs.insert("thinking".to_owned(), Value::Bool(false));
            kwargs.insert("enable_thinking".to_owned(), Value::Bool(false));
            restated.insert("chat_template_kwargs".to_owned(), Value::Object(kwargs));
            ids = seam
                .encode_chat(&Value::Object(restated))
                .map_err(prompt_codec_error)?;
        }
    }
    if let Some(prefix) = plan.forced_prefix.as_deref() {
        let prefix_ids = seam
            .encode_text(prefix, false)
            .map_err(prompt_codec_error)?;
        ids.extend(prefix_ids);
    }
    Ok(ids)
}

/// A chat body's prompt ids by the chat route's own checks, in its order, less the ones that do
/// not touch the prompt (choice count, logprobs, model name). `constrained`: the engine enforces
/// schemas and forced calls; `reply`: the model's reply format, which opens a forced call.
pub fn chat_prompt(
    seam: &dyn PromptCodec,
    body: &Value,
    constrained: bool,
    reply: &crate::reply::Reply,
) -> Result<Vec<u32>, ApiError> {
    let controls = seam.controls();
    check_template_kwargs(body, controls)?;
    let mut spec = resolve_reasoning(body, controls)?;
    let mut raw = body.clone();
    let request: ChatCompletionRequest =
        serde_json::from_value(body.clone()).map_err(invalid_body)?;
    let policy = resolve_tool_policy(
        request.tools.as_ref(),
        request.tool_choice.as_ref(),
        request.parallel_tool_calls,
        constrained,
        reply,
    )?;
    strip_unoffered_tools(Some(&mut raw), policy.tools_offered);
    refuse_empty_messages(&request)?;
    refuse_unenforceable_response_format(request.response_format.as_ref(), constrained)?;
    let schema_enforced =
        constrained && constraint_schema(request.response_format.as_ref()).is_some();
    refuse_schema_with_forced_call(schema_enforced, &policy)?;
    let suppress_thinking = suppress_thinking(&mut spec, schema_enforced, &policy);
    let plan = PromptPlan {
        raw,
        thinking: spec.thinking,
        suppress_thinking,
        forced_prefix: policy.forced_prefix,
    };
    chat_prompt_ids(seam, &plan)
}
