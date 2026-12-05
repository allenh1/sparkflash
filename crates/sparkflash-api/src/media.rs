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

//! Media this engine does not serve: video and audio content parts (doc 11 V2, D217).
//!
//! The engine serves text and images. A request whose messages carry a video or audio part is
//! refused at the router, by the part's type and where it sits, for every release, before a
//! codec renders the prompt: answering from the text alone would silently drop what the client
//! sent. [MediaPolicy::ignoring] is the operator's opt-out (`SPARKFLASH_IGNORE_UNAPPLIED_OPTIONS=1`,
//! the same switch that waives the other refusals of an unapplied option): the parts are then
//! removed from the body and the rest is served.
//!
//! The scan reads only where content parts live: the items of chat and Anthropic `messages` and
//! of the Responses `input`, and every `content` list under them (a tool result's included). A
//! tool's schema, a call's arguments or a response format is never read, so a property typed
//! `audio` there is not a part.

use serde_json::Value;

/// The content-part types that carry video or audio, as the OpenAI, Responses and Anthropic
/// shapes and their common extensions spell them.
pub const UNSERVED_PART_TYPES: [&str; 6] = [
    "video",
    "video_url",
    "input_video",
    "audio",
    "audio_url",
    "input_audio",
];

/// The request keys whose subtrees hold content parts.
const CONTENT_ROOTS: [&str; 2] = ["messages", "input"];

/// How the router treats a video or audio part.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MediaPolicy {
    ignore: bool,
}

impl MediaPolicy {
    /// Refuses every video or audio part by name: the served default.
    pub const REFUSE: Self = Self { ignore: false };

    /// Removes the parts and serves the rest: the operator's opt-out.
    #[must_use]
    pub const fn ignoring() -> Self {
        Self { ignore: true }
    }

    /// The policy the process environment states: [Self::ignoring] under
    /// `SPARKFLASH_IGNORE_UNAPPLIED_OPTIONS=1`, else [Self::REFUSE].
    #[must_use]
    pub fn from_env() -> Self {
        if std::env::var("SPARKFLASH_IGNORE_UNAPPLIED_OPTIONS").as_deref() == Ok("1") {
            Self::ignoring()
        } else {
            Self::REFUSE
        }
    }

    /// Whether the policy removes the parts rather than refusing them.
    #[must_use]
    pub const fn ignores(self) -> bool {
        self.ignore
    }

    /// `body` admitted under the policy: unchanged when it carries no video or audio part,
    /// with every such part removed under the opt-out.
    ///
    /// # Errors
    /// The refusal, naming the first part's type and path, when the policy refuses.
    pub fn admit(self, mut body: Value) -> Result<Value, Refusal> {
        if self.ignore {
            if let Value::Object(map) = &mut body {
                for root in CONTENT_ROOTS {
                    if let Some(subtree) = map.get_mut(root) {
                        strip(subtree);
                    }
                }
            }
            return Ok(body);
        }
        match find_unserved_part(&body) {
            None => Ok(body),
            Some((part, path)) => Err(Refusal {
                message: refusal(&part, &path),
                param: CONTENT_ROOTS
                    .into_iter()
                    .find(|root| path.starts_with(&format!("$.{root}")))
                    .unwrap_or(CONTENT_ROOTS[0]),
            }),
        }
    }
}

/// A refused video or audio part: the message, and the request member it sits under
/// (`messages` or `input`), the error's `param`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    /// The refusal, naming the part's type and path.
    pub message: String,
    /// The request member whose content carries the part.
    pub param: &'static str,
}

/// Whether `part_type` names a video or audio part.
#[must_use]
pub fn is_unserved_part(part_type: &str) -> bool {
    UNSERVED_PART_TYPES
        .iter()
        .any(|unserved| unserved.eq_ignore_ascii_case(part_type))
}

/// The first video or audio part in `body`'s content, as its type and JSON path.
#[must_use]
pub fn find_unserved_part(body: &Value) -> Option<(String, String)> {
    let map = body.as_object()?;
    CONTENT_ROOTS.iter().find_map(|root| {
        map.get(*root)
            .and_then(|subtree| scan(subtree, &format!("$.{root}")))
    })
}

/// The refusal for a `part` part at `path`.
#[must_use]
pub fn refusal(part: &str, path: &str) -> String {
    let medium = if part.to_ascii_lowercase().contains("video") {
        "video"
    } else {
        "audio"
    };
    format!(
        "this engine serves text and images, and the request carries a {part:?} part at {path}: \
         no {medium} stack is served, so the request is refused rather than answered from the \
         rest of its content (SPARKFLASH_IGNORE_UNAPPLIED_OPTIONS=1 removes such parts instead)"
    )
}

/// The part's `type`, when `value` is a part object that names one.
fn part_type(value: &Value) -> Option<&str> {
    value.as_object()?.get("type")?.as_str()
}

fn scan(value: &Value, path: &str) -> Option<(String, String)> {
    match value {
        Value::Object(map) => {
            if let Some(kind) = part_type(value)
                && is_unserved_part(kind)
            {
                return Some((kind.to_owned(), path.to_owned()));
            }
            map.get("content")
                .and_then(|content| scan(content, &format!("{path}.content")))
        }
        Value::Array(items) => items
            .iter()
            .enumerate()
            .find_map(|(index, item)| scan(item, &format!("{path}[{index}]"))),
        _ => None,
    }
}

/// Removes every video or audio part from the arrays under `value`.
fn strip(value: &mut Value) {
    match value {
        Value::Object(map) => {
            if let Some(content) = map.get_mut("content") {
                strip(content);
            }
        }
        Value::Array(items) => {
            items.retain(|item| !part_type(item).is_some_and(is_unserved_part));
            items.iter_mut().for_each(strip);
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn each_media_part_type_is_refused_by_name() {
        for part in UNSERVED_PART_TYPES {
            let body = json!({
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "hello"},
                    {"type": part},
                ]}]
            });
            let error = MediaPolicy::REFUSE
                .admit(body)
                .expect_err("a media part is refused");
            assert!(error.message.contains(part), "{error:?}");
            assert!(
                error.message.contains("$.messages[0].content[1]"),
                "{error:?}"
            );
            assert_eq!(error.param, "messages");
        }
    }

    #[test]
    fn a_responses_input_item_and_an_anthropic_block_are_found() {
        let responses = json!({"input": [{"type": "input_audio", "input_audio": {"data": ""}}]});
        assert_eq!(
            find_unserved_part(&responses),
            Some(("input_audio".to_owned(), "$.input[0]".to_owned()))
        );
        assert_eq!(
            MediaPolicy::REFUSE
                .admit(responses)
                .map_err(|error| error.param),
            Err("input")
        );
        let anthropic = json!({"messages": [{"role": "user", "content": [{"type": "video"}]}]});
        assert!(MediaPolicy::REFUSE.admit(anthropic).is_err());
    }

    #[test]
    fn text_images_and_tool_schemas_pass() {
        let body = json!({
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "an audio question"},
                {"type": "image_url", "image_url": {"url": "data:,"}},
            ]}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {
                "type": "object", "properties": {"audio": {"type": "audio"}}
            }}}],
        });
        assert_eq!(MediaPolicy::REFUSE.admit(body.clone()), Ok(body));
    }

    #[test]
    fn a_tool_call_argument_is_not_a_part() {
        let body = json!({"messages": [{"role": "assistant", "content": [
            {"type": "tool_use", "id": "t", "name": "play", "input": {"type": "audio"}},
        ]}, {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t", "content": [{"type": "audio"}]},
        ]}]});
        assert_eq!(
            find_unserved_part(&body),
            Some((
                "audio".to_owned(),
                "$.messages[1].content[0].content[0]".to_owned()
            ))
        );
    }

    #[test]
    fn the_opt_out_ignores_media() {
        let body = json!({
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "hello"},
                {"type": "input_audio", "input_audio": {"data": "", "format": "wav"}},
                {"type": "video_url", "video_url": {"url": "https://example.com/v"}},
            ]}]
        });
        let admitted = MediaPolicy::ignoring()
            .admit(body)
            .expect("the opt-out serves");
        assert_eq!(
            admitted,
            json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]})
        );
    }
}
