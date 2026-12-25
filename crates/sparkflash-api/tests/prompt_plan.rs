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

//! The chat route's prompt steps (milestone 6, PT1) against the DeepSeek reference tokenizer.

use serde_json::json;
use sparkflash_api::prompt_plan::chat_prompt;
use sparkflash_engine::encoding::{TokenizerSeam, reference_tokenizer_path};
use sparkflash_model::PromptCodec;

fn seam() -> TokenizerSeam {
    TokenizerSeam::from_path(&reference_tokenizer_path()).expect("load seam tokenizer")
}

#[test]
fn chat_prompt_matches_the_template_for_a_plain_turn() {
    let seam = seam();
    let request = json!({"model": "m", "messages": [{"role": "user", "content": "Hello"}]});
    let ids = chat_prompt(
        &seam,
        &request,
        false,
        &sparkflash_api::reply::Reply::router_default(),
    )
    .expect("plain turn");
    assert_eq!(ids, seam.encode_chat(&request).expect("encode"));
    assert_eq!(ids.len(), 31, "the pinned user:Hello vector");
}

#[test]
fn plan_with_a_schema_builds_the_turn_without_thinking() {
    let seam = seam();
    let request = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "Hello"}],
        "reasoning_effort": "high",
        "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}}
    });
    let ids = chat_prompt(
        &seam,
        &request,
        true,
        &sparkflash_api::reply::Reply::router_default(),
    )
    .expect("schema turn");
    let open = seam.encode_chat(&request).expect("encode");
    assert!(seam.opens_thinking(&open), "the turn would reason");
    let mut chat = request.clone();
    chat["chat_template_kwargs"] = json!({"thinking": false, "enable_thinking": false});
    assert_eq!(
        ids,
        seam.encode_chat(&chat).expect("encode"),
        "built in chat mode, as the encoder builds it (D185: a no-thinking turn as the encoder builds it)"
    );
    let refused = chat_prompt(
        &seam,
        &request,
        false,
        &sparkflash_api::reply::Reply::router_default(),
    )
    .expect_err("unconstrained schema");
    assert!(refused.to_string().contains("response_format"), "{refused}");
}

#[test]
fn a_forced_call_ends_on_its_prefix() {
    let seam = seam();
    let request = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "Weather?"}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}}
    });
    let ids = chat_prompt(
        &seam,
        &request,
        true,
        &sparkflash_api::reply::Reply::router_default(),
    )
    .expect("forced call");
    let prefix = PromptCodec::encode_text(
        &seam,
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n",
        false,
    )
    .expect("prefix");
    assert!(ids.ends_with(&prefix), "the forced prefix is seeded");
}

#[test]
fn tool_choice_none_renders_no_tools() {
    let seam = seam();
    let with = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "Weather?"}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        "tool_choice": "none"
    });
    let without = json!({"model": "m", "messages": [{"role": "user", "content": "Weather?"}]});
    assert_eq!(
        chat_prompt(
            &seam,
            &with,
            false,
            &sparkflash_api::reply::Reply::router_default()
        )
        .expect("none"),
        seam.encode_chat(&without).expect("encode")
    );
}

/// A codec whose prompt reads `messages` and `reasoning_effort` only, with no thinking switch.
struct Controlled {
    controls: sparkflash_model::prompt::PromptControls,
}

impl PromptCodec for Controlled {
    fn encode_chat(
        &self,
        _: &serde_json::Value,
    ) -> Result<Vec<u32>, sparkflash_model::PromptError> {
        Ok(vec![1, 2, 3])
    }
    fn encode_text(&self, _: &str, _: bool) -> Result<Vec<u32>, sparkflash_model::PromptError> {
        Ok(vec![4])
    }
    fn decode(&self, _: &[u32]) -> Option<String> {
        None
    }
    fn token_str(&self, _: u32) -> Option<String> {
        None
    }
    fn close_thinking(&self, ids: &mut Vec<u32>) -> bool {
        if !self.controls.can_close {
            return false;
        }
        ids.push(9);
        true
    }
    fn controls(&self) -> Option<&sparkflash_model::prompt::PromptControls> {
        Some(&self.controls)
    }
}

fn controlled(can_close: bool) -> Controlled {
    Controlled {
        controls: sparkflash_model::prompt::PromptControls {
            variables: ["messages", "reasoning_effort"]
                .iter()
                .map(|name| (*name).to_string())
                .collect(),
            thinking_switch: None,
            efforts: None,
            can_close,
        },
    }
}

fn hello(extra: serde_json::Value) -> serde_json::Value {
    let mut body = json!({"model": "m", "messages": [{"role": "user", "content": "Hello"}]});
    for (key, value) in extra.as_object().expect("an object") {
        body[key] = value.clone();
    }
    body
}

#[test]
fn a_chat_template_kwarg_the_template_never_reads_is_refused_by_name() {
    let error = chat_prompt(
        &controlled(true),
        &hello(json!({"chat_template_kwargs": {"enable_reasoning": true}})),
        false,
        &sparkflash_api::reply::Reply::router_default(),
    )
    .expect_err("an unread kwarg");
    let text = format!("{error:?}");
    assert!(
        text.contains("chat_template_kwargs.enable_reasoning"),
        "{text}"
    );
    assert!(
        text.contains("it reads: messages, reasoning_effort"),
        "{text}"
    );
    assert!(text.contains("unsupported_parameter"), "{text}");
}

#[test]
fn enable_thinking_false_without_a_switch_closes_when_the_codec_can() {
    for extra in [
        json!({"enable_thinking": false}),
        json!({"chat_template_kwargs": {"enable_thinking": false}}),
    ] {
        let ids = chat_prompt(
            &controlled(true),
            &hello(extra),
            false,
            &sparkflash_api::reply::Reply::router_default(),
        )
        .expect("closes");
        assert_eq!(ids, vec![1, 2, 3, 9]);
    }
}

#[test]
fn enable_thinking_false_is_refused_when_neither_switch_nor_close_exists() {
    for (extra, param) in [
        (json!({"enable_thinking": false}), "enable_thinking"),
        (
            json!({"chat_template_kwargs": {"enable_thinking": false}}),
            "chat_template_kwargs.enable_thinking",
        ),
    ] {
        let error = chat_prompt(
            &controlled(false),
            &hello(extra),
            false,
            &sparkflash_api::reply::Reply::router_default(),
        )
        .expect_err("refused");
        assert!(format!("{error:?}").contains(param), "{error:?}");
    }
}

#[test]
fn documents_are_refused_where_the_template_does_not_read_them() {
    let error = chat_prompt(
        &controlled(true),
        &hello(json!({"documents": [{"title": "t", "text": "x"}]})),
        false,
        &sparkflash_api::reply::Reply::router_default(),
    )
    .expect_err("documents unread");
    assert!(format!("{error:?}").contains("documents"), "{error:?}");
}
