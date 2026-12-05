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

//! The DeepSeek prompt seam builds each release's prompts as that release's own encoder does.
//!
//! proof/prompt/deepseek-encoder/<release>.json holds chat requests with the prompt text the
//! release's `encoding.py` builds for them, or its refusal (scripts/deepseek-encoder-fixtures.py
//! writes them from reference/encoding and reference/encoding-1017). The seam following that
//! release must give the same ids, or refuse too.

use std::path::PathBuf;

use serde_json::Value;
use sparkflash_model_deepseek_v41::encoding::{
    Release, TokenizerSeam, load_hf_tokenizer, reference_tokenizer_path,
};

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../proof/prompt/deepseek-encoder")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(&path).expect("fixture")).expect("fixture json")
}

fn check(release: Release, file: &str, sha256: &str) {
    let fixture = fixture(file);
    assert_eq!(
        fixture["encoder_sha256"], sha256,
        "{file} was written by another encoder"
    );
    let seam =
        TokenizerSeam::new(load_hf_tokenizer(&reference_tokenizer_path()).expect("tokenizer"))
            .with_release(release);
    let mut failures = Vec::new();
    for case in fixture["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("name");
        let built = seam.encode_chat(&case["request"]);
        match (case.get("prompt").and_then(Value::as_str), built) {
            (Some(prompt), Ok(ids)) => {
                let expected = seam.encode_text(prompt).expect("encode");
                if ids != expected {
                    failures.push(format!(
                        "{name}: the seam built {:?}\n  the encoder built {prompt:?}",
                        seam.decode(&ids)
                    ));
                }
            }
            (Some(_), Err(error)) => failures.push(format!(
                "{name}: refused ({error}) but the encoder builds it"
            )),
            (None, Ok(ids)) => failures.push(format!(
                "{name}: built {:?} but the encoder refuses: {}",
                seam.decode(&ids),
                case["refused"]
            )),
            (None, Err(_)) => {}
        }
    }
    assert!(
        failures.is_empty(),
        "{} {}:\n{}",
        release.label(),
        file,
        failures.join("\n")
    );
}

#[test]
fn the_first_release_builds_its_encoders_prompts() {
    check(
        Release::V41,
        "v41.json",
        sparkflash_model_deepseek_v41::encoding::V41_ENCODER_SHA256,
    );
}

#[test]
fn the_1017_release_builds_its_encoders_prompts() {
    check(
        Release::V41_1017,
        "v41-1017.json",
        sparkflash_model_deepseek_v41::encoding::V41_1017_ENCODER_SHA256,
    );
}

#[test]
fn the_reference_tokenizer_follows_the_first_release() {
    let seam = TokenizerSeam::from_path(&reference_tokenizer_path()).expect("seam");
    assert_eq!(seam.release(), Release::V41);
}

#[test]
fn a_1017_seam_refuses_xhigh_and_names_its_own_efforts() {
    let seam =
        TokenizerSeam::new(load_hf_tokenizer(&reference_tokenizer_path()).expect("tokenizer"))
            .with_release(Release::V41_1017);
    let error = seam
        .encode_chat(&serde_json::json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "reasoning_effort": "xhigh",
        }))
        .expect_err("xhigh is not a 1017 effort");
    assert_eq!(
        error.to_string(),
        "DeepSeek V4.1 reasoning_effort must be low, high, max, or an integer within [1, 100] in chat_template_kwargs"
    );
}

#[test]
fn a_continuation_leaves_the_final_assistant_message_open() {
    let seam =
        TokenizerSeam::new(load_hf_tokenizer(&reference_tokenizer_path()).expect("tokenizer"))
            .with_release(Release::V41_1017);
    let body = |extra: Value| {
        let mut body = serde_json::json!({
            "messages": [
                {"role": "user", "content": "Write a haiku."},
                {"role": "assistant", "content": "Autumn moonlight\u{2014}"},
            ],
        });
        body.as_object_mut()
            .expect("object")
            .extend(extra.as_object().expect("object").clone());
        body
    };
    let continued = seam
        .encode_chat(&body(serde_json::json!({
            "continue_final_message": true,
            "add_generation_prompt": false,
        })))
        .expect("continuation");
    assert_eq!(
        seam.decode(&continued).expect("decode"),
        "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>Write a haiku.<｜Assistant｜><think></think>Autumn moonlight\u{2014}"
    );
    let kwargs = seam
        .encode_chat(&body(serde_json::json!({
            "chat_template_kwargs": {"continue_final_message": true, "add_generation_prompt": false},
        })))
        .expect("continuation through kwargs");
    assert_eq!(kwargs, continued);
    for (extra, refusal) in [
        (
            serde_json::json!({"continue_final_message": true}),
            "not compatible",
        ),
        (
            serde_json::json!({"continue_final_message": "yes", "add_generation_prompt": false}),
            "must be a boolean",
        ),
    ] {
        let error = seam.encode_chat(&body(extra)).expect_err(refusal);
        assert!(error.to_string().contains(refusal), "{error}");
    }
    let user_last = serde_json::json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "add_generation_prompt": false,
    });
    let error = seam
        .encode_chat(&user_last)
        .expect_err("no header after a user turn");
    assert!(error.to_string().contains("always opens"), "{error}");
}

/// D185: a turn that does not reason is the prompt the encoder builds in chat mode (no effort
/// line, `</think>` opening the reply), whichever way the request switched thinking off.
#[test]
fn a_turn_without_thinking_is_the_encoders_chat_prompt() {
    for release in [Release::V41, Release::V41_1017] {
        let seam =
            TokenizerSeam::new(load_hf_tokenizer(&reference_tokenizer_path()).expect("tokenizer"))
                .with_release(release);
        let hello = serde_json::json!([{"role": "user", "content": "Hello"}]);
        let chat = "<｜begin▁of▁sentence｜><｜User｜>Hello<｜Assistant｜></think>";
        for (label, body, constrained) in [
            (
                "top-level enable_thinking",
                serde_json::json!({"model": "m", "messages": hello, "enable_thinking": false}),
                false,
            ),
            (
                "kwargs thinking",
                serde_json::json!({"model": "m", "messages": hello,
                    "chat_template_kwargs": {"thinking": false}}),
                false,
            ),
            (
                "an enforced schema",
                serde_json::json!({"model": "m", "messages": hello,
                    "response_format": {"type": "json_schema", "json_schema": {"name": "x",
                        "schema": {"type": "object"}}}}),
                true,
            ),
        ] {
            let ids = sparkflash_api::prompt_plan::chat_prompt(
                &seam,
                &body,
                constrained,
                &sparkflash_api::reply::Reply::router_default(),
            )
            .unwrap_or_else(|error| panic!("{label}: {error:?}"));
            assert_eq!(
                seam.decode(&ids).expect("decode"),
                chat,
                "{} {label}",
                release.label()
            );
        }
    }
}

/// The encoder's own `thinking_mode` is not one of the switches the server reads: refused by
/// name rather than ignored.
#[test]
fn thinking_mode_is_refused_by_name() {
    let seam =
        TokenizerSeam::new(load_hf_tokenizer(&reference_tokenizer_path()).expect("tokenizer"));
    let error = seam
        .encode_chat(&serde_json::json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_kwargs": {"thinking_mode": "chat"},
        }))
        .expect_err("thinking_mode is not read");
    assert!(error.to_string().contains("thinking_mode"), "{error}");
}
