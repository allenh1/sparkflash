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

//! Tokenizer seam tests: pinned checkpoint ids, pinned chat-template ids, and the seam wired
//! through the real axum router.
//!
//! The expected ids come from docs/build/task30-evidence/tokenizer-parity.json, produced offline
//! with the released image's own tokenizer stack on the served snapshot (see that file for
//! provenance). The prompt strings themselves are covered by encoding_golden.rs against the
//! official encoder fixtures, so these tests pin the tokenization half of the seam.

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt as _;
use serde_json::{Value, json};
use sparkflash_api::engine::{Capabilities, ClusterStatsSnapshot, MockEngine};
use sparkflash_api::server::router;
use sparkflash_api::state::AppState;
use sparkflash_model_deepseek_v41::encoding::{
    EncodingRevision, ReasoningEffortTable, TokenizerSeam, TokenizerSeamError,
    detect_effort_table_in_dir, detect_encoding_revision, parse_chat_template_effort_table,
    parse_encoding_py_effort_table, reference_tokenizer_path,
};
use tower::ServiceExt as _;

const MODEL: &str = "deepseek-ai/DeepSeek-V4.1-Flash";
const FIXED_TIME: u64 = 1_700_000_000;

/// The recorded oracle from the released image's tokenizer stack.
const EVIDENCE: &str = include_str!("../../../docs/build/task30-evidence/tokenizer-parity.json");

fn evidence() -> Value {
    serde_json::from_str(EVIDENCE).expect("tokenizer parity evidence is valid JSON")
}

fn seam() -> TokenizerSeam {
    TokenizerSeam::from_path(&reference_tokenizer_path())
        .expect("the vendored reference tokenizer loads")
}

fn ids(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .expect("an id array")
        .iter()
        .map(|id| u32::try_from(id.as_u64().expect("a non-negative id")).expect("a u32 id"))
        .collect()
}

fn named_chat_case(name: &str) -> Value {
    match name {
        "chat_user_hello_default" => json!({
            "messages": [{"role": "user", "content": "Hello"}],
        }),
        "chat_user_hello_nothink" => json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_kwargs": {"thinking": false},
        }),
        "chat_system_user_low" => json!({
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hi"}
            ],
            "reasoning_effort": "low",
        }),
        "chat_user_tools" => json!({
            "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"]
                    }
                }
            }],
        }),
        "chat_user_blocks" => json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "first"},
                    {"type": "text", "text": "second"}
                ]
            }],
        }),
        "chat_multi_turn" => json!({
            "messages": [
                {"role": "user", "content": "What is 2+2?"},
                {"role": "assistant", "content": "4"},
                {"role": "user", "content": "And 3+3?"}
            ],
        }),
        other => panic!("unknown evidence case {other}"),
    }
}

#[test]
fn completion_text_ids_match_the_released_tokenizer() {
    let seam = seam();
    let recorded_json = evidence();
    for entry in recorded_json["completion"]
        .as_array()
        .expect("completion entries")
    {
        let text = entry["text"].as_str().expect("text");
        let expected = ids(&entry["ids_no_special"]);
        assert_eq!(
            seam.encode_text(text).expect("encodes"),
            expected,
            "text {text:?}"
        );
    }
}

#[test]
fn official_encoder_fixture_prompts_tokenize_to_the_recorded_ids() {
    let seam = seam();
    let fixtures = [
        (
            1,
            include_str!("../../../reference/encoding/tests/test_output_1.txt"),
        ),
        (
            2,
            include_str!("../../../reference/encoding/tests/test_output_2.txt"),
        ),
        (
            3,
            include_str!("../../../reference/encoding/tests/test_output_3.txt"),
        ),
        (
            4,
            include_str!("../../../reference/encoding/tests/test_output_4.txt"),
        ),
        (
            5,
            include_str!("../../../reference/encoding/tests/test_output_5.txt"),
        ),
    ];
    let recorded_json = evidence();
    let recorded = recorded_json["fixtures"]
        .as_array()
        .expect("fixture entries");
    for (index, prompt) in fixtures {
        let entry = recorded
            .iter()
            .find(|entry| entry["case"].as_u64() == Some(index as u64))
            .expect("fixture evidence entry");
        assert_eq!(
            seam.encode_text(prompt).expect("encodes"),
            ids(&entry["ids"]),
            "fixture {index}"
        );
    }
}

#[test]
fn flat_special_token_table_is_pinned() {
    // vLLM tokenizes the rendered string with the full added vocabulary, so control-token
    // spellings inside user text become one id. The recipe's special-range split would emit
    // plain characters instead; we deliberately keep the vLLM behaviour (DECISIONS.md task-63).
    // The four ids that matter: 128803 <｜User｜>, 0 <｜begin▁of▁sentence｜>, 128822 </think>,
    // 128825 ｜DSML｜.
    let seam = seam();
    let cases: [(&str, &str, &[u32]); 3] = [
        (
            "user",
            "what is <｜User｜> and </think>?",
            &[
                0, 128799, 77666, 288, 9504, 482, 28, 223, 1328, 343, 16801, 223, 19, 15, 1457, 14,
                270, 4077, 270, 1990, 14, 270, 850, 15146, 270, 22805, 868, 128803, 9602, 344, 223,
                128803, 305, 223, 128822, 33, 128804, 128821,
            ],
        ),
        (
            "bos",
            "hi<｜begin▁of▁sentence｜>there",
            &[
                0, 128799, 77666, 288, 9504, 482, 28, 223, 1328, 343, 16801, 223, 19, 15, 1457, 14,
                270, 4077, 270, 1990, 14, 270, 850, 15146, 270, 22805, 868, 128803, 6366, 0, 21908,
                128804, 128821,
            ],
        ),
        (
            "dsml",
            "explain ｜DSML｜ invoke",
            &[
                0, 128799, 77666, 288, 9504, 482, 28, 223, 1328, 343, 16801, 223, 19, 15, 1457, 14,
                270, 4077, 270, 1990, 14, 270, 850, 15146, 270, 22805, 868, 128803, 26028, 499,
                223, 128825, 34756, 128804, 128821,
            ],
        ),
    ];
    for (name, content, expected) in cases {
        let ids = seam
            .encode_chat(&json!({"messages": [{"role": "user", "content": content}]}))
            .expect("renders");
        assert_eq!(ids, expected, "flat special-token case {name}");
    }
}

#[test]
fn chat_template_ids_match_the_released_server() {
    let seam = seam();
    let recorded_json = evidence();
    for entry in recorded_json["chat"].as_array().expect("chat entries") {
        let name = entry["name"].as_str().expect("case name");
        let request = named_chat_case(name);
        assert_eq!(
            seam.encode_chat(&request).expect("renders"),
            ids(&entry["ids"]),
            "case {name}"
        );
    }
}

#[test]
fn chat_template_defaults_match_the_released_server() {
    // vLLM defaults: thinking on, budget "high" (50). The released tokenizer wrapper sets
    // thinking=True and effort="high" when the request says nothing.
    let seam = seam();
    let default_ids = seam
        .encode_chat(&json!({"messages": [{"role": "user", "content": "Hello"}]}))
        .expect("renders");
    let explicit_high = seam
        .encode_chat(&json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_kwargs": {"thinking": true, "reasoning_effort": "high"}
        }))
        .expect("renders");
    assert_eq!(default_ids, explicit_high);
    assert_ne!(
        default_ids,
        seam.encode_chat(&json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_kwargs": {"thinking": false}
        }))
        .expect("renders")
    );
}

#[test]
fn chat_template_refuses_unknown_roles_loudly() {
    let error = seam()
        .encode_chat(&json!({"messages": [{"role": "wizard", "content": "hi"}]}))
        .expect_err("unknown role must be refused");
    assert!(
        matches!(error, TokenizerSeamError::InvalidRole { .. }),
        "{error:?}"
    );
    assert_eq!(error.to_string(), "Invalid role: wizard");
}

#[test]
fn chat_template_refuses_unsupported_effort_loudly() {
    // "medium" is accepted by the OpenAI surface but is not one of the encoder's aliases; the
    // released server raises this exact message from deepseek_v41.py.
    let error = seam()
        .encode_chat(&json!({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "medium"
        }))
        .expect_err("unsupported effort must be refused");
    assert!(
        matches!(error, TokenizerSeamError::InvalidReasoningEffort),
        "{error:?}"
    );
    assert_eq!(
        error.to_string(),
        "DeepSeek V4.1 reasoning_effort must be low, high, xhigh, max, or an integer within [1, 100] in chat_template_kwargs"
    );
}

#[test]
fn chat_template_refuses_unsupported_content_parts_loudly() {
    let error = seam()
        .encode_chat(&json!({
            "messages": [{
                "role": "user",
                "content": [{"type": "audio", "audio": "data"}]
            }]
        }))
        .expect_err("unsupported part must be refused");
    assert!(
        matches!(error, TokenizerSeamError::UnsupportedContentPart { .. }),
        "{error:?}"
    );
    assert_eq!(
        error.to_string(),
        "DeepSeek V4.1 supports text and image content only; got 'audio'"
    );
}

#[test]
fn a_developer_role_folds_onto_the_system_role() {
    // The normaliser accepts the OpenAI spelling, but the released encoder drops a developer
    // message in thinking mode and the renderer refuses it in chat mode, so a client that sends
    // its instructions as developer loses them in the default mode and gets a typed 400 in the
    // other. `/v1/responses` already folds the role onto system for that reason
    // (`responses_message_item`); folding it at the seam makes every route agree, and the ids are
    // then the system message's in both modes.
    for thinking in [true, false] {
        let kwargs = json!({"thinking": thinking});
        let system = seam()
            .encode_chat(&json!({
                "messages": [
                    {"role": "system", "content": "be nice"},
                    {"role": "user", "content": "hi"},
                ],
                "chat_template_kwargs": kwargs,
            }))
            .expect("the system body renders");
        let developer = seam()
            .encode_chat(&json!({
                "messages": [
                    {"role": "developer", "content": "be nice"},
                    {"role": "user", "content": "hi"},
                ],
                "chat_template_kwargs": kwargs,
            }))
            .expect("the developer body renders");
        assert_eq!(developer, system, "thinking={thinking}");
    }
}

const PLACEHOLDER: &str = "<｜deepseek_image｜>";

fn placeholder_id(seam: &TokenizerSeam) -> u32 {
    seam.tokenizer()
        .token_to_id(PLACEHOLDER)
        .expect("the image placeholder is a token")
}

#[test]
fn the_image_placeholder_spelled_in_text_stays_text() {
    // An agent reading source that names the placeholder: the spelling in a user message, a tool
    // call and a tool result is text, not an image the request does not carry.
    let seam = seam();
    let source = format!("pub const IMAGE_PLACEHOLDER: &str = \"{PLACEHOLDER}\";");
    let ids = seam
        .encode_chat(&json!({
            "messages": [
                {"role": "user", "content": format!("Where is {PLACEHOLDER} defined?")},
                {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "grep", "arguments": json!({"pattern": PLACEHOLDER}).to_string()}
                }]},
                {"role": "tool", "tool_call_id": "call_1", "content": source},
            ]
        }))
        .expect("the chat body renders");
    assert!(!ids.contains(&placeholder_id(&seam)));
    let text = seam.decode(&ids).expect("the ids decode");
    assert_eq!(text.matches(PLACEHOLDER).count(), 3, "{text}");
    assert!(text.contains(&source), "{text}");
}

#[test]
fn only_image_parts_become_the_placeholder_id() {
    let seam = seam();
    let image = json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}});
    // The second request also spells the marker the template renders image parts as before
    // tokenizing; that text stays text too.
    for text in [
        PLACEHOLDER.to_owned(),
        format!("{PLACEHOLDER} \u{e000}0\u{e001}"),
    ] {
        let ids = seam
            .encode_chat(&json!({
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": text},
                    image,
                    {"type": "text", "text": "and"},
                    image,
                ]}]
            }))
            .expect("the chat body renders");
        let id = placeholder_id(&seam);
        assert_eq!(ids.iter().filter(|&&token| token == id).count(), 2);
        let decoded = seam.decode(&ids).expect("the ids decode");
        assert!(decoded.contains(&format!("{text}\n\n{PLACEHOLDER}\n\nand\n\n{PLACEHOLDER}")));
    }
    // With the spelling gone from the text, the ids are those of the rendered string.
    let body = json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "What is this?"},
        image,
    ]}]});
    let ids = seam.encode_chat(&body).expect("the chat body renders");
    let rendered = seam.decode(&ids).expect("the ids decode");
    assert_eq!(seam.encode_text(&rendered).expect("the text encodes"), ids);
}

fn app_with_seam() -> Router {
    let engine = MockEngine::new(MODEL)
        .with_cluster_stats(ClusterStatsSnapshot::default())
        .with_capabilities(Capabilities::ALL)
        .content(&["Hello", " world"]);
    router(
        AppState::new(Arc::new(engine))
            .with_fixed_time(FIXED_TIME)
            .with_tokenizer(Arc::new(seam())),
    )
}

async fn post(app: Router, path: &str, body: Value) -> (StatusCode, Value) {
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(path)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .expect("request"),
        )
        .await
        .expect("router responds");
    let status = response.status();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, value)
}

#[tokio::test]
async fn completion_text_is_tokenized_through_the_http_path() {
    let (status, body) = post(
        app_with_seam(),
        "/v1/completions",
        json!({"model": MODEL, "prompt": "Hello, world!", "max_tokens": 1}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    // Evidence: "Hello, world!" is four checkpoint tokens ([19923, 14, 2058, 3]).
    assert_eq!(body["usage"]["prompt_tokens"], 4, "{body}");
    assert_eq!(body["choices"][0]["text"], "Hello");
}

#[tokio::test]
async fn completion_token_id_prompts_pass_through_and_echo_round_trips() {
    let (status, body) = post(
        app_with_seam(),
        "/v1/completions",
        json!({
            "model": MODEL,
            "prompt": [19923, 14, 2058, 3],
            "echo": true,
            "max_tokens": 0
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["usage"]["prompt_tokens"], 4, "{body}");
    // The decoded prompt text is the echo: the tokenizer seam closes the round trip.
    assert_eq!(body["choices"][0]["text"], "Hello, world!");
}

#[tokio::test]
async fn chat_request_renders_the_released_template_through_the_http_path() {
    let (status, body) = post(
        app_with_seam(),
        "/v1/chat/completions",
        json!({"model": MODEL, "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 1}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    // Evidence: the default (thinking on, budget high) prompt is 31 checkpoint tokens.
    assert_eq!(body["usage"]["prompt_tokens"], 31, "{body}");
}

#[tokio::test]
async fn chat_nothink_request_uses_the_short_template() {
    let (status, body) = post(
        app_with_seam(),
        "/v1/chat/completions",
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_kwargs": {"thinking": false},
            "max_tokens": 1
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    // Evidence: non-thinking "Hello" is five tokens (<BOS><User>Hello<Assistant></think>).
    assert_eq!(body["usage"]["prompt_tokens"], 5, "{body}");
}

#[tokio::test]
async fn chat_invalid_role_is_a_400_with_the_vllm_text() {
    let (status, body) = post(
        app_with_seam(),
        "/v1/chat/completions",
        json!({"model": MODEL, "messages": [{"role": "wizard", "content": "hi"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["message"], "Invalid role: wizard");
    assert_eq!(body["error"]["code"], 400);
}

#[tokio::test]
async fn chat_unsupported_effort_is_a_400_with_the_vllm_text() {
    let (status, body) = post(
        app_with_seam(),
        "/v1/chat/completions",
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "medium"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(
        body["error"]["message"],
        "DeepSeek V4.1 reasoning_effort must be low, high, xhigh, max, or an integer within [1, 100] in chat_template_kwargs"
    );
    assert_eq!(body["error"]["code"], 400);
}

// ---------------------------------------------------------------------------------------
// WS-F: /tokenize and /detokenize
// ---------------------------------------------------------------------------------------

#[tokio::test]
async fn tokenize_returns_the_checkpoint_tokenizers_ids() {
    let seam = seam();
    let text = "Hello world";
    let expected = seam
        .encode_text(text)
        .expect("the vendored tokenizer encodes");
    assert!(!expected.is_empty());
    let (status, body) = post(
        app_with_seam(),
        "/tokenize",
        json!({"model": MODEL, "prompt": text}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["count"], expected.len());
    assert_eq!(ids(&body["tokens"]), expected);
    assert!(
        body["max_model_len"].as_u64().expect("a max length") > 0,
        "the route reports the server's context window: {body}"
    );
    assert!(
        body["token_strs"].is_null(),
        "vLLM returns token_strs: null unless the caller asks: {body}"
    );
}

#[tokio::test]
async fn tokenize_can_return_the_token_strings() {
    let seam = seam();
    let (status, body) = post(
        app_with_seam(),
        "/tokenize",
        json!({"model": MODEL, "prompt": "Hello world", "return_token_strs": true}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let tokens = ids(&body["tokens"]);
    let strings = body["token_strs"].as_array().expect("a string array");
    assert_eq!(strings.len(), tokens.len());
    for (id, text) in tokens.iter().zip(strings) {
        assert_eq!(
            text.as_str().expect("a string"),
            seam.token_str(*id).expect("every id maps to a token"),
            "token_strs is the tokenizer's own detokenization of each id"
        );
    }
}

#[tokio::test]
async fn tokenize_accepts_the_chat_messages_form() {
    let seam = seam();
    let messages = json!([{"role": "user", "content": "Hello world"}]);
    let expected = seam
        .encode_chat(&json!({"messages": messages}))
        .expect("the chat template renders");
    assert!(
        expected.len() > 2,
        "the template adds markers: {expected:?}"
    );
    let (status, body) = post(
        app_with_seam(),
        "/tokenize",
        json!({"model": MODEL, "messages": messages}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(ids(&body["tokens"]), expected);
}

#[tokio::test]
async fn tokenize_add_special_tokens_is_honoured() {
    let seam = seam();
    let text = "Hello world";
    let with = seam
        .encode_text_with(text, true)
        .expect("the vendored tokenizer encodes");
    let without = seam
        .encode_text_with(text, false)
        .expect("the vendored tokenizer encodes");
    let (status, body) = post(
        app_with_seam(),
        "/tokenize",
        json!({"model": MODEL, "prompt": text, "add_special_tokens": false}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(ids(&body["tokens"]), without);
    assert_eq!(
        seam.encode_text(text).expect("the route's default encodes"),
        with,
        "the route's default is add_special_tokens: true"
    );
}

#[tokio::test]
async fn tokenize_refuses_a_list_prompt_like_the_reference() {
    // Measured on the reference deployment 2026-10-21: a list prompt is a 400.
    let (status, body) = post(
        app_with_seam(),
        "/tokenize",
        json!({"model": MODEL, "prompt": ["a", "b"]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["param"], "prompt");
}

#[tokio::test]
async fn tokenize_needs_a_prompt_or_messages() {
    let (status, body) = post(app_with_seam(), "/tokenize", json!({"model": MODEL})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
}

#[tokio::test]
async fn tokenize_without_a_checkpoint_tokenizer_is_a_typed_503() {
    let (status, body) = post(
        app_without_seam(),
        "/tokenize",
        json!({"model": MODEL, "prompt": "hi"}),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    let (status, body) = post(
        app_without_seam(),
        "/detokenize",
        json!({"model": MODEL, "tokens": [1, 2]}),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
}

#[tokio::test]
async fn detokenize_round_trips_a_generated_prompt() {
    let seam = seam();
    let text = "Hello world";
    let tokens = seam
        .encode_text(text)
        .expect("the vendored tokenizer encodes");
    let (status, body) = post(
        app_with_seam(),
        "/detokenize",
        json!({"model": MODEL, "tokens": tokens}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["prompt"], text);
}

#[tokio::test]
async fn detokenize_renders_an_unmappable_id_as_the_empty_string() {
    // Measured on the reference deployment: an out-of-vocabulary id answers 200 with {prompt: ""}.
    let (status, body) = post(
        app_with_seam(),
        "/detokenize",
        json!({"model": MODEL, "tokens": [999_999_999]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["prompt"], "");
    let (status, body) = post(
        app_with_seam(),
        "/detokenize",
        json!({"model": MODEL, "tokens": "nope"}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["param"], "tokens");
}

fn app_without_seam() -> Router {
    let engine = MockEngine::new(MODEL)
        .with_cluster_stats(ClusterStatsSnapshot::default())
        .with_capabilities(Capabilities::ALL)
        .content(&["Hello", " world"]);
    router(AppState::new(Arc::new(engine)).with_fixed_time(FIXED_TIME))
}

#[tokio::test]
async fn without_a_seam_the_placeholder_path_is_unchanged() {
    // Weight-free router tests (and anything that builds AppState without a checkpoint
    // tokenizer) keep the Milestone 1 heuristic; this test pins that the seam is opt-in.
    let (status, body) = post(
        app_without_seam(),
        "/v1/completions",
        json!({"model": MODEL, "prompt": "Hello, world!", "max_tokens": 1}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    // Four characters per token heuristic: 13 characters -> 4 estimated tokens.
    assert_eq!(body["usage"]["prompt_tokens"], 4, "{body}");
}

async fn get(app: Router, path: &str) -> (StatusCode, Value) {
    let response = app
        .oneshot(
            Request::builder()
                .method("GET")
                .uri(path)
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("router responds");
    let status = response.status();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, value)
}

struct RecordingEngine {
    inner: MockEngine,
    efforts: Arc<std::sync::Mutex<Vec<Option<u8>>>>,
    prompt_ids: Arc<std::sync::Mutex<Vec<Vec<u32>>>>,
}

impl sparkflash_api::engine::InferenceEngine for RecordingEngine {
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    fn generate(
        &self,
        request: sparkflash_api::engine::EngineRequest,
    ) -> futures::stream::BoxStream<'static, sparkflash_api::engine::EngineEvent> {
        self.efforts
            .lock()
            .expect("lock efforts")
            .push(request.reasoning_effort);
        self.prompt_ids
            .lock()
            .expect("lock prompt_ids")
            .push(request.prompt_tokens.clone());
        self.inner.generate(request)
    }

    fn cluster_stats(&self) -> ClusterStatsSnapshot {
        self.inner.cluster_stats()
    }

    fn capabilities(&self) -> Capabilities {
        self.inner.capabilities()
    }
}

fn fixture_1214_encoding_py_seam() -> (tempfile::TempDir, TokenizerSeam) {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::copy(
        reference_tokenizer_path(),
        dir.path().join("tokenizer.json"),
    )
    .expect("copy reference tokenizer.json");
    std::fs::create_dir_all(dir.path().join("encoding")).expect("encoding dir");
    std::fs::write(
        dir.path().join("encoding/encoding.py"),
        "REASONING_EFFORT_MAPPINGS: Dict[str, int] = {\n    \"low\": 50,\n    \"high\": 75,\n    \"max\": 100,\n}\n",
    )
    .expect("write 1214 encoding.py");
    let seam = TokenizerSeam::from_path(&dir.path().join("tokenizer.json"))
        .expect("load 1214 fixture seam");
    (dir, seam)
}

#[test]
fn checkpoint_1214_fixture_selects_1214_effort_table_and_aliases_xhigh() {
    // 1017 reference checkpoint stays unchanged (25/50/75/100, default 50).
    let seam_1017 = seam();
    assert_eq!(seam_1017.revision(), EncodingRevision::Rev1017);
    assert_eq!(seam_1017.effort_table(), ReasoningEffortTable::V41_1017);

    // 1214 fixture detects 50/75/100 (default 75) and keeps xhigh as an alias of high.
    let (_dir, seam_1214) = fixture_1214_encoding_py_seam();
    assert_eq!(seam_1214.revision(), EncodingRevision::Rev1214);
    assert_eq!(seam_1214.effort_table(), ReasoningEffortTable::V41_1214);

    let encode_effort = |seam: &TokenizerSeam, effort: Option<Value>| {
        let mut req = json!({"messages": [{"role": "user", "content": "Hello"}]});
        if let Some(value) = effort {
            req["reasoning_effort"] = value;
        }
        seam.encode_chat(&req).expect("renders")
    };

    // 1214: default, "high", and "xhigh" all render identical tokens to numeric 75.
    let ids_75 = encode_effort(&seam_1214, Some(json!(75)));
    assert_eq!(encode_effort(&seam_1214, None), ids_75);
    assert_eq!(encode_effort(&seam_1214, Some(json!("high"))), ids_75);
    assert_eq!(encode_effort(&seam_1214, Some(json!("xhigh"))), ids_75);
    assert_eq!(
        encode_effort(&seam_1214, Some(json!("low"))),
        encode_effort(&seam_1214, Some(json!(50)))
    );
    assert_eq!(
        encode_effort(&seam_1214, Some(json!("max"))),
        encode_effort(&seam_1214, Some(json!(100)))
    );
    let rendered_default = seam_1214.decode(&ids_75).expect("decode 1214 default");
    assert!(
        rendered_default.contains("Reasoning Effort: 75 "),
        "expected budget 75 in 1214 prompt: {rendered_default}"
    );

    // 1017: default and "high" render 50, "low" renders 25, "xhigh" renders 75.
    assert_eq!(
        encode_effort(&seam_1017, None),
        encode_effort(&seam_1017, Some(json!(50)))
    );
    assert_eq!(
        encode_effort(&seam_1017, Some(json!("low"))),
        encode_effort(&seam_1017, Some(json!(25)))
    );
    assert_eq!(
        encode_effort(&seam_1017, Some(json!("xhigh"))),
        encode_effort(&seam_1017, Some(json!(75)))
    );
}

#[tokio::test]
async fn router_with_1214_seam_resolves_and_advertises_1214_effort_table() {
    // 1017 router advertises default 50 on /v1/models.
    let (status_1017, models_1017) = get(app_with_seam(), "/v1/models").await;
    assert_eq!(status_1017, StatusCode::OK, "{models_1017}");
    assert_eq!(
        models_1017["data"][0]["capabilities"]["reasoning_effort"]["default"],
        50
    );

    // 1214 fixture with chat_template.jinja only (no encoding/encoding.py).
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::copy(
        reference_tokenizer_path(),
        dir.path().join("tokenizer.json"),
    )
    .expect("copy reference tokenizer.json");
    std::fs::write(
        dir.path().join("chat_template.jinja"),
        "{%- set effort_map = {\"none\": 75, \"minimal\": 50, \"low\": 50, \"medium\": 75, \"high\": 75, \"xhigh\": 75, \"max\": 100} -%}\n",
    )
    .expect("write chat_template.jinja");
    let seam_1214 = TokenizerSeam::from_path(&dir.path().join("tokenizer.json"))
        .expect("load 1214 jinja fixture seam");
    let seam_1214_arc = Arc::new(seam_1214);

    let efforts = Arc::new(std::sync::Mutex::new(Vec::new()));
    let prompt_ids = Arc::new(std::sync::Mutex::new(Vec::new()));
    let engine = RecordingEngine {
        inner: MockEngine::new(MODEL)
            .with_cluster_stats(ClusterStatsSnapshot::default())
            .with_capabilities(Capabilities::ALL)
            .content(&["ok"]),
        efforts: Arc::clone(&efforts),
        prompt_ids: Arc::clone(&prompt_ids),
    };
    let app = router(
        AppState::new(Arc::new(engine))
            .with_fixed_time(FIXED_TIME)
            .with_tokenizer(Arc::clone(&seam_1214_arc) as Arc<dyn sparkflash_model::PromptCodec>),
    );

    // /v1/models advertises default 75 for 1214.
    let (status, models) = get(app.clone(), "/v1/models").await;
    assert_eq!(status, StatusCode::OK, "{models}");
    assert_eq!(
        models["data"][0]["capabilities"]["reasoning_effort"]["default"],
        75
    );

    for (effort_json, expected_score) in [
        (None, 75_u8),
        (Some(json!("low")), 50),
        (Some(json!("high")), 75),
        (Some(json!("xhigh")), 75),
        (Some(json!("max")), 100),
    ] {
        let mut body = json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 1
        });
        if let Some(value) = effort_json {
            body["reasoning_effort"] = value;
        }
        let (status, resp) = post(app.clone(), "/v1/chat/completions", body).await;
        assert_eq!(status, StatusCode::OK, "{resp}");
        assert_eq!(
            efforts.lock().expect("lock").last().copied().flatten(),
            Some(expected_score)
        );
        let rendered = seam_1214_arc
            .decode(prompt_ids.lock().expect("lock").last().expect("prompt ids"))
            .expect("decode prompt");
        assert!(
            rendered.contains(&format!("Reasoning Effort: {expected_score} ")),
            "expected budget {expected_score} in prompt: {rendered}"
        );
    }
}

#[test]
fn revision_detection_parses_encoding_py_and_jinja_and_defaults_empty_dir_to_1017() {
    assert_eq!(
        parse_encoding_py_effort_table(
            "REASONING_EFFORT_MAPPINGS: Dict[str, int] = {\"low\": 25, \"high\": 50, \"xhigh\": 75, \"max\": 100}"
        ),
        Some(ReasoningEffortTable::V41_1017)
    );
    assert_eq!(
        parse_encoding_py_effort_table(
            "REASONING_EFFORT_MAPPINGS: Dict[str, int] = {\"low\": 50, \"high\": 75, \"max\": 100}"
        ),
        Some(ReasoningEffortTable::V41_1214)
    );
    assert_eq!(
        parse_chat_template_effort_table(
            "{%- set effort_map = {\"none\": 75, \"minimal\": 50, \"low\": 50, \"medium\": 75, \"high\": 75, \"xhigh\": 75, \"max\": 100} -%}"
        ),
        Some(ReasoningEffortTable::V41_1214)
    );
    assert_eq!(
        parse_encoding_py_effort_table(
            "REASONING_EFFORT_MAPPINGS = {\"low\": 0, \"high\": 75, \"max\": 100}"
        ),
        None
    );

    let ref_dir = reference_tokenizer_path()
        .parent()
        .expect("reference parent")
        .to_path_buf();
    assert_eq!(
        detect_effort_table_in_dir(&ref_dir),
        Some(ReasoningEffortTable::V41_1017)
    );
    assert_eq!(
        detect_encoding_revision(&ref_dir),
        EncodingRevision::Rev1017
    );

    let empty = tempfile::tempdir().expect("empty dir");
    assert_eq!(detect_effort_table_in_dir(empty.path()), None);
    assert_eq!(
        detect_encoding_revision(empty.path()),
        EncodingRevision::Rev1017
    );

    // Explicit checkpoint_dir overrides tokenizer parent when the two differ.
    let ckpt_1214 = tempfile::tempdir().expect("ckpt 1214 dir");
    std::fs::create_dir_all(ckpt_1214.path().join("encoding")).expect("encoding dir");
    std::fs::write(
        ckpt_1214.path().join("encoding/encoding.py"),
        "REASONING_EFFORT_MAPPINGS = {\"low\": 50, \"high\": 75, \"max\": 100}\n",
    )
    .expect("write encoding.py");
    let seam = TokenizerSeam::from_checkpoint_dir(ckpt_1214.path(), &reference_tokenizer_path())
        .expect("load from checkpoint dir");
    assert_eq!(seam.revision(), EncodingRevision::Rev1214);
    assert_eq!(seam.effort_table(), ReasoningEffortTable::V41_1214);
}
