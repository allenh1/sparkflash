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

//! A served reply format through the real router (doc 11 T1c).
//!
//! The state's reply chooses the layer the engine is read through and whether the router parses
//! DSML. Calls are lifted only when the request offered tools (D183); the device path's layer
//! lifts calls and leaves reasoning to the driver (D184); a model that never writes a call claims
//! no tools and refuses a request that offers them.

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt as _;
use serde_json::{Value, json};
use sparkflash_api::engine::{Capabilities, FinishReason, MockEngine};
use sparkflash_api::reply::{Layer, Reply};
use sparkflash_api::server::router;
use sparkflash_api::state::AppState;
use tower::ServiceExt as _;

const MODEL: &str = "test/reply-layer";

/// The end of the reasoning a full layer splits off (the stream opens inside `<think>`).
const THINK_END: &str = "Read the file first.</think>";

const FUNCTION_CALL: &str = "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/lib.rs\n</parameter>\n</function>\n</tool_call>";
const ARG_KEY_CALL: &str =
    "<tool_call>read_file<arg_key>path</arg_key><arg_value>src/lib.rs</arg_value></tool_call>";
const DSML_CALL: &str = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read_file\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">src/lib.rs</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";

fn engine(content: &[&str]) -> MockEngine {
    MockEngine::new(MODEL)
        .with_capabilities(Capabilities::ALL)
        .content(content)
        .with_finish_reason(FinishReason::Stop)
}

fn app(engine: MockEngine, reply: Option<(Reply, Layer)>) -> Router {
    let state = AppState::new(Arc::new(engine));
    let state = match reply {
        Some((reply, layer)) => state.with_reply(reply, layer),
        None => state,
    };
    router(state.with_fixed_time(1_700_000_000))
}

async fn send(app: Router, method: &str, uri: &str, body: Option<&Value>) -> (StatusCode, Value) {
    let request = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(body.map_or_else(Body::empty, |body| {
            Body::from(serde_json::to_vec(body).expect("json body"))
        }))
        .expect("request");
    let response = app.oneshot(request).await.expect("router answer");
    let status = response.status();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    (status, serde_json::from_slice(&bytes).expect("JSON body"))
}

fn chat(tools: bool) -> Value {
    let mut body = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "inspect the repo"}],
    });
    if tools {
        body["tools"] = json!([{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "read a file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"]
                }
            }
        }]);
    }
    body
}

fn named(name: &str, layer: Layer) -> Option<(Reply, Layer)> {
    Some((Reply::named(name).expect("a reply format"), layer))
}

async fn chat_message(app: Router, tools: bool) -> Value {
    let (status, body) = send(app, "POST", "/v1/chat/completions", Some(&chat(tools))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    body["choices"][0].clone()
}

#[tokio::test]
async fn a_call_is_lifted_only_when_the_request_offered_tools() {
    for (format, call) in [
        ("tool_call_function", FUNCTION_CALL),
        ("tool_call_arg_key", ARG_KEY_CALL),
    ] {
        let offered = chat_message(
            app(
                engine(&[THINK_END, "I'll look.", call]),
                named(format, Layer::Full),
            ),
            true,
        )
        .await;
        assert_eq!(offered["finish_reason"], "tool_calls", "{format}");
        assert_eq!(
            offered["message"]["tool_calls"][0]["function"]["name"], "read_file",
            "{format}"
        );
        let unoffered = chat_message(
            app(
                engine(&[THINK_END, "I'll look.", call]),
                named(format, Layer::Full),
            ),
            false,
        )
        .await;
        assert_eq!(unoffered["finish_reason"], "stop", "{format}");
        assert!(
            unoffered["message"]["tool_calls"].is_null(),
            "{format}: {unoffered}"
        );
        let content = unoffered["message"]["content"].as_str().expect("content");
        assert!(content.contains("<tool_call>"), "{format}: {content:?}");
        assert!(content.contains("src/lib.rs"), "{format}: {content:?}");
    }
}

#[tokio::test]
async fn the_device_layer_lifts_calls_and_leaves_reasoning_to_the_driver() {
    // A device driver splits `</think>` itself: the layer sees reasoning already on its channel,
    // and an answer that itself mentions </think> is not cut again.
    let engine = engine(&["The tag </think> closes thinking. ", ARG_KEY_CALL])
        .reasoning(&["Read the file first."]);
    let choice = chat_message(
        app(engine, named("tool_call_arg_key", Layer::CallsOnly)),
        true,
    )
    .await;
    assert_eq!(choice["finish_reason"], "tool_calls");
    let message = &choice["message"];
    assert_eq!(message["reasoning_content"], "Read the file first.");
    assert_eq!(message["content"], "The tag </think> closes thinking. ");
    assert_eq!(message["tool_calls"][0]["function"]["name"], "read_file");
    let arguments: Value = serde_json::from_str(
        message["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .expect("arguments"),
    )
    .expect("arguments JSON");
    assert_eq!(arguments, json!({"path": "src/lib.rs"}));
}

#[tokio::test]
async fn the_router_parses_dsml_only_for_a_dsml_reply() {
    let lifted = chat_message(app(engine(&[DSML_CALL]), None), true).await;
    assert_eq!(
        lifted["finish_reason"], "tool_calls",
        "the default reply is DSML"
    );
    assert_eq!(
        lifted["message"]["tool_calls"][0]["function"]["name"],
        "read_file"
    );

    let kept = chat_message(
        app(
            engine(&[THINK_END, DSML_CALL]),
            named("tool_call_function", Layer::Full),
        ),
        true,
    )
    .await;
    assert_eq!(kept["finish_reason"], "stop");
    assert!(kept["message"]["tool_calls"].is_null(), "{kept}");
    assert_eq!(kept["message"]["content"], DSML_CALL);
}

#[tokio::test]
async fn a_model_that_never_writes_a_call_refuses_offered_tools() {
    let plain = || {
        app(
            engine(&["I'll look. ", FUNCTION_CALL]),
            Some((Reply::plain(), Layer::Full)),
        )
    };
    let (status, body) = send(plain(), "POST", "/v1/chat/completions", Some(&chat(true))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    let message = body["error"]["message"].as_str().expect("message");
    assert!(message.contains("tools capability"), "{message}");
    assert!(
        message.contains("SPARKFLASH_IGNORE_UNAPPLIED_OPTIONS"),
        "{message}"
    );

    let choice = chat_message(plain(), false).await;
    assert_eq!(choice["finish_reason"], "stop");

    let (status, models) = send(plain(), "GET", "/v1/models", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(models["data"][0]["capabilities"]["tools"], false);
}

#[tokio::test]
async fn the_waiver_serves_offered_tools_with_call_text_as_content() {
    let waived = app(
        engine(&["I'll look. ", FUNCTION_CALL]),
        Some((Reply::plain().waiving_the_tools_refusal(), Layer::Full)),
    );
    let choice = chat_message(waived, true).await;
    assert_eq!(choice["finish_reason"], "stop");
    assert!(choice["message"]["tool_calls"].is_null(), "{choice}");
    assert_eq!(
        choice["message"]["content"],
        format!("I'll look. {FUNCTION_CALL}")
    );
}
