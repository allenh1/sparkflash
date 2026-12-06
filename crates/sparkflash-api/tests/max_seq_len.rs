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

//! DECISIONS.md D5: SPARK_MAX_SEQ_LEN is the sequence length actually served.
//!
//! Its own test binary because it mutates a process-global environment variable, which
//! would otherwise be visible to the other integration tests running in parallel. Only the
//! async test touches the environment; the pure parser test reads nothing from it.

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt as _;
use serde_json::{Value, json};
use sparkflash_api::MockCodec;
use sparkflash_api::engine::{MockEngine, max_seq_len_for, parse_max_seq_len_within};
use sparkflash_api::server::router;
use sparkflash_api::state::AppState;
use sparkflash_model::ModelDescriptor;
use tower::ServiceExt as _;

const MODEL: &str = "test/windowed-model";
const ENV: &str = "SPARK_MAX_SEQ_LEN";
/// The served card's window: the override is honoured only within it.
const WINDOW: usize = 65_536;

fn app() -> Router {
    let descriptor = ModelDescriptor {
        context_tokens: WINDOW,
        ..ModelDescriptor::for_id(MODEL)
    };
    router(
        AppState::new(Arc::new(MockEngine::new(MODEL)), Arc::new(MockCodec))
            .with_model_descriptor(Arc::new(descriptor))
            .with_fixed_time(1_700_000_000),
    )
}

/// GET a route on a router built now, so the value is read fresh on every request.
async fn get(uri: &str) -> Value {
    let request = Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .expect("request");
    let response = app().oneshot(request).await.expect("router responds");
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body collects")
        .to_bytes();
    serde_json::from_slice(&bytes).expect("json")
}

async fn served_context_length() -> Value {
    get("/v1/models").await["data"][0]["context_length"].clone()
}

async fn served_cluster_max_seq_len() -> Value {
    get("/v1/cluster/stats").await["max_seq_len"].clone()
}

fn set_env(value: &str) {
    // SAFETY: only the async test mutates the environment and no other thread in this
    // binary reads it concurrently.
    unsafe { std::env::set_var(ENV, value) };
}

fn clear_env() {
    // SAFETY: as above.
    unsafe { std::env::remove_var(ENV) };
}

#[test]
fn boundary_values_are_accepted_or_rejected_explicitly() {
    let parse = |raw: &str| parse_max_seq_len_within(raw, WINDOW);
    // Exactly the model window is legal; one token more is not a window we have.
    assert_eq!(parse("65536"), Some(65_536));
    assert_eq!(parse("65537"), None);
    assert_eq!(parse(&usize::MAX.to_string()), None);
    // usize::from_str accepts a leading sign, so the digits are checked first.
    assert_eq!(parse("+32768"), None);
    assert_eq!(parse("-1"), None);
    // Underscore separators are not decimal digits.
    assert_eq!(parse("65_536"), None);
    assert_eq!(parse("0"), None);
    assert_eq!(parse(""), None);
    assert_eq!(parse("not-a-number"), None);
    // Surrounding whitespace survives shell quoting, so it is tolerated.
    assert_eq!(parse("32768\n"), Some(32_768));
    assert_eq!(parse("  32768  "), Some(32_768));
}

#[tokio::test]
async fn spark_max_seq_len_overrides_the_served_window() {
    clear_env();
    assert_eq!(max_seq_len_for(WINDOW), WINDOW);
    assert_eq!(served_context_length().await, json!(WINDOW));
    assert_eq!(served_cluster_max_seq_len().await, json!(WINDOW));

    // A usable override reaches both endpoints.
    set_env("16384");
    assert_eq!(max_seq_len_for(WINDOW), 16_384);
    assert_eq!(served_context_length().await, json!(16_384));
    assert_eq!(served_cluster_max_seq_len().await, json!(16_384));

    // Exactly the model window is accepted.
    set_env("65536");
    assert_eq!(served_context_length().await, json!(WINDOW));
    assert_eq!(served_cluster_max_seq_len().await, json!(WINDOW));

    // Everything unusable falls back to the window instead of being advertised.
    let oversized = usize::MAX.to_string();
    for rejected in [
        "65537",
        oversized.as_str(),
        "+32768",
        "-1",
        "65_536",
        "0",
        "",
        "not-a-number",
    ] {
        set_env(rejected);
        assert_eq!(max_seq_len_for(WINDOW), WINDOW, "rejected {rejected:?}");
        assert_eq!(
            served_context_length().await,
            json!(WINDOW),
            "rejected {rejected:?}"
        );
        assert_eq!(
            served_cluster_max_seq_len().await,
            json!(WINDOW),
            "rejected {rejected:?}"
        );
    }

    // A trailing newline or space is tolerated.
    set_env("32768\n");
    assert_eq!(served_context_length().await, json!(32_768));
    assert_eq!(served_cluster_max_seq_len().await, json!(32_768));

    clear_env();
    assert_eq!(served_context_length().await, json!(WINDOW));
}
