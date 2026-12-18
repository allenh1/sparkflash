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

//! The console's own calls out: to the lead node's agent, to the serving node, and to the pool.

use crate::state::App;
use bytes::Bytes;
use http::{HeaderValue, Method, StatusCode, header};
use http_body_util::{BodyExt, Full};
use serde_json::Value;
use std::time::Duration;

/// The header the lead's agent reads its secret from.
pub const AGENT_SECRET_HEADER: &str = "x-sparkflash-agent-secret";
/// The header the lead's agent asks of every call that changes something.
pub const AGENT_ACTION_HEADER: &str = "x-sparkflash-web";

/// A reply read whole.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reply {
    /// The status.
    pub status: StatusCode,
    /// The content type, when stated.
    pub content_type: Option<HeaderValue>,
    /// The body.
    pub body: Bytes,
}

impl Reply {
    /// The body as JSON, when it is JSON.
    #[must_use]
    pub fn json(&self) -> Option<Value> {
        serde_json::from_slice(&self.body).ok()
    }
}

async fn send(
    app: &App,
    request: hyper::Request<Full<Bytes>>,
    limit: Duration,
) -> Result<Reply, String> {
    let reply = tokio::time::timeout(limit, app.http.request(request))
        .await
        .map_err(|_| format!("no answer within {} s", limit.as_secs()))?
        .map_err(|error| format!("{error}"))?;
    let status = reply.status();
    let content_type = reply.headers().get(header::CONTENT_TYPE).cloned();
    let body = tokio::time::timeout(limit, reply.into_body().collect())
        .await
        .map_err(|_| format!("the reply did not end within {} s", limit.as_secs()))?
        .map_err(|error| format!("{error}"))?
        .to_bytes();
    Ok(Reply {
        status,
        content_type,
        body,
    })
}

/// Calls the lead's agent. `path_and_query` starts with `/api/`.
pub async fn agent(
    app: &App,
    method: Method,
    path_and_query: &str,
    body: Bytes,
) -> Result<Reply, String> {
    let config = app.config();
    if config.agent.url.is_empty() {
        return Err("no lead agent is configured (agent.url)".to_owned());
    }
    let secrets = app.secrets();
    let Some(secret) = secrets.agent_secret.as_deref() else {
        return Err("the agent's secret cannot be read (agent.secret_file)".to_owned());
    };
    let uri = format!("{}{path_and_query}", config.agent.url.trim_end_matches('/'));
    let mut request = hyper::Request::builder()
        .method(method.clone())
        .uri(&uri)
        .header(AGENT_SECRET_HEADER, secret);
    if method != Method::GET {
        request = request.header(AGENT_ACTION_HEADER, "1");
    }
    if !body.is_empty() {
        request = request.header(header::CONTENT_TYPE, "application/json");
    }
    let request = request
        .body(Full::new(body))
        .map_err(|error| format!("{error}"))?;
    send(app, request, Duration::from_secs(config.agent.timeout_secs))
        .await
        .map_err(|error| {
            format!(
                "the lead agent at {} did not answer: {error}",
                config.agent.url
            )
        })
}

/// Reads a path of the serving node with the gateway's key, for the console's own readings.
pub async fn serving(app: &App, path: &str, limit: Duration) -> Result<Reply, String> {
    let config = app.config();
    let uri = format!("{}{path}", config.gateway.upstream.trim_end_matches('/'));
    let mut request = hyper::Request::builder().method(Method::GET).uri(&uri);
    if let Some(key) = app.secrets().upstream_key.as_deref() {
        request = request.header(header::AUTHORIZATION, format!("Bearer {key}"));
    }
    let request = request
        .body(Full::new(Bytes::new()))
        .map_err(|error| format!("{error}"))?;
    send(app, request, limit).await
}

/// Reads the pool's counters. The pool serves a connection one section, so the console opens
/// an empty section of its own to ask; it never reads or writes a page.
#[cfg(target_os = "linux")]
pub fn pool_stat(addr: &str, secret_file: Option<&std::path::Path>) -> Result<Value, String> {
    use sparkflash_kv::pool::{AuthKey, ModelFingerprint, PoolClient, PoolConfig};
    /// The geometry of the console's empty section: the page size the serving engines use.
    const PAGE_BYTES: usize = 56_960;
    let mut config = PoolConfig::new(addr, ModelFingerprint::of("sparkflash-console", b"", b""));
    config.io_timeout = Duration::from_secs(5);
    if let Some(file) = secret_file {
        config.secret = Some(AuthKey::from_file(file).map_err(|error| format!("{error}"))?);
    }
    let stat = PoolClient::new(config, PAGE_BYTES)
        .stat()
        .map_err(|error| format!("{error}"))?;
    serde_json::to_value(stat).map_err(|error| format!("{error}"))
}

/// Reads the pool's counters. The pool's client is a Linux crate, so elsewhere there is nothing
/// to read them with.
#[cfg(not(target_os = "linux"))]
pub fn pool_stat(_addr: &str, _secret_file: Option<&std::path::Path>) -> Result<Value, String> {
    Err("this build cannot read the pool: the pool's client is built on Linux only".to_owned())
}
