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

//! The gateway: the address clients call.
//!
//! Each call is checked against its API token, forwarded to the serving node with the node's
//! own key, and read on its way back for what it used. The reply's bytes pass through as they
//! arrive, so a stream stays a stream. One record a call is queued for the database when the
//! reply ends, however it ends: completed, failed, timed out, or dropped by the client.
//!
//! `/health` and `/readyz` are forwarded without a token, for load balancers and launch
//! scripts. The serving node's operator routes (`/metrics`, `/v1/cluster/stats`, `/v1/admin`)
//! need an administrator's token.

use crate::db::CallRecord;
use crate::remote;
use crate::state::{App, Caller, Refusal, ServedModel};
use crate::usage::{Reading, SseScan};
use axum::Router;
use axum::body::Body;
use axum::extract::{ConnectInfo, Request, State};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use futures::Stream;
use http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, header};
use http_body_util::{BodyDataStream, BodyExt, Full};
use hyper::body::Incoming;
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

/// The gateway's router: every path is a call to forward.
pub fn router(app: Arc<App>) -> Router {
    Router::new().fallback(handle).with_state(app)
}

/// The most bytes of a JSON reply the gateway keeps to read its usage from. A longer reply
/// passes through whole and is recorded with unknown counts.
const JSON_LIMIT: usize = 8 << 20;

/// Headers that belong to one connection, or that the gateway sets itself.
fn passes(name: &HeaderName) -> bool {
    !matches!(
        name.as_str(),
        "host"
            | "authorization"
            | "x-api-key"
            | "cookie"
            | "content-length"
            | "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "proxy-connection"
            | "te"
            | "trailer"
            | "transfer-encoding"
            | "upgrade"
    )
}

/// The token a request presents: a bearer, or the messages dialect's `x-api-key`.
#[must_use]
pub fn presented_token(headers: &HeaderMap) -> Option<&str> {
    let bearer = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| {
            value
                .strip_prefix("Bearer ")
                .or_else(|| value.strip_prefix("bearer "))
        })
        .map(str::trim);
    bearer.or_else(|| {
        headers
            .get("x-api-key")
            .and_then(|value| value.to_str().ok())
            .map(str::trim)
    })
}

/// The serving node's model card, when it answers: the served id and the aliases it accepts.
async fn served_model(app: &Arc<App>) -> Option<ServedModel> {
    let reply = remote::serving(app, "/v1/models", Duration::from_secs(5))
        .await
        .ok()?;
    if !reply.status.is_success() {
        return None;
    }
    let body = reply.json()?;
    let card = body.get("data")?.as_array()?.first()?;
    let id = card.get("id")?.as_str()?.to_owned();
    let aliases = card
        .get("aliases")
        .and_then(Value::as_array)
        .map(|aliases| {
            aliases
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    Some(ServedModel { id, aliases })
}

/// An error in the dialect the path speaks, so a client's own library reads it.
#[must_use]
pub fn error_response(
    path: &str,
    status: u16,
    message: &str,
    retry_after: Option<u64>,
) -> Response {
    let kind = match status {
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        400 => "invalid_request_error",
        _ => "api_error",
    };
    let body = if path.starts_with("/v1/messages") {
        json!({"type": "error", "error": {"type": kind, "message": message}})
    } else {
        json!({"error": {"message": message, "type": kind, "param": Value::Null, "code": status}})
    };
    let mut response = (
        StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        axum::Json(body),
    )
        .into_response();
    if status == 401 {
        response
            .headers_mut()
            .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    }
    if let Some(seconds) = retry_after
        && let Ok(value) = HeaderValue::from_str(&seconds.to_string())
    {
        response.headers_mut().insert(header::RETRY_AFTER, value);
    }
    response
}

/// One call's bookkeeping from its first byte to its record.
struct Meter {
    app: Arc<App>,
    caller: Option<Caller>,
    record: CallRecord,
    began: Instant,
    first_byte: Option<Instant>,
    reading: Reading,
}

impl Meter {
    fn begin(
        app: &Arc<App>,
        caller: Option<Caller>,
        source: &'static str,
        path: &str,
        client_ip: String,
    ) -> Self {
        app.live.in_flight.fetch_add(1, Ordering::Relaxed);
        Self {
            app: Arc::clone(app),
            record: CallRecord {
                token_id: caller.as_ref().map(|caller| caller.token.id),
                user_id: caller.as_ref().map(|caller| caller.user.id),
                source,
                endpoint: path.to_owned(),
                client_ip,
                ..CallRecord::default()
            },
            caller,
            began: Instant::now(),
            first_byte: None,
            reading: Reading::default(),
        }
    }

    /// Ends the call: `status` is what the client was answered, `error` why it failed.
    fn finish(mut self, status: u16, error: Option<String>) {
        self.app.live.in_flight.fetch_sub(1, Ordering::Relaxed);
        self.app.live.served.fetch_add(1, Ordering::Relaxed);
        let reading = std::mem::take(&mut self.reading);
        let mut record = std::mem::take(&mut self.record);
        record.status = i32::from(status);
        record.error = error
            .or(reading.error.filter(|_| status >= 400))
            .unwrap_or_default();
        record.usage = reading.usage;
        record.total_ms = self.began.elapsed().as_secs_f64() * 1000.0;
        record.ttft_ms = reading.ttft_ms.or_else(|| {
            self.first_byte
                .map(|at| at.duration_since(self.began).as_secs_f64() * 1000.0)
        });
        record.decode_tps = reading.decode_tps;
        record.prefill_tps = reading.prefill_tps;
        if record.model.is_empty() {
            record.model = reading.model.unwrap_or_default();
        }
        if let Some(caller) = &self.caller {
            self.app.tokens.used(&caller.hash, record.usage.billable());
        }
        self.app.record(record);
    }
}

enum Scan {
    Events(SseScan),
    Json(Vec<u8>),
    Opaque,
}

/// The reply body on its way to the client: passed on, read for usage, and recorded at its end.
struct Tap {
    upstream: BodyDataStream<Incoming>,
    meter: Option<Meter>,
    scan: Scan,
    status: u16,
    deadline: Pin<Box<tokio::time::Sleep>>,
}

impl Tap {
    fn close(&mut self, status: u16, error: Option<String>) -> Bytes {
        let Some(mut meter) = self.meter.take() else {
            return Bytes::new();
        };
        let rest = match &mut self.scan {
            Scan::Events(scan) => scan.finish(&mut meter.reading),
            Scan::Json(body) => {
                if let Ok(document) = serde_json::from_slice::<Value>(body) {
                    meter.reading.absorb(&document);
                }
                Bytes::new()
            }
            Scan::Opaque => Bytes::new(),
        };
        meter.finish(status, error);
        rest
    }
}

impl Stream for Tap {
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        if this.meter.is_none() {
            return Poll::Ready(None);
        }
        loop {
            match Pin::new(&mut this.upstream).poll_next(context) {
                Poll::Ready(Some(Ok(bytes))) => {
                    let Some(meter) = this.meter.as_mut() else {
                        return Poll::Ready(None);
                    };
                    meter.first_byte.get_or_insert_with(Instant::now);
                    meter.record.response_bytes += i64::try_from(bytes.len()).unwrap_or(0);
                    let out = match &mut this.scan {
                        Scan::Events(scan) => scan.feed(bytes, &mut meter.reading),
                        Scan::Json(body) => {
                            if body.len() + bytes.len() <= JSON_LIMIT {
                                body.extend_from_slice(&bytes);
                            } else {
                                this.scan = Scan::Opaque;
                            }
                            bytes
                        }
                        Scan::Opaque => bytes,
                    };
                    // A stripped event leaves nothing to pass; ask for the next bytes.
                    if !out.is_empty() {
                        return Poll::Ready(Some(Ok(out)));
                    }
                }
                Poll::Ready(Some(Err(error))) => {
                    let message = format!("the serving node's reply broke off: {error}");
                    this.close(502, Some(message.clone()));
                    return Poll::Ready(Some(Err(std::io::Error::other(message))));
                }
                Poll::Ready(None) => {
                    let status = this.status;
                    let rest = this.close(status, None);
                    return Poll::Ready((!rest.is_empty()).then_some(Ok(rest)));
                }
                Poll::Pending => {
                    if this.deadline.as_mut().poll(context).is_ready() {
                        let message = "the call ran past gateway.request_timeout_secs".to_owned();
                        this.close(504, Some(message.clone()));
                        return Poll::Ready(Some(Err(std::io::Error::other(message))));
                    }
                    return Poll::Pending;
                }
            }
        }
    }
}

impl Drop for Tap {
    fn drop(&mut self) {
        // Still metering means nobody read the reply to its end: the client went away.
        self.close(
            499,
            Some("the client closed the connection before the reply ended".to_owned()),
        );
    }
}

/// A call to forward, already read off its connection.
pub struct Call {
    /// The method.
    pub method: Method,
    /// The path and query as the client sent them.
    pub path_and_query: String,
    /// The client's headers.
    pub headers: HeaderMap,
    /// The body.
    pub body: Bytes,
    /// The client's address, when it is recorded.
    pub client_ip: String,
    /// `api` or `playground`.
    pub source: &'static str,
}

fn refuse(app: &Arc<App>, call: &Call, caller: Option<Caller>, refusal: &Refusal) -> Response {
    let path = call.path_and_query.split('?').next().unwrap_or("");
    let config = app.config();
    let known = caller.is_some();
    if known || (config.gateway.record_refused && app.live.may_record_refusal()) {
        let mut meter = Meter::begin(app, caller, call.source, path, call.client_ip.clone());
        meter.record.request_bytes = i64::try_from(call.body.len()).unwrap_or(0);
        meter.finish(refusal.status(), Some(refusal.message()));
    }
    let retry = match refusal {
        Refusal::Limited(_, seconds) => Some(*seconds),
        _ => None,
    };
    error_response(path, refusal.status(), &refusal.message(), retry)
}

/// Checks, forwards and meters one call. `caller` of `None` means the call's own headers say
/// who is calling; the playground passes the signed-in user's.
pub async fn serve(app: &Arc<App>, mut call: Call, caller: Option<Caller>) -> Response {
    let config = app.config();
    let path = call
        .path_and_query
        .split('?')
        .next()
        .unwrap_or("")
        .to_owned();
    let open = path == "/health" || path == "/readyz";

    let caller = if open {
        None
    } else {
        let recognised = match caller {
            Some(caller) => Ok(caller),
            None => {
                app.tokens
                    .recognise(&app.db, presented_token(&call.headers))
                    .await
            }
        };
        match recognised {
            Ok(caller) => Some(caller),
            Err(refusal) => return refuse(app, &call, None, &refusal),
        }
    };
    if let Some(caller) = &caller {
        let operator =
            path == "/metrics" || path == "/v1/cluster/stats" || path.starts_with("/v1/admin");
        if operator && !caller.user.is_admin() {
            let refusal = Refusal::Forbidden(format!("{path} needs an administrator's API token"));
            return refuse(app, &call, Some(caller.clone()), &refusal);
        }
    }

    // What the call asks for, and the usage chunk asked for on its behalf.
    let model_path = matches!(
        path.as_str(),
        "/v1/chat/completions" | "/v1/completions" | "/v1/responses" | "/v1/messages"
    );
    let mut model = String::new();
    let mut stream = false;
    let mut strip_usage_chunk = false;
    if call.method == Method::POST
        && !call.body.is_empty()
        && let Ok(Value::Object(mut request)) = serde_json::from_slice::<Value>(&call.body)
    {
        model = request
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        stream = request
            .get("stream")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let chat = path == "/v1/chat/completions" || path == "/v1/completions";
        let asked = request
            .get("stream_options")
            .and_then(|options| options.get("include_usage"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if config.gateway.meter_streams && stream && chat && !asked {
            let options = request.entry("stream_options").or_insert_with(|| json!({}));
            if let Some(options) = options.as_object_mut() {
                options.insert("include_usage".to_owned(), Value::Bool(true));
                if let Ok(body) = serde_json::to_vec(&request) {
                    call.body = Bytes::from(body);
                    strip_usage_chunk = true;
                }
            }
        }
    }
    let restricted = caller
        .as_ref()
        .is_some_and(|caller| !caller.token.allowed_models.is_empty());
    let direct_model = caller.as_ref().is_some_and(|caller| {
        caller.token.allowed_models.is_empty()
            || caller
                .token
                .allowed_models
                .iter()
                .any(|allowed| crate::state::model_matches(&model, allowed, &[]))
    });
    let needs_served = restricted
        && ((model_path && model.trim().is_empty()) || (!model.trim().is_empty() && !direct_model));
    let served = if needs_served {
        served_model(app).await
    } else {
        None
    };
    if restricted && model_path && model.trim().is_empty() {
        match served.as_ref() {
            Some(served) => model.clone_from(&served.id),
            None => {
                let refusal = Refusal::Unavailable(
                    "this API token is limited to models, and the gateway could not resolve \
                     the served model to check it"
                        .to_owned(),
                );
                return refuse(app, &call, caller.clone(), &refusal);
            }
        }
    }
    if let Some(caller) = &caller
        && let Err(refusal) = app.tokens.admit(caller, &model, served.as_ref())
    {
        return refuse(app, &call, Some(caller.clone()), &refusal);
    }

    let mut meter = (!open).then(|| {
        let mut meter = Meter::begin(
            app,
            caller.clone(),
            call.source,
            &path,
            call.client_ip.clone(),
        );
        meter.record.model.clone_from(&model);
        meter.record.stream = stream;
        meter.record.request_bytes = i64::try_from(call.body.len()).unwrap_or(0);
        meter
    });
    let fail = |meter: Option<Meter>, status: u16, message: String| {
        if let Some(meter) = meter {
            meter.finish(status, Some(message.clone()));
        }
        error_response(&path, status, &message, None)
    };

    let secrets = app.secrets();
    if !config.gateway.upstream_key_file.is_empty() && secrets.upstream_key.is_none() {
        // Configured to present a key and unable to read it: forwarding without one would either
        // be refused upstream or, worse, show that the serving node takes calls without it.
        return fail(
            meter.take(),
            503,
            "the gateway cannot read its key for the serving node (gateway.upstream_key_file)"
                .to_owned(),
        );
    }
    let uri = format!(
        "{}{}",
        config.gateway.upstream.trim_end_matches('/'),
        call.path_and_query
    );
    let mut forward = hyper::Request::builder()
        .method(call.method.clone())
        .uri(&uri);
    if let Some(headers) = forward.headers_mut() {
        for (name, value) in &call.headers {
            if passes(name) {
                headers.append(name.clone(), value.clone());
            }
        }
        if let Some(key) = &secrets.upstream_key
            && let Ok(value) = HeaderValue::from_str(&format!("Bearer {key}"))
        {
            headers.insert(header::AUTHORIZATION, value);
        }
        if !call.client_ip.is_empty()
            && let Ok(value) = HeaderValue::from_str(&call.client_ip)
        {
            headers.insert("x-forwarded-for", value);
        }
    }
    let forward = match forward.body(Full::new(call.body)) {
        Ok(forward) => forward,
        Err(error) => {
            return fail(
                meter.take(),
                400,
                format!("the call could not be forwarded: {error}"),
            );
        }
    };

    let limit = Duration::from_secs(config.gateway.request_timeout_secs);
    let reply = match tokio::time::timeout(limit, app.http.request(forward)).await {
        Ok(Ok(reply)) => reply,
        Ok(Err(error)) => {
            return fail(
                meter.take(),
                502,
                format!("the serving node did not answer: {error}"),
            );
        }
        Err(_) => {
            return fail(
                meter.take(),
                504,
                "the serving node did not answer within gateway.request_timeout_secs".to_owned(),
            );
        }
    };

    let (parts, body) = reply.into_parts();
    let mut response = Response::builder().status(parts.status);
    if let Some(headers) = response.headers_mut() {
        for (name, value) in &parts.headers {
            if passes(name) {
                headers.append(name.clone(), value.clone());
            }
        }
    }
    let body = match meter {
        None => Body::from_stream(body.into_data_stream()),
        Some(meter) => {
            let kind = parts
                .headers
                .get(header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .unwrap_or("");
            let scan = if kind.starts_with("text/event-stream") {
                Scan::Events(SseScan::new(strip_usage_chunk))
            } else if kind.starts_with("application/json") {
                Scan::Json(Vec::new())
            } else {
                Scan::Opaque
            };
            let remaining = limit.saturating_sub(meter.began.elapsed());
            Body::from_stream(Tap {
                upstream: body.into_data_stream(),
                meter: Some(meter),
                scan,
                status: parts.status.as_u16(),
                deadline: Box::pin(tokio::time::sleep(remaining)),
            })
        }
    };
    response
        .body(body)
        .unwrap_or_else(|_| StatusCode::BAD_GATEWAY.into_response())
}

async fn handle(
    State(app): State<Arc<App>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    request: Request,
) -> Response {
    let config = app.config();
    let (parts, body) = request.into_parts();
    let path_and_query = parts.uri.path_and_query().map_or_else(
        || parts.uri.path().to_owned(),
        |both| both.as_str().to_owned(),
    );
    let limit = usize::try_from(config.gateway.max_body_mb << 20).unwrap_or(usize::MAX);
    let body = match axum::body::to_bytes(body, limit).await {
        Ok(body) => body,
        Err(_) => {
            return error_response(
                parts.uri.path(),
                413,
                &format!(
                    "the request body is larger than {} MiB (gateway.max_body_mb)",
                    config.gateway.max_body_mb
                ),
                None,
            );
        }
    };
    let call = Call {
        method: parts.method,
        path_and_query,
        headers: parts.headers,
        body,
        client_ip: if config.gateway.record_client_ip {
            peer.ip().to_string()
        } else {
            String::new()
        },
        source: "api",
    };
    serve(&app, call, None).await
}
