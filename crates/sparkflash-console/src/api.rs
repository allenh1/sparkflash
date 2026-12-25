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

//! The web interface and the JSON API behind it.
//!
//! A browser signs in by presenting an API token of scope `full` once; the console answers with
//! a cookie that names a session, and the token is not kept in the browser. Every route below
//! `/api/` except the sign-in needs that session. An administrator sees and changes everything;
//! a member sees their own tokens and their own calls.
//!
//! Three things guard the listener besides the session: a request whose `Host` is not an
//! address, `localhost` or a configured name is refused (a web page cannot point its own name
//! here); a request that changes something must carry the [`ACTION_HEADER`], which a page on
//! another site cannot send; and the cookie is `SameSite=Strict`.

use crate::config::{ConsoleConfig, SCHEMA};
use crate::db::{DbError, NewToken, Samples, Scope, Token, Top, User};
use crate::gateway::{self, Call};
use crate::remote;
use crate::state::{App, Caller, now_ms};
use crate::tokens;
use axum::body::Body;
use axum::extract::{ConnectInfo, FromRequestParts, Path, Query, Request, State};
use axum::http::request::Parts;
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get, post};
use axum::{Json, Router};
use http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use serde::Deserialize;
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// The header every request that changes something must carry.
pub const ACTION_HEADER: &str = "x-sparkflash-console";
/// The session cookie's name.
pub const COOKIE: &str = "sf_session";

const INDEX_HTML: &str = include_str!("../assets/index.html");
const APP_CSS: &str = include_str!("../assets/app.css");
/// The page's script: one file to the browser, kept as parts in the source.
const APP_JS: &str = concat!(
    include_str!("../assets/js/core.js"),
    include_str!("../assets/js/charts.js"),
    include_str!("../assets/js/settings.js"),
    include_str!("../assets/js/usage.js"),
    include_str!("../assets/js/access.js"),
    include_str!("../assets/js/cluster.js"),
    include_str!("../assets/js/main.js"),
);

/// A refused or failed request, as the browser is told.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }

    fn bad(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, message)
    }

    fn forbidden(message: impl Into<String>) -> Self {
        Self::new(StatusCode::FORBIDDEN, message)
    }

    fn not_found(what: &str) -> Self {
        Self::new(StatusCode::NOT_FOUND, format!("there is no such {what}"))
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(json!({"error": self.message}))).into_response()
    }
}

impl From<DbError> for ApiError {
    fn from(error: DbError) -> Self {
        let status = match error {
            DbError::Unavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
            DbError::Conflict(_) => StatusCode::CONFLICT,
            DbError::Query(_) => StatusCode::INTERNAL_SERVER_ERROR,
        };
        Self::new(status, error.to_string())
    }
}

type Answer = Result<Json<Value>, ApiError>;

/// A signed-in browser.
#[derive(Debug, Clone)]
pub struct Session {
    /// Who.
    pub user: User,
    /// The token they signed in with.
    pub token: Token,
    /// The session's key in the database.
    hash: [u8; 32],
    /// The browser's address.
    pub ip: String,
}

impl Session {
    fn admin(&self) -> Result<(), ApiError> {
        if self.user.is_admin() {
            Ok(())
        } else {
            Err(ApiError::forbidden("this needs an administrator"))
        }
    }

    /// The user a question is limited to: nobody for an administrator, themselves for a member.
    fn only_user(&self, asked: Option<i64>) -> Option<i64> {
        if self.user.is_admin() {
            asked
        } else {
            Some(self.user.id)
        }
    }
}

fn cookie_value(headers: &HeaderMap) -> Option<&str> {
    headers
        .get_all(header::COOKIE)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(';'))
        .find_map(|pair| pair.trim().strip_prefix(COOKIE)?.strip_prefix('='))
}

fn peer_ip(parts: &Parts) -> String {
    parts
        .extensions
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ConnectInfo(peer)| peer.ip().to_string())
        .unwrap_or_default()
}

impl FromRequestParts<Arc<App>> for Session {
    type Rejection = ApiError;

    async fn from_request_parts(
        parts: &mut Parts,
        app: &Arc<App>,
    ) -> Result<Self, Self::Rejection> {
        let signed_out = || ApiError::new(StatusCode::UNAUTHORIZED, "sign in with an API token");
        let value = cookie_value(&parts.headers).ok_or_else(signed_out)?;
        let hash = tokens::digest(value);
        let (user, token) = app.db.session(&hash).await?.ok_or_else(signed_out)?;
        Ok(Self {
            user,
            token,
            hash,
            ip: peer_ip(parts),
        })
    }
}

async fn audit(app: &App, session: Option<&Session>, action: &str, target: &str, detail: Value) {
    let (user, ip) = session.map_or((None, ""), |session| {
        (Some(&session.user), session.ip.as_str())
    });
    if let Err(error) = app.db.audit(user, action, target, &detail, ip).await {
        tracing::warn!("the audit log did not take {action}: {error}");
    }
}

// ---- guard and assets ----

fn host_allowed(host: &str, allowed: &[String]) -> bool {
    // Without its port, and without an IPv6 literal's brackets.
    let name = if let Some(rest) = host.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        host.rsplit_once(':').map_or(host, |(name, port)| {
            if port.bytes().all(|byte| byte.is_ascii_digit()) {
                name
            } else {
                host
            }
        })
    };
    name.eq_ignore_ascii_case("localhost")
        || name.parse::<std::net::IpAddr>().is_ok()
        || allowed
            .iter()
            .any(|allowed| allowed.eq_ignore_ascii_case(name))
}

async fn guard(State(app): State<Arc<App>>, request: Request, next: Next) -> Response {
    let config = app.config();
    let host = request
        .headers()
        .get(header::HOST)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("");
    if !host_allowed(host, &config.console.allowed_hosts) {
        return ApiError::forbidden(format!(
            "this console does not answer to host {host:?}; add it to console.allowed_hosts"
        ))
        .into_response();
    }
    let reads = matches!(*request.method(), Method::GET | Method::HEAD);
    if !reads && request.headers().get(ACTION_HEADER).is_none() {
        return ApiError::forbidden(format!(
            "a request that changes something must carry the {ACTION_HEADER} header"
        ))
        .into_response();
    }
    let mut response = next.run(request).await;
    let headers = response.headers_mut();
    headers.insert(
        "x-content-type-options",
        HeaderValue::from_static("nosniff"),
    );
    headers.insert("x-frame-options", HeaderValue::from_static("DENY"));
    headers.insert("referrer-policy", HeaderValue::from_static("no-referrer"));
    headers.insert(
        "content-security-policy",
        HeaderValue::from_static(
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        ),
    );
    response
}

fn asset(kind: &'static str, body: &'static str) -> Response {
    (
        [
            (header::CONTENT_TYPE, kind),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        body,
    )
        .into_response()
}

async fn index() -> Response {
    asset("text/html; charset=utf-8", INDEX_HTML)
}

async fn app_css() -> Response {
    asset("text/css; charset=utf-8", APP_CSS)
}

async fn app_js() -> Response {
    asset("text/javascript; charset=utf-8", APP_JS)
}

// ---- sign-in ----

fn describe(app: &App, session: &Session) -> Value {
    let config = app.config();
    json!({
        "user": session.user,
        "token": {"id": session.token.id, "name": session.token.name, "prefix": session.token.prefix},
        "console": {
            "version": env!("CARGO_PKG_VERSION"),
            "started_ms": app.started_ms,
            "gateway": config.gateway.enabled,
            "gateway_bind": config.gateway.bind,
            "agent": !config.agent.url.is_empty(),
            "pool": !config.pool.addr.is_empty(),
            "members_manage_tokens": config.limits.members_manage_tokens,
        },
    })
}

async fn session_info(State(app): State<Arc<App>>, session: Session) -> Answer {
    Ok(Json(describe(&app, &session)))
}

#[derive(Deserialize)]
struct Login {
    token: String,
}

async fn login(
    State(app): State<Arc<App>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Json(login): Json<Login>,
) -> Result<Response, ApiError> {
    let ip = peer.ip().to_string();
    let presented = login.token.trim();
    let caller = match app.tokens.recognise(&app.db, Some(presented)).await {
        Ok(caller) => caller,
        Err(refusal) => {
            if app.live.may_record_refusal() {
                let detail = json!({"reason": refusal.message()});
                let _ = app.db.audit(None, "login.failed", "", &detail, &ip).await;
            }
            let status = StatusCode::from_u16(refusal.status()).unwrap_or(StatusCode::UNAUTHORIZED);
            return Err(ApiError::new(status, refusal.message()));
        }
    };
    if caller.token.scope != "full" {
        return Err(ApiError::forbidden(
            "this token only calls the API. Sign in with a token of scope \"full\"; an administrator can make one.",
        ));
    }
    let config = app.config();
    let value = tokens::session_value();
    let hash = tokens::digest(&value);
    let agent = headers
        .get(header::USER_AGENT)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("");
    let agent: String = agent.chars().take(200).collect();
    app.db
        .create_session(
            &hash,
            caller.user.id,
            caller.token.id,
            config.console.session_hours,
            &ip,
            &agent,
        )
        .await?;
    let session = Session {
        user: caller.user,
        token: caller.token,
        hash,
        ip,
    };
    audit(
        &app,
        Some(&session),
        "login",
        &session.token.name,
        json!({}),
    )
    .await;
    let secure = if config.console.secure_cookies {
        "; Secure"
    } else {
        ""
    };
    let cookie = format!(
        "{COOKIE}={value}; Path=/; HttpOnly; SameSite=Strict; Max-Age={}{secure}",
        config.console.session_hours * 3600
    );
    let mut response = Json(describe(&app, &session)).into_response();
    if let Ok(cookie) = HeaderValue::from_str(&cookie) {
        response.headers_mut().insert(header::SET_COOKIE, cookie);
    }
    Ok(response)
}

async fn logout(State(app): State<Arc<App>>, session: Session) -> Result<Response, ApiError> {
    app.db.delete_session(&session.hash).await?;
    audit(&app, Some(&session), "logout", "", json!({})).await;
    let mut response = Json(json!({"ok": true})).into_response();
    response.headers_mut().insert(
        header::SET_COOKIE,
        HeaderValue::from_static("sf_session=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0"),
    );
    Ok(response)
}

// ---- usage ----

#[derive(Debug, Default, Deserialize)]
struct RangeQuery {
    range: Option<String>,
    from: Option<i64>,
    to: Option<i64>,
    user: Option<i64>,
    token: Option<i64>,
    model: Option<String>,
    status: Option<String>,
    before: Option<i64>,
    limit: Option<i64>,
}

/// A range's start, end and chart bucket, in milliseconds and seconds.
fn window(query: &RangeQuery) -> Result<(i64, i64, i64), ApiError> {
    let now = now_ms();
    if let (Some(from), Some(to)) = (query.from, query.to) {
        if to <= from {
            return Err(ApiError::bad("the range ends before it starts"));
        }
        let bucket = ((to - from) / 1000 / 120).max(15);
        return Ok((from, to, bucket));
    }
    let (seconds, bucket) = match query.range.as_deref().unwrap_or("24h") {
        "15m" => (900, 15),
        "1h" => (3600, 60),
        "6h" => (21_600, 300),
        "24h" => (86_400, 900),
        "7d" => (604_800, 3600),
        "30d" => (2_592_000, 21_600),
        "90d" => (7_776_000, 86_400),
        other => return Err(ApiError::bad(format!("unknown range {other:?}"))),
    };
    Ok((now - seconds * 1000, now, bucket))
}

fn scope(session: &Session, query: &RangeQuery) -> Result<(Scope, i64), ApiError> {
    let (from_ms, to_ms, bucket) = window(query)?;
    Ok((
        Scope {
            from_ms,
            to_ms,
            user_id: session.only_user(query.user),
            token_id: query.token,
            model: query.model.clone().filter(|model| !model.is_empty()),
        },
        bucket,
    ))
}

fn live(app: &App) -> Value {
    json!({
        "in_flight": app.live.in_flight.load(Ordering::Relaxed),
        "served": app.live.served.load(Ordering::Relaxed),
        "records_lost": app.live.records_lost.load(Ordering::Relaxed),
        "refusals_unrecorded": app.live.refusals_unrecorded.load(Ordering::Relaxed),
        "serve": app.live.latest_of("serve"),
        "pool": app.live.latest_of("pool"),
        "agent": app.live.latest_of("agent"),
        "now_ms": now_ms(),
    })
}

async fn overview(
    State(app): State<Arc<App>>,
    session: Session,
    Query(query): Query<RangeQuery>,
) -> Answer {
    let (scope, bucket) = scope(&session, &query)?;
    let span = scope.to_ms - scope.from_ms;
    let before = Scope {
        from_ms: scope.from_ms - span,
        to_ms: scope.from_ms,
        ..scope.clone()
    };
    let db = &app.db;
    let (summary, previous, series, top_tokens, top_models, top_users, alerts) = tokio::try_join!(
        db.summary(&scope),
        db.summary(&before),
        db.series(&scope, bucket),
        db.top(&scope, Top::Token, 8),
        db.top(&scope, Top::Model, 8),
        db.top(&scope, Top::User, 8),
        db.alerts(),
    )?;
    Ok(Json(json!({
        "range": {"from_ms": scope.from_ms, "to_ms": scope.to_ms, "bucket_secs": bucket},
        "summary": summary,
        "previous": previous,
        "series": series,
        "top_tokens": top_tokens,
        "top_models": top_models,
        "top_users": if session.user.is_admin() { top_users } else { json!([]) },
        "alerts": if session.user.is_admin() { alerts } else { json!([]) },
        "live": live(&app),
    })))
}

async fn requests(
    State(app): State<Arc<App>>,
    session: Session,
    Query(query): Query<RangeQuery>,
) -> Answer {
    let (scope, _) = scope(&session, &query)?;
    let limit = query.limit.unwrap_or(100).clamp(1, 500);
    let status = query.status.as_deref().filter(|status| !status.is_empty());
    let (rows, models) = tokio::try_join!(
        app.db.requests(&scope, status, query.before, limit),
        app.db.models_seen(&scope),
    )?;
    Ok(Json(
        json!({"rows": rows, "models": models, "limit": limit}),
    ))
}

fn csv_field(value: &Value) -> String {
    let text = match value {
        Value::Null => String::new(),
        Value::String(text) => text.clone(),
        other => other.to_string(),
    };
    // A leading =, +, - or @ would run as a formula in a spreadsheet.
    let text = if text.starts_with(['=', '+', '@'])
        || (text.starts_with('-') && text.parse::<f64>().is_err())
    {
        format!("'{text}")
    } else {
        text
    };
    if text.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text
    }
}

async fn requests_csv(
    State(app): State<Arc<App>>,
    session: Session,
    Query(query): Query<RangeQuery>,
) -> Result<Response, ApiError> {
    const COLUMNS: &[&str] = &[
        "id",
        "ts_ms",
        "user_name",
        "token_name",
        "token_prefix",
        "source",
        "endpoint",
        "model",
        "stream",
        "status",
        "error",
        "prompt_tokens",
        "completion_tokens",
        "cached_tokens",
        "memory_hit_tokens",
        "pool_hit_tokens",
        "drive_hit_tokens",
        "reasoning_tokens",
        "image_tokens",
        "draft_accepted",
        "draft_rejected",
        "ttft_ms",
        "total_ms",
        "decode_tps",
        "prefill_tps",
        "request_bytes",
        "response_bytes",
        "client_ip",
    ];
    let (scope, _) = scope(&session, &query)?;
    let status = query.status.as_deref().filter(|status| !status.is_empty());
    let rows = app.db.requests(&scope, status, None, 50_000).await?;
    let mut csv = COLUMNS.join(",");
    csv.push('\n');
    for row in rows.as_array().into_iter().flatten() {
        let line: Vec<String> = COLUMNS
            .iter()
            .map(|column| csv_field(&row[*column]))
            .collect();
        csv.push_str(&line.join(","));
        csv.push('\n');
    }
    audit(
        &app,
        Some(&session),
        "requests.export",
        "",
        json!({"rows": rows.as_array().map_or(0, Vec::len)}),
    )
    .await;
    Ok((
        [
            (header::CONTENT_TYPE, "text/csv; charset=utf-8"),
            (
                header::CONTENT_DISPOSITION,
                "attachment; filename=\"sparkflash-requests.csv\"",
            ),
        ],
        csv,
    )
        .into_response())
}

async fn daily(
    State(app): State<Arc<App>>,
    session: Session,
    Query(query): Query<RangeQuery>,
) -> Answer {
    let (scope, _) = scope(&session, &query)?;
    Ok(Json(json!({"days": app.db.daily(&scope).await?})))
}

async fn pool(
    State(app): State<Arc<App>>,
    _session: Session,
    Query(query): Query<RangeQuery>,
) -> Answer {
    let (from, to, bucket) = window(&query)?;
    let series = app.db.samples(Samples::Pool, from, to, bucket).await?;
    Ok(Json(json!({
        "range": {"from_ms": from, "to_ms": to, "bucket_secs": bucket},
        "latest": app.live.latest_of("pool"),
        "series": series,
        "configured": !app.config().pool.addr.is_empty(),
    })))
}

async fn cluster(
    State(app): State<Arc<App>>,
    _session: Session,
    Query(query): Query<RangeQuery>,
) -> Answer {
    let (from, to, bucket) = window(&query)?;
    let series = app.db.samples(Samples::Cluster, from, to, bucket).await?;
    Ok(Json(json!({
        "range": {"from_ms": from, "to_ms": to, "bucket_secs": bucket},
        "series": series,
        "live": live(&app),
    })))
}

async fn alerts(State(app): State<Arc<App>>, session: Session) -> Answer {
    session.admin()?;
    Ok(Json(json!({"alerts": app.db.alerts().await?})))
}

async fn audit_log(
    State(app): State<Arc<App>>,
    session: Session,
    Query(query): Query<RangeQuery>,
) -> Answer {
    session.admin()?;
    let limit = query.limit.unwrap_or(100).clamp(1, 500);
    Ok(Json(
        json!({"rows": app.db.audit_log(query.before, limit).await?, "limit": limit}),
    ))
}

// ---- users ----

fn clean_name(what: &str, name: &str) -> Result<String, ApiError> {
    let name = name.trim();
    if name.is_empty() || name.chars().count() > 80 || name.chars().any(char::is_control) {
        return Err(ApiError::bad(format!("{what} must be 1 to 80 characters")));
    }
    Ok(name.to_owned())
}

fn clean_role(role: &str) -> Result<&str, ApiError> {
    match role {
        "admin" | "member" => Ok(role),
        other => Err(ApiError::bad(format!(
            "unknown role {other:?}: admin or member"
        ))),
    }
}

async fn users(State(app): State<Arc<App>>, session: Session) -> Answer {
    session.admin()?;
    Ok(Json(json!({"users": app.db.users().await?})))
}

#[derive(Deserialize)]
struct NewUser {
    name: String,
    #[serde(default)]
    email: String,
    role: String,
    #[serde(default)]
    note: String,
}

async fn create_user(
    State(app): State<Arc<App>>,
    session: Session,
    Json(new): Json<NewUser>,
) -> Answer {
    session.admin()?;
    let name = clean_name("a user's name", &new.name)?;
    let user = app
        .db
        .create_user(
            &name,
            new.email.trim(),
            clean_role(&new.role)?,
            new.note.trim(),
        )
        .await?;
    audit(
        &app,
        Some(&session),
        "user.create",
        &user.name,
        json!({"role": user.role}),
    )
    .await;
    Ok(Json(json!({"user": user})))
}

#[derive(Deserialize)]
struct UserPatch {
    name: Option<String>,
    email: Option<String>,
    role: Option<String>,
    disabled: Option<bool>,
    note: Option<String>,
}

/// Refuses a change that would leave nobody able to administer the console.
async fn keep_an_admin(app: &App, target: &User, stays_admin: bool) -> Result<(), ApiError> {
    if target.is_admin() && !target.disabled && !stays_admin {
        let (_, admins) = app.db.user_counts().await?;
        if admins <= 1 {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                format!(
                    "{} is the only administrator who can sign in; make another first",
                    target.name
                ),
            ));
        }
    }
    Ok(())
}

async fn update_user(
    State(app): State<Arc<App>>,
    session: Session,
    Path(id): Path<i64>,
    Json(patch): Json<UserPatch>,
) -> Answer {
    session.admin()?;
    let target = app
        .db
        .user(id)
        .await?
        .ok_or_else(|| ApiError::not_found("user"))?;
    let role = patch.role.as_deref().map(clean_role).transpose()?;
    let stays_admin =
        role.unwrap_or(&target.role) == "admin" && !patch.disabled.unwrap_or(target.disabled);
    keep_an_admin(&app, &target, stays_admin).await?;
    let name = patch
        .name
        .as_deref()
        .map(|name| clean_name("a user's name", name))
        .transpose()?;
    let user = app
        .db
        .update_user(
            id,
            name.as_deref(),
            patch.email.as_deref().map(str::trim),
            role,
            patch.disabled,
            patch.note.as_deref().map(str::trim),
        )
        .await?
        .ok_or_else(|| ApiError::not_found("user"))?;
    app.tokens.clear();
    audit(
        &app,
        Some(&session),
        "user.update",
        &user.name,
        json!({"role": user.role, "disabled": user.disabled}),
    )
    .await;
    Ok(Json(json!({"user": user})))
}

async fn delete_user(State(app): State<Arc<App>>, session: Session, Path(id): Path<i64>) -> Answer {
    session.admin()?;
    if id == session.user.id {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "you cannot delete the user you are signed in as",
        ));
    }
    let target = app
        .db
        .user(id)
        .await?
        .ok_or_else(|| ApiError::not_found("user"))?;
    keep_an_admin(&app, &target, false).await?;
    app.db.delete_user(id).await?;
    app.tokens.clear();
    audit(&app, Some(&session), "user.delete", &target.name, json!({})).await;
    Ok(Json(json!({"ok": true})))
}

// ---- tokens ----

async fn list_tokens(
    State(app): State<Arc<App>>,
    session: Session,
    Query(query): Query<RangeQuery>,
) -> Answer {
    Ok(Json(
        json!({"tokens": app.db.tokens(session.only_user(query.user)).await?}),
    ))
}

#[derive(Debug, Default, Deserialize)]
struct TokenForm {
    user_id: Option<i64>,
    name: String,
    scope: Option<String>,
    #[serde(default)]
    note: String,
    /// Days from now; 0 or absent is never.
    expires_days: Option<i64>,
    /// When to expire, for an edit; null is never.
    expires_ms: Option<i64>,
    rpm_limit: Option<i64>,
    daily_token_limit: Option<i64>,
    monthly_token_limit: Option<i64>,
    #[serde(default)]
    allowed_models: Vec<String>,
}

fn limit(name: &str, value: Option<i64>) -> Result<Option<i64>, ApiError> {
    match value {
        None | Some(0) => Ok(None),
        Some(value) if value > 0 => Ok(Some(value)),
        Some(_) => Err(ApiError::bad(format!(
            "{name} must be positive, or empty for no limit"
        ))),
    }
}

fn rpm(value: Option<i64>) -> Result<Option<i32>, ApiError> {
    limit("calls a minute", value)?
        .map(|value| i32::try_from(value).map_err(|_| ApiError::bad("calls a minute is too large")))
        .transpose()
}

fn models(models: &[String]) -> Vec<String> {
    let mut models: Vec<String> = models
        .iter()
        .map(|model| model.trim().to_owned())
        .filter(|model| !model.is_empty())
        .collect();
    models.sort();
    models.dedup();
    models
}

/// Whether the session may manage tokens of `owner`.
fn may_manage(app: &App, session: &Session, owner: i64) -> Result<(), ApiError> {
    if session.user.is_admin() {
        return Ok(());
    }
    if owner != session.user.id {
        return Err(ApiError::forbidden("that token belongs to another user"));
    }
    if !app.config().limits.members_manage_tokens {
        return Err(ApiError::forbidden(
            "only an administrator hands out tokens here",
        ));
    }
    Ok(())
}

async fn mint(app: &App, new: &NewToken) -> Result<(Token, String), ApiError> {
    let owner = app
        .db
        .user(new.user_id)
        .await?
        .ok_or_else(|| ApiError::not_found("user"))?;
    let most = i64::try_from(app.config().limits.max_tokens_per_user).unwrap_or(i64::MAX);
    if app.db.live_tokens(owner.id).await? >= most {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            format!(
                "{} already holds {most} live tokens (limits.max_tokens_per_user); revoke one first",
                owner.name
            ),
        ));
    }
    let secret = tokens::mint();
    let token = app
        .db
        .create_token(new, &tokens::digest(&secret), &tokens::shown(&secret))
        .await?;
    Ok((token, secret))
}

async fn create_token(
    State(app): State<Arc<App>>,
    session: Session,
    Json(form): Json<TokenForm>,
) -> Answer {
    let owner = form.user_id.unwrap_or(session.user.id);
    may_manage(&app, &session, owner)?;
    let config = app.config();
    let scope = match form.scope.as_deref().unwrap_or("inference") {
        scope @ ("inference" | "full") => scope.to_owned(),
        other => {
            return Err(ApiError::bad(format!(
                "unknown scope {other:?}: inference or full"
            )));
        }
    };
    let default = |value: u64| i64::try_from(value).ok().filter(|value| *value > 0);
    // A member's token takes the console's defaults: its limits are an administrator's to set.
    let admin = session.user.is_admin();
    let new = NewToken {
        user_id: owner,
        name: clean_name("a token's name", &form.name)?,
        scope,
        note: form.note.trim().to_owned(),
        expires_days: limit("the expiry", form.expires_days)?
            .or_else(|| default(config.limits.default_expiry_days)),
        rpm_limit: if admin {
            rpm(form.rpm_limit)?
        } else {
            rpm(default(config.limits.default_rpm))?
        },
        daily_token_limit: if admin {
            limit("tokens a day", form.daily_token_limit)?
        } else {
            default(config.limits.default_daily_tokens)
        },
        monthly_token_limit: if admin {
            limit("tokens a month", form.monthly_token_limit)?
        } else {
            None
        },
        allowed_models: if admin {
            models(&form.allowed_models)
        } else {
            Vec::new()
        },
    };
    let (token, secret) = mint(&app, &new).await?;
    audit(
        &app,
        Some(&session),
        "token.create",
        &token.name,
        json!({"token_id": token.id, "user_id": owner, "scope": token.scope}),
    )
    .await;
    Ok(Json(json!({"token": token, "secret": secret})))
}

async fn update_token(
    State(app): State<Arc<App>>,
    session: Session,
    Path(id): Path<i64>,
    Json(form): Json<TokenForm>,
) -> Answer {
    let token = app
        .db
        .token(id)
        .await?
        .ok_or_else(|| ApiError::not_found("token"))?;
    may_manage(&app, &session, token.user_id)?;
    let admin = session.user.is_admin();
    // A member renames and annotates; an expiry they set may only come sooner.
    let expires_ms = if admin {
        form.expires_ms
    } else {
        match (token.expires_ms, form.expires_ms) {
            (Some(current), Some(asked)) => Some(current.min(asked)),
            (Some(current), None) => Some(current),
            (None, asked) => asked,
        }
    };
    let updated = app
        .db
        .update_token(
            id,
            &clean_name("a token's name", &form.name)?,
            form.note.trim(),
            expires_ms,
            if admin {
                rpm(form.rpm_limit)?
            } else {
                token.rpm_limit
            },
            if admin {
                limit("tokens a day", form.daily_token_limit)?
            } else {
                token.daily_token_limit
            },
            if admin {
                limit("tokens a month", form.monthly_token_limit)?
            } else {
                token.monthly_token_limit
            },
            &if admin {
                models(&form.allowed_models)
            } else {
                token.allowed_models.clone()
            },
        )
        .await?
        .ok_or_else(|| ApiError::not_found("token"))?;
    app.tokens.clear();
    audit(
        &app,
        Some(&session),
        "token.update",
        &updated.name,
        json!({"token_id": id}),
    )
    .await;
    Ok(Json(json!({"token": updated})))
}

async fn revoke_token(
    State(app): State<Arc<App>>,
    session: Session,
    Path(id): Path<i64>,
) -> Answer {
    let token = app
        .db
        .token(id)
        .await?
        .ok_or_else(|| ApiError::not_found("token"))?;
    may_manage(&app, &session, token.user_id)?;
    let was_live = app.db.revoke_token(id).await?;
    app.tokens.clear();
    audit(
        &app,
        Some(&session),
        "token.revoke",
        &token.name,
        json!({"token_id": id, "was_live": was_live}),
    )
    .await;
    Ok(Json(
        json!({"ok": true, "signed_out": id == session.token.id}),
    ))
}

/// Replaces a token with a new one of the same name, limits and expiry, and revokes the old.
async fn rotate_token(
    State(app): State<Arc<App>>,
    session: Session,
    Path(id): Path<i64>,
) -> Answer {
    let old = app
        .db
        .token(id)
        .await?
        .ok_or_else(|| ApiError::not_found("token"))?;
    may_manage(&app, &session, old.user_id)?;
    if let Some(reason) = old.refusal(now_ms()) {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            format!("{reason}; make a new token instead"),
        ));
    }
    // Revoked first, so the user's count of live tokens has room for its replacement.
    app.db.revoke_token(id).await?;
    app.tokens.clear();
    let new = NewToken {
        user_id: old.user_id,
        name: old.name.clone(),
        scope: old.scope.clone(),
        note: old.note.clone(),
        expires_days: old
            .expires_ms
            .map(|expires| ((expires - now_ms()) as f64 / 86_400_000.0).ceil().max(1.0) as i64),
        rpm_limit: old.rpm_limit,
        daily_token_limit: old.daily_token_limit,
        monthly_token_limit: old.monthly_token_limit,
        allowed_models: old.allowed_models.clone(),
    };
    let (token, secret) = mint(&app, &new).await?;
    audit(
        &app,
        Some(&session),
        "token.rotate",
        &token.name,
        json!({"old_token_id": id, "token_id": token.id}),
    )
    .await;
    Ok(Json(
        json!({"token": token, "secret": secret, "signed_out": id == session.token.id}),
    ))
}

// ---- settings ----

async fn settings(State(app): State<Arc<App>>, session: Session) -> Answer {
    session.admin()?;
    Ok(Json(json!({
        "schema": SCHEMA,
        "values": *app.config(),
        "defaults": ConsoleConfig::default(),
        "facts": [],
        "problems": app.secrets().problems,
        "file": app.config_path.display().to_string(),
    })))
}

async fn put_settings(
    State(app): State<Arc<App>>,
    session: Session,
    Json(values): Json<Value>,
) -> Answer {
    session.admin()?;
    let before = serde_json::to_value(&*app.config()).unwrap_or(Value::Null);
    let config: ConsoleConfig = serde_json::from_value(values.clone())
        .map_err(|error| ApiError::bad(format!("these settings are not valid: {error}")))?;
    app.set_config(config)
        .map_err(|error| ApiError::bad(error.to_string()))?;
    let after = serde_json::to_value(&*app.config()).unwrap_or(Value::Null);
    let changed: Vec<String> = sparkflash_settings::leaves(&after)
        .into_iter()
        .filter(|path| {
            sparkflash_settings::value_at(&before, path)
                != sparkflash_settings::value_at(&after, path)
        })
        .collect();
    audit(
        &app,
        Some(&session),
        "settings.update",
        "console",
        json!({"changed": changed}),
    )
    .await;
    Ok(Json(
        json!({"values": after, "changed": changed, "problems": app.secrets().problems}),
    ))
}

// ---- the lead agent ----

async fn agent(
    State(app): State<Arc<App>>,
    session: Session,
    Path(path): Path<String>,
    request: Request,
) -> Result<Response, ApiError> {
    session.admin()?;
    if !path.starts_with("api/") {
        return Err(ApiError::not_found("agent route"));
    }
    let method = request.method().clone();
    let query = request
        .uri()
        .query()
        .map(|query| format!("?{query}"))
        .unwrap_or_default();
    let body = axum::body::to_bytes(request.into_body(), 16 << 20)
        .await
        .map_err(|_| {
            ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "the request is larger than 16 MiB",
            )
        })?;
    if method != Method::GET {
        // What was asked is recorded before it is done, so a launch that hangs is still in the log.
        let detail = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
        audit(
            &app,
            Some(&session),
            "cluster",
            &format!("{method} /{path}"),
            detail,
        )
        .await;
    }
    let reply = remote::agent(&app, method, &format!("/{path}{query}"), body)
        .await
        .map_err(|error| ApiError::new(StatusCode::BAD_GATEWAY, error))?;
    let mut response = Response::builder().status(reply.status);
    if let (Some(headers), Some(kind)) = (response.headers_mut(), reply.content_type) {
        headers.insert(header::CONTENT_TYPE, kind);
    }
    response
        .body(Body::from(reply.body))
        .map_err(|error| ApiError::new(StatusCode::BAD_GATEWAY, error.to_string()))
}

// ---- playground ----

/// Sends a call to the serving node as the signed-in user, metered like any other.
async fn playground(
    State(app): State<Arc<App>>,
    session: Session,
    Path(path): Path<String>,
    request: Request,
) -> Result<Response, ApiError> {
    let target = match (request.method(), path.as_str()) {
        (&Method::POST, "chat") => "/v1/chat/completions",
        (&Method::GET, "models") => "/v1/models",
        _ => return Err(ApiError::not_found("playground route")),
    };
    let method = request.method().clone();
    let limit = usize::try_from(app.config().gateway.max_body_mb << 20).unwrap_or(usize::MAX);
    let body = axum::body::to_bytes(request.into_body(), limit)
        .await
        .map_err(|_| ApiError::new(StatusCode::PAYLOAD_TOO_LARGE, "the request is too large"))?;
    let mut headers = HeaderMap::new();
    if !body.is_empty() {
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
    }
    let call = Call {
        method,
        path_and_query: target.to_owned(),
        headers,
        body,
        client_ip: session.ip.clone(),
        source: "playground",
    };
    // The session is not the token, so the token's own hash is not at hand: the playground's
    // calls are recorded against the token and count toward its budget when its row is next read.
    let caller = Caller {
        token: session.token,
        user: session.user,
        hash: [0; 32],
    };
    Ok(gateway::serve(&app, call, Some(caller)).await)
}

/// The console's router.
pub fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/assets/app.css", get(app_css))
        .route("/assets/app.js", get(app_js))
        .route("/api/session", get(session_info))
        .route("/api/login", post(login))
        .route("/api/logout", post(logout))
        .route("/api/overview", get(overview))
        .route("/api/requests", get(requests))
        .route("/api/requests.csv", get(requests_csv))
        .route("/api/daily", get(daily))
        .route("/api/pool", get(pool))
        .route("/api/cluster", get(cluster))
        .route("/api/alerts", get(alerts))
        .route("/api/audit", get(audit_log))
        .route("/api/users", get(users).post(create_user))
        .route(
            "/api/users/{id}",
            axum::routing::patch(update_user).delete(delete_user),
        )
        .route("/api/tokens", get(list_tokens).post(create_token))
        .route("/api/tokens/{id}", axum::routing::patch(update_token))
        .route("/api/tokens/{id}/revoke", post(revoke_token))
        .route("/api/tokens/{id}/rotate", post(rotate_token))
        .route("/api/settings", get(settings).put(put_settings))
        .route("/api/agent/{*path}", any(agent))
        .route("/api/playground/{*path}", any(playground))
        .layer(middleware::from_fn_with_state(Arc::clone(&app), guard))
        .with_state(app)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_host_is_an_address_localhost_or_a_configured_name() {
        let allowed = vec!["console.example".to_owned()];
        for host in [
            "192.0.2.7:8790",
            "localhost:8790",
            "[::1]:8790",
            "console.example",
            "CONSOLE.example:8790",
        ] {
            assert!(host_allowed(host, &allowed), "{host}");
        }
        for host in ["evil.example", "evil.example:8790", ""] {
            assert!(!host_allowed(host, &allowed), "{host}");
        }
    }

    #[test]
    fn a_csv_field_is_quoted_and_cannot_be_a_formula() {
        assert_eq!(csv_field(&json!("a,b")), "\"a,b\"");
        assert_eq!(csv_field(&json!("say \"hi\"")), "\"say \"\"hi\"\"\"");
        assert_eq!(csv_field(&json!("=cmd()")), "'=cmd()");
        assert_eq!(csv_field(&json!(-12)), "-12");
        assert_eq!(csv_field(&Value::Null), "");
    }

    #[test]
    fn a_range_names_its_span_and_bucket() {
        let (from, to, bucket) = window(&RangeQuery {
            range: Some("1h".to_owned()),
            ..RangeQuery::default()
        })
        .expect("a known range");
        assert_eq!((to - from, bucket), (3_600_000, 60));
        assert!(
            window(&RangeQuery {
                range: Some("1y".to_owned()),
                ..RangeQuery::default()
            })
            .is_err()
        );
    }

    #[test]
    fn a_limit_of_zero_is_no_limit() {
        assert_eq!(limit("x", Some(0)).expect("zero"), None);
        assert_eq!(limit("x", Some(5)).expect("five"), Some(5));
        assert!(limit("x", Some(-1)).is_err());
    }
}
