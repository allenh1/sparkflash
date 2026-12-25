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

//! What the gateway, the console's API and the background readers share.

use crate::config::{ConfigError, ConsoleConfig, read_secret};
use crate::db::{CallRecord, Db, DbError, Presented, Token, User};
use crate::tokens;
use bytes::Bytes;
use http_body_util::Full;
use hyper_util::client::legacy::{Client, connect::HttpConnector};
use hyper_util::rt::TokioExecutor;
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

/// The HTTP client calls to the serving node and the lead's agent go out on.
pub type HttpClient = Client<HttpConnector, Full<Bytes>>;

/// Milliseconds since the epoch, now.
#[must_use]
pub fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| {
            i64::try_from(elapsed.as_millis()).unwrap_or(i64::MAX)
        })
}

/// A recognised caller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Caller {
    /// The token presented.
    pub token: Token,
    /// Its user.
    pub user: User,
    /// The token's hash, the key of its limits.
    pub hash: [u8; 32],
}

/// The model the serving node answers to, as its `/v1/models` card states it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ServedModel {
    /// The served id.
    pub id: String,
    /// The other ids the server answers to (`SPARKFLASH_MODEL_ALIASES`).
    pub aliases: Vec<String>,
}

/// The bare model id a client named, without a protocol suffix (`model[1m]`).
fn without_model_suffix(requested: &str) -> &str {
    match requested.strip_suffix(']') {
        Some(stem) => match stem.rfind('[') {
            Some(open) => stem[..open].trim_end(),
            None => requested,
        },
        None => requested,
    }
}

/// Whether `requested` names `engine_id` the way the serving node accepts it: the id, its last
/// path segment, a trailing context suffix, or one of `aliases`, case-insensitively.
#[must_use]
pub(crate) fn model_matches(requested: &str, engine_id: &str, aliases: &[String]) -> bool {
    let requested = without_model_suffix(requested.trim());
    if requested.eq_ignore_ascii_case(engine_id) {
        return true;
    }
    let requested_leaf = requested.rsplit('/').next().unwrap_or(requested);
    let engine_leaf = engine_id.rsplit('/').next().unwrap_or(engine_id);
    requested_leaf.eq_ignore_ascii_case(engine_leaf)
        || aliases
            .iter()
            .any(|alias| alias.eq_ignore_ascii_case(requested))
}

/// Why a presented token is not served.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    /// No token, or not one the console knows. 401.
    Unknown(&'static str),
    /// A known token that may not do this. 403.
    Forbidden(String),
    /// A known token over a limit. 429, with the seconds until it may try again.
    Limited(String, u64),
    /// The database could not be asked. 503.
    Unavailable(String),
}

impl Refusal {
    /// The HTTP status the refusal is answered with.
    #[must_use]
    pub const fn status(&self) -> u16 {
        match self {
            Self::Unknown(_) => 401,
            Self::Forbidden(_) => 403,
            Self::Limited(..) => 429,
            Self::Unavailable(_) => 503,
        }
    }

    /// What the caller is told.
    #[must_use]
    pub fn message(&self) -> String {
        match self {
            Self::Unknown(reason) => (*reason).to_owned(),
            Self::Forbidden(reason) | Self::Limited(reason, _) | Self::Unavailable(reason) => {
                reason.clone()
            }
        }
    }
}

/// How long a token's database row is trusted before it is read again. A change made in this
/// console empties the cache at once; this bounds a change made any other way.
const TOKEN_FRESH: Duration = Duration::from_secs(15);

struct Entry {
    presented: Presented,
    read: Instant,
    /// When each call of the last minute began.
    calls: VecDeque<Instant>,
    /// Tokens used since the row was read, not yet in its totals.
    since_read: i64,
}

/// Presented tokens the gateway has recently checked, with each one's limits.
#[derive(Default)]
pub struct TokenCache {
    entries: Mutex<HashMap<[u8; 32], Entry>>,
}

impl TokenCache {
    /// Forgets every token, so the next call reads its row again.
    pub fn clear(&self) {
        if let Ok(mut entries) = self.entries.lock() {
            // A cleared entry keeps nothing: the rate window restarts, which errs toward serving.
            entries.clear();
        }
    }

    /// Adds a finished call's tokens to its token's running totals.
    pub fn used(&self, hash: &[u8; 32], tokens: i64) {
        if let Ok(mut entries) = self.entries.lock()
            && let Some(entry) = entries.get_mut(hash)
        {
            entry.since_read += tokens;
        }
    }

    fn cached(&self, hash: &[u8; 32]) -> Option<Presented> {
        let entries = self.entries.lock().ok()?;
        let entry = entries.get(hash)?;
        (entry.read.elapsed() < TOKEN_FRESH).then(|| entry.presented.clone())
    }

    fn store(&self, hash: [u8; 32], presented: Presented) {
        let Ok(mut entries) = self.entries.lock() else {
            return;
        };
        let calls = entries
            .remove(&hash)
            .map(|entry| entry.calls)
            .unwrap_or_default();
        entries.insert(
            hash,
            Entry {
                presented,
                read: Instant::now(),
                calls,
                since_read: 0,
            },
        );
    }

    /// Who presents `token`, or why it is refused.
    pub async fn recognise(&self, db: &Db, token: Option<&str>) -> Result<Caller, Refusal> {
        let Some(token) = token else {
            return Err(Refusal::Unknown(
                "this endpoint needs an API token: send it as `Authorization: Bearer sf_...`",
            ));
        };
        if !tokens::well_formed(token) {
            return Err(Refusal::Unknown("that is not a SparkFlash API token"));
        }
        let hash = tokens::digest(token);
        let presented = match self.cached(&hash) {
            Some(presented) => presented,
            None => match db.presented(&hash).await {
                Ok(Some(presented)) => {
                    self.store(hash, presented.clone());
                    presented
                }
                Ok(None) => return Err(Refusal::Unknown("unknown API token")),
                Err(error) => {
                    return Err(Refusal::Unavailable(format!(
                        "the token cannot be checked: {error}"
                    )));
                }
            },
        };
        if let Some(reason) = presented.token.refusal(now_ms()) {
            return Err(Refusal::Unknown(reason));
        }
        if presented.user.disabled {
            return Err(Refusal::Forbidden(
                "this API token's user is disabled".to_owned(),
            ));
        }
        Ok(Caller {
            token: presented.token,
            user: presented.user,
            hash,
        })
    }

    /// Whether `caller` may make one more call now, for `model`, and counts it when it may.
    /// `served` is the serving node's model card, when the gateway resolved it, so a token's
    /// allowed list matches the same names the server accepts.
    pub fn admit(
        &self,
        caller: &Caller,
        model: &str,
        served: Option<&ServedModel>,
    ) -> Result<(), Refusal> {
        let token = &caller.token;
        if !token.allowed_models.is_empty()
            && !model.is_empty()
            && !token.allowed_models.iter().any(|allowed| {
                model_matches(model, allowed, &[])
                    || served.is_some_and(|served| {
                        model_matches(model, &served.id, &served.aliases)
                            && model_matches(allowed, &served.id, &served.aliases)
                    })
            })
        {
            return Err(Refusal::Forbidden(format!(
                "this API token may not call model {model:?}; it is limited to {}",
                token.allowed_models.join(", ")
            )));
        }
        let Ok(mut entries) = self.entries.lock() else {
            return Ok(());
        };
        let Some(entry) = entries.get_mut(&caller.hash) else {
            return Ok(());
        };
        let used_today = entry.presented.used_today + entry.since_read;
        let used_month = entry.presented.used_month + entry.since_read;
        if let Some(limit) = token.daily_token_limit
            && used_today >= limit
        {
            return Err(Refusal::Limited(
                format!("this API token has used its {limit} tokens for today (UTC)"),
                3600,
            ));
        }
        if let Some(limit) = token.monthly_token_limit
            && used_month >= limit
        {
            return Err(Refusal::Limited(
                format!("this API token has used its {limit} tokens for this month (UTC)"),
                86_400,
            ));
        }
        let now = Instant::now();
        let minute = Duration::from_secs(60);
        while entry
            .calls
            .front()
            .is_some_and(|began| now.duration_since(*began) >= minute)
        {
            entry.calls.pop_front();
        }
        if let Some(limit) = token.rpm_limit {
            let limit = usize::try_from(limit).unwrap_or(usize::MAX);
            if entry.calls.len() >= limit {
                let wait = entry.calls.front().map_or(60, |began| {
                    minute
                        .saturating_sub(now.duration_since(*began))
                        .as_secs()
                        .max(1)
                });
                return Err(Refusal::Limited(
                    format!("this API token is limited to {limit} calls a minute"),
                    wait,
                ));
            }
            entry.calls.push_back(now);
        }
        Ok(())
    }
}

/// The secrets the console presents, read from their files.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Secrets {
    /// The key the serving node expects, when one is configured.
    pub upstream_key: Option<String>,
    /// The lead agent's secret, when an agent is configured.
    pub agent_secret: Option<String>,
    /// Why a configured secret could not be read.
    pub problems: Vec<String>,
}

/// Counters the overview shows as they are.
#[derive(Debug, Default)]
pub struct Live {
    /// Calls being served right now.
    pub in_flight: AtomicI64,
    /// Calls served since the console started.
    pub served: AtomicU64,
    /// Call records that could not be written and were dropped.
    pub records_lost: AtomicU64,
    /// Refused calls not recorded, past sixty a minute.
    pub refusals_unrecorded: AtomicU64,
    /// The latest reading of each source, for the overview: `serve`, `pool`, `agent`.
    pub latest: RwLock<HashMap<&'static str, Value>>,
    refusal_window: Mutex<VecDeque<Instant>>,
}

impl Live {
    /// Whether one more refused call may be recorded this minute.
    pub fn may_record_refusal(&self) -> bool {
        let Ok(mut window) = self.refusal_window.lock() else {
            return false;
        };
        let now = Instant::now();
        while window
            .front()
            .is_some_and(|began| now.duration_since(*began) >= Duration::from_secs(60))
        {
            window.pop_front();
        }
        if window.len() >= 60 {
            self.refusals_unrecorded.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        window.push_back(now);
        true
    }

    /// Stores a source's latest reading.
    pub fn set_latest(&self, source: &'static str, value: Value) {
        if let Ok(mut latest) = self.latest.write() {
            latest.insert(source, value);
        }
    }

    /// A source's latest reading.
    #[must_use]
    pub fn latest_of(&self, source: &str) -> Value {
        self.latest
            .read()
            .ok()
            .and_then(|latest| latest.get(source).cloned())
            .unwrap_or(Value::Null)
    }
}

/// Everything shared.
pub struct App {
    /// The configuration file, which the settings page rewrites.
    pub config_path: PathBuf,
    config: RwLock<Arc<ConsoleConfig>>,
    secrets: RwLock<Arc<Secrets>>,
    /// The database.
    pub db: Db,
    /// The HTTP client.
    pub http: HttpClient,
    /// Recently checked tokens and their limits.
    pub tokens: TokenCache,
    /// Counters and latest readings.
    pub live: Live,
    /// When the console started.
    pub started_ms: i64,
    recorder: mpsc::Sender<CallRecord>,
}

/// Call records waiting to be written. Past this many the oldest unwritten work is the
/// database's problem and new records are dropped and counted.
const RECORD_QUEUE: usize = 20_000;

impl App {
    /// Builds the shared state and the receiving end of the record queue.
    pub fn new(
        config: ConsoleConfig,
        config_path: &Path,
        db: Db,
    ) -> (Arc<Self>, mpsc::Receiver<CallRecord>) {
        let mut connector = HttpConnector::new();
        connector.set_nodelay(true);
        connector.set_connect_timeout(Some(Duration::from_secs(
            config.gateway.connect_timeout_secs,
        )));
        let http = Client::builder(TokioExecutor::new())
            .pool_idle_timeout(Duration::from_secs(60))
            .build(connector);
        let (recorder, records) = mpsc::channel(RECORD_QUEUE);
        let app = Arc::new(Self {
            config_path: config_path.to_path_buf(),
            secrets: RwLock::new(Arc::new(Secrets::default())),
            config: RwLock::new(Arc::new(config)),
            db,
            http,
            tokens: TokenCache::default(),
            live: Live::default(),
            started_ms: now_ms(),
            recorder,
        });
        app.reload_secrets();
        (app, records)
    }

    /// The configuration as it stands.
    #[must_use]
    pub fn config(&self) -> Arc<ConsoleConfig> {
        self.config
            .read()
            .map(|config| Arc::clone(&config))
            .unwrap_or_default()
    }

    /// The secrets as last read.
    #[must_use]
    pub fn secrets(&self) -> Arc<Secrets> {
        self.secrets
            .read()
            .map(|secrets| Arc::clone(&secrets))
            .unwrap_or_default()
    }

    /// Reads the secret files again. A file that cannot be read leaves its secret unset and is
    /// reported, so a call that needs it is refused instead of sent without it.
    pub fn reload_secrets(&self) {
        let config = self.config();
        let mut secrets = Secrets::default();
        let mut read = |name: &str, file: &str| -> Option<String> {
            if file.is_empty() {
                return None;
            }
            match read_secret(&ConsoleConfig::beside(&self.config_path, file)) {
                Ok(secret) => Some(secret),
                Err(error) => {
                    secrets.problems.push(format!("{name}: {error}"));
                    None
                }
            }
        };
        let upstream_key = read(
            "gateway.upstream_key_file",
            &config.gateway.upstream_key_file,
        );
        let agent_secret = read("agent.secret_file", &config.agent.secret_file);
        secrets.upstream_key = upstream_key;
        secrets.agent_secret = agent_secret;
        if let Ok(mut slot) = self.secrets.write() {
            *slot = Arc::new(secrets);
        }
    }

    /// Replaces the configuration: checked, written to its file, then in effect.
    pub fn set_config(&self, config: ConsoleConfig) -> Result<(), ConfigError> {
        config.save(&self.config_path)?;
        if let Ok(mut slot) = self.config.write() {
            *slot = Arc::new(config);
        }
        self.reload_secrets();
        Ok(())
    }

    /// Queues a call's record for writing. A full queue drops it and counts the loss.
    pub fn record(&self, call: CallRecord) {
        if self.recorder.try_send(call).is_err() {
            self.live.records_lost.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Writes queued records until the queue closes. A record the database refuses is tried
    /// again for half a minute, then dropped and counted.
    pub async fn write_records(self: Arc<Self>, mut records: mpsc::Receiver<CallRecord>) {
        while let Some(call) = records.recv().await {
            let mut wait = Duration::from_millis(250);
            let mut tried = Duration::ZERO;
            loop {
                match self.db.record(&call).await {
                    Ok(()) => break,
                    Err(DbError::Unavailable(reason)) if tried < Duration::from_secs(30) => {
                        tracing::warn!("a call record waits for the database: {reason}");
                        tokio::time::sleep(wait).await;
                        tried += wait;
                        wait = (wait * 2).min(Duration::from_secs(5));
                    }
                    Err(error) => {
                        tracing::error!("a call record was lost: {error}");
                        self.live.records_lost.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caller(rpm: Option<i32>, daily: Option<i64>, models: &[&str]) -> (TokenCache, Caller) {
        let token = Token {
            id: 1,
            user_id: 1,
            name: "t".to_owned(),
            prefix: "sf_abcdefg".to_owned(),
            scope: "inference".to_owned(),
            note: String::new(),
            created_ms: 0,
            expires_ms: None,
            revoked_ms: None,
            last_used_ms: None,
            last_used_ip: String::new(),
            rpm_limit: rpm,
            daily_token_limit: daily,
            monthly_token_limit: None,
            allowed_models: models.iter().map(|model| (*model).to_owned()).collect(),
        };
        let user = User {
            id: 1,
            name: "u".to_owned(),
            email: String::new(),
            role: "member".to_owned(),
            disabled: false,
            note: String::new(),
            created_ms: 0,
        };
        let cache = TokenCache::default();
        let hash = [7; 32];
        cache.store(
            hash,
            Presented {
                token: token.clone(),
                user: user.clone(),
                used_today: 90,
                used_month: 90,
            },
        );
        (cache, Caller { token, user, hash })
    }

    #[test]
    fn a_rate_limit_refuses_the_call_past_it() {
        let (cache, caller) = caller(Some(2), None, &[]);
        assert!(cache.admit(&caller, "m", None).is_ok());
        assert!(cache.admit(&caller, "m", None).is_ok());
        let refusal = cache
            .admit(&caller, "m", None)
            .expect_err("the third call in a minute");
        assert_eq!(refusal.status(), 429);
    }

    #[test]
    fn a_daily_budget_counts_what_was_used_since_the_row_was_read() {
        let (cache, caller) = caller(None, Some(100), &[]);
        assert!(cache.admit(&caller, "m", None).is_ok(), "90 of 100 used");
        cache.used(&caller.hash, 10);
        assert_eq!(
            cache
                .admit(&caller, "m", None)
                .expect_err("100 of 100 used")
                .status(),
            429
        );
    }

    #[test]
    fn a_token_limited_to_models_is_refused_another() {
        let (cache, caller) = caller(None, None, &["a"]);
        assert!(cache.admit(&caller, "a", None).is_ok());
        assert_eq!(
            cache
                .admit(&caller, "b", None)
                .expect_err("not its model")
                .status(),
            403
        );
    }

    #[test]
    fn a_model_limited_token_matches_the_servers_model_spellings_and_aliases() {
        let served = ServedModel {
            id: "Qwen/Qwen3.8-Flash-Next-NVFP4".to_owned(),
            aliases: vec!["claude-sonnet-4".to_owned()],
        };
        let (cache, canonical_caller) = caller(None, None, &["Qwen/Qwen3.8-Flash-Next-NVFP4"]);
        for model in [
            "Qwen/Qwen3.8-Flash-Next-NVFP4",
            "Qwen3.8-Flash-Next-NVFP4",
            "qwen/qwen3.8-flash-next-nvfp4[1m]",
            "claude-sonnet-4",
            "claude-sonnet-4[1m]",
        ] {
            assert!(
                cache.admit(&canonical_caller, model, Some(&served)).is_ok(),
                "{model}"
            );
        }
        let (cache, alias_caller) = caller(None, None, &["claude-sonnet-4"]);
        assert!(
            cache
                .admit(
                    &alias_caller,
                    "Qwen/Qwen3.8-Flash-Next-NVFP4",
                    Some(&served)
                )
                .is_ok(),
            "an alias allowance covers the served id"
        );
        assert!(
            cache.admit(&alias_caller, "", Some(&served)).is_ok(),
            "the gateway resolves an empty model before admission"
        );
    }

    #[test]
    fn refused_calls_are_recorded_sixty_a_minute() {
        let live = Live::default();
        assert_eq!((0..70).filter(|_| live.may_record_refusal()).count(), 60);
        assert_eq!(live.refusals_unrecorded.load(Ordering::Relaxed), 10);
    }
}
