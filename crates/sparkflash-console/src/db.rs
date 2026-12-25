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

//! The console's Postgres database: users, tokens, sessions, one row a call, and readings.
//!
//! Queries whose answer goes straight to the browser are written to return JSON from Postgres
//! (`to_jsonb`, `jsonb_agg`), so a column added to a list is added in one place. Rows the
//! console decides on (a user, a token) are read into types.
//!
//! Times cross this boundary as milliseconds since the epoch, which is what the browser draws.

use crate::config::{ConfigError, DatabaseSection, read_secret};
use deadpool_postgres::{Manager, ManagerConfig, Object, Pool, RecyclingMethod, Runtime};
use serde::Serialize;
use serde_json::Value;
use std::path::Path;
use std::time::Duration;
use tokio_postgres::types::ToSql;
use tokio_postgres::{NoTls, Row, error::SqlState};

/// A database failure, by what the caller can do about it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DbError {
    /// The database did not answer: nothing can be checked or recorded right now.
    Unavailable(String),
    /// The change would break a rule of the data, such as two users with one name.
    Conflict(String),
    /// Anything else.
    Query(String),
}

impl std::fmt::Display for DbError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable(reason) => write!(f, "the database is not reachable: {reason}"),
            Self::Conflict(reason) | Self::Query(reason) => f.write_str(reason),
        }
    }
}

impl std::error::Error for DbError {}

impl From<tokio_postgres::Error> for DbError {
    fn from(error: tokio_postgres::Error) -> Self {
        match error.as_db_error() {
            Some(db) if *db.code() == SqlState::UNIQUE_VIOLATION => Self::Conflict(format!(
                "that already exists ({})",
                db.constraint().unwrap_or("unique")
            )),
            Some(db)
                if *db.code() == SqlState::CHECK_VIOLATION
                    || *db.code() == SqlState::FOREIGN_KEY_VIOLATION =>
            {
                Self::Conflict(db.message().to_owned())
            }
            Some(db) => Self::Query(db.message().to_owned()),
            None => Self::Unavailable(error.to_string()),
        }
    }
}

impl From<deadpool_postgres::PoolError> for DbError {
    fn from(error: deadpool_postgres::PoolError) -> Self {
        Self::Unavailable(error.to_string())
    }
}

/// A person or service that holds tokens.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct User {
    /// The row id.
    pub id: i64,
    /// The unique name.
    pub name: String,
    /// A contact address, possibly empty.
    pub email: String,
    /// `admin` or `member`.
    pub role: String,
    /// A disabled user's tokens are all refused.
    pub disabled: bool,
    /// Free text.
    pub note: String,
    /// When the user was made.
    pub created_ms: i64,
}

impl User {
    /// Whether the user may manage the console.
    #[must_use]
    pub fn is_admin(&self) -> bool {
        self.role == "admin"
    }
}

/// What the console keeps of an API token. The token itself is not kept.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Token {
    /// The row id.
    pub id: i64,
    /// The user it belongs to.
    pub user_id: i64,
    /// What its owner called it.
    pub name: String,
    /// Its first characters.
    pub prefix: String,
    /// `inference` calls the API; `full` also signs in to the console.
    pub scope: String,
    /// Free text.
    pub note: String,
    /// When it was made.
    pub created_ms: i64,
    /// When it stops working, if ever.
    pub expires_ms: Option<i64>,
    /// When it was revoked, if it was.
    pub revoked_ms: Option<i64>,
    /// When it last made a call.
    pub last_used_ms: Option<i64>,
    /// Where that call came from.
    pub last_used_ip: String,
    /// Calls a minute, when limited.
    pub rpm_limit: Option<i32>,
    /// Prompt and reply tokens a UTC day, when limited.
    pub daily_token_limit: Option<i64>,
    /// Prompt and reply tokens a UTC month, when limited.
    pub monthly_token_limit: Option<i64>,
    /// The models it may call; empty is every model.
    pub allowed_models: Vec<String>,
}

impl Token {
    /// Why the token is refused at `now_ms`, when it is.
    #[must_use]
    pub fn refusal(&self, now_ms: i64) -> Option<&'static str> {
        if self.revoked_ms.is_some() {
            Some("this API token was revoked")
        } else if self.expires_ms.is_some_and(|expires| expires <= now_ms) {
            Some("this API token has expired")
        } else {
            None
        }
    }
}

/// A presented token as the database knows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Presented {
    /// The token.
    pub token: Token,
    /// Its user.
    pub user: User,
    /// Prompt and reply tokens it used this UTC day.
    pub used_today: i64,
    /// Prompt and reply tokens it used this UTC month.
    pub used_month: i64,
}

/// What a new token is made with.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct NewToken {
    /// The owner.
    pub user_id: i64,
    /// Its name.
    pub name: String,
    /// `inference` or `full`.
    pub scope: String,
    /// Free text.
    pub note: String,
    /// Days until it expires, if ever.
    pub expires_days: Option<i64>,
    /// Calls a minute, when limited.
    pub rpm_limit: Option<i32>,
    /// Tokens a day, when limited.
    pub daily_token_limit: Option<i64>,
    /// Tokens a month, when limited.
    pub monthly_token_limit: Option<i64>,
    /// The models it may call.
    pub allowed_models: Vec<String>,
}

/// The token counts of one call. `None` is a count the serving node did not report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct Usage {
    /// Prompt tokens.
    pub prompt: Option<i64>,
    /// Reply tokens.
    pub completion: Option<i64>,
    /// Prompt tokens found in any cache.
    pub cached: Option<i64>,
    /// Of those, held in the serving nodes' memory.
    pub memory_hit: Option<i64>,
    /// Of those, fetched from the KV pool.
    pub pool_hit: Option<i64>,
    /// Of those, restored from a serving node's drive.
    pub drive_hit: Option<i64>,
    /// Reply tokens spent reasoning.
    pub reasoning: Option<i64>,
    /// Prompt tokens that stood for images.
    pub image: Option<i64>,
    /// Drafted reply tokens the model accepted.
    pub draft_accepted: Option<i64>,
    /// Drafted reply tokens it rejected.
    pub draft_rejected: Option<i64>,
}

impl Usage {
    /// Prompt and reply tokens together, as budgets count them.
    #[must_use]
    pub fn billable(&self) -> i64 {
        self.prompt.unwrap_or(0) + self.completion.unwrap_or(0)
    }
}

/// One call through the gateway, as recorded.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CallRecord {
    /// The token that made it, when one was recognised.
    pub token_id: Option<i64>,
    /// That token's user.
    pub user_id: Option<i64>,
    /// `api` or `playground`.
    pub source: &'static str,
    /// The path called.
    pub endpoint: String,
    /// The model asked for.
    pub model: String,
    /// Whether the reply was streamed.
    pub stream: bool,
    /// The status the client was answered with; 499 when it hung up first.
    pub status: i32,
    /// Why it failed, when it did.
    pub error: String,
    /// Its token counts.
    pub usage: Usage,
    /// Milliseconds to the reply's first byte.
    pub ttft_ms: Option<f64>,
    /// Milliseconds to its last.
    pub total_ms: f64,
    /// Reply tokens a second, as the serving node measured it.
    pub decode_tps: Option<f64>,
    /// Prompt tokens a second, as the serving node measured it.
    pub prefill_tps: Option<f64>,
    /// The request body's size.
    pub request_bytes: i64,
    /// The reply body's size.
    pub response_bytes: i64,
    /// The caller's address, when recorded.
    pub client_ip: String,
}

/// Which calls a question is about.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Scope {
    /// From this time.
    pub from_ms: i64,
    /// Up to, not including, this time.
    pub to_ms: i64,
    /// One user's calls only.
    pub user_id: Option<i64>,
    /// One token's calls only.
    pub token_id: Option<i64>,
    /// One model's calls only.
    pub model: Option<String>,
}

/// The schema's migrations, in order. A version is applied once and never edited afterwards.
const MIGRATIONS: &[(i32, &str)] = &[(1, include_str!("../migrations/0001_init.sql"))];

const USER_COLUMNS: &str = "u.id as us_id, u.name as us_name, u.email as us_email, u.role as us_role, \
     u.disabled as us_disabled, u.note as us_note, \
     (extract(epoch from u.created_at) * 1000)::bigint as us_created_ms";

const TOKEN_COLUMNS: &str = "t.id as tk_id, t.user_id as tk_user_id, t.name as tk_name, t.prefix as tk_prefix, \
     t.scope as tk_scope, t.note as tk_note, \
     (extract(epoch from t.created_at) * 1000)::bigint as tk_created_ms, \
     (extract(epoch from t.expires_at) * 1000)::bigint as tk_expires_ms, \
     (extract(epoch from t.revoked_at) * 1000)::bigint as tk_revoked_ms, \
     (extract(epoch from t.last_used_at) * 1000)::bigint as tk_last_used_ms, \
     t.last_used_ip as tk_last_used_ip, t.rpm_limit as tk_rpm_limit, \
     t.daily_token_limit as tk_daily_token_limit, t.monthly_token_limit as tk_monthly_token_limit, \
     t.allowed_models as tk_allowed_models";

/// The calls a [`Scope`] names, over `requests r`. Parameters 1 to 5.
const IN_SCOPE: &str = "r.ts >= to_timestamp($1::float8 / 1000) and r.ts < to_timestamp($2::float8 / 1000) \
     and ($3::bigint is null or r.user_id = $3) and ($4::bigint is null or r.token_id = $4) \
     and ($5::text is null or r.model = $5)";

/// The totals every summary and chart bucket carries.
const TOTALS: &str = "count(*) as requests, \
     count(*) filter (where r.status >= 500) as errors, \
     count(*) filter (where r.status >= 400 and r.status < 500) as refused, \
     coalesce(sum(r.prompt_tokens), 0)::bigint as prompt_tokens, \
     coalesce(sum(r.completion_tokens), 0)::bigint as completion_tokens, \
     coalesce(sum(r.cached_tokens), 0)::bigint as cached_tokens, \
     coalesce(sum(r.memory_hit_tokens), 0)::bigint as memory_hit_tokens, \
     coalesce(sum(r.pool_hit_tokens), 0)::bigint as pool_hit_tokens, \
     coalesce(sum(r.drive_hit_tokens), 0)::bigint as drive_hit_tokens, \
     coalesce(sum(r.reasoning_tokens), 0)::bigint as reasoning_tokens, \
     coalesce(sum(r.draft_accepted), 0)::bigint as draft_accepted, \
     coalesce(sum(r.draft_rejected), 0)::bigint as draft_rejected, \
     count(r.pool_hit_tokens) as pool_reported, \
     count(r.prompt_tokens) as metered, \
     avg(r.ttft_ms) filter (where r.status < 400) as ttft_avg_ms, \
     percentile_cont(0.5) within group (order by r.ttft_ms) filter (where r.status < 400) as ttft_p50_ms, \
     percentile_cont(0.95) within group (order by r.ttft_ms) filter (where r.status < 400) as ttft_p95_ms, \
     percentile_cont(0.5) within group (order by r.total_ms) filter (where r.status < 400) as total_p50_ms, \
     percentile_cont(0.95) within group (order by r.total_ms) filter (where r.status < 400) as total_p95_ms, \
     avg(r.decode_tps) filter (where r.decode_tps > 0) as decode_tps_avg, \
     avg(r.prefill_tps) filter (where r.prefill_tps > 0) as prefill_tps_avg";

fn user_of(row: &Row) -> User {
    User {
        id: row.get("us_id"),
        name: row.get("us_name"),
        email: row.get("us_email"),
        role: row.get("us_role"),
        disabled: row.get("us_disabled"),
        note: row.get("us_note"),
        created_ms: row.get("us_created_ms"),
    }
}

fn token_of(row: &Row) -> Token {
    Token {
        id: row.get("tk_id"),
        user_id: row.get("tk_user_id"),
        name: row.get("tk_name"),
        prefix: row.get("tk_prefix"),
        scope: row.get("tk_scope"),
        note: row.get("tk_note"),
        created_ms: row.get("tk_created_ms"),
        expires_ms: row.get("tk_expires_ms"),
        revoked_ms: row.get("tk_revoked_ms"),
        last_used_ms: row.get("tk_last_used_ms"),
        last_used_ip: row.get("tk_last_used_ip"),
        rpm_limit: row.get("tk_rpm_limit"),
        daily_token_limit: row.get("tk_daily_token_limit"),
        monthly_token_limit: row.get("tk_monthly_token_limit"),
        allowed_models: row.get("tk_allowed_models"),
    }
}

/// The database.
#[derive(Clone)]
pub struct Db {
    pool: Pool,
}

impl Db {
    /// Opens a pool on the configured database. Nothing is connected until first use.
    pub fn open(config: &DatabaseSection, config_path: &Path) -> Result<Self, ConfigError> {
        let mut postgres = tokio_postgres::Config::new();
        postgres
            .host(&config.host)
            .port(config.port)
            .dbname(&config.name)
            .user(&config.user)
            .application_name("sparkflash-console")
            .connect_timeout(Duration::from_secs(5));
        if !config.password_file.is_empty() {
            let file = crate::config::ConsoleConfig::beside(config_path, &config.password_file);
            postgres.password(read_secret(&file)?);
        }
        let manager = Manager::from_config(
            postgres,
            NoTls,
            ManagerConfig {
                recycling_method: RecyclingMethod::Fast,
            },
        );
        let pool = Pool::builder(manager)
            .max_size(config.pool_size)
            .runtime(Runtime::Tokio1)
            .wait_timeout(Some(Duration::from_secs(5)))
            .create_timeout(Some(Duration::from_secs(5)))
            .build()
            .map_err(|error| ConfigError(format!("cannot set up the database pool: {error}")))?;
        Ok(Self { pool })
    }

    async fn client(&self) -> Result<Object, DbError> {
        Ok(self.pool.get().await?)
    }

    /// One JSON value from a query written to return one.
    pub async fn json(&self, sql: &str, params: &[&(dyn ToSql + Sync)]) -> Result<Value, DbError> {
        let row = self.client().await?.query_one(sql, params).await?;
        Ok(row.try_get::<_, Option<Value>>(0)?.unwrap_or(Value::Null))
    }

    /// Whether the database answers.
    pub async fn ping(&self) -> Result<(), DbError> {
        self.client().await?.simple_query("select 1").await?;
        Ok(())
    }

    /// Applies every migration not yet applied, each in its own transaction, and says which.
    pub async fn migrate(&self) -> Result<Vec<i32>, DbError> {
        let mut client = self.client().await?;
        client
            .batch_execute(
                "create table if not exists schema_migrations \
                 (version integer primary key, applied_at timestamptz not null default now())",
            )
            .await?;
        let mut applied = Vec::new();
        for (version, sql) in MIGRATIONS {
            let transaction = client.transaction().await?;
            // The lock makes two consoles starting together apply a version once.
            transaction
                .batch_execute("lock table schema_migrations in exclusive mode")
                .await?;
            let done = transaction
                .query_opt(
                    "select 1 from schema_migrations where version = $1",
                    &[version],
                )
                .await?
                .is_some();
            if !done {
                transaction.batch_execute(sql).await?;
                transaction
                    .execute(
                        "insert into schema_migrations (version) values ($1)",
                        &[version],
                    )
                    .await?;
                applied.push(*version);
            }
            transaction.commit().await?;
        }
        Ok(applied)
    }

    // ---- users ----

    /// Every user, with how many live tokens each holds.
    pub async fn users(&self) -> Result<Value, DbError> {
        self.json(
            "select coalesce(jsonb_agg(to_jsonb(x) order by x.name), '[]'::jsonb) from ( \
               select u.id, u.name, u.email, u.role, u.disabled, u.note, \
                 (extract(epoch from u.created_at) * 1000)::bigint as created_ms, \
                 (select count(*) from api_tokens t where t.user_id = u.id and t.revoked_at is null \
                    and (t.expires_at is null or t.expires_at > now())) as live_tokens, \
                 (select (extract(epoch from max(t.last_used_at)) * 1000)::bigint from api_tokens t \
                    where t.user_id = u.id) as last_used_ms \
               from users u) x",
            &[],
        )
        .await
    }

    /// One user.
    pub async fn user(&self, id: i64) -> Result<Option<User>, DbError> {
        let sql = format!("select {USER_COLUMNS} from users u where u.id = $1");
        Ok(self
            .client()
            .await?
            .query_opt(&sql, &[&id])
            .await?
            .as_ref()
            .map(user_of))
    }

    /// How many users there are, and how many of them are administrators who can sign in.
    pub async fn user_counts(&self) -> Result<(i64, i64), DbError> {
        let row = self
            .client()
            .await?
            .query_one(
                "select count(*), count(*) filter (where role = 'admin' and not disabled) from users",
                &[],
            )
            .await?;
        Ok((row.get(0), row.get(1)))
    }

    /// Makes a user.
    pub async fn create_user(
        &self,
        name: &str,
        email: &str,
        role: &str,
        note: &str,
    ) -> Result<User, DbError> {
        let sql = format!(
            "with u as (insert into users (name, email, role, note) values ($1, $2, $3, $4) returning *) \
             select {USER_COLUMNS} from u"
        );
        let row = self
            .client()
            .await?
            .query_one(&sql, &[&name, &email, &role, &note])
            .await?;
        Ok(user_of(&row))
    }

    /// Changes the given parts of a user.
    pub async fn update_user(
        &self,
        id: i64,
        name: Option<&str>,
        email: Option<&str>,
        role: Option<&str>,
        disabled: Option<bool>,
        note: Option<&str>,
    ) -> Result<Option<User>, DbError> {
        let sql = format!(
            "with u as (update users set name = coalesce($2, name), email = coalesce($3, email), \
               role = coalesce($4, role), disabled = coalesce($5, disabled), note = coalesce($6, note) \
               where id = $1 returning *) \
             select {USER_COLUMNS} from u"
        );
        let client = self.client().await?;
        let row = client
            .query_opt(&sql, &[&id, &name, &email, &role, &disabled, &note])
            .await?;
        if disabled == Some(true) {
            client
                .execute("delete from sessions where user_id = $1", &[&id])
                .await?;
        }
        Ok(row.as_ref().map(user_of))
    }

    /// Deletes a user and their tokens. Their recorded calls stay, without a user.
    pub async fn delete_user(&self, id: i64) -> Result<bool, DbError> {
        Ok(self
            .client()
            .await?
            .execute("delete from users where id = $1", &[&id])
            .await?
            == 1)
    }

    // ---- tokens ----

    /// Tokens, one user's or everyone's, with their usage today and this month.
    pub async fn tokens(&self, user_id: Option<i64>) -> Result<Value, DbError> {
        self.json(
            "select coalesce(jsonb_agg(to_jsonb(x) order by x.revoked_ms nulls first, x.created_ms desc), '[]'::jsonb) from ( \
               select t.id, t.user_id, u.name as user_name, t.name, t.prefix, t.scope, t.note, \
                 (extract(epoch from t.created_at) * 1000)::bigint as created_ms, \
                 (extract(epoch from t.expires_at) * 1000)::bigint as expires_ms, \
                 (extract(epoch from t.revoked_at) * 1000)::bigint as revoked_ms, \
                 (extract(epoch from t.last_used_at) * 1000)::bigint as last_used_ms, \
                 t.last_used_ip, t.rpm_limit, t.daily_token_limit, t.monthly_token_limit, t.allowed_models, \
                 coalesce((select sum(d.prompt_tokens + d.completion_tokens) from usage_daily d \
                    where d.token_id = t.id and d.day = (now() at time zone 'utc')::date), 0)::bigint as used_today, \
                 coalesce((select sum(d.prompt_tokens + d.completion_tokens) from usage_daily d \
                    where d.token_id = t.id and d.day >= date_trunc('month', now() at time zone 'utc')::date), 0)::bigint as used_month, \
                 coalesce((select sum(d.requests) from usage_daily d where d.token_id = t.id), 0)::bigint as requests_total, \
                 coalesce((select sum(d.prompt_tokens + d.completion_tokens) from usage_daily d \
                    where d.token_id = t.id), 0)::bigint as tokens_total \
               from api_tokens t join users u on u.id = t.user_id \
               where $1::bigint is null or t.user_id = $1) x",
            &[&user_id],
        )
        .await
    }

    /// One token.
    pub async fn token(&self, id: i64) -> Result<Option<Token>, DbError> {
        let sql = format!("select {TOKEN_COLUMNS} from api_tokens t where t.id = $1");
        Ok(self
            .client()
            .await?
            .query_opt(&sql, &[&id])
            .await?
            .as_ref()
            .map(token_of))
    }

    /// How many of a user's tokens still work.
    pub async fn live_tokens(&self, user_id: i64) -> Result<i64, DbError> {
        let row = self
            .client()
            .await?
            .query_one(
                "select count(*) from api_tokens where user_id = $1 and revoked_at is null \
                 and (expires_at is null or expires_at > now())",
                &[&user_id],
            )
            .await?;
        Ok(row.get(0))
    }

    /// Records a new token by its hash and shown start.
    pub async fn create_token(
        &self,
        new: &NewToken,
        hash: &[u8],
        prefix: &str,
    ) -> Result<Token, DbError> {
        let sql = format!(
            "with t as (insert into api_tokens (user_id, name, prefix, hash, scope, note, expires_at, \
               rpm_limit, daily_token_limit, monthly_token_limit, allowed_models) \
               values ($1, $2, $3, $4, $5, $6, now() + make_interval(days => $7::int), $8, $9, $10, $11) returning *) \
             select {TOKEN_COLUMNS} from t"
        );
        let days = new
            .expires_days
            .map(|days| i32::try_from(days).unwrap_or(i32::MAX));
        let row = self
            .client()
            .await?
            .query_one(
                &sql,
                &[
                    &new.user_id,
                    &new.name,
                    &prefix,
                    &hash,
                    &new.scope,
                    &new.note,
                    &days,
                    &new.rpm_limit,
                    &new.daily_token_limit,
                    &new.monthly_token_limit,
                    &new.allowed_models,
                ],
            )
            .await?;
        Ok(token_of(&row))
    }

    /// Changes a token's name, note, limits and models. A limit is replaced as given: `None`
    /// removes it.
    #[allow(clippy::too_many_arguments)]
    pub async fn update_token(
        &self,
        id: i64,
        name: &str,
        note: &str,
        expires_ms: Option<i64>,
        rpm_limit: Option<i32>,
        daily_token_limit: Option<i64>,
        monthly_token_limit: Option<i64>,
        allowed_models: &[String],
    ) -> Result<Option<Token>, DbError> {
        let sql = format!(
            "with t as (update api_tokens set name = $2, note = $3, \
               expires_at = to_timestamp($4::float8 / 1000), rpm_limit = $5, daily_token_limit = $6, \
               monthly_token_limit = $7, allowed_models = $8 where id = $1 returning *) \
             select {TOKEN_COLUMNS} from t"
        );
        let expires = expires_ms.map(|ms| ms as f64);
        let row = self
            .client()
            .await?
            .query_opt(
                &sql,
                &[
                    &id,
                    &name,
                    &note,
                    &expires,
                    &rpm_limit,
                    &daily_token_limit,
                    &monthly_token_limit,
                    &allowed_models,
                ],
            )
            .await?;
        Ok(row.as_ref().map(token_of))
    }

    /// Revokes a token and ends the browser sessions it opened. Says whether it was live.
    pub async fn revoke_token(&self, id: i64) -> Result<bool, DbError> {
        let client = self.client().await?;
        let revoked = client
            .execute(
                "update api_tokens set revoked_at = now() where id = $1 and revoked_at is null",
                &[&id],
            )
            .await?;
        client
            .execute("delete from sessions where token_id = $1", &[&id])
            .await?;
        Ok(revoked == 1)
    }

    /// The token with this hash, its user and its usage so far today and this month.
    pub async fn presented(&self, hash: &[u8]) -> Result<Option<Presented>, DbError> {
        let sql = format!(
            "select {TOKEN_COLUMNS}, {USER_COLUMNS}, \
               coalesce((select sum(d.prompt_tokens + d.completion_tokens) from usage_daily d \
                  where d.token_id = t.id and d.day = (now() at time zone 'utc')::date), 0)::bigint as used_today, \
               coalesce((select sum(d.prompt_tokens + d.completion_tokens) from usage_daily d \
                  where d.token_id = t.id and d.day >= date_trunc('month', now() at time zone 'utc')::date), 0)::bigint as used_month \
             from api_tokens t join users u on u.id = t.user_id where t.hash = $1"
        );
        let row = self.client().await?.query_opt(&sql, &[&hash]).await?;
        Ok(row.map(|row| Presented {
            token: token_of(&row),
            user: user_of(&row),
            used_today: row.get("used_today"),
            used_month: row.get("used_month"),
        }))
    }

    // ---- sessions ----

    /// Opens a browser session.
    pub async fn create_session(
        &self,
        hash: &[u8],
        user_id: i64,
        token_id: i64,
        hours: u64,
        ip: &str,
        user_agent: &str,
    ) -> Result<(), DbError> {
        let hours = i32::try_from(hours).unwrap_or(i32::MAX);
        self.client()
            .await?
            .execute(
                "insert into sessions (id, user_id, token_id, expires_at, ip, user_agent) \
                 values ($1, $2, $3, now() + make_interval(hours => $4), $5, $6)",
                &[&hash, &user_id, &token_id, &hours, &ip, &user_agent],
            )
            .await?;
        Ok(())
    }

    /// The user and token of a live session: not expired, its token still good, its user enabled.
    pub async fn session(&self, hash: &[u8]) -> Result<Option<(User, Token)>, DbError> {
        let sql = format!(
            "select {USER_COLUMNS}, {TOKEN_COLUMNS} from sessions s \
             join users u on u.id = s.user_id join api_tokens t on t.id = s.token_id \
             where s.id = $1 and s.expires_at > now() and not u.disabled and t.revoked_at is null \
               and (t.expires_at is null or t.expires_at > now())"
        );
        let row = self.client().await?.query_opt(&sql, &[&hash]).await?;
        Ok(row.map(|row| (user_of(&row), token_of(&row))))
    }

    /// Ends a session.
    pub async fn delete_session(&self, hash: &[u8]) -> Result<(), DbError> {
        self.client()
            .await?
            .execute("delete from sessions where id = $1", &[&hash])
            .await?;
        Ok(())
    }

    // ---- calls ----

    /// Records a call, adds it to its day's totals and notes the token's last use, as one
    /// transaction.
    pub async fn record(&self, call: &CallRecord) -> Result<(), DbError> {
        let mut client = self.client().await?;
        let transaction = client.transaction().await?;
        let usage = &call.usage;
        transaction
            .execute(
                "insert into requests (token_id, user_id, source, endpoint, model, stream, status, error, \
                   prompt_tokens, completion_tokens, cached_tokens, memory_hit_tokens, pool_hit_tokens, \
                   drive_hit_tokens, reasoning_tokens, image_tokens, draft_accepted, draft_rejected, \
                   ttft_ms, total_ms, decode_tps, prefill_tps, request_bytes, response_bytes, client_ip) \
                 values ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, $18, \
                   $19, $20, $21, $22, $23, $24, $25)",
                &[
                    &call.token_id,
                    &call.user_id,
                    &call.source,
                    &call.endpoint,
                    &call.model,
                    &call.stream,
                    &call.status,
                    &call.error,
                    &usage.prompt,
                    &usage.completion,
                    &usage.cached,
                    &usage.memory_hit,
                    &usage.pool_hit,
                    &usage.drive_hit,
                    &usage.reasoning,
                    &usage.image,
                    &usage.draft_accepted,
                    &usage.draft_rejected,
                    &call.ttft_ms,
                    &call.total_ms,
                    &call.decode_tps,
                    &call.prefill_tps,
                    &call.request_bytes,
                    &call.response_bytes,
                    &call.client_ip,
                ],
            )
            .await?;
        let failed = i64::from(call.status >= 500);
        transaction
            .execute(
                "insert into usage_daily (day, token_id, user_id, model, requests, errors, prompt_tokens, \
                   completion_tokens, cached_tokens, memory_hit_tokens, pool_hit_tokens, drive_hit_tokens, total_ms) \
                 values ((now() at time zone 'utc')::date, $1, $2, $3, 1, $4, $5, $6, $7, $8, $9, $10, $11) \
                 on conflict (day, token_id, model) do update set \
                   requests = usage_daily.requests + 1, \
                   errors = usage_daily.errors + excluded.errors, \
                   prompt_tokens = usage_daily.prompt_tokens + excluded.prompt_tokens, \
                   completion_tokens = usage_daily.completion_tokens + excluded.completion_tokens, \
                   cached_tokens = usage_daily.cached_tokens + excluded.cached_tokens, \
                   memory_hit_tokens = usage_daily.memory_hit_tokens + excluded.memory_hit_tokens, \
                   pool_hit_tokens = usage_daily.pool_hit_tokens + excluded.pool_hit_tokens, \
                   drive_hit_tokens = usage_daily.drive_hit_tokens + excluded.drive_hit_tokens, \
                   total_ms = usage_daily.total_ms + excluded.total_ms",
                &[
                    &call.token_id.unwrap_or(0),
                    &call.user_id.unwrap_or(0),
                    &call.model,
                    &failed,
                    &usage.prompt.unwrap_or(0),
                    &usage.completion.unwrap_or(0),
                    &usage.cached.unwrap_or(0),
                    &usage.memory_hit.unwrap_or(0),
                    &usage.pool_hit.unwrap_or(0),
                    &usage.drive_hit.unwrap_or(0),
                    &call.total_ms,
                ],
            )
            .await?;
        if let Some(token_id) = call.token_id {
            transaction
                .execute(
                    "update api_tokens set last_used_at = now(), last_used_ip = $2 where id = $1",
                    &[&token_id, &call.client_ip],
                )
                .await?;
        }
        transaction.commit().await?;
        Ok(())
    }

    /// The totals of the calls in scope.
    pub async fn summary(&self, scope: &Scope) -> Result<Value, DbError> {
        let sql =
            format!("select to_jsonb(x) from (select {TOTALS} from requests r where {IN_SCOPE}) x");
        self.json(&sql, &scope_params(scope).as_params()).await
    }

    /// The same totals in buckets of `bucket_secs`, oldest first. A bucket with no call is absent.
    pub async fn series(&self, scope: &Scope, bucket_secs: i64) -> Result<Value, DbError> {
        let sql = format!(
            "select coalesce(jsonb_agg(to_jsonb(x) order by x.t), '[]'::jsonb) from ( \
               select (floor(extract(epoch from r.ts) / $6::float8) * $6::float8 * 1000)::bigint as t, {TOTALS} \
               from requests r where {IN_SCOPE} group by 1) x"
        );
        let held = scope_params(scope);
        let bucket = bucket_secs.max(1) as f64;
        let mut params = held.as_params();
        params.push(&bucket);
        self.json(&sql, &params).await
    }

    /// The busiest tokens, users or models in scope, by prompt and reply tokens.
    pub async fn top(&self, scope: &Scope, by: Top, limit: i64) -> Result<Value, DbError> {
        let (key, label, join) = match by {
            Top::Token => (
                "r.token_id",
                "coalesce(max(t.name), 'no token') as name, max(t.prefix) as prefix, max(u.name) as user_name",
                "left join api_tokens t on t.id = r.token_id left join users u on u.id = r.user_id",
            ),
            Top::User => (
                "r.user_id",
                "coalesce(max(u.name), 'no user') as name",
                "left join users u on u.id = r.user_id",
            ),
            Top::Model => ("r.model", "r.model as name", ""),
        };
        let sql = format!(
            "select coalesce(jsonb_agg(to_jsonb(x) order by x.tokens desc, x.requests desc), '[]'::jsonb) from ( \
               select {key} as id, {label}, count(*) as requests, \
                 count(*) filter (where r.status >= 500) as errors, \
                 coalesce(sum(r.prompt_tokens), 0)::bigint as prompt_tokens, \
                 coalesce(sum(r.completion_tokens), 0)::bigint as completion_tokens, \
                 coalesce(sum(r.cached_tokens), 0)::bigint as cached_tokens, \
                 (coalesce(sum(r.prompt_tokens), 0) + coalesce(sum(r.completion_tokens), 0))::bigint as tokens \
               from requests r {join} where {IN_SCOPE} group by {key} \
               order by tokens desc, requests desc limit $6) x"
        );
        let held = scope_params(scope);
        let mut params = held.as_params();
        params.push(&limit);
        self.json(&sql, &params).await
    }

    /// Calls in scope, newest first, at most `limit` older than `before`.
    pub async fn requests(
        &self,
        scope: &Scope,
        status: Option<&str>,
        before: Option<i64>,
        limit: i64,
    ) -> Result<Value, DbError> {
        let sql = format!(
            "select coalesce(jsonb_agg(to_jsonb(x) order by x.id desc), '[]'::jsonb) from ( \
               select r.id, (extract(epoch from r.ts) * 1000)::bigint as ts_ms, r.token_id, r.user_id, \
                 t.name as token_name, t.prefix as token_prefix, u.name as user_name, r.source, r.endpoint, \
                 r.model, r.stream, r.status, r.error, r.prompt_tokens, r.completion_tokens, r.cached_tokens, \
                 r.memory_hit_tokens, r.pool_hit_tokens, r.drive_hit_tokens, r.reasoning_tokens, r.image_tokens, \
                 r.draft_accepted, r.draft_rejected, r.ttft_ms, r.total_ms, r.decode_tps, r.prefill_tps, \
                 r.request_bytes, r.response_bytes, r.client_ip \
               from requests r left join api_tokens t on t.id = r.token_id left join users u on u.id = r.user_id \
               where {IN_SCOPE} \
                 and ($6::text is null or case $6 when 'ok' then r.status < 400 \
                      when 'refused' then r.status >= 400 and r.status < 500 \
                      when 'error' then r.status >= 500 else true end) \
                 and ($7::bigint is null or r.id < $7) \
               order by r.id desc limit $8) x"
        );
        let held = scope_params(scope);
        let mut params = held.as_params();
        params.push(&status);
        params.push(&before);
        params.push(&limit);
        self.json(&sql, &params).await
    }

    /// The models calls in scope named, for a filter's choices.
    pub async fn models_seen(&self, scope: &Scope) -> Result<Value, DbError> {
        let sql = format!(
            "select coalesce(jsonb_agg(m order by m), '[]'::jsonb) from \
             (select distinct r.model as m from requests r where {IN_SCOPE} and r.model <> '') x"
        );
        self.json(&sql, &scope_params(scope).as_params()).await
    }

    /// Daily totals over a range of days, from the totals that outlive the call records.
    pub async fn daily(&self, scope: &Scope) -> Result<Value, DbError> {
        self.json(
            "select coalesce(jsonb_agg(to_jsonb(x) order by x.t), '[]'::jsonb) from ( \
               select (extract(epoch from d.day::timestamp at time zone 'utc') * 1000)::bigint as t, \
                 sum(d.requests)::bigint as requests, sum(d.errors)::bigint as errors, \
                 sum(d.prompt_tokens)::bigint as prompt_tokens, sum(d.completion_tokens)::bigint as completion_tokens, \
                 sum(d.cached_tokens)::bigint as cached_tokens, sum(d.memory_hit_tokens)::bigint as memory_hit_tokens, \
                 sum(d.pool_hit_tokens)::bigint as pool_hit_tokens, sum(d.drive_hit_tokens)::bigint as drive_hit_tokens \
               from usage_daily d \
               where d.day >= (to_timestamp($1::float8 / 1000) at time zone 'utc')::date \
                 and d.day <= (to_timestamp($2::float8 / 1000) at time zone 'utc')::date \
                 and ($3::bigint is null or d.user_id = $3) and ($4::bigint is null or d.token_id = $4) \
                 and ($5::text is null or d.model = $5) \
               group by d.day) x",
            &scope_params(scope).as_params(),
        )
        .await
    }

    /// The share of calls in the last `minutes` that failed with a server error, and how many
    /// calls that was.
    pub async fn recent_error_rate(&self, minutes: i64) -> Result<(f64, i64), DbError> {
        let row = self
            .client()
            .await?
            .query_one(
                "select count(*) filter (where status >= 500), count(*) from requests \
                 where ts > now() - make_interval(mins => $1::int)",
                &[&i32::try_from(minutes).unwrap_or(i32::MAX)],
            )
            .await?;
        let (failed, all): (i64, i64) = (row.get(0), row.get(1));
        Ok((
            if all == 0 {
                0.0
            } else {
                failed as f64 / all as f64
            },
            all,
        ))
    }

    // ---- readings ----

    /// Stores a reading in `pool_samples` or `cluster_samples`.
    pub async fn store_sample(&self, table: Samples, value: &Value) -> Result<(), DbError> {
        let sql = format!(
            "insert into {} (ts, {}) values (now(), $1) on conflict (ts) do nothing",
            table.table(),
            table.column()
        );
        self.client().await?.execute(&sql, &[value]).await?;
        Ok(())
    }

    /// The last reading of each bucket of `bucket_secs` in a range, oldest first: `t` is the bucket's start and `at`
    /// the moment the reading itself was taken.
    pub async fn samples(
        &self,
        table: Samples,
        from_ms: i64,
        to_ms: i64,
        bucket_secs: i64,
    ) -> Result<Value, DbError> {
        let sql = format!(
            "select coalesce(jsonb_agg(jsonb_build_object('t', x.t, 'at', x.at, 'v', x.v) order by x.t), '[]'::jsonb) from ( \
               select distinct on (b) b as t, (extract(epoch from ts) * 1000)::bigint as at, v from ( \
                 select (floor(extract(epoch from ts) / $3::float8) * $3::float8 * 1000)::bigint as b, ts, {} as v \
                 from {} where ts >= to_timestamp($1::float8 / 1000) and ts < to_timestamp($2::float8 / 1000)) s \
               order by b, ts desc) x",
            table.column(),
            table.table()
        );
        self.json(
            &sql,
            &[
                &(from_ms as f64),
                &(to_ms as f64),
                &(bucket_secs.max(1) as f64),
            ],
        )
        .await
    }

    // ---- audit ----

    /// Notes who did what.
    pub async fn audit(
        &self,
        user: Option<&User>,
        action: &str,
        target: &str,
        detail: &Value,
        ip: &str,
    ) -> Result<(), DbError> {
        self.client()
            .await?
            .execute(
                "insert into audit_log (user_id, user_name, action, target, detail, ip) values ($1, $2, $3, $4, $5, $6)",
                &[&user.map(|user| user.id), &user.map_or("", |user| user.name.as_str()), &action, &target, detail, &ip],
            )
            .await?;
        Ok(())
    }

    /// The audit log, newest first.
    pub async fn audit_log(&self, before: Option<i64>, limit: i64) -> Result<Value, DbError> {
        self.json(
            "select coalesce(jsonb_agg(to_jsonb(x) order by x.id desc), '[]'::jsonb) from ( \
               select id, (extract(epoch from ts) * 1000)::bigint as ts_ms, user_id, user_name, action, target, detail, ip \
               from audit_log where $1::bigint is null or id < $1 order by id desc limit $2) x",
            &[&before, &limit],
        )
        .await
    }

    // ---- alerts ----

    /// Raises an alert, or refreshes it when it is already open.
    pub async fn raise_alert(
        &self,
        kind: &str,
        subject: &str,
        severity: &str,
        message: &str,
    ) -> Result<(), DbError> {
        self.client()
            .await?
            .execute(
                "insert into alerts (kind, subject, severity, message) values ($1, $2, $3, $4) \
                 on conflict (kind, subject) where resolved_at is null \
                 do update set last_seen = now(), severity = excluded.severity, message = excluded.message",
                &[&kind, &subject, &severity, &message],
            )
            .await?;
        Ok(())
    }

    /// Closes an alert whose condition cleared. `subject` of `None` closes every one of the kind.
    pub async fn clear_alert(&self, kind: &str, subject: Option<&str>) -> Result<(), DbError> {
        self.client()
            .await?
            .execute(
                "update alerts set resolved_at = now() where kind = $1 and ($2::text is null or subject = $2) \
                 and resolved_at is null",
                &[&kind, &subject],
            )
            .await?;
        Ok(())
    }

    /// Closes the open alerts of a kind whose subject is not in `keep`.
    pub async fn clear_alerts_except(&self, kind: &str, keep: &[String]) -> Result<(), DbError> {
        self.client()
            .await?
            .execute(
                "update alerts set resolved_at = now() where kind = $1 and resolved_at is null \
                 and not (subject = any($2))",
                &[&kind, &keep],
            )
            .await?;
        Ok(())
    }

    /// Open alerts, and those closed in the last day.
    pub async fn alerts(&self) -> Result<Value, DbError> {
        self.json(
            "select coalesce(jsonb_agg(to_jsonb(x) order by x.resolved_ms nulls first, x.last_seen_ms desc), '[]'::jsonb) from ( \
               select id, kind, subject, severity, message, \
                 (extract(epoch from first_seen) * 1000)::bigint as first_seen_ms, \
                 (extract(epoch from last_seen) * 1000)::bigint as last_seen_ms, \
                 (extract(epoch from resolved_at) * 1000)::bigint as resolved_ms \
               from alerts where resolved_at is null or resolved_at > now() - interval '1 day') x",
            &[],
        )
        .await
    }

    /// Tokens that expire within `days`, for the expiry alert.
    pub async fn expiring_tokens(
        &self,
        days: i64,
    ) -> Result<Vec<(i64, String, String, i64)>, DbError> {
        let rows = self
            .client()
            .await?
            .query(
                "select t.id, t.name, u.name, (extract(epoch from t.expires_at) * 1000)::bigint \
                 from api_tokens t join users u on u.id = t.user_id \
                 where t.revoked_at is null and t.expires_at > now() \
                   and t.expires_at < now() + make_interval(days => $1::int)",
                &[&i32::try_from(days).unwrap_or(i32::MAX)],
            )
            .await?;
        Ok(rows
            .iter()
            .map(|row| (row.get(0), row.get(1), row.get(2), row.get(3)))
            .collect())
    }

    // ---- retention ----

    /// Deletes what is older than its retention and says how many rows went.
    pub async fn prune(
        &self,
        request_days: u64,
        sample_days: u64,
        audit_days: u64,
    ) -> Result<u64, DbError> {
        let client = self.client().await?;
        let days = |days: u64| i32::try_from(days).unwrap_or(i32::MAX);
        let mut gone = 0;
        for (sql, age) in [
            (
                "delete from requests where ts < now() - make_interval(days => $1::int)",
                request_days,
            ),
            (
                "delete from pool_samples where ts < now() - make_interval(days => $1::int)",
                sample_days,
            ),
            (
                "delete from cluster_samples where ts < now() - make_interval(days => $1::int)",
                sample_days,
            ),
            (
                "delete from audit_log where ts < now() - make_interval(days => $1::int)",
                audit_days,
            ),
            (
                "delete from alerts where resolved_at < now() - make_interval(days => $1::int)",
                sample_days,
            ),
        ] {
            gone += client.execute(sql, &[&days(age)]).await?;
        }
        gone += client
            .execute("delete from sessions where expires_at < now()", &[])
            .await?;
        Ok(gone)
    }
}

/// What [`Db::top`] ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Top {
    /// API tokens.
    Token,
    /// Users.
    User,
    /// Models.
    Model,
}

/// Which readings table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Samples {
    /// The KV pool's counters.
    Pool,
    /// The serving group.
    Cluster,
}

impl Samples {
    const fn table(self) -> &'static str {
        match self {
            Self::Pool => "pool_samples",
            Self::Cluster => "cluster_samples",
        }
    }

    const fn column(self) -> &'static str {
        match self {
            Self::Pool => "stat",
            Self::Cluster => "data",
        }
    }
}

/// A scope's five parameters, held so a query can borrow them.
struct ScopeParams {
    from: f64,
    to: f64,
    user: Option<i64>,
    token: Option<i64>,
    model: Option<String>,
}

impl ScopeParams {
    fn as_params(&self) -> Vec<&(dyn ToSql + Sync)> {
        vec![&self.from, &self.to, &self.user, &self.token, &self.model]
    }
}

fn scope_params(scope: &Scope) -> ScopeParams {
    ScopeParams {
        from: scope.from_ms as f64,
        to: scope.to_ms as f64,
        user: scope.user_id,
        token: scope.token_id,
        model: scope.model.clone(),
    }
}
