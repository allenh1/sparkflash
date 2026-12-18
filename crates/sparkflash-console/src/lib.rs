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

//! The Sparkflash console: the web interface, the token gateway in front of the serving node,
//! and the usage records behind both.
//!
//! One process, two listeners. The console listener serves the web interface and its JSON API
//! ([`api`]). The gateway listener ([`gateway`]) is what API clients call: it checks the
//! caller's token, forwards the call to the serving node with the node's own key, and writes
//! one record of it (tokens, cache hits, timings) to Postgres ([`db`]). A background reader
//! ([`sampler`]) keeps readings of the serving node, the lead's agent and the KV pool, raises
//! alerts from them, and prunes old rows.

pub mod api;
pub mod config;
pub mod db;
pub mod gateway;
pub mod remote;
pub mod sampler;
pub mod state;
pub mod tokens;
pub mod usage;

use config::{ConfigError, ConsoleConfig};
use db::{Db, NewToken};
use state::App;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Why the console did not start or stopped.
#[derive(Debug)]
pub enum RunError {
    /// The configuration or a file beside it.
    Config(ConfigError),
    /// The database.
    Db(db::DbError),
    /// A listener or a file.
    Io(String),
}

impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Config(error) => write!(f, "{error}"),
            Self::Db(error) => write!(f, "{error}"),
            Self::Io(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for RunError {}

impl From<ConfigError> for RunError {
    fn from(error: ConfigError) -> Self {
        Self::Config(error)
    }
}

impl From<db::DbError> for RunError {
    fn from(error: db::DbError) -> Self {
        Self::Db(error)
    }
}

/// Writes a secret where only its owner reads it, replacing what was there.
fn write_private(path: &Path, secret: &str) -> Result<(), RunError> {
    use std::io::Write;
    let _ = std::fs::remove_file(path);
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options
        .open(path)
        .map_err(|error| RunError::Io(format!("{} cannot be written: {error}", path.display())))?;
    writeln!(file, "{secret}")
        .map_err(|error| RunError::Io(format!("{} cannot be written: {error}", path.display())))
}

/// Mints a sign-in token for `user_id` and leaves it in the bootstrap file. Returns the file.
async fn leave_token(
    db: &Db,
    config: &ConsoleConfig,
    config_path: &Path,
    user_id: i64,
    name: &str,
) -> Result<PathBuf, RunError> {
    let file = ConsoleConfig::beside(config_path, &config.console.bootstrap_token_file);
    let secret = tokens::mint();
    // Written before it is stored: a token nobody can read is a token nobody can revoke by sight.
    write_private(&file, &secret)?;
    let new = NewToken {
        user_id,
        name: name.to_owned(),
        scope: "full".to_owned(),
        note: "Made by the console itself. Sign in with it, make your own token, then revoke this one.".to_owned(),
        ..NewToken::default()
    };
    db.create_token(&new, &tokens::digest(&secret), &tokens::shown(&secret))
        .await?;
    Ok(file)
}

/// Makes the first administrator when the database has no user at all, and leaves their token
/// in the bootstrap file. Returns the file when it did.
pub async fn bootstrap(
    db: &Db,
    config: &ConsoleConfig,
    config_path: &Path,
) -> Result<Option<PathBuf>, RunError> {
    let (users, _) = db.user_counts().await?;
    if users > 0 {
        return Ok(None);
    }
    let admin = db
        .create_user(
            "admin",
            "",
            "admin",
            "The first administrator, made when the console first started.",
        )
        .await?;
    let file = leave_token(db, config, config_path, admin.id, "first sign-in").await?;
    db.audit(None, "bootstrap", "admin", &serde_json::json!({}), "")
        .await?;
    Ok(Some(file))
}

/// Leaves a new sign-in token for an administrator who lost theirs. Run on the console's own
/// machine by whoever can read its configuration.
pub async fn recover(
    db: &Db,
    config: &ConsoleConfig,
    config_path: &Path,
    user: &str,
) -> Result<PathBuf, RunError> {
    let users = db.users().await?;
    let found = users
        .as_array()
        .into_iter()
        .flatten()
        .find(|row| row["name"] == user)
        .ok_or_else(|| RunError::Io(format!("there is no user named {user:?}")))?;
    if found["role"] != "admin" || found["disabled"] == true {
        return Err(RunError::Io(format!(
            "{user:?} is not an administrator who can sign in"
        )));
    }
    let id = found["id"]
        .as_i64()
        .ok_or_else(|| RunError::Io("the user has no id".to_owned()))?;
    let file = leave_token(db, config, config_path, id, "recovery").await?;
    db.audit(None, "recover", user, &serde_json::json!({}), "")
        .await?;
    Ok(file)
}

/// The listeners a running console holds.
pub struct Running {
    /// The shared state.
    pub app: Arc<App>,
    /// Where the web interface answers.
    pub console: SocketAddr,
    /// Where the gateway answers, when it is on.
    pub gateway: Option<SocketAddr>,
    tasks: Vec<tokio::task::JoinHandle<()>>,
}

impl Running {
    /// Runs until a listener ends, which none does on its own.
    pub async fn wait(self) {
        let _ = futures::future::select_all(self.tasks).await;
    }
}

async fn listen(what: &str, bind: &str) -> Result<tokio::net::TcpListener, RunError> {
    tokio::net::TcpListener::bind(bind)
        .await
        .map_err(|error| RunError::Io(format!("the {what} cannot listen on {bind}: {error}")))
}

/// Opens the database, brings its schema up to date, and starts the listeners and the
/// background work.
pub async fn start(config: ConsoleConfig, config_path: &Path) -> Result<Running, RunError> {
    config.validate()?;
    let db = Db::open(&config.database, config_path)?;
    let applied = db.migrate().await?;
    if !applied.is_empty() {
        tracing::info!("database schema brought up to date: migrations {applied:?}");
    }
    if let Some(file) = bootstrap(&db, &config, config_path).await? {
        tracing::warn!(
            "the database had no user: made the administrator \"admin\"; their sign-in token is in {}",
            file.display()
        );
    }
    let console = listen("console", &config.console.bind).await?;
    let gateway = if config.gateway.enabled {
        Some(listen("gateway", &config.gateway.bind).await?)
    } else {
        None
    };
    let io = |error: std::io::Error| RunError::Io(error.to_string());
    let console_addr = console.local_addr().map_err(io)?;
    let gateway_addr = gateway
        .as_ref()
        .map(tokio::net::TcpListener::local_addr)
        .transpose()
        .map_err(io)?;
    let (app, records) = App::new(config, config_path, db);
    for problem in &app.secrets().problems {
        tracing::warn!("{problem}");
    }
    let mut tasks = vec![
        tokio::spawn(Arc::clone(&app).write_records(records)),
        tokio::spawn(sampler::run(Arc::clone(&app))),
    ];
    let router = api::router(Arc::clone(&app));
    tasks.push(tokio::spawn(async move {
        if let Err(error) = axum::serve(
            console,
            router.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await
        {
            tracing::error!("the console listener stopped: {error}");
        }
    }));
    if let Some(listener) = gateway {
        let router = gateway::router(Arc::clone(&app));
        tasks.push(tokio::spawn(async move {
            if let Err(error) = axum::serve(
                listener,
                router.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await
            {
                tracing::error!("the gateway listener stopped: {error}");
            }
        }));
    }
    Ok(Running {
        app,
        console: console_addr,
        gateway: gateway_addr,
        tasks,
    })
}
