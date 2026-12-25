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

//! The console's own configuration file and the schema its settings page is drawn from.
//!
//! Secrets are never values here. The database password, the key the gateway presents to the
//! serving node, the lead agent's secret and the pool's secret are each a path to a file the
//! console reads when it needs the value, so the file this module writes can be read by anyone
//! who may open the settings page.

use serde::{Deserialize, Serialize};
use sparkflash_settings::{Applies, Cond, Fact, Kind, Schema, Section, Setting};
use std::path::{Path, PathBuf};

/// A refused configuration: which value, and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError(pub String);

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConfigError {}

/// The web interface's listener and sign-in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ConsoleSection {
    /// The address the web interface listens on.
    pub bind: String,
    /// Host names the interface answers to besides an IP address and `localhost`.
    pub allowed_hosts: Vec<String>,
    /// How long a browser stays signed in.
    pub session_hours: u64,
    /// Mark the sign-in cookie `Secure`, for a console reached over HTTPS.
    pub secure_cookies: bool,
    /// Where the first administrator's token is written when the database has no user.
    pub bootstrap_token_file: String,
}

impl Default for ConsoleSection {
    fn default() -> Self {
        Self {
            bind: "0.0.0.0:8790".to_owned(),
            allowed_hosts: Vec::new(),
            session_hours: 12,
            secure_cookies: false,
            bootstrap_token_file: "bootstrap-token".to_owned(),
        }
    }
}

/// The metering gateway in front of the serving node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GatewaySection {
    /// Answer API calls at all.
    pub enabled: bool,
    /// The address clients call.
    pub bind: String,
    /// The serving node's base URL.
    pub upstream: String,
    /// A file holding the key the serving node expects (`SPARKFLASH_SERVE_API_KEY`).
    pub upstream_key_file: String,
    /// The largest request body accepted, in MiB.
    pub max_body_mb: u64,
    /// How long to wait for the serving node to accept a connection.
    pub connect_timeout_secs: u64,
    /// How long one call may run before the gateway gives up on it.
    pub request_timeout_secs: u64,
    /// Ask the serving node for a streamed call's token counts when the client did not.
    pub meter_streams: bool,
    /// Record the caller's address with each call.
    pub record_client_ip: bool,
    /// Record calls that carried no valid token.
    pub record_refused: bool,
}

impl Default for GatewaySection {
    fn default() -> Self {
        Self {
            enabled: true,
            bind: "0.0.0.0:8000".to_owned(),
            upstream: "http://127.0.0.1:8001".to_owned(),
            upstream_key_file: String::new(),
            max_body_mb: 64,
            connect_timeout_secs: 5,
            request_timeout_secs: 3600,
            meter_streams: true,
            record_client_ip: true,
            record_refused: true,
        }
    }
}

/// The Postgres database.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DatabaseSection {
    /// The server's host name or address.
    pub host: String,
    /// The server's port.
    pub port: u16,
    /// The database name.
    pub name: String,
    /// The role to connect as.
    pub user: String,
    /// A file holding that role's password; empty connects without one.
    pub password_file: String,
    /// The most connections held open.
    pub pool_size: usize,
}

impl Default for DatabaseSection {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_owned(),
            port: 5432,
            name: "sparkflash".to_owned(),
            user: "sparkflash".to_owned(),
            password_file: String::new(),
            pool_size: 8,
        }
    }
}

/// The agent on the lead node that launches, stops and inspects the serving group.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AgentSection {
    /// The agent's base URL; empty runs the console without cluster control.
    pub url: String,
    /// A file holding the secret the agent expects.
    pub secret_file: String,
    /// How long one call to the agent may take.
    pub timeout_secs: u64,
}

impl Default for AgentSection {
    fn default() -> Self {
        Self {
            url: String::new(),
            secret_file: String::new(),
            timeout_secs: 60,
        }
    }
}

/// The KV pool daemon whose counters the console records.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PoolSection {
    /// The daemon's address; empty records nothing about the pool.
    pub addr: String,
    /// A file holding the pool's shared secret, when it asks for one.
    pub secret_file: String,
    /// Seconds between two readings.
    pub sample_interval_secs: u64,
}

impl Default for PoolSection {
    fn default() -> Self {
        Self {
            addr: "127.0.0.1:7424".to_owned(),
            secret_file: String::new(),
            sample_interval_secs: 15,
        }
    }
}

/// What is recorded and for how long.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TelemetrySection {
    /// Seconds between two readings of the serving group.
    pub cluster_sample_interval_secs: u64,
    /// Days a call's own row is kept. Daily totals are kept for good.
    pub request_retention_days: u64,
    /// Days pool and cluster readings are kept.
    pub sample_retention_days: u64,
    /// Days the audit log is kept.
    pub audit_retention_days: u64,
}

impl Default for TelemetrySection {
    fn default() -> Self {
        Self {
            cluster_sample_interval_secs: 15,
            request_retention_days: 90,
            sample_retention_days: 30,
            audit_retention_days: 365,
        }
    }
}

/// What a new token starts with.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LimitsSection {
    /// The most live tokens one user may hold.
    pub max_tokens_per_user: u64,
    /// A new token's calls a minute; 0 is no limit.
    pub default_rpm: u64,
    /// A new token's tokens a day; 0 is no limit.
    pub default_daily_tokens: u64,
    /// Days until a new token expires; 0 is never.
    pub default_expiry_days: u64,
    /// Let a member make and revoke their own tokens.
    pub members_manage_tokens: bool,
}

impl Default for LimitsSection {
    fn default() -> Self {
        Self {
            max_tokens_per_user: 20,
            default_rpm: 0,
            default_daily_tokens: 0,
            default_expiry_days: 0,
            members_manage_tokens: true,
        }
    }
}

/// When the console raises an alert.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AlertsSection {
    /// Watch for problems at all.
    pub enabled: bool,
    /// The share of failed calls, in percent, that raises an alert.
    pub error_rate_percent: u64,
    /// The minutes that share is measured over.
    pub error_rate_window_mins: u64,
    /// Days before a token's expiry that its owner is warned.
    pub expiry_warning_days: u64,
    /// The share of the pool's drive budget in use, in percent, that raises an alert.
    pub pool_full_percent: u64,
}

impl Default for AlertsSection {
    fn default() -> Self {
        Self {
            enabled: true,
            error_rate_percent: 20,
            error_rate_window_mins: 10,
            expiry_warning_days: 7,
            pool_full_percent: 95,
        }
    }
}

/// The whole file.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ConsoleConfig {
    /// The web interface.
    pub console: ConsoleSection,
    /// The metering gateway.
    pub gateway: GatewaySection,
    /// The database.
    pub database: DatabaseSection,
    /// The lead node's agent.
    pub agent: AgentSection,
    /// The KV pool.
    pub pool: PoolSection,
    /// Recording and retention.
    pub telemetry: TelemetrySection,
    /// New tokens' defaults.
    pub limits: LimitsSection,
    /// Alerts.
    pub alerts: AlertsSection,
}

fn socket(name: &str, value: &str) -> Result<(), ConfigError> {
    value
        .parse::<std::net::SocketAddr>()
        .map(|_| ())
        .map_err(|_| {
            ConfigError(format!(
                "{name} = {value:?} is not an address and port, e.g. 0.0.0.0:8790"
            ))
        })
}

fn base_url(name: &str, value: &str) -> Result<(), ConfigError> {
    let rest = value
        .strip_prefix("http://")
        .ok_or_else(|| ConfigError(format!("{name} = {value:?} must start with http://")))?;
    if rest.is_empty() || rest.contains(['?', '#']) || rest.trim_end_matches('/').contains('/') {
        return Err(ConfigError(format!(
            "{name} = {value:?} must be a host and port with no path, e.g. http://node0:8000"
        )));
    }
    Ok(())
}

fn at_least(name: &str, value: u64, least: u64) -> Result<(), ConfigError> {
    if value < least {
        return Err(ConfigError(format!(
            "{name} = {value} must be at least {least}"
        )));
    }
    Ok(())
}

impl ConsoleConfig {
    /// Reads and checks the file at `path`.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let text = std::fs::read_to_string(path)
            .map_err(|error| ConfigError(format!("cannot read {}: {error}", path.display())))?;
        let config: Self = toml::from_str(&text)
            .map_err(|error| ConfigError(format!("{}: {error}", path.display())))?;
        config.validate()?;
        Ok(config)
    }

    /// Writes the file at `path` whole, so a reader never sees half of it.
    pub fn save(&self, path: &Path) -> Result<(), ConfigError> {
        self.validate()?;
        let text = toml::to_string_pretty(self)
            .map_err(|error| ConfigError(format!("cannot write the configuration: {error}")))?;
        let temporary = path.with_extension("toml.new");
        std::fs::write(&temporary, text)
            .and_then(|()| std::fs::rename(&temporary, path))
            .map_err(|error| ConfigError(format!("cannot write {}: {error}", path.display())))
    }

    /// Refuses a value the console could not run with, by name.
    pub fn validate(&self) -> Result<(), ConfigError> {
        socket("console.bind", &self.console.bind)?;
        at_least("console.session_hours", self.console.session_hours, 1)?;
        if self.console.bootstrap_token_file.trim().is_empty() {
            return Err(ConfigError(
                "console.bootstrap_token_file must name a file".to_owned(),
            ));
        }
        if self.gateway.enabled {
            socket("gateway.bind", &self.gateway.bind)?;
            base_url("gateway.upstream", &self.gateway.upstream)?;
            at_least("gateway.max_body_mb", self.gateway.max_body_mb, 1)?;
            at_least(
                "gateway.connect_timeout_secs",
                self.gateway.connect_timeout_secs,
                1,
            )?;
            at_least(
                "gateway.request_timeout_secs",
                self.gateway.request_timeout_secs,
                1,
            )?;
            if self.gateway.bind == self.console.bind {
                return Err(ConfigError(
                    "gateway.bind and console.bind must be two addresses: API calls and the \
                     web interface do not share a port"
                        .to_owned(),
                ));
            }
        }
        if self.database.host.trim().is_empty()
            || self.database.name.trim().is_empty()
            || self.database.user.trim().is_empty()
        {
            return Err(ConfigError(
                "database.host, database.name and database.user must be set".to_owned(),
            ));
        }
        if self.database.pool_size == 0 || self.database.pool_size > 64 {
            return Err(ConfigError(
                "database.pool_size must be between 1 and 64".to_owned(),
            ));
        }
        if !self.agent.url.is_empty() {
            base_url("agent.url", &self.agent.url)?;
            at_least("agent.timeout_secs", self.agent.timeout_secs, 1)?;
            if self.agent.secret_file.trim().is_empty() {
                return Err(ConfigError(
                    "agent.secret_file must be set with agent.url: the lead's agent can launch \
                     and stop the cluster and is not called without its secret"
                        .to_owned(),
                ));
            }
        }
        if !self.pool.addr.is_empty() {
            at_least(
                "pool.sample_interval_secs",
                self.pool.sample_interval_secs,
                1,
            )?;
        }
        at_least(
            "telemetry.cluster_sample_interval_secs",
            self.telemetry.cluster_sample_interval_secs,
            1,
        )?;
        at_least(
            "telemetry.request_retention_days",
            self.telemetry.request_retention_days,
            1,
        )?;
        at_least(
            "telemetry.sample_retention_days",
            self.telemetry.sample_retention_days,
            1,
        )?;
        at_least(
            "telemetry.audit_retention_days",
            self.telemetry.audit_retention_days,
            1,
        )?;
        at_least(
            "limits.max_tokens_per_user",
            self.limits.max_tokens_per_user,
            1,
        )?;
        for (name, value) in [
            ("alerts.error_rate_percent", self.alerts.error_rate_percent),
            ("alerts.pool_full_percent", self.alerts.pool_full_percent),
        ] {
            if !(1..=100).contains(&value) {
                return Err(ConfigError(format!(
                    "{name} = {value} must be a percentage, 1 to 100"
                )));
            }
        }
        at_least(
            "alerts.error_rate_window_mins",
            self.alerts.error_rate_window_mins,
            1,
        )?;
        Ok(())
    }

    /// A path in the file, resolved beside the file when it is relative.
    #[must_use]
    pub fn beside(config_path: &Path, value: &str) -> PathBuf {
        let path = Path::new(value);
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            config_path.parent().unwrap_or(Path::new(".")).join(path)
        }
    }
}

/// Reads a secret file: its text without the surrounding white space. An empty file is refused,
/// since an empty secret would be presented as if it were one, and so is a file other accounts
/// can read. The lead reads its own secret files by the same rule.
pub fn read_secret(path: &Path) -> Result<String, ConfigError> {
    sparkflash_settings::read_secret_file(path).map_err(ConfigError)
}

const SECTIONS: &[Section] = &[
    Section {
        id: "console",
        title: "Web interface",
        blurb: "Where this console listens and how long a sign-in lasts.",
    },
    Section {
        id: "gateway",
        title: "API gateway",
        blurb: "The address clients call. It checks each token, forwards the call to the serving node and records what it used.",
    },
    Section {
        id: "limits",
        title: "Token defaults",
        blurb: "What a new API token starts with. Each token can be changed afterwards.",
    },
    Section {
        id: "telemetry",
        title: "Telemetry",
        blurb: "How often the cluster is read and how long records are kept.",
    },
    Section {
        id: "alerts",
        title: "Alerts",
        blurb: "What the console warns about on the overview.",
    },
    Section {
        id: "pool",
        title: "KV pool",
        blurb: "The cache daemon whose hit counters the console records.",
    },
    Section {
        id: "agent",
        title: "Lead agent",
        blurb: "The process on the lead node that launches, stops and inspects the serving group for this console.",
    },
    Section {
        id: "database",
        title: "Database",
        blurb: "The Postgres database that holds users, tokens and every record.",
    },
];

const GATEWAY_ON: &[Cond] = &[Cond::On {
    path: "gateway.enabled",
}];
const AGENT_ON: &[Cond] = &[Cond::On { path: "agent.url" }];
const POOL_ON: &[Cond] = &[Cond::On { path: "pool.addr" }];
const ALERTS_ON: &[Cond] = &[Cond::On {
    path: "alerts.enabled",
}];
const ALERTS_POOL: &[Cond] = &[
    Cond::On {
        path: "alerts.enabled",
    },
    Cond::On { path: "pool.addr" },
];

// One argument a field: a table row reads better than a builder chain here.
#[allow(clippy::too_many_arguments)]
const fn setting(
    path: &'static str,
    section: &'static str,
    label: &'static str,
    kind: Kind,
    applies: Applies,
    when: &'static [Cond],
    help: &'static str,
    advice: &'static str,
) -> Setting {
    Setting {
        path,
        section,
        label,
        kind,
        help,
        advice,
        when,
        applies,
        optional: false,
        variable: None,
    }
}

const fn whole(min: i64, max: Option<i64>, unit: &'static str) -> Kind {
    Kind::Integer {
        min: Some(min),
        max,
        unit,
    }
}

const SETTINGS: &[Setting] = &[
    setting(
        "console.bind",
        "console",
        "Listen address",
        Kind::Text {
            placeholder: "0.0.0.0:8790",
        },
        Applies::Restart,
        &[],
        "The address and port this web interface listens on. 0.0.0.0 answers on every network interface of the machine.",
        "Keep 0.0.0.0:8790 unless another program holds the port or the console should answer on one interface only.",
    ),
    setting(
        "console.allowed_hosts",
        "console",
        "Extra host names",
        Kind::List { item: "host name" },
        Applies::Live,
        &[],
        "Names the console answers to besides an IP address and localhost. A request whose Host header is any other name is refused, which stops a web page from pointing its own name at this console.",
        "Leave empty when you open the console by IP address. Add the name you type in the address bar if you reach it through DNS or a reverse proxy.",
    ),
    setting(
        "console.session_hours",
        "console",
        "Sign-in length",
        whole(1, Some(720), "hours"),
        Applies::Live,
        &[],
        "How long a browser stays signed in after you paste a token. When it runs out you sign in again; the token itself is not affected.",
        "12 hours covers a working day. Use a shorter time on a shared computer.",
    ),
    setting(
        "console.secure_cookies",
        "console",
        "HTTPS-only cookie",
        Kind::Toggle,
        Applies::Live,
        &[],
        "Marks the sign-in cookie Secure, so a browser sends it only over HTTPS. Over plain HTTP a browser then drops the cookie and nobody can sign in.",
        "Turn on only when the console is reached through an HTTPS proxy. Leave off on a plain HTTP network address.",
    ),
    setting(
        "console.bootstrap_token_file",
        "console",
        "First-run token file",
        Kind::Path {
            placeholder: "bootstrap-token",
        },
        Applies::Restart,
        &[],
        "When the database has no user, the console creates an administrator and writes that user's token to this file, readable by the console's account only. A relative path is beside the configuration file.",
        "Leave the default. Sign in with the token once, create your own, then revoke the first one and delete the file.",
    ),
    setting(
        "gateway.enabled",
        "gateway",
        "Serve API calls",
        Kind::Toggle,
        Applies::Restart,
        &[],
        "Runs the gateway: the address clients call with an API token. Off, this console still shows records and manages tokens, but nothing checks those tokens and no usage is recorded.",
        "Keep on. Turn off only for a console that is used to look at records while another gateway serves clients.",
    ),
    setting(
        "gateway.bind",
        "gateway",
        "Client address",
        Kind::Text {
            placeholder: "0.0.0.0:8000",
        },
        Applies::Restart,
        GATEWAY_ON,
        "The address and port clients send API calls to. It must differ from the web interface's address.",
        "Use port 8000 so existing clients only change the host name.",
    ),
    setting(
        "gateway.upstream",
        "gateway",
        "Serving node",
        Kind::Text {
            placeholder: "http://node0:8000",
        },
        Applies::Live,
        GATEWAY_ON,
        "The base URL of rank 0's HTTP server, where checked calls are forwarded. Plain HTTP on the cluster network, host and port only.",
        "Point it at the lead node's serving port. Change it only when the serving node or its port moves.",
    ),
    setting(
        "gateway.upstream_key_file",
        "gateway",
        "Serving key file",
        Kind::Path {
            placeholder: "/etc/sparkflash/serve.key",
        },
        Applies::Live,
        GATEWAY_ON,
        "A file holding the key the serving node was launched with (SPARKFLASH_SERVE_API_KEY). The gateway presents it on every forwarded call, so the serving node accepts the gateway and refuses a client that calls it directly.",
        "Set it, and launch the serving node with the same key. Empty leaves the serving node open to anyone who can reach it, which bypasses every token.",
    ),
    setting(
        "gateway.max_body_mb",
        "gateway",
        "Largest request",
        whole(1, Some(1024), "MiB"),
        Applies::Live,
        GATEWAY_ON,
        "The largest request body the gateway reads. A longer one is refused with 413 before it reaches the serving node. A million-token prompt is about 4 MiB of text; images are larger.",
        "64 MiB fits long prompts with images. Lower it only to protect a gateway machine with little memory.",
    ),
    setting(
        "gateway.connect_timeout_secs",
        "gateway",
        "Connect timeout",
        whole(1, Some(120), "seconds"),
        Applies::Restart,
        GATEWAY_ON,
        "How long the gateway waits for the serving node to accept a connection before it answers 502.",
        "5 seconds. A serving node on the same network answers in milliseconds; longer only hides an outage.",
    ),
    setting(
        "gateway.request_timeout_secs",
        "gateway",
        "Longest call",
        whole(1, Some(86_400), "seconds"),
        Applies::Live,
        GATEWAY_ON,
        "How long one call may run, from its first byte to its last, before the gateway ends it with 504. A streamed call counts until its stream closes.",
        "3600 seconds allows a full-length reply to a very long prompt. Lower it if abandoned calls hold lanes.",
    ),
    setting(
        "gateway.meter_streams",
        "gateway",
        "Meter streamed calls",
        Kind::Toggle,
        Applies::Live,
        GATEWAY_ON,
        "A streamed chat call reports its token counts only when the client asks (stream_options.include_usage). On, the gateway asks for every stream and removes the extra chunk again for clients that did not ask, so they see what they would have seen.",
        "Keep on. Off, streamed calls from clients that do not ask are recorded with unknown token counts and escape token budgets.",
    ),
    setting(
        "gateway.record_client_ip",
        "gateway",
        "Record caller address",
        Kind::Toggle,
        Applies::Live,
        GATEWAY_ON,
        "Stores the network address each call came from, in the call's record and as a token's last-used address.",
        "Keep on: it is how a leaked token is noticed. Turn off only if addresses must not be stored.",
    ),
    setting(
        "gateway.record_refused",
        "gateway",
        "Record refused calls",
        Kind::Toggle,
        Applies::Live,
        GATEWAY_ON,
        "Stores calls that carried no token or an unknown one, at most sixty a minute. They appear in Requests with status 401.",
        "Keep on to see misconfigured clients and probing. Turn off if a noisy scanner on the network fills the list.",
    ),
    setting(
        "limits.members_manage_tokens",
        "limits",
        "Members make their own tokens",
        Kind::Toggle,
        Applies::Live,
        &[],
        "Lets a signed-in member create, rename and revoke tokens for their own user. Off, only an administrator hands out tokens.",
        "Keep on for a team that manages its own keys. Turn off when every token must be issued by an administrator.",
    ),
    setting(
        "limits.max_tokens_per_user",
        "limits",
        "Tokens a user",
        whole(1, Some(1000), "tokens"),
        Applies::Live,
        &[],
        "The most tokens one user may hold that are neither revoked nor expired. Making one more is refused until another is revoked.",
        "20 is room for one token an application. Raise it for a service account that issues many.",
    ),
    setting(
        "limits.default_rpm",
        "limits",
        "Calls a minute",
        whole(0, None, "calls/min"),
        Applies::Live,
        &[],
        "The rate limit a new token starts with. A token over its limit is answered 429 until the minute passes. 0 is no limit.",
        "Leave 0 on a private cluster. Set a limit when one client could crowd out the others.",
    ),
    setting(
        "limits.default_daily_tokens",
        "limits",
        "Tokens a day",
        whole(0, None, "tokens"),
        Applies::Live,
        &[],
        "The daily budget a new token starts with, counting prompt and reply tokens together, by UTC day. A token over budget is answered 429 until the next day. 0 is no budget.",
        "Leave 0 unless usage has to be shared out between users.",
    ),
    setting(
        "limits.default_expiry_days",
        "limits",
        "Expiry",
        whole(0, Some(3650), "days"),
        Applies::Live,
        &[],
        "How long a new token works before it expires. An expired token is refused like a revoked one. 0 never expires.",
        "90 days is a reasonable rotation for tokens held by people. 0 suits a token built into a service you control.",
    ),
    setting(
        "telemetry.cluster_sample_interval_secs",
        "telemetry",
        "Cluster reading interval",
        whole(1, Some(3600), "seconds"),
        Applies::Live,
        &[],
        "Seconds between two readings of the serving node's health and counters. Each reading is one small row in the database and one point on the cluster charts.",
        "15 seconds. Shorter gives finer charts for more rows; the reading itself costs the serving node almost nothing.",
    ),
    setting(
        "telemetry.request_retention_days",
        "telemetry",
        "Keep call records",
        whole(1, Some(3650), "days"),
        Applies::Live,
        &[],
        "Days each call's own record is kept before it is deleted. Daily totals for every token and model are kept for good, so long-range charts survive the pruning.",
        "90 days. A busy cluster writes about 300 bytes a call.",
    ),
    setting(
        "telemetry.sample_retention_days",
        "telemetry",
        "Keep cluster readings",
        whole(1, Some(3650), "days"),
        Applies::Live,
        &[],
        "Days the interval readings of the cluster and the KV pool are kept.",
        "30 days is enough to compare this week with last month.",
    ),
    setting(
        "telemetry.audit_retention_days",
        "telemetry",
        "Keep audit log",
        whole(1, Some(3650), "days"),
        Applies::Live,
        &[],
        "Days the record of who changed what in this console is kept: sign-ins, tokens made and revoked, settings changed, launches and stops.",
        "365 days. The log is small and it is the only record of who did what.",
    ),
    setting(
        "alerts.enabled",
        "alerts",
        "Watch for problems",
        Kind::Toggle,
        Applies::Live,
        &[],
        "Checks on every reading whether the serving node, the lead agent, the pool or the database stopped answering, whether calls are failing, and whether a token is about to expire, and shows what it finds on the overview.",
        "Keep on. It costs nothing measurable and is the first place an outage shows.",
    ),
    setting(
        "alerts.error_rate_percent",
        "alerts",
        "Failed-call threshold",
        whole(1, Some(100), "%"),
        Applies::Live,
        ALERTS_ON,
        "The share of calls answered with a server error (5xx) that raises an alert, measured over the window below. Refusals such as a bad token or a rate limit do not count.",
        "20%. Lower it if any failed call matters to you.",
    ),
    setting(
        "alerts.error_rate_window_mins",
        "alerts",
        "Failed-call window",
        whole(1, Some(1440), "minutes"),
        Applies::Live,
        ALERTS_ON,
        "The minutes the failed-call share is measured over. The alert clears once a whole window passes below the threshold.",
        "10 minutes: long enough to ignore one bad call, short enough to notice an outage.",
    ),
    setting(
        "alerts.expiry_warning_days",
        "alerts",
        "Token expiry warning",
        whole(0, Some(365), "days"),
        Applies::Live,
        ALERTS_ON,
        "How many days before a token expires the console starts warning about it. 0 gives no warning.",
        "7 days gives the token's owner a week to replace it.",
    ),
    setting(
        "alerts.pool_full_percent",
        "alerts",
        "Pool nearly full",
        whole(1, Some(100), "%"),
        Applies::Live,
        ALERTS_POOL,
        "The share of the pool's drive budget in use that raises an alert. A full pool keeps working by evicting its oldest pages, so this warns of lost cache hits, not of failure.",
        "95%. A pool that sits at its budget and evicts often needs a larger budget.",
    ),
    setting(
        "pool.addr",
        "pool",
        "Pool address",
        Kind::Text {
            placeholder: "127.0.0.1:7424",
        },
        Applies::Live,
        &[],
        "The address of the KV pool daemon. The console reads its counters (pages held, hits from memory and from the drive, evictions) and never reads or writes a page. Empty records nothing about the pool.",
        "On the pool's own machine use 127.0.0.1:7424.",
    ),
    setting(
        "pool.secret_file",
        "pool",
        "Pool secret file",
        Kind::Path {
            placeholder: "/etc/sparkflash/kvpd.secret",
        },
        Applies::Live,
        POOL_ON,
        "A file holding the pool's shared secret. A pool that listens beyond its own machine asks every connection to prove it knows the secret, the console's included.",
        "Name the same file the pool daemon reads (secret_file in kvpd.toml). Leave empty only for a pool that has no secret.",
    ),
    setting(
        "pool.sample_interval_secs",
        "pool",
        "Pool reading interval",
        whole(1, Some(3600), "seconds"),
        Applies::Live,
        POOL_ON,
        "Seconds between two readings of the pool's counters. Each is one row in the database and one point on the cache charts.",
        "15 seconds, the same as the cluster's.",
    ),
    setting(
        "agent.url",
        "agent",
        "Agent address",
        Kind::Text {
            placeholder: "http://node0:8790",
        },
        Applies::Live,
        &[],
        "The base URL of the lead node's agent (sparkflash --web with an agent secret). Through it the console launches and stops the serving group, downloads and converts models and edits the cluster's settings. Empty hides everything that needs the cluster.",
        "Set it to the lead node. Without it the console still checks tokens and records usage.",
    ),
    setting(
        "agent.secret_file",
        "agent",
        "Agent secret file",
        Kind::Path {
            placeholder: "/etc/sparkflash/agent.secret",
        },
        Applies::Live,
        AGENT_ON,
        "A file holding the secret the agent expects on every call (web.agent_secret_file on the lead). The agent can run commands on every node, so it answers nobody without it.",
        "Create one long random secret, put the same file on the lead and here, readable by the two service accounts only.",
    ),
    setting(
        "agent.timeout_secs",
        "agent",
        "Agent timeout",
        whole(1, Some(3600), "seconds"),
        Applies::Live,
        AGENT_ON,
        "How long one call to the agent may take. Long work such as a download runs as a job on the lead and is polled, so no single call waits for it; a model listing can still take a while on a cold cache.",
        "60 seconds. Raise it if the model list times out on a large hub cache.",
    ),
    setting(
        "database.host",
        "database",
        "Host",
        Kind::Text {
            placeholder: "127.0.0.1",
        },
        Applies::Restart,
        &[],
        "The Postgres server's host name or address.",
        "127.0.0.1 when Postgres runs on this machine, which keeps the database off the network.",
    ),
    setting(
        "database.port",
        "database",
        "Port",
        whole(1, Some(65_535), ""),
        Applies::Restart,
        &[],
        "The Postgres server's port. A changed port is used after the console restarts.",
        "5432 unless the server was set up on another port.",
    ),
    setting(
        "database.name",
        "database",
        "Database",
        Kind::Text {
            placeholder: "sparkflash",
        },
        Applies::Restart,
        &[],
        "The database the console keeps its tables in. The console creates and upgrades its own tables at start; it needs a database that already exists.",
        "A database of its own, not one shared with another application.",
    ),
    setting(
        "database.user",
        "database",
        "Role",
        Kind::Text {
            placeholder: "sparkflash",
        },
        Applies::Restart,
        &[],
        "The Postgres role the console connects as. It must own the database or be allowed to create tables in it.",
        "A role used by the console alone, so its rights and its password can change without touching anything else.",
    ),
    setting(
        "database.password_file",
        "database",
        "Password file",
        Kind::Path {
            placeholder: "/etc/sparkflash/db.password",
        },
        Applies::Restart,
        &[],
        "A file holding the role's password. Empty connects without a password, which works only where Postgres trusts the connection (peer or trust authentication).",
        "Use a password file readable by the console's account only.",
    ),
    setting(
        "database.pool_size",
        "database",
        "Connections",
        whole(1, Some(64), "connections"),
        Applies::Restart,
        &[],
        "The most database connections the console holds open at once. Each API call needs one for a moment to check its token and one to write its record.",
        "8 serves a cluster's worth of concurrent calls. Raise it only if the console logs waits for a connection.",
    ),
];

const FACTS: &[Fact] = &[];

/// The schema of the console's own settings.
pub const SCHEMA: Schema = Schema {
    sections: SECTIONS,
    settings: SETTINGS,
    facts: FACTS,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_setting_has_a_control_and_a_tooltip() {
        let document =
            serde_json::to_value(ConsoleConfig::default()).expect("the configuration is JSON");
        let problems = sparkflash_settings::check(&SCHEMA, &document);
        assert!(problems.is_empty(), "{}", problems.join("\n"));
    }

    #[test]
    fn the_default_file_is_valid_and_reads_back() {
        let directory = tempfile::tempdir().expect("a temporary directory");
        let path = directory.path().join("console.toml");
        let config = ConsoleConfig::default();
        config
            .save(&path)
            .expect("the default configuration is valid");
        assert_eq!(ConsoleConfig::load(&path).expect("it reads back"), config);
    }

    #[test]
    fn an_agent_without_a_secret_is_refused() {
        let mut config = ConsoleConfig::default();
        config.agent.url = "http://node0:8790".to_owned();
        let error = config
            .validate()
            .expect_err("the agent is not called without its secret");
        assert!(error.0.contains("agent.secret_file"), "{error}");
    }

    #[test]
    fn the_gateway_and_the_console_do_not_share_a_port() {
        let mut config = ConsoleConfig::default();
        config.gateway.bind = config.console.bind.clone();
        assert!(config.validate().is_err());
    }

    #[test]
    fn an_empty_secret_file_is_refused() {
        let directory = tempfile::tempdir().expect("a temporary directory");
        let path = directory.path().join("secret");
        std::fs::write(&path, "  \n").expect("the file is written");
        owner_only(&path);
        assert!(read_secret(&path).is_err());
        std::fs::write(&path, " abc \n").expect("the file is written");
        assert_eq!(read_secret(&path).expect("a secret"), "abc");
    }

    #[cfg(unix)]
    #[test]
    fn a_secret_file_others_can_read_is_refused() {
        use std::os::unix::fs::PermissionsExt;
        let directory = tempfile::tempdir().expect("a temporary directory");
        let path = directory.path().join("secret");
        std::fs::write(&path, "abc\n").expect("the file is written");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644))
            .expect("the mode is set");
        let refusal = read_secret(&path).expect_err("a file that is too open");
        assert!(refusal.to_string().contains("chmod 600"), "{refusal}");
        owner_only(&path);
        assert_eq!(read_secret(&path).expect("a secret"), "abc");
    }

    /// Leaves `path` readable by its owner only, as a secret file must be.
    fn owner_only(path: &Path) {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
                .expect("the mode is set");
        }
        #[cfg(not(unix))]
        let _ = path;
    }
}
