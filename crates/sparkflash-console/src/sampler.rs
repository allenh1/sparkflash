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

//! The background reader: the serving node, the lead agent and the pool on an interval, the
//! alerts that follow from what it reads, and the pruning of old records.

use crate::config::ConsoleConfig;
use crate::db::Samples;
use crate::remote;
use crate::state::{App, now_ms};
use http::Method;
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

async fn alert(app: &App, kind: &str, subject: &str, raised: Option<(&str, String)>) {
    let result = match raised {
        Some((severity, message)) => app.db.raise_alert(kind, subject, severity, &message).await,
        None => app.db.clear_alert(kind, Some(subject)).await,
    };
    if let Err(error) = result {
        tracing::warn!("alert {kind} could not be stored: {error}");
    }
}

async fn read_serving(app: &App, config: &ConsoleConfig) {
    let began = Instant::now();
    let health = remote::serving(app, "/health", Duration::from_secs(3)).await;
    let health_ms = began.elapsed().as_secs_f64() * 1000.0;
    let (up, error) = match &health {
        Ok(reply) if reply.status.is_success() => (true, String::new()),
        Ok(reply) => (false, format!("/health answered {}", reply.status.as_u16())),
        Err(error) => (false, error.clone()),
    };
    let mut sample = json!({
        "up": up,
        "health_ms": health_ms,
        "error": error,
        "in_flight": app.live.in_flight.load(Ordering::Relaxed),
    });
    if up {
        if let Ok(reply) = remote::serving(app, "/v1/cluster/stats", Duration::from_secs(5)).await
            && reply.status.is_success()
            && let Some(stats) = reply.json()
        {
            sample["stats"] = stats;
        }
        if let Ok(reply) = remote::serving(app, "/v1/models", Duration::from_secs(5)).await
            && reply.status.is_success()
            && let Some(models) = reply.json()
        {
            let ids: Vec<Value> = models
                .get("data")
                .and_then(Value::as_array)
                .map(|models| {
                    models
                        .iter()
                        .filter_map(|model| model.get("id").cloned())
                        .collect()
                })
                .unwrap_or_default();
            sample["models"] = Value::Array(ids);
        }
    }
    if let Err(error) = app.db.store_sample(Samples::Cluster, &sample).await {
        tracing::warn!("a cluster reading could not be stored: {error}");
    }
    sample["t"] = json!(now_ms());
    app.live.set_latest("serve", sample);
    if config.alerts.enabled {
        let raised = (!up).then(|| {
            (
                "critical",
                format!(
                    "The serving node at {} does not answer: {error}",
                    config.gateway.upstream
                ),
            )
        });
        alert(app, "serving_down", "", raised).await;
    }
}

async fn read_agent(app: &App, config: &ConsoleConfig) {
    if config.agent.url.is_empty() {
        app.live.set_latest("agent", Value::Null);
        alert(app, "agent_down", "", None).await;
        return;
    }
    let (up, error) = match remote::agent(app, Method::GET, "/api/health", bytes::Bytes::new()).await {
        Ok(reply) if reply.status.is_success() => (true, String::new()),
        Ok(reply) if reply.status.as_u16() == 401 => (
            false,
            "the lead agent refused the console's secret: agent.secret_file here and web.agent_secret_file on the lead must hold the same secret".to_owned(),
        ),
        Ok(reply) => (false, format!("the lead agent answered {}", reply.status.as_u16())),
        Err(error) => (false, error),
    };
    app.live
        .set_latest("agent", json!({"up": up, "error": error, "t": now_ms()}));
    if config.alerts.enabled {
        alert(app, "agent_down", "", (!up).then_some(("warning", error))).await;
    }
}

async fn read_pool(app: &App, config: &ConsoleConfig) {
    let addr = config.pool.addr.clone();
    let secret = (!config.pool.secret_file.is_empty())
        .then(|| ConsoleConfig::beside(&app.config_path, &config.pool.secret_file));
    let read = tokio::task::spawn_blocking(move || remote::pool_stat(&addr, secret.as_deref()))
        .await
        .unwrap_or_else(|error| Err(format!("{error}")));
    match read {
        Ok(stat) => {
            if let Err(error) = app.db.store_sample(Samples::Pool, &stat).await {
                tracing::warn!("a pool reading could not be stored: {error}");
            }
            let used = stat
                .get("used_bytes")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let capacity = stat
                .get("capacity_bytes")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            app.live
                .set_latest("pool", json!({"up": true, "stat": stat, "t": now_ms()}));
            if config.alerts.enabled {
                alert(app, "pool_down", "", None).await;
                let share = if capacity > 0.0 {
                    used / capacity * 100.0
                } else {
                    0.0
                };
                let full = (share >= config.alerts.pool_full_percent as f64).then(|| {
                    (
                        "warning",
                        format!("The KV pool's drive budget is {share:.0}% used; it is evicting its oldest pages to make room."),
                    )
                });
                alert(app, "pool_full", "", full).await;
            }
        }
        Err(error) => {
            app.live
                .set_latest("pool", json!({"up": false, "error": error, "t": now_ms()}));
            if config.alerts.enabled {
                let message = format!(
                    "The KV pool at {} cannot be read: {error}",
                    config.pool.addr
                );
                alert(app, "pool_down", "", Some(("warning", message))).await;
            }
        }
    }
}

async fn check_alerts(app: &App, config: &ConsoleConfig) {
    if !config.alerts.enabled {
        return;
    }
    let window = i64::try_from(config.alerts.error_rate_window_mins).unwrap_or(i64::MAX);
    if let Ok((rate, calls)) = app.db.recent_error_rate(window).await {
        // A handful of calls says nothing about a rate.
        let failing = (calls >= 5 && rate * 100.0 >= config.alerts.error_rate_percent as f64).then(|| {
            (
                "warning",
                format!(
                    "{:.0}% of the last {calls} calls failed with a server error (over {window} minutes).",
                    rate * 100.0
                ),
            )
        });
        alert(app, "error_rate", "", failing).await;
    }
    let lost = app.live.records_lost.load(Ordering::Relaxed);
    let lost = (lost > 0).then(|| {
        (
            "critical",
            format!("{lost} call records could not be written to the database since the console started; usage totals are short by those calls."),
        )
    });
    alert(app, "records_lost", "", lost).await;
    let secrets = app.secrets();
    let unreadable =
        (!secrets.problems.is_empty()).then(|| ("critical", secrets.problems.join("; ")));
    alert(app, "secret_unreadable", "", unreadable).await;
    let open = (config.gateway.enabled && config.gateway.upstream_key_file.is_empty()).then(|| {
        (
            "warning",
            "The gateway presents no key to the serving node (gateway.upstream_key_file is empty), so the serving node answers anyone who reaches it directly, without a token.".to_owned(),
        )
    });
    alert(app, "serving_open", "", open).await;
    let warning_days = i64::try_from(config.alerts.expiry_warning_days).unwrap_or(0);
    if let Ok(expiring) = app.db.expiring_tokens(warning_days).await {
        let mut subjects = Vec::new();
        for (id, token, user, expires_ms) in expiring {
            let days = ((expires_ms - now_ms()) as f64 / 86_400_000.0)
                .ceil()
                .max(0.0);
            let subject = id.to_string();
            let message = format!("Token \"{token}\" of {user} expires in {days:.0} day(s).");
            alert(app, "token_expiring", &subject, Some(("info", message))).await;
            subjects.push(subject);
        }
        if let Err(error) = app
            .db
            .clear_alerts_except("token_expiring", &subjects)
            .await
        {
            tracing::warn!("expiry alerts could not be cleared: {error}");
        }
    }
}

/// Reads, alerts and prunes until the process ends.
pub async fn run(app: Arc<App>) {
    let mut tick = tokio::time::interval(Duration::from_secs(1));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let start = Instant::now();
    let (mut next_cluster, mut next_pool, mut next_secrets) =
        (start, start, start + Duration::from_secs(60));
    let mut next_prune = start + Duration::from_secs(30);
    loop {
        tick.tick().await;
        let config = app.config();
        let now = Instant::now();
        if now >= next_secrets {
            next_secrets = now + Duration::from_secs(60);
            app.reload_secrets();
        }
        if now >= next_cluster {
            next_cluster = now + Duration::from_secs(config.telemetry.cluster_sample_interval_secs);
            read_serving(&app, &config).await;
            read_agent(&app, &config).await;
            check_alerts(&app, &config).await;
        }
        if now >= next_pool {
            next_pool = now + Duration::from_secs(config.pool.sample_interval_secs.max(1));
            if config.pool.addr.is_empty() {
                app.live.set_latest("pool", Value::Null);
                alert(&app, "pool_down", "", None).await;
                alert(&app, "pool_full", "", None).await;
            } else {
                read_pool(&app, &config).await;
            }
        }
        if now >= next_prune {
            next_prune = now + Duration::from_secs(3600);
            let telemetry = &config.telemetry;
            match app
                .db
                .prune(
                    telemetry.request_retention_days,
                    telemetry.sample_retention_days,
                    telemetry.audit_retention_days,
                )
                .await
            {
                Ok(0) => {}
                Ok(gone) => tracing::info!("pruned {gone} rows past their retention"),
                Err(error) => tracing::warn!("old records could not be pruned: {error}"),
            }
        }
    }
}
