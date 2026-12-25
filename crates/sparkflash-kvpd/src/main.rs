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

//! `kvpd`: serve a remote KV cache pool from this machine's memory and disk.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use sparkflash_kvpd::{Durability, KvpdConfig, Server, parse_bytes};

fn parse_durability(text: &str) -> Result<Durability, String> {
    match text {
        "background" => Ok(Durability::Background),
        "strict" => Ok(Durability::Strict),
        _ => Err(format!("{text:?} is not background or strict")),
    }
}

/// Serve a remote KV cache pool: SparkFlash nodes spill and record cached attention state here.
#[derive(Debug, Parser)]
#[command(name = "kvpd", version, about)]
struct Args {
    /// Configuration file (kvpd.toml). Flags given alongside it take precedence.
    #[arg(long, env = "KVPD_CONFIG")]
    config: Option<PathBuf>,
    /// Address to listen on. Loopback unless set; beyond loopback the pool needs a secret.
    #[arg(long)]
    listen: Option<String>,
    /// File holding the secret consumers must prove (readable by its owner only).
    #[arg(long)]
    secret_file: Option<PathBuf>,
    /// An address or network that may connect; repeat for more. None given: any address.
    #[arg(long)]
    allow: Vec<String>,
    /// Let the pool listen beyond loopback with no secret.
    #[arg(long)]
    allow_unauthenticated: bool,
    /// Directory the pool keeps its sections under.
    #[arg(long)]
    root: Option<PathBuf>,
    /// Disk the pool's pages may take: a byte count, or a count with KiB, MiB, GiB or TiB.
    #[arg(long, value_parser = parse_bytes)]
    disk_bytes: Option<u64>,
    /// Memory the pool's RAM tier may take, in the same forms. Absent or 0: no RAM tier.
    #[arg(long, value_parser = parse_bytes)]
    ram_bytes: Option<u64>,
    /// When acknowledged pages become durable: background (the default) or strict.
    #[arg(long, value_parser = parse_durability)]
    durability: Option<Durability>,
    /// Milliseconds between background syncs.
    #[arg(long)]
    sync_interval_ms: Option<u64>,
    /// Size of one slab file, in the same forms.
    #[arg(long, value_parser = parse_bytes)]
    slab_bytes: Option<u64>,
}

fn configuration(args: Args) -> Result<KvpdConfig, String> {
    let mut config = match (&args.config, &args.root, args.disk_bytes) {
        (Some(path), _, _) => KvpdConfig::load(path).map_err(|error| error.to_string())?,
        (None, Some(root), Some(disk_bytes)) => KvpdConfig::new(root, disk_bytes),
        (None, _, _) => {
            return Err(
                "kvpd needs --config <kvpd.toml>, or both --root and --disk-bytes".to_owned(),
            );
        }
    };
    if let Some(listen) = args.listen {
        config.listen = listen;
    }
    if let Some(root) = args.root {
        config.root = root;
    }
    if let Some(disk_bytes) = args.disk_bytes {
        config.disk_bytes = disk_bytes;
    }
    if let Some(slab_bytes) = args.slab_bytes {
        config.slab_bytes = slab_bytes;
    }
    if let Some(ram_bytes) = args.ram_bytes {
        config.ram_bytes = ram_bytes;
    }
    if let Some(durability) = args.durability {
        config.durability = durability;
    }
    if let Some(interval) = args.sync_interval_ms {
        config.sync_interval_ms = interval;
    }
    if let Some(secret_file) = args.secret_file {
        config.secret_file = Some(secret_file);
    }
    if !args.allow.is_empty() {
        config.allow = args.allow;
    }
    if args.allow_unauthenticated {
        config.allow_unauthenticated = true;
    }
    config.validate().map_err(|error| error.to_string())?;
    Ok(config)
}

/// The signals that stop the pool on purpose.
const STOP_SIGNALS: [libc::c_int; 2] = [libc::SIGTERM, libc::SIGINT];

fn stop_signals() -> libc::sigset_t {
    // SAFETY: sigset_t is plain data, and sigemptyset initialises all of it before any use.
    unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&raw mut set);
        for signal in STOP_SIGNALS {
            libc::sigaddset(&raw mut set, signal);
        }
        set
    }
}

/// Holds the stop signals back from every thread started after this call, so that
/// [wait_for_stop] is the one place they arrive.
fn hold_stop_signals() {
    let set = stop_signals();
    // SAFETY: `set` is initialised and outlives the call; the old mask is not asked for.
    unsafe {
        libc::pthread_sigmask(libc::SIG_BLOCK, &raw const set, std::ptr::null_mut());
    }
}

/// Returns when a stop signal arrives.
fn wait_for_stop() -> libc::c_int {
    let set = stop_signals();
    let mut signal: libc::c_int = 0;
    // SAFETY: both pointers are to live locals.
    unsafe {
        libc::sigwait(&raw const set, &raw mut signal);
    }
    signal
}

fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();
    let config = match configuration(Args::parse()) {
        Ok(config) => config,
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::from(2);
        }
    };
    hold_stop_signals();
    let server = match Server::bind(&config) {
        Ok(server) => server,
        Err(error) => {
            eprintln!(
                "kvpd could not start on {} with root {}: {error}",
                config.listen,
                config.root.display()
            );
            return ExitCode::FAILURE;
        }
    };
    let sections = server.store().sections();
    let pages: u64 = sections.iter().map(|(_, _, pages)| pages).sum();
    tracing::info!(
        listen = %server.local_addr().map_or_else(|_| config.listen.clone(), |addr| addr.to_string()),
        root = %config.root.display(),
        disk_bytes = config.disk_bytes,
        ram_bytes = config.ram_bytes,
        durability = ?config.durability,
        secret = server.asks_for_a_secret(),
        allow = ?config.allow,
        sections = sections.len(),
        pages,
        "kvpd serving"
    );
    let handle = match server.spawn() {
        Ok(handle) => handle,
        Err(error) => {
            eprintln!("kvpd could not start its threads: {error}");
            return ExitCode::FAILURE;
        }
    };
    let signal = wait_for_stop();
    tracing::info!(
        signal,
        "kvpd stopping: moving the RAM tier to disk and syncing"
    );
    handle.shutdown();
    tracing::info!("kvpd stopped");
    ExitCode::SUCCESS
}
