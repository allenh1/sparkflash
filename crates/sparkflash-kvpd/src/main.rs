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

//! `kvpd`: serve a remote KV cache pool from this machine's disk.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use sparkflash_kvpd::{DEFAULT_SLAB_BYTES, KvpdConfig, Server, parse_bytes};

/// Serve a remote KV cache pool: SparkFlash nodes spill and record global-KV pages here.
#[derive(Debug, Parser)]
#[command(name = "kvpd", version, about)]
struct Args {
    /// Configuration file (kvpd.toml). Flags given alongside it take precedence.
    #[arg(long, env = "KVPD_CONFIG")]
    config: Option<PathBuf>,
    /// Address to listen on. Unauthenticated: loopback unless set, and a trusted network only.
    #[arg(long)]
    listen: Option<String>,
    /// Directory the pool keeps its sections under.
    #[arg(long)]
    root: Option<PathBuf>,
    /// Disk the slab files may occupy: a byte count, or a count with KiB, MiB, GiB or TiB.
    #[arg(long, value_parser = parse_bytes)]
    disk_bytes: Option<u64>,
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
    config.validate().map_err(|error| error.to_string())?;
    Ok(config)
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
        slab_bytes = config.slab_bytes,
        default_slab = config.slab_bytes == DEFAULT_SLAB_BYTES,
        sections = sections.len(),
        pages,
        "kvpd serving"
    );
    server.run();
    ExitCode::SUCCESS
}
