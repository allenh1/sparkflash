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

//! `sparkflash-console`: the web console and token gateway.

use clap::{Parser, Subcommand};
use sparkflash_console::config::ConsoleConfig;
use sparkflash_console::db::Db;
use sparkflash_console::{RunError, recover, start};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Parser)]
#[command(
    name = "sparkflash-console",
    version,
    about = "The Sparkflash web console and token gateway"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Writes a configuration file holding every setting at its default.
    Init {
        /// The file to write. An existing file is left alone.
        #[arg(long, default_value = "console.toml")]
        config: PathBuf,
    },
    /// Runs the console and the gateway.
    Serve {
        /// The configuration file. The settings page rewrites it.
        #[arg(long, default_value = "console.toml")]
        config: PathBuf,
    },
    /// Leaves a new sign-in token for an administrator who lost theirs.
    Recover {
        /// The configuration file.
        #[arg(long, default_value = "console.toml")]
        config: PathBuf,
        /// The administrator's name.
        #[arg(long, default_value = "admin")]
        user: String,
    },
}

async fn run(cli: Cli) -> Result<(), RunError> {
    match cli.command {
        Command::Init { config } => {
            if config.exists() {
                return Err(RunError::Io(format!(
                    "{} already exists; it was left alone",
                    config.display()
                )));
            }
            ConsoleConfig::default().save(&config)?;
            println!("wrote {}", config.display());
            Ok(())
        }
        Command::Serve { config: path } => {
            let config = ConsoleConfig::load(&path)?;
            let running = start(config, &path).await?;
            tracing::info!("console on http://{}", running.console);
            match running.gateway {
                Some(gateway) => tracing::info!("gateway on http://{gateway}"),
                None => tracing::info!("the gateway is off (gateway.enabled)"),
            }
            running.wait().await;
            Err(RunError::Io("a listener stopped".to_owned()))
        }
        Command::Recover { config: path, user } => {
            let config = ConsoleConfig::load(&path)?;
            let db = Db::open(&config.database, &path)?;
            db.migrate().await?;
            let file = recover(&db, &config, &path, &user).await?;
            println!("a new sign-in token for {user} is in {}", file.display());
            Ok(())
        }
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .init();
    match run(Cli::parse()).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("sparkflash-console: {error}");
            ExitCode::FAILURE
        }
    }
}
