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

//! `sparkflash` command-line entry point.
//!
//! The binary is a thin dispatcher: each subcommand is one arm here and the logic lives in
//! the crate that owns it, so everything the binary can do is also reachable as a library call
//! and testable without a process. `models`, `onboard`, `doctor`, `trace`, `pack-engram` and
//! `serve` are implemented today.
//!
//! The arms parse differently on purpose. `doctor` parses its own arguments inside
//! `sparkflash_cli::doctor` because it takes a repeated `--nodes` list and echoes probe output
//! verbatim, so its arm forwards the remaining arguments untouched. `pack-engram` is a clap
//! command whose options are shared verbatim with the standalone `pack-engram` binary, so its
//! arguments are handed to clap with the subcommand name restored as the program name, and
//! `trace` forwards to the scheduler's own CLI for the same reason `doctor` does. `serve` parses
//! its own arguments for the same reason as `doctor`, and it is the one arm that does not return
//! until the process is stopped.

use std::process::ExitCode;

use clap::Parser;
use sparkflash_cli::{arms, convert, device_chain, doctor, models, onboard, prompt, serve};
use sparkflash_engram::packer::{CliArgs, run_cli};

/// `pack-engram` options, shared verbatim with the standalone binary.
#[derive(Debug, Parser)]
#[command(
    name = "sparkflash pack-engram",
    version,
    about = "Pack the Engram embedding tables into 512-byte aligned per-rank files"
)]
struct PackEngramCli {
    /// Packing options.
    #[command(flatten)]
    args: CliArgs,
}

fn main() -> ExitCode {
    let tuning = sparkflash_cli::allocator::tune();
    if tuning.enabled && (!tuning.mmap_threshold || !tuning.trim_threshold) {
        eprintln!("sparkflash: allocator tuning was refused by libc; continuing with defaults");
    }
    let mut args = std::env::args();
    let _program = args.next();
    match args.next().as_deref() {
        Some("doctor") => doctor::run(args),
        Some("trace") => sparkflash_scheduler::trace_cli::run(args),
        Some("pack-engram") => pack_engram(args),
        Some("convert") => convert::run(args),
        Some("models") => models::run(),
        Some("onboard") => onboard::run(args),
        Some("arms") => arms::run(args),
        Some("prompt") => prompt::run(args),
        Some("serve") => serve::run(args),
        Some("device-chain") => device_chain::run(args),
        // Not in the usage line: the group launcher's pre-launch check (scripts/serve-four-node.sh).
        Some("check-env") => serve::check_env(),
        // The Inkling device seam's command went with its crate: Inkling serves on the base. The
        // name is refused rather than shown the usage line, which would exit as a success.
        Some("inkling-tp4") => {
            eprintln!(
                "sparkflash inkling-tp4 is retired: Inkling serves on the base as a four-rank group (sparkflash serve --tp4-rank; see scripts/serve-four-node.sh)"
            );
            ExitCode::from(2)
        }
        // `sparkflash --web` is the requested spelling; `sparkflash web` is the same entry point
        // with a conventional subcommand. Both hand the remaining arguments to the web crate.
        Some("--web") | Some("web") => sparkflash_web::run(args),
        _ => {
            println!(
                "sparkflash: usage: sparkflash <models|onboard|arms|prompt|--web|doctor|trace|pack-engram|convert|serve|device-chain>"
            );
            ExitCode::SUCCESS
        }
    }
}

/// Runs `pack-engram` with the arguments that followed the subcommand.
fn pack_engram(args: impl Iterator<Item = String>) -> ExitCode {
    let cli = PackEngramCli::parse_from(
        std::iter::once("sparkflash pack-engram".to_string()).chain(args),
    );
    match run_cli(cli.args) {
        Ok(report) => {
            if !report.dry_run {
                println!(
                    "pack-engram: wrote {} file(s), {} bytes, into {}",
                    report.files_written.len(),
                    report.bytes_written,
                    report.output_dir.display()
                );
                println!("pack-engram: manifest: {}", report.manifest_path.display());
                if report.verified_files > 0 {
                    println!(
                        "pack-engram: verified {} file(s) against {} sampled rows",
                        report.verified_files, report.verified_sample_rows
                    );
                }
            }
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("sparkflash pack-engram: {error:#}");
            ExitCode::FAILURE
        }
    }
}
