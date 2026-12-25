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

//! `sparkflash prompt --checkpoint DIR --corpus FILE [--tokenizer FILE]`: a prompt corpus's ids
//! through the prompt serve builds for the checkpoint (doc 11 P4), one capture JSON on stdout.
//! `--legacy` was milestone 6's comparison against the hand-written codecs; they are gone (P6),
//! and the flag is refused by name.

use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage: sparkflash prompt --checkpoint DIR --corpus FILE [--tokenizer FILE]";

pub fn run(args: impl Iterator<Item = String>) -> ExitCode {
    match capture(args) {
        Ok(text) => {
            println!("{text}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("sparkflash prompt: {error}");
            ExitCode::from(2)
        }
    }
}

fn capture(mut args: impl Iterator<Item = String>) -> Result<String, String> {
    let (mut checkpoint, mut corpus, mut tokenizer) = (None, None, None);
    while let Some(arg) = args.next() {
        let mut value = || args.next().map(PathBuf::from).ok_or(USAGE);
        match arg.as_str() {
            "--checkpoint" => checkpoint = Some(value()?),
            "--corpus" => corpus = Some(value()?),
            "--tokenizer" => tokenizer = Some(value()?),
            "--legacy" => {
                return Err(
                    "--legacy built milestone 6's hand-written codecs, which are gone (doc 11 P6): \
                     every checkpoint's prompt is its own template or its layout's format"
                        .to_owned(),
                );
            }
            other => return Err(format!("unknown argument {other:?}\n{USAGE}")),
        }
    }
    let (checkpoint, corpus) = checkpoint.zip(corpus).ok_or(USAGE)?;
    let codec = crate::serve::dynamic::prompt_codec(&checkpoint, tokenizer.as_deref())?;
    let text = std::fs::read(&corpus).map_err(|error| format!("{}: {error}", corpus.display()))?;
    let corpus: serde_json::Value =
        serde_json::from_slice(&text).map_err(|error| format!("{}: {error}", corpus.display()))?;
    let about = serde_json::json!({
        "kind": "source",
        "checkpoint": checkpoint.display().to_string(),
    });
    let architecture = sparkflash_model::Architecture::from_checkpoint_dir(&checkpoint)
        .map_err(|error| format!("{}: {error}", checkpoint.display()))?;
    let reply = sparkflash_api::reply::Reply::for_checkpoint(codec.as_ref(), &architecture)?;
    let capture =
        sparkflash_api::prompt_capture::capture_codec(codec.as_ref(), &corpus, about, &reply)?;
    serde_json::to_string_pretty(&capture).map_err(|error| error.to_string())
}
