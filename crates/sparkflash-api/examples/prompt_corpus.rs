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

//! Renders the prompt corpus through a checkpoint's own chat template, one JSON line per case:
//! `{"id", "text", "ids"}` or `{"id", "refused"}`. The same lines as
//! `scripts/producer-render.py render`, plus the ids, so the two sides compare case by case.
//!
//! `cargo run -p sparkflash-api --example prompt_corpus -- DIR CORPUS [--now EPOCH]`

use std::path::PathBuf;

use sparkflash_api::chat_template::Clock;
use sparkflash_api::template_codec::{TemplateCodec, TemplateOptions, render_corpus};

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(
        args.next()
            .ok_or("usage: prompt_corpus DIR CORPUS [--now EPOCH]")?,
    );
    let corpus = PathBuf::from(
        args.next()
            .ok_or("usage: prompt_corpus DIR CORPUS [--now EPOCH]")?,
    );
    let mut clock = Clock::System;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--now" => {
                let now = args.next().ok_or("--now needs seconds")?;
                clock = Clock::Fixed(
                    now.parse()
                        .map_err(|error| format!("--now {now}: {error}"))?,
                );
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    let options = TemplateOptions {
        clock,
        ..TemplateOptions::default()
    };
    let codec = TemplateCodec::open(&dir, &dir.join("tokenizer.json"), options)?;
    let corpus: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&corpus).map_err(|error| format!("{}: {error}", corpus.display()))?,
    )
    .map_err(|error| format!("{}: {error}", corpus.display()))?;
    for line in render_corpus(&codec, &corpus)? {
        println!("{line}");
    }
    Ok(())
}
