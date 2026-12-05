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

//! Captures the prompt corpus through a codec by the chat route's steps (milestone 6, PT2/PT3
//! stand-in until `sparkflash prompt` lands): one capture JSON on stdout.
//!
//! `cargo run -p sparkflash-api --example prompt_capture -- DIR CORPUS --legacy KIND`
//! builds today's hand-written codec the way the serve path's `dynamic::codec` does (KIND is
//! glm, inkling, qwen, qwen4 or deepseek); `--new [--thinking-switch NAME] [--delimiters O,C]
//! [--now EPOCH] [--effort ...]` builds the checkpoint's own template codec. `--source` opens the prompt the
//! way serve does (doc 11's precedence over the matching layout, its `[prompt]` values checked
//! and carried as the codec's controls). `--tokenizer FILE` overrides DIR/tokenizer.json.

use std::path::PathBuf;
use std::sync::Arc;

use serde_json::json;
use sparkflash_api::chat_template::Clock;
use sparkflash_api::prompt_capture::capture_codec;
use sparkflash_api::template_codec::{TemplateCodec, TemplateOptions};
use sparkflash_model::PromptCodec;
use sparkflash_model::architecture::Architecture;

const USAGE: &str = "usage: prompt_capture DIR CORPUS (--legacy KIND | --new [--thinking-switch NAME] [--delimiters OPEN,CLOSE] [--now EPOCH] [--effort VARIABLE=NAME,...[;MIN,MAX][;off=NAME,...]] | --source) [--tokenizer FILE]";

fn open_dsml(path: &std::path::Path, _: &Architecture) -> Result<Arc<dyn PromptCodec>, String> {
    sparkflash_model_deepseek_v41::encoding::TokenizerSeam::from_path(path)
        .map(|seam| Arc::new(seam) as Arc<dyn PromptCodec>)
        .map_err(|error| format!("{}: {error}", path.display()))
}

/// The serve path's prompt: doc 11's precedence over the matching layout.
fn source(
    dir: &std::path::Path,
    tokenizer: &std::path::Path,
) -> Result<(Arc<dyn PromptCodec>, serde_json::Value), String> {
    use sparkflash_api::dialect::{API_DIALECTS, DialectEntry};
    use sparkflash_api::prompt_source::{SourceInputs, legacy_codec, open};
    let architecture = Architecture::from_checkpoint_dir(dir)
        .map_err(|error| format!("{}: {error}", dir.display()))?;
    let layout =
        sparkflash_model::layout::matching(&architecture).map_err(|error| error.to_string())?;
    let mut dialects = API_DIALECTS.to_vec();
    dialects.push(DialectEntry {
        name: "dsml",
        variables: &[
            "thinking",
            "enable_thinking",
            "reasoning_effort",
            "drop_thinking",
        ],
        open: open_dsml,
    });
    let inputs = SourceInputs {
        directory: dir,
        tokenizer,
        architecture: &architecture,
        layout: layout.as_ref(),
        dialects: &dialects,
    };
    let declared = sparkflash_model::arm_for_family(&architecture.family)
        .and_then(|arm| arm.tokenizer().dialect);
    let source = open(&inputs, || {
        legacy_codec(tokenizer, &architecture, declared, &|path| {
            open_dsml(path, &architecture)
        })
    })?;
    let about = json!({
        "kind": "source",
        "origin": source.origin.boot_line(),
        "checkpoint": dir.display().to_string(),
    });
    Ok((source.codec, about))
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().ok_or(USAGE)?);
    let corpus_path = PathBuf::from(args.next().ok_or(USAGE)?);
    let mut legacy = None;
    let mut new = false;
    let mut from_source = false;
    let mut options = TemplateOptions::default();
    let mut tokenizer = dir.join("tokenizer.json");
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--legacy" => legacy = Some(value()?),
            "--new" => new = true,
            "--source" => from_source = true,
            "--thinking-switch" => options.thinking_switch = Some(value()?),
            "--delimiters" => {
                let text = value()?;
                let (open, close) = text.split_once(',').ok_or("--delimiters OPEN,CLOSE")?;
                options.delimiters = Some((open.to_string(), close.to_string()));
            }
            "--now" => {
                let now = value()?;
                options.clock = Clock::Fixed(
                    now.parse()
                        .map_err(|error| format!("--now {now}: {error}"))?,
                );
            }
            "--effort" => {
                // VARIABLE=NAME,NAME[;MIN,MAX][;off=NAME,NAME]
                let text = value()?;
                let mut parts = text.split(';');
                let (variable, names) = parts
                    .next()
                    .and_then(|head| head.split_once('='))
                    .ok_or("--effort VARIABLE=NAME,...[;MIN,MAX][;off=NAME,...]")?;
                let list = |names: &str| -> Vec<String> {
                    names
                        .split(',')
                        .filter(|name| !name.is_empty())
                        .map(str::to_string)
                        .collect()
                };
                let mut effort = sparkflash_model::layout::LayoutEffort {
                    variable: variable.to_string(),
                    names: list(names),
                    range: None,
                    off: Vec::new(),
                };
                for part in parts {
                    if let Some(off) = part.strip_prefix("off=") {
                        effort.off = list(off);
                    } else {
                        let (low, high) = part.split_once(',').ok_or("--effort range MIN,MAX")?;
                        let number = |text: &str| {
                            text.parse::<f64>()
                                .map_err(|error| format!("--effort {text}: {error}"))
                        };
                        effort.range = Some([number(low)?, number(high)?]);
                    }
                }
                options.efforts = Some(effort);
            }
            "--tokenizer" => tokenizer = PathBuf::from(value()?),
            other => return Err(format!("unknown argument {other:?}\n{USAGE}")),
        }
    }
    let (codec, about): (Arc<dyn PromptCodec>, _) = match (legacy.as_deref(), new) {
        (None, false) if from_source => source(&dir, &tokenizer)?,
        (Some(kind), false) if !from_source => {
            let architecture = Architecture::from_checkpoint_dir(&dir)
                .map_err(|error| format!("{}: {error}", dir.display()))?;
            let codec: Arc<dyn PromptCodec> = match kind {
                "glm" => Arc::new(
                    sparkflash_api::glm_codec::GlmCodec::from_path_with_architecture(
                        &tokenizer,
                        &architecture,
                    )?,
                ),
                "inkling" => Arc::new(
                    sparkflash_api::inkling_codec::InklingCodec::from_path_with_architecture(
                        &tokenizer,
                        &architecture,
                    )
                    .map_err(|error| format!("{}: {error}", tokenizer.display()))?,
                ),
                "qwen" => Arc::new(
                    sparkflash_api::qwen_codec::QwenCodec::from_path_with_architecture(
                        &tokenizer,
                        &architecture,
                    )?,
                ),
                "qwen4" => Arc::new(
                    sparkflash_api::qwen_codec::QwenCodec::qwen4_from_path_with_architecture(
                        &tokenizer,
                        &architecture,
                    )?,
                ),
                "deepseek" => Arc::new(
                    sparkflash_model_deepseek_v41::encoding::TokenizerSeam::from_path(&tokenizer)
                        .map_err(|error| format!("{}: {error}", tokenizer.display()))?,
                ),
                other => {
                    return Err(format!(
                        "--legacy {other:?}: glm, inkling, qwen, qwen4 or deepseek"
                    ));
                }
            };
            (
                codec,
                json!({"kind": "legacy", "codec": kind, "checkpoint": dir.display().to_string()}),
            )
        }
        (None, true) if !from_source => {
            let about = json!({
                "kind": "new",
                "thinking_switch": options.thinking_switch,
                "delimiters": options.delimiters,
                "checkpoint": dir.display().to_string(),
            });
            (
                Arc::new(TemplateCodec::open(&dir, &tokenizer, options)?),
                about,
            )
        }
        _ => return Err(USAGE.to_string()),
    };
    let corpus: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&corpus_path)
            .map_err(|error| format!("{}: {error}", corpus_path.display()))?,
    )
    .map_err(|error| format!("{}: {error}", corpus_path.display()))?;
    let architecture = Architecture::from_checkpoint_dir(&dir)
        .map_err(|error| format!("{}: {error}", dir.display()))?;
    let reply = sparkflash_api::reply::Reply::for_checkpoint(codec.as_ref(), &architecture)?;
    let capture = capture_codec(codec.as_ref(), &corpus, about, &reply)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&capture).map_err(|error| error.to_string())?
    );
    Ok(())
}
