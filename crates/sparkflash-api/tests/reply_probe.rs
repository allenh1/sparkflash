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

//! The reply probe (doc 11 T1) picks each release's reply format from its own prompt.
//!
//! DeepSeek's encoder port runs on the reference tokenizer here. The released templates are
//! outside the tree: with SPARKFLASH_RELEASE_TEXTS naming the release text set, every release
//! that ships a template is probed and must take the format its template's tool calls are
//! written in, and open its own call the way that format's forced prefix does (doc 11 T2).

use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};
use sparkflash_api::reply::Reply;
use sparkflash_api::template_codec::{TemplateCodec, TemplateOptions};
use sparkflash_engine::encoding::{
    Release, TokenizerSeam, load_hf_tokenizer, reference_tokenizer_path,
};
use sparkflash_model::chat_files::ChatTemplates;
use sparkflash_model::prompt::PromptCodec;

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// The ids generation stops on: generation_config.json's eos_token_id, one id or a list, else
/// tokenizer_config.json's eos_token.
fn stops(directory: &Path, codec: &dyn PromptCodec) -> Vec<u32> {
    let read = |name: &str| -> Value {
        std::fs::read(directory.join(name))
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or(Value::Null)
    };
    let config = read("generation_config.json");
    if config["eos_token_id"].is_null() {
        let tokenizer_config = read("tokenizer_config.json");
        let eos = match &tokenizer_config["eos_token"] {
            Value::String(text) => text.clone(),
            Value::Object(token) => token["content"].as_str().unwrap_or_default().to_owned(),
            _ => return Vec::new(),
        };
        return codec
            .encode_text(&eos, false)
            .ok()
            .filter(|ids| ids.len() == 1)
            .unwrap_or_default();
    }
    match &config["eos_token_id"] {
        Value::Number(id) => vec![u32::try_from(id.as_u64().expect("an id")).expect("an id")],
        Value::Array(ids) => ids
            .iter()
            .map(|id| u32::try_from(id.as_u64().expect("an id")).expect("an id"))
            .collect(),
        _ => Vec::new(),
    }
}

#[test]
fn the_deepseek_encoder_writes_dsml_under_each_release() {
    for release in [Release::V41, Release::V41_1017] {
        let seam =
            TokenizerSeam::new(load_hf_tokenizer(&reference_tokenizer_path()).expect("tokenizer"))
                .with_release(release);
        let eos = seam
            .encode_text("<｜end▁of▁sentence｜>")
            .expect("eos encodes");
        assert_eq!(eos.len(), 1, "the end of sentence is one id");
        let reply = Reply::choose(&seam, &eos, None)
            .unwrap_or_else(|error| panic!("{}: {error}", release.label()));
        assert_eq!(reply.name(), "dsml", "{}", release.label());
        assert!(reply.at_router());
    }
}

#[test]
fn dsml_closes_reasoning_on_the_id_the_device_always_split_on() {
    let tokenizer = load_hf_tokenizer(&reference_tokenizer_path()).expect("tokenizer");
    let reasoning = Reply::router_default()
        .reasoning_ids(|spelling| tokenizer.tokenizer().token_to_id(spelling))
        .expect("DSML has a reasoning block");
    assert_eq!(
        Some(reasoning.close),
        tokenizer.tokenizer().token_to_id("</think>")
    );
    assert_eq!(reasoning.close_text, "</think>");
    // DSML keeps no control token in a decoded reply: its markers are plain text.
    assert!(
        Reply::router_default()
            .marker_ids(|spelling| tokenizer.tokenizer().token_to_id(spelling))
            .is_empty()
    );
}

#[test]
fn the_seams_text_is_what_it_tokenizes() {
    let seam =
        TokenizerSeam::new(load_hf_tokenizer(&reference_tokenizer_path()).expect("tokenizer"));
    let request = serde_json::json!({
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hello"},
        ],
        "reasoning_effort": "low",
    });
    let text = PromptCodec::render_text(&seam, &request)
        .expect("the seam renders text")
        .expect("the request renders");
    assert_eq!(
        seam.encode_chat(&request).expect("ids"),
        seam.encode_text(&text).expect("ids")
    );
}

/// Each directory under `root` that ships a chat template.
fn templated(root: &Path, found: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    let mut entries: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
    entries.sort();
    for path in entries {
        if !path.is_dir() {
            continue;
        }
        if path.join("tokenizer.json").is_file()
            && matches!(ChatTemplates::from_checkpoint_dir(&path), Ok(Some(_)))
        {
            found.push(path.clone());
        }
        templated(&path, found);
    }
}

/// The reply format of each released template, by the template file's sha256.
const EXPECTED: &[(&str, &str)] = &[
    // GLM-5.3-Flash (two template revisions).
    (
        "34d5ee66b12fa6446cdae131c352b8f68cd85369e0e6fda115583805fada3891",
        "tool_call_arg_key",
    ),
    (
        "0c4099f3382d6c92700dfb99725025360966fd73032f0ecf32377c0d9e6309c5",
        "tool_call_arg_key",
    ),
    // Qwen3.8-Flash-Next (and its NVFP4 release), Qwen3.6-35B-A3B, Qwen4-35B-A3B.
    (
        "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
        "tool_call_function",
    ),
    (
        "1b8361565cc35d47551d342214cff341c0f1a9685ce529c7ce31de0ed3616248",
        "tool_call_function",
    ),
    (
        "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0",
        "tool_call_function",
    ),
    // An Inkling-2-Small fine-tune.
    (
        "e9cfd8e75d1272633c2e72b3cc76e99567e2bc8912b960483aed483ad35d54c7",
        "typed_messages",
    ),
    // DeepSeek-V4.1-Flash-1017's official template (revision 08c8657f) and a fine-tune's.
    (
        "95b7033a693b321ceaefb6f89ad07d1e0cf2b095305711f934a4ac649456739d",
        "dsml",
    ),
    (
        "d959d804d5101b79a49b6ff1bf3c54cd5affa9a5a78c503d925f3090040b31c3",
        "dsml",
    ),
    // Dory1.0-4B (two revisions; named, not probed, when served: Dory stays as it is, D172).
    (
        "82753bef5cedc4932c1ed509b5c9a12be680fd86d1adb65bc3f7398d11c8eebc",
        "tool_call_function",
    ),
    (
        "a0d00f1c12035773c95fe370ef27da2f29da3f8210be3cea5e9d19dcdd56a302",
        "tool_call_function",
    ),
];

#[test]
#[ignore = "needs SPARKFLASH_RELEASE_TEXTS"]
fn every_released_template_takes_one_reply_format() {
    let root = std::env::var_os("SPARKFLASH_RELEASE_TEXTS")
        .map(PathBuf::from)
        .expect("SPARKFLASH_RELEASE_TEXTS names the release text set");
    let mut found = Vec::new();
    templated(&root, &mut found);
    assert!(
        !found.is_empty(),
        "no release under {} ships a template",
        root.display()
    );
    let mut lines = Vec::new();
    let mut failures = Vec::new();
    for directory in &found {
        let label = directory
            .strip_prefix(&root)
            .unwrap_or(directory)
            .display()
            .to_string();
        let template = ChatTemplates::from_checkpoint_dir(directory)
            .expect("templates")
            .expect("a template");
        let hash = sha256(&std::fs::read(&template.file).expect("the template reads"));
        let codec = match TemplateCodec::open(
            directory,
            &directory.join("tokenizer.json"),
            TemplateOptions::default(),
        ) {
            Ok(codec) => codec,
            Err(error) => {
                lines.push(format!("{label}: does not open ({error})"));
                continue;
            }
        };
        let said = match Reply::choose(&codec, &stops(directory, &codec), None) {
            Ok(reply) => {
                // Doc 11 T2: the format's forced opening is the template's own.
                let tool = serde_json::json!({"name": "lookup", "parameters": {"type": "object"}});
                // Doc 11 T3: a format with a reasoning block closes it on one token here.
                let vocabulary = tokenizers::Tokenizer::from_file(directory.join("tokenizer.json"))
                    .expect("the tokenizer reads");
                if reply.format().is_some_and(|format| format.think.is_some())
                    && reply
                        .reasoning_ids(|spelling| vocabulary.token_to_id(spelling))
                        .is_none()
                {
                    failures.push(format!("{label}: the reasoning close is not one token"));
                }
                if let Err(error) =
                    reply
                        .forced_call(&tool)
                        .map(drop)
                        .or_else(|error| match error {
                            sparkflash_api::reply::ForceError::Plain => Ok(()),
                            other => Err(other),
                        })
                {
                    failures.push(format!("{label}: a forced call: {error}"));
                }
                reply.name().to_owned()
            }
            Err(error) => format!("refused: {error}"),
        };
        lines.push(format!("{label} {hash}: {said}"));
        if let Some((_, expected)) = EXPECTED.iter().find(|(template, _)| *template == hash)
            && *expected != said
        {
            failures.push(format!("{label}: expected {expected}, probe said {said}"));
        }
    }
    println!("{}", lines.join("\n"));
    for (template, expected) in EXPECTED {
        if !lines.iter().any(|line| line.contains(template)) {
            failures.push(format!(
                "{expected} template {template} is not in the release text set"
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// `text` in pieces of `size` characters.
fn pieces(text: &str, size: usize) -> Vec<&str> {
    let mut cuts: Vec<usize> = text
        .char_indices()
        .map(|(at, _)| at)
        .step_by(size)
        .collect();
    cuts.push(text.len());
    cuts.windows(2).map(|cut| &text[cut[0]..cut[1]]).collect()
}

/// The calls an assistant message carries, as a parsed reply holds them.
fn message_calls(message: &Value) -> Vec<sparkflash_api::reply::ParsedCall> {
    message
        .get("tool_calls")
        .and_then(Value::as_array)
        .map(|calls| {
            calls
                .iter()
                .map(|call| sparkflash_api::reply::ParsedCall {
                    name: call["function"]["name"]
                        .as_str()
                        .expect("a call names its function")
                        .to_owned(),
                    arguments: match &call["function"]["arguments"] {
                        Value::String(text) => serde_json::from_str(text)
                            .unwrap_or_else(|_| Value::String(text.clone())),
                        other => other.clone(),
                    },
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The reply corpus gate (doc 11 T4): every corpus assistant turn that carries a tool call or a
/// reasoning block, written by each released template, parses back through the format the probe
/// chose for it, with the corpus's own calls and reasoning. The same text streamed in pieces of
/// every tested size parses to the same reply, a reasoning channel split ahead of the parser
/// (the device's split) leaves the same calls, and no call marker reaches the content.
///
/// The server's render of each template equals the producer's on this corpus (P4's gate,
/// `tests/prompt_corpus.rs`), so these are the producer's own written turns.
#[test]
#[ignore = "needs SPARKFLASH_RELEASE_TEXTS"]
fn every_capture_parses_the_same_streamed_and_buffered() {
    let root = std::env::var_os("SPARKFLASH_RELEASE_TEXTS")
        .map(PathBuf::from)
        .expect("SPARKFLASH_RELEASE_TEXTS names the release text set");
    let corpus_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../proof/prompt/corpus.json");
    let corpus: Value =
        serde_json::from_slice(&std::fs::read(&corpus_path).expect("the corpus reads"))
            .expect("the corpus is JSON");
    let cases = sparkflash_api::prompt_capture::corpus_cases(&corpus).expect("corpus cases");
    let mut found = Vec::new();
    templated(&root, &mut found);
    let mut lines = Vec::new();
    let mut failures = Vec::new();
    let mut checked_formats = std::collections::BTreeSet::new();
    for directory in &found {
        let label = directory
            .strip_prefix(&root)
            .unwrap_or(directory)
            .display()
            .to_string();
        let Ok(codec) = TemplateCodec::open(
            directory,
            &directory.join("tokenizer.json"),
            TemplateOptions::default(),
        ) else {
            lines.push(format!("{label}: does not open"));
            continue;
        };
        let stop_ids = stops(directory, &codec);
        let reply = match Reply::choose(&codec, &stop_ids, None) {
            Ok(reply) => reply,
            Err(error) => {
                lines.push(format!("{label}: refused ({error})"));
                continue;
            }
        };
        let Some(format) = reply.format() else {
            lines.push(format!("{label}: plain"));
            continue;
        };
        let stop_texts = sparkflash_api::reply::stop_spellings(&codec, &stop_ids);
        let (mut checked, mut refused) = (0, Vec::new());
        for case in cases {
            let id = case["id"].as_str().unwrap_or("?");
            let body = &case["body"];
            let Some(messages) = body["messages"].as_array() else {
                continue;
            };
            for (turn, message) in messages.iter().enumerate() {
                let calls = message_calls(message);
                let reasoning = message
                    .get("reasoning_content")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|text| !text.is_empty());
                if message["role"] != "assistant" || (calls.is_empty() && reasoning.is_none()) {
                    continue;
                }
                let at = format!("{label} [{}] {id} turn {turn}", format.name);
                let written = match sparkflash_api::reply::WrittenTurn::render(
                    &codec,
                    body,
                    turn,
                    &stop_texts,
                ) {
                    Ok(written) => written,
                    Err(error) => {
                        refused.push(format!("{id} turn {turn}: {error}"));
                        continue;
                    }
                };
                let (thinking, text) = written.reading(format);
                let buffered = (format.parse)(text, thinking);
                if !calls.is_empty() && buffered.calls != calls {
                    failures.push(format!(
                        "{at}: calls {:?}, the corpus has {calls:?}; written {text:?}",
                        buffered.calls
                    ));
                }
                if let Some(reasoning) = reasoning
                    && text.contains(reasoning)
                    && buffered.reasoning.trim() != reasoning
                {
                    failures.push(format!(
                        "{at}: reasoning {:?}, the corpus has {reasoning:?}",
                        buffered.reasoning
                    ));
                }
                for marker in format
                    .markers
                    .iter()
                    .chain(&[sparkflash_api::reply::tool_block::CALL_OPEN, "｜DSML｜"])
                {
                    if buffered.content.contains(marker) {
                        failures.push(format!("{at}: {marker:?} in the content {text:?}"));
                    }
                }
                for size in [1, 2, 3, 7, 16] {
                    match (format.stream)(&pieces(text, size), thinking) {
                        Ok(streamed) if streamed == buffered => {}
                        Ok(streamed) => failures.push(format!(
                            "{at}: streamed in {size}s {streamed:?}, buffered {buffered:?}"
                        )),
                        Err(error) => {
                            failures.push(format!("{at}: streamed in {size}s refused: {error}"));
                        }
                    }
                }
                // The device splits the reasoning channel ahead of the layer (Layer::CallsOnly).
                if thinking && let Some((_, close)) = format.think {
                    let after = text.split_once(close).map_or("", |(_, after)| after);
                    match (format.stream)(&pieces(after, 1), false) {
                        Ok(split) if split.calls == buffered.calls => {}
                        Ok(split) => failures.push(format!(
                            "{at}: calls after the split {:?}, whole {:?}",
                            split.calls, buffered.calls
                        )),
                        Err(error) => failures.push(format!("{at}: after the split: {error}")),
                    }
                }
                checked += 1;
            }
        }
        if checked > 0 {
            checked_formats.insert(format.name);
        }
        lines.push(format!(
            "{label} [{}]: {checked} turns round-tripped, {} not rendered {refused:?}",
            format.name,
            refused.len()
        ));
    }
    println!("{}", lines.join("\n"));
    for format in [
        "dsml",
        "tool_call_arg_key",
        "tool_call_function",
        "typed_messages",
    ] {
        if !checked_formats.contains(format) {
            failures.push(format!("no release round-tripped a {format} turn"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
