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

//! A released text-only Qwen checkpoint is a Qwen release on the base, not a dynamic host
//! checkpoint.
//!
//! The text-only release writes its language configuration at the document root and names
//! itself `qwen4_exp_text`, while the arm, profile and plan are `qwen4_exp`. Detection,
//! conversion and serving must all fold that one alias; otherwise `serve --checkpoint` gates
//! the checkpoint against the dynamic host part set and refuses it before the base sees it.

use std::path::PathBuf;
use std::process::Command;

use serde_json::{Value, json};
use sparkflash_api::qwen_codec::QwenCodec;
use sparkflash_model_deepseek_v41::checkpoint::write_described_checkpoint;

/// The tiny Qwen3.8 documents, NVFP4 and FP8 (the deleted crate's fixtures, carried as
/// configurations: the base writes their tensors from the layout).
const QWEN_TINY: &str =
    include_str!("../../sparkflash-model-deepseek-v41/tests/fixtures/qwen38-tiny/config.json");
const QWEN_TINY_FP8: &str =
    include_str!("../../sparkflash-model-deepseek-v41/tests/fixtures/qwen38-tiny-fp8/config.json");

fn binary() -> Command {
    Command::new(env!("CARGO_BIN_EXE_sparkflash"))
}

/// A tiny text-only Qwen checkpoint: the tensors the nested document's layout plans, with the
/// configuration flattened to the released text-only schema (`model_type: qwen4_exp_text`, no
/// `text_config`). Both releases serve on the base (doc 11 C1, C2).
fn text_only_checkpoint_of(document: &str) -> (tempfile::TempDir, PathBuf) {
    let directory = tempfile::tempdir().expect("tempdir");
    std::fs::write(directory.path().join("config.json"), document).expect("the nested config");
    let architecture = sparkflash_model::Architecture::from_checkpoint_dir(directory.path())
        .expect("the tiny Qwen parses");
    write_described_checkpoint(directory.path(), &architecture, 7, 1)
        .expect("the tiny Qwen checkpoint");
    let nested: Value = serde_json::from_str(document).expect("the tiny document");
    let mut flat = nested["text_config"].clone();
    flat["model_type"] = json!("qwen4_exp_text");
    flat["architectures"] = json!(["Qwen4ExpTextForCausalLM"]);
    // The quantizer is what tells Qwen3.8's two releases apart (D199): a text-only checkpoint
    // carries it at the root as the nested one does.
    for field in [
        "tie_word_embeddings",
        "image_token_id",
        "vision_start_token_id",
        "vision_end_token_id",
        "quantization_config",
    ] {
        flat[field] = nested[field].clone();
    }
    std::fs::write(
        directory.path().join("config.json"),
        flat.to_string().into_bytes(),
    )
    .expect("the text-only config");
    std::fs::write(
        directory.path().join("tokenizer.json"),
        serde_json::to_vec(&tokenizer()).expect("tokenizer"),
    )
    .expect("the tokenizer");
    let path = directory.path().to_path_buf();
    (directory, path)
}

fn text_only_checkpoint() -> (tempfile::TempDir, PathBuf) {
    text_only_checkpoint_of(QWEN_TINY_FP8)
}

/// The flat NVFP4 document names the base's release (D199): without a rank it is refused by
/// name, never served on DeepSeek's reference path.
#[test]
fn a_text_only_qwen_nvfp4_checkpoint_is_the_base_release() {
    let (_directory, checkpoint) = text_only_checkpoint_of(QWEN_TINY);
    let hub_cache = tempfile::tempdir().expect("hub cache");
    let serve = binary()
        .arg("serve")
        .arg("--checkpoint")
        .arg(&checkpoint)
        .arg("--bind")
        .arg("127.0.0.1:0")
        .env("HF_HUB_CACHE", hub_cache.path())
        .output()
        .expect("serve runs");
    let stderr = String::from_utf8_lossy(&serve.stderr);
    assert!(!serve.status.success(), "{stderr}");
    assert!(
        stderr.contains("nvidia/Qwen3.8-Flash-Next-NVFP4 serves on the base as a device group"),
        "{stderr}"
    );
}

fn tokenizer() -> Value {
    // The flat configuration the fixture writes is the tiny Qwen document: it ends at id 2 and
    // names image/vision ids 3, 4 and 5. The tokenizer must agree with every one of them, or the
    // Qwen codec refuses before the arm's own host gate is reached. `tiny()` has one stop id, so
    // the fixture's end-of-text and turn-end spellings share id 2.
    let mut vocab = serde_json::Map::new();
    let specials = [
        ("<|endoftext|>", 2u64),
        ("<|im_end|>", 2),
        ("<|image_pad|>", 3),
        ("<|vision_start|>", 4),
        ("<|vision_end|>", 5),
        ("<|im_start|>", 6),
        ("hello", 7),
        ("world", 8),
        ("user", 9),
        ("assistant", 10),
    ];
    let mut added = Vec::new();
    for (token, id) in specials {
        vocab.insert(token.to_owned(), json!(id));
        if token.starts_with('<') {
            added.push(json!({
                "id": id,
                "content": token,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            }));
        }
    }
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<|endoftext|>"},
    })
}

#[test]
fn a_text_only_qwen_checkpoint_converts_through_the_base() {
    let (_directory, checkpoint) = text_only_checkpoint();
    let output = tempfile::tempdir().expect("output");
    // D89: a fixture process never reads or writes the operator's hub cache.
    let hub_cache = tempfile::tempdir().expect("hub cache");
    let convert = binary()
        .arg("convert")
        .arg("--checkpoint")
        .arg(&checkpoint)
        .arg("--output-dir")
        .arg(output.path())
        // The fixture's two heads do not divide over the release's four ranks.
        .arg("--tp-world-size")
        .arg("1")
        .env("HF_HUB_CACHE", hub_cache.path())
        .output()
        .expect("convert runs");
    assert!(
        convert.status.success(),
        "the text-only Qwen convert failed: {}",
        String::from_utf8_lossy(&convert.stderr)
    );
    assert!(
        output.path().join("rank-0-of-1.bin").is_file(),
        "the base converter wrote no rank file: {}",
        String::from_utf8_lossy(&convert.stdout)
    );
}

/// The flat FP8 document names the base's FP8 release (doc 11 C2a): without a rank it is refused
/// by name, never served on DeepSeek's reference path or the dynamic host path.
#[test]
fn a_text_only_qwen_fp8_checkpoint_is_the_base_release() {
    let (_directory, checkpoint) = text_only_checkpoint();
    let hub_cache = tempfile::tempdir().expect("hub cache");
    let serve = binary()
        .arg("serve")
        .arg("--checkpoint")
        .arg(&checkpoint)
        .arg("--bind")
        .arg("127.0.0.1:0")
        .env("HF_HUB_CACHE", hub_cache.path())
        .output()
        .expect("serve runs");
    let stderr = String::from_utf8_lossy(&serve.stderr);
    assert!(!serve.status.success(), "{stderr}");
    assert!(
        stderr.contains("Qwen/Qwen3.8-Flash-Next-FP8 serves on the base as a device group"),
        "{stderr}"
    );
}

#[test]
fn the_flat_text_fixture_tokenizer_agrees_with_its_configuration() {
    let (_directory, checkpoint) = text_only_checkpoint();
    let architecture = sparkflash_model::Architecture::from_checkpoint_dir(&checkpoint)
        .expect("the flattened text-only document parses");
    QwenCodec::from_path_with_architecture(&checkpoint.join("tokenizer.json"), &architecture)
        .expect("the fixture tokenizer carries the configuration's eos, image and vision ids");
}
