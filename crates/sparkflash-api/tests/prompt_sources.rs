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

//! Every release in the text set opens its prompt by doc 11's precedence, and its layout's
//! `[prompt]` values pass the load checks (P3b). Needs `SPARKFLASH_RELEASE_TEXTS`: a directory
//! holding each release's text files (config, tokenizer, templates), one directory per release
//! revision, at any depth.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use sparkflash_api::dialect::{API_DIALECTS, DialectEntry};
use sparkflash_api::prompt_source::{Origin, SourceInputs, open};
use sparkflash_model::{Architecture, PromptCodec, PromptError};

/// DeepSeek's encoder lives in its own crate; this test checks only that a layout naming it opens.
struct Dsml;

impl PromptCodec for Dsml {
    fn encode_chat(&self, _: &serde_json::Value) -> Result<Vec<u32>, PromptError> {
        Ok(vec![])
    }
    fn encode_text(&self, _: &str, _: bool) -> Result<Vec<u32>, PromptError> {
        Ok(vec![])
    }
    fn decode(&self, _: &[u32]) -> Option<String> {
        None
    }
    fn token_str(&self, _: u32) -> Option<String> {
        None
    }
}

fn open_dsml(_: &Path, _: &Architecture) -> Result<Arc<dyn PromptCodec>, String> {
    Ok(Arc::new(Dsml))
}

const DSML: DialectEntry = DialectEntry {
    name: "dsml",
    variables: &[
        "thinking",
        "enable_thinking",
        "reasoning_effort",
        "drop_thinking",
    ],
    open: open_dsml,
};

fn releases(root: &Path, found: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir()
            && path
                .file_name()
                .is_some_and(|name| name != "tokenizer-compat")
        {
            if path.join("config.json").is_file() && path.join("tokenizer.json").is_file() {
                found.push(path.clone());
            }
            releases(&path, found);
        }
    }
}

#[test]
#[ignore = "needs SPARKFLASH_RELEASE_TEXTS"]
fn every_release_in_the_text_set_opens_its_prompt() {
    let root = std::env::var_os("SPARKFLASH_RELEASE_TEXTS")
        .map(PathBuf::from)
        .expect("SPARKFLASH_RELEASE_TEXTS names the release text set");
    let mut found = Vec::new();
    releases(&root, &mut found);
    found.sort();
    assert!(!found.is_empty(), "no release under {}", root.display());
    let mut dialects = API_DIALECTS.to_vec();
    dialects.push(DSML);
    let mut failures = Vec::new();
    let mut refused = 0;
    for directory in &found {
        let name = directory.strip_prefix(&root).unwrap_or(directory).display();
        let architecture = match Architecture::from_checkpoint_dir(directory) {
            Ok(architecture) => architecture,
            Err(error) => {
                println!("{name}: no architecture ({error})");
                continue;
            }
        };
        if architecture.family == "dory" {
            println!("{name}: Dory builds its own prompt (D172: Dory stays as it is)");
            continue;
        }
        let layout = sparkflash_model::layout::matching(&architecture).expect("layouts load");
        let tokenizer = directory.join("tokenizer.json");
        let inputs = SourceInputs {
            directory,
            tokenizer: &tokenizer,
            architecture: &architecture,
            layout: layout.as_ref(),
            dialects: &dialects,
        };
        match open(&inputs) {
            Ok(source) => {
                println!("{name}: {}", source.origin.boot_line());
                if let Origin::Template { .. } = source.origin {
                    let controls = source.codec.controls().expect("a template has controls");
                    println!(
                        "  switch {:?}, efforts {:?}, can close {}",
                        controls.thinking_switch,
                        controls.efforts.as_ref().map(|effort| &effort.names),
                        controls.can_close
                    );
                }
            }
            // A checkpoint that ships no template and that no layout describes has no stated
            // prompt, and is refused by rule (doc 11 P6, D219: DeepSeek keeps its encoder by ignore_template): the text set carries DeepSeek V4
            // revisions no family serves.
            Err(error) if layout.is_none() && error.contains("ships no chat template") => {
                println!("{name}: refused by rule: {error}");
                refused += 1;
            }
            Err(error) => {
                println!("{name}: REFUSED {error}");
                failures.push(format!("{name}: {error}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
    assert!(
        refused < found.len(),
        "every release was refused: the set describes none"
    );
}
