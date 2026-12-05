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

//! The corpus gate (doc 11 P4): a checkpoint's template, as the server renders it, equals the
//! producer's rendering on every corpus case. The producer side is committed under
//! proof/prompt/producer/ (scripts/producer-render.py fixture: each case's text as a SHA-256, or
//! its refusal). The release files themselves are not committed: `SPARKFLASH_RELEASE_TEXTS`
//! names a directory holding them, one directory per release revision at any depth, and every
//! fixture must find its release there (same template and tokenizer_config.json bytes).

use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};
use sparkflash_api::chat_template::Clock;
use sparkflash_api::template_codec::{TemplateCodec, TemplateOptions, render_corpus};
use sparkflash_model::chat_files::ChatTemplates;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_json(path: &Path) -> Value {
    let bytes = std::fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    serde_json::from_slice(&bytes).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

/// Each directory under `root` that ships a chat template, with its template's and
/// tokenizer_config.json's hashes.
fn releases(root: &Path, found: &mut Vec<(PathBuf, String, Option<String>)>) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir()
            || path
                .file_name()
                .is_some_and(|name| name == "tokenizer-compat")
        {
            continue;
        }
        if path.join("tokenizer.json").is_file()
            && let Ok(Some(templates)) = ChatTemplates::from_checkpoint_dir(&path)
        {
            let template = sha256(&std::fs::read(&templates.file).expect("the template reads"));
            let config = std::fs::read(path.join("tokenizer_config.json"))
                .ok()
                .map(|bytes| sha256(&bytes));
            found.push((path.clone(), template, config));
        }
        releases(&path, found);
    }
}

#[test]
#[ignore = "needs SPARKFLASH_RELEASE_TEXTS"]
fn every_release_template_renders_the_corpus_as_its_producer_does() {
    let root = std::env::var_os("SPARKFLASH_RELEASE_TEXTS")
        .map(PathBuf::from)
        .expect("SPARKFLASH_RELEASE_TEXTS names the release text set");
    let corpus = read_json(&repo().join("proof/prompt/corpus.json"));
    let mut found = Vec::new();
    releases(&root, &mut found);
    let mut fixtures: Vec<PathBuf> = std::fs::read_dir(repo().join("proof/prompt/producer"))
        .expect("proof/prompt/producer")
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "json")
        })
        .collect();
    fixtures.sort();
    assert!(!fixtures.is_empty(), "no producer fixture");
    let mut failures = Vec::new();
    for path in &fixtures {
        let fixture = read_json(path);
        assert_eq!(
            fixture["schema"],
            "sparkflash-prompt-producer/1",
            "{}",
            path.display()
        );
        let release = fixture["release"].as_str().expect("a release name");
        let template = fixture["template_sha256"]
            .as_str()
            .expect("a template hash");
        let config = fixture["tokenizer_config_sha256"].as_str();
        let matching: Vec<&PathBuf> = found
            .iter()
            .filter(|(_, t, c)| t == template && c.as_deref() == config)
            .map(|(directory, _, _)| directory)
            .collect();
        if matching.is_empty() {
            failures.push(format!(
                "{release}: no release under {} has its files",
                root.display()
            ));
            continue;
        }
        let options = TemplateOptions {
            clock: Clock::Fixed(fixture["now"].as_i64().unwrap_or(0)),
            ..TemplateOptions::default()
        };
        for directory in matching {
            let codec = TemplateCodec::open(
                directory,
                &directory.join("tokenizer.json"),
                options.clone(),
            )
            .unwrap_or_else(|error| panic!("{release}: {error}"));
            let rendered = render_corpus(&codec, &corpus).expect("the corpus renders");
            let producer = fixture["cases"].as_array().expect("cases");
            assert_eq!(rendered.len(), producer.len(), "{release}: case count");
            let mut differing = 0;
            for (ours, theirs) in rendered.iter().zip(producer) {
                assert_eq!(ours["id"], theirs["id"], "{release}: case order");
                let ours_said = match (ours.get("text"), ours.get("refused")) {
                    (Some(text), _) => {
                        format!("text {}", sha256(text.as_str().expect("text").as_bytes()))
                    }
                    (None, Some(refused)) => format!("refused {refused}"),
                    _ => unreachable!("a case renders or refuses"),
                };
                let theirs_said = match (theirs.get("text_sha256"), theirs.get("refused")) {
                    (Some(hash), _) => format!("text {}", hash.as_str().expect("a hash")),
                    (None, Some(refused)) => format!("refused {refused}"),
                    _ => panic!("{release}: a fixture case has neither text nor refusal"),
                };
                if ours_said != theirs_said {
                    differing += 1;
                    failures.push(format!(
                        "{release} {}: server {ours_said}, producer {theirs_said}",
                        ours["id"]
                    ));
                }
            }
            println!(
                "{release} ({}): {} of {} cases equal",
                directory.strip_prefix(&root).unwrap_or(directory).display(),
                producer.len() - differing,
                producer.len()
            );
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn the_producer_fixtures_are_well_formed() {
    let corpus = read_json(&repo().join("proof/prompt/corpus.json"));
    let ids: Vec<&Value> = corpus["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(|case| &case["id"])
        .collect();
    for entry in std::fs::read_dir(repo().join("proof/prompt/producer")).expect("fixtures") {
        let path = entry.expect("an entry").path();
        let fixture = read_json(&path);
        assert_eq!(
            fixture["schema"],
            "sparkflash-prompt-producer/1",
            "{}",
            path.display()
        );
        let cases: Vec<&Value> = fixture["cases"]
            .as_array()
            .expect("cases")
            .iter()
            .map(|case| &case["id"])
            .collect();
        assert_eq!(
            cases,
            ids,
            "{}: the corpus's cases, in order",
            path.display()
        );
    }
}
