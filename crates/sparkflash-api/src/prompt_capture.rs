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

//! Prompt captures (milestone 6, PT2): a corpus's prompt ids through a codec, by the chat route's
//! own steps, so two codecs (or a codec and the producer's text) compare case by case.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sparkflash_model::PromptCodec;

use crate::prompt_plan::chat_prompt;

pub const CORPUS_SCHEMA: &str = "sparkflash-prompt-corpus/1";
pub const CAPTURE_SCHEMA: &str = "sparkflash-prompt-capture/1";

/// The cases of a corpus, refusing any other schema.
pub fn corpus_cases(corpus: &Value) -> Result<&Vec<Value>, String> {
    if corpus.get("schema").and_then(Value::as_str) != Some(CORPUS_SCHEMA) {
        return Err(format!("the corpus schema is not {CORPUS_SCHEMA}"));
    }
    corpus
        .get("cases")
        .and_then(Value::as_array)
        .ok_or_else(|| "the corpus has no cases".to_string())
}

/// The sha256 of ids as little-endian u32s.
pub fn ids_sha256(ids: &[u32]) -> String {
    let mut hasher = Sha256::new();
    for id in ids {
        hasher.update(id.to_le_bytes());
    }
    format!("{:x}", hasher.finalize())
}

/// One case's record: `{id, status: "ok", len, ids_sha256, ids}` or
/// `{id, status: "refused", refusal}`.
pub fn case_record(id: &Value, result: Result<Vec<u32>, String>) -> Value {
    match result {
        Ok(ids) => json!({
            "id": id,
            "status": "ok",
            "len": ids.len(),
            "ids_sha256": ids_sha256(&ids),
            "ids": ids,
        }),
        Err(refusal) => json!({"id": id, "status": "refused", "refusal": refusal}),
    }
}

/// Captures a corpus through `codec` by the chat route's steps. A case marked `constrained` runs
/// as on an engine that enforces schemas and forced calls. `about` describes the codec and the
/// release (free text, recorded as given). `reply` is the model's reply format, which opens a
/// forced call.
pub fn capture_codec(
    codec: &dyn PromptCodec,
    corpus: &Value,
    about: Value,
    reply: &crate::reply::Reply,
) -> Result<Value, String> {
    let mut cases = Vec::new();
    for case in corpus_cases(corpus)? {
        let id = case.get("id").ok_or("a corpus case has no id")?;
        let body = case.get("body").ok_or("a corpus case has no body")?;
        let constrained = case
            .get("constrained")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let result =
            chat_prompt(codec, body, constrained, reply).map_err(|error| error.to_string());
        cases.push(case_record(id, result));
    }
    Ok(json!({"schema": CAPTURE_SCHEMA, "about": about, "cases": cases}))
}

/// The first index where two id lists differ (the shorter length when one is a prefix of the
/// other), or `None` when they are equal.
pub fn first_divergence(a: &[u32], b: &[u32]) -> Option<usize> {
    if a == b {
        return None;
    }
    Some(
        a.iter()
            .zip(b)
            .position(|(x, y)| x != y)
            .unwrap_or(a.len().min(b.len())),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn divergence_names_the_first_differing_index() {
        assert_eq!(first_divergence(&[1, 2, 3], &[1, 2, 3]), None);
        assert_eq!(first_divergence(&[1, 2, 3], &[1, 9, 3]), Some(1));
        assert_eq!(first_divergence(&[1, 2], &[1, 2, 3]), Some(2));
    }

    #[test]
    fn records_carry_ids_or_the_refusal() {
        let ok = case_record(&json!("a"), Ok(vec![1, 2]));
        assert_eq!(ok["len"], 2);
        assert_eq!(ok["ids_sha256"], ids_sha256(&[1, 2]));
        let refused = case_record(&json!("b"), Err("tool_choice".into()));
        assert_eq!(refused["status"], "refused");
        assert_eq!(refused["refusal"], "tool_choice");
    }

    #[test]
    fn other_corpus_schemas_are_refused() {
        assert!(corpus_cases(&json!({"schema": "x", "cases": []})).is_err());
    }
}
