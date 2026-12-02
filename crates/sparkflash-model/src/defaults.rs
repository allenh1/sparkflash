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

//! The serving defaults DeepSeek measured, and the citation an arm needs to depart from one.
//!
//! The numbers live in `sparkflash-deepseek-forward`; this table is their one description for
//! the rest of the tree, with the line that states each. An arm's carried profile may override
//! one only when the same TOML section (or the document root) carries
//! `measured = "docs/…"` naming where the replacement was measured. [crate::ModelProfile]
//! refuses the override otherwise, before any device is opened.

use crate::profile::{ModelProfile, ProfileError};

/// A default's value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DefaultValue {
    /// A count of rows, sequences or positions.
    Count(usize),
    /// A wall-clock cost in milliseconds.
    Milliseconds(f64),
}

impl DefaultValue {
    /// The count this value holds, when it holds one.
    #[must_use]
    pub const fn count(self) -> Option<usize> {
        match self {
            Self::Count(count) => Some(count),
            Self::Milliseconds(_) => None,
        }
    }
}

impl std::fmt::Display for DefaultValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Count(count) => write!(f, "{count}"),
            Self::Milliseconds(ms) => write!(f, "{ms}"),
        }
    }
}

/// One DeepSeek default: its profile key, value, the line that states it, and the typed field
/// an arm's profile writes when it departs from it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Defaults {
    /// The typed profile key (`section.field`).
    pub key: &'static str,
    /// The measured value.
    pub value: DefaultValue,
    /// The source that states it, as `file:line`, inside this tree.
    pub site: &'static str,
    /// The section the override and its `measured` key live in.
    pub section: &'static str,
    /// What the default governs, in one sentence.
    pub note: &'static str,
}

/// DeepSeek's scheduler and serving defaults, read from `sparkflash-deepseek-forward`, or from
/// `sparkflash-runtime` where the shared scheduler moved the constant.
///
/// Three entries (`speculation.step_ms`, `speculation.seq_ms` and
/// `speculation.band_rows`) name engine constants with no profile field of their own; the field
/// that moves them is `speculation.batch_spec_cost`, and [check_profile] requires the same
/// citation for it.
pub const DEFAULTS: &[Defaults] = &[
    Defaults {
        key: "prefill.chunk",
        value: DefaultValue::Count(4096),
        site: "crates/sparkflash-deepseek-forward/src/tp4_forward.rs:17454-17460",
        section: "prefill",
        note: "The rows one idle prompt chunk takes; 4096 by the sweep at :17455.",
    },
    Defaults {
        key: "prefill.chunk_busy",
        value: DefaultValue::Count(2048),
        site: "crates/sparkflash-deepseek-forward/src/tp4_forward/batch.rs:84-92",
        section: "prefill",
        note: "The rows one prompt chunk takes while another sequence decodes.",
    },
    Defaults {
        key: "runtime.rows",
        value: DefaultValue::Count(64),
        site: "crates/sparkflash-deepseek-forward/src/tp4_forward/rows.rs:44",
        section: "runtime",
        note: "The most rows one decode or verify step takes (R_MAX).",
    },
    Defaults {
        key: "runtime.queue_depth",
        value: DefaultValue::Count(64),
        site: "crates/sparkflash-runtime/src/tick.rs:42",
        section: "runtime",
        note: "The sequences that may wait for a lane past the lanes themselves (QUEUE).",
    },
    Defaults {
        key: "speculation.band_rows",
        value: DefaultValue::Count(16),
        site: "crates/sparkflash-runtime/src/tick.rs:54",
        section: "speculation",
        note: "The rows at which the shared step's cost model bends (BAND_ROWS).",
    },
    Defaults {
        key: "speculation.step_ms",
        value: DefaultValue::Milliseconds(27.0),
        site: "crates/sparkflash-deepseek-forward/src/tp4_forward/spec.rs:1669-1677",
        section: "speculation",
        note: "The flat band's fixed part for a one-sequence step (STEP_COST.step_ms).",
    },
    Defaults {
        key: "speculation.row_ms",
        value: DefaultValue::Milliseconds(4.0),
        site: "crates/sparkflash-deepseek-forward/src/tp4_forward/spec.rs:1669-1677",
        section: "speculation",
        note: "Each verified row's cost on the flat band (STEP_COST.row_ms).",
    },
    Defaults {
        key: "speculation.seq_ms",
        value: DefaultValue::Milliseconds(2.3),
        site: "crates/sparkflash-runtime/src/tick.rs:56",
        section: "speculation",
        note: "Each sequence past the first in a shared step (SEQ_MS).",
    },
];

impl Defaults {
    /// The typed field this default describes, when the profile has one.
    #[must_use]
    pub const fn field(self) -> &'static str {
        self.key
    }
}

impl DefaultValue {
    /// Whether a profile document's value for this key is the measured default.
    fn matches_toml(self, value: &toml::Value) -> bool {
        match (self, value) {
            (Self::Count(count), toml::Value::Integer(found)) => {
                usize::try_from(*found).is_ok_and(|found| found == count)
            }
            (Self::Count(count), toml::Value::String(found)) => {
                found.parse::<usize>().is_ok_and(|found| found == count)
            }
            (Self::Milliseconds(ms), toml::Value::Integer(found)) => *found as f64 == ms,
            (Self::Milliseconds(ms), toml::Value::Float(found)) => *found == ms,
            (Self::Milliseconds(ms), toml::Value::String(found)) => {
                found.parse::<f64>().is_ok_and(|found| found == ms)
            }
            _ => false,
        }
    }
}

/// Refuse a profile override of a [DEFAULTS] entry that carries no measurement citation.
///
/// # Errors
/// An override of a table entry whose section (or the document root) has no
/// `measured = "docs/…"` string, or one that names something else.
pub fn check_profile(_profile: &ModelProfile, text: &str) -> Result<(), ProfileError> {
    let document: toml::Value = toml::from_str(text)
        .map_err(|error| ProfileError::Parse(format!("the profile's TOML: {error}")))?;
    // The cost model is the field that moves the three `speculation` constants the table
    // records (`band_rows`, `step_ms` and `seq_ms`), so setting it is a departure from a
    // measured default even though it is not a column of its own.
    if let Some(value) = document
        .get("speculation")
        .and_then(|section| section.get("batch_spec_cost"))
    {
        let citation = document
            .get("speculation")
            .and_then(|section| section.get("measured"))
            .or_else(|| document.get("measured"));
        match citation {
            Some(toml::Value::String(citation)) if citation.starts_with("docs/") => {}
            Some(toml::Value::String(citation)) => {
                return Err(ProfileError::Invalid(format!(
                    "speculation.batch_spec_cost = {value} overrides DeepSeek's measured cost model; its measured = {citation:?} is not a docs/… path"
                )));
            }
            Some(_) => {
                return Err(ProfileError::Invalid(
                    "speculation.batch_spec_cost overrides DeepSeek's measured cost model; measured must be a \"docs/…\" string".to_owned(),
                ));
            }
            None => {
                return Err(ProfileError::Invalid(
                    "speculation.batch_spec_cost overrides DeepSeek's measured cost model; add measured = \"docs/…\" under [speculation] naming the measurement".to_owned(),
                ));
            }
        }
    }
    for default in DEFAULTS {
        let Some((section, field)) = default.key.split_once('.') else {
            continue;
        };
        let Some(value) = document.get(section).and_then(|section| section.get(field)) else {
            continue;
        };
        if default.value.matches_toml(value) {
            continue;
        }
        let section = document.get(default.section);
        let citation = section
            .and_then(|section| section.get("measured"))
            .or_else(|| document.get("measured"));
        let message = match citation {
            Some(toml::Value::String(citation)) if citation.starts_with("docs/") => continue,
            Some(toml::Value::String(citation)) => format!(
                "{} = {value} overrides DeepSeek's measured default {} ({}); its measured = {citation:?} is not a docs/… path",
                default.key, default.value, default.site
            ),
            Some(_) => format!(
                "{} = {value} overrides DeepSeek's measured default {} ({}); measured must be a \"docs/…\" string",
                default.key, default.value, default.site
            ),
            None => format!(
                "{} = {value} overrides DeepSeek's measured default {} ({}); add measured = \"docs/…\" under [{}] naming the measurement",
                default.key, default.value, default.site, default.section
            ),
        };
        return Err(ProfileError::Invalid(message));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_states_the_eight_deepseek_values_and_their_sites() {
        let get = |key: &str| {
            DEFAULTS
                .iter()
                .find(|default| default.key == key)
                .unwrap_or_else(|| panic!("{key} is not stated"))
        };
        assert_eq!(get("prefill.chunk").value, DefaultValue::Count(4096));
        assert_eq!(get("prefill.chunk_busy").value, DefaultValue::Count(2048));
        assert_eq!(get("runtime.rows").value, DefaultValue::Count(64));
        assert_eq!(get("runtime.queue_depth").value, DefaultValue::Count(64));
        assert_eq!(get("speculation.band_rows").value, DefaultValue::Count(16));
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(std::path::Path::parent)
            .expect("the workspace root");
        for default in DEFAULTS {
            let (file, range) = default
                .site
                .split_once(':')
                .unwrap_or_else(|| panic!("{} has no cited line", default.key));
            let cited = std::fs::read_to_string(root.join(file))
                .unwrap_or_else(|error| panic!("{} cites {file}: {error}", default.key));
            let lines = cited.lines().count();
            let (start, end) = range
                .split_once('-')
                .map_or((range, range), |(start, end)| (start, end));
            let start = start
                .parse::<usize>()
                .unwrap_or_else(|error| panic!("{} cites {file}:{range}: {error}", default.key));
            let end = end
                .parse::<usize>()
                .unwrap_or_else(|error| panic!("{} cites {file}:{range}: {error}", default.key));
            assert!(
                start >= 1 && start <= end && end <= lines,
                "{} cites {file}:{range}, outside the file's {lines} lines",
                default.key
            );
            assert!(
                !default.note.trim().is_empty(),
                "{} has no note",
                default.key
            );
            assert_eq!(default.field(), default.key);
        }
    }

    #[test]
    fn an_override_equal_to_the_default_needs_no_citation() {
        let profile = ModelProfile::from_toml("[prefill]\nchunk = 4096\n").expect("the default");
        assert_eq!(profile.prefill.chunk, Some(4096));
    }

    #[test]
    fn an_override_without_a_measured_key_is_refused_by_name() {
        let error =
            ModelProfile::from_toml("[prefill]\nchunk = 2048\n").expect_err("an uncited override");
        let text = error.to_string();
        assert!(text.contains("prefill.chunk"), "{text}");
        assert!(text.contains("measured"), "{text}");
        assert!(text.contains("docs/"), "{text}");
        assert!(text.contains("[prefill]"), "{text}");
    }

    #[test]
    fn an_override_with_a_measured_citation_parses() {
        let profile = ModelProfile::from_toml(
            "[prefill]\nchunk = 2048\nmeasured = \"docs/performance.md#chunk\"\n",
        )
        .expect("a cited override");
        assert_eq!(profile.prefill.chunk, Some(2048));
        assert_eq!(
            profile.prefill.measured.as_deref(),
            Some("docs/performance.md#chunk")
        );
    }

    #[test]
    fn a_measured_key_that_is_not_a_docs_path_is_refused_by_name() {
        let error = ModelProfile::from_toml("[runtime]\nrows = 32\nmeasured = \"./notes.txt\"\n")
            .expect_err("a citation outside docs");
        let text = error.to_string();
        assert!(text.contains("runtime.rows"), "{text}");
        assert!(text.contains("docs/"), "{text}");
    }

    #[test]
    fn a_root_measured_key_cites_the_whole_document() {
        let profile = ModelProfile::from_toml(
            "measured = \"docs/performance.md#rows\"\n[prefill]\nchunk = 2048\n",
        )
        .expect("a root citation");
        assert_eq!(profile.prefill.chunk, Some(2048));
    }

    #[test]
    fn a_speculation_cost_override_needs_its_citation() {
        let error = ModelProfile::from_toml("[speculation]\nrow_ms = \"0.75\"\n")
            .expect_err("an uncited cost override");
        let text = error.to_string();
        assert!(text.contains("speculation.row_ms"), "{text}");
        assert!(text.contains("measured"), "{text}");
    }

    #[test]
    fn a_speculation_override_takes_its_citation_under_the_section() {
        // The refusal names `[speculation]`, so the section must accept the field it asks for.
        let profile = ModelProfile::from_toml(
            "[speculation]\nrow_ms = \"0.75\"\nmeasured = \"docs/performance.md#row\"\n",
        )
        .expect("the section's own citation parses");
        assert_eq!(profile.speculation.row_ms.as_deref(), Some("0.75"));
        assert_eq!(
            profile.speculation.measured.as_deref(),
            Some("docs/performance.md#row")
        );
    }

    #[test]
    fn a_speculation_cost_model_needs_its_own_citation() {
        let error = ModelProfile::from_toml("[speculation]\nbatch_spec_cost = \"27,4,0,0,2.3\"\n")
            .expect_err("an uncited cost model");
        let text = error.to_string();
        assert!(text.contains("batch_spec_cost"), "{text}");
        assert!(text.contains("[speculation]"), "{text}");
        let profile = ModelProfile::from_toml(
            "[speculation]\nbatch_spec_cost = \"27,4,0,0,2.3\"\nmeasured = \"docs/performance.md#cost\"\n",
        )
        .expect("a cited cost model");
        assert_eq!(
            profile.speculation.batch_spec_cost.as_deref(),
            Some("27,4,0,0,2.3")
        );
    }
}
