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

//! A checkpoint's `generation_config.json`: its stop ids and its stated sampling defaults
//! (doc 11 G1, D174).
//!
//! One reader serves every path: [crate::Architecture::from_checkpoint_dir] takes its
//! end-of-generation union from here, and a server takes the stated sampling defaults. The file
//! is parsed under the config-key census ([crate::coverage]), so a key no reader applies comes
//! back in [GenerationConfig::refusals] by name instead of being dropped.

use std::path::Path;

use serde_json::Value;

use crate::config::{ConfigError, OneOrMany};
use crate::coverage::{ConfigCoverage, read_key, with_recording};

/// The file's name beside `config.json`.
pub const FILE: &str = "generation_config.json";

/// The sampling defaults a checkpoint states; `None` where it states none.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StatedSampling {
    /// `temperature`.
    pub temperature: Option<f32>,
    /// `top_p`.
    pub top_p: Option<f32>,
    /// `top_k`; 0 and -1 both mean no cut.
    pub top_k: Option<i32>,
    /// `min_p`.
    pub min_p: Option<f32>,
    /// `repetition_penalty`.
    pub repetition_penalty: Option<f32>,
}

impl StatedSampling {
    /// The stated values that change what an engine draws: a `min_p` above 0 and a
    /// `repetition_penalty` other than 1, each with its key name.
    #[must_use]
    pub fn departures(&self) -> Vec<&'static str> {
        let mut names = Vec::new();
        if self.min_p.is_some_and(|value| value > 0.0) {
            names.push("min_p");
        }
        if self.repetition_penalty.is_some_and(|value| value != 1.0) {
            names.push("repetition_penalty");
        }
        names
    }
}

/// Keys whose only accepted value is the one that changes nothing, with why.
///
/// The census reads such a key when it holds that value; any other value is a refusal that names
/// it, because applying it would need a feature no engine has.
const IDENTITY_ONLY: &[(&str, IdentityValue, &str)] = &[
    (
        "do_sample",
        IdentityValue::Bool(true),
        "sampling follows each request's temperature; false would make every default greedy",
    ),
    (
        "typical_p",
        IdentityValue::Number(1.0),
        "typical sampling is not implemented",
    ),
    (
        "num_beams",
        IdentityValue::Number(1.0),
        "beam search is not implemented",
    ),
];

#[derive(Clone, Copy)]
enum IdentityValue {
    Bool(bool),
    Number(f64),
}

impl IdentityValue {
    fn holds(self, value: &Value) -> bool {
        match self {
            Self::Bool(expected) => value.as_bool() == Some(expected),
            Self::Number(expected) => value.as_f64() == Some(expected),
        }
    }
}

/// A parsed `generation_config.json`.
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    /// `eos_token_id`, one or many; `None` when absent or null.
    pub eos_token_ids: Option<Vec<u32>>,
    /// `bos_token_id`.
    pub bos_token_id: Option<u32>,
    /// `pad_token_id`.
    pub pad_token_id: Option<u32>,
    /// The sampling defaults it states.
    pub sampling: StatedSampling,
    /// Identity-only keys holding another value: the key and a sentence naming it.
    departures: Vec<(&'static str, String)>,
    /// The census of the file's keys.
    pub coverage: ConfigCoverage,
}

impl GenerationConfig {
    /// Read `dir`'s `generation_config.json`; `None` when the checkpoint ships none.
    ///
    /// # Errors
    /// A read error, malformed JSON, or a stated value out of its range, naming the key.
    pub fn read(dir: &Path) -> Result<Option<Self>, ConfigError> {
        let path = dir.join(FILE);
        if !path.is_file() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(&path)
            .map_err(|error| ConfigError::Json(format!("{}: {error}", path.display())))?;
        Self::from_json(&text)
            .map(Some)
            .map_err(|error| match error {
                ConfigError::Json(message) => {
                    ConfigError::Json(format!("{}: {message}", path.display()))
                }
                ConfigError::Invalid(message) => {
                    ConfigError::Invalid(format!("{}: {message}", path.display()))
                }
            })
    }

    /// Parse a `generation_config.json` document.
    ///
    /// # Errors
    /// Malformed JSON or a stated value out of its range, naming the key.
    pub fn from_json(text: &str) -> Result<Self, ConfigError> {
        let value: Value =
            serde_json::from_str(text).map_err(|error| ConfigError::Json(error.to_string()))?;
        let (parsed, coverage) = with_recording(&value, || Self::parse(&value));
        let mut config = parsed?;
        config.coverage = coverage;
        Ok(config)
    }

    fn parse(value: &Value) -> Result<Self, ConfigError> {
        let eos_token_ids = match read_key(value, "eos_token_id") {
            None | Some(Value::Null) => None,
            Some(field) => Some(
                serde_json::from_value::<OneOrMany<u32>>(field.clone())
                    .map_err(|error| invalid("eos_token_id", &error.to_string()))?
                    .into_vec(),
            ),
        };
        let sampling = StatedSampling {
            temperature: number(
                value,
                "temperature",
                |t| t.is_finite() && t >= 0.0,
                "a finite value at least 0",
            )?,
            top_p: number(value, "top_p", |p| (0.0..=1.0).contains(&p), "in [0, 1]")?,
            top_k: integer(value, "top_k")?,
            min_p: number(value, "min_p", |p| (0.0..=1.0).contains(&p), "in [0, 1]")?,
            repetition_penalty: number(
                value,
                "repetition_penalty",
                |r| r.is_finite() && r > 0.0,
                "a finite value above 0",
            )?,
        };
        let mut departures = Vec::new();
        for (name, identity, why) in IDENTITY_ONLY {
            let Some(field) = value.get(*name) else {
                continue;
            };
            if identity.holds(field) {
                read_key(value, name);
            } else {
                departures.push((
                    *name,
                    format!("generation_config.json {name} = {field}: {why}"),
                ));
                // Read, so the census does not list it a second time as unknown.
                read_key(value, name);
            }
        }
        Ok(Self {
            eos_token_ids,
            bos_token_id: token_id(value, "bos_token_id")?,
            pad_token_id: token_id(value, "pad_token_id")?,
            sampling,
            departures,
            coverage: ConfigCoverage::not_checked(),
        })
    }

    /// Every key this checkpoint states that no reader applies, one sentence each: an unknown
    /// key, or an identity-only key holding another value. `ignored` names keys the model's
    /// profile has chosen to serve without (`sampling.ignore_generation_keys`).
    #[must_use]
    pub fn refusals(&self, ignored: &[String]) -> Vec<String> {
        let waived = |path: &str| ignored.iter().any(|name| name == path);
        let mut refusals: Vec<String> = self
            .departures
            .iter()
            .filter(|(name, _)| !waived(name))
            .map(|(_, sentence)| sentence.clone())
            .collect();
        for unknown in self.coverage.unknown_keys() {
            if !waived(&unknown.path) {
                refusals.push(format!(
                    "generation_config.json {}: no reader applies it",
                    unknown.path
                ));
            }
        }
        refusals
    }
}

fn invalid(key: &str, why: &str) -> ConfigError {
    ConfigError::Invalid(format!("generation_config.json {key}: {why}"))
}

fn number(
    value: &Value,
    key: &str,
    in_range: impl Fn(f32) -> bool,
    range: &str,
) -> Result<Option<f32>, ConfigError> {
    let Some(field) = read_key(value, key) else {
        return Ok(None);
    };
    if field.is_null() {
        return Ok(None);
    }
    let number = field
        .as_f64()
        .ok_or_else(|| invalid(key, &format!("{field} is not a number")))?;
    #[allow(clippy::cast_possible_truncation)]
    let number = number as f32;
    if in_range(number) {
        Ok(Some(number))
    } else {
        Err(invalid(key, &format!("{number} is not {range}")))
    }
}

fn integer(value: &Value, key: &str) -> Result<Option<i32>, ConfigError> {
    let Some(field) = read_key(value, key) else {
        return Ok(None);
    };
    if field.is_null() {
        return Ok(None);
    }
    field
        .as_i64()
        .and_then(|number| i32::try_from(number).ok())
        .filter(|number| *number >= -1)
        .map(Some)
        .ok_or_else(|| invalid(key, &format!("{field} is not -1 or a count")))
}

fn token_id(value: &Value, key: &str) -> Result<Option<u32>, ConfigError> {
    let Some(field) = read_key(value, key) else {
        return Ok(None);
    };
    if field.is_null() {
        return Ok(None);
    }
    field
        .as_u64()
        .and_then(|number| u32::try_from(number).ok())
        .map(Some)
        .ok_or_else(|| invalid(key, &format!("{field} is not a token id")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_every_applied_key() {
        let config = GenerationConfig::from_json(
            r#"{"eos_token_id": [248046, 248044], "bos_token_id": 248044, "pad_token_id": 248044,
                "temperature": 0.7, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                "repetition_penalty": 1.0}"#,
        )
        .expect("a generation config");
        assert_eq!(config.eos_token_ids, Some(vec![248_046, 248_044]));
        assert_eq!(config.bos_token_id, Some(248_044));
        assert_eq!(config.pad_token_id, Some(248_044));
        assert_eq!(
            config.sampling,
            StatedSampling {
                temperature: Some(0.7),
                top_p: Some(0.95),
                top_k: Some(20),
                min_p: Some(0.0),
                repetition_penalty: Some(1.0),
            }
        );
        assert!(config.sampling.departures().is_empty());
        assert!(config.refusals(&[]).is_empty());
    }

    #[test]
    fn one_eos_id_reads_as_a_list_and_null_as_none() {
        let one = GenerationConfig::from_json(r#"{"eos_token_id": 1}"#).expect("one id");
        assert_eq!(one.eos_token_ids, Some(vec![1]));
        let null = GenerationConfig::from_json(r#"{"eos_token_id": null}"#).expect("null");
        assert_eq!(null.eos_token_ids, None);
    }

    #[test]
    fn an_absent_file_is_none() {
        let directory = std::env::temp_dir().join(format!(
            "sparkflash-generation-absent-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&directory).expect("a temp directory");
        assert!(
            GenerationConfig::read(&directory)
                .expect("no error")
                .is_none()
        );
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn an_out_of_range_value_is_refused_by_name() {
        for (document, key) in [
            (r#"{"top_p": 1.5}"#, "top_p"),
            (r#"{"temperature": -0.1}"#, "temperature"),
            (r#"{"top_k": -2}"#, "top_k"),
            (r#"{"min_p": 2}"#, "min_p"),
            (r#"{"repetition_penalty": 0}"#, "repetition_penalty"),
            (r#"{"eos_token_id": "x"}"#, "eos_token_id"),
        ] {
            let error = GenerationConfig::from_json(document)
                .expect_err("an out-of-range value")
                .to_string();
            assert!(error.contains(key), "{document}: {error}");
        }
    }

    #[test]
    fn metadata_and_identity_keys_raise_no_refusal() {
        // Every key the shipped releases write (the doc 11 G0 census), at its shipped value.
        let config = GenerationConfig::from_json(
            r#"{"_from_model_config": true, "transformers_version": "4.57.6", "do_sample": true,
                "typical_p": 1.0, "num_beams": 1, "bos_token_id": 1, "eos_token_id": [2, 11],
                "pad_token_id": 11, "temperature": 1.0, "top_k": 0, "top_p": 0.95}"#,
        )
        .expect("a generation config");
        assert!(
            config.refusals(&[]).is_empty(),
            "{:?}",
            config.refusals(&[])
        );
    }

    #[test]
    fn an_unknown_or_non_identity_key_is_listed_by_name() {
        let config = GenerationConfig::from_json(
            r#"{"max_new_tokens": 512, "do_sample": false, "top_p": 0.9}"#,
        )
        .expect("a generation config");
        let refusals = config.refusals(&[]);
        assert_eq!(refusals.len(), 2, "{refusals:?}");
        assert!(
            refusals
                .iter()
                .any(|sentence| sentence.contains("max_new_tokens"))
        );
        assert!(
            refusals
                .iter()
                .any(|sentence| sentence.contains("do_sample"))
        );

        let waived = config.refusals(&["max_new_tokens".to_owned()]);
        assert_eq!(waived.len(), 1, "{waived:?}");
        assert!(waived[0].contains("do_sample"));
        let both = config.refusals(&["max_new_tokens".to_owned(), "do_sample".to_owned()]);
        assert!(both.is_empty(), "{both:?}");
    }

    #[test]
    fn a_penalty_or_min_p_is_a_departure() {
        let config = GenerationConfig::from_json(r#"{"min_p": 0.05, "repetition_penalty": 1.1}"#)
            .expect("a generation config");
        assert_eq!(
            config.sampling.departures(),
            ["min_p", "repetition_penalty"]
        );
    }
}
