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

//! The settings schema the console draws its forms from.
//!
//! A configuration document (the lead's `SparkConfig`, the console's own file) is a tree of
//! values. A [`Schema`] says, for every leaf of that tree, what the console shows for it: a
//! label, a control, what the value is, whether to change it, and when it matters at all. The
//! console holds no form of its own: it draws whatever the schema lists, so a setting that
//! is added to a configuration type and not described here has no control, and [`check`]
//! (which each owner runs as a test against its default document) says so by name.
//!
//! Three rules are checked, because the console promises them to its user:
//!
//! - every leaf of the document has a setting, so everything can be changed in the console;
//! - every setting says what it is, and a switch also says whether to turn it on;
//! - a setting is shown only [`when`](Setting::when) it applies, and what it depends on exists.

use serde::Serialize;
use serde_json::Value;

/// A group of settings under one heading.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Section {
    /// The id settings name in [`Setting::section`].
    pub id: &'static str,
    /// The heading.
    pub title: &'static str,
    /// One sentence under the heading.
    pub blurb: &'static str,
}

/// One value a [`Kind::Choice`] offers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Choice {
    /// The stored value.
    pub value: &'static str,
    /// What the control shows.
    pub label: &'static str,
    /// What picking it does.
    pub help: &'static str,
}

/// The control a setting is edited with.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Kind {
    /// On or off.
    Toggle,
    /// A whole number.
    Integer {
        /// The least value accepted.
        min: Option<i64>,
        /// The greatest value accepted.
        max: Option<i64>,
        /// The unit shown after the field, empty for none.
        unit: &'static str,
    },
    /// A number with a fraction.
    Number {
        /// The least value accepted.
        min: Option<f64>,
        /// The greatest value accepted.
        max: Option<f64>,
        /// The unit shown after the field, empty for none.
        unit: &'static str,
    },
    /// One line of text.
    Text {
        /// An example shown in the empty field.
        placeholder: &'static str,
    },
    /// A path on a machine's file system.
    Path {
        /// An example shown in the empty field.
        placeholder: &'static str,
    },
    /// One of a fixed set of values.
    Choice {
        /// The values.
        options: &'static [Choice],
    },
    /// A list of text values.
    List {
        /// What one entry is, e.g. "host name".
        item: &'static str,
    },
    /// Names and their text values.
    Map {
        /// What a name is, e.g. "variable".
        key: &'static str,
    },
    /// The cluster's node table: one row a rank.
    Nodes,
}

/// When a changed value takes effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Applies {
    /// At once.
    Live,
    /// When the process that owns the document restarts.
    Restart,
    /// The next time the model is launched.
    Launch,
}

/// A condition a setting's relevance depends on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "test", rename_all = "snake_case")]
pub enum Cond {
    /// The value at `path` reads as `value` (see [`text_of`]).
    Is {
        /// The other setting's path.
        path: &'static str,
        /// The text it must read as.
        value: &'static str,
    },
    /// The value at `path` does not read as `value`.
    IsNot {
        /// The other setting's path.
        path: &'static str,
        /// The text it must not read as.
        value: &'static str,
    },
    /// The value at `path` is on: true, a number other than zero, or text, a list or a map
    /// that is not empty.
    On {
        /// The other setting's path.
        path: &'static str,
    },
    /// The value at `path` is not on.
    Off {
        /// The other setting's path.
        path: &'static str,
    },
    /// The owner reports the named fact as true (see [`Schema::facts`]).
    Fact {
        /// The fact's name.
        name: &'static str,
    },
    /// The owner reports the named fact as false.
    NoFact {
        /// The fact's name.
        name: &'static str,
    },
}

/// How a value kept as text in a map of variables reads as a control's value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Variable {
    /// What the process does when the variable is not set, as the control shows it: `"on"` or
    /// `"off"` for a switch, the value's own text otherwise, empty when there is none.
    pub unset: &'static str,
    /// The text stored for a switch that is on.
    pub on: &'static str,
    /// The text stored for a switch that is off.
    pub off: &'static str,
}

/// One setting.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Setting {
    /// Where the value lives in the document, dot separated: `runtime.max_concurrency`. A
    /// [`Setting::variable`] names one entry of a map: `network.env.SPARKFLASH_WARMUP`.
    pub path: &'static str,
    /// The [`Section::id`] it is listed under.
    pub section: &'static str,
    /// The control's label.
    pub label: &'static str,
    /// The control.
    pub kind: Kind,
    /// The tooltip's first part: what the value is and what it changes.
    pub help: &'static str,
    /// The tooltip's second part: what to set it to. A switch must say whether to turn it on.
    pub advice: &'static str,
    /// Every condition that must hold for the setting to be shown. Empty is always.
    pub when: &'static [Cond],
    /// When a change takes effect.
    pub applies: Applies,
    /// The value may be left unset, and the owner then picks it.
    pub optional: bool,
    /// Set for a value kept as text in a map of variables, where a missing entry means the
    /// process's own default.
    pub variable: Option<Variable>,
}

/// A fact the owner reports beside its document, for [`Cond::Fact`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Fact {
    /// The name conditions use.
    pub name: &'static str,
    /// What it says when true, as the console words a hidden setting's reason.
    pub meaning: &'static str,
}

/// Everything the console needs to draw one document's settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Schema {
    /// The headings, in order.
    pub sections: &'static [Section],
    /// The settings, in order within their sections.
    pub settings: &'static [Setting],
    /// The facts conditions may name.
    pub facts: &'static [Fact],
}

/// The value at a dot-separated `path`, when the document has one.
#[must_use]
pub fn value_at<'a>(document: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.')
        .try_fold(document, |value, key| value.as_object()?.get(key))
}

/// How a value reads in a [`Cond::Is`]: text as itself, a number or a switch as written, and
/// anything missing or null as the empty text.
#[must_use]
pub fn text_of(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(other) => other.to_string(),
    }
}

/// Whether a value is on, for [`Cond::On`].
#[must_use]
pub fn is_on(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(on)) => *on,
        Some(Value::Number(number)) => number.as_f64().is_some_and(|number| number != 0.0),
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(entries)) => !entries.is_empty(),
    }
}

/// Whether one condition holds for `document` and the owner's true `facts`.
#[must_use]
pub fn holds(cond: &Cond, document: &Value, facts: &[&str]) -> bool {
    match cond {
        Cond::Is { path, value } => text_of(value_at(document, path)) == *value,
        Cond::IsNot { path, value } => text_of(value_at(document, path)) != *value,
        Cond::On { path } => is_on(value_at(document, path)),
        Cond::Off { path } => !is_on(value_at(document, path)),
        Cond::Fact { name } => facts.contains(name),
        Cond::NoFact { name } => !facts.contains(name),
    }
}

/// Whether `setting` is shown for `document` and the owner's true `facts`.
#[must_use]
pub fn relevant(setting: &Setting, document: &Value, facts: &[&str]) -> bool {
    setting.when.iter().all(|cond| holds(cond, document, facts))
}

/// Every leaf of `document`, as a dot-separated path. A list is a leaf; an empty map is one too,
/// since nothing below it names a value.
#[must_use]
pub fn leaves(document: &Value) -> Vec<String> {
    fn walk(value: &Value, prefix: &str, out: &mut Vec<String>) {
        match value.as_object() {
            Some(entries) if !entries.is_empty() => {
                for (key, value) in entries {
                    let path = if prefix.is_empty() {
                        key.clone()
                    } else {
                        format!("{prefix}.{key}")
                    };
                    walk(value, &path, out);
                }
            }
            _ => out.push(prefix.to_owned()),
        }
    }
    let mut out = Vec::new();
    walk(document, "", &mut out);
    out
}

/// The fewest characters a tooltip may explain itself in.
pub const HELP_MIN: usize = 40;

/// What breaks the console's promises in `schema`, checked against the owner's default
/// `document`. Empty when it keeps them all.
#[must_use]
pub fn check(schema: &Schema, document: &Value) -> Vec<String> {
    let mut problems = Vec::new();
    let known = |path: &str| schema.settings.iter().any(|setting| setting.path == path);
    for (index, setting) in schema.settings.iter().enumerate() {
        let path = setting.path;
        if schema.settings[..index]
            .iter()
            .any(|other| other.path == path)
        {
            problems.push(format!("{path}: listed twice"));
        }
        if !schema
            .sections
            .iter()
            .any(|section| section.id == setting.section)
        {
            problems.push(format!("{path}: unknown section {:?}", setting.section));
        }
        if setting.label.trim().is_empty() {
            problems.push(format!("{path}: no label"));
        }
        if setting.help.trim().len() < HELP_MIN {
            problems.push(format!(
                "{path}: the tooltip must say what this is in at least {HELP_MIN} characters"
            ));
        }
        if setting.advice.trim().is_empty() {
            problems.push(format!("{path}: the tooltip gives no recommendation"));
        }
        if let Kind::Choice { options } = setting.kind {
            if options.is_empty() {
                problems.push(format!("{path}: a choice with nothing to choose"));
            }
            for option in options {
                if option.help.trim().is_empty() {
                    problems.push(format!(
                        "{path}: choice {:?} is not explained",
                        option.value
                    ));
                }
            }
        }
        for cond in setting.when {
            match cond {
                Cond::Is { path: other, .. }
                | Cond::IsNot { path: other, .. }
                | Cond::On { path: other }
                | Cond::Off { path: other } => {
                    if !known(other) {
                        problems.push(format!(
                            "{path}: depends on {other}, which is not a setting"
                        ));
                    }
                    if other == &path {
                        problems.push(format!("{path}: depends on itself"));
                    }
                }
                Cond::Fact { name } | Cond::NoFact { name } => {
                    if !schema.facts.iter().any(|fact| fact.name == *name) {
                        problems.push(format!("{path}: depends on unknown fact {name:?}"));
                    }
                }
            }
        }
        // A setting names a value the document has. A variable lives in a map the document has;
        // an optional value may be absent from the default document.
        let anchor = if setting.variable.is_some() {
            path.rsplit_once('.').map_or(path, |(parent, _)| parent)
        } else {
            path
        };
        if value_at(document, anchor).is_none() && !(setting.optional && setting.variable.is_none())
        {
            problems.push(format!("{path}: the document has no {anchor}"));
        }
    }
    for leaf in leaves(document) {
        let covered = schema.settings.iter().any(|setting| {
            setting.path == leaf
                || (matches!(
                    setting.kind,
                    Kind::Map { .. } | Kind::List { .. } | Kind::Nodes
                ) && leaf.starts_with(&format!("{}.", setting.path)))
        });
        if !covered {
            problems.push(format!(
                "{leaf}: a value with no setting, so the console cannot change it"
            ));
        }
    }
    problems
}

/// Reads a secret from a file that only its owner can read, trimmed.
///
/// Both the console and the lead keep their secrets (API keys, passwords, the agent's shared
/// secret) in such files; this is the one reader, so the rule is the same on both.
///
/// # Errors
/// A file that is missing, readable by other accounts, or empty. The text names the file and,
/// for a file that is too open, the command that fixes it.
pub fn read_secret_file(path: &std::path::Path) -> Result<String, String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(path)
            .map_err(|error| format!("cannot read {}: {error}", path.display()))?
            .permissions()
            .mode();
        if mode & 0o077 != 0 {
            return Err(format!(
                "{} can be read by other accounts (mode {:o}); run chmod 600 on it",
                path.display(),
                mode & 0o777
            ));
        }
    }
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    let secret = text.trim();
    if secret.is_empty() {
        return Err(format!("{} is empty", path.display()));
    }
    Ok(secret.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const SECTIONS: &[Section] = &[Section {
        id: "main",
        title: "Main",
        blurb: "Everything.",
    }];

    const fn setting(path: &'static str, kind: Kind, when: &'static [Cond]) -> Setting {
        Setting {
            path,
            section: "main",
            label: "A value",
            kind,
            help: "What this value is, at enough length to mean something to a reader.",
            advice: "Leave it on.",
            when,
            applies: Applies::Live,
            optional: false,
            variable: None,
        }
    }

    #[test]
    fn a_leaf_without_a_setting_is_named() {
        let schema = Schema {
            sections: SECTIONS,
            settings: &const { [setting("a.on", Kind::Toggle, &[])] },
            facts: &[],
        };
        let problems = check(&schema, &json!({"a": {"on": true, "size": 4}}));
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].starts_with("a.size:"), "{problems:?}");
    }

    #[test]
    fn a_short_tooltip_and_a_missing_recommendation_are_refused() {
        let mut bare = setting("a.on", Kind::Toggle, &[]);
        bare.help = "A switch.";
        bare.advice = "";
        let settings = [bare];
        let schema = Schema {
            sections: SECTIONS,
            // The check reads a static schema; a test's is leaked to make one.
            settings: Box::leak(Box::new(settings)),
            facts: &[],
        };
        let problems = check(&schema, &json!({"a": {"on": true}}));
        assert_eq!(problems.len(), 2, "{problems:?}");
    }

    #[test]
    fn relevance_follows_the_document_and_the_facts() {
        const WHEN: &[Cond] = &[
            Cond::On { path: "pool.addr" },
            Cond::Is {
                path: "mode",
                value: "fast",
            },
            Cond::Fact { name: "group" },
        ];
        let dependent = setting("pool.pages", Kind::Toggle, WHEN);
        let on = json!({"pool": {"addr": "node0:7424"}, "mode": "fast"});
        assert!(relevant(&dependent, &on, &["group"]));
        assert!(!relevant(&dependent, &on, &[]));
        assert!(!relevant(
            &dependent,
            &json!({"pool": {"addr": ""}, "mode": "fast"}),
            &["group"]
        ));
        assert!(!relevant(
            &dependent,
            &json!({"pool": {"addr": "x"}, "mode": "slow"}),
            &["group"]
        ));
    }

    #[test]
    fn a_map_covers_the_entries_below_it() {
        let schema = Schema {
            sections: SECTIONS,
            settings: &const { [setting("env", Kind::Map { key: "variable" }, &[])] },
            facts: &[],
        };
        assert!(check(&schema, &json!({"env": {"A": "1"}})).is_empty());
        assert!(check(&schema, &json!({"env": {}})).is_empty());
    }
}
