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

//! Drafters by kind (doc 11 line D).
//!
//! A drafter is found by what it is, never by the model it drafts for. A checkpoint's own draft
//! stacks (its DSpark block, a DFlare `mtp.safetensors`, a draft stage or MTP layers) are facts
//! of its plan; a side-loaded drafter is a directory whose `config.json` names a class one of
//! the files under `models/drafters` describes. That file, not Rust, holds the class string, the
//! kind it is and the stack it drafts for.
//!
//! [pick] is the one choice: `speculation.drafter` names a kind word or a directory (or a hub
//! id held in the local cache); unset, the checkpoint's own stack drafts in a stated order. A
//! named drafter that is missing, does not fit, or is ambiguous is refused by name.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::Deserialize;
use serde_json::Value;

include!(concat!(env!("OUT_DIR"), "/drafters.rs"));

/// What a drafter is: how it drafts, whatever it was trained for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DraftKind {
    /// The released stack's own DSpark block.
    Dspark,
    /// The checkpoint's own DFlare drafter (`mtp_config` and its file).
    Dflare,
    /// The checkpoint's own MTP stack: its draft stage, else its MTP layers.
    Mtp,
    /// A side-loaded DFlash 2 block drafter.
    Dflash2,
    /// A side-loaded DFly2 drafter.
    Dfly2,
    /// A side-loaded DFlash block drafter: the block of DFlash 2 without its convolutions or
    /// selector, each mask row drafting its own head argmax.
    Dflash,
}

impl DraftKind {
    /// Every kind, in the order a refusal lists them.
    pub const ALL: [Self; 6] = [
        Self::Dspark,
        Self::Dflare,
        Self::Mtp,
        Self::Dflash2,
        Self::Dfly2,
        Self::Dflash,
    ];

    /// The word `speculation.drafter` and the boot line use.
    #[must_use]
    pub const fn word(self) -> &'static str {
        match self {
            Self::Dspark => "dspark",
            Self::Dflare => "dflare",
            Self::Mtp => "mtp",
            Self::Dflash2 => "dflash2",
            Self::Dfly2 => "dfly2",
            Self::Dflash => "dflash",
        }
    }

    /// The kind a word names, if any (case ignored).
    #[must_use]
    pub fn from_word(word: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.word().eq_ignore_ascii_case(word))
    }

    /// Whether a drafter of this kind lives in its own directory rather than the checkpoint.
    #[must_use]
    pub const fn side_loaded(self) -> bool {
        matches!(self, Self::Dflash2 | Self::Dfly2 | Self::Dflash)
    }

    fn words() -> String {
        Self::ALL.map(Self::word).join(", ")
    }
}

impl fmt::Display for DraftKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.word())
    }
}

/// The kind of stack a drafter drafts beside.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DraftStack {
    /// A released stack that drafts with its own DSpark block (its plan states the block).
    Released,
    /// A stack the base builds from its layout.
    Stated,
}

impl DraftStack {
    const fn word(self) -> &'static str {
        match self {
            Self::Released => "released",
            Self::Stated => "stated",
        }
    }
}

impl fmt::Display for DraftStack {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.word())
    }
}

/// One shipped drafter class: a `models/drafters/*.toml` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrafterClass {
    /// The file's stable id.
    pub id: String,
    /// What the drafter is.
    pub kind: DraftKind,
    /// The stack it drafts beside.
    pub stack: DraftStack,
    /// The document that describes it.
    pub doc: String,
    /// The `architectures` entries that name it.
    pub architectures: Vec<String>,
    /// The root `model_type` values its document may carry (empty: any).
    pub model_types: Vec<String>,
    /// The `text_config.model_type` values its document may carry (empty: any).
    pub text_model_types: Vec<String>,
    /// What the drafter's producer takes for keys its document leaves out, as a JSON object
    /// [require_text] merges under the document (the document's own values win). Empty for a
    /// class whose document states everything its parser reads.
    pub defaults: Value,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawClass {
    schema: u32,
    id: String,
    kind: String,
    stack: String,
    doc: String,
    #[serde(rename = "match")]
    matching: RawMatch,
    #[serde(default)]
    defaults: Option<toml::Table>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMatch {
    architectures: Vec<String>,
    #[serde(default)]
    model_types: Vec<String>,
    #[serde(default)]
    text_model_types: Vec<String>,
}

impl DrafterClass {
    /// Read one drafter file.
    ///
    /// # Errors
    /// Malformed TOML, an unknown schema, kind or stack, a checkpoint kind (a side-loaded file
    /// describes only a side-loaded drafter), or no class to match.
    pub fn parse(origin: &str, text: &str) -> Result<Self, String> {
        let raw: RawClass = toml::from_str(text).map_err(|error| format!("{origin}: {error}"))?;
        if raw.schema != 1 {
            return Err(format!(
                "{origin}: schema {} (this reader is 1)",
                raw.schema
            ));
        }
        let kind = DraftKind::from_word(&raw.kind)
            .filter(|kind| kind.side_loaded())
            .ok_or_else(|| {
                format!(
                    "{origin}: kind {:?} is not a side-loaded drafter (dflash2, dfly2, dflash)",
                    raw.kind
                )
            })?;
        let stack = match raw.stack.as_str() {
            "released" => DraftStack::Released,
            "stated" => DraftStack::Stated,
            other => {
                return Err(format!(
                    "{origin}: stack {other:?} is neither released nor stated"
                ));
            }
        };
        if raw.matching.architectures.is_empty() {
            return Err(format!("{origin}: [match] names no architectures"));
        }
        let defaults = serde_json::to_value(raw.defaults.unwrap_or_default())
            .map_err(|error| format!("{origin}: [defaults]: {error}"))?;
        Ok(Self {
            id: raw.id,
            kind,
            stack,
            doc: raw.doc,
            architectures: raw.matching.architectures,
            model_types: raw.matching.model_types,
            text_model_types: raw.matching.text_model_types,
            defaults,
        })
    }

    /// `document` with the class's [defaults](Self::defaults) under it: every key the document
    /// leaves out, at any depth, takes the class's value; a key it states keeps its own.
    #[must_use]
    pub fn with_defaults(&self, mut document: Value) -> Value {
        fn merge(into: &mut Value, defaults: &Value) {
            let (Value::Object(into), Value::Object(defaults)) = (into, defaults) else {
                return;
            };
            for (key, value) in defaults {
                match into.get_mut(key) {
                    Some(stated) => merge(stated, value),
                    None => {
                        into.insert(key.clone(), value.clone());
                    }
                }
            }
        }
        merge(&mut document, &self.defaults);
        document
    }

    /// Whether a `config.json` names this class.
    #[must_use]
    pub fn names(&self, root: &Value) -> bool {
        root.get("architectures")
            .and_then(Value::as_array)
            .is_some_and(|classes| {
                classes.iter().any(|class| {
                    class
                        .as_str()
                        .is_some_and(|class| self.architectures.iter().any(|name| name == class))
                })
            })
    }

    /// Check the document's stated types against the file's.
    ///
    /// # Errors
    /// A `model_type` or `text_config.model_type` the file does not list.
    pub fn check_types(&self, root: &Value) -> Result<(), String> {
        let stated = |value: Option<&Value>| {
            value
                .and_then(Value::as_str)
                .filter(|name| !name.is_empty())
                .map(str::to_owned)
        };
        if let Some(model_type) = stated(root.get("model_type"))
            && !self.model_types.is_empty()
            && !self.model_types.contains(&model_type)
        {
            return Err(format!(
                "model_type {model_type:?}: drafter {} is stored as {:?}",
                self.id, self.model_types
            ));
        }
        if let Some(text) = stated(
            root.get("text_config")
                .and_then(|text| text.get("model_type")),
        ) && !self.text_model_types.is_empty()
            && !self.text_model_types.contains(&text)
        {
            return Err(format!(
                "text_config.model_type {text:?}: drafter {} is stored as {:?}",
                self.id, self.text_model_types
            ));
        }
        Ok(())
    }
}

/// Every shipped drafter class.
///
/// # Panics
/// A shipped file that does not parse (a build-time fact the tests pin).
#[must_use]
pub fn classes() -> &'static [DrafterClass] {
    static CLASSES: OnceLock<Vec<DrafterClass>> = OnceLock::new();
    CLASSES.get_or_init(|| {
        SHIPPED_DRAFTERS
            .iter()
            .map(|(name, text)| {
                DrafterClass::parse(&format!("models/drafters/{name}"), text)
                    .unwrap_or_else(|error| panic!("{error}"))
            })
            .collect()
    })
}

/// The class a `config.json` names, if any.
#[must_use]
pub fn classify(root: &Value) -> Option<&'static DrafterClass> {
    classes().iter().find(|class| class.names(root))
}

/// Require a drafter document to be a class of `kind` for `stack`; a parser calls this before
/// it reads the drafter's own sections.
///
/// # Errors
/// A document no shipped class names, one of another kind or stack, or a stated type the class
/// does not list. The refusal names the class's file.
pub fn require(
    root: &Value,
    kind: DraftKind,
    stack: DraftStack,
) -> Result<&'static DrafterClass, String> {
    let named: Vec<&'static DrafterClass> = classes()
        .iter()
        .filter(|class| class.kind == kind && class.stack == stack)
        .collect();
    let Some(class) = classify(root) else {
        let names: Vec<&str> = named
            .iter()
            .flat_map(|class| class.architectures.iter().map(String::as_str))
            .collect();
        return Err(format!(
            "architectures {} do not name a {kind} drafter for a {stack} stack ({names:?}, \
             models/drafters)",
            root.get("architectures")
                .map_or_else(|| "(none)".to_owned(), std::string::ToString::to_string),
        ));
    };
    if class.kind != kind || class.stack != stack {
        return Err(format!(
            "this is drafter {} (a {} drafter for a {} stack), not a {kind} drafter for a {stack} \
             stack",
            class.id, class.kind, class.stack
        ));
    }
    class.check_types(root)?;
    Ok(class)
}

/// [require] over a `config.json` text, for a parser: the document, parsed once, with the
/// class's [defaults](DrafterClass::defaults) under it.
///
/// # Errors
/// [ConfigError::Json] for a malformed document, [ConfigError::Invalid] for one [require]
/// refuses.
pub fn require_text(
    text: &str,
    kind: DraftKind,
    stack: DraftStack,
) -> Result<Value, crate::config::ConfigError> {
    let root: Value = serde_json::from_str(text)
        .map_err(|error| crate::config::ConfigError::Json(error.to_string()))?;
    let class = require(&root, kind, stack).map_err(crate::config::ConfigError::Invalid)?;
    Ok(class.with_defaults(root))
}

/// Name a document that is a drafter rather than a model, for a reader's refusal: a drafter's
/// `config.json` copies its target's `model_type` (and sometimes its `text_config`), so a model
/// reader would describe a backbone that is not in the file. `None` for a document no shipped
/// class names.
#[must_use]
pub fn note(root: &Value) -> Option<String> {
    let class = classify(root)?;
    Some(format!(
        "this document is drafter {}, a {} drafter for a {} stack ({})",
        class.id, class.kind, class.stack, class.doc
    ))
}

/// The draft stacks a checkpoint holds itself, read from its plan by the caller.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OwnDrafters {
    /// The plan states a DSpark block (a released stack).
    pub dspark: bool,
    /// The checkpoint holds a DFlare drafter.
    pub dflare: bool,
    /// The checkpoint holds its MTP stack (the entry norm is loaded); the plan drafts with its
    /// draft stage when it has one, else with the MTP layers.
    pub mtp: bool,
    /// The stack is one the base builds from its layout, so a stated drafter can run beside it.
    pub stated: bool,
}

impl OwnDrafters {
    /// The stack these drafters draft beside.
    #[must_use]
    pub const fn stack(self) -> DraftStack {
        if self.dspark {
            DraftStack::Released
        } else {
            DraftStack::Stated
        }
    }

    fn offers(self, kind: DraftKind) -> bool {
        match kind {
            DraftKind::Dspark => self.dspark,
            DraftKind::Dflare => self.dflare,
            DraftKind::Mtp => self.mtp,
            DraftKind::Dflash2 | DraftKind::Dfly2 | DraftKind::Dflash => false,
        }
    }

    /// What the checkpoint offers, for a refusal.
    fn listed(self) -> String {
        let own: Vec<&str> = DraftKind::ALL
            .into_iter()
            .filter(|kind| self.offers(*kind))
            .map(DraftKind::word)
            .collect();
        if own.is_empty() {
            "no draft stack of its own".to_owned()
        } else {
            format!("its own {}", own.join(", "))
        }
    }
}

/// The drafter a run drafts with, and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pick {
    /// What it is.
    pub kind: DraftKind,
    /// A side-loaded drafter's directory; `None` for the checkpoint's own stack.
    pub directory: Option<PathBuf>,
    /// A side-loaded drafter's class.
    pub class: Option<&'static DrafterClass>,
    /// A side-loaded drafter's `config.json`, hashed (FNV-1a); 0 for the checkpoint's own.
    pub digest: u64,
    /// Why this drafter: the profile named it, or it is the first the checkpoint offers.
    pub why: String,
}

impl Pick {
    fn own(kind: DraftKind, why: String) -> Self {
        Self {
            kind,
            directory: None,
            class: None,
            digest: 0,
            why,
        }
    }
}

impl DraftKind {
    /// The kind's code in a [fingerprint]: 1 onward, 0 being no drafter.
    const fn code(self) -> u32 {
        match self {
            Self::Dspark => 1,
            Self::Dflare => 2,
            Self::Mtp => 3,
            Self::Dflash2 => 4,
            Self::Dfly2 => 5,
            Self::Dflash => 6,
        }
    }
}

/// What a rank picked, as words every rank of a group compares before any drafter loads: the
/// kind's code (0 for none, `u32::MAX` for a refusal) and the drafter document's digest. Ranks
/// read their own caches, so two may find different drafters; one that loaded alone would hang
/// the group at its first draft.
#[must_use]
pub fn fingerprint(pick: &Result<Option<Pick>, String>) -> [u32; 3] {
    match pick {
        Ok(Some(pick)) => [
            pick.kind.code(),
            pick.digest as u32,
            (pick.digest >> 32) as u32,
        ],
        Ok(None) => [0; 3],
        Err(_) => [u32::MAX, 0, 0],
    }
}

/// Check every rank's [fingerprint] (`words`, rank-major) against this one's.
///
/// # Errors
/// The first rank whose pick differs, by name.
pub fn agree(words: &[u32], rank: usize) -> Result<(), String> {
    let picks: Vec<&[u32]> = words.chunks(3).collect();
    let describe = |word: &[u32]| match word[0] {
        0 => "no drafter".to_owned(),
        u32::MAX => "a refusal".to_owned(),
        code => {
            let kind = DraftKind::ALL
                .into_iter()
                .find(|kind| kind.code() == code)
                .map_or("an unknown kind", DraftKind::word);
            format!(
                "{kind} (document {:016x})",
                u64::from(word[1]) | (u64::from(word[2]) << 32)
            )
        }
    };
    let own = picks.get(rank).copied().unwrap_or(&[0; 3]);
    if let Some((other, word)) = picks.iter().enumerate().find(|(_, word)| *word != &own) {
        return Err(format!(
            "rank {rank} picked {}, rank {other} picked {}; the drafter must be the same document \
             on every rank",
            describe(own),
            describe(word)
        ));
    }
    Ok(())
}

impl fmt::Display for Pick {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (&self.directory, self.class) {
            (Some(directory), Some(class)) => write!(
                formatter,
                "drafter {} ({}, {}), {}",
                self.kind,
                class.id,
                directory.display(),
                self.why
            ),
            _ => write!(
                formatter,
                "drafter {} (the checkpoint's own), {}",
                self.kind, self.why
            ),
        }
    }
}

/// The order the checkpoint's own stacks draft in when the profile names none: a released
/// stack's DSpark block; a stated stack's DFlare drafter, then its draft stage or MTP layers.
pub const DEFAULT_ORDER: [DraftKind; 3] = [DraftKind::Dspark, DraftKind::Dflare, DraftKind::Mtp];

/// A side-loaded drafter the caller checks against its target, given the drafter's class, its
/// directory and its `config.json` text: `Err` says why it does not fit.
pub type Fits<'a> = &'a dyn Fn(&DrafterClass, &Path, &str) -> Result<(), String>;

/// Choose the drafter.
///
/// * `value` is `speculation.drafter`: a kind word (a word wins over a directory of that name;
///   write `./mtp` for the directory), a directory, or a hub id held in `cache`.
/// * Unset, the first of [DEFAULT_ORDER] the checkpoint offers drafts; none is `Ok(None)`.
/// * A kind word takes the checkpoint's own stack of that kind, or for a side-loaded kind the
///   one drafter in `cache` of that kind for this stack that `fits`.
///
/// # Errors
/// A kind the checkpoint does not offer; a side-loaded kind with no fitting drafter in the cache
/// or more than one; a directory with no `config.json`, one no class names, one for the other
/// stack, or one that does not fit; a value that is neither a kind, a directory nor a cached hub
/// id. Every refusal names what was asked and what was found.
pub fn pick(
    value: Option<&str>,
    own: OwnDrafters,
    cache: Option<&Path>,
    fits: Fits<'_>,
) -> Result<Option<Pick>, String> {
    let stack = own.stack();
    let value = value.map(str::trim).filter(|value| !value.is_empty());
    if let Some(value) = value
        && !own.dspark
        && !own.stated
    {
        return Err(format!(
            "speculation.drafter = {value}: this stack has no draft path (neither a DSpark block \
             nor a stated stack)"
        ));
    }
    let Some(value) = value else {
        return Ok(DEFAULT_ORDER
            .into_iter()
            .find(|kind| own.offers(*kind))
            .map(|kind| Pick::own(kind, "the checkpoint's first in order".to_owned())));
    };
    if let Some(kind) = DraftKind::from_word(value) {
        if !kind.side_loaded() {
            if own.offers(kind) {
                return Ok(Some(Pick::own(
                    kind,
                    format!("speculation.drafter = {kind}"),
                )));
            }
            return Err(format!(
                "speculation.drafter = {kind}: this checkpoint has {} (a {stack} stack)",
                own.listed()
            ));
        }
        return cached_of_kind(kind, stack, cache, fits).map(Some);
    }
    let directory = resolve_value(value, cache)?;
    let pick = side_loaded(&directory, stack, fits)
        .map_err(|error| format!("speculation.drafter = {value}: {error}"))?;
    Ok(Some(Pick {
        why: format!("speculation.drafter = {value}"),
        ..pick
    }))
}

/// A directory for `value`: an existing directory, else a hub id the cache holds.
fn resolve_value(value: &str, cache: Option<&Path>) -> Result<PathBuf, String> {
    let path = Path::new(value);
    if path.is_dir() {
        return Ok(path.to_path_buf());
    }
    if sparkflash_weights::hub::is_model_id(value)
        && let Some(snapshot) =
            cache.and_then(|cache| sparkflash_weights::hub::cached_model_in(cache, value))
    {
        return Ok(snapshot);
    }
    Err(format!(
        "speculation.drafter = {value} is not a kind ({}), a directory, or a hub id in the local \
         cache",
        DraftKind::words()
    ))
}

/// The drafter `directory` holds, checked against the stack and the target.
fn side_loaded(directory: &Path, stack: DraftStack, fits: Fits<'_>) -> Result<Pick, String> {
    let path = directory.join("config.json");
    let text =
        std::fs::read_to_string(&path).map_err(|error| format!("{}: {error}", path.display()))?;
    let root: Value =
        serde_json::from_str(&text).map_err(|error| format!("{}: {error}", path.display()))?;
    let class = classify(&root).ok_or_else(|| {
        format!(
            "{} names no drafter class models/drafters describes ({})",
            directory.display(),
            root.get("architectures")
                .map_or_else(|| "no architectures".to_owned(), Value::to_string)
        )
    })?;
    if class.stack != stack {
        return Err(format!(
            "{} is drafter {} (a {} drafter for a {} stack); this checkpoint is a {stack} stack \
             ({})",
            directory.display(),
            class.id,
            class.kind,
            class.stack,
            class.doc
        ));
    }
    class.check_types(&root)?;
    fits(class, directory, &text).map_err(|error| {
        format!(
            "{} is drafter {} and does not fit this target: {error}",
            directory.display(),
            class.id
        )
    })?;
    Ok(Pick {
        kind: class.kind,
        directory: Some(directory.to_path_buf()),
        class: Some(class),
        digest: sparkflash_weights::rank_file::fnv1a(text.as_bytes()),
        why: String::new(),
    })
}

/// The one drafter of `kind` in the cache that drafts for `stack` and fits.
fn cached_of_kind(
    kind: DraftKind,
    stack: DraftStack,
    cache: Option<&Path>,
    fits: Fits<'_>,
) -> Result<Pick, String> {
    let Some(cache) = cache else {
        return Err(format!(
            "speculation.drafter = {kind}: no local model cache to find one in; name its directory"
        ));
    };
    let mut fitting = Vec::new();
    let mut seen = Vec::new();
    for snapshot in cached_snapshots(cache) {
        let Some(root) = std::fs::read_to_string(snapshot.join("config.json"))
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        else {
            continue;
        };
        let Some(class) = classify(&root).filter(|class| class.kind == kind) else {
            continue;
        };
        match side_loaded(&snapshot, stack, fits) {
            Ok(pick) => fitting.push(pick),
            Err(error) => seen.push(format!("{} ({error})", class.id)),
        }
    }
    match fitting.len() {
        1 => {
            let pick = fitting.remove(0);
            Ok(Pick {
                why: format!("speculation.drafter = {kind}, the one in the cache that fits"),
                ..pick
            })
        }
        0 if seen.is_empty() => Err(format!(
            "speculation.drafter = {kind}: no {kind} drafter in {}",
            cache.display()
        )),
        0 => Err(format!(
            "speculation.drafter = {kind}: none in {} fits: {}",
            cache.display(),
            seen.join("; ")
        )),
        _ => Err(format!(
            "speculation.drafter = {kind}: {} in {} fit ({}); name one's directory",
            fitting.len(),
            cache.display(),
            fitting
                .iter()
                .filter_map(|pick| pick.directory.as_ref())
                .map(|directory| directory.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

/// Every model snapshot in a hub cache, by its folders, never its repository's name.
fn cached_snapshots(cache: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(cache) else {
        return Vec::new();
    };
    let mut snapshots: Vec<PathBuf> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("models--"))
        })
        .filter_map(|repo| sparkflash_weights::hub::snapshot_of(&repo))
        .map(|snapshot| snapshot.path)
        .collect();
    snapshots.sort();
    snapshots
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fits_all(_: &DrafterClass, _: &Path, _: &str) -> Result<(), String> {
        Ok(())
    }

    fn write_drafter(cache: &Path, repo: &str, config: &str) -> PathBuf {
        let snapshot = cache
            .join(format!("models--{repo}"))
            .join("snapshots")
            .join("0000");
        std::fs::create_dir_all(&snapshot).expect("a snapshot");
        std::fs::create_dir_all(cache.join(format!("models--{repo}")).join("refs")).expect("refs");
        std::fs::write(
            cache
                .join(format!("models--{repo}"))
                .join("refs")
                .join("main"),
            "0000",
        )
        .expect("a ref");
        std::fs::write(snapshot.join("config.json"), config).expect("a config");
        snapshot
    }

    const DFLASH2: &str = r#"{"architectures": ["DFlash2DraftModel"], "hidden_size": 8}"#;

    #[test]
    fn every_shipped_class_parses_and_names_a_side_loaded_kind() {
        assert!(classes().len() >= 3);
        for class in classes() {
            assert!(class.kind.side_loaded(), "{}", class.id);
            assert!(!class.architectures.is_empty(), "{}", class.id);
            assert!(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../..")
                    .join(&class.doc)
                    .is_file(),
                "{}: {}",
                class.id,
                class.doc
            );
        }
    }

    #[test]
    fn the_default_is_the_checkpoints_own_stack_in_order() {
        let cases = [
            (
                OwnDrafters {
                    dspark: true,
                    ..OwnDrafters::default()
                },
                Some(DraftKind::Dspark),
            ),
            (
                OwnDrafters {
                    dflare: true,
                    mtp: true,
                    stated: true,
                    ..OwnDrafters::default()
                },
                Some(DraftKind::Dflare),
            ),
            (
                OwnDrafters {
                    mtp: true,
                    stated: true,
                    ..OwnDrafters::default()
                },
                Some(DraftKind::Mtp),
            ),
            (
                OwnDrafters {
                    stated: true,
                    ..OwnDrafters::default()
                },
                None,
            ),
            (OwnDrafters::default(), None),
        ];
        for (own, expected) in cases {
            let picked = pick(None, own, None, &fits_all).expect("a default");
            assert_eq!(picked.map(|pick| pick.kind), expected, "{own:?}");
        }
    }

    #[test]
    fn a_named_own_kind_the_checkpoint_lacks_is_refused_by_name() {
        let own = OwnDrafters {
            mtp: true,
            stated: true,
            ..OwnDrafters::default()
        };
        let error = pick(Some("dflare"), own, None, &fits_all).expect_err("no DFlare");
        assert!(
            error.contains("dflare") && error.contains("its own mtp"),
            "{error}"
        );
        let error = pick(Some("dspark"), own, None, &fits_all).expect_err("no DSpark");
        assert!(error.contains("stated stack"), "{error}");
    }

    #[test]
    fn a_cached_drafter_is_found_by_its_own_config_whatever_its_repository_is_called() {
        let cache = tempfile::tempdir().expect("a cache");
        let snapshot = write_drafter(cache.path(), "someone--anything", DFLASH2);
        let own = OwnDrafters {
            mtp: true,
            stated: true,
            ..OwnDrafters::default()
        };
        let picked = pick(Some("dflash2"), own, Some(cache.path()), &fits_all)
            .expect("found")
            .expect("a pick");
        assert_eq!(picked.kind, DraftKind::Dflash2);
        assert_eq!(picked.directory.as_deref(), Some(snapshot.as_path()));
        assert!(picked.to_string().contains("dflash2"), "{picked}");
    }

    #[test]
    fn a_drafter_that_does_not_fit_says_why_and_two_that_fit_are_refused() {
        let cache = tempfile::tempdir().expect("a cache");
        write_drafter(cache.path(), "a--one", DFLASH2);
        let own = OwnDrafters {
            mtp: true,
            stated: true,
            ..OwnDrafters::default()
        };
        let refuse = |_: &DrafterClass, _: &Path, _: &str| Err("hidden 8, target 16".to_owned());
        let error = pick(Some("dflash2"), own, Some(cache.path()), &refuse).expect_err("unfit");
        assert!(error.contains("hidden 8, target 16"), "{error}");
        write_drafter(cache.path(), "b--two", DFLASH2);
        let error =
            pick(Some("dflash2"), own, Some(cache.path()), &fits_all).expect_err("ambiguous");
        assert!(
            error.contains("2 in") && error.contains("a--one"),
            "{error}"
        );
        let error = pick(Some("dfly2"), own, Some(cache.path()), &fits_all).expect_err("none");
        assert!(error.contains("no dfly2 drafter"), "{error}");
    }

    #[test]
    fn a_directory_is_classified_by_its_config_and_checked_against_the_stack() {
        let cache = tempfile::tempdir().expect("a cache");
        let snapshot = write_drafter(cache.path(), "x--y", DFLASH2);
        let value = snapshot.display().to_string();
        let stated = OwnDrafters {
            mtp: true,
            stated: true,
            ..OwnDrafters::default()
        };
        let picked = pick(Some(&value), stated, None, &fits_all)
            .expect("a directory")
            .expect("a pick");
        assert_eq!(picked.kind, DraftKind::Dflash2);
        let released = OwnDrafters {
            dspark: true,
            ..OwnDrafters::default()
        };
        let error = pick(Some(&value), released, None, &fits_all).expect_err("wrong stack");
        assert!(error.contains("released stack"), "{error}");
        let error = pick(Some("/no/such/dir"), stated, None, &fits_all).expect_err("missing");
        assert!(error.contains("is not a kind"), "{error}");
        // A hub id resolves through the cache.
        let picked = pick(Some("x/y"), stated, Some(cache.path()), &fits_all)
            .expect("a hub id")
            .expect("a pick");
        assert_eq!(picked.directory.as_deref(), Some(snapshot.as_path()));
    }

    #[test]
    fn ranks_that_picked_differently_are_named() {
        let cache = tempfile::tempdir().expect("a cache");
        write_drafter(cache.path(), "a--one", DFLASH2);
        let own = OwnDrafters {
            mtp: true,
            stated: true,
            ..OwnDrafters::default()
        };
        let cached = pick(Some("dflash2"), own, Some(cache.path()), &fits_all);
        let plain = pick(None, own, None, &fits_all);
        let mut words = fingerprint(&cached).to_vec();
        words.extend(fingerprint(&cached));
        assert!(agree(&words, 1).is_ok());
        words.extend(fingerprint(&plain));
        let error = agree(&words, 0).expect_err("rank 2 differs");
        assert!(
            error.contains("rank 0 picked dflash2") && error.contains("rank 2 picked mtp"),
            "{error}"
        );
        let refused = pick(Some("dfly2"), own, Some(cache.path()), &fits_all);
        assert_eq!(fingerprint(&refused)[0], u32::MAX);
    }

    /// A class's defaults fill what the document leaves out, at any depth, and never what it
    /// states.
    #[test]
    fn class_defaults_sit_under_the_document() {
        let laguna = r#"{"architectures": ["DFlashLagunaForCausalLM"], "model_type": "laguna"}"#;
        let document = require_text(laguna, DraftKind::Dflash, DraftStack::Stated).expect("laguna");
        assert_eq!(
            document["rope_parameters"]["sliding_attention"]["rope_theta"],
            serde_json::json!(10000.0)
        );
        let stated = r#"{"architectures": ["DFlashLagunaForCausalLM"],
            "rope_parameters": {"sliding_attention": {"rope_theta": 20000.0}}}"#;
        let document = require_text(stated, DraftKind::Dflash, DraftStack::Stated).expect("stated");
        let sliding = &document["rope_parameters"]["sliding_attention"];
        assert_eq!(sliding["rope_theta"], serde_json::json!(20000.0));
        assert_eq!(sliding["partial_rotary_factor"], serde_json::json!(1.0));
        let other = r#"{"architectures": ["DFlashLagunaForCausalLM"], "model_type": "qwen3"}"#;
        assert!(require_text(other, DraftKind::Dflash, DraftStack::Stated).is_err());
    }

    #[test]
    fn require_names_the_class_file_on_a_mismatch() {
        let dflash2: Value = serde_json::from_str(DFLASH2).expect("JSON");
        assert!(require(&dflash2, DraftKind::Dflash2, DraftStack::Stated).is_ok());
        let error =
            require(&dflash2, DraftKind::Dfly2, DraftStack::Stated).expect_err("another kind");
        assert!(error.contains("drafter dflash2"), "{error}");
        let none: Value = serde_json::from_str(r#"{"architectures": ["Other"]}"#).expect("JSON");
        let error = require(&none, DraftKind::Dflash2, DraftStack::Stated).expect_err("none");
        assert!(error.contains("do not name a dflash2 drafter"), "{error}");
    }
}
