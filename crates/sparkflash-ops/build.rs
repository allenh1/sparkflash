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

//! Generates the catalogue's shape rules from `kernels/instances.toml`.
//!
//! A kernel that takes its model shapes as instance arguments is only built for the shapes the
//! instance list names. The catalogue must claim exactly those shapes: a hand-written
//! `hidden_equals(5120)` can claim a width that was never compiled, or hide one that was. Every
//! instance carrying a `catalogue = "<key>"` row contributes its `(hidden, experts, top_k)` to
//! that key's rule, and the common `hidden`/`intermediate` values become equalities. The result
//! is emitted as [ShapeConstraint] constants that `src/parts.rs` uses directly.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

/// The instance list, relative to this crate.
const INSTANCES: &str = "../../kernels/instances.toml";

/// The shape values one vision catalogue key draws from its instances.
///
/// A set holds every built value; the generator emits an equality for a singleton, a list for the
/// patch sides (the tower compiles one body per side), and refuses an ambiguous equality rather
/// than quietly widening the rule.
#[derive(Default)]
struct VisionKey {
    hidden: BTreeSet<u64>,
    heads: BTreeSet<u64>,
    patch: BTreeSet<u64>,
    intermediate: BTreeSet<u64>,
    out_hidden: BTreeSet<u64>,
}

/// The shape fields each vision catalogue rule claims.
///
/// The values all come from kernels/instances.toml; this table says which of them the part's
/// compiled bodies actually read, so a rule never claims an unrelated tower dimension. The
/// non-shape part facts (norm kind, epsilon, activation, position, downsample) stay beside the
/// rule in src/parts.rs.
const VISION_FIELDS: &[(&str, &[&str])] = &[
    ("deepseek-vision-patch-embed", &["hidden", "patch"]),
    ("deepseek-vision-position", &["hidden", "heads"]),
    ("deepseek-vision-norm", &["hidden"]),
    ("deepseek-vision-attention", &["hidden", "heads"]),
    ("deepseek-vision-mlp", &["hidden", "intermediate"]),
    ("deepseek-vision-downsample", &["hidden"]),
    ("deepseek-vision-merger", &["hidden", "out_hidden"]),
];

/// The one value a vision field has, or a panic naming the ambiguous key.
fn one(values: &BTreeSet<u64>, key: &str, field: &str) -> u64 {
    assert!(
        values.len() == 1,
        "sparkflash-ops: {key} names {} {field} values {values:?}; an equality needs one",
        values.len()
    );
    *values.iter().next().expect("one value")
}

/// One `&'static [usize]` literal for a generated rule.
fn list(values: &BTreeSet<u64>) -> String {
    let items: Vec<String> = values.iter().map(|value| format!("{value}usize")).collect();
    format!("&[{}]", items.join(", "))
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={INSTANCES}");
    let out = std::env::var("OUT_DIR").expect("OUT_DIR is set for a build script");
    let generated = generate();
    std::fs::write(Path::new(&out).join("kernel_instances.rs"), generated)
        .expect("write the generated catalogue shapes");
}

fn generate() -> String {
    let text = std::fs::read_to_string(INSTANCES)
        .unwrap_or_else(|error| panic!("sparkflash-ops: cannot read {INSTANCES}: {error}"));
    let document: toml::Value = toml::from_str(&text)
        .unwrap_or_else(|error| panic!("sparkflash-ops: {INSTANCES} is not TOML: {error}"));
    assert_eq!(
        document.get("version").and_then(toml::Value::as_integer),
        Some(1),
        "sparkflash-ops: {INSTANCES} must carry version = 1"
    );
    let rows = document
        .get("instance")
        .and_then(toml::Value::as_array)
        .unwrap_or_else(|| panic!("sparkflash-ops: {INSTANCES} has no [[instance]] tables"));

    let mut keys: BTreeMap<String, BTreeSet<(u64, u64, u64)>> = BTreeMap::new();
    let mut hidden: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    let mut intermediate: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    let mut claims_intermediate: BTreeMap<String, bool> = BTreeMap::new();
    // The attention/selection vocabulary: the shape fields those parts expose, one set per key.
    let mut families: BTreeMap<String, String> = BTreeMap::new();
    let mut head_dim: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    let mut index_topk: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    let mut index_heads: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    let mut positions: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    // The compression ratio a CSA2 instance proves. The source takes the ratio at run time, so
    // the catalogue carries the minimum the released instances name rather than an equality.
    let mut ratio: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    let mut claims_intermediate: BTreeMap<String, bool> = BTreeMap::new();
    let mut claims_hidden: BTreeMap<String, bool> = BTreeMap::new();
    let mut dims: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut max_top_k: BTreeMap<String, u64> = BTreeMap::new();
    let mut intermediate_multiple: BTreeMap<String, u64> = BTreeMap::new();
    for row in rows {
        let table = row
            .as_table()
            .unwrap_or_else(|| panic!("sparkflash-ops: an instance is not a table"));
        let get = |key: &str| -> u64 {
            table
                .get(key)
                .and_then(toml::Value::as_integer)
                .filter(|value| *value > 0)
                .unwrap_or_else(|| {
                    panic!("sparkflash-ops: an instance has no positive integer {key}")
                }) as u64
        };
        let family = table
            .get("family")
            .and_then(toml::Value::as_str)
            .unwrap_or_else(|| panic!("sparkflash-ops: an instance has no string family"));
        let Some(key) = table.get("catalogue").and_then(toml::Value::as_str) else {
            continue;
        };
        let family = table
            .get("family")
            .and_then(toml::Value::as_str)
            .unwrap_or_else(|| panic!("sparkflash-ops: instance {key} has no family"));
        if let Some(known) = families.insert(key.to_owned(), family.to_owned()) {
            assert_eq!(
                known, family,
                "sparkflash-ops: catalogue key {key} is used by two shape vocabularies"
            );
        }
        if family == "mla" || family == "select" || family == "csa2" {
            family_of.insert(key.clone(), family.to_owned());
            let width_key = if family == "select" {
                "index_head_dim"
            } else {
                "head_dim"
            };
            head_dim
                .entry(key.clone())
                .or_default()
                .insert(positive(width_key).unwrap_or_else(|| {
                    panic!("sparkflash-ops: {key} has no positive integer {width_key}")
                }));
            if family == "select" {
                index_topk.entry(key.clone()).or_default().insert(
                    positive("index_topk").unwrap_or_else(|| {
                        panic!("sparkflash-ops: {key} has no positive integer index_topk")
                    }),
                );
                index_heads.entry(key.clone()).or_default().insert(
                    positive("index_heads").unwrap_or_else(|| {
                        panic!("sparkflash-ops: {key} has no positive integer index_heads")
                    }),
                );
                intermediate
                    .entry(key.to_owned())
                    .or_default()
                    .insert(width as u64);
            }
            if family == "csa2" {
                ratio
                    .entry(key.clone())
                    .or_default()
                    .insert(positive("ratio").unwrap_or_else(|| {
                        panic!("sparkflash-ops: {key} has no positive integer ratio")
                    }));
            }
            positions
                .entry(key.clone())
                .or_default()
                .insert(positive("positions").unwrap_or_else(|| {
                    panic!("sparkflash-ops: {key} has no positive integer positions")
                }));
            continue;
        }
        // MLA and selection instances: only the fields a ShapeConstraint can name. `head_dim` is
        // the MLA head width; the indexer's own head width is `index_head_dim`.
        keys.entry(key.to_owned()).or_default();
        hidden
            .entry(key.to_owned())
            .or_default()
            .insert(get("hidden"));
        let width_key = if family == "select" {
            "index_head_dim"
        } else {
            "head_dim"
        };
        head_dim
            .entry(key.to_owned())
            .or_default()
            .insert(get(width_key));
        if family == "select" {
            index_topk
                .entry(key.to_owned())
                .or_default()
                .insert((width, ranks * shard));
            continue;
        }

        // The drafter's key shares its routed triple with the routed-expert instances; the
        // drafter rows themselves contribute only the hidden width they compile against.
        if let Some(multiple) = table.get("catalogue_dims").and_then(toml::Value::as_array) {
            let names: BTreeSet<String> = multiple
                .iter()
                .map(|value| {
                    value
                        .as_str()
                        .unwrap_or_else(|| {
                            panic!("sparkflash-ops: {key} has a non-string catalogue dimension")
                        })
                        .to_owned()
                })
                .collect();
            assert!(
                names.iter().all(|name| {
                    matches!(
                        name.as_str(),
                        "hidden"
                            | "head_dim"
                            | "intermediate"
                            | "experts"
                            | "top_k"
                            | "ratio"
                            | "positions"
                    )
                }) && !names.is_empty(),
                "sparkflash-ops: {key} names catalogue dimensions outside hidden/intermediate/experts/top_k"
            );
            let slot = dims.entry(key.clone()).or_default();
            assert!(
                slot.is_empty() || *slot == names,
                "sparkflash-ops: every {key} instance must name the same catalogue dimensions"
            );
            *slot = names;
        }

        let claims = table
            .get("catalogue_intermediate")
            .and_then(toml::Value::as_bool)
            .unwrap_or(true);
        *claims_intermediate.entry(key.clone()).or_insert(true) &= claims;
        // A runtime-width body (the quantisers, which take cols as a launch word) has no compiled
        // hidden shape to claim; its instances say so and the generated rule stays open.
        let claims_hidden_flag = table
            .get("catalogue_hidden")
            .and_then(toml::Value::as_bool)
            .unwrap_or(true);
        *claims_hidden.entry(key.clone()).or_insert(true) &= claims_hidden_flag;

        if let Some(width) = table.get("intermediate").and_then(toml::Value::as_integer) {
            assert!(
                width > 0,
                "sparkflash-ops: {key} names a zero intermediate width"
            );
            intermediate
                .entry(key.clone())
                .or_default()
                .insert(width as u64);
        }
        // The residual-stream count is a seams shape: the drafter's copies are its own compile
        // geometry and the Mtp part has no stream field to check.
        if family != "drafter"
            && let Some(count) = positive("hc")
        {
            streams.entry(key.clone()).or_default().insert(count);
        }
        if let Some(value) = positive("experts") {
            experts.entry(key.clone()).or_default().insert(value);
        }
        if let Some(value) = positive("top_k") {
            top_k.entry(key.clone()).or_default().insert(value);
        }
        // The router/routed convention inserts the triple; a key with catalogue_dims states its
        // own dimensions, and the drafter has no triple of its own.
        if !dims.contains_key(&key)
            && family != "drafter"
            && family != "seams"
            && let (Some(e), Some(k)) = (positive("experts"), positive("top_k"))
        {
            shapes.entry(key.clone()).or_default().insert((width, e, k));
        }
        if let Some(multiple) = table.get("intermediate_multiple") {
            let multiple = multiple
                .as_integer()
                .filter(|value| *value > 0)
                .unwrap_or_else(|| {
                    panic!("sparkflash-ops: {key} names a non-positive intermediate_multiple")
                }) as u64;
            let slot = intermediate_multiple.entry(key.clone()).or_insert(multiple);
            assert_eq!(
                *slot, multiple,
                "sparkflash-ops: every {key} instance must name the same intermediate_multiple"
            );
        }
        if let Some(maximum) = table.get("max_top_k") {
            let maximum = maximum
                .as_integer()
                .filter(|value| *value > 0)
                .unwrap_or_else(|| panic!("sparkflash-ops: {key} names a non-positive max_top_k"))
                as u64;
            let slot = max_top_k.entry(key.clone()).or_insert(maximum);
            assert_eq!(
                *slot, maximum,
                "sparkflash-ops: every {key} instance must name the same max_top_k"
            );
        }
        positions
            .entry(key.to_owned())
            .or_default()
            .insert(get("positions"));
    }
    assert!(
        !keys.is_empty() || !head_shapes.is_empty(),
        "sparkflash-ops: no instance in {INSTANCES} names a catalogue key"
    );

    let mut generated = String::from(
        "// Generated by sparkflash-ops/build.rs from kernels/instances.toml. Do not edit.\n\
         // Each constant is the exact shape set the build produced for that catalogue key.\n",
    );
    for (key, shapes) in &keys {
        let name = format!("CATALOGUE_{}", key.to_ascii_uppercase().replace('-', "_"));
        if let Some(head) = head_shapes.get(key) {
            // A head body is compiled for one (hidden, vocabulary) pair. Refuse to emit a looser
            // rule if a key ever names two pairs: the generated rule is an equality, not a bound.
            let hidden: BTreeSet<u64> = head.iter().map(|(hidden, _)| *hidden).collect();
            let vocab: BTreeSet<u64> = head.iter().map(|(_, vocab)| *vocab).collect();
            let _ = writeln!(
                generated,
                "#[allow(dead_code)] // a generated rule exists for every catalogue key, used or not"
            );
            let _ = writeln!(
                generated,
                "pub(crate) const {name}: ShapeConstraint = ShapeConstraint::ANY\n    .hidden_in({})\n    .vocab_in({});",
                list(&hidden),
                list(&vocab)
            );
            continue;
        }
        if let Some(shapes) = vision.get(key) {
            let fields = VISION_FIELDS
                .iter()
                .find_map(|(name, fields)| (*name == key.as_str()).then_some(*fields))
                .unwrap_or_else(|| {
                    panic!(
                        "sparkflash-ops: vision catalogue key {key:?} has no field list in VISION_FIELDS"
                    )
                });
            let mut parts: Vec<String> = Vec::new();
            if fields.contains(&"hidden") {
                parts.push(format!(
                    ".hidden_equals({})",
                    one(&shapes.hidden, key, "hidden")
                ));
            }
            if fields.contains(&"patch") {
                assert!(
                    !shapes.patch.is_empty(),
                    "sparkflash-ops: {key} names no patch side"
                );
                let sides: Vec<String> = shapes
                    .patch
                    .iter()
                    .map(|side| format!("{side}usize"))
                    .collect();
                parts.push(format!(".patch_sizes(&[{}])", sides.join(", ")));
            }
            if fields.contains(&"heads") {
                let heads = one(&shapes.heads, key, "heads");
                let hidden = one(&shapes.hidden, key, "hidden");
                assert!(
                    hidden.is_multiple_of(heads),
                    "sparkflash-ops: {key} has a {hidden}-wide tower over {heads} heads"
                );
                parts.push(format!(".heads_multiple({heads})"));
                parts.push(format!(".max_heads({heads})"));
                parts.push(format!(".head_dim_equals({})", hidden / heads));
            }
            if fields.contains(&"intermediate") {
                parts.push(format!(
                    ".intermediate_equals({})",
                    one(&shapes.intermediate, key, "intermediate")
                ));
            }
            if fields.contains(&"out_hidden") {
                parts.push(format!(".out_hidden_in({})", list(&shapes.out_hidden)));
            }
            let expression = if parts.is_empty() {
                "ShapeConstraint::ANY".to_owned()
            } else {
                format!("ShapeConstraint::ANY\n    {}", parts.join("\n    "))
            };
            let _ = writeln!(
                generated,
                "#[allow(dead_code)] // a generated rule exists for every catalogue key, used or not"
            );
            let _ = writeln!(
                generated,
                "pub(crate) const {name}: ShapeConstraint = {expression};"
            );
            continue;
        }
        if let Some(family) = family_of.get(key) {
            let mut parts: Vec<String> = Vec::new();
            if let Some(values) = hidden.get(key) {
                parts.push(format!(".hidden_in({})", list(values)));
            }
            if let Some(widths) = head_dim.get(key) {
                parts.push(format!(".head_dim_in({})", list(widths)));
            }
            if family == "select" {
                if let Some(values) = index_topk.get(key) {
                    parts.push(format!(".top_k_in({})", list(values)));
                }
                if let Some(values) = index_heads.get(key) {
                    let max = values.iter().max().expect("one index head count");
                    parts.push(format!(".max_heads({max})"));
                }
            }
            if family == "csa2"
                && let Some(values) = ratio.get(key)
            {
                let min = values.iter().min().expect("one compression ratio");
                parts.push(format!(".min_ratio({min})"));
            }
            if let Some(values) = positions.get(key) {
                let max = values.iter().max().expect("one position bound");
                parts.push(format!(".positions(0, {max})"));
            }
            let expression = if parts.is_empty() {
                "ShapeConstraint::ANY".to_owned()
            } else {
                format!("ShapeConstraint::ANY\n    {}", parts.join("\n    "))
            };
            let _ = writeln!(
                generated,
                "#[allow(dead_code)] // a generated rule exists for every catalogue key, used or not"
            );
            let _ = writeln!(
                generated,
                "pub(crate) const {name}: ShapeConstraint = {expression};"
            );
            continue;
        }
        let mut parts: Vec<String> = Vec::new();
        if let Some(names) = dims.get(key) {
            // The family names exactly the dimensions its sources fix, and the values the build
            // produced. A dimension the body takes at run time is named only with its bound.
            if names.contains("hidden")
                && let Some(widths) = hidden.get(key)
            {
                parts.push(format!(".hidden_in({})", list(widths)));
            }
            if let Some(multiple) = intermediate_multiple.get(key) {
                parts.push(format!(".intermediate_multiple({multiple})"));
            } else if names.contains("intermediate")
                && claims_intermediate.get(key).copied().unwrap_or(false)
                && let Some(widths) = intermediate.get(key)
            {
                parts.push(format!(".intermediate_in({})", list(widths)));
            }
            if names.contains("experts")
                && let Some(counts) = experts.get(key)
            {
                parts.push(format!(".experts_in({})", list(counts)));
            }
            if names.contains("top_k")
                && let Some(counts) = top_k.get(key)
            {
                parts.push(format!(".top_k_in({})", list(counts)));
            }
            if let Some(maximum) = max_top_k.get(key) {
                parts.push(format!(".max_top_k({maximum})"));
            }
        } else {
            if claims_hidden.get(key).copied().unwrap_or(true)
                && let Some(widths) = hidden.get(key)
            {
                parts.push(format!(".hidden_in({})", list(widths)));
            }
            if let Some(multiple) = intermediate_multiple.get(key) {
                parts.push(format!(".intermediate_multiple({multiple})"));
            } else if claims_intermediate.get(key).copied().unwrap_or(false)
                && let Some(widths) = intermediate.get(key)
            {
                parts.push(format!(".intermediate_in({})", list(widths)));
            }
            if let Some(counts) = streams.get(key) {
                let min = counts.iter().min().expect("one stream count");
                let max = counts.iter().max().expect("one stream count");
                parts.push(format!(".streams_between({min}, {max})"));
            }
            if let Some(triples) = shapes.get(key)
                && !triples.is_empty()
            {
                let list = triples
                    .iter()
                    .map(|(h, e, k)| format!("({h}usize, {e}usize, {k}usize)"))
                    .collect::<Vec<_>>()
                    .join(", ");
                parts.push(format!(".routed_shapes(&[{list}])"));
            }
        }
        let expression = if parts.is_empty() {
            "ShapeConstraint::ANY".to_owned()
        } else {
            format!("ShapeConstraint::ANY\n    {}", parts.join("\n    "))
        };
        let _ = writeln!(
            generated,
            "#[allow(dead_code)] // a generated rule exists for every catalogue key, used or not"
        );
        let _ = writeln!(
            generated,
            "pub(crate) const {name}: ShapeConstraint = ShapeConstraint::ANY"
        );
        if let Some(widths) = hidden.get(key)
            && widths.len() == 1
        {
            let _ = writeln!(
                generated,
                "    .hidden_equals({})",
                widths.iter().next().expect("one width")
            );
        }
        if let Some(widths) = intermediate.get(key)
            && widths.len() == 1
            && claims_intermediate.get(key).copied().unwrap_or(false)
        {
            let _ = writeln!(
                generated,
                "    .intermediate_equals({})",
                widths.iter().next().expect("one width")
            );
        }
        if routed {
            let _ = writeln!(generated, "    .routed_shapes(&[{shape_list}]);");
            continue;
        }
        // An MLA or selection rule names the exact compiled head width and, for the indexer, the
        // exact candidate count and head ceiling the bodies are built for. A second shape moves
        // those numbers only by adding an instance.
        if let Some(widths) = head_dim.get(key)
            && widths.len() == 1
        {
            let _ = writeln!(
                generated,
                "    .head_dim_equals({})",
                widths.iter().next().expect("one width")
            );
        }
        if let Some(values) = index_topk.get(key)
            && values.len() == 1
        {
            let _ = writeln!(
                generated,
                "    .top_k_equals({})",
                values.iter().next().expect("one value")
            );
        }
        if let Some(values) = index_heads.get(key)
            && values.len() == 1
        {
            let _ = writeln!(
                generated,
                "    .max_heads({})",
                values.iter().next().expect("one value")
            );
        }
        if let Some(values) = positions.get(key)
            && values.len() == 1
        {
            let _ = writeln!(
                generated,
                "    .positions(0, {})",
                values.iter().next().expect("one value")
            );
        }
        generated.push_str(";\n");
    }
    for (key, shapes) in &vision {
        let fields = VISION_FIELDS
            .iter()
            .find_map(|(name, fields)| (*name == key.as_str()).then_some(*fields))
            .unwrap_or_else(|| {
                panic!(
                    "sparkflash-ops: vision catalogue key {key:?} has no field list in VISION_FIELDS"
                )
            });
        let name = format!("CATALOGUE_{}", key.to_ascii_uppercase().replace('-', "_"));
        let _ = writeln!(
            generated,
            "#[allow(dead_code)] // a generated rule exists for every catalogue key, used or not"
        );
        let _ = writeln!(
            generated,
            "pub(crate) const {name}: ShapeConstraint = ShapeConstraint::ANY"
        );
        if fields.contains(&"hidden") {
            let _ = writeln!(
                generated,
                "    .hidden_equals({})",
                one(&shapes.hidden, key, "hidden")
            );
        }
        if fields.contains(&"patch") {
            assert!(
                !shapes.patch.is_empty(),
                "sparkflash-ops: {key} names no patch side"
            );
            let sides: Vec<String> = shapes
                .patch
                .iter()
                .map(|side| format!("{side}usize"))
                .collect();
            let _ = writeln!(generated, "    .patch_sizes(&[{}])", sides.join(", "));
        }
        if fields.contains(&"heads") {
            let heads = one(&shapes.heads, key, "heads");
            let hidden = one(&shapes.hidden, key, "hidden");
            assert!(
                hidden % heads == 0,
                "sparkflash-ops: {key} has a {hidden}-wide tower over {heads} heads"
            );
            let _ = writeln!(generated, "    .heads_multiple({heads})");
            let _ = writeln!(generated, "    .max_heads({heads})");
            let _ = writeln!(generated, "    .head_dim_equals({})", hidden / heads);
        }
        if fields.contains(&"intermediate") {
            let _ = writeln!(
                generated,
                "    .intermediate_equals({})",
                one(&shapes.intermediate, key, "intermediate")
            );
        }
        if fields.contains(&"out_hidden") {
            let _ = writeln!(
                generated,
                "    .out_hidden_equals({})",
                one(&shapes.out_hidden, key, "out_hidden")
            );
        }
        let _ = writeln!(generated, ";");
    }
    generated
}
