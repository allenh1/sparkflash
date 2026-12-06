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
//! instance carrying a `catalogue = "<key>"` row contributes its shapes to that key's rule, and
//! the values become equalities or the bounds the source states. The result is emitted as
//! [ShapeConstraint] constants that `src/parts.rs` uses directly.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

/// The instance list, relative to this crate.
const INSTANCES: &str = "../../kernels/instances.toml";

/// The shape values one vision catalogue key draws from its instances.
#[derive(Default)]
struct VisionKey {
    hidden: BTreeSet<u64>,
    heads: BTreeSet<u64>,
    patch: BTreeSet<u64>,
    intermediate: BTreeSet<u64>,
    out_hidden: BTreeSet<u64>,
}

/// The shape fields each vision catalogue rule claims: the values all come from the instance
/// list, and this table says which of them the part's compiled bodies actually read.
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

/// One `&'static [(usize, usize)]` literal for a generated rule.
fn pair_list(values: &BTreeSet<(u64, u64)>) -> String {
    let items: Vec<String> = values
        .iter()
        .map(|(left, right)| format!("({left}usize, {right}usize)"))
        .collect();
    format!("&[{}]", items.join(", "))
}

/// One `&'static [(usize, usize, usize, usize)]` literal for a generated rule.
fn quad_list(values: &BTreeSet<(u64, u64, u64, u64)>) -> String {
    let items: Vec<String> = values
        .iter()
        .map(|(a, b, c, d)| format!("({a}usize, {b}usize, {c}usize, {d}usize)"))
        .collect();
    format!("&[{}]", items.join(", "))
}

/// The six compiled values of one drafter instance: `(hidden, streams, taps, latent, window,
/// Markov rank)`.
type DrafterShape = (u64, u64, u64, u64, u64, u64);

/// One `&'static [(usize, usize, usize, usize, usize, usize)]` literal for a generated rule.
fn six_list(values: &BTreeSet<DrafterShape>) -> String {
    let items: Vec<String> = values
        .iter()
        .map(|(a, b, c, d, e, f)| {
            format!("({a}usize, {b}usize, {c}usize, {d}usize, {e}usize, {f}usize)")
        })
        .collect();
    format!("&[{}]", items.join(", "))
}

/// The `StoredFormat` constant an instance's `format` token names.
///
/// The tokens are the build file's vocabulary, not a producer's: the values, the block a scale
/// covers and the layout the body reads. An unknown token stops the build rather than falling
/// back to a format no source stated.
fn stored_format_constant(token: &str, key: &str) -> &'static str {
    match token {
        "bf16" => "StoredFormat::BF16",
        "f32" => "StoredFormat::F32",
        "fp8" => "StoredFormat::FP8_E4M3_TILE_128",
        "fp8-bf16" => "StoredFormat::FP8_E4M3_TILE_128_BF16",
        "mx-fp8" => "StoredFormat::MXFP8_32",
        "mx-fp8-tiled" => "StoredFormat::MXFP8_TILED_32",
        "mx-fp8-row" => "StoredFormat::MXFP8_ROW_32",
        "nvfp4" => "StoredFormat::NVFP4_16",
        "nvfp4-qwen" => "StoredFormat::NVFP4_QWEN_16",
        "nvfp4-inkling" => "StoredFormat::NVFP4_INKLING_16",
        "mx-fp4" | "mx-fp4-row" => "StoredFormat::MXFP4_ROW_32",
        "mx-fp4-grid" => "StoredFormat::MXFP4_32",
        other => panic!(
            "sparkflash-ops: {key} states format {other:?}; the instance list names bf16, f32, fp8, fp8-bf16, mx-fp8, mx-fp8-tiled, mx-fp8-row, nvfp4, nvfp4-qwen, nvfp4-inkling, mx-fp4, mx-fp4-row or mx-fp4-grid"
        ),
    }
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

    // The router/routed convention: each key's exact compiled (hidden, experts, top_k) set.
    let mut shapes: BTreeMap<String, BTreeSet<(u64, u64, u64)>> = BTreeMap::new();
    // The dimensions an instance names, per key, and the values the build produced.
    let mut keys: BTreeSet<String> = BTreeSet::new();
    let mut hidden: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    let mut intermediate: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    let mut experts: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    let mut top_k: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    let mut streams: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    // The head family's key names a compiled (hidden, total vocabulary) pair: one rank's
    // vocabulary shard times the rank shards is the model's vocabulary.
    let mut head_shapes: BTreeMap<String, BTreeSet<(u64, u64)>> = BTreeMap::new();
    let mut vision: BTreeMap<String, VisionKey> = BTreeMap::new();
    // The attention/selection vocabulary: the shape fields those parts expose, one set per key.
    let mut family_of: BTreeMap<String, String> = BTreeMap::new();
    let mut head_dim: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    let mut index_topk: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    let mut index_heads: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    // The correlations the independent field sets cannot express: a head's (hidden, vocab)
    // pair, a seam's (hidden, streams) pair, the routed parts' (hidden, intermediate, experts,
    // top-k) shape, and each width's compiled context.
    let mut hidden_streams: BTreeMap<String, BTreeSet<(u64, u64)>> = BTreeMap::new();
    let mut routed_parts: BTreeMap<String, BTreeSet<(u64, u64, u64, u64)>> = BTreeMap::new();
    let mut hidden_positions: BTreeMap<String, BTreeSet<(u64, u64)>> = BTreeMap::new();
    // An MLA body compiles the model's query-head count beside its width: the released 64 and
    // the proof build's 32 are different bodies, so a width beside the other build's head count
    // is a shape no instance was built for.
    let mut hidden_heads: BTreeMap<String, BTreeSet<(u64, u64)>> = BTreeMap::new();
    // The MLA bodies compile the KV latent they read and the sliding window they bound beside
    // their head width; a plan that names another latent or window has no body.
    let mut kv_lora: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    let mut window: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    // The drafter bodies compile six values into one cubin. The MTP key also carries the routed
    // k3/expert rows, so the drafter rows are collected separately and emitted as correlated
    // shapes rather than independent sets (a 4096-wide build does not accept the 5120-wide
    // build's tap or Markov rank).
    let mut drafter: BTreeMap<String, BTreeSet<DrafterShape>> = BTreeMap::new();
    // The A8 row padding each routed instance was compiled at, keyed by the (hidden, per-rank
    // intermediate) pair it belongs to. The plan carries the real width; the kernel's staging
    // row is the padded one, so the stage must read the compiled value rather than assume the
    // released 640.
    let mut routed_padded: BTreeMap<(u64, u64), BTreeSet<u64>> = BTreeMap::new();
    let mut nvfp4_prefill_cubins: BTreeMap<(u64, u64), BTreeSet<String>> = BTreeMap::new();
    // The compression ratio a CSA2 instance proves. The source takes the ratio at run time, so
    // the catalogue carries the minimum the released instances name rather than an equality.
    let mut ratio: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    let mut claims_intermediate: BTreeMap<String, bool> = BTreeMap::new();
    let mut claims_hidden: BTreeMap<String, bool> = BTreeMap::new();
    let mut dims: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut max_top_k: BTreeMap<String, u64> = BTreeMap::new();
    let mut intermediate_multiple: BTreeMap<String, u64> = BTreeMap::new();
    // The format each entry symbol decodes. The catalogue's symbols take their format from
    // here, so a body can never claim a decode the build did not record.
    let mut entry_formats: BTreeMap<String, &'static str> = BTreeMap::new();
    for row in rows {
        let table = row
            .as_table()
            .unwrap_or_else(|| panic!("sparkflash-ops: an instance is not a table"));
        let positive = |key: &str| -> Option<u64> {
            table
                .get(key)
                .and_then(toml::Value::as_integer)
                .filter(|value| *value > 0)
                .map(|value| value as u64)
        };
        // Every instance states the stored format its entry decodes. The catalogue's symbols
        // take it from here, so the format is the build's record of what the source reads, and
        // a key's rule can never claim a decode no instance was built for.
        let entry = table
            .get("entry")
            .and_then(toml::Value::as_str)
            .unwrap_or_else(|| panic!("sparkflash-ops: an instance has no string entry"));
        let token = table
            .get("format")
            .and_then(toml::Value::as_str)
            .unwrap_or_else(|| panic!("sparkflash-ops: instance {entry} states no format"));
        let format = stored_format_constant(token, entry);
        if let Some(previous) = entry_formats.insert(entry.to_owned(), format) {
            assert_eq!(
                previous, format,
                "sparkflash-ops: {entry} is listed twice with different formats"
            );
        }
        let family = table
            .get("family")
            .and_then(toml::Value::as_str)
            .unwrap_or_default();
        // The grouped attention output projection compiles its heads, head width, output-group
        // count and one group's output rank from the instance, but no catalogue part names that
        // geometry: the released forward loads these symbols by KernelId. Refuse a claim rather
        // than generate a rule that cannot constrain the output rank.
        if family == "woa" {
            assert!(
                table.get("catalogue").is_none(),
                "sparkflash-ops: {entry} is a woa instance and cannot claim a catalogue key"
            );
            continue;
        }
        // The NVFP4 expert wrappers are staged rather than catalogued, but the table still has
        // to say which cubin proves which (hidden, rank intermediate): the loader picks by that
        // pair. Collected before the catalogue-key skip so an unclaimed row still records it.
        if table.get("source").and_then(toml::Value::as_str) == Some("nvfp4_prefill_sm121.cu")
            && let Some(hidden) = positive("hidden")
            && let Some(intermediate) = positive("intermediate")
            && let Some(cubin) = table.get("cubin").and_then(toml::Value::as_str)
        {
            nvfp4_prefill_cubins
                .entry((hidden, intermediate))
                .or_default()
                .insert(cubin.to_owned());
        }
        let Some(key) = table.get("catalogue").and_then(toml::Value::as_str) else {
            continue;
        };
        let key = key.to_owned();
        keys.insert(key.clone());

        let width = positive("hidden")
            .unwrap_or_else(|| panic!("sparkflash-ops: {key} has no positive integer hidden"));
        hidden.entry(key.clone()).or_default().insert(width);
        if family == "vision" {
            let row = vision.entry(key.clone()).or_default();
            row.hidden.insert(width);
            row.heads.insert(
                positive("heads").unwrap_or_else(|| {
                    panic!("sparkflash-ops: {key} has no positive integer heads")
                }),
            );
            row.patch.insert(
                positive("patch").unwrap_or_else(|| {
                    panic!("sparkflash-ops: {key} has no positive integer patch")
                }),
            );
            row.intermediate
                .insert(positive("intermediate").unwrap_or_else(|| {
                    panic!("sparkflash-ops: {key} has no positive integer intermediate")
                }));
            row.out_hidden
                .insert(positive("out_hidden").unwrap_or_else(|| {
                    panic!("sparkflash-ops: {key} has no positive integer out_hidden")
                }));
            // The keys the vision rule does not claim are still validated.
            let _ = (positive("experts"), positive("top_k"));
            continue;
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
            }
            if family == "csa2" {
                ratio
                    .entry(key.clone())
                    .or_default()
                    .insert(positive("ratio").unwrap_or_else(|| {
                        panic!("sparkflash-ops: {key} has no positive integer ratio")
                    }));
            }
            if family == "mla" {
                hidden_heads.entry(key.clone()).or_default().insert((
                    width,
                    positive("heads").unwrap_or_else(|| {
                        panic!("sparkflash-ops: {key} has no positive integer heads")
                    }),
                ));
                kv_lora
                    .entry(key.clone())
                    .or_default()
                    .insert(positive("kv_lora").unwrap_or_else(|| {
                        panic!("sparkflash-ops: {key} has no positive integer kv_lora")
                    }));
                window
                    .entry(key.clone())
                    .or_default()
                    .insert(positive("window").unwrap_or_else(|| {
                        panic!("sparkflash-ops: {key} has no positive integer window")
                    }));
            }
            let bound = positive("positions").unwrap_or_else(|| {
                panic!("sparkflash-ops: {key} has no positive integer positions")
            });
            hidden_positions
                .entry(key.clone())
                .or_default()
                .insert((width, bound));
            continue;
        }
        if family == "head" {
            let ranks = positive("ranks")
                .unwrap_or_else(|| panic!("sparkflash-ops: {key} has no positive integer ranks"));
            let shard = positive("vocab_per_rank").unwrap_or_else(|| {
                panic!("sparkflash-ops: {key} has no positive integer vocab_per_rank")
            });
            head_shapes
                .entry(key.clone())
                .or_default()
                .insert((width, ranks * shard));
            continue;
        }

        // A drafter row compiles its hidden width, stream copies, taps, KV latent, window and
        // Markov rank together. The key's other rows (the MTP k3 experts) carry the routed
        // triple; these six are the drafter's own compiled shape.
        if family == "drafter" {
            let field = |name: &str| -> u64 {
                positive(name).unwrap_or_else(|| {
                    panic!("sparkflash-ops: {key} has no positive integer {name}")
                })
            };
            drafter.entry(key.clone()).or_default().insert((
                width,
                field("hc"),
                field("taps"),
                field("latent"),
                field("window"),
                field("markov_rank"),
            ));
        }

        // The drafter's key shares its routed triple with the routed-expert instances; the
        // drafter rows contribute the six compiled values (collected above) and their width.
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
            hidden_streams
                .entry(key.clone())
                .or_default()
                .insert((width, count));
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
            if let Some(intermediate) = positive("intermediate")
                && claims
            {
                routed_parts
                    .entry(key.clone())
                    .or_default()
                    .insert((width, intermediate, e, k));
            }
        }
        if let Some(intermediate) = positive("intermediate")
            && let Some(padded) = positive("padded")
        {
            routed_padded
                .entry((width, intermediate))
                .or_default()
                .insert(padded);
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
    }
    assert!(
        !keys.is_empty(),
        "sparkflash-ops: no instance in {INSTANCES} names a catalogue key"
    );

    let mut generated = String::from(
        "// Generated by sparkflash-ops/build.rs from kernels/instances.toml. Do not edit.\n\
         // Each constant is the exact shape set the build produced for that catalogue key.\n",
    );
    for key in &keys {
        let name = format!("CATALOGUE_{}", key.to_ascii_uppercase().replace('-', "_"));
        if let Some(head) = head_shapes.get(key) {
            // A head body is compiled for one (hidden, vocabulary) pair. The pairs are emitted
            // together: independent sets would accept a width beside another body's vocabulary,
            // which is a shape no head cubin was built for.
            let _ = writeln!(
                generated,
                "#[allow(dead_code)] // a generated rule exists for every catalogue key, used or not"
            );
            let _ = writeln!(
                generated,
                "pub(crate) const {name}: ShapeConstraint = ShapeConstraint::ANY\n    .hidden_vocab_pairs({});",
                pair_list(head)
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
            if family == "mla" {
                if let Some(values) = kv_lora.get(key) {
                    parts.push(format!(".kv_lora_in({})", list(values)));
                }
                if let Some(values) = window.get(key) {
                    parts.push(format!(".window_in({})", list(values)));
                }
            }
            if family == "csa2"
                && let Some(values) = ratio.get(key)
            {
                let min = values.iter().min().expect("one compression ratio");
                parts.push(format!(".min_ratio({min})"));
            }
            if let Some(pairs) = hidden_heads.get(key) {
                parts.push(format!(".hidden_heads_pairs({})", pair_list(pairs)));
            }
            if let Some(bounds) = hidden_positions.get(key) {
                parts.push(format!(".hidden_positions({})", pair_list(bounds)));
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
            let routed = routed_parts
                .get(key)
                .filter(|_| claims_intermediate.get(key).copied().unwrap_or(true));
            if let Some(parts4) = routed {
                parts.push(format!(".routed_parts({})", quad_list(parts4)));
            } else if let Some(multiple) = intermediate_multiple.get(key) {
                parts.push(format!(".intermediate_multiple({multiple})"));
            } else if claims_intermediate.get(key).copied().unwrap_or(false)
                && let Some(widths) = intermediate.get(key)
            {
                parts.push(format!(".intermediate_in({})", list(widths)));
            }
            if streams.contains_key(key) {
                let Some(bounds) = hidden_streams.get(key) else {
                    panic!(
                        "sparkflash-ops: {key} names residual streams but no instance pairs them"
                    );
                };
                parts.push(format!(".hidden_streams_pairs({})", pair_list(bounds)));
            }
            if routed.is_none()
                && let Some(triples) = shapes.get(key)
                && !triples.is_empty()
            {
                let list = triples
                    .iter()
                    .map(|(h, e, k)| format!("({h}usize, {e}usize, {k}usize)"))
                    .collect::<Vec<_>>()
                    .join(", ");
                parts.push(format!(".routed_shapes(&[{list}])"));
            }
            if let Some(shapes) = drafter.get(key) {
                parts.push(format!(".drafter_shapes({})", six_list(shapes)));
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
            "pub(crate) const {name}: ShapeConstraint = {expression};"
        );
    }
    // The routed bodies' A8 row padding is instance data, not a formula: a plan knows the real
    // per-rank intermediate, and the stage needs the width the cubin was compiled at. Emit the
    // compiled pairs so the device stage can refuse a width no instance proves instead of
    // launching the released row layout on it.
    let mut padded_rows = Vec::new();
    for ((hidden, intermediate), values) in &routed_padded {
        assert_eq!(
            values.len(),
            1,
            "sparkflash-ops: ({hidden}, {intermediate}) names {values:?} routed paddings"
        );
        let padded = values.iter().next().expect("one padding");
        padded_rows.push(format!(
            "({hidden}usize, {intermediate}usize, {padded}usize)"
        ));
    }
    let _ = writeln!(
        generated,
        "/// The routed A8 row padding each compiled instance names, by (hidden, rank intermediate)."
    );
    let _ = writeln!(
        generated,
        "pub const ROUTED_PADDED: &[(usize, usize, usize)] = &[{}];",
        padded_rows.join(", ")
    );
    let _ = writeln!(
        generated,
        "/// The routed row padding a compiled instance names for this plan shape, if any."
    );
    let _ = writeln!(generated, "#[must_use]");
    let _ = writeln!(
        generated,
        "pub fn routed_padded(hidden: usize, intermediate: usize) -> Option<usize> {{"
    );
    let _ = writeln!(
        generated,
        "    ROUTED_PADDED.iter().find_map(|(h, i, padded)| (*h == hidden && *i == intermediate).then_some(*padded))"
    );
    let _ = writeln!(generated, "}}");
    let mut nvfp4_rows = Vec::new();
    for ((hidden, intermediate), cubins) in &nvfp4_prefill_cubins {
        assert_eq!(
            cubins.len(),
            1,
            "sparkflash-ops: ({hidden}, {intermediate}) names {cubins:?} nvfp4_prefill cubins"
        );
        let cubin = cubins.iter().next().expect("one nvfp4 cubin");
        nvfp4_rows.push(format!("({hidden}usize, {intermediate}usize, \"{cubin}\")"));
    }
    let _ = writeln!(
        generated,
        "/// The NVFP4 prefill cubin stem each compiled instance names, by (hidden, rank intermediate)."
    );
    let _ = writeln!(
        generated,
        "pub const NVFP4_PREFILL_CUBINS: &[(usize, usize, &str)] = &[{}];",
        nvfp4_rows.join(", ")
    );
    let _ = writeln!(
        generated,
        "/// The NVFP4 prefill cubin stem for this plan shape, if any."
    );
    let _ = writeln!(generated, "#[must_use]");
    let _ = writeln!(
        generated,
        "pub fn nvfp4_prefill_cubin(hidden: usize, intermediate: usize) -> Option<&'static str> {{"
    );
    let _ = writeln!(
        generated,
        "    NVFP4_PREFILL_CUBINS.iter().find_map(|(h, i, cubin)| (*h == hidden && *i == intermediate).then_some(*cubin))"
    );
    let _ = writeln!(generated, "}}");
    // The per-symbol format table. A symbol's format is looked up by its entry name at compile
    // time, so a catalogue helper cannot forget it and a body can never claim a decode no
    // instance recorded. This is the generated rule the catalogue key uses.
    generated.push_str(
        "/// The stored format each built entry symbol decodes, from its instance table.\n",
    );
    generated.push_str("#[allow(dead_code)] // a generated table exists for every built entry\n");
    generated.push_str("pub(crate) const INSTANCE_FORMATS: &[(&str, StoredFormat)] = &[\n");
    for (entry, format) in &entry_formats {
        let _ = writeln!(generated, "    (\"{entry}\", {format}),");
    }
    generated.push_str("];\n\n");
    generated.push_str("/// Whether two entry names are the same bytes.\n");
    generated.push_str("const fn entry_name_eq(left: &str, right: &str) -> bool {\n");
    generated.push_str("    let left = left.as_bytes();\n");
    generated.push_str("    let right = right.as_bytes();\n");
    generated.push_str("    if left.len() != right.len() {\n");
    generated.push_str("        return false;\n");
    generated.push_str("    }\n");
    generated.push_str("    let mut index = 0;\n");
    generated.push_str("    while index < left.len() {\n");
    generated.push_str("        if left[index] != right[index] {\n");
    generated.push_str("            return false;\n");
    generated.push_str("        }\n");
    generated.push_str("        index += 1;\n");
    generated.push_str("    }\n");
    generated.push_str("    true\n");
    generated.push_str("}\n\n");
    generated.push_str("/// The stored format the instance that builds `entry` states.\n");
    generated.push_str("///\n");
    generated
        .push_str("/// `None` is a symbol no instance builds: an embedded image's body, whose\n");
    generated.push_str("/// format the catalogue states by hand.\n");
    generated.push_str("#[allow(dead_code)]\n");
    generated.push_str("pub(crate) const fn entry_format(entry: &str) -> Option<StoredFormat> {\n");
    generated.push_str("    let mut index = 0;\n");
    generated.push_str("    while index < INSTANCE_FORMATS.len() {\n");
    generated.push_str("        if entry_name_eq(INSTANCE_FORMATS[index].0, entry) {\n");
    generated.push_str("            return Some(INSTANCE_FORMATS[index].1);\n");
    generated.push_str("        }\n");
    generated.push_str("        index += 1;\n");
    generated.push_str("    }\n");
    generated.push_str("    None\n");
    generated.push_str("}\n");
    generated
}
