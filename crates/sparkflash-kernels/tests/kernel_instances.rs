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

//! `kernels/instances.toml` is the build's one list of kernel instances.
//!
//! The build script validates the list while it runs; this test holds it against the other three
//! descriptions a kernel appears in: the source under kernels/, the `PROBED_KERNELS` table in
//! build.rs and the compiled baseline. It needs no nvcc, so a CPU host checks the wiring that the
//! CUDA host's byte comparison assumes.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use sparkflash_kernels::baseline::pins;

/// One [instance] table, as this test needs it.
struct Instance {
    source: String,
    entry: String,
    cubin: String,
    family: String,
    catalogue: Option<String>,
    shapes: BTreeMap<String, u64>,
}

fn instances() -> Vec<Instance> {
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let path = crate_dir.join("../../kernels/instances.toml");
    let text = std::fs::read_to_string(&path).expect("kernels/instances.toml is readable");
    let document: toml::Value = toml::from_str(&text).expect("kernels/instances.toml is TOML");
    assert_eq!(
        document.get("version").and_then(toml::Value::as_integer),
        Some(1),
        "the instance list carries version = 1"
    );
    document
        .get("instance")
        .and_then(toml::Value::as_array)
        .expect("[[instance]] tables")
        .iter()
        .map(|row| {
            let table = row.as_table().expect("an instance is a table");
            let string = |key: &str| {
                table
                    .get(key)
                    .and_then(toml::Value::as_str)
                    .unwrap_or_else(|| panic!("an instance has no string {key}"))
                    .to_owned()
            };
            let mut shapes = BTreeMap::new();
<<<<<<< HEAD
<<<<<<< HEAD
            for key in ["hidden", "experts", "top_k", "intermediate", "padded", "hc"] {
=======
=======
>>>>>>> 90346793 (ops: generate the rows and bulk catalogue rules from instances)
            for key in [
                "hidden",
                "experts",
                "top_k",
                "intermediate",
                "padded",
<<<<<<< HEAD
                "hc",
                "taps",
                "latent",
                "window",
                "markov_rank",
            ] {
>>>>>>> 7ed9dbba (kernels: build the DeepSeek drafter from kernel instances)
=======
                "max_top_k",
            ] {
>>>>>>> 90346793 (ops: generate the rows and bulk catalogue rules from instances)
                if let Some(value) = table.get(key).and_then(toml::Value::as_integer) {
                    assert!(value > 0, "{key} is positive");
                    shapes.insert(key.to_owned(), value as u64);
                }
            }
            Instance {
                source: string("source"),
                entry: string("entry"),
                cubin: table
                    .get("cubin")
                    .and_then(toml::Value::as_str)
                    .map_or_else(
                        || {
                            string("source")
                                .trim_start_matches("kernels/")
                                .trim_end_matches(".cu")
                                .to_owned()
                        },
                        str::to_owned,
                    ),
                family: string("family"),
                catalogue: table
                    .get("catalogue")
                    .and_then(toml::Value::as_str)
                    .map(str::to_owned),
                shapes,
            }
        })
        .collect()
}

#[test]
fn every_instance_names_a_source_and_an_entry_the_source_carries() {
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let kernels = crate_dir.join("../../kernels");
    let mut entries = BTreeSet::new();
    for instance in instances() {
        assert!(
            entries.insert(instance.entry.clone()),
            "{} is listed twice",
            instance.entry
        );
        let path = kernels.join(&instance.source);
        let body = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
        assert!(
            body.contains(&instance.entry),
            "{} does not appear in {}",
            instance.entry,
            path.display()
        );
        assert!(
<<<<<<< HEAD
<<<<<<< HEAD
            ["router", "routed", "seams"].contains(&instance.family.as_str()),
=======
            ["router", "routed", "drafter"].contains(&instance.family.as_str()),
>>>>>>> 7ed9dbba (kernels: build the DeepSeek drafter from kernel instances)
=======
            ["router", "routed", "rows"].contains(&instance.family.as_str()),
>>>>>>> 90346793 (ops: generate the rows and bulk catalogue rules from instances)
            "{} names family {:?}",
            instance.entry,
            instance.family
        );
<<<<<<< HEAD
<<<<<<< HEAD
        for key in match instance.family.as_str() {
            "router" => &["hidden", "experts", "top_k"][..],
            "routed" => &["hidden", "intermediate", "padded", "experts", "top_k"][..],
            "seams" => &["hidden"][..],
            _ => unreachable!(),
=======
        for key in match instance.family.as_str() {
            "router" => &["hidden", "experts", "top_k"][..],
            "routed" => &["hidden", "intermediate", "padded", "experts", "top_k"][..],
            _ => &["hidden", "intermediate", "experts", "top_k"][..],
>>>>>>> 90346793 (ops: generate the rows and bulk catalogue rules from instances)
        } {
=======
        let keys: &[&str] = match instance.family.as_str() {
            "router" => &["hidden", "experts", "top_k"],
            "routed" => &["hidden", "intermediate", "padded", "experts", "top_k"],
            "drafter" => &["hidden", "hc", "taps", "latent", "window", "markov_rank"],
            other => panic!("{} names family {other}", instance.entry),
        };
        for key in keys {
>>>>>>> 7ed9dbba (kernels: build the DeepSeek drafter from kernel instances)
            assert!(
                instance.shapes.contains_key(*key),
                "{} ({}) has no {key}",
                instance.entry,
                instance.family
            );
        }
    }
}

#[test]
fn released_instances_are_the_probed_and_pinned_ones_and_the_proof_instance_is_neither() {
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let build = std::fs::read_to_string(crate_dir.join("build.rs")).expect("build.rs is readable");
    let baseline: BTreeSet<String> = pins()
        .expect("the baseline parses")
        .into_iter()
        .map(|pin| pin.name)
        .collect();

    for instance in instances() {
        let source_name = instance.source.trim_start_matches("kernels/");
        assert!(
            build.contains(&format!("\"{source_name}\"")),
            "{} is not in build.rs PROBED_KERNELS",
            instance.source
        );
        // A released instance's cubin is its source stem; the proof instance deliberately is not.
        let released = instance.cubin == source_name.trim_end_matches(".cu");
        assert_eq!(
            baseline.contains(&instance.cubin),
            released,
            "{}: baseline membership must match whether the cubin is the released stem",
            instance.cubin
        );
    }
}

#[test]
fn the_router_family_has_its_released_shapes_and_a_second_shape() {
    let rows = instances();
    let routers: Vec<&Instance> = rows.iter().filter(|row| row.family == "router").collect();
    let released = routers
        .iter()
        .find(|row| row.cubin == "opt_router_sm121")
        .expect("the released router");
    assert_eq!(released.shapes["hidden"], 5120);
    assert_eq!(released.shapes["experts"], 384);
    assert_eq!(released.shapes["top_k"], 6);

    let second = routers
        .iter()
        .find(|row| row.entry == "opt_router_4096e256k8_sm121")
        .expect("the second-shape proof instance");
    assert_eq!(second.shapes["hidden"], 4096);
    assert_eq!(second.shapes["experts"], 256);
    assert_eq!(second.shapes["top_k"], 8);
    assert_ne!(second.cubin, released.cubin, "the proof has its own cubin");

    // The DSpark 128/3 router is a second released shape in the released cubin; both are built
    // from the same body, and the released symbol names are unchanged.
    assert!(routers.iter().any(|row| {
        row.cubin == "opt_router_sm121"
            && row.shapes["experts"] == 128
            && row.shapes["top_k"] == 3
            && row.entry == "opt_router_e128k3_sm121"
    }));

    let keys: BTreeSet<&str> = rows
        .iter()
        .filter_map(|row| row.catalogue.as_deref())
        .collect();
    for key in ["deepseek-router", "deepseek-moe", "deepseek-mtp"] {
        assert!(
            keys.contains(key),
            "the catalogue key {key} has no instance"
        );
    }
}
<<<<<<< HEAD
<<<<<<< HEAD

#[test]
fn the_seams_family_has_its_released_shapes_and_a_second_shape() {
    let rows = instances();
    let seams: Vec<&Instance> = rows.iter().filter(|row| row.family == "seams").collect();
    assert!(!seams.is_empty(), "the seams family has instances");

    // Every released seam entry records the model hidden width, and the compiled mHC bodies also
    // name the residual-stream count the source needs.
    for row in &seams {
        if row.entry == "opt_mhc_seam_4096h2_sm121" {
            continue;
        }
        assert_eq!(row.shapes["hidden"], 5120, "{}", row.entry);
    }
    for entry in [
        "opt_mhc_seam",
        "opt_mhc_post",
        "mhc_entry_bf16",
        "mhc_ffn_seams",
        "mhc_attn_residual",
        "mhc_ffn_epilogue",
    ] {
        let row = seams
            .iter()
            .find(|row| row.entry == entry)
            .unwrap_or_else(|| panic!("{entry} is not in the seams family"));
        assert_eq!(row.shapes.get("hc").copied(), Some(4), "{entry}");
    }
    // The runtime-width entries record only the hidden width; they must not claim a stream count
    // they do not compile against.
    for entry in [
        "rope_rotate_bf16",
        "kv_norm_rope_bf16",
        "window_quant_fp8_bf16",
        "kv_append_bf16",
        "rope_rotate_rows_bf16",
        "w8a8_prologue_e4m3",
        "w8a8_prologue_bf16_e4m3",
        "shared_swiglu_f32",
        "rmsnorm_sm121",
    ] {
        let row = seams
            .iter()
            .find(|row| row.entry == entry)
            .unwrap_or_else(|| panic!("{entry} is not in the seams family"));
        assert!(!row.shapes.contains_key("hc"), "{entry} claims hc");
    }

    let second = seams
        .iter()
        .find(|row| row.entry == "opt_mhc_seam_4096h2_sm121")
        .expect("the seams second-shape proof instance");
    assert_eq!(second.shapes["hidden"], 4096);
    assert_eq!(second.shapes["hc"], 2);
    assert_ne!(second.cubin, "opt_seams_sm121");
    let released = seams
        .iter()
        .find(|row| row.cubin == "opt_seams_sm121")
        .expect("the released seams cubin");
    assert_ne!(second.cubin, released.cubin, "the proof has its own cubin");

    let keys: BTreeSet<&str> = seams.iter().filter_map(|row| row.catalogue.as_deref()).collect();
    for key in [
        "deepseek-hyperconnection",
        "deepseek-rope",
        "deepseek-quantize",
        "deepseek-rmsnorm",
    ] {
        assert!(keys.contains(key), "the catalogue key {key} has no seam instance");
    }
=======
#[test]
fn the_drafter_family_has_its_released_shape_and_a_second_shape() {
    let rows = instances();
    let drafter: Vec<&Instance> = rows.iter().filter(|row| row.family == "drafter").collect();
    let released: Vec<&Instance> = drafter
        .iter()
        .copied()
        .filter(|row| row.cubin == "opt_draft_sm121")
        .collect();
    assert_eq!(
        released.len(),
        15,
        "the released drafter cubin carries fifteen entries"
    );
    for row in &released {
        assert_eq!(row.shapes["hidden"], 5120);
        assert_eq!(row.shapes["hc"], 4);
        assert_eq!(row.shapes["taps"], 3);
        assert_eq!(row.shapes["latent"], 512);
        assert_eq!(row.shapes["window"], 128);
        assert_eq!(row.shapes["markov_rank"], 256);
        assert_eq!(row.catalogue.as_deref(), Some("deepseek-mtp"));
    }

    let second = drafter
        .iter()
        .find(|row| row.entry == "opt_draft_taps_4096h2c2t_sm121")
        .expect("the second-shape proof instance");
    assert_eq!(second.shapes["hidden"], 4096);
    assert_eq!(second.shapes["hc"], 2);
    assert_eq!(second.shapes["taps"], 2);
    assert_ne!(
        second.cubin, "opt_draft_sm121",
        "the proof has its own cubin"
    );
    assert!(
        second.catalogue.is_none(),
        "the proof is not a catalogue shape"
    );
>>>>>>> 7ed9dbba (kernels: build the DeepSeek drafter from kernel instances)
=======
#[test]
fn the_rows_family_has_its_released_shapes_and_a_second_shape() {
    let rows = instances();
    let family: Vec<&Instance> = rows.iter().filter(|row| row.family == "rows").collect();
    assert!(!family.is_empty(), "the rows family has instances");
    let released = family
        .iter()
        .find(|row| row.entry == "opt_rows_lm_head")
        .expect("the released rows LM head");
    assert_eq!(released.shapes["hidden"], 5120);
    assert_eq!(released.cubin, "opt_rows_sm121");
    assert_eq!(released.shapes["intermediate"], 576);
    assert_eq!(released.shapes["experts"], 384);
    assert_eq!(released.shapes["top_k"], 6);

    let second = family
        .iter()
        .find(|row| row.entry == "b12x_hostw_gemv_m1_bf16w_4096_sm121")
        .expect("the rows family's second-shape proof instance");
    assert_eq!(second.shapes["hidden"], 4096);
    assert_ne!(second.cubin, "b12x_hostw_gemv_m1_sm121");
    assert!(
        second.catalogue.is_none(),
        "the proof claims no catalogue shape"
    );

    for key in [
        "deepseek-rows-norm",
        "deepseek-rows-mlp",
        "deepseek-rows-gemm",
        "deepseek-rows-activation",
        "deepseek-rows-combine",
    ] {
        assert!(
            family
                .iter()
                .any(|row| row.catalogue.as_deref() == Some(key)),
            "the catalogue key {key} has no rows instance"
        );
    }
>>>>>>> 90346793 (ops: generate the rows and bulk catalogue rules from instances)
}
