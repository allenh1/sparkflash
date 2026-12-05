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

//! Every released model's rank-file plan, pinned (doc 11 W0b).
//!
//! The weights line (W) moves how a checkpoint's tensors are split, grouped, tiled and padded. A
//! step there must not move any released model's rank file, and the plan hash alone cannot see
//! that: it covers each shard's name, rule, sections and padded-share fill, not its group or B12x
//! tiling. So each release's plan is pinned by two values at every rank of worlds
//! 1, 2 and 4: the plan hash, and the converted file's layout digest
//! (`ConvertedRankHeader::layout_digest`), which hashes the whole index but the weight digests.
//!
//! The converter and the serve loader each build the plan from the headers in their own way
//! (`load_checkpoint_headers_once` with the stored formats, against `tp4_resident`'s entries with
//! the engine plan's): a rank file is only safe to refuse on a plan mismatch once both agree, on
//! the plan hash and on the B12x choices the layout digest sees, so the gate asserts both.
//!
//! It reads only headers, from skeletons (`scripts/release-skeleton.py`), through the release open
//! gate's `SPARKFLASH_RELEASE_SKELETON`: the build root (one directory per tag) checks every tag,
//! and a single tag's directory checks that tag. A tag whose directory is missing from the root
//! fails by name. `SPARKFLASH_PIN_PRINT=1` prints the computed table as the literal below instead
//! of comparing it. Every tensor's class, as its layout row states it, must equal the name
//! classifier's (doc 11 W2a). Run with `--ignored`.

use std::path::{Path, PathBuf};

use sparkflash_deepseek_forward::tp4_operands::RELEASED_PLAN_HASH;
use sparkflash_device::converted::{load_checkpoint_headers_once, plan_rank_file};
use sparkflash_device::resident::{ResidentPlan, classify};

const WORLDS: [usize; 3] = [1, 2, 4];

/// Each pinned release, with the sha256 of the `config.json` the pins were taken from, so a tag
/// pointed at another checkpoint is noticed. The pins were taken with GLM and Qwen3.8 converted
/// with the 640 padding on (the console's choice then) and the others with it off; none of their
/// tensors was padded, so retiring the padding (W3a) moved no pin.
const TAGS: &[(&str, &str)] = &[
    (
        "deepseek-v41-official",
        "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879",
    ),
    (
        "deepseek-v41-finetune",
        "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879",
    ),
    (
        "glm53-flash",
        "bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f",
    ),
    (
        "inkling2-small",
        "95bd7a6ad4f63011c068fcdc2243d7e2323b2e22329d34707687deccdf6f5a00",
    ),
    (
        "qwen38-nvfp4",
        "deef67a61f3311faf051b23dc4192f442c7fee4f9cd2f38cbcbe4da55c763a80",
    ),
    (
        "qwen4-35b-fp8",
        "fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f",
    ),
];

/// (tag, world, rank, plan_hash, layout_digest).
#[rustfmt::skip]
const PINS: &[(&str, usize, usize, u64, u64)] = &[
    ("deepseek-v41-official", 1, 0, 0x9a59_035f_c407_76c8, 0x8660_d9f2_3907_efa0),
    ("deepseek-v41-official", 2, 0, 0x9a59_035f_c407_76c8, 0x1394_223e_1936_0469),
    ("deepseek-v41-official", 2, 1, 0x9a59_035f_c407_76c8, 0x581d_5341_08b6_ef6e),
    ("deepseek-v41-official", 4, 0, 0x9a59_035f_c407_76c8, 0xd8e7_6fa6_45ba_9b24),
    ("deepseek-v41-official", 4, 1, 0x9a59_035f_c407_76c8, 0x6374_4d53_afe8_244f),
    ("deepseek-v41-official", 4, 2, 0x9a59_035f_c407_76c8, 0xec66_64dd_17db_09b6),
    ("deepseek-v41-official", 4, 3, 0x9a59_035f_c407_76c8, 0x2ea7_300a_ca31_2909),
    ("deepseek-v41-finetune", 1, 0, 0x9a59_035f_c407_76c8, 0x8660_d9f2_3907_efa0),
    ("deepseek-v41-finetune", 2, 0, 0x9a59_035f_c407_76c8, 0x1394_223e_1936_0469),
    ("deepseek-v41-finetune", 2, 1, 0x9a59_035f_c407_76c8, 0x581d_5341_08b6_ef6e),
    ("deepseek-v41-finetune", 4, 0, 0x9a59_035f_c407_76c8, 0xd8e7_6fa6_45ba_9b24),
    ("deepseek-v41-finetune", 4, 1, 0x9a59_035f_c407_76c8, 0x6374_4d53_afe8_244f),
    ("deepseek-v41-finetune", 4, 2, 0x9a59_035f_c407_76c8, 0xec66_64dd_17db_09b6),
    ("deepseek-v41-finetune", 4, 3, 0x9a59_035f_c407_76c8, 0x2ea7_300a_ca31_2909),
    ("glm53-flash", 1, 0, 0x73fa_5487_efb8_2386, 0x7336_f99c_17a4_ccc8),
    ("glm53-flash", 2, 0, 0x8968_5b33_0f23_5b78, 0x349d_f7f4_41ce_d15b),
    ("glm53-flash", 2, 1, 0x8968_5b33_0f23_5b78, 0x75db_2f97_7915_ac02),
    ("glm53-flash", 4, 0, 0x8968_5b33_0f23_5b78, 0xfae8_6f0e_e7a4_a384),
    ("glm53-flash", 4, 1, 0x8968_5b33_0f23_5b78, 0xe703_f269_ac34_73d9),
    ("glm53-flash", 4, 2, 0x8968_5b33_0f23_5b78, 0x555b_4f49_67f3_6d9e),
    ("glm53-flash", 4, 3, 0x8968_5b33_0f23_5b78, 0xa5ba_39e2_0990_3383),
    ("inkling2-small", 1, 0, 0x9e3f_03ea_8c9d_e65f, 0x5ed2_fbec_b29f_f4b5),
    ("inkling2-small", 2, 0, 0xa545_9c63_21a3_4173, 0xdbf1_6b7e_40df_da7f),
    ("inkling2-small", 2, 1, 0xa545_9c63_21a3_4173, 0x7f9e_79ba_b685_71f8),
    ("inkling2-small", 4, 0, 0xa545_9c63_21a3_4173, 0xe34d_f34d_fbea_9320),
    ("inkling2-small", 4, 1, 0xa545_9c63_21a3_4173, 0x93e7_fd91_947b_84b3),
    ("inkling2-small", 4, 2, 0xa545_9c63_21a3_4173, 0xb0eb_a3c7_5eb0_750e),
    ("inkling2-small", 4, 3, 0xa545_9c63_21a3_4173, 0x3ec1_b843_120b_2aa1),
    ("qwen38-nvfp4", 1, 0, 0xa84f_0843_3a50_c593, 0xefc3_a1a9_b313_3403),
    ("qwen38-nvfp4", 2, 0, 0x2578_f081_019c_072f, 0x9ac7_32d5_3211_853c),
    ("qwen38-nvfp4", 2, 1, 0x2578_f081_019c_072f, 0x20b6_c41e_3e24_5277),
    ("qwen38-nvfp4", 4, 0, 0xaf17_4fd4_2044_d0b7, 0x50e7_dd91_87d2_bae6),
    ("qwen38-nvfp4", 4, 1, 0xaf17_4fd4_2044_d0b7, 0x08ad_be42_6875_7a30),
    ("qwen38-nvfp4", 4, 2, 0xaf17_4fd4_2044_d0b7, 0x9b69_35c3_882f_1127),
    ("qwen38-nvfp4", 4, 3, 0xaf17_4fd4_2044_d0b7, 0x2f14_a434_8bc3_884e),
    ("qwen4-35b-fp8", 1, 0, 0x5576_c15b_4b9f_bd0b, 0x3d41_8e15_a551_621b),
    ("qwen4-35b-fp8", 2, 0, 0xb59b_2761_cfd0_0225, 0x4246_dd7a_2ba4_4e4a),
    ("qwen4-35b-fp8", 2, 1, 0xb59b_2761_cfd0_0225, 0x6ffd_515c_5ffd_d2ef),
    ("qwen4-35b-fp8", 4, 0, 0x28bc_fa76_90d0_017d, 0x5f43_7c1b_c216_ff32),
    ("qwen4-35b-fp8", 4, 1, 0x28bc_fa76_90d0_017d, 0xef23_b2a7_be4b_09ed),
    ("qwen4-35b-fp8", 4, 2, 0x28bc_fa76_90d0_017d, 0x2dfc_1096_5249_f8fc),
    ("qwen4-35b-fp8", 4, 3, 0x28bc_fa76_90d0_017d, 0x67de_f4a1_0956_d09f),
];

fn sha256(path: &Path) -> String {
    let output = std::process::Command::new("sha256sum")
        .arg(path)
        .output()
        .unwrap_or_else(|error| panic!("sha256sum {}: {error}", path.display()));
    String::from_utf8_lossy(&output.stdout)
        .split_whitespace()
        .next()
        .unwrap_or_default()
        .to_owned()
}

#[test]
#[ignore = "needs SPARKFLASH_RELEASE_SKELETON: the release skeletons' root, or one of them"]
fn every_release_keeps_its_pinned_plans() {
    let named = PathBuf::from(
        std::env::var_os("SPARKFLASH_RELEASE_SKELETON")
            .expect("SPARKFLASH_RELEASE_SKELETON names the skeleton root or one tag's skeleton"),
    );
    // One tag's skeleton (it holds a config) checks that tag; the root checks them all.
    let (root, only) = if named.join("config.json").is_file() {
        let tag = named
            .file_name()
            .and_then(|name| name.to_str())
            .map(str::to_owned);
        assert!(
            TAGS.iter().any(|pin| Some(pin.0) == tag.as_deref()),
            "{} is no pinned tag's skeleton; the tags are {:?}",
            named.display(),
            TAGS.iter().map(|pin| pin.0).collect::<Vec<_>>()
        );
        (
            named.parent().map(Path::to_path_buf).unwrap_or_default(),
            tag,
        )
    } else {
        (named, None)
    };
    let print = std::env::var("SPARKFLASH_PIN_PRINT").is_ok_and(|value| value == "1");
    let mut failures = Vec::new();
    let mut printed = Vec::new();
    for &(tag, config_sha) in TAGS {
        if only.as_deref().is_some_and(|only| only != tag) {
            continue;
        }
        let dir = root.join(tag);
        if !dir.join("config.json").is_file() {
            failures.push(format!("{tag}: no skeleton at {}", dir.display()));
            continue;
        }
        let sha = sha256(&dir.join("config.json"));
        if print {
            printed.push(format!("    // {tag}: config.json sha256 {sha}"));
        } else if !config_sha.is_empty() && sha != config_sha {
            failures.push(format!(
                "{tag}: config.json is {sha}, the pins were taken from {config_sha}"
            ));
            continue;
        }
        let (_source, entries) = match load_checkpoint_headers_once(&dir) {
            Ok(headers) => headers,
            Err(error) => {
                failures.push(format!("{tag}: the converter's headers: {error}"));
                continue;
            }
        };
        // The layout's row states each tensor's class (doc 11 W2a); it must agree with the name
        // classifier on every tensor of a real checkpoint before the plan reads it instead.
        // A packed weight's escape list is planned with its weight, never classified alone.
        for entry in entries
            .iter()
            .filter(|entry| !entry.name.ends_with(".escape"))
        {
            match classify(&entry.name) {
                Ok(named) if named == entry.class => {}
                Ok(named) => failures.push(format!(
                    "{tag} {}: the layout states {:?}, the name classifier {named:?}",
                    entry.name, entry.class
                )),
                Err(error) => failures.push(format!("{tag} {}: {error}", entry.name)),
            }
        }
        for world in WORLDS {
            for rank in 0..world {
                let at = format!("{tag} rank {rank}/{world}");
                let converter = match ResidentPlan::plan(rank, world, entries.clone()) {
                    Ok(plan) => plan,
                    Err(error) => {
                        failures.push(format!("{at}: the converter's plan: {error}"));
                        continue;
                    }
                };
                let layout_of = |plan: &ResidentPlan| {
                    plan_rank_file(plan, rank, world).map(|planned| planned.header.layout_digest())
                };
                let layout = match layout_of(&converter) {
                    Ok(layout) => layout,
                    Err(error) => {
                        failures.push(format!("{at}: the planned rank file: {error}"));
                        continue;
                    }
                };
                let evidence = tempfile::tempdir().expect("an evidence directory");
                let (rank_text, world_text) = (rank.to_string(), world.to_string());
                let argv = [
                    "--checkpoint",
                    dir.to_str().expect("a UTF-8 path"),
                    "--tp-rank",
                    &rank_text,
                    "--tp-world-size",
                    &world_text,
                    "--evidence-dir",
                    evidence.path().to_str().expect("a UTF-8 path"),
                ];
                let loader = match sparkflash_deepseek_forward::tp4_resident::setup_for_chain(&argv)
                {
                    Ok((setup, _source)) => setup.plan,
                    Err(error) => {
                        failures.push(format!("{at}: the loader's plan: {error}"));
                        continue;
                    }
                };
                let plan_hash = converter.plan_hash();
                if loader.plan_hash() != plan_hash {
                    let differs = converter
                        .shards()
                        .iter()
                        .zip(loader.shards())
                        .find(|(ours, theirs)| {
                            (&ours.name, ours.rule, &ours.sections)
                                != (&theirs.name, theirs.rule, &theirs.sections)
                        })
                        .map_or_else(
                            || {
                                format!(
                                    "{} shards against {}",
                                    converter.shards().len(),
                                    loader.shards().len()
                                )
                            },
                            |(ours, theirs)| {
                                format!(
                                    "first at {}: {:?} {:?} against {} {:?} {:?}",
                                    ours.name,
                                    ours.rule,
                                    ours.sections,
                                    theirs.name,
                                    theirs.rule,
                                    theirs.sections
                                )
                            },
                        );
                    failures.push(format!(
                        "{at}: the converter's plan hash {plan_hash:#018x} is not the loader's {:#018x}, {differs}",
                        loader.plan_hash()
                    ));
                }
                match layout_of(&loader) {
                    Ok(theirs) if theirs == layout => {}
                    Ok(theirs) => failures.push(format!(
                        "{at}: the converter's layout digest {layout:#018x} is not the loader's \
                         {theirs:#018x}: the two plans make different B12x or group choices"
                    )),
                    Err(error) => {
                        failures.push(format!("{at}: the loader's planned rank file: {error}"))
                    }
                }
                if tag == "deepseek-v41-official" && world == 4 && plan_hash != RELEASED_PLAN_HASH {
                    failures.push(format!(
                        "{at}: plan hash {plan_hash:#018x} is not the released {RELEASED_PLAN_HASH:#018x} \
                         (tp4_operands): the plan moved since the release window, or this is another \
                         checkpoint; do not edit the constant"
                    ));
                }
                if print {
                    printed.push(format!(
                        "    (\"{tag}\", {world}, {rank}, {plan_hash:#018x}, {layout:#018x}),"
                    ));
                    continue;
                }
                match PINS
                    .iter()
                    .find(|pin| (pin.0, pin.1, pin.2) == (tag, world, rank))
                {
                    None => failures.push(format!("{at}: no pin")),
                    Some(&(_, _, _, pinned_hash, pinned_layout)) => {
                        if (plan_hash, layout) != (pinned_hash, pinned_layout) {
                            failures.push(format!(
                                "{at}: plan_hash {plan_hash:#018x} layout_digest {layout:#018x}, \
                                 pinned {pinned_hash:#018x} {pinned_layout:#018x}"
                            ));
                        }
                    }
                }
            }
        }
    }
    if print {
        println!("{}", printed.join("\n"));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
