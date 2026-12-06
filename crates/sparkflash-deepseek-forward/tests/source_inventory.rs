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

//! The inventory gate for milestone 2 A.
//!
//! The counts below are the tip's (onboard/sprint2 at 97a82484). Each is a ceiling: a change may
//! reduce it, never raise it. A new file with a count above zero is a failure until its budget is
//! stated here. The four-rank sites are a separate table because milestone 3 owns draining them.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Counts {
    /// `ModelConfig` mentions (the type, its constructors and its values).
    model_config: usize,
    /// Field reads through a variable named `config`.
    config_reads: usize,
    /// Uses of the forward's named model constants.
    model_constants: usize,
    /// Literal released shapes (5120, 4096, 4608, 384, ...).
    shape_literals: usize,
    /// String literals that spell a checkpoint tensor name.
    tensor_names: usize,
    /// String literals that spell a kernel symbol.
    kernel_symbols: usize,
}

/// The tip's per-file ceilings, counted outside `#[cfg(test)]` items. Only these may fall.
const BUDGET: &[(&str, Counts)] = &[
    (
        "src/attention_device.rs",
        Counts {
            model_config: 11,
            config_reads: 40,
            model_constants: 0,
            shape_literals: 0,
            tensor_names: 7,
            kernel_symbols: 0,
        },
    ),
    (
        "src/engram_device_state.rs",
        Counts {
            model_config: 2,
            config_reads: 6,
            model_constants: 0,
            shape_literals: 0,
            tensor_names: 2,
            kernel_symbols: 0,
        },
    ),
    (
        "src/layer_device.rs",
        Counts {
            model_config: 0,
            config_reads: 0,
            model_constants: 0,
            shape_literals: 0,
            tensor_names: 8,
            kernel_symbols: 11,
        },
    ),
    (
        "src/moe_device.rs",
        Counts {
            // The expert bind carries both NVFP4 factors, the packed escape plane and the row
            // scale plane, so the module names the conventions, reads the group geometry from the
            // opened plan, and loads the row-scaled expert body by symbol.
            model_config: 8,
            config_reads: 20,
            model_constants: 0,
            shape_literals: 0,
            tensor_names: 3,
            // opt_mma_fp8_rowscale_f32o for gate/up and for down, and the activation quantiser that
            // feeds them: the row-scaled expert path's three launch symbols.
            kernel_symbols: 3,
        },
    ),
    (
        "src/open_manifest.rs",
        Counts {
            model_config: 2,
            config_reads: 0,
            model_constants: 0,
            shape_literals: 0,
            tensor_names: 0,
            kernel_symbols: 0,
        },
    ),
    (
        "src/plan.rs",
        Counts {
            model_config: 12,
            config_reads: 1,
            model_constants: 0,
            shape_literals: 0,
            tensor_names: 1,
            kernel_symbols: 17,
        },
    ),
    (
        "src/resident_weights.rs",
        Counts {
            model_config: 10,
            config_reads: 49,
            model_constants: 0,
            shape_literals: 0,
            tensor_names: 42,
            kernel_symbols: 0,
        },
    ),
    (
        "src/tp4_combine.rs",
        Counts {
            model_config: 0,
            config_reads: 0,
            model_constants: 0,
            shape_literals: 0,
            tensor_names: 0,
            kernel_symbols: 2,
        },
    ),
    (
        "src/tp4_forward.rs",
        Counts {
            model_config: 28,
            config_reads: 180,
            model_constants: 9,
            shape_literals: 1,
            tensor_names: 73,
            // 62: the counter strips a ".cubin" suffix again before its identifier test. It had
            // stopped at the dot, so the pins this branch recorded were measured blind and read
            // lower than main's 65; 62 is this file's true count.
            kernel_symbols: 62,
        },
    ),
    (
        "src/tp4_forward/batch.rs",
        Counts {
            model_config: 0,
            config_reads: 6,
            model_constants: 0,
            shape_literals: 0,
            tensor_names: 0,
            kernel_symbols: 0,
        },
    ),
    (
        "src/tp4_forward/bulk.rs",
        Counts {
            model_config: 0,
            config_reads: 0,
            model_constants: 0,
            shape_literals: 0,
            tensor_names: 0,
            kernel_symbols: 11,
        },
    ),
    (
        "src/tp4_forward/draft.rs",
        Counts {
            model_config: 0,
            config_reads: 0,
            model_constants: 0,
            shape_literals: 1,
            tensor_names: 10,
            // 33: main's 31 plus two drafter cubin names, now that the counter sees the stems.
            kernel_symbols: 33,
        },
    ),
    (
        "src/tp4_forward/lanes.rs",
        Counts {
            model_config: 0,
            config_reads: 0,
            model_constants: 4,
            shape_literals: 1,
            tensor_names: 0,
            kernel_symbols: 0,
        },
    ),
    (
        "src/tp4_forward/rows.rs",
        Counts {
            model_config: 0,
            config_reads: 0,
            model_constants: 0,
            shape_literals: 1,
            tensor_names: 2,
            // opt_mma_hostw_bf16a_bf16w is the seventh symbol: a BF16-stored projection over
            // BF16 activation rows, which the f32 row hostw kernels cannot take.
            kernel_symbols: 7,
        },
    ),
    (
        "src/tp4_forward/spec.rs",
        Counts {
            model_config: 4,
            config_reads: 1,
            model_constants: 0,
            shape_literals: 1,
            tensor_names: 2,
            kernel_symbols: 0,
        },
    ),
    (
        "src/nvfp4_prefill.rs",
        Counts {
            // The eight wrappers of the shared tile body's FP4 weight mode: two conventions and
            // the prompt and rows forms, plus the release's own gate/up and down pair.
            model_config: 0,
            config_reads: 0,
            model_constants: 0,
            shape_literals: 0,
            tensor_names: 0,
            kernel_symbols: 12,
        },
    ),
    (
        "src/tp4_operands.rs",
        Counts {
            // The operands module names the seven projection leaves a shard can be and reads
            // the format the opened plan states, so the header gate judges a checkpoint by the
            // description it was opened with rather than by a second copy of the model's facts.
            model_config: 2,
            config_reads: 1,
            model_constants: 0,
            shape_literals: 0,
            tensor_names: 7,
            kernel_symbols: 1,
        },
    ),
    (
        "src/tp4_prefill.rs",
        Counts {
            model_config: 4,
            config_reads: 6,
            model_constants: 0,
            shape_literals: 0,
            tensor_names: 0,
            kernel_symbols: 0,
        },
    ),
    (
        "src/tp4_resident.rs",
        Counts {
            model_config: 5,
            config_reads: 0,
            model_constants: 0,
            shape_literals: 0,
            tensor_names: 0,
            kernel_symbols: 1,
        },
    ),
    (
        "src/tp4_smoke.rs",
        Counts {
            model_config: 0,
            config_reads: 0,
            model_constants: 0,
            shape_literals: 0,
            tensor_names: 0,
            kernel_symbols: 1,
        },
    ),
    // Milestone 4's stated walk (GLM-5.3-Flash on the base). Its blocks, draft stack and tower
    // bind the converted arena by the base's canonical part-tensor names, the spelling the
    // released walk binds by under its own ceiling above; the draft reads the DFlash 2 config the
    // drafter was trained with. The narrow is the walk's one table symbol.
    (
        "src/tp4_forward/stated.rs",
        Counts {
            model_config: 0,
            config_reads: 0,
            model_constants: 0,
            shape_literals: 0,
            tensor_names: 16,
            kernel_symbols: 1,
        },
    ),
    (
        // A new file's stated budget (Inkling's DFlare drafter, doc 09 Inkling D): the drafter's
        // own block size, read from its stated config.
        "src/tp4_forward/stated_dflare.rs",
        Counts {
            model_config: 0,
            config_reads: 1,
            model_constants: 0,
            shape_literals: 0,
            tensor_names: 0,
            kernel_symbols: 0,
        },
    ),
    (
        "src/tp4_forward/stated_draft.rs",
        Counts {
            model_config: 0,
            config_reads: 9,
            model_constants: 0,
            shape_literals: 0,
            tensor_names: 30,
            kernel_symbols: 0,
        },
    ),
    (
        "src/tp4_forward/vision.rs",
        Counts {
            model_config: 0,
            config_reads: 0,
            model_constants: 0,
            shape_literals: 0,
            tensor_names: 2,
            kernel_symbols: 1,
        },
    ),
    (
        "src/tp4_tail.rs",
        Counts {
            model_config: 0,
            config_reads: 0,
            model_constants: 0,
            shape_literals: 0,
            tensor_names: 0,
            kernel_symbols: 2,
        },
    ),
    // DFly2's block-6 drafter, added as a Rust arm: it reads the drafter's config and spells the
    // expert tensors it binds. The row is the debt the ratchet exists to show - the drafter is a
    // description-shaped model fact living in Rust - and it only goes down from here.
    (
        "src/tp4_forward/dfly2.rs",
        Counts {
            model_config: 0,
            config_reads: 29,
            model_constants: 0,
            shape_literals: 0,
            tensor_names: 36,
            kernel_symbols: 2,
        },
    ),
    (
        "src/tp4_forward/stated_dfly2.rs",
        Counts {
            model_config: 0,
            config_reads: 33,
            model_constants: 0,
            shape_literals: 0,
            tensor_names: 26,
            kernel_symbols: 2,
        },
    ),
    // The tower's per-rank decision reads the plan's width; the dense arm's stated block spells
    // one shape, and the draft binds one more tensor than it did.
    (
        "src/device_link.rs",
        Counts {
            model_config: 2,
            config_reads: 0,
            model_constants: 0,
            shape_literals: 0,
            tensor_names: 0,
            kernel_symbols: 3,
        },
    ),
    (
        "src/tp4_forward/stated_block.rs",
        Counts {
            model_config: 0,
            config_reads: 0,
            model_constants: 0,
            shape_literals: 1,
            tensor_names: 0,
            kernel_symbols: 0,
        },
    ),
];

/// The rank-count sites, on their own list so milestone 3 can drain them without touching A's
/// model-value and tensor-name budgets.
///
/// The one entry left is the attn-operands evidence row: it pins the released world-4 plan's own
/// group bytes, is not on the served path, and its constants are the released instances' sizes.
const FOUR_RANK_BUDGET: &[(&str, usize)] = &[
    // The drafter's sum has nothing to exchange at one rank (a world check, not a width).
    ("src/tp4_forward/stated_dflare.rs", 1),
    ("src/tp4_operands.rs", 1),
];

const MODEL_CONSTANTS: &[&str] = &[
    "HIDDEN",
    "VOCAB_PER_RANK",
    "HC_MULT",
    "MLA_LATENT",
    "DEFAULT_COMBINE_ROWS",
    "PREDICTOR_ROWS",
    "WINDOW_QUANT_BLOCK",
    "WINDOW_CODE_BYTES",
    "WINDOW_SCALE_BYTES",
    "SEAM_RING_ROWS",
    "OPT_SEAMS_SCRATCH",
];

const SHAPE_LITERALS: &[&str] = &["5120", "32320", "4096", "2560", "4608", "576", "640", "384"];

fn crate_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

fn rust_sources(directory: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(directory)
        .expect("the forward crate has a source directory")
        .filter_map(Result::ok)
    {
        let path = entry.path();
        if path.is_dir() {
            rust_sources(&path, out);
        } else if path.extension().and_then(|extension| extension.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

/// Splits source into code with comments and string bodies blanked, plus the string bodies.
fn code_and_strings(source: &str) -> (String, Vec<String>) {
    let bytes = source.as_bytes();
    let mut code = String::with_capacity(source.len());
    let mut strings = Vec::new();
    let mut index = 0;
    while index < bytes.len() {
        if source[index..].starts_with("//") {
            while index < bytes.len() && bytes[index] != b'\n' {
                index += 1;
            }
            continue;
        }
        if source[index..].starts_with("/*") {
            let mut depth = 1usize;
            index += 2;
            while index < bytes.len() && depth > 0 {
                if source[index..].starts_with("/*") {
                    depth += 1;
                    index += 2;
                } else if source[index..].starts_with("*/") {
                    depth -= 1;
                    index += 2;
                } else {
                    if bytes[index] == b'\n' {
                        code.push('\n');
                    }
                    index += 1;
                }
            }
            continue;
        }
        if let Some((start, hashes)) = raw_string_start(source, index) {
            let content_start = start;
            let closing = format!("\"{}", "#".repeat(hashes));
            let end = if let Some(found) = source[content_start..].find(&closing) {
                strings.push(source[content_start..content_start + found].to_string());
                content_start + found + closing.len()
            } else {
                strings.push(source[content_start..].to_string());
                bytes.len()
            };
            code.push(' ');
            index = end;
            continue;
        }
        if bytes[index] == b'"' {
            let mut end = index + 1;
            let mut text = String::new();
            while end < bytes.len() {
                match bytes[end] {
                    b'\\' => {
                        if end + 1 < bytes.len() {
                            text.push(bytes[end + 1] as char);
                        }
                        end += 2;
                    }
                    b'"' => {
                        end += 1;
                        break;
                    }
                    byte => {
                        text.push(byte as char);
                        end += 1;
                    }
                }
            }
            strings.push(text);
            code.push(' ');
            index = end;
            continue;
        }
        if bytes[index] == b'\'' {
            // A character literal ends before the next quote; a lifetime has no closing quote.
            let mut end = index + 1;
            let mut closed = false;
            while end < bytes.len() && end <= index + 6 {
                if bytes[end] == b'\\' {
                    end += 2;
                } else if bytes[end] == b'\'' {
                    end += 1;
                    closed = true;
                    break;
                } else {
                    end += 1;
                }
            }
            if closed {
                code.push(' ');
                index = end;
                continue;
            }
        }
        let ch = source[index..]
            .chars()
            .next()
            .expect("an index in the source");
        code.push(ch);
        index += ch.len_utf8();
    }
    (code, strings)
}

/// If a raw string starts at `index`, returns (body start, hash count).
fn raw_string_start(source: &str, index: usize) -> Option<(usize, usize)> {
    let bytes = source.as_bytes();
    let mut at = index;
    if bytes.get(at) == Some(&b'b') {
        at += 1;
    }
    if bytes.get(at) != Some(&b'r') {
        return None;
    }
    at += 1;
    let mut hashes = 0;
    while bytes.get(at) == Some(&b'#') {
        hashes += 1;
        at += 1;
    }
    (bytes.get(at) == Some(&b'"')).then_some((at + 1, hashes))
}

fn strip_test_items(source: &str) -> String {
    // A test module repeats model values in its fixtures. Counting them would hide a real use
    // that moved into production code behind a test that grows, so the inventory counts the
    // non-test source only (the milestone's done criterion is a grep of the non-test sources).
    let mut bytes = source.as_bytes().to_vec();
    let mut from = 0usize;
    while let Some(at) = source[from..].find("#[cfg(test)]") {
        let at = from + at;
        let Some(open) = source[at..].find('{').map(|offset| at + offset) else {
            break;
        };
        let mut depth = 0usize;
        let mut index = open;
        while index < bytes.len() {
            match bytes[index] {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        index += 1;
                        break;
                    }
                }
                _ => {}
            }
            index += 1;
        }
        for byte in &mut bytes[at..index] {
            if *byte != b'\n' {
                *byte = b' ';
            }
        }
        from = index;
    }
    String::from_utf8(bytes).expect("a Rust source is UTF-8")
}

fn count_file(source: &str) -> (Counts, usize) {
    let source = strip_test_items(source);
    let (code, strings) = code_and_strings(&source);
    let mut counts = Counts {
        model_config: code.matches("ModelConfig").count(),
        config_reads: code.matches("config.").count(),
        ..Counts::default()
    };
    for token in code.split(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_')) {
        if MODEL_CONSTANTS.contains(&token) {
            counts.model_constants += 1;
        }
        let literal = token.replace('_', "");
        if SHAPE_LITERALS.contains(&literal.as_str()) {
            counts.shape_literals += 1;
        }
    }
    for text in &strings {
        // A format template that still holds a placeholder does not spell a tensor name; the
        // count is about literals a reader could mistake for the plan's own name.
        let concrete = !text.contains('{');
        if concrete
            && (text.contains("layers.")
                || text.contains("mtp.")
                || text.contains("engram.")
                || text.contains(".weight")
                || text.contains(".scale"))
        {
            counts.tensor_names += 1;
        }
        // "moe_router_sm121.cubin" has hard-coded the kernel location exactly like a symbol; the
        // counter sees the stem as well as the symbol.
        let stem = text.strip_suffix(".cubin").unwrap_or(text.as_str());
        let identifier = !stem.is_empty()
            && stem
                .chars()
                .all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '_');
        if identifier
            && (stem.contains("_sm121")
                || stem.contains("_bf16")
                || stem.contains("_f32")
                || stem.contains("_fp8")
                || stem.starts_with("b12x_"))
        {
            counts.kernel_symbols += 1;
        }
    }
    let compact: String = code.chars().filter(|ch| !ch.is_whitespace()).collect();
    let four_rank = [
        // A served path's world check: one rank's shapes come from the plan at that world.
        "world==4",
        "world!=4",
        "world<4",
        "world>4",
        "world_size==4",
        "world_size!=4",
        "world==1",
        "world!=1",
        "world<1",
        // A per-rank width taken from the model instead of the plan's split at its world.
        "vocab()/4",
        "n_heads()/4",
        "moe_inter_dim/4",
        "moe_inter_dim()/4",
    ]
    .iter()
    .map(|pattern| compact.matches(pattern).count())
    .sum();
    (counts, four_rank)
}

fn inventory() -> (BTreeMap<String, Counts>, BTreeMap<String, usize>) {
    let root = crate_root();
    let mut sources = Vec::new();
    rust_sources(&root.join("src"), &mut sources);
    sources.sort();
    let mut counts = BTreeMap::new();
    let mut four_rank = BTreeMap::new();
    for path in sources {
        let source = std::fs::read_to_string(&path).expect("a Rust source");
        let (file_counts, file_four_rank) = count_file(&source);
        let name = path
            .strip_prefix(&root)
            .expect("a source below the crate root")
            .display()
            .to_string();
        counts.insert(name.clone(), file_counts);
        four_rank.insert(name, file_four_rank);
    }
    (counts, four_rank)
}

#[test]
fn every_inventory_count_only_falls() {
    let (actual, actual_four_rank) = inventory();
    let budget: BTreeMap<&str, Counts> = BUDGET.iter().copied().collect();
    let four_budget: BTreeMap<&str, usize> = FOUR_RANK_BUDGET.iter().copied().collect();
    let mut failures = Vec::new();
    for (file, counts) in &actual {
        let ceiling = budget.get(file.as_str()).copied().unwrap_or_default();
        for (name, value, limit) in [
            ("model_config", counts.model_config, ceiling.model_config),
            ("config_reads", counts.config_reads, ceiling.config_reads),
            (
                "model_constants",
                counts.model_constants,
                ceiling.model_constants,
            ),
            (
                "shape_literals",
                counts.shape_literals,
                ceiling.shape_literals,
            ),
            ("tensor_names", counts.tensor_names, ceiling.tensor_names),
            (
                "kernel_symbols",
                counts.kernel_symbols,
                ceiling.kernel_symbols,
            ),
        ] {
            if value > limit {
                failures.push(format!("{file}: {name} {value} > pinned {limit}"));
            }
        }
        let four_limit = four_budget.get(file.as_str()).copied().unwrap_or(0);
        let four_value = actual_four_rank.get(file).copied().unwrap_or(0);
        if four_value > four_limit {
            failures.push(format!(
                "{file}: four_rank {four_value} > pinned {four_limit}"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "the forward's source inventory grew; a count may only fall:\n{}\n\nactual: {actual:#?}\nfour-rank: {actual_four_rank:#?}",
        failures.join("\n")
    );
}
