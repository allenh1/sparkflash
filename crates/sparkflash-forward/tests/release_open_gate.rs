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

//! The release open gate: a released checkpoint's plan, the converter's shard plan and the
//! description's claims agree at worlds 1, 2 and 4, from the checkpoint's headers alone.
//!
//! Windows m5qs1-m5qs3 each found plan defects on the cluster that no GPU was needed to find:
//! a top-level tensor the walk asked for by its slot and the plan named by its stored name, a
//! block tensor the layout slots and no part claims, the draft stage's experts asked for under
//! the language blocks' part, a key/value split that handed a rank half a head, and a stacked
//! tensor's experts placed out of run order. Battery m4battC found one more on a fixture: a
//! recurrent block off the stated walk whose part claimed none of the dense format route's
//! entries. This gate asks every release the questions those
//! defects answered wrongly, for every rank of every world, and reports every refusal at once.
//!
//! It reads only headers, so it runs on a skeleton: each `*.safetensors` file's header with its
//! data left as a hole (`truncate` to the stored size), beside the checkpoint's small files
//! (`scripts/release-skeleton.py` builds one from a host that holds the checkpoint).
//! At each world's rank 0 it also asks the serve's kernel boot check (the catalogue's view, the
//! language parts): a part no catalogue body takes at its shape is refused at boot before a weight
//! is read, and window L5-1 (doc 12) spent a launch finding Laguna's sliding group of 9 there.
//! `SPARKFLASH_RELEASE_SKELETON` names one such directory; the opt-out the release serves under
//! (`SPARKFLASH_CRATE_ARITHMETIC`) is the caller's, as the serve's is. Run with `--ignored`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use sparkflash_device::converted::load_checkpoint_headers_once;
use sparkflash_device::resident::{Placement, ResidentPlan};
use sparkflash_forward::plan;
use sparkflash_kernels::dense_format::DenseIo;
use sparkflash_model::layout::TensorSplit;
use sparkflash_model::{Architecture, Part, Target, TpPlan};
use sparkflash_ops::engine_plan::EnginePlan;
use sparkflash_ops::parts::serving_language;
use sparkflash_ops::resolver::{Availability, KernelResolver};

const WORLDS: [usize; 3] = [1, 2, 4];

#[test]
#[ignore = "needs SPARKFLASH_RELEASE_SKELETON: a released checkpoint's headers"]
fn a_release_opens_from_its_headers_at_one_two_and_four_ranks() {
    let dir = PathBuf::from(
        std::env::var_os("SPARKFLASH_RELEASE_SKELETON")
            .expect("SPARKFLASH_RELEASE_SKELETON names the checkpoint (or its skeleton)"),
    );
    let architecture = Architecture::from_checkpoint_dir(&dir)
        .unwrap_or_else(|error| panic!("{}: {error}", dir.display()));
    let slots = sparkflash_model::layout::checkpoint_names(&architecture)
        .unwrap_or_else(|error| panic!("the slots: {error}"));
    let kv_splits: BTreeMap<String, usize> =
        sparkflash_model::layout::described_tensors(&architecture)
            .unwrap_or_else(|error| panic!("the layout: {error}"))
            .unwrap_or_default()
            .into_iter()
            .filter(|tensor| tensor.split == TensorSplit::KvRows)
            .filter_map(|tensor| {
                let name = tensor.slot.clone().unwrap_or(tensor.name.clone());
                tensor.kv_heads.map(|heads| (name, heads))
            })
            .collect();
    let (_source, entries) = load_checkpoint_headers_once(&dir)
        .unwrap_or_else(|error| panic!("the converter's headers: {error}"));
    let stacked: BTreeMap<&str, (&str, usize)> = entries
        .iter()
        .filter_map(|entry| {
            entry
                .stacked
                .as_ref()
                .map(|(stored, run)| (entry.name.as_str(), (stored.as_str(), *run)))
        })
        .collect();
    let mut refused = Vec::new();
    for world in WORLDS {
        for rank in 0..world {
            let mut gate = Vec::new();
            check_rank(
                &mut gate,
                &dir,
                (world, rank),
                &entries,
                &slots,
                &kv_splits,
                &stacked,
            );
            refused.extend(
                gate.into_iter()
                    .map(|line| format!("world {world} rank {rank}: {line}")),
            );
        }
    }
    println!(
        "release open gate {}: {} refusals over worlds {WORLDS:?}",
        dir.display(),
        refused.len()
    );
    assert!(
        refused.is_empty(),
        "the release open gate refused:\n  {}",
        refused.join("\n  ")
    );
}

fn check_rank(
    gate: &mut Vec<String>,
    dir: &std::path::Path,
    (world, rank): (usize, usize),
    entries: &[sparkflash_device::resident::HeaderEntry],
    slots: &BTreeMap<String, String>,
    kv_splits: &BTreeMap<String, usize>,
    stacked: &BTreeMap<&str, (&str, usize)>,
) {
    // The serve's kernel boot check, as `sparkflash serve` makes it before a weight is read.
    if rank == 0 {
        match EnginePlan::walk_from_path(&dir.join("config.json"), Target::Sm121, world, 0) {
            Ok(walked) => {
                let resolver = KernelResolver::new(Target::Sm121, Availability::Catalogue);
                let parts = serving_language(Target::Sm121);
                if let Err(failures) = resolver.boot_check_serving(&walked, &parts) {
                    for failure in failures {
                        gate.push(format!("the kernel boot check: {failure}"));
                    }
                }
            }
            Err(error) => gate.push(format!("the engine plan: {error}")),
        }
    }
    // The plan the serve installs.
    let engine = match plan::plan_from_path(dir, world, rank) {
        Ok(engine) => engine,
        Err(error) => return gate.push(format!("the plan: {error}")),
    };
    let description = match plan::install(engine) {
        Ok(description) => description,
        Err(error) => return gate.push(format!("the description: {error}")),
    };
    // The converter's plan for this rank, from the same headers the conversion reads.
    let tp = TpPlan::new(world, rank).expect("the rank");
    let resident = match ResidentPlan::plan_with_tp(tp, entries.to_vec()) {
        Ok(resident) => resident,
        Err(error) => return gate.push(format!("the resident plan: {error}")),
    };
    if let Err(error) = resident.shard_plan() {
        gate.push(format!("the shard plan: {error}"));
    }
    let shards: BTreeMap<&str, &sparkflash_device::resident::ResidentShard> = resident
        .shards()
        .iter()
        .map(|shard| (shard.name.as_str(), shard))
        .collect();

    // Every name the plan holds is one the converted file holds; a stacked tensor's per-expert
    // name, by its first expert's view. A layout's scale companion of a weight the checkpoint
    // stores unscaled (a BF16 variant of a scaled layout) has nothing to hold.
    let unscaled_weight = |name: &str| {
        name.strip_suffix(".scale").is_some_and(|stem| {
            shards
                .get(format!("{stem}.weight").as_str())
                .is_some_and(|weight| weight.format.is_some_and(|format| format.is_unscaled()))
        })
    };
    for name in description.tensor_names() {
        let held = name.replace("{expert}", "0");
        if !shards.contains_key(held.as_str()) && !unscaled_weight(&held) {
            gate.push(format!(
                "the plan names {name:?} and the converted plan holds no such tensor"
            ));
        }
    }
    // Every slot the opener serves is a name the plan answers to: a top-level slot by its name,
    // a block's slot as that block's tensor. Two kinds are read another way and are left out: a
    // companion of a weight the converted plan holds (an expert's scales, read with it or folded
    // into it), and a slot of a stack the plan names nothing in (the vision tower, its own stack).
    let stacks: std::collections::BTreeSet<&str> = description
        .tensor_names()
        .filter_map(|name| name.split('.').next())
        .collect();
    for slot in slots.values() {
        let companion = slot
            .rsplit_once('.')
            .is_some_and(|(stem, _)| shards.contains_key(format!("{stem}.weight").as_str()));
        let own_stack = slot
            .split('.')
            .next()
            .is_some_and(|stack| stacks.contains(stack));
        if companion || !own_stack {
            continue;
        }
        let block = slot
            .strip_prefix("layers.")
            .and_then(|rest| rest.split_once('.'))
            .and_then(|(block, tail)| block.parse::<usize>().ok().map(|block| (block, tail)));
        match block {
            Some((block, tail)) => {
                if description.block_tensor(block, tail) != Some(slot.as_str()) {
                    gate.push(format!(
                        "block {block}: the slot {slot:?} is not the block's tensor `{tail}` \
                         (the plan answers {:?})",
                        description.block_tensor(block, tail)
                    ));
                }
            }
            None => {
                if let Err(error) = description.named_tensor(slot) {
                    gate.push(format!("the slot {slot:?}: {error}"));
                }
            }
        }
    }
    // Every routed block states its experts' format: the language blocks under their MoE part,
    // the draft stage under its own.
    let stage = description.stage_block().map(|(block, _)| block);
    let mut routed = Vec::new();
    for ((block, part), _) in description.claimed() {
        if part == Part::Moe || (Some(block) == stage && part == Part::Mtp) {
            routed.push(block);
        }
    }
    routed.dedup();
    for block in routed {
        if description.routed_expert_format(block).is_none() {
            gate.push(format!(
                "block {block}: the plan states no routed expert format"
            ));
        }
    }
    // Off the stated walk, a grouped-query or recurrent block's projections have no released
    // body: the dense format route reads them, so the part claims that route's four entries
    // decoding the block's stored class (the device's `attach_dense_format`).
    if !plan::stated_stack() {
        for block in 0..description.values().n_layers {
            for part in [Part::GqaAttention, Part::GdnScan, Part::KdaScan] {
                let Some(operand) = description.operand(Some(block), part) else {
                    continue;
                };
                for io in DenseIo::ALL {
                    if let Err(error) =
                        description.symbol_decoding(Some(block), part, io.prefix(), operand.stored)
                    {
                        gate.push(format!("block {block}: {error}"));
                    }
                }
            }
        }
    }
    // A key/value split reads whole heads on every rank.
    for (name, heads) in kv_splits {
        let Some(shard) = shards.get(name.as_str()) else {
            continue;
        };
        if shard.placement != Placement::Resident {
            continue;
        }
        let (Some(&extent), Some(&held)) = (shard.stored_shape.first(), shard.shard_shape.first())
        else {
            continue;
        };
        let head = extent / heads;
        if head == 0 || held % head != 0 {
            gate.push(format!(
                "{name}: {held} of {extent} rows over {heads} key/value heads is not whole heads"
            ));
        }
    }
    // A stacked tensor's views sit in run order, one after another, each the same size: the
    // scaled route reads its experts a uniform stride apart.
    let mut runs: BTreeMap<&str, Vec<(usize, usize, u64)>> = BTreeMap::new();
    for (place, shard) in resident.shards().iter().enumerate() {
        if let Some((stored, run)) = stacked.get(shard.name.as_str()) {
            runs.entry(stored)
                .or_default()
                .push((place, *run, shard.shard_bytes));
        }
    }
    for (stored, views) in runs {
        let in_order = views.windows(2).all(|pair| {
            pair[1].0 == pair[0].0 + 1 && pair[1].1 == pair[0].1 + 1 && pair[1].2 == pair[0].2
        });
        if !in_order {
            let head: Vec<_> = views.iter().take(4).map(|(_, run, _)| run).collect();
            gate.push(format!(
                "{stored}: its {} views are not placed one after another in run order \
                 (first runs {head:?})",
                views.len()
            ));
        }
    }
}
