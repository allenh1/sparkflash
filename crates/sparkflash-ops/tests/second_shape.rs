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

//! The second shape plans at four ranks.
//!
//! The fixture is a DeepSeek-shaped configuration whose width, heads, experts, top-k, layer
//! count, compression ratios, Engram layers and drafter taps all differ from the released model.
//! Every part the released plan resolves must resolve here too: a shape left in code shows up as
//! a part instance with no kernel, not as a device failure.

use std::collections::BTreeSet;

use sparkflash_model::{Part, Target};
use sparkflash_ops::EnginePlan;
use sparkflash_ops::engine_plan::PartRequirement;
use sparkflash_ops::plan::KernelPhase;
use sparkflash_ops::resolver::{Availability, KernelResolver};

const CONFIG: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../sparkflash-deepseek-forward/tests/fixtures/second-shape/config.json"
);

#[test]
fn the_second_shape_plans_at_four_ranks() {
    for rank in 0..4 {
        let plan = EnginePlan::from_path(CONFIG.as_ref(), Target::Sm121, 4, rank)
            .unwrap_or_else(|error| panic!("rank {rank}: {error}"));
        assert!(!plan.tensors().is_empty(), "rank {rank} plans no tensors");
        assert!(
            !plan.symbols().is_empty(),
            "rank {rank} resolves no catalogue symbols"
        );
    }
}

#[test]
fn the_second_shape_resolves_every_served_part() {
    let resolver = KernelResolver::new(Target::Sm121, Availability::Catalogue);
    // The serve gate checks every part the target can load, vision included; the language only
    // subset would not catch a shape the vision catalogue refuses.
    let served = sparkflash_ops::parts::serving(Target::Sm121);
    for rank in 0..4 {
        let plan = EnginePlan::from_path(CONFIG.as_ref(), Target::Sm121, 4, rank)
            .unwrap_or_else(|error| panic!("rank {rank}: {error}"));
        let expected: Vec<&PartRequirement> = plan
            .requirements()
            .filter(|requirement| served.contains(requirement.part))
            .collect();
        let resolved = resolver
            .boot_check_serving(&plan, &served)
            .unwrap_or_else(|errors| panic!("rank {rank}: {errors:?}"));
        assert_eq!(
            resolved.len(),
            2 * expected.len(),
            "rank {rank}: one kernel per served part in each pass"
        );
        for (pass, phase) in [(0, KernelPhase::Prefill), (1, KernelPhase::Decode)] {
            for (index, requirement) in expected.iter().enumerate() {
                let kernel = &resolved[pass * expected.len() + index];
                assert_eq!(
                    kernel.part, requirement.part,
                    "rank {rank}: the resolver reordered the served parts"
                );
                assert_eq!(
                    kernel.geometry, requirement.geometry,
                    "rank {rank}: {:?} resolved at another geometry",
                    kernel.part
                );
                assert!(
                    kernel.phase() == phase || kernel.phase() == KernelPhase::Both,
                    "rank {rank}: {:?} resolved for the other pass",
                    kernel.part
                );
                assert_eq!(kernel.target, Target::Sm121);
                assert!(
                    !kernel.symbol.name.is_empty(),
                    "rank {rank}: {:?} resolved an empty symbol",
                    kernel.part
                );
                let declared: BTreeSet<&str> = plan
                    .symbols()
                    .iter()
                    .filter(|part| part.part == kernel.part)
                    .flat_map(|part| part.symbols.iter().copied())
                    .collect();
                if declared.is_empty() {
                    // The fixture's writer plans language tensors only, so the plan carries no
                    // vision symbols; the resolver still proves the catalogue entry exists.
                    assert!(
                        is_vision(kernel.part),
                        "rank {rank}: {:?} declares no symbols",
                        kernel.part
                    );
                } else {
                    assert!(
                        declared.contains(kernel.symbol.name),
                        "rank {rank}: {} is not a symbol the plan declares for {:?}",
                        kernel.symbol.name,
                        kernel.part
                    );
                }
            }
        }
    }
}

fn is_vision(part: Part) -> bool {
    matches!(
        part,
        Part::Vision
            | Part::VisionPatchEmbed
            | Part::VisionPosition
            | Part::VisionNorm
            | Part::VisionAttention
            | Part::VisionMlp
            | Part::VisionDownsample
            | Part::VisionMerger
    )
}
