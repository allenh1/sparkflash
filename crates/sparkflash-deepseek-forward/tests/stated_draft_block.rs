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

//! A value read does not clear the stated drafter's block.
//!
//! The defect this test pins: `plan::cached_values` re-published the installed description's
//! geometry on every read, and publishing clears the stated drafter's block (it is cleared when a
//! new description opens, and set after the drafter attaches). Once a chunk's id upload began
//! reading the image placeholder from the plan, the first chunk after open cleared GLM's MTP
//! block, the drafter's block was zero deep, and the four-rank warm-up refused its first one-draft
//! block ("draft: block at 40 with 1 drafts is outside the run"). Its own process, so no other
//! test's install races the global it reads.

use sparkflash_deepseek_forward::{device_link, plan};
use sparkflash_model::Target;
use sparkflash_ops::engine_plan::EnginePlan;

const GLM: &str = include_str!("../../../models/configs/glm53_flash.hf.json");

#[test]
fn reading_a_value_keeps_the_stated_draft_block() {
    let plan = EnginePlan::from_json(GLM, Target::Sm121, 4, 0).expect("the GLM plan");
    plan::install(plan).expect("the GLM description installs");
    assert_eq!(
        plan::active_draft_block(),
        plan::cached_values().dspark_block_size,
        "a fresh install has no stated block"
    );
    plan::set_stated_draft_block(3);
    let _ = plan::cached_values();
    let _ = device_link::image_token_id();
    let _ = plan::vocab_per_rank();
    assert_eq!(
        plan::active_draft_block(),
        3,
        "a read cleared the stated block"
    );
}
