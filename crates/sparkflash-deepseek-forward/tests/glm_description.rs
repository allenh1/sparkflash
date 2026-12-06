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

//! GLM-5.3-Flash's installed description: what a run reads from it.
//!
//! These install GLM's description into the process's one open slot, so they run in their own
//! process. In the library's test binary an install outlives its test, and every DeepSeek test
//! scheduled after it would read GLM's geometry.

use sparkflash_deepseek_forward::{plan, resident_weights};
use sparkflash_model::Target;
use sparkflash_ops::engine_plan::EnginePlan;

const GLM: &str = include_str!("../../../models/configs/glm53_flash.hf.json");

/// The identity a numerics dump is named by is the description's own family, so a GLM run
/// writes GLM-named dumps without the forward guessing at a Hub id.
#[test]
fn the_identity_is_the_descriptions_family() {
    let plan = EnginePlan::from_json(GLM, Target::Sm121, 4, 0).expect("the GLM plan");
    let description = plan::install(plan).expect("the GLM description installs");
    assert_eq!(description.identity(), "glm5_next");
}

/// The mHC seam class is the backbone's: the released GLM checkpoint carries 382 of its
/// tensors, and a vision block - claimed under its own index space from zero - must not
/// answer a backbone suffix and make the bind expect 383.
#[test]
fn the_glm_seam_class_is_the_backbone_s() {
    let plan = EnginePlan::from_json(GLM, Target::Sm121, 4, 0).expect("the GLM plan");
    plan::install(plan.clone()).expect("the GLM description installs");
    let values = plan::values_from_plan(&plan).expect("the GLM values");
    let names = resident_weights::mhc_seam_plan_names(&values);
    assert_eq!(names.len(), 382, "the released checkpoint's own count");
    assert!(
        names.iter().all(|name| name.starts_with("layers.")),
        "the seam class holds a name outside the backbone"
    );
    assert_eq!(
        names
            .iter()
            .filter(|name| name.ends_with("attn.q_norm.weight"))
            .count(),
        11,
        "one q norm a compound-attention layer"
    );
}
