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

//! The V4.1 image front end behind the model contract: the one processor-driven front end
//! (sparkflash-vision's `front_end`, doc 11 V1c) over the carried release's description.

use std::sync::{Arc, LazyLock};

use sparkflash_vision::front_end::{FrontEndLimits, ImageFrontEnd};

/// The carried release's front end, built once: the description is compiled in, so a failure
/// here is an edited document, which the test below catches before any serve.
static V41_VISION: LazyLock<Arc<ImageFrontEnd>> = LazyLock::new(|| {
    let architecture = crate::architecture::architecture_from_carried()
        .unwrap_or_else(|error| panic!("the carried DeepSeek-V4.1 description: {error}"));
    let front = ImageFrontEnd::from_architecture(&architecture, FrontEndLimits::default())
        .unwrap_or_else(|error| panic!("the carried DeepSeek-V4.1 image processor: {error}"))
        .unwrap_or_else(|| panic!("the carried DeepSeek-V4.1 description states no tower"));
    Arc::new(front)
});

/// Returns the shared V4.1 image front end.
#[must_use]
pub fn codec() -> Arc<ImageFrontEnd> {
    Arc::clone(&V41_VISION)
}

#[cfg(test)]
mod tests {
    use sparkflash_model::vision::VisionCodec as _;

    #[test]
    fn the_carried_release_builds_its_front_end() {
        let front = super::codec();
        assert_eq!(front.image_token_id(), sparkflash_vision::IMAGE_TOKEN_ID);
        // The rows span: the placeholder's expansion writes the start, newline and end rows.
        assert!(front.delimiters().is_none());
    }
}
