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

//! GLM-5.3-Flash's image front end behind the model contract.
//!
//! The arithmetic is [`sparkflash_vision::glm`]'s: the processor's token budget
//! (`smart_resize`), its content box, and its zero-padded canvas. This adapter maps the
//! contract's options and prepared images onto that geometry and expands a placeholder into the
//! model's own span.
//!
//! Three of GLM's choices differ from V4.1's front end, and each is the checkpoint's:
//!
//! * the canvas is **zero**-padded on the right and the bottom, with the resized content in the
//!   top-left corner, where V4.1 centres its content on a 127-grey fill;
//! * a span is packed - `<|begin_of_image|>`, the merger's rows, `<|end_of_image|>` - with no
//!   newline position between the rows, so its `line_stride` is its token width;
//! * the two delimiters are the language model's own vocabulary rows, not rows the tower learns.

use std::sync::Arc;

use sha2::{Digest, Sha256};

use sparkflash_model::vision::{
    ImageGrid, ImageSpan, PreparedImage, VisionCodec, VisionError, VisionOptions,
};
use sparkflash_vision::plan::glm;
use sparkflash_vision::{AlphaPolicy, DecodeLimits, RgbImage, decode_with_alpha, resize_bicubic};

/// The three ids a GLM image span is spelled with (`config.json`'s `image_start_token_id`,
/// `image_token_id` and `image_end_token_id`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlmImageTokens {
    /// The span's first position.
    pub start: u32,
    /// Every position inside the span, and the template's placeholder.
    pub image: u32,
    /// The span's last position.
    pub end: u32,
}

impl GlmImageTokens {
    /// The ids a checkpoint's description names, or None for a checkpoint with no tower.
    ///
    /// # Errors
    /// A checkpoint that carries a tower but names fewer than the three ids: an id invented here
    /// would splice a position the model does not read as an image.
    pub fn from_architecture(
        architecture: &sparkflash_model::Architecture,
    ) -> Result<Option<Self>, String> {
        if architecture.vision_geometry().is_none() {
            return Ok(None);
        }
        let tokens = &architecture.tokens;
        let image = tokens
            .image_token_id
            .ok_or("the checkpoint carries a vision tower but names no image_token_id")?;
        let start = tokens
            .vision_start_token_id
            .ok_or("the checkpoint carries a vision tower but names no image_start_token_id")?;
        let end = tokens
            .vision_end_token_id
            .ok_or("the checkpoint carries a vision tower but names no image_end_token_id")?;
        Ok(Some(Self { start, image, end }))
    }
}

/// The image front end a GLM checkpoint serves: the processor's plan and canvas, and the span its
/// own delimiters bookend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlmVisionCodec {
    tokens: GlmImageTokens,
}

impl GlmVisionCodec {
    /// A codec over the ids the checkpoint names.
    #[must_use]
    pub const fn new(tokens: GlmImageTokens) -> Self {
        Self { tokens }
    }

    /// The codec a checkpoint's description names, or None without a tower.
    ///
    /// # Errors
    /// As [GlmImageTokens::from_architecture].
    pub fn from_architecture(
        architecture: &sparkflash_model::Architecture,
    ) -> Result<Option<Self>, String> {
        Ok(GlmImageTokens::from_architecture(architecture)?.map(Self::new))
    }

    /// The span's ids.
    #[must_use]
    pub const fn tokens(&self) -> GlmImageTokens {
        self.tokens
    }
}

/// The canvas the reference hands its patch kernel: `content` in the top-left corner of a
/// `canvas_width` x `canvas_height` frame, zero everywhere else
/// (`tvF.pad(images, [0, 0, right, bottom], fill=0)`).
fn canvas_of(content: &RgbImage, canvas_width: usize, canvas_height: usize) -> RgbImage {
    assert!(
        content.width <= canvas_width && content.height <= canvas_height,
        "the content box {}x{} is larger than the {canvas_width}x{canvas_height} canvas",
        content.width,
        content.height
    );
    let mut canvas = RgbImage::filled(canvas_width, canvas_height, [0; 3]);
    canvas.paste(content, 0, 0);
    canvas
}

/// The prefix-cache key of one prepared canvas.
///
/// The key names the canvas geometry and the pixels, and carries its own namespace so a GLM
/// canvas never shares a cache entry with another model's.
fn image_key(grid: &ImageGrid, pixels: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"sparkflash-glm53-vision/v1\0");
    for value in [
        grid.n_llm_h,
        grid.n_llm_w,
        grid.best_height,
        grid.best_width,
    ] {
        hasher.update(u64::try_from(value).unwrap_or(u64::MAX).to_le_bytes());
    }
    hasher.update(pixels);
    hasher.finalize().into()
}

impl VisionCodec for GlmVisionCodec {
    fn image_token_id(&self) -> u32 {
        self.tokens.image
    }

    fn prepare(&self, bytes: &[u8], options: &VisionOptions) -> Result<PreparedImage, VisionError> {
        let limits = DecodeLimits {
            max_bytes: options.max_bytes,
            max_dimension: options.max_dimension,
        };
        // The processor's `process_image` is Pillow's `convert("RGB")`, which drops an alpha
        // channel rather than compositing it onto a background.
        let mut image = decode_with_alpha(bytes, &limits, AlphaPolicy::Drop)
            .map_err(|error| VisionError::new(error.to_string()))?;
        if let Some(long_side) = options.max_long_side {
            image = sparkflash_vision::shrink_long_side(&image, long_side as usize);
        }
        let (height, width) = (image.height, image.width);
        // The reference plans an image as `temporal_patch_size` frames of one picture, and its
        // budgets are counted in tokens.
        let (canvas_height, canvas_width) = glm::smart_resize(
            glm::TEMPORAL,
            height,
            width,
            glm::TEMPORAL,
            glm::CELL,
            glm::MIN_TOKENS,
            glm::MAX_TOKENS,
        )
        .ok_or_else(|| {
            VisionError::new(format!(
                "a {width} x {height} image fits no patch inside the checkpoint's {} to {} token budget",
                glm::MIN_TOKENS,
                glm::MAX_TOKENS
            ))
        })?;
        let (box_height, box_width) = glm::content_box(
            height,
            width,
            canvas_height,
            canvas_width,
            glm::TEMPORAL,
            glm::CELL,
            glm::MIN_TOKENS,
        );
        let resized = resize_bicubic(&image, box_width, box_height);
        let canvas = canvas_of(&resized, canvas_width, canvas_height);
        let grid = ImageGrid {
            n_llm_h: canvas_height / glm::CELL,
            n_llm_w: canvas_width / glm::CELL,
            best_height: canvas_height,
            best_width: canvas_width,
            // The rows are packed: a GLM span has the two delimiters and no newline position.
            line_stride: canvas_width / glm::CELL,
        };
        let key = image_key(&grid, &canvas.data);
        Ok(PreparedImage {
            grid,
            pixels: Arc::from(canvas.data),
            key,
        })
    }

    fn expand(
        &self,
        prompt: &[u32],
        images: &[PreparedImage],
    ) -> Result<(Vec<u32>, Vec<ImageSpan>), VisionError> {
        let placeholders = prompt.iter().filter(|id| **id == self.tokens.image).count();
        if placeholders != images.len() {
            return Err(VisionError::new(format!(
                "the prompt has {placeholders} image placeholders but the request has {} images",
                images.len()
            )));
        }
        let extra: usize = images
            .iter()
            .map(|image| image.grid.tokens().saturating_sub(1))
            .sum();
        let mut ids = Vec::with_capacity(prompt.len() + extra);
        let mut spans = Vec::with_capacity(images.len());
        let mut next = 0usize;
        for &token in prompt {
            if token != self.tokens.image {
                ids.push(token);
                continue;
            }
            let image = &images[next];
            let grid = image.grid;
            let start = ids.len();
            ids.push(self.tokens.start);
            ids.extend(std::iter::repeat_n(self.tokens.image, grid.image_rows()));
            ids.push(self.tokens.end);
            spans.push(ImageSpan {
                start,
                grid,
                key: image.key,
            });
            next += 1;
        }
        Ok((ids, spans))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 1 x 1 PNG, base64 (the same dot the api's other front-end tests carry).
    const DOT: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    const GLM53_IMAGE: u32 = 154_854;
    const GLM53_START: u32 = 154_830;
    const GLM53_END: u32 = 154_831;

    fn codec() -> GlmVisionCodec {
        GlmVisionCodec::new(GlmImageTokens {
            start: GLM53_START,
            image: GLM53_IMAGE,
            end: GLM53_END,
        })
    }

    fn prepared() -> PreparedImage {
        let part = crate::multimodal::parse_image_url(&format!("data:image/png;base64,{DOT}"))
            .expect("the dot is a data URL");
        let crate::multimodal::ImagePart::Data { bytes, .. } = part else {
            panic!("a data URL decodes inline");
        };
        codec()
            .prepare(
                &bytes,
                &VisionOptions {
                    max_bytes: 32 << 20,
                    max_dimension: 8192,
                    max_long_side: None,
                },
            )
            .expect("the dot plans")
    }

    /// The processor raises a 1 x 1 image to its smallest canvas - two frames of 112 x 112, which
    /// is sixteen tokens of 28-pixel cells - and the canvas carries exactly those bytes.
    #[test]
    fn a_small_image_plans_the_processors_canvas() {
        let image = prepared();
        assert_eq!((image.grid.best_height, image.grid.best_width), (112, 112));
        assert_eq!((image.grid.n_llm_h, image.grid.n_llm_w), (4, 4));
        assert_eq!(image.grid.line_stride, 4, "the rows are packed");
        assert_eq!(image.pixels.len(), 112 * 112 * 3);
        assert_eq!(image.grid.tokens(), 4 * 4 + 2);
        assert_eq!(image.grid.image_rows(), 16);
    }

    /// The canvas is the content in the top-left corner and zero to the right and below it, not
    /// centred on a grey fill.
    #[test]
    fn the_canvas_pads_the_right_and_the_bottom_with_zero() {
        let content = RgbImage::filled(2, 1, [9, 8, 7]);
        let canvas = canvas_of(&content, 4, 3);
        assert_eq!(canvas.width, 4);
        assert_eq!(canvas.height, 3);
        assert_eq!(&canvas.data[..6], &[9, 8, 7, 9, 8, 7]);
        assert!(
            canvas.data[6..12].iter().all(|value| *value == 0),
            "the right of the first row is padding"
        );
        assert!(canvas.data[12..].iter().all(|value| *value == 0));
    }

    /// The span is the model's own: a start delimiter, the merger's rows, an end delimiter, with no
    /// newline between the rows.
    #[test]
    fn the_span_is_the_models_own_delimiters() {
        let image = prepared();
        let (ids, spans) = codec()
            .expand(&[1, GLM53_IMAGE, 2], std::slice::from_ref(&image))
            .expect("one placeholder, one image");
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].start, 1);
        assert_eq!(spans[0].len(), 18);
        assert_eq!(ids.len(), 20);
        assert_eq!(ids[0], 1);
        assert_eq!(ids[1], GLM53_START);
        assert_eq!(ids[18], GLM53_END);
        assert_eq!(ids[19], 2);
        assert!(ids[2..18].iter().all(|&id| id == GLM53_IMAGE));
        assert_eq!(spans[0].row(1), sparkflash_model::vision::SpanRow::Start);
        assert_eq!(spans[0].row(2), sparkflash_model::vision::SpanRow::Image(0));
        assert_eq!(
            spans[0].row(17),
            sparkflash_model::vision::SpanRow::Image(15)
        );
        assert_eq!(spans[0].row(18), sparkflash_model::vision::SpanRow::End);
    }

    #[test]
    fn a_placeholder_count_mismatch_is_refused() {
        let image = prepared();
        let error = codec()
            .expand(&[GLM53_IMAGE, GLM53_IMAGE], std::slice::from_ref(&image))
            .expect_err("two placeholders, one image");
        assert!(error.message().contains("2 image placeholders"), "{error}");
        assert!(
            codec()
                .expand(&[1, 2], std::slice::from_ref(&image))
                .is_err()
        );
        assert!(codec().expand(&[1, 2], &[]).is_ok());
    }

    /// The released description names the three ids, so a checkpoint carrying the tower always has
    /// a codec.
    #[test]
    fn the_released_description_names_the_span() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/configs/glm53_flash.hf.json"
        );
        let text = std::fs::read_to_string(path).expect("the released description is in the tree");
        let architecture = sparkflash_model::Architecture::from_json(&text)
            .expect("the released description parses");
        let tokens = GlmImageTokens::from_architecture(&architecture)
            .expect("the released tower names its ids")
            .expect("the released checkpoint carries a tower");
        assert_eq!(tokens, codec().tokens());
    }
}
