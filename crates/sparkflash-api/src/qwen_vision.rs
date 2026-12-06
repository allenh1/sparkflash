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

//! The ChatML vision front end: image preparation and the prompt span.
//!
//! A ChatML checkpoint with a vision tower (Qwen3.8-Flash-Next) does not pad: its released
//! processor resizes an image with `smart_resize` to a multiple of the merge cell (patch side x
//! spatial merge), and the template writes `<|vision_start|>`, one `<|image_pad|>` per merged
//! token, and `<|vision_end|>`. This adapter is the request surface's half of that path; the tower
//! that turns the canvas into rows belongs to the engine that serves it. The device still refuses
//! prepared images, because its prefill cannot write the merged rows yet.

use std::sync::Arc;

use sha2::{Digest, Sha256};
use sparkflash_model::vision::{
    ImageGrid, ImageSpan, PreparedImage, VisionCodec, VisionError, VisionOptions,
};
use sparkflash_vision::decode::AlphaPolicy;

/// The most merged image tokens an image is planned at when the checkpoint names no ceiling.
///
/// 576 merged tokens is the released learned-position grid (48 x 48 patches, 2 x 2 merge), or
/// 768 x 768 pixels at a 32-pixel cell. The host reference tower materialises a
/// `patches x patches` score matrix and refuses a larger grid, so a larger image is downscaled
/// here instead; the released processor's 16 Mi-pixel ceiling is not a viable host path.
pub const MAX_MERGED_TOKENS: usize = 576;

/// The smallest image planned, in pixels, when the checkpoint names none (the released
/// processor's floor).
pub const MIN_PIXELS: usize = 65_536;

/// "smart_resize" from the released Qwen2-VL image processor.
///
/// # Errors
/// When the image has a zero side or an aspect ratio over 200.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), String> {
    if height == 0 || width == 0 {
        return Err("the image has a zero width or height".to_owned());
    }
    let ratio = height.max(width) as f64 / height.min(width) as f64;
    if ratio > 200.0 {
        return Err(format!(
            "absolute aspect ratio must be smaller than 200, got {ratio}"
        ));
    }
    let mut h_bar = round_half_even(height as f64 / factor as f64) as usize * factor;
    let mut w_bar = round_half_even(width as f64 / factor as f64) as usize * factor;
    if h_bar * w_bar > max_pixels {
        let beta = ((height * width) as f64 / max_pixels as f64).sqrt();
        h_bar = factor.max((height as f64 / beta / factor as f64).floor() as usize * factor);
        w_bar = factor.max((width as f64 / beta / factor as f64).floor() as usize * factor);
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (height * width) as f64).sqrt();
        h_bar = (height as f64 * beta / factor as f64).ceil() as usize * factor;
        w_bar = (width as f64 * beta / factor as f64).ceil() as usize * factor;
    }
    Ok((h_bar, w_bar))
}

fn round_half_even(value: f64) -> f64 {
    let floor = value.floor();
    let fraction = value - floor;
    if (fraction - 0.5).abs() < f64::EPSILON {
        if (floor as i64) % 2 == 0 {
            floor
        } else {
            floor + 1.0
        }
    } else {
        value.round()
    }
}

/// The prompt span and image preparation for a ChatML vision tower.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QwenVisionCodec {
    /// Pixels per side of one merged token (patch * merge).
    cell: usize,
    min_pixels: usize,
    max_pixels: usize,
    image_token_id: u32,
    vision_start_token_id: u32,
    vision_end_token_id: u32,
}

impl QwenVisionCodec {
    /// A codec over one merge cell, pixel budget and the template's three token ids.
    #[must_use]
    pub fn new(
        cell: usize,
        min_pixels: usize,
        max_pixels: usize,
        image_token_id: u32,
        vision_start_token_id: u32,
        vision_end_token_id: u32,
    ) -> Self {
        Self {
            cell,
            min_pixels,
            max_pixels,
            image_token_id,
            vision_start_token_id,
            vision_end_token_id,
        }
    }

    /// The codec a checkpoint's shared architecture names, or None without a vision tower.
    ///
    /// The geometry is read from the checkpoint rather than a carried configuration: a fine-tune
    /// that changes the patch grid or the merge factor keeps the same codec arithmetic. A
    /// geometry that names no pixel budget takes [MIN_PIXELS] and [MAX_MERGED_TOKENS] cells.
    ///
    /// # Errors
    /// A tower whose geometry the kernels cannot run (a refusal, not a text-only model), or a
    /// tower that omits any of the three token ids the template inserts; a defaulted id would
    /// decode to a different token than the one the model expects.
    pub fn from_architecture(
        architecture: &sparkflash_model::Architecture,
    ) -> Result<Option<Self>, String> {
        let Some(geometry) = architecture.vision_geometry() else {
            return Ok(None);
        };
        geometry.validate().map_err(|error| error.to_string())?;
        let cell = geometry.patch_size * geometry.spatial_merge_size;
        let min_pixels = if geometry.min_pixels > 0 {
            geometry.min_pixels
        } else {
            MIN_PIXELS
        };
        let max_pixels = if geometry.max_pixels > 0 {
            geometry.max_pixels
        } else {
            MAX_MERGED_TOKENS.saturating_mul(cell).saturating_mul(cell)
        };
        let tokens = &architecture.tokens;
        let image_token_id = tokens
            .image_token_id
            .ok_or("the checkpoint carries a vision tower but names no image_token_id")?;
        let vision_start_token_id = tokens
            .vision_start_token_id
            .ok_or("the checkpoint carries a vision tower but names no vision_start_token_id")?;
        let vision_end_token_id = tokens
            .vision_end_token_id
            .ok_or("the checkpoint carries a vision tower but names no vision_end_token_id")?;
        Ok(Some(Self::new(
            cell,
            min_pixels,
            max_pixels,
            image_token_id,
            vision_start_token_id,
            vision_end_token_id,
        )))
    }

    /// Pixels per side of one merged token.
    #[must_use]
    pub const fn cell(&self) -> usize {
        self.cell
    }

    /// The smallest and largest planned image, in pixels.
    #[must_use]
    pub const fn pixel_budget(&self) -> (usize, usize) {
        (self.min_pixels, self.max_pixels)
    }
}

/// The content key for one prepared canvas.
///
/// The key names the model family, the canvas geometry and the pixels. Hashing only the pixel
/// bytes lets two canvases with the same samples but different widths collide, and leaves Qwen and
/// V4.1 keys in one namespace. The prefix cache compares keys across requests, so both separations
/// matter. The prefix is the key's version: it is unchanged from the Qwen crate's, so a canvas
/// keys the same as it did there.
fn image_key(
    pixels: &[u8],
    width: usize,
    height: usize,
    n_llm_h: usize,
    n_llm_w: usize,
    cell: usize,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"qwen3.8-flash-next-nvfp4/vision/v1\0");
    for value in [width, height, n_llm_h, n_llm_w, cell] {
        hasher.update(u64::try_from(value).unwrap_or(u64::MAX).to_le_bytes());
    }
    hasher.update(pixels);
    hasher.finalize().into()
}

impl VisionCodec for QwenVisionCodec {
    fn image_token_id(&self) -> u32 {
        self.image_token_id
    }

    fn prepare(&self, bytes: &[u8], options: &VisionOptions) -> Result<PreparedImage, VisionError> {
        let limits = sparkflash_vision::DecodeLimits {
            max_bytes: options.max_bytes,
            max_dimension: options.max_dimension,
        };
        // Qwen's processor uses Pillow's `convert("RGB")`, which drops an alpha channel rather
        // than compositing it onto a background. The shared decoder's default is the serving
        // recipe's blend, so ask for the Qwen policy explicitly.
        let mut image =
            sparkflash_vision::decode::decode_with_alpha(bytes, &limits, AlphaPolicy::Drop)
                .map_err(|error| VisionError::new(error.to_string()))?;
        if let Some(long_side) = options.max_long_side {
            image = sparkflash_vision::shrink_long_side(&image, long_side as usize);
        }
        let cell = self.cell;
        let (height, width) = smart_resize(
            image.height,
            image.width,
            cell,
            self.min_pixels,
            self.max_pixels,
        )
        .map_err(VisionError::new)?;
        let resized = sparkflash_vision::resize_bicubic(&image, width, height);
        let key = image_key(
            &resized.data,
            width,
            height,
            height / cell,
            width / cell,
            cell,
        );
        let grid = ImageGrid {
            n_llm_h: height / cell,
            n_llm_w: width / cell,
            best_height: height,
            best_width: width,
            line_stride: width / cell,
        };
        Ok(PreparedImage {
            grid,
            pixels: Arc::from(resized.data),
            key,
        })
    }

    fn expand(
        &self,
        prompt: &[u32],
        images: &[PreparedImage],
    ) -> Result<(Vec<u32>, Vec<ImageSpan>), VisionError> {
        let placeholders = prompt
            .iter()
            .filter(|id| **id == self.image_token_id())
            .count();
        if placeholders != images.len() {
            return Err(VisionError::new(format!(
                "the prompt has {placeholders} image placeholders but the request has {} images",
                images.len()
            )));
        }
        let mut ids = Vec::with_capacity(prompt.len());
        let mut spans = Vec::with_capacity(images.len());
        let mut next = 0usize;
        for &token in prompt {
            if token != self.image_token_id() {
                ids.push(token);
                continue;
            }
            let image = &images[next];
            let grid = image.grid;
            let start = ids.len();
            ids.push(self.vision_start_token_id);
            ids.extend(std::iter::repeat_n(self.image_token_id, grid.image_rows()));
            ids.push(self.vision_end_token_id);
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

    #[test]
    fn smart_resize_matches_the_released_processor() {
        assert_eq!(
            smart_resize(100, 100, 32, 65_536, 16_777_216).unwrap(),
            (256, 256)
        );
        assert_eq!(
            smart_resize(1000, 500, 32, 65_536, 16_777_216).unwrap(),
            (992, 512)
        );
        assert!(smart_resize(1, 1000, 32, 65_536, 16_777_216).is_err());
    }

    #[test]
    fn the_image_key_separates_geometry_and_family() {
        let pixels = b"same pixels";
        let first = image_key(pixels, 8, 4, 2, 4, 2);
        let second = image_key(pixels, 4, 8, 4, 2, 2);
        assert_ne!(first, second, "the same bytes at another geometry collide");
        let third = image_key(pixels, 8, 4, 2, 4, 4);
        assert_ne!(first, third, "the merge cell is part of the key");
    }

    /// The released description plans its images at the crate's old budget: a 32-pixel cell,
    /// 65,536 to 576 cells of pixels, and the template's three ids.
    #[test]
    fn the_released_description_plans_the_old_budget() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/configs/qwen38_flash_next_nvfp4.hf.json"
        );
        let text = std::fs::read_to_string(path).expect("the released description is in the tree");
        let architecture =
            sparkflash_model::Architecture::from_json(&text).expect("the description parses");
        let codec = QwenVisionCodec::from_architecture(&architecture)
            .expect("the tower validates")
            .expect("the release carries a tower");
        assert_eq!(codec.cell(), 32);
        assert_eq!(codec.pixel_budget(), (65_536, 576 * 32 * 32));
        assert_eq!(codec.image_token_id(), 248_056);
    }

    #[test]
    fn a_span_has_no_newlines_and_counts_the_image_rows() {
        let codec = QwenVisionCodec::new(4, 64, 1024, 248_056, 248_053, 248_054);
        let image = PreparedImage {
            grid: ImageGrid {
                n_llm_h: 2,
                n_llm_w: 3,
                best_height: 12,
                best_width: 12,
                line_stride: 3,
            },
            pixels: vec![0; 12 * 12 * 3].into(),
            key: [0; 32],
        };
        let (ids, spans) = codec.expand(&[1, 248_056, 2], &[image]).unwrap();
        assert_eq!(spans[0].len(), 2 * 3 + 2);
        assert_eq!(ids.len(), 2 + 8);
        assert_eq!(ids[1], 248_053);
        assert_eq!(ids[ids.len() - 2], 248_054);
        assert_eq!(*ids.last().unwrap(), 2);
        assert_eq!(
            spans[0].row(spans[0].start + 1),
            sparkflash_model::vision::SpanRow::Image(0)
        );
        assert_eq!(
            spans[0].row(spans[0].start + 4),
            sparkflash_model::vision::SpanRow::Image(3)
        );
    }
}
