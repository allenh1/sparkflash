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

//! The message/content vision front end: image preparation and the prompt span.
//!
//! A message/content checkpoint with a vision tower (Inkling-2-Small) does not resize: an image is
//! its own pixels, planned on the shared cell grid ([Cells]) of the tower's patch and merge. This
//! adapter is the request surface's half of that path; the tower that turns the canvas into rows
//! belongs to the engine that serves it.

use std::sync::Arc;

use sha2::{Digest, Sha256};
use sparkflash_model::vision::{
    ImageGrid, ImageSpan, PreparedImage, VisionCodec, VisionError, VisionOptions,
};
use sparkflash_vision::decode::AlphaPolicy;
use sparkflash_vision::plan::inkling::Cells;

/// The message/content image front end: decode, plan, and the prompt span.
///
/// The released template writes an image as `<|content_image|>`, one placeholder and
/// `<|end_message|>`; the processor repeats the placeholder once per cell. A span here runs from
/// that `<|content_image|>` to that `<|end_message|>`, so [ImageSpan::row] names the delimiters
/// [sparkflash_model::vision::SpanRow::Start] and [sparkflash_model::vision::SpanRow::End] and
/// the cells between them [sparkflash_model::vision::SpanRow::Image] in raster order. The
/// delimiters are ordinary text tokens; only the cells take the tower's rows.
#[derive(Debug, Clone)]
pub struct InklingVisionCodec {
    cells: Cells,
    image_token: u32,
    open: u32,
    close: u32,
}

impl InklingVisionCodec {
    /// A codec for a tower of `cells` whose template writes `image_token` between `open`
    /// (`<|content_image|>`) and `close` (`<|end_message|>`).
    #[must_use]
    pub fn new(cells: Cells, image_token: u32, open: u32, close: u32) -> Self {
        Self {
            cells,
            image_token,
            open,
            close,
        }
    }

    /// The patch and merge the codec plans for.
    #[must_use]
    pub const fn cells(&self) -> Cells {
        self.cells
    }
}

/// The key names the family, the canvas geometry and the pixels, so two canvases with the same
/// bytes and a different shape never collide, and no other family's key is in this namespace.
/// The prefix is the key's version: it is unchanged from the Inkling crate's, so a canvas keys the
/// same as it did there.
fn image_key(pixels: &[u8], width: usize, height: usize, rows: usize, columns: usize) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"inkling2-small/vision/v1\0");
    for value in [width, height, rows, columns] {
        hasher.update(u64::try_from(value).unwrap_or(u64::MAX).to_le_bytes());
    }
    hasher.update(pixels);
    hasher.finalize().into()
}

impl VisionCodec for InklingVisionCodec {
    fn image_token_id(&self) -> u32 {
        self.image_token
    }

    fn prepare(&self, bytes: &[u8], options: &VisionOptions) -> Result<PreparedImage, VisionError> {
        let limits = sparkflash_vision::DecodeLimits {
            max_bytes: options.max_bytes,
            max_dimension: options.max_dimension,
        };
        let mut image =
            sparkflash_vision::decode_with_alpha(bytes, &limits, AlphaPolicy::Checkerboard)
                .map_err(|error| VisionError::new(error.to_string()))?;
        // Low detail is this server's option, not the processor's: the processor never resizes,
        // so a full-detail image is its own pixels and a low-detail one is shrunk first.
        if let Some(long_side) = options.max_long_side {
            image = sparkflash_vision::shrink_long_side(&image, long_side as usize);
        }
        let (rows, columns) = self
            .cells
            .plan(image.height, image.width)
            .map_err(VisionError::new)?;
        let key = image_key(&image.data, image.width, image.height, rows, columns);
        Ok(PreparedImage {
            grid: ImageGrid {
                n_llm_h: rows,
                n_llm_w: columns,
                best_height: image.height,
                best_width: image.width,
                line_stride: columns,
            },
            pixels: Arc::from(image.data),
            key,
        })
    }

    fn expand(
        &self,
        prompt: &[u32],
        images: &[PreparedImage],
    ) -> Result<(Vec<u32>, Vec<ImageSpan>), VisionError> {
        let placeholders = prompt.iter().filter(|id| **id == self.image_token).count();
        if placeholders != images.len() {
            return Err(VisionError::new(format!(
                "the prompt has {placeholders} image placeholders but the request has {} images",
                images.len()
            )));
        }
        let mut ids = Vec::with_capacity(prompt.len());
        let mut spans = Vec::with_capacity(images.len());
        for (index, &token) in prompt.iter().enumerate() {
            if token != self.image_token {
                ids.push(token);
                continue;
            }
            let image = &images[spans.len()];
            if ids.last() != Some(&self.open) || prompt.get(index + 1) != Some(&self.close) {
                return Err(VisionError::new(format!(
                    "image {} is not written as the template writes it, an image placeholder \
                     between <|content_image|> and <|end_message|>",
                    spans.len() + 1
                )));
            }
            let start = ids.len() - 1;
            ids.extend(std::iter::repeat_n(
                self.image_token,
                image.grid.image_rows(),
            ));
            spans.push(ImageSpan {
                start,
                grid: image.grid,
                key: image.key,
            });
        }
        Ok((ids, spans))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The span runs from `<|content_image|>` to `<|end_message|>` with one placeholder a cell.
    #[test]
    fn expand_repeats_the_placeholder_once_per_cell() {
        let codec = InklingVisionCodec::new(
            Cells {
                patch: 20,
                merge: 2,
            },
            9,
            7,
            8,
        );
        let image = PreparedImage {
            grid: ImageGrid {
                n_llm_h: 2,
                n_llm_w: 3,
                best_height: 60,
                best_width: 100,
                line_stride: 3,
            },
            pixels: Arc::from(vec![0u8; 60 * 100 * 3]),
            key: [1; 32],
        };
        let (ids, spans) = codec
            .expand(&[1, 7, 9, 8, 2], std::slice::from_ref(&image))
            .expect("expand");
        assert_eq!(ids, vec![1, 7, 9, 9, 9, 9, 9, 9, 8, 2]);
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].start, 1);
        assert_eq!(spans[0].end(), 9);
        assert_eq!(spans[0].row(2), sparkflash_model::vision::SpanRow::Image(0));
        assert!(
            codec
                .expand(&[1, 9, 8], std::slice::from_ref(&image))
                .is_err()
        );
        assert!(
            codec
                .expand(&[1, 7, 9, 2], std::slice::from_ref(&image))
                .is_err()
        );
        assert!(codec.expand(&[1, 7, 9, 8], &[]).is_err());
    }

    /// The released config's tower plans 40-pixel cells (a 20-pixel patch, a 2x2 merge) through
    /// the shared architecture, as the Inkling crate's typed config did.
    #[test]
    fn the_released_tower_plans_forty_pixel_cells() {
        let text = include_str!("../../../models/configs/inkling2_small.hf.json");
        let architecture =
            sparkflash_model::Architecture::from_json(text).expect("the released Inkling config");
        let geometry = architecture.vision_geometry().expect("a vision tower");
        let cells = Cells {
            patch: geometry.patch_size,
            merge: geometry.spatial_merge_size,
        };
        assert_eq!(
            cells,
            Cells {
                patch: 20,
                merge: 2
            }
        );
        assert_eq!(architecture.tokens.image_token_id, None);
    }
}
