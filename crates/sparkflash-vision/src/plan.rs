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

//! The pixel size and token grid an image is given, ported from `plan_image_grid`, `safe_resize`,
//! `solve_resize_ratio` and `llm_grid` in the reference `image_processor.py`.
//!
//! The arithmetic follows the Python expression by expression (the same f64 operations in the same
//! order, `x ** 0.5` as `powf(0.5)`, `int()` and `math.floor` as truncation of a positive value),
//! because a size one patch off changes the token count.

/// The vision tower's shape constants that the plan depends on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    /// ViT patch side in pixels (`vision_patch_size`).
    pub patch: usize,
    /// Aligner downsample per side (`vision_downsample_ratio`).
    pub downsample: usize,
    /// Largest image span in tokens (`vision_max_n_token`).
    pub max_tokens: usize,
    /// Images under this many pixels are planned as if scaled up to it (`vision_min_pixels`).
    pub min_pixels: usize,
}

impl Geometry {
    /// Pixels per side of one LLM token.
    #[must_use]
    pub const fn cell(&self) -> usize {
        self.patch * self.downsample
    }

    /// The token grid the aligner makes from a canvas of this pixel size (`llm_grid`).
    #[must_use]
    pub fn grid(&self, best_height: usize, best_width: usize) -> Grid {
        Grid {
            n_llm_h: (best_height / self.patch).div_ceil(self.downsample),
            n_llm_w: (best_width / self.patch).div_ceil(self.downsample),
            best_height,
            best_width,
        }
    }

    /// `solve_resize_ratio`: the largest aspect-preserving size whose grid fits `max_tokens`.
    fn solve(&self, height: usize, width: usize) -> (usize, usize) {
        let max_tokens = self.max_tokens;
        let cell = self.cell();
        let r = height as f64 / width as f64;
        let max_w_float = ((max_tokens - 2) as f64 / r + 0.25).sqrt() - 0.5;
        let max_h_float = max_w_float * r;
        if max_w_float < 1.0 {
            // Very tall: one column.
            return ((max_tokens - 2) / 2 * cell, cell);
        }
        if max_h_float < 1.0 {
            // Very wide: one row.
            return (cell, (max_tokens - 3) * cell);
        }
        let beta_w = (max_w_float.floor() as usize * cell) as f64 / width as f64;
        let beta_h = (max_h_float.floor() as usize * cell) as f64 / height as f64;
        // Python's min() returns its first argument on a tie, as f64::min does for equal values.
        let beta = beta_w.min(beta_h);
        let patch = self.patch;
        (
            (height as f64 * beta / patch as f64).floor() as usize * patch,
            (width as f64 * beta / patch as f64).floor() as usize * patch,
        )
    }
}

/// An image's canvas size and the token grid the aligner makes from it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Grid {
    /// Token rows.
    pub n_llm_h: usize,
    /// Token columns.
    pub n_llm_w: usize,
    /// Canvas height in pixels, a multiple of the patch.
    pub best_height: usize,
    /// Canvas width in pixels, a multiple of the patch.
    pub best_width: usize,
}

impl Grid {
    /// Positions in the span: a start, each row's tokens and its newline, and an end
    /// (`num_image_tokens`).
    #[must_use]
    pub const fn tokens(&self) -> usize {
        self.n_llm_h * (self.n_llm_w + 1) + 2
    }

    /// Aligner rows: the positions that carry image features.
    #[must_use]
    pub const fn image_rows(&self) -> usize {
        self.n_llm_h * self.n_llm_w
    }

    /// ViT patch rows and columns.
    #[must_use]
    pub const fn vit(&self, geometry: &Geometry) -> (usize, usize) {
        (
            self.best_height / geometry.patch,
            self.best_width / geometry.patch,
        )
    }
}

/// `plan_image_grid`: the canvas and grid for an image of `width` x `height` pixels.
///
/// `width * height` must be nonzero; [`crate::decode()`] rejects empty images.
#[must_use]
pub fn plan_grid(width: usize, height: usize, geometry: &Geometry) -> Grid {
    let (mut width, mut height) = (width, height);
    let p = geometry.patch;
    let pixels = width * height;
    if 0 < pixels && pixels < geometry.min_pixels {
        let ratio = (geometry.min_pixels as f64 / pixels as f64).powf(0.5);
        width = (width as f64 * ratio) as usize;
        height = (height as f64 * ratio) as usize;
    }
    let best_width = width.div_ceil(p) * p;
    let best_height = height.div_ceil(p) * p;
    // safe_resize
    let grid = geometry.grid(best_height, best_width);
    if grid.tokens() <= geometry.max_tokens {
        return grid;
    }
    let (best_height, best_width) = geometry.solve(height, width);
    let grid = geometry.grid(best_height, best_width);
    debug_assert!(grid.tokens() <= geometry.max_tokens, "{grid:?}");
    grid
}

pub mod inkling;
pub mod smart_resize;

/// The token-budget plan (`ImagePlan::TokenBudget`), as GLM-5.3-Flash's reference processor runs
/// it (`Glm5NextImageProcessor`, `image_processing_glm5_next.py`).
///
/// Its budgets are counted in **tokens**, not pixels: one token is `temporal * cell * cell`
/// pixels, where the cell is `patch * merge`. V4.1's plan ([`plan_grid`]) is the other
/// convention - pixels in, tokens out - so the two are separate functions rather than one with a
/// flag, and a checkpoint states which one it takes. Every number is the caller's, from the
/// release's description.
pub mod token_budget {
    /// Python's `round`: half to even, which `f64::round` is not.
    fn python_round(value: f64) -> f64 {
        let floor = value.floor();
        if value - floor == 0.5 {
            if (floor as i64) % 2 == 0 {
                floor
            } else {
                floor + 1.0
            }
        } else {
            value.round()
        }
    }

    /// `math.ceil(value / factor) * factor` for positive integers, without the float.
    fn align(value: usize, factor: usize) -> usize {
        value.div_ceil(factor) * factor
    }

    /// `smart_resize`: the canvas a frame batch is resized to, in pixels.
    ///
    /// `None` where the reference raises `ValueError`: a budget too small for one aligned patch.
    /// `min_tokens` and `max_tokens` are in tokens; this is where the reference multiplies both
    /// by `pixels_per_token`.
    #[must_use]
    pub fn smart_resize(
        num_frames: usize,
        height: usize,
        width: usize,
        temporal_factor: usize,
        factor: usize,
        min_tokens: usize,
        max_tokens: usize,
    ) -> Option<(usize, usize)> {
        let pixels_per_token = temporal_factor * factor * factor;
        let min_pixels = min_tokens * pixels_per_token;
        let max_pixels = max_tokens * pixels_per_token;
        let frames = python_round(num_frames as f64 / temporal_factor as f64) as usize;
        let aligned_frames = temporal_factor.max(frames * temporal_factor);
        let mut aligned_height = align(height, factor);
        let mut aligned_width = align(width, factor);
        let mut budget = aligned_frames * aligned_height * aligned_width;
        // Readjust the budget when the image is under the floor.
        if budget < min_pixels {
            let area = (num_frames * height * width) as f64;
            let scale = (min_pixels as f64 / area).sqrt();
            aligned_height = align(1.max((height as f64 * scale).ceil() as usize), factor);
            aligned_width = align(1.max((width as f64 * scale).ceil() as usize), factor);
            budget = aligned_frames * aligned_height * aligned_width;
        }
        // Cut the canvas into the budget with the reference's bisection over the content height.
        if budget > max_pixels {
            if max_pixels < aligned_frames * factor * factor {
                return None;
            }
            let (mut best_height, mut best_width) = (factor, factor);
            let (mut low, mut high) = (1usize, height);
            while low <= high {
                let content_height = (low + high) / 2;
                let content_width =
                    1.max(((width * content_height) as f64 / height as f64).floor() as usize);
                let candidate_height = align(content_height, factor);
                let candidate_width = align(content_width, factor);
                if aligned_frames * candidate_height * candidate_width <= max_pixels {
                    best_height = candidate_height;
                    best_width = candidate_width;
                    low = content_height + 1;
                } else {
                    high = content_height - 1;
                }
            }
            aligned_height = best_height;
            aligned_width = best_width;
        }
        Some((aligned_height, aligned_width))
    }

    /// `Glm5NextImageProcessor.resize`'s content box: the part of the canvas the image fills,
    /// the rest zero-padded.
    ///
    /// The reference passes `num_frames = temporal_factor` for an image, so the canvas it plans is
    /// two frames' worth; the scale it then applies is measured on `temporal_factor * height *
    /// width`, which is the frame count it planned with - not the caller's.
    #[must_use]
    pub fn content_box(
        height: usize,
        width: usize,
        target_height: usize,
        target_width: usize,
        temporal_factor: usize,
        factor: usize,
        min_tokens: usize,
    ) -> (usize, usize) {
        let pixels_per_token = temporal_factor * factor * factor;
        let mut scale =
            (target_height as f64 / height as f64).min(target_width as f64 / width as f64);
        if temporal_factor * height * width >= pixels_per_token * min_tokens {
            scale = scale.min(1.0);
        }
        (
            1.max(target_height.min((height as f64 * scale) as usize)),
            1.max(target_width.min((width as f64 * scale) as usize)),
        )
    }
}

/// GLM-5.3-Flash's processor as its reference writes it, the numbers its release states: the host
/// reference the token-budget plan and the tower's patch layout are checked against.
#[cfg(test)]
mod glm {
    pub use crate::plan::token_budget::{content_box, smart_resize};

    /// ViT patch side in pixels (`patch_size`).
    pub const PATCH: usize = 14;
    /// Downsample per side into the LLM (`merge_size`).
    pub const MERGE: usize = 2;
    /// Frames one patch spans (`temporal_patch_size`).
    pub const TEMPORAL: usize = 2;
    /// Fewest tokens an image is planned at (`min_image_tokens`).
    pub const MIN_TOKENS: usize = 16;
    /// Most tokens an image is planned at (`max_image_tokens`).
    pub const MAX_TOKENS: usize = 8_000;
    /// Most tokens a video is planned at (the video processor's `max_image_tokens`).
    pub const MAX_VIDEO_TOKENS: usize = 240_000;
    /// Pixels per side of one LLM token: `patch * merge`.
    pub const CELL: usize = PATCH * MERGE;
    /// Image channels a patch carries (`in_channels`).
    pub const CHANNEL: usize = 3;
    /// The normalisation the processor applies after its `1/255` rescale
    /// (`OPENAI_CLIP_MEAN` and `OPENAI_CLIP_STD`, per channel).
    pub const MEAN: [f32; CHANNEL] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
    /// The per-channel spread of the same normalisation.
    pub const STD: [f32; CHANNEL] = [0.268_629_54, 0.261_302_6, 0.275_777_1];
    /// Values in one patch: channel, frame, patch row, patch column.
    pub const PATCH_DIM: usize = CHANNEL * TEMPORAL * PATCH * PATCH;

    /// One 8-bit channel value after the processor's rescale and normalisation.
    #[must_use]
    pub fn normalise(value: u8, channel: usize) -> f32 {
        (f32::from(value) / 255.0 - MEAN[channel]) / STD[channel]
    }

    /// The canvas the reference hands to [`patchify`]: each channel's resized content in the
    /// canvas's top-left corner, zero everywhere else.
    ///
    /// `Glm5NextImageProcessor.resize` ends with
    /// `tvF.pad(images, [0, 0, target_w - content_w, target_h - content_h], fill=0)` — padding on
    /// the right and the bottom only, not centred, and zero rather than DeepSeek's 127 grey.
    ///
    /// # Panics
    /// When `planes` is not [`CHANNEL`] planes of `content_height * content_width`, or the content
    /// box is larger than the canvas. A caller that planned the box with [`content_box`] has both.
    #[must_use]
    pub fn padded_canvas(
        planes: &[Vec<f32>],
        content_height: usize,
        content_width: usize,
        canvas_height: usize,
        canvas_width: usize,
    ) -> Vec<f32> {
        assert_eq!(planes.len(), CHANNEL, "one plane a channel");
        assert!(
            content_height <= canvas_height && content_width <= canvas_width,
            "the content box {content_height}x{content_width} is larger than the {canvas_height}x{canvas_width} canvas"
        );
        let mut canvas = vec![0.0f32; CHANNEL * canvas_height * canvas_width];
        for (channel, plane) in planes.iter().enumerate() {
            assert_eq!(
                plane.len(),
                content_height * content_width,
                "channel {channel} is not a {content_height}x{content_width} plane"
            );
            let base = channel * canvas_height * canvas_width;
            for row in 0..content_height {
                let source = row * content_width;
                let target = base + row * canvas_width;
                canvas[target..target + content_width]
                    .copy_from_slice(&plane[source..source + content_width]);
            }
        }
        canvas
    }

    /// One image's patches in the flat layout the tower reads: `grid_h * grid_w` rows of
    /// [`PATCH_DIM`] values.
    ///
    /// `Glm5NextImageProcessor.patchify` (`image_processing_glm5_next.py:185-215`) without torch.
    /// The canvas is cut into `grid_h x grid_w` patches, each merge block's `merge x merge`
    /// patches become consecutive tokens, and a token's values are ordered channel, frame, patch
    /// row, patch column. The reference's `unsqueeze(6).expand(...)` repeats one frame across the
    /// temporal axis, so an image's token carries the same frame in both slots; a video's
    /// tokens carry two different frames, which is a separate entry point when the vision work
    /// reaches video.
    ///
    /// `canvas` is [`CHANNEL`] row-major planes of `height x width` normalised pixels.
    ///
    /// # Panics
    /// When `canvas` is shorter than `CHANNEL * height * width`. A caller that planned the canvas
    /// with [`smart_resize`] has the planes it asked for.
    #[must_use]
    pub fn patchify(canvas: &[f32], height: usize, width: usize) -> Vec<f32> {
        assert!(
            canvas.len() >= CHANNEL * height * width,
            "patchify: {} values for a {height}x{width} canvas of {CHANNEL} planes",
            canvas.len()
        );
        let grid_h = height / PATCH;
        let grid_w = width / PATCH;
        let (blocks_h, blocks_w) = (grid_h / MERGE, grid_w / MERGE);
        let mut tokens = vec![0.0f32; grid_h * grid_w * PATCH_DIM];
        for block_h in 0..blocks_h {
            for block_w in 0..blocks_w {
                for merge_h in 0..MERGE {
                    for merge_w in 0..MERGE {
                        let patch_h = block_h * MERGE + merge_h;
                        let patch_w = block_w * MERGE + merge_w;
                        // The reference's `permute(0, 2, 5, 3, 6, 1, 4, 7)` puts the block
                        // column outside the merge row, so a merge block's tokens are not
                        // consecutive in the token axis: the block index varies slowest, then
                        // the merge row, then the merge column.
                        let token =
                            ((block_h * blocks_w + block_w) * MERGE + merge_h) * MERGE + merge_w;
                        let mut at = token * PATCH_DIM;
                        for channel in 0..CHANNEL {
                            let plane = channel * height * width;
                            // One frame, repeated across the temporal axis as the reference's
                            // expand does.
                            for _frame in 0..TEMPORAL {
                                for row in 0..PATCH {
                                    let y = patch_h * PATCH + row;
                                    for column in 0..PATCH {
                                        let x = patch_w * PATCH + column;
                                        tokens[at] = canvas[plane + y * width + x];
                                        at += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        tokens
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// DeepSeek V4.1 Flash's geometry, as `models/layouts/deepseek-v41.toml` states it (its
    /// `reference/inference_config.json`; `vision_max_wh_ratio` is null).
    const V41: Geometry = Geometry {
        patch: 14,
        downsample: 3,
        max_tokens: 1024,
        min_pixels: 295_936,
    };

    /// deepseek-recipe-core 0.2.0 `token_spec.rs`: width, height, token count, best width, best
    /// height, n_llm_h, n_llm_w. The recipe iterates its plan to a fixed point; the reference plans
    /// once, and the two must agree.
    const RECIPE: &[(usize, usize, usize, usize, usize, usize, usize)] = &[
        (978, 479, 302, 980, 490, 12, 24),
        (272, 300, 198, 518, 574, 14, 13),
        (516, 517, 184, 546, 546, 13, 13),
        (1091, 397, 272, 1092, 406, 10, 26),
        (743, 870, 401, 756, 882, 21, 18),
        (906, 740, 416, 910, 742, 18, 22),
        (1107, 873, 590, 1120, 882, 21, 27),
        (493, 243, 202, 784, 392, 10, 19),
        (354, 476, 197, 476, 630, 15, 12),
        (766, 642, 322, 770, 644, 16, 19),
        (972, 672, 402, 980, 672, 16, 24),
        (1167, 486, 350, 1176, 490, 12, 28),
        (1134, 389, 282, 1134, 392, 10, 27),
        (275, 346, 197, 490, 616, 15, 12),
        (1033, 141, 187, 1484, 210, 5, 36),
        (125, 751, 226, 224, 1344, 32, 6),
        (560, 1029, 377, 560, 1036, 25, 14),
        (482, 725, 236, 490, 728, 18, 12),
        (782, 879, 422, 784, 882, 21, 19),
        (434, 272, 200, 700, 434, 11, 17),
        (2, 165, 356, 70, 4942, 118, 2),
        (165, 2, 240, 4942, 70, 2, 118),
        (158, 10000, 762, 126, 7966, 190, 3),
        (10000, 158, 962, 10010, 168, 4, 239),
        (40, 50, 197, 490, 616, 15, 12),
        (50, 40, 194, 616, 490, 12, 15),
        (1, 1, 184, 546, 546, 13, 13),
        (100, 100, 184, 546, 546, 13, 13),
        (16809, 11841, 990, 1540, 1092, 26, 37),
        (1920, 330, 378, 1932, 336, 8, 46),
        (8192, 8192, 994, 1302, 1302, 31, 31),
        (4096, 4096, 994, 1302, 1302, 31, 31),
        (1920, 1080, 968, 1708, 966, 23, 41),
        (1080, 1920, 986, 966, 1708, 41, 23),
        (3024, 4032, 1010, 1134, 1512, 36, 27),
        (640, 480, 206, 644, 490, 12, 16),
    ];

    #[test]
    fn the_plan_matches_the_recipe_vectors() {
        let g = V41;
        for &(w, h, tokens, best_w, best_h, n_h, n_w) in RECIPE {
            let grid = plan_grid(w, h, &g);
            assert_eq!(
                grid,
                Grid {
                    n_llm_h: n_h,
                    n_llm_w: n_w,
                    best_height: best_h,
                    best_width: best_w,
                },
                "{w}x{h}"
            );
            assert_eq!(grid.tokens(), tokens, "{w}x{h}");
        }
    }

    #[test]
    fn a_planned_canvas_plans_to_itself() {
        let g = V41;
        for &(w, h, ..) in RECIPE {
            let grid = plan_grid(w, h, &g);
            assert_eq!(plan_grid(grid.best_width, grid.best_height, &g), grid);
        }
    }

    #[test]
    fn extreme_aspect_ratios_collapse_to_one_row_or_column() {
        let g = V41;
        let wide = plan_grid(8192, 1, &g);
        assert_eq!((wide.n_llm_h, wide.n_llm_w), (1, 1021));
        assert_eq!((wide.best_height, wide.best_width), (42, 42882));
        assert_eq!(wide.tokens(), 1024);
        let tall = plan_grid(1, 8192, &g);
        assert_eq!((tall.n_llm_h, tall.n_llm_w), (511, 1));
        assert_eq!(tall.tokens(), 1024);
    }

    #[test]
    fn no_size_up_to_the_limit_exceeds_the_budget() {
        let g = V41;
        let sides = [
            1, 2, 3, 13, 14, 15, 41, 42, 43, 100, 543, 544, 545, 1000, 4097, 8192,
        ];
        for &w in &sides {
            for &h in &sides {
                let grid = plan_grid(w, h, &g);
                assert!(grid.tokens() <= g.max_tokens, "{w}x{h}: {grid:?}");
                assert_eq!(grid.best_width % g.patch, 0);
                assert_eq!(grid.best_height % g.patch, 0);
            }
        }
    }
}

#[cfg(test)]
mod glm_plan_tests {
    use super::glm;

    /// (frames, height, width, canvas height, canvas width, content height, content width)
    ///
    /// Computed by running `smart_resize` and `resize`'s content box out of the installed
    /// `image_processing_glm5_next.py` (the function body is executed from the file itself, so
    /// nothing here is a transcription of it), at `factor` 28, `temporal_factor` 2,
    /// `min_image_tokens` 16 and `max_image_tokens` 8000.
    const IMAGES: &[(usize, usize, usize, usize, usize, usize, usize)] = &[
        (2, 224, 224, 224, 224, 224, 224),
        (2, 480, 640, 504, 644, 480, 640),
        (2, 1080, 1920, 1092, 1932, 1080, 1920),
        (2, 4000, 3000, 2884, 2156, 2874, 2156),
        (2, 3000, 4000, 2156, 2884, 2156, 2874),
        (2, 100, 100, 112, 112, 112, 112),
        (2, 64, 64, 112, 112, 112, 112),
        (2, 1000, 100, 1008, 112, 1000, 100),
        (2, 100, 1000, 112, 1008, 100, 1000),
        (2, 8192, 8192, 2492, 2492, 2492, 2492),
        (5, 480, 640, 504, 644, 480, 640),
        (3, 720, 1280, 728, 1288, 720, 1280),
        // The content floor: an image whose short side rounds below the canvas.
        (2, 56, 56, 112, 112, 112, 112),
        (2, 100, 40, 196, 84, 196, 78),
        (2, 37, 91, 84, 196, 79, 196),
        (2, 300, 200, 308, 224, 300, 200),
        (2, 17, 200, 56, 392, 33, 392),
    ];

    /// (frames, height, width, canvas height, canvas width) at the video budget.
    const VIDEO: &[(usize, usize, usize, usize, usize)] = &[
        (2, 1080, 1920, 1092, 1932),
        (16, 720, 1280, 728, 1288),
        (2, 224, 224, 224, 224),
    ];

    #[test]
    fn the_plan_matches_the_processor() {
        for &(frames, h, w, canvas_h, canvas_w, box_h, box_w) in IMAGES {
            let plan =
                glm::smart_resize(frames, h, w, 2, glm::CELL, glm::MIN_TOKENS, glm::MAX_TOKENS)
                    .unwrap_or_else(|| panic!("{frames}x{h}x{w}: the budget admits no patch"));
            assert_eq!(plan, (canvas_h, canvas_w), "{frames}x{h}x{w}");
            let content = glm::content_box(h, w, canvas_h, canvas_w, 2, glm::CELL, glm::MIN_TOKENS);
            assert_eq!(content, (box_h, box_w), "{frames}x{h}x{w}");
            // The canvas is a whole number of cells, and the content box fits inside it.
            assert_eq!(canvas_h % glm::CELL, 0, "{h}x{w}");
            assert_eq!(canvas_w % glm::CELL, 0, "{h}x{w}");
            assert!(box_h <= canvas_h && box_w <= canvas_w, "{h}x{w}");
        }
    }

    #[test]
    fn the_video_budget_plans_the_same_way() {
        for &(frames, h, w, canvas_h, canvas_w) in VIDEO {
            let plan = glm::smart_resize(
                frames,
                h,
                w,
                2,
                glm::CELL,
                glm::MIN_TOKENS,
                glm::MAX_VIDEO_TOKENS,
            )
            .unwrap_or_else(|| panic!("{frames}x{h}x{w}"));
            assert_eq!(plan, (canvas_h, canvas_w), "{frames}x{h}x{w}");
        }
    }

    /// The first and last value of each of a 4x4-patch canvas's 16 tokens, from the reference
    /// `patchify` run under torch 2.9.0 on `arange(3*56*56)/1000` reshaped to (1, 3, 56, 56).
    const FIRST: [f32; 16] = [
        0.0, 0.014, 0.784, 0.798, 0.028, 0.042, 0.812, 0.826, 1.568, 1.582, 2.352, 2.366, 1.596,
        1.61, 2.38, 2.394,
    ];
    const LAST: [f32; 16] = [
        7.013, 7.027, 7.797, 7.811, 7.041, 7.055, 7.825, 7.839, 8.581, 8.595, 9.365, 9.379, 8.609,
        8.623, 9.393, 9.407,
    ];

    #[test]
    fn patchify_matches_the_processor() {
        let (height, width) = (56usize, 56usize);
        let canvas: Vec<f32> = (0..glm::CHANNEL * height * width)
            .map(|index| index as f32 / 1000.0)
            .collect();
        let tokens = glm::patchify(&canvas, height, width);
        assert_eq!(tokens.len(), 16 * glm::PATCH_DIM);
        assert_eq!(glm::PATCH_DIM, 1176);
        for token in 0..16 {
            let row = &tokens[token * glm::PATCH_DIM..(token + 1) * glm::PATCH_DIM];
            assert!(
                (row[0] - FIRST[token]).abs() < 1e-6,
                "token {token} first {} != {}",
                row[0],
                FIRST[token]
            );
            assert!(
                (row[glm::PATCH_DIM - 1] - LAST[token]).abs() < 1e-6,
                "token {token} last {} != {}",
                row[glm::PATCH_DIM - 1],
                LAST[token]
            );
        }
    }

    /// A token's two temporal slots carry the same frame (the reference's `expand`), and the
    /// token's 1,176 values are the patch's 196 pixels, three channels, in channel order.
    #[test]
    fn a_token_is_one_patch_in_channel_frame_row_column_order() {
        let (height, width) = (28usize, 28usize);
        let canvas: Vec<f32> = (0..glm::CHANNEL * height * width)
            .map(|index| index as f32)
            .collect();
        let tokens = glm::patchify(&canvas, height, width);
        assert_eq!(
            tokens.len(),
            4 * glm::PATCH_DIM,
            "one merge block is four tokens"
        );
        let patch = glm::PATCH * glm::PATCH;
        for token in 0..4 {
            let row = &tokens[token * glm::PATCH_DIM..(token + 1) * glm::PATCH_DIM];
            for channel in 0..glm::CHANNEL {
                let first_frame = &row[channel * 2 * patch..(channel * 2 + 1) * patch];
                let second_frame = &row[(channel * 2 + 1) * patch..(channel * 2 + 2) * patch];
                assert_eq!(first_frame, second_frame, "token {token} channel {channel}");
            }
        }
        // Token 0 is the top-left patch: its first value is pixel (0, 0) of plane 0, and the
        // value one patch row in is pixel (1, 0), which is one canvas row on.
        assert_eq!(tokens[0], 0.0);
        assert_eq!(tokens[glm::PATCH], width as f32);
        // Token 1 is the patch beside it, so its first value is pixel (0, 14).
        assert_eq!(tokens[glm::PATCH_DIM], 14.0);
        // Token 2 is the patch below it: pixel (14, 0) is 14 canvas rows in.
        assert_eq!(tokens[2 * glm::PATCH_DIM], 14.0 * width as f32);
    }

    /// The canvas is the content in the top-left corner and zero elsewhere: the reference's
    /// `tvF.pad(images, [0, 0, right, bottom], fill=0)`.
    #[test]
    fn the_canvas_pads_the_right_and_the_bottom_with_zero() {
        let planes = vec![
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
            vec![13.0, 14.0, 15.0, 16.0, 17.0, 18.0],
        ];
        let canvas = glm::padded_canvas(&planes, 2, 3, 4, 5);
        assert_eq!(canvas.len(), glm::CHANNEL * 4 * 5);
        // The content is rows 0 and 1, columns 0 to 2; every other value is zero.
        let plane = 4 * 5;
        assert_eq!(&canvas[..5], &[1.0, 2.0, 3.0, 0.0, 0.0]);
        assert_eq!(&canvas[5..10], &[4.0, 5.0, 6.0, 0.0, 0.0]);
        assert!(canvas[10..plane].iter().all(|value| *value == 0.0));
        assert_eq!(&canvas[plane..plane + 3], &[7.0, 8.0, 9.0]);
        assert_eq!(&canvas[2 * plane..2 * plane + 3], &[13.0, 14.0, 15.0]);
        // A full-bleed box needs no padding at all.
        let full = glm::padded_canvas(&planes, 2, 3, 2, 3);
        assert_eq!(&full[..6], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn normalisation_is_the_processors() {
        // 1/255 rescale, then the CLIP mean and std: mid-grey is not zero, white is not one.
        let grey = glm::normalise(128, 0);
        assert!((grey - 0.076_336_1).abs() < 1e-3, "{grey}");
        let white = glm::normalise(255, 1);
        assert!(
            (white - (1.0 - glm::MEAN[1]) / glm::STD[1]).abs() < 1e-6,
            "{white}"
        );
        let black = glm::normalise(0, 2);
        assert!((black + glm::MEAN[2] / glm::STD[2]).abs() < 1e-6, "{black}");
    }
    /// An image under the floor is raised to it, and one over the ceiling is cut into it: both
    /// sides of the reference's two branches, measured in tokens.
    #[test]
    fn the_budget_brackets_the_canvas() {
        let pixels_per_token = 2 * glm::CELL * glm::CELL;
        let floor_plan =
            glm::smart_resize(2, 64, 64, 2, glm::CELL, glm::MIN_TOKENS, glm::MAX_TOKENS)
                .expect("the floor is reachable");
        let floor_tokens = 2 * floor_plan.0 * floor_plan.1 / pixels_per_token;
        assert!(
            floor_tokens >= glm::MIN_TOKENS,
            "raised to {floor_tokens} tokens, under the {} floor",
            glm::MIN_TOKENS
        );
        for (h, w) in [(8192, 8192), (6000, 4000), (4000, 6000), (16384, 2048)] {
            let (ch, cw) =
                glm::smart_resize(2, h, w, 2, glm::CELL, glm::MIN_TOKENS, glm::MAX_TOKENS)
                    .expect("the ceiling admits a patch");
            let tokens = 2 * ch * cw / pixels_per_token;
            assert!(
                tokens <= glm::MAX_TOKENS,
                "{h}x{w}: {tokens} tokens over the {} ceiling",
                glm::MAX_TOKENS
            );
        }
    }
}
