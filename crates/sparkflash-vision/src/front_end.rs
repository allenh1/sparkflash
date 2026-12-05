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

//! The one image front end every release serves through (doc 11 line V).
//!
//! A release's [ImageProcessor] (its layout's `[image]` section and the processor documents
//! beside the checkpoint) says how an image becomes a canvas and a span: the plan, the alpha
//! rule, the padding and the span's shape. [ImageFrontEnd] runs that description; nothing here
//! names a family. The engine's own limits (a tower that cannot take a larger grid) arrive as
//! [FrontEndLimits], apart from the description, because they are the engine's and not the
//! release's.

use std::sync::Arc;

use sparkflash_model::image_processor::{
    Alpha, Delimiter, ImagePlan, ImageProcessor, PadFill, Placement, SpanShape,
};
use sparkflash_model::vision::{
    ImageGrid, ImageSpan, PreparedImage, VisionCodec, VisionError, VisionOptions,
};

pub use sparkflash_model::image_processor::{SAMPLE_TABLE_LEN, SampleTable};

use crate::decode::{AlphaPolicy, DecodeLimits, decode_with_alpha};
use crate::plan::{
    Geometry, Grid, inkling::Cells, plan_grid, smart_resize::smart_resize, token_budget,
};
use crate::prep::{content_key, pad_with, shrink_long_side, top_left};
use crate::resample::{RgbImage, resize_bicubic};

/// The engine's limits on one image, apart from the release's description.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FrontEndLimits {
    /// The most merged tokens the serving tower takes from one image. A resizing plan's budget is
    /// the smaller of the release's and this; None leaves the release's alone.
    pub max_merged_tokens: Option<usize>,
}

impl FrontEndLimits {
    /// The engine's own limits for a plan, the one place a codec or the device takes them from:
    /// the smart-resize plan's towers take at most [smart_resize::ENGINE_MAX_MERGED_TOKENS]
    /// merged tokens an image, and the cells plan applies its tower's limit itself
    /// ([crate::plan::inkling::MAX_MERGED_TOKENS]); the other plans' budgets are the release's.
    ///
    /// [smart_resize::ENGINE_MAX_MERGED_TOKENS]: crate::plan::smart_resize::ENGINE_MAX_MERGED_TOKENS
    #[must_use]
    pub const fn engine(plan: ImagePlan) -> Self {
        Self {
            max_merged_tokens: match plan {
                ImagePlan::SmartResize { .. } => {
                    Some(crate::plan::smart_resize::ENGINE_MAX_MERGED_TOKENS)
                }
                ImagePlan::PadToGrid { .. }
                | ImagePlan::TokenBudget { .. }
                | ImagePlan::Cells { .. } => None,
            },
        }
    }
}

/// The span's delimiters, resolved to ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Span {
    /// The tower learns the start, newline and end rows: a newline position closes every row.
    Rows,
    /// The template writes `open` placeholder `close`, and the rows are packed between them.
    Enclosed { open: u32, close: u32 },
}

/// The part of a release's front end the tower reads: the plan under the engine's limits, the
/// sizes it bounds, and the sample table. It needs no tokenizer: the span is the prompt's, so a
/// release that spells its delimiters sizes and loads its tower from the description alone.
#[derive(Debug, Clone, PartialEq)]
pub struct TowerSide {
    plan: ImagePlan,
    samples: SampleTable,
}

/// A release's image front end: decode, plan, canvas and span, from its [ImageProcessor].
#[derive(Debug, Clone, PartialEq)]
pub struct ImageFrontEnd {
    tower: TowerSide,
    alpha: AlphaPolicy,
    fill: [u8; 3],
    placement: Placement,
    image_token: u32,
    span: Span,
}

fn alpha_policy(alpha: Alpha) -> AlphaPolicy {
    match alpha {
        Alpha::Blend(colour) => AlphaPolicy::Blend(colour),
        Alpha::Drop => AlphaPolicy::Drop,
        Alpha::Checkerboard {
            light,
            dark,
            square,
        } => AlphaPolicy::Checkerboard {
            light,
            dark,
            square,
        },
    }
}

impl TowerSide {
    /// The tower's side of the front end `processor` describes, its budget resolved against the
    /// engine's `limits`.
    ///
    /// # Errors
    /// A smart resize with no largest image from the release or the engine.
    pub fn new(processor: &ImageProcessor, limits: FrontEndLimits) -> Result<Self, String> {
        let cap = limits.max_merged_tokens;
        let plan = match processor.plan {
            ImagePlan::SmartResize {
                patch,
                merge,
                min_pixels,
                max_pixels,
            } => {
                let cell = patch * merge;
                let engine = cap.map(|tokens| tokens.saturating_mul(cell * cell));
                let max_pixels = match (max_pixels, engine) {
                    (Some(release), Some(engine)) => release.min(engine),
                    (Some(bound), None) | (None, Some(bound)) => bound,
                    (None, None) => {
                        return Err(
                            "the image processor states no largest image and the serving tower \
                             no limit, so a smart resize has no budget"
                                .to_owned(),
                        );
                    }
                };
                ImagePlan::SmartResize {
                    patch,
                    merge,
                    min_pixels,
                    max_pixels: Some(max_pixels),
                }
            }
            ImagePlan::TokenBudget {
                patch,
                merge,
                temporal,
                min_tokens,
                max_tokens,
            } => ImagePlan::TokenBudget {
                patch,
                merge,
                temporal,
                min_tokens,
                max_tokens: cap.map_or(max_tokens, |cap| cap.min(max_tokens)),
            },
            plan @ (ImagePlan::PadToGrid { .. } | ImagePlan::Cells { .. }) => plan,
        };
        Ok(Self {
            plan,
            samples: processor.sample_table(),
        })
    }

    /// The tower's side of the front end a release serves with: its processor under the engine's
    /// limits for its plan ([FrontEndLimits::engine]). None for a release with no tower.
    ///
    /// # Errors
    /// As [Self::new].
    pub fn served(architecture: &sparkflash_model::Architecture) -> Result<Option<Self>, String> {
        architecture
            .image_processor
            .as_ref()
            .map(|processor| Self::new(processor, FrontEndLimits::engine(processor.plan)))
            .transpose()
    }

    /// The release's normalisation and pad as the patch kernels read them (doc 11 V1e).
    #[must_use]
    pub const fn samples(&self) -> &SampleTable {
        &self.samples
    }

    /// The plan this front end runs, its budget resolved against the engine's limits.
    #[must_use]
    pub const fn plan(&self) -> ImagePlan {
        self.plan
    }

    /// The most merged tokens (tower rows) one image makes under this plan.
    #[must_use]
    pub fn max_merged_tokens(&self) -> usize {
        match self.plan {
            ImagePlan::PadToGrid { max_tokens, .. } => max_tokens,
            ImagePlan::TokenBudget { max_tokens, .. } => max_tokens,
            ImagePlan::SmartResize {
                patch,
                merge,
                max_pixels,
                ..
            } => max_pixels.unwrap_or(0) / (patch * merge * patch * merge),
            ImagePlan::Cells { .. } => crate::plan::inkling::MAX_MERGED_TOKENS,
        }
    }

    /// The most canvas bytes one image plans: a cell of RGB for every merged token the plan
    /// admits. A bound every planned canvas is under, which a transport of canvases sizes by.
    #[must_use]
    pub fn max_canvas_bytes(&self) -> usize {
        let cell = self.plan.cell();
        self.max_merged_tokens() * cell * cell * 3
    }

    /// The widest canvas the plan admits for one token row `(height, width)`, the canvas whose
    /// tower pass has the most patches in a row: the pad-to-grid plan's span counts a newline a
    /// row and two delimiters, so one row holds `max_tokens - 3` cells. None for a plan whose
    /// tower sizes its scratch a canvas.
    #[must_use]
    pub const fn widest_row_canvas(&self) -> Option<(usize, usize)> {
        match self.plan {
            ImagePlan::PadToGrid { max_tokens, .. } => {
                let cell = self.plan.cell();
                Some((cell, (max_tokens - 3) * cell))
            }
            ImagePlan::TokenBudget { .. }
            | ImagePlan::SmartResize { .. }
            | ImagePlan::Cells { .. } => None,
        }
    }
}

impl ImageFrontEnd {
    /// The front end `processor` describes, its spelled delimiters resolved by `resolve` (the
    /// tokenizer beside the checkpoint).
    ///
    /// # Errors
    /// A processor that names no image token, a delimiter `resolve` does not know, a smart resize
    /// with no largest image from the release or the engine, or a canvas fill the plan cannot
    /// write as a byte.
    pub fn new(
        processor: &ImageProcessor,
        resolve: &dyn Fn(&str) -> Option<u32>,
        limits: FrontEndLimits,
    ) -> Result<Self, String> {
        let image_token = processor
            .image_token
            .ok_or("the checkpoint carries a vision tower but names no image token")?;
        let delimiter = |delimiter: &Delimiter| match delimiter {
            Delimiter::Id(id) => Ok(*id),
            Delimiter::Spelling(spelling) => resolve(spelling).ok_or_else(|| {
                format!("the tokenizer has no {spelling}, which the image span needs")
            }),
        };
        let span = match &processor.span {
            SpanShape::Rows => Span::Rows,
            SpanShape::Enclosed { open, close } => Span::Enclosed {
                open: delimiter(open)?,
                close: delimiter(close)?,
            },
        };
        let tower = TowerSide::new(processor, limits)?;
        let fill = match (processor.pad.fill, processor.pad.placement) {
            (PadFill::Byte(byte), _) => [byte; 3],
            // The kernel pads a cell grid's edges itself; the host canvas is the content.
            (PadFill::Sample(_), Placement::None) => [0; 3],
            (PadFill::Sample(sample), placement) => {
                return Err(format!(
                    "the image processor pads with the sample {sample}, which a {placement:?} \
                     canvas cannot hold as a byte"
                ));
            }
        };
        Ok(Self {
            tower,
            alpha: alpha_policy(processor.alpha),
            fill,
            placement: processor.pad.placement,
            image_token,
            span,
        })
    }

    /// The front end a checkpoint's description resolves, or None without a tower or an image
    /// description.
    ///
    /// # Errors
    /// As [Self::new]; a spelled delimiter is refused here, where no tokenizer resolves it: a
    /// release that spells its delimiters builds its front end with [Self::new] beside its
    /// tokenizer, and its tower reads [TowerSide::served].
    pub fn from_architecture(
        architecture: &sparkflash_model::Architecture,
        limits: FrontEndLimits,
    ) -> Result<Option<Self>, String> {
        let Some(processor) = architecture.image_processor.as_ref() else {
            return Ok(None);
        };
        Self::new(processor, &|_| None, limits).map(Some)
    }

    /// The front end a release serves with: its processor under the engine's limits for its plan
    /// ([FrontEndLimits::engine]). None for a release with no tower.
    ///
    /// # Errors
    /// As [Self::from_architecture].
    pub fn served(architecture: &sparkflash_model::Architecture) -> Result<Option<Self>, String> {
        match architecture.image_processor.as_ref() {
            None => Ok(None),
            Some(processor) => {
                Self::from_architecture(architecture, FrontEndLimits::engine(processor.plan))
            }
        }
    }

    /// The span's delimiters `(open, close)`, when the template writes them.
    #[must_use]
    pub const fn delimiters(&self) -> Option<(u32, u32)> {
        match self.span {
            Span::Rows => None,
            Span::Enclosed { open, close } => Some((open, close)),
        }
    }

    /// The part of this front end the tower reads.
    #[must_use]
    pub const fn tower(&self) -> &TowerSide {
        &self.tower
    }

    /// The canvas and its token grid `(n_llm_h, n_llm_w)` for one decoded image.
    fn canvas(&self, image: RgbImage) -> Result<(RgbImage, usize, usize), VisionError> {
        match self.tower.plan {
            ImagePlan::PadToGrid {
                patch,
                downsample,
                max_tokens,
                min_pixels,
            } => {
                let geometry = Geometry {
                    patch,
                    downsample,
                    max_tokens,
                    min_pixels,
                };
                let grid = plan_grid(image.width, image.height, &geometry);
                let canvas = self.place(&image, grid.best_width, grid.best_height);
                Ok((canvas, grid.n_llm_h, grid.n_llm_w))
            }
            ImagePlan::TokenBudget {
                patch,
                merge,
                temporal,
                min_tokens,
                max_tokens,
            } => {
                let cell = patch * merge;
                let (height, width) = (image.height, image.width);
                // The reference plans an image as `temporal` frames of one picture, its budgets
                // counted in tokens.
                let (canvas_height, canvas_width) = token_budget::smart_resize(
                    temporal, height, width, temporal, cell, min_tokens, max_tokens,
                )
                .ok_or_else(|| {
                    VisionError::new(format!(
                        "a {width} x {height} image fits no patch inside the checkpoint's \
                         {min_tokens} to {max_tokens} token budget"
                    ))
                })?;
                let (box_height, box_width) = token_budget::content_box(
                    height,
                    width,
                    canvas_height,
                    canvas_width,
                    temporal,
                    cell,
                    min_tokens,
                );
                let resized = resize_bicubic(&image, box_width, box_height);
                let canvas = self.place(&resized, canvas_width, canvas_height);
                Ok((canvas, canvas_height / cell, canvas_width / cell))
            }
            ImagePlan::SmartResize {
                patch,
                merge,
                min_pixels,
                max_pixels,
            } => {
                let cell = patch * merge;
                let (height, width) = smart_resize(
                    image.height,
                    image.width,
                    cell,
                    min_pixels,
                    max_pixels.unwrap_or(usize::MAX),
                )
                .map_err(VisionError::new)?;
                let resized = resize_bicubic(&image, width, height);
                let canvas = self.place(&resized, width, height);
                Ok((canvas, height / cell, width / cell))
            }
            ImagePlan::Cells { patch, merge } => {
                let (rows, columns) = Cells { patch, merge }
                    .plan(image.height, image.width)
                    .map_err(VisionError::new)?;
                Ok((image, rows, columns))
            }
        }
    }

    /// `content` on a `width` x `height` canvas as the processor places it.
    fn place(&self, content: &RgbImage, width: usize, height: usize) -> RgbImage {
        match self.placement {
            Placement::Centre => pad_with(content, width, height, self.fill),
            Placement::TopLeft => top_left(content, width, height, self.fill),
            Placement::None => {
                debug_assert_eq!((content.width, content.height), (width, height));
                content.clone()
            }
        }
    }
}

impl VisionCodec for ImageFrontEnd {
    fn image_token_id(&self) -> u32 {
        self.image_token
    }

    fn prepare(&self, bytes: &[u8], options: &VisionOptions) -> Result<PreparedImage, VisionError> {
        let limits = DecodeLimits {
            max_bytes: options.max_bytes,
            max_dimension: options.max_dimension,
        };
        let mut image = decode_with_alpha(bytes, &limits, self.alpha)
            .map_err(|error| VisionError::new(error.to_string()))?;
        // Low detail is this server's option, the same shrink for every release.
        if let Some(long_side) = options.max_long_side {
            image = shrink_long_side(&image, long_side as usize);
        }
        let (canvas, n_llm_h, n_llm_w) = self.canvas(image)?;
        let key = content_key(
            &Grid {
                n_llm_h,
                n_llm_w,
                best_height: canvas.height,
                best_width: canvas.width,
            },
            &canvas.data,
        );
        Ok(PreparedImage {
            grid: ImageGrid {
                n_llm_h,
                n_llm_w,
                best_height: canvas.height,
                best_width: canvas.width,
                line_stride: match self.span {
                    Span::Rows => n_llm_w + 1,
                    Span::Enclosed { .. } => n_llm_w,
                },
            },
            pixels: Arc::from(canvas.data),
            key,
        })
    }

    fn expand(
        &self,
        prompt: &[u32],
        images: &[PreparedImage],
    ) -> Result<(Vec<u32>, Vec<ImageSpan>), VisionError> {
        match self.span {
            Span::Rows => sparkflash_model::vision::expand_rows(prompt, images, self.image_token),
            Span::Enclosed { open, close } => sparkflash_model::vision::expand_enclosed(
                prompt,
                images,
                self.image_token,
                open,
                close,
            ),
        }
    }
}
