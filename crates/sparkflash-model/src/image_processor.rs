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

//! The image processor a release states (doc 11 line V).
//!
//! One description of how an image becomes the tower's canvas and the prompt's span: the plan
//! that sizes the canvas, the normalisation, the alpha rule, the padding and the span's shape.
//! Its facts come from three places, and nothing else names them:
//!
//! * the layout's `[image]` section, for what only the producer's code states (the plan kind,
//!   the normalisation's arithmetic form, the fill, the alpha rule, the span shape) and the
//!   producer's defaults for a release whose documents state no budget;
//! * `config.json`'s `vision_config`, for the tower's patch, merge and frames;
//! * the processor document beside the checkpoint (`preprocessor_config.json`,
//!   `processor_config.json`), whose values replace the layout's defaults, exactly as the
//!   producer's processor class takes its saved document over its own constructor defaults.
//!
//! Every processor key is applied, ignored with a stated reason, or refused by name. A fact two
//! documents state with different values is refused, naming both.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::architecture::{Tokens, Vision};

/// How a release sizes an image's canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImagePlan {
    /// Pad to a multiple of the patch and fit a token budget whose span counts a newline a row
    /// and two delimiters (DeepSeek's `plan_image_grid`).
    PadToGrid {
        /// Patch side in pixels.
        patch: usize,
        /// Aligner downsample a side.
        downsample: usize,
        /// The largest span, in positions.
        max_tokens: usize,
        /// An image under this many pixels is planned as if scaled up to it.
        min_pixels: usize,
    },
    /// Resize into a budget counted in merged tokens and pad the rest of the frame (GLM's
    /// `smart_resize` and content box).
    TokenBudget {
        /// Patch side in pixels.
        patch: usize,
        /// Spatial merge a side.
        merge: usize,
        /// Frames one patch covers.
        temporal: usize,
        /// The fewest merged tokens.
        min_tokens: usize,
        /// The most merged tokens.
        max_tokens: usize,
    },
    /// Resize to a multiple of the merge cell inside a pixel budget (Qwen2-VL's `smart_resize`).
    SmartResize {
        /// Patch side in pixels.
        patch: usize,
        /// Spatial merge a side.
        merge: usize,
        /// The smallest planned image, in pixels.
        min_pixels: usize,
        /// The largest planned image, in pixels, when a document states one.
        max_pixels: Option<usize>,
    },
    /// No resize: the image's own pixels on the merge-cell grid (Inkling's).
    Cells {
        /// Patch side in pixels.
        patch: usize,
        /// Spatial merge a side.
        merge: usize,
    },
}

impl ImagePlan {
    /// The plan's name in a layout (`plan = "..."`).
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::PadToGrid { .. } => "pad_to_grid",
            Self::TokenBudget { .. } => "token_budget",
            Self::SmartResize { .. } => "smart_resize",
            Self::Cells { .. } => "cells",
        }
    }

    /// Patch side in pixels.
    #[must_use]
    pub const fn patch(&self) -> usize {
        match *self {
            Self::PadToGrid { patch, .. }
            | Self::TokenBudget { patch, .. }
            | Self::SmartResize { patch, .. }
            | Self::Cells { patch, .. } => patch,
        }
    }

    /// The merge (or downsample) a side.
    #[must_use]
    pub const fn merge(&self) -> usize {
        match *self {
            Self::PadToGrid { downsample, .. } => downsample,
            Self::TokenBudget { merge, .. }
            | Self::SmartResize { merge, .. }
            | Self::Cells { merge, .. } => merge,
        }
    }

    /// Pixels a side of one language-model token.
    #[must_use]
    pub const fn cell(&self) -> usize {
        self.patch() * self.merge()
    }

    /// Whether the plan resizes the image (every plan but [Self::Cells]).
    #[must_use]
    pub const fn resizes(&self) -> bool {
        !matches!(self, Self::Cells { .. })
    }
}

/// The arithmetic a release's normalisation runs, which a bit-exact kernel must repeat.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormaliseForm {
    /// `(v / 255 - mean) / std`.
    Divide,
    /// `(v * rescale_factor - mean) / std`.
    Multiply,
    /// `(v - 255 mean) / (255 std)` with a mean and std of one half: the rescale folded in.
    Fused,
}

impl NormaliseForm {
    fn parse(name: &str) -> Result<Self, String> {
        match name {
            "divide" => Ok(Self::Divide),
            "multiply" => Ok(Self::Multiply),
            "fused" => Ok(Self::Fused),
            other => Err(format!(
                "form {other:?} is not one of divide, multiply, fused"
            )),
        }
    }
}

/// One sample's normalisation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Normalise {
    /// The arithmetic form.
    pub form: NormaliseForm,
    /// The rescale multiplier (`rescale_factor`, 1/255).
    pub rescale_factor: f64,
    /// Per-channel mean after the rescale.
    pub mean: [f64; 3],
    /// Per-channel standard deviation after the rescale.
    pub std: [f64; 3],
}

impl Normalise {
    /// One byte's normalised value in f32, in the release's own arithmetic.
    #[must_use]
    pub fn sample(&self, value: u8, channel: usize) -> f32 {
        self.value(f32::from(value), channel)
    }

    /// A sample on the 0-255 scale, a byte or not (a pad such as Inkling's -1), normalised in
    /// f32 in the release's own arithmetic: every operation rounds to nearest, as the kernels'
    /// `__fdiv_rn`, `__fsub_rn` and `__fmul_rn` do.
    #[must_use]
    pub fn value(&self, v: f32, channel: usize) -> f32 {
        match self.form {
            NormaliseForm::Divide => {
                (v / 255.0 - self.mean[channel] as f32) / self.std[channel] as f32
            }
            NormaliseForm::Multiply => {
                (v * self.rescale_factor as f32 - self.mean[channel] as f32)
                    / self.std[channel] as f32
            }
            // The stated mean and std are one half (checked), so this is the centred form
            // exactly: 255 times one half is exact in f64 and in f32.
            NormaliseForm::Fused => {
                (v - (255.0 * self.mean[channel]) as f32) / (255.0 * self.std[channel]) as f32
            }
        }
    }

    /// The form's own constraints: a fused form is only the rescale and a mean and std of one
    /// half, and every form rescales by 1/255.
    fn check(&self) -> Result<(), String> {
        if (self.rescale_factor - 1.0 / 255.0).abs() > 1e-12 {
            return Err(format!(
                "rescale_factor {} is not 1/255, the only rescale the kernels run",
                self.rescale_factor
            ));
        }
        if self.form == NormaliseForm::Fused
            && (self.mean.iter().chain(&self.std)).any(|value| (value - 0.5).abs() > 1e-12)
        {
            return Err(format!(
                "the fused form is a mean and std of 0.5, and the processor states mean {:?} \
                 and std {:?}",
                self.mean, self.std
            ));
        }
        if self.std.iter().any(|value| *value <= 0.0) {
            return Err(format!("image_std {:?} is not positive", self.std));
        }
        Ok(())
    }
}

/// How an alpha channel becomes RGB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Alpha {
    /// Composite onto a flat colour.
    Blend([u8; 3]),
    /// Keep the colour samples (Pillow's `convert("RGB")`).
    Drop,
    /// Composite onto a checkerboard of `light` and `dark` squares of `square` pixels, the
    /// top-left square light.
    Checkerboard {
        /// The light squares' sample.
        light: u8,
        /// The dark squares' sample.
        dark: u8,
        /// A square's side in pixels.
        square: usize,
    },
}

/// What a canvas is padded with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PadFill {
    /// A byte, before normalisation.
    Byte(u8),
    /// A sample on the 0-255 scale that is not a byte (Inkling's -1), padded past the image's
    /// edge before normalisation; the kernel writes its normalised value there.
    Sample(f32),
}

impl PadFill {
    /// The fill on the 0-255 scale.
    #[must_use]
    pub fn level(self) -> f32 {
        match self {
            Self::Byte(byte) => f32::from(byte),
            Self::Sample(sample) => sample,
        }
    }
}

/// The values in the table: three channels of 256 bytes, then the pad of each channel.
pub const SAMPLE_TABLE_LEN: usize = 3 * 256 + 3;

/// A release's normalisation as the patch kernels read it (doc 11 V1e): entry `c * 256 + b` is
/// byte `b` of channel `c` normalised and rounded to bf16 once, and entry `768 + c` is the pad
/// past the image's edge in channel `c`, the release's fill normalised the same way. The kernels
/// hold no mean, std or fill of their own; the processor's arithmetic runs here, once a load.
#[derive(Clone, PartialEq, Eq)]
pub struct SampleTable {
    bits: [u16; SAMPLE_TABLE_LEN],
}

impl std::fmt::Debug for SampleTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SampleTable")
            .field("pad", &[self.pad(0), self.pad(1), self.pad(2)])
            .finish_non_exhaustive()
    }
}

impl SampleTable {
    /// The table `normalise` makes, padded with `fill`.
    #[must_use]
    pub fn new(normalise: &Normalise, fill: PadFill) -> Self {
        let mut bits = [0; SAMPLE_TABLE_LEN];
        for channel in 0..3 {
            for byte in 0..=u8::MAX {
                bits[channel * 256 + usize::from(byte)] =
                    sparkflash_weights::quant::f32_to_bf16_bits(normalise.sample(byte, channel));
            }
            bits[3 * 256 + channel] =
                sparkflash_weights::quant::f32_to_bf16_bits(normalise.value(fill.level(), channel));
        }
        Self { bits }
    }

    /// Byte `byte` of channel `channel`, as bf16 bits.
    #[must_use]
    pub fn sample(&self, byte: u8, channel: usize) -> u16 {
        self.bits[channel * 256 + usize::from(byte)]
    }

    /// The pad of channel `channel`, as bf16 bits.
    #[must_use]
    pub fn pad(&self, channel: usize) -> u16 {
        self.bits[3 * 256 + channel]
    }

    /// The table as the kernels read it: little-endian bf16, in entry order.
    #[must_use]
    pub fn bytes(&self) -> Vec<u8> {
        self.bits
            .iter()
            .flat_map(|bits| bits.to_le_bytes())
            .collect()
    }
}

/// Where the content sits on a padded canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// Centred.
    Centre,
    /// The top-left corner, padding on the right and the bottom.
    TopLeft,
    /// The canvas is the content; the kernel pads the cells' edges.
    None,
}

/// The canvas padding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pad {
    /// The fill.
    pub fill: PadFill,
    /// The content's place.
    pub placement: Placement,
}

/// A span delimiter: an id `config.json` names, or a spelling the tokenizer resolves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Delimiter {
    /// The id.
    Id(u32),
    /// The spelling, resolved by the tokenizer beside the checkpoint.
    Spelling(String),
}

/// An image span's shape in the prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpanShape {
    /// The tower learns the span's start, newline and end rows (DeepSeek's).
    Rows,
    /// Ordinary vocabulary delimiters the template writes around the placeholder (the
    /// front end expects them and repeats the placeholder once a merged token).
    Enclosed {
        /// The delimiter before the image rows.
        open: Delimiter,
        /// The delimiter after them.
        close: Delimiter,
    },
}

/// A release's image processor, resolved.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageProcessor {
    /// The canvas plan and its budget.
    pub plan: ImagePlan,
    /// The normalisation.
    pub normalise: Normalise,
    /// The alpha rule.
    pub alpha: Alpha,
    /// The padding.
    pub pad: Pad,
    /// The span.
    pub span: SpanShape,
    /// The placeholder the template writes, once the config or the processor's tokenizer names
    /// it.
    pub image_token: Option<u32>,
    /// The processor documents the values were read from, for a refusal that names them.
    pub sources: Vec<String>,
}

/// A layout number: a literal, or a config key read when the layout is applied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayoutNumber {
    /// The value.
    Literal(u64),
    /// A config path (`vision_config.max_image_tokens`).
    Key(String),
}

/// A layout delimiter: one of [Tokens]' ids by field name, or a spelling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayoutDelimiter {
    /// `vision_start_token_id` or `vision_end_token_id`.
    Token(String),
    /// A tokenizer spelling.
    Spelling(String),
}

/// A layout's `[image]` section, parsed and checked, before its keys are read.
#[derive(Debug, Clone, PartialEq)]
pub struct LayoutImage {
    /// The plan kind (`pad_to_grid`, `token_budget`, `smart_resize`, `cells`).
    pub plan: String,
    /// The producer's budget defaults, by name (`min_tokens`, `max_tokens`, `min_pixels`,
    /// `max_pixels`).
    pub budget: BTreeMap<String, LayoutNumber>,
    /// The normalisation form.
    pub form: NormaliseForm,
    /// The producer's mean.
    pub mean: [f64; 3],
    /// The producer's std.
    pub std: [f64; 3],
    /// The padding.
    pub pad: Pad,
    /// The alpha rule.
    pub alpha: Alpha,
    /// The span; `None` for rows.
    pub enclosed: Option<(LayoutDelimiter, LayoutDelimiter)>,
}

/// The budget names a layout may state.
pub const BUDGET_NAMES: [&str; 4] = ["min_tokens", "max_tokens", "min_pixels", "max_pixels"];

/// The plan kinds a layout may name.
pub const PLAN_NAMES: [&str; 4] = ["pad_to_grid", "token_budget", "smart_resize", "cells"];

/// Parse a normalisation form's name.
///
/// # Errors
/// An unknown form, by name.
pub fn parse_form(name: &str) -> Result<NormaliseForm, String> {
    NormaliseForm::parse(name)
}

fn delimiter(tokens: &Tokens, delimiter: &LayoutDelimiter) -> Result<Delimiter, String> {
    match delimiter {
        LayoutDelimiter::Spelling(spelling) => Ok(Delimiter::Spelling(spelling.clone())),
        LayoutDelimiter::Token(field) => {
            let id = match field.as_str() {
                "vision_start_token_id" => tokens.vision_start_token_id,
                "vision_end_token_id" => tokens.vision_end_token_id,
                other => {
                    return Err(format!(
                        "token {other:?} is not vision_start_token_id or vision_end_token_id"
                    ));
                }
            };
            id.map(Delimiter::Id).ok_or_else(|| {
                format!("the span is enclosed by {field}, and the config names no {field}")
            })
        }
    }
}

impl ImageProcessor {
    /// The normalisation and pad the patch kernels read ([SampleTable]).
    #[must_use]
    pub fn sample_table(&self) -> SampleTable {
        SampleTable::new(&self.normalise, self.pad.fill)
    }

    /// The processor a layout's `[image]` section and the tower describe, before any processor
    /// document: `budget` holds the section's budget, its keys read.
    ///
    /// # Errors
    /// A plan whose budget is missing, a delimiter the config does not name, or a normalisation
    /// the form cannot run.
    pub fn from_layout(
        image: &LayoutImage,
        budget: &BTreeMap<String, usize>,
        vision: &Vision,
        tokens: &Tokens,
    ) -> Result<Self, String> {
        let stated = |value: usize| (value > 0).then_some(value);
        let need = |name: &str, stated: Option<usize>| {
            stated.or_else(|| budget.get(name).copied()).ok_or_else(|| {
                format!(
                    "the {} plan needs {name}, and neither vision_config nor the layout states it",
                    image.plan
                )
            })
        };
        let (patch, merge) = (vision.patch_size, vision.spatial_merge.max(1));
        let plan = match image.plan.as_str() {
            "pad_to_grid" => ImagePlan::PadToGrid {
                patch,
                downsample: merge,
                max_tokens: need("max_tokens", None)?,
                min_pixels: need("min_pixels", stated(vision.min_pixels))?,
            },
            "token_budget" => ImagePlan::TokenBudget {
                patch,
                merge,
                temporal: vision.temporal_patch_size.max(1),
                min_tokens: need("min_tokens", None)?,
                max_tokens: need("max_tokens", None)?,
            },
            "smart_resize" => ImagePlan::SmartResize {
                patch,
                merge,
                min_pixels: need("min_pixels", stated(vision.min_pixels))?,
                max_pixels: stated(vision.max_pixels).or(budget.get("max_pixels").copied()),
            },
            "cells" => ImagePlan::Cells { patch, merge },
            other => return Err(format!("plan {other:?} is not one of {PLAN_NAMES:?}")),
        };
        let span = match &image.enclosed {
            None => SpanShape::Rows,
            Some((open, close)) => SpanShape::Enclosed {
                open: delimiter(tokens, open)?,
                close: delimiter(tokens, close)?,
            },
        };
        let processor = Self {
            plan,
            normalise: Normalise {
                form: image.form,
                rescale_factor: 1.0 / 255.0,
                mean: image.mean,
                std: image.std,
            },
            alpha: image.alpha,
            pad: image.pad,
            span,
            image_token: tokens.image_token_id,
            sources: Vec::new(),
        };
        processor.normalise.check()?;
        Ok(processor)
    }

    /// Apply the processor documents beside a checkpoint, each `(file name, document)`: their
    /// values replace the layout's defaults, and every key is applied, ignored with a reason, or
    /// refused by name.
    ///
    /// # Errors
    /// An unknown key, a value the engine does not run, two documents that disagree, or a
    /// document that disagrees with `vision_config`.
    pub fn apply_documents(
        &mut self,
        documents: &[(&str, &Value)],
        vision: &Vision,
    ) -> Result<(), String> {
        let mut keys: BTreeMap<String, (Value, &str)> = BTreeMap::new();
        for (source, document) in documents {
            for (key, value) in image_keys(document, source)? {
                if WRITER_KEYS.contains(&key.as_str()) {
                    continue;
                }
                if let Some((held, first)) = keys.get(&key)
                    && held != &value
                {
                    return Err(format!(
                        "{first} states {key} = {held} and {source} states {value}"
                    ));
                }
                keys.entry(key).or_insert((value, source));
            }
            self.sources.push((*source).to_owned());
        }
        for (key, (value, source)) in &keys {
            self.apply_key(key, value, source, vision)
                .map_err(|error| format!("{source}: {key}: {error}"))?;
        }
        self.normalise
            .check()
            .map_err(|error| format!("{}: {error}", self.sources.join(" and ")))
    }

    fn apply_key(
        &mut self,
        key: &str,
        value: &Value,
        source: &str,
        vision: &Vision,
    ) -> Result<(), String> {
        let integer = || {
            value
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| format!("{value} is not a whole number"))
        };
        let truth = || {
            value
                .as_bool()
                .ok_or_else(|| format!("{value} is not a boolean"))
        };
        let triple = || -> Result<[f64; 3], String> {
            let values: Vec<f64> = value
                .as_array()
                .map(|array| array.iter().filter_map(Value::as_f64).collect())
                .unwrap_or_default();
            <[f64; 3]>::try_from(values.as_slice())
                .map_err(|_| format!("{value} is not three numbers"))
        };
        let agree = |name: &str, stated: usize, config: usize| {
            if stated == config {
                Ok(())
            } else {
                Err(format!(
                    "{source} states {name} {stated} and config.json's vision_config states {config}"
                ))
            }
        };
        match key {
            "image_mean" => self.normalise.mean = triple()?,
            "image_std" => self.normalise.std = triple()?,
            "rescale_factor" => {
                self.normalise.rescale_factor = value
                    .as_f64()
                    .ok_or_else(|| format!("{value} is not a number"))?;
            }
            "do_rescale" | "do_normalize" | "do_convert_rgb" => {
                if !truth()? {
                    return Err(
                        "false is not implemented: every kernel rescales, normalises \
                                and reads RGB"
                            .to_owned(),
                    );
                }
            }
            "do_resize" => {
                if truth()? != self.plan.resizes() {
                    return Err(format!(
                        "the layout's {} plan {} the image",
                        self.plan.name(),
                        if self.plan.resizes() {
                            "resizes"
                        } else {
                            "does not resize"
                        }
                    ));
                }
            }
            "resample" => {
                // PIL.Image.Resampling.BICUBIC; the front end's resample is bicubic only.
                if integer()? != 3 {
                    return Err(format!(
                        "resample {value} is not bicubic (3), the only resample implemented"
                    ));
                }
            }
            "patch_size" => agree("patch_size", integer()?, vision.patch_size)?,
            "merge_size" => agree("merge_size", integer()?, vision.spatial_merge)?,
            "temporal_patch_size" => {
                agree(
                    "temporal_patch_size",
                    integer()?,
                    vision.temporal_patch_size,
                )?;
            }
            "patch_expand_factor" => {
                if integer()? != 1 {
                    return Err(format!("{value} is not 1, the only factor implemented"));
                }
            }
            "size" => {
                let object = value
                    .as_object()
                    .ok_or_else(|| format!("{value} is not an object"))?;
                for (name, edge) in object {
                    let edge = edge
                        .as_u64()
                        .and_then(|edge| usize::try_from(edge).ok())
                        .ok_or_else(|| format!("size.{name} {edge} is not a whole number"))?;
                    match name.as_str() {
                        // Qwen2-VL's processor names its pixel budget by edge.
                        "shortest_edge" => self.set_pixels("min_pixels", edge, vision)?,
                        "longest_edge" => self.set_pixels("max_pixels", edge, vision)?,
                        // Inkling's processor states its cell as a size.
                        "height" | "width" => match self.plan {
                            ImagePlan::Cells { .. } if edge == self.plan.cell() => {}
                            ImagePlan::Cells { .. } => {
                                return Err(format!(
                                    "size.{name} {edge} is not the tower's cell {} (patch {} \
                                     x merge {})",
                                    self.plan.cell(),
                                    self.plan.patch(),
                                    self.plan.merge()
                                ));
                            }
                            _ => {
                                return Err(format!(
                                    "size.{name} is a fixed canvas, which the {} plan does not \
                                     run",
                                    self.plan.name()
                                ));
                            }
                        },
                        other => return Err(format!("size.{other} is not implemented")),
                    }
                }
            }
            "min_pixels" | "max_pixels" => self.set_pixels(key, integer()?, vision)?,
            "min_image_tokens" | "max_image_tokens" => {
                let tokens = integer()?;
                let ImagePlan::TokenBudget {
                    min_tokens,
                    max_tokens,
                    ..
                } = &mut self.plan
                else {
                    return Err(format!(
                        "a token budget, which the {} plan does not count",
                        self.plan.name()
                    ));
                };
                if key == "min_image_tokens" {
                    *min_tokens = tokens;
                } else {
                    *max_tokens = tokens;
                }
            }
            other => {
                return Err(format!(
                    "{other} is not a processor key this engine applies or ignores; a layout \
                     that knows the producer must state it before images are served"
                ));
            }
        }
        Ok(())
    }

    fn set_pixels(&mut self, name: &str, pixels: usize, vision: &Vision) -> Result<(), String> {
        let ImagePlan::SmartResize {
            min_pixels,
            max_pixels,
            ..
        } = &mut self.plan
        else {
            return Err(format!(
                "a pixel budget, which the {} plan does not count",
                self.plan.name()
            ));
        };
        let config = if name == "min_pixels" {
            vision.min_pixels
        } else {
            vision.max_pixels
        };
        if config > 0 && config != pixels {
            return Err(format!(
                "{name} {pixels} and config.json's vision_config {name} {config}"
            ));
        }
        if name == "min_pixels" {
            *min_pixels = pixels;
        } else {
            *max_pixels = Some(pixels);
        }
        Ok(())
    }
}

/// Keys that name the document's writer, never a fact: its class, and `auto_map`, the classes
/// a remote-code release loads it with (Qwen4's names its own processor module).
const WRITER_KEYS: [&str; 4] = [
    "processor_class",
    "image_processor_type",
    "_processor_class",
    "auto_map",
];

/// Keys a processor document carries for video, which the engine refuses (doc 11 V2).
const VIDEO_KEYS: [&str; 8] = [
    "video_processor",
    "fps",
    "max_frames",
    "min_frames",
    "num_frames",
    "do_sample_frames",
    "return_metadata",
    "video_processor_type",
];

/// The image keys of one processor document: `processor_config.json`'s `image_processor` object
/// and its top-level keys, or `preprocessor_config.json`'s flat keys. Video keys and the
/// placeholder spelling are dropped here, each with its reason.
fn image_keys(document: &Value, source: &str) -> Result<Vec<(String, Value)>, String> {
    let object = document
        .as_object()
        .ok_or_else(|| format!("{source} is not a JSON object"))?;
    let mut keys = Vec::new();
    for (key, value) in object {
        match key.as_str() {
            "image_processor" => {
                let nested = value
                    .as_object()
                    .ok_or_else(|| format!("{source}: image_processor is not an object"))?;
                keys.extend(
                    nested
                        .iter()
                        .map(|(key, value)| (key.clone(), value.clone())),
                );
            }
            // The tokenizer gives its id (Architecture::apply_sibling_image_token).
            "image_token" => {}
            // Video is refused before a request reaches the processor (doc 11 V2).
            key if VIDEO_KEYS.contains(&key) => {}
            _ => keys.push((key.clone(), value.clone())),
        }
    }
    Ok(keys)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vision(patch: usize, merge: usize) -> Vision {
        let architecture = crate::Architecture::from_json(
            &std::fs::read_to_string(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../models/configs/qwen4_35b_a3b_fp8.hf.json"),
            )
            .expect("the Qwen4 fixture"),
        )
        .expect("the Qwen4 fixture parses");
        let mut vision = architecture.vision.expect("a tower");
        vision.patch_size = patch;
        vision.spatial_merge = merge;
        vision
    }

    fn qwen() -> ImageProcessor {
        ImageProcessor {
            plan: ImagePlan::SmartResize {
                patch: 16,
                merge: 2,
                min_pixels: 65_536,
                max_pixels: None,
            },
            normalise: Normalise {
                form: NormaliseForm::Fused,
                rescale_factor: 1.0 / 255.0,
                mean: [0.5; 3],
                std: [0.5; 3],
            },
            alpha: Alpha::Drop,
            pad: Pad {
                fill: PadFill::Byte(0),
                placement: Placement::None,
            },
            span: SpanShape::Enclosed {
                open: Delimiter::Id(1),
                close: Delimiter::Id(2),
            },
            image_token: Some(3),
            sources: Vec::new(),
        }
    }

    fn json(text: &str) -> Value {
        serde_json::from_str(text).expect("JSON")
    }

    const FLAT: &str = r#"{"size": {"longest_edge": 16777216, "shortest_edge": 65536},
        "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
        "processor_class": "Qwen3VLProcessor", "image_processor_type": "Qwen2VLImageProcessorFast"}"#;

    #[test]
    fn a_flat_preprocessor_config_resolves() {
        let mut processor = qwen();
        processor
            .apply_documents(&[("preprocessor_config.json", &json(FLAT))], &vision(16, 2))
            .expect("the released document applies");
        assert_eq!(
            processor.plan,
            ImagePlan::SmartResize {
                patch: 16,
                merge: 2,
                min_pixels: 65_536,
                max_pixels: Some(16_777_216)
            }
        );
        assert_eq!(processor.normalise.mean, [0.5; 3]);
        assert_eq!(processor.sources, ["preprocessor_config.json"]);
    }

    /// Qwen4's released document names its remote-code processor in `auto_map`: a writer, applied
    /// as the same document without it.
    #[test]
    fn an_auto_map_names_the_writer() {
        let mut mapped = json(FLAT);
        mapped["auto_map"] = json(r#"{"AutoProcessor": "processing_qwen4.Qwen4VLProcessor"}"#);
        let mut with_map = qwen();
        with_map
            .apply_documents(&[("preprocessor_config.json", &mapped)], &vision(16, 2))
            .expect("auto_map is the writer's");
        let mut flat = qwen();
        flat.apply_documents(&[("preprocessor_config.json", &json(FLAT))], &vision(16, 2))
            .expect("flat");
        assert_eq!(with_map.plan, flat.plan);
        assert_eq!(with_map.normalise, flat.normalise);
    }

    #[test]
    fn a_nested_processor_config_resolves() {
        let nested = json(&format!(
            r#"{{"image_processor": {FLAT}, "processor_class": "Qwen3VLProcessor",
                "video_processor": {{"fps": 2}}}}"#
        ));
        let mut flat = qwen();
        flat.apply_documents(&[("preprocessor_config.json", &json(FLAT))], &vision(16, 2))
            .expect("flat");
        let mut both = qwen();
        both.apply_documents(
            &[
                ("preprocessor_config.json", &json(FLAT)),
                ("processor_config.json", &nested),
            ],
            &vision(16, 2),
        )
        .expect("the two documents agree");
        assert_eq!(flat.plan, both.plan);
        assert_eq!(flat.normalise, both.normalise);
    }

    #[test]
    fn two_documents_that_disagree_are_refused_naming_both() {
        let other = json(r#"{"image_processor": {"patch_size": 14}}"#);
        let error = qwen()
            .apply_documents(
                &[
                    ("preprocessor_config.json", &json(FLAT)),
                    ("processor_config.json", &other),
                ],
                &vision(16, 2),
            )
            .expect_err("a disagreement");
        assert!(
            error.contains("preprocessor_config.json") && error.contains("processor_config.json"),
            "{error}"
        );
    }

    #[test]
    fn an_unknown_processor_key_is_refused_by_name() {
        let error = qwen()
            .apply_documents(
                &[("preprocessor_config.json", &json(r#"{"crop_pct": 0.9}"#))],
                &vision(16, 2),
            )
            .expect_err("an unknown key");
        assert!(error.contains("crop_pct"), "{error}");
    }

    #[test]
    fn a_disagreeing_processor_and_config_are_refused() {
        let error = qwen()
            .apply_documents(&[("preprocessor_config.json", &json(FLAT))], &vision(14, 2))
            .expect_err("patch 16 against 14");
        assert!(
            error.contains("preprocessor_config.json") && error.contains("vision_config"),
            "{error}"
        );
    }

    #[test]
    fn a_non_bicubic_resample_is_refused() {
        let error = qwen()
            .apply_documents(
                &[("processor_config.json", &json(r#"{"resample": 2}"#))],
                &vision(16, 2),
            )
            .expect_err("bilinear");
        assert!(error.contains("bicubic"), "{error}");
    }

    #[test]
    fn video_keys_are_ignored_with_a_reason() {
        let mut processor = qwen();
        processor
            .apply_documents(
                &[(
                    "processor_config.json",
                    &json(r#"{"video_processor": {"max_frames": 768}, "fps": 2, "image_token": "<x>"}"#),
                )],
                &vision(16, 2),
            )
            .expect("video and the placeholder spelling are not image facts");
        assert_eq!(processor.plan, qwen().plan);
    }

    #[test]
    fn a_fused_form_with_another_mean_is_refused() {
        let error = qwen()
            .apply_documents(
                &[(
                    "processor_config.json",
                    &json(r#"{"image_mean": [0.48145466, 0.4578275, 0.40821073]}"#),
                )],
                &vision(16, 2),
            )
            .expect_err("CLIP mean under the fused form");
        assert!(error.contains("fused"), "{error}");
    }

    /// Every shipped layout's table holds the values the patch kernels computed before they read
    /// one (opt_vision_sm121.cu before doc 11 V1e, its literals copied here), for every byte and
    /// channel: the table moves the arithmetic to the host without moving a bit. The pad is the
    /// fill normalised; a kernel past the edge of a resized or host-padded canvas never reads it,
    /// and Inkling's is its processor's -1 sample normalised, as its kernel wrote.
    #[test]
    #[allow(
        clippy::excessive_precision,
        reason = "the kernel's literals, as it wrote them"
    )]
    fn every_layouts_table_holds_the_kernels_values() {
        let bits = sparkflash_weights::quant::f32_to_bf16_bits;
        let divide = |v: f32| (v / 255.0 - 0.5) / 0.5;
        let clip = |v: f32, c: usize| {
            let mean = [0.481_454_66_f32, 0.457_827_5, 0.408_210_73];
            let std = [0.268_629_54_f32, 0.261_302_6, 0.275_777_1];
            (v * 0.003_921_568_627_450_98_f32 - mean[c]) / std[c]
        };
        let centred = |v: f32| (v - 127.5) / 127.5;
        for (name, text) in [
            (
                "deepseek-v41.toml",
                include_str!("../../../models/layouts/deepseek-v41.toml"),
            ),
            (
                "glm5-next.toml",
                include_str!("../../../models/layouts/glm5-next.toml"),
            ),
            (
                "qwen36.toml",
                include_str!("../../../models/layouts/qwen36.toml"),
            ),
            (
                "qwen38.toml",
                include_str!("../../../models/layouts/qwen38.toml"),
            ),
            (
                "qwen38-fp8.toml",
                include_str!("../../../models/layouts/qwen38-fp8.toml"),
            ),
            (
                "qwen4-moe-fp8.toml",
                include_str!("../../../models/layouts/qwen4-moe-fp8.toml"),
            ),
            (
                "inkling2.toml",
                include_str!("../../../models/layouts/inkling2.toml"),
            ),
        ] {
            let layout = crate::layout::Layout::parse(name, text).expect("a shipped layout");
            let image = layout
                .image
                .expect("every shipped vision layout states [image]");
            let normalise = Normalise {
                form: image.form,
                rescale_factor: 1.0 / 255.0,
                mean: image.mean,
                std: image.std,
            };
            normalise.check().expect("a shipped normalisation");
            let table = SampleTable::new(&normalise, image.pad.fill);
            let kernel = |v: f32, c: usize| match image.form {
                NormaliseForm::Divide => divide(v),
                NormaliseForm::Multiply => clip(v, c),
                NormaliseForm::Fused => centred(v),
            };
            for c in 0..3 {
                for b in 0..=u8::MAX {
                    assert_eq!(
                        table.sample(b, c),
                        bits(kernel(f32::from(b), c)),
                        "{name} {c} {b}"
                    );
                }
            }
            let pad = match (image.pad.fill, image.pad.placement) {
                (PadFill::Sample(sample), _) => {
                    assert_eq!(table.pad(0), bits(centred(-1.0)), "{name}");
                    sample
                }
                (PadFill::Byte(byte), _) => f32::from(byte),
            };
            assert!(
                (0..3).all(|c| table.pad(c) == bits(kernel(pad, c))),
                "{name}"
            );
            assert_eq!(table.bytes().len(), 2 * SAMPLE_TABLE_LEN);
        }
    }

    #[test]
    fn the_forms_compute_the_kernels_values() {
        let mut normalise = qwen().normalise;
        assert_eq!(normalise.sample(255, 0), 1.0);
        assert_eq!(normalise.sample(0, 2), -1.0);
        normalise.form = NormaliseForm::Divide;
        assert_eq!(normalise.sample(0, 1), -1.0);
        normalise.form = NormaliseForm::Multiply;
        normalise.mean = [0.481_454_66, 0.457_827_5, 0.408_210_73];
        normalise.std = [0.268_629_54, 0.261_302_6, 0.275_777_1];
        // opt_vision_sm121.cu's literal.
        // 1/255 to the f32 nearest it: the shortest decimal that round-trips to 0x3B808081.
        let want = (255.0_f32 * 0.003_921_569 - 0.481_454_66) / 0.268_629_54;
        assert_eq!(normalise.sample(255, 0), want);
    }
}
