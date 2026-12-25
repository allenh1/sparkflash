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

//! The vision tower's geometry, described once.
//!
//! Two arms carry a ViT in their checkpoint and each described it in its own crate: Qwen3.8-Flash-
//! Next's `VisionTowerConfig` (depth 27, width 1,152, heads 16, MLP 4,304, merger 2,560, patch 16,
//! temporal 2, merge 2, 2,304 positions, RoPE 10,000) and GLM-5.3-Flash's `VisionConfig` (24,
//! 1,024, 16, 4,096, 4,096, patch 14, temporal 2, merge 2). They are the same description with
//! different numbers, which is the shape the named-parts rule ([D69](../../../docs/DECISIONS.md): a model is a config plus named parts) says belongs in this
//! crate: a part's geometry is data, and the arm that uses it maps its own configuration onto it.
//!
//! Nothing here runs a tower. The device kernels are one shared image
//! (`kernels/opt_vision_sm121.cu`) and the orchestration is the tower's next part to lift; this type is
//! what both will read, so a tower's shape cannot differ between the arm that loads it and the
//! kernel sequence that runs it.
//!
//!

use crate::config::ConfigError;

/// One ViT's geometry, as both released checkpoints describe theirs.
///
/// A field an arm's configuration does not carry keeps the value here, which is why the two arms
/// can share the type without either losing information: GLM-5.3-Flash names no position grid or
/// RoPE base, and Qwen3.8-Flash-Next names no merger width, so each leaves the other's field at
/// its declared default.
/// The normalization a vision block applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionNorm {
    /// RMSNorm: one learned scale, no bias.
    Rms,
    /// LayerNorm: a learned scale and bias.
    Layer,
}

impl VisionNorm {
    /// The stable name the scan prints.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Rms => "rms_norm",
            Self::Layer => "layer_norm",
        }
    }

    /// The encoding the plan carries.
    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            Self::Rms => 1,
            Self::Layer => 2,
        }
    }
}

/// The gated or ordinary activation of a vision block or merger.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionActivation {
    /// SwiGLU: SiLU on the gate times the up projection.
    SwiGlu,
    /// The erf GELU used by the CLIP-style towers.
    GeluErf,
    /// The tanh-approximate GELU Qwen's tower names.
    GeluTanh,
}

impl VisionActivation {
    /// The stable name the scan prints.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::SwiGlu => "swiglu",
            Self::GeluErf => "gelu_erf",
            Self::GeluTanh => "gelu_tanh",
        }
    }

    /// The encoding a [crate::stack::PartInstance]'s geometry carries.
    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            Self::SwiGlu => 1,
            Self::GeluErf => 2,
            Self::GeluTanh => 3,
        }
    }

    /// The activation a code names, if any.
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::SwiGlu),
            2 => Some(Self::GeluErf),
            3 => Some(Self::GeluTanh),
            _ => None,
        }
    }
}

/// How a vision tower positions its patches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionPosition {
    /// 2D rotary, with no learned grid.
    Rotary,
    /// A learned square grid, with no rotary.
    LearnedGrid,
    /// A learned grid and 2D rotary together.
    RotaryAndGrid,
    /// The checkpoint states neither.
    None,
}

impl VisionPosition {
    /// The stable name the scan prints.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Rotary => "2d_rotary",
            Self::LearnedGrid => "learned_grid",
            Self::RotaryAndGrid => "2d_rotary+learned_grid",
            Self::None => "none",
        }
    }

    /// The encoding the plan carries.
    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Rotary => 1,
            Self::LearnedGrid => 2,
            Self::RotaryAndGrid => 3,
        }
    }

    /// The position scheme a code names, if any.
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::None),
            1 => Some(Self::Rotary),
            2 => Some(Self::LearnedGrid),
            3 => Some(Self::RotaryAndGrid),
            _ => None,
        }
    }

    /// Whether the scheme has a learned grid.
    #[must_use]
    pub const fn has_grid(self) -> bool {
        matches!(self, Self::LearnedGrid | Self::RotaryAndGrid)
    }

    /// Whether the scheme has a rotary.
    #[must_use]
    pub const fn has_rotary(self) -> bool {
        matches!(self, Self::Rotary | Self::RotaryAndGrid)
    }
}

/// One arithmetic fact the config and the index both leave unstated.
///
/// The stack still names the component, but the scan must not resolve it: the kernel's
/// arithmetic depends on this fact, and a catalogue entry that happens to share the default
/// would make an unproven tower look proven. Each fact names the part it belongs to and the
/// declaration that would settle it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionFact {
    /// The block norm kind (RMSNorm or LayerNorm).
    Norm,
    /// The block norm epsilon.
    NormEpsilon,
    /// Whether the attention projections carry a bias.
    AttentionBias,
    /// Whether queries and keys take a per-head norm.
    QkNorm,
    /// The block MLP activation.
    Activation,
    /// The position scheme.
    Position,
    /// The downsample or unfold before the merger.
    Downsample,
    /// The merger's activation.
    MergerActivation,
    /// Whether the merger applies a final norm.
    MergerFinalNorm,
}

impl VisionFact {
    /// The part this fact sizes.
    #[must_use]
    pub const fn part(self) -> crate::Part {
        match self {
            Self::Norm | Self::NormEpsilon => crate::Part::VisionNorm,
            Self::AttentionBias | Self::QkNorm => crate::Part::VisionAttention,
            Self::Activation => crate::Part::VisionMlp,
            Self::Position => crate::Part::VisionPosition,
            Self::Downsample | Self::MergerActivation | Self::MergerFinalNorm => {
                crate::Part::VisionMerger
            }
        }
    }

    /// What the checkpoint has not stated.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Norm => "the block norm kind",
            Self::NormEpsilon => "the block norm epsilon",
            Self::AttentionBias => "whether the attention projections carry a bias",
            Self::QkNorm => "whether queries and keys take a per-head norm",
            Self::Activation => "the block MLP activation",
            Self::Position => "the position scheme",
            Self::Downsample => "the downsample or unfold before the merger",
            Self::MergerActivation => "the merger activation",
            Self::MergerFinalNorm => "whether the merger applies a final norm",
        }
    }

    /// What would settle the fact.
    #[must_use]
    pub const fn fix(self) -> &'static str {
        "state the field in vision_config, supply the tensor index so its names can prove it, \
         or add the stack part fact to a layout under models/layouts/ (or \
         ~/.cache/sparkflash/layouts/)"
    }
}

/// How a vision tower folds a merge cell before the merger.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionDownsample {
    /// No downsample: the merger reads the block rows directly.
    None,
    /// The shared 3x3 (or NxN) unfold kernel.
    Unfold(usize),
    /// A reshape of a merge cell, with no kernel of its own.
    Merge(usize),
    /// A learned convolution over the merge cell.
    Conv(usize),
}

impl VisionDownsample {
    /// The factor per side.
    #[must_use]
    pub const fn factor(self) -> usize {
        match self {
            Self::None => 1,
            Self::Unfold(factor) | Self::Merge(factor) | Self::Conv(factor) => factor,
        }
    }

    /// The stable name the scan prints.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Unfold(_) => "unfold",
            Self::Merge(_) => "merge",
            Self::Conv(_) => "conv",
        }
    }

    /// The encoding the plan carries.
    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Unfold(_) => 1,
            Self::Merge(_) => 2,
            Self::Conv(_) => 3,
        }
    }

    /// The downsampling a code names, if any.
    #[must_use]
    pub const fn from_code(code: u8, factor: usize) -> Option<Self> {
        match code {
            0 => Some(Self::None),
            1 => Some(Self::Unfold(factor)),
            2 => Some(Self::Merge(factor)),
            3 => Some(Self::Conv(factor)),
            _ => None,
        }
    }
}

/// One vision tower as a stack of parts: geometry plus the components the config and index state.
///
/// This is the description piece the scan resolves. [VisionGeometry] stays the compact shape
/// summary the arms already consume; this type adds the components a config may leave implicit
/// (norm kind and epsilon, activation and clamp, attention bias, query/key norms, position scheme,
/// downsample and merger) and the place the tensor index fills them when it is supplied.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionTowerSpec {
    /// The tower's geometric summary.
    pub geometry: VisionGeometry,
    /// The block norm kind.
    pub norm: VisionNorm,
    /// The block norm epsilon.
    pub norm_epsilon: f64,
    /// Whether the qkv and output projections carry a bias.
    pub attention_bias: bool,
    /// Whether queries and keys take a per-head norm.
    pub qk_norm: bool,
    /// The block MLP activation.
    pub activation: VisionActivation,
    /// The frames one stored patch projection embeds, when the tensor index states it.
    ///
    /// A config's `temporal_patch_size` is the processor's frame count; a tower may fold the
    /// second frame into the stored weight (Inkling's does). The index's patch-projection input
    /// width is the only proof of which one the kernel will see.
    pub patch_temporal: Option<usize>,
    /// The softcap on the block MLP's gate and up projections, when one is declared.
    pub activation_clamp: Option<f64>,
    /// The position scheme.
    pub position: VisionPosition,
    /// The rotary base, when the scheme has rotary.
    pub rope_theta: f64,
    /// The downsample or unfold before the merger.
    pub downsample: VisionDownsample,
    /// The merger MLP's width, or zero when the merger has no hidden layer.
    pub merger_intermediate: usize,
    /// The merger's activation.
    pub merger_activation: VisionActivation,
    /// Whether the merger applies a final norm after its projection.
    pub merger_final_norm: bool,
    /// The facts neither the config nor the index stated. A component carrying one is not
    /// resolvable, even when the default below happens to match a catalogue entry.
    pub unstated: Vec<VisionFact>,
}

impl VisionTowerSpec {
    /// The structural spec of a tower the architecture parser already read.
    #[must_use]
    pub fn from_vision(vision: &crate::architecture::Vision) -> Self {
        let geometry = VisionGeometry::from_vision(vision);
        let mut unstated = Vec::new();
        if vision.norm.is_none() {
            unstated.push(VisionFact::Norm);
        }
        if vision.norm_epsilon.is_none() {
            unstated.push(VisionFact::NormEpsilon);
        }
        if vision.attention_bias.is_none() {
            unstated.push(VisionFact::AttentionBias);
        }
        if vision.qk_norm.is_none() {
            unstated.push(VisionFact::QkNorm);
        }
        if vision.activation.is_none() {
            unstated.push(VisionFact::Activation);
        }
        if vision.position.is_none() {
            unstated.push(VisionFact::Position);
        }
        if vision.downsample.is_none() {
            unstated.push(VisionFact::Downsample);
        }
        if vision.merger_activation.is_none() {
            unstated.push(VisionFact::MergerActivation);
        }
        if vision.merger_final_norm.is_none() {
            unstated.push(VisionFact::MergerFinalNorm);
        }
        let norm = vision.norm.unwrap_or(VisionNorm::Rms);
        let activation = vision.activation.unwrap_or(match norm {
            VisionNorm::Rms => VisionActivation::SwiGlu,
            VisionNorm::Layer => VisionActivation::GeluErf,
        });
        let position = vision
            .position
            .unwrap_or(if geometry.num_position_embeddings > 0 {
                VisionPosition::RotaryAndGrid
            } else {
                VisionPosition::Rotary
            });
        let rope_theta = geometry.rope_theta;
        let downsample = vision.downsample.unwrap_or(VisionDownsample::None);
        let merger_intermediate = if vision.merger_intermediate > 0 {
            vision.merger_intermediate
        } else {
            match downsample {
                VisionDownsample::Unfold(_) => geometry.out_hidden_size,
                VisionDownsample::Merge(_) => geometry
                    .hidden_size
                    .saturating_mul(downsample.factor())
                    .saturating_mul(downsample.factor()),
                VisionDownsample::None | VisionDownsample::Conv(_) => 0,
            }
        };
        Self {
            geometry,
            norm,
            norm_epsilon: vision.norm_epsilon.unwrap_or(1e-6),
            attention_bias: vision.attention_bias.unwrap_or(true),
            qk_norm: vision.qk_norm.unwrap_or(false),
            activation,
            activation_clamp: vision.activation_clamp,
            patch_temporal: vision.patch_temporal,
            position,
            rope_theta,
            downsample,
            merger_intermediate,
            // A plain merger does not inherit the block's activation: Qwen's block is
            // tanh-GELU while its merger is erf-GELU. The CLIP-family default is the erf body;
            // a gated merger is proved by its tensor names in the architecture reader.
            merger_activation: vision
                .merger_activation
                .unwrap_or(VisionActivation::GeluErf),
            merger_final_norm: vision.merger_final_norm.unwrap_or(false),
            unstated,
        }
    }

    /// The arithmetic facts neither the config nor the index stated.
    #[must_use]
    pub fn unstated(&self) -> &[VisionFact] {
        &self.unstated
    }

    /// The features one patch contributes to the patch projection.
    ///
    /// A tower whose processor stacks a temporal pair states the pair in the stored weight; a
    /// tower whose patchify kernel takes one frame (Inkling's) states the single-frame width even
    /// though its config names a temporal pair, because the second frame is a duplicate the kernel
    /// never sees.
    #[must_use]
    pub fn patch_features(&self) -> usize {
        self.geometry
            .in_channels
            .saturating_mul(self.patch_temporal_size())
            .saturating_mul(self.geometry.patch_size)
            .saturating_mul(self.geometry.patch_size)
    }

    /// The frames one patch projection embeds.
    ///
    /// The stored weight decides when the index proved its input width; otherwise the config's
    /// processor frame count is the only statement. A merger and a position grid say nothing
    /// about the patch kernel, so they are not evidence either way.
    #[must_use]
    pub fn patch_temporal_size(&self) -> usize {
        self.patch_temporal
            .unwrap_or_else(|| self.geometry.temporal_patch_size.max(1))
    }

    /// The width a merge cell contributes before the merger.
    #[must_use]
    pub fn merged_width(&self) -> usize {
        self.geometry
            .hidden_size
            .saturating_mul(self.downsample.factor())
            .saturating_mul(self.downsample.factor())
    }
}

/// One ViT's geometry, as both released checkpoints describe theirs.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionGeometry {
    /// Transformer blocks.
    pub depth: usize,
    /// Block width.
    pub hidden_size: usize,
    /// Attention heads.
    pub num_heads: usize,
    /// Block MLP width.
    pub intermediate_size: usize,
    /// The width the merger hands the language model.
    pub out_hidden_size: usize,
    /// The merger MLP's width.
    pub projection_intermediate_size: usize,
    /// Image channels (3 for every release here).
    pub in_channels: usize,
    /// Patch side in pixels.
    pub patch_size: usize,
    /// Frames one patch covers; a still image duplicates its frame.
    pub temporal_patch_size: usize,
    /// Spatial merge factor before the merger.
    pub spatial_merge_size: usize,
    /// Learned position-grid entries (a square grid), or 0 when the tower uses RoPE only.
    pub num_position_embeddings: usize,
    /// Axial RoPE base.
    pub rope_theta: f64,
    /// The smallest image the tower plans, in pixels.
    pub min_pixels: usize,
    /// The largest image the tower plans, in pixels.
    pub max_pixels: usize,
}

impl VisionGeometry {
    /// Parse a `vision_config` structurally, without matching the producer's `model_type`.
    ///
    /// A new tower composed of the same parts names the same structural keys; matching a literal
    /// `model_type` string forced a new arm for every release. Only the numbers are read here.
    ///
    /// # Errors
    /// A key that is present but not a non-negative number, or a missing `patch_size` (a
    /// merge cell of zero would plan every image as empty). `out_hidden_size` defaults to the
    /// language model's width (`language_hidden`), because a tower that names no merger output
    /// hands the language model its own width rather than the tower's block width.
    /// `spatial_merge_size` falls back to `downsample_ratio`, then to 1.
    pub fn from_value(
        config: &serde_json::Value,
        language_hidden: usize,
    ) -> Result<Self, ConfigError> {
        let number = |name: &str| -> Result<Option<usize>, ConfigError> {
            match crate::coverage::read_key(config, name) {
                None | Some(serde_json::Value::Null) => Ok(None),
                Some(value) => value
                    .as_u64()
                    .and_then(|value| usize::try_from(value).ok())
                    .map(Some)
                    .ok_or_else(|| {
                        ConfigError::Invalid(format!("vision_config.{name} is not an integer"))
                    }),
            }
        };
        let float = |name: &str| -> Result<Option<f64>, ConfigError> {
            match crate::coverage::read_key(config, name) {
                None | Some(serde_json::Value::Null) => Ok(None),
                Some(value) => value.as_f64().map(Some).ok_or_else(|| {
                    ConfigError::Invalid(format!("vision_config.{name} is not a number"))
                }),
            }
        };
        let depth = number("num_hidden_layers")?
            .or(number("depth")?)
            .ok_or_else(|| ConfigError::Invalid("vision_config names no depth".to_owned()))?;
        let hidden_size = number("hidden_size")?
            .ok_or_else(|| ConfigError::Invalid("vision_config names no hidden_size".to_owned()))?;
        let num_heads = number("num_attention_heads")?
            .or(number("num_heads")?)
            .ok_or_else(|| {
                ConfigError::Invalid("vision_config names no attention heads".to_owned())
            })?;
        let intermediate_size = match number("intermediate_size")? {
            Some(width) => width,
            None => {
                // Transformers vision configs in the CLIP family name an MLP ratio instead of
                // an explicit width. Inkling's tower is one of them.
                let ratio = float("mlp_ratio")?.unwrap_or(0.0);
                if ratio <= 0.0 {
                    return Err(ConfigError::Invalid(
                        "vision_config names no intermediate_size".to_owned(),
                    ));
                }
                ((hidden_size as f64 * ratio).round() as usize).max(1)
            }
        };
        Ok(Self {
            depth,
            hidden_size,
            num_heads,
            intermediate_size,
            // The merger hands the language model its own width; a tower that does not name one
            // hands it the language width, not its own block width.
            out_hidden_size: number("out_hidden_size")?.unwrap_or(language_hidden),
            projection_intermediate_size: number("projection_intermediate_size")?
                .or(number("projection_hidden_dim")?)
                .unwrap_or(0),
            in_channels: number("in_channels")?.unwrap_or(3),
            // A patch side is geometry, not a default: a missing value would make the merge cell
            // zero and every planned image empty. An arm that carries a default states it.
            patch_size: number("patch_size")?
                .or(number("native_patch_size")?)
                .ok_or_else(|| {
                    ConfigError::Invalid("vision_config names no patch_size".to_owned())
                })?,
            temporal_patch_size: number("temporal_patch_size")?.unwrap_or(1),
            // DeepSeek names the same factor `downsample_ratio`; Inkling names it
            // `adapter_merge_size`.
            spatial_merge_size: number("spatial_merge_size")?
                .or(number("downsample_ratio")?)
                .or(number("adapter_merge_size")?)
                .unwrap_or(1),
            num_position_embeddings: match number("num_position_embeddings")? {
                Some(entries) => entries,
                None => number("posemb_grid_size")?
                    .map(|side| side.saturating_mul(side))
                    .unwrap_or(0),
            },
            rope_theta: float("rope_theta")?.unwrap_or(10_000.0),
            min_pixels: number("min_pixels")?.unwrap_or(0),
            max_pixels: number("max_pixels")?.unwrap_or(0),
        })
    }

    /// The same geometry from the architecture parser's `Vision` summary.
    #[must_use]
    pub fn from_vision(vision: &crate::architecture::Vision) -> Self {
        Self {
            depth: vision.depth,
            hidden_size: vision.hidden_size,
            num_heads: vision.heads,
            intermediate_size: vision.intermediate,
            out_hidden_size: vision.out_hidden_size,
            projection_intermediate_size: vision.projection_intermediate,
            in_channels: vision.in_channels,
            patch_size: vision.patch_size,
            temporal_patch_size: vision.temporal_patch_size,
            spatial_merge_size: vision.spatial_merge,
            num_position_embeddings: vision.num_position_embeddings,
            rope_theta: vision.rope_theta,
            min_pixels: vision.min_pixels,
            max_pixels: vision.max_pixels,
        }
    }

    /// The width of one attention head.
    ///
    /// # Panics
    /// Never: a geometry whose head count is zero is refused by [Self::validate] before any
    /// arithmetic reads it, and this method is only reached through one.
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.hidden_size.checked_div(self.num_heads).unwrap_or(0)
    }

    /// The elements one patch contributes before the first projection.
    #[must_use]
    pub fn patch_dim(&self) -> usize {
        self.in_channels
            .saturating_mul(self.temporal_patch_size)
            .saturating_mul(self.patch_size)
            .saturating_mul(self.patch_size)
    }

    /// The side of the learned position grid, when the tower has one.
    ///
    /// # Panics
    /// Never: [Self::validate] refuses a grid that is not a perfect square.
    #[must_use]
    pub fn position_side(&self) -> usize {
        (self.num_position_embeddings as f64).sqrt() as usize
    }

    /// The merged rows one grid of `rows` by `cols` patches becomes.
    #[must_use]
    pub fn merged_rows(&self, rows: usize, cols: usize) -> usize {
        (rows / self.spatial_merge_size) * (cols / self.spatial_merge_size)
    }

    /// Refuses a geometry the kernels cannot run.
    ///
    /// # Errors
    /// A zero in any dimension the kernels divide by, a width that is not a multiple of its head
    /// count, a position grid that is not a perfect square, or a pixel window that is inverted.
    pub fn validate(&self) -> Result<(), ConfigError> {
        for (name, value) in [
            ("depth", self.depth),
            ("hidden_size", self.hidden_size),
            ("num_heads", self.num_heads),
            ("intermediate_size", self.intermediate_size),
            ("out_hidden_size", self.out_hidden_size),
            ("in_channels", self.in_channels),
            ("patch_size", self.patch_size),
            ("temporal_patch_size", self.temporal_patch_size),
            ("spatial_merge_size", self.spatial_merge_size),
        ] {
            if value == 0 {
                return Err(ConfigError::Invalid(format!(
                    "the vision tower's {name} is zero"
                )));
            }
        }
        if !self.hidden_size.is_multiple_of(self.num_heads) {
            return Err(ConfigError::Invalid(format!(
                "the vision tower's width {} is not a multiple of its {} heads",
                self.hidden_size, self.num_heads
            )));
        }
        let side = self.position_side();
        if self.num_position_embeddings > 0
            && side.checked_mul(side) != Some(self.num_position_embeddings)
        {
            return Err(ConfigError::Invalid(format!(
                "the vision tower's {} position embeddings are not a square grid",
                self.num_position_embeddings
            )));
        }
        // A zero maximum is "the arm's own cap", not an inverted window.
        if self.max_pixels > 0 && self.min_pixels > self.max_pixels {
            return Err(ConfigError::Invalid(format!(
                "the vision tower's pixel window is inverted: {} is above {}",
                self.min_pixels, self.max_pixels
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen3.8-Flash-Next's released tower.
    fn qwen() -> VisionGeometry {
        VisionGeometry {
            depth: 27,
            hidden_size: 1152,
            num_heads: 16,
            intermediate_size: 4304,
            out_hidden_size: 2560,
            projection_intermediate_size: 0,
            in_channels: 3,
            patch_size: 16,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            num_position_embeddings: 2304,
            rope_theta: 10_000.0,
            min_pixels: 65_536,
            max_pixels: 16_777_216,
        }
    }

    /// GLM-5.3-Flash's released tower, whose configuration carries no position grid.
    fn glm() -> VisionGeometry {
        VisionGeometry {
            depth: 24,
            hidden_size: 1024,
            num_heads: 16,
            intermediate_size: 4096,
            out_hidden_size: 4096,
            projection_intermediate_size: 10_240,
            in_channels: 3,
            patch_size: 14,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            num_position_embeddings: 0,
            rope_theta: 10_000.0,
            min_pixels: 0,
            max_pixels: 0,
        }
    }

    #[test]
    fn both_released_towers_validate() {
        qwen().validate().expect("the Qwen tower");
        glm().validate().expect("the GLM tower");
    }

    #[test]
    fn the_derived_dimensions_match_their_documented_values() {
        assert_eq!(qwen().head_dim(), 72);
        assert_eq!(glm().head_dim(), 64);
        assert_eq!(qwen().patch_dim(), 3 * 2 * 16 * 16);
        assert_eq!(glm().patch_dim(), 3 * 2 * 14 * 14);
        assert_eq!(qwen().position_side(), 48);
        assert_eq!(glm().position_side(), 0, "no learned grid");
        // A 28 x 28 patch grid merges to 14 x 14 at merge 2.
        assert_eq!(qwen().merged_rows(28, 28), 196);
        assert_eq!(glm().merged_rows(28, 28), 196);
    }

    #[test]
    fn a_geometry_the_kernels_cannot_run_is_refused_by_name() {
        let mut broken = qwen();
        broken.num_heads = 0;
        assert!(
            broken
                .validate()
                .unwrap_err()
                .to_string()
                .contains("num_heads")
        );
        let mut raggedly = qwen();
        raggedly.hidden_size = 1150;
        assert!(
            raggedly
                .validate()
                .unwrap_err()
                .to_string()
                .contains("multiple")
        );
        let mut grid = qwen();
        grid.num_position_embeddings = 2305;
        assert!(grid.validate().unwrap_err().to_string().contains("square"));
        let mut window = glm();
        window.min_pixels = 9;
        window.max_pixels = 8;
        assert!(
            window
                .validate()
                .unwrap_err()
                .to_string()
                .contains("inverted")
        );
    }
}
