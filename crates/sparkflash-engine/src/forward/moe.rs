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

//! The MoE block: the router, the routed experts and the shared expert.
//!
//! `docs/engine/01-forward-order.md` section 3.6 is the specification. `MoE.forward`
//! (model.py:889-904) flattens the chunk to `[n, d]`, routes every position, accumulates each local
//! expert's contribution in ascending expert index, adds the shared expert, and returns. `Gate.forward`
//! (model.py:809-827) and `Expert.forward` (model.py:841-851) say what those pieces are:
//!
//! - `scores = linear(x, gate.weight) / gate_temp`, then `sqrtsoftplus`, `softmax` or `sigmoid`;
//! - the noaux bias is added **only for selection**: `indices = (scores + bias).topk(topk)`, and the
//!   weights come from the *unbiased* scores (model.py:821-823);
//! - `weights /= (sum + 1e-20)` when `norm_topk_prob` and `topk > 1`, then `weights *= route_scale`
//!   (model.py:824-826);
//! - an expert is `silu(clamp(w1 x)) * clamp(w3 x)` scaled by its routing weight and pushed through
//!   `w2` (model.py:845-847).
//!
//! Two details of that order are load bearing and are what the tests pin. First, the *selection*
//! bias never enters the weights, so an expert can be chosen by the bias and still be weighted by
//! its plain score. Second, the accumulation runs over experts in ascending index order, per token,
//! which is the order the reference's bincount loop accumulates in and therefore the order these
//! fp32 sums round in (model.py:895-900; specification section 3.6).
//!
//! Routing counts come from [crate::config::ModelConfig::moe_config], so `layers.{{i}}` reads the
//! backbone's 384/6 and `mtp.{{N}}` the DSpark stage's 128/3 (model.py:142-149). The image-span bias
//! `gate.bias_vl` is used only when a caller passes it: [route] takes it as an argument and
//! [moe_forward] never supplies one, because this reference path is text-only - the same reason the
//! released `DSparkBlock.forward` passes no image mask at all (model.py:1126).
//!
//! This is an `f32` reference over decoded weights: no quantised kernel runs here, so the FP8
//! activation quantisation that section 6 point 2 gives every expert GEMM is not reproduced. Each
//! weight is read through [crate::linalg::decode_by_name] under the CALLER's element limit - the
//! `limit` argument of [moe_forward], which is [crate::forward::InferenceEngine]'s bound on any
//! single tensor a pass materialises - and dropped when its expert is done, so nothing model-sized is
//! retained. [crate::linalg::REFERENCE_TENSOR_LIMIT] is a caller's choice of that bound, not a value
//! this module may substitute.

use std::fmt::Write as _;

use sparkflash_weights::topk::noaux_top_k;

use sparkflash_model::format::StoredFormat;

use crate::config::{ConfigError, ModelConfig};
use crate::dtype::DType;
use crate::forward::stated;
use crate::forward::weight_view::WeightView;
use crate::linalg::{self, EngineError, ScaleGrid};
use crate::parallel::{enter_worker, reference_threads};
use crate::weights::WeightSource;

/// The c4b device capability: replaces the routed MoE block with device launches while the host
/// keeps the declared routing seams; c4c also replaces the shared expert and the certified LM head.
/// The default answers `false`/`None`, which runs the host reference unchanged.
pub trait MoeDeviceBackend {
    /// Computes the routed MoE contribution into `out` (and the host shared addition for c4b).
    /// Returning `false` leaves `out` untouched and the host block runs instead.
    #[allow(clippy::too_many_arguments)]
    fn ffn(
        &mut self,
        config: &ModelConfig,
        layer: usize,
        prefix: &str,
        x: &[f32],
        source: &dyn WeightSource,
        limit: usize,
        out: &mut [f32],
    ) -> Result<bool, EngineError> {
        let _ = (config, layer, prefix, x, source, limit, out);
        Ok(false)
    }

    /// [MoeDeviceBackend::ffn] for a chunk of `tokens` tokens: `x` and `out` are
    /// `tokens * config.dim` values.
    ///
    /// The one-token case delegates to [MoeDeviceBackend::ffn], so a backend that only implements
    /// the single-token seam keeps working on decode steps. The default body returns `false` for a
    /// real chunk, which the chunked hybrid step refuses instead of falling back to the host block:
    /// a backend that cannot see the whole chunk (the sharded TP path) must not silently compute
    /// the global experts.
    #[allow(clippy::too_many_arguments)]
    fn ffn_chunk(
        &mut self,
        config: &ModelConfig,
        layer: usize,
        prefix: &str,
        x: &[f32],
        source: &dyn WeightSource,
        limit: usize,
        tokens: usize,
        out: &mut [f32],
    ) -> Result<bool, EngineError> {
        if tokens == 1 {
            return self.ffn(config, layer, prefix, x, source, limit, out);
        }
        let _ = (config, layer, prefix, x, source, limit, tokens, out);
        Ok(false)
    }

    /// [MoeDeviceBackend::shared_expert] for a chunk; the default returns `false` for a real chunk
    /// and the host shared-expert seam runs instead (the shared expert is replicated, so that
    /// fallback is arithmetically right and only a speed choice).
    #[allow(clippy::too_many_arguments)]
    fn shared_expert_chunk(
        &mut self,
        config: &ModelConfig,
        layer: usize,
        prefix: &str,
        x: &[f32],
        source: &dyn WeightSource,
        limit: usize,
        tokens: usize,
        out: &mut [f32],
    ) -> Result<bool, EngineError> {
        if tokens == 1 {
            return self.shared_expert(config, layer, prefix, x, source, limit, out);
        }
        let _ = (config, layer, prefix, x, source, limit, tokens, out);
        Ok(false)
    }

    /// Adds the dense shared expert to `out` (already holding the routed contribution). Returning
    /// `false` leaves `out` untouched and the host shared-expert seam runs instead.
    #[allow(clippy::too_many_arguments)]
    fn shared_expert(
        &mut self,
        config: &ModelConfig,
        layer: usize,
        prefix: &str,
        x: &[f32],
        source: &dyn WeightSource,
        limit: usize,
        out: &mut [f32],
    ) -> Result<bool, EngineError> {
        let _ = (config, layer, prefix, x, source, limit, out);
        Ok(false)
    }

    /// Runs the final RMSNorm on device over the collapsed tail, writing BF16 `[rows][cols]` bytes.
    /// Returning `false` leaves `out` untouched and the host norm runs instead. A device norm must
    /// be bit-identical to the host norm rounded to BF16; the backend's own twin bar is the check.
    #[allow(clippy::too_many_arguments)]
    fn final_norm(
        &mut self,
        config: &ModelConfig,
        x: &[f32],
        source: &dyn WeightSource,
        limit: usize,
        out: &mut Vec<u8>,
    ) -> Result<bool, EngineError> {
        let _ = (config, x, source, limit, out);
        Ok(false)
    }

    /// Runs the certified LM head and its in-kernel argmax over the normalized final hidden
    /// `hidden`, writing the four rank logits into `logits` and returning the assembled token.
    /// `None` leaves `logits` untouched and the host head runs instead.
    fn lm_head(
        &mut self,
        config: &ModelConfig,
        hidden: &[f32],
        source: &dyn WeightSource,
        limit: usize,
        logits: &mut [f32],
    ) -> Result<Option<u32>, EngineError> {
        let _ = (config, hidden, source, limit, logits);
        Ok(None)
    }

    /// The certified mask the most recent [Self::lm_head] call left for the assembled logits:
    /// one byte per vocabulary entry, non-zero when the screen left that entry exact. `None` means
    /// the backend has no certified mask to offer, so a masked logits check cannot run.
    fn head_certified_mask(&self) -> Option<&[u8]> {
        None
    }
}

/// `F.softplus`'s threshold at the reference's default `beta = 1`: PyTorch returns the input above
/// it instead of `log1p(exp(x))` (model.py:816-817). The two agree far below f32 resolution past the
/// threshold, so this is the reference's own stability rule rather than a value the arithmetic
/// notices.
const SOFTPLUS_THRESHOLD: f32 = 20.0;

/// Room for `layers.39.ffn.shared_experts.w2.scale` and its like, so naming a tensor stops
/// allocating once the buffer has been used once.
const NAME_CAPACITY: usize = 64;

/// The per-call working set of [moe_forward].
///
/// The score and selection buffers are sized from the configuration, so the common decode step
/// allocates nothing for them. [Self::routed] and [Self::choices] carry one entry per chunk token
/// and per selection, so a prefill makes them grow once and every later call reuses that capacity.
pub struct MoeScratch {
    /// The unbiased scores of the token being routed, `[n_routed]`.
    scores: Vec<f32>,
    /// The selection [route] produces for one token, in descending selection-signal order.
    selected: Vec<(usize, f32)>,
    /// Every token's selection as `(token, expert, weight)`, sorted into the accumulation order.
    choices: Vec<(usize, usize, f32)>,
    /// The routed accumulation of the chunk, one `dim`-wide row per token.
    routed: Vec<f32>,
    /// One expert's `w2` output, `[dim]`.
    expert_out: Vec<f32>,
    /// The SwiGLU gate branch `w1 x`, `[inter]`.
    gate_branch: Vec<f32>,
    /// The SwiGLU up branch `w3 x`, `[inter]`.
    up_branch: Vec<f32>,
    /// A reusable expert-name buffer, reused for every weight read.
    base: String,
    /// A reusable tensor-name buffer, reused for every weight read.
    name: String,
}

/// The routed experts' format for the block a checkpoint prefix names.
///
/// A joint declaration states one format a block range; a layer the ranges do not cover is a
/// refusal, never the class's format. An MTP stage (`mtp.N`) takes the class's format.
/// The backbone layer a block prefix (`layers.{n}`) names.
fn prefix_layer(prefix: &str) -> Option<usize> {
    prefix
        .strip_prefix("layers.")
        .and_then(|rest| rest.split('.').next())
        .and_then(|index| index.parse::<usize>().ok())
}

fn routed_format(cfg: &ModelConfig, prefix: &str) -> Result<StoredFormat, EngineError> {
    match prefix_layer(prefix) {
        Some(layer) => cfg.expert_format_at(layer).ok_or_else(|| {
            shape_error(
                "routed expert format",
                format!("the declaration names no expert format for layer {layer}"),
            )
        }),
        None => Ok(cfg.expert_format()),
    }
}

impl MoeScratch {
    /// Zeroed scratch sized from the configuration.
    ///
    /// One scratch serves a backbone block and a DSpark stage, so the expert buffers take the wider
    /// of the two routed counts (384 against 128 in the released configuration).
    #[must_use]
    pub fn for_config(cfg: &ModelConfig) -> Self {
        let widest = cfg.n_routed_experts.max(cfg.dspark_n_routed_experts);
        let widest_topk = cfg.n_activated_experts.max(cfg.dspark_n_activated_experts);
        let inter = (cfg.moe_inter_dim * cfg.n_shared_experts.max(1)).max(cfg.dense_inter_dim);
        // An interleaved expert's gate and up rows land in the gate branch before they are
        // parted, so it holds both.
        let fused = if cfg.stated().interleaved_gate_up {
            2 * inter
        } else {
            inter
        };
        MoeScratch {
            scores: vec![0.0; widest],
            selected: Vec::with_capacity(widest_topk),
            choices: Vec::new(),
            routed: vec![0.0; cfg.dim],
            expert_out: vec![0.0; cfg.dim],
            gate_branch: vec![0.0; fused],
            up_branch: vec![0.0; inter],
            base: String::with_capacity(NAME_CAPACITY),
            name: String::with_capacity(NAME_CAPACITY),
        }
    }

    /// Reads one expert body's three weights under the caller's element limit, each already
    /// multiplied by its scale grid.
    fn read_expert<'a>(
        &mut self,
        cfg: &ModelConfig,
        src: &'a dyn WeightSource,
        prefix: &str,
        body: ExpertBody,
        limit: usize,
        local_inter: Option<usize>,
    ) -> Result<ExpertWeights<'a>, EngineError> {
        let dim = cfg.dim;
        let (inter, grid, wide) = match body {
            ExpertBody::Routed(expert) => {
                self.base.clear();
                write!(self.base, "{prefix}.ffn.experts.{expert}")
                    .expect("a String cannot fail to be written to");
                // The TP reference path reads only this rank's slice of the expert body. The
                // geometry check below then compares the local bytes against the local shape,
                // so a source that serves the global tensor is refused here rather than
                // producing a wrong partial sum.
                let format = routed_format(cfg, prefix)?;
                (
                    local_inter.unwrap_or(cfg.moe_inter_dim),
                    crate::config::grid_of(format).unwrap_or(ScaleGrid::PerRow32),
                    format.tensor_wide(),
                )
            }
            ExpertBody::Shared => {
                self.base.clear();
                write!(self.base, "{prefix}.ffn.shared_experts")
                    .expect("a String cannot fail to be written to");
                (
                    cfg.moe_inter_dim * cfg.n_shared_experts.max(1),
                    cfg.dense_grid().unwrap_or(ScaleGrid::Block32),
                    sparkflash_model::format::NvFp4Wide::None,
                )
            }
            ExpertBody::Dense => {
                self.base.clear();
                write!(self.base, "{prefix}.ffn").expect("a String cannot fail to be written to");
                (
                    local_inter.unwrap_or(cfg.dense_inter_dim),
                    cfg.dense_grid().unwrap_or(ScaleGrid::Block32),
                    sparkflash_model::format::NvFp4Wide::None,
                )
            }
        };
        // A routed body's inputs take its layer's activation rule. The four-over-six rule's row
        // global is the whole intermediate row's maximum, which a rank's slice does not hold.
        let activation = match body {
            ExpertBody::Routed(_) => {
                prefix_layer(prefix).and_then(|layer| cfg.expert_activation_at(layer))
            }
            ExpertBody::Shared | ExpertBody::Dense => None,
        };
        if activation == Some(sparkflash_model::format::ActivationRule::Nvfp4FourOverSix)
            && inter != cfg.moe_inter_dim
        {
            return Err(shape_error(
                &self.base,
                format!(
                    "the four-over-six activation rule takes the whole intermediate row's \
                     maximum, which a slice of {inter} of {} columns does not hold on the host",
                    cfg.moe_inter_dim
                ),
            ));
        }
        if inter == 0 || inter > self.gate_branch.len() {
            return Err(shape_error(
                &self.base,
                format!(
                    "an intermediate width of {inter} does not fit a scratch of {}",
                    self.gate_branch.len()
                ),
            ));
        }
        let activation = Activation::read(activation, src, &self.base, limit)?;
        if activation.is_some_and(|activation| activation.split_gate_up())
            && matches!(body, ExpertBody::Routed(_))
            && cfg.stated().interleaved_gate_up
        {
            return Err(shape_error(
                &self.base,
                "the gate's and the up's inputs take their own calibrated scales, and the expert \
                 stores their rows interleaved as one projection"
                    .to_owned(),
            ));
        }
        let down = WeightGeometry {
            rows: dim,
            cols: inter,
            grid,
            wide,
        };
        // A routed expert that stores its gate and up rows interleaved is read as the one
        // `w13`; the shared expert and a dense block keep their own pair.
        if matches!(body, ExpertBody::Routed(_)) && cfg.stated().interleaved_gate_up {
            if 2 * inter > self.gate_branch.len() {
                return Err(shape_error(
                    &self.base,
                    format!(
                        "interleaved gate and up rows of {} do not fit a scratch of {}",
                        2 * inter,
                        self.gate_branch.len()
                    ),
                ));
            }
            let w13 = read_weight(
                src,
                &mut self.name,
                &self.base,
                "w13",
                &WeightGeometry {
                    rows: 2 * inter,
                    cols: dim,
                    grid,
                    wide,
                },
                limit,
            )?;
            let w2 = read_weight(src, &mut self.name, &self.base, "w2", &down, limit)?;
            return Ok(ExpertWeights {
                gate_up: GateUp::Interleaved(w13),
                w2,
                inter,
                activation,
            });
        }
        let w1 = read_weight(
            src,
            &mut self.name,
            &self.base,
            "w1",
            &WeightGeometry {
                rows: inter,
                cols: dim,
                grid,
                wide,
            },
            limit,
        )?;
        let w3 = read_weight(
            src,
            &mut self.name,
            &self.base,
            "w3",
            &WeightGeometry {
                rows: inter,
                cols: dim,
                grid,
                wide,
            },
            limit,
        )?;
        let w2 = read_weight(src, &mut self.name, &self.base, "w2", &down, limit)?;
        Ok(ExpertWeights {
            gate_up: GateUp::Split { w1, w3 },
            w2,
            inter,
            activation,
        })
    }
}

/// Which expert body [MoeScratch::read_expert] reads.
enum ExpertBody {
    /// A routed expert of the block: `{{prefix}}.ffn.experts.{{e}}`, FP4 with one scale per 32
    /// elements along K (kernel.py:582).
    Routed(usize),
    /// The shared expert: `{{prefix}}.ffn.shared_experts`, FP8 with 32x32 block scales
    /// (model.py:836, 887).
    Shared,
    /// A dense-FFN block's one gated MLP: `{{prefix}}.ffn`, in the dense class like the shared
    /// expert, `dense_inter_dim` wide.
    Dense,
}

/// The weights of one expert body, as stored (a fused view on a release source), with its
/// intermediate width.
struct ExpertWeights<'a> {
    /// The gate and up projections.
    gate_up: GateUp<'a>,
    /// The down projection `w2`, `[dim, inter]`.
    w2: WeightView<'a>,
    /// The intermediate width `inter` these share.
    inter: usize,
    /// The rule the body's projection inputs take (D127: activations follow the release's recipe), `None` for wide inputs.
    activation: Option<Activation>,
}

/// A body's activation rule with the calibrated scales a static rule divides by.
#[derive(Clone, Copy, Debug)]
struct Activation {
    /// The rule.
    rule: sparkflash_model::format::ActivationRule,
    /// The gate's, the up's and the down's `input_scale` under
    /// [sparkflash_model::format::ActivationRule::Nvfp4Static]; ones under a dynamic rule.
    scales: [f32; 3],
}

/// An expert's gate input and, where it differs, its up input.
type GateUpInputs<'a> = (std::borrow::Cow<'a, [f32]>, Option<Vec<f32>>);

impl Activation {
    /// The gate's input.
    const GATE: usize = 0;
    /// The up's input.
    const UP: usize = 1;
    /// The down's input.
    const DOWN: usize = 2;

    /// `rule` on the body `base` names, with a static rule's three `{base}.w1/.w3/.w2.input_scale`
    /// read from `src`.
    ///
    /// # Errors
    /// A static rule's scale that is missing, not one value, or not a finite non-negative one.
    fn read(
        rule: Option<sparkflash_model::format::ActivationRule>,
        src: &dyn WeightSource,
        base: &str,
        limit: usize,
    ) -> Result<Option<Self>, EngineError> {
        let Some(rule) = rule else {
            return Ok(None);
        };
        if rule != sparkflash_model::format::ActivationRule::Nvfp4Static {
            return Ok(Some(Self {
                rule,
                scales: [1.0; 3],
            }));
        }
        let scale = |leaf: &str| -> Result<f32, EngineError> {
            let name = format!("{base}.{leaf}.input_scale");
            match linalg::decode_by_name(src, &name, limit)?[..] {
                [value] if value.is_finite() && value >= 0.0 => Ok(value),
                ref other => Err(shape_error(
                    &name,
                    format!("one finite non-negative calibrated scale, got {other:?}"),
                )),
            }
        };
        Ok(Some(Self {
            rule,
            scales: [scale("w1")?, scale("w3")?, scale("w2")?],
        }))
    }

    /// Whether the gate's and the up's inputs differ: a static rule whose two scales do.
    fn split_gate_up(self) -> bool {
        self.rule == sparkflash_model::format::ActivationRule::Nvfp4Static
            && self.scales[Self::GATE].to_bits() != self.scales[Self::UP].to_bits()
    }

    /// The rule's fake quantization of `row` in place as projection `input`'s
    /// ([Self::GATE], [Self::UP] or [Self::DOWN]) (`sparkflash_weights::quant`). On a `typed`
    /// (stated BF16) walk a static rule's output returns its BF16 input's type, as ModelOpt's
    /// quantizer does; the dynamic rules' outputs are their own.
    fn apply(self, input: usize, row: &mut [f32], typed: bool) -> Result<(), EngineError> {
        use sparkflash_model::format::ActivationRule;
        use sparkflash_weights::quant;
        match self.rule {
            ActivationRule::Nvfp4FourOverSix => {
                let amax = quant::row_amax(row);
                quant::four_over_six_row(row, amax)
            }
            ActivationRule::Mxfp8 => quant::mxfp8_activation_row(row),
            ActivationRule::Nvfp4Static => quant::nvfp4_static_row(row, self.scales[input])
                .inspect(|()| {
                    if typed {
                        stated::round_bf16(row);
                    }
                }),
        }
        .map_err(|error| shape_error("an expert's activation rule", error.to_string()))
    }

    /// The gate's input and, where it differs ([Self::split_gate_up]), the up's: `row` under the
    /// rule.
    fn gate_up_inputs(
        activation: Option<Self>,
        row: &[f32],
        typed: bool,
    ) -> Result<GateUpInputs<'_>, EngineError> {
        let Some(activation) = activation else {
            return Ok((std::borrow::Cow::Borrowed(row), None));
        };
        let mut gate = row.to_vec();
        activation.apply(Self::GATE, &mut gate, typed)?;
        let up = if activation.split_gate_up() {
            let mut up = row.to_vec();
            activation.apply(Self::UP, &mut up, typed)?;
            Some(up)
        } else {
            None
        };
        Ok((std::borrow::Cow::Owned(gate), up))
    }
}

/// An expert body's gate and up projections, as the checkpoint stores them.
enum GateUp<'a> {
    /// The gate `w1` and the up `w3`, `[inter, dim]` each.
    Split {
        /// The gate projection.
        w1: WeightView<'a>,
        /// The up projection.
        w3: WeightView<'a>,
    },
    /// One `w13`, `[2 * inter, dim]`: row `2c` is column `c`'s gate and `2c + 1` its up
    /// (`moe.gate_up = interleaved`).
    Interleaved(WeightView<'a>),
}

impl<'a> ExpertWeights<'a> {
    /// The gate and up projections of a body a path reads as a pair; an interleaved one is
    /// refused by name, since only [expert_body] parts its rows.
    fn split(&self, what: &str) -> Result<(&WeightView<'a>, &WeightView<'a>), EngineError> {
        match &self.gate_up {
            GateUp::Split { w1, w3 } => Ok((w1, w3)),
            GateUp::Interleaved(_) => Err(shape_error(
                what,
                "the expert stores its gate and up rows interleaved, which this path does not part"
                    .to_owned(),
            )),
        }
    }
}

/// Runs one expert body on one token, writing its `dim`-wide output to `out`.
///
/// This is exactly the arithmetic [MoeScratch::add_expert] adds: `gate = w1 x`, `up = w3 x`, the
/// clamps, the routing weight, then `w2`. It is a separate function so the serial and the
/// expert-parallel paths share one definition - the parallel path computes a contribution into a
/// per-choice row and the serial path adds it immediately, and both must be the same bits.
fn expert_body(
    cfg: &ModelConfig,
    row: &[f32],
    expert: &ExpertWeights,
    weight: f32,
    gate_branch: &mut [f32],
    up_branch: &mut [f32],
    out: &mut [f32],
) -> Result<(), EngineError> {
    let dim = cfg.dim;
    let inter = expert.inter;
    if inter > gate_branch.len() || inter > up_branch.len() {
        return Err(shape_error(
            "an expert",
            format!("an intermediate width of {inter} does not fit the scratch"),
        ));
    }
    if out.len() < dim {
        return Err(shape_error(
            "an expert",
            format!(
                "an expert body writes {dim} values into {} slots",
                out.len()
            ),
        ));
    }
    // The release's activation rule on the gate/up input (D127: activations follow the release's recipe).
    let (row, up_row) = Activation::gate_up_inputs(expert.activation, row, false)?;
    let row = &row[..];
    match &expert.gate_up {
        GateUp::Split { w1, w3 } => {
            w1.matmul(&mut gate_branch[..inter], row, inter, dim, 1)?;
            let up_row = up_row.as_deref().unwrap_or(row);
            w3.matmul(&mut up_branch[..inter], up_row, inter, dim, 1)?;
        }
        GateUp::Interleaved(w13) => {
            if 2 * inter > gate_branch.len() {
                return Err(shape_error(
                    "an expert",
                    format!(
                        "interleaved gate and up rows of {} do not fit the scratch",
                        2 * inter
                    ),
                ));
            }
            w13.matmul(&mut gate_branch[..2 * inter], row, 2 * inter, dim, 1)?;
            // Part the rows in place: column c's gate is row 2c and its up row 2c + 1, and the
            // write to c never reaches a row a later column still reads (2c' >= 2c + 2 > c).
            for column in 0..inter {
                up_branch[column] = gate_branch[2 * column + 1];
                gate_branch[column] = gate_branch[2 * column];
            }
        }
    }
    swiglu(cfg, &mut gate_branch[..inter], &up_branch[..inter])?;
    // The rule again on the down projection's input, before the routing weight.
    if let Some(activation) = expert.activation {
        activation.apply(Activation::DOWN, &mut gate_branch[..inter], false)?;
    }
    for value in &mut gate_branch[..inter] {
        *value *= weight;
    }
    expert
        .w2
        .matmul(&mut out[..dim], &gate_branch[..inter], dim, inter, 1)
}

/// The routed expert block for one chunk: one batched F4 call for the gate/up branches of every
/// chosen expert and one for the down projections.
///
/// Each choice is one token routed to one expert, so the group's input row is that token's own row.
/// The per-row arithmetic is [crate::linalg::matmul_f4_experts], which is bit-identical to the fused
/// per-expert call; the routing weight is applied to the SwiGLU row before the down projection, as
/// in [expert_body]. The contributions are written choice-ascending into `out`, the order the
/// combine loop adds them. Returns `false` when a selected weight is not a packed F4 PerRow32
/// weight, leaving `out` untouched so the caller can run the generic path.
#[allow(clippy::too_many_arguments)] // the routed body's inputs; bundling them would hide the shard
fn compute_routed_batched(
    cfg: &ModelConfig,
    prefix: &str,
    x: &[f32],
    src: &dyn WeightSource,
    limit: usize,
    local_inter: Option<usize>,
    choices: &[(usize, usize, f32)],
    out: &mut [f32],
) -> Result<bool, EngineError> {
    let dim = cfg.dim;
    let inter = local_inter.unwrap_or(cfg.moe_inter_dim);
    let count = choices.len();
    // This batched body's kernel reads the released per-row 32-value grid; NVFP4's per-16 group
    // and tensor-wide factor take the generic path, which materialises the weight exactly.
    let format = routed_format(cfg, prefix)?;
    let grid = crate::config::grid_of(format).unwrap_or(ScaleGrid::PerRow32);
    // The batched kernel reads a split gate and up; an interleaved expert takes the generic body.
    // Nor does it apply an activation rule; a layer with one takes the generic body.
    if grid != ScaleGrid::PerRow32
        || cfg.stated().interleaved_gate_up
        || prefix_layer(prefix).is_some_and(|layer| cfg.expert_activation_at(layer).is_some())
    {
        return Ok(false);
    }
    let mut weights = Vec::with_capacity(count);
    for &(_, expert, _) in choices {
        let base = format!("{prefix}.ffn.experts.{expert}");
        // The batched body reads the packed F4 expert store on the checkpoint's own grid; any
        // other stored expert format takes the generic path, which materialises the weight.
        let w1 =
            WeightView::read_optional_scale(src, &format!("{base}.w1"), inter, dim, grid, limit)?;
        let w3 =
            WeightView::read_optional_scale(src, &format!("{base}.w3"), inter, dim, grid, limit)?;
        let w2 =
            WeightView::read_optional_scale(src, &format!("{base}.w2"), dim, inter, grid, limit)?;
        if w1.f4_parts().is_none() || w3.f4_parts().is_none() || w2.f4_parts().is_none() {
            return Ok(false);
        }
        if w1.grid() != Some(grid) || w3.grid() != Some(grid) || w2.grid() != Some(grid) {
            return Ok(false);
        }
        weights.push(ExpertWeights {
            gate_up: GateUp::Split { w1, w3 },
            w2,
            inter,
            activation: None,
        });
    }

    // Groups are interleaved [w1_0, w3_0, w1_1, w3_1, ...]. Each group's input row is the row of the
    // token that chose this expert, so a chunk's choices batch in one kernel call without mixing
    // tokens: the per-group dot is the single-token dot.
    let token_rows: Vec<&[f32]> = choices
        .iter()
        .map(|&(token, _, _)| &x[token * dim..(token + 1) * dim])
        .collect();
    let mut codes: Vec<&[u8]> = Vec::with_capacity(2 * count);
    let mut scales: Vec<&[u8]> = Vec::with_capacity(2 * count);
    for weight in &weights {
        let (w1, w3) = weight.split("the batched experts")?;
        let (gate_codes, gate_scales) = w1
            .f4_parts()
            .expect("the loop checked every weight is packed F4");
        let (up_codes, up_scales) = w3
            .f4_parts()
            .expect("the loop checked every weight is packed F4");
        codes.push(gate_codes);
        scales.push(gate_scales);
        codes.push(up_codes);
        scales.push(up_scales);
    }
    let xs: Vec<&[f32]> = token_rows.iter().flat_map(|row| [*row, *row]).collect();
    let mut branches = vec![0.0f32; 2 * count * inter];
    linalg::matmul_f4_experts(
        &mut branches,
        &xs,
        &codes,
        &scales,
        ScaleGrid::PerRow32,
        inter,
        dim,
    )?;
    for (index, &(_, _, weight)) in choices.iter().enumerate() {
        let (gate, up) = branches[2 * index * inter..(2 * index + 2) * inter].split_at_mut(inter);
        swiglu(cfg, gate, up)?;
        for value in gate.iter_mut() {
            *value *= weight;
        }
    }

    let codes: Vec<&[u8]> = weights
        .iter()
        .map(|weight| {
            weight
                .w2
                .f4_parts()
                .expect("the loop checked every weight is packed F4")
                .0
        })
        .collect();
    let scales: Vec<&[u8]> = weights
        .iter()
        .map(|weight| {
            weight
                .w2
                .f4_parts()
                .expect("the loop checked every weight is packed F4")
                .1
        })
        .collect();
    let xs: Vec<&[f32]> = (0..count)
        .map(|index| &branches[2 * index * inter..(2 * index + 1) * inter])
        .collect();
    linalg::matmul_f4_experts(
        &mut out[..count * dim],
        &xs,
        &codes,
        &scales,
        ScaleGrid::PerRow32,
        dim,
        inter,
    )?;
    Ok(true)
}

/// The geometry one weight is expected to have, and how its scale grid maps onto it.
struct WeightGeometry {
    /// Logical rows.
    rows: usize,
    /// Logical columns.
    cols: usize,
    /// The grid of its `.scale` tensor.
    grid: ScaleGrid,
    /// The tensor-wide convention its companions carry, if any.
    wide: sparkflash_model::format::NvFp4Wide,
}

/// One token's routing work: the unbiased scores and the running selection.
///
/// It owns neither buffer, so a caller with a scratch ([moe_forward]) routes every token of a chunk
/// without allocating. [route] itself allocates exactly the `[n_routed]` score buffer that its
/// signature has nowhere else to put.
struct Routing<'a> {
    /// Unbiased scores, at least `n_routed` long.
    scores: &'a mut [f32],
    /// The selection, in descending selection-signal order.
    selected: &'a mut Vec<(usize, f32)>,
}

impl Routing<'_> {
    /// `Gate.forward` for one token (model.py:809-827), writing this routing's selection.
    ///
    /// `bias_vl` is the image-span bias: the caller passes `Some` for a token in the image span,
    /// where the reference uses `bias_vl` instead of `bias` (model.py:818-820), and `None` for a
    /// text token.
    fn run(
        &mut self,
        cfg: &ModelConfig,
        prefix: &str,
        x: &[f32],
        gate: &[f32],
        bias: &[f32],
        bias_vl: Option<&[f32]>,
    ) -> Result<(), EngineError> {
        let (n_routed, topk) = self.checks(cfg, prefix, x, bias, bias_vl)?;
        let dim = cfg.dim;
        if gate.len() != n_routed * dim {
            return Err(shape_error(
                &format!("{prefix}.ffn.gate.weight"),
                format!(
                    "the configuration routes {n_routed} experts over {dim} values, so the weight is {} values, got {}",
                    n_routed * dim,
                    gate.len()
                ),
            ));
        }
        linalg::matmul(&mut self.scores[..n_routed], x, gate, n_routed, dim, 1)?;
        self.finish(cfg, prefix, n_routed, topk, bias, bias_vl)
    }

    /// [Routing::run] over a gate weight the caller reads as a [WeightView]: the released BF16 gate
    /// goes through the fused BF16 kernel instead of being decoded to f32 first.
    fn run_with_gate(
        &mut self,
        cfg: &ModelConfig,
        prefix: &str,
        x: &[f32],
        gate: &WeightView<'_>,
        bias: &[f32],
        bias_vl: Option<&[f32]>,
    ) -> Result<(), EngineError> {
        let (n_routed, topk) = self.checks(cfg, prefix, x, bias, bias_vl)?;
        gate.matmul(&mut self.scores[..n_routed], x, n_routed, cfg.dim, 1)?;
        self.finish(cfg, prefix, n_routed, topk, bias, bias_vl)
    }

    /// [Self::run_with_gate] in the producer's types where the router's weights take its logits'
    /// type ([crate::config::StatedWiring::typed_router], `modeling_qwen4_exp.py` 984-990): the
    /// BF16 linear's logits, the f32 softmax, selection and shares over them, and each selected
    /// weight cast back to BF16.
    fn run_typed(
        &mut self,
        cfg: &ModelConfig,
        prefix: &str,
        x: &[f32],
        gate: &WeightView<'_>,
        bias: &[f32],
    ) -> Result<(), EngineError> {
        let (n_routed, topk) = self.checks(cfg, prefix, x, bias, None)?;
        gate.matmul(&mut self.scores[..n_routed], x, n_routed, cfg.dim, 1)?;
        stated::round_bf16(&mut self.scores[..n_routed]);
        self.finish(cfg, prefix, n_routed, topk, bias, None)?;
        for (_, weight) in self.selected.iter_mut() {
            *weight = crate::quant::bf16_round(*weight);
        }
        Ok(())
    }

    /// The slice and selection-bias checks both entry points share.
    fn checks(
        &self,
        cfg: &ModelConfig,
        prefix: &str,
        x: &[f32],
        bias: &[f32],
        bias_vl: Option<&[f32]>,
    ) -> Result<(usize, usize), EngineError> {
        let (n_routed, topk) = counts(cfg, prefix)?;
        let dim = cfg.dim;
        if x.len() != dim {
            return Err(shape_error(
                "the router",
                format!("one token of {dim} values, got {}", x.len()),
            ));
        }
        if self.scores.len() < n_routed {
            return Err(shape_error(
                "the router",
                format!(
                    "the scratch holds {} scores, {prefix} routes over {n_routed} experts",
                    self.scores.len()
                ),
            ));
        }
        if bias.len() != n_routed {
            return Err(shape_error(
                &format!("{prefix}.ffn.gate.bias"),
                format!(
                    "{n_routed} experts need {n_routed} biases, got {}",
                    bias.len()
                ),
            ));
        }
        if let Some(bias_vl) = bias_vl.filter(|bias_vl| bias_vl.len() != n_routed) {
            return Err(shape_error(
                &format!("{prefix}.ffn.gate.bias_vl"),
                format!(
                    "{n_routed} experts need {n_routed} biases, got {}",
                    bias_vl.len()
                ),
            ));
        }
        Ok((n_routed, topk))
    }

    /// The score function, selection and weighting, shared by both gate representations.
    fn finish(
        &mut self,
        cfg: &ModelConfig,
        _prefix: &str,
        n_routed: usize,
        topk: usize,
        bias: &[f32],
        bias_vl: Option<&[f32]>,
    ) -> Result<(), EngineError> {
        let temperature = cfg.gate_temp as f32;
        // The reference divides the scores by this, so anything that is not a positive, finite
        // temperature is a configuration the router cannot run: a negative one would turn every
        // sqrtsoftplus into a NaN instead of a score.
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(EngineError::Config(ConfigError::Invalid {
                field: "gate_temp",
                detail: format!(
                    "the router divides the scores by it, and {temperature} is not usable"
                ),
            }));
        }

        // scores = linear(x, gate.weight) / gate_temp, then the configured score function
        // (model.py:811-817). The matmul has already written the unbiased scores.
        let scores = &mut self.scores[..n_routed];
        for value in scores.iter_mut() {
            *value /= temperature;
        }
        match cfg.score_func.as_str() {
            "sqrtsoftplus" => {
                for value in scores.iter_mut() {
                    *value = softplus(*value).sqrt();
                }
            }
            "sigmoid" => {
                for value in scores.iter_mut() {
                    *value = linalg::sigmoid(*value);
                }
            }
            "softmax" => linalg::softmax(scores),
            other => {
                return Err(EngineError::Config(ConfigError::Invalid {
                    field: "score_func",
                    detail: format!(
                        "the reference scores with sqrtsoftplus, sigmoid or softmax, not {other:?}"
                    ),
                }));
            }
        }

        // The bias only decides *which* experts: the weights come from the unbiased scores
        // (model.py:818-823). Then weights /= (sum + 1e-20) when norm_topk_prob and topk > 1,
        // and weights *= route_scale (model.py:824-826).
        // A stack that scales the routed sum (`moe.route_scale = routed_sum`, doc 12 L2) leaves
        // each weight unscaled; its FFN multiplies the combined row instead.
        let route_scale = if cfg.stated().scale_routed_sum {
            1.0
        } else {
            cfg.route_scale as f32
        };
        noaux_top_k(
            scores,
            bias_vl.unwrap_or(bias),
            topk,
            cfg.norm_topk_prob,
            route_scale,
            self.selected,
        );
        Ok(())
    }
}

/// `Gate.forward` for one token (model.py:809-827): writes `selected` as `(expert, weight)` pairs in
/// descending selection-signal order, each weight already normalised and scaled by `route_scale`.
///
/// `gate` is the `[n_routed, dim]` gate weight, already decoded: it is BF16 in the checkpoint and
/// unquantised, so it has no `.scale` tensor. `bias` is the noaux selection bias and `bias_vl` the
/// image-span one, used *instead of* `bias` when it is `Some` (model.py:818-820): the caller owns
/// the image mask, so it passes `Some(bias_vl)` exactly for a token in the image span.
///
/// # Errors
///
/// [EngineError::Shape] when the configuration and the slices disagree, and [EngineError::Config]
/// for a `score_func` or `gate_temp` the reference cannot run.
pub fn route(
    cfg: &ModelConfig,
    prefix: &str,
    x: &[f32],
    gate: &[f32],
    bias: &[f32],
    bias_vl: Option<&[f32]>,
    selected: &mut Vec<(usize, f32)>,
) -> Result<(), EngineError> {
    let (n_routed, _) = counts(cfg, prefix)?;
    let mut scores = vec![0.0f32; n_routed];
    let mut routing = Routing {
        scores: &mut scores,
        selected,
    };
    routing.run(cfg, prefix, x, gate, bias, bias_vl)
}

/// `MoE.forward` (model.py:889-904) for a chunk of `x.len() / dim` tokens.
///
/// Every position routes, the selections are then accumulated in ascending expert index - each
/// expert's weights are decoded once and applied to every token that chose it - and the shared
/// expert is added to every token afterwards (model.py:903). Each output row is the routed sum plus
/// the shared expert, in `f32`.
///
/// `bias_vl` is not read here: this path is text-only, so the text bias is the selection bias. A
/// caller with an image mask calls [route] per token itself.
///
/// `limit` is the caller's element bound on any single tensor this pass materialises, exactly as
/// [crate::linalg::decode_by_name] defines it: every weight this block reads - the gate, the
/// selection bias and every expert's `w1`, `w3` and `w2`, with their scale grids - is decoded under
/// it, so an [crate::forward::InferenceEngine] built with a small limit refuses them all.
///
/// # Errors
///
/// [EngineError::Shape] when the configuration, the slices and the scratch disagree,
/// [EngineError::TooLarge] when a tensor is above `limit`, and any other error from a weight read or
/// decode.
pub fn routed_forward(
    cfg: &ModelConfig,
    prefix: &str,
    x: &[f32],
    src: &dyn WeightSource,
    limit: usize,
    scratch: &mut MoeScratch,
    out: &mut [f32],
) -> Result<(), EngineError> {
    routed_forward_impl(cfg, prefix, x, src, limit, scratch, out, None)
}

/// The TP reference path's routed experts: the same body over this rank's local shard.
///
/// `local_inter` is `cfg.moe_inter_dim / world`; the expert bodies read `w1`/`w3` with
/// `local_inter` rows and `w2` with `local_inter` input columns, so `out` is this rank's
/// partial contribution to the routed sum. The caller reduces it across ranks once per layer.
///
/// # Errors
///
/// [EngineError::Shape] when `local_inter` does not divide `cfg.moe_inter_dim`, plus the errors
/// of [routed_forward].
#[allow(clippy::too_many_arguments)] // the routed body's inputs plus the local width; bundling them would hide which one is the shard
pub fn routed_forward_sharded(
    cfg: &ModelConfig,
    prefix: &str,
    x: &[f32],
    src: &dyn WeightSource,
    limit: usize,
    scratch: &mut MoeScratch,
    out: &mut [f32],
    local_inter: usize,
) -> Result<(), EngineError> {
    if local_inter == 0
        || local_inter > cfg.moe_inter_dim
        || !cfg.moe_inter_dim.is_multiple_of(local_inter)
    {
        return Err(shape_error(
            "the TP routed experts",
            format!(
                "a local intermediate width of {local_inter} does not split {}",
                cfg.moe_inter_dim
            ),
        ));
    }
    routed_forward_impl(cfg, prefix, x, src, limit, scratch, out, Some(local_inter))
}

/// The router's selection bias: the stored `ffn.gate.bias`, or zeros where the architecture
/// states none ([crate::config::StatedWiring::unbiased_router]), so the noaux selection is the
/// plain top-k of the scores and no tensor the checkpoint lacks is read.
fn selection_bias(
    cfg: &ModelConfig,
    src: &dyn WeightSource,
    name: &str,
    n_routed: usize,
    limit: usize,
) -> Result<Vec<f32>, EngineError> {
    if cfg.stated().unbiased_router {
        return Ok(vec![0.0; n_routed]);
    }
    linalg::decode_by_name(src, name, limit)
}

#[allow(clippy::too_many_arguments)] // the routed body's inputs plus the local width; bundling them would hide which one is the shard
fn routed_forward_impl(
    cfg: &ModelConfig,
    prefix: &str,
    x: &[f32],
    src: &dyn WeightSource,
    limit: usize,
    scratch: &mut MoeScratch,
    out: &mut [f32],
    local_inter: Option<usize>,
) -> Result<(), EngineError> {
    let (n_routed, _) = counts(cfg, prefix)?;
    let dim = cfg.dim;
    if dim == 0 || cfg.moe_inter_dim == 0 {
        return Err(shape_error(
            "the MoE block",
            format!(
                "dim {} and moe_inter_dim {} must both be positive",
                cfg.dim, cfg.moe_inter_dim
            ),
        ));
    }
    if !x.len().is_multiple_of(dim) {
        return Err(shape_error(
            "the MoE block",
            format!(
                "{} values are not a whole number of {dim}-wide tokens",
                x.len()
            ),
        ));
    }
    let tokens = x.len() / dim;
    if out.len() != x.len() {
        return Err(shape_error(
            "the MoE block",
            format!(
                "{tokens} tokens need {} outputs, got {}",
                x.len(),
                out.len()
            ),
        ));
    }
    if scratch.scores.len() < n_routed {
        return Err(shape_error(
            "the MoE block",
            format!(
                "the scratch holds {} scores, {prefix} routes over {n_routed} experts",
                scratch.scores.len()
            ),
        ));
    }

    // The gate weight (BF16, unquantised) and the selection bias (F32), read once for the chunk
    // (model.py:891).
    scratch.name.clear();
    write!(scratch.name, "{prefix}.ffn.gate.weight")
        .expect("a String cannot fail to be written to");
    // BF16 in the checkpoint and unquantised: the view keeps the stored bytes and the fused BF16
    // kernel scores the token from them, so a layer no longer decodes a 384x4096 table to f32.
    let gate = WeightView::read_plain(src, &scratch.name, n_routed, dim, limit)?;
    scratch.name.clear();
    write!(scratch.name, "{prefix}.ffn.gate.bias").expect("a String cannot fail to be written to");
    let bias = selection_bias(cfg, src, &scratch.name, n_routed, limit)?;
    if bias.len() != n_routed {
        return Err(shape_error(
            &scratch.name,
            format!(
                "{n_routed} experts need {n_routed} biases, got {}",
                bias.len()
            ),
        ));
    }

    // Every position routes, in token order (model.py:891-894).
    scratch.routed.resize(tokens * dim, 0.0);
    scratch.routed.fill(0.0);
    scratch.choices.clear();
    {
        let mut routing = Routing {
            scores: &mut scratch.scores[..n_routed],
            selected: &mut scratch.selected,
        };
        for token in 0..tokens {
            routing.run_with_gate(
                cfg,
                prefix,
                &x[token * dim..(token + 1) * dim],
                &gate,
                &bias,
                None,
            )?;
            for &(expert, weight) in routing.selected.iter() {
                scratch.choices.push((token, expert, weight));
            }
        }
    }

    // Expert-major: ascending expert index, tokens in order inside an expert. This is the reference's
    // bincount loop (model.py:895-900) and the order the routed fp32 sums round in.
    scratch
        .choices
        .sort_unstable_by_key(|(token, expert, _)| (*expert, *token));
    let groups = expert_groups(&scratch.choices);
    let mut contrib = vec![0.0f32; scratch.choices.len() * dim];
    // A fused coded expert runs its whole k-loop inside the kernel's own pool, and
    // [crate::parallel::enter_worker] would make those kernels serial inside a worker. The fused
    // path therefore runs one serial expert loop so every matmul gets the pool; the arithmetic is
    // identical because [expert_body] is the same body and the contributions are disjoint rows.
    let gate_leaf = if cfg.stated().interleaved_gate_up {
        "w13"
    } else {
        "w1"
    };
    let first_expert = format!("{prefix}.ffn.experts.0.{gate_leaf}.weight");
    let fused = matches!(
        src.spec(&first_expert).map(|spec| spec.dtype),
        Ok(DType::F4E2M1 | DType::F8E4M3)
    );
    // The batched F4 kernel takes every selected (token, expert) choice in one parallel region,
    // with the per-row arithmetic of the fused single call. A decode step is the one-token case of
    // the same call; a prefill chunk batches its choices per token, not across tokens.
    let mut batched = false;
    if fused && !scratch.choices.is_empty() {
        batched = compute_routed_batched(
            cfg,
            prefix,
            x,
            src,
            limit,
            local_inter,
            &scratch.choices,
            &mut contrib,
        )?;
    }
    let pass = RoutedPass {
        cfg,
        prefix,
        x,
        src,
        limit,
        choices: &scratch.choices,
        local_inter,
    };
    let workers = if fused {
        1
    } else {
        reference_threads().min(groups.len()).max(1)
    };
    if batched {
        // done: the batched kernel filled every choice's contribution row
    } else if workers <= 1 {
        compute_routed(&pass, &groups, &mut contrib)?;
    } else {
        // One worker per contiguous run of experts. Every worker computes its choices' expert
        // outputs into its own rows of `contrib`; the values are the serial values because
        // [expert_body] is the serial body, and the rows are disjoint so scheduling cannot reach
        // them.
        let chunk = groups.len().div_ceil(workers);
        let mut rest = &mut contrib[..];
        let mut blocks: Vec<RoutedBlock<'_>> = Vec::with_capacity(workers);
        for group_chunk in groups.chunks(chunk) {
            let first = group_chunk.first().map_or(0, |group| group.1);
            let last = group_chunk.last().map_or(first, |group| group.2);
            let (head, tail) = rest.split_at_mut((last - first) * dim);
            blocks.push((head, group_chunk));
            rest = tail;
        }
        let pass = &pass;
        std::thread::scope(|scope| -> Result<(), EngineError> {
            let mut handles = Vec::with_capacity(blocks.len());
            for (block, group_chunk) in blocks {
                handles.push(scope.spawn(move || -> Result<(), EngineError> {
                    enter_worker();
                    compute_routed(pass, group_chunk, block)
                }));
            }
            for handle in handles {
                handle.join().expect("a reference MoE worker panicked")?;
            }
            Ok(())
        })?;
    }

    // The order the routed fp32 sums round in: one `+=` per choice, experts ascending. The
    // contributions were computed by the same body either way, so this is the same arithmetic the
    // serial loop does, not a reassociation of it.
    for (&(token, _, _), contribution) in scratch.choices.iter().zip(contrib.chunks(dim)) {
        let row = &mut scratch.routed[token * dim..(token + 1) * dim];
        for (accumulated, value) in row.iter_mut().zip(contribution.iter()) {
            *accumulated += *value;
        }
    }

    out.copy_from_slice(&scratch.routed[..tokens * dim]);
    Ok(())
}

/// The reference MoE block: the routed sum followed by the dense shared expert (model.py:903).
///
/// # Errors
/// The shape and weight-read errors of [routed_forward] and [add_shared_expert].
pub fn moe_forward(
    cfg: &ModelConfig,
    prefix: &str,
    x: &[f32],
    src: &dyn WeightSource,
    limit: usize,
    scratch: &mut MoeScratch,
    out: &mut [f32],
) -> Result<(), EngineError> {
    if cfg.stated().bf16_stream {
        return stated_ffn_forward(cfg, prefix, x, src, limit, scratch, out, ExpertBody::Shared);
    }
    routed_forward(cfg, prefix, x, src, limit, scratch, out)?;
    if cfg.n_shared_experts == 0 {
        return Ok(());
    }
    if !cfg.stated().shared_gate {
        return add_shared_expert(cfg, prefix, x, src, limit, scratch, out);
    }
    // A gated shared expert: its output scaled per token by sigmoid(gate . x), the dot summed
    // in column order from zero, then added to the routed sum (Qwen's `moe_forward`).
    let dim = cfg.dim;
    let mut shared = vec![0.0f32; out.len()];
    add_shared_expert(cfg, prefix, x, src, limit, scratch, &mut shared)?;
    let name = format!("{prefix}.ffn.shared_gate.weight");
    let gate = linalg::decode_by_name(src, &name, limit)?;
    if gate.len() != dim {
        return Err(shape_error(
            &name,
            format!("a [1, {dim}] gate row, got {} values", gate.len()),
        ));
    }
    for ((row, input), expert) in out
        .chunks_exact_mut(dim)
        .zip(x.chunks_exact(dim))
        .zip(shared.chunks_exact(dim))
    {
        let scale = sparkflash_weights::lowrank_hyper::sigmoid(
            sparkflash_weights::lowrank_hyper::matvec(&gate, input)[0],
        );
        for (value, add) in row.iter_mut().zip(expert) {
            *value += scale * add;
        }
    }
    Ok(())
}

/// A dense-FFN block ([ModelConfig::dense_ffn_layers]): `out = w2(silu(w1 x) * w3 x)` per
/// token, the shared expert's arithmetic ([expert_body]) on the block's own `{{prefix}}.ffn`
/// weights. `local_inter` is a TP rank's slice of the width (its partial, summed by the caller).
///
/// # Errors
/// A shape that is not whole tokens, or a weight the source refuses.
#[allow(clippy::too_many_arguments)]
pub fn dense_mlp_forward(
    cfg: &ModelConfig,
    prefix: &str,
    x: &[f32],
    src: &dyn WeightSource,
    limit: usize,
    scratch: &mut MoeScratch,
    out: &mut [f32],
    local_inter: Option<usize>,
) -> Result<(), EngineError> {
    let dim = cfg.dim;
    if dim == 0 || !x.len().is_multiple_of(dim) || out.len() != x.len() {
        return Err(shape_error(
            "the dense MLP",
            format!(
                "dim {dim}, {} input values and {} output values do not describe whole tokens",
                x.len(),
                out.len()
            ),
        ));
    }
    if cfg.stated().bf16_stream {
        if local_inter.is_some() {
            return Err(shape_error(
                "the dense MLP",
                "a stated BF16 stream runs the whole MLP on one host; a rank's slice is the release's".to_owned(),
            ));
        }
        return stated_ffn_forward(cfg, prefix, x, src, limit, scratch, out, ExpertBody::Dense);
    }
    let dense = scratch.read_expert(cfg, src, prefix, ExpertBody::Dense, limit, local_inter)?;
    for (row, input) in out.chunks_exact_mut(dim).zip(x.chunks_exact(dim)) {
        expert_body(
            cfg,
            input,
            &dense,
            1.0,
            &mut scratch.gate_branch,
            &mut scratch.up_branch,
            &mut scratch.expert_out,
        )?;
        row.copy_from_slice(&scratch.expert_out);
    }
    Ok(())
}

/// One expert body in the producer's types (a stated BF16 stream, [stated]): each projection
/// quantises its input on the stated activation tiles and returns BF16, the clamped gate's SiLU
/// and its product with the up branch are BF16, and a routed choice's output is multiplied by its
/// BF16 weight after the down projection, as the release's FP8 experts do
/// (`finegrained_fp8.py`, `fp8_grouped_mm_experts_forward`). `base` names the body's weights.
/// Interleaved gate and up rows are one BF16 projection; the softcapped SwiGLU is f32 rounded
/// once; the release's activation rules quantise both projections' inputs (activations follow the release's recipe, D127; BF16 where the producer is BF16, D128).
#[allow(clippy::too_many_arguments)] // one body's operands, as [expert_body] takes them
fn stated_expert_body(
    cfg: &ModelConfig,
    src: &dyn WeightSource,
    base: &str,
    row: &[f32],
    expert: &ExpertWeights,
    weight: Option<f32>,
    (gate_branch, up_branch): (&mut [f32], &mut [f32]),
    out: &mut [f32],
) -> Result<(), EngineError> {
    let (dim, inter) = (cfg.dim, expert.inter);
    let bf16 = crate::quant::bf16_round;
    // The release's activation rule on the gate/up input (D127: activations follow the release's recipe), on the BF16 row: a static rule
    // quantises the gate's and the up's inputs under their own scales (N3).
    let (row, up_row) = Activation::gate_up_inputs(expert.activation, row, true)?;
    let row = &row[..];
    match &expert.gate_up {
        GateUp::Split { w1, w3 } => {
            stated::project_view(
                cfg,
                src,
                w1,
                &format!("{base}.w1.weight"),
                (inter, dim),
                row,
                &mut gate_branch[..inter],
            )?;
            stated::project_view(
                cfg,
                src,
                w3,
                &format!("{base}.w3.weight"),
                (inter, dim),
                up_row.as_deref().unwrap_or(row),
                &mut up_branch[..inter],
            )?;
        }
        GateUp::Interleaved(w13) => {
            if 2 * inter > gate_branch.len() {
                return Err(shape_error(
                    base,
                    format!(
                        "interleaved gate and up rows of {} do not fit the scratch",
                        2 * inter
                    ),
                ));
            }
            // One BF16 gate_up output (`modeling_inkling2.py` 664), parted as [expert_body]
            // parts it.
            stated::project_view(
                cfg,
                src,
                w13,
                &format!("{base}.w13.weight"),
                (2 * inter, dim),
                row,
                &mut gate_branch[..2 * inter],
            )?;
            for column in 0..inter {
                up_branch[column] = gate_branch[2 * column + 1];
                gate_branch[column] = gate_branch[2 * column];
            }
        }
    }
    let (gate, up) = (&mut gate_branch[..inter], &mut up_branch[..inter]);
    if cfg.softcaps.is_some() {
        // The softcapped SwiGLU runs in f32 and returns its BF16 input's type once
        // (`modeling_inkling2.py` 638-640).
        swiglu(cfg, gate, up)?;
        stated::round_bf16(gate);
    } else {
        let limit = cfg.swiglu_limit as f32;
        for (gate, up) in gate.iter_mut().zip(up.iter()) {
            let (clamped_gate, clamped_up) = if limit > 0.0 {
                (gate.min(limit), up.clamp(-limit, limit))
            } else {
                (*gate, *up)
            };
            *gate = bf16(bf16(linalg::silu(clamped_gate)) * clamped_up);
        }
    }
    if let Some(activation) = expert.activation {
        activation.apply(Activation::DOWN, gate, true)?;
    }
    stated::project_view(
        cfg,
        src,
        &expert.w2,
        &format!("{base}.w2.weight"),
        (dim, inter),
        gate,
        &mut out[..dim],
    )?;
    if let Some(weight) = weight {
        // The FP8 grouped-mm body multiplies in BF16 (`finegrained_fp8.py:694`), as does a
        // router whose weights take its BF16 logits' type (`modeling_qwen4_exp.py` 968, 990); the
        // plain BF16 grouped-mm body (`moe.py:523-535`) multiplies in f32 and sums in f32 before
        // casting once to BF16.
        let wiring = cfg.stated();
        if wiring.activation_tile != 0 || wiring.typed_router || wiring.bf16_router_logits {
            let weight = bf16(weight);
            for value in &mut out[..dim] {
                *value = bf16(*value * weight);
            }
        } else {
            for value in &mut out[..dim] {
                *value *= weight;
            }
        }
    }
    Ok(())
}

/// The FFN block in the producer's types: a dense block's one MLP ([ExpertBody::Dense]), or the
/// routed experts and the shared one ([ExpertBody::Shared]). The router is the release's (f32
/// scores, `noaux_tc`); each choice's weighted output is BF16, the choices of a token are summed
/// in f32 and rounded once, and the shared expert's BF16 output is added in BF16 (a stack with
/// no shared expert casts the sum once).
#[allow(clippy::too_many_arguments)] // the FFN's operands, as [moe_forward] takes them
fn stated_ffn_forward(
    cfg: &ModelConfig,
    prefix: &str,
    x: &[f32],
    src: &dyn WeightSource,
    limit: usize,
    scratch: &mut MoeScratch,
    out: &mut [f32],
    body: ExpertBody,
) -> Result<(), EngineError> {
    let dim = cfg.dim;
    if dim == 0 || !x.len().is_multiple_of(dim) || out.len() != x.len() {
        return Err(shape_error(
            "the stated FFN",
            format!(
                "dim {dim}, {} input values and {} output values do not describe whole tokens",
                x.len(),
                out.len()
            ),
        ));
    }
    let tokens = x.len() / dim;
    let bf16 = crate::quant::bf16_round;
    let mut expert_out = vec![0.0f32; dim];
    if matches!(body, ExpertBody::Dense) {
        let dense = scratch.read_expert(cfg, src, prefix, ExpertBody::Dense, limit, None)?;
        let base = scratch.base.clone();
        for (row, input) in out.chunks_exact_mut(dim).zip(x.chunks_exact(dim)) {
            stated_expert_body(
                cfg,
                src,
                &base,
                input,
                &dense,
                None,
                (&mut scratch.gate_branch, &mut scratch.up_branch),
                row,
            )?;
        }
        return Ok(());
    }
    let (n_routed, _) = counts(cfg, prefix)?;
    scratch.name.clear();
    write!(scratch.name, "{prefix}.ffn.gate.weight")
        .expect("a String cannot fail to be written to");
    let gate = WeightView::read_plain(src, &scratch.name, n_routed, dim, limit)?;
    scratch.name.clear();
    write!(scratch.name, "{prefix}.ffn.gate.bias").expect("a String cannot fail to be written to");
    let bias = selection_bias(cfg, src, &scratch.name, n_routed, limit)?;
    if bias.len() != n_routed || scratch.scores.len() < n_routed {
        return Err(shape_error(
            &scratch.name,
            format!(
                "{n_routed} experts need {n_routed} biases and scores, got {} and {}",
                bias.len(),
                scratch.scores.len()
            ),
        ));
    }
    scratch.choices.clear();
    {
        let mut routing = Routing {
            scores: &mut scratch.scores[..n_routed],
            selected: &mut scratch.selected,
        };
        for token in 0..tokens {
            let row = &x[token * dim..][..dim];
            // Logits rounded to BF16 before the score function: a router whose weights take its
            // logits' type, or one whose logits the layout states BF16 (`moe.router_logits`).
            if cfg.stated().typed_router || cfg.stated().bf16_router_logits {
                routing.run_typed(cfg, prefix, row, &gate, &bias)?;
            } else {
                routing.run_with_gate(cfg, prefix, row, &gate, &bias, None)?;
            }
            for &(expert, weight) in routing.selected.iter() {
                scratch.choices.push((token, expert, weight));
            }
        }
    }
    scratch
        .choices
        .sort_unstable_by_key(|(token, expert, _)| (*expert, *token));
    let mut routed = vec![0.0f32; tokens * dim];
    let choices = std::mem::take(&mut scratch.choices);
    for (expert, start, end) in expert_groups(&choices) {
        let weights =
            scratch.read_expert(cfg, src, prefix, ExpertBody::Routed(expert), limit, None)?;
        let base = scratch.base.clone();
        for &(token, _, weight) in &choices[start..end] {
            stated_expert_body(
                cfg,
                src,
                &base,
                &x[token * dim..][..dim],
                &weights,
                Some(weight),
                (&mut scratch.gate_branch, &mut scratch.up_branch),
                &mut expert_out,
            )?;
            let row = routed[token * dim..][..dim].iter_mut().zip(&expert_out);
            if cfg.stated().bf16_combine {
                // Each weighted output added into the token's BF16 row in ascending expert order,
                // every add rounding (`index_add_` on a BF16 tensor, `moe.combine = bfloat16`).
                for (sum, value) in row {
                    *sum = bf16(*sum + value);
                }
            } else {
                for (sum, value) in row {
                    *sum += value;
                }
            }
        }
    }
    scratch.choices = choices;
    if cfg.stated().scale_routed_sum {
        // The route scale on the combined BF16 row, in BF16 (`moe.route_scale = routed_sum`).
        let scale = cfg.route_scale as f32;
        for sum in &mut routed {
            *sum = bf16(bf16(*sum) * scale);
        }
    }
    if cfg.n_shared_experts == 0 {
        // No shared expert: the f32 sum is cast once (`modeling_inkling2.py` 676).
        for (slot, sum) in out.iter_mut().zip(&routed) {
            *slot = bf16(*sum);
        }
        return Ok(());
    }
    let shared = scratch.read_expert(cfg, src, prefix, ExpertBody::Shared, limit, None)?;
    let base = scratch.base.clone();
    // A gated shared expert's BF16 output is scaled by its BF16 gate's BF16 sigmoid, in BF16
    // (`modeling_qwen4_exp.py` 1010).
    let shared_gate = if cfg.stated().shared_gate {
        let name = format!("{prefix}.ffn.shared_gate.weight");
        let gate = linalg::decode_by_name(src, &name, limit)?;
        if gate.len() != dim {
            return Err(shape_error(
                &name,
                format!("a [1, {dim}] gate row, got {} values", gate.len()),
            ));
        }
        Some(gate)
    } else {
        None
    };
    for token in 0..tokens {
        let input = &x[token * dim..][..dim];
        stated_expert_body(
            cfg,
            src,
            &base,
            input,
            &shared,
            None,
            (&mut scratch.gate_branch, &mut scratch.up_branch),
            &mut expert_out,
        )?;
        if let Some(gate) = &shared_gate {
            let scale = bf16(sparkflash_weights::lowrank_hyper::sigmoid(bf16(
                sparkflash_weights::lowrank_hyper::matvec(gate, input)[0],
            )));
            for value in &mut expert_out {
                *value = bf16(*value * scale);
            }
        }
        let row = &mut out[token * dim..][..dim];
        for ((slot, sum), value) in row.iter_mut().zip(&routed[token * dim..]).zip(&expert_out) {
            *slot = bf16(bf16(*sum) + value);
        }
    }
    Ok(())
}

/// Adds the dense shared expert to an already-computed routed contribution (the c4b device path).
///
/// The runtime order is the reference's: the shared expert runs on the same input after the routed
/// sum, and each token's row gets exactly one `+=` of [expert_body]'s output. The device backend
/// computes the routed contribution on device and calls this host seam for the shared expert.
pub fn add_shared_expert(
    cfg: &ModelConfig,
    prefix: &str,
    x: &[f32],
    src: &dyn WeightSource,
    limit: usize,
    scratch: &mut MoeScratch,
    out: &mut [f32],
) -> Result<(), EngineError> {
    let dim = cfg.dim;
    if dim == 0 || !x.len().is_multiple_of(dim) || out.len() != x.len() {
        return Err(shape_error(
            "the shared-expert seam",
            format!(
                "dim {dim}, {} input values and {} output values do not describe whole tokens",
                x.len(),
                out.len()
            ),
        ));
    }
    // A stack without a shared expert adds nothing here (`n_shared_experts = 0`).
    if cfg.n_shared_experts == 0 {
        return Ok(());
    }
    let tokens = x.len() / dim;
    let shared = scratch.read_expert(cfg, src, prefix, ExpertBody::Shared, limit, None)?;
    // Same guard as the routed experts: a fused shared expert must run outside a worker pool.
    let shared_fused = !matches!(shared.split(prefix)?.0, WeightView::F32(_));
    let shared_workers = if shared_fused {
        1
    } else {
        reference_threads().min(tokens).max(1)
    };
    if shared_workers <= 1 {
        for token in 0..tokens {
            expert_body(
                cfg,
                &x[token * dim..(token + 1) * dim],
                &shared,
                1.0,
                &mut scratch.gate_branch,
                &mut scratch.up_branch,
                &mut scratch.expert_out,
            )?;
            let row = &mut out[token * dim..(token + 1) * dim];
            for (accumulated, value) in row.iter_mut().zip(scratch.expert_out.iter()) {
                *accumulated += *value;
            }
        }
        return Ok(());
    }
    let rows_per_chunk = tokens.div_ceil(shared_workers);
    let mut rest = out;
    let mut row_blocks: Vec<&mut [f32]> = Vec::with_capacity(shared_workers);
    while !rest.is_empty() {
        let take = (rows_per_chunk * dim).min(rest.len());
        let (head, tail) = rest.split_at_mut(take);
        row_blocks.push(head);
        rest = tail;
    }
    std::thread::scope(|scope| -> Result<(), EngineError> {
        let mut handles = Vec::with_capacity(row_blocks.len());
        for (block_index, rows) in row_blocks.into_iter().enumerate() {
            let first_token = block_index * rows_per_chunk;
            let shared = &shared;
            handles.push(scope.spawn(move || -> Result<(), EngineError> {
                enter_worker();
                let mut local = MoeScratch::for_config(cfg);
                let mut buffer = vec![0.0f32; cfg.dim];
                for (local_token, row) in rows.chunks_mut(dim).enumerate() {
                    let token = first_token + local_token;
                    expert_body(
                        cfg,
                        &x[token * dim..(token + 1) * dim],
                        shared,
                        1.0,
                        &mut local.gate_branch,
                        &mut local.up_branch,
                        &mut buffer,
                    )?;
                    for (accumulated, value) in row.iter_mut().zip(buffer.iter()) {
                        *accumulated += *value;
                    }
                }
                Ok(())
            }));
        }
        for handle in handles {
            handle
                .join()
                .expect("a reference shared-expert worker panicked")?;
        }
        Ok(())
    })?;
    Ok(())
}

/// The f32 reference shared-expert rows, written into a caller buffer instead of added into out.
///
/// [add_shared_expert] is the fused default arm; this seam exists because the native-rounding
/// evidence has to hash the row and compare the released rounding arm against the f32 one without
/// changing what the default arm computes. The rows are exactly the values [add_shared_expert]
/// adds, written with assignment instead of the final add.
pub fn shared_expert_rows(
    cfg: &ModelConfig,
    prefix: &str,
    x: &[f32],
    src: &dyn WeightSource,
    limit: usize,
    scratch: &mut MoeScratch,
    rows: &mut [f32],
) -> Result<(), EngineError> {
    let dim = cfg.dim;
    if dim == 0 || !x.len().is_multiple_of(dim) || rows.len() != x.len() {
        return Err(shape_error(
            "the shared-expert rows",
            format!(
                "dim {dim}, {} input values and {} row slots do not describe whole tokens",
                x.len(),
                rows.len()
            ),
        ));
    }
    // A stack without a shared expert adds nothing here (`n_shared_experts = 0`).
    if cfg.n_shared_experts == 0 {
        rows.fill(0.0);
        return Ok(());
    }
    let tokens = x.len() / dim;
    let shared = scratch.read_expert(cfg, src, prefix, ExpertBody::Shared, limit, None)?;
    for token in 0..tokens {
        expert_body(
            cfg,
            &x[token * dim..(token + 1) * dim],
            &shared,
            1.0,
            &mut scratch.gate_branch,
            &mut scratch.up_branch,
            &mut scratch.expert_out,
        )?;
        rows[token * dim..(token + 1) * dim].copy_from_slice(&scratch.expert_out[..dim]);
    }
    Ok(())
}

/// One released native Linear over the shared expert's coded FP8 store (model.py:181-204,
/// 210-236): the activation is FP8-E4M3 with one E8M0 scale per 32 values, the accumulation is
/// f32 against the coded weight, and the output is BF16. The input must already hold the stream's
/// BF16 values; only the released F8-E4M3 32x32 store is accepted.
fn native_linear(
    weight: &WeightView<'_>,
    grid: ScaleGrid,
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<(), EngineError> {
    let released_store = matches!(
        weight,
        WeightView::Coded { dtype, grid: weight_grid, .. }
            if *dtype == DType::F8E4M3 && *weight_grid == grid
    );
    if !released_store {
        return Err(shape_error(
            "the native shared expert",
            "the shared Expert's body reads F8-E4M3 weights on the checkpoint's own scale grid; this source does not store them that way".to_owned(),
        ));
    }
    let quantised = crate::quant::quantize_activation_fp8(x)?;
    let dequantised = quantised.dequantize();
    weight.matmul(out, &dequantised, rows, cols, 1)?;
    for value in out.iter_mut() {
        *value = crate::quant::bf16_round(*value);
    }
    Ok(())
}

/// Adds the released native shared expert (model.py:887, 903, 841-851).
///
/// The shared Expert's storage dtype is the default F8-E4M3 with a 32x32 E8M0 grid, so every
/// Linear quantises its activation to FP8 with ue8m0 scales, accumulates in f32 and returns BF16;
/// the SwiGLU clamps follow [ModelConfig::swiglu_limit] and the SwiGLU activation is BF16 before
/// the down projection (model.py:845-850). The row added here is therefore a BF16 row - the addend
/// the released MoE adds before its own single output round - which is why the combine arm can
/// consume it directly.
pub fn add_shared_expert_native(
    cfg: &ModelConfig,
    prefix: &str,
    x: &[f32],
    src: &dyn WeightSource,
    limit: usize,
    scratch: &mut MoeScratch,
    out: &mut [f32],
) -> Result<(), EngineError> {
    let dim = cfg.dim;
    if dim == 0 || !x.len().is_multiple_of(dim) || out.len() != x.len() {
        return Err(shape_error(
            "the native shared-expert seam",
            format!(
                "dim {dim}, {} input values and {} output values do not describe whole tokens",
                x.len(),
                out.len()
            ),
        ));
    }
    // A stack without a shared expert adds nothing here (`n_shared_experts = 0`).
    if cfg.n_shared_experts == 0 {
        return Ok(());
    }
    let tokens = x.len() / dim;
    let shared = scratch.read_expert(cfg, src, prefix, ExpertBody::Shared, limit, None)?;
    let inter = shared.inter;
    if inter > scratch.gate_branch.len() || inter > scratch.up_branch.len() {
        return Err(shape_error(
            "the native shared expert",
            format!("an intermediate width of {inter} does not fit the scratch"),
        ));
    }
    let mut stream = vec![0.0f32; dim];
    let mut activation = vec![0.0f32; inter];
    for token in 0..tokens {
        let input = &x[token * dim..(token + 1) * dim];
        for (slot, value) in stream.iter_mut().zip(input) {
            *slot = crate::quant::bf16_round(*value);
        }
        let (w1, w3) = shared.split(prefix)?;
        native_linear(
            w1,
            cfg.dense_grid().unwrap_or(ScaleGrid::Block32),
            &stream,
            &mut scratch.gate_branch[..inter],
            inter,
            dim,
        )?;
        native_linear(
            w3,
            cfg.dense_grid().unwrap_or(ScaleGrid::Block32),
            &stream,
            &mut scratch.up_branch[..inter],
            inter,
            dim,
        )?;
        swiglu(
            cfg,
            &mut scratch.gate_branch[..inter],
            &scratch.up_branch[..inter],
        )?;
        for (slot, value) in activation.iter_mut().zip(&scratch.gate_branch[..inter]) {
            *slot = crate::quant::bf16_round(*value);
        }
        native_linear(
            &shared.w2,
            cfg.dense_grid().unwrap_or(ScaleGrid::Block32),
            &activation,
            &mut scratch.expert_out[..dim],
            dim,
            inter,
        )?;
        let row = &mut out[token * dim..(token + 1) * dim];
        for (accumulated, value) in row.iter_mut().zip(&scratch.expert_out[..dim]) {
            *accumulated += *value;
        }
    }
    Ok(())
}

/// One contiguous run of a routed expert in the expert-major choice order:
/// `(expert, first_choice, end_choice)`.
type ChoiceGroup = (usize, usize, usize);

/// One worker's slice of the routed contribution buffer and the groups that fill it.
type RoutedBlock<'a> = (&'a mut [f32], &'a [ChoiceGroup]);

/// The per-chunk inputs [compute_routed] needs that do not change between workers.
struct RoutedPass<'a> {
    cfg: &'a ModelConfig,
    prefix: &'a str,
    x: &'a [f32],
    src: &'a dyn WeightSource,
    limit: usize,
    choices: &'a [(usize, usize, f32)],
    /// The sharded intermediate width, when the caller is one TP rank.
    local_inter: Option<usize>,
}

/// The contiguous runs of one expert in the expert-major choice order.
///
/// Each run is `(expert, first_choice, end_choice)`; runs are ascending by expert and together
/// cover every choice exactly once.
fn expert_groups(choices: &[(usize, usize, f32)]) -> Vec<ChoiceGroup> {
    let mut groups = Vec::new();
    let mut start = 0;
    while start < choices.len() {
        let expert = choices[start].1;
        let mut end = start + 1;
        while end < choices.len() && choices[end].1 == expert {
            end += 1;
        }
        groups.push((expert, start, end));
        start = end;
    }
    groups
}

/// Computes the expert outputs for one run of [expert_groups] into `contrib`.
///
/// `contrib` is one `dim`-wide row per choice in `groups`, in choice order; the first group's
/// choice index is the base. This is the body that fills the routed contribution buffer, whether
/// the run is a whole layer (serial path) or one worker's slice of it (parallel path).
fn compute_routed(
    pass: &RoutedPass<'_>,
    groups: &[ChoiceGroup],
    contrib: &mut [f32],
) -> Result<(), EngineError> {
    let dim = pass.cfg.dim;
    let base = groups.first().map_or(0, |group| group.1);
    let mut local = MoeScratch::for_config(pass.cfg);
    for &(expert, start, end) in groups {
        let weights = local.read_expert(
            pass.cfg,
            pass.src,
            pass.prefix,
            ExpertBody::Routed(expert),
            pass.limit,
            pass.local_inter,
        )?;
        for (local_choice, &(token, _, weight)) in pass.choices[start..end].iter().enumerate() {
            expert_body(
                pass.cfg,
                &pass.x[token * dim..(token + 1) * dim],
                &weights,
                weight,
                &mut local.gate_branch,
                &mut local.up_branch,
                &mut local.expert_out,
            )?;
            let offset = (start + local_choice - base) * dim;
            contrib[offset..offset + dim].copy_from_slice(&local.expert_out[..dim]);
        }
    }
    Ok(())
}

/// The routed and activated expert counts of the block a prefix names.
fn counts(cfg: &ModelConfig, prefix: &str) -> Result<(usize, usize), EngineError> {
    let layer = layer_index(cfg, prefix)?;
    Ok(cfg.moe_config(layer))
}

/// The plan index a block prefix names: `layers.{{i}}` is backbone block `i` and `mtp.{{N}}` is
/// DSpark stage `N`, which [crate::config::ModelConfig::moe_config] numbers `n_layers + N`.
fn layer_index(cfg: &ModelConfig, prefix: &str) -> Result<usize, EngineError> {
    if let Some(rest) = prefix.strip_prefix("layers.") {
        return match rest.parse::<usize>() {
            Ok(layer) if layer < cfg.n_layers => Ok(layer),
            _ => Err(shape_error(
                "a block prefix",
                format!(
                    "{prefix:?} is not one of the {} backbone layers",
                    cfg.n_layers
                ),
            )),
        };
    }
    if let Some(rest) = prefix.strip_prefix("mtp.") {
        return match rest.parse::<usize>() {
            Ok(stage) if stage < cfg.n_mtp_layers => Ok(cfg.n_layers + stage),
            _ => Err(shape_error(
                "a block prefix",
                format!(
                    "{prefix:?} is not one of the {} DSpark stages",
                    cfg.n_mtp_layers
                ),
            )),
        };
    }
    Err(shape_error(
        "a block prefix",
        format!("{prefix:?} is neither layers.{{i}} nor mtp.{{N}}"),
    ))
}

/// `F.softplus(x)` with `beta = 1` and PyTorch's threshold of 20 (model.py:816-817).
pub(crate) fn softplus(x: f32) -> f32 {
    if x > SOFTPLUS_THRESHOLD {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// `silu(clamp(gate, max = swiglu_limit)) * clamp(up, +-swiglu_limit)`, in place in `gate_branch`.
///
/// The gate branch is clamped on one side only and the up branch on both, which the specification
/// spells out from model.py:845-847 and which the tests pin: a gate of `-448` is *not* clamped up to
/// `-10`.
///
/// Both clamps sit inside the reference's `if self.swiglu_limit > 0` (model.py:845), so a
/// non-positive limit means NO clamp and the branches pass through unchanged: with `0` the module
/// used to clamp the up branch to zero and zero the whole expert, and the reference does not. A NaN
/// limit is not greater than zero either, so it takes the same branch the reference gives it.
///
/// # Errors
///
/// [EngineError::Shape] when the two branches differ in length.
fn swiglu(
    cfg: &ModelConfig,
    gate_branch: &mut [f32],
    up_branch: &[f32],
) -> Result<(), EngineError> {
    if gate_branch.len() != up_branch.len() {
        return Err(shape_error(
            "the SwiGLU",
            format!(
                "{} gate values against {} up values",
                gate_branch.len(),
                up_branch.len()
            ),
        ));
    }
    // The softcapped form (doc 09 M): each branch capped by `c * tanh(x / c)`, the SiLU's sigmoid
    // over the uncapped gate, multiplied in the producer's order (capped gate times sigmoid, then
    // the capped up). A cap of zero leaves its branch as it is.
    if let Some(caps) = cfg.softcaps {
        let cap = |value: f32, cap: f32| {
            if cap.is_finite() {
                (value / cap).tanh() * cap
            } else {
                value
            }
        };
        let (gate_cap, up_cap) = (caps.gate as f32, caps.up as f32);
        for (gate, up) in gate_branch.iter_mut().zip(up_branch.iter()) {
            let uncapped = *gate;
            *gate = cap(uncapped, gate_cap) * (1.0 / (1.0 + (-uncapped).exp())) * cap(*up, up_cap);
        }
        return Ok(());
    }
    let limit = cfg.swiglu_limit as f32;
    if limit > 0.0 {
        for (gate, up) in gate_branch.iter_mut().zip(up_branch.iter()) {
            let clamped_gate = gate.min(limit);
            let clamped_up = up.clamp(-limit, limit);
            *gate = linalg::silu(clamped_gate) * clamped_up;
        }
    } else {
        for (gate, up) in gate_branch.iter_mut().zip(up_branch.iter()) {
            *gate = linalg::silu(*gate) * *up;
        }
    }
    Ok(())
}

/// Reads `{{base}}.{{leaf}}.weight` and `{{base}}.{{leaf}}.scale`, decodes both, and multiplies the
/// weight by its grid ([crate::linalg::apply_scales]).
///
/// # Errors
///
/// [EngineError::Shape] when the decoded weight is not the declared geometry, plus whatever
/// [crate::linalg::decode_by_name] and [crate::linalg::apply_scales] report.
fn read_weight<'a>(
    src: &'a dyn WeightSource,
    name: &mut String,
    base: &str,
    leaf: &str,
    geometry: &WeightGeometry,
    limit: usize,
) -> Result<WeightView<'a>, EngineError> {
    // The view reads `{name}.weight` and `{name}.scale` itself and keeps the stored rep when the
    // source is coded, so a routed expert is never materialised as f32 on the release path.
    name.clear();
    write!(name, "{base}.{leaf}").expect("a String cannot fail to be written to");
    let mut view = WeightView::read_optional_scale(
        src,
        name,
        geometry.rows,
        geometry.cols,
        geometry.grid,
        limit,
    )?;
    let factor = tensor_wide_factor(src, name, geometry.wide, limit)?;
    view.scale_all(factor);
    Ok(view)
}

/// The one f32 a tensor-wide convention multiplies a matrix by.
///
/// Qwen's weight global is `weight_scale_2`; its `input_scale` is the activation's static
/// global and is carried beside it, not applied to the weight (the W4A16 reference multiplies an
/// f32 activation). Inkling's is `amax / outer_scale_denominator`; the denominator already
/// carries the 6 x 448 block rescale. A convention whose companions are absent is refused rather
/// than decoded with one.
fn tensor_wide_factor(
    src: &dyn WeightSource,
    name: &str,
    wide: sparkflash_model::format::NvFp4Wide,
    limit: usize,
) -> Result<f32, EngineError> {
    let Some([first, second]) = wide.leaves() else {
        return Ok(1.0);
    };
    let first = linalg::decode_by_name(src, &format!("{name}.{first}"), limit)?;
    let second = linalg::decode_by_name(src, &format!("{name}.{second}"), limit)?;
    Ok(wide.factor(
        first.first().copied().unwrap_or(0.0),
        second.first().copied().unwrap_or(1.0),
    ))
}

/// A shape refusal naming the operation that could not be applied.
fn shape_error(what: &str, detail: String) -> EngineError {
    EngineError::Shape {
        what: what.to_owned(),
        detail,
    }
}
#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::dtype::{DType, dense_scale_shape, expert_scale_shape};
    use crate::linalg::REFERENCE_TENSOR_LIMIT;
    use crate::quant;
    use crate::synthetic::SyntheticWeights;
    use crate::tensor::{TensorPlan, TensorSpec};
    use crate::weights::WeightError;

    /// The element limit the reference pass uses by default: these tests pass it explicitly because
    /// [moe_forward] now takes the caller's bound, and the reference engine's default is
    /// [crate::linalg::REFERENCE_TENSOR_LIMIT].
    const BIG: usize = REFERENCE_TENSOR_LIMIT;

    /// A weight source a test builds tensor by tensor: the dtype and logical shape it declares and
    /// the bytes it hands back, so a test states a value instead of deriving one.
    #[derive(Default)]
    struct Hand {
        tensors: BTreeMap<String, (DType, Vec<usize>, Vec<u8>)>,
    }

    impl Hand {
        /// One tensor with the bytes the caller computed.
        fn with(mut self, name: &str, dtype: DType, shape: &[usize], bytes: Vec<u8>) -> Self {
            self.tensors
                .insert(name.to_owned(), (dtype, shape.to_vec(), bytes));
            self
        }

        /// An FP8 dense weight `[rows, cols]` with a `1.0` `Block32` grid: the shared expert's
        /// storage, one scale per 32x32 block (section 6 point 2 of the specification).
        fn dense(self, base: &str, rows: usize, cols: usize, values: &[f32]) -> Self {
            let scales = dense_scale_shape(rows, cols);
            self.with(
                &format!("{base}.weight"),
                DType::F8E4M3,
                &[rows, cols],
                fp8_bytes(values),
            )
            .with(
                &format!("{base}.scale"),
                DType::F8E8M0,
                &scales,
                unit_scales(scales),
            )
        }

        /// An FP4 routed expert weight `[rows, cols]` with a `1.0` `PerRow32` grid: one scale per 32
        /// elements along K, per output row (kernel.py:582).
        fn expert(self, base: &str, rows: usize, cols: usize, values: &[f32]) -> Self {
            let scales = expert_scale_shape(rows, cols);
            self.with(
                &format!("{base}.weight"),
                DType::F4E2M1,
                &[rows, cols],
                fp4_bytes(values),
            )
            .with(
                &format!("{base}.scale"),
                DType::F8E8M0,
                &scales,
                unit_scales(scales),
            )
        }

        /// A row-scaled MXFP8 routed expert weight `[rows, cols]` with a `1.0` `PerRow32`
        /// plane: one scale a row, every 32 values along K.
        fn expert_row(self, base: &str, rows: usize, cols: usize, values: &[f32]) -> Self {
            let scales = [rows, cols / 32];
            self.with(
                &format!("{base}.weight"),
                DType::F8E4M3,
                &[rows, cols],
                fp8_bytes(values),
            )
            .with(
                &format!("{base}.scale"),
                DType::F8E8M0,
                &scales,
                unit_scales(scales),
            )
        }

        /// The gate weight, which the checkpoint stores BF16 and unquantised.
        fn gate(self, prefix: &str, n_routed: usize, dim: usize, values: &[f32]) -> Self {
            self.with(
                &format!("{prefix}.ffn.gate.weight"),
                DType::BF16,
                &[n_routed, dim],
                bf16_bytes(values),
            )
        }

        /// The noaux selection bias, which is F32.
        fn bias(self, prefix: &str, n_routed: usize, values: &[f32]) -> Self {
            self.with(
                &format!("{prefix}.ffn.gate.bias"),
                DType::F32,
                &[n_routed],
                f32_bytes(values),
            )
        }
    }

    impl WeightSource for Hand {
        fn names(&self) -> Vec<String> {
            self.tensors.keys().cloned().collect()
        }

        fn spec(&self, name: &str) -> Result<TensorSpec, WeightError> {
            match self.tensors.get(name) {
                Some((dtype, shape, _)) => Ok(TensorSpec {
                    name: name.to_owned(),
                    dtype: *dtype,
                    shape: shape.clone(),
                }),
                None => Err(WeightError::Missing {
                    name: name.to_owned(),
                }),
            }
        }

        fn read(&self, name: &str) -> Result<Vec<u8>, WeightError> {
            match self.tensors.get(name) {
                Some((_, _, bytes)) => Ok(bytes.clone()),
                None => Err(WeightError::Missing {
                    name: name.to_owned(),
                }),
            }
        }
    }

    /// The bytes of one F32 tensor.
    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    /// The bytes of one BF16 tensor. Every value these tests use is exactly representable in BF16,
    /// which [crate::quant::decode_bf16] is separately tested to read.
    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    /// The bytes of one FP8 E4M3 tensor, through the crate's own encoder.
    fn fp8_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .map(|value| quant::e4m3_encode(*value))
            .collect()
    }

    /// The bytes of one FP4 E2M1 tensor, two values per byte with the even index in the low nibble
    /// ([crate::quant::f4e2m1_pair_to_f32]).
    fn fp4_bytes(values: &[f32]) -> Vec<u8> {
        values
            .chunks(2)
            .map(|pair| {
                let low = quant::f4e2m1_encode(pair[0]);
                let high = pair.get(1).map_or(0, |value| quant::f4e2m1_encode(*value));
                low | (high << 4)
            })
            .collect()
    }

    /// A grid of E8M0 `1.0` scales, checked against the decoder rather than assumed.
    fn unit_scales(shape: [usize; 2]) -> Vec<u8> {
        let code = quant::e8m0_encode_ceil(1.0);
        assert_eq!(quant::decode_f8e8m0(&[code]), vec![1.0], "the unit scale");
        vec![code; shape[0] * shape[1]]
    }

    /// A gate row with `score` at `column` and zero elsewhere.
    fn gate_row(dim: usize, column: usize, score: f32) -> Vec<f32> {
        let mut row = vec![0.0f32; dim];
        row[column] = score;
        row
    }

    /// A block whose routed expert `e` reads the input element `reads[e]` as an identity
    /// (`w1 = w3 = 1` at `[0][column]`, `w2 = 1` at `[0][0]`) and whose other weights are zero. The
    /// gate rows and their raw scores come from `gate_rows`. The shared expert is zeroed, because
    /// the block always reads it; a test that wants a real one calls [with_shared] again and the
    /// names are overwritten.
    fn block_source(
        prefix: &str,
        cfg: &ModelConfig,
        gate_rows: &[Vec<f32>],
        reads: &[Option<usize>],
    ) -> Hand {
        let dim = cfg.dim;
        let inter = cfg.moe_inter_dim;
        let n_routed = cfg.n_routed_experts;
        assert_eq!(gate_rows.len(), n_routed);
        assert_eq!(reads.len(), n_routed);
        let mut gate = vec![0.0f32; n_routed * dim];
        for (expert, row) in gate_rows.iter().enumerate() {
            assert_eq!(row.len(), dim);
            gate[expert * dim..(expert + 1) * dim].copy_from_slice(row);
        }
        let bias = vec![0.0f32; n_routed];
        let mut source = Hand::default()
            .gate(prefix, n_routed, dim, &gate)
            .bias(prefix, n_routed, &bias);
        for (expert, read) in reads.iter().enumerate() {
            let base = format!("{prefix}.ffn.experts.{expert}");
            let mut w1 = vec![0.0f32; inter * dim];
            let mut w3 = vec![0.0f32; inter * dim];
            let mut w2 = vec![0.0f32; dim * inter];
            if let Some(column) = *read {
                w1[column] = 1.0;
                w3[column] = 1.0;
                w2[0] = 1.0;
            }
            source = source
                .expert(&format!("{base}.w1"), inter, dim, &w1)
                .expert(&format!("{base}.w3"), inter, dim, &w3)
                .expert(&format!("{base}.w2"), dim, inter, &w2);
        }
        with_shared(source, prefix, cfg, 0, 0.0, 0.0)
    }

    /// A block whose every routed expert is zero.
    fn zero_block(prefix: &str, cfg: &ModelConfig) -> Hand {
        let n_routed = cfg.n_routed_experts;
        let reads = vec![None; n_routed];
        let rows = vec![vec![0.0f32; cfg.dim]; n_routed];
        block_source(prefix, cfg, &rows, &reads)
    }

    /// The shared expert as an identity on `column` scaled by `gate` and `up`: the element
    /// `column` of the input reaches `silu(clamp(gate * x)) * clamp(up * x)` on output element 0.
    fn with_shared(
        source: Hand,
        prefix: &str,
        cfg: &ModelConfig,
        column: usize,
        gate: f32,
        up: f32,
    ) -> Hand {
        let dim = cfg.dim;
        let inter = cfg.moe_inter_dim * cfg.n_shared_experts.max(1);
        let mut w1 = vec![0.0f32; inter * dim];
        let mut w3 = vec![0.0f32; inter * dim];
        let mut w2 = vec![0.0f32; dim * inter];
        w1[column] = gate;
        w3[column] = up;
        w2[0] = 1.0;
        source
            .dense(&format!("{prefix}.ffn.shared_experts.w1"), inter, dim, &w1)
            .dense(&format!("{prefix}.ffn.shared_experts.w3"), inter, dim, &w3)
            .dense(&format!("{prefix}.ffn.shared_experts.w2"), dim, inter, &w2)
    }

    /// The routed and activated counts come from the block a prefix names: 4 and 2 for a backbone
    /// layer, the DSpark stage's 2 and 1 for `mtp.N` (model.py:142-149).
    #[test]
    fn the_prefixes_name_backbone_layers_and_dspark_stages() {
        let cfg = ModelConfig::tiny();
        assert_eq!(
            counts(&cfg, "layers.0").unwrap(),
            (cfg.n_routed_experts, cfg.n_activated_experts)
        );
        assert_eq!(
            counts(&cfg, "mtp.0").unwrap(),
            (cfg.dspark_n_routed_experts, cfg.dspark_n_activated_experts)
        );
        assert_eq!(counts(&cfg, "layers.0").unwrap(), (4, 2));
        assert_eq!(counts(&cfg, "mtp.0").unwrap(), (2, 1));
        for bad in [
            "layers.2", "layers.x", "layers.", "mtp.1", "mtp.", "blocks.0", "layers",
        ] {
            assert!(
                counts(&cfg, bad).is_err(),
                "{bad:?} names no block of this configuration"
            );
        }
    }

    /// The selection bias decides *which* experts and never *what they weigh*: with `sigmoid`
    /// scoring and four descending scores, the bias alone promotes expert 2, and expert 2 then
    /// carries expert 2's own unbiased score. The mutants are adding the bias to the weights, which
    /// this would catch as a different value, and selecting on the unbiased scores, which could not
    /// pick expert 2 at all.
    #[test]
    fn the_selection_bias_decides_which_experts_but_not_their_weights() {
        let mut cfg = ModelConfig::tiny();
        cfg.score_func = "sigmoid".to_owned();
        let dim = cfg.dim;
        let mut gate = vec![0.0f32; 4 * dim];
        for expert in 0..4 {
            gate[expert * dim] = 4.0 - expert as f32;
        }
        let mut x = vec![0.0f32; dim];
        x[0] = 1.0;
        let unbiased = vec![0.0f32; 4];
        let scale = cfg.route_scale as f32;
        let scores: [f32; 4] = [4.0f32, 3.0, 2.0, 1.0].map(linalg::sigmoid);

        let mut selected = Vec::new();
        route(&cfg, "layers.0", &x, &gate, &unbiased, None, &mut selected).unwrap();
        assert_eq!(
            selected
                .iter()
                .map(|(expert, _)| *expert)
                .collect::<Vec<_>>(),
            vec![0, 1],
            "the two highest scores win"
        );
        let top_two = scores[0] + scores[1];
        assert!((selected[0].1 - scores[0] / top_two * scale).abs() < 1e-6);
        assert!((selected[1].1 - scores[1] / top_two * scale).abs() < 1e-6);

        let bias = [0.0f32, 0.0, 5.0, 0.0];
        let mut selected = Vec::new();
        route(&cfg, "layers.0", &x, &gate, &bias, None, &mut selected).unwrap();
        assert_eq!(
            selected
                .iter()
                .map(|(expert, _)| *expert)
                .collect::<Vec<_>>(),
            vec![2, 0],
            "the bias promotes expert 2, and the order is by descending signal"
        );
        let dominated = scores[2] + scores[0];
        assert!(
            (selected[0].1 - scores[2] / dominated * scale).abs() < 1e-6,
            "expert 2 weighs {} - the bias leaked into the weights",
            selected[0].1
        );
        assert!((selected[1].1 - scores[0] / dominated * scale).abs() < 1e-6);
    }

    /// The image-span bias is used *instead of* the text bias when the caller passes it, and the
    /// text bias is then not consulted at all (model.py:818-820; specification line 367).
    #[test]
    fn the_image_span_bias_replaces_the_text_bias() {
        let mut cfg = ModelConfig::tiny();
        cfg.score_func = "sigmoid".to_owned();
        let dim = cfg.dim;
        let mut gate = vec![0.0f32; 4 * dim];
        for expert in 0..4 {
            gate[expert * dim] = 4.0 - expert as f32;
        }
        let mut x = vec![0.0f32; dim];
        x[0] = 1.0;
        let bias = [0.0f32, 0.0, 5.0, 0.0];
        let bias_vl = [0.0f32; 4];

        let mut selected = Vec::new();
        route(
            &cfg,
            "layers.0",
            &x,
            &gate,
            &bias,
            Some(&bias_vl),
            &mut selected,
        )
        .unwrap();
        assert_eq!(
            selected
                .iter()
                .map(|(expert, _)| *expert)
                .collect::<Vec<_>>(),
            vec![0, 1],
            "bias_vl is the image span's bias and the text bias is ignored beside it"
        );

        let mut selected = Vec::new();
        route(
            &cfg,
            "layers.0",
            &x,
            &gate,
            &bias_vl,
            Some(&bias),
            &mut selected,
        )
        .unwrap();
        assert_eq!(
            selected
                .iter()
                .map(|(expert, _)| *expert)
                .collect::<Vec<_>>(),
            vec![2, 0],
            "and the span's bias is the one that is used"
        );

        assert!(
            route(
                &cfg,
                "layers.0",
                &x,
                &gate,
                &bias,
                Some(&bias[..3]),
                &mut selected
            )
            .is_err(),
            "a bias_vl of the wrong length is refused"
        );
    }

    /// Equal signals select the lower expert index, so the selection is a function of the scores
    /// rather than of the order the candidates happened to be visited in.
    #[test]
    fn equal_signals_select_the_lower_index() {
        let cfg = ModelConfig::tiny();
        let dim = cfg.dim;
        let gate = vec![0.0f32; 4 * dim];
        let x = vec![0.0f32; dim];
        let bias = vec![0.0f32; 4];
        let mut selected = Vec::new();
        route(&cfg, "layers.0", &x, &gate, &bias, None, &mut selected).unwrap();
        assert_eq!(
            selected
                .iter()
                .map(|(expert, _)| *expert)
                .collect::<Vec<_>>(),
            vec![0, 1]
        );
    }

    /// The normalisation divides by the sum *plus the literal `1e-20`* of model.py:825. With every
    /// raw score at `-200`, whose softplus underflows to zero, the sum is exactly zero: the weights
    /// are then `0 / 1e-20 = 0` rather than `0 / 0 = NaN`. The mutant is dropping the epsilon.
    #[test]
    fn the_reduction_epsilon_keeps_a_zero_sum_out_of_nan() {
        let cfg = ModelConfig::tiny();
        let dim = cfg.dim;
        let mut gate = vec![0.0f32; 4 * dim];
        for expert in 0..4 {
            gate[expert * dim] = -1.0;
        }
        let mut x = vec![0.0f32; dim];
        x[0] = 200.0;
        let bias = vec![0.0f32; 4];
        let mut selected = Vec::new();
        route(&cfg, "layers.0", &x, &gate, &bias, None, &mut selected).unwrap();
        assert_eq!(selected.len(), 2);
        for (expert, weight) in &selected {
            assert!(weight.is_finite(), "expert {expert} weighs {weight}");
            assert_eq!(*weight, 0.0, "expert {expert}");
        }
    }

    /// `norm_topk_prob` gates the normalisation and `route_scale` always applies (model.py:824-826):
    /// normalised weights sum to `route_scale`, unnormalised ones are the raw scores times it.
    #[test]
    fn the_weights_are_normalised_only_when_the_configuration_says_so() {
        let mut cfg = ModelConfig::tiny();
        cfg.score_func = "sigmoid".to_owned();
        let dim = cfg.dim;
        let mut gate = vec![0.0f32; 4 * dim];
        for expert in 0..4 {
            gate[expert * dim] = 4.0 - expert as f32;
        }
        let mut x = vec![0.0f32; dim];
        x[0] = 1.0;
        let bias = vec![0.0f32; 4];
        let scale = cfg.route_scale as f32;

        let mut selected = Vec::new();
        route(&cfg, "layers.0", &x, &gate, &bias, None, &mut selected).unwrap();
        let total: f32 = selected.iter().map(|(_, weight)| *weight).sum();
        assert!(
            (total - scale).abs() < 1e-6,
            "normalised weights sum to route_scale, got {total}"
        );

        cfg.norm_topk_prob = false;
        let mut selected = Vec::new();
        route(&cfg, "layers.0", &x, &gate, &bias, None, &mut selected).unwrap();
        assert!((selected[0].1 - linalg::sigmoid(4.0) * scale).abs() < 1e-6);
        assert!((selected[1].1 - linalg::sigmoid(3.0) * scale).abs() < 1e-6);
        assert!(
            (selected.iter().map(|(_, w)| *w).sum::<f32>() - scale).abs() > 1e-3,
            "the unnormalised weights must not sum to route_scale"
        );
    }

    /// A DSpark stage routes its own experts and, with one active expert, is not normalised:
    /// `norm_topk_prob` needs `topk > 1` (model.py:824).
    #[test]
    fn a_dspark_stage_routes_its_two_experts_and_normalises_nothing() {
        let cfg = ModelConfig::tiny();
        let dim = cfg.dim;
        let mut gate = vec![0.0f32; 2 * dim];
        gate[0] = 4.0;
        gate[dim] = 1.0;
        let mut x = vec![0.0f32; dim];
        x[0] = 1.0;
        let bias = vec![0.0f32; 2];
        let mut selected = Vec::new();
        route(&cfg, "mtp.0", &x, &gate, &bias, None, &mut selected).unwrap();
        assert_eq!(selected.len(), 1, "a DSpark stage activates one expert");
        assert_eq!(selected[0].0, 0);
        let expected = softplus(4.0).sqrt() * cfg.route_scale as f32;
        assert!(
            (selected[0].1 - expected).abs() < 1e-6,
            "the weight is {}, not {expected}",
            selected[0].1
        );
    }

    /// A score function the reference does not define and a temperature the router cannot divide by
    /// are configuration errors rather than silent arithmetic.
    #[test]
    fn the_router_refuses_a_configuration_it_cannot_run() {
        let dim = ModelConfig::tiny().dim;
        let gate = vec![0.0f32; 4 * dim];
        let x = vec![0.0f32; dim];
        let bias = vec![0.0f32; 4];
        let mut selected = Vec::new();

        let mut unknown = ModelConfig::tiny();
        unknown.score_func = "relu".to_owned();
        assert!(matches!(
            route(&unknown, "layers.0", &x, &gate, &bias, None, &mut selected),
            Err(EngineError::Config(_))
        ));

        let mut frozen = ModelConfig::tiny();
        frozen.gate_temp = 0.0;
        assert!(matches!(
            route(&frozen, "layers.0", &x, &gate, &bias, None, &mut selected),
            Err(EngineError::Config(_))
        ));

        let mut negative = ModelConfig::tiny();
        negative.gate_temp = -1.0;
        assert!(matches!(
            route(&negative, "layers.0", &x, &gate, &bias, None, &mut selected),
            Err(EngineError::Config(_))
        ));
    }

    /// Every slice is checked against the configuration before it is read, including the counts,
    /// which come from the prefix rather than from the slice lengths.
    #[test]
    fn the_router_refuses_geometry_that_does_not_fit() {
        let cfg = ModelConfig::tiny();
        let dim = cfg.dim;
        let gate = vec![0.0f32; 4 * dim];
        let bias = vec![0.0f32; 4];
        let full = vec![0.0f32; dim];
        let short = vec![0.0f32; dim - 1];
        let mut selected = Vec::new();
        assert!(route(&cfg, "layers.0", &short, &gate, &bias, None, &mut selected).is_err());
        assert!(
            route(
                &cfg,
                "layers.0",
                &full,
                &gate[1..],
                &bias,
                None,
                &mut selected
            )
            .is_err()
        );
        assert!(
            route(
                &cfg,
                "layers.0",
                &full,
                &gate,
                &bias[1..],
                None,
                &mut selected
            )
            .is_err()
        );
        assert!(
            route(&cfg, "mtp.0", &full, &gate, &bias, None, &mut selected).is_err(),
            "a DSpark stage routes two experts, so a four-row gate weight is refused"
        );
        assert!(route(&cfg, "blocks.0", &full, &gate, &bias, None, &mut selected).is_err());
    }

    /// The scratch is sized from the configuration: the wider routed count, the intermediate width
    /// of the shared expert and one `dim`-wide row per token.
    #[test]
    fn the_scratch_is_sized_from_the_configuration() {
        let cfg = ModelConfig::tiny();
        let scratch = MoeScratch::for_config(&cfg);
        assert_eq!(scratch.scores.len(), cfg.n_routed_experts);
        assert_eq!(scratch.routed.len(), cfg.dim);
        assert_eq!(scratch.gate_branch.len(), cfg.moe_inter_dim);
        assert_eq!(scratch.gate_branch.len(), scratch.up_branch.len());
        assert!(scratch.selected.capacity() >= cfg.n_activated_experts);

        let released = ModelConfig::v41_flash_cached();
        let scratch = MoeScratch::for_config(released);
        assert_eq!(
            scratch.scores.len(),
            released
                .n_routed_experts
                .max(released.dspark_n_routed_experts)
        );
        assert_eq!(scratch.routed.len(), released.dim);
        assert_eq!(
            scratch.gate_branch.len(),
            released.moe_inter_dim * released.n_shared_experts.max(1)
        );
    }

    /// The routed expert's row is `w2 (weight * silu(clamp(w1 x)) * clamp(w3 x))`: with an identity
    /// expert and input element 0 set to 1, the row is the routing weight times `silu(1)`, and the
    /// shared expert adds its own `silu(1)` on top when it is present.
    #[test]
    fn a_routed_expert_is_scaled_by_its_routing_weight() {
        let cfg = ModelConfig::tiny();
        let dim = cfg.dim;
        let reads = [Some(0usize), None, None, None];
        let rows = [
            gate_row(dim, 0, 4.0),
            gate_row(dim, 0, 0.0),
            gate_row(dim, 0, 0.0),
            gate_row(dim, 0, 0.0),
        ];
        let source = block_source("layers.0", &cfg, &rows, &reads);
        let mut x = vec![0.0f32; dim];
        x[0] = 1.0;
        let mut scratch = MoeScratch::for_config(&cfg);
        let mut out = vec![0.0f32; dim];
        moe_forward(&cfg, "layers.0", &x, &source, BIG, &mut scratch, &mut out).unwrap();

        let mut selected = Vec::new();
        route(
            &cfg,
            "layers.0",
            &x,
            &rows.concat(),
            &[0.0; 4],
            None,
            &mut selected,
        )
        .unwrap();
        let weight = selected
            .iter()
            .find(|(expert, _)| *expert == 0)
            .expect("expert 0 has the highest score")
            .1;
        let expected = weight * linalg::silu(1.0);
        assert!(
            (out[0] - expected).abs() < 1e-5,
            "out[0] is {} but the routing weight gives {expected}",
            out[0]
        );
        for (j, value) in out.iter().enumerate().skip(1) {
            assert_eq!(*value, 0.0, "column {j}");
        }

        // The shared expert is added on top, not instead.
        let source = with_shared(source, "layers.0", &cfg, 0, 1.0, 1.0);
        let mut out = vec![0.0f32; dim];
        moe_forward(&cfg, "layers.0", &x, &source, BIG, &mut scratch, &mut out).unwrap();
        let both = expected + linalg::silu(1.0);
        assert!(
            (out[0] - both).abs() < 1e-5,
            "out[0] is {} but the routed sum plus the shared expert is {both}",
            out[0]
        );
    }

    /// The c4b device path calls `add_shared_expert` on an already-populated routed row; the
    /// single-token path must add the shared expert to it, never overwrite it (the b34 bug).
    #[test]
    fn add_shared_expert_adds_to_the_routed_row_and_never_overwrites_it() {
        let cfg = ModelConfig::tiny();
        let dim = cfg.dim;
        let source = with_shared(Hand::default(), "layers.0", &cfg, 0, 1.0, 1.0);
        let mut x = vec![0.0f32; dim];
        x[0] = 1.0;
        let mut scratch = MoeScratch::for_config(&cfg);
        let mut out = vec![2.0f32; dim];
        add_shared_expert(&cfg, "layers.0", &x, &source, BIG, &mut scratch, &mut out).unwrap();
        assert!(
            (out[0] - (2.0 + linalg::silu(1.0))).abs() < 1e-5,
            "add_shared_expert must add the shared row to the routed row; out[0] is {}",
            out[0]
        );
        for (column, value) in out.iter().enumerate().skip(1) {
            assert_eq!(*value, 2.0, "column {column} must keep its routed value");
        }
    }

    /// The independent release reference for one native Linear (model.py:181-204, 210-236):
    /// decode the coded weight, quantise the BF16 activation to FP8 with ue8m0 block scales,
    /// accumulate in ascending columns in f32, round the output row to BF16.
    fn reference_native_linear(
        source: &Hand,
        base: &str,
        x_bf16: &[f32],
        rows: usize,
        cols: usize,
    ) -> Vec<f32> {
        let (_, _, codes) = source
            .tensors
            .get(&format!("{base}.weight"))
            .expect("the fixture holds the coded weight");
        let (_, _, scales) = source
            .tensors
            .get(&format!("{base}.scale"))
            .expect("the fixture holds the block scales");
        let quantised = quant::quantize_activation_fp8(x_bf16).expect("the activation quantises");
        let mut activation = Vec::with_capacity(cols);
        for (block, scale) in quantised.scales().iter().enumerate() {
            let scale = quant::f8e8m0_to_f32(*scale);
            for code in &quantised.codes()[block * 32..(block + 1) * 32] {
                activation.push(quant::f8e4m3_to_f32(*code) * scale);
            }
        }
        let scale_cols = cols.div_ceil(32);
        (0..rows)
            .map(|row| {
                let mut acc = 0.0f32;
                for col in 0..cols {
                    let weight = quant::f8e4m3_to_f32(codes[row * cols + col])
                        * quant::f8e8m0_to_f32(scales[(row / 32) * scale_cols + col / 32]);
                    acc += activation[col] * weight;
                }
                quant::bf16_round(acc)
            })
            .collect()
    }

    /// The independent release reference for the shared Expert (model.py:843-851): BF16 stream,
    /// two clamped SwiGLU branches, one BF16 round before the down projection, BF16 output.
    fn reference_native_shared(
        cfg: &ModelConfig,
        source: &Hand,
        prefix: &str,
        x: &[f32],
    ) -> Vec<f32> {
        let dim = cfg.dim;
        let inter = cfg.moe_inter_dim * cfg.n_shared_experts.max(1);
        let base = format!("{prefix}.ffn.shared_experts");
        let stream: Vec<f32> = x.iter().copied().map(quant::bf16_round).collect();
        let gate = reference_native_linear(source, &format!("{base}.w1"), &stream, inter, dim);
        let up = reference_native_linear(source, &format!("{base}.w3"), &stream, inter, dim);
        let limit = cfg.swiglu_limit as f32;
        let activation: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(gate, up)| {
                let gate = if limit > 0.0 { gate.min(limit) } else { *gate };
                let up = if limit > 0.0 {
                    up.clamp(-limit, limit)
                } else {
                    *up
                };
                quant::bf16_round(linalg::silu(gate) * up)
            })
            .collect();
        reference_native_linear(source, &format!("{base}.w2"), &activation, dim, inter)
    }

    /// A deterministic coded shared-expert store: the three released F8-E4M3 32x32 weights.
    fn coded_shared(cfg: &ModelConfig, prefix: &str) -> Hand {
        let dim = cfg.dim;
        let inter = cfg.moe_inter_dim * cfg.n_shared_experts.max(1);
        let values = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
            (0..rows * cols)
                .map(|index| 0.01 + 0.001 * ((index * 7 + seed * 13) % 23) as f32)
                .collect()
        };
        Hand::default()
            .dense(
                &format!("{prefix}.ffn.shared_experts.w1"),
                inter,
                dim,
                &values(inter, dim, 1),
            )
            .dense(
                &format!("{prefix}.ffn.shared_experts.w3"),
                inter,
                dim,
                &values(inter, dim, 2),
            )
            .dense(
                &format!("{prefix}.ffn.shared_experts.w2"),
                dim,
                inter,
                &values(dim, inter, 3),
            )
    }

    /// One deterministic input row over the hidden width.
    fn input_row(dim: usize, seed: usize) -> Vec<f32> {
        (0..dim)
            .map(|index| 0.25 + 0.01 * ((index + seed) % 17) as f32)
            .collect()
    }

    /// The recorded f32 shared rows are exactly what the unchanged seam adds, so the epilogue can
    /// hash the row it already computes without moving the default arm's bytes.
    #[test]
    fn the_recorded_shared_rows_add_to_the_unchanged_seam() {
        let cfg = ModelConfig::tiny();
        let dim = cfg.dim;
        let prefix = "layers.0";
        let source = coded_shared(&cfg, prefix);
        let tokens = 2;
        let mut x = vec![0.0f32; tokens * dim];
        for token in 0..tokens {
            x[token * dim..(token + 1) * dim].copy_from_slice(&input_row(dim, token));
        }
        let routed: Vec<f32> = (0..tokens * dim)
            .map(|index| (index % 7) as f32 * 0.25 - 0.5)
            .collect();
        let mut scratch = MoeScratch::for_config(&cfg);
        let mut seam = routed.clone();
        add_shared_expert(&cfg, prefix, &x, &source, BIG, &mut scratch, &mut seam).unwrap();
        let mut rows = vec![0.0f32; tokens * dim];
        shared_expert_rows(&cfg, prefix, &x, &source, BIG, &mut scratch, &mut rows).unwrap();
        let mut recorded = routed.clone();
        for (value, row) in recorded.iter_mut().zip(&rows) {
            *value += *row;
        }
        assert_eq!(
            seam.iter()
                .map(|value| value.to_bits())
                .collect::<Vec<u32>>(),
            recorded
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<u32>>(),
            "the recorded rows must add to the unchanged seam's bytes"
        );
        assert!(
            rows.iter().any(|value| *value != 0.0),
            "the fixture row is non-zero"
        );
    }

    /// The native shared expert is the release arithmetic: BF16 stream, FP8 activation
    /// quantisation at every Linear, f32 accumulate, BF16 output, the released clamps and the one
    /// BF16 round before the down projection (model.py:841-851).
    #[test]
    fn the_native_shared_expert_is_the_release_arithmetic() {
        let cfg = ModelConfig::tiny();
        let dim = cfg.dim;
        let prefix = "layers.0";
        let source = coded_shared(&cfg, prefix);
        let x = input_row(dim, 0);
        let mut scratch = MoeScratch::for_config(&cfg);
        let mut native = vec![0.0f32; dim];
        add_shared_expert_native(&cfg, prefix, &x, &source, BIG, &mut scratch, &mut native)
            .unwrap();
        let reference = reference_native_shared(&cfg, &source, prefix, &x);
        assert_eq!(
            native
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<u32>>(),
            reference
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<u32>>(),
            "the native shared expert must be the independent release reference"
        );
        assert!(
            native.iter().all(|value| value.is_finite()),
            "the native shared row must be finite"
        );
        assert!(
            native
                .iter()
                .all(|value| quant::bf16_round(*value).to_bits() == value.to_bits()),
            "every native output must be a BF16 value (the released w2 output)"
        );
        let mut f32_rows = vec![0.0f32; dim];
        shared_expert_rows(&cfg, prefix, &x, &source, BIG, &mut scratch, &mut f32_rows).unwrap();
        assert!(
            f32_rows
                .iter()
                .zip(&native)
                .any(|(f32_row, native_row)| f32_row.to_bits() != native_row.to_bits()),
            "the native boundary must change the row (non-vacuous)"
        );
    }

    /// The released shared Expert consumes the BF16 stream, so the native seam rounds its input
    /// first: two inputs that differ only below BF16 resolution must give one row.
    #[test]
    fn the_native_shared_expert_treats_its_input_as_a_bf16_stream() {
        let cfg = ModelConfig::tiny();
        let dim = cfg.dim;
        let prefix = "layers.0";
        let source = coded_shared(&cfg, prefix);
        let x = input_row(dim, 3);
        let rounded: Vec<f32> = x.iter().copied().map(quant::bf16_round).collect();
        assert!(
            x.iter()
                .zip(&rounded)
                .any(|(value, rounded)| value.to_bits() != rounded.to_bits()),
            "the fixture must exercise the rounding"
        );
        let mut scratch = MoeScratch::for_config(&cfg);
        let mut from_f32 = vec![0.0f32; dim];
        add_shared_expert_native(&cfg, prefix, &x, &source, BIG, &mut scratch, &mut from_f32)
            .unwrap();
        let mut from_bf16 = vec![0.0f32; dim];
        add_shared_expert_native(
            &cfg,
            prefix,
            &rounded,
            &source,
            BIG,
            &mut scratch,
            &mut from_bf16,
        )
        .unwrap();
        assert_eq!(
            from_f32
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<u32>>(),
            from_bf16
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<u32>>(),
            "the native seam must consume the BF16 stream, not the f32 bits"
        );
    }

    /// The native arm refuses a store that is not the released F8-E4M3 32x32 one: the released
    /// rounding is only meaningful on the released weight grid.
    #[test]
    fn the_native_shared_expert_refuses_a_store_without_the_released_fp8_grid() {
        let cfg = ModelConfig::tiny();
        let dim = cfg.dim;
        let prefix = "layers.0";
        let inter = cfg.moe_inter_dim * cfg.n_shared_experts.max(1);
        let mut source = Hand::default();
        for (leaf, rows, cols) in [("w1", inter, dim), ("w3", inter, dim), ("w2", dim, inter)] {
            let scales = dense_scale_shape(rows, cols);
            source = source
                .with(
                    &format!("{prefix}.ffn.shared_experts.{leaf}.weight"),
                    DType::F32,
                    &[rows, cols],
                    f32_bytes(&vec![0.5f32; rows * cols]),
                )
                .with(
                    &format!("{prefix}.ffn.shared_experts.{leaf}.scale"),
                    DType::F8E8M0,
                    &scales,
                    unit_scales(scales),
                );
        }
        let x = input_row(dim, 0);
        let mut scratch = MoeScratch::for_config(&cfg);
        let mut out = vec![0.0f32; dim];
        let error =
            add_shared_expert_native(&cfg, prefix, &x, &source, BIG, &mut scratch, &mut out)
                .expect_err("an F32 store is refused");
        assert!(format!("{error}").contains("F8-E4M3"), "{error}");
    }

    /// The committed m26 capture pins the activation quantiser on a real 20 KiB row: codes and
    /// scales must reproduce exactly. The shared Expert consumes the BF16 stream, so the native
    /// boundary rounds first - and that different row is why the captured f32 codes cannot stand
    /// in for the native activation quantisation.
    #[test]
    fn the_captured_m26_row_pins_the_activation_quantiser() {
        let dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/native-rounding");
        let read = |name: &str| {
            std::fs::read(dir.join(name)).unwrap_or_else(|error| panic!("read {name}: {error}"))
        };
        let pre = read("m26-pre_ffn_hidden.f32");
        let codes = read("m26-act_fp8.bin");
        let scales = read("m26-act_scales.bin");
        let values: Vec<f32> = pre
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect();
        assert_eq!(values.len(), 5120, "the captured row is one hidden row");
        let quantised =
            quant::quantize_activation_fp8(&values).expect("the captured row quantises");
        assert_eq!(quantised.codes(), codes.as_slice(), "the captured codes");
        assert_eq!(quantised.scales(), scales.as_slice(), "the captured scales");
        let stream: Vec<f32> = values.iter().copied().map(quant::bf16_round).collect();
        let native_row = quant::quantize_activation_fp8(&stream).expect("the bf16 row quantises");
        let differing = native_row
            .codes()
            .iter()
            .zip(quantised.codes())
            .filter(|(left, right)| left != right)
            .count();
        assert!(
            differing > 0,
            "the BF16 boundary must change the captured codes"
        );
    }

    /// The SwiGLU clamps follow model.py:845-847: the gate is clamped from above only and the up
    /// branch on both sides. With 448 - the largest E4M3 magnitude - on both branches and an input
    /// of 1, the unclamped product would be `448 * 448 = 200704` and the clamped one is
    /// `silu(10) * 10`. With `-448` on the gate the row is exactly zero: a symmetric gate clamp
    /// would clamp it to `-10` and give a small non-zero value instead.
    #[test]
    fn the_swiglu_branches_are_clamped_at_the_configured_limit() {
        let cfg = ModelConfig::tiny();
        let dim = cfg.dim;
        assert_eq!(
            quant::decode_f8e4m3(&[quant::e4m3_encode(448.0)]),
            vec![448.0],
            "448 must survive the test's encoder"
        );
        let mut x = vec![0.0f32; dim];
        x[0] = 1.0;
        let reads = [None, None, None, None];
        let rows: Vec<Vec<f32>> = (0..4).map(|_| vec![0.0f32; dim]).collect();
        let source = zero_block("layers.0", &cfg);
        let mut scratch = MoeScratch::for_config(&cfg);

        let source = with_shared(source, "layers.0", &cfg, 0, 448.0, 448.0);
        let mut out = vec![0.0f32; dim];
        moe_forward(&cfg, "layers.0", &x, &source, BIG, &mut scratch, &mut out).unwrap();
        let limit = cfg.swiglu_limit as f32;
        let clamped = linalg::silu(limit) * limit;
        assert!(
            (out[0] - clamped).abs() < 1e-4,
            "out[0] is {} but the clamped product is {clamped}",
            out[0]
        );
        assert!(out[0] < 100.0, "448 * 448 must not reach the output");

        let source = block_source("layers.0", &cfg, &rows, &reads);
        let source = with_shared(source, "layers.0", &cfg, 0, -448.0, 448.0);
        let mut out = vec![0.0f32; dim];
        moe_forward(&cfg, "layers.0", &x, &source, BIG, &mut scratch, &mut out).unwrap();
        assert_eq!(
            out[0], 0.0,
            "silu of a very negative gate is zero, so the up branch is multiplied by zero"
        );
    }

    /// The block mixes nothing across tokens: a chunk of two tokens gives each row exactly what a
    /// single-token call on that token gives, with the two tokens routing to different experts.
    #[test]
    fn a_chunk_gives_every_token_its_own_row() {
        let cfg = ModelConfig::tiny();
        let dim = cfg.dim;
        let rows = [
            gate_row(dim, 0, 4.0),
            gate_row(dim, 0, 0.0),
            gate_row(dim, 0, 0.0),
            gate_row(dim, 1, 4.0),
        ];
        let reads = [Some(0usize), None, None, Some(1)];
        let source = block_source("layers.0", &cfg, &rows, &reads);
        let mut chunk = vec![0.0f32; 2 * dim];
        chunk[0] = 1.0;
        chunk[dim + 1] = 1.0;
        let mut scratch = MoeScratch::for_config(&cfg);
        let mut both = vec![0.0f32; 2 * dim];
        moe_forward(
            &cfg,
            "layers.0",
            &chunk,
            &source,
            BIG,
            &mut scratch,
            &mut both,
        )
        .unwrap();
        assert!(
            both[0] != 0.0 && both[dim] != 0.0,
            "each token routed somewhere"
        );

        let mut alone = vec![0.0f32; 2 * dim];
        for token in 0..2 {
            let mut out = vec![0.0f32; dim];
            moe_forward(
                &cfg,
                "layers.0",
                &chunk[token * dim..(token + 1) * dim],
                &source,
                BIG,
                &mut scratch,
                &mut out,
            )
            .unwrap();
            alone[token * dim..(token + 1) * dim].copy_from_slice(&out);
        }
        assert_eq!(
            both, alone,
            "a token's row must not depend on its neighbours"
        );
    }

    /// The block is a pure function of the source and the input: the same source twice and a fresh
    /// source from the same plan and seed give bit-identical rows. Bit identity rather than a
    /// tolerance, because the synthetic source can hand back an E8M0 NaN scale and NaN is not equal
    /// to itself.
    #[test]
    fn the_block_is_deterministic_in_its_source() {
        let cfg = ModelConfig::tiny();
        let plan = TensorPlan::language_model(&cfg);
        let x: Vec<f32> = (0..cfg.dim)
            .map(|index| (index as f32 * 0.125) - 3.0)
            .collect();
        let run = |seed: u64| -> Vec<u32> {
            let source = SyntheticWeights::from_plan(&plan, seed);
            let mut scratch = MoeScratch::for_config(&cfg);
            let mut out = vec![0.0f32; cfg.dim];
            moe_forward(&cfg, "layers.0", &x, &source, BIG, &mut scratch, &mut out).unwrap();
            out.iter().map(|value| value.to_bits()).collect()
        };
        let bits = run(0x5eed);
        assert_eq!(bits, run(0x5eed), "the same seed must give the same rows");
        assert_ne!(
            bits,
            run(0xfeed),
            "a different seed must give different rows"
        );
    }

    /// A DSpark stage runs from the plan's own tensors, through the same entry point.
    #[test]
    fn a_dspark_stage_runs_against_the_plan() {
        let cfg = ModelConfig::tiny();
        let source = SyntheticWeights::from_plan(&TensorPlan::language_model(&cfg), 7);
        let mut scratch = MoeScratch::for_config(&cfg);
        let x: Vec<f32> = (0..cfg.dim).map(|index| index as f32 * 0.01).collect();
        let mut out = vec![0.0f32; cfg.dim];
        moe_forward(&cfg, "mtp.0", &x, &source, BIG, &mut scratch, &mut out).unwrap();
        assert!(
            out.iter().any(|value| value.to_bits() != 0),
            "the stage produced something"
        );
    }

    /// `moe_forward` refuses a source whose declared shape disagrees with the configuration, an
    /// absent tensor, an input that is not a whole number of tokens, an output of the wrong length
    /// and a prefix that names no block.
    #[test]
    fn the_moe_block_refuses_geometry_that_does_not_fit() {
        let cfg = ModelConfig::tiny();
        let dim = cfg.dim;
        let source = zero_block("layers.0", &cfg);
        let mut scratch = MoeScratch::for_config(&cfg);
        let x = vec![0.0f32; dim];
        let mut out = vec![0.0f32; dim];
        assert!(moe_forward(&cfg, "blocks.0", &x, &source, BIG, &mut scratch, &mut out).is_err());
        assert!(
            moe_forward(
                &cfg,
                "layers.0",
                &x[1..],
                &source,
                BIG,
                &mut scratch,
                &mut out
            )
            .is_err()
        );
        assert!(
            moe_forward(
                &cfg,
                "layers.0",
                &x,
                &source,
                BIG,
                &mut scratch,
                &mut out[1..]
            )
            .is_err()
        );

        let empty = Hand::default();
        assert!(moe_forward(&cfg, "layers.0", &x, &empty, BIG, &mut scratch, &mut out).is_err());

        let narrow = vec![0.0f32; cfg.n_routed_experts * (dim - 1)];
        let source = Hand::default()
            .gate("layers.0", cfg.n_routed_experts, dim - 1, &narrow)
            .bias(
                "layers.0",
                cfg.n_routed_experts,
                &vec![0.0; cfg.n_routed_experts],
            );
        assert!(moe_forward(&cfg, "layers.0", &x, &source, BIG, &mut scratch, &mut out).is_err());
    }

    /// The tensor a [EngineError::TooLarge] refused, or a panic naming what arrived instead.
    fn too_large_name(error: EngineError) -> String {
        match error {
            EngineError::TooLarge { name, .. } => name,
            other => panic!("expected a TooLarge refusal, got {other:?}"),
        }
    }

    /// The element limit is the CALLER's, read by read: each of the four tensors the block decodes is
    /// refused when the limit falls one element below THAT tensor's count, and the refusal names it.
    /// The tiny gate weight is 4 x 64 = 256 values and an expert's `w1` is 32 x 64 = 2048, so the source
    /// every other test builds already refuses those two at 255 and 2047.
    ///
    /// The other two reads cannot be isolated that way: the selection bias is 4 values and a PerRow32
    /// scale is 32, each SMALLER than the tensor decoded before it, and the block decodes the gate
    /// weight first and a weight before its own scale. A limit that refused the small tensor would stop
    /// at the bigger one first, and the name would pin the wrong read. Those two cases therefore hand
    /// the source an oversized tensor - a 512-value bias, which only the gate weight precedes, and a
    /// 4096-value scale, which only that expert's 2048-value weight precedes - so the limit stops the
    /// read under test. Each case is one mutant's counterexample: with the reference limit restored at
    /// any single one of those four reads, only that read's case fails, and it fails on the name.
    #[test]
    fn the_caller_element_limit_bounds_every_weight_the_block_reads() {
        let cfg = ModelConfig::tiny();
        let prefix = "layers.0";
        let x = vec![0.0f32; cfg.dim];
        let mut out = vec![0.0f32; cfg.dim];
        let unit = quant::e8m0_encode_ceil(1.0);
        let plain = zero_block(prefix, &cfg);

        let refuse = |source: &Hand, limit: usize, out: &mut Vec<f32>| -> EngineError {
            let scratch = &mut MoeScratch::for_config(&cfg);
            moe_forward(&cfg, prefix, &x, source, limit, scratch, out)
                .expect_err("a tensor above the caller's limit must be refused")
        };

        // The gate weight, the first read anything else follows: 4 x 64 = 256 values, refused at 255.
        assert_eq!(
            too_large_name(refuse(&plain, 255, &mut out)),
            format!("{prefix}.ffn.gate.weight"),
            "the limit must stop the gate weight, not a later read"
        );

        // The selection bias, behind a 512-value fixture bias so that the gate weight (256) is below
        // the limit and the bias is the first tensor above it.
        let big_bias = zero_block(prefix, &cfg).with(
            &format!("{prefix}.ffn.gate.bias"),
            DType::F32,
            &[512],
            f32_bytes(&[0.0f32; 512]),
        );
        assert_eq!(
            too_large_name(refuse(&big_bias, 511, &mut out)),
            format!("{prefix}.ffn.gate.bias"),
            "the limit must stop the selection bias, not the gate weight before it"
        );

        // The first routed expert's `w1`: 32 x 64 = 2048 values, refused at 2047.
        assert_eq!(
            too_large_name(refuse(&plain, 2047, &mut out)),
            format!("{prefix}.ffn.experts.0.w1.weight"),
            "the limit must stop the first expert's w1"
        );

        // That `w1`'s scale, behind a 4096-value fixture scale so that the weight (2048) is below the
        // limit and the scale is the first tensor above it.
        let big_scale = zero_block(prefix, &cfg).with(
            &format!("{prefix}.ffn.experts.0.w1.scale"),
            DType::F8E8M0,
            &[4096],
            vec![unit; 4096],
        );
        assert_eq!(
            too_large_name(refuse(&big_scale, 4095, &mut out)),
            format!("{prefix}.ffn.experts.0.w1.scale"),
            "the limit must stop the first expert's w1 scale, not the weight before it"
        );

        // The same source and the same input under the reference limit is the straight-line block.
        moe_forward(
            &cfg,
            prefix,
            &x,
            &plain,
            BIG,
            &mut MoeScratch::for_config(&cfg),
            &mut out,
        )
        .unwrap();
        assert!(out.iter().all(|value| *value == 0.0));
    }

    /// `swiglu_limit` clamps only when it is positive: the reference wraps both clamps in
    /// `if self.swiglu_limit > 0` (model.py:845-847), so a zero limit AND a negative one leave the
    /// branches alone. The shared expert here is a 448 / 448 identity, whose unclamped row is
    /// 448 * 448 = 200704; the module used to clamp the up branch to zero at a limit of 0 and produce 0.
    /// Both non-positive values are here because the two mutants differ: `>= 0.0` clamps at zero only,
    /// and `!= 0.0` clamps at zero and at a negative limit, which the reference never does.
    #[test]
    fn the_swiglu_limit_clamps_only_when_it_is_positive() {
        let mut cfg = ModelConfig::tiny();
        let dim = cfg.dim;
        let reads = [None, None, None, None];
        let rows: Vec<Vec<f32>> = (0..4).map(|_| vec![0.0f32; dim]).collect();
        let source = with_shared(
            block_source("layers.0", &cfg, &rows, &reads),
            "layers.0",
            &cfg,
            0,
            448.0,
            448.0,
        );
        let mut x = vec![0.0f32; dim];
        x[0] = 1.0;
        let mut scratch = MoeScratch::for_config(&cfg);
        let mut out = vec![0.0f32; dim];

        cfg.swiglu_limit = 0.0;
        moe_forward(&cfg, "layers.0", &x, &source, BIG, &mut scratch, &mut out).unwrap();
        let unclamped = linalg::silu(448.0) * 448.0;
        assert!(
            (out[0] / unclamped - 1.0).abs() < 1e-3,
            "a zero limit must not clamp: out[0] is {} against {unclamped}",
            out[0]
        );
        assert!(
            out[0] > 100.0,
            "the clamped row is 99.995, so a zero limit produced the old zeroing bug: {}",
            out[0]
        );

        // A negative limit is the model's other no-clamp value (model.py:845 tests `> 0`). The mutant
        // that spells the guard `!= 0.0` clamps here and lands on the clamped row below.
        cfg.swiglu_limit = -10.0;
        let mut out = vec![0.0f32; dim];
        moe_forward(&cfg, "layers.0", &x, &source, BIG, &mut scratch, &mut out).unwrap();
        assert!(
            (out[0] / unclamped - 1.0).abs() < 1e-3,
            "a negative limit must not clamp: out[0] is {} against {unclamped}",
            out[0]
        );

        cfg.swiglu_limit = 10.0;
        let mut out = vec![0.0f32; dim];
        moe_forward(&cfg, "layers.0", &x, &source, BIG, &mut scratch, &mut out).unwrap();
        let clamped = linalg::silu(10.0) * 10.0;
        assert!(
            (out[0] - clamped).abs() < 1e-4,
            "out[0] is {} against the clamped {clamped}",
            out[0]
        );
    }

    /// The row-scaled E4M3 expert sum is not regrouping-invariant: a rank split rounds
    /// differently from the single global sum, while the released E2M1 arm regroups exactly.
    /// This is the measured property the world-to-world reference policy rests on.
    #[test]
    fn the_row_scaled_expert_split_rounds_where_the_released_arm_regroups_exactly() {
        const DIM: usize = 128;
        const INTER: usize = 128;
        const EXPERTS: usize = 4;
        const TOP_K: usize = 2;
        fn config(row: bool, world: usize) -> ModelConfig {
            let mut config = ModelConfig::tiny();
            config.dim = DIM;
            config.moe_inter_dim = INTER / world;
            config.n_routed_experts = EXPERTS;
            config.n_activated_experts = TOP_K;
            config.expert_dtype = if row { "mx-fp8-row" } else { "fp4" }.to_owned();
            config
        }
        fn weights(row: bool, count: usize) -> Vec<f32> {
            (0..count)
                .map(|index| {
                    if row {
                        ((index % 17) as f32 - 8.0) * 0.05
                    } else {
                        [-1.0, -0.5, 0.0, 0.5, 1.0][index % 5]
                    }
                })
                .collect()
        }
        fn source(prefix: &str, row: bool, world: usize, rank: usize) -> Hand {
            let width = INTER / world;
            let gate = weights(row, EXPERTS * DIM);
            let mut hand = Hand::default().gate(prefix, EXPERTS, DIM, &gate).bias(
                prefix,
                EXPERTS,
                &[0.0; EXPERTS],
            );
            for expert in 0..EXPERTS {
                let base = format!("{prefix}.ffn.experts.{expert}");
                let w1 = weights(row, INTER * DIM);
                let w3 = weights(row, INTER * DIM);
                // The released control makes the down projection a one-hot select, so both the
                // full sum and the split have exactly one term and the regrouping is exact.
                let w2: Vec<f32> = if row {
                    weights(row, DIM * INTER)
                } else {
                    (0..DIM * INTER)
                        .map(|index| if index % INTER == 0 { 1.0 } else { 0.0 })
                        .collect()
                };
                let mut r1 = Vec::with_capacity(width * DIM);
                let mut r3 = Vec::with_capacity(width * DIM);
                let mut r2 = Vec::with_capacity(DIM * width);
                for line in 0..width {
                    let start = (rank * width + line) * DIM;
                    r1.extend_from_slice(&w1[start..start + DIM]);
                    r3.extend_from_slice(&w3[start..start + DIM]);
                }
                for line in 0..DIM {
                    let start = line * INTER + rank * width;
                    r2.extend_from_slice(&w2[start..start + width]);
                }
                hand = if row {
                    hand.expert_row(&format!("{base}.w1"), width, DIM, &r1)
                        .expert_row(&format!("{base}.w3"), width, DIM, &r3)
                        .expert_row(&format!("{base}.w2"), DIM, width, &r2)
                } else {
                    hand.expert(&format!("{base}.w1"), width, DIM, &r1)
                        .expert(&format!("{base}.w3"), width, DIM, &r3)
                        .expert(&format!("{base}.w2"), DIM, width, &r2)
                };
            }
            hand
        }
        fn run(row: bool, world: usize) -> Vec<f32> {
            let x: Vec<f32> = (0..DIM)
                .map(|index| {
                    if row {
                        0.3 + 0.001 * index as f32
                    } else {
                        0.25
                    }
                })
                .collect();
            let mut sum = vec![0.0f32; DIM];
            for rank in 0..world {
                let config = config(row, world);
                let hand = source("layers.0", row, world, rank);
                let mut scratch = MoeScratch::for_config(&config);
                let mut out = vec![0.0f32; DIM];
                routed_forward(&config, "layers.0", &x, &hand, BIG, &mut scratch, &mut out)
                    .expect("the routed body runs");
                for (total, value) in sum.iter_mut().zip(out.iter()) {
                    *total += value;
                }
            }
            sum
        }
        let released = run(false, 1);
        for world in [2usize, 4] {
            let split = run(false, world);
            assert_eq!(
                released
                    .iter()
                    .zip(split.iter())
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count(),
                0,
                "the released E2M1 arm regroups exactly at {world} ranks"
            );
        }
        let row = run(true, 1);
        let magnitude = row.iter().map(|value| value.abs()).fold(0.0f32, f32::max);
        for world in [2usize, 4] {
            let split = run(true, world);
            let differing = row
                .iter()
                .zip(split.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let max_abs = row
                .iter()
                .zip(split.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let relative = max_abs / magnitude.max(f32::MIN_POSITIVE);
            assert!(
                differing > 0,
                "the row-scaled split rounds at {world} ranks"
            );
            assert!(
                relative <= 1.0e-5,
                "the row-scaled regrouping band at {world} ranks is {relative:e}"
            );
        }
    }

    /// A chunk's rows are the whole block's output: the block is zero when every expert is zero,
    /// which is what the storage tests above build on.
    #[test]
    fn a_zeroed_block_produces_zero() {
        let cfg = ModelConfig::tiny();
        let source = zero_block("layers.0", &cfg);
        let mut scratch = MoeScratch::for_config(&cfg);
        let x: Vec<f32> = (0..2 * cfg.dim).map(|index| index as f32 * 0.5).collect();
        let mut out = vec![9.0f32; 2 * cfg.dim];
        moe_forward(&cfg, "layers.0", &x, &source, BIG, &mut scratch, &mut out).unwrap();
        assert!(out.iter().all(|value| *value == 0.0));
    }

    /// A static rule reads each projection's own calibrated scale, splits the gate's input from
    /// the up's when they differ, and on a typed walk hands its output back in BF16.
    #[test]
    fn a_static_activation_reads_three_scales_and_rounds_on_a_typed_walk() {
        use sparkflash_model::format::ActivationRule;
        let scale = |source: Hand, leaf: &str, value: f32| {
            source.with(
                &format!("layers.0.ffn.experts.0.{leaf}.input_scale"),
                DType::F32,
                &[1],
                f32_bytes(&[value]),
            )
        };
        let source = scale(
            scale(scale(Hand::default(), "w1", 1.0 / 6.0), "w3", 1.0 / 3.0),
            "w2",
            0.5,
        );
        let activation = Activation::read(
            Some(ActivationRule::Nvfp4Static),
            &source,
            "layers.0.ffn.experts.0",
            BIG,
        )
        .unwrap()
        .unwrap();
        assert_eq!(activation.scales, [1.0 / 6.0, 1.0 / 3.0, 0.5]);
        assert!(activation.split_gate_up());
        let mut row = vec![0.0f32; 16];
        row[..4].copy_from_slice(&[3.0, 1.3, -0.1, 0.2]);
        let (gate, up) = Activation::gate_up_inputs(Some(activation), &row, true).unwrap();
        assert_eq!(&gate[..4], &[3.0, 1.5, 0.0, 0.25]);
        assert!(up.is_some(), "the up reads its own scale");
        let mut odd = vec![1.0f32 / 3.0; 16];
        odd[0] = 3.0;
        activation.apply(Activation::DOWN, &mut odd, true).unwrap();
        assert!(odd.iter().all(|value| quant::bf16_round(*value) == *value));
        // A dynamic rule reads no scale; a missing static one is refused by name.
        let dynamic = Activation::read(Some(ActivationRule::Mxfp8), &Hand::default(), "x", BIG)
            .unwrap()
            .unwrap();
        assert!(!dynamic.split_gate_up());
        let missing = Activation::read(
            Some(ActivationRule::Nvfp4Static),
            &Hand::default(),
            "layers.0.ffn.experts.0",
            BIG,
        )
        .unwrap_err()
        .to_string();
        assert!(missing.contains("w1.input_scale"), "{missing}");
    }
}
