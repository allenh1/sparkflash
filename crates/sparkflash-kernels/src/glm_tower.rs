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

//! GLM-5.3-Flash's vision tower, bound from the released checkpoint's own tensor list.

//! The released checkpoint spells the tower `model.visual.*`; the base's layout renames it under
//! the `vision.` stack, and the synthetic tower fixture spells it that way, so both are accepted.
//! The list is explicit rather than a family table: every tensor the tower holds is named here with
//! the shape the body that reads it expects, and a checkpoint that states another shape is refused
//! by name before a byte is uploaded.
//!
//! The arithmetic is the base's own bodies (see `opt_vision_sm121.cu`): the patch embed is a GEMM
//! over the patch kernel's padded row, the 2 x 2 convolution is `merge_2x2` followed by a GEMM, and
//! the merger is a projection, a LayerNorm with its GELU, and a bias-free gated SwiGLU.

use crate::cuda_driver::{Cuda, Deviceptr, Kernel};
use crate::vision_tower::{PlacedTensor, SAMPLES_BYTES};
use sparkflash_engine::{DType, WeightSource};
use sparkflash_vision::front_end::SampleTable;

pub use crate::vision_tower::{BASE_PREFIX, RELEASED_PREFIX};
/// The tower's width.
pub const DIM: usize = 1024;
/// Query heads a patch has.
pub const HEADS: usize = 16;
/// A head's width.
pub const HEAD_DIM: usize = 64;
/// Blocks the tower runs.
pub const LAYERS: usize = 24;
/// The MLP's intermediate width.
pub const INTERMEDIATE: usize = 4096;
/// The merged row's width, and the width of a row handed to the language model.
pub const OUT_HIDDEN: usize = 4096;
/// The merger's gated intermediate width.
pub const MERGER_INTERMEDIATE: usize = 10_240;
/// The patch side.
pub const PATCH: usize = 14;
/// Temporal slots a patch kernel writes.
pub const TEMPORAL: usize = 2;
/// The spatial merge side.
pub const MERGE: usize = 2;
/// A token's patch features (`TEMPORAL * 3 * PATCH * PATCH`).
pub const PATCH_FEATURES: usize = TEMPORAL * 3 * PATCH * PATCH;
/// A token's row pitch: its features rounded up to the GEMM's 32-value K step (1,176 -> 1,184).
pub const PATCH_STRIDE: usize = PATCH_FEATURES.div_ceil(32) * 32;
/// The description's vision epsilon.
pub const EPS: f32 = 1e-5;
/// A tensor's first byte is 256-byte aligned, as the arena's rows are.
const ALIGN: usize = 256;

/// A tensor's matrix shape in the arena: `(rows, width)`.
///
/// The two convolutions are stored `[out, c, ky, kx]` and `[out, c, 2, 2]`, and every body that
/// reads them walks their trailing axes as one reduction, so their rows are their output channels
/// and their width is the product of everything after it. Treating the last axis as the width
/// instead would scatter a patch weight into 86,016 fourteen-value rows and read zeros, which is
/// exactly the fault the first device run of this tower found. Everything else is already a matrix
/// (`[n, k]`) or a vector, whose width is its last axis.
fn matrix_shape(name: &str, shape: &[usize]) -> (usize, usize) {
    let tail = shape[1..].iter().product::<usize>().max(1);
    if name.ends_with("patch_embed.proj.weight") || name.ends_with("downsample.weight") {
        return (shape[0], tail);
    }
    let width = shape[shape.len() - 1].max(1);
    let rows = shape[..shape.len() - 1].iter().product::<usize>().max(1);
    (rows, width)
}

/// A row's pitch in the arena: the patch weight's rows are a token's features and the GEMM that
/// reads them walks K in whole 32-value steps, so they are stored at the padded pitch (1,176 ->
/// 1,184). Every other row is its own width.
fn stride_for(name: &str, width: usize) -> usize {
    if name.ends_with("patch_embed.proj.weight") {
        PATCH_STRIDE
    } else {
        width
    }
}

/// Every tensor the tower reads, as the base names it, with the shape the body that reads it
/// expects. The order is the placement's order, and [TowerWeights] indexes into it by name.
#[must_use]
pub fn tower_tensors() -> Vec<(String, Vec<usize>)> {
    let mut tensors = vec![
        (
            format!("{BASE_PREFIX}patch_embed.proj.weight"),
            vec![DIM, 3, TEMPORAL, PATCH, PATCH],
        ),
        (format!("{BASE_PREFIX}patch_embed.proj.bias"), vec![DIM]),
    ];
    for layer in 0..LAYERS {
        let at = format!("{BASE_PREFIX}blocks.{layer}");
        tensors.extend([
            (format!("{at}.norm1.weight"), vec![DIM]),
            (format!("{at}.attn.qkv.weight"), vec![3 * DIM, DIM]),
            (format!("{at}.attn.qkv.bias"), vec![3 * DIM]),
            (format!("{at}.attn.q_norm.weight"), vec![HEAD_DIM]),
            (format!("{at}.attn.k_norm.weight"), vec![HEAD_DIM]),
            (format!("{at}.attn.proj.weight"), vec![DIM, DIM]),
            (format!("{at}.attn.proj.bias"), vec![DIM]),
            (format!("{at}.norm2.weight"), vec![DIM]),
            (
                format!("{at}.mlp.gate_proj.weight"),
                vec![INTERMEDIATE, DIM],
            ),
            (format!("{at}.mlp.gate_proj.bias"), vec![INTERMEDIATE]),
            (format!("{at}.mlp.up_proj.weight"), vec![INTERMEDIATE, DIM]),
            (format!("{at}.mlp.up_proj.bias"), vec![INTERMEDIATE]),
            (
                format!("{at}.mlp.down_proj.weight"),
                vec![DIM, INTERMEDIATE],
            ),
            (format!("{at}.mlp.down_proj.bias"), vec![DIM]),
        ]);
    }
    tensors.extend([
        (format!("{BASE_PREFIX}post_layernorm.weight"), vec![DIM]),
        (
            format!("{BASE_PREFIX}downsample.weight"),
            vec![OUT_HIDDEN, DIM, MERGE, MERGE],
        ),
        (format!("{BASE_PREFIX}downsample.bias"), vec![OUT_HIDDEN]),
        (
            format!("{BASE_PREFIX}merger.proj.weight"),
            vec![OUT_HIDDEN, OUT_HIDDEN],
        ),
        (
            format!("{BASE_PREFIX}merger.post_projection_norm.weight"),
            vec![OUT_HIDDEN],
        ),
        (
            format!("{BASE_PREFIX}merger.post_projection_norm.bias"),
            vec![OUT_HIDDEN],
        ),
        (
            format!("{BASE_PREFIX}merger.gate_proj.weight"),
            vec![MERGER_INTERMEDIATE, OUT_HIDDEN],
        ),
        (
            format!("{BASE_PREFIX}merger.up_proj.weight"),
            vec![MERGER_INTERMEDIATE, OUT_HIDDEN],
        ),
        (
            format!("{BASE_PREFIX}merger.down_proj.weight"),
            vec![OUT_HIDDEN, MERGER_INTERMEDIATE],
        ),
    ]);
    tensors
}

/// One kernel handle the encode launches.
///
/// The handles are loaded at open so a missing symbol fails the boot rather than the first image.
struct Kernels {
    patchify: Kernel,
    gemm: Kernel,
    rmsnorm: Kernel,
    head_norm: Kernel,
    rope: Kernel,
    attn: Kernel,
    swiglu: Kernel,
    swiglu_merger: Kernel,
    layernorm_gelu: Kernel,
    merge: Kernel,
    /// The 4,096-wide span-row copy, from its own image.
    span_rows: Kernel,
}

/// The tower's weights in one arena, with the kernels that read them.
pub struct GlmTower {
    /// The modules the kernels were loaded from. Dropping them unloads the code the handles point
    /// at, so the tower owns them for as long as it lives.
    _modules: Vec<crate::cuda_driver::Module>,
    /// The arena holding every weight, 256-byte aligned rows.
    pub arena: Deviceptr,
    /// Each tensor's absolute device address, by the base name [tower_tensors] gives it.
    offsets: std::collections::BTreeMap<String, u64>,
    /// The arena's byte length, for the release.
    pub arena_bytes: usize,
    /// The patch kernel's [SampleTable], in the arena.
    samples: Deviceptr,
    kernels: Kernels,
}

impl GlmTower {
    /// Binds the released tower from `source` and loads its bodies from `cubin`
    /// (`temporal_vision_sm121.cubin`).
    ///
    /// Every tensor is named and shape-checked before it is uploaded: a checkpoint that stores
    /// another width, another layer count or another patch is refused by name with the shape it
    /// does store, rather than bound behind a body compiled for these.
    ///
    /// # Errors
    /// A missing tensor, a stored shape or dtype that is not the one its body reads, or the
    /// driver's failure.
    pub fn load(
        cuda: &Cuda,
        cubin: &[u8],
        span_rows_cubin: &[u8],
        source: &dyn WeightSource,
        samples: &SampleTable,
    ) -> Result<Self, String> {
        let tensors = tower_tensors();
        // The patch weight's rows are a token's features, and the GEMM that reads it walks K in
        // whole 32-value steps, so the rows are stored at the padded pitch (1,176 -> 1,184).
        let mut placed = Vec::with_capacity(tensors.len());
        let mut at = 0usize;
        for (name, shape) in &tensors {
            let (rows, width) = matrix_shape(name, shape);
            let stride = stride_for(name, width);
            placed.push(PlacedTensor {
                name: name.clone(),
                shape: shape.clone(),
                stride,
                offset: at,
            });
            at += (rows * stride * 2).next_multiple_of(ALIGN);
        }
        let samples_at = at;
        at += SAMPLES_BYTES;
        let mut total = 0usize;
        let arena = cuda.alloc(at, &mut total)?;
        let mut offsets = std::collections::BTreeMap::new();
        let mut upload = || -> Result<(), String> {
            for item in &placed {
                let suffix = item.name.strip_prefix(BASE_PREFIX).unwrap_or(&item.name);
                let released = format!("{RELEASED_PREFIX}{suffix}");
                let found = source
                    .spec(&released)
                    .map(|spec| (released.clone(), spec))
                    .or_else(|_| {
                        source
                            .spec(&item.name)
                            .map(|spec| (item.name.clone(), spec))
                    })
                    .map_err(|error| format!("{}: {error}", item.name))?;
                let (name, spec) = found;
                if spec.dtype != DType::BF16 || spec.shape != item.shape {
                    return Err(format!(
                        "{name}: {:?} {:?}, expected BF16 {:?}",
                        spec.dtype, spec.shape, item.shape
                    ));
                }
                let bytes = source
                    .read(&name)
                    .map_err(|error| format!("{name}: {error}"))?;
                let (_, width) = matrix_shape(&item.name, &item.shape);
                let dst = arena.offset(item.offset);
                if item.stride == width {
                    cuda.copy_htod(&dst, &bytes)?;
                } else {
                    let mut padded = vec![0u8; bytes.len() / width * item.stride];
                    for (row, src) in bytes.chunks_exact(width * 2).enumerate() {
                        let start = row * item.stride * 2;
                        padded[start..start + src.len()].copy_from_slice(src);
                    }
                    cuda.copy_htod(&dst, &padded)?;
                }
                offsets.insert(item.name.clone(), dst.0);
            }
            cuda.copy_htod(&arena.offset(samples_at), &samples.bytes())
        };
        if let Err(error) = upload() {
            cuda.free_buffers(&[&arena]);
            return Err(error);
        }
        let mut modules = Vec::new();
        let mut kernel = |name: &'static str| -> Result<Kernel, String> {
            let (module, kernel) = cuda.load_named(cubin, name)?;
            modules.push(module);
            Ok(kernel)
        };
        let kernels = Kernels {
            patchify: kernel("opt_vision_patchify_temporal")?,
            gemm: kernel("opt_vision_gemm")?,
            rmsnorm: kernel("opt_vision_rmsnorm_eps")?,
            head_norm: kernel("opt_vision_head_rmsnorm")?,
            rope: kernel("opt_vision_rope")?,
            attn: kernel("opt_vision_attn")?,
            swiglu: kernel("opt_vision_swiglu_clamped")?,
            swiglu_merger: kernel("opt_vision_swiglu_merger")?,
            layernorm_gelu: kernel("opt_vision_layernorm_gelu")?,
            merge: kernel("opt_vision_merge_2x2")?,
            // The span-row copy is the 4,096-wide instance, which lives in its own image.
            span_rows: {
                let (module, kernel) =
                    cuda.load_named(span_rows_cubin, "opt_vision_span_rows_4096_sm121")?;
                modules.push(module);
                kernel
            },
        };
        Ok(Self {
            _modules: modules,
            arena,
            offsets,
            arena_bytes: total,
            samples: arena.offset(samples_at),
            kernels,
        })
    }

    /// Copies `count` of the chunk's span rows: `table` pairs (chunk offset, source row), and the
    /// rows are `OUT_HIDDEN` wide, so the body is the 4,096-wide span-row instance — its own cubin,
    /// because one cubin may hold one instance of an entry and the released tower's rows are wider.
    ///
    /// # Errors
    /// The driver's failure.
    pub fn copy_rows(
        &self,
        cuda: &Cuda,
        table: Deviceptr,
        slot: Deviceptr,
        count: usize,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        cuda.launch(
            self.kernels.span_rows,
            (count as u32, 1, 1),
            (256, 1, 1),
            &[table.0, slot.0],
        )
    }

    /// Frees the arena. The modules unload when the tower itself drops.
    pub fn free(self, cuda: &Cuda) {
        cuda.free_buffers(&[&self.arena]);
    }

    /// One tensor's device address.
    ///
    /// # Errors
    /// A name the tower does not hold, which only an encode written against another list can ask
    /// for.
    fn at(&self, name: &str) -> Result<Deviceptr, String> {
        self.offsets
            .get(name)
            .copied()
            .map(Deviceptr)
            .ok_or_else(|| format!("glm tower: no tensor named {name}"))
    }
}

/// Where an encode may leave its intermediates, for a comparison with the reference's own stage
/// outputs. A `None` stage is skipped; the buffers are the caller's, so an encode allocates
/// nothing extra.
#[derive(Default, Clone, Copy)]
pub struct Probes {
    /// The patch embed's output: `[tokens][DIM]` BF16, before any block.
    pub patches: Option<Deviceptr>,
    /// The stream after block 0: `[tokens][DIM]` BF16.
    pub block0: Option<Deviceptr>,
    /// The stream after every block: `[LAYERS][tokens][DIM]` BF16, block-major. A reference
    /// that carries each block's output says where a divergence starts inside the stack.
    pub blocks: Option<Deviceptr>,
    /// The post-norm, post-downsample rows: `[groups][OUT_HIDDEN]` BF16, before the merger.
    pub vit: Option<Deviceptr>,
    /// The merger's projection: `[groups][OUT_HIDDEN]` BF16, before its norm.
    pub merger_proj: Option<Deviceptr>,
    /// The merger's LayerNorm and GELU: `[groups][OUT_HIDDEN]` BF16, before the gated SwiGLU.
    pub merger_gelu: Option<Deviceptr>,
    /// The reference's own stream at every stage boundary, `[LAYERS + 1][tokens][DIM]` BF16:
    /// entry `k` replaces the stream entering block `k` (entry 0 is the patch embed's output) and
    /// entry `LAYERS` the stream entering the post norm. Seeded, each block starts from the
    /// reference's input, so `blocks` holds every block's own error rather than the stack's
    /// accumulated one, and the tail (post norm, merge, downsample, merger) is measured alone.
    pub seeds: Option<Deviceptr>,
}

/// What one encode produced: the token grid the tower saw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    /// Patch tokens the canvas made (the merge's input).
    pub tokens: usize,
    /// Merge cells, and the rows the encode writes.
    pub groups: usize,
    /// The token grid's width in merge cells.
    pub cells_w: usize,
}

impl GlmTower {
    /// Encodes one canvas (`height * width * 3` bytes, rows of RGB) into `groups` BF16 rows of
    /// `OUT_HIDDEN`, at `out`.
    ///
    /// The stack is the reference's ViT: the patch embed as a GEMM over the patch kernel's padded
    /// row, twenty-four blocks of norm, qkv, per-head q/k norm, rotary, attention, projection and a
    /// clamped SwiGLU MLP, each with its residual, then the post norm, the 2 x 2 merge, the
    /// downsample convolution as a GEMM, and the merger (projection, LayerNorm with its GELU, and a
    /// bias-free gated SwiGLU).
    ///
    /// # Errors
    /// A canvas whose sides are not whole patch-merge cells, the driver's failure, or a launch
    /// whose shape its body cannot take.
    pub fn encode(
        &self,
        cuda: &Cuda,
        canvas: &[u8],
        height: usize,
        width: usize,
        limit: f32,
        out: Deviceptr,
    ) -> Result<Grid, String> {
        self.encode_probed(cuda, canvas, height, width, limit, out, &Probes::default())
    }

    /// Encodes one canvas and leaves the stages `probes` names for a comparison with the
    /// reference's own: the patch embed's output, the stream after block 0, and the rows after the
    /// downsample but before the merger.
    ///
    /// # Errors
    /// A canvas whose sides are not whole patch-merge cells, the driver's failure, or a launch
    /// whose shape its body cannot take.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_probed(
        &self,
        cuda: &Cuda,
        canvas: &[u8],
        height: usize,
        width: usize,
        limit: f32,
        out: Deviceptr,
        probes: &Probes,
    ) -> Result<Grid, String> {
        let cell = PATCH * MERGE;
        if height == 0 || width == 0 || !height.is_multiple_of(cell) || !width.is_multiple_of(cell)
        {
            return Err(format!(
                "glm tower: a {width} x {height} canvas is not whole {cell}-pixel cells (patch {PATCH}, merge {MERGE})"
            ));
        }
        if canvas.len() != height * width * 3 {
            return Err(format!(
                "glm tower: a {width} x {height} canvas is {} bytes, not {}",
                canvas.len(),
                height * width * 3
            ));
        }
        let (n_patch_h, n_patch_w) = (height / PATCH, width / PATCH);
        let tokens = n_patch_h * n_patch_w;
        let groups = tokens / (MERGE * MERGE);
        let cells_w = n_patch_w / MERGE;
        let grid = Grid {
            tokens,
            groups,
            cells_w,
        };
        let mut total = 0usize;
        let mut buffers = Vec::new();
        let mut alloc = |bytes: usize| -> Result<Deviceptr, String> {
            let ptr = cuda.alloc(bytes.max(2), &mut total)?;
            buffers.push(ptr);
            Ok(ptr)
        };
        let run =
            |alloc: &mut dyn FnMut(usize) -> Result<Deviceptr, String>| -> Result<(), String> {
                let bf16 = |count: usize| count * 2;
                let canvas_dev = alloc(height * width * 3)?;
                let patched = alloc(bf16(tokens * PATCH_STRIDE))?;
                let x = alloc(bf16(tokens * DIM))?;
                let normed = alloc(bf16(tokens * DIM))?;
                let qkv = alloc(bf16(tokens * 3 * DIM))?;
                let attn_out = alloc(bf16(tokens * DIM))?;
                let gate_up = alloc(bf16(tokens * 2 * INTERMEDIATE))?;
                let act = alloc(bf16(tokens * INTERMEDIATE))?;
                let merged = alloc(bf16(groups * OUT_HIDDEN))?;
                let merger_x = alloc(bf16(groups * OUT_HIDDEN))?;
                let merger_normed = alloc(bf16(groups * OUT_HIDDEN))?;
                let merger_gate_up = alloc(bf16(groups * 2 * MERGER_INTERMEDIATE))?;
                let merger_act = alloc(bf16(groups * MERGER_INTERMEDIATE))?;
                cuda.copy_htod(&canvas_dev, canvas)?;
                // The patch embed: the kernel writes a token's padded row, the GEMM reads it.
                cuda.launch(
                    self.kernels.patchify,
                    ((tokens * PATCH_STRIDE).div_ceil(256) as u32, 1, 1),
                    (256, 1, 1),
                    &[
                        canvas_dev.0,
                        self.samples.0,
                        patched.0,
                        height as u64,
                        width as u64,
                        cells_w as u64,
                        tokens as u64,
                    ],
                )?;
                self.gemm(
                    cuda,
                    patched,
                    self.at("vision.patch_embed.proj.weight")?,
                    Some(self.at("vision.patch_embed.proj.bias")?),
                    x,
                    tokens,
                    DIM,
                    PATCH_STRIDE,
                    PATCH_STRIDE,
                    DIM,
                    0,
                )?;
                if let Some(dst) = probes.patches {
                    cuda.copy_dtod(&dst, &x, tokens * DIM * 2)?;
                }
                let eps = u64::from(EPS.to_bits());
                let seed = |stage: usize| match probes.seeds {
                    Some(seeds) => cuda.copy_dtod(
                        &x,
                        &seeds.offset(stage * tokens * DIM * 2),
                        tokens * DIM * 2,
                    ),
                    None => Ok(()),
                };
                for layer in 0..LAYERS {
                    seed(layer)?;
                    let at = |suffix: &str| format!("{BASE_PREFIX}blocks.{layer}.{suffix}");
                    let norm = |normed: Deviceptr, weight: &str| {
                        let weight = self.at(&at(weight))?;
                        cuda.launch(
                            self.kernels.rmsnorm,
                            ((tokens.div_ceil(8)) as u32, 1, 1),
                            (256, 1, 1),
                            &[x.0, weight.0, normed.0, tokens as u64, eps],
                        )
                    };
                    norm(normed, "norm1.weight")?;
                    // The qkv projection, then the per-head q/k norm on the fused row's q and k thirds.
                    self.gemm(
                        cuda,
                        normed,
                        self.at(&at("attn.qkv.weight"))?,
                        Some(self.at(&at("attn.qkv.bias"))?),
                        qkv,
                        tokens,
                        3 * DIM,
                        DIM,
                        DIM,
                        3 * DIM,
                        0,
                    )?;
                    for (third, weight) in
                        [(0usize, "attn.q_norm.weight"), (1, "attn.k_norm.weight")]
                    {
                        let weight = self.at(&at(weight))?;
                        let base = qkv.offset(third * DIM * 2);
                        cuda.launch(
                            self.kernels.head_norm,
                            ((tokens * HEADS).div_ceil(8) as u32, 1, 1),
                            (256, 1, 1),
                            &[
                                base.0,
                                weight.0,
                                base.0,
                                (tokens * HEADS) as u64,
                                eps,
                                (3 * DIM) as u64,
                                HEADS as u64,
                            ],
                        )?;
                    }
                    cuda.launch(
                        self.kernels.rope,
                        ((tokens * DIM).div_ceil(256) as u32, 1, 1),
                        (256, 1, 1),
                        &[qkv.0, tokens as u64, cells_w as u64, MERGE as u64],
                    )?;
                    cuda.launch(
                        self.kernels.attn,
                        (tokens.div_ceil(64) as u32, HEADS as u32, 1),
                        (128, 1, 1),
                        &[qkv.0, attn_out.0, tokens as u64],
                    )?;
                    // The projection adds into the stream's row (flags 1), then the MLP.
                    self.gemm(
                        cuda,
                        attn_out,
                        self.at(&at("attn.proj.weight"))?,
                        Some(self.at(&at("attn.proj.bias"))?),
                        x,
                        tokens,
                        DIM,
                        DIM,
                        DIM,
                        DIM,
                        1,
                    )?;
                    norm(normed, "norm2.weight")?;
                    for (half, suffix) in [(0usize, "mlp.gate_proj"), (1, "mlp.up_proj")] {
                        let weight = self.at(&at(&format!("{suffix}.weight")))?;
                        let bias = self.at(&at(&format!("{suffix}.bias")))?;
                        let dst = gate_up.offset(half * INTERMEDIATE * 2);
                        self.gemm(
                            cuda,
                            normed,
                            weight,
                            Some(bias),
                            dst,
                            tokens,
                            INTERMEDIATE,
                            DIM,
                            DIM,
                            2 * INTERMEDIATE,
                            0,
                        )?;
                    }
                    cuda.launch(
                        self.kernels.swiglu,
                        ((tokens * (INTERMEDIATE / 2)).div_ceil(256) as u32, 1, 1),
                        (256, 1, 1),
                        &[gate_up.0, act.0, tokens as u64, u64::from(limit.to_bits())],
                    )?;
                    self.gemm(
                        cuda,
                        act,
                        self.at(&at("mlp.down_proj.weight"))?,
                        Some(self.at(&at("mlp.down_proj.bias"))?),
                        x,
                        tokens,
                        DIM,
                        INTERMEDIATE,
                        INTERMEDIATE,
                        DIM,
                        1,
                    )?;
                    if layer == 0
                        && let Some(dst) = probes.block0
                    {
                        cuda.copy_dtod(&dst, &x, tokens * DIM * 2)?;
                    }
                    if let Some(dst) = probes.blocks {
                        cuda.copy_dtod(
                            &dst.offset(layer * tokens * DIM * 2),
                            &x,
                            tokens * DIM * 2,
                        )?;
                    }
                }
                seed(LAYERS)?;
                let post = self.at(&format!("{BASE_PREFIX}post_layernorm.weight"))?;
                cuda.launch(
                    self.kernels.rmsnorm,
                    (tokens.div_ceil(8) as u32, 1, 1),
                    (256, 1, 1),
                    &[x.0, post.0, normed.0, tokens as u64, eps],
                )?;
                // The merge reorders the cells' four tokens into one 4,096-wide row; the downsample
                // convolution is then a GEMM over that row (the weight's [4096, 1024, 2, 2] is
                // [4096, 4096] in exactly this feature order).
                cuda.launch(
                    self.kernels.merge,
                    ((groups * 4 * DIM).div_ceil(256) as u32, 1, 1),
                    (256, 1, 1),
                    &[normed.0, merged.0, groups as u64],
                )?;
                self.gemm(
                    cuda,
                    merged,
                    self.at(&format!("{BASE_PREFIX}downsample.weight"))?,
                    Some(self.at(&format!("{BASE_PREFIX}downsample.bias"))?),
                    merger_x,
                    groups,
                    OUT_HIDDEN,
                    OUT_HIDDEN,
                    OUT_HIDDEN,
                    OUT_HIDDEN,
                    0,
                )?;
                if let Some(dst) = probes.vit {
                    cuda.copy_dtod(&dst, &merger_x, groups * OUT_HIDDEN * 2)?;
                }
                self.gemm(
                    cuda,
                    merger_x,
                    self.at(&format!("{BASE_PREFIX}merger.proj.weight"))?,
                    None,
                    merger_normed,
                    groups,
                    OUT_HIDDEN,
                    OUT_HIDDEN,
                    OUT_HIDDEN,
                    OUT_HIDDEN,
                    0,
                )?;
                if let Some(dst) = probes.merger_proj {
                    cuda.copy_dtod(&dst, &merger_normed, groups * OUT_HIDDEN * 2)?;
                }
                // The merger's norm and GELU, then its bias-free gated SwiGLU.
                cuda.launch(
                    self.kernels.layernorm_gelu,
                    (groups.div_ceil(8) as u32, 1, 1),
                    (256, 1, 1),
                    &[
                        merger_normed.0,
                        self.at(&format!("{BASE_PREFIX}merger.post_projection_norm.weight"))?
                            .0,
                        self.at(&format!("{BASE_PREFIX}merger.post_projection_norm.bias"))?
                            .0,
                        merger_x.0,
                        groups as u64,
                        eps,
                    ],
                )?;
                if let Some(dst) = probes.merger_gelu {
                    cuda.copy_dtod(&dst, &merger_x, groups * OUT_HIDDEN * 2)?;
                }
                for (half, suffix) in [(0usize, "merger.gate_proj"), (1, "merger.up_proj")] {
                    let weight = self.at(&format!("{BASE_PREFIX}{suffix}.weight"))?;
                    let dst = merger_gate_up.offset(half * MERGER_INTERMEDIATE * 2);
                    self.gemm(
                        cuda,
                        merger_x,
                        weight,
                        None,
                        dst,
                        groups,
                        MERGER_INTERMEDIATE,
                        OUT_HIDDEN,
                        OUT_HIDDEN,
                        2 * MERGER_INTERMEDIATE,
                        0,
                    )?;
                }
                cuda.launch(
                    self.kernels.swiglu_merger,
                    (
                        (groups * (MERGER_INTERMEDIATE / 2)).div_ceil(256) as u32,
                        1,
                        1,
                    ),
                    (256, 1, 1),
                    &[
                        merger_gate_up.0,
                        merger_act.0,
                        groups as u64,
                        u64::from(limit.to_bits()),
                    ],
                )?;
                self.gemm(
                    cuda,
                    merger_act,
                    self.at(&format!("{BASE_PREFIX}merger.down_proj.weight"))?,
                    None,
                    out,
                    groups,
                    OUT_HIDDEN,
                    MERGER_INTERMEDIATE,
                    MERGER_INTERMEDIATE,
                    OUT_HIDDEN,
                    0,
                )?;
                Ok(())
            };
        let mut take = |bytes: usize| alloc(bytes);
        let result = run(&mut take);
        let refs: Vec<&Deviceptr> = buffers.iter().collect();
        cuda.free_buffers(&refs);
        result?;
        Ok(grid)
    }

    /// One BF16 GEMM launch, with the guards the body needs (K in whole 32-value steps, N in whole
    /// 8-value steps, both strides in bytes a multiple of 16).
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        cuda: &Cuda,
        a: Deviceptr,
        w: Deviceptr,
        bias: Option<Deviceptr>,
        out: Deviceptr,
        m: usize,
        n: usize,
        k: usize,
        lda: usize,
        ldo: usize,
        flags: u64,
    ) -> Result<(), String> {
        if k == 0 || !k.is_multiple_of(32) {
            return Err(format!(
                "glm tower gemm: reduction width {k} is not a positive multiple of 32"
            ));
        }
        if n == 0 || !n.is_multiple_of(8) {
            return Err(format!(
                "glm tower gemm: output width {n} is not a positive multiple of 8"
            ));
        }
        cuda.launch(
            self.kernels.gemm,
            (n.div_ceil(128) as u32, m.div_ceil(128) as u32, 1),
            (256, 1, 1),
            &[
                a.0,
                w.0,
                bias.map_or(0, |b| b.0),
                out.0,
                m as u64,
                n as u64,
                k as u64,
                lda as u64,
                ldo as u64,
                flags,
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The list is the tower's whole surface: 24 blocks of 14 tensors, the patch pair, the post
    /// norm, the downsample pair and the merger's six. A missing name would bind a tower that
    /// launches a null weight, so the count and the shape of the patch kernel are pinned.
    #[test]
    fn the_tensor_list_is_the_released_towers_surface() {
        let tensors = tower_tensors();
        assert_eq!(tensors.len(), 2 + 24 * 14 + 1 + 2 + 6);
        let by = |name: &str| {
            tensors
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, shape)| shape.clone())
                .expect("the tensor is in the list")
        };
        assert_eq!(
            by("vision.patch_embed.proj.weight"),
            vec![1024, 3, 2, 14, 14]
        );
        assert_eq!(by("vision.blocks.0.attn.qkv.weight"), vec![3072, 1024]);
        assert_eq!(by("vision.downsample.weight"), vec![4096, 1024, 2, 2]);
        assert_eq!(by("vision.merger.gate_proj.weight"), vec![10_240, 4096]);
        assert_eq!(PATCH_STRIDE, 1184);
        assert_eq!(PATCH_FEATURES, 1176);
    }

    /// A stored shape is a matrix shape or it is not, and the two convolutions are the ones that
    /// are not: their trailing axes are one reduction. Reading the last axis as the width instead
    /// would have scattered the patch weight across 86,016 fourteen-value rows, which is the fault
    /// the first device run of the tower found (cosine 0.10 against the producer's rows).
    #[test]
    fn a_convolution_is_placed_as_its_output_channels_by_its_reduction() {
        assert_eq!(
            matrix_shape("vision.patch_embed.proj.weight", &[1024, 3, 2, 14, 14]),
            (1024, 1176)
        );
        assert_eq!(
            stride_for("vision.patch_embed.proj.weight", 1176),
            PATCH_STRIDE
        );
        assert_eq!(
            matrix_shape("vision.downsample.weight", &[4096, 1024, 2, 2]),
            (4096, 4096)
        );
        assert_eq!(stride_for("vision.downsample.weight", 4096), 4096);
        assert_eq!(
            matrix_shape("vision.blocks.0.attn.qkv.weight", &[3072, 1024]),
            (3072, 1024)
        );
        assert_eq!(matrix_shape("vision.norm1", &[1024]), (1, 1024));
        // What the GEMM reads is what the arena holds: the patch weight's 1,024 rows of 1,184.
        let tensors = tower_tensors();
        let bytes: usize = tensors
            .iter()
            .map(|(name, shape)| {
                let (rows, width) = matrix_shape(name, shape);
                rows * stride_for(name, width) * 2
            })
            .sum();
        // 563.6 M parameters in BF16, plus the patch weight's padding to 1,184.
        let parameters: usize = tensors
            .iter()
            .map(|(_, shape)| shape.iter().product::<usize>())
            .sum();
        assert!(
            bytes <= parameters * 2 + 1024 * 8 * 2,
            "the arena holds {bytes} bytes for {parameters} parameters"
        );
    }
}
