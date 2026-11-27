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
use crate::vision_tower::PlacedTensor;
use sparkflash_engine::{DType, WeightSource};

/// The prefix the released checkpoint spells the tower with.
pub const RELEASED_PREFIX: &str = "model.visual.";
/// The prefix the base's layout gives the same tensors.
pub const BASE_PREFIX: &str = "vision.";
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
/// The encode that launches them is the next increment; the handles are loaded at open so a
/// missing symbol fails the boot rather than the first image.
#[allow(dead_code)]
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
}

/// The tower's weights in one arena, with the kernels that read them.
pub struct GlmTower {
    /// The arena holding every weight, 256-byte aligned rows.
    pub arena: Deviceptr,
    /// Each tensor's absolute device address, by the base name [tower_tensors] gives it.
    #[allow(dead_code)]
    offsets: std::collections::BTreeMap<String, u64>,
    /// The arena's byte length, for the release.
    pub arena_bytes: usize,
    #[allow(dead_code)]
    kernels: Kernels,
}

impl GlmTower {
    /// Binds the released tower from `source` and loads its bodies from `cubin`
    /// (`glm_vision_sm121.cubin`).
    ///
    /// Every tensor is named and shape-checked before it is uploaded: a checkpoint that stores
    /// another width, another layer count or another patch is refused by name with the shape it
    /// does store, rather than bound behind a body compiled for these.
    ///
    /// # Errors
    /// A missing tensor, a stored shape or dtype that is not the one its body reads, or the
    /// driver's failure.
    pub fn load(cuda: &Cuda, cubin: &[u8], source: &dyn WeightSource) -> Result<Self, String> {
        let tensors = tower_tensors();
        // The patch weight's rows are a token's features, and the GEMM that reads it walks K in
        // whole 32-value steps, so the rows are stored at the padded pitch (1,176 -> 1,184).
        let mut placed = Vec::with_capacity(tensors.len());
        let mut at = 0usize;
        for (name, shape) in &tensors {
            let width = shape[shape.len() - 1];
            let stride = if name.ends_with("patch_embed.proj.weight") {
                PATCH_STRIDE
            } else {
                width
            };
            let rows: usize = shape[..shape.len() - 1].iter().product::<usize>().max(1);
            placed.push(PlacedTensor {
                name: name.clone(),
                shape: shape.clone(),
                stride,
                offset: at,
            });
            at += (rows * stride * 2).next_multiple_of(ALIGN);
        }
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
                let width = item.shape[item.shape.len() - 1];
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
            Ok(())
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
            patchify: kernel("opt_vision_patchify_glm")?,
            gemm: kernel("opt_vision_gemm")?,
            rmsnorm: kernel("opt_vision_rmsnorm_eps")?,
            head_norm: kernel("opt_vision_head_rmsnorm")?,
            rope: kernel("opt_vision_rope")?,
            attn: kernel("opt_vision_attn")?,
            swiglu: kernel("opt_vision_swiglu_clamped")?,
            swiglu_merger: kernel("opt_vision_swiglu_merger")?,
            layernorm_gelu: kernel("opt_vision_layernorm_gelu")?,
            merge: kernel("opt_vision_merge_2x2")?,
        };
        Ok(Self {
            arena,
            offsets,
            arena_bytes: total,
            kernels,
        })
    }

    /// One tensor's device address.
    ///
    /// # Errors
    /// A name the tower does not hold, which only an encode written against another list can ask
    /// for.
    #[allow(dead_code)]
    fn at(&self, name: &str) -> Result<Deviceptr, String> {
        self.offsets
            .get(name)
            .copied()
            .map(Deviceptr)
            .ok_or_else(|| format!("glm tower: no tensor named {name}"))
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
}
