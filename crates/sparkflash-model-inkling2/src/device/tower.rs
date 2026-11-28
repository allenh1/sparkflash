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

// The tower's order of operations follows Hugging Face Transformers' Inkling-2 implementation
// (src/transformers/models/inkling2/modeling_inkling2.py; Copyright 2026 the HuggingFace Team,
// Apache License 2.0), as the host reference in crate::vision does. No Transformers source is
// copied; see NOTICE.

//! Inkling-2-Small's vision tower on one device: the shared driver
//! ([sparkflash_kernels::inkling_tower::InklingTower], which the base also runs) over the
//! relative-stack image's bodies, and the crate's own widening of its bf16 rows to the f32 rows
//! the crate's image splice reads.
//!
//! The tower is held to the f32 host reference by a test rather than to bit equality: a bf16
//! walk and an f32 one cannot agree to the last bit.

use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr};
use sparkflash_kernels::images::{Image, relative_stack_cubin};
use sparkflash_kernels::inkling_tower::{InklingTower, TowerGeometry};
use sparkflash_ops::plan::Precision;
use sparkflash_weights::WeightSource;

use super::Bound;

use crate::config::InklingVisionConfig;

const BF16: usize = 2;
/// The block the widening launch runs.
const BLOCK: u32 = 256;

/// The tower on one device; see the module documentation.
pub struct InklingVisionTower {
    config: InklingVisionConfig,
    tower: InklingTower,
    widen: Bound,
    /// The bf16 rows the tower writes before they are widened, grown (never shrunk).
    staging: Option<(Deviceptr, usize)>,
}

// SAFETY: the kernel handle and device pointers are driver handles. Every launch and copy goes
// to the default stream of the context the caller holds current, and the owner serialises use
// behind a lock, which is the argument the text arm's own kernel table makes.
unsafe impl Send for InklingVisionTower {}
// SAFETY: as above; no method takes `&self` and mutates device state.
unsafe impl Sync for InklingVisionTower {}

impl std::fmt::Debug for InklingVisionTower {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("InklingVisionTower")
            .field("tower", &self.tower)
            .field("device_bytes", &self.device_bytes())
            .finish_non_exhaustive()
    }
}

/// The geometry the shared driver checks, from the crate's parsed config.
fn geometry(config: &InklingVisionConfig) -> TowerGeometry {
    TowerGeometry {
        depth: config.depth,
        hidden: config.hidden_size,
        heads: config.heads,
        patch: config.patch_size,
        merge: config.adapter_merge_size,
        projection_hidden_dim: config.projection_hidden_dim,
        posemb_grid_size: config.posemb_grid_size,
        layer_norm_eps: config.layer_norm_eps as f32,
        out_hidden: config.out_hidden_size,
    }
}

impl InklingVisionTower {
    /// Loads the kernels and uploads the tower's tensors from `source` (the checkpoint).
    ///
    /// # Errors
    /// A geometry the kernels are not written for, a build without the relative-stack image, a
    /// missing symbol or tensor, a tensor whose dtype or shape is not the release's, or the
    /// driver's failure.
    pub fn load(
        cuda: &Cuda,
        config: &InklingVisionConfig,
        source: &dyn WeightSource,
    ) -> Result<Self, String> {
        let cubin = relative_stack_cubin();
        if cubin.is_empty() {
            return Err(
                "this build has no relative-stack cubin: the device tower's kernels are \
                        kernels/opt_vision_sm121.cu"
                    .to_owned(),
            );
        }
        let widen = Bound::new(
            cuda,
            Image::RelativeStack,
            cubin,
            "epilogue_widen_f32",
            Precision::F32,
        )?;
        let tower = InklingTower::load(cuda, &geometry(config), cubin, source)?;
        Ok(Self {
            config: config.clone(),
            tower,
            widen,
            staging: None,
        })
    }

    /// The tower's geometry.
    #[must_use]
    pub fn config(&self) -> &InklingVisionConfig {
        &self.config
    }

    /// Device bytes the weights, the scratch and the staging rows hold.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        self.tower.device_bytes() + self.staging.map_or(0, |(_, bytes)| bytes)
    }

    /// The tokens a canvas of `height` by `width` pixels makes.
    ///
    /// # Errors
    /// As [InklingTower::tokens].
    pub fn tokens(&self, height: usize, width: usize) -> Result<usize, String> {
        self.tower.tokens(height, width)
    }

    /// Runs the tower over one RGB canvas (`height * width * 3` bytes, rows top to bottom) and
    /// writes its image tokens to `out`: [Self::tokens] rows of `out_hidden_size` f32, one a cell
    /// in raster order. Returns the token count. The writes are queued on the default stream.
    ///
    /// # Errors
    /// As [InklingTower::encode], or the driver's failure.
    pub fn encode(
        &mut self,
        cuda: &Cuda,
        canvas: &[u8],
        height: usize,
        width: usize,
        out: Deviceptr,
    ) -> Result<usize, String> {
        let count = self.tower.tokens(height, width)? * self.config.out_hidden_size;
        let staging = self.staging_for(cuda, count * BF16)?;
        let tokens = self.tower.encode(cuda, canvas, height, width, staging)?;
        cuda.launch(
            self.widen.kernel(),
            (blocks(count).min(65_535), 1, 1),
            (BLOCK, 1, 1),
            &[staging.0, out.0, count as u64],
        )?;
        Ok(tokens)
    }

    /// Frees the weights, the scratch and the staging rows.
    pub fn free(&mut self, cuda: &Cuda) {
        self.tower.free(cuda);
        if let Some((staging, _)) = self.staging.take() {
            cuda.free_buffers(&[&staging]);
        }
    }

    /// The staging rows, grown (never shrunk) to `bytes`.
    fn staging_for(&mut self, cuda: &Cuda, bytes: usize) -> Result<Deviceptr, String> {
        if let Some((base, held)) = self.staging
            && held >= bytes
        {
            return Ok(base);
        }
        if let Some((base, _)) = self.staging.take() {
            // The previous canvas's launches may still read it.
            cuda.synchronize()?;
            cuda.free_buffers(&[&base]);
        }
        let mut total = 0usize;
        let base = cuda.alloc(bytes, &mut total)?;
        self.staging = Some((base, bytes));
        Ok(base)
    }
}

/// The blocks of [BLOCK] threads that cover `threads`, at least one.
fn blocks(threads: usize) -> u32 {
    u32::try_from(threads.div_ceil(BLOCK as usize).max(1)).unwrap_or(u32::MAX)
}
