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

//! Images on the device path (DECISIONS.md D59): the vision tower, the span rows and the image
//! tokens' routing.
//!
//! Every position of an image span carries the placeholder id, so its embedding row is the
//! placeholder's, which lives in the [`crate::device_link::tower_rank`]'s vocabulary slice. That
//! rank also runs the vision tower: it encodes each image when the first prefill chunk that touches
//! its span runs, and between its embedding copy and the exchange it overwrites its own gather
//! slot's span rows with the delimiters (`image_start`, `image_newline`, `image_end`) and the
//! aligner rows. The exchange then hands them to the other ranks like any token's row, so nothing
//! else in the forward knows about images.
//!
//! A stack whose width the rows family has no build for (Inkling's 4,608) has no exchanged gather:
//! every rank embeds from the whole table. There every rank runs the tower on the same canvas
//! ([`crate::device_link::tower_on_every_rank`]) and, right after its own embedding, widens the
//! tower's rows over the span's image positions with the same embedding body
//! ([`DeviceLayer::vision_image_runs`]).
//!
//! The reference's gate picks an image-span token's experts with the layer's `bias_vl` instead of
//! its `bias` (model.py Gate). The router kernels route every row with `bias`; on every rank, the
//! chunk's span rows are then routed again with `bias_vl` (opt_vision_route) before the experts
//! read the choice. The Engram mask needs nothing here: the scheduler holds the span positions as
//! [`sparkflash_engram::HASH_SENTINEL`], which the hashes treat as the reference's masked tokens.

use super::*;
use crate::device_link::runs_tower;
use sparkflash_api::VisionImage;
use sparkflash_kernels::cuda_driver::{Kernel, Module};
use sparkflash_kernels::glm_tower::GlmTower;
use sparkflash_kernels::inkling_tower::{InklingTower, TowerGeometry};
use sparkflash_kernels::qwen_tower::{QwenGeometry, QwenTower};
use sparkflash_kernels::vision_tower::{Delimiter, ROW, VisionTower};

/// The tower this epoch binds: the released ten-tensor one, GLM's stack, the axial-rope ViT, or
/// Qwen's.
///
/// Which one is the checkpoint's to say, not the plan's: the released tower stores its patch
/// kernel as a matrix, GLM's as a 3-D convolution (which a plan flattens to two dimensions), and
/// the axial tower under its own backbone's name.
pub(super) enum Tower {
    /// The released ten-tensor tower, with its learned delimiter rows.
    Deepseek(VisionTower),
    /// GLM's stack: 24 blocks of q/k norm and clamped SwiGLU, a 2 x 2 merge and a merger.
    Glm(GlmTower),
    /// Inkling-2's ViT: pre-LayerNorm blocks with layer scale and an axial rotary, a resampled
    /// learned position grid, a 2 x 2 merge and a two-layer adapter.
    Axial(InklingTower),
    /// Qwen's ViT: pre-LayerNorm blocks with a (row, column) rotary over 72-wide heads and a tanh
    /// GELU MLP, a resampled learned position grid, and a 2 x 2 merge into a two-layer merger.
    Qwen(QwenTower),
}

/// Which tower a checkpoint stores.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TowerKind {
    Deepseek,
    Glm,
    Axial,
    Qwen,
}

/// The axial tower's geometry from the description's vision summary, every value the checkpoint's
/// own: a fact the description does not state is refused by name, not defaulted.
fn axial_geometry() -> Result<TowerGeometry, String> {
    let vision = crate::plan::description()
        .plan()
        .architecture()
        .vision
        .as_ref()
        .ok_or("vision: the checkpoint stores an axial tower and its description states none")?;
    let entries = vision.num_position_embeddings;
    let side = entries.isqrt();
    if side == 0 || side * side != entries {
        return Err(format!(
            "vision: the axial tower's {entries} learned positions are not a square grid"
        ));
    }
    let epsilon = vision
        .norm_epsilon
        .ok_or("vision: the axial tower's description states no LayerNorm epsilon")?;
    Ok(TowerGeometry {
        depth: vision.depth,
        hidden: vision.hidden_size,
        heads: vision.heads,
        patch: vision.patch_size,
        merge: vision.spatial_merge,
        projection_hidden_dim: vision.projection_intermediate,
        posemb_grid_size: side,
        // The kernel reads the epsilon as an f32, the producer's own type for it.
        layer_norm_eps: epsilon as f32,
        out_hidden: vision.out_hidden_size,
    })
}

/// Qwen's tower's geometry from the description's vision summary. The block and merger
/// LayerNorms' epsilon and the merger's erf GELU are fixed by the producer's modelling code rather
/// than its config (`nn.LayerNorm(eps=1e-6)`, `nn.GELU()`), so a description that states none
/// takes those; one that states another is refused by name.
fn qwen_geometry() -> Result<QwenGeometry, String> {
    use sparkflash_model::vision_geometry::VisionActivation;
    let vision = crate::plan::description()
        .plan()
        .architecture()
        .vision
        .as_ref()
        .ok_or("vision: the checkpoint stores Qwen's tower and its description states none")?;
    if let Some(activation) = vision.activation
        && activation != VisionActivation::GeluTanh
    {
        return Err(format!(
            "vision: Qwen's device tower runs a tanh-GELU MLP, and this checkpoint states {}",
            activation.name()
        ));
    }
    if let Some(activation) = vision.merger_activation
        && activation != VisionActivation::GeluErf
    {
        return Err(format!(
            "vision: Qwen's device tower runs an erf-GELU merger, and this checkpoint states {}",
            activation.name()
        ));
    }
    // The kernel reads the epsilon as an f32, the producer's own type for it.
    let eps = vision.norm_epsilon.unwrap_or(1e-6) as f32;
    let geometry = QwenGeometry {
        depth: vision.depth,
        hidden: vision.hidden_size,
        heads: vision.heads,
        intermediate: vision.intermediate,
        patch: vision.patch_size,
        temporal: vision.temporal_patch_size,
        merge: vision.spatial_merge,
        positions: vision.num_position_embeddings,
        eps,
        rope_theta: vision.rope_theta,
        out_hidden: vision.out_hidden_size,
    };
    geometry
        .check()
        .map_err(|error| format!("vision: {error}"))?;
    Ok(geometry)
}

impl Tower {
    fn free(self, cuda: &Cuda) {
        match self {
            Self::Deepseek(tower) => tower.free(cuda),
            // The tower's modules unload with it; its arena is the only buffer it holds.
            Self::Glm(tower) => tower.free(cuda),
            Self::Axial(mut tower) => tower.free(cuda),
            Self::Qwen(mut tower) => tower.free(cuda),
        }
    }

    /// Encodes one canvas into `out`, answering the LLM grid it made `(rows, columns)`.
    fn encode(
        &mut self,
        cuda: &Cuda,
        pixels: &[u8],
        height: usize,
        width: usize,
        limit: f32,
        out: Deviceptr,
    ) -> Result<(usize, usize), String> {
        match self {
            Self::Deepseek(tower) => {
                let shape = tower.encode(cuda, pixels, height, width, out)?;
                Ok((shape.n_llm_h, shape.n_llm_w))
            }
            Self::Glm(tower) => {
                let grid = tower.encode(cuda, pixels, height, width, limit, out)?;
                let merge = sparkflash_kernels::glm_tower::MERGE;
                let rows = grid.tokens / (merge * merge);
                Ok((rows / grid.cells_w.max(1), grid.cells_w))
            }
            Self::Axial(tower) => {
                let cells = sparkflash_kernels::inkling_tower::CELLS.plan(height, width)?;
                tower.encode(cuda, pixels, height, width, out)?;
                Ok(cells)
            }
            Self::Qwen(tower) => tower.encode(cuda, pixels, height, width, out),
        }
    }

    /// A learned delimiter row. Only the released tower has them: GLM's image delimiters are the
    /// language model's own vocabulary rows, so the splice skips a GLM span's delimiter positions
    /// and this is never asked for one. It refuses anyway, so a caller that forgets the skip fails
    /// by name rather than writing a row.
    fn delimiter(&self, which: Delimiter) -> Result<Deviceptr, String> {
        match self {
            Self::Deepseek(tower) => Ok(tower.delimiter(which)),
            Self::Glm(_) | Self::Axial(_) | Self::Qwen(_) => Err(
                "vision: this tower's image delimiters are the language model's own rows, so \
                 nothing is spliced at one"
                    .to_owned(),
            ),
        }
    }

    /// Copies the chunk's span rows into `slot`.
    ///
    /// A GLM span's rows are the tower's own patch rows and nothing else — its delimiters are the
    /// language model's embeddings — so the table holds only image rows and the copy is the whole
    /// of the splice.
    fn copy_rows(
        &self,
        cuda: &Cuda,
        table: Deviceptr,
        slot: Deviceptr,
        count: usize,
    ) -> Result<(), String> {
        match self {
            Self::Deepseek(tower) => tower.copy_rows(cuda, table, slot, count),
            Self::Glm(tower) => tower.copy_rows(cuda, table, slot, count),
            Self::Axial(tower) => tower.copy_rows(cuda, table, slot, count),
            // Qwen's 2,048-wide stack has no exchanged gather to splice into: every rank widens
            // the tower's rows itself (DeviceLayer::vision_image_runs), so no copy is asked for.
            Self::Qwen(_) => Err(
                "vision: Qwen's tower runs on every rank and widens its rows after the embedding; \
                 it splices no gather slot"
                    .to_owned(),
            ),
        }
    }

    /// How wide one spliced row is: the released tower's aligner writes 5,120 values, GLM's merger
    /// 4,096, so a slot's rows are the tower's to size.
    fn row_width(&self) -> usize {
        match self {
            Self::Deepseek(_) => ROW,
            Self::Glm(_) => sparkflash_kernels::glm_tower::OUT_HIDDEN,
            Self::Axial(tower) => tower.geometry().out_hidden,
            Self::Qwen(tower) => tower.geometry().out_hidden,
        }
    }

    /// The weights this tower holds, for the boot line.
    fn device_bytes(&self) -> usize {
        match self {
            Self::Deepseek(tower) => tower.device_bytes(),
            Self::Glm(tower) => tower.arena_bytes,
            Self::Axial(tower) => tower.device_bytes(),
            Self::Qwen(tower) => tower.device_bytes(),
        }
    }
}
use sparkflash_model::vision::SpanRow;
use sparkflash_vision::front_end::TowerSide;
use std::collections::HashMap;

struct VisionReload {
    kind: TowerKind,
    cubin_path: std::path::PathBuf,
    span_rows_4096_cubin_path: std::path::PathBuf,
    samples: sparkflash_vision::front_end::SampleTable,
    tower_bytes: usize,
}

fn load_vision_tower(
    cuda: &Cuda,
    reload: &VisionReload,
    source: Option<&sparkflash_engine::safetensors::SafeTensorsSource>,
    alloc_qwen: Option<&mut dyn FnMut(usize) -> Result<(Deviceptr, bool), String>>,
) -> Result<Tower, String> {
    let source = source.ok_or("vision: the tower rank has no checkpoint source")?;
    let (cubin, _) = cached_cubin(&reload.cubin_path).map_err(|error| format!("vision: {error}"))?;
    match reload.kind {
        TowerKind::Axial => {
            let mut tower =
                InklingTower::load(cuda, &axial_geometry()?, &cubin, source, &reload.samples)?;
            tower.bind_span_rows(cuda, &cubin)?;
            Ok(Tower::Axial(tower))
        }
        TowerKind::Qwen => {
            let qwen = match alloc_qwen {
                Some(alloc) => QwenTower::load_with_alloc(
                    cuda,
                    &qwen_geometry()?,
                    &cubin,
                    source,
                    &reload.samples,
                    alloc,
                )?,
                None => QwenTower::load(cuda, &qwen_geometry()?, &cubin, source, &reload.samples)?,
            };
            Ok(Tower::Qwen(qwen))
        }
        TowerKind::Glm => Ok(Tower::Glm(GlmTower::load(
            cuda,
            &cubin,
            &cached_cubin(&reload.span_rows_4096_cubin_path)
                .map_err(|error| format!("vision: the 4,096-wide span-row copy: {error}"))?
                .0,
            source,
            &reload.samples,
        )?)),
        TowerKind::Deepseek => Ok(Tower::Deepseek(VisionTower::load(
            cuda,
            &cubin,
            source,
            &reload.samples,
        )?)),
    }
}

/// The vision path's device state.
pub(super) struct VisionState {
    _module: Module,
    route: Kernel,
    /// The tower, on the tower rank only (loaded on demand when `lazy_offload` is active).
    tower: Option<Tower>,
    /// Parameters to reload `tower` on demand after unloading it for decode.
    reload: Option<VisionReload>,
    /// The rows one encoded image occupies at most: the served front end's most merged tokens
    /// ([TowerSide::max_merged_tokens]), the one budget the front plans a canvas by.
    slot_rows: usize,
    /// The tower MLP's gate and up clamp, the description's `swiglu_limit` (GLM's tower only).
    clamp: f32,
    /// The chunk's span rows (u32 offsets in the chunk) for the routing kernel.
    rows: Deviceptr,
    /// The tower rank's span-row table for the chunk: (offset in the chunk, source row address).
    table: Deviceptr,
    /// Rows a chunk may have.
    cap: usize,
    /// Encoded images' rows (bf16 [slot_rows][row width] each), by (sequence, image).
    encoded: HashMap<(u64, usize), Deviceptr>,
    /// Slots no image holds, kept for the next one: freeing would wait for the device.
    free: Vec<Deviceptr>,
    /// Every slot allocated, for the release.
    slots: Vec<Deviceptr>,
    /// Whether `slots` (and Qwen tower weights) were sub-allocated inside `VramPhaseArena`.
    slots_in_arena: bool,
    /// The chunk being run, between [`DeviceLayer::vision_begin`] and [`DeviceLayer::vision_end`]:
    /// its span rows in `rows` (every rank) and `table` (the tower rank).
    current: Option<usize>,
    /// When every rank runs the tower: the chunk's image rows as runs of consecutive chunk rows
    /// out of one encoded image, each indexing its slot's rows by `ids` (u32, `cap` of them).
    runs: Vec<ImageRun>,
    /// The runs' slot row indices.
    ids: Deviceptr,
}

/// Consecutive chunk rows `offset..offset + count` whose embeddings are rows of the encoded image
/// at `slot`, those rows' indices at `ids_at..ids_at + count` in [`VisionState`]'s `ids`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ImageRun {
    pub(super) offset: usize,
    pub(super) slot: Deviceptr,
    pub(super) ids_at: usize,
    pub(super) count: usize,
}

/// Adds chunk row `offset`, slot row `row` of the image at `slot`, to `runs`: it extends the last
/// run when it follows it in the same image, else starts one.
fn push_image_row(
    runs: &mut Vec<ImageRun>,
    ids: &mut Vec<u32>,
    offset: usize,
    slot: Deviceptr,
    row: usize,
) -> Result<(), String> {
    let row = u32::try_from(row).map_err(|_| format!("vision: image row {row} passes u32"))?;
    match runs.last_mut() {
        Some(last) if last.slot == slot && last.offset + last.count == offset => last.count += 1,
        _ => runs.push(ImageRun {
            offset,
            slot,
            ids_at: ids.len(),
            count: 1,
        }),
    }
    ids.push(row);
    Ok(())
}

impl DeviceLayer<'_> {
    /// Opens the vision path: the routing kernel on every rank, and on the tower rank the tower
    /// (its weights from `source`) with its scratch sized by one encode of the largest canvas.
    /// `cap` is the most rows a chunk has.
    ///
    /// # Errors
    /// The cubin, the weights or the driver failed: an epoch that serves images must have them.
    pub(super) fn open_vision(
        &mut self,
        dir: &Path,
        source: Option<&sparkflash_engine::safetensors::SafeTensorsSource>,
        cap: usize,
        lazy_offload: bool,
    ) -> Result<(), String> {
        // A tower the base cannot open (no tower stated, a rotary the base does not turn over
        // image positions, or no catalogued kernel at its shape) is refused by name.
        if let Some(refusal) = crate::device_link::tower_refusal(crate::plan::description().plan())
        {
            return Err(refusal);
        }
        // Every tower's limits are the served front end's: the rows a slot holds, the canvas
        // cell, and the widest canvas, so the device never sizes by a constant of its own.
        let architecture = crate::plan::description().plan().architecture();
        let front = TowerSide::served(architecture)
            .map_err(|error| format!("vision: {error}"))?
            .ok_or("vision: the checkpoint stores a tower and its description states no image processor")?;
        let slot_rows = front.max_merged_tokens();
        let stated_clamp = architecture
            .vision
            .as_ref()
            .and_then(|vision| vision.activation_clamp);
        // Which tower this epoch binds is the checkpoint's to say, not the plan's: the released
        // tower stores its patch kernel as a matrix ([width, 3 * patch * patch]) and GLM's as a 3-D
        // convolution ([width, 3, 2, 14, 14]), and a plan flattens the convolution to two
        // dimensions, so a plan-level check cannot tell them apart. The checkpoint's own index can.
        // The axial tower knows its own patch projection's name ([InklingTower::stored_in]).
        let spec = |name: &str| {
            source.and_then(|source| {
                sparkflash_weights::weights::WeightSource::spec(source, name).ok()
            })
        };
        let kind = if !runs_tower(self.tp_rank) {
            TowerKind::Deepseek
        } else if source.is_some_and(|source| InklingTower::stored_in(source)) {
            TowerKind::Axial
        } else if source.is_some_and(|source| QwenTower::stored_in(source)) {
            // Before GLM's test: Qwen's patch projection is a 3-D convolution too, and only its
            // learned position grid and two-layer merger tell the two apart.
            TowerKind::Qwen
        } else if source
            .and_then(|source| {
                sparkflash_kernels::vision_tower::stored_prefix(source, "patch_embed.proj.weight")
            })
            .and_then(|prefix| spec(&format!("{prefix}patch_embed.proj.weight")))
            .is_some_and(|spec| spec.shape.len() != 2)
        {
            TowerKind::Glm
        } else {
            TowerKind::Deepseek
        };
        let cuda = self.cuda;
        // The routing kernel is the released image's, whichever tower this epoch binds.
        let route_path = dir.join(crate::device_link::VISION_CUBIN);
        let (route_cubin, _) =
            cached_cubin(&route_path).map_err(|error| format!("vision: {error}"))?;
        let (module, route) = cuda.load_named(&route_cubin, "opt_vision_route")?;
        // The tower's own bodies follow the tower: GLM's are their own cubin, and looking them up in
        // the released tower's image fails at the first kernel (`cuModuleGetFunction ... 500`),
        // which is how the first window that bound the tower found this.
        let path = dir.join(match kind {
            TowerKind::Glm => crate::device_link::TEMPORAL_VISION_CUBIN,
            TowerKind::Axial => crate::device_link::AXIAL_VISION_CUBIN,
            TowerKind::Qwen => crate::device_link::CENTRED_VISION_CUBIN,
            TowerKind::Deepseek => crate::device_link::VISION_CUBIN,
        });
        // The kernel's cell is compiled in; the release's is the processor's, and they must agree.
        let kernel_cell = match kind {
            TowerKind::Axial => {
                sparkflash_kernels::inkling_tower::PATCH * sparkflash_kernels::inkling_tower::MERGE
            }
            TowerKind::Qwen => sparkflash_kernels::qwen_tower::CELL,
            TowerKind::Glm => {
                sparkflash_kernels::glm_tower::PATCH * sparkflash_kernels::glm_tower::MERGE
            }
            TowerKind::Deepseek => {
                sparkflash_kernels::vision_tower::PATCH
                    * sparkflash_kernels::vision_tower::DOWNSAMPLE
            }
        };
        let cell = front.plan().cell();
        if runs_tower(self.tp_rank) && cell != kernel_cell {
            return Err(format!(
                "vision: the release's processor plans {cell}-pixel cells and this tower's kernels \
                 are built for {kernel_cell}"
            ));
        }
        let clamp = match (kind, stated_clamp) {
            (TowerKind::Glm, None) => {
                return Err(
                    "vision: GLM's tower clamps its SwiGLU and the description states no \
                     `swiglu_limit` for it"
                        .to_owned(),
                );
            }
            (_, clamp) => clamp.unwrap_or(f64::INFINITY) as f32,
        };
        let mut reload = VisionReload {
            kind,
            cubin_path: path,
            span_rows_4096_cubin_path: dir.join("opt_vision_span_rows_4096_sm121.cubin"),
            samples: front.samples().clone(),
            tower_bytes: 0,
        };
        let tower = if runs_tower(self.tp_rank) {
            let started = std::time::Instant::now();
            let (mut tower, height, width) = match kind {
                TowerKind::Axial => (load_vision_tower(cuda, &reload, source, None)?, cell, cell),
                TowerKind::Qwen => (
                    load_vision_tower(cuda, &reload, source, None)?,
                    2 * cell,
                    2 * cell,
                ),
                TowerKind::Glm => (
                    load_vision_tower(cuda, &reload, source, None)?,
                    2 * cell,
                    2 * cell,
                ),
                TowerKind::Deepseek => {
                    let (height, width) = front.widest_row_canvas().ok_or(
                        "vision: the released tower sizes its scratch by the widest row canvas, and \
                         the release's plan states none",
                    )?;
                    (load_vision_tower(cuda, &reload, source, None)?, height, width)
                }
            };
            let tower_bytes = tower.device_bytes();
            reload.tower_bytes = tower_bytes;
            // The warm-up's values are never read: it proves the launches, so any canvas does.
            let canvas = vec![0u8; height * width * 3];
            let mut total = 0usize;
            let out = cuda.alloc(slot_rows * tower.row_width() * 2, &mut total)?;
            let warmed = tower.encode(cuda, &canvas, height, width, clamp, out);
            cuda.synchronize()?;
            cuda.free_buffers(&[&out]);
            warmed?;
            let mb = tower_bytes >> 20;
            if lazy_offload {
                tower.free(cuda);
                eprintln!(
                    "vision: the tower holds {mb} MiB of weights, ready in {:.1} s (on-demand host offload active)",
                    started.elapsed().as_secs_f64()
                );
                None
            } else {
                eprintln!(
                    "vision: the tower holds {mb} MiB of weights, ready in {:.1} s",
                    started.elapsed().as_secs_f64()
                );
                Some(tower)
            }
        } else {
            None
        };
        let mut total = 0usize;
        let rows = cuda.alloc(cap * 4, &mut total)?;
        let table = cuda.alloc(cap * 16, &mut total)?;
        let ids = cuda.alloc(cap * 4, &mut total)?;
        self.vision = Some(Box::new(VisionState {
            _module: module,
            route,
            tower,
            reload: runs_tower(self.tp_rank).then_some(reload),
            slot_rows,
            clamp,
            rows,
            table,
            cap,
            encoded: HashMap::new(),
            free: Vec::new(),
            slots: Vec::new(),
            slots_in_arena: false,
            current: None,
            runs: Vec::new(),
            ids,
        }));
        Ok(())
    }

    /// Whether the epoch serves images.
    pub(super) fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// Upper-bound Prefill VRAM needed when reloading vision weights and encoding `image_count`
    /// image slots inside the phase arena.
    pub(super) fn vision_prefill_bytes_needed(&self, image_count: usize) -> usize {
        if image_count == 0 {
            return 0;
        }
        let Some(vision) = self.vision.as_ref() else {
            return 0;
        };
        let tower_need = if vision.tower.is_none() {
            vision
                .reload
                .as_ref()
                .map_or(0, |r| super::phase_arena::align_up(r.tower_bytes.max(1)))
        } else {
            0
        };
        let slot_each = super::phase_arena::align_up((vision.slot_rows * self.dim * 2).max(4));
        tower_need + image_count * slot_each
    }

    /// Prepares the chunk of rows `p..p + n` of sequence `seq`, whose prompt has `images`: on the
    /// tower rank it encodes the images whose spans the chunk reaches first and uploads the
    /// chunk's span-row table for [`Self::vision_inject`]; on every rank it sets the chunk's span
    /// rows for [`Self::vision_route`]. Nothing is set when the chunk has no span row.
    ///
    /// # Errors
    /// An image without its canvas on the tower rank, or the driver.
    pub(super) fn vision_begin(
        &mut self,
        seq: u64,
        images: &[VisionImage],
        p: usize,
        n: usize,
        weight_source: Option<&sparkflash_engine::safetensors::SafeTensorsSource>,
    ) -> Result<(), String> {
        let cuda = self.cuda;
        let dim = self.dim;
        let stated = self.stated.as_ref();
        let Some(vision) = self.vision.as_mut() else {
            return if images.is_empty() {
                Ok(())
            } else {
                Err("this epoch does not run the vision tower".to_owned())
            };
        };
        let vision = &mut **vision;
        vision.current = None;
        vision.runs.clear();
        let every = crate::device_link::tower_on_every_rank();
        let end = p + n;
        let touched: Vec<usize> = (0..images.len())
            .filter(|&index| {
                let span = &images[index].span;
                span.start < end && p < span.end()
            })
            .collect();
        if touched.is_empty() {
            return Ok(());
        }
        if n > vision.cap {
            return Err(format!(
                "vision: a chunk of {n} rows passes the {} the path holds",
                vision.cap
            ));
        }
        let mut alloc_qwen_arena = |bytes: usize| -> Result<(Deviceptr, bool), String> {
            if super::stage_vram_enabled()
                && let Some(st) = stated
                && let Some(arena) = st.phase_arena.borrow_mut().as_mut()
            {
                let need = super::phase_arena::align_up(bytes.max(4));
                if arena.free_bytes() < need {
                    let budget = arena.available_bottom_with_top(arena.top_bytes() + need);
                    if let Some(cache) = st.expert_cache.as_ref() {
                        cache.resize_in_arena_for_prefill(cuda, arena, budget, 256)?;
                    }
                }
                let ptr = Deviceptr(arena.alloc_top(bytes)?);
                return Ok((ptr, false));
            }
            let ptr = cuda.alloc(bytes, &mut 0)?;
            Ok((ptr, true))
        };
        if vision.tower.is_none()
            && let Some(reload) = vision.reload.as_ref()
        {
            vision.tower = Some(load_vision_tower(
                cuda,
                reload,
                weight_source,
                Some(&mut alloc_qwen_arena),
            )?);
        }
        let mut offsets: Vec<u32> = Vec::new();
        let mut table: Vec<u64> = Vec::new();
        let mut runs: Vec<ImageRun> = Vec::new();
        let mut run_ids: Vec<u32> = Vec::new();
        for &index in &touched {
            let image = &images[index];
            let span = &image.span;
            let source = match vision.tower.as_mut() {
                Some(tower) => {
                    let slot = match vision.encoded.get(&(seq, index)) {
                        Some(&slot) => slot,
                        None => {
                            let grid = span.grid;
                            if image.pixels.is_empty() {
                                return Err(format!(
                                    "vision: sequence {seq} image {index} came without its canvas"
                                ));
                            }
                            let slot = match vision.free.pop() {
                                Some(slot) => slot,
                                None => {
                                    let slot_bytes = vision.slot_rows * tower.row_width() * 2;
                                    if super::stage_vram_enabled()
                                        && let Some(st) = stated
                                        && let Some(arena) = st.phase_arena.borrow_mut().as_mut()
                                    {
                                        let need = super::phase_arena::align_up(slot_bytes.max(4));
                                        if arena.free_bytes() < need {
                                            let budget = arena.available_bottom_with_top(
                                                arena.top_bytes() + need,
                                            );
                                            if let Some(cache) = st.expert_cache.as_ref() {
                                                cache.resize_in_arena_for_prefill(
                                                    cuda, arena, budget, 256,
                                                )?;
                                            }
                                        }
                                        let slot = Deviceptr(arena.alloc_top(slot_bytes)?);
                                        vision.slots_in_arena = true;
                                        vision.slots.push(slot);
                                        slot
                                    } else {
                                        let mut total = 0usize;
                                        let slot = cuda.alloc(slot_bytes, &mut total)?;
                                        vision.slots.push(slot);
                                        slot
                                    }
                                }
                            };
                            vision.encoded.insert((seq, index), slot);
                            let (rows, columns) = tower.encode(
                                cuda,
                                &image.pixels,
                                grid.best_height,
                                grid.best_width,
                                vision.clamp,
                                slot,
                            )?;
                            if (rows, columns) != (grid.n_llm_h, grid.n_llm_w) {
                                return Err(format!(
                                    "vision: sequence {seq} image {index}: the canvas makes a {} x {} grid, the span says {} x {}",
                                    columns, rows, grid.n_llm_w, grid.n_llm_h
                                ));
                            }
                            slot
                        }
                    };
                    Some((tower, slot))
                }
                None => None,
            };
            // A span whose stride is its token width is packed: its delimiters already hold the
            // language model's own embeddings, so the splice writes only the tower's rows. A span
            // with a wider stride carries a row for every position, delimiters included.
            let packed = span.grid.line_stride == span.grid.n_llm_w;
            for pos in span.start.max(p)..span.end().min(end) {
                if packed && !matches!(span.row(pos), SpanRow::Image(_)) {
                    continue;
                }
                offsets.push((pos - p) as u32);
                if every && let Some((_, slot)) = &source {
                    // No exchanged gather to splice into: the rank widens the image's rows itself
                    // after its embedding, and a delimiter that is not the language model's own
                    // row has no table row to widen.
                    let SpanRow::Image(i) = span.row(pos) else {
                        return Err(format!(
                            "vision: sequence {seq} image {index} carries a delimiter row of the \
                             tower's at position {pos}, and a {}-wide stack (no exchanged gather) \
                             widens image rows only",
                            dim
                        ));
                    };
                    push_image_row(&mut runs, &mut run_ids, pos - p, *slot, i)?;
                    continue;
                }
                if let Some((tower, slot)) = &source {
                    let row = match span.row(pos) {
                        SpanRow::Start => tower.delimiter(Delimiter::Start)?.0,
                        SpanRow::NewLine => tower.delimiter(Delimiter::NewLine)?.0,
                        SpanRow::End => tower.delimiter(Delimiter::End)?.0,
                        SpanRow::Image(i) => slot.0 + (i * tower.row_width() * 2) as u64,
                    };
                    table.extend([(pos - p) as u64, row]);
                }
            }
        }
        // A span done with this chunk gives its slot back; a later encode into it is enqueued
        // after this chunk's copy.
        for &index in &touched {
            if images[index].span.end() <= end
                && let Some(slot) = vision.encoded.remove(&(seq, index))
            {
                vision.free.push(slot);
            }
        }
        let bytes: Vec<u8> = offsets.iter().flat_map(|row| row.to_le_bytes()).collect();
        cuda.copy_htod(&vision.rows, &bytes)?;
        if vision.tower.is_some() && !every {
            let bytes: Vec<u8> = table.iter().flat_map(|word| word.to_le_bytes()).collect();
            cuda.copy_htod(&vision.table, &bytes)?;
        }
        if !run_ids.is_empty() {
            let bytes: Vec<u8> = run_ids.iter().flat_map(|row| row.to_le_bytes()).collect();
            cuda.copy_htod(&vision.ids, &bytes)?;
        }
        vision.runs = runs;
        vision.current = Some(offsets.len());
        Ok(())
    }

    /// On the tower rank, between its embedding copy and the exchange: overwrites the chunk's span
    /// rows in its gather slot at `slot` with the delimiters and the aligner rows.
    ///
    /// # Errors
    /// The driver.
    pub(super) fn vision_inject(&self, slot: u64) -> Result<(), String> {
        let Some(vision) = self.vision.as_ref() else {
            return Ok(());
        };
        match (vision.tower.as_ref(), vision.current) {
            (Some(tower), Some(count)) => {
                tower.copy_rows(self.cuda, vision.table, Deviceptr(slot), count)
            }
            _ => Ok(()),
        }
    }

    /// Whether the rows being embedded carry image spans (vision_inject writes them into this
    /// rank's gather slot): the same answer on every rank.
    pub(super) fn vision_rows(&self) -> bool {
        self.vision
            .as_ref()
            .is_some_and(|vision| vision.current.is_some())
    }

    /// Whether the chunk's span rows reached the stream through the exchanged gather (the tower
    /// rank's [Self::vision_inject]) rather than as runs every rank widens itself.
    pub(super) fn vision_rows_exchanged(&self) -> bool {
        self.vision.as_ref().is_some_and(|vision| {
            vision.current.is_some_and(|count| count > 0) && vision.runs.is_empty()
        })
    }

    /// When every rank runs the tower: the chunk's image rows to widen after the embedding, as
    /// runs over the encoded images' rows, and the device ids they index by. Empty when the chunk
    /// has none.
    ///
    /// # Errors
    /// The tower's rows are not the stack's width, so its slot cannot stand for an embedding table.
    pub(super) fn vision_image_runs(&self) -> Result<(Deviceptr, &[ImageRun]), String> {
        let Some(vision) = self
            .vision
            .as_ref()
            .filter(|vision| vision.current.is_some())
        else {
            return Ok((Deviceptr(0), &[]));
        };
        if vision.runs.is_empty() {
            return Ok((vision.ids, &[]));
        }
        let width = vision.tower.as_ref().map_or(0, Tower::row_width);
        if width != self.dim {
            return Err(format!(
                "vision: the tower writes {width}-wide rows and the stack is {} wide",
                self.dim
            ));
        }
        Ok((vision.ids, &vision.runs))
    }

    /// The chunk's layers ran: its span rows are no longer routed apart.
    pub(super) fn vision_end(&mut self) {
        if let Some(vision) = self.vision.as_mut() {
            vision.current = None;
            vision.runs.clear();
        }
    }

    /// Sequence `seq` left the device (ended or preempted): its encoded images' slots go back.
    pub(super) fn vision_release(&mut self, seq: u64) {
        if let Some(vision) = self.vision.as_mut() {
            let held: Vec<(u64, usize)> = vision
                .encoded
                .keys()
                .filter(|(owner, _)| *owner == seq)
                .copied()
                .collect();
            for key in held {
                if let Some(slot) = vision.encoded.remove(&key) {
                    vision.free.push(slot);
                }
            }
        }
    }

    /// Routes the chunk's span rows again with layer `layer`'s `bias_vl`, after the router: `src`
    /// is the bulk router's raw dots (`raw`) or the rows router's scores.
    ///
    /// # Errors
    /// The layer has no `bias_vl`, or the driver.
    pub(super) fn vision_route(
        &self,
        layer: usize,
        src: u64,
        raw: bool,
        ids: u64,
        weights: u64,
    ) -> Result<(), String> {
        let Some(vision) = self.vision.as_ref() else {
            return Ok(());
        };
        let Some(count) = vision.current else {
            return Ok(());
        };
        // The routing kernel rewrites a chunk's span rows through the router bias a tower carries
        // for image tokens (bias_vl). A checkpoint with no such tensor - GLM-5.3-Flash's gate has
        // only its own correction bias - routes its span rows with the ordinary router, so there is
        // nothing to re-route and nothing to ask a layer for.
        let Some(biases) = self.router_vl.as_ref() else {
            return Ok(());
        };
        let bias_vl = biases
            .get(layer)
            .copied()
            .filter(|bias| bias.0 != 0)
            .ok_or_else(|| format!("vision route: layer {layer} has no bias_vl"))?;
        self.cuda.launch(
            vision.route,
            ((count as u32).div_ceil(8), 1, 1),
            (256, 1, 1),
            &[
                src,
                u64::from(raw),
                bias_vl.0,
                vision.rows.0,
                count as u64,
                ids,
                weights,
            ],
        )
    }

    /// Unloads the vision tower weights and encoded image slots from VRAM while keeping the
    /// light routing handle and reload metadata so future image prompts can re-load on demand.
    pub(super) fn unload_vision_tower(&mut self) -> Result<(), String> {
        let Some(vision) = self.vision.as_mut() else {
            return Ok(());
        };
        if vision.tower.is_none() && vision.slots.is_empty() {
            return Ok(());
        }
        self.cuda.synchronize()?;
        vision.encoded.clear();
        vision.free.clear();
        vision.current = None;
        vision.runs.clear();
        if !vision.slots.is_empty() {
            if !vision.slots_in_arena {
                let refs: Vec<&Deviceptr> = vision.slots.iter().collect();
                self.cuda.free_buffers(&refs);
            }
            vision.slots.clear();
            vision.slots_in_arena = false;
        }
        if let Some(tower) = vision.tower.take() {
            tower.free(self.cuda);
        }
        Ok(())
    }

    /// Frees the vision path's device memory.
    pub(super) fn release_vision(&mut self) {
        let cuda = self.cuda;
        if let Some(vision) = self.vision.take() {
            let mut buffers = vec![&vision.rows, &vision.table, &vision.ids];
            if !vision.slots_in_arena {
                buffers.extend(vision.slots.iter());
            }
            cuda.free_buffers(&buffers);
            if let Some(tower) = vision.tower {
                tower.free(cuda);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A GLM image's rows are its merge cells, budgeted up to `max_image_tokens`; the served
    /// front end's slot holds the widest image, and a 1080p image makes more rows than a quarter
    /// of the budget, the slot it once had.
    #[test]
    fn a_glm_slot_holds_the_widest_image() {
        use sparkflash_model::image_processor::ImagePlan;
        use sparkflash_vision::plan::token_budget;
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/configs/glm53_flash.hf.json");
        let text = std::fs::read_to_string(&path).expect("the GLM description");
        let architecture =
            sparkflash_model::Architecture::from_json(&text).expect("a GLM architecture");
        let tower = TowerSide::served(&architecture)
            .expect("GLM's front end")
            .expect("GLM has a tower");
        let slot_rows = tower.max_merged_tokens();
        let ImagePlan::TokenBudget {
            patch,
            merge,
            temporal,
            min_tokens,
            max_tokens,
        } = tower.plan()
        else {
            panic!("GLM plans a token budget");
        };
        let cell = patch * merge;
        let rows = |height, width| {
            let (h, w) = token_budget::smart_resize(
                temporal, height, width, temporal, cell, min_tokens, max_tokens,
            )
            .expect("a plannable image");
            (h / cell) * (w / cell)
        };
        assert_eq!(rows(1080, 1920), 2691);
        for (height, width) in [(1080, 1920), (8192, 8192), (6000, 4000), (16384, 2048)] {
            assert!(rows(height, width) <= slot_rows, "{height}x{width}");
        }
    }

    #[test]
    fn image_rows_group_into_runs_of_one_image() {
        let (a, b) = (Deviceptr(0x1000), Deviceptr(0x9000));
        let (mut runs, mut ids) = (Vec::new(), Vec::new());
        // One image's rows 4..7 at chunk rows 0..3, a delimiter gap, then rows 7..9 at 4..6.
        for (offset, row) in [(0, 4), (1, 5), (2, 6), (4, 7), (5, 8)] {
            push_image_row(&mut runs, &mut ids, offset, a, row).unwrap();
        }
        // The next image follows at once but is another slot.
        push_image_row(&mut runs, &mut ids, 6, b, 0).unwrap();
        let run = |offset, slot, ids_at, count| ImageRun {
            offset,
            slot,
            ids_at,
            count,
        };
        assert_eq!(runs, [run(0, a, 0, 3), run(4, a, 3, 2), run(6, b, 5, 1)]);
        assert_eq!(ids, [4, 5, 6, 7, 8, 0]);
    }
}
