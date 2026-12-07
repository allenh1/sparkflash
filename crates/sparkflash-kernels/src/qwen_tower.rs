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

// The tower's order of operations, its position-grid resample and its rounding points follow
// Hugging Face Transformers' Qwen vision model (the qwen4_exp and qwen3_vl modelling files and
// vision_utils.get_vision_interpolation_indices_and_weights; Copyright the HuggingFace Team and
// the Qwen team, Apache License 2.0). No Transformers source is copied; see NOTICE.

//! Qwen's vision tower on one device (Qwen4's ViT, the released Qwen3.8 geometry), as launches of
//! the shared vision bodies in `kernels/opt_vision_sm121.cu`, built into `centred_vision_sm121`.
//!
//! The ViT is 1,152 wide with 16 heads of 72 and a 4,304-wide tanh-GELU MLP. One canvas runs as:
//!
//! 1. the learned 48 x 48 position grid is resampled to the canvas's patch grid on the host
//!    ([position_rows], in the reference's f32 order) and copied in as the residual stream;
//! 2. the canvas is cut into two-frame, merge-block-ordered patches with the processor's centred
//!    normalisation (`opt_vision_patchify_temporal_centred`) and the patch embedding (the
//!    convolution as a GEMM, K = 1,536) is added onto the positions by the GEMM's residual
//!    epilogue;
//! 3. each block: LayerNorm, the fused q|k|v projection with its bias, the rope over (row,
//!    column) halves, attention, the output projection added to the stream; LayerNorm, fc1 with
//!    its bias and the tanh GELU, fc2 with its bias added to the stream;
//! 4. the merger: LayerNorm over each patch row, then each cell's four consecutive rows as one
//!    4,608-wide row through fc1 (erf GELU) and fc2, which writes the caller's bf16 rows.
//!
//! The MLP's 4,304 is not a whole number of the GEMM's 32-value K steps, so the activation rows
//! are kept at 4,320 with zero columns past 4,304 and fc2's weight rows are zero-padded to match:
//! the padding adds nothing to a dot product.
//!
//! Every value between the stages is bf16 and every stage computes in f32, rounding once where
//! the released bf16 ops round.

use crate::cuda_driver::{Cuda, Deviceptr, Kernel, Module};
use sparkflash_engine::quant::{bf16_to_f32, f32_to_bf16_bits};
use sparkflash_engine::{DType, WeightSource};
use sparkflash_vision::front_end::SampleTable;

use crate::vision_tower::SAMPLES_BYTES;

/// The tower width the image is compiled for.
pub const WIDTH: usize = 1152;
/// Attention heads.
pub const HEADS: usize = 16;
/// A head's width.
pub const HEAD_DIM: usize = WIDTH / HEADS;
/// The MLP's intermediate width.
pub const INTERMEDIATE: usize = 4304;
/// The MLP activation's row pitch: the intermediate rounded up to the GEMM's 32-value K step.
const INTERMEDIATE_STRIDE: usize = INTERMEDIATE.div_ceil(32) * 32;
/// The patch side.
pub const PATCH: usize = 16;
/// Frames a patch covers (a still image fills both with its one frame).
pub const TEMPORAL: usize = 2;
/// The spatial merge a side.
pub const MERGE: usize = 2;
/// Pixels a side of one merged token.
pub const CELL: usize = PATCH * MERGE;
/// A token's patch features (`3 * TEMPORAL * PATCH * PATCH`), already whole K steps.
const PATCH_FEATURES: usize = 3 * TEMPORAL * PATCH * PATCH;
/// A merged row: four patch rows side by side.
const MERGED: usize = WIDTH * MERGE * MERGE;
/// The rope's base, which `opt_vision_rope` computes its frequencies from.
const ROPE_THETA: f64 = 10_000.0;
/// `opt_vision_attn`'s dynamic shared memory at this head: 64 queries and two double-buffered
/// 64-key tiles, each row the head padded to whole 16-value MMA steps plus 8.
const ATTENTION_SHARED: u32 = ((64 + 4 * 64) * (HEAD_DIM.div_ceil(16) * 16 + 8) * 2) as u32;
// The attention's reserved shared memory is the kernel's OV_ATTN_SHARED_BYTES at a 72-wide head
// (five MMA steps, an 88-value pitch), past the 48 KiB static limit; the MLP's pitch and the
// patch row are whole K steps.
const _: () = {
    assert!(HEAD_DIM == 72);
    assert!(ATTENTION_SHARED == 320 * 88 * 2 && ATTENTION_SHARED > 48 * 1024);
    assert!(INTERMEDIATE_STRIDE == 4320 && PATCH_FEATURES.is_multiple_of(32));
};
/// `opt_vision_gemm`'s epilogue flags.
const GEMM_RESIDUAL: u64 = 1;
const GEMM_GELU: u64 = 2;
const GEMM_GELU_TANH: u64 = 4;
const BF16: usize = 2;
const ALIGN: usize = 256;

/// What the description states about the tower; [QwenGeometry::check] refuses, by name, anything
/// the image is not compiled for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QwenGeometry {
    /// Transformer blocks.
    pub depth: usize,
    /// Tower width.
    pub hidden: usize,
    /// Attention heads.
    pub heads: usize,
    /// MLP width.
    pub intermediate: usize,
    /// Patch side.
    pub patch: usize,
    /// Frames a patch covers.
    pub temporal: usize,
    /// Spatial merge a side.
    pub merge: usize,
    /// Learned position-grid entries (a square).
    pub positions: usize,
    /// The block and merger LayerNorm epsilon, as the f32 the kernel reads.
    pub eps: f32,
    /// The rope's base.
    pub rope_theta: f64,
    /// The width handed the language model.
    pub out_hidden: usize,
}

impl QwenGeometry {
    /// Refuses, by name, a geometry the image is not compiled for.
    ///
    /// # Errors
    /// A width, head count, MLP width, patch, frame count or merge other than the image's, a
    /// position grid that is not square, a rope base other than the kernel's, or an output width
    /// the GEMM cannot tile.
    pub fn check(&self) -> Result<(), String> {
        let compiled = [
            ("hidden_size", self.hidden, WIDTH),
            ("num_heads", self.heads, HEADS),
            ("intermediate_size", self.intermediate, INTERMEDIATE),
            ("patch_size", self.patch, PATCH),
            ("temporal_patch_size", self.temporal, TEMPORAL),
            ("spatial_merge_size", self.merge, MERGE),
        ];
        for (name, value, expected) in compiled {
            if value != expected {
                return Err(format!(
                    "the Qwen device tower is compiled for a vision {name} of {expected}, and \
                     this checkpoint's is {value}"
                ));
            }
        }
        let side = self.positions.isqrt();
        if side < 2 || side * side != self.positions {
            return Err(format!(
                "the Qwen device tower resamples a square position grid, and this checkpoint has \
                 {} entries",
                self.positions
            ));
        }
        if self.rope_theta.to_bits() != ROPE_THETA.to_bits() {
            return Err(format!(
                "the Qwen device tower's rope turns at base {ROPE_THETA}, and this checkpoint \
                 states {}",
                self.rope_theta
            ));
        }
        if self.depth == 0 || self.out_hidden == 0 || !self.out_hidden.is_multiple_of(8) {
            return Err(format!(
                "the Qwen device tower needs blocks and an output width in whole 8-value steps \
                 (depth {}, out_hidden {})",
                self.depth, self.out_hidden
            ));
        }
        Ok(())
    }

    /// The learned grid's side.
    #[must_use]
    pub fn side(&self) -> usize {
        self.positions.isqrt()
    }
}

/// The resampled position rows for a `grid_h x grid_w` patch grid, bf16 `[patches][WIDTH]` in
/// merge-block order, from the learned grid `table` (`[side * side][WIDTH]`, widened to f32).
///
/// The reference's bilinear resample with `align_corners`: each axis's source coordinate is
/// `index * (side - 1) / (size - 1)` in f32, its two taps the floor and the next (clamped to the
/// grid), their weights `1 - |src - floor - offset|` clamped at zero; a patch takes the four
/// products, scales each tap's bf16 row by its f32 weight, sums the four in f32 and rounds once.
#[must_use]
pub fn position_rows(table: &[f32], side: usize, grid_h: usize, grid_w: usize) -> Vec<u16> {
    let axis = |index: usize, size: usize| -> ([usize; 2], [f32; 2]) {
        let src = (index as f32 * (side - 1) as f32) / (size.saturating_sub(1).max(1) as f32);
        let floor = src.floor();
        let mut taps = [0usize; 2];
        let mut weights = [0.0f32; 2];
        for offset in 0..2 {
            let raw = floor as isize + offset as isize;
            taps[offset] = raw.clamp(0, side as isize - 1) as usize;
            weights[offset] = (1.0 - ((src - floor) - offset as f32).abs()).max(0.0);
        }
        (taps, weights)
    };
    let cells_w = grid_w / MERGE;
    let patches = grid_h * grid_w;
    let mut rows = vec![0u16; patches * WIDTH];
    for (patch, out) in rows.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
        let in_col = patch % MERGE;
        let in_row = (patch / MERGE) % MERGE;
        let block = patch / (MERGE * MERGE);
        let row = (block / cells_w) * MERGE + in_row;
        let col = (block % cells_w) * MERGE + in_col;
        let (h_taps, h_weights) = axis(row, grid_h);
        let (w_taps, w_weights) = axis(col, grid_w);
        let mut taps = [(0usize, 0.0f32); 4];
        for (i, (h, hw)) in h_taps.iter().zip(h_weights).enumerate() {
            for (j, (w, ww)) in w_taps.iter().zip(w_weights).enumerate() {
                taps[2 * i + j] = ((h * side + w) * WIDTH, hw * ww);
            }
        }
        for (column, slot) in out.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for &(base, weight) in &taps {
                sum += table[base + column] * weight;
            }
            *slot = f32_to_bf16_bits(sum);
        }
    }
    rows
}

/// The tower's kernels.
#[derive(Clone, Copy)]
struct Kernels {
    patchify: Kernel,
    layernorm: Kernel,
    rope: Kernel,
    gemm: Kernel,
    attention: Kernel,
}

/// One block's tensors' device addresses.
#[derive(Clone, Copy)]
struct Block {
    norm1: [Deviceptr; 2],
    norm2: [Deviceptr; 2],
    qkv: [Deviceptr; 2],
    proj: [Deviceptr; 2],
    fc1: [Deviceptr; 2],
    fc2: [Deviceptr; 2],
}

/// One tensor's place in the arena: its name after the prefix, its stored shape, the rows and
/// width the bodies read it as, and the padded pitch it is stored at.
struct Placed {
    suffix: String,
    shape: Vec<usize>,
    rows: usize,
    width: usize,
    stride: usize,
    offset: usize,
}

/// The arena's tensors in upload order, each at a 256-byte-aligned offset.
#[derive(Default)]
struct Layout {
    placed: Vec<Placed>,
    at: usize,
}

impl Layout {
    /// Places a tensor stored `shape`, read as `rows` rows of `width` at pitch `stride`, and
    /// answers its index.
    fn place(
        &mut self,
        suffix: String,
        shape: &[usize],
        (rows, width, stride): (usize, usize, usize),
    ) -> usize {
        self.placed.push(Placed {
            suffix,
            shape: shape.to_vec(),
            rows,
            width,
            stride,
            offset: self.at,
        });
        self.at += (rows * stride * BF16).next_multiple_of(ALIGN);
        self.placed.len() - 1
    }

    fn vector(&mut self, suffix: String, len: usize) -> usize {
        self.place(suffix, &[len], (1, len, len))
    }

    /// A linear layer's weight (`[rows, width]`, stored at pitch `stride`) and bias.
    fn pair(&mut self, name: &str, (rows, width, stride): (usize, usize, usize)) -> [usize; 2] {
        [
            self.place(
                format!("{name}.weight"),
                &[rows, width],
                (rows, width, stride),
            ),
            self.vector(format!("{name}.bias"), rows),
        ]
    }

    /// A LayerNorm's weight and bias.
    fn norm(&mut self, name: &str) -> [usize; 2] {
        [
            self.vector(format!("{name}.weight"), WIDTH),
            self.vector(format!("{name}.bias"), WIDTH),
        ]
    }
}

/// The patch projection, a convolution stored `[out, c, t, py, px]`: its rows are its output
/// channels and its width everything after, the order the patchify writes a token's features in.
const PATCH_TENSOR: &str = "patch_embed.proj.weight";
/// The learned position grid, read to the host.
const POSITION_TENSOR: &str = "pos_embed.weight";

/// The tower on one device; see the module documentation.
pub struct QwenTower {
    geometry: QwenGeometry,
    /// The modules the kernels were loaded from: dropping them unloads the code the handles
    /// point at, so the tower owns them for as long as it lives.
    _modules: Vec<Module>,
    kernels: Kernels,
    arena: Deviceptr,
    arena_bytes: usize,
    owns_arena: bool,
    patch: [Deviceptr; 2],
    blocks: Vec<Block>,
    merger_norm: [Deviceptr; 2],
    merger_fc1: [Deviceptr; 2],
    merger_fc2: [Deviceptr; 2],
    /// The patch kernel's [SampleTable], in the arena.
    samples: Deviceptr,
    /// The learned position grid, `[side * side][WIDTH]` f32, resampled per canvas.
    position: Vec<f32>,
}

// SAFETY: the kernel handles and device pointers are driver handles. Every launch and copy goes
// to the default stream of the context the caller holds current, and the owner serialises use
// behind a lock, as the other towers' do.
unsafe impl Send for QwenTower {}
// SAFETY: as above; no method takes `&self` and mutates device state.
unsafe impl Sync for QwenTower {}

impl std::fmt::Debug for QwenTower {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("QwenTower")
            .field("depth", &self.blocks.len())
            .field("device_bytes", &self.arena_bytes)
            .finish_non_exhaustive()
    }
}

impl QwenTower {
    /// Whether `source` stores this tower: a learned position grid and a two-layer merger under
    /// the vision prefix, which no other tower the base runs holds together.
    #[must_use]
    pub fn stored_in(source: &dyn WeightSource) -> bool {
        crate::vision_tower::stored_prefix(source, POSITION_TENSOR).is_some()
            && crate::vision_tower::stored_prefix(source, "merger.linear_fc1.weight").is_some()
    }

    /// The geometry the tower was loaded at.
    #[must_use]
    pub fn geometry(&self) -> &QwenGeometry {
        &self.geometry
    }

    /// The weights the tower holds on the device, in bytes.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        self.arena_bytes
    }

    /// Loads the kernels from `cubin` (`centred_vision_sm121`) and uploads the tower's tensors from
    /// `source`, every one named and shape-checked before a byte moves.
    ///
    /// # Errors
    /// A geometry the image is not compiled for, a missing symbol or tensor, a tensor whose dtype
    /// or shape is not the release's, or the driver's failure.
    pub fn load(
        cuda: &Cuda,
        geometry: &QwenGeometry,
        cubin: &[u8],
        source: &dyn WeightSource,
        samples: &SampleTable,
    ) -> Result<Self, String> {
        let mut total = 0usize;
        Self::load_with_alloc(cuda, geometry, cubin, source, samples, |bytes| {
            let ptr = cuda.alloc(bytes, &mut total)?;
            Ok((ptr, true))
        })
    }

    /// [`Self::load`] placing the tower weights inside an external device buffer supplied by
    /// `alloc(bytes) -> (ptr, owns_allocation)`.
    pub fn load_with_alloc(
        cuda: &Cuda,
        geometry: &QwenGeometry,
        cubin: &[u8],
        source: &dyn WeightSource,
        samples: &SampleTable,
        mut alloc: impl FnMut(usize) -> Result<(Deviceptr, bool), String>,
    ) -> Result<Self, String> {
        geometry.check()?;
        if cubin.is_empty() {
            return Err(
                "the Qwen tower's image is empty: this build compiled no vision kernels".to_owned(),
            );
        }
        let prefix =
            crate::vision_tower::stored_prefix(source, POSITION_TENSOR).ok_or_else(|| {
                format!(
                    "the source stores no {}{POSITION_TENSOR} or {}{POSITION_TENSOR}",
                    crate::vision_tower::RELEASED_PREFIX,
                    crate::vision_tower::BASE_PREFIX
                )
            })?;
        let mut modules = Vec::new();
        let mut kernel = |name: &'static str, shared: u32| -> Result<Kernel, String> {
            let (module, kernel) = if shared == 0 {
                cuda.load_named(cubin, name)?
            } else {
                cuda.load_named_shared(cubin, name, shared)?
            };
            modules.push(module);
            Ok(kernel)
        };
        let kernels = Kernels {
            patchify: kernel("opt_vision_patchify_temporal_centred", 0)?,
            layernorm: kernel("opt_vision_layernorm_bias", 0)?,
            rope: kernel("opt_vision_rope", 0)?,
            gemm: kernel("opt_vision_gemm", 0)?,
            attention: kernel("opt_vision_attn", ATTENTION_SHARED)?,
        };

        let mut layout = Layout::default();
        let patch = [
            layout.place(
                PATCH_TENSOR.to_owned(),
                &[WIDTH, 3, TEMPORAL, PATCH, PATCH],
                (WIDTH, PATCH_FEATURES, PATCH_FEATURES),
            ),
            layout.vector("patch_embed.proj.bias".to_owned(), WIDTH),
        ];
        let block_slots: Vec<[[usize; 2]; 6]> = (0..geometry.depth)
            .map(|layer| {
                let p = format!("blocks.{layer}");
                [
                    layout.norm(&format!("{p}.norm1")),
                    layout.norm(&format!("{p}.norm2")),
                    layout.pair(&format!("{p}.attn.qkv"), (3 * WIDTH, WIDTH, WIDTH)),
                    layout.pair(&format!("{p}.attn.proj"), (WIDTH, WIDTH, WIDTH)),
                    layout.pair(&format!("{p}.mlp.linear_fc1"), (INTERMEDIATE, WIDTH, WIDTH)),
                    layout.pair(
                        &format!("{p}.mlp.linear_fc2"),
                        (WIDTH, INTERMEDIATE, INTERMEDIATE_STRIDE),
                    ),
                ]
            })
            .collect();
        let merger_norm = layout.norm("merger.norm");
        let merger_fc1 = layout.pair("merger.linear_fc1", (MERGED, MERGED, MERGED));
        let merger_fc2 = layout.pair("merger.linear_fc2", (geometry.out_hidden, MERGED, MERGED));
        let Layout { placed, at } = layout;
        let samples_at = at;
        let at = at + SAMPLES_BYTES;

        let read = |suffix: &str, shape: &[usize]| -> Result<Vec<u8>, String> {
            let name = format!("{prefix}{suffix}");
            let spec = source
                .spec(&name)
                .map_err(|error| format!("{name}: {error}"))?;
            if spec.dtype != DType::BF16 || spec.shape != shape {
                return Err(format!(
                    "{name}: {:?} {:?}, expected BF16 {shape:?}",
                    spec.dtype, spec.shape
                ));
            }
            source
                .read(&name)
                .map_err(|error| format!("{name}: {error}"))
        };
        let side = geometry.side();
        let position: Vec<f32> = read(POSITION_TENSOR, &[side * side, WIDTH])?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| bf16_to_f32(u16::from_le_bytes(*pair)))
            .collect();

        let (arena, owns_arena) = alloc(at)?;
        let total = at;
        let upload = || -> Result<(), String> {
            for item in &placed {
                let bytes = read(&item.suffix, &item.shape)?;
                let destination = arena.offset(item.offset);
                if item.stride == item.width {
                    cuda.copy_htod(&destination, &bytes)?;
                } else {
                    let mut padded = vec![0u8; item.rows * item.stride * BF16];
                    for (row, values) in bytes.chunks_exact(item.width * BF16).enumerate() {
                        let start = row * item.stride * BF16;
                        padded[start..start + values.len()].copy_from_slice(values);
                    }
                    cuda.copy_htod(&destination, &padded)?;
                }
            }
            cuda.copy_htod(&arena.offset(samples_at), &samples.bytes())
        };
        if let Err(error) = upload() {
            if owns_arena {
                cuda.free_buffers(&[&arena]);
            }
            return Err(error);
        }
        let addr = |index: usize| arena.offset(placed[index].offset);
        let two = |slots: [usize; 2]| slots.map(addr);
        let blocks = block_slots
            .into_iter()
            .map(|[norm1, norm2, qkv, proj, fc1, fc2]| Block {
                norm1: two(norm1),
                norm2: two(norm2),
                qkv: two(qkv),
                proj: two(proj),
                fc1: two(fc1),
                fc2: two(fc2),
            })
            .collect();
        Ok(Self {
            geometry: *geometry,
            _modules: modules,
            kernels,
            arena,
            arena_bytes: total,
            owns_arena,
            patch: two(patch),
            blocks,
            merger_norm: two(merger_norm),
            merger_fc1: two(merger_fc1),
            merger_fc2: two(merger_fc2),
            samples: arena.offset(samples_at),
            position,
        })
    }

    /// Frees the arena if CUDA-owned. The modules unload when the tower itself drops.
    pub fn free(&mut self, cuda: &Cuda) {
        if self.owns_arena && self.arena.0 != 0 {
            cuda.free_buffers(&[&self.arena]);
        }
        self.arena = Deviceptr(0);
        self.arena_bytes = 0;
        self.owns_arena = false;
    }

    /// Encodes one canvas (`height * width * 3` bytes, rows of RGB) into its merged rows, bf16
    /// `[cells][out_hidden]` at `out` in the cells' raster order; answers the cell grid
    /// `(rows, columns)`.
    ///
    /// # Errors
    /// A canvas whose sides are not whole merge cells or whose bytes are not its size, the
    /// driver's failure, or a launch whose shape its body cannot take.
    pub fn encode(
        &self,
        cuda: &Cuda,
        canvas: &[u8],
        height: usize,
        width: usize,
        out: Deviceptr,
    ) -> Result<(usize, usize), String> {
        if height == 0 || width == 0 || !height.is_multiple_of(CELL) || !width.is_multiple_of(CELL)
        {
            return Err(format!(
                "qwen tower: a {width} x {height} canvas is not whole {CELL}-pixel cells"
            ));
        }
        if canvas.len() != height * width * 3 {
            return Err(format!(
                "qwen tower: a {width} x {height} canvas is {} bytes, not {}",
                canvas.len(),
                height * width * 3
            ));
        }
        let (grid_h, grid_w) = (height / PATCH, width / PATCH);
        let tokens = grid_h * grid_w;
        let cells = tokens / (MERGE * MERGE);
        let cells_w = grid_w / MERGE;
        let positions = position_rows(&self.position, self.geometry.side(), grid_h, grid_w);
        let position_bytes: Vec<u8> = positions.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut total = 0usize;
        let mut buffers: Vec<Deviceptr> = Vec::new();
        let mut alloc = |bytes: usize| -> Result<Deviceptr, String> {
            let ptr = cuda.alloc(bytes.max(BF16), &mut total)?;
            buffers.push(ptr);
            Ok(ptr)
        };
        let run =
            |alloc: &mut dyn FnMut(usize) -> Result<Deviceptr, String>| -> Result<(), String> {
                let canvas_dev = alloc(canvas.len())?;
                let patched = alloc(tokens * PATCH_FEATURES * BF16)?;
                let x = alloc(tokens * WIDTH * BF16)?;
                let normed = alloc(tokens * WIDTH * BF16)?;
                let qkv = alloc(tokens * 3 * WIDTH * BF16)?;
                let attended = alloc(tokens * WIDTH * BF16)?;
                let act_bytes = tokens * INTERMEDIATE_STRIDE * BF16;
                let act = alloc(act_bytes)?;
                let merged = alloc(cells * MERGED * BF16)?;
                // fc1 writes the first 4,304 columns of each 4,320-wide row; the rest stay zero so
                // fc2's padded reduction adds nothing.
                cuda.memset_d8_async(act, 0, act_bytes)?;
                cuda.copy_htod(&canvas_dev, canvas)?;
                cuda.copy_htod(&x, &position_bytes)?;
                cuda.launch(
                    self.kernels.patchify,
                    ((tokens * PATCH_FEATURES).div_ceil(256) as u32, 1, 1),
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
                // The patch embedding onto the positions: bf16(positions + bf16(conv + bias)).
                self.gemm(
                    cuda,
                    (patched, PATCH_FEATURES),
                    self.patch,
                    (x, WIDTH),
                    (tokens, WIDTH, PATCH_FEATURES),
                    GEMM_RESIDUAL,
                )?;
                let eps = u64::from(self.geometry.eps.to_bits());
                let norm =
                    |src: Deviceptr, dst: Deviceptr, weights: [Deviceptr; 2], rows: usize| {
                        cuda.launch(
                            self.kernels.layernorm,
                            (rows.div_ceil(8) as u32, 1, 1),
                            (256, 1, 1),
                            &[src.0, weights[0].0, weights[1].0, dst.0, rows as u64, eps],
                        )
                    };
                for block in &self.blocks {
                    norm(x, normed, block.norm1, tokens)?;
                    self.gemm(
                        cuda,
                        (normed, WIDTH),
                        block.qkv,
                        (qkv, 3 * WIDTH),
                        (tokens, 3 * WIDTH, WIDTH),
                        0,
                    )?;
                    cuda.launch(
                        self.kernels.rope,
                        ((tokens * WIDTH).div_ceil(256) as u32, 1, 1),
                        (256, 1, 1),
                        &[qkv.0, tokens as u64, cells_w as u64, MERGE as u64],
                    )?;
                    cuda.launch(
                        self.kernels.attention,
                        (tokens.div_ceil(64) as u32, HEADS as u32, 1),
                        (128, 1, 1),
                        &[qkv.0, attended.0, tokens as u64],
                    )?;
                    self.gemm(
                        cuda,
                        (attended, WIDTH),
                        block.proj,
                        (x, WIDTH),
                        (tokens, WIDTH, WIDTH),
                        GEMM_RESIDUAL,
                    )?;
                    norm(x, normed, block.norm2, tokens)?;
                    self.gemm(
                        cuda,
                        (normed, WIDTH),
                        block.fc1,
                        (act, INTERMEDIATE_STRIDE),
                        (tokens, INTERMEDIATE, WIDTH),
                        GEMM_GELU_TANH,
                    )?;
                    self.gemm(
                        cuda,
                        (act, INTERMEDIATE_STRIDE),
                        block.fc2,
                        (x, WIDTH),
                        (tokens, WIDTH, INTERMEDIATE_STRIDE),
                        GEMM_RESIDUAL,
                    )?;
                }
                // The merger: each patch row normalised, then a cell's four consecutive rows read as
                // one 4,608-wide row.
                norm(x, normed, self.merger_norm, tokens)?;
                self.gemm(
                    cuda,
                    (normed, MERGED),
                    self.merger_fc1,
                    (merged, MERGED),
                    (cells, MERGED, MERGED),
                    GEMM_GELU,
                )?;
                self.gemm(
                    cuda,
                    (merged, MERGED),
                    self.merger_fc2,
                    (out, self.geometry.out_hidden),
                    (cells, self.geometry.out_hidden, MERGED),
                    0,
                )?;
                Ok(())
            };
        let result = run(&mut alloc);
        // The scratch is freed after the device has run the encode: free_buffers waits for it.
        let refs: Vec<&Deviceptr> = buffers.iter().collect();
        cuda.free_buffers(&refs);
        result?;
        Ok((grid_h / MERGE, cells_w))
    }

    /// One `opt_vision_gemm` launch: `out[m][..n] (+)= a[m][..k] . w[n][..k] + bias`, the weight's
    /// row pitch being `k`. The guards are the body's (K in whole 32-value steps, N in whole 8,
    /// both pitches multiples of 8).
    fn gemm(
        &self,
        cuda: &Cuda,
        (a, lda): (Deviceptr, usize),
        [w, bias]: [Deviceptr; 2],
        (out, ldo): (Deviceptr, usize),
        (m, n, k): (usize, usize, usize),
        flags: u64,
    ) -> Result<(), String> {
        if k == 0 || !k.is_multiple_of(32) || n == 0 || !n.is_multiple_of(8) {
            return Err(format!(
                "qwen tower gemm: {m} x {n} x {k} is not whole 32-value K and 8-value N steps"
            ));
        }
        if !lda.is_multiple_of(8) || !ldo.is_multiple_of(8) || lda < k || ldo < n {
            return Err(format!(
                "qwen tower gemm: pitches {lda} and {ldo} do not hold a {n} x {k} launch"
            ));
        }
        cuda.launch(
            self.kernels.gemm,
            (n.div_ceil(128) as u32, m.div_ceil(128) as u32, 1),
            (256, 1, 1),
            &[
                a.0, w.0, bias.0, out.0, m as u64, n as u64, k as u64, lda as u64, ldo as u64,
                flags,
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn released() -> QwenGeometry {
        QwenGeometry {
            depth: 27,
            hidden: 1152,
            heads: 16,
            intermediate: 4304,
            patch: 16,
            temporal: 2,
            merge: 2,
            positions: 2304,
            eps: 1e-6,
            rope_theta: 10_000.0,
            out_hidden: 2048,
        }
    }

    /// The released geometry is the image's, and each compiled width is refused by name.
    #[test]
    fn the_released_geometry_checks_and_another_width_is_refused_by_name() {
        assert!(released().check().is_ok());
        let wider = QwenGeometry {
            hidden: 1280,
            ..released()
        };
        assert!(wider.check().unwrap_err().contains("hidden_size of 1152"));
        let not_square = QwenGeometry {
            positions: 2300,
            ..released()
        };
        assert!(not_square.check().unwrap_err().contains("square"));
        let base = QwenGeometry {
            rope_theta: 1e6,
            ..released()
        };
        assert!(base.check().unwrap_err().contains("rope"));
    }

    /// The resample hits the grid's corners exactly and is the reference's bilinear blend in
    /// between: a table whose row r holds r in every column resamples to a value between its
    /// taps, and the corner patches take the corner rows.
    #[test]
    fn the_position_resample_takes_the_corners_and_blends_between() {
        let side = 4;
        let table: Vec<f32> = (0..side * side)
            .flat_map(|row| std::iter::repeat_n(row as f32, WIDTH))
            .collect();
        // A 4 x 4 patch grid (one 2 x 2 block of cells): its merge-block order puts patch 0 at
        // (0, 0), patch 3 at (1, 1) and patch 15 at (3, 3).
        let rows = position_rows(&table, side, 4, 4);
        let at = |patch: usize| bf16_to_f32(rows[patch * WIDTH]);
        assert_eq!(at(0), 0.0);
        assert_eq!(at(15), (side * side - 1) as f32);
        // (1, 1) on a 4-grid over a 4-grid is the source's own (1, 1): row 5.
        assert_eq!(at(3), 5.0);
        // A 6 x 6 grid samples between source points: (1, 0) sits 0.6 of the way to row 1.
        let rows = position_rows(&table, side, 6, 6);
        let value = bf16_to_f32(rows[2 * WIDTH]);
        assert!((value - 2.4).abs() < 0.02, "{value}");
    }
}
