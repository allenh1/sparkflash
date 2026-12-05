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
//
// The arithmetic below follows Hugging Face Transformers' Inkling-2 implementation
// (src/transformers/models/inkling2/modeling_inkling2.py and image_processing_inkling2.py, and
// src/transformers/vision_utils.py; Copyright 2026 the HuggingFace Team, Apache License 2.0),
// which was read for it. No Transformers source is copied; see NOTICE.

//! Inkling-2's image plan: the processor's padded cells, the embedding's patch order, the learned
//! position grid's resampling and the axial rope's tables (doc 09 I).
//!
//! The processor does not resize. It pads the right and bottom edges to a multiple of the cell
//! (the patch times the merge) and cuts one cell per language-model token, in raster order; the
//! pad sample and the normalisation are the layout's (`models/layouts/inkling2.toml`), applied on
//! the device through the host's sample table (doc 11 V1e).
//! The embedding flattens a patch as (row, column, channel) and keeps the patches in merge-block
//! order ([patch_position]); it adds the learned square position grid resampled bilinearly to the
//! patch grid ([interpolate_positions]). The rope's interleaved pairs turn with the patch's column
//! in the first half of a head and with its row in the second; positions count from one, so the
//! class token at (0, 0) is the identity ([axial_rope_tables]).
//!
//! The patch and merge are the release's (`vision_config.native_patch_size` and
//! `adapter_merge_size`, read by `sparkflash_model::VisionGeometry`), so every function takes
//! them as [Cells]; what stays here is the processor's own geometry.

/// The most image tokens one image may make.
///
/// The processor pads rather than resizes, so the count is the image's cells: 8,192 is a
/// 12-megapixel photograph (4032 x 3024 makes 101 x 76 = 7,676 at the released 40-pixel cell).
/// The tower's attention is quadratic in the image's patches, which is what the cap bounds; an
/// image over it is refused with the way to send it, never shrunk behind the client's back.
pub const MAX_MERGED_TOKENS: usize = 8_192;
/// The release's patch side and merge: one language-model token covers `patch * merge` pixels a
/// side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cells {
    /// The patch side in pixels.
    pub patch: usize,
    /// The merge a side: `merge * merge` patches make one token.
    pub merge: usize,
}

impl Cells {
    /// The pixels one language-model token covers along each side: the patch times the merge.
    #[must_use]
    pub const fn side(&self) -> usize {
        self.patch * self.merge
    }

    /// One patch's flattened samples: three channels of the patch squared.
    #[must_use]
    pub const fn patch_values(&self) -> usize {
        3 * self.patch * self.patch
    }

    /// The token grid an image of `height` by `width` pixels makes: `(rows, columns)` of cells,
    /// the last row and column padded out.
    ///
    /// # Errors
    /// An empty image, or one over [MAX_MERGED_TOKENS].
    pub fn plan(&self, height: usize, width: usize) -> Result<(usize, usize), String> {
        if height == 0 || width == 0 {
            return Err(format!("a {width}x{height} image has no pixels"));
        }
        let cell = self.side();
        let (rows, columns) = (height.div_ceil(cell), width.div_ceil(cell));
        let tokens = rows * columns;
        if tokens > MAX_MERGED_TOKENS {
            return Err(format!(
                "a {width}x{height} image makes {tokens} image tokens ({columns}x{rows} cells of \
                 {cell} pixels), over the {MAX_MERGED_TOKENS}-token limit for one image; send it \
                 smaller, or with \"detail\": \"low\""
            ));
        }
        Ok((rows, columns))
    }

    /// The patch grid an image makes, `(grid_h, grid_w)`: [Cells::plan] times the merge.
    ///
    /// # Errors
    /// As [Cells::plan].
    pub fn grid(&self, height: usize, width: usize) -> Result<(usize, usize), String> {
        let (rows, columns) = self.plan(height, width)?;
        Ok((rows * self.merge, columns * self.merge))
    }
}

/// Where patch `index` of a merge-block-ordered grid `grid_w` patches wide sits, as
/// `(row, column)` of the patch grid.
#[must_use]
pub fn patch_position(index: usize, grid_w: usize, merge: usize) -> (usize, usize) {
    let per_cell = merge * merge;
    let cells_w = grid_w / merge;
    let (cell, inner) = (index / per_cell, index % per_cell);
    (
        (cell / cells_w) * merge + inner / merge,
        (cell % cells_w) * merge + inner % merge,
    )
}

/// The two bilinear taps of position `index` on an axis of `size` patches, into a `side`-long
/// learned table: half-pixel centres, each tap clamped to the table, weighted `1 - distance`.
/// Both taps are kept when the clamp folds them onto one entry, as the released gather does.
#[must_use]
pub fn axis_taps(index: usize, size: usize, side: usize) -> [(usize, f32); 2] {
    let source = ((index as f32 + 0.5) * side as f32) / size as f32 - 0.5;
    let floor = source.floor();
    let mut taps = [(0usize, 0f32); 2];
    for (offset, tap) in taps.iter_mut().enumerate() {
        let raw = floor as i64 + offset as i64;
        let clamped = raw.clamp(0, side as i64 - 1) as usize;
        let distance = (source - floor - offset as f32).abs();
        *tap = (clamped, (1.0 - distance).max(0.0));
    }
    taps
}

/// The learned `side` x `side` position grid (`table`, `[side * side][width]`) resampled to a
/// `grid_h` x `grid_w` patch grid: `[patches][width]` in merge-block order, each row the f32 sum
/// of its four taps in (row tap, column tap) order.
#[must_use]
pub fn interpolate_positions(
    table: &[f32],
    side: usize,
    width: usize,
    grid_h: usize,
    grid_w: usize,
    merge: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; grid_h * grid_w * width];
    for (index, slot) in out.chunks_exact_mut(width).enumerate() {
        let (row, column) = patch_position(index, grid_w, merge);
        let rows = axis_taps(row, grid_h, side);
        let columns = axis_taps(column, grid_w, side);
        for (grid_row, row_weight) in rows {
            for (grid_column, column_weight) in columns {
                let weight = row_weight * column_weight;
                let base = (grid_row * side + grid_column) * width;
                for (value, entry) in slot.iter_mut().zip(&table[base..base + width]) {
                    *value += entry * weight;
                }
            }
        }
    }
    out
}

/// The axial rope's angles along one axis: `cos` and `sin` of `position * f_j` for positions
/// `0..positions` and `j < head_dim / 4`, `[positions][head_dim / 4]`, with
/// `f_j = 1 / theta^(2j / (head_dim / 2))` computed in f32 as the released code computes it.
/// `theta` is the tower's rope base (`VisionGeometry::rope_theta`: the release names none, so the
/// library default the released code uses).
#[must_use]
pub fn axial_rope_tables(positions: usize, head_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let spatial = head_dim / 2;
    let count = spatial / 2;
    let inverse: Vec<f32> = (0..count)
        .map(|j| 1.0 / theta.powf((2 * j) as f32 / spatial as f32))
        .collect();
    let mut cos = Vec::with_capacity(positions * count);
    let mut sin = Vec::with_capacity(positions * count);
    for position in 0..positions {
        for frequency in &inverse {
            let angle = position as f32 * frequency;
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
    }
    (cos, sin)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RELEASED: Cells = Cells {
        patch: 20,
        merge: 2,
    };

    /// The processor pads rather than resizes: a 41 x 81 image is 2 x 3 cells.
    #[test]
    fn the_plan_pads_each_side_up_to_the_cell() {
        assert_eq!(RELEASED.plan(41, 81), Ok((2, 3)));
        assert_eq!(RELEASED.plan(40, 40), Ok((1, 1)));
        assert_eq!(RELEASED.plan(1, 1), Ok((1, 1)));
        assert_eq!(RELEASED.grid(41, 81), Ok((4, 6)));
        assert!(RELEASED.plan(0, 40).is_err());
        // 4032 x 3024 is 101 x 76 = 7,676 tokens; 4096 x 4096 is 103^2 = 10,609.
        assert_eq!(RELEASED.plan(3024, 4032), Ok((76, 101)));
        let refused = RELEASED.plan(4096, 4096).expect_err("over the cap");
        assert!(refused.contains("detail"), "{refused}");
    }

    /// Merge-block order walks a cell's four patches before moving to the next cell.
    #[test]
    fn patches_are_in_merge_block_order() {
        // A 4 x 6 patch grid is 2 x 3 cells.
        let order: Vec<(usize, usize)> = (0..8).map(|index| patch_position(index, 6, 2)).collect();
        assert_eq!(
            order,
            vec![
                (0, 0),
                (0, 1),
                (1, 0),
                (1, 1),
                (0, 2),
                (0, 3),
                (1, 2),
                (1, 3)
            ]
        );
        assert_eq!(patch_position(12, 6, 2), (2, 0));
    }

    /// At the table's own size the resampling is the identity; off it, the taps are clamped.
    #[test]
    fn the_position_grid_resamples_with_clamped_half_pixel_taps() {
        assert_eq!(axis_taps(3, 32, 32), [(3, 1.0), (4, 0.0)]);
        assert_eq!(axis_taps(31, 32, 32), [(31, 1.0), (31, 0.0)]);
        // 64 patches on a 32 table: patch 0's centre is -0.25, which folds onto entry 0.
        let [(low, low_weight), (high, high_weight)] = axis_taps(0, 64, 32);
        assert_eq!((low, high), (0, 0));
        assert!((low_weight + high_weight - 1.0).abs() < 1e-6);
        // Patch 1's centre is 0.25: three quarters of entry 0, a quarter of entry 1.
        assert_eq!(axis_taps(1, 64, 32), [(0, 0.75), (1, 0.25)]);
    }

    /// Position zero is the identity, and the first and last frequencies are 1 and theta^-15/16.
    #[test]
    fn the_rope_tables_start_at_the_identity() {
        let (cos, sin) = axial_rope_tables(3, 64, 10_000.0);
        assert_eq!(cos.len(), 3 * 16);
        assert!(cos[..16].iter().all(|value| *value == 1.0));
        assert!(sin[..16].iter().all(|value| *value == 0.0));
        assert!((sin[16] - 1f32.sin()).abs() < 1e-7);
        let last = 1.0 / 10_000f32.powf(30.0 / 32.0);
        assert!((sin[31] - last.sin()).abs() < 1e-7);
    }
}
