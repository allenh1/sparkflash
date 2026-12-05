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

//! The canvas steps the front end ([crate::front_end]) shares: the low-detail shrink, the
//! centred and top-left pads (`ImageOps.pad` and `tvF.pad`), and the content key the prefix cache
//! matches images by. The fill, the plan and the placement are the release's.

use sha2::{Digest, Sha256};

use crate::plan::Grid;
use crate::resample::{RgbImage, resize_bicubic};

/// The recipe's `limit_image_mat` size: the long side scaled to `limit`, both sides rounded half
/// away from zero and at least 1. An image already within the limit is returned as it is.
///
/// This is also every model's "detail: low" shrink, so they all mean the same image by it.
#[must_use]
pub fn shrink_long_side(image: &RgbImage, limit: usize) -> RgbImage {
    let long = image.width.max(image.height);
    if long <= limit {
        return image.clone();
    }
    let ratio = limit as f64 / long as f64;
    let w = ((image.width as f64 * ratio).round() as usize).max(1);
    let h = ((image.height as f64 * ratio).round() as usize).max(1);
    resize_bicubic(image, w, h)
}

/// `content` in the top-left corner of a `width` x `height` canvas of `fill`, the rest of the
/// frame padding on the right and the bottom (`tvF.pad(images, [0, 0, right, bottom], fill)`).
///
/// # Panics
/// When the content is larger than the canvas.
#[must_use]
pub fn top_left(content: &RgbImage, width: usize, height: usize, fill: [u8; 3]) -> RgbImage {
    assert!(
        content.width <= width && content.height <= height,
        "the content box {}x{} is larger than the {width}x{height} canvas",
        content.width,
        content.height
    );
    let mut canvas = RgbImage::filled(width, height, fill);
    canvas.paste(content, 0, 0);
    canvas
}

/// `ImageOps.pad(image, (width, height), color=fill)` with its default BICUBIC and centring.
#[must_use]
pub fn pad_with(image: &RgbImage, width: usize, height: usize, fill: [u8; 3]) -> RgbImage {
    // ImageOps.contain
    let im_ratio = image.width as f64 / image.height as f64;
    let dest_ratio = width as f64 / height as f64;
    let (mut w, mut h) = (width, height);
    if im_ratio != dest_ratio {
        if im_ratio > dest_ratio {
            h = (image.height as f64 / image.width as f64 * width as f64).round_ties_even()
                as usize;
        } else {
            w = (image.width as f64 / image.height as f64 * height as f64).round_ties_even()
                as usize;
        }
    }
    if (w, h) == (width, height) {
        return resize_bicubic(image, w, h);
    }
    let mut out = RgbImage::filled(width, height, fill);
    if w == 0 || h == 0 {
        // contain() returns an empty image, and pasting it changes nothing.
        return out;
    }
    let resized = resize_bicubic(image, w, h);
    if w != width {
        out.paste(
            &resized,
            ((width - w) as f64 * 0.5).round_ties_even() as usize,
            0,
        );
    } else {
        out.paste(
            &resized,
            0,
            ((height - h) as f64 * 0.5).round_ties_even() as usize,
        );
    }
    out
}

/// What the prefix cache compares images by: a SHA-256 of the canvas and its grid, so that two
/// files that pad to the same canvas share the cached rows.
#[must_use]
pub fn content_key(grid: &Grid, pixels: &[u8]) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(b"sparkflash-vision canvas v1\0");
    for v in [
        grid.n_llm_h,
        grid.n_llm_w,
        grid.best_height,
        grid.best_width,
    ] {
        hash.update((v as u64).to_le_bytes());
    }
    hash.update(pixels);
    hash.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fill no release states, so the pads below are told apart from the content by it alone.
    const PAD: u8 = 127;

    #[test]
    fn a_canvas_sized_image_is_not_resampled() {
        let mut img = RgbImage::filled(14, 28, [1, 2, 3]);
        img.data[5] = 77;
        assert_eq!(pad_with(&img, 14, 28, [PAD; 3]), img);
    }

    #[test]
    fn padding_centres_with_ties_to_even() {
        // 3 spare columns: round(1.5) = 2. 5 spare: round(2.5) = 2.
        let img = RgbImage::filled(4, 4, [9, 9, 9]);
        let out = pad_with(&img, 7, 4, [PAD; 3]);
        let row: Vec<u8> = out.data[..21].iter().step_by(3).copied().collect();
        assert_eq!(row, [PAD, PAD, 9, 9, 9, 9, PAD]);
        let out = pad_with(&img, 4, 9, [PAD; 3]);
        let col: Vec<u8> = (0..9).map(|y| out.data[y * 12]).collect();
        assert_eq!(col, [PAD, PAD, 9, 9, 9, 9, PAD, PAD, PAD]);
    }

    #[test]
    fn the_key_covers_the_grid_and_the_pixels() {
        let g = Grid {
            n_llm_h: 12,
            n_llm_w: 16,
            best_height: 504,
            best_width: 672,
        };
        let px = vec![3_u8; g.best_height * g.best_width * 3];
        let k = content_key(&g, &px);
        let mut px2 = px.clone();
        px2[100] = 4;
        assert_ne!(k, content_key(&g, &px2));
        let g2 = Grid {
            n_llm_h: g.n_llm_h + 1,
            ..g
        };
        assert_ne!(k, content_key(&g2, &px));
        assert_eq!(k, content_key(&g, &px));
    }
}
