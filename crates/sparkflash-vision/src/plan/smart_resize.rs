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

//! Qwen2-VL's `smart_resize`: an image resized to a multiple of the merge cell inside a pixel
//! budget, with no padding (the plan a `smart_resize` layout names, doc 11 V1b).

/// The most merged image tokens the host reference tower takes from one image under the
/// smart-resize plan, the serving engine's limit apart from the release's processor (D212).
///
/// 576 merged tokens is the released learned-position grid (48 x 48 patches, 2 x 2 merge), or
/// 768 x 768 pixels at a 32-pixel cell. The host reference tower materialises a
/// `patches x patches` score matrix and refuses a larger grid, so a larger image is planned
/// smaller instead; the released processor's 16 Mi-pixel ceiling is not a viable host path.
pub const ENGINE_MAX_MERGED_TOKENS: usize = 576;

/// "smart_resize" from the released Qwen2-VL image processor.
///
/// # Errors
/// When the image has a zero side or an aspect ratio over 200.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), String> {
    if height == 0 || width == 0 {
        return Err("the image has a zero width or height".to_owned());
    }
    let ratio = height.max(width) as f64 / height.min(width) as f64;
    if ratio > 200.0 {
        return Err(format!(
            "absolute aspect ratio must be smaller than 200, got {ratio}"
        ));
    }
    let mut h_bar = round_half_even(height as f64 / factor as f64) as usize * factor;
    let mut w_bar = round_half_even(width as f64 / factor as f64) as usize * factor;
    if h_bar * w_bar > max_pixels {
        let beta = ((height * width) as f64 / max_pixels as f64).sqrt();
        h_bar = factor.max((height as f64 / beta / factor as f64).floor() as usize * factor);
        w_bar = factor.max((width as f64 / beta / factor as f64).floor() as usize * factor);
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (height * width) as f64).sqrt();
        h_bar = (height as f64 * beta / factor as f64).ceil() as usize * factor;
        w_bar = (width as f64 * beta / factor as f64).ceil() as usize * factor;
    }
    Ok((h_bar, w_bar))
}

fn round_half_even(value: f64) -> f64 {
    let floor = value.floor();
    let fraction = value - floor;
    if (fraction - 0.5).abs() < f64::EPSILON {
        if (floor as i64) % 2 == 0 {
            floor
        } else {
            floor + 1.0
        }
    } else {
        value.round()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_matches_the_released_processor() {
        assert_eq!(
            smart_resize(100, 100, 32, 65_536, 16_777_216).unwrap(),
            (256, 256)
        );
        assert_eq!(
            smart_resize(1000, 500, 32, 65_536, 16_777_216).unwrap(),
            (992, 512)
        );
        assert!(smart_resize(1, 1000, 32, 65_536, 16_777_216).is_err());
    }
}
