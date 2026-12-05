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

//! The image corpus through every release's front end, held as a golden file (doc 11 line V).
//!
//! Each line is one (release, image, detail): the plan's grid and canvas, the canvas's SHA-256,
//! the ids a minimal prompt expands to and the span's content key. The front ends move into one
//! processor-driven front end under this file: a line that changes is a changed prompt or canvas,
//! which rule 1 sends to the owner. `SPARKFLASH_REGEN_GOLDENS=1` writes the file instead.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};
use sparkflash_api::glm_vision::GlmVisionCodec;
use sparkflash_api::inkling_vision::InklingVisionCodec;
use sparkflash_api::qwen_vision::QwenVisionCodec;
use sparkflash_model::Architecture;
use sparkflash_model::vision::{VisionCodec, VisionOptions};
use sparkflash_vision::plan::inkling::Cells;

const GOLDEN: &str = "tests/fixtures/image_front_end.golden.txt";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn architecture(config: &str) -> Architecture {
    let path = root().join("models/configs").join(config);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{config}: {error}"));
    Architecture::from_json(&text).unwrap_or_else(|error| panic!("{config}: {error}"))
}

/// Every release's front end, with the delimiters its template writes around one placeholder.
fn front_ends() -> Vec<(&'static str, Box<dyn VisionCodec>, Vec<u32>)> {
    let mut ends: Vec<(&'static str, Box<dyn VisionCodec>, Vec<u32>)> = Vec::new();
    let deepseek = sparkflash_model_deepseek_v41::vision::codec();
    ends.push((
        "deepseek-v41",
        Box::new(*deepseek),
        vec![deepseek.image_token_id()],
    ));
    let glm = GlmVisionCodec::from_architecture(&architecture("glm53_flash.hf.json"))
        .expect("GLM's ids")
        .expect("GLM has a tower");
    let ids = glm.tokens();
    ends.push((
        "glm53-flash",
        Box::new(glm),
        vec![ids.start, ids.image, ids.end],
    ));
    for (name, config) in [
        ("qwen38-nvfp4", "qwen38_flash_next_nvfp4.hf.json"),
        ("qwen38-fp8", "qwen38_flash_next_fp8.hf.json"),
        ("qwen36-fp8", "qwen36_35b_a3b_fp8.hf.json"),
        ("qwen4-fp8", "qwen4_35b_a3b_fp8.hf.json"),
    ] {
        let architecture = architecture(config);
        let codec = QwenVisionCodec::from_architecture(&architecture)
            .unwrap_or_else(|error| panic!("{name}: {error}"))
            .unwrap_or_else(|| panic!("{name} has a tower"));
        let tokens = &architecture.tokens;
        let around = vec![
            tokens.vision_start_token_id.expect("start"),
            codec.image_token_id(),
            tokens.vision_end_token_id.expect("end"),
        ];
        ends.push((name, Box::new(codec), around));
    }
    let inkling = architecture("inkling2_small.hf.json");
    let geometry = inkling.vision_geometry().expect("Inkling has a tower");
    // The template's open, placeholder and close spellings are the tokenizer's; fixed ids here.
    let codec = InklingVisionCodec::new(
        Cells {
            patch: geometry.patch_size,
            merge: geometry.spatial_merge_size,
        },
        200_054,
        200_010,
        200_011,
    );
    ends.push((
        "inkling2-small",
        Box::new(codec),
        vec![200_010, 200_054, 200_011],
    ));
    ends
}

fn png(width: u32, height: u32, color: png::ColorType, data: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, width, height);
        encoder.set_color(color);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().expect("a header");
        writer.write_image_data(data).expect("the image data");
    }
    bytes
}

/// Width-by-height RGB samples from a seeded xorshift, so the noise case is the same every run.
fn noise(width: usize, height: usize) -> Vec<u8> {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    (0..width * height * 3)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 56) as u8
        })
        .collect()
}

fn gradient(width: usize, height: usize) -> Vec<u8> {
    let mut data = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            data.extend([
                (x * 255 / width.max(2).saturating_sub(1)).min(255) as u8,
                (y * 255 / height.max(2).saturating_sub(1)).min(255) as u8,
                ((x + y) % 256) as u8,
            ]);
        }
    }
    data
}

/// The procedural cases and the decoder's own fixture files.
fn corpus() -> Vec<(String, Vec<u8>)> {
    let rgb = png::ColorType::Rgb;
    let mut cases = vec![
        ("dot-1x1".to_owned(), png(1, 1, rgb, &[255, 255, 255])),
        (
            "gradient-37x23".to_owned(),
            png(37, 23, rgb, &gradient(37, 23)),
        ),
        (
            "noise-2000x2000".to_owned(),
            png(2000, 2000, rgb, &noise(2000, 2000)),
        ),
        (
            "strip-8192x8".to_owned(),
            png(8192, 8, rgb, &gradient(8192, 8)),
        ),
        (
            "strip-3x4000".to_owned(),
            png(3, 4000, rgb, &gradient(3, 4000)),
        ),
        (
            "wide-1920x1080".to_owned(),
            png(1920, 1080, rgb, &gradient(1920, 1080)),
        ),
        (
            "tall-1092x1932".to_owned(),
            png(1092, 1932, rgb, &noise(1092, 1932)),
        ),
    ];
    let mut alpha = Vec::with_capacity(41 * 29 * 4);
    for y in 0..29u32 {
        for x in 0..41u32 {
            alpha.extend([(x * 6) as u8, (y * 8) as u8, 77, ((x + y) * 5 % 256) as u8]);
        }
    }
    cases.push((
        "alpha-41x29".to_owned(),
        png(41, 29, png::ColorType::Rgba, &alpha),
    ));
    let fixtures = root().join("crates/sparkflash-vision/tests/fixtures/decode");
    for name in [
        "rgb8.png",
        "rgba8.png",
        "la8.png",
        "gray16.png",
        "palette_trns.png",
        "q90_444.jpg",
        "q75_420.jpg",
        "anim.gif",
        "lossless.webp",
        "lossy.webp",
    ] {
        let bytes =
            std::fs::read(fixtures.join(name)).unwrap_or_else(|error| panic!("{name}: {error}"));
        cases.push((name.to_owned(), bytes));
    }
    cases
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut out, byte| {
        let _ = write!(out, "{byte:02x}");
        out
    })
}

/// One line a (release, image, detail): what the front end planned and the ids it made.
fn lines() -> Vec<String> {
    let mut out = Vec::new();
    let corpus = corpus();
    for (release, codec, around) in front_ends() {
        for (name, bytes) in &corpus {
            for (detail, long_side) in [("auto", None), ("low", Some(512))] {
                let options = VisionOptions {
                    max_bytes: 32 << 20,
                    max_dimension: 8192,
                    max_long_side: long_side,
                };
                let line = match codec.prepare(bytes, &options) {
                    Err(error) => format!("refused: {error}"),
                    Ok(image) => {
                        let grid = image.grid;
                        let mut prompt = vec![7];
                        prompt.extend(&around);
                        prompt.push(9);
                        let expanded = codec.expand(&prompt, std::slice::from_ref(&image));
                        let ids = match expanded {
                            Err(error) => format!("expand refused: {error}"),
                            Ok((ids, spans)) => {
                                let digest = Sha256::digest(
                                    ids.iter()
                                        .flat_map(|id| id.to_le_bytes())
                                        .collect::<Vec<_>>(),
                                );
                                format!(
                                    "ids {} {} head {:?} tail {:?} span {}+{}",
                                    ids.len(),
                                    &hex(&digest)[..16],
                                    &ids[..ids.len().min(4)],
                                    &ids[ids.len().saturating_sub(3)..],
                                    spans[0].start,
                                    spans[0].len()
                                )
                            }
                        };
                        format!(
                            "grid {}x{} stride {} canvas {}x{} tokens {} pixels {} {} {} key {}",
                            grid.n_llm_h,
                            grid.n_llm_w,
                            grid.line_stride,
                            grid.best_height,
                            grid.best_width,
                            grid.tokens(),
                            image.pixels.len(),
                            &hex(&Sha256::digest(&*image.pixels))[..16],
                            ids,
                            &hex(&image.key)[..16]
                        )
                    }
                };
                out.push(format!("{release} {name} {detail}: {line}"));
            }
        }
    }
    out
}

#[test]
fn today_front_ends_match_the_golden_corpus() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(GOLDEN);
    let lines = lines();
    let text = lines.join("\n") + "\n";
    if std::env::var_os("SPARKFLASH_REGEN_GOLDENS").is_some() {
        std::fs::create_dir_all(path.parent().expect("a fixtures folder")).expect("the folder");
        std::fs::write(&path, &text).expect("the golden file");
        return;
    }
    let golden = std::fs::read_to_string(&path).unwrap_or_else(|error| {
        panic!(
            "{}: {error}; regenerate with SPARKFLASH_REGEN_GOLDENS=1",
            path.display()
        )
    });
    let differ: Vec<_> = golden
        .lines()
        .zip(&lines)
        .filter(|(want, got)| want != got)
        .take(8)
        .collect();
    assert!(
        differ.is_empty() && golden.lines().count() == lines.len(),
        "{} of {} lines differ from the golden corpus, first: {differ:#?}",
        golden
            .lines()
            .zip(&lines)
            .filter(|(want, got)| want != got)
            .count(),
        lines.len()
    );
}

/// The corpus reaches every plan kind and both span shapes, a low-detail plan and a refusal.
#[test]
fn the_corpus_covers_every_plan_kind() {
    let lines = lines();
    for release in [
        "deepseek-v41",
        "glm53-flash",
        "qwen38-nvfp4",
        "qwen38-fp8",
        "qwen36-fp8",
        "qwen4-fp8",
        "inkling2-small",
    ] {
        assert!(
            lines
                .iter()
                .any(|line| line.starts_with(release) && line.contains(" ids ")),
            "{release} expanded no image"
        );
    }
    assert!(lines.iter().any(|line| line.contains(" low: grid")));
    assert!(lines.iter().any(|line| line.contains("refused")));
}

/// DeepSeek's dot keeps the shape the recipe gives it: a 546-pixel canvas of 13 x 13 cells, a
/// newline position a row, and the two delimiters.
#[test]
fn deepseek_dot_keeps_its_known_shape() {
    let line = lines()
        .into_iter()
        .find(|line| line.starts_with("deepseek-v41 dot-1x1 auto:"))
        .expect("the dot");
    assert!(line.contains("canvas 546x546"), "{line}");
}
