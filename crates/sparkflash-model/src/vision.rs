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

//! The image front-end contract: what the HTTP layer needs from a model's vision path.
//!
//! The protocol crate owns image part discovery, fetching and size accounting. A model pack owns
//! decoding, planning the canvas, padding, and expanding a prompt placeholder into the model's
//! image span. Keeping the span types here lets the router carry prepared images and the engine
//! request without linking a concrete vision crate.

use std::fmt;
use std::sync::Arc;

/// An image's canvas size and the token grid the model's aligner makes from it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageGrid {
    /// Token rows.
    pub n_llm_h: usize,
    /// Token columns.
    pub n_llm_w: usize,
    /// Canvas height in pixels.
    pub best_height: usize,
    /// Canvas width in pixels.
    pub best_width: usize,
    /// Positions per image row, including the row separator when the model has one.
    ///
    /// DeepSeek-V4.1 writes each visual row followed by a newline, so its stride is
    /// n_llm_w + 1. Qwen packs the rows without separators, so its stride is n_llm_w.
    /// The span is always n_llm_h * line_stride + 2: a start delimiter, the rows, and an
    /// end delimiter.
    pub line_stride: usize,
}

impl ImageGrid {
    /// The row stride actually used by [`Self::tokens`] and [`ImageSpan::row`].
    ///
    /// A stride narrower than the token width would make the span shorter than its own image
    /// rows and let [`ImageSpan::row`] divide by zero. Treating it as the packed width keeps an
    /// old or hand-built grid usable; new code should set `line_stride` explicitly.
    const fn stride(&self) -> usize {
        if self.line_stride < self.n_llm_w {
            self.n_llm_w
        } else {
            self.line_stride
        }
    }

    /// Positions in the span: a start, each image row, and an end.
    #[must_use]
    pub const fn tokens(&self) -> usize {
        self.n_llm_h * self.stride() + 2
    }

    /// Aligner rows: the positions that carry image features.
    #[must_use]
    pub const fn image_rows(&self) -> usize {
        self.n_llm_h * self.n_llm_w
    }
}

/// What fills one position of an image span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpanRow {
    /// The image's start delimiter.
    Start,
    /// Aligner row n, in reading order.
    Image(usize),
    /// The newline delimiter after a token row.
    NewLine,
    /// The image's end delimiter.
    End,
}

/// Where one image sits in a prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageSpan {
    /// First position of the span.
    pub start: usize,
    /// The image's grid.
    pub grid: ImageGrid,
    /// The canvas content key, used by the prefix cache to match images.
    pub key: [u8; 32],
}

impl ImageSpan {
    /// Positions in the span.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.grid.tokens()
    }

    /// Never true: a span has at least its start and end.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// One past the last position.
    #[must_use]
    pub const fn end(&self) -> usize {
        self.start + self.len()
    }

    /// Whether position pos is in the span.
    #[must_use]
    pub const fn contains(&self, pos: usize) -> bool {
        self.start <= pos && pos < self.end()
    }

    /// What fills position pos, which must be in the span.
    #[must_use]
    pub fn row(&self, pos: usize) -> SpanRow {
        debug_assert!(self.contains(pos), "{pos} not in {self:?}");
        let offset = pos - self.start;
        if offset == 0 {
            return SpanRow::Start;
        }
        if offset == self.len() - 1 {
            return SpanRow::End;
        }
        let width = self.grid.n_llm_w;
        let stride = self.grid.stride();
        let (row, column) = ((offset - 1) / stride, (offset - 1) % stride);
        if column >= width {
            SpanRow::NewLine
        } else {
            SpanRow::Image(row * width + column)
        }
    }
}

/// One image ready for the model's vision tower.
#[derive(Clone, PartialEq, Eq)]
pub struct PreparedImage {
    /// Canvas size and token grid.
    pub grid: ImageGrid,
    /// The canvas: best_height * best_width * 3 bytes of RGB, rows top to bottom.
    pub pixels: Arc<[u8]>,
    /// The canvas content key.
    pub key: [u8; 32],
}

impl fmt::Debug for PreparedImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreparedImage")
            .field("grid", &self.grid)
            .field("pixels", &self.pixels.len())
            .finish()
    }
}

/// One image as a session receives it: where its span sits in the prompt and its canvas.
#[derive(Clone, PartialEq, Eq)]
pub struct VisionImage {
    /// The span's position, grid and content key.
    pub span: ImageSpan,
    /// The canvas: best_height * best_width * 3 bytes of RGB.
    pub pixels: Arc<[u8]>,
}

impl fmt::Debug for VisionImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VisionImage")
            .field("span", &self.span)
            .field("pixels", &self.pixels.len())
            .finish()
    }
}

/// How a model's image preparation treats one image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionOptions {
    /// Largest payload in bytes.
    pub max_bytes: usize,
    /// Largest width or height in pixels.
    pub max_dimension: u32,
    /// Low detail: shrink the image so its long side is at most this many pixels before planning.
    pub max_long_side: Option<u32>,
}

/// Why the vision path could not prepare or place an image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionError {
    message: String,
    internal: bool,
}

impl VisionError {
    /// A client-visible refusal.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            internal: false,
        }
    }

    /// A server-side failure.
    #[must_use]
    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            internal: true,
        }
    }

    /// The human-readable reason.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Whether this is a server-side failure rather than a bad request.
    #[must_use]
    pub fn is_internal(&self) -> bool {
        self.internal
    }
}

impl fmt::Display for VisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for VisionError {}

/// A model's image front end.
pub trait VisionCodec: Send + Sync {
    /// The placeholder token the template writes, and the id of every position in a span.
    fn image_token_id(&self) -> u32;

    /// Decodes, plans and pads one image file.
    ///
    /// # Errors
    /// A refusal when the payload is empty, too large, malformed or an unsupported format.
    fn prepare(&self, bytes: &[u8], options: &VisionOptions) -> Result<PreparedImage, VisionError>;

    /// Replaces each placeholder in prompt with its image's span, the images taken in order.
    ///
    /// # Errors
    /// A refusal when the placeholders and the images differ in number.
    fn expand(
        &self,
        prompt: &[u32],
        images: &[PreparedImage],
    ) -> Result<(Vec<u32>, Vec<ImageSpan>), VisionError>;
}

/// Expands every image placeholder the template wrote between its delimiters, `open` placeholder
/// `close`, into the image's span: the placeholder repeated once a merged row, with the rendered
/// delimiters kept as the span's first and last positions.
///
/// This is how the producers' processors expand an enclosed image: the template writes the
/// delimiters once and the processor repeats only the placeholder (D211).
///
/// # Errors
/// A refusal when the placeholders and the images differ in number, or a placeholder is not
/// between the two delimiters.
pub fn expand_enclosed(
    prompt: &[u32],
    images: &[PreparedImage],
    placeholder: u32,
    open: u32,
    close: u32,
) -> Result<(Vec<u32>, Vec<ImageSpan>), VisionError> {
    let placeholders = prompt.iter().filter(|id| **id == placeholder).count();
    if placeholders != images.len() {
        return Err(VisionError::new(format!(
            "the prompt has {placeholders} image placeholders but the request has {} images",
            images.len()
        )));
    }
    let extra: usize = images
        .iter()
        .map(|image| image.grid.image_rows().saturating_sub(1))
        .sum();
    let mut ids = Vec::with_capacity(prompt.len() + extra);
    let mut spans = Vec::with_capacity(images.len());
    for (at, &token) in prompt.iter().enumerate() {
        if token != placeholder {
            ids.push(token);
            continue;
        }
        if ids.last() != Some(&open) || prompt.get(at + 1) != Some(&close) {
            return Err(VisionError::new(format!(
                "image {} is not written as the template writes it, its placeholder {placeholder} \
                 between the delimiters {open} and {close}",
                spans.len() + 1
            )));
        }
        let image = &images[spans.len()];
        let start = ids.len() - 1;
        ids.extend(std::iter::repeat_n(placeholder, image.grid.image_rows()));
        spans.push(ImageSpan {
            start,
            grid: image.grid,
            key: image.key,
        });
    }
    Ok((ids, spans))
}

/// Replaces each image placeholder with its image's span when the tower learns the span's rows:
/// the placeholder repeated once a position of the span, its start, its rows with their newline
/// positions, and its end (DeepSeek's `num_image_tokens`).
///
/// # Errors
/// A refusal when the placeholders and the images differ in number.
pub fn expand_rows(
    prompt: &[u32],
    images: &[PreparedImage],
    placeholder: u32,
) -> Result<(Vec<u32>, Vec<ImageSpan>), VisionError> {
    let placeholders = prompt.iter().filter(|id| **id == placeholder).count();
    if placeholders != images.len() {
        return Err(VisionError::new(format!(
            "the prompt has {placeholders} image placeholders but the request has {} images",
            images.len()
        )));
    }
    let extra: usize = images.iter().map(|image| image.grid.tokens() - 1).sum();
    let mut ids = Vec::with_capacity(prompt.len() + extra);
    let mut spans = Vec::with_capacity(images.len());
    for &token in prompt {
        if token != placeholder {
            ids.push(token);
            continue;
        }
        let image = &images[spans.len()];
        let span = ImageSpan {
            start: ids.len(),
            grid: image.grid,
            key: image.key,
        };
        ids.extend(std::iter::repeat_n(placeholder, span.len()));
        spans.push(span);
    }
    Ok((ids, spans))
}
