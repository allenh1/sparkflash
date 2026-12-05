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

//! Image content parts: parsing an `image_url` (or an Anthropic image source) into an
//! [ImagePart] the vision front end decodes.
//!
//! Where an image sits in a prompt is the served codec's to say (doc 11 P6): its vision codec
//! names the image token and the delimiters, and the template places them. This module holds no
//! model's placeholder spelling.

use std::fmt;
use std::sync::Arc;

use thiserror::Error;

/// Why an image content part could not be understood.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MultimodalError {
    /// The URL was neither a base64 `data:` URL nor an http(s) URL.
    #[error("image_url is not a supported base64 data URL or http(s) URL: {0}")]
    Unsupported(String),
    /// The `data:` URL was structurally invalid or its payload was not valid base64.
    #[error("malformed image data URL: {0}")]
    MalformedDataUrl(String),
}

/// One image reference extracted from a request.
///
/// The inline variant carries the decoded payload bytes, not just their length: a future vision
/// front end must decode the file bytes to pixels to derive the real token grid, and the engine
/// seam does not retain the request JSON, so a length alone would force it to re-read the request.
#[derive(Clone, PartialEq, Eq)]
pub enum ImagePart {
    /// Inline base64 payload decoded from a `data:` URL.
    Data {
        /// Declared media type, lower-cased, e.g. `image/png`.
        media_type: String,
        /// Decoded payload bytes: the image file (PNG/JPEG/...), not raw pixels.
        bytes: Arc<[u8]>,
    },
    /// Remote image; Milestone 1 does not fetch it (deferred to the vision path).
    Url {
        /// The http(s) URL.
        url: String,
    },
    /// An `<image>...</image>` tag or literal placeholder found in raw text.
    Placeholder,
}

impl ImagePart {
    /// Builds an inline part from a declared media type and the decoded payload bytes.
    #[must_use]
    pub fn data(media_type: impl Into<String>, bytes: Vec<u8>) -> Self {
        Self::Data {
            media_type: media_type.into(),
            bytes: bytes.into(),
        }
    }

    /// Short stable kind name used in logs and tests.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Data { .. } => "data",
            Self::Url { .. } => "url",
            Self::Placeholder => "placeholder",
        }
    }
}

/// Prints the payload length rather than every byte, so a real image does not flood a log line.
impl fmt::Debug for ImagePart {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Data { media_type, bytes } => f
                .debug_struct("Data")
                .field("media_type", media_type)
                .field("byte_len", &bytes.len())
                .finish(),
            Self::Url { url } => f.debug_struct("Url").field("url", url).finish(),
            Self::Placeholder => f.write_str("Placeholder"),
        }
    }
}

/// Parses an OpenAI `image_url` value.
///
/// * `data:<media-type>;base64,<payload>` is decoded; only the length is retained.
/// * `http://` and `https://` URLs are accepted and represented as ImagePart::Url;
///   Milestone 1 never performs the fetch.
///
/// # Errors
/// Returns MultimodalError::MalformedDataUrl for broken data URLs and
/// MultimodalError::Unsupported for any other scheme.
pub fn parse_image_url(raw: &str) -> Result<ImagePart, MultimodalError> {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let (meta, payload) = rest.split_once(',').ok_or_else(|| {
            MultimodalError::MalformedDataUrl("missing ',' payload separator".to_owned())
        })?;
        let (media_type, is_base64) = match meta.strip_suffix(";base64") {
            Some(media) => (media, true),
            None => (meta, false),
        };
        if !is_base64 {
            return Err(MultimodalError::MalformedDataUrl(
                "only base64 data URLs are supported".to_owned(),
            ));
        }
        let media_type = if media_type.is_empty() {
            "application/octet-stream".to_owned()
        } else {
            media_type.to_ascii_lowercase()
        };
        let decoded = decode_base64(payload)?;
        return Ok(ImagePart::data(media_type, decoded));
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Ok(ImagePart::Url {
            url: trimmed.to_owned(),
        });
    }
    Err(MultimodalError::Unsupported(trimmed.to_owned()))
}

/// Builds an Anthropic `{"type":"base64","media_type":...,"data":...}` source into the
/// equivalent data URL so both providers share one parser.
#[must_use]
pub fn anthropic_source_to_data_url(media_type: &str, data: &str) -> String {
    format!("data:{media_type};base64,{data}")
}

/// Strict RFC 4648 base64 decoder (standard alphabet, optional padding, whitespace
/// tolerated). Dependency-free so the API crate does not grow a base64 dependency.
fn decode_base64(payload: &str) -> Result<Vec<u8>, MultimodalError> {
    let mut out = Vec::with_capacity(payload.len() / 4 * 3);
    let mut buffer: u32 = 0;
    let mut bits: u32 = 0;
    for (index, byte) in payload.bytes().enumerate() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => break,
            b'\n' | b'\r' | b' ' | b'\t' => continue,
            _ => {
                return Err(MultimodalError::MalformedDataUrl(format!(
                    "invalid base64 character at offset {index}"
                )));
            }
        };
        buffer = (buffer << 6) | u32::from(value);
        bits += 6;
        while bits >= 8 {
            bits -= 8;
            out.push(((buffer >> bits) & 0xFF) as u8);
        }
    }
    if bits >= 6 {
        return Err(MultimodalError::MalformedDataUrl(
            "truncated base64 group".to_owned(),
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_urls_are_decoded_to_their_payload_bytes() {
        let part = parse_image_url("data:image/png;base64,aGVsbG8=").expect("hello");
        assert_eq!(part, ImagePart::data("image/png", b"hello".to_vec()));
        assert_eq!(part.kind(), "data");
        let empty_media = parse_image_url("data:;base64,////").expect("no media type");
        assert_eq!(
            empty_media,
            ImagePart::data("application/octet-stream", vec![0xFF, 0xFF, 0xFF])
        );
        let wrapped = parse_image_url("data:image/jpeg;base64, aGVs\nbG8 ").expect("wrapped");
        assert_eq!(wrapped, ImagePart::data("image/jpeg", b"hello".to_vec()));
    }

    #[test]
    fn http_urls_are_accepted_without_fetching() {
        let part = parse_image_url("https://example.invalid/a.png").expect("https");
        assert_eq!(
            part,
            ImagePart::Url {
                url: "https://example.invalid/a.png".to_owned()
            }
        );
        assert_eq!(part.kind(), "url");
        let plain = parse_image_url(" http://example.invalid/a.png ").expect("http");
        assert_eq!(plain.kind(), "url");
    }

    #[test]
    fn malformed_and_unsupported_urls_are_rejected() {
        assert!(matches!(
            parse_image_url("ftp://example.invalid/a.png"),
            Err(MultimodalError::Unsupported(_))
        ));
        assert!(matches!(
            parse_image_url("data:image/png;base64,!!!!"),
            Err(MultimodalError::MalformedDataUrl(_))
        ));
        assert!(matches!(
            parse_image_url("data:image/png,plaintext"),
            Err(MultimodalError::MalformedDataUrl(_))
        ));
        assert!(matches!(
            parse_image_url("data:image/png;base64"),
            Err(MultimodalError::MalformedDataUrl(_))
        ));
        assert!(matches!(
            parse_image_url("data:image/png;base64,AAAAA"),
            Err(MultimodalError::MalformedDataUrl(_))
        ));
    }

    #[test]
    fn anthropic_sources_round_trip_through_the_shared_parser() {
        let url = anthropic_source_to_data_url("image/png", "aGVsbG8=");
        let part = parse_image_url(&url).expect("decodes");
        assert_eq!(part, ImagePart::data("image/png", b"hello".to_vec()));
    }
}
