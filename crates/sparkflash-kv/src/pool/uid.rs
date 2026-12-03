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

//! How the pool names things: a model fingerprint, a chained page uid and a payload digest.
//!
//! All three are 128-bit BLAKE3 outputs, each under its own derive-key context so one can never
//! be mistaken for another.
//!
//! * [ModelFingerprint] names what produced a page: the arm, the released `config.json`, the
//!   tokenizer and [KV_LAYOUT_VERSION]. Two consumers share pool pages only when all four agree.
//! * [PageUid] names one 64-token page by its whole prefix:
//!   `uid_n = blake3(fingerprint || uid_{n-1} || block_n)`. The pool is addressed by uid alone,
//!   so it never sees a token id, and a prefix two sessions share has the same uids in both.
//! * [PageDigest] is the hash of a page's bytes. It travels with the page in both directions, and
//!   a payload that does not match its digest is a miss, never data.

use crate::config::KV_PAGE_TOKENS;

/// Version of the page layout the fingerprint covers.
///
/// Raise it whenever the bytes of a global-KV page change meaning (entry layout, page length in
/// tokens, codec), so pages written under the old layout stop matching instead of being read
/// under the new one.
pub const KV_LAYOUT_VERSION: u32 = 1;

/// Bytes in every pool identifier.
pub const POOL_ID_BYTES: usize = 16;

const FINGERPRINT_CONTEXT: &str = "sparkflash kv pool 2026-12 model fingerprint v1";
const DERIVED_CONTEXT: &str = "sparkflash kv pool 2026-12 derived section fingerprint v1";
const UID_CONTEXT: &str = "sparkflash kv pool 2026-12 chained page uid v1";
const DIGEST_CONTEXT: &str = "sparkflash kv pool 2026-12 page payload digest v1";

fn truncate(hash: &blake3::Hash) -> [u8; POOL_ID_BYTES] {
    let mut out = [0u8; POOL_ID_BYTES];
    out.copy_from_slice(&hash.as_bytes()[..POOL_ID_BYTES]);
    out
}

fn hex(bytes: &[u8; POOL_ID_BYTES]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(POOL_ID_BYTES * 2);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// What produced a page: the arm, its released configuration, its tokenizer and the page layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ModelFingerprint(pub [u8; POOL_ID_BYTES]);

impl ModelFingerprint {
    /// Fingerprints a model from the arm's name and the released files' bytes.
    ///
    /// Each input is length-prefixed, so no split of the same bytes across the three fields
    /// gives the same fingerprint.
    #[must_use]
    pub fn of(arm_kind: &str, config_json: &[u8], tokenizer: &[u8]) -> Self {
        let mut hasher = blake3::Hasher::new_derive_key(FINGERPRINT_CONTEXT);
        for field in [arm_kind.as_bytes(), config_json, tokenizer] {
            hasher.update(&(field.len() as u64).to_le_bytes());
            hasher.update(field);
        }
        hasher.update(&KV_LAYOUT_VERSION.to_le_bytes());
        Self(truncate(&hasher.finalize()))
    }

    /// The fingerprint of one kind of thing this model keeps in a pool: a section of its own
    /// for each `label` and `detail`. A consumer that stores more than one page shape for a
    /// model derives a section for each, so no shape is read as another.
    #[must_use]
    pub fn derive(&self, label: &str, detail: &[u8]) -> Self {
        let mut hasher = blake3::Hasher::new_derive_key(DERIVED_CONTEXT);
        hasher.update(&self.0);
        for field in [label.as_bytes(), detail] {
            hasher.update(&(field.len() as u64).to_le_bytes());
            hasher.update(field);
        }
        Self(truncate(&hasher.finalize()))
    }

    /// Lower-case hex, which is also the pool's section directory name.
    #[must_use]
    pub fn to_hex(&self) -> String {
        hex(&self.0)
    }

    /// Parses the 32-digit hex form.
    #[must_use]
    pub fn from_hex(text: &str) -> Option<Self> {
        if text.len() != POOL_ID_BYTES * 2 || !text.is_ascii() {
            return None;
        }
        let mut out = [0u8; POOL_ID_BYTES];
        for (index, byte) in out.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&text[index * 2..index * 2 + 2], 16).ok()?;
        }
        Some(Self(out))
    }
}

/// The pool's name for one page: a hash of the fingerprint and of every token up to its end.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PageUid(pub [u8; POOL_ID_BYTES]);

impl PageUid {
    /// The uid before the first page of any prompt.
    pub const ROOT: Self = Self([0u8; POOL_ID_BYTES]);

    /// Lower-case hex, for diagnostics.
    #[must_use]
    pub fn to_hex(&self) -> String {
        hex(&self.0)
    }
}

/// Hash of one page's bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PageDigest(pub [u8; POOL_ID_BYTES]);

impl PageDigest {
    /// Digests a page payload.
    #[must_use]
    pub fn of(payload: &[u8]) -> Self {
        let mut hasher = blake3::Hasher::new_derive_key(DIGEST_CONTEXT);
        hasher.update(payload);
        Self(truncate(&hasher.finalize()))
    }
}

/// Walks a prompt page by page, giving each page its chained uid.
#[derive(Debug, Clone, Copy)]
pub struct UidChain {
    fingerprint: ModelFingerprint,
    previous: PageUid,
}

impl UidChain {
    /// Starts a chain at the beginning of a prompt.
    #[must_use]
    pub const fn new(fingerprint: ModelFingerprint) -> Self {
        Self {
            fingerprint,
            previous: PageUid::ROOT,
        }
    }

    /// Continues a chain after a page whose uid is already known.
    #[must_use]
    pub const fn after(fingerprint: ModelFingerprint, previous: PageUid) -> Self {
        Self {
            fingerprint,
            previous,
        }
    }

    /// The uid of the page most recently chained, [PageUid::ROOT] before the first.
    #[must_use]
    pub const fn previous(&self) -> PageUid {
        self.previous
    }

    /// Chains one whole page of token ids and returns its uid.
    ///
    /// # Panics
    /// Panics when the block is not exactly one page long: a short block has no page, so it has
    /// no uid either.
    pub fn push(&mut self, block: &[u32]) -> PageUid {
        assert_eq!(
            block.len(),
            KV_PAGE_TOKENS,
            "a page uid covers exactly one page of tokens"
        );
        let mut hasher = blake3::Hasher::new_derive_key(UID_CONTEXT);
        hasher.update(&self.fingerprint.0);
        hasher.update(&self.previous.0);
        let mut bytes = [0u8; KV_PAGE_TOKENS * 4];
        for (chunk, token) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(block) {
            chunk.copy_from_slice(&token.to_le_bytes());
        }
        hasher.update(&bytes);
        self.previous = PageUid(truncate(&hasher.finalize()));
        self.previous
    }
}

/// The uids of every whole page of a prompt, in order. A trailing partial page has none.
#[must_use]
pub fn chain_uids(fingerprint: ModelFingerprint, tokens: &[u32]) -> Vec<PageUid> {
    let mut chain = UidChain::new(fingerprint);
    tokens
        .as_chunks::<KV_PAGE_TOKENS>()
        .0
        .iter()
        .map(|block| chain.push(block))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(count: usize, seed: u32) -> Vec<u32> {
        (0..count as u32)
            .map(|index| index.wrapping_mul(2_654_435_761).wrapping_add(seed))
            .collect()
    }

    #[test]
    fn a_fingerprint_separates_every_input_and_survives_hex() {
        let base = ModelFingerprint::of("deepseek-v41", b"{\"a\":1}", b"tok");
        assert_eq!(
            base,
            ModelFingerprint::of("deepseek-v41", b"{\"a\":1}", b"tok")
        );
        assert_ne!(base, ModelFingerprint::of("glm53", b"{\"a\":1}", b"tok"));
        assert_ne!(
            base,
            ModelFingerprint::of("deepseek-v41", b"{\"a\":2}", b"tok")
        );
        assert_ne!(
            base,
            ModelFingerprint::of("deepseek-v41", b"{\"a\":1}", b"tok2")
        );
        // The same bytes split differently across the fields are a different model.
        assert_ne!(
            ModelFingerprint::of("ab", b"c", b""),
            ModelFingerprint::of("a", b"bc", b"")
        );
        assert_eq!(ModelFingerprint::from_hex(&base.to_hex()), Some(base));
        assert_eq!(ModelFingerprint::from_hex("zz"), None);
    }

    #[test]
    fn a_uid_names_the_whole_prefix_and_the_model() {
        let fp = ModelFingerprint::of("a", b"c", b"t");
        let other = ModelFingerprint::of("b", b"c", b"t");
        let prompt = tokens(KV_PAGE_TOKENS * 3 + 5, 7);
        let uids = chain_uids(fp, &prompt);
        assert_eq!(uids.len(), 3, "the partial page has no uid");
        // A shared prefix shares its uids; the first differing page changes every uid after it.
        let mut changed = prompt.clone();
        changed[KV_PAGE_TOKENS] ^= 1;
        let changed_uids = chain_uids(fp, &changed);
        assert_eq!(uids[0], changed_uids[0]);
        assert_ne!(uids[1], changed_uids[1]);
        assert_ne!(uids[2], changed_uids[2]);
        // The same tokens under another model are different pages.
        assert_ne!(uids[0], chain_uids(other, &prompt)[0]);
        // The same block at another depth is a different page.
        let repeated = [&prompt[..KV_PAGE_TOKENS], &prompt[..KV_PAGE_TOKENS]].concat();
        let repeated_uids = chain_uids(fp, &repeated);
        assert_ne!(repeated_uids[0], repeated_uids[1]);
        // A chain resumed after a known uid continues as the unbroken one does.
        let mut resumed = UidChain::after(fp, uids[1]);
        assert_eq!(
            resumed.push(&prompt[KV_PAGE_TOKENS * 2..KV_PAGE_TOKENS * 3]),
            uids[2]
        );
    }

    #[test]
    fn a_digest_follows_the_payload() {
        let a = vec![3u8; 100];
        let mut b = a.clone();
        b[99] ^= 1;
        assert_eq!(PageDigest::of(&a), PageDigest::of(&a));
        assert_ne!(PageDigest::of(&a), PageDigest::of(&b));
    }
}
