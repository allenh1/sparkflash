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

//! API tokens: how one is made, what is kept of it, and how a presented one is recognised.
//!
//! A token is `sf_` and 43 random characters, about 256 bits. That much randomness cannot be
//! guessed, so the console keeps a plain SHA-256 of it and nothing slower: a stolen database
//! gives no way back to a token, and checking one costs a hash and an index lookup.

use rand::{Rng, rngs::OsRng};
use sha2::{Digest, Sha256};

/// What every token starts with, so one is recognisable in a log or a secret scanner.
pub const LEAD: &str = "sf_";
/// Random characters after the lead.
pub const RANDOM_CHARS: usize = 43;
/// Characters of a token the console keeps to show in lists: the lead and seven more.
pub const SHOWN_CHARS: usize = 10;

const ALPHABET: &[u8; 62] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// Makes a new token from the operating system's randomness.
#[must_use]
pub fn mint() -> String {
    let mut token = String::with_capacity(LEAD.len() + RANDOM_CHARS);
    token.push_str(LEAD);
    for _ in 0..RANDOM_CHARS {
        token.push(char::from(ALPHABET[OsRng.gen_range(0..ALPHABET.len())]));
    }
    token
}

/// The SHA-256 the database keeps in place of the token.
#[must_use]
pub fn digest(token: &str) -> [u8; 32] {
    Sha256::digest(token.as_bytes()).into()
}

/// The start of a token, kept to tell tokens apart in a list.
#[must_use]
pub fn shown(token: &str) -> String {
    token.chars().take(SHOWN_CHARS).collect()
}

/// Whether text has a token's shape. A presented value that does not is refused without a
/// database lookup.
#[must_use]
pub fn well_formed(token: &str) -> bool {
    token.strip_prefix(LEAD).is_some_and(|random| {
        random.len() == RANDOM_CHARS && random.bytes().all(|byte| byte.is_ascii_alphanumeric())
    })
}

/// A random value for a browser session's cookie, of a token's strength and without its lead.
#[must_use]
pub fn session_value() -> String {
    (0..RANDOM_CHARS)
        .map(|_| char::from(ALPHABET[OsRng.gen_range(0..ALPHABET.len())]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_minted_token_is_well_formed_and_differs_from_the_next() {
        let (first, second) = (mint(), mint());
        assert!(well_formed(&first), "{first}");
        assert_ne!(first, second);
        assert_eq!(shown(&first).len(), SHOWN_CHARS);
        assert!(first.starts_with(&shown(&first)));
    }

    #[test]
    fn other_text_is_not_a_token() {
        for text in [
            "",
            "sf_",
            "sk-abc",
            &format!("sf_{}", "a".repeat(42)),
            &format!("sf_{}!", "a".repeat(42)),
        ] {
            assert!(!well_formed(text), "{text:?}");
        }
    }

    #[test]
    fn the_digest_is_the_tokens_sha256() {
        assert_eq!(digest("sf_x"), digest("sf_x"));
        assert_ne!(digest("sf_x"), digest("sf_y"));
    }
}
