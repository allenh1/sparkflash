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

//! Who may use a pool: a shared secret, proven by both sides when a connection opens.
//!
//! A pool cannot check that a page's bytes belong to the uid they were stored under: the uid
//! names a prompt prefix, and the pool never sees tokens. So whoever can store pages can plant
//! a page a model will then attend over, and whoever can read them holds a prompt's cached
//! state. A pool that listens beyond its own machine therefore asks for a secret.
//!
//! The secret is never sent. A connection opens with an exchange of nonces ([Op::Challenge]),
//! and the hello that follows carries a proof: a BLAKE3 keyed hash, under a key derived from
//! the secret, of both nonces, the section's fingerprint and the hello itself. The pool
//! answers with a proof of its own over the same nonces, so a consumer also knows it is
//! talking to a pool that holds the secret and not to something that merely answers on the
//! port.
//!
//! What this does not do: the frames after the hello are neither encrypted nor authenticated.
//! Something that can alter traffic between the two machines can still read or replace pages.
//! The secret keeps out everything that can only connect.
//!
//! [Op::Challenge]: super::wire::Op::Challenge

use std::fs;
use std::io::{self, Read};
use std::path::Path;

use super::uid::ModelFingerprint;

/// Bytes in a nonce and in a proof.
pub const AUTH_BYTES: usize = 32;

/// Fewest bytes a secret may have.
pub const MIN_SECRET_BYTES: usize = 16;

const KEY_CONTEXT: &str = "sparkflash kv pool 2026-12 connection secret v1";
const CLIENT_LABEL: &[u8] = b"consumer";
const SERVER_LABEL: &[u8] = b"pool";

/// A connection key derived from the shared secret. It does not print.
#[derive(Clone, PartialEq, Eq)]
pub struct AuthKey([u8; 32]);

impl std::fmt::Debug for AuthKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AuthKey(..)")
    }
}

impl AuthKey {
    /// Derives the key from a secret.
    ///
    /// # Errors
    /// Returns `InvalidInput` for a secret shorter than [MIN_SECRET_BYTES].
    pub fn from_secret(secret: &[u8]) -> io::Result<Self> {
        if secret.len() < MIN_SECRET_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("a pool secret is at least {MIN_SECRET_BYTES} bytes"),
            ));
        }
        Ok(Self(blake3::derive_key(KEY_CONTEXT, secret)))
    }

    /// Reads the secret from a file: its bytes, without surrounding whitespace.
    ///
    /// # Errors
    /// Returns the file's error, `PermissionDenied` when the file can be read by anyone but
    /// its owner, and `InvalidInput` for a secret shorter than [MIN_SECRET_BYTES].
    pub fn from_file(path: &Path) -> io::Result<Self> {
        let describe =
            |error: io::Error| io::Error::new(error.kind(), format!("{}: {error}", path.display()));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(path).map_err(describe)?.permissions().mode();
            if mode & 0o077 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!(
                        "{} is readable by others (mode {:o}); a pool secret is its owner's \
                         alone (chmod 600)",
                        path.display(),
                        mode & 0o777
                    ),
                ));
            }
        }
        let raw = fs::read(path).map_err(describe)?;
        Self::from_secret(raw.trim_ascii()).map_err(describe)
    }

    fn proof(
        &self,
        label: &[u8],
        client_nonce: &[u8; AUTH_BYTES],
        server_nonce: &[u8; AUTH_BYTES],
        fingerprint: ModelFingerprint,
        hello: &[u8],
    ) -> [u8; AUTH_BYTES] {
        let mut hasher = blake3::Hasher::new_keyed(&self.0);
        hasher.update(&(label.len() as u64).to_le_bytes());
        hasher.update(label);
        hasher.update(client_nonce);
        hasher.update(server_nonce);
        hasher.update(&fingerprint.0);
        hasher.update(&(hello.len() as u64).to_le_bytes());
        hasher.update(hello);
        *hasher.finalize().as_bytes()
    }

    /// What a consumer sends with its hello.
    #[must_use]
    pub fn client_proof(
        &self,
        client_nonce: &[u8; AUTH_BYTES],
        server_nonce: &[u8; AUTH_BYTES],
        fingerprint: ModelFingerprint,
        hello: &[u8],
    ) -> [u8; AUTH_BYTES] {
        self.proof(CLIENT_LABEL, client_nonce, server_nonce, fingerprint, hello)
    }

    /// What a pool sends with its answer to the hello.
    #[must_use]
    pub fn server_proof(
        &self,
        client_nonce: &[u8; AUTH_BYTES],
        server_nonce: &[u8; AUTH_BYTES],
        fingerprint: ModelFingerprint,
        hello: &[u8],
    ) -> [u8; AUTH_BYTES] {
        self.proof(SERVER_LABEL, client_nonce, server_nonce, fingerprint, hello)
    }
}

/// Whether two proofs are the same, in time that does not depend on where they differ.
#[must_use]
pub fn proofs_match(left: &[u8; AUTH_BYTES], right: &[u8; AUTH_BYTES]) -> bool {
    blake3::Hash::from_bytes(*left) == blake3::Hash::from_bytes(*right)
}

/// A fresh nonce from the system's random source.
///
/// # Errors
/// Returns the error of reading `/dev/urandom`.
pub fn nonce() -> io::Result<[u8; AUTH_BYTES]> {
    let mut out = [0u8; AUTH_BYTES];
    fs::File::open("/dev/urandom")?.read_exact(&mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_proof_binds_the_secret_both_nonces_the_section_and_the_side() {
        let key = AuthKey::from_secret(b"sixteen bytes or more").unwrap();
        let other = AuthKey::from_secret(b"another sixteen bytes").unwrap();
        let (a, b) = ([1u8; AUTH_BYTES], [2u8; AUTH_BYTES]);
        let fingerprint = ModelFingerprint([7; 16]);
        let proof = key.client_proof(&a, &b, fingerprint, b"hello");
        assert!(proofs_match(
            &proof,
            &key.client_proof(&a, &b, fingerprint, b"hello")
        ));
        for different in [
            other.client_proof(&a, &b, fingerprint, b"hello"),
            key.client_proof(&b, &a, fingerprint, b"hello"),
            key.client_proof(&a, &b, ModelFingerprint([8; 16]), b"hello"),
            key.client_proof(&a, &b, fingerprint, b"hullo"),
            key.server_proof(&a, &b, fingerprint, b"hello"),
        ] {
            assert!(!proofs_match(&proof, &different));
        }
        assert!(AuthKey::from_secret(b"short").is_err());
        assert_eq!(format!("{key:?}"), "AuthKey(..)");
        assert_ne!(nonce().unwrap(), nonce().unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn a_secret_file_others_can_read_is_refused() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("secret");
        fs::write(&path, "  a secret of enough bytes\n").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        let refused = AuthKey::from_file(&path).unwrap_err();
        assert_eq!(refused.kind(), io::ErrorKind::PermissionDenied);
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(
            AuthKey::from_file(&path).unwrap(),
            AuthKey::from_secret(b"a secret of enough bytes").unwrap()
        );
    }
}
