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

//! The pool's wire protocol: one fixed header, one body, request and response alike.
//!
//! Every integer is little-endian. A frame is a 32-byte header followed by `body_len` bytes:
//!
//! ```text
//! offset  size  field
//!      0     4  magic, "KVP1"
//!      4     1  operation ([Op])
//!      5     1  status ([Status]; zero in a request)
//!      6     2  reserved, zero
//!      8     4  request id, echoed in the response
//!     12     4  body length in bytes, at most MAX_BODY_BYTES
//!     16    16  model fingerprint
//! ```
//!
//! Bodies, with `P` the section's page size and every uid and digest 16 bytes:
//!
//! | operation | request body | response body |
//! | :--- | :--- | :--- |
//! | [Op::Challenge] | the consumer's 32-byte nonce | the pool's 32-byte nonce, then one byte: 1 when the pool asks for a secret |
//! | [Op::Hello] | [Hello], then a 32-byte proof | [HelloReply], then a 32-byte proof; or the section's [Hello] under [Status::GeometryMismatch] |
//! | [Op::Probe] | n uids | n bytes: 0 absent, else the [PoolTier] holding the page |
//! | [Op::Get] | n uids | per uid: one byte as for a probe, then digest and `P` payload bytes when it is not 0 |
//! | [Op::Put] | one byte, the [PoolTier] asked for, then n times uid, digest, `P` payload bytes | n bytes, each a [PutStatus] |
//! | [Op::Delete] | n uids | u32, the pages removed |
//! | [Op::Stat] | empty | [PoolStat] |
//! | [Op::Sync] | empty | empty |
//! | [Op::Prepare] | u64, bytes of the section to have in the RAM tier | u64, the pages moved up |
//!
//! A connection opens with [Op::Challenge] and then [Op::Hello], which names the section (the
//! fingerprint) and its geometry and proves the shared secret (see [super::auth]; the proofs
//! are zero when the pool asks for none). Every later frame on the connection must carry the
//! same fingerprint.

use std::io::{self, Read, Write};

use super::uid::{ModelFingerprint, POOL_ID_BYTES};

/// First four bytes of every frame.
pub const MAGIC: [u8; 4] = *b"KVP1";

/// Version of this protocol, exchanged in [Op::Hello].
pub const PROTOCOL_VERSION: u32 = 2;

/// Bytes in a frame header.
pub const HEADER_BYTES: usize = 32;

/// Largest body either side accepts. A frame announcing more is refused before it is read.
pub const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

/// Most uids one [Op::Probe] or [Op::Delete] frame carries.
pub const MAX_PROBE_UIDS: usize = 65_536;

/// Most pages one [Op::Get] or [Op::Put] frame carries, whatever the page size.
pub const MAX_BATCH_PAGES: usize = 256;

/// Pages of a given size one [Op::Get] or [Op::Put] frame may carry.
#[must_use]
pub fn batch_pages(page_bytes: usize) -> usize {
    let per_page = page_bytes + 2 * POOL_ID_BYTES + 1;
    // One byte of the body is the put's tier.
    ((MAX_BODY_BYTES - 1) / per_page).clamp(1, MAX_BATCH_PAGES)
}

/// What a frame asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Op {
    /// Opens a section and agrees its geometry.
    Hello = 1,
    /// Asks which of a list of pages the pool holds.
    Probe = 2,
    /// Reads pages.
    Get = 3,
    /// Stores pages.
    Put = 4,
    /// Removes pages.
    Delete = 5,
    /// Reads the pool's counters.
    Stat = 6,
    /// Returns once everything acknowledged so far is on stable storage.
    Sync = 7,
    /// Exchanges nonces before the hello.
    Challenge = 8,
    /// Moves the section's most recently used disk pages up into the RAM tier.
    Prepare = 9,
}

impl Op {
    /// Parses the wire byte.
    #[must_use]
    pub const fn from_wire(byte: u8) -> Option<Self> {
        Some(match byte {
            1 => Self::Hello,
            2 => Self::Probe,
            3 => Self::Get,
            4 => Self::Put,
            5 => Self::Delete,
            6 => Self::Stat,
            7 => Self::Sync,
            8 => Self::Challenge,
            9 => Self::Prepare,
            _ => return None,
        })
    }
}

/// How a request ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Status {
    /// The request was carried out; the body is the operation's reply.
    Ok = 0,
    /// The section exists with another page size or layout version.
    GeometryMismatch = 1,
    /// The frame was malformed or out of order; the body is a message.
    BadRequest = 2,
    /// The peer speaks another protocol version; the body is a message.
    Unsupported = 3,
    /// The pool failed on its own side; the body is a message.
    Internal = 4,
    /// The consumer did not prove the pool's secret; the body is a message.
    Unauthorized = 5,
}

impl Status {
    /// Parses the wire byte.
    #[must_use]
    pub const fn from_wire(byte: u8) -> Option<Self> {
        Some(match byte {
            0 => Self::Ok,
            1 => Self::GeometryMismatch,
            2 => Self::BadRequest,
            3 => Self::Unsupported,
            4 => Self::Internal,
            5 => Self::Unauthorized,
            _ => return None,
        })
    }
}

/// One of the pool's two tiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PoolTier {
    /// Slab files on the pool's disk. Survives the pool's restarts.
    Disk = 1,
    /// The pool's memory. Faster to read, and lost when the pool stops without warning; the
    /// pool moves its least recently used pages down to disk when the tier is full.
    Ram = 2,
}

impl PoolTier {
    /// Parses the wire byte.
    #[must_use]
    pub const fn from_wire(byte: u8) -> Option<Self> {
        Some(match byte {
            1 => Self::Disk,
            2 => Self::Ram,
            _ => return None,
        })
    }
}

/// What became of one page of an [Op::Put].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PutStatus {
    /// The pool took the page.
    Stored = 0,
    /// The pool already held this uid; nothing was written.
    Exists = 1,
    /// The pool is full and had nothing it could evict.
    Full = 2,
    /// The payload did not match the digest sent with it; nothing was admitted.
    DigestMismatch = 3,
}

impl PutStatus {
    /// Parses the wire byte.
    #[must_use]
    pub const fn from_wire(byte: u8) -> Option<Self> {
        Some(match byte {
            0 => Self::Stored,
            1 => Self::Exists,
            2 => Self::Full,
            3 => Self::DigestMismatch,
            _ => return None,
        })
    }
}

/// A frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHeader {
    /// The operation.
    pub op: Op,
    /// The outcome; [Status::Ok] in a request.
    pub status: Status,
    /// Chosen by the requester and echoed back.
    pub request_id: u32,
    /// Bytes of body that follow.
    pub body_len: u32,
    /// The section the frame is about.
    pub fingerprint: ModelFingerprint,
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

impl FrameHeader {
    /// Encodes the header.
    #[must_use]
    pub fn encode(&self) -> [u8; HEADER_BYTES] {
        let mut out = [0u8; HEADER_BYTES];
        out[..4].copy_from_slice(&MAGIC);
        out[4] = self.op as u8;
        out[5] = self.status as u8;
        out[8..12].copy_from_slice(&self.request_id.to_le_bytes());
        out[12..16].copy_from_slice(&self.body_len.to_le_bytes());
        out[16..32].copy_from_slice(&self.fingerprint.0);
        out
    }

    /// Decodes a header, refusing anything that is not a frame of this protocol.
    ///
    /// # Errors
    /// Returns `InvalidData` for a wrong magic, an unknown operation or status, a nonzero
    /// reserved field, or a body longer than [MAX_BODY_BYTES].
    pub fn decode(bytes: &[u8; HEADER_BYTES]) -> io::Result<Self> {
        if bytes[..4] != MAGIC {
            return Err(invalid("not a kv pool frame: wrong magic"));
        }
        let op = Op::from_wire(bytes[4])
            .ok_or_else(|| invalid(format!("unknown kv pool operation {}", bytes[4])))?;
        let status = Status::from_wire(bytes[5])
            .ok_or_else(|| invalid(format!("unknown kv pool status {}", bytes[5])))?;
        if bytes[6] != 0 || bytes[7] != 0 {
            return Err(invalid("kv pool frame has a nonzero reserved field"));
        }
        let request_id = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let body_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        if body_len as usize > MAX_BODY_BYTES {
            return Err(invalid(format!(
                "kv pool frame announces a {body_len}-byte body, over the {MAX_BODY_BYTES}-byte limit"
            )));
        }
        let mut fingerprint = [0u8; POOL_ID_BYTES];
        fingerprint.copy_from_slice(&bytes[16..32]);
        Ok(Self {
            op,
            status,
            request_id,
            body_len,
            fingerprint: ModelFingerprint(fingerprint),
        })
    }
}

/// Writes one frame. The body may be given in pieces, which are sent in order.
///
/// # Errors
/// Returns `InvalidInput` when the pieces add up to more than [MAX_BODY_BYTES], and any error
/// from the writer.
pub fn write_frame<W: Write>(
    writer: &mut W,
    op: Op,
    status: Status,
    request_id: u32,
    fingerprint: ModelFingerprint,
    body: &[&[u8]],
) -> io::Result<()> {
    let length: usize = body.iter().map(|piece| piece.len()).sum();
    if length > MAX_BODY_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("kv pool body of {length} bytes is over the {MAX_BODY_BYTES}-byte limit"),
        ));
    }
    let header = FrameHeader {
        op,
        status,
        request_id,
        body_len: length as u32,
        fingerprint,
    };
    writer.write_all(&header.encode())?;
    for piece in body {
        writer.write_all(piece)?;
    }
    writer.flush()
}

/// Reads one frame.
///
/// # Errors
/// Returns the reader's error (`UnexpectedEof` when the peer closed between frames is reported
/// as such), or `InvalidData` from [FrameHeader::decode].
pub fn read_frame<R: Read>(reader: &mut R) -> io::Result<(FrameHeader, Vec<u8>)> {
    let mut header = [0u8; HEADER_BYTES];
    reader.read_exact(&mut header)?;
    let header = FrameHeader::decode(&header)?;
    let mut body = vec![0u8; header.body_len as usize];
    reader.read_exact(&mut body)?;
    Ok((header, body))
}

fn take_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn take_u64(bytes: &[u8], at: usize) -> u64 {
    let mut raw = [0u8; 8];
    raw.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(raw)
}

/// The body of an [Op::Hello] request: what the consumer believes about the section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hello {
    /// [PROTOCOL_VERSION] of the sender.
    pub protocol_version: u32,
    /// The consumer's [KV_LAYOUT_VERSION](super::uid::KV_LAYOUT_VERSION).
    pub layout_version: u32,
    /// Bytes in one page.
    pub page_bytes: u32,
}

impl Hello {
    /// Encoded length.
    pub const BYTES: usize = 16;

    /// Encodes the body.
    #[must_use]
    pub fn encode(&self) -> [u8; Self::BYTES] {
        let mut out = [0u8; Self::BYTES];
        out[..4].copy_from_slice(&self.protocol_version.to_le_bytes());
        out[4..8].copy_from_slice(&self.layout_version.to_le_bytes());
        out[8..12].copy_from_slice(&self.page_bytes.to_le_bytes());
        out
    }

    /// Decodes the body.
    ///
    /// # Errors
    /// Returns `InvalidData` when the body has the wrong length.
    pub fn decode(bytes: &[u8]) -> io::Result<Self> {
        if bytes.len() != Self::BYTES {
            return Err(invalid("kv pool hello has the wrong length"));
        }
        Ok(Self {
            protocol_version: take_u32(bytes, 0),
            layout_version: take_u32(bytes, 4),
            page_bytes: take_u32(bytes, 8),
        })
    }
}

/// The body of a successful [Op::Hello] response: what the pool holds for the section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HelloReply {
    /// [PROTOCOL_VERSION] of the pool.
    pub protocol_version: u32,
    /// Bytes in one page of the section, as the pool recorded it.
    pub page_bytes: u32,
    /// Pages the section holds.
    pub section_pages: u64,
    /// Pages the whole pool holds, across sections.
    pub pool_pages: u64,
    /// Bytes the pool's disk tier may use, across sections.
    pub capacity_bytes: u64,
    /// Bytes the pool's RAM tier may use, across sections; zero when it has none.
    pub ram_capacity_bytes: u64,
}

impl HelloReply {
    /// Encoded length.
    pub const BYTES: usize = 40;

    /// Encodes the body.
    #[must_use]
    pub fn encode(&self) -> [u8; Self::BYTES] {
        let mut out = [0u8; Self::BYTES];
        out[..4].copy_from_slice(&self.protocol_version.to_le_bytes());
        out[4..8].copy_from_slice(&self.page_bytes.to_le_bytes());
        out[8..16].copy_from_slice(&self.section_pages.to_le_bytes());
        out[16..24].copy_from_slice(&self.pool_pages.to_le_bytes());
        out[24..32].copy_from_slice(&self.capacity_bytes.to_le_bytes());
        out[32..40].copy_from_slice(&self.ram_capacity_bytes.to_le_bytes());
        out
    }

    /// Decodes the body.
    ///
    /// # Errors
    /// Returns `InvalidData` when the body has the wrong length.
    pub fn decode(bytes: &[u8]) -> io::Result<Self> {
        if bytes.len() != Self::BYTES {
            return Err(invalid("kv pool hello reply has the wrong length"));
        }
        Ok(Self {
            protocol_version: take_u32(bytes, 0),
            page_bytes: take_u32(bytes, 4),
            section_pages: take_u64(bytes, 8),
            pool_pages: take_u64(bytes, 16),
            capacity_bytes: take_u64(bytes, 24),
            ram_capacity_bytes: take_u64(bytes, 32),
        })
    }
}

/// The body of an [Op::Stat] response: the pool's counters since it started.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub struct PoolStat {
    /// Pages the connection's section holds, in either tier.
    pub section_pages: u64,
    /// Pages the whole pool holds, in either tier.
    pub pool_pages: u64,
    /// Bytes the pool's disk tier may use.
    pub capacity_bytes: u64,
    /// Bytes of the disk tier's budget its pages take.
    pub used_bytes: u64,
    /// Pages written.
    pub puts: u64,
    /// Puts answered [PutStatus::Exists].
    pub put_dedups: u64,
    /// Puts answered [PutStatus::Full] or [PutStatus::DigestMismatch].
    pub put_refusals: u64,
    /// Pages asked for.
    pub gets: u64,
    /// Pages served.
    pub get_hits: u64,
    /// Pages whose stored bytes no longer matched their digest; each was removed.
    pub digest_mismatches: u64,
    /// Pages evicted to make room.
    pub evictions: u64,
    /// Pages removed by request.
    pub deletes: u64,
    /// Bytes the pool's RAM tier may use; zero when it has none.
    pub ram_capacity_bytes: u64,
    /// Bytes of page payload in the RAM tier.
    pub ram_used_bytes: u64,
    /// Pages served from the RAM tier.
    pub ram_hits: u64,
    /// Pages moved from the RAM tier down to disk to make room.
    pub demotions: u64,
}

impl PoolStat {
    /// Encoded length.
    pub const BYTES: usize = 16 * 8;

    fn fields(&self) -> [u64; 16] {
        [
            self.section_pages,
            self.pool_pages,
            self.capacity_bytes,
            self.used_bytes,
            self.puts,
            self.put_dedups,
            self.put_refusals,
            self.gets,
            self.get_hits,
            self.digest_mismatches,
            self.evictions,
            self.deletes,
            self.ram_capacity_bytes,
            self.ram_used_bytes,
            self.ram_hits,
            self.demotions,
        ]
    }

    /// Encodes the body.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        self.fields()
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    /// Decodes the body.
    ///
    /// # Errors
    /// Returns `InvalidData` when the body has the wrong length.
    pub fn decode(bytes: &[u8]) -> io::Result<Self> {
        if bytes.len() != Self::BYTES {
            return Err(invalid("kv pool stat has the wrong length"));
        }
        let at = |index: usize| take_u64(bytes, index * 8);
        Ok(Self {
            section_pages: at(0),
            pool_pages: at(1),
            capacity_bytes: at(2),
            used_bytes: at(3),
            puts: at(4),
            put_dedups: at(5),
            put_refusals: at(6),
            gets: at(7),
            get_hits: at(8),
            digest_mismatches: at(9),
            evictions: at(10),
            deletes: at(11),
            ram_capacity_bytes: at(12),
            ram_used_bytes: at(13),
            ram_hits: at(14),
            demotions: at(15),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_survives_the_wire_and_a_foreign_one_is_refused() {
        let fingerprint = ModelFingerprint([7u8; POOL_ID_BYTES]);
        let mut wire = Vec::new();
        write_frame(
            &mut wire,
            Op::Put,
            Status::Ok,
            41,
            fingerprint,
            &[b"ab", b"cde"],
        )
        .unwrap();
        assert_eq!(wire.len(), HEADER_BYTES + 5);
        let (header, body) = read_frame(&mut wire.as_slice()).unwrap();
        assert_eq!(header.op, Op::Put);
        assert_eq!(header.request_id, 41);
        assert_eq!(header.fingerprint, fingerprint);
        assert_eq!(body, b"abcde");

        let mut foreign = wire.clone();
        foreign[0] = b'X';
        assert!(read_frame(&mut foreign.as_slice()).is_err());
        let mut unknown = wire.clone();
        unknown[4] = 99;
        assert!(read_frame(&mut unknown.as_slice()).is_err());
        // A header announcing more than the limit is refused before any body is read.
        let mut huge = wire;
        huge[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(read_frame(&mut huge.as_slice()).is_err());
    }

    #[test]
    fn the_fixed_bodies_round_trip() {
        let hello = Hello {
            protocol_version: PROTOCOL_VERSION,
            layout_version: 3,
            page_bytes: 56_960,
        };
        assert_eq!(Hello::decode(&hello.encode()).unwrap(), hello);
        let reply = HelloReply {
            protocol_version: PROTOCOL_VERSION,
            page_bytes: 56_960,
            section_pages: 5,
            pool_pages: 9,
            capacity_bytes: 1 << 39,
            ram_capacity_bytes: 20 << 30,
        };
        assert_eq!(HelloReply::decode(&reply.encode()).unwrap(), reply);
        let stat = PoolStat {
            section_pages: 1,
            pool_pages: 2,
            capacity_bytes: 3,
            used_bytes: 4,
            puts: 5,
            put_dedups: 6,
            put_refusals: 7,
            gets: 8,
            get_hits: 9,
            digest_mismatches: 10,
            evictions: 11,
            deletes: 12,
            ram_capacity_bytes: 13,
            ram_used_bytes: 14,
            ram_hits: 15,
            demotions: 16,
        };
        assert_eq!(PoolStat::decode(&stat.encode()).unwrap(), stat);
        assert!(Hello::decode(&[0u8; 3]).is_err());
    }

    #[test]
    fn a_batch_fits_one_frame_at_any_page_size() {
        assert_eq!(batch_pages(56_960), MAX_BATCH_PAGES);
        assert_eq!(batch_pages(MAX_BODY_BYTES), 1);
        let pages = batch_pages(1 << 20);
        // One byte of the body names the tier.
        assert!(pages * ((1 << 20) + 33) < MAX_BODY_BYTES);
        assert_eq!(PoolTier::from_wire(0), None);
        assert_eq!(PoolTier::from_wire(1), Some(PoolTier::Disk));
        assert_eq!(PoolTier::from_wire(2), Some(PoolTier::Ram));
        assert_eq!(PoolTier::from_wire(3), None);
    }
}
