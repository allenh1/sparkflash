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

//! The pool's storage: per-model sections, each with pages in memory and pages in slab files.
//!
//! ```text
//! <root>/sections/<fingerprint hex>/
//!     section.toml     page size, slot size, layout version and slots per slab, written once
//!     manifest.wal     64-byte records: which uid lives in which slot, with which digest
//!     slab-000000.dat  slots_per_slab slots, back to back
//!     slab-000001.dat  ...
//! ```
//!
//! # The two tiers
//!
//! The RAM tier is a map from uid to bytes, under one budget for the whole pool. It is what a
//! read is quickest from, and it holds what was used last: a spill lands there alone, and a
//! page stored on disk or read from it leaves a copy there. When it is over its budget the
//! pool's least recently used RAM pages, whichever model they belong to, are dropped from
//! memory, those the disk tier does not hold once they are written to it. A pool that is
//! stopped with a signal moves all of it down first; a pool that dies loses what was in RAM
//! alone, and that is a cache miss.
//!
//! The disk tier is slab files of fixed-size slots, admitted through a manifest. Its budget
//! counts the slots that hold pages. When a put needs a slot and the budget is spent, the
//! pool's least recently used disk page gives way, again whichever model it belongs to; a slot
//! freed in one section is handed back to the filesystem (a hole is punched in the slab file)
//! so another section's pages can use the space. A slot is the page rounded up to 4096 bytes,
//! which is what lets a hole give all of it back.
//!
//! # What the manifest promises
//!
//! A page is in the disk tier when the manifest says so *and* the bytes in its slot match the
//! digest in the record. The second half is checked on every read, before a byte is sent, and
//! a page that fails is removed and answered as a miss. That check is what everything below
//! rests on.
//!
//! By default ([Durability::Background]) a put is acknowledged once its payload and its record
//! are written, and a thread makes both durable about once a second. A crash of the machine
//! can therefore lose pages that were acknowledged. It cannot make the pool serve a wrong
//! page: a record whose payload never reached the disk fails the digest check, and a torn
//! record fails its own check, at which replay stops and cuts the manifest back. Killing the
//! daemon alone loses nothing that was written, since the kernel still holds it.
//!
//! Under [Durability::Strict] the payload is made durable, then the record, and only then is
//! the put acknowledged; an acknowledged page then survives a crash of the machine too.
//!
//! Replay does not read payloads (that is the size of the disk tier). A record whose slot lies
//! beyond the end of its slab file is refused at replay outright, since no payload can be
//! there.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use sparkflash_kv::pool::wire::{
    Hello, HelloReply, PROTOCOL_VERSION, PoolStat, PoolTier, PutStatus,
};
use sparkflash_kv::pool::{ModelFingerprint, POOL_ID_BYTES, PageDigest, PageUid};

/// Name of a section's manifest.
pub const WAL_FILE: &str = "manifest.wal";

/// Name of a section's geometry file.
pub const SECTION_FILE: &str = "section.toml";

/// Bytes in one manifest record.
pub const WAL_RECORD_BYTES: usize = 64;

/// Largest page a section may declare.
pub const MAX_PAGE_BYTES: u32 = 16 * 1024 * 1024;

/// Default size of one slab file.
pub const DEFAULT_SLAB_BYTES: u64 = 1 << 30;

/// What a slot's size is a multiple of: the block a filesystem can give back.
pub const SLOT_ALIGN: u64 = 4096;

/// When the pool makes what it acknowledged durable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Durability {
    /// Acknowledge once written; a thread syncs behind. A machine crash can lose the last
    /// moments of acknowledged pages.
    #[default]
    Background,
    /// Sync the payload, then the record, then acknowledge.
    Strict,
}

/// What a pool's storage is opened with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoreOptions {
    /// Bytes the disk tier's pages may take, across sections.
    pub disk_bytes: u64,
    /// Bytes the RAM tier's pages may take, across sections. Zero is a pool with no RAM tier.
    pub ram_bytes: u64,
    /// Size of one slab file.
    pub slab_bytes: u64,
    /// When acknowledged pages become durable.
    pub durability: Durability,
}

/// Gives a byte range of a file back to the filesystem. False when it could not.
fn punch_hole(file: &File, offset: u64, len: u64) -> bool {
    let (Ok(offset), Ok(len)) = (libc::off_t::try_from(offset), libc::off_t::try_from(len)) else {
        return false;
    };
    #[cfg(target_os = "linux")]
    {
        // SAFETY: the descriptor is open for the life of `file`, and the call takes no pointers.
        let done = unsafe {
            libc::fallocate(
                file.as_raw_fd(),
                libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                offset,
                len,
            )
        };
        done == 0
    }
    #[cfg(target_os = "macos")]
    {
        let range = libc::fpunchhole_t {
            fp_flags: 0,
            reserved: 0,
            fp_offset: offset,
            fp_length: len,
        };
        // SAFETY: the descriptor is open for the life of `file`, and `range` outlives the call.
        let done = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_PUNCHHOLE, &raw const range) };
        done == 0
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = (file.as_raw_fd(), offset, len);
        false
    }
}

const WAL_MAGIC: [u8; 4] = *b"KVWL";
const WAL_CHECK_CONTEXT: &str = "sparkflash kv pool 2026-12 manifest record check v1";

/// What a manifest record says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WalKind {
    /// The uid now lives in the slot, with the digest.
    Admit = 1,
    /// The uid is gone and its slot is free.
    Remove = 2,
}

/// Encodes one manifest record.
///
/// ```text
/// offset  size  field
///      0     4  magic, "KVWL"
///      4     1  kind (1 admit, 2 remove)
///      5     3  zero
///      8     8  slot
///     16    16  uid
///     32    16  payload digest (zero in a remove)
///     48     8  zero
///     56     8  check: BLAKE3 of bytes 0..56 under the record's own context, first 8 bytes
/// ```
///
/// Public so the crash tests can write the records a crash would have left behind.
#[must_use]
pub fn encode_wal_record(
    kind: WalKind,
    slot: u64,
    uid: PageUid,
    digest: PageDigest,
) -> [u8; WAL_RECORD_BYTES] {
    let mut record = [0u8; WAL_RECORD_BYTES];
    record[..4].copy_from_slice(&WAL_MAGIC);
    record[4] = kind as u8;
    record[8..16].copy_from_slice(&slot.to_le_bytes());
    record[16..32].copy_from_slice(&uid.0);
    record[32..48].copy_from_slice(&digest.0);
    let check = wal_check(&record[..56]);
    record[56..].copy_from_slice(&check);
    record
}

fn wal_check(body: &[u8]) -> [u8; 8] {
    let mut hasher = blake3::Hasher::new_derive_key(WAL_CHECK_CONTEXT);
    hasher.update(body);
    let mut check = [0u8; 8];
    check.copy_from_slice(&hasher.finalize().as_bytes()[..8]);
    check
}

/// Decodes one manifest record, or None when it is not a whole, intact record.
fn decode_wal_record(record: &[u8]) -> Option<(WalKind, u64, PageUid, PageDigest)> {
    if record.len() != WAL_RECORD_BYTES
        || record[..4] != WAL_MAGIC
        || record[56..] != wal_check(&record[..56])
    {
        return None;
    }
    let kind = match record[4] {
        1 => WalKind::Admit,
        2 => WalKind::Remove,
        _ => return None,
    };
    let mut slot = [0u8; 8];
    slot.copy_from_slice(&record[8..16]);
    let mut uid = [0u8; POOL_ID_BYTES];
    uid.copy_from_slice(&record[16..32]);
    let mut digest = [0u8; POOL_ID_BYTES];
    digest.copy_from_slice(&record[32..48]);
    Some((
        kind,
        u64::from_le_bytes(slot),
        PageUid(uid),
        PageDigest(digest),
    ))
}

/// The directory of one section under a pool root.
#[must_use]
pub fn section_dir(root: &Path, fingerprint: ModelFingerprint) -> PathBuf {
    root.join("sections").join(fingerprint.to_hex())
}

/// The path of one slab file of a section.
#[must_use]
pub fn slab_path(section: &Path, index: u64) -> PathBuf {
    section.join(format!("slab-{index:06}.dat"))
}

/// Why the pool would not open a section.
#[derive(Debug, thiserror::Error)]
pub enum OpenError {
    /// The section exists under another geometry. Carries what the pool holds.
    #[error(
        "the section holds {}-byte pages at layout version {}",
        .0.page_bytes,
        .0.layout_version
    )]
    GeometryMismatch(Hello),
    /// The declared geometry is not one a section can have.
    #[error("{0}")]
    BadGeometry(String),
    /// The pool's own storage failed.
    #[error(transparent)]
    Io(#[from] io::Error),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct SectionMeta {
    page_bytes: u32,
    /// The page rounded up to [SLOT_ALIGN]: how far apart slots are in a slab file.
    slot_bytes: u64,
    layout_version: u32,
    slots_per_slab: u64,
}

/// A page in the RAM tier.
#[derive(Debug, Clone)]
struct RamEntry {
    digest: PageDigest,
    payload: Arc<[u8]>,
    stamp: u64,
}

#[derive(Debug, Clone, Copy)]
struct Entry {
    slot: u64,
    digest: PageDigest,
    stamp: u64,
}

struct Section {
    dir: PathBuf,
    meta: SectionMeta,
    slabs: Vec<Arc<File>>,
    wal: Arc<File>,
    /// Records in the manifest file, live or not.
    wal_records: u64,
    pages: HashMap<PageUid, Entry>,
    /// Recency stamp to uid, oldest first.
    lru: BTreeMap<u64, PageUid>,
    /// Slots below next_slot that hold no admitted page and are not reserved by a put in flight.
    free: Vec<u64>,
    /// One past the highest slot ever allocated.
    next_slot: u64,
    /// Slots a put in flight has taken and not yet admitted.
    reserved: u64,
    /// Pages in the RAM tier.
    ram: HashMap<PageUid, RamEntry>,
    /// Recency stamp to uid for the RAM tier, oldest first.
    ram_lru: BTreeMap<u64, PageUid>,
    /// Slab files written since they were last synced.
    dirty_slabs: Vec<Arc<File>>,
    /// The manifest holds records that are not on stable storage yet.
    wal_dirty: bool,
    /// The manifest could not be kept whole; the section takes no more writes until a restart.
    broken: bool,
    /// Held by a put from its first decision to its last record: one put at a time a section.
    put_gate: Arc<Mutex<()>>,
}

fn sync_dir(dir: &Path) -> io::Result<()> {
    File::open(dir)?.sync_all()
}

impl Section {
    fn page_bytes(&self) -> u64 {
        u64::from(self.meta.page_bytes)
    }

    fn slab_of(&self, slot: u64) -> (u64, u64) {
        (
            slot / self.meta.slots_per_slab,
            (slot % self.meta.slots_per_slab) * self.meta.slot_bytes,
        )
    }

    /// Bytes of the disk budget this section's pages and reservations take.
    fn disk_held_bytes(&self) -> u64 {
        (self.pages.len() as u64 + self.reserved) * self.meta.slot_bytes
    }

    /// Frees a slot whose page is gone: the filesystem gets the bytes back when it can.
    fn release_slot(&mut self, slot: u64) {
        let (index, offset) = self.slab_of(slot);
        if let Some(file) = self.slabs.get(index as usize) {
            // Best effort. Without the hole the slot is reused all the same; the space just
            // stays with this section until then.
            let _ = punch_hole(file, offset, self.meta.slot_bytes);
        }
        self.free.push(slot);
    }

    fn mark_dirty(&mut self, file: &Arc<File>) {
        if !self.dirty_slabs.iter().any(|held| Arc::ptr_eq(held, file)) {
            self.dirty_slabs.push(Arc::clone(file));
        }
    }

    fn touch_ram(&mut self, uid: PageUid, stamp: u64) {
        if let Some(entry) = self.ram.get_mut(&uid) {
            self.ram_lru.remove(&entry.stamp);
            entry.stamp = stamp;
            self.ram_lru.insert(stamp, uid);
        }
    }

    fn forget_ram(&mut self, uid: PageUid) -> Option<RamEntry> {
        let entry = self.ram.remove(&uid)?;
        self.ram_lru.remove(&entry.stamp);
        Some(entry)
    }

    /// Pages the section holds in either tier.
    fn held_pages(&self) -> u64 {
        let ram_only = self
            .ram
            .keys()
            .filter(|uid| !self.pages.contains_key(uid))
            .count();
        (self.pages.len() + ram_only) as u64
    }

    /// The slab file holding a slot, created when it does not exist yet.
    fn slab(&mut self, slot: u64) -> io::Result<(Arc<File>, u64)> {
        let (index, offset) = self.slab_of(slot);
        while self.slabs.len() as u64 <= index {
            let path = slab_path(&self.dir, self.slabs.len() as u64);
            let created = !path.exists();
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(&path)?;
            if created {
                sync_dir(&self.dir)?;
            }
            self.slabs.push(Arc::new(file));
        }
        Ok((Arc::clone(&self.slabs[index as usize]), offset))
    }

    fn refuse_broken(&self) -> io::Result<()> {
        if self.broken {
            return Err(io::Error::other(format!(
                "the manifest of {} failed earlier; the section takes no writes until kvpd \
                 is restarted",
                self.dir.display()
            )));
        }
        Ok(())
    }

    fn append(&mut self, records: &[[u8; WAL_RECORD_BYTES]]) -> io::Result<()> {
        self.refuse_broken()?;
        if records.is_empty() {
            return Ok(());
        }
        let bytes: Vec<u8> = records.iter().flatten().copied().collect();
        // One write for the batch: a crash can still tear it, and replay stops at the tear.
        if let Err(error) = (&*self.wal).write_all(&bytes) {
            // A write that stopped part way would leave every later record off the record
            // boundary, and replay would stop at it. Cut the manifest back to its last whole
            // record; if even that fails, the section stops taking writes.
            if self
                .wal
                .set_len(self.wal_records * WAL_RECORD_BYTES as u64)
                .is_err()
            {
                self.broken = true;
            }
            return Err(error);
        }
        self.wal_records += records.len() as u64;
        self.wal_dirty = true;
        Ok(())
    }

    /// Puts every record appended so far on stable storage.
    fn sync_wal(&mut self) -> io::Result<()> {
        self.refuse_broken()?;
        if self.wal_dirty {
            if let Err(error) = self.wal.sync_data() {
                // After a failed sync nothing is known about what reached the disk.
                self.broken = true;
                return Err(error);
            }
            self.wal_dirty = false;
        }
        Ok(())
    }

    fn touch(&mut self, uid: PageUid, stamp: u64) {
        if let Some(entry) = self.pages.get_mut(&uid) {
            self.lru.remove(&entry.stamp);
            entry.stamp = stamp;
            self.lru.insert(stamp, uid);
        }
    }

    fn forget(&mut self, uid: PageUid) -> Option<Entry> {
        let entry = self.pages.remove(&uid)?;
        self.lru.remove(&entry.stamp);
        Some(entry)
    }

    /// Rewrites the manifest as one admit per live page, when most of it is history.
    fn compact_if_stale(&mut self) -> io::Result<()> {
        let live = self.pages.len() as u64;
        if self.wal_records <= live * 2 + 4096 {
            return Ok(());
        }
        let path = self.dir.join(WAL_FILE);
        let staging = self.dir.join(format!("{WAL_FILE}.tmp"));
        self.refuse_broken()?;
        // Oldest first, so a replay of the compacted manifest keeps the pages' order of use.
        let mut bytes = Vec::with_capacity(self.lru.len() * WAL_RECORD_BYTES);
        for uid in self.lru.values() {
            let entry = self.pages[uid];
            bytes.extend_from_slice(&encode_wal_record(
                WalKind::Admit,
                entry.slot,
                *uid,
                entry.digest,
            ));
        }
        let mut file = File::create(&staging)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        fs::rename(&staging, &path)?;
        sync_dir(&self.dir)?;
        self.wal = Arc::new(OpenOptions::new().append(true).open(&path)?);
        self.wal_records = live;
        self.wal_dirty = false;
        Ok(())
    }

    fn create(dir: PathBuf, meta: SectionMeta) -> io::Result<Self> {
        fs::create_dir_all(&dir)?;
        let text = toml::to_string(&meta).map_err(io::Error::other)?;
        let staging = dir.join(format!("{SECTION_FILE}.tmp"));
        let mut file = File::create(&staging)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        fs::rename(&staging, dir.join(SECTION_FILE))?;
        let wal = OpenOptions::new()
            .append(true)
            .create(true)
            .open(dir.join(WAL_FILE))?;
        wal.sync_all()?;
        sync_dir(&dir)?;
        if let Some(parent) = dir.parent() {
            sync_dir(parent)?;
        }
        Ok(Self {
            dir,
            meta,
            slabs: Vec::new(),
            wal: Arc::new(wal),
            wal_records: 0,
            pages: HashMap::new(),
            lru: BTreeMap::new(),
            free: Vec::new(),
            next_slot: 0,
            reserved: 0,
            ram: HashMap::new(),
            ram_lru: BTreeMap::new(),
            dirty_slabs: Vec::new(),
            wal_dirty: false,
            broken: false,
            put_gate: Arc::new(Mutex::new(())),
        })
    }

    /// Opens a section from disk, replaying its manifest. `stamp` hands out recency stamps.
    fn open(dir: PathBuf, stamp: &mut u64) -> io::Result<Self> {
        let text = fs::read_to_string(dir.join(SECTION_FILE))?;
        let meta: SectionMeta = toml::from_str(&text).map_err(|error| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{}: {error}", dir.join(SECTION_FILE).display()),
            )
        })?;
        if meta.page_bytes == 0
            || meta.page_bytes > MAX_PAGE_BYTES
            || meta.slots_per_slab == 0
            || meta.slot_bytes < u64::from(meta.page_bytes)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "{}: not a usable geometry",
                    dir.join(SECTION_FILE).display()
                ),
            ));
        }
        let page_bytes = u64::from(meta.page_bytes);
        let slot_bytes = meta.slot_bytes;

        let mut slabs = Vec::new();
        let mut slab_lens = Vec::new();
        loop {
            let path = slab_path(&dir, slabs.len() as u64);
            if !path.exists() {
                break;
            }
            let file = OpenOptions::new().read(true).write(true).open(&path)?;
            slab_lens.push(file.metadata()?.len());
            slabs.push(Arc::new(file));
        }

        let wal_path = dir.join(WAL_FILE);
        let mut raw = Vec::new();
        OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&wal_path)?
            .read_to_end(&mut raw)?;
        let mut pages: HashMap<PageUid, Entry> = HashMap::new();
        let mut lru = BTreeMap::new();
        let mut whole = 0usize;
        for record in raw.chunks(WAL_RECORD_BYTES) {
            let Some((kind, slot, uid, digest)) = decode_wal_record(record) else {
                break;
            };
            whole += 1;
            match kind {
                WalKind::Admit => {
                    // A record is only as good as the payload under it: a slot past the end of
                    // its slab file was never written, whatever the manifest says.
                    let slab = slot / meta.slots_per_slab;
                    let end = (slot % meta.slots_per_slab) * slot_bytes + page_bytes;
                    let backed = slab_lens.get(slab as usize).is_some_and(|len| *len >= end);
                    if let Some(old) = pages.remove(&uid) {
                        lru.remove(&old.stamp);
                    }
                    if backed {
                        *stamp += 1;
                        pages.insert(
                            uid,
                            Entry {
                                slot,
                                digest,
                                stamp: *stamp,
                            },
                        );
                        lru.insert(*stamp, uid);
                    }
                }
                WalKind::Remove => {
                    if let Some(old) = pages.remove(&uid) {
                        lru.remove(&old.stamp);
                    }
                }
            }
        }
        // Two uids on one slot cannot both be right; the later record wins and the earlier
        // uid is dropped. (A put never reuses a slot without a remove before it, so this is
        // a manifest that was damaged, and the digest check on read would catch it anyway.)
        let mut by_slot: HashMap<u64, PageUid> = HashMap::new();
        let mut ordered: Vec<(u64, PageUid)> = lru.iter().map(|(at, uid)| (*at, *uid)).collect();
        ordered.sort_unstable();
        for (_, uid) in ordered {
            let slot = pages[&uid].slot;
            if let Some(earlier) = by_slot.insert(slot, uid)
                && let Some(old) = pages.remove(&earlier)
            {
                lru.remove(&old.stamp);
            }
        }

        let whole_bytes = (whole * WAL_RECORD_BYTES) as u64;
        let wal = OpenOptions::new().append(true).open(&wal_path)?;
        if (raw.len() as u64) != whole_bytes {
            // Cut the torn tail off, so the next record lands on a record boundary.
            wal.set_len(whole_bytes)?;
            wal.sync_all()?;
        }

        let next_slot = slab_lens
            .iter()
            .enumerate()
            .map(|(index, len)| index as u64 * meta.slots_per_slab + len.div_ceil(slot_bytes))
            .max()
            .unwrap_or(0)
            .max(
                pages
                    .values()
                    .map(|entry| entry.slot + 1)
                    .max()
                    .unwrap_or(0),
            );
        let used: HashSet<u64> = pages.values().map(|entry| entry.slot).collect();
        let free = (0..next_slot).filter(|slot| !used.contains(slot)).collect();
        let mut section = Self {
            dir,
            meta,
            slabs,
            wal: Arc::new(wal),
            wal_records: whole as u64,
            pages,
            lru,
            free,
            next_slot,
            reserved: 0,
            ram: HashMap::new(),
            ram_lru: BTreeMap::new(),
            dirty_slabs: Vec::new(),
            wal_dirty: false,
            broken: false,
            put_gate: Arc::new(Mutex::new(())),
        };
        section.compact_if_stale()?;
        Ok(section)
    }
}

#[derive(Default)]
struct Counters {
    puts: AtomicU64,
    put_dedups: AtomicU64,
    put_refusals: AtomicU64,
    gets: AtomicU64,
    get_hits: AtomicU64,
    ram_hits: AtomicU64,
    digest_mismatches: AtomicU64,
    evictions: AtomicU64,
    demotions: AtomicU64,
    deletes: AtomicU64,
}

struct State {
    sections: HashMap<ModelFingerprint, Section>,
    clock: u64,
    /// Bytes of payload in the RAM tier, across sections.
    ram_used: u64,
}

impl State {
    fn disk_held_bytes(&self) -> u64 {
        self.sections.values().map(Section::disk_held_bytes).sum()
    }

    fn pages(&self) -> u64 {
        self.sections.values().map(Section::held_pages).sum()
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// The section holding the pool's least recently used disk page.
    fn oldest_disk(&self) -> Option<ModelFingerprint> {
        self.sections
            .iter()
            .filter_map(|(fingerprint, section)| {
                section
                    .lru
                    .first_key_value()
                    .map(|(stamp, _)| (*stamp, *fingerprint))
            })
            .min()
            .map(|(_, fingerprint)| fingerprint)
    }

    /// The pool's least recently used RAM pages, oldest first, until they add up to `bytes`.
    fn oldest_ram(&self, bytes: u64) -> Vec<Demotion> {
        let mut heads: Vec<_> = self
            .sections
            .iter()
            .map(|(fingerprint, section)| {
                (*fingerprint, section, section.ram_lru.iter().peekable())
            })
            .collect();
        let mut out = Vec::new();
        let mut taken = 0u64;
        while taken < bytes {
            let Some(next) = heads
                .iter_mut()
                .filter_map(|(_, _, pages)| pages.peek().map(|(stamp, _)| **stamp))
                .min()
            else {
                break;
            };
            for (fingerprint, section, pages) in &mut heads {
                if pages.peek().is_some_and(|(stamp, _)| **stamp == next) {
                    let (stamp, uid) = pages.next().expect("peeked");
                    let entry = &section.ram[uid];
                    taken += entry.payload.len() as u64;
                    out.push(Demotion {
                        fingerprint: *fingerprint,
                        uid: *uid,
                        digest: entry.digest,
                        payload: Arc::clone(&entry.payload),
                        stamp: *stamp,
                    });
                    break;
                }
            }
        }
        out
    }
}

/// A RAM page on its way down to disk.
struct Demotion {
    fingerprint: ModelFingerprint,
    uid: PageUid,
    digest: PageDigest,
    payload: Arc<[u8]>,
    stamp: u64,
}

/// One page of a put: its name, the digest that came with it, and its bytes.
#[derive(Debug, Clone, Copy)]
pub struct PutPage<'a> {
    /// The page's uid.
    pub uid: PageUid,
    /// The digest the consumer sent.
    pub digest: PageDigest,
    /// The page's bytes.
    pub payload: &'a [u8],
}

/// One section's share of a sync: the files written since the last one.
struct SyncWork {
    fingerprint: ModelFingerprint,
    slabs: Vec<Arc<File>>,
    wal: Option<Arc<File>>,
}

/// The bytes of a page a get found.
#[derive(Debug, Clone)]
pub enum PageBytes {
    /// Shared with the RAM tier.
    Ram(Arc<[u8]>),
    /// Read from a slab file.
    Disk(Vec<u8>),
}

impl PageBytes {
    /// The page's bytes.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Ram(bytes) => bytes,
            Self::Disk(bytes) => bytes,
        }
    }

    /// The tier the page came from.
    #[must_use]
    pub const fn tier(&self) -> PoolTier {
        match self {
            Self::Ram(_) => PoolTier::Ram,
            Self::Disk(_) => PoolTier::Disk,
        }
    }
}

/// Where [PoolStore::find] found a page.
enum Held {
    /// A RAM tier page: its digest and bytes.
    Ram(PageDigest, Arc<[u8]>),
    /// A disk page, to read without the lock.
    Disk(DiskPage),
}

/// A disk page's slot, its slab file and offset, and the section's page size.
struct DiskPage {
    entry: Entry,
    file: Arc<File>,
    offset: u64,
    page_bytes: usize,
}

/// The pool's storage: every section, both tiers.
pub struct PoolStore {
    root: PathBuf,
    options: StoreOptions,
    state: Mutex<State>,
    /// One demotion pass at a time.
    demote_gate: Mutex<()>,
    counters: Counters,
}

impl std::fmt::Debug for PoolStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoolStore")
            .field("root", &self.root)
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

fn no_section() -> io::Error {
    io::Error::new(io::ErrorKind::NotFound, "the pool has no such section")
}

fn remove_record(slot: u64, uid: PageUid) -> [u8; WAL_RECORD_BYTES] {
    encode_wal_record(WalKind::Remove, slot, uid, PageDigest([0; POOL_ID_BYTES]))
}

impl PoolStore {
    /// Opens the pool at a root directory, replaying every section's manifest.
    ///
    /// # Errors
    /// Returns an error when the root cannot be created or a section cannot be read.
    pub fn open(root: &Path, options: StoreOptions) -> io::Result<Self> {
        let sections_dir = root.join("sections");
        fs::create_dir_all(&sections_dir)?;
        let mut sections = HashMap::new();
        let mut clock = 0u64;
        for entry in fs::read_dir(&sections_dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(fingerprint) = name.to_str().and_then(ModelFingerprint::from_hex) else {
                continue;
            };
            // A directory with no geometry file is a section whose creation never finished.
            if !entry.path().join(SECTION_FILE).exists() {
                continue;
            }
            sections.insert(fingerprint, Section::open(entry.path(), &mut clock)?);
        }
        Ok(Self {
            root: root.to_path_buf(),
            options: StoreOptions {
                slab_bytes: options.slab_bytes.max(1),
                ..options
            },
            state: Mutex::new(State {
                sections,
                clock,
                ram_used: 0,
            }),
            demote_gate: Mutex::new(()),
            counters: Counters::default(),
        })
    }

    /// The pool's root directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// What the pool was opened with.
    #[must_use]
    pub const fn options(&self) -> StoreOptions {
        self.options
    }

    /// Bytes the disk tier's pages may take.
    #[must_use]
    pub const fn capacity_bytes(&self) -> u64 {
        self.options.disk_bytes
    }

    /// The sections the pool holds, with the page size and the pages in each.
    #[must_use]
    pub fn sections(&self) -> Vec<(ModelFingerprint, u32, u64)> {
        let state = self.state.lock();
        let mut out: Vec<_> = state
            .sections
            .iter()
            .map(|(fingerprint, section)| {
                (*fingerprint, section.meta.page_bytes, section.held_pages())
            })
            .collect();
        out.sort_unstable();
        out
    }

    /// Opens a model's section, creating it on first use.
    ///
    /// # Errors
    /// Returns [OpenError::GeometryMismatch] when the section exists with another page size or
    /// layout version, [OpenError::BadGeometry] for a page size no section can have, and
    /// [OpenError::Io] when the section cannot be created.
    pub fn open_section(
        &self,
        fingerprint: ModelFingerprint,
        hello: Hello,
    ) -> Result<HelloReply, OpenError> {
        if hello.page_bytes == 0 || hello.page_bytes > MAX_PAGE_BYTES {
            return Err(OpenError::BadGeometry(format!(
                "a section's pages are 1 to {MAX_PAGE_BYTES} bytes, not {}",
                hello.page_bytes
            )));
        }
        let mut state = self.state.lock();
        if let Some(section) = state.sections.get(&fingerprint) {
            if section.meta.page_bytes != hello.page_bytes
                || section.meta.layout_version != hello.layout_version
            {
                return Err(OpenError::GeometryMismatch(Hello {
                    protocol_version: PROTOCOL_VERSION,
                    layout_version: section.meta.layout_version,
                    page_bytes: section.meta.page_bytes,
                }));
            }
        } else {
            let slot_bytes = u64::from(hello.page_bytes).div_ceil(SLOT_ALIGN) * SLOT_ALIGN;
            let meta = SectionMeta {
                page_bytes: hello.page_bytes,
                slot_bytes,
                layout_version: hello.layout_version,
                slots_per_slab: (self.options.slab_bytes / slot_bytes).max(1),
            };
            let section = Section::create(section_dir(&self.root, fingerprint), meta)?;
            state.sections.insert(fingerprint, section);
        }
        Ok(HelloReply {
            protocol_version: PROTOCOL_VERSION,
            page_bytes: hello.page_bytes,
            section_pages: state.sections[&fingerprint].held_pages(),
            pool_pages: state.pages(),
            capacity_bytes: self.options.disk_bytes,
            ram_capacity_bytes: self.options.ram_bytes,
        })
    }

    /// Where each of a list of pages is, the RAM tier first. Asking is not a use: recency is
    /// unchanged.
    ///
    /// # Errors
    /// Returns `NotFound` when the section was never opened.
    pub fn probe(
        &self,
        fingerprint: ModelFingerprint,
        uids: &[PageUid],
    ) -> io::Result<Vec<Option<PoolTier>>> {
        let state = self.state.lock();
        let section = state.sections.get(&fingerprint).ok_or_else(no_section)?;
        Ok(uids
            .iter()
            .map(|uid| {
                if section.ram.contains_key(uid) {
                    Some(PoolTier::Ram)
                } else if section.pages.contains_key(uid) {
                    Some(PoolTier::Disk)
                } else {
                    None
                }
            })
            .collect())
    }

    /// Reads one page. A page read from disk is checked against the digest it was admitted
    /// with, and one whose stored bytes no longer match is removed and reported as absent.
    ///
    /// # Errors
    /// Returns `NotFound` when the section was never opened, and any error from the slab file.
    pub fn get(
        &self,
        fingerprint: ModelFingerprint,
        uid: PageUid,
    ) -> io::Result<Option<(PageDigest, PageBytes)>> {
        match self.find(fingerprint, uid)? {
            None => Ok(None),
            Some(Held::Ram(digest, payload)) => Ok(Some((digest, PageBytes::Ram(payload)))),
            Some(Held::Disk(disk)) => {
                let mut payload = vec![0u8; disk.page_bytes];
                if !self.read_disk(fingerprint, uid, &disk, &mut payload)? {
                    return Ok(None);
                }
                self.keep_in_ram(fingerprint, &[(uid, disk.entry.digest, &payload)]);
                Ok(Some((disk.entry.digest, PageBytes::Disk(payload))))
            }
        }
    }

    /// [Self::get] into `out`, which is one page long: the page's digest and tier, or `None`
    /// for a page the pool does not hold. A page read from disk goes straight into `out`.
    ///
    /// # Errors
    /// As [Self::get], and `InvalidInput` when `out` is not one page of the section.
    pub fn get_into(
        &self,
        fingerprint: ModelFingerprint,
        uid: PageUid,
        out: &mut [u8],
    ) -> io::Result<Option<(PageDigest, PoolTier)>> {
        let wrong = |page_bytes: usize| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("a {}-byte place for a {page_bytes}-byte page", out.len()),
            )
        };
        match self.find(fingerprint, uid)? {
            None => Ok(None),
            Some(Held::Ram(digest, payload)) => {
                if payload.len() != out.len() {
                    return Err(wrong(payload.len()));
                }
                out.copy_from_slice(&payload);
                Ok(Some((digest, PoolTier::Ram)))
            }
            Some(Held::Disk(disk)) => {
                if disk.page_bytes != out.len() {
                    return Err(wrong(disk.page_bytes));
                }
                if !self.read_disk(fingerprint, uid, &disk, out)? {
                    return Ok(None);
                }
                self.keep_in_ram(fingerprint, &[(uid, disk.entry.digest, out)]);
                Ok(Some((disk.entry.digest, PoolTier::Disk)))
            }
        }
    }

    /// Leaves copies of disk pages in the RAM tier, the pool's least recently used giving way.
    /// A page the disk tier has given up meanwhile is left out, and one already in RAM is
    /// marked used. Returns how many copies were made: none in a pool whose RAM tier cannot
    /// hold one page.
    fn keep_in_ram(
        &self,
        fingerprint: ModelFingerprint,
        pages: &[(PageUid, PageDigest, &[u8])],
    ) -> u64 {
        if pages
            .iter()
            .all(|(_, _, payload)| payload.len() as u64 > self.options.ram_bytes)
        {
            return 0;
        }
        let mut made = 0u64;
        // Copied before the lock is taken.
        let copies: Vec<Arc<[u8]>> = pages
            .iter()
            .map(|(_, _, payload)| (*payload).into())
            .collect();
        {
            let mut guard = self.state.lock();
            let state = &mut *guard;
            let Some(section) = state.sections.get_mut(&fingerprint) else {
                return 0;
            };
            for ((uid, digest, _), payload) in pages.iter().zip(copies) {
                if section.pages.get(uid).map(|held| held.digest) != Some(*digest) {
                    continue;
                }
                state.clock += 1;
                let stamp = state.clock;
                if section.ram.contains_key(uid) {
                    section.touch_ram(*uid, stamp);
                    continue;
                }
                state.ram_used += payload.len() as u64;
                section.ram.insert(
                    *uid,
                    RamEntry {
                        digest: *digest,
                        payload,
                        stamp,
                    },
                );
                section.ram_lru.insert(stamp, *uid);
                made += 1;
            }
        }
        self.make_ram_room(self.options.ram_bytes);
        made
    }

    /// Where a page is held, under the lock: a RAM tier page's bytes, or a disk page's slot.
    fn find(&self, fingerprint: ModelFingerprint, uid: PageUid) -> io::Result<Option<Held>> {
        self.counters.gets.fetch_add(1, Ordering::Relaxed);
        let mut state = self.state.lock();
        let stamp = state.tick();
        let section = state
            .sections
            .get_mut(&fingerprint)
            .ok_or_else(no_section)?;
        if let Some(held) = section.ram.get(&uid) {
            let found = Held::Ram(held.digest, Arc::clone(&held.payload));
            section.touch_ram(uid, stamp);
            section.touch(uid, stamp);
            self.counters.get_hits.fetch_add(1, Ordering::Relaxed);
            self.counters.ram_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(Some(found));
        }
        let Some(entry) = section.pages.get(&uid).copied() else {
            return Ok(None);
        };
        section.touch(uid, stamp);
        let (file, offset) = section.slab(entry.slot)?;
        Ok(Some(Held::Disk(DiskPage {
            entry,
            file,
            offset,
            page_bytes: section.meta.page_bytes as usize,
        })))
    }

    /// Reads a disk page found by [Self::find] into `out`, which is one page long, and says
    /// whether its bytes match the digest it was admitted with. One that does not is removed.
    fn read_disk(
        &self,
        fingerprint: ModelFingerprint,
        uid: PageUid,
        disk: &DiskPage,
        out: &mut [u8],
    ) -> io::Result<bool> {
        // Read without the lock. If the page is evicted and its slot reused or given back
        // meanwhile, the digest below does not match and the answer is a miss, which is also
        // the truth.
        let intact = match disk.file.read_exact_at(out, disk.offset) {
            Ok(()) => PageDigest::of(out) == disk.entry.digest,
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => false,
            Err(error) => return Err(error),
        };
        if intact {
            self.counters.get_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(true);
        }
        let mut state = self.state.lock();
        if let Some(section) = state.sections.get_mut(&fingerprint)
            && section.pages.get(&uid).map(|held| held.slot) == Some(disk.entry.slot)
        {
            // Still the same page in the same slot, so the bytes on disk are wrong.
            section.forget(uid);
            section.release_slot(disk.entry.slot);
            // Best effort: a removal that misses the manifest only means a later replay admits
            // the page again and the next get finds the same mismatch.
            let _ = section.append(&[remove_record(disk.entry.slot, uid)]);
            self.counters
                .digest_mismatches
                .fetch_add(1, Ordering::Relaxed);
        }
        Ok(false)
    }

    /// Stores a batch of pages in the tier asked for.
    ///
    /// A put into the RAM tier of a pool that has none, or of a page larger than that tier,
    /// goes to disk. A put to disk leaves a copy in the RAM tier. Every page answered
    /// [PutStatus::Stored] is in the pool on return; under [Durability::Strict] a page stored
    /// on disk is durable as well.
    ///
    /// # Errors
    /// Returns `NotFound` when the section was never opened, `InvalidInput` for a payload of
    /// the wrong length, and any error from the slab files or the manifest. On an error nothing
    /// in the batch is admitted.
    pub fn put(
        &self,
        fingerprint: ModelFingerprint,
        tier: PoolTier,
        pages: &[PutPage<'_>],
    ) -> io::Result<Vec<PutStatus>> {
        let page_bytes = {
            let state = self.state.lock();
            let section = state.sections.get(&fingerprint).ok_or_else(no_section)?;
            section.page_bytes()
        };
        if pages
            .iter()
            .any(|page| page.payload.len() as u64 != page_bytes)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a put payload is not one page long",
            ));
        }
        let statuses = if tier == PoolTier::Ram && self.options.ram_bytes >= page_bytes {
            let statuses = self.put_ram(fingerprint, pages)?;
            self.make_ram_room(self.options.ram_bytes);
            statuses
        } else {
            let statuses = self.put_disk(fingerprint, pages, None)?;
            let held: Vec<_> = pages
                .iter()
                .zip(&statuses)
                .filter(|(_, status)| matches!(status, PutStatus::Stored | PutStatus::Exists))
                .map(|(page, _)| (page.uid, page.digest, page.payload))
                .collect();
            self.keep_in_ram(fingerprint, &held);
            statuses
        };
        for status in &statuses {
            let counter = match status {
                PutStatus::Stored => &self.counters.puts,
                PutStatus::Exists => &self.counters.put_dedups,
                PutStatus::Full | PutStatus::DigestMismatch => &self.counters.put_refusals,
            };
            counter.fetch_add(1, Ordering::Relaxed);
        }
        Ok(statuses)
    }

    fn put_ram(
        &self,
        fingerprint: ModelFingerprint,
        pages: &[PutPage<'_>],
    ) -> io::Result<Vec<PutStatus>> {
        // Hash and copy before the lock is taken.
        let staged: Vec<Option<Arc<[u8]>>> = pages
            .iter()
            .map(|page| (PageDigest::of(page.payload) == page.digest).then(|| page.payload.into()))
            .collect();
        let mut guard = self.state.lock();
        let state = &mut *guard;
        let section = state
            .sections
            .get_mut(&fingerprint)
            .ok_or_else(no_section)?;
        let mut statuses = Vec::with_capacity(pages.len());
        for (page, payload) in pages.iter().zip(staged) {
            let Some(payload) = payload else {
                statuses.push(PutStatus::DigestMismatch);
                continue;
            };
            state.clock += 1;
            let stamp = state.clock;
            if section.ram.contains_key(&page.uid) || section.pages.contains_key(&page.uid) {
                section.touch_ram(page.uid, stamp);
                section.touch(page.uid, stamp);
                statuses.push(PutStatus::Exists);
                continue;
            }
            state.ram_used += payload.len() as u64;
            section.ram.insert(
                page.uid,
                RamEntry {
                    digest: page.digest,
                    payload,
                    stamp,
                },
            );
            section.ram_lru.insert(stamp, page.uid);
            statuses.push(PutStatus::Stored);
        }
        Ok(statuses)
    }

    /// Drops the least recently used RAM pages until the tier holds at most `budget` bytes,
    /// those that are in RAM alone once they are written to disk. Returns how many pages left
    /// the RAM tier.
    ///
    /// A page stays readable from memory until its disk copy is admitted. A page the disk
    /// tier will not take is dropped all the same: the pool can only lose cache hits.
    pub fn make_ram_room(&self, budget: u64) -> u64 {
        if self.state.lock().ram_used <= budget {
            return 0;
        }
        let _one_pass = self.demote_gate.lock();
        // Go a little under the budget, so not every put that follows demotes again.
        let target = budget - budget / 16;
        let mut moved = 0u64;
        let mut written = 0u64;
        loop {
            let (victims, down) = {
                let state = self.state.lock();
                if state.ram_used <= budget {
                    break;
                }
                let victims = state.oldest_ram(state.ram_used - target);
                let down: Vec<usize> = victims
                    .iter()
                    .enumerate()
                    .filter(|(_, victim)| {
                        !state.sections[&victim.fingerprint]
                            .pages
                            .contains_key(&victim.uid)
                    })
                    .map(|(index, _)| index)
                    .collect();
                (victims, down)
            };
            if victims.is_empty() {
                break;
            }
            written += down.len() as u64;
            let mut at = 0;
            while at < down.len() {
                let fingerprint = victims[down[at]].fingerprint;
                let run = down[at..]
                    .iter()
                    .take_while(|&&index| victims[index].fingerprint == fingerprint)
                    .count();
                let batch: Vec<&Demotion> = down[at..at + run]
                    .iter()
                    .map(|&index| &victims[index])
                    .collect();
                let pages: Vec<PutPage<'_>> = batch
                    .iter()
                    .map(|victim| PutPage {
                        uid: victim.uid,
                        digest: victim.digest,
                        payload: &victim.payload,
                    })
                    .collect();
                let stamps: Vec<u64> = batch.iter().map(|victim| victim.stamp).collect();
                if let Err(error) = self.put_disk(fingerprint, &pages, Some(&stamps)) {
                    tracing::warn!(%error, "kvpd could not move RAM pages down to disk; they are dropped");
                }
                at += run;
            }
            let mut guard = self.state.lock();
            let state = &mut *guard;
            for victim in &victims {
                let Some(section) = state.sections.get_mut(&victim.fingerprint) else {
                    continue;
                };
                if section
                    .ram
                    .get(&victim.uid)
                    .is_some_and(|held| Arc::ptr_eq(&held.payload, &victim.payload))
                {
                    section.forget_ram(victim.uid);
                    state.ram_used -= victim.payload.len() as u64;
                    moved += 1;
                }
            }
        }
        self.counters
            .demotions
            .fetch_add(written, Ordering::Relaxed);
        moved
    }

    /// Stores pages in the disk tier. `stamps`, when given, are the recency the pages keep
    /// (a page moved down from RAM is as old as it was there).
    fn put_disk(
        &self,
        fingerprint: ModelFingerprint,
        pages: &[PutPage<'_>],
        stamps: Option<&[u64]>,
    ) -> io::Result<Vec<PutStatus>> {
        struct Reserved {
            index: usize,
            slot: u64,
            file: Arc<File>,
            offset: u64,
        }
        let strict = self.options.durability == Durability::Strict;
        let mut statuses = vec![PutStatus::Stored; pages.len()];
        // Digests are checked before anything is reserved: a payload that is not what its
        // sender hashed must never reach a slot.
        for (status, page) in statuses.iter_mut().zip(pages) {
            if PageDigest::of(page.payload) != page.digest {
                *status = PutStatus::DigestMismatch;
            }
        }

        // One put at a time a section, from the first decision to the last record. Two puts
        // racing on one uid would otherwise both take a slot for it.
        let gate = {
            let state = self.state.lock();
            let section = state.sections.get(&fingerprint).ok_or_else(no_section)?;
            Arc::clone(&section.put_gate)
        };
        let _one_put = gate.lock();

        // Phase one, under the lock: decide where each new page goes.
        let mut reserved: Vec<Reserved> = Vec::new();
        {
            let mut guard = self.state.lock();
            let state = &mut *guard;
            let slot_bytes = {
                let section = state.sections.get(&fingerprint).ok_or_else(no_section)?;
                section.refuse_broken()?;
                section.meta.slot_bytes
            };
            let planned = (|| -> io::Result<()> {
                let mut seen: HashSet<PageUid> = HashSet::new();
                for (index, page) in pages.iter().enumerate() {
                    if statuses[index] != PutStatus::Stored {
                        continue;
                    }
                    let section = state.sections.get_mut(&fingerprint).expect("checked above");
                    if section.pages.contains_key(&page.uid) || seen.contains(&page.uid) {
                        if stamps.is_none() {
                            state.clock += 1;
                            section.touch(page.uid, state.clock);
                        }
                        statuses[index] = PutStatus::Exists;
                        continue;
                    }
                    // Find a slot inside the budget, evicting the pool's least recently used
                    // disk pages, whichever section they are in, until one fits.
                    let slot = loop {
                        if state.disk_held_bytes() + slot_bytes <= self.options.disk_bytes {
                            let section =
                                state.sections.get_mut(&fingerprint).expect("checked above");
                            break Some(section.free.pop().unwrap_or_else(|| {
                                section.next_slot += 1;
                                section.next_slot - 1
                            }));
                        }
                        let Some(owner) = state.oldest_disk() else {
                            break None;
                        };
                        let victim = state.sections.get_mut(&owner).expect("named by the scan");
                        let (_, uid) = victim.lru.pop_first().expect("named by the scan");
                        let entry = victim.pages.remove(&uid).expect("lru and pages agree");
                        victim.append(&[remove_record(entry.slot, uid)])?;
                        self.counters.evictions.fetch_add(1, Ordering::Relaxed);
                        if owner == fingerprint {
                            // The section's own page: its slot is taken over as it is.
                            break Some(entry.slot);
                        }
                        victim.release_slot(entry.slot);
                    };
                    let Some(slot) = slot else {
                        statuses[index] = PutStatus::Full;
                        continue;
                    };
                    let section = state.sections.get_mut(&fingerprint).expect("checked above");
                    match section.slab(slot) {
                        Ok((file, offset)) => {
                            section.reserved += 1;
                            reserved.push(Reserved {
                                index,
                                slot,
                                file,
                                offset,
                            });
                        }
                        Err(error) => {
                            section.free.push(slot);
                            return Err(error);
                        }
                    }
                    seen.insert(page.uid);
                }
                if strict {
                    // Every removal so far is made durable before a freed slot is written
                    // again, so the manifest never names a uid over another page's bytes.
                    for section in state.sections.values_mut() {
                        section.sync_wal()?;
                    }
                }
                Ok(())
            })();
            if let Err(error) = planned {
                let section = state.sections.get_mut(&fingerprint).expect("checked above");
                section.reserved -= reserved.len() as u64;
                section.free.extend(reserved.iter().map(|slot| slot.slot));
                return Err(error);
            }
        }

        // Phase two, without the lock: payloads into their slots.
        let written = (|| -> io::Result<()> {
            let mut touched: Vec<&Arc<File>> = Vec::new();
            for slot in &reserved {
                slot.file
                    .write_all_at(pages[slot.index].payload, slot.offset)?;
                if !touched.iter().any(|file| Arc::ptr_eq(file, &slot.file)) {
                    touched.push(&slot.file);
                }
            }
            if strict {
                for file in touched {
                    file.sync_data()?;
                }
            }
            Ok(())
        })();

        // Phase three, under the lock again: the manifest learns of the pages, and only then
        // does the index.
        let mut guard = self.state.lock();
        let state = &mut *guard;
        let section = state
            .sections
            .get_mut(&fingerprint)
            .ok_or_else(no_section)?;
        section.reserved -= reserved.len() as u64;
        let admitted = written.and_then(|()| {
            let records: Vec<_> = reserved
                .iter()
                .map(|slot| {
                    let page = &pages[slot.index];
                    encode_wal_record(WalKind::Admit, slot.slot, page.uid, page.digest)
                })
                .collect();
            section.append(&records)?;
            if strict {
                section.sync_wal()?;
            }
            Ok(())
        });
        if let Err(error) = admitted {
            // Nothing was admitted, and the slots go back. A record that reached the manifest
            // all the same is harmless: if its slot is given to another page the later record
            // wins at replay, and a read checks the digest whatever the manifest says.
            section.free.extend(reserved.iter().map(|slot| slot.slot));
            return Err(error);
        }
        for slot in &reserved {
            let stamp = match stamps {
                Some(stamps) => stamps[slot.index],
                None => {
                    state.clock += 1;
                    state.clock
                }
            };
            let page = &pages[slot.index];
            section.pages.insert(
                page.uid,
                Entry {
                    slot: slot.slot,
                    digest: page.digest,
                    stamp,
                },
            );
            section.lru.insert(stamp, page.uid);
            if !strict {
                section.mark_dirty(&slot.file);
            }
        }
        section.compact_if_stale()?;
        Ok(statuses)
    }

    /// Removes pages from both tiers, returning how many the section held.
    ///
    /// # Errors
    /// Returns `NotFound` when the section was never opened, and any error from the manifest.
    pub fn delete(&self, fingerprint: ModelFingerprint, uids: &[PageUid]) -> io::Result<u32> {
        let mut guard = self.state.lock();
        let state = &mut *guard;
        let section = state
            .sections
            .get_mut(&fingerprint)
            .ok_or_else(no_section)?;
        let mut records = Vec::new();
        let mut removed = 0u32;
        for uid in uids {
            let in_ram = section.forget_ram(*uid);
            if let Some(entry) = &in_ram {
                state.ram_used -= entry.payload.len() as u64;
            }
            let on_disk = section.forget(*uid);
            if let Some(entry) = on_disk {
                section.release_slot(entry.slot);
                records.push(remove_record(entry.slot, *uid));
            }
            if in_ram.is_some() || on_disk.is_some() {
                removed += 1;
            }
        }
        section.append(&records)?;
        self.counters
            .deletes
            .fetch_add(u64::from(removed), Ordering::Relaxed);
        Ok(removed)
    }

    /// Copies the section's most recently used disk pages up into the RAM tier until the
    /// section has `bytes` there, and returns how many pages moved up.
    ///
    /// This is what warms a model that is about to be served: its pages come up while another
    /// model is still serving, and that model's least recently used RAM pages go down to make
    /// room.
    ///
    /// # Errors
    /// Returns `NotFound` when the section was never opened, and any error from a slab file.
    pub fn prepare(&self, fingerprint: ModelFingerprint, bytes: u64) -> io::Result<u64> {
        let wanted = bytes.min(self.options.ram_bytes);
        let (picks, page_bytes) = {
            let mut guard = self.state.lock();
            let section = guard
                .sections
                .get_mut(&fingerprint)
                .ok_or_else(no_section)?;
            let page_bytes = section.page_bytes();
            let have = section.ram.len() as u64 * page_bytes;
            let count = (wanted.saturating_sub(have) / page_bytes.max(1)) as usize;
            let uids: Vec<PageUid> = section
                .lru
                .values()
                .rev()
                .filter(|uid| !section.ram.contains_key(uid))
                .take(count)
                .copied()
                .collect();
            let mut picks = Vec::with_capacity(uids.len());
            for uid in uids {
                let entry = section.pages[&uid];
                let (file, offset) = section.slab(entry.slot)?;
                picks.push((uid, entry, file, offset));
            }
            (picks, page_bytes as usize)
        };
        let mut warmed = 0u64;
        for (uid, entry, file, offset) in picks {
            let mut payload = vec![0u8; page_bytes];
            match file.read_exact_at(&mut payload, offset) {
                Ok(()) => {}
                Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => continue,
                Err(error) => return Err(error),
            }
            if PageDigest::of(&payload) != entry.digest {
                // Left for the next get to find and remove.
                continue;
            }
            warmed += self.keep_in_ram(fingerprint, &[(uid, entry.digest, &payload)]);
        }
        Ok(warmed)
    }

    /// Makes everything written so far durable: slab files first, then manifests.
    ///
    /// # Errors
    /// Returns the first error from a slab file or a manifest. A manifest that could not be
    /// synced leaves its section refusing writes until a restart.
    pub fn sync(&self) -> io::Result<()> {
        let work: Vec<SyncWork> = {
            let mut state = self.state.lock();
            state
                .sections
                .iter_mut()
                .filter(|(_, section)| !section.broken)
                .map(|(fingerprint, section)| {
                    let wal = section.wal_dirty.then(|| Arc::clone(&section.wal));
                    section.wal_dirty = false;
                    SyncWork {
                        fingerprint: *fingerprint,
                        slabs: std::mem::take(&mut section.dirty_slabs),
                        wal,
                    }
                })
                .collect()
        };
        let mut first = None;
        for SyncWork {
            fingerprint,
            slabs,
            wal,
        } in work
        {
            let outcome = slabs
                .iter()
                .try_for_each(|file| file.sync_data())
                .and_then(|()| wal.map_or(Ok(()), |wal| wal.sync_data()));
            if let Err(error) = outcome {
                // After a failed sync nothing is known about what reached the disk.
                if let Some(section) = self.state.lock().sections.get_mut(&fingerprint) {
                    section.broken = true;
                }
                first.get_or_insert(error);
            }
        }
        first.map_or(Ok(()), Err)
    }

    /// What a pool does before it stops on purpose: every RAM page goes down to disk, and
    /// everything is made durable.
    ///
    /// # Errors
    /// Returns any error from [PoolStore::sync].
    pub fn settle(&self) -> io::Result<()> {
        self.make_ram_room(0);
        self.sync()
    }

    /// The pool's counters, with one section's page count.
    #[must_use]
    pub fn stat(&self, fingerprint: Option<ModelFingerprint>) -> PoolStat {
        let state = self.state.lock();
        let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        PoolStat {
            section_pages: fingerprint
                .and_then(|fingerprint| state.sections.get(&fingerprint))
                .map_or(0, Section::held_pages),
            pool_pages: state.pages(),
            capacity_bytes: self.options.disk_bytes,
            used_bytes: state.disk_held_bytes(),
            puts: load(&self.counters.puts),
            put_dedups: load(&self.counters.put_dedups),
            put_refusals: load(&self.counters.put_refusals),
            gets: load(&self.counters.gets),
            get_hits: load(&self.counters.get_hits),
            digest_mismatches: load(&self.counters.digest_mismatches),
            evictions: load(&self.counters.evictions),
            deletes: load(&self.counters.deletes),
            ram_capacity_bytes: self.options.ram_bytes,
            ram_used_bytes: state.ram_used,
            ram_hits: load(&self.counters.ram_hits),
            demotions: load(&self.counters.demotions),
        }
    }
}
