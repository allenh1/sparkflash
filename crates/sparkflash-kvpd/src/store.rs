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

//! The pool's disk tier: per-model sections of fixed-size slots, admitted through a manifest WAL.
//!
//! ```text
//! <root>/sections/<fingerprint hex>/
//!     section.toml     page size, layout version and slots per slab, written once
//!     manifest.wal     64-byte records: which uid lives in which slot, with which digest
//!     slab-000000.dat  slots_per_slab pages, back to back
//!     slab-000001.dat  ...
//! ```
//!
//! # What "admitted" means
//!
//! A page is in the pool exactly when the manifest says so. A put writes the payload into a
//! free slot, makes that write durable (`fdatasync` on the slab), and only then appends the
//! manifest record and makes *it* durable. The put is acknowledged after both. So:
//!
//! * a crash before the record is durable leaves bytes in a slot nothing points at, and the
//!   slot is free again when the manifest is replayed;
//! * a record that is durable names a payload that was durable before it;
//! * a torn record at the end of the manifest fails its check, and replay stops there and cuts
//!   the manifest back to the last whole record.
//!
//! The daemon therefore needs no shutdown step. Killing it is the same as a crash, and neither
//! loses an acknowledged page.
//!
//! Replay does not read payloads (that is the size of the disk tier), so the one thing it takes
//! on trust is that a durable payload stays as written. It does not have to: every get reads the
//! payload, digests it and compares with the manifest before a byte is sent, and a page that no
//! longer matches is removed and answered as a miss. The consumer checks the same digest again
//! on arrival. A record whose slot lies beyond the end of its slab file is refused at replay
//! outright, since no payload can be there.
//!
//! # Space
//!
//! The budget counts allocated slots, which is what the files occupy. A section grows until the
//! pool's allocation reaches the budget; after that a put into it evicts the section's
//! least-recently-used page and takes its slot. Reclaiming one section's slots for another is
//! not built yet, so a section that arrives when the budget is already allocated elsewhere is
//! told the pool is full.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use sparkflash_kv::pool::wire::{Hello, HelloReply, PROTOCOL_VERSION, PoolStat, PutStatus};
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
    layout_version: u32,
    slots_per_slab: u64,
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
    wal: File,
    /// Records in the manifest file, live or not.
    wal_records: u64,
    pages: HashMap<PageUid, Entry>,
    /// Recency stamp to uid, oldest first.
    lru: BTreeMap<u64, PageUid>,
    /// Slots below next_slot that hold no admitted page and are not reserved by a put in flight.
    free: Vec<u64>,
    /// One past the highest slot ever allocated: what the slab files occupy.
    next_slot: u64,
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
            (slot % self.meta.slots_per_slab) * self.page_bytes(),
        )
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
        if let Err(error) = self.wal.write_all(&bytes) {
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
        self.wal = OpenOptions::new().append(true).open(&path)?;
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
            wal,
            wal_records: 0,
            pages: HashMap::new(),
            lru: BTreeMap::new(),
            free: Vec::new(),
            next_slot: 0,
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
        if meta.page_bytes == 0 || meta.page_bytes > MAX_PAGE_BYTES || meta.slots_per_slab == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "{}: not a usable geometry",
                    dir.join(SECTION_FILE).display()
                ),
            ));
        }
        let page_bytes = u64::from(meta.page_bytes);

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
                    let end = (slot % meta.slots_per_slab + 1) * page_bytes;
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
            .map(|(index, len)| index as u64 * meta.slots_per_slab + len.div_ceil(page_bytes))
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
            wal,
            wal_records: whole as u64,
            pages,
            lru,
            free,
            next_slot,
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
    digest_mismatches: AtomicU64,
    evictions: AtomicU64,
    deletes: AtomicU64,
}

struct State {
    sections: HashMap<ModelFingerprint, Section>,
    clock: u64,
}

impl State {
    fn allocated_bytes(&self) -> u64 {
        self.sections
            .values()
            .map(|section| section.next_slot * section.page_bytes())
            .sum()
    }

    fn pages(&self) -> u64 {
        self.sections
            .values()
            .map(|section| section.pages.len() as u64)
            .sum()
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }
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

/// The pool's disk tier.
pub struct PoolStore {
    root: PathBuf,
    capacity_bytes: u64,
    slab_bytes: u64,
    state: Mutex<State>,
    counters: Counters,
}

impl std::fmt::Debug for PoolStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoolStore")
            .field("root", &self.root)
            .field("capacity_bytes", &self.capacity_bytes)
            .finish_non_exhaustive()
    }
}

fn no_section() -> io::Error {
    io::Error::new(io::ErrorKind::NotFound, "the pool has no such section")
}

impl PoolStore {
    /// Opens the pool at a root directory, replaying every section's manifest.
    ///
    /// # Errors
    /// Returns an error when the root cannot be created or a section cannot be read.
    pub fn open(root: &Path, capacity_bytes: u64, slab_bytes: u64) -> io::Result<Self> {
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
            capacity_bytes,
            slab_bytes: slab_bytes.max(1),
            state: Mutex::new(State { sections, clock }),
            counters: Counters::default(),
        })
    }

    /// The pool's root directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Bytes the disk tier may allocate.
    #[must_use]
    pub const fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    /// The sections the pool holds, with the pages in each.
    #[must_use]
    pub fn sections(&self) -> Vec<(ModelFingerprint, u32, u64)> {
        let state = self.state.lock();
        let mut out: Vec<_> = state
            .sections
            .iter()
            .map(|(fingerprint, section)| {
                (
                    *fingerprint,
                    section.meta.page_bytes,
                    section.pages.len() as u64,
                )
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
            let meta = SectionMeta {
                page_bytes: hello.page_bytes,
                layout_version: hello.layout_version,
                slots_per_slab: (self.slab_bytes / u64::from(hello.page_bytes)).max(1),
            };
            let section = Section::create(section_dir(&self.root, fingerprint), meta)?;
            state.sections.insert(fingerprint, section);
        }
        Ok(HelloReply {
            protocol_version: PROTOCOL_VERSION,
            page_bytes: hello.page_bytes,
            section_pages: state.sections[&fingerprint].pages.len() as u64,
            pool_pages: state.pages(),
            capacity_bytes: self.capacity_bytes,
        })
    }

    /// Which of a list of pages the section holds. Asking is not a use: recency is unchanged.
    ///
    /// # Errors
    /// Returns `NotFound` when the section was never opened.
    pub fn probe(&self, fingerprint: ModelFingerprint, uids: &[PageUid]) -> io::Result<Vec<bool>> {
        let state = self.state.lock();
        let section = state.sections.get(&fingerprint).ok_or_else(no_section)?;
        Ok(uids
            .iter()
            .map(|uid| section.pages.contains_key(uid))
            .collect())
    }

    /// Reads one page, checked against the digest it was admitted with.
    ///
    /// A page whose stored bytes no longer match is removed and reported as absent.
    ///
    /// # Errors
    /// Returns `NotFound` when the section was never opened, and any error from the slab file.
    pub fn get(
        &self,
        fingerprint: ModelFingerprint,
        uid: PageUid,
    ) -> io::Result<Option<(PageDigest, Vec<u8>)>> {
        self.counters.gets.fetch_add(1, Ordering::Relaxed);
        let (entry, file, offset, page_bytes) = {
            let mut state = self.state.lock();
            let stamp = state.tick();
            let section = state
                .sections
                .get_mut(&fingerprint)
                .ok_or_else(no_section)?;
            let Some(entry) = section.pages.get(&uid).copied() else {
                return Ok(None);
            };
            section.touch(uid, stamp);
            let (file, offset) = section.slab(entry.slot)?;
            (entry, file, offset, section.meta.page_bytes as usize)
        };
        // Read without the lock. If the page is evicted and its slot reused meanwhile, the
        // digest below does not match and the answer is a miss, which is also the truth.
        let mut payload = vec![0u8; page_bytes];
        let intact = match file.read_exact_at(&mut payload, offset) {
            Ok(()) => PageDigest::of(&payload) == entry.digest,
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => false,
            Err(error) => return Err(error),
        };
        if intact {
            self.counters.get_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(Some((entry.digest, payload)));
        }
        let mut state = self.state.lock();
        if let Some(section) = state.sections.get_mut(&fingerprint)
            && section.pages.get(&uid).map(|held| held.slot) == Some(entry.slot)
        {
            // Still the same page in the same slot, so the bytes on disk are wrong.
            section.forget(uid);
            section.free.push(entry.slot);
            // Best effort: a removal that misses the manifest only means a later replay admits
            // the page again and the next get finds the same mismatch.
            let _ = section.append(&[encode_wal_record(
                WalKind::Remove,
                entry.slot,
                uid,
                PageDigest([0; POOL_ID_BYTES]),
            )]);
            self.counters
                .digest_mismatches
                .fetch_add(1, Ordering::Relaxed);
        }
        Ok(None)
    }

    /// Stores a batch of pages. Every page answered [PutStatus::Stored] is durable on return.
    ///
    /// # Errors
    /// Returns `NotFound` when the section was never opened, `InvalidInput` for a payload of
    /// the wrong length, and any error from the slab files or the manifest. On an error nothing
    /// in the batch is admitted.
    pub fn put(
        &self,
        fingerprint: ModelFingerprint,
        pages: &[PutPage<'_>],
    ) -> io::Result<Vec<PutStatus>> {
        struct Reserved {
            index: usize,
            slot: u64,
            file: Arc<File>,
            offset: u64,
        }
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
            let mut allocated = state.allocated_bytes();
            let clock = &mut state.clock;
            let section = state
                .sections
                .get_mut(&fingerprint)
                .ok_or_else(no_section)?;
            section.refuse_broken()?;
            let page_bytes = section.page_bytes();
            if pages
                .iter()
                .any(|page| page.payload.len() as u64 != page_bytes)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "a put payload is not one page long",
                ));
            }
            let planned = (|| -> io::Result<()> {
                let mut seen: HashSet<PageUid> = HashSet::new();
                for (index, page) in pages.iter().enumerate() {
                    if statuses[index] != PutStatus::Stored {
                        continue;
                    }
                    if section.pages.contains_key(&page.uid) || seen.contains(&page.uid) {
                        *clock += 1;
                        section.touch(page.uid, *clock);
                        statuses[index] = PutStatus::Exists;
                        continue;
                    }
                    let slot = if let Some(slot) = section.free.pop() {
                        slot
                    } else if allocated + page_bytes <= self.capacity_bytes {
                        allocated += page_bytes;
                        section.next_slot += 1;
                        section.next_slot - 1
                    } else if let Some((_, victim)) = section.lru.pop_first() {
                        // Full: the section's least recently used page gives up its slot.
                        let entry = section.pages.remove(&victim).expect("lru and pages agree");
                        section.append(&[encode_wal_record(
                            WalKind::Remove,
                            entry.slot,
                            victim,
                            PageDigest([0; POOL_ID_BYTES]),
                        )])?;
                        self.counters.evictions.fetch_add(1, Ordering::Relaxed);
                        entry.slot
                    } else {
                        statuses[index] = PutStatus::Full;
                        continue;
                    };
                    match section.slab(slot) {
                        Ok((file, offset)) => reserved.push(Reserved {
                            index,
                            slot,
                            file,
                            offset,
                        }),
                        Err(error) => {
                            section.free.push(slot);
                            return Err(error);
                        }
                    }
                    seen.insert(page.uid);
                }
                // Every removal so far (evictions here, deletes before) is made durable before
                // a freed slot is written again, so the manifest never names a uid over bytes
                // that belong to another.
                section.sync_wal()
            })();
            if let Err(error) = planned {
                section.free.extend(reserved.iter().map(|slot| slot.slot));
                return Err(error);
            }
        }

        // Phase two, without the lock: payloads into their slots, and onto stable storage.
        let written = (|| -> io::Result<()> {
            let mut touched: Vec<&Arc<File>> = Vec::new();
            for slot in &reserved {
                slot.file
                    .write_all_at(pages[slot.index].payload, slot.offset)?;
                if !touched.iter().any(|file| Arc::ptr_eq(file, &slot.file)) {
                    touched.push(&slot.file);
                }
            }
            for file in touched {
                file.sync_data()?;
            }
            Ok(())
        })();

        // Phase three, under the lock again: the manifest learns of the pages, durably, and
        // only then does the index.
        let mut guard = self.state.lock();
        let state = &mut *guard;
        let section = state
            .sections
            .get_mut(&fingerprint)
            .ok_or_else(no_section)?;
        let admitted = written.and_then(|()| {
            let records: Vec<_> = reserved
                .iter()
                .map(|slot| {
                    let page = &pages[slot.index];
                    encode_wal_record(WalKind::Admit, slot.slot, page.uid, page.digest)
                })
                .collect();
            section.append(&records)?;
            section.sync_wal()
        });
        if let Err(error) = admitted {
            // Nothing was admitted, and the slots go back. A record that reached the manifest
            // all the same is harmless: its payload was durable first, and if its slot is given
            // to another page the later record wins at replay.
            section.free.extend(reserved.iter().map(|slot| slot.slot));
            return Err(error);
        }
        for slot in &reserved {
            state.clock += 1;
            let stamp = state.clock;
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
        }
        section.compact_if_stale()?;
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

    /// Removes pages, returning how many the section held.
    ///
    /// # Errors
    /// Returns `NotFound` when the section was never opened, and any error from the manifest.
    pub fn delete(&self, fingerprint: ModelFingerprint, uids: &[PageUid]) -> io::Result<u32> {
        let mut state = self.state.lock();
        let section = state
            .sections
            .get_mut(&fingerprint)
            .ok_or_else(no_section)?;
        let mut records = Vec::new();
        for uid in uids {
            if let Some(entry) = section.forget(*uid) {
                section.free.push(entry.slot);
                records.push(encode_wal_record(
                    WalKind::Remove,
                    entry.slot,
                    *uid,
                    PageDigest([0; POOL_ID_BYTES]),
                ));
            }
        }
        section.append(&records)?;
        let removed = records.len() as u32;
        self.counters
            .deletes
            .fetch_add(u64::from(removed), Ordering::Relaxed);
        Ok(removed)
    }

    /// Makes every section's manifest durable, removals included.
    ///
    /// # Errors
    /// Returns any error from a manifest file.
    pub fn sync(&self) -> io::Result<()> {
        let mut state = self.state.lock();
        for section in state.sections.values_mut() {
            section.sync_wal()?;
        }
        Ok(())
    }

    /// The pool's counters, with one section's page count.
    #[must_use]
    pub fn stat(&self, fingerprint: Option<ModelFingerprint>) -> PoolStat {
        let state = self.state.lock();
        let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        PoolStat {
            section_pages: fingerprint
                .and_then(|fingerprint| state.sections.get(&fingerprint))
                .map_or(0, |section| section.pages.len() as u64),
            pool_pages: state.pages(),
            capacity_bytes: self.capacity_bytes,
            used_bytes: state.allocated_bytes(),
            puts: load(&self.counters.puts),
            put_dedups: load(&self.counters.put_dedups),
            put_refusals: load(&self.counters.put_refusals),
            gets: load(&self.counters.gets),
            get_hits: load(&self.counters.get_hits),
            digest_mismatches: load(&self.counters.digest_mismatches),
            evictions: load(&self.counters.evictions),
            deletes: load(&self.counters.deletes),
        }
    }
}
