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
//
//! Doc 09 Inkling D: a checkpoint's DFlare drafter (`mtp.safetensors` beside an `mtp_config`,
//! Inkling-2-Small's DSpark) on the base. The block of rows through the drafter's layers over the
//! target's fused taps and the `rnn_hidden` Markov head are the shared body's
//! ([sparkflash_ops::dflare]); this file holds only what the base owns of it:
//!
//! - the arm the body asks for ([DflareDevice]): the base's tiled projections on the rows
//!   state's scratch, the group's sums on the device exchange in rank order, and the stack's
//!   embedding under its embedding norm;
//! - the walk's tap sink (every row of a pass, [RowsState::dflare_tap]), filled by the
//!   block-residual walk ([DeviceLayer::run_block_relative]) and handed to each sequence's state;
//! - each lane's drafter state: its rings and the features of its last rows in the lane's memory
//!   ([super::lanes::DflareLane]), so a prefix another lane adopts carries the drafter's context
//!   with it, and the lane's checkpoint restores it with the stack's histories.
//!
//! A verify walks its drafts' rows before it knows how many it keeps, and every one is injected.
//! The anchor of the next block is the row after the last kept one, so the state goes back to it
//! there ([DraftState::resume]): a local layer's ring keeps a block more than its window, so the
//! rows past it never cover a row the window reads, and the feature of the kept row is the one
//! the walk left in the lane's feature rows.
//!
//! Attribution: see [sparkflash_ops::dflare] and the root NOTICE.

use super::draft::{DraftBlock, Drafts};
use super::rows::{RowsCx, RowsState, TiledLinear};
use super::stated::StatedResidual;
use super::*;
use sparkflash_kernels::images::Image;
use sparkflash_model::backend::BackendError;
use sparkflash_ops::calls;
use sparkflash_ops::dflare::{
    BlockScratch, DRAFT_FILE, DflareConfig, DflareDevice, DflareTarget, DraftModel, DraftState,
    DraftWeight, RoundBlock, Route, StateSizes, TapSink,
};
use sparkflash_ops::plan::Precision;
use sparkflash_ops::roles::{Bound, KernelTable, Launcher};
use sparkflash_ops::tiled::{TiledMatrix, TiledProjection};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::Path;

const DOMAIN: &str = "stated_dflare";

/// The most blocks one drafting round holds: its scratch is this many blocks at the most, and a
/// step with more lanes drafts them a round at a time.
const ROUND_BLOCKS: usize = 16;

fn fail(message: impl std::fmt::Display) -> BackendError {
    BackendError::new(DOMAIN, message.to_string())
}

/// The drafter `directory` holds, when it holds one: its [DRAFT_FILE] beside a config that
/// states an `mtp_config`. A config that states one and has no file, or a file whose config
/// states none, is refused by name: either would serve plain where the checkpoint asked for a
/// drafter, or the reverse. A release whose layout reads its own MTP stage (Qwen3.6's
/// `mtp_num_hidden_layers`, its stage stored in the same file name) holds no DFlare drafter:
/// the file is that stage's, which the stated draft stage serves.
///
/// # Errors
/// An unreadable config, or one half of the drafter without the other.
pub(super) fn checkpoint_drafter(directory: &Path) -> Result<Option<DflareConfig>, String> {
    let config_path = directory.join("config.json");
    let Ok(text) = std::fs::read_to_string(&config_path) else {
        return Ok(None);
    };
    let root: serde_json::Value = serde_json::from_str(&text)
        .map_err(|error| format!("{}: {error}", config_path.display()))?;
    let stated = DflareConfig::from_config(&root)?;
    let file = directory.join(DRAFT_FILE).is_file();
    match (stated, file) {
        (Some(config), true) => Ok(Some(config)),
        (None, false) => Ok(None),
        (None, true) if crate::plan::has_stated_mtp() => Ok(None),
        (Some(_), false) => Err(format!(
            "{}: the config states an mtp_config and the checkpoint holds no {DRAFT_FILE}",
            directory.display()
        )),
        (None, true) => Err(format!(
            "{}: the checkpoint holds {DRAFT_FILE} and its config states no mtp_config",
            directory.display()
        )),
    }
}

/// The kernels and buffers the arm's side of the drafter launches into.
struct ArmParts {
    /// `token_sum_slots` and `token_embed`.
    sum_slots: Bound,
    embed: Bound,
    /// The whole embedding table (BF16 `[vocab][dim]`) and the stack's embedding norm.
    table: Deviceptr,
    embed_norm: Deviceptr,
    eps: f32,
    /// One f32 row the embedding is widened into before its norm.
    staging: Deviceptr,
    /// `[world][widest]` f32: each rank's slot of a sum's exchange.
    gather: Deviceptr,
    /// The f32 values one exchange of a sum carries; a wider sum goes a run of them at a time.
    widest: usize,
}

/// The base's side of the drafter over one walk's rows state.
struct Arm<'a, 'b> {
    device: &'a DeviceLayer<'b>,
    rows: &'a RowsState,
    parts: &'a ArmParts,
}

impl Launcher for Arm<'_, '_> {
    fn launch(
        &self,
        kernel: impl Into<sparkflash_kernels::cuda_driver::Kernel>,
        (grid, block): ((u32, u32, u32), (u32, u32, u32)),
        args: &[u64],
    ) -> Result<(), BackendError> {
        self.device
            .cuda
            .launch(kernel.into(), grid, block, args)
            .map_err(fail)
    }
}

impl Arm<'_, '_> {
    /// `out[rows][width] = input[rows][inner] x weightᵀ` on the base's tiled projection: the row
    /// GEMV to its batch, past it the bulk tiles, or under `exact` the row GEMV's bits there.
    fn tiled(
        &self,
        weight: DraftWeight,
        (input, output): (Deviceptr, Deviceptr),
        (width, inner): (usize, usize),
        rows: usize,
        exact: bool,
    ) -> Result<(), BackendError> {
        let stated = self
            .device
            .stated
            .as_ref()
            .ok_or_else(|| fail("no stated device"))?;
        let state = self
            .rows
            .stated
            .as_ref()
            .ok_or_else(|| fail("no stated rows"))?;
        let cx = RowsCx::<TiledLinear<'_>>::new(self.device.cuda, rows, None);
        stated.tiled.project(
            &cx,
            &state.scratch,
            &TiledMatrix::whole(weight.pointer, weight.scales, width, inner),
            (input, output),
            rows,
            (exact, false),
        )
    }
}

impl DflareDevice for Arm<'_, '_> {
    fn cuda(&self) -> &Cuda {
        self.device.cuda
    }

    fn rank(&self) -> usize {
        self.device.tp_rank
    }

    fn world(&self) -> usize {
        self.device.routed_geometry.world
    }

    fn rank_vocab(&self) -> usize {
        crate::plan::vocab_per_rank()
    }

    fn project(
        &self,
        route: Route,
        weight: DraftWeight,
        input: Deviceptr,
        out: Deviceptr,
        width: usize,
        inner: usize,
        rows: usize,
    ) -> Result<(), BackendError> {
        // Every route keeps the row GEMV's bits (the exact tiles past its batch): the drafter's
        // sums are f32 over its rows as they are, and the bulk tiles would quantise the
        // context's injected rows ([Route::Prompt]) to FP8, a type the drafter was not trained
        // with. Its weights are BF16 or their E4M3 form ([DflareDevice::fp8]).
        let _ = route;
        self.tiled(weight, (input, out), (width, inner), rows, true)
    }

    fn fp8(
        &self,
        weight: Deviceptr,
        rows: usize,
        columns: usize,
    ) -> Result<Option<DraftWeight>, String> {
        let Some(stated) = self.device.stated.as_ref() else {
            return Ok(None);
        };
        // An E4M3 matrix pays only where its rows take the tensor cores: the FMA row GEMV reads
        // BF16 as fast.
        if !stated.tiled.fp8_rows_on_tensor_cores() {
            return Ok(None);
        }
        let cuda = self.device.cuda;
        let (code_bytes, scale_bytes) = TiledProjection::weight_bytes(rows, columns);
        let mut total = 0usize;
        let codes = cuda.alloc(code_bytes, &mut total)?;
        let scales = match cuda.alloc(scale_bytes, &mut total) {
            Ok(scales) => scales,
            Err(error) => {
                cuda.free_buffers(&[&codes]);
                return Err(error);
            }
        };
        let quantised = stated
            .tiled
            .quantise_weight(self, weight, (codes, scales), rows, columns)
            .map_err(|error| error.message().to_owned())
            .and_then(|()| cuda.synchronize());
        if let Err(error) = quantised {
            cuda.free_buffers(&[&codes, &scales]);
            return Err(error);
        }
        Ok(Some(DraftWeight {
            pointer: codes,
            scales: Some(scales),
        }))
    }

    fn sum(&self, pointer: Deviceptr, elements: usize) -> Result<(), BackendError> {
        let (world, rank) = (self.world(), self.rank());
        if world == 1 {
            return Ok(());
        }
        if self.device.device_exchange().is_none() {
            return Err(fail(format!(
                "a sum of {elements} drafter values over {world} ranks needs the device exchange"
            )));
        }
        let parts = self.parts;
        if !elements.is_multiple_of(4) {
            return Err(fail(format!(
                "a sum of {elements} drafter values: the slots hold whole groups of four"
            )));
        }
        let cuda = self.device.cuda;
        // A round's blocks sum side by side: as many of them an exchange as its slot holds.
        let mut done = 0;
        while done < elements {
            let take = parts.widest.min(elements - done);
            let bytes = take * 4;
            let values = Deviceptr(pointer.0 + (done * 4) as u64);
            let mine = Deviceptr(parts.gather.0 + (rank * bytes) as u64);
            cuda.copy_dtod_async(&mine, &values, bytes).map_err(fail)?;
            self.device
                .exchange_slots(parts.gather.0, 2 * take, rank, "drafter sum")
                .map_err(fail)?;
            self.call(
                parts.sum_slots,
                calls::sum_slots(values.0, parts.gather.0, take, rank, world),
            )?;
            done += take;
        }
        Ok(())
    }

    fn embed_normed(&self, local: u32, out: Deviceptr) -> Result<(), BackendError> {
        let parts = self.parts;
        let dim = self.device.dim;
        let id = self.rank() * self.rank_vocab() + local as usize;
        let id = u32::try_from(id).map_err(fail)?;
        self.call(
            parts.embed,
            calls::embed(parts.table.0, parts.staging.0, id, (dim, dim)),
        )?;
        let stated = self
            .device
            .stated
            .as_ref()
            .ok_or_else(|| fail("no stated device"))?;
        let StatedResidual::Block(stack) = &stated.residual else {
            return Err(fail(
                "the drafter's anchor takes the block-residual stack's embedding norm",
            ));
        };
        stack.norm.run(
            self,
            calls::RmsNorm::new(parts.staging.0, parts.embed_norm.0, out.0, dim, parts.eps),
            1,
        )
    }
}

/// The lane memory a drafter's state takes ([super::lanes::DflareLane]).
pub(super) struct DflareLaneNeeds {
    /// Each drafter layer's ring rows, and whether it is a whole-context ring (a full layer's,
    /// position-addressed) or a window's (addressed modulo its rows, touched whole).
    pub(super) rings: Vec<(usize, bool)>,
    /// The bytes one ring row takes (its keys; its values as many).
    pub(super) ring_row_bytes: usize,
    /// The feature rows a lane keeps (position modulo this many) and the bytes of one.
    pub(super) feature_rows: usize,
    pub(super) feature_bytes: usize,
}

/// A lane's drafter pointers: each layer's (keys, values) ring and its feature rows.
#[derive(Clone, Debug, Default)]
pub(super) struct DflareLanePointers {
    pub(super) rings: Vec<(u64, u64)>,
    pub(super) features: u64,
}

/// A lane's drafter state and its feature rows, and whether the rows are its own allocation
/// rather than the lane's memory.
struct LaneState {
    state: DraftState,
    features: Deviceptr,
    owned: bool,
}

/// The drafter on this rank: the shared body's weights, the walks' tap sink, and each lane's
/// state.
pub(super) struct DflareDraft {
    model: DraftModel,
    parts: ArmParts,
    sink: TapSink,
    sizes: StateSizes,
    /// Per lane, its state and its feature rows; with no lanes attached the single sequence's,
    /// whose rings and feature rows are its own (`owned`).
    states: RefCell<BTreeMap<usize, LaneState>>,
    /// The drafting rounds' scratch, as many blocks as the widest round so far.
    scratch: RefCell<Option<BlockScratch>>,
    allocations: Vec<Deviceptr>,
}

impl DflareDraft {
    /// Loads the drafter `config` describes from `directory` onto this rank, with a tap sink of
    /// `max_rows` rows (the widest pass a walk taps).
    ///
    /// # Errors
    /// A stack this drafter cannot read (not the block-residual one, no embedding norm, a tap
    /// layer past its layers), the shared body's refusal, or an allocation.
    pub(super) fn open(
        device: &DeviceLayer<'_>,
        rows: &RowsState,
        arena: &sparkflash_device::arena::ResidentArena,
        (directory, config): (&Path, &DflareConfig),
        max_rows: usize,
    ) -> Result<Self, String> {
        let cuda = device.cuda;
        let values = crate::plan::description().values();
        let stated = device
            .stated
            .as_ref()
            .ok_or("stated dflare: no stated device")?;
        let StatedResidual::Block(stack) = &stated.residual else {
            return Err(
                "stated dflare: the drafter taps the block-residual stack's streams, and this \
                 stack's residual is another"
                    .to_owned(),
            );
        };
        let embed_norm = stack
            .embed_norm
            .ok_or("stated dflare: the drafter's anchor takes an embedding norm the stack lacks")?;
        if let Some(layer) = config
            .target_layer_ids
            .iter()
            .take(sparkflash_ops::dflare::FINAL_TAP)
            .find(|&&layer| layer >= values.n_layers)
        {
            return Err(format!(
                "stated dflare: tap layer {layer} is past the stack's {} layers",
                values.n_layers
            ));
        }
        let head = super::stated::slice(arena, sparkflash_engine::tensor::STACK_TENSORS.head)?;
        let rank_vocab = crate::plan::vocab_per_rank();
        if head.bytes != rank_vocab * device.dim * 2 {
            return Err(format!(
                "stated dflare: head.weight holds {} bytes, not [{rank_vocab}, {}] BF16",
                head.bytes, device.dim
            ));
        }
        let [sum_slots, embed] = KernelTable {
            image: Image::Token,
            symbols: [
                ("token_sum_slots", Precision::Bf16),
                ("token_embed", Precision::Bf16),
            ],
        }
        .load(cuda)?;
        let mut allocations = Vec::new();
        let mut alloc = |bytes: usize| -> Result<Deviceptr, String> {
            let ptr = cuda.alloc(bytes.max(4), &mut 0)?;
            allocations.push(ptr);
            Ok(ptr)
        };
        let world = device.routed_geometry.world;
        let block = config.block_size;
        // One exchange of a sum: whole blocks' rows of the hidden, as many as the widest slot an
        // exchange round carries (the hidden times [super::rows::R_MAX] as BF16) holds, and at
        // the least one block's, or every rank's pick slots.
        let block_sum = block * device.dim;
        let round = device.dim * super::rows::R_MAX / 2;
        let widest = (block_sum * (round / block_sum).max(1))
            .max(world * 4)
            .next_multiple_of(4);
        let parts = ArmParts {
            sum_slots,
            embed,
            table: super::stated_draft::resolve_embed_table(device, arena)?,
            embed_norm,
            eps: values.norm_eps as f32,
            staging: alloc(device.dim * 4)?,
            gather: alloc(world * widest * 4)?,
            widest,
        };
        let target = DflareTarget {
            hidden: values.dim,
            layers: values.n_layers,
            vocab: values.vocab_size,
            valid_vocab: match values.unpadded_vocab {
                0 => values.vocab_size,
                unpadded => unpadded,
            },
            final_logit_softcap: values.logit_softcap.map(|cap| cap as f32),
            head: head.ptr,
        };
        let model = {
            let arm = Arm {
                device,
                rows,
                parts: &parts,
            };
            // The full layers' window the profile states (speculation.draft_window): a count
            // of positions, refused when it is zero (no window reads nothing).
            let window = sparkflash_model::active_profile().speculation.draft_window;
            if window == Some(0) {
                return Err(
                    "speculation.draft_window (SPARKFLASH_DRAFT_WINDOW) is 0: state a positive \
                     count of positions, or unset it for the whole context"
                        .to_owned(),
                );
            }
            DraftModel::load(&arm, config, target, directory, window)?
        };
        let taps = alloc(model.tap_bytes(max_rows))?;
        let sink = model.tap_sink(taps, max_rows);
        // A local layer's ring keeps a block past its window: a verify's rows past the kept one.
        let sizes = StateSizes {
            context: device.max_positions,
            prompt_chunk: model.max_depth() + 1,
            rewind: true,
        };
        Ok(Self {
            model,
            parts,
            sink,
            sizes,
            states: RefCell::new(BTreeMap::new()),
            scratch: RefCell::new(None),
            allocations,
        })
    }

    /// The drafts a block holds past its anchor.
    pub(super) fn block_size(&self) -> usize {
        self.model.max_depth()
    }

    /// The sink the walks tap every row of a pass into.
    pub(super) fn sink(&self) -> TapSink {
        self.sink
    }

    /// The feature rows a lane keeps: a block's, the most rows a verify runs past a kept one.
    fn feature_rows(&self) -> usize {
        self.model.max_depth() + 1
    }

    /// The lane memory each lane's state takes.
    pub(super) fn lane_needs(&self) -> DflareLaneNeeds {
        DflareLaneNeeds {
            rings: self
                .model
                .ring_rows(self.sizes)
                .into_iter()
                .zip(self.model.whole_context_rings())
                .collect(),
            ring_row_bytes: self.model.ring_row_bytes(),
            feature_rows: self.feature_rows(),
            feature_bytes: self.model.feature_bytes(),
        }
    }

    /// The lane a segment's or a block's `lane` names: a single-sequence step's implicit one is
    /// the selected lane's.
    fn lane(device: &DeviceLayer<'_>, lane: usize) -> usize {
        match (lane, device.lanes.as_ref()) {
            (super::lanes::NO_LANE, Some(lanes)) => lanes.selected,
            _ => lane,
        }
    }

    /// Scratch for a round of `blocks` blocks: the one at hand, or a wider one in its place (no
    /// launch reads the old one: a round ends drained).
    fn reserve(&self, arm: &Arm<'_, '_>, blocks: usize) -> Result<(), String> {
        let mut scratch = self.scratch.borrow_mut();
        if scratch.as_ref().is_some_and(|held| held.blocks() >= blocks) {
            return Ok(());
        }
        if let Some(held) = scratch.take() {
            let cuda = arm.device.cuda;
            cuda.synchronize()?;
            let [arena] = held.buffers();
            cuda.free_buffers(&[&arena]);
        }
        *scratch = Some(BlockScratch::allocate(arm, &self.model, blocks)?);
        Ok(())
    }

    /// Lane `lane`'s state, opened on first use over the lane's rings and features (the single
    /// sequence's over its own arena), and its feature rows.
    fn with_state<T>(
        &self,
        arm: &Arm<'_, '_>,
        lane: usize,
        run: impl FnOnce(&mut DraftState, Deviceptr) -> Result<T, String>,
    ) -> Result<T, String> {
        let device = arm.device;
        let lane = Self::lane(device, lane);
        let mut states = self.states.borrow_mut();
        if let std::collections::btree_map::Entry::Vacant(vacant) = states.entry(lane) {
            let pointers = device
                .lanes
                .as_ref()
                .filter(|lanes| lane < lanes.count())
                .and_then(|lanes| lanes.pointers(lane).dflare);
            let (rings, features, owned) = match pointers {
                Some(lane) => (
                    lane.rings
                        .iter()
                        .map(|&(keys, values)| Some((Deviceptr(keys), Deviceptr(values))))
                        .collect::<Vec<_>>(),
                    Deviceptr(lane.features),
                    false,
                ),
                None => {
                    let bytes = self.feature_rows() * self.model.feature_bytes();
                    let features = device.cuda.alloc(bytes, &mut 0)?;
                    device.cuda.memset_d8_async(features, 0, bytes)?;
                    (Vec::new(), features, true)
                }
            };
            let state = DraftState::allocate_in(arm, &self.model, (&rings, None), self.sizes)?;
            vacant.insert(LaneState {
                state,
                features,
                owned,
            });
        }
        let entry = states.get_mut(&lane).expect("opened above");
        run(&mut entry.state, entry.features)
    }

    /// Takes `state` to `position`, the row its next rows or block start at: from zero, or back
    /// or on to a row its lane's memory holds (a verify's kept row, a checkpoint's, an adopted
    /// prefix's end), the feature the walk kept for the row before it.
    fn align(
        &self,
        cuda: &Cuda,
        state: &mut DraftState,
        features: Deviceptr,
        position: usize,
    ) -> Result<(), String> {
        if position == state.committed() {
            return Ok(());
        }
        if position == 0 {
            state.reset();
            return Ok(());
        }
        let bytes = self.model.feature_bytes();
        let row = (position - 1) % self.feature_rows();
        let (feature, _) = state.feature(&self.model);
        cuda.copy_dtod_async(
            &feature,
            &Deviceptr(features.0 + (row * bytes) as u64),
            bytes,
        )?;
        state.resume(position);
        Ok(())
    }

    /// The walked rows `p0..p0 + n` (the step's segments over the sink's rows) into each
    /// sequence's context, and the features of each segment's last rows into its lane.
    ///
    /// # Errors
    /// A device failure, or rows past the sink.
    pub(super) fn seed(
        &self,
        device: &DeviceLayer<'_>,
        rows: &RowsState,
        p0: usize,
        n: usize,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let arm = Arm {
            device,
            rows,
            parts: &self.parts,
        };
        let model = &self.model;
        let keep = self.feature_rows();
        let bytes = model.feature_bytes();
        for seg in device.step_segs(p0, n) {
            if seg.row0 + seg.n > self.sink.rows() {
                return Err(format!(
                    "stated dflare: rows {}..{} past the {}-row tap sink",
                    seg.row0,
                    seg.row0 + seg.n,
                    self.sink.rows()
                ));
            }
            self.with_state(&arm, seg.lane, |state, features| {
                self.align(device.cuda, state, features, seg.p0)?;
                state
                    .inject_from(&arm, model, self.sink.row(seg.row0), seg.n, seg.p0)
                    .map_err(|error| format!("stated dflare inject: {error}"))?;
                // The last rows' features, each at its position modulo the rows a lane keeps.
                for at in seg.n.saturating_sub(keep)..seg.n {
                    let slot = (seg.p0 + at) % keep;
                    DraftState::features(
                        &arm,
                        model,
                        self.sink.row(seg.row0 + at),
                        1,
                        Deviceptr(features.0 + (slot * bytes) as u64),
                    )
                    .map_err(|error| format!("stated dflare features: {error}"))?;
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Each block's `k` drafts and the probability the drafter gave each, in block order (every
    /// rank the same blocks in the same order: each draft's sums are the group's). The blocks
    /// draft a round together, up to [ROUND_BLOCKS] of them and a lane once a round: one pass of
    /// the drafter over every block's rows, its weights and the head read once.
    ///
    /// # Errors
    /// A device failure, or a block whose anchor the lane's context does not reach.
    pub(super) fn draft_blocks(
        &self,
        device: &DeviceLayer<'_>,
        rows: &RowsState,
        blocks: &[DraftBlock],
        k: usize,
    ) -> Result<Vec<Drafts>, String> {
        let arm = Arm {
            device,
            rows,
            parts: &self.parts,
        };
        let mut out = Vec::with_capacity(blocks.len());
        let mut rest = blocks;
        while !rest.is_empty() {
            let mut lanes: Vec<usize> = Vec::new();
            for block in rest.iter().take(ROUND_BLOCKS) {
                let lane = Self::lane(device, block.lane);
                if lanes.contains(&lane) {
                    break;
                }
                lanes.push(lane);
            }
            let (round, later) = rest.split_at(lanes.len());
            rest = later;
            for block in round {
                self.with_state(&arm, block.lane, |state, features| {
                    if block.d > state.committed() || block.d == 0 {
                        return Err(format!(
                            "stated dflare: a block at {} past the lane's context of {}",
                            block.d,
                            state.committed()
                        ));
                    }
                    self.align(device.cuda, state, features, block.d)
                })?;
            }
            self.reserve(&arm, round.len())?;
            let states = self.states.borrow();
            let scratch = self.scratch.borrow();
            let scratch = scratch.as_ref().ok_or("stated dflare: no round scratch")?;
            let round: Vec<RoundBlock<'_>> = round
                .iter()
                .zip(&lanes)
                .map(|(block, lane)| {
                    let (inv_t, seed) = block.sampler.draft_noise();
                    RoundBlock {
                        state: &states[lane].state,
                        anchor: block.anchor,
                        noise: (inv_t != 0 || seed != 0)
                            .then(|| (f32::from_bits(inv_t as u32), seed)),
                    }
                })
                .collect();
            out.extend(
                scratch
                    .draft(&arm, &self.model, &round, k)
                    .map_err(|error| format!("stated dflare draft: {error}"))?,
            );
        }
        DflareDevice::check_device(&arm)?;
        Ok(out)
    }

    pub(super) fn release(mut self, cuda: &Cuda) {
        if let Some(scratch) = self.scratch.get_mut().take() {
            let [arena] = scratch.buffers();
            cuda.free_buffers(&[&arena]);
        }
        for entry in std::mem::take(self.states.get_mut()).into_values() {
            let [arena] = entry.state.buffers();
            cuda.free_buffers(&[&arena]);
            if entry.owned {
                cuda.free_buffers(&[&entry.features]);
            }
        }
        self.model.free(cuda);
        let borrowed: Vec<&Deviceptr> = self.allocations.iter().collect();
        cuda.free_buffers(&borrowed);
    }
}
