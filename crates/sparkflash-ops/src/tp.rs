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

//! The two-shot all-reduce both tensor-parallel arms run, and the row sums a sharded arm takes
//! its branch partials through ([RowSums]).

use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr, RunStream};
use sparkflash_model::BackendError;
use sparkflash_weights::tp::{TpRuntime, Wire};

use crate::calls::{self, Call};

/// How one sum of a rank's partial rows over the world runs ([RowSums::leg]). Every leg adds
/// each element's partials in ascending rank order from 0.0, so the three give the same bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SumLeg {
    /// Over the host seam: the partials copied back, summed by the collective and copied up.
    Host,
    /// The two-shot device all-reduce ([reduce_two_shot]), half the one-shot's bytes.
    TwoShot,
    /// One device exchange of every rank's partials into the slots, then `token_sum_slots`.
    OneShot,
}

/// The collective a sharded arm sums its row partials with: after a row-parallel projection
/// (an attention output, an MLP's down, an expert's) each rank holds a partial of every hidden
/// row, and the sum makes the residual the same bits on every rank, so every replicated decision
/// (the router's top-k, the token) agrees without a second collective.
///
/// The partials travel on the device when the collective has a device leg ([Wire::F32] only:
/// a leg that rounds another way is refused rather than summed as if it did not), two-shot from
/// [sparkflash_weights::tp::two_shot_rows] rows on and one-shot below; else over the host seam.
pub struct RowSums {
    runtime: TpRuntime,
    device_leg: bool,
    two_shot_rows: usize,
    /// Every peer's partial rows of one sum, `[world][rows][hidden]` floats, when the device leg
    /// gathers into them.
    slots: Option<Deviceptr>,
    rows: usize,
    hidden: usize,
}

impl RowSums {
    /// The sums over `runtime` of up to `rows` rows of `hidden` floats; `owner` names the arm in
    /// a refusal. The slots are the caller's to give back ([Self::release]).
    ///
    /// # Errors
    /// A device leg on another wire than [Wire::F32], a row the float4 sum cannot take, a
    /// `SPARKFLASH_TWO_SHOT_ROWS` that is not a count, or the slots allocation.
    pub fn new(
        cuda: &Cuda,
        runtime: TpRuntime,
        rows: usize,
        hidden: usize,
        owner: &'static str,
    ) -> Result<Self, BackendError> {
        let device_leg = match runtime.device_wire() {
            None => false,
            Some(Wire::F32) => true,
            Some(wire) => {
                return Err(BackendError::new(
                    owner,
                    format!(
                        "the collective's device leg sums on the {wire:?} wire; this arm sums only \
                         Wire::F32"
                    ),
                ));
            }
        };
        if device_leg && !hidden.is_multiple_of(4) {
            return Err(BackendError::new(
                owner,
                format!("a {hidden}-wide row is not whole float4s, which the device sum adds"),
            ));
        }
        let two_shot_rows = sparkflash_weights::tp::two_shot_rows()
            .map_err(|error| BackendError::new(owner, error.to_string()))?;
        let slots = if device_leg {
            Some(
                cuda.alloc(runtime.world() * rows * hidden * 4, &mut 0)
                    .map_err(|error| BackendError::new(owner, error))?,
            )
        } else {
            None
        };
        Ok(Self {
            runtime,
            device_leg,
            two_shot_rows,
            slots,
            rows,
            hidden,
        })
    }

    /// The collective.
    #[must_use]
    pub const fn runtime(&self) -> &TpRuntime {
        &self.runtime
    }

    /// Whether the partials travel on the devices rather than over the host seam.
    #[must_use]
    pub const fn device_leg(&self) -> bool {
        self.device_leg
    }

    /// The most rows one sum takes: the slots' rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Every peer's partial rows, `[world][rows][hidden]` floats, on a device leg.
    #[must_use]
    pub const fn slots(&self) -> Option<Deviceptr> {
        self.slots
    }

    /// The one-shot leg's exchange alone: every peer's `bytes` at `partial` gathered into the
    /// slots on the raw `stream`, for a caller that sums them in a kernel of its own (an inject
    /// that folds the slots in rank order). The slots are returned.
    ///
    /// # Errors
    /// No device leg, more bytes than one peer's slot holds, or a collective failure.
    pub fn gather(
        &self,
        stream: u64,
        partial: Deviceptr,
        bytes: usize,
    ) -> Result<Deviceptr, BackendError> {
        let Some(slots) = self.slots else {
            return Err(BackendError::new(
                "tp",
                "a device gather over a collective with no device leg",
            ));
        };
        if bytes > self.rows * self.hidden * 4 {
            return Err(BackendError::new(
                "tp",
                format!("{bytes} bytes do not fit the collective's slots"),
            ));
        }
        self.runtime
            .exchange_on_device(stream, partial.0, slots.0, bytes)
            .map_err(collective_error)?;
        Ok(slots)
    }

    /// Gives the slots back.
    pub fn release(&mut self, cuda: &Cuda) {
        if let Some(slots) = self.slots.take() {
            cuda.free_buffers(&[&slots]);
        }
    }

    /// The leg a sum of `rows` rows takes.
    ///
    /// # Errors
    /// More rows than the slots hold.
    pub fn leg(&self, rows: usize) -> Result<SumLeg, BackendError> {
        self.leg_width(rows, self.hidden)
    }

    /// The leg a sum of `rows` rows of `width` floats takes: a row as wide as the residual
    /// ([Self::leg]), or a body's own narrower or wider rows within the slots' floats.
    ///
    /// # Errors
    /// More floats than the slots hold, or on a device leg a row that is not whole float4s.
    pub fn leg_width(&self, rows: usize, width: usize) -> Result<SumLeg, BackendError> {
        if !self.device_leg {
            return Ok(SumLeg::Host);
        }
        if rows * width > self.rows * self.hidden {
            return Err(BackendError::new(
                "tp",
                format!(
                    "a sum of {rows} rows of {width} floats is wider than the {} rows of {} the \
                     collective's slots hold",
                    self.rows, self.hidden
                ),
            ));
        }
        if !width.is_multiple_of(4) {
            return Err(BackendError::new(
                "tp",
                format!("a {width}-wide row is not whole float4s, which the device sum adds"),
            ));
        }
        Ok(
            if takes_two_shots(self.two_shot_rows, rows, rows * width, self.runtime.world()) {
                SumLeg::TwoShot
            } else {
                SumLeg::OneShot
            },
        )
    }

    /// Sums `rows` rows of partials at `partial` over the world, in place, on `stream` (`None`:
    /// the context's null stream, which the host leg's copies wait on). `launch` queues the
    /// `token_sum_slots` call it is handed on the same stream.
    ///
    /// # Errors
    /// As [Self::leg], a collective or copy failure, or whatever `launch` reports.
    pub fn sum(
        &self,
        cuda: &Cuda,
        stream: Option<&RunStream>,
        partial: Deviceptr,
        rows: usize,
        launch: impl Fn(Call<5>) -> Result<(), BackendError>,
    ) -> Result<(), BackendError> {
        self.sum_width(cuda, stream, partial, rows, self.hidden, launch)
    }

    /// [Self::sum] for `rows` rows of `width` floats each: a body's own rows, such as a lookup's
    /// heads split over the group, summed in the same rank order.
    ///
    /// # Errors
    /// As [Self::leg_width], a collective or copy failure, or whatever `launch` reports.
    pub fn sum_width(
        &self,
        cuda: &Cuda,
        stream: Option<&RunStream>,
        partial: Deviceptr,
        rows: usize,
        width: usize,
        launch: impl Fn(Call<5>) -> Result<(), BackendError>,
    ) -> Result<(), BackendError> {
        let count = rows * width;
        let (rank, world) = (self.runtime.rank(), self.runtime.world());
        let raw = stream.map_or(0, RunStream::raw);
        let device = |error: String| BackendError::new("tp", error);
        match (self.leg_width(rows, width)?, self.slots) {
            (SumLeg::Host, _) => host_sum(cuda, stream, &self.runtime, partial, count),
            (SumLeg::TwoShot, Some(slots)) => {
                reduce_two_shot(&self.runtime, raw, partial, slots, count, |mine, chunk| {
                    launch(calls::sum_slots(mine.0, slots.0, chunk, rank, world))
                })
            }
            (SumLeg::OneShot, Some(_)) => {
                let slots = self.gather(raw, partial, count * 4)?;
                launch(calls::sum_slots(partial.0, slots.0, count, rank, world))
            }
            (_, None) => Err(device("a device leg without its slots".to_owned())),
        }
    }
}

/// The host leg: `count` floats of partials at `partial` copied back on `stream` (`None`: the
/// null stream), summed by the collective's host all-reduce and copied up in place.
///
/// # Errors
/// A copy or collective failure.
pub fn host_sum(
    cuda: &Cuda,
    stream: Option<&RunStream>,
    runtime: &TpRuntime,
    partial: Deviceptr,
    count: usize,
) -> Result<(), BackendError> {
    let device = |error: String| BackendError::new("tp", error);
    let mut bytes = vec![0u8; count * 4];
    match stream {
        Some(stream) => cuda.copy_dtoh_on(stream, &mut bytes, &partial),
        None => cuda.copy_dtoh(&mut bytes, &partial),
    }
    .map_err(device)?;
    let mut values: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect();
    runtime.all_reduce(&mut values).map_err(collective_error)?;
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    match stream {
        Some(stream) => cuda.copy_htod_on(stream, &partial, &bytes),
        None => cuda.copy_htod(&partial, &bytes),
    }
    .map_err(device)
}

/// Whether a device-leg sum of `rows` rows (`count` floats over `world` ranks) takes two shots:
/// at least `two_shot_rows` rows ([sparkflash_weights::tp::two_shot_rows], 0 for never) that
/// split into whole float4 chunks a rank.
#[must_use]
pub fn takes_two_shots(two_shot_rows: usize, rows: usize, count: usize, world: usize) -> bool {
    two_shot_rows > 0 && rows >= two_shot_rows && splits_two_shot(count, world)
}

/// Whether count floats split over world ranks into whole float4 chunks.
#[must_use]
pub fn splits_two_shot(count: usize, world: usize) -> bool {
    world > 1 && count.is_multiple_of(4 * world)
}

/// The device leg a two-shot sum moves its words on: [TpRuntime], or an arm's own exchange.
/// Both calls are collective and move words unchanged, under [TpRuntime::scatter_on_device]'s
/// and [TpRuntime::exchange_on_device]'s contracts.
pub trait DeviceLeg {
    /// This rank.
    fn rank(&self) -> usize;

    /// The ranks.
    fn world(&self) -> usize;

    /// Chunk `peer` of the `world` chunks of the `bytes` at `send` to `peer`, and every peer's
    /// chunk `rank` to `slots + peer * bytes / world`, enqueued on `stream`.
    ///
    /// # Errors
    /// A leg that cannot enqueue it.
    fn scatter(&self, stream: u64, send: u64, slots: u64, bytes: usize) -> Result<(), String>;

    /// This rank's `bytes` at `send` into every peer's `slots + rank * bytes`, enqueued on
    /// `stream`.
    ///
    /// # Errors
    /// A leg that cannot enqueue it.
    fn exchange(&self, stream: u64, send: u64, slots: u64, bytes: usize) -> Result<(), String>;
}

impl DeviceLeg for TpRuntime {
    fn rank(&self) -> usize {
        Self::rank(self)
    }

    fn world(&self) -> usize {
        Self::world(self)
    }

    fn scatter(&self, stream: u64, send: u64, slots: u64, bytes: usize) -> Result<(), String> {
        self.scatter_on_device(stream, send, slots, bytes)
            .map_err(|error| error.to_string())
    }

    fn exchange(&self, stream: u64, send: u64, slots: u64, bytes: usize) -> Result<(), String> {
        self.exchange_on_device(stream, send, slots, bytes)
            .map_err(|error| error.to_string())
    }
}

/// The two-shot device all-reduce of count floats at partial, in place.
///
/// Every rank's chunk of each peer's partial lands in slots, sum adds them into this rank's own
/// chunk, and the summed chunks are gathered back in place, half the one-shot's bytes.
///
/// # Errors
/// A collective failure, or whatever sum reports.
pub fn reduce_two_shot<L: DeviceLeg + ?Sized>(
    tp: &L,
    stream: u64,
    partial: Deviceptr,
    slots: Deviceptr,
    count: usize,
    sum: impl FnOnce(Deviceptr, usize) -> Result<(), BackendError>,
) -> Result<(), BackendError> {
    let chunk = count / tp.world();
    let mine = reduce_scatter(tp, stream, partial, slots, count, sum)?;
    gather_in_place(tp, stream, partial, mine, chunk * 4)
}

/// The two-shot all-reduce's first half: this rank's chunk summed over the world in place.
///
/// # Errors
/// A collective failure, or whatever sum reports.
pub fn reduce_scatter<L: DeviceLeg + ?Sized>(
    tp: &L,
    stream: u64,
    partial: Deviceptr,
    slots: Deviceptr,
    count: usize,
    sum: impl FnOnce(Deviceptr, usize) -> Result<(), BackendError>,
) -> Result<Deviceptr, BackendError> {
    let chunk = count / tp.world();
    let mine = partial.offset(tp.rank() * chunk * 4);
    tp.scatter(stream, partial.0, slots.0, count * 4)
        .map_err(collective_error)?;
    sum(mine, chunk)?;
    Ok(mine)
}

/// Every rank's `bytes` at `mine`, which is its own slot of `base` (`base + rank * bytes`),
/// exchanged into the peers' slots of `base` in rank order; the own slot is left as it is.
///
/// # Errors
/// A collective failure.
pub fn gather_in_place<L: DeviceLeg + ?Sized>(
    tp: &L,
    stream: u64,
    base: Deviceptr,
    mine: Deviceptr,
    bytes: usize,
) -> Result<(), BackendError> {
    debug_assert_eq!(mine, base.offset(tp.rank() * bytes));
    tp.exchange(stream, mine.0, base.0, bytes)
        .map_err(collective_error)
}

fn collective_error(error: impl std::fmt::Display) -> BackendError {
    BackendError::new("tp", error.to_string())
}
