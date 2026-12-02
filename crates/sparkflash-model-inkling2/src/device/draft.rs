// Copyright (c) 2026 Hunter L. Allen
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Inkling-2-Small's DSpark drafter on this arm: the shared DFlare body
//! ([sparkflash_ops::dflare]) over the arm's launches, BF16 projections and group sums. The
//! checkpoint's `mtp.safetensors` is a block of eight rows through five bidirectional layers over
//! the target's fused taps, then the `rnn_hidden` Markov head that turns the block's rows into up
//! to seven drafts; the forward is written up in docs/models/inkling2-small-drafter.md.
//!
//! This file holds only what the arm owns: the drafter's configuration from the checkpoint's,
//! the check that every tap layer is a layer of this schedule, the full layers' window from
//! [DRAFT_WINDOW_ENV], the target's head slice, and the sizes a session's state is planned for.
//!
//! Attribution: see [sparkflash_ops::dflare] and the root NOTICE.

use std::path::Path;

pub use sparkflash_ops::dflare::DRAFT_FILE;
use sparkflash_ops::dflare::{
    DflareConfig, DflareDevice, DflareTarget, Route, StateSizes, TAPS, full_window,
};
pub(super) use sparkflash_ops::dflare::{DraftModel, DraftState, FINAL_TAP, TapSink};

use super::chunk::{device_error, exchange_sum, project};
use super::*;

/// A window for the drafter's full-attention layers: unset or `full` (the default) reads the
/// whole context, a count of positions reads only that many before the block, as a local layer
/// does. The drafter only proposes tokens, so the window moves acceptance, never an emitted
/// token. Anything else is refused.
pub(crate) const DRAFT_WINDOW_ENV: &str = "SPARKFLASH_INKLING_DRAFT_WINDOW";

/// The arm's side of the drafter: every launch on the context's null stream, the projections on
/// the arm's own walks, the sums on its exchange.
impl DflareDevice for Shared {
    fn cuda(&self) -> &Cuda {
        &self.cuda
    }

    fn rank(&self) -> usize {
        self.exchange.rank()
    }

    fn world(&self) -> usize {
        self.exchange.world()
    }

    fn rank_vocab(&self) -> usize {
        self.plan.rank_vocab()
    }

    fn gemv(
        &self,
        weight: Deviceptr,
        input: Deviceptr,
        out: Deviceptr,
        rows: usize,
        columns: usize,
    ) -> Result<(), String> {
        Self::gemv(self, weight, input, out, rows, columns)
    }

    fn gemv_batch(
        &self,
        weight: Deviceptr,
        input: Deviceptr,
        out: Deviceptr,
        rows: usize,
        columns: usize,
        batch: usize,
    ) -> Result<(), String> {
        Self::gemv_batch(self, weight, input, out, rows, columns, batch, 1)
    }

    fn project(
        &self,
        route: Route,
        weight: Deviceptr,
        input: Deviceptr,
        out: Deviceptr,
        width: usize,
        inner: usize,
        rows: usize,
    ) -> Result<(), BackendError> {
        // A row a launch of its own (the fold), or the walk the target's prompt takes at these
        // rows: a draft block's few rows stay on the GEMV walk.
        let walk = match route {
            Route::Prompt if rows > sparkflash_ops::dflare::BATCH_ROWS => self.prefill_walk,
            Route::Rows | Route::Prompt => PrefillWalk::Chunk,
        };
        project(self, walk, weight, input, out, width, inner, rows)
    }

    fn sum(&self, pointer: Deviceptr, elements: usize) -> Result<(), BackendError> {
        exchange_sum(self, pointer, elements)
    }

    fn embed_normed(&self, local: u32, out: Deviceptr) -> Result<(), BackendError> {
        let prologue = self.plan.prologue();
        let (Some(table), Some(norm)) = (
            step_weight(prologue, Op::Embed, None),
            step_weight(
                prologue,
                Op::RmsNorm,
                Some(Target::Norm(NormRole::Embedding)),
            ),
        ) else {
            return Err(device_error(
                "the schedule has no embedding and embedding norm for the drafter's anchor",
            ));
        };
        let hidden = self.hidden();
        let (table, norm) = (
            self.weights.get(table).pointer,
            self.weights.get(norm).pointer,
        );
        Embed::new(self.kernels.embed, table, hidden, 1)?.row(self, out, local)?;
        self.rmsnorm(out, norm, out, 1, hidden)
            .map_err(device_error)
    }

    fn check_device(&self) -> Result<(), String> {
        self.exchange.check_device()
    }
}

/// The weight index the first `op` step names (at `target`, when one is given), for the drafter's
/// reuse of the target's tensors.
fn step_weight(steps: &[Step], op: Op, target: Option<Target>) -> Option<usize> {
    steps
        .iter()
        .find(|step| step.op == op && target.is_none_or(|target| step.target == target))
        .and_then(|step| step.weights.first().copied())
}

/// Loads the drafter from `directory`'s [DRAFT_FILE] onto this rank, once every tap layer is a
/// layer of this schedule and the anchor's embedding is one the schedule holds.
///
/// # Errors
/// A checkpoint with no drafter configuration, a tap layer this schedule does not walk, a window
/// [DRAFT_WINDOW_ENV] does not name, or the shared body's refusal.
pub(super) fn load(shared: &Shared, directory: &Path) -> Result<DraftModel, String> {
    let config = &shared.config;
    let mtp = config
        .mtp
        .as_ref()
        .ok_or("this checkpoint's config describes no DSpark drafter (mtp_config)")?;
    let dflare = DflareConfig {
        num_hidden_layers: mtp.num_hidden_layers,
        hidden_size: mtp.hidden_size,
        num_attention_heads: mtp.num_attention_heads,
        num_key_value_heads: mtp.num_key_value_heads,
        head_dim: mtp.head_dim,
        intermediate_size: mtp.intermediate_size,
        local_layer_ids: mtp.local_layer_ids.clone(),
        sliding_window_size: mtp.sliding_window_size,
        block_size: mtp.block_size,
        markov_rank: mtp.markov_rank,
        target_layer_ids: mtp.target_layer_ids.clone(),
        rope_theta: mtp.rope_theta,
        rms_norm_eps: mtp.rms_norm_eps,
    };
    let ids = &mtp.target_layer_ids;
    if ids.len() == TAPS {
        for layer in &ids[..FINAL_TAP] {
            if !shared
                .plan
                .layers()
                .iter()
                .any(|schedule| schedule.index == *layer)
            {
                return Err(format!("tap layer {layer} is not a layer of this schedule"));
            }
        }
    }
    let window = full_window(
        DRAFT_WINDOW_ENV,
        std::env::var(DRAFT_WINDOW_ENV).ok().as_deref(),
    )?;
    let prologue = shared.plan.prologue();
    step_weight(prologue, Op::Embed, None).ok_or("the schedule embeds no token")?;
    step_weight(
        prologue,
        Op::RmsNorm,
        Some(Target::Norm(NormRole::Embedding)),
    )
    .ok_or("the schedule has no embedding norm")?;
    let head = step_weight(
        shared.plan.epilogue(),
        Op::Gemv,
        Some(Target::Project(Projection::Head)),
    )
    .ok_or("the schedule has no head")?;
    let target = DflareTarget {
        hidden: config.hidden_size,
        layers: config.num_hidden_layers,
        vocab: config.vocab_size,
        valid_vocab: config.unpadded_vocab_size,
        final_logit_softcap: config.final_logit_softcap.map(|cap| cap as f32),
        head: shared.weights.get(head).pointer,
    };
    DraftModel::load(shared, &dflare, target, directory, window)
}

/// A session's drafter state on this rank: its rings for the arm's context, its tap buffer for
/// the widest prompt chunk, a local layer's ring a chunk past its window when sessions rewind.
///
/// # Errors
/// The allocation.
pub(super) fn allocate(
    shared: &Shared,
    model: &DraftModel,
    lane: &[Option<(Deviceptr, Deviceptr)>],
) -> Result<DraftState, String> {
    DraftState::allocate(
        shared,
        model,
        lane,
        StateSizes {
            context: shared.context,
            prompt_chunk: shared.prefill_chunk,
            rewind: shared.rewind,
        },
    )
}
