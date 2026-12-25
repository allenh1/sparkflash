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

//! Which drafts a shared speculative step verifies.
//!
//! Several sequences verify their drafts in one walk. The walk has a row budget, and a draft is
//! worth its row only while the tokens it is expected to add beat what the row costs at the step's
//! token rate. [share_rows] gives each row to the draft likeliest accepted, then keeps the count
//! of rows with the most expected tokens a modelled millisecond. The model is the arm's
//! [StepWall]: DeepSeek's measured two-band line ([BandWall]), or for a mixture of experts whose
//! rows rarely share an expert, the expected union of the experts the rows pick
//! ([ExpertUnionWall]).
//!
//! This was DeepSeek's `share_rows` (`tp4_forward/batch.rs`); it moved here unchanged so every
//! drafting arm shares one decision.

/// What a walk costs: `seqs` sequences, `rows` rows in all (every anchor plus the drafts verified
/// with it), in modelled milliseconds. Only ratios matter to [share_rows].
pub trait StepWall {
    /// The modelled wall of one walk.
    fn ms(&self, seqs: usize, rows: usize) -> f64;
}

/// A linear wall in two bands, `a0 + a1 * rows` up to `band_rows` rows and `b0 + b1 * rows`
/// past them, plus `seq_ms` for each sequence past the first (DeepSeek's fitted step model).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BandWall {
    /// The first band's intercept, in modelled milliseconds.
    pub a0: f64,
    /// The first band's slope a row, in modelled milliseconds.
    pub a1: f64,
    /// The second band's intercept.
    pub b0: f64,
    /// The second band's slope a row.
    pub b1: f64,
    /// The wall each sequence past the first adds.
    pub seq_ms: f64,
    /// The last row count the first band covers; past it the second band's pair applies.
    pub band_rows: usize,
}

impl BandWall {
    /// The rows term alone (ms): the band `rows` falls in.
    #[must_use]
    pub fn rows_ms(&self, rows: usize) -> f64 {
        if rows <= self.band_rows {
            self.a0 + self.a1 * rows as f64
        } else {
            self.b0 + self.b1 * rows as f64
        }
    }
}

impl StepWall for BandWall {
    fn ms(&self, seqs: usize, rows: usize) -> f64 {
        // The per-sequence term is charged past the first: the model's own intercept covers it.
        self.rows_ms(rows) + self.seq_ms * seqs.saturating_sub(1) as f64
    }
}

/// A mixture-of-experts walk whose cost is the experts it reads: `fixed_ms` for everything one
/// row reads whatever its picks (the dense weights, the head, the collectives), `expert_ms` for
/// each distinct expert any row picked, `row_ms` a row, and `seq_ms` a sequence past the first
/// (its own attention walk and draft pass). A row picks `top_k` of `experts` experts, and rows
/// are taken to pick independently, so `rows` rows read `experts * (1 - (1 - top_k/experts)^rows)`
/// distinct experts in expectation: the first rows each bring nearly `top_k` new experts, later
/// ones fewer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExpertUnionWall {
    /// What one row reads whatever its picks: the dense weights, the head, the collectives.
    pub fixed_ms: f64,
    /// The wall each distinct expert any row picked adds.
    pub expert_ms: f64,
    /// The wall a row adds.
    pub row_ms: f64,
    /// The wall each sequence past the first adds: its own attention walk and draft pass.
    pub seq_ms: f64,
    /// How many experts the layer routes over.
    pub experts: usize,
    /// How many experts a row picks.
    pub top_k: usize,
}

impl ExpertUnionWall {
    /// This fit with the checkpoint's expert counts: `experts` routed, `top_k` picked a row.
    /// An arm states its fitted milliseconds once, as a constant with no experts, and every walk
    /// it opens takes the counts from the checkpoint it loaded.
    #[must_use]
    pub const fn with_experts(self, experts: usize, top_k: usize) -> Self {
        Self {
            experts,
            top_k,
            ..self
        }
    }

    /// The distinct experts `rows` rows are expected to read.
    #[must_use]
    pub fn distinct(&self, rows: usize) -> f64 {
        if self.experts == 0 {
            return 0.0;
        }
        let n = self.experts as f64;
        let miss = 1.0 - (self.top_k.min(self.experts) as f64) / n;
        n * (1.0 - miss.powi(i32::try_from(rows).unwrap_or(i32::MAX)))
    }
}

impl StepWall for ExpertUnionWall {
    fn ms(&self, seqs: usize, rows: usize) -> f64 {
        self.fixed_ms
            + self.expert_ms * self.distinct(rows)
            + self.row_ms * rows as f64
            + self.seq_ms * seqs.saturating_sub(1) as f64
    }
}

/// The rule an arm's [`crate::Drafter::budget`] follows: the most rows [`share_rows`] may hand
/// out in one walk of `seqs` members drafting `depth` deep.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftBudget {
    /// Every member's anchor and whole depth, `seqs * (1 + depth)`: the arm's verify has no row
    /// cap of its own, and the members' own chains bound what is shared out.
    AnchorsAndDrafts,
    /// Every member's whole depth, capped so the anchors and the drafts fit one verify pass of
    /// this many rows: `min(seqs * depth, rows - seqs)`.
    OnePass(usize),
}

impl DraftBudget {
    /// The budget for `seqs` members drafting `depth` deep.
    #[must_use]
    pub const fn rows(self, seqs: usize, depth: usize) -> usize {
        match self {
            Self::AnchorsAndDrafts => seqs.saturating_mul(1 + depth),
            Self::OnePass(rows) => {
                let drafts = seqs * depth;
                let room = rows.saturating_sub(seqs);
                if drafts < room { drafts } else { room }
            }
        }
    }

    /// The widest verify the rule allows `seqs` members drafting `depth` deep: every anchor and
    /// every draft the budget hands out. [`Self::AnchorsAndDrafts`] already counts the anchors;
    /// [`Self::OnePass`] counts drafts, so its anchors are added.
    #[must_use]
    pub const fn widest(self, seqs: usize, depth: usize) -> usize {
        match self {
            Self::AnchorsAndDrafts => self.rows(seqs, depth),
            Self::OnePass(_) => seqs + self.rows(seqs, depth),
        }
    }
}

/// Shares up to `budget` verify rows among the sequences' drafts, the likeliest accepted first:
/// each row goes to the sequence whose next draft has the highest chain probability (the lowest
/// sequence on a tie), while that is at least `floor`. A sequence's chain falls with depth, so
/// each count of rows holds the most expected accepted drafts it can; of those counts the step
/// takes the one with the most expected tokens a modelled millisecond (`wall`). `chains[s][j]` is
/// the chance that sequence `s`'s drafts `0..=j` are all accepted.
#[must_use]
pub fn share_rows(
    chains: &[Vec<f64>],
    budget: usize,
    floor: f64,
    wall: &dyn StepWall,
) -> Vec<usize> {
    let seqs = chains.len();
    let mut depths = vec![0usize; seqs];
    let mut order = Vec::with_capacity(budget);
    for _ in 0..budget {
        let mut best: Option<(usize, f64)> = None;
        for (index, (chain, &depth)) in chains.iter().zip(&depths).enumerate() {
            if let Some(&p) = chain.get(depth)
                && p >= floor
                && best.is_none_or(|(_, q)| p > q)
            {
                best = Some((index, p));
            }
        }
        match best {
            Some((index, p)) => {
                depths[index] += 1;
                order.push((index, p));
            }
            None => break,
        }
    }
    if seqs == 0 {
        return depths;
    }
    let mut tokens = seqs as f64;
    let (mut keep, mut best_rate) = (0, tokens / wall.ms(seqs, seqs));
    for (count, &(_, p)) in (1..).zip(&order) {
        tokens += p;
        let rate = tokens / wall.ms(seqs, seqs + count);
        if rate > best_rate {
            (keep, best_rate) = (count, rate);
        }
    }
    depths.fill(0);
    for &(index, _) in &order[..keep] {
        depths[index] += 1;
    }
    depths
}

/// Trims the rows of the sequences marked `capped` so that the step they share costs at most
/// `growth` (a fraction) more than it would if each of them took at most `free` rows: the deepest
/// capped sequence gives up a row at a time, never going under `free`. A sequence's extra rows
/// lengthen every sequence's step, so one sequence's long, likely chain (a copied continuation)
/// may not slow the others by more than that. `depths` are rows past each sequence's anchor.
pub fn cap_rows(
    depths: &mut [usize],
    capped: &[bool],
    free: usize,
    growth: f64,
    wall: &dyn StepWall,
) {
    let seqs = depths.len();
    let rows = |depths: &[usize]| seqs + depths.iter().sum::<usize>();
    let base: usize = seqs
        + depths
            .iter()
            .zip(capped)
            .map(|(&depth, &cap)| if cap { depth.min(free) } else { depth })
            .sum::<usize>();
    let limit = wall.ms(seqs, base) * (1.0 + growth);
    while wall.ms(seqs, rows(depths)) > limit {
        let deepest = depths
            .iter()
            .zip(capped)
            .enumerate()
            .filter(|(_, (depth, cap))| **cap && **depth > free)
            .max_by_key(|(index, (depth, _))| (**depth, std::cmp::Reverse(*index)))
            .map(|(index, _)| index);
        match deepest {
            Some(index) => depths[index] -= 1,
            None => break,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// DeepSeek's unset model: 27 ms for a c=1 step's anchor plus 4 ms a verified row, 2.3 ms a
    /// sequence past the first, in one band.
    const FLAT: BandWall = BandWall {
        a0: 23.0,
        a1: 4.0,
        b0: 23.0,
        b1: 4.0,
        seq_ms: 2.3,
        band_rows: 16,
    };

    #[test]
    fn a_capped_sequence_slows_the_shared_step_by_at_most_the_growth() {
        // Five sequences, one copying 15 rows: 5 anchors + 4 x 3 drafts + 15 = 32 rows, 160.2 ms
        // against 116.2 ms with the copy at 4 rows (21 rows); 5% more is 122.01 ms, so the copy
        // keeps 5 rows (22 rows, 120.2 ms).
        let mut depths = [3, 3, 15, 3, 3];
        let capped = [false, false, true, false, false];
        cap_rows(&mut depths, &capped, 4, 0.05, &FLAT);
        assert_eq!(depths, [3, 3, 5, 3, 3]);
        // Under the cap nothing moves, and an uncapped sequence is never trimmed.
        let mut depths = [9, 4];
        cap_rows(&mut depths, &[false, true], 4, 0.05, &FLAT);
        assert_eq!(depths, [9, 4]);
        // Two deep copies give up rows deepest first, never under the free rows.
        let mut depths = [12, 8, 2];
        cap_rows(&mut depths, &[true, true, false], 4, 0.0, &FLAT);
        assert_eq!(depths, [4, 4, 2]);
    }

    #[test]
    fn rows_go_to_the_likeliest_drafts_while_they_pay() {
        let chains = [vec![0.9, 0.8, 0.3], vec![0.95, 0.5, 0.1], vec![0.15]];
        // 0.95 (b), 0.9 (a), 0.8 (a), 0.5 (b) raise the modelled rate (3.95 / 43.6 up to 6.15 /
        // 55.6 tokens a ms); 0.3 (a) lowers it; 0.15 and 0.1 are under the floor.
        assert_eq!(share_rows(&chains, 8, 0.2, &FLAT), [2, 2, 0]);
        assert_eq!(share_rows(&chains, 3, 0.2, &FLAT), [2, 1, 0]);
        assert_eq!(share_rows(&chains, 0, 0.2, &FLAT), [0, 0, 0]);
        // A tie goes to the lower sequence.
        assert_eq!(share_rows(&[vec![0.9], vec![0.9]], 1, 0.0, &FLAT), [1, 0]);
        // Drafts that are nearly sure take the whole budget.
        let sure = vec![vec![0.99; 5]; 8];
        assert_eq!(share_rows(&sure, 24, 0.2, &FLAT).iter().sum::<usize>(), 24);
        // A lone unlikely draft is not worth a row.
        assert_eq!(share_rows(&[vec![0.1], vec![0.1]], 4, 0.0, &FLAT), [0, 0]);
        assert!(share_rows(&[], 4, 0.0, &FLAT).is_empty());
    }

    #[test]
    fn a_steep_wide_band_stops_the_share_at_the_bend() {
        // Sixteen rows are cheap and everything past them dear: the share stops at 16.
        let steep = BandWall {
            a0: 5.0,
            a1: 1.0,
            b0: 400.0,
            b1: 1.0,
            seq_ms: 0.0,
            band_rows: 16,
        };
        let seqs = 8;
        let chains = vec![vec![0.95; 5]; seqs];
        let kept: usize = share_rows(&chains, 40, 0.0, &steep).iter().sum();
        assert_eq!(kept, 16 - seqs, "the bend, then stop");
        // A step whose rows cost a millisecond at every width takes the whole budget.
        let cheap = BandWall { b0: 5.0, ..steep };
        assert_eq!(
            share_rows(&chains, 40, 0.0, &cheap).iter().sum::<usize>(),
            40
        );
    }

    #[test]
    fn the_draft_budgets_are_the_two_rules_the_arms_state() {
        for depth in [0, 1, 3, 7] {
            assert_eq!(DraftBudget::AnchorsAndDrafts.rows(0, depth), 0);
            assert_eq!(DraftBudget::AnchorsAndDrafts.rows(1, depth), 1 + depth);
            assert_eq!(
                DraftBudget::AnchorsAndDrafts.rows(4, depth),
                4 * (1 + depth)
            );
        }
        // One pass of eight rows: a lone member drafts its depth, four members share the four
        // rows their anchors leave, and eight anchors leave none.
        let pass = DraftBudget::OnePass(8);
        assert_eq!(pass.rows(1, 3), 3);
        assert_eq!(pass.rows(1, 7), 7);
        assert_eq!(pass.rows(2, 3), 6);
        assert_eq!(pass.rows(4, 3), 4);
        assert_eq!(pass.rows(8, 3), 0);
        assert_eq!(
            pass.rows(9, 3),
            0,
            "more anchors than rows is no drafts, not a wrap"
        );
        for seqs in 1..=8 {
            assert!(seqs + pass.rows(seqs, 7) <= 8);
        }
    }

    #[test]
    fn the_widest_verify_is_the_anchors_and_the_budgets_drafts() {
        assert_eq!(DraftBudget::AnchorsAndDrafts.widest(3, 2), 9);
        assert_eq!(
            DraftBudget::OnePass(8).widest(3, 2),
            8,
            "three anchors, five drafts"
        );
        assert_eq!(DraftBudget::OnePass(8).widest(1, 3), 4);
        assert_eq!(
            DraftBudget::OnePass(8).widest(8, 7),
            8,
            "no room for a draft"
        );
    }

    #[test]
    fn a_wall_takes_the_checkpoints_expert_counts() {
        const FIT: ExpertUnionWall = ExpertUnionWall {
            fixed_ms: 24.0,
            expert_ms: 1.0,
            row_ms: 0.5,
            seq_ms: 2.0,
            experts: 0,
            top_k: 0,
        };
        assert_eq!(
            FIT.with_experts(384, 8),
            ExpertUnionWall {
                experts: 384,
                top_k: 8,
                ..FIT
            }
        );
    }

    #[test]
    fn the_expert_union_charges_new_experts_only() {
        let wall = ExpertUnionWall {
            fixed_ms: 24.0,
            expert_ms: 1.0,
            row_ms: 0.0,
            seq_ms: 0.0,
            experts: 384,
            top_k: 8,
        };
        // One row reads its eight experts.
        assert!((wall.distinct(1) - 8.0).abs() < 1e-9);
        // Four rows read about 31 of them, sixteen about 110: each row adds fewer.
        assert!(
            (wall.distinct(4) - 31.0).abs() < 0.5,
            "{}",
            wall.distinct(4)
        );
        assert!(
            (wall.distinct(16) - 110.0).abs() < 1.0,
            "{}",
            wall.distinct(16)
        );
        let first = wall.ms(1, 2) - wall.ms(1, 1);
        let late = wall.ms(1, 17) - wall.ms(1, 16);
        assert!(
            late < first,
            "a late row costs {late} ms, the second {first}"
        );
        // Likely drafts across four sequences all pay at this price; unlikely ones do not.
        let likely = vec![vec![0.9, 0.8, 0.7]; 4];
        assert_eq!(share_rows(&likely, 28, 0.0, &wall), [3, 3, 3, 3]);
        let unlikely = vec![vec![0.05, 0.01]; 4];
        assert_eq!(share_rows(&unlikely, 28, 0.0, &wall), [0, 0, 0, 0]);
    }
}
