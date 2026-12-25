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

//! How many of a drafter's tokens a speculative step verifies.
//!
//! A verified draft costs a row of the target's forward whether or not the target agrees with
//! it, so a long chain of unlikely drafts is slower than a short one. Every drafting backend - the
//! V4.1 MTP stages, Qwen4's DFlash 2 block - faces the same choice once a step, and this policy
//! makes it the same way for each: the drafter's own confidence in each draft, calibrated by the
//! acceptances the sequence has seen, against the backend's modelled step cost.
//!
//! The policy is deterministic given its inputs - no clock is read - so a backend that runs one
//! sequence across several ranks picks the same depth on every rank.
//!
//! **Attribution:** Online calibrated acceptance profiles paired with a step cost model for
//! adaptive speculative verification depth draw on prior art in
//! [NVIDIA Flare](https://github.com/NVIDIA/flare-local-inference)
//! (`helios/src/scheduler/speculation.rs`, `cost.rs`, `learning.rs`). See the root `NOTICE` file.

/// The modelled wall clock of one speculative step: a fixed part (the draft, the target's first
/// row, the head) and a part per verified draft. Only the differences between depths steer the
/// choice; `prior_tokens_per_ms` stands in for the sequence's rate before its first step.
///
/// **`row_ms` is the quantity issue #20 WS4 has measured and found too high.** The engine's
/// constant is 4 ms, documented as "each row reads its own six experts a layer"; two recorded step
/// times fit 26.7 ms fixed plus **1.88 ms a row** instead (a c1 step of six rows at 38 ms, a c16 step
/// of 64 at 147), and the expert accounting agrees - a c16 row costs 1.55 experts and an
/// expert-matrix about 0.97 ms, so 1.5 of the 1.88 is the read. Since only differences between
/// depths are used, the effect of the overshoot is a policy that verifies fewer drafts than the
/// bytes justify, most of all at the tail of a step where the marginal row brings no new expert.
/// The A/B has run since (docs/performance.md, "WS4"): pricing the
/// row at the measured 5.2 ms is exactly neutral at c1, because the depth policy is set by the
/// draft chain's decay against a floor, not by the row price. The override remains an instrument
/// for a shape where the decision does move, not a default waiting to flip.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepCost {
    /// A step that verifies no draft (ms).
    pub step_ms: f64,
    /// Each verified draft on top of it (ms).
    pub row_ms: f64,
    /// The token rate the first step assumes, before any step has been observed.
    pub prior_tokens_per_ms: f64,
}

impl StepCost {
    /// The modelled wall of a step that verifies `depth` drafts (ms).
    #[must_use]
    pub fn ms(&self, depth: usize) -> f64 {
        self.step_ms + self.row_ms * depth as f64
    }
}

/// The draft-probability bins the acceptance calibration counts in.
const CALIBRATION_EDGES: [f32; 7] = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99];
/// The pseudo-count of the calibration prior (each bin starts at the draft's own probability).
const CALIBRATION_PRIOR: f64 = 4.0;
const BINS: usize = CALIBRATION_EDGES.len() + 1;
/// The acceptances a bin needs before the policy stops exploring.
///
/// A policy that verifies nothing never sees an acceptance, so its calibration stays at the prior
/// and it goes on verifying nothing: the depth it decides on is the one that decides whether it
/// learns. The first steps therefore verify one draft - at worst a row of work - and the policy
/// takes over once it has evidence. Eight is enough to move a bin's calibration off the prior and
/// small enough that the exploration costs a sequence a few rows at most.
const EXPLORATION_STEPS: f64 = 8.0;
/// The most past drafts a calibration bin starts from ([DepthPolicy::warmed]).
const WARM_COUNT: f64 = 24.0;

/// How many of the k drafts a step verifies. Adaptive picks the depth d that maximises
///
///   sum_{j <= d} prod_{i <= j} q_i  -  rate * cost.ms(d),
///
/// the expected accepted drafts less what the extra rows cost at the sequence's modelled token
/// rate, where q_i is the acceptance probability of draft i given the ones before it were
/// accepted: the draft's probability under the drafter, calibrated by the acceptances seen so far
/// in its bin. Under a sampler the probabilities are of the noised scores; the calibration learns
/// what they are worth. Fixed verifies every draft.
#[derive(Debug, Clone, PartialEq)]
pub struct DepthPolicy {
    adaptive: bool,
    k: usize,
    min_depth: usize,
    cost: StepCost,
    accepted: [f64; BINS],
    seen: [f64; BINS],
    tokens: f64,
    ms: f64,
}

impl DepthPolicy {
    /// An adaptive policy over chains of up to `k` drafts.
    #[must_use]
    pub fn adaptive(k: usize, cost: StepCost) -> Self {
        Self {
            adaptive: true,
            k,
            min_depth: 0,
            cost,
            accepted: [0.0; BINS],
            seen: [0.0; BINS],
            tokens: 0.0,
            ms: 0.0,
        }
    }

    /// A policy that verifies all `k` drafts every step.
    #[must_use]
    pub fn fixed(k: usize, cost: StepCost) -> Self {
        Self {
            adaptive: false,
            ..Self::adaptive(k, cost)
        }
    }

    /// The same policy, never verifying fewer than `min_depth` drafts (capped at k).
    #[must_use]
    pub fn with_min_depth(self, min_depth: usize) -> Self {
        Self {
            min_depth: min_depth.min(self.k),
            ..self
        }
    }

    /// The policy the installed profile names, over chains of up to `k` drafts.
    #[must_use]
    pub fn from_profile(k: usize, cost: StepCost) -> Self {
        Self::from_speculation(&crate::active_profile().speculation, k, cost)
    }

    /// The policy `speculation` names, over chains of up to `k` drafts: for an arm that resolves
    /// its own switches, and refuses a malformed one, rather than read the installed profile.
    #[must_use]
    pub fn from_speculation(
        speculation: &crate::profile::SpeculationProfile,
        k: usize,
        cost: StepCost,
    ) -> Self {
        let policy = match speculation.depth_policy {
            Some(crate::profile::DepthMode::Fixed) => Self::fixed(k, cost),
            Some(crate::profile::DepthMode::Adaptive) | None => Self::adaptive(k, cost),
        };
        policy.with_min_depth(speculation.min_depth.unwrap_or(0))
    }

    /// Whether the depth follows the drafts' probabilities; a fixed policy verifies all k.
    #[must_use]
    pub fn is_adaptive(&self) -> bool {
        self.adaptive
    }

    /// The step cost the policy weighs depths with.
    #[must_use]
    pub fn cost(&self) -> StepCost {
        self.cost
    }

    /// The minimum draft depth this policy enforces.
    #[must_use]
    pub fn min_depth(&self) -> usize {
        self.min_depth
    }

    /// Whether calibration bins still need initial exploration.
    #[must_use]
    pub fn needs_exploration(&self) -> bool {
        self.seen.iter().sum::<f64>() < EXPLORATION_STEPS
    }

    /// Current observed (or prior) token generation rate in tokens/ms.
    #[must_use]
    pub fn rate_tokens_per_ms(&self) -> f64 {
        if self.ms > 0.0 {
            self.tokens / self.ms
        } else {
            self.cost.prior_tokens_per_ms
        }
    }

    /// Calibrated acceptance probability for a single draft edge with raw probability `p`.
    #[must_use]
    pub fn calibrated_prob(&self, p: f32) -> f64 {
        let b = Self::bin(p);
        ((self.accepted[b] + CALIBRATION_PRIOR * f64::from(p)) / (self.seen[b] + CALIBRATION_PRIOR))
            .clamp(0.0, 1.0)
    }

    /// This policy with what `past`, a policy of an earlier sequence, learnt of the drafter's
    /// probabilities, at the weight of at most [WARM_COUNT] drafts a bin.
    #[must_use]
    pub fn warmed(mut self, past: &Self) -> Self {
        for b in 0..BINS {
            let weight = (WARM_COUNT / past.seen[b].max(1.0)).min(1.0);
            self.seen[b] = past.seen[b] * weight;
            self.accepted[b] = past.accepted[b] * weight;
        }
        self
    }

    fn bin(p: f32) -> usize {
        CALIBRATION_EDGES
            .iter()
            .take_while(|edge| p >= **edge)
            .count()
    }

    /// How many of the drafts whose probabilities are `probs` to verify.
    #[must_use]
    pub fn depth(&self, probs: &[f32]) -> usize {
        if !self.adaptive {
            return self.k;
        }

        let rate = if self.ms > 0.0 {
            self.tokens / self.ms
        } else {
            self.cost.prior_tokens_per_ms
        };
        let (mut best, mut best_score) = (0usize, -rate * self.cost.ms(0));
        let mut gain = 0.0f64;
        let chain = self.chain(probs);
        for (d, chained) in (1..).zip(&chain) {
            gain += chained;
            let score = gain - rate * self.cost.ms(d);
            if score > best_score {
                (best, best_score) = (d, score);
            }
        }
        let best = best.max(self.min_depth);
        // A policy that verifies nothing sees no acceptances, so its calibration stays at the prior
        // and it goes on verifying nothing: the depth it decides is the one that decides whether it
        // learns. While it has nothing sampled and its priors choose no drafts, it verifies one - a
        // row of work at worst - so the bin that draft's probability falls in can be learnt.
        if best == 0 && self.seen.iter().sum::<f64>() < EXPLORATION_STEPS {
            return usize::from(self.k > 0);
        }
        best
    }

    /// The calibrated probability that drafts 0..=j are all accepted, for each of the k drafts.
    #[must_use]
    pub fn chain(&self, probs: &[f32]) -> Vec<f64> {
        let mut chain = 1.0f64;
        probs
            .iter()
            .take(self.k)
            .map(|&p| {
                let b = Self::bin(p);
                chain *= (self.accepted[b] + CALIBRATION_PRIOR * f64::from(p))
                    / (self.seen[b] + CALIBRATION_PRIOR);
                chain
            })
            .collect()
    }

    /// A step verified `depth` drafts and accepted the first `m`: drafts 0..m were accepted and
    /// draft m (when verified) was not.
    pub fn observe(&mut self, probs: &[f32], depth: usize, m: usize) {
        for (i, p) in probs.iter().enumerate().take(depth) {
            let b = Self::bin(*p);
            self.seen[b] += 1.0;
            if i < m {
                self.accepted[b] += 1.0;
            } else {
                break;
            }
        }
        self.tokens += (m + 1) as f64;
        self.ms += self.cost.ms(depth);
    }

    /// Records a speculative tree step where `edge_probs[..accepted]` matched and `edge_probs[accepted]`
    /// (if present) was verified and rejected, at modelled step latency `tree_step_ms`.
    pub fn observe_tree(&mut self, edge_probs: &[f32], accepted: usize, tree_step_ms: f64) {
        for (i, &p) in edge_probs.iter().enumerate() {
            let b = Self::bin(p);
            self.seen[b] += 1.0;
            if i < accepted {
                self.accepted[b] += 1.0;
            } else {
                break;
            }
        }
        self.tokens += (accepted + 1) as f64;
        self.ms += tree_step_ms;
    }
}

/// The tokens an earlier occurrence must share with the history's end before [Echoes] copies
/// what followed it.
pub const ECHO_GRAM: usize = 8;
/// The most drafts an echo offers: the verify's rows past the anchor that the step's counters
/// (sixteen draft positions) and the drafter seed rows hold.
pub const ECHO_MOST: usize = 15;
/// The drafter's share of a step (ms), which a step that verifies an echo does not run: 3.12 ms
/// of a 34.7 ms c=1 step at the recorded operating point (docs/decode-math.tex, Proposal 10).
pub const ECHO_DRAFT_MS: f64 = 3.12;
/// The match lengths the continuation estimate counts in: [ECHO_GRAM].., 16.., 32...
const ECHO_EDGES: [usize; 2] = [16, 32];
/// The longest match measured; a longer one counts in the last bin.
const ECHO_LOOKBACK: usize = 64;
/// The prior continuation probability of an echo and its pseudo-count. Replies that quote,
/// edit or extract from their prompt continued an 8-token match 0.84-0.99 of the time, open prose
/// 0.5-0.77 (13 production replies, 2026-12-11). The prior is the top of that range on purpose:
/// an echo is learnt only by verifying one, and a prior the drafter beats is never tested - at 0.8
/// a drafter keeping 4.5 tokens a step never let a reply that continued its matches 0.99 of the
/// time copy once (cluster A/B, 2026-12-12). One echo that breaks at once brings the bin to 0.76,
/// below such a drafter, so a sequence whose echoes do not hold pays about one step per bin.
const ECHO_PRIOR: f64 = 0.95;
const ECHO_PRIOR_COUNT: f64 = 4.0;
/// The most tokens of an echo a sequence verifies at a match length it has not tried yet. The
/// prior alone would verify the whole echo, and a first echo that breaks at once then costs the
/// step's deepest verify for one token. The probe's own outcome sets the bin's estimate, so an
/// echo that holds goes deep from its second step.
pub const ECHO_FIRST: usize = 4;
/// How much longer a shared step may run for its copying sequences' rows past [ECHO_FIRST]
/// each: the rows a deep echo adds lengthen every sequence's step, and the sequences that do not
/// copy gain nothing from them.
pub const ECHO_SHARE_GROWTH: f64 = 0.05;

/// A copied continuation: the tokens that followed the history's end where it occurred before.
#[derive(Debug, Clone, PartialEq)]
pub struct Echo {
    /// The tokens that followed the earlier occurrence, at most the asked-for number.
    pub tokens: Vec<u32>,
    /// How many tokens the earlier occurrence shares with the history's end ([ECHO_GRAM] or
    /// more, measured up to 64).
    pub matched: usize,
}

/// A second source of drafts beside the drafter: when the history's last [ECHO_GRAM] tokens
/// occurred before (in the prompt or the reply), the tokens that followed their latest earlier
/// occurrence. Replies that quote, edit or extract repeat their context, and a copied chain runs
/// deeper than the drafter's at no drafting cost.
///
/// An echo is a draft like any other, kept only as far as the verify rows pick it, so it moves
/// acceptance and never an emitted token. Every input is the sequence's tokens and its own echoes'
/// acceptances, the same on every rank, so every rank copies the same chain.
///
/// The index maps a hash of every [ECHO_GRAM] tokens of the history to the position after their
/// latest occurrence; a hash collision is caught by comparing the tokens, and costs a miss.
#[derive(Debug, Clone, Default)]
pub struct Echoes {
    ends: std::collections::HashMap<u64, u32, std::hash::BuildHasherDefault<GramHasher>>,
    /// The history positions below which every gram's end is in `ends`.
    indexed: usize,
    continued: [f64; ECHO_EDGES.len() + 1],
    seen: [f64; ECHO_EDGES.len() + 1],
}

impl Echoes {
    /// The continuation of the history `tokens` (its last token the anchor of the step) at its
    /// latest earlier occurrence, at most `most` tokens: None when its last [ECHO_GRAM] tokens
    /// did not occur before. Positions holding `skip` (an image span's placeholder) are never
    /// matched or copied. Learns every gram of the history first.
    pub fn find(&mut self, tokens: &[u32], most: usize, skip: u32) -> Option<Echo> {
        let len = tokens.len();
        // A gram whose end is the history's end has nothing after it yet: grams end below it.
        for end in self.indexed.max(ECHO_GRAM)..len {
            let gram = &tokens[end - ECHO_GRAM..end];
            if !gram.contains(&skip) {
                self.ends.insert(gram_hash(gram), end as u32);
            }
        }
        self.indexed = self.indexed.max(len);
        if len <= ECHO_GRAM || most == 0 {
            return None;
        }
        let gram = &tokens[len - ECHO_GRAM..];
        let end = *self.ends.get(&gram_hash(gram))? as usize;
        if tokens[end - ECHO_GRAM..end] != *gram {
            return None;
        }
        let matched = (ECHO_GRAM..ECHO_LOOKBACK.min(end))
            .take_while(|&back| tokens[end - back - 1] == tokens[len - back - 1])
            .count()
            + ECHO_GRAM;
        let copied: Vec<u32> = tokens[end..len.min(end + most)]
            .iter()
            .copied()
            .take_while(|&token| token != skip)
            .collect();
        (!copied.is_empty()).then_some(Echo {
            tokens: copied,
            matched,
        })
    }

    /// The estimated probability that an echo of a `matched`-token match goes on one more token,
    /// given that it went on so far: the prior, then the sequence's own echoes of that length.
    #[must_use]
    pub fn continues(&self, matched: usize) -> f64 {
        let b = Self::bin(matched);
        (self.continued[b] + ECHO_PRIOR * ECHO_PRIOR_COUNT) / (self.seen[b] + ECHO_PRIOR_COUNT)
    }

    /// How many of `echo`'s tokens to verify in place of drafting, 0 to draft: the depth d that
    /// maximises the expected tokens of the step less what the step costs at the drafter's rate,
    ///
    ///   1 + p + ... + p^d  -  rate * (cost.ms(d) - [ECHO_DRAFT_MS]),
    ///
    /// when that is positive - that is, when the echo's tokens per ms beat the drafter's
    /// (`rate`, [DepthPolicy::rate_tokens_per_ms]). The parametric rule of the decode-math
    /// document's Proposal 10, on the depth policy's own cost model. At a match length the
    /// sequence has not tried, the depth is at most [ECHO_FIRST].
    #[must_use]
    pub fn depth(&self, echo: &Echo, cost: StepCost, rate: f64) -> usize {
        let p = self.continues(echo.matched);
        let (mut best, mut best_score, mut tokens, mut chain) = (0usize, 0.0f64, 1.0f64, 1.0f64);
        for d in 1..=echo.tokens.len() {
            chain *= p;
            tokens += chain;
            let score = tokens - rate * (cost.ms(d) - ECHO_DRAFT_MS);
            if score > best_score {
                (best, best_score) = (d, score);
            }
        }
        // Whether to copy is the whole echo's call; an untried bin verifies only the first few.
        if self.tried(echo.matched) {
            best
        } else {
            best.min(ECHO_FIRST)
        }
    }

    /// The probability that echo tokens 0..=j are all kept, for each of `echo`'s tokens: the
    /// chain a shared step's row share weighs, as [DepthPolicy::chain] is for drafts.
    #[must_use]
    pub fn chain(&self, echo: &Echo) -> Vec<f64> {
        let p = self.continues(echo.matched);
        (1..=echo.tokens.len())
            .scan(1.0f64, |chain, _| {
                *chain *= p;
                Some(*chain)
            })
            .collect()
    }

    /// A step verified `depth` tokens of an echo of a `matched`-token match and kept the first
    /// `kept`: each kept token went on, and the first one not kept (when verified) did not.
    pub fn observe(&mut self, matched: usize, depth: usize, kept: usize) {
        let b = Self::bin(matched);
        self.continued[b] += kept.min(depth) as f64;
        self.seen[b] += (kept + 1).min(depth) as f64;
    }

    /// Whether the sequence verified an echo of `matched`'s length bin before.
    #[must_use]
    pub fn tried(&self, matched: usize) -> bool {
        self.seen[Self::bin(matched)] > 0.0
    }

    fn bin(matched: usize) -> usize {
        ECHO_EDGES
            .iter()
            .take_while(|edge| matched >= **edge)
            .count()
    }
}

/// The gram width indexed by [`GlobalEchoes`] across requests: 6 tokens captures repeated
/// system prompts, tool-call JSON schemas, code idioms, and multi-turn edits while keeping hash
/// collisions rare.
pub const GLOBAL_ECHO_GRAM: usize = 6;
/// The rolling token history capacity of [`GlobalEchoes`] (128K tokens ≈ 512 KB per rank).
const GLOBAL_ECHO_CAP: usize = 1 << 17;

/// Cross-request deterministic n-gram memory shared identically across all TP ranks (no comms).
///
/// Every rank feeds the exact same admitted prompts and finished replies in identical order,
/// separated by a `skip` sentinel so matches never bleed across request boundaries. Used as a
/// fallback behind per-sequence [`Echoes`] (at `min_match = ECHO_GRAM`) and behind mid-draft
/// suffix grafting (at `min_match >= GLOBAL_ECHO_GRAM`). Purely alters speculative proposals
/// (Class D): target verification remains bit-exact.
#[derive(Debug, Clone, Default)]
pub struct GlobalEchoes {
    buf: Vec<u32>,
    ends: std::collections::HashMap<u64, u32, std::hash::BuildHasherDefault<GramHasher>>,
}

impl GlobalEchoes {
    /// Appends `tokens` to the rolling history (terminated by `skip`) and indexes every
    /// [`GLOBAL_ECHO_GRAM`]-gram that contains no `skip`. When the buffer exceeds
    /// [`GLOBAL_ECHO_CAP`], compacts to the most recent half and rebuilds the index so memory
    /// stays strictly bounded.
    pub fn learn(&mut self, tokens: &[u32], skip: u32) {
        if tokens.len() < GLOBAL_ECHO_GRAM {
            return;
        }
        // Cap single-append size to half the buffer so one huge prompt never evicts everything.
        let slice = if tokens.len() > GLOBAL_ECHO_CAP / 2 {
            &tokens[tokens.len() - GLOBAL_ECHO_CAP / 2..]
        } else {
            tokens
        };
        if self.buf.len() + slice.len() + 1 > GLOBAL_ECHO_CAP {
            let keep = GLOBAL_ECHO_CAP / 2;
            let drop_n = self.buf.len().saturating_sub(keep);
            self.buf.drain(..drop_n);
            self.rebuild(skip);
        }
        let start = self.buf.len();
        self.buf.extend_from_slice(slice);
        self.buf.push(skip);
        let end_limit = self.buf.len() - 1;
        let first_end = (start + GLOBAL_ECHO_GRAM).min(end_limit);
        for end in first_end..end_limit {
            let gram = &self.buf[end - GLOBAL_ECHO_GRAM..end];
            if !gram.contains(&skip) {
                self.ends.insert(gram_hash(gram), end as u32);
            }
        }
    }

    fn rebuild(&mut self, skip: u32) {
        self.ends.clear();
        if self.buf.len() <= GLOBAL_ECHO_GRAM {
            return;
        }
        for end in GLOBAL_ECHO_GRAM..self.buf.len() {
            let gram = &self.buf[end - GLOBAL_ECHO_GRAM..end];
            if !gram.contains(&skip) {
                self.ends.insert(gram_hash(gram), end as u32);
            }
        }
    }

    /// Finds the latest occurrence of `tail`'s trailing [`GLOBAL_ECHO_GRAM`] tokens in the
    /// cross-request buffer, extends backwards up to 64 tokens, and returns up to `most`
    /// continuation tokens when `matched >= min_match` and the match is not immediately followed
    /// by a `skip` boundary.
    #[must_use]
    pub fn find(&self, tail: &[u32], most: usize, min_match: usize, skip: u32) -> Option<Echo> {
        let min_m = min_match.max(GLOBAL_ECHO_GRAM);
        let tlen = tail.len();
        if tlen < min_m || most == 0 || self.buf.len() <= GLOBAL_ECHO_GRAM {
            return None;
        }
        let gram = &tail[tlen - GLOBAL_ECHO_GRAM..];
        if gram.contains(&skip) {
            return None;
        }
        let end = *self.ends.get(&gram_hash(gram))? as usize;
        if end < GLOBAL_ECHO_GRAM || end >= self.buf.len() {
            return None;
        }
        if self.buf[end - GLOBAL_ECHO_GRAM..end] != *gram {
            return None;
        }
        let max_back = ECHO_LOOKBACK.min(end).min(tlen);
        let matched = (GLOBAL_ECHO_GRAM..max_back)
            .take_while(|&back| {
                let b = self.buf[end - back - 1];
                b != skip && b == tail[tlen - back - 1]
            })
            .count()
            + GLOBAL_ECHO_GRAM;
        if matched < min_m {
            return None;
        }
        let copied: Vec<u32> = self.buf[end..self.buf.len().min(end + most)]
            .iter()
            .copied()
            .take_while(|&tok| tok != skip)
            .collect();
        (!copied.is_empty()).then_some(Echo {
            tokens: copied,
            matched,
        })
    }
}

/// FNV-1a over a gram's tokens: the key of [Echoes]'s index, compared token by token on a hit.
fn gram_hash(gram: &[u32]) -> u64 {
    gram.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, &token| {
        (hash ^ u64::from(token)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The identity hasher for keys that are already hashes ([gram_hash]).
#[derive(Debug, Clone, Copy, Default)]
pub struct GramHasher(u64);

impl std::hash::Hasher for GramHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}

/// The most first tokens [Openings] remembers.
const OPENINGS: usize = 64;

/// What followed a reply's first token, by that token: the pick of the last reply that began with
/// it, and whether the drafter's own first draft was that pick.
///
/// A drafter can be sure of a reply's second token and wrong every time: a message format's
/// opening markers follow the request (its thinking effort, its tools), which the drafter weighs
/// less than the target does. The token that followed last time is then the better first draft.
/// It is a draft like any other, kept only if the verify row picks it, so this moves acceptance
/// and never an emitted token. Every rank learns from the same picks, so every rank offers the
/// same draft.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Openings {
    seen: std::collections::BTreeMap<u32, (u32, bool)>,
}

impl Openings {
    /// The first draft to offer after a reply's first token `first` in place of the drafter's
    /// `own`: the token that followed `first` last time, when the drafter's own draft missed it
    /// then and is not that token now.
    #[must_use]
    pub fn offer(&self, first: u32, own: u32) -> Option<u32> {
        let &(next, drafted) = self.seen.get(&first)?;
        (!drafted && next != own).then_some(next)
    }

    /// Records that `pick` followed the reply's first token `first` where the drafter's own
    /// first draft was `own`.
    pub fn learn(&mut self, first: u32, own: u32, pick: u32) {
        if self.seen.len() >= OPENINGS && !self.seen.contains_key(&first) {
            self.seen.clear();
        }
        self.seen.insert(first, (pick, own == pick));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_opening_is_offered_once_the_drafter_missed_it_and_until_it_drafts_it() {
        let mut openings = Openings::default();
        assert_eq!(openings.offer(7, 3), None);
        // The drafter drafted 3 and the target picked 9: 9 is offered next time.
        openings.learn(7, 3, 9);
        assert_eq!(openings.offer(7, 3), Some(9));
        assert_eq!(openings.offer(7, 9), None);
        assert_eq!(openings.offer(8, 3), None);
        // The target moved on to 3, which the drafter still drafts: nothing replaces its draft.
        openings.learn(7, 3, 3);
        assert_eq!(openings.offer(7, 3), None);
        // A miss again, then more first tokens than it keeps: it forgets and learns afresh.
        openings.learn(7, 3, 9);
        for first in 100..100 + OPENINGS as u32 {
            openings.learn(first, 1, 2);
        }
        assert_eq!(openings.offer(7, 3), None);
        assert_eq!(openings.offer(100 + OPENINGS as u32 - 1, 1), Some(2));
    }

    #[test]
    fn a_fresh_policy_explores_before_it_can_calibrate() {
        let cost = StepCost {
            step_ms: 40.0,
            row_ms: 6.0,
            prior_tokens_per_ms: 0.025,
        };
        // Confidences low enough that the priors alone would choose no drafts at all.
        let lows = [0.01f32; 7];
        let mut policy = DepthPolicy::adaptive(7, cost);
        assert_eq!(policy.depth(&lows), 1, "a fresh policy verifies one draft");
        // Once a bin has been sampled, the policy is free to decide the priors were right.
        for _ in 0..8 {
            policy.observe(&lows, 1, 0);
        }
        assert_eq!(
            policy.depth(&lows),
            0,
            "the calibration learned the drafts are not worth it"
        );
        // A fixed policy never explores: it verifies every draft it was given.
        assert_eq!(DepthPolicy::fixed(7, cost).depth(&lows), 7);
        // And a minimum depth is honoured while exploring.
        assert_eq!(
            DepthPolicy::adaptive(7, cost)
                .with_min_depth(3)
                .depth(&lows),
            3
        );
    }

    const COST: StepCost = StepCost {
        step_ms: 27.0,
        row_ms: 4.0,
        prior_tokens_per_ms: 0.06,
    };

    #[test]
    fn a_step_costs_its_fixed_part_and_a_row_a_draft() {
        assert_eq!(COST.ms(0), 27.0);
        assert_eq!(COST.ms(5), 47.0);
    }

    #[test]
    fn a_fixed_policy_verifies_every_draft() {
        let policy = DepthPolicy::fixed(5, COST);
        assert!(!policy.is_adaptive());
        assert_eq!(policy.depth(&[0.0; 5]), 5);
    }

    #[test]
    fn confident_drafts_are_all_verified_and_unlikely_ones_none() {
        let mut policy = DepthPolicy::adaptive(5, COST);
        assert_eq!(policy.depth(&[0.99; 5]), 5);
        // Unlikely drafts are not worth verifying, but an unsampled bin cannot know that: the first
        // step verifies one, and a few rejections in its bin are what teach the policy to stop.
        assert_eq!(policy.depth(&[0.05; 5]), 1);
        for _ in 0..8 {
            policy.observe(&[0.05; 5], 1, 0);
        }
        assert_eq!(policy.depth(&[0.05; 5]), 0);
    }

    #[test]
    fn the_chain_stops_where_its_tail_costs_more_than_it_brings() {
        // 0.9 then 0.1: the second draft's chained 0.09 is below rate * row (0.24 at the prior).
        let policy = DepthPolicy::adaptive(5, COST);
        assert_eq!(policy.depth(&[0.9, 0.1, 0.9, 0.9, 0.9]), 1);
    }

    #[test]
    fn rejections_in_a_bin_teach_the_policy_to_stop_trusting_it() {
        let mut policy = DepthPolicy::adaptive(5, COST);
        let probs = [0.92_f32; 5];
        assert_eq!(policy.depth(&probs), 5);
        for _ in 0..200 {
            policy.observe(&probs, 5, 0);
        }
        assert_eq!(policy.depth(&probs), 0);
    }

    #[test]
    fn the_minimum_depth_holds_and_is_capped_at_k() {
        let policy = DepthPolicy::adaptive(5, COST).with_min_depth(3);
        assert_eq!(policy.depth(&[0.01; 5]), 3);
        let policy = DepthPolicy::adaptive(5, COST).with_min_depth(9);
        assert_eq!(policy.depth(&[0.01; 5]), 5);
    }

    #[test]
    fn calibrated_prob_and_observe_tree_track_rate_and_bins() {
        let mut policy = DepthPolicy::adaptive(5, COST);
        assert!((policy.rate_tokens_per_ms() - COST.prior_tokens_per_ms).abs() < 1e-12);
        assert!(policy.needs_exploration());
        assert!((policy.calibrated_prob(0.85) - 0.85).abs() < 1e-6);
        policy.observe_tree(&[0.85, 0.85, 0.40], 2, 33.0);
        assert!((policy.rate_tokens_per_ms() - 3.0 / 33.0).abs() < 1e-12);
        assert!(policy.calibrated_prob(0.85) > 0.85);
        assert!(policy.calibrated_prob(0.40) < 0.40);
    }
    #[test]
    fn an_echo_copies_what_followed_the_latest_earlier_occurrence() {
        let mut echoes = Echoes::default();
        // 1..=10 twice with different continuations, then the gram again: the latest one wins.
        let mut tokens: Vec<u32> = (1..=10).chain([50, 51]).collect();
        tokens.extend((1..=10).chain([60, 61, 62]));
        tokens.extend(3..=10);
        let echo = echoes
            .find(&tokens, 4, u32::MAX)
            .expect("the gram occurred before");
        assert_eq!(echo.tokens, vec![60, 61, 62, 3]);
        assert_eq!(echo.matched, 8);
        // Asked again one token on (the history grew by what the step kept), it follows on.
        tokens.push(60);
        let echo = echoes.find(&tokens, 2, u32::MAX).expect("still matched");
        assert_eq!((echo.tokens, echo.matched), (vec![61, 62], 9));
        // A history whose end never occurred before has no echo.
        tokens.push(99);
        assert_eq!(echoes.find(&tokens, 4, u32::MAX), None);
    }

    #[test]
    fn an_echo_never_matches_or_copies_a_placeholder() {
        let mut echoes = Echoes::default();
        let skip = u32::MAX;
        let mut tokens: Vec<u32> = (1..=8).chain([7, skip, 9]).collect();
        tokens.extend(1..=8);
        let echo = echoes.find(&tokens, 4, skip).expect("matched");
        assert_eq!(echo.tokens, vec![7], "the copy stops at the placeholder");
        let mut placeholders = vec![skip; 12];
        placeholders.extend([skip; 8]);
        assert_eq!(Echoes::default().find(&placeholders, 4, skip), None);
    }

    #[test]
    fn an_echo_is_verified_only_while_it_beats_the_drafter() {
        let cost = StepCost {
            step_ms: 27.0,
            row_ms: 4.0,
            prior_tokens_per_ms: 0.06,
        };
        let echo = Echo {
            tokens: (0..ECHO_MOST as u32).collect(),
            matched: 40,
        };
        let mut echoes = Echoes::default();
        // A drafter at 3 tokens a 39 ms step (0.077/ms): the prior echo beats it, but an untried
        // bin verifies only the short first copy.
        assert_eq!(echoes.depth(&echo, cost, 3.0 / 39.0), ECHO_FIRST);
        // A first copy that held lets the next echo of that length go deep.
        let mut held = Echoes::default();
        held.observe(40, ECHO_FIRST, ECHO_FIRST);
        let start = held.depth(&echo, cost, 3.0 / 39.0);
        assert!(start >= 8, "depth {start}");
        // The probe is per bin: a short match is still untried.
        assert!(!held.tried(8));
        // A drafter keeping 4.5 tokens a 47 ms step is no reason not to try the first echo: an
        // untried echo never learns (the 2026-12-12 A/B's rewrite and extract replies). The try
        // is the short first copy too.
        assert_eq!(echoes.depth(&echo, cost, 5.5 / 47.0), ECHO_FIRST);
        // A sequence whose echoes keep every token verifies them to the end.
        for _ in 0..40 {
            echoes.observe(40, 10, 10);
        }
        assert_eq!(echoes.depth(&echo, cost, 5.5 / 47.0), ECHO_MOST);
        // One echo that breaks at once is enough to go back to such a drafter.
        let mut missed = Echoes::default();
        missed.observe(40, ECHO_MOST, 0);
        assert_eq!(missed.depth(&echo, cost, 5.5 / 47.0), 0);
        // A drafter at 6 tokens a 47 ms step against echoes that go on half the time: draft.
        let mut poor = Echoes::default();
        for _ in 0..40 {
            poor.observe(40, 4, 1);
        }
        assert!(poor.continues(40) < 0.6);
        assert_eq!(poor.depth(&echo, cost, 6.0 / 47.0), 0);
        // The bins are by match length: the short matches' record is their own.
        assert!((poor.continues(8) - ECHO_PRIOR).abs() < 1e-12);
        let chain = echoes.chain(&echo);
        assert_eq!(chain.len(), ECHO_MOST);
        assert!(chain.windows(2).all(|pair| pair[1] < pair[0]));
    }

    #[test]
    fn global_echoes_matches_across_requests_and_respects_boundaries() {
        let skip = u32::MAX;
        let mut ge = GlobalEchoes::default();
        // Request 1: [10..20] followed by [100, 101, 102]
        let req1: Vec<u32> = (10..20).chain([100, 101, 102]).collect();
        ge.learn(&req1, skip);
        // Request 2 shares the 6-token suffix 14..20: recovers [100, 101, 102].
        let tail6: Vec<u32> = (14..20).collect();
        let hit = ge
            .find(&tail6, 8, GLOBAL_ECHO_GRAM, skip)
            .expect("6-gram hit");
        assert_eq!(hit.tokens, vec![100, 101, 102]);
        assert_eq!(hit.matched, 6);
        // Asking for min_match = 8 rejects a 6-token tail.
        assert_eq!(ge.find(&tail6, 8, ECHO_GRAM, skip), None);
        // An 8-token tail succeeds at min_match = 8 and stops cleanly at the request sentinel.
        let tail8: Vec<u32> = (12..20).collect();
        let hit8 = ge.find(&tail8, 8, ECHO_GRAM, skip).expect("8-gram hit");
        assert_eq!(hit8.tokens, vec![100, 101, 102]);
        assert_eq!(hit8.matched, 8);
        // Request 3 updates the continuation of 12..20: latest wins, and sentinel prevents bleed.
        let req3: Vec<u32> = (12..20).chain([200, 201]).collect();
        ge.learn(&req3, skip);
        let hit_new = ge.find(&tail8, 8, ECHO_GRAM, skip).expect("updated hit");
        assert_eq!(hit_new.tokens, vec![200, 201]);
    }
}
