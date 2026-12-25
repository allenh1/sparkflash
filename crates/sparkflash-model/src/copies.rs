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

//! Where a sequence's end occurred before in its own history, and how likely the copy goes on.
//!
//! [`CopyIndex`] is a hash-chain match finder over the whole history (the LZ77 structure): every
//! position is reachable from its last [`GRAM`] tokens, newest first, so the longest earlier match
//! is found among many occurrences and at any distance. [`CopyOdds`] is the estimate that a copied
//! token is kept, by how many tokens already agree.
//!
//! [`Copies`] joins the two with the drafter's chain: a [`Plan`] is the drafter's first tokens and
//! then the copy that follows them, cut where a further row stops paying for itself.
//!
//! A copied token is a draft like any other: it is kept only where the verify row picks it. All
//! are functions of the sequence's tokens and the verify outcomes, so every rank decides alike.

use crate::speculation::StepCost;

/// The tokens a match shares at least; the index's key width.
pub const GRAM: usize = 4;
/// The longest match measured.
pub const LOOKBACK: usize = 64;
/// The most earlier occurrences one search compares.
const CHAIN: usize = 96;
/// The index's head slots (a power of two); a collision costs a comparison, never a wrong match.
const HEADS: usize = 1 << 18;
const NONE: u32 = u32::MAX;

/// An earlier occurrence of the history's end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Match {
    /// The history position whose token followed the occurrence.
    pub from: usize,
    /// How many tokens before `from` equal the end's, at most [`LOOKBACK`].
    pub matched: usize,
}

/// Every position of a history by the [`GRAM`] tokens before it, newest first.
#[derive(Debug, Clone, Default)]
pub struct CopyIndex {
    heads: Vec<u32>,
    /// `older[e]` is the next older position with `e`'s key; positions below [`GRAM`] hold none.
    older: Vec<u32>,
}

fn slot(gram: &[u32]) -> usize {
    let mut hash = 0u64;
    for &token in gram {
        hash = (hash ^ u64::from(token)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        hash ^= hash >> 29;
    }
    (hash >> 20) as usize & (HEADS - 1)
}

impl CopyIndex {
    /// Learns the positions of `tokens` not learnt yet. The history only grows between calls:
    /// a caller passes committed tokens, never drafts.
    pub fn learn(&mut self, tokens: &[u32]) {
        if self.heads.is_empty() {
            self.heads = vec![NONE; HEADS];
        }
        // Position `len` has nothing after it yet: it is learnt once a token follows it.
        self.older
            .reserve(tokens.len().saturating_sub(self.older.len()));
        for end in self.older.len()..tokens.len() {
            if end < GRAM {
                self.older.push(NONE);
                continue;
            }
            let head = &mut self.heads[slot(&tokens[end - GRAM..end])];
            self.older.push(*head);
            *head = end as u32;
        }
    }

    /// The longest earlier occurrence of the end of `tokens ++ drafts`, the newest of equals; the
    /// drafts are the reply's assumed next tokens. An occurrence never spans or is followed by
    /// `skip` (an image position). None when no occurrence shares [`GRAM`] tokens.
    #[must_use]
    pub fn find(&self, tokens: &[u32], drafts: &[u32], skip: u32) -> Option<Match> {
        let kept = LOOKBACK.saturating_sub(drafts.len()).min(tokens.len());
        let mut end = [0u32; LOOKBACK];
        let drafts = &drafts[drafts.len().saturating_sub(LOOKBACK)..];
        end[..kept].copy_from_slice(&tokens[tokens.len() - kept..]);
        end[kept..kept + drafts.len()].copy_from_slice(drafts);
        self.find_tail(tokens, &end[..kept + drafts.len()], skip)
    }

    /// The longest occurrence in `tokens` (the text this index learnt) of the end of `end`, a text
    /// that need not be there, the newest of equals: [`Self::find`]'s rule.
    #[must_use]
    pub fn find_tail(&self, tokens: &[u32], end: &[u32], skip: u32) -> Option<Match> {
        if self.heads.is_empty() || end.len() < GRAM {
            return None;
        }
        let end = &end[end.len().saturating_sub(LOOKBACK)..];
        let mut at = self.heads[slot(&end[end.len() - GRAM..])];
        let mut best: Option<Match> = None;
        for _ in 0..CHAIN {
            if at == NONE {
                break;
            }
            let from = at as usize;
            at = self.older[from];
            if from >= tokens.len() || tokens[from] == skip {
                continue;
            }
            let matched = end
                .iter()
                .rev()
                .zip(tokens[..from].iter().rev())
                .take_while(|&(want, have)| want == have && *have != skip)
                .count();
            if matched >= GRAM && best.is_none_or(|best| matched > best.matched) {
                best = Some(Match { from, matched });
                if matched == end.len() {
                    break;
                }
            }
        }
        best
    }
}

/// At most `most` tokens that followed `found`, stopping before `skip`.
#[must_use]
pub fn copied(tokens: &[u32], found: Match, most: usize, skip: u32) -> Vec<u32> {
    tokens[found.from..]
        .iter()
        .copied()
        .take(most)
        .take_while(|&token| token != skip)
        .collect()
}

/// The agreement lengths [`CopyOdds`] counts in: below 4 (never matched), 4, 6, 8, 12, 16, 24, 32
/// and up.
const EDGES: [usize; 8] = [4, 6, 8, 12, 16, 24, 32, 48];
const BINS: usize = EDGES.len() + 1;
/// What each bin starts at (measured on agentic transcripts, docs/next-optimization-levers.md)
/// and the pseudo-count it starts with.
const PRIOR: [f64; BINS] = [0.50, 0.64, 0.78, 0.71, 0.78, 0.84, 0.90, 0.94, 0.96];
const PRIOR_COUNT: f64 = 6.0;
/// The most weight past outcomes hold in a bin, so the odds follow the reply.
const MEMORY: f64 = 64.0;

/// The chance that a copied token is kept, by the tokens that agree before it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CopyOdds {
    kept: [f64; BINS],
    seen: [f64; BINS],
}

impl CopyOdds {
    fn bin(agreed: usize) -> usize {
        EDGES.iter().take_while(|&&edge| agreed >= edge).count()
    }

    /// The chance that the token after `agreed` agreeing ones is kept.
    #[must_use]
    pub fn next(&self, agreed: usize) -> f64 {
        let b = Self::bin(agreed);
        (self.kept[b] + PRIOR[b] * PRIOR_COUNT) / (self.seen[b] + PRIOR_COUNT)
    }

    /// The chance of each of `count` copied tokens after a match of `matched`, the ones before it
    /// kept: each kept token lengthens the agreement the next one is judged by.
    #[must_use]
    pub fn each(&self, matched: usize, count: usize) -> Vec<f64> {
        (0..count).map(|j| self.next(matched + j)).collect()
    }

    /// `verified` tokens of a copy after a match of `matched` were verified and the first `kept`
    /// were kept.
    pub fn observe(&mut self, matched: usize, verified: usize, kept: usize) {
        for j in 0..verified.min(kept + 1) {
            let b = Self::bin(matched + j);
            if self.seen[b] >= MEMORY {
                self.seen[b] *= 0.5;
                self.kept[b] *= 0.5;
            }
            self.seen[b] += 1.0;
            if j < kept {
                self.kept[b] += 1.0;
            }
        }
    }
}

/// The most tokens a plan verifies after the anchor: a tree step's nodes hold no more.
pub const COPY_MOST: usize = 14;
/// How sure a copy's first token must be for the step to verify it without drafting.
const LEAD_ODDS: f64 = 0.95;
/// How much longer a shared step may run for the rows of a copy past its first few
/// ([`crate::speculation::ECHO_FIRST`]): the group's token rate decides the rows, this bounds what
/// the sequences that do not copy pay for them.
pub const COPY_SHARE_GROWTH: f64 = 0.2;

/// Which of the copy's uses are on (`speculation.copies`): the whole-history index and its learnt
/// odds always, the others by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyParts {
    /// `splice`: a copy may follow any prefix of the draft, not only the verified depth's end.
    pub splice: bool,
    /// `lead`: a copy that is nearly sure takes the drafter's place, and the step drafts nothing.
    pub lead: bool,
    /// `fuse`: a draft the copy agrees with is as likely as the surer of the two.
    pub fuse: bool,
    /// `branch`: where the draft and the copy differ, the one the plan leaves out is verified
    /// beside it when it pays for its rows.
    pub branch: bool,
    /// `shared`: steps of several sequences take copies too.
    pub shared: bool,
    /// `warm`: a sequence starts from what the one that ended last learnt.
    pub warm: bool,
    /// `cost`: rows are weighed at [`COPY_COST`] and at the token rate of
    /// the reply's recent steps ([`Pace`]).
    pub cost: bool,
}

impl CopyParts {
    /// Every part.
    const ALL: Self = Self {
        splice: true,
        lead: true,
        fuse: true,
        branch: true,
        shared: true,
        warm: true,
        cost: true,
    };
    /// The parts `on` names: those that measured faster beside the index and its odds
    /// (docs/next-optimization-levers.md has each one's arm).
    const ON: Self = Self {
        shared: true,
        cost: true,
        ..Self::BARE
    };
    const BARE: Self = Self {
        splice: false,
        lead: false,
        fuse: false,
        branch: false,
        shared: false,
        warm: false,
        cost: false,
    };

    /// The parts `value` names: `on` (or `1`: the ones that pay), `all`, `off` (or `0`: None),
    /// `index` (the index and odds alone), or a comma list of parts, a `-` before a part taking it
    /// from `all`.
    ///
    /// # Errors
    /// A name that is none of these.
    pub fn parse(value: &str) -> Result<Option<Self>, String> {
        let value = value.trim();
        match value {
            "" | "0" | "off" | "false" => return Ok(None),
            "1" | "on" | "true" => return Ok(Some(Self::ON)),
            "all" => return Ok(Some(Self::ALL)),
            _ => {}
        }
        let names: Vec<&str> = value.split(',').map(str::trim).collect();
        let mut parts = if names.iter().all(|name| name.starts_with('-')) {
            Self::ALL
        } else {
            Self::BARE
        };
        for name in names {
            let (on, part) = name
                .strip_prefix('-')
                .map_or((true, name), |part| (false, part));
            match part {
                "index" if on => {}
                "splice" => parts.splice = on,
                "lead" => parts.lead = on,
                "fuse" => parts.fuse = on,
                "branch" => parts.branch = on,
                "shared" => parts.shared = on,
                "warm" => parts.warm = on,
                "cost" => parts.cost = on,
                _ => {
                    return Err(format!(
                        "speculation.copies: `{name}` is none of on, all, off, index, splice, \
                         lead, fuse, branch, shared, warm, cost"
                    ));
                }
            }
        }
        Ok(Some(parts))
    }
}

/// The copy that follows the history's end: its match and its tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Copy {
    /// How many tokens agreed before the first copied one.
    pub matched: usize,
    /// The copied tokens.
    pub tokens: Vec<u32>,
}

/// What a step verifies after its anchor: the drafter's first `drafted` tokens, then the copy that
/// follows them.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Plan {
    /// The tokens, in order.
    pub tokens: Vec<u32>,
    /// The chance each is kept given the ones before it.
    pub odds: Vec<f64>,
    /// How many are the drafter's; the rest are the copy's.
    pub drafted: usize,
    /// How many tokens agreed before the copy's first (0 without a copy).
    pub matched: usize,
}

impl Plan {
    /// How many of the tokens are copied.
    #[must_use]
    pub fn copied(&self) -> usize {
        self.tokens.len() - self.drafted
    }

    /// Keeps the first `depth` tokens.
    pub fn cut(&mut self, depth: usize) {
        self.tokens.truncate(depth);
        self.odds.truncate(depth);
        self.drafted = self.drafted.min(self.tokens.len());
    }

    /// The chance that tokens `0..=j` are all kept, for each token.
    #[must_use]
    pub fn chain(&self) -> Vec<f64> {
        running(&self.odds)
    }
}

fn running(odds: &[f64]) -> Vec<f64> {
    odds.iter()
        .scan(1.0, |chain, &odds| {
            *chain *= odds;
            Some(*chain)
        })
        .collect()
}

/// The depth of `odds` whose expected tokens, less what its rows cost at `rate` tokens a ms, are
/// the most, with that value (the anchor's own token and the step's fixed cost left out, as they
/// are every depth's).
fn worth(odds: &[f64], rate: f64, row_ms: f64) -> (usize, f64) {
    let (mut best, mut value) = ((0, 0.0), 0.0);
    for (depth, chained) in (1..).zip(running(odds)) {
        value += chained - rate * row_ms;
        if value > best.1 {
            best = (depth, value);
        }
    }
    best
}

/// How far `offered`'s start equals `kept`, the step's own tokens, and how many of its tokens that
/// settles: the first that differs is settled too, one past `kept` is not.
#[must_use]
pub fn settled(offered: &[u32], kept: &[u32]) -> (usize, usize) {
    let agreed = offered
        .iter()
        .zip(kept)
        .take_while(|(offered, kept)| offered == kept)
        .count();
    (offered.len().min(kept.len()).min(agreed + 1), agreed)
}

/// The step cost the copies' rows are weighed at. Of the costs tried on the released build
/// (docs/next-optimization-levers.md) the one that decoded fastest; a row's measured wall is nearer
/// 3 ms, and weighing it at that verifies rows that do not pay.
pub const COPY_COST: StepCost = StepCost {
    step_ms: 28.0,
    row_ms: 4.0,
    prior_tokens_per_ms: 0.08,
};

/// The token rate of the recent steps (tokens a modelled ms), copied tokens included.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Pace {
    tokens: f64,
    ms: f64,
}

/// The prior's weight and the most time the rate remembers (modelled ms).
const PACE_PRIOR_MS: f64 = 160.0;
const PACE_MEMORY_MS: f64 = 4000.0;

impl Pace {
    /// The rate, `prior`'s until steps have shown their own.
    #[must_use]
    pub fn rate(&self, prior: f64) -> f64 {
        (self.tokens + prior * PACE_PRIOR_MS) / (self.ms + PACE_PRIOR_MS)
    }

    /// A step of `ms` emitted `tokens`.
    pub fn observe(&mut self, tokens: usize, ms: f64) {
        if self.ms > PACE_MEMORY_MS {
            self.tokens *= 0.5;
            self.ms *= 0.5;
        }
        self.tokens += tokens as f64;
        self.ms += ms;
    }
}

/// One sequence's copies: the index over its history, the odds its copies held and its rate.
#[derive(Debug, Clone, Default)]
pub struct Copies {
    index: CopyIndex,
    /// The odds learnt so far.
    pub odds: CopyOdds,
    /// The rate of its lone steps.
    pub pace: Pace,
}

impl Copies {
    /// A sequence that starts from the odds of one before it.
    #[must_use]
    pub fn warmed(odds: CopyOdds) -> Self {
        Self {
            odds,
            ..Self::default()
        }
    }

    /// The copy after `history ++ drafts`, at most `most` tokens. The index has learnt `history`.
    fn after(&self, history: &[u32], drafts: &[u32], most: usize, skip: u32) -> Option<Copy> {
        let found = self.index.find(history, drafts, skip)?;
        let tokens = copied(history, found, most, skip);
        (!tokens.is_empty()).then_some(Copy {
            matched: found.matched,
            tokens,
        })
    }

    /// The copy that follows `history`'s end, at most `most` tokens; learns `history` first.
    pub fn at_end(&mut self, history: &[u32], most: usize, skip: u32) -> Option<Copy> {
        self.index.learn(history);
        self.after(history, &[], most, skip)
    }

    /// `copy` alone as the step's plan, when its first token is nearly sure: such a step need not
    /// draft. `rate` is the tokens a ms the sequence runs at.
    #[must_use]
    pub fn lead(&self, copy: &Copy, rate: f64, cost: StepCost) -> Option<Plan> {
        if self.odds.next(copy.matched) < LEAD_ODDS {
            return None;
        }
        let odds: Vec<f64> = self.odds.each(copy.matched, copy.tokens.len());
        let (depth, _) = worth(&odds, rate, cost.row_ms);
        (depth > 0).then(|| Plan {
            tokens: copy.tokens[..depth].to_vec(),
            odds: odds[..depth].to_vec(),
            drafted: 0,
            matched: copy.matched,
        })
    }

    /// The most worthwhile of the draft cut to its best depth and the draft's prefixes each
    /// followed by the copy that continues it. `sure[j]` is the drafter's calibrated chance of
    /// draft `j` given the ones before it, and `end` the copy after the history's own end.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn plan(
        &self,
        history: &[u32],
        drafts: &[u32],
        sure: &[f64],
        end: Option<&Copy>,
        parts: CopyParts,
        (rate, cost): (f64, StepCost),
        most: usize,
        skip: u32,
    ) -> Plan {
        let drafts = &drafts[..drafts.len().min(sure.len()).min(most)];
        let mut sure = sure[..drafts.len()].to_vec();
        if parts.fuse
            && let Some(end) = end
        {
            let agreed = settled(drafts, &end.tokens).1;
            for (j, sure) in sure.iter_mut().enumerate().take(agreed) {
                *sure = sure.max(self.odds.next(end.matched + j));
            }
        }
        let (depth, mut best) = worth(&sure, rate, cost.row_ms);
        let mut plan = Plan {
            tokens: drafts[..depth].to_vec(),
            odds: sure[..depth].to_vec(),
            drafted: depth,
            matched: 0,
        };
        for lead in 0..=drafts.len() {
            if !parts.splice && lead != depth {
                continue;
            }
            let copy = if lead == 0 {
                end.cloned()
            } else {
                self.after(history, &drafts[..lead], most - lead, skip)
            };
            let Some(copy) = copy else {
                continue;
            };
            let copy_tokens = &copy.tokens[..copy.tokens.len().min(most - lead)];
            let mut odds = sure[..lead].to_vec();
            odds.extend(self.odds.each(copy.matched, copy_tokens.len()));
            let (depth, value) = worth(&odds, rate, cost.row_ms);
            if depth > lead && value > best {
                best = value;
                let mut tokens = drafts[..lead].to_vec();
                tokens.extend_from_slice(&copy_tokens[..depth - lead]);
                odds.truncate(depth);
                plan = Plan {
                    tokens,
                    odds,
                    drafted: lead,
                    matched: copy.matched,
                };
            }
        }
        plan
    }

    /// The step's own tokens were `kept`: what that settles of the copy after the history's end
    /// (`end`, whether verified or not) and of the copy inside `plan`.
    pub fn observe(&mut self, end: Option<&Copy>, plan: &Plan, kept: &[u32]) {
        if let Some(end) = end {
            let (seen, agreed) = settled(&end.tokens, kept);
            self.odds.observe(end.matched, seen, agreed);
        }
        if plan.drafted > 0 && plan.copied() > 0 {
            let (seen, agreed) = settled(&plan.tokens, kept);
            if agreed >= plan.drafted {
                self.odds
                    .observe(plan.matched, seen - plan.drafted, agreed - plan.drafted);
            }
        }
    }
}

/// The tokens of `other` worth verifying beside `plan`, from the row where the two part: the
/// chance that the plan is wrong there and `other` is right, while it pays for a row. Answers the
/// whole path from the anchor (the shared start, then the worthwhile rest), or nothing.
#[must_use]
pub fn beside(plan: &Plan, other: &[u32], sure: &[f64], rate: f64, cost: StepCost) -> Vec<u32> {
    let part = settled(other, &plan.tokens).1;
    if part >= plan.tokens.len() || part >= other.len().min(sure.len()) {
        return Vec::new();
    }
    let before: f64 = plan.odds[..part].iter().product();
    let mut chance = before * (1.0 - plan.odds[part]);
    let worthwhile = sure[part..other.len().min(sure.len())]
        .iter()
        .take_while(|&&sure| {
            chance *= sure;
            chance > rate * cost.row_ms
        })
        .count();
    if worthwhile == 0 {
        return Vec::new();
    }
    other[..part + worthwhile].to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    const COST: StepCost = StepCost {
        step_ms: 34.0,
        row_ms: 3.0,
        prior_tokens_per_ms: 0.08,
    };
    const SKIP: u32 = u32::MAX;

    fn ready(history: &[u32]) -> Copies {
        let mut copies = Copies::default();
        copies.index.learn(history);
        copies
    }

    #[test]
    fn the_longest_match_wins_at_any_distance() {
        // The long match is 40,000 tokens back; a shorter, newer one is close.
        let mut history = vec![1, 2, 3, 4, 5, 6, 7, 8];
        history.extend(1000..41_000);
        history.extend([3, 4, 5, 6, 99, 50, 1, 2, 3, 4, 5, 6]);
        let copies = ready(&history);
        let copy = copies.after(&history, &[], 2, SKIP).expect("a match");
        assert_eq!((copy.matched, copy.tokens), (6, vec![7, 8]));
        // Nothing shares four tokens with an unseen end, and a copy stops at a skipped token.
        assert_eq!(copies.after(&history, &[77], 2, SKIP), None);
        assert_eq!(
            copies.after(&history, &[], 4, 8).map(|c| c.tokens),
            Some(vec![7])
        );
    }

    #[test]
    fn learning_in_pieces_equals_learning_at_once() {
        let history: Vec<u32> = (0..500).map(|i| i * i % 23).collect();
        let whole = ready(&history);
        let mut pieces = Copies::default();
        for end in [0, 3, 4, 5, 77, 500] {
            pieces.index.learn(&history[..end]);
        }
        assert_eq!(whole.index.older, pieces.index.older);
        assert_eq!(whole.index.heads, pieces.index.heads);
    }

    #[test]
    fn a_copy_follows_the_prefix_of_the_draft_it_continues() {
        // The draft's second token opens a line seen before; its third is a miss.
        let mut history: Vec<u32> = (100..140).collect();
        history.extend([7, 100, 101, 102]);
        let copies = ready(&history);
        let plan = copies.plan(
            &history,
            &[103, 104, 9],
            &[0.9, 0.9, 0.5],
            None,
            CopyParts::ALL,
            (0.08, COST),
            COPY_MOST,
            SKIP,
        );
        assert_eq!((plan.drafted, plan.matched), (2, 5));
        assert_eq!(plan.tokens[..3], [103, 104, 105]);
        assert_eq!(plan.tokens.len(), plan.odds.len());
        assert!(plan.tokens.len() <= COPY_MOST);
        // Without splicing only the verified depth's end is continued.
        let parts = CopyParts::parse("index").expect("a name").expect("on");
        let bare = copies.plan(
            &history,
            &[103, 104, 9],
            &[0.9, 0.9, 0.5],
            None,
            parts,
            (0.08, COST),
            COPY_MOST,
            SKIP,
        );
        assert_eq!((bare.drafted, bare.copied()), (3, 0));
    }

    #[test]
    fn a_step_settles_what_its_tokens_reach() {
        assert_eq!(settled(&[1, 2, 3], &[1, 2, 9]), (3, 2));
        assert_eq!(settled(&[1, 2, 3], &[1, 2]), (2, 2));
        assert_eq!(settled(&[4], &[1, 2]), (1, 0));
        // Copies that break lower the odds, and one that is never sure does not lead.
        let mut copies = Copies::default();
        let copy = Copy {
            matched: 50,
            tokens: vec![1, 2, 3],
        };
        assert!(copies.lead(&copy, 0.08, COST).is_some());
        for _ in 0..4 {
            copies.observe(Some(&copy), &Plan::default(), &[9]);
        }
        assert!(copies.lead(&copy, 0.08, COST).is_none());
    }

    #[test]
    fn the_other_source_runs_beside_a_doubtful_token() {
        let plan = Plan {
            tokens: vec![1, 2, 3],
            odds: vec![1.0, 0.4, 0.9],
            drafted: 3,
            matched: 0,
        };
        // 0.6 of the time the plan's second token is wrong: the other's 0.9 is worth a row, and
        // its next one (0.6 x 0.9 x 0.4) is not.
        assert_eq!(
            beside(&plan, &[1, 7, 8], &[1.0, 0.9, 0.4], 0.08, COST),
            [1, 7]
        );
        assert!(beside(&plan, &[1, 2, 3], &[1.0; 3], 0.08, COST).is_empty());
        assert!(beside(&plan, &[1, 7], &[1.0, 0.3], 0.08, COST).is_empty());
    }

    #[test]
    fn the_parts_are_named() {
        assert_eq!(CopyParts::parse("off"), Ok(None));
        assert_eq!(CopyParts::parse("on"), Ok(Some(CopyParts::ON)));
        assert_eq!(CopyParts::parse("all"), Ok(Some(CopyParts::ALL)));
        assert_eq!(
            CopyParts::parse("-branch,-lead"),
            Ok(Some(CopyParts {
                branch: false,
                lead: false,
                ..CopyParts::ALL
            }))
        );
        assert_eq!(
            CopyParts::parse("splice"),
            Ok(Some(CopyParts {
                splice: true,
                ..CopyParts::BARE
            }))
        );
        assert!(CopyParts::parse("splise").is_err());
    }
}
