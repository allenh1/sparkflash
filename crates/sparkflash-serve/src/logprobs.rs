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

//! vLLM's sample and prompt logprobs from raw logit rows: one home for every serving path (the
//! reference driver, the four-rank host and device paths, and the generic host driver).

use std::collections::HashMap;

use sparkflash_api::engine::{LogprobAlternative, LogprobSelection, TokenLogprob};

use crate::host::common_prefix_bytes;

// ---------------------------------------------------------------------------------------
// Logprob arithmetic
// ---------------------------------------------------------------------------------------
//
// vLLM's default `logprobs_mode` is "raw_logprobs": a reported logprob is the log-softmax of the
// *raw* logits, before temperature and before any penalty. That is what this section computes from
// the `StepOutput.logits` the reference pass already returns (the raw logits of the position it
// just fed). The logits are f32; the softmax accumulates in f64 so a 129,280-entry row does not
// lose the sum to f32 rounding, and every entry is `logit - max - ln(sum)`, which makes the row a
// distribution even when the logits are large.
//
// Everything here is gated on the request: a request that asked for no logprobs runs the loop
// below with `want_sample` and `want_prompt` false, so no row is normalised and no string is
// decoded. A request for the whole vocabulary is O(vocabulary) per position by definition; a
// prompt-logprobs request costs one pass over the prompt in bounded spans, not one re-forward per
// position (the CLI reference driver's `prompt_logprobs_pass`).

/// The log-softmax of one raw-logit row, in output-token-id order.
pub fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    // An all-masked row has no distribution; reporting the floor for every token is the only
    // honest answer, and the API layer clamps `-inf` to -9999 on the wire.
    if !max.is_finite() {
        return vec![f32::NEG_INFINITY; logits.len()];
    }
    let sum: f64 = logits
        .iter()
        .map(|&value| ((value - max) as f64).exp())
        .sum();
    if !(sum.is_finite() && sum > 0.0) {
        return vec![f32::NEG_INFINITY; logits.len()];
    }
    let log_sum = sum.ln();
    logits
        .iter()
        .map(|&value| ((value - max) as f64 - log_sum) as f32)
        .collect()
}

/// The 1-based competition rank of `token_logprob` in the row: one plus the number of tokens with a
/// strictly greater logprob, so tied tokens share a rank. That is vLLM's rank.
pub fn competition_rank(logprobs: &[f32], token_logprob: f32) -> u32 {
    let greater = logprobs
        .iter()
        .filter(|&&value| value > token_logprob)
        .count();
    u32::try_from(greater).unwrap_or(u32::MAX).saturating_add(1)
}

/// Descending logprob, ties broken by ascending token id.
///
/// The tie-break is what makes a tie deterministic: two tokens with the same logprob are reported
/// in token-id order, so the same request produces the same `top_logprobs` every time.
pub fn compare_logprobs(logprobs: &[f32], left: usize, right: usize) -> std::cmp::Ordering {
    logprobs[right]
        .partial_cmp(&logprobs[left])
        .unwrap_or(std::cmp::Ordering::Equal)
        .then_with(|| left.cmp(&right))
}

/// The indices of the `k` largest logprobs, in descending order.
pub fn top_k_indices(logprobs: &[f32], k: usize) -> Vec<usize> {
    let k = k.min(logprobs.len());
    if k == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..logprobs.len()).collect();
    if k < order.len() {
        order.select_nth_unstable_by(k, |left, right| compare_logprobs(logprobs, *left, *right));
        order.truncate(k);
    }
    order.sort_unstable_by(|left, right| compare_logprobs(logprobs, *left, *right));
    order
}

/// Collapses duplicate token ids the way vLLM's logprob dict does: the first insertion position is
/// kept and the later value overwrites it. Only the rank can differ for one id, so this is what
/// gives the sampled token the top-k positional rank when it also appears in the top-k.
pub fn collapse_entries(entries: Vec<LogprobAlternative>) -> Vec<LogprobAlternative> {
    let mut collapsed: Vec<LogprobAlternative> = Vec::with_capacity(entries.len());
    let mut positions: HashMap<u32, usize> = HashMap::with_capacity(entries.len());
    for entry in entries {
        match positions.get(&entry.token_id) {
            Some(&index) => collapsed[index] = entry,
            None => {
                positions.insert(entry.token_id, collapsed.len());
                collapsed.push(entry);
            }
        }
    }
    collapsed
}

/// Decodes token ids the way vLLM decodes a logprob token: one id at a time, with the preceding
/// sequence ids as context, because a byte-fallback token that completes a multi-byte UTF-8
/// character decodes to a replacement glyph on its own.
///
/// Single-token decodes that are already complete text are cached: they do not depend on the
/// context, and a top-k's alternatives recur at every position.
pub struct LogprobDecoder<'a> {
    /// Decodes a token-id slice to text. A closure rather than the tokenizer itself so the
    /// arithmetic and the correction are host-testable without a tokenizer file.
    decode_ids: &'a dyn Fn(&[u32]) -> Result<String, String>,
    /// The last (up to four) sequence ids before the position being decoded; vLLM's context depth.
    context: Vec<u32>,
    /// Complete single-token decodes, by token id.
    clean: HashMap<u32, String>,
}

impl<'a> LogprobDecoder<'a> {
    /// Creates a decoder backed by `decode_ids`, starting with an empty context window.
    pub fn new(decode_ids: &'a dyn Fn(&[u32]) -> Result<String, String>) -> Self {
        Self {
            decode_ids,
            context: Vec::new(),
            clean: HashMap::new(),
        }
    }

    /// Decodes one id against the current context, without advancing the context.
    pub fn decode(&mut self, token_id: u32) -> Result<String, String> {
        if let Some(text) = self.clean.get(&token_id) {
            return Ok(text.clone());
        }
        let raw = (self.decode_ids)(&[token_id])?;
        if raw.ends_with('\u{FFFD}') {
            return self.corrected(token_id);
        }
        self.clean.insert(token_id, raw.clone());
        Ok(raw)
    }

    /// Makes `token_id` the newest context id: the next position's tokens are decoded after it.
    pub fn push(&mut self, token_id: u32) {
        self.context.push(token_id);
        if self.context.len() > 4 {
            self.context.remove(0);
        }
    }

    /// vLLM's byte-fallback correction: retry the decode with up to four preceding ids until the
    /// text no longer ends in a replacement glyph, then report the part of that decode the clean
    /// prefix did not already carry.
    fn corrected(&self, token_id: u32) -> Result<String, String> {
        let available = self.context.len().min(4);
        for count in 1..=available {
            let start = self.context.len() - count;
            let mut ids: Vec<u32> = self.context[start..].to_vec();
            ids.push(token_id);
            let Ok(full) = (self.decode_ids)(&ids) else {
                continue;
            };
            if full.ends_with('\u{FFFD}') {
                continue;
            }
            // Byte-fallback context tokens decode to a replacement glyph; the clean prefix is the
            // start of the trailing run that is not one of those.
            let mut clean_end = count;
            for index in (0..count).rev() {
                match (self.decode_ids)(&[self.context[start + index]]) {
                    Ok(text) if text.ends_with('\u{FFFD}') => clean_end = index,
                    _ => break,
                }
            }
            let clean_prefix = if clean_end == 0 {
                String::new()
            } else {
                (self.decode_ids)(&self.context[start..start + clean_end]).unwrap_or_default()
            };
            return Ok(match full.strip_prefix(clean_prefix.as_str()) {
                Some(rest) => rest.to_owned(),
                None => {
                    let common = common_prefix_bytes(&clean_prefix, &full);
                    full[common..].to_owned()
                }
            });
        }
        Ok(String::new())
    }
}

/// Builds one position's [`TokenLogprob`] from its log-softmax row.
pub fn token_logprob(
    logprobs: &[f32],
    token_id: u32,
    token: String,
    selection: Option<LogprobSelection>,
    token_ids: &[u32],
    decoder: &mut LogprobDecoder<'_>,
) -> Result<TokenLogprob, String> {
    let token_logprob = logprobs
        .get(token_id as usize)
        .copied()
        .unwrap_or(f32::NEG_INFINITY);
    let unranked = token_ids.is_empty() && matches!(selection, Some(LogprobSelection::All));
    let rank = if unranked {
        None
    } else {
        Some(competition_rank(logprobs, token_logprob))
    };
    let mut entries = vec![LogprobAlternative {
        token_id,
        token: token.clone(),
        logprob: token_logprob,
        rank,
    }];
    if !token_ids.is_empty() {
        // vLLM's `logprob_token_ids`: the sampled token first, then the requested ids in request
        // order, each with its positional rank.
        for (index, &requested) in token_ids.iter().enumerate() {
            let Some(&value) = logprobs.get(requested as usize) else {
                continue;
            };
            entries.push(LogprobAlternative {
                token_id: requested,
                token: decoder.decode(requested)?,
                logprob: value,
                rank: Some(u32::try_from(index + 1).unwrap_or(u32::MAX)),
            });
        }
    } else {
        match selection {
            // No alternatives: the position's own token is all that was asked for.
            None => {}
            Some(LogprobSelection::All) => {
                // The whole vocabulary, id-ordered and unranked: -1's "unsorted and unranked".
                entries.clear();
                for (index, &value) in logprobs.iter().enumerate() {
                    entries.push(LogprobAlternative {
                        token_id: u32::try_from(index).unwrap_or(u32::MAX),
                        token: decoder.decode(u32::try_from(index).unwrap_or(u32::MAX))?,
                        logprob: value,
                        rank: None,
                    });
                }
            }
            Some(LogprobSelection::Top(count)) => {
                for (position, index) in top_k_indices(logprobs, count as usize)
                    .into_iter()
                    .enumerate()
                {
                    entries.push(LogprobAlternative {
                        token_id: u32::try_from(index).unwrap_or(u32::MAX),
                        token: decoder.decode(u32::try_from(index).unwrap_or(u32::MAX))?,
                        logprob: logprobs[index],
                        rank: Some(u32::try_from(position + 1).unwrap_or(u32::MAX)),
                    });
                }
                entries = collapse_entries(entries);
            }
        }
    }
    Ok(TokenLogprob {
        token_id,
        token,
        logprob: token_logprob,
        rank,
        top: entries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- logprob arithmetic (host only, no tokenizer file) -------------------------------

    /// A decoder that spells one id per token: the arithmetic tests need no tokenizer file.
    fn spelling_decoder(ids: &[u32]) -> Result<String, String> {
        Ok(ids
            .iter()
            .map(|id| format!("t{id}"))
            .collect::<Vec<_>>()
            .join("|"))
    }

    #[test]
    fn log_softmax_is_a_distribution_over_the_raw_logits() {
        let row = log_softmax(&[0.0, 0.0, 0.0]);
        let expected = -f64::from(3.0f32).ln() as f32;
        for value in &row {
            assert!((value - expected).abs() < 1e-6, "{value} != {expected}");
        }
        // A full-vocabulary row must still sum to one: the accumulation is f64, so the sum is not
        // lost to the row's width.
        let mut wide = vec![0.0f32; 129_280];
        wide[7] = 40.0;
        let total: f64 = log_softmax(&wide)
            .iter()
            .map(|value| f64::from(*value).exp())
            .sum();
        assert!(
            (total - 1.0).abs() < 1e-6,
            "a 129,280-entry row sums to {total}"
        );
        // An all-masked row has no distribution: every entry is the floor, never a NaN.
        let masked = log_softmax(&[f32::NEG_INFINITY, f32::NEG_INFINITY]);
        assert!(masked.iter().all(|value| *value == f32::NEG_INFINITY));
    }

    #[test]
    fn ranks_are_vllms_competition_ranks() {
        let row = [0.0f32, -0.1, -0.1, -2.0];
        assert_eq!(competition_rank(&row, 0.0), 1);
        assert_eq!(
            competition_rank(&row, -0.1),
            2,
            "only the strictly greater token outranks it; the tie shares the rank"
        );
        assert_eq!(competition_rank(&row, -2.0), 4);
    }

    #[test]
    fn top_k_ties_break_by_token_id_so_the_answer_is_deterministic() {
        let row = [-1.0f32, -2.0, -2.0, -3.0];
        assert_eq!(top_k_indices(&row, 2), vec![0, 1]);
        for _ in 0..8 {
            assert_eq!(
                top_k_indices(&row, 2),
                vec![0, 1],
                "the tie-break is stable"
            );
        }
        assert_eq!(top_k_indices(&row, 0), Vec::<usize>::new());
        assert_eq!(
            top_k_indices(&row, 99),
            vec![0, 1, 2, 3],
            "asking for more than the vocabulary reports the whole vocabulary in order"
        );
    }

    #[test]
    fn a_natural_top_k_reports_the_sampled_token_first_then_the_alternatives() {
        let decode = spelling_decoder;
        let mut decoder = LogprobDecoder::new(&decode);
        let row = log_softmax(&[-1.0, -2.0, -3.0, -0.5]);
        let entry = token_logprob(
            &row,
            3,
            "t3".to_owned(),
            Some(LogprobSelection::Top(2)),
            &[],
            &mut decoder,
        )
        .expect("the entry builds");
        assert_eq!(entry.token_id, 3);
        assert_eq!(entry.rank, Some(1), "the sampled token is the argmax here");
        assert_eq!(entry.top[0].token_id, 3);
        assert_eq!(
            entry.top.len(),
            2,
            "the sampled token is also in the top-2, so it collapses to one entry and the map is \
             sampled + one alternative"
        );
        assert_eq!(entry.top[0].rank, Some(1));
        assert_eq!(entry.top[1].token_id, 0);
        assert_eq!(entry.top[1].rank, Some(2));

        let only_sampled = token_logprob(
            &row,
            1,
            "t1".to_owned(),
            Some(LogprobSelection::Top(0)),
            &[],
            &mut decoder,
        )
        .expect("the entry builds");
        assert_eq!(
            only_sampled.top.len(),
            1,
            "top_logprobs=0 is the token alone"
        );
        assert_eq!(only_sampled.top[0].token_id, 1);
        assert_eq!(only_sampled.rank, Some(3), "one token outranks it");
    }

    #[test]
    fn the_requested_token_ids_replace_the_natural_top_k() {
        let decode = spelling_decoder;
        let mut decoder = LogprobDecoder::new(&decode);
        let row = log_softmax(&[-1.0, -2.0, -3.0, -0.5]);
        let entry = token_logprob(
            &row,
            1,
            "t1".to_owned(),
            Some(LogprobSelection::Top(2)),
            &[2, 3],
            &mut decoder,
        )
        .expect("the entry builds");
        let ids: Vec<u32> = entry
            .top
            .iter()
            .map(|alternative| alternative.token_id)
            .collect();
        assert_eq!(
            ids,
            vec![1, 2, 3],
            "sampled first, then the requested ids in order"
        );
        assert_eq!(entry.top[1].rank, Some(1));
        assert_eq!(entry.top[2].rank, Some(2));
    }

    #[test]
    fn whole_vocabulary_logprobs_are_id_ordered_and_unranked() {
        let decode = spelling_decoder;
        let mut decoder = LogprobDecoder::new(&decode);
        let row = log_softmax(&[-1.0, -2.0, -3.0]);
        let entry = token_logprob(
            &row,
            2,
            "t2".to_owned(),
            Some(LogprobSelection::All),
            &[],
            &mut decoder,
        )
        .expect("the entry builds");
        assert_eq!(entry.top.len(), 3);
        assert_eq!(entry.rank, None, "vLLM's -1 is unranked");
        assert!(
            entry
                .top
                .iter()
                .all(|alternative| alternative.rank.is_none())
        );
        let ids: Vec<u32> = entry
            .top
            .iter()
            .map(|alternative| alternative.token_id)
            .collect();
        assert_eq!(ids, vec![0, 1, 2], "id order, not logprob order");
    }

    #[test]
    fn a_byte_fallback_token_gets_the_character_it_completes() {
        let decode = |ids: &[u32]| -> Result<String, String> {
            match ids {
                [7] => Ok("\u{FFFD}".to_owned()),
                [6] => Ok("\u{FFFD}".to_owned()),
                [6, 7] => Ok("\u{e9}".to_owned()),
                [8] => Ok("a".to_owned()),
                other => spelling_decoder(other),
            }
        };
        let mut decoder = LogprobDecoder::new(&decode);
        assert_eq!(
            decoder.decode(7).expect("decodes"),
            "",
            "a genuinely incomplete sequence has no text yet"
        );
        decoder.push(6);
        assert_eq!(
            decoder.decode(7).expect("decodes"),
            "\u{e9}",
            "with the preceding half in context the character is the correction, not a replacement"
        );
        assert_eq!(decoder.decode(8).expect("decodes"), "a");
        assert_eq!(
            decoder.decode(8).expect("decodes"),
            "a",
            "a clean decode is cached"
        );
    }
}
