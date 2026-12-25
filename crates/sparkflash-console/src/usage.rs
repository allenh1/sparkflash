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

//! Reading what a call used out of the serving node's reply.
//!
//! The serving node answers in three dialects, and each says its token counts differently: the
//! chat and completions routes (`prompt_tokens`, with the cache split in
//! `prompt_tokens_details`), the responses route (`input_tokens`), and the messages route
//! (`input_tokens` that leave out `cache_read_input_tokens`). All three may carry the node's
//! own `x_deepseek_spark_stats`, which has the cache tiers and the measured rates. A count the
//! reply does not state stays unknown; it is never guessed and never read as zero.

use crate::db::Usage;
use bytes::Bytes;
use serde_json::Value;

/// What a reply said about its call.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Reading {
    /// The token counts.
    pub usage: Usage,
    /// Milliseconds to the first token, as the serving node measured it.
    pub ttft_ms: Option<f64>,
    /// Reply tokens a second.
    pub decode_tps: Option<f64>,
    /// Prompt tokens a second.
    pub prefill_tps: Option<f64>,
    /// The model that answered.
    pub model: Option<String>,
    /// The reply's error message, when it is one.
    pub error: Option<String>,
}

fn count(value: &Value, key: &str) -> Option<i64> {
    let value = value.get(key)?;
    value
        .as_i64()
        .or_else(|| value.as_u64().and_then(|count| i64::try_from(count).ok()))
        .or_else(|| {
            value
                .as_f64()
                .filter(|count| count.is_finite() && *count >= 0.0)
                .map(|count| count as i64)
        })
}

fn rate(value: &Value, key: &str) -> Option<f64> {
    value
        .get(key)?
        .as_f64()
        .filter(|rate| rate.is_finite() && *rate > 0.0)
}

fn keep(slot: &mut Option<i64>, found: Option<i64>) {
    if found.is_some() {
        *slot = found;
    }
}

impl Reading {
    /// Takes in one JSON document of a reply: the whole body, or one event of a stream. Later
    /// documents add to and correct earlier ones, which is how a stream states its counts.
    pub fn absorb(&mut self, document: &Value) {
        for holder in [
            Some(document),
            document.get("response"),
            document.get("message"),
        ]
        .into_iter()
        .flatten()
        {
            if let Some(usage) = holder.get("usage").filter(|usage| usage.is_object()) {
                self.absorb_usage(usage);
            }
            if let Some(stats) = holder
                .get("x_deepseek_spark_stats")
                .filter(|stats| stats.is_object())
            {
                self.absorb_stats(stats);
            }
            if self.model.is_none()
                && let Some(model) = holder.get("model").and_then(Value::as_str)
            {
                self.model = Some(model.to_owned());
            }
        }
        // A stream's last event may state only the reply's counts, at the top level.
        if let Some(error) = document.get("error") {
            let message = error
                .get("message")
                .and_then(Value::as_str)
                .or_else(|| error.as_str());
            if let Some(message) = message {
                self.error = Some(message.chars().take(500).collect());
            }
        }
    }

    fn absorb_usage(&mut self, usage: &Value) {
        let into = &mut self.usage;
        if usage.get("prompt_tokens").is_some() || usage.get("completion_tokens").is_some() {
            keep(&mut into.prompt, count(usage, "prompt_tokens"));
            keep(&mut into.completion, count(usage, "completion_tokens"));
            keep(&mut into.cached, count(usage, "prompt_cache_hit_tokens"));
            if let Some(details) = usage.get("prompt_tokens_details") {
                keep(&mut into.cached, count(details, "cached_tokens"));
                keep(&mut into.memory_hit, count(details, "uma_cached_tokens"));
                keep(&mut into.pool_hit, count(details, "pool_cached_tokens"));
                keep(&mut into.drive_hit, count(details, "nvme_cached_tokens"));
                keep(&mut into.image, count(details, "image_tokens"));
            }
            if let Some(details) = usage.get("completion_tokens_details") {
                keep(&mut into.reasoning, count(details, "reasoning_tokens"));
                keep(
                    &mut into.draft_accepted,
                    count(details, "accepted_prediction_tokens"),
                );
                keep(
                    &mut into.draft_rejected,
                    count(details, "rejected_prediction_tokens"),
                );
            }
        } else if usage.get("cache_read_input_tokens").is_some()
            || usage.get("cache_creation_input_tokens").is_some()
        {
            // The messages dialect counts the cached part of the prompt beside its input, not in it.
            keep(&mut into.cached, count(usage, "cache_read_input_tokens"));
            if let Some(input) = count(usage, "input_tokens") {
                into.prompt = Some(input + into.cached.unwrap_or(0));
            }
            keep(&mut into.completion, count(usage, "output_tokens"));
        } else {
            keep(&mut into.prompt, count(usage, "input_tokens"));
            keep(&mut into.completion, count(usage, "output_tokens"));
            if let Some(details) = usage.get("input_tokens_details") {
                keep(&mut into.cached, count(details, "cached_tokens"));
            }
            if let Some(details) = usage.get("output_tokens_details") {
                keep(&mut into.reasoning, count(details, "reasoning_tokens"));
            }
        }
    }

    fn absorb_stats(&mut self, stats: &Value) {
        if let Some(cache) = stats.get("kv_cache") {
            let into = &mut self.usage;
            if into.cached.is_none() {
                keep(&mut into.cached, count(cache, "global_kv_cached_tokens"));
            }
            keep(&mut into.memory_hit, count(cache, "uma_hit_tokens"));
            keep(&mut into.pool_hit, count(cache, "pool_hit_tokens"));
            keep(&mut into.drive_hit, count(cache, "nvme_restored_tokens"));
        }
        if let Some(timing) = stats.get("timing") {
            self.ttft_ms = rate(timing, "ttft_ms").or(self.ttft_ms);
            self.decode_tps = rate(timing, "decode_tok_per_s").or(self.decode_tps);
            self.prefill_tps = rate(timing, "prefill_tok_per_s").or(self.prefill_tps);
        }
    }
}

/// The most bytes of one stream event the scanner holds before it stops reading the stream.
const EVENT_LIMIT: usize = 8 << 20;

/// Reads a `text/event-stream` reply as it passes.
///
/// It finds the events that state usage and gives them to a [`Reading`]. When the gateway asked
/// for the usage chunk on a client's behalf it also takes that chunk out again, so the client
/// sees the stream it would have seen; it then passes whole events only.
#[derive(Debug, Default)]
pub struct SseScan {
    pending: Vec<u8>,
    strip_usage_chunk: bool,
    gave_up: bool,
}

/// Where the first event in `bytes` ends: the index after its blank line.
fn event_end(bytes: &[u8]) -> Option<usize> {
    let mut index = 0;
    while index + 1 < bytes.len() {
        if bytes[index] == b'\n' {
            if bytes[index + 1] == b'\n' {
                return Some(index + 2);
            }
            if bytes[index + 1] == b'\r' && bytes.get(index + 2) == Some(&b'\n') {
                return Some(index + 3);
            }
        }
        index += 1;
    }
    None
}

impl SseScan {
    /// A scanner; `strip_usage_chunk` removes the chat dialect's usage-only chunk from what is
    /// passed on.
    #[must_use]
    pub fn new(strip_usage_chunk: bool) -> Self {
        Self {
            pending: Vec::new(),
            strip_usage_chunk,
            gave_up: false,
        }
    }

    /// Takes the stream's next bytes and returns the bytes to pass to the client.
    pub fn feed(&mut self, bytes: Bytes, reading: &mut Reading) -> Bytes {
        if self.gave_up {
            return bytes;
        }
        self.pending.extend_from_slice(&bytes);
        let mut passed = Vec::new();
        let mut start = 0;
        while let Some(length) = event_end(&self.pending[start..]) {
            let event = &self.pending[start..start + length];
            if !self.read_event(event, reading) && self.strip_usage_chunk {
                passed.extend_from_slice(event);
            }
            start += length;
        }
        self.pending.drain(..start);
        if self.pending.len() > EVENT_LIMIT {
            // Not a stream of events after all. Stop reading it and pass everything from here on.
            self.gave_up = true;
            let rest = std::mem::take(&mut self.pending);
            if self.strip_usage_chunk {
                passed.extend_from_slice(&rest);
            }
        }
        if self.strip_usage_chunk {
            Bytes::from(passed)
        } else {
            bytes
        }
    }

    /// The bytes still held when the stream ends: an event that never got its blank line.
    pub fn finish(&mut self, reading: &mut Reading) -> Bytes {
        let rest = std::mem::take(&mut self.pending);
        if rest.is_empty() || self.gave_up {
            return Bytes::new();
        }
        let stripped = self.read_event(&rest, reading);
        if self.strip_usage_chunk && !stripped {
            Bytes::from(rest)
        } else {
            Bytes::new()
        }
    }

    /// Reads one event and says whether it is the usage-only chunk to take out.
    fn read_event(&self, event: &[u8], reading: &mut Reading) -> bool {
        let Ok(text) = std::str::from_utf8(event) else {
            return false;
        };
        let mut strip = false;
        for line in text.lines() {
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if !(data.contains("\"usage\"")
                || data.contains("x_deepseek_spark_stats")
                || data.contains("\"error\""))
            {
                continue;
            }
            let Ok(document) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            reading.absorb(&document);
            // The chat dialect's usage chunk: counts, and no choice at all.
            if document.get("usage").is_some_and(Value::is_object)
                && document
                    .get("choices")
                    .and_then(Value::as_array)
                    .is_some_and(Vec::is_empty)
            {
                strip = true;
            }
        }
        strip && self.strip_usage_chunk
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_chat_dialect_states_every_tier() {
        let mut reading = Reading::default();
        reading.absorb(&json!({
            "model": "deepseek-ai/DeepSeek-V4.1-Flash",
            "usage": {
                "prompt_tokens": 1000, "completion_tokens": 50, "total_tokens": 1050,
                "prompt_tokens_details": {"cached_tokens": 896, "uma_cached_tokens": 512, "pool_cached_tokens": 320, "nvme_cached_tokens": 64, "image_tokens": 0},
                "completion_tokens_details": {"reasoning_tokens": 7, "accepted_prediction_tokens": 30, "rejected_prediction_tokens": 5}
            },
            "x_deepseek_spark_stats": {"timing": {"ttft_ms": 210.0, "decode_tok_per_s": 137.9, "prefill_tok_per_s": 0.0}}
        }));
        let usage = reading.usage;
        assert_eq!(
            (usage.prompt, usage.completion, usage.cached),
            (Some(1000), Some(50), Some(896))
        );
        assert_eq!(
            (usage.memory_hit, usage.pool_hit, usage.drive_hit),
            (Some(512), Some(320), Some(64))
        );
        assert_eq!(
            (usage.reasoning, usage.draft_accepted, usage.draft_rejected),
            (Some(7), Some(30), Some(5))
        );
        assert_eq!(reading.decode_tps, Some(137.9));
        assert_eq!(
            reading.prefill_tps, None,
            "a rate of zero is not a measurement"
        );
        assert_eq!(usage.billable(), 1050);
    }

    #[test]
    fn an_unstated_count_stays_unknown() {
        let mut reading = Reading::default();
        reading.absorb(&json!({"usage": {"prompt_tokens": 12, "completion_tokens": 3}}));
        assert_eq!(reading.usage.pool_hit, None);
        assert_eq!(reading.usage.cached, None);
    }

    #[test]
    fn the_messages_dialect_counts_the_cached_prompt_beside_its_input() {
        let mut reading = Reading::default();
        reading.absorb(&json!({"type": "message_start", "message": {"usage": {"input_tokens": 100, "output_tokens": 0, "cache_read_input_tokens": 900}}}));
        reading.absorb(&json!({"type": "message_delta", "usage": {"input_tokens": 100, "output_tokens": 42, "cache_read_input_tokens": 900}}));
        assert_eq!(
            (
                reading.usage.prompt,
                reading.usage.cached,
                reading.usage.completion
            ),
            (Some(1000), Some(900), Some(42))
        );
    }

    #[test]
    fn the_responses_dialect_is_read_inside_its_response() {
        let mut reading = Reading::default();
        reading.absorb(&json!({"type": "response.completed", "response": {"usage": {
            "input_tokens": 80, "input_tokens_details": {"cached_tokens": 64}, "output_tokens": 9}}}));
        assert_eq!(
            (
                reading.usage.prompt,
                reading.usage.cached,
                reading.usage.completion
            ),
            (Some(80), Some(64), Some(9))
        );
    }

    fn stream() -> Vec<&'static str> {
        vec![
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1}}\n\n",
            "data: [DONE]\n\n",
        ]
    }

    #[test]
    fn a_stream_is_read_and_passed_untouched() {
        let mut scan = SseScan::new(false);
        let mut reading = Reading::default();
        let whole = stream().concat();
        // Cut in the middle of events: the scanner reads across the cuts.
        let mut out = Vec::new();
        for piece in whole.as_bytes().chunks(7) {
            out.extend_from_slice(&scan.feed(Bytes::copy_from_slice(piece), &mut reading));
        }
        out.extend_from_slice(&scan.finish(&mut reading));
        assert_eq!(out, whole.as_bytes());
        assert_eq!(reading.usage.prompt, Some(5));
    }

    #[test]
    fn the_usage_chunk_the_gateway_asked_for_is_taken_out_again() {
        let mut scan = SseScan::new(true);
        let mut reading = Reading::default();
        let whole = stream().concat();
        let mut out = Vec::new();
        for piece in whole.as_bytes().chunks(11) {
            out.extend_from_slice(&scan.feed(Bytes::copy_from_slice(piece), &mut reading));
        }
        out.extend_from_slice(&scan.finish(&mut reading));
        let events = stream();
        assert_eq!(
            String::from_utf8(out).expect("text"),
            [events[0], events[1], events[3]].concat()
        );
        assert_eq!(reading.usage.completion, Some(1));
    }

    #[test]
    fn an_event_ending_in_carriage_returns_is_one_event() {
        let mut scan = SseScan::new(true);
        let mut reading = Reading::default();
        let out = scan.feed(
            Bytes::from_static(b"data: {\"usage\":{\"prompt_tokens\":3},\"choices\":[{}]}\r\n\r\n"),
            &mut reading,
        );
        assert_eq!(reading.usage.prompt, Some(3));
        assert!(!out.is_empty(), "a chunk with a choice is the client's");
    }
}
