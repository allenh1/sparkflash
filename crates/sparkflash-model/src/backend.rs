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

//! The backend contract: how a model definition runs on one host.
//!
//! A model pack owns the architecture and the weights. A backend owns the state and the
//! arithmetic that turns a prompt into logits. This module names the seam between them so the
//! serving layer can drive a model without knowing whether the execution is the CPU reference,
//! a CUDA session, or a test double.
//!
//! The contract is deliberately one step at a time. Prefill consumes a prompt and returns the
//! last position's logits plus the token the backend chose; decode consumes one token and returns
//! the next step. A serving adapter dispatches at the step boundary, which is once per token, not
//! once per tensor or kernel.

use crate::capabilities::Capabilities;
use crate::descriptor::ModelDescriptor;
use crate::vision::{ImageSpan, VisionImage};

/// A backend failure.
///
/// The message is written for an operator; the code is the stable category a serving layer can
/// expose. Backend implementations decide which category their failure belongs to.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct BackendError {
    /// The stable machine-readable category.
    code: &'static str,
    /// The operator-facing explanation.
    message: String,
}

impl BackendError {
    /// A failure with a caller-supplied category.
    #[must_use]
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    /// The stable machine-readable category.
    #[must_use]
    pub fn code(&self) -> &'static str {
        self.code
    }

    /// The operator-facing explanation.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

/// What one prefill or decode step produced.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StepOutput {
    /// The logits of the last position. Empty when the backend does not expose them.
    pub logits: Vec<f32>,
    /// The token the backend selected for the next position, or None when generation is done.
    pub next_token: Option<u32>,
    /// Draft tokens after the anchor, for a backend with speculative decoding. Empty when the
    /// backend drafts nothing; a generational adapter may use it as evidence, but must not treat
    /// a draft as an emitted token.
    pub draft: Vec<u32>,
}

/// What a sequence's speculative decoder has done so far.
///
/// The serving layer reports these per request; a backend that drafts nothing keeps the zero
/// default, which reads as "no speculation" in the stats block.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Speculation {
    /// Forward passes that verified at least one draft token.
    pub verify_steps: usize,
    /// Draft tokens those passes offered.
    pub drafts_proposed: usize,
    /// Draft tokens the model's own choice agreed with.
    pub drafts_accepted: usize,
}

/// The sampling configuration for one request.
///
/// This mirrors the protocol's sampling fields so a model backend can apply them with the
/// arithmetic and random source it owns. The serving layer sets it on a fresh session before
/// prefill; a backend that has no sampling stage may ignore it and return a deterministic token.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    /// 0.0 is greedy; above it the backend's seeded distribution.
    pub temperature: f32,
    /// Nucleus threshold; 1.0 disables it.
    pub top_p: f32,
    /// Keep this many most likely tokens; 0 and -1 disable it.
    pub top_k: i32,
    /// Repetition penalty over the prompt and the generated tokens; 1.0 disables it.
    pub repetition_penalty: f32,
    /// Presence penalty over generated tokens; 0.0 disables it.
    pub presence_penalty: f32,
    /// Frequency penalty over generated tokens; 0.0 disables it.
    pub frequency_penalty: f32,
    /// The deterministic seed when the request named one.
    pub seed: u64,
    /// How many of the consumed tokens are the prompt.
    pub prompt_len: usize,
    /// Whether the caller will read this step's logits row (a request for logprobs). A head
    /// whose pick is the row's argmax may choose it on the device and leave the row there when
    /// this is false, because nothing reads it; when it is true the row must come back.
    pub logprobs: bool,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 0,
            prompt_len: 0,
            logprobs: false,
        }
    }
}

/// One sequence's backend state.
///
/// A session serves one request at a time. It is `Send`, so a serving adapter may move it between
/// worker threads and keep it between requests, but it is not `Sync`: exactly one thread calls
/// [`ModelSession::prefill`] or [`ModelSession::decode`] at a time. A backend whose sessions share
/// mutable engine state must serialize that state itself; see [`ModelBackend`].
pub trait ModelSession: Send {
    /// Applies this request's sampler before any step.
    ///
    /// The default keeps the backend's own deterministic choice, which is the right behavior for
    /// a test double and for a backend that has not implemented sampling yet.
    fn set_sampling(&mut self, sampling: Sampling) {
        let _ = sampling;
    }

    /// Consumes a prompt and returns the first step.
    ///
    /// # Errors
    /// A backend failure, such as a shape mismatch or an exhausted context.
    fn prefill(&mut self, tokens: &[u32]) -> Result<StepOutput, BackendError>;

    /// Consumes a prompt whose image spans take `images`' features, and returns the first step.
    ///
    /// The images are in prompt order and their spans lie inside `tokens`. Without images this is
    /// [`Self::prefill`]. The default refuses any image: a session that cannot encode one must
    /// say so rather than read the placeholders as text.
    ///
    /// # Errors
    /// As [`Self::prefill`], and a session without a vision path refuses images.
    fn prefill_images(
        &mut self,
        tokens: &[u32],
        images: &[VisionImage],
    ) -> Result<StepOutput, BackendError> {
        if images.is_empty() {
            return self.prefill(tokens);
        }
        Err(BackendError::new(
            "vision",
            format!(
                "this session has no vision path for the request's {} images",
                images.len()
            ),
        ))
    }

    /// Consumes one generated token and returns the next step.
    ///
    /// # Errors
    /// A backend failure, such as a shape mismatch or an exhausted context.
    fn decode(&mut self, token: u32) -> Result<StepOutput, BackendError>;

    /// The speculative decoder's counts for this sequence so far.
    ///
    /// The default is zero, for a backend that drafts nothing.
    fn speculation(&self) -> Speculation {
        Speculation::default()
    }

    /// The tokens whose state this sequence holds, when it can continue from them.
    ///
    /// A serving adapter may keep a session between requests and hand it a prompt that starts
    /// with these tokens; the session then forwards only the rest. `None` - the default - says
    /// the session cannot serve another request, and the adapter opens a fresh one. A history
    /// counts only tokens the sequence has actually forwarded and still holds: a state that is
    /// ahead of them (an un-consumed speculative tail, say) must report `None` rather than a
    /// prefix it cannot honour.
    fn reusable_prefix(&self) -> Option<&[u32]> {
        None
    }

    /// A shorter prefix of [`Self::reusable_prefix`] the sequence can go back to, when it can.
    ///
    /// A session that kept its state at an earlier point (the end of its last prompt, say) may
    /// take a prompt that starts with these tokens and parts from the rest of its history: it
    /// rewinds to them and forwards the rest, and reports them as the hit. An adapter offers it
    /// such a prompt only when the prompt goes past them. `None` - the default - says the session
    /// has no such point.
    fn rewind_prefix(&self) -> Option<&[u32]> {
        None
    }

    /// The ids of a state kept outside this sequence (a state store's) that agree with
    /// `prompt` id for id up to their last, which is another id than the prompt's there.
    ///
    /// An adapter that can spell the prompt with these ids instead, byte for byte, hands a
    /// fresh sequence that spelling, and the sequence takes the stored state up. `None` - the
    /// default - for a session with no such store, or when the store's longest state for the
    /// prompt is in the prompt's own ids.
    fn stored_spelling(&self, _prompt: &[u32]) -> Option<Vec<u32>> {
        None
    }

    /// The images [`Self::reusable_prefix`] holds: their spans as they were fed, content keys
    /// included.
    ///
    /// A history is ids, and an image's placeholders are the same ids whatever the image, so an
    /// adapter continues a history that holds images only with a prompt that carries these same
    /// images at these same spans. The ones that start before [`Self::rewind_prefix`]'s end are
    /// the rewind point's. The default - none - suits a session that keeps no image with its
    /// history: a prompt with an image inside the held tokens then starts a fresh sequence.
    fn held_images(&self) -> &[ImageSpan] {
        &[]
    }

    /// How many of the last [`Self::prefill`]'s tokens the sequence already held.
    ///
    /// This is what the request reports as its cache hit. The default is zero, for a session
    /// that forwards every prompt token.
    fn cached_tokens(&self) -> usize {
        0
    }

    /// How many of [`Self::cached_tokens`] the last [`Self::prefill`] took from a state store
    /// (the KV pool) and not from what the sequence held itself.
    ///
    /// `None`, the default, is a session with no state store: it has no such count to report,
    /// which is not the same as a store that answered nothing.
    fn stored_tokens(&self) -> Option<usize> {
        None
    }

    /// Says the request is over and the adapter keeps the session for a later one: whatever the
    /// sequence holds may be given up for another sequence that needs the memory, after which
    /// [`Self::reusable_prefix`] no longer names it. The default does nothing, for a session that
    /// holds its memory until it is dropped.
    fn park(&mut self) {}
}

/// How a model runs on one host.
///
/// A backend is a factory for sessions, not a session itself: it can be shared, while each
/// request gets its own state. [`ModelBackend::open_session`] may be called from several worker
/// threads at once, and those sessions may run concurrently, so a backend whose sessions share
/// mutable engine state must serialize that state itself. Read-only weights and handles may be
/// shared; per-session streams and scratch allocations are the backend's choice. The descriptor
/// is the identity the serving layer reports; the capabilities are what this backend can actually
/// execute, which may be narrower than what the model family supports when loaded fully.
pub trait ModelBackend: Send + Sync {
    /// The model this backend executes.
    fn descriptor(&self) -> &ModelDescriptor;

    /// What this backend can serve.
    ///
    /// The default takes the descriptor's capabilities. A backend that does not load an optional
    /// tower narrows the answer rather than advertising a channel it cannot run.
    fn capabilities(&self) -> Capabilities {
        self.descriptor().capabilities
    }

    /// The interconnect this backend's ranks exchange over, when it serves a group.
    ///
    /// A single-process backend leaves this `None`, and the serving layer reports that there is no
    /// cluster behind it. A backend that is one rank of a group names the transport honestly, so
    /// the model card and the cluster stats do not claim "no cluster" for a four-host server.
    fn fabric_mode(&self) -> Option<&'static str> {
        None
    }

    /// Opens a fresh sequence.
    ///
    /// # Errors
    /// A backend failure, such as unavailable weights or an unsupported configuration.
    fn open_session(&self) -> Result<Box<dyn ModelSession>, BackendError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_backend_error_keeps_its_code_and_message() {
        let error = BackendError::new("weights", "the shard is missing");
        assert_eq!(error.code(), "weights");
        assert_eq!(error.message(), "the shard is missing");
        assert_eq!(error.to_string(), "the shard is missing");
    }

    #[test]
    fn default_sampling_is_the_disabled_configuration() {
        let sampling = Sampling::default();
        assert_eq!(sampling.temperature, 0.0);
        assert_eq!(sampling.top_p, 1.0);
        assert_eq!(sampling.top_k, 0);
        assert_eq!(sampling.repetition_penalty, 1.0);
        assert_eq!(sampling.presence_penalty, 0.0);
        assert_eq!(sampling.frequency_penalty, 0.0);
    }
}
