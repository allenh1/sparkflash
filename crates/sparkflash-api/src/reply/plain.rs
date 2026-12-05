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

//! The reply of a model whose prompt never writes a tool call (doc 11 T1c).
//!
//! No format lifts a call out of such a model's text, so the server does not claim tools:
//! [`PlainReplyEngine`] takes `tools` out of the engine's capabilities, which `GET /v1/models`
//! publishes, and refuses a request that offers tools with [`MissingCapability::tools`] before
//! any generation. With the refusal waived (`SPARKFLASH_IGNORE_UNAPPLIED_OPTIONS=1`) such a
//! request is served, and any call text stays in the content.

use std::sync::Arc;

use futures::stream::BoxStream;

use crate::engine::{
    Capabilities, ClusterStatsSnapshot, EngineEvent, EngineRequest, InferenceEngine,
    MissingCapability,
};

/// An engine serving a model that writes no tool call.
pub struct PlainReplyEngine {
    inner: Arc<dyn InferenceEngine>,
    refuse_tools: bool,
}

impl PlainReplyEngine {
    /// Wraps `inner`; `refuse_tools` false serves offered tools with call text left as content.
    #[must_use]
    pub fn layer(inner: Arc<dyn InferenceEngine>, refuse_tools: bool) -> Arc<dyn InferenceEngine> {
        Arc::new(Self {
            inner,
            refuse_tools,
        })
    }
}

impl InferenceEngine for PlainReplyEngine {
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    fn generate(&self, request: EngineRequest) -> BoxStream<'static, EngineEvent> {
        self.inner.generate(request)
    }

    fn vocab_size(&self) -> Option<usize> {
        self.inner.vocab_size()
    }

    fn independent_choices(&self) -> bool {
        self.inner.independent_choices()
    }

    fn cluster_stats(&self) -> ClusterStatsSnapshot {
        self.inner.cluster_stats()
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            tools: false,
            ..self.inner.capabilities()
        }
    }

    fn health(&self) -> Result<(), String> {
        self.inner.health()
    }

    fn validate_request(&self, request: &EngineRequest) -> Result<(), MissingCapability> {
        if request.tools_offered && self.refuse_tools {
            return Err(MissingCapability::tools());
        }
        self.inner.validate_request(request)
    }
}
