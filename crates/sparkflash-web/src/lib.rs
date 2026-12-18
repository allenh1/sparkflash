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

//! Lead-node web control plane for SparkFlash.
//!
//! The crate is deliberately outside the inference path. It reads a TOML file, discovers the
//! other Sparks with mDNS, probes passwordless SSH, drives the existing launcher and converter,
//! and samples the local rank-0 telemetry endpoints. The binary entry point is
//! `sparkflash --web`, dispatched from `sparkflash-cli`.
//!
//! The modules are split along the seams that can be tested without a cluster:
//!
//! - [`config`] owns the typed TOML and every derived command-line environment value.
//! - [`commands`] builds process argument vectors and quotes remote shell fragments.
//! - [`fit`] judges whether a checkpoint can be served on the cluster at each tensor-parallel
//!   width, and names what is missing when it cannot.
//! - [`hf`] resolves a Hugging Face model id to its checkpoint in the hub cache and lists the
//!   cached models.
//! - [`discovery`] is DNS-SD plus a `BatchMode=yes` SSH probe behind traits.
//! - [`inspect`] reads each node's fast network, software, model and converted weights, and
//!   derives the NCCL settings and fix commands the guided setup shows.
//! - [`jobs`] runs long actions asynchronously with a bounded log tail.
//! - [`stats`] samples Prometheus and cluster JSON into a downsampleable history and writes it
//!   only while the cluster is idle.
//! - [`api`] is the axum router and the embedded single-page dark UI.

pub mod api;
pub mod commands;
pub mod config;
pub mod discovery;
pub mod fit;
pub mod hf;
pub mod inspect;
pub mod jobs;
mod run;
pub mod schema;
pub mod stats;

pub use api::{WebState, WebStateInit, router};
pub use commands::{
    CommandSpec, ServeAction, convert_command, serve_action_command, ssh_fix_command,
    ssh_probe_command,
};
pub use config::{ConfigError, SparkConfig};
pub use discovery::{
    CommandSshProbe, DiscoveredNode, DiscoveryReport, MdnsDiscovery, NodeDiscovery, NodeReport,
    ProbeOutcome, SshProbe, report_nodes,
};
pub use jobs::{JobDetail, JobManager, JobStatus, JobSummary};
pub use run::run;
pub use stats::{
    ClusterTelemetry, MetricsSnapshot, RawSnapshot, Sample, SeriesResponse, StatsStore,
    TelemetrySource, Totals,
};
