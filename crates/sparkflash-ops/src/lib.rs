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

//! One typed op library over one kernel stack.
//!
//! Every model arm composes the same plans: a plan fixes shapes, precision, layout and stream at
//! load, launches with no allocation and no host synchronization, and names the kernel it runs in
//! the shared stack. A kernel improvement therefore lands in every arm, and a new arm is config,
//! a layer plan and op calls rather than a new CUDA tree.
//!
//! The crate is the seam the model arms meet at:
//!
//! * plan is the vocabulary: dtypes, layouts, streams, OpPlan and Launch.
//! * gemm, attention, scan, epilogue and collective are the typed plans.
//! * images exposes the shared cubins, so no model crate compiles CUDA.
//! * formats types a weight's stored format and its scales, and widen is the one conversion.
//! * parts is the per-target catalogue: which image and symbols implement each model part.
//! * parity is the bring-up harness an arm runs against its host reference.
//! * gemv, gdn and tp are the shared launch helpers the Qwen, GLM and DeepSeek arms call.
//!
//! # Example
//!
//!     use sparkflash_model::format::StoredFormat;
//!     use sparkflash_model::Part;
//!     use sparkflash_ops::engine_plan::PartRequirement;
//!     use sparkflash_ops::gemm::DenseGemmPlan;
//!     use sparkflash_ops::plan::{
//!         Layout, Matrix, OpPlan, PartGeometry, Precision, StreamId,
//!     };
//!     use sparkflash_ops::resolver::PlanContext;
//!
//!     let context = PlanContext::SM121_CATALOGUE;
//!     let requirement = PartRequirement {
//!         part: Part::DenseGemm,
//!         geometry: PartGeometry {
//!             rows: 128,
//!             intermediate: 4096,
//!             ..PartGeometry::new()
//!         },
//!         format: StoredFormat::MXFP8_32,
//!     };
//!     let plain = DenseGemmPlan::new(
//!         context,
//!         &requirement,
//!         Matrix::new(128, 4096),
//!         5120,
//!         Layout::BlockScaled { block: 32 },
//!         StreamId(7),
//!         1,
//!     )
//!     .expect("a valid GEMM");
//!     let split = DenseGemmPlan::new(
//!         context,
//!         &requirement,
//!         Matrix::new(128, 4096),
//!         5120,
//!         Layout::BlockScaled { block: 32 },
//!         StreamId(7),
//!         4,
//!     )
//!     .expect("a valid split-K GEMM");
//!     // The b12x MXFP8 body is generic over the hidden width, so a 2560-wide arm resolves too.
//!     let generic = DenseGemmPlan::new(
//!         context,
//!         &requirement,
//!         Matrix::new(8, 2560),
//!         2560,
//!         Layout::BlockScaled { block: 32 },
//!         StreamId(7),
//!         1,
//!     )
//!     .expect("a valid 2560-wide GEMM");
//!     assert!(!plain.is_split_k());
//!     assert!(split.is_split_k());
//!     assert_eq!(split.workspace_floats(), 4 * 128 * 4096);
//!     assert_eq!(generic.geometry.hidden, 2560);

pub mod attention;
pub mod calls;
pub mod codec;
pub mod collective;
pub mod derived_layout;
pub mod dflare;
pub mod dflash;
pub mod dfly2;
#[cfg(feature = "rdma")]
pub mod doorbell;
pub mod engine_plan;
pub mod epilogue;
pub mod error;
pub mod formats;
pub mod gemm;
pub mod images;
pub mod indexer;
pub mod launchers;
pub mod moe;
pub mod naming;
pub mod parity;
pub mod parts;
pub mod parts_backend;
pub mod plan;
pub mod projection;
pub mod relative_walk;
pub mod resolver;
pub mod roles;
pub mod sampler;
pub mod scan;
pub mod scan_report;
pub mod slot_pack;
pub mod tensor_plan;
pub mod tiled;

pub mod gdn;
pub mod gemv;
pub mod packed;
pub mod tower;
pub mod tp;
pub mod widen;

pub use engine_plan::{
    EngineBuilder, EnginePlan, LayerExecution, PartRequirement, PlanError, PrecisionPolicy,
};
pub use error::OpError;
pub use formats::{
    Bf16, F32, Format, FormatKind, Fp8E4m3, Mat, MxFp8, NvFp4, PackedBf16, PackedOrder,
    ScaleLayout, Scales, Tensor, UploadError, upload,
};
pub use parts::{CATALOGUE, PartKernel, built_format, carried, image_available, kernels, missing};
pub use parts_backend::{PartsDeviceBackend, PartsDeviceRank, PartsLayer};
pub use plan::{
    ComputeClass, DType, KernelId, KernelPhase, KernelSymbol, Launch, Layout, Matrix, OpKind,
    OpPlan, Operand, PartGeometry, Precision, PrecisionMask, RowBand, ShapeConstraint, StreamId,
};
pub use resolver::{
    Availability, KernelResolver, PlanContext, ResolveCause, ResolveError, ResolvedKernel,
};
pub use scan_report::{
    Coverage, CoverageState, ScanInputs, ScanReport, ScanRow, ScanStatus, TensorEntry, TensorIndex,
    scan,
};
pub use slot_pack::{PackSlot, SlotPack};
pub use tensor_plan::{ArchitectureTensorPlan, RankRun, Role as TensorRole};
pub use widen::{
    BytesPerToken, FormatLedger, LedgerRow, WidenError, WidenLog, WidenRecord,
    bytes_per_token_floor, stored_bytes_floor, widen,
};
