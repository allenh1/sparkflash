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

// kernels/relative_stack_sm121.cu
//
// The Image::RelativeStack cubin: Inkling-2-Small's relative attention, short convolution and
// block-attention residual, and its softcapped epilogues in one translation unit. The three
// bodies stay in their own sources (they are also probed on their own), so this file is only
// the image's composition. Every symbol is loaded by name; a missing one is a load error.
//
// The shared token, GEMV, RMSNorm and routed-MoE plan kernels stay in their own images and are
// reused unchanged; the expert's own weight format and the sigmoid router are this pack's and
// live in scaled_experts_sm121.cu. The direct-RDMA exchange's stage and collect kernels are the
// DeepSeek arm's own (kernels/opt_exchange_sm121.cuh, which opt_misc_sm121.cu also includes), so
// the Inkling collectives ring the same doorbell with the same code. The vision tower's stages
// are the shared tower source's (opt_vision_sm121.cu, below), which rank 0 runs on an image
// before its prompt. The DSpark drafter's
// own stages (draft_round_sm121.cu) run beside DFlash 2's block attention, which stays in its
// image.

#include "relative_attention_sm121.cu"
#include "short_conv_sm121.cu"
#include "draft_round_sm121.cu"
#include "softcap_epilogue_sm121.cu"
#include "scaled_experts_sm121.cu"
// The vision tower's bodies are the shared tower source's (kernels/opt_vision_sm121.cu): the
// 1024-wide, 16-head GEMM and attention DeepSeek's tower runs, and the four stages Inkling-2's ViT
// adds (the padded 20-pixel patch cut, the LayerNorm with a bias, the interleaved axial rope and
// the layer scale's residual). Their shapes are instance arguments; this image names its tower's
// here, as an instance row would. The DeepSeek rows' tokens are the released instance's defines,
// which is why the composed cubin keeps the shared symbols it always carried.
#define SPARK_INSTANCE_OPT_VISION_PATCHIFY_HIDDEN 1024u
#define SPARK_INSTANCE_OPT_VISION_PATCHIFY_PATCH 14u
#define SPARK_INSTANCE_OPT_VISION_PATCHIFY_16_HIDDEN 1024u
#define SPARK_INSTANCE_OPT_VISION_PATCHIFY_16_PATCH 16u
#define SPARK_INSTANCE_OPT_VISION_GEMM_HIDDEN 1024u
#define SPARK_INSTANCE_OPT_VISION_RMSNORM_HIDDEN 1024u
#define SPARK_INSTANCE_OPT_VISION_ROPE_HIDDEN 1024u
#define SPARK_INSTANCE_OPT_VISION_ROPE_HEADS 16u
#define SPARK_INSTANCE_OPT_VISION_ATTN_HIDDEN 1024u
#define SPARK_INSTANCE_OPT_VISION_ATTN_HEADS 16u
#define SPARK_INSTANCE_OPT_VISION_SWIGLU_HIDDEN 1024u
#define SPARK_INSTANCE_OPT_VISION_SWIGLU_INTERMEDIATE 2816u
#define SPARK_INSTANCE_OPT_VISION_UNFOLD_HIDDEN 1024u
#define SPARK_INSTANCE_OPT_VISION_SPAN_ROWS_HIDDEN 1024u
#define SPARK_INSTANCE_OPT_VISION_SPAN_ROWS_OUT_HIDDEN 5120u
#define SPARK_INSTANCE_OPT_VISION_ROUTE_HIDDEN 1024u
#define SPARK_INSTANCE_OPT_VISION_ROUTE_EXPERTS 384u
#define SPARK_INSTANCE_OPT_VISION_ROUTE_TOP_K 6u
#define SPARK_INSTANCE_OPT_VISION_PATCHIFY_PADDED_HIDDEN 1024u
#define SPARK_INSTANCE_OPT_VISION_PATCHIFY_PADDED_PATCH 20u
#define SPARK_INSTANCE_OPT_VISION_LAYERNORM_BIAS_HIDDEN 1024u
#define SPARK_INSTANCE_OPT_VISION_ROPE_AXIAL_HIDDEN 1024u
#define SPARK_INSTANCE_OPT_VISION_ROPE_AXIAL_HEADS 16u
#define SPARK_INSTANCE_OPT_VISION_LAYER_SCALE_ADD_HIDDEN 1024u
#include "opt_vision_sm121.cu"
#include "opt_exchange_sm121.cuh"
