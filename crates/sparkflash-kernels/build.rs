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

//! Build script for sparkflash-kernels.
//!
//! Two jobs:
//!
//! 1. Decide whether a CUDA toolchain is available. Nothing in the workspace may require a GPU
//!    to build or test: this script probes for a frontend and emits the sparkflash_cuda_toolkit
//!    cfg, which is what the ABI checks are gated on, and the CPU reference kernels are always
//!    compiled. The crate's optional "cuda" feature is a separate thing - it only selects the
//!    cudarc dependency, and no code in this crate reads it (see Cargo.toml).
//! 2. When a CUDA frontend IS present, compile the shared headers, the RoCEnante kernel and the
//!    ten device kernels of the M4/M7/task-37 set. The trace ABI header, the RoCEnante slot ABI and the
//!    pinned kernel set are contracts between Rust and device code, so a drift has to fail the
//!    build instead of lurking until the first real kernel launch:
//!
//!    * the trace probe compiles a device-only translation unit that static-asserts every
//!      GpuTraceEvent/GpuTraceRing size, alignment and field offset and instantiates all four
//!      trace macros;
//!    * the RoCEnante probe compiles kernels/rocenante_oneshot_sm121.cu together with a
//!      redeclaration of the kernel's __global__ signature and a second, literal copy of the
//!      slot layout assertions;
//!    * the kernel itself is compiled standalone, so it must be a self-contained translation
//!      unit;
//!    * every probed kernel is compiled on its own, so a failure names the file, and then
//!      every probed source with a stem-cubin instance is compiled together with the trace macros enabled, while a stemless source is probed through its instance groups; together that is the only
//!      check that can catch a collision BETWEEN kernel files.
//!
//!    None of that needs a GPU, only a CUDA frontend. When nvcc is absent but clang is present,
//!    the kernel, the RoCEnante probe and the probed kernel set are instead handed to clang's CUDA
//!    frontend with a stubbed cuda_bf16.h
//!    (crates/sparkflash-kernels/cuda_stub/cuda_stub.h) and compiled device-only with
//!    -fsyntax-only. Compiling the probe rather than the kernel alone matters:
//!    it turns SPARKFLASH_ENABLE_GPU_TRACE on, so the trace macros in the kernel body are
//!    type-checked instead of expanding to no-ops, it re-declares the __global__ signature
//!    against the definition, and it re-states the slot layout as literals. That is still a
//!    syntax and type check, not a substitute for nvcc: the stub's intrinsics carry no
//!    semantics and clang does not validate inline PTX.
//!
//! "-arch" defaults to the DGX Spark target (sm_121a) and can be overridden with
//! SPARKFLASH_CUDA_ARCH. An architecture or option the installed frontend does not know is
//! downgraded to a build-script warning, because CI may carry an older toolkit; any other
//! failure is fatal.

use std::path::{Path, PathBuf};
use std::process::Command;

/// The one list of kernel instances: source, entry symbol, and the shapes one rank sees.
///
/// The file is parsed here (and by sparkflash-ops' build script and scripts/instances.py) so the
/// probe, the cubin build and the kernel baseline compile a source with the same defines. See
/// docs/engine/06-base-reads-description.md section D.
const INSTANCES_FILE: &str = "../../kernels/instances.toml";

/// One entry symbol's shape arguments, read from kernels/instances.toml.
#[derive(Debug, Clone)]
struct Instance {
    /// The file under kernels/, normalized to `kernels/<name>.cu`.
    source: String,
    /// The cubin the instance is linked into.
    cubin: String,
    /// The `-D` flags that carry the instance's shapes.
    defines: Vec<String>,
    /// The capacities this entry fixes that a launch reads back (`plan_rows`, `score_blocks`).
    capacities: Vec<(String, usize)>,
    /// The family's shape arguments, in family order, for the generated constant tables.
    shapes: Vec<(String, usize)>,
}

/// Reads kernels/instances.toml and validates what the build depends on.
///
/// The validation is deliberately here and not only in the Python reader: a malformed list must
/// fail the Cargo build, not only the shell build. It checks the fields a family needs, that the
/// entry appears in its source, that entries are unique, and that a cubin name cannot escape the
/// output directory.
fn read_instances() -> Vec<Instance> {
    let text = std::fs::read_to_string(INSTANCES_FILE).unwrap_or_else(|error| {
        panic!("sparkflash-kernels: cannot read {INSTANCES_FILE}: {error}")
    });
    let document: toml::Value = toml::from_str(&text).unwrap_or_else(|error| {
        panic!("sparkflash-kernels: {INSTANCES_FILE} is not TOML: {error}")
    });
    let version = document.get("version").and_then(toml::Value::as_integer);
    assert_eq!(
        version,
        Some(1),
        "sparkflash-kernels: {INSTANCES_FILE} must carry version = 1"
    );
    let rows = document
        .get("instance")
        .and_then(toml::Value::as_array)
        .unwrap_or_else(|| {
            panic!("sparkflash-kernels: {INSTANCES_FILE} has no [[instance]] tables")
        });

    let mut seen = std::collections::BTreeSet::new();
    let mut instances = Vec::with_capacity(rows.len());
    for (number, row) in rows.iter().enumerate() {
        let table = row.as_table().unwrap_or_else(|| {
            panic!("sparkflash-kernels: instance {} is not a table", number + 1)
        });
        let string = |key: &str| -> String {
            table
                .get(key)
                .and_then(toml::Value::as_str)
                .unwrap_or_else(|| {
                    panic!(
                        "sparkflash-kernels: instance {} ({INSTANCES_FILE}) has no string {key}",
                        number + 1
                    )
                })
                .to_owned()
        };
        let named = string("source");
        let file_name = named.strip_prefix("kernels/").unwrap_or(&named);
        assert!(
            !file_name.is_empty() && !file_name.contains('/'),
            "sparkflash-kernels: instance {}: source {named:?} is not a file directly under kernels/",
            number + 1
        );
        let source = format!("kernels/{file_name}");
        let entry = string("entry");
        assert!(
            entry
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
                && entry.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'),
            "sparkflash-kernels: instance {}: entry {entry:?} is not a C identifier",
            number + 1
        );
        let path = Path::new("../../kernels").join(file_name);
        let body = std::fs::read_to_string(&path).unwrap_or_else(|error| {
            panic!(
                "sparkflash-kernels: instance {}: cannot read {}: {error}",
                number + 1,
                path.display()
            )
        });
        assert!(
            body.contains(&entry),
            "sparkflash-kernels: instance {}: {entry} does not appear in {}",
            number + 1,
            path.display()
        );
        let family = string("family");
        let keys: &[&str] = match family.as_str() {
            "router" => &["hidden", "experts", "top_k"],
            "routed" => &["hidden", "intermediate", "padded", "experts", "top_k"],
            "seams" => &["hidden"],
            // The DSpark drafter's one-rank geometry: the stream width and its copies, the tap
            // layers, the attention latent and window, and the Markov head's rank.
            "drafter" => &["hidden", "hc", "taps", "latent", "window", "markov_rank"],
            // The multi-row/bulk family: every body is built for a hidden width; the
            // routed-expert bodies also name the intermediate width, experts and slots.
            "rows" => &["hidden", "intermediate", "experts", "top_k"],
            // The certified head and the device reduction: the hidden width, this rank's
            // vocabulary shard, and the rank shards the reduction folds.
            "head" => &["hidden", "vocab_per_rank", "ranks"],
            // The vision tower: width, query heads, patch side, MLP and aligner widths, and the
            // expert count the image-token route selects over.
            "vision" => &[
                "hidden",
                "heads",
                "patch",
                "intermediate",
                "out_hidden",
                "experts",
                "top_k",
            ],
            // MLA / CSA2 attention: latent width, query and index head shapes, window, HSI pool.
            "mla" => &[
                "hidden",
                "heads",
                "head_dim",
                "kv_lora",
                "window",
                "index_heads",
                "index_head_dim",
                "index_topk",
                "hsi_blocks",
                "hsi_block_tokens",
                "ring_capacity",
                "positions",
            ],
            // Candidate selection: indexer head shape, position bound and part geometry.
            "select" => &[
                "hidden",
                "index_heads",
                "index_head_dim",
                "index_topk",
                "positions",
            ],
            // CSA2 compression: the released hidden width, the latent width the append packs,
            // the compression ratio and the position bound the claim states.
            "csa2" => &["hidden", "head_dim", "ratio", "positions"],
            // The grouped attention output projection: the query heads, their width, the
            // output-group count and one group's output rank. The reduction width is
            // heads / o_groups * head_dim.
            "woa" => &["heads", "head_dim", "o_groups", "o_lora_rank"],
            other => panic!(
                "sparkflash-kernels: instance {}: family {other:?} is not a known family",
                number + 1
            ),
        };
        // The layer seams' hc is optional: only the hyper-connection bodies are compiled for a
        // residual-stream count, and an instance that omits it must not be rejected.
        let optional: &[&str] = match family.as_str() {
            "seams" => &["hc"],
            "routed" => &["plan_rows"],
            "select" => &["score_blocks"],
            _ => &[],
        };
        let cubin = table
            .get("cubin")
            .and_then(toml::Value::as_str)
            .map_or_else(
                || file_name.trim_end_matches(".cu").to_owned(),
                str::to_owned,
            );
        assert!(
            !cubin.is_empty() && cubin.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'),
            "sparkflash-kernels: instance {}: cubin {cubin:?} is not a stem",
            number + 1
        );
        // A symbol is unique inside its cubin; a second shape exports the released symbols from
        // its own cubin on purpose.
        assert!(
            seen.insert((cubin.clone(), entry.clone())),
            "sparkflash-kernels: {entry} is listed twice in {cubin} ({INSTANCES_FILE})"
        );
        let mut defines = Vec::with_capacity(keys.len() + optional.len());
        for key in keys.iter().chain(optional.iter()) {
            let Some(value) = table.get(*key).and_then(toml::Value::as_integer) else {
                if optional.contains(key) {
                    continue;
                }
                panic!(
                    "sparkflash-kernels: instance {} ({entry}): {key} is a positive integer",
                    number + 1
                );
            };
            assert!(
                value > 0,
                "sparkflash-kernels: instance {} ({entry}): {key} is a positive integer",
                number + 1
            );
            defines.push(format!(
                "-DSPARK_INSTANCE_{}_{}={value}u",
                entry.to_ascii_uppercase(),
                key.to_ascii_uppercase()
            ));
        }
        let mut shapes = Vec::with_capacity(keys.len());
        for key in keys.iter().chain(optional.iter()) {
            if let Some(value) = table.get(*key).and_then(toml::Value::as_integer) {
                shapes.push(((*key).to_owned(), value as usize));
            }
        }
        let mut capacities = Vec::new();
        for key in ["plan_rows", "score_blocks"] {
            let Some(value) = table.get(key).and_then(toml::Value::as_integer) else {
                continue;
            };
            assert!(
                value > 0,
                "sparkflash-kernels: instance {} ({entry}): {key} is a positive integer",
                number + 1
            );
            capacities.push((key.to_ascii_uppercase(), value as usize));
        }
        instances.push(Instance {
            source,
            cubin,
            defines,
            capacities,
            shapes,
        });
    }
    instances
}

/// Writes the instance defines as Rust constants for the ABI tests.
///
/// One `<CUBIN>_DEFINES` string per compile group, holding the same `#define` lines
/// `Consts::parse` reads from a source. A test extends its table with it, so the router and
/// gate/up pins keep resolving the shape macros after the shapes moved out of the source.
fn write_instance_defines(out_dir: &Path, groups: &[(String, String, Vec<String>)]) {
    use std::fmt::Write as _;
    let mut generated = String::from(
        "// Generated by sparkflash-kernels/build.rs from kernels/instances.toml. Do not edit.\n",
    );
    let mut seen = std::collections::BTreeSet::new();
    for (_source, cubin, defines) in groups {
        assert!(
            seen.insert(cubin.clone()),
            "two compile groups share the cubin {cubin}; a cubin name is one output file"
        );
        let name = cubin.to_ascii_uppercase();
        let _ = writeln!(
            generated,
            "/// The defines compile group {cubin} was built with."
        );
        let _ = write!(generated, "pub const {name}_DEFINES: &str = \"");
        for define in defines {
            let body = define
                .strip_prefix("-D")
                .unwrap_or_else(|| panic!("build.rs emits only -D flags, got {define:?}"));
            let (key, value) = body
                .split_once('=')
                .unwrap_or_else(|| panic!("an instance define has no value: {define:?}"));
            let _ = write!(generated, "#define {key} {value}\\n");
        }
        generated.push_str("\";\n");
    }
    std::fs::write(out_dir.join("kernel_instance_defines.rs"), generated)
        .expect("write the generated instance defines");
}

/// Writes the capacities a launch reads back from the instance list.
///
/// A capacity is a bound the device body fixes (the routed dedup plan's row table) or the launch
/// geometry it is measured at (the batched score blocks). Both used to be re-typed in the Rust
/// launch code, where nothing kept them equal to the build. One cubin's entries must agree on a
/// capacity, because the cubin is one compiled body.
fn write_instance_capacities(out_dir: &Path, instances: &[Instance]) {
    use std::fmt::Write as _;
    let mut by_cubin: std::collections::BTreeMap<
        String,
        std::collections::BTreeMap<String, usize>,
    > = std::collections::BTreeMap::new();
    for instance in instances {
        for (key, value) in &instance.capacities {
            let slot = by_cubin
                .entry(instance.cubin.clone())
                .or_default()
                .entry(key.clone())
                .or_insert(*value);
            assert_eq!(
                *slot, *value,
                "sparkflash-kernels: {} names two {key} values ({slot}, {value}); one cubin is one                  compiled body",
                instance.cubin
            );
        }
    }
    let mut generated = String::from(
        "// Generated by sparkflash-kernels/build.rs from kernels/instances.toml. Do not edit.
         // The capacities the launch code reads from the instance entry.
",
    );
    for (cubin, values) in by_cubin {
        for (key, value) in values {
            let _ = writeln!(
                generated,
                "/// {cubin}'s {key} capacity, from the instance entry."
            );
            let _ = writeln!(
                generated,
                "pub const {}_{}: usize = {value};",
                cubin.to_ascii_uppercase(),
                key
            );
        }
    }
    std::fs::write(out_dir.join("kernel_instance_capacities.rs"), generated)
        .expect("write the generated instance capacities");
}

/// The widths `kernels/instances.toml` builds the rows family's twin set at, generated so the
/// loader's rule (`src/rows_family.rs`) is the instance list's and no width is typed in Rust. A
/// twin cubin is the released stem with `_h<width>` before its `_sm121` ending.
fn write_rows_family_widths(out_dir: &Path, instances: &[Instance]) {
    let widths: std::collections::BTreeSet<usize> = instances
        .iter()
        .filter_map(|instance| {
            instance
                .cubin
                .strip_prefix("opt_rows_h")
                .and_then(|rest| rest.strip_suffix("_sm121"))
                .and_then(|width| width.parse().ok())
        })
        .collect();
    let list = widths
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let generated = format!(
        "// Generated by sparkflash-kernels/build.rs from kernels/instances.toml. Do not edit.\n\
         /// The widths the rows family's twin set is built at (`opt_rows_h<width>_sm121`).\n\
         pub const TWIN_WIDTHS: &[usize] = &[{list}];\n"
    );
    std::fs::write(out_dir.join("rows_family_widths.rs"), generated)
        .expect("write the generated rows family widths");
}

/// The rank count a routed-device cubin builds for, read from its suffix.
///
/// `kernels/instances.toml`'s routed family states the per-rank intermediate width, and the world
/// size is not a TOML field: a second-shape cubin is `_s2` at four ranks, `_s2w1` at one and
/// `_s2w2` at two, which is the same convention `scripts/second-shape.py` stages by. A released
/// stem builds for the released four ranks.
fn world_from_cubin(cubin: &str) -> usize {
    match cubin.rsplit_once("_s2w") {
        Some((_, world)) => {
            let world = world.parse::<usize>().unwrap_or_else(|_| {
                panic!("sparkflash-kernels: cubin {cubin:?} does not end in a numeric rank count")
            });
            assert!(
                world > 0,
                "sparkflash-kernels: cubin {cubin:?} states a zero rank count"
            );
            world
        }
        None => 4,
    }
}

/// Writes the routed-device geometries `kernels/instances.toml` builds, as Rust tuples.
///
/// [`MoeRoutedGeometry::new`] accepts the geometries in this table and refuses a shape with no
/// instance, so the supported set is the build's own list rather than a second literal in Rust.
/// One row per cubin: the stage and combine entries of a cubin must state the same geometry, which
/// this asserts. Each tuple is `(dim, inter, world, experts, top_k, padded, cubin)`, where
/// `inter` is the global intermediate width ((the row's per-rank width) * world).
fn write_routed_device_geometries(out_dir: &Path, instances: &[Instance]) {
    use std::fmt::Write as _;
    const SOURCE: &str = "moe_routed_device_sm121.cu";
    let mut rows: Vec<(usize, usize, usize, usize, usize, usize, String)> = Vec::new();
    for instance in instances
        .iter()
        .filter(|instance| instance.source.ends_with(SOURCE))
    {
        let shape = |key: &str| -> usize {
            instance
                .shapes
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| *value)
                .unwrap_or_else(|| {
                    panic!(
                        "sparkflash-kernels: instance {} ({}) has no {key}",
                        instance.cubin, instance.source
                    )
                })
        };
        let world = world_from_cubin(&instance.cubin);
        let row = (
            shape("hidden"),
            shape("intermediate") * world,
            world,
            shape("experts"),
            shape("top_k"),
            shape("padded"),
            instance.cubin.clone(),
        );
        match rows.iter().find(|existing| existing.6 == row.6) {
            Some(existing) => assert!(
                (
                    existing.0, existing.1, existing.2, existing.3, existing.4, existing.5
                ) == (row.0, row.1, row.2, row.3, row.4, row.5),
                "sparkflash-kernels: the entries of {} state two geometries; one cubin is one compiled body",
                row.6
            ),
            None => rows.push(row),
        }
    }
    assert!(
        !rows.is_empty(),
        "sparkflash-kernels: {SOURCE} has no instance, so the routed device path has no build"
    );
    let mut generated = String::from(
        "// Generated by sparkflash-kernels/build.rs from kernels/instances.toml. Do not edit.\n\n\
         /// The routed-device builds the instance list states, one row a cubin, as\n\
         /// `(dim, inter, world, experts, top_k, padded columns, cubin)`. `inter` is the global\n\
         /// routed intermediate width, the row's per-rank width times the world its suffix states.\n",
    );
    generated.push_str(
        "pub const ROUTED_DEVICE_GEOMETRIES: &[(usize, usize, usize, usize, usize, usize, &str)] = &[\n",
    );
    for (dim, inter, world, experts, top_k, padded, cubin) in &rows {
        let _ = writeln!(
            generated,
            "    ({dim}, {inter}, {world}, {experts}, {top_k}, {padded}, \"{cubin}\"),"
        );
    }
    generated.push_str("];\n");
    std::fs::write(out_dir.join("routed_device_geometries.rs"), generated)
        .expect("write the routed-device geometries");
}

/// The instances that share a (source, cubin) pair, in file order, as one compile group.
fn instance_groups(instances: &[Instance]) -> Vec<(String, String, Vec<String>)> {
    let mut order: Vec<(String, String)> = Vec::new();
    let mut defines: std::collections::BTreeMap<(String, String), Vec<String>> =
        std::collections::BTreeMap::new();
    for instance in instances {
        let key = (instance.source.clone(), instance.cubin.clone());
        if !defines.contains_key(&key) {
            order.push(key.clone());
            defines.insert(key.clone(), Vec::new());
        }
        defines
            .get_mut(&key)
            .expect("the key was just inserted")
            .extend(instance.defines.iter().cloned());
    }
    order
        .into_iter()
        .map(|key| {
            let flags = defines.remove(&key).expect("every group has defines");
            (key.0, key.1, flags)
        })
        .collect()
}

/// The probe that pins the Rust/CUDA trace ABI.
///
/// The assertions live inside a kernel so they are evaluated during device-only compilation,
/// and the macro instantiations force the ENTER/READ_TIMER/EXIT/EXIT_ROCE bodies to be
/// type-checked. HEADER_PATH is substituted with the canonical header path.
const TRACE_PROBE: &str = r#"#include <stddef.h>
#include <stdint.h>

#define SPARKFLASH_ENABLE_GPU_TRACE 1
#include "HEADER_PATH"

__global__ void sparkflash_trace_abi_probe(GpuTraceRing *ring, uint64_t *sink) {
    static_assert(sizeof(GpuTraceEvent) == 32, "GpuTraceEvent must be 32 bytes");
    static_assert(alignof(GpuTraceEvent) == 32, "GpuTraceEvent must be 32-byte aligned");
    static_assert(offsetof(GpuTraceEvent, start_ns) == 0, "GpuTraceEvent.start_ns offset");
    static_assert(offsetof(GpuTraceEvent, end_ns) == 8, "GpuTraceEvent.end_ns offset");
    static_assert(offsetof(GpuTraceEvent, sub_wait_ns) == 16, "GpuTraceEvent.sub_wait_ns offset");
    static_assert(
        offsetof(GpuTraceEvent, scope_and_rank) == 20, "GpuTraceEvent.scope_and_rank offset");
    static_assert(offsetof(GpuTraceEvent, layer_id) == 24, "GpuTraceEvent.layer_id offset");
    static_assert(offsetof(GpuTraceEvent, payload_meta) == 28, "GpuTraceEvent.payload_meta offset");
    static_assert(sizeof(GpuTraceRing) == 32, "GpuTraceRing must be 32 bytes");
    static_assert(sizeof(GpuTraceRing) % 32 == 0, "events must stay aligned after the header");
    static_assert(alignof(GpuTraceRing) == 32, "GpuTraceRing must be 32-byte aligned");
    static_assert(offsetof(GpuTraceRing, active_scope_mask) == 0, "GpuTraceRing.active_scope_mask");
    static_assert(offsetof(GpuTraceRing, write_idx) == 8, "GpuTraceRing.write_idx offset");
    static_assert(offsetof(GpuTraceRing, capacity_mask) == 12, "GpuTraceRing.capacity_mask offset");
    static_assert(offsetof(GpuTraceRing, reserved) == 16, "GpuTraceRing.reserved offset");

    uint64_t t_enter = 0ULL;
    uint64_t t_staged = 0ULL;
    uint64_t t_ready = 0ULL;
    SPARK_GPU_TRACE_ENTER(ring, TRACE_SCOPE_ENGRAM_PREFETCH, t_enter);
    SPARK_GPU_READ_TIMER(ring, TRACE_SCOPE_ENGRAM_IO_URING, t_staged);
    SPARK_GPU_TRACE_EXIT(ring, TRACE_SCOPE_ENGRAM_PREFETCH, 1U, 2U, t_enter);
    SPARK_GPU_TRACE_EXIT_ROCE(
        ring, TRACE_SCOPE_ROCENANTE_RDMA, 3U, 4U, t_enter, t_staged, t_ready);
    GpuTraceEvent *ev = (GpuTraceEvent *)((char *)ring + sizeof(GpuTraceRing));
    if (sink != nullptr) {
        *sink = ev->start_ns + t_enter + t_staged + t_ready;
    }
}
"#;

/// The probe that pins the RoCEnante one-shot slot ABI.
///
/// It redeclares the kernel's signature and then includes the kernel source, so the
/// declaration, the definition and the slot layout are all checked in one translation unit.
/// The layout numbers are deliberately written out as literals instead of reusing the header's
/// macros: if somebody weakens the header's static_asserts, this copy still fails.
const ROCE_PROBE: &str = r#"#include <stddef.h>
#include <stdint.h>

#define SPARKFLASH_ENABLE_GPU_TRACE 1
#include "rocenante_oneshot_sm121.cuh"

extern "C" __global__ void rocenante_oneshot_allreduce_bf16_tp4(
    const __nv_bfloat16* __restrict__ local_in,
    __nv_bfloat16* __restrict__ local_out,
    RoceOneShotSlot* __restrict__ slot,
    volatile uint64_t* __restrict__ host_doorbell_seq,
    GpuTraceRing* __restrict__ trace_ring,
    const uint32_t layer_id,
    const uint32_t my_rank,
    const uint32_t num_elements,
    const uint64_t step_seq);

#include "rocenante_oneshot_sm121.cu"

__global__ void sparkflash_roce_abi_probe(RoceOneShotSlot *slot, uint64_t *sink) {
    static_assert(sizeof(__nv_bfloat16) == 2, "bf16 must be 2 bytes");
    static_assert(alignof(__nv_bfloat16) == 2, "bf16 must be 2-byte aligned");
    static_assert(sizeof(RoceOneShotSlot) == 8388640, "slot must be 8 MiB + 32 bytes");
    static_assert(alignof(RoceOneShotSlot) == 8, "slot must keep its natural 8-byte alignment");
    static_assert(offsetof(RoceOneShotSlot, arrival_seq) == 0, "arrival_seq must start the slot");
    static_assert(offsetof(RoceOneShotSlot, payload) == 32, "payload must start at offset 32");
    static_assert((1024 * 1024) * 2 == 2097152, "one payload row is 2 MiB");
    static_assert(4 * (1024 * 1024) * 2 + 32 == 8388640, "8 MiB + 32 bytes");
    static_assert(SPARK_ROCE_SLOT_RANKS == 4, "the one-shot group is TP=4");
    static_assert(SPARK_ROCE_SLOT_ROW_ELEMS == 1024 * 1024, "one row is 1 Mi elements");
    static_assert(SPARK_ROCENANTE_PEER_WAIT_NS > 0, "the peer wait must be bounded but non-zero");
    static_assert(SPARK_ROCENANTE_SPIN_ITERS > 0, "the spin backoff must be non-zero");
    static_assert(
        SPARK_ROCE_PAYLOAD_DIAG_FLAG > SPARK_ROCE_SLOT_ROW_BYTES,
        "the diagnostic flag must live above every possible byte count");
    static_assert(SPARK_ROCE_DIAG_MISSING_SHIFT + 4 <= 31, "the missing mask must fit the flag");
    static_assert(
        sizeof(slot->payload[0]) == SPARK_ROCE_SLOT_ROW_BYTES, "one slot row is 2 MiB");

    if (sink != nullptr) {
        // Force the diagnostic NaN constructor through the real cuda_bf16.h conversion path.
        // Do NOT read __nv_bfloat16::__x here: CUDA 12.9 declares that member protected, so a
        // probe that touches it only compiles against a stub that makes it public. nvcc 12.9.86
        // rejects it, which is how this line was found.
        __nv_bfloat16 nan = spark_roce_diag_nan_bf16();
        float nan_value = __bfloat162float(nan);
        *sink = (uint64_t)SPARK_ROCE_SLOT_BYTES + slot->arrival_seq[0]
                + (uint64_t)(nan_value != nan_value ? 1u : 0u);
    }
}
"#;

/// The fifty-three device kernel sources the crate probes and pins, with the stem used for their PTX
/// output.
///
/// Six of them are the Milestone 4 kernels of specification 6.2, the set m4_abi's frozen KERNELS
/// array pins. The other nine are deliberately OUTSIDE that frozen array, because adding an entry
/// there would be an ABI revision: the M7 SwiGLU + MX-quantise epilogue
/// (kernels/swiglu_mxfp8_quant_sm121.cu), its weighted routed variant
/// (kernels/swiglu_mxfp8_quant_weighted_sm121.cu), the task-37 device MoE router
/// (kernels/moe_router_sm121.cu), the task-8 routed-expert W4A8 gate/up projection
/// (kernels/routed_gate_up_sm121.cu), the serving tail's standalone final RMSNorm
/// (kernels/rmsnorm_sm121.cu), the certified head's device reduce
/// (kernels/lm_head_reduce_sm121.cu), the deferred sequence's position-causal CSA2 attention entry
/// (kernels/flash_mla_csa2_seq_sm121.cu) and the precision-first BF16-activation projection pair
/// (kernels/b12x_bf16a_mxfp8w_dense_sm121.cu and kernels/b12x_bf16a_mxfp8w_wo_a_sm121.cu), and the
/// stored-layout variant of the routed combine (kernels/b12x_mxfp4_moe_stored_sm121.cu, pinned by
/// src/mxfp4_moe_stored_abi.rs instead of m4_abi for the same reason: the m4 ABI lint is frozen (D26)), and, as of WS-D, the
/// columns-only M=1 dense projection (kernels/b12x_mxfp8_dense_m1_sm121.cu) whose symbol is loaded
/// by name and has no KernelId, and the layer port's kv-path triple in one cubin
/// (kernels/kv_path_sm121.cu: rope rotation, whole-row window quantiser and cache append, three
/// symbols that have no KernelId because a KernelId names one symbol), and the three S1 device-layer
/// sources: the Engram gate and write (kernels/engram_write_sm121.cu), the stream dtype conversions in
/// one cubin (kernels/engram_stream_convert_sm121.cu: f32->bf16 narrow and bf16->f32 widen, two
/// by-name symbols, one pin) and the routed-MoE staging and combine pair
/// (kernels/moe_routed_device_sm121.cu: the staging gather from a device expert pointer table and the
/// per-slot bf16 round plus ordered f32 add, two by-name symbols, one pin), and the S1 ratio>0
/// compressor pooling (kernels/pool_group_sm121.cu: `pool_group_f32`, a by-name symbol with no
/// KernelId, one pin), and the eleven `opt_*_sm121` sources (kernels/opt_*_sm121.cu: the
/// M=1 and multi-row decode path, the bulk-prefill MMA and the vision tower, loaded by name
/// from their own cubins, one pin each). They are
/// device sources this crate ships, the clang/nvcc probes compile them like the others, and
/// baseline/kernel_baseline.txt records their cubins. Every one of the fifty-three is probed on every
/// build: a kernel that is only ever compiled by hand on a GPU host is a kernel nobody has
/// type-checked, and the CI cuda-tests job runs exactly this probe.
const PROBED_KERNELS: [(&str, &str); 53] = [
    ("mega_mhc_sm121.cu", "mega_mhc_sm121"),
    ("b12x_mxfp8_dense_sm121.cu", "b12x_mxfp8_dense_sm121"),
    ("b12x_mxfp8_dense_m1_sm121.cu", "b12x_mxfp8_dense_m1_sm121"),
    ("b12x_mxfp8_gemv_m1_sm121.cu", "b12x_mxfp8_gemv_m1_sm121"),
    ("b12x_hostw_gemv_m1_sm121.cu", "b12x_hostw_gemv_m1_sm121"),
    ("b12x_mxfp4_moe_sm121.cu", "b12x_mxfp4_moe_sm121"),
    (
        "b12x_mxfp4_moe_stored_sm121.cu",
        "b12x_mxfp4_moe_stored_sm121",
    ),
    ("flash_mla_csa2_sm121.cu", "flash_mla_csa2_sm121"),
    ("b12x_mxfp8_wo_a_sm121.cu", "b12x_mxfp8_wo_a_sm121"),
    ("cert_lm_head_sm121.cu", "cert_lm_head_sm121"),
    ("swiglu_mxfp8_quant_sm121.cu", "swiglu_mxfp8_quant_sm121"),
    ("moe_router_sm121.cu", "moe_router_sm121"),
    ("routed_gate_up_sm121.cu", "routed_gate_up_sm121"),
    (
        "swiglu_mxfp8_quant_weighted_sm121.cu",
        "swiglu_mxfp8_quant_weighted_sm121",
    ),
    ("rmsnorm_sm121.cu", "rmsnorm_sm121"),
    ("lm_head_reduce_sm121.cu", "lm_head_reduce_sm121"),
    ("flash_mla_csa2_seq_sm121.cu", "flash_mla_csa2_seq_sm121"),
    ("flash_mla_csa2_ring_sm121.cu", "flash_mla_csa2_ring_sm121"),
    (
        "b12x_bf16a_mxfp8w_dense_sm121.cu",
        "b12x_bf16a_mxfp8w_dense_sm121",
    ),
    (
        "b12x_bf16a_mxfp8w_wo_a_sm121.cu",
        "b12x_bf16a_mxfp8w_wo_a_sm121",
    ),
    ("engram_embed_sm121.cu", "engram_embed_sm121"),
    ("engram_gate_write_sm121.cu", "engram_gate_write_sm121"),
    ("engram_wkv_sm121.cu", "engram_wkv_sm121"),
    ("layer_seams_sm121.cu", "layer_seams_sm121"),
    ("kv_path_sm121.cu", "kv_path_sm121"),
    ("ref_select_sm121.cu", "ref_select_sm121"),
    ("compressed_append_sm121.cu", "compressed_append_sm121"),
    ("engram_write_sm121.cu", "engram_write_sm121"),
    (
        "engram_stream_convert_sm121.cu",
        "engram_stream_convert_sm121",
    ),
    ("moe_routed_device_sm121.cu", "moe_routed_device_sm121"),
    ("pool_group_sm121.cu", "pool_group_sm121"),
    ("opt_attn_sm121.cu", "opt_attn_sm121"),
    ("opt_draft_sm121.cu", "opt_draft_sm121"),
    ("opt_gemv_sm121.cu", "opt_gemv_sm121"),
    ("opt_misc_sm121.cu", "opt_misc_sm121"),
    ("opt_moe_sm121.cu", "opt_moe_sm121"),
    ("opt_router_sm121.cu", "opt_router_sm121"),
    ("opt_rows_sm121.cu", "opt_rows_sm121"),
    ("opt_seams_sm121.cu", "opt_seams_sm121"),
    ("opt_select_sm121.cu", "opt_select_sm121"),
    ("opt_mma_sm121.cu", "opt_mma_sm121"),
    ("opt_vision_sm121.cu", "opt_vision_sm121"),
    // The routed-expert plan every arm launches (kernels/moe_plan_sm121.cu). It is also a model
    // image; probing it here is what type-checks it on every build rather than only where nvcc
    // happens to compile the images.
    ("moe_plan_sm121.cu", "moe_plan_sm121"),
    // The relative-attention stack's sources (first served by Inkling-2-Small). They are also
    // composed into the relative-stack image by kernels/relative_stack_sm121.cu; probing them on
    // their own is what type-checks each body.
    ("relative_attention_sm121.cu", "relative_attention_sm121"),
    ("short_conv_sm121.cu", "short_conv_sm121"),
    ("softcap_epilogue_sm121.cu", "softcap_epilogue_sm121"),
    ("scaled_experts_sm121.cu", "scaled_experts_sm121"),
    ("draft_round_sm121.cu", "draft_round_sm121"),
    // NVFP4 routed-expert wrappers over the shared prefill tile. The source has no stem-cubin
    // instance: its cubins are the released expert geometries and the synthetic per-world
    // shapes (`nvfp4_prefill_sm121_folded`, `_h4608`, `_i512`, `_i256`, `_i128`), and the
    // wrappers take their geometry as launch words. The combined translation unit therefore
    // skips it; each of its instance groups is still probed on its own below.
    ("nvfp4_prefill_sm121.cu", "nvfp4_prefill_sm121"),
    // DeepSeek's format routes for a stored class the released bodies do not read: routed
    // experts and dense projections on the shared prefill tile. Like the NVFP4 wrappers, their
    // cubins are the second shape's builds, so the combined unit skips them and each instance
    // group is probed on its own.
    ("routed_format_sm121.cu", "routed_format_sm121"),
    ("dense_format_sm121.cu", "dense_format_sm121"),
    // DFly2's block-6 drafter (kernels/dfly2_sm121.cu) and the dense rows body
    // (kernels/dense_rows_sm121.cu). Both ship a stem cubin the forward loads by name, and both
    // arrived without a probe: a source nothing compiles is a source nobody type-checks.
    ("dfly2_sm121.cu", "dfly2_sm121"),
    ("dense_rows_sm121.cu", "dense_rows_sm121"),
];

/// The shared header every one of those kernels includes for its model constants, the MX codecs
/// and the B12x layout. Probing the kernel files is not enough if this one is missing: it is the
/// one include they all share.
const M4_COMMON_HEADER: &str = "m4_common_sm121.cuh";

/// The model images that used to be compiled by a model crate's own build script.
///
/// The sources and the cubins now live in the shared stack: a model crate carries no CUDA and no
/// kernel build script. The paths are exported to this crate so `sparkflash_ops::images` can hand
/// every arm the same bytes; a CPU-only build exports paths to files that do not exist and gates
/// every read on `sparkflash_model_cubin`.
const MODEL_IMAGES: &[(&str, &str, &str)] = &[
    (
        "token_sm121.cu",
        "token_sm121.cubin",
        "SPARKFLASH_TOKEN_CUBIN",
    ),
    (
        "token_attention_sm121.cu",
        "token_attention_sm121.cubin",
        "SPARKFLASH_TOKEN_ATTENTION_CUBIN",
    ),
    (
        "token_experts_sm121.cu",
        "token_experts_sm121.cubin",
        "SPARKFLASH_TOKEN_EXPERTS_CUBIN",
    ),
    (
        "bulk_prefill_sm121.cu",
        "bulk_prefill_sm121.cubin",
        "SPARKFLASH_BULK_PREFILL_CUBIN",
    ),
    (
        "bulk_scan_sm121.cu",
        "bulk_scan_sm121.cubin",
        "SPARKFLASH_BULK_SCAN_CUBIN",
    ),
    (
        "dflash2_sm121.cu",
        "dflash2_sm121.cubin",
        "SPARKFLASH_DFLASH2_CUBIN",
    ),
    (
        "block_prefill_sm121.cu",
        "block_prefill_sm121.cubin",
        "SPARKFLASH_BLOCK_PREFILL_CUBIN",
    ),
    (
        "sparse_mla_sm121.cu",
        "sparse_mla_sm121.cubin",
        "SPARKFLASH_SPARSE_MLA_CUBIN",
    ),
    (
        "block_routed_experts_sm121.cu",
        "block_routed_experts_sm121.cubin",
        "SPARKFLASH_BLOCK_ROUTED_EXPERTS_CUBIN",
    ),
    (
        "decode_sm121.cu",
        "decode_sm121.cubin",
        "SPARKFLASH_DECODE_CUBIN",
    ),
    // The one plan kernel every arm's routed experts share, so a change to the counting pass
    // reaches Qwen's token path, GLM's bulk prefill and DeepSeek's bulk prefill at once.
    (
        "moe_plan_sm121.cu",
        "moe_plan_sm121.cubin",
        "SPARKFLASH_MOE_PLAN_CUBIN",
    ),
    ("dory_sm121.cu", "dory_sm121.cubin", "SPARKFLASH_DORY_CUBIN"),
    (
        "relative_stack_sm121.cu",
        "relative_stack_sm121.cubin",
        "SPARKFLASH_RELATIVE_STACK_CUBIN",
    ),
];

/// The combined probe: every probed source with a stem-cubin instance in one translation unit with the trace macros
/// ENABLED. This is the only check in the build that can catch a collision BETWEEN kernels (two
/// files defining the same macro to different values, or two identical non-inline symbols), and it
/// is also the only one that compiles the enabled branch of every trace scope.
fn combined_probe_source(groups: &[(String, String, Vec<String>)]) -> String {
    let mut source = String::from("#define SPARKFLASH_ENABLE_GPU_TRACE 1\n");
    source.push_str("#include \"");
    source.push_str(M4_COMMON_HEADER);
    source.push_str("\"\n");
    for (file, stem) in PROBED_KERNELS {
        // A source whose cubins are all shape variants has no stem-cubin instance, so
        // released_defines has no shape macros for it and including it here would not compile.
        // It is still probed on its own through each of its instance groups below.
        let has_stem = groups
            .iter()
            .any(|(source, cubin, _)| source.ends_with(file) && cubin == stem);
        if !has_stem {
            source.push_str("/* skipped: ");
            source.push_str(file);
            source.push_str(
                " has no stem-cubin instance; its instance groups are probed separately */\n",
            );
            continue;
        }
        source.push_str("#include \"");
        source.push_str(file);
        source.push_str("\"\n");
    }
    source
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../../kernels");
    println!("cargo:rerun-if-changed={INSTANCES_FILE}");
    println!("cargo:rerun-if-changed=cuda_stub");
    println!("cargo:rustc-check-cfg=cfg(sparkflash_cuda_toolkit)");
    println!("cargo:rustc-check-cfg=cfg(sparkflash_model_cubin)");
    println!("cargo:rerun-if-env-changed=SPARKFLASH_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=SPARKFLASH_NVCC");
    println!("cargo:rerun-if-env-changed=SPARKFLASH_CLANG");
    println!("cargo:rerun-if-env-changed=SPARKFLASH_NVCC_HOST");

    let arch = std::env::var("SPARKFLASH_CUDA_ARCH").unwrap_or_else(|_| "sm_121a".to_owned());
    // The numerics registry keys a configuration by the architecture its kernels target
    // (docs/NUMERICS.md §5): bits from two architectures are never compared.
    println!("cargo:rustc-env=SPARKFLASH_BUILT_CUDA_ARCH={arch}");
    let out_dir = out_dir().unwrap_or_else(|error| panic!("{}", error.stderr));
    for (source, cubin, env) in MODEL_IMAGES {
        println!("cargo:rerun-if-changed=../../kernels/{source}");
        println!("cargo:rustc-env={env}={}", out_dir.join(cubin).display());
    }

    let instances = read_instances();
    let instance_groups = instance_groups(&instances);
    write_instance_capacities(&out_dir, &instances);
    write_rows_family_widths(&out_dir, &instances);
    write_routed_device_geometries(&out_dir, &instances);
    // The library's own constant tables (router_abi, routed_gate_up_abi) resolve a source's
    // shape macros through these defines, so the ABI tests read the same values the compiler
    // was given rather than a second copy.
    write_instance_defines(&out_dir, &instance_groups);

    let Some(nvcc) = which_nvcc() else {
        // No nvcc: the clang CUDA frontend can still parse the kernel against the stub
        // headers. That check is weaker than nvcc (no PTX validation, no ptxas), so it is
        // reported as a different kind of evidence, not as a substitute.
        match which_clang() {
            Some(clang) => report_clang(&clang, &arch, &instance_groups),
            None => println!(
                "cargo:warning=sparkflash-kernels: neither nvcc nor clang++ was found; the \
                 CUDA ABI and kernel sources are UNVERIFIED by this build (CPU reference \
                 kernels only). The unit tests in roce_abi.rs still check the Rust/CUDA \
                 conformance textually."
            ),
        }
        return;
    };
    println!("cargo:rustc-cfg=sparkflash_cuda_toolkit");

    let kernels = Path::new("../../kernels");
    if !kernels.is_dir() {
        println!(
            "cargo:warning=sparkflash-kernels: {} is missing; skipping every CUDA ABI check",
            kernels.display()
        );
        return;
    }

    let mut model_images_built = true;
    for (source, cubin, _) in MODEL_IMAGES {
        let path = kernels.join(source);
        if !path.is_file() {
            println!(
                "cargo:warning=sparkflash-kernels: {source} is missing; the shared model images                  are incomplete"
            );
            model_images_built = false;
            continue;
        }
        if !compile_cubin(&nvcc, &arch, &path, &out_dir.join(cubin)) {
            model_images_built = false;
        }
    }
    if model_images_built {
        println!("cargo:rustc-cfg=sparkflash_model_cubin");
    }

    let trace_header = kernels.join("trace_globaltimer_sm121.cuh");
    if !trace_header.is_file() {
        println!(
            "cargo:warning=sparkflash-kernels: {} is missing; skipping the trace ABI check",
            trace_header.display()
        );
    } else {
        report(
            &nvcc,
            &arch,
            "the shared CUDA trace ABI header",
            check_trace_header(&nvcc, &arch, &trace_header),
        );
    }

    let roce_header = kernels.join("rocenante_oneshot_sm121.cuh");
    let roce_kernel = kernels.join("rocenante_oneshot_sm121.cu");
    if !roce_header.is_file() || !roce_kernel.is_file() {
        println!(
            "cargo:warning=sparkflash-kernels: the RoCEnante one-shot sources are missing; \
             skipping the slot ABI check"
        );
        return;
    }

    report(
        &nvcc,
        &arch,
        "the RoCEnante slot ABI probe (which includes the kernel)",
        check_roce_probe(&nvcc, &arch, kernels),
    );
    report(
        &nvcc,
        &arch,
        "the RoCEnante one-shot kernel",
        compile_file(
            &nvcc,
            &arch,
            &roce_kernel,
            &[Path::new("../../kernels")],
            "rocenante_oneshot_sm121",
            &[],
        ),
    );

    // The probed kernel set. Every kernel is probed individually so that a failure names the file,
    // and then every source with a stem-cubin instance is probed together with the trace macros enabled; a stemless source is probed through its instance groups.
    if !kernels.join(M4_COMMON_HEADER).is_file() {
        println!(
            "cargo:warning=sparkflash-kernels: {} is missing; skipping every probed-kernel probe",
            M4_COMMON_HEADER
        );
        return;
    }
    let instanced: std::collections::BTreeSet<&str> = instance_groups
        .iter()
        .map(|(source, _, _)| source.strip_prefix("kernels/").unwrap_or(source))
        .collect();
    for (file, stem) in PROBED_KERNELS {
        // An instanced source is probed once per compile group below, with its shape defines.
        if instanced.contains(file) {
            continue;
        }
        let path = kernels.join(file);
        if !path.is_file() {
            println!(
                "cargo:warning=sparkflash-kernels: {file} is missing; the probed kernel set is \
                 incomplete (the six Milestone 4 kernels, the M7 SwiGLU quantiser epilogue and its \
                 weighted routed variant, the task-37 device router and the task-8 routed gate/up \
                 GEMM); the report would cover fewer kernels than the baseline names"
            );
            continue;
        }
        report(
            &nvcc,
            &arch,
            &format!("the probed kernel {file}"),
            compile_file(&nvcc, &arch, &path, &[kernels], stem, &[]),
        );
    }
    for (source, cubin, defines) in &instance_groups {
        let path = Path::new("../../").join(source);
        if !path.is_file() {
            println!(
                "cargo:warning=sparkflash-kernels: {source} is missing; the instance {cubin} \
                 cannot be probed"
            );
            continue;
        }
        report(
            &nvcc,
            &arch,
            &format!("the instance {cubin} ({source})"),
            compile_file(&nvcc, &arch, &path, &[kernels], cubin, defines),
        );
    }
    report(
        &nvcc,
        &arch,
        "the combined probe (every stem-cubin source, trace macros enabled)",
        check_m4_probe(
            &nvcc,
            &arch,
            kernels,
            &instance_groups,
            &released_defines(&instance_groups),
        ),
    );
}

/// The defines of every instance whose cubin is its source's own stem.
///
/// Those are the released instances. The combined probe includes every source in one translation
/// unit, so it can only carry one set of shapes per source; a second-shape instance with its own
/// cubin is probed separately, which is exactly the isolation the instance list describes.
fn released_defines(groups: &[(String, String, Vec<String>)]) -> Vec<String> {
    let mut defines = Vec::new();
    for (source, cubin, flags) in groups {
        let stem = source
            .strip_prefix("kernels/")
            .unwrap_or(source)
            .trim_end_matches(".cu");
        if cubin == stem {
            defines.extend(flags.iter().cloned());
        }
    }
    defines
}

/// Writes and compiles the combined probe with nvcc.
fn check_m4_probe(
    nvcc: &Path,
    arch: &str,
    kernels: &Path,
    groups: &[(String, String, Vec<String>)],
    defines: &[String],
) -> Result<(), ProbeFailure> {
    let probe = out_dir()?.join("m4_kernels_probe.cu");
    std::fs::write(&probe, combined_probe_source(groups))
        .map_err(|e| ProbeFailure::new(e.to_string()))?;
    compile_file(nvcc, arch, &probe, &[kernels], "m4_kernels_probe", defines)
}

/// Prints a warning for an unusable toolchain and aborts the build for a real compile error.
fn report(nvcc: &Path, arch: &str, what: &str, result: Result<(), ProbeFailure>) {
    match result {
        Ok(()) => {}
        Err(failure) if failure.unusable_toolchain => println!(
            "cargo:warning=sparkflash-kernels: {} cannot compile {what} for {arch} ({}); set \
             SPARKFLASH_CUDA_ARCH to a supported architecture",
            nvcc.display(),
            failure.stderr.trim(),
        ),
        // A header or kernel that does not compile must never reach a GPU host: the ABI is
        // shared with sparkflash-trace and sparkflash-comm, so a drift here would corrupt
        // every trace record and every collective.
        Err(failure) => panic!(
            "sparkflash-kernels: {what} failed to compile:\n{}",
            failure.stderr
        ),
    }
}

struct ProbeFailure {
    stderr: String,
    /// True when the frontend itself refused the request (unknown option or unsupported
    /// architecture) rather than reporting an error inside the source.
    unusable_toolchain: bool,
}

impl ProbeFailure {
    fn new(stderr: String) -> Self {
        let unusable_toolchain = stderr.contains("Unsupported gpu architecture")
            || stderr.contains("unsupported architecture")
            || stderr.contains("unsupported CUDA gpu architecture")
            || stderr.contains("Unknown option")
            || stderr.contains("Unrecognized")
            || stderr.contains("unknown argument")
            || stderr.contains("not supported")
            || stderr.contains("cannot find CUDA installation");
        Self {
            stderr,
            unusable_toolchain,
        }
    }
}

/// Compiles a device-only probe of the shared trace header with nvcc.
fn check_trace_header(nvcc: &Path, arch: &str, header: &Path) -> Result<(), ProbeFailure> {
    let out_dir = out_dir()?;
    let canonical = header
        .canonicalize()
        .map_err(|e| ProbeFailure::new(format!("cannot canonicalize {}: {e}", header.display())))?;
    let probe = out_dir.join("trace_abi_probe.cu");
    let source = TRACE_PROBE.replace("HEADER_PATH", &canonical.display().to_string());
    std::fs::write(&probe, source).map_err(|e| ProbeFailure::new(e.to_string()))?;
    let include = canonical.parent().map(Path::to_path_buf);
    let includes: Vec<&Path> = include.iter().map(PathBuf::as_path).collect();
    compile_file(nvcc, arch, &probe, &includes, "trace_abi_probe", &[])
}

/// Compiles the RoCEnante slot ABI probe (and, through it, the kernel) with nvcc.
fn check_roce_probe(nvcc: &Path, arch: &str, kernels: &Path) -> Result<(), ProbeFailure> {
    let out_dir = out_dir()?;
    let probe = out_dir.join("roce_abi_probe.cu");
    std::fs::write(&probe, ROCE_PROBE).map_err(|e| ProbeFailure::new(e.to_string()))?;
    compile_file(nvcc, arch, &probe, &[kernels], "roce_abi_probe", &[])
}

/// Compiles one model image to a cubin. False, with a warning, when nvcc cannot target the arch;
/// any other compile error is fatal. The host-compiler search mirrors the rule the model build
/// script used: nvcc 12.9 refuses the distribution gcc, so prefer a supported g++ unless the
/// caller names one.
fn compile_cubin(nvcc: &Path, arch: &str, source: &Path, cubin: &Path) -> bool {
    let mut command = Command::new(nvcc);
    command.args([
        "-std=c++17",
        "-allow-unsupported-compiler",
        &format!("-arch={arch}"),
        "-cubin",
    ]);
    command.arg("-I").arg("../../kernels");
    if let Some(host) = std::env::var_os("SPARKFLASH_NVCC_HOST")
        .map(PathBuf::from)
        .or_else(|| {
            ["g++-14", "g++-13", "g++-12"]
                .iter()
                .map(|name| PathBuf::from("/usr/bin").join(name))
                .find(|candidate| candidate.is_file())
        })
    {
        command.arg("-ccbin").arg(host);
    }
    command.arg(source).arg("-o").arg(cubin);
    let output = command
        .output()
        .unwrap_or_else(|error| panic!("failed to run {}: {error}", nvcc.display()));
    if output.status.success() {
        return true;
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    if stderr.contains("Unsupported gpu architecture")
        || stderr.contains("unsupported architecture")
        || stderr.contains("unsupported CUDA gpu architecture")
    {
        println!(
            "cargo:warning=sparkflash-kernels: {} cannot target {arch}; the shared model images              are not built. Set SPARKFLASH_CUDA_ARCH to a supported architecture.",
            nvcc.display()
        );
        return false;
    }
    panic!(
        "sparkflash-kernels: {} failed to compile the shared model image with {}:
{}",
        source.display(),
        nvcc.display(),
        stderr
    );
}

/// Compiles one translation unit to PTX with nvcc. No host codegen and no link, but the
/// frontend still evaluates every static_assert and type-checks every macro.
fn compile_file(
    nvcc: &Path,
    arch: &str,
    source: &Path,
    includes: &[&Path],
    stem: &str,
    defines: &[String],
) -> Result<(), ProbeFailure> {
    let out_dir = out_dir()?;
    let mut command = Command::new(nvcc);
    command.args(["-std=c++17", &format!("-arch={arch}"), "--ptx"]);
    for define in defines {
        command.arg(define);
    }
    for include in includes {
        command.arg("-I").arg(include);
    }
    command
        .arg(source)
        .arg("-o")
        .arg(out_dir.join(format!("{stem}.ptx")));
    let output = command
        .output()
        .map_err(|e| ProbeFailure::new(format!("failed to run {}: {e}", nvcc.display())))?;
    if output.status.success() {
        Ok(())
    } else {
        Err(ProbeFailure::new(
            String::from_utf8_lossy(&output.stderr).into_owned(),
        ))
    }
}

fn out_dir() -> Result<PathBuf, ProbeFailure> {
    std::env::var("OUT_DIR")
        .map(PathBuf::from)
        .map_err(|e| ProbeFailure::new(e.to_string()))
}

/// Parses the kernel with clang's CUDA frontend, which is all a host without nvcc can do.
fn report_clang(clang: &Path, arch: &str, groups: &[(String, String, Vec<String>)]) {
    match check_kernel_syntax(clang, arch) {
        Ok(()) => report_clang_probe(clang, arch, groups),
        // Retry once on a baseline architecture: the syntax and the slot layout do not depend
        // on the target, and an older clang may not know sm_121a yet.
        Err(failure) if failure.unusable_toolchain && arch != "sm_90" => {
            match check_kernel_syntax(clang, "sm_90") {
                Ok(()) => {
                    println!(
                        "cargo:warning=sparkflash-kernels: clang cannot target {arch}; the kernel \
                         parsed cleanly for sm_90 instead. Set SPARKFLASH_CUDA_ARCH (or \
                         SPARKFLASH_CLANG) to check the real target."
                    );
                    report_clang_probe(clang, "sm_90", groups);
                }
                Err(second) => clang_outcome(second, arch),
            }
        }
        Err(failure) => clang_outcome(failure, arch),
    }
}

/// Runs the RoCEnante ABI probe through clang after the kernel parsed, and reports what that
/// buys. The probe is the same translation unit nvcc would compile, so on this host it is the
/// only place where the trace macros, the signature redeclaration and the literal slot
/// assertions are evaluated together.
fn report_clang_probe(clang: &Path, arch: &str, groups: &[(String, String, Vec<String>)]) {
    match check_roce_probe_syntax(clang, arch) {
        Ok(()) => match check_probed_kernels_syntax(clang, arch, groups) {
            Ok((checked, missing)) => {
                // The model images are compiled by their own probes, so they are not in
                // PROBED_KERNELS; Dory still gets the same clang type check on a host without nvcc.
                let dory = Path::new("../../kernels/dory_sm121.cu");
                if dory.is_file() {
                    clang_syntax_check(clang, arch, dory, &[]).unwrap_or_else(|failure| {
                        panic!(
                            "sparkflash-kernels: the clang CUDA syntax probe failed; kernels/dory_sm121.cu does not parse:\n{}",
                            failure.stderr
                        )
                    });
                }
                println!(
                    "cargo:warning=sparkflash-kernels: nvcc not found; clang's CUDA frontend parsed \
                 kernels/rocenante_oneshot_sm121.cu, the RoCEnante ABI probe (trace macros \
                 enabled, signature redeclared, slot static_asserts), {checked} of the fifty-three \
                 probed kernels (the six Milestone 4 ABI kernels, the M7 SwiGLU quantiser \
                 epilogue and its weighted routed variant, the task-37 device router, the \
                 task-8 routed gate/up GEMM, the serving tail's RMSNorm, the certified head's \
                 device reduce, the CSA2 sequence attention entry, the ring-capacity CSA2 \
                 entry, the BF16-activation projection pair and the task-6 stored-layout \
                 down projection; {missing} missing), kernels/dory_sm121.cu and the combined \
                 probe with the trace macros enabled, against stub headers (-fsyntax-only, \
                 {arch}). That checks syntax, types and every static_assert, NOT PTX and NOT \
                 numerics. A CUDA host must run the nvcc probe before any of these kernels is \
                 trusted."
                );
            }
            Err(failure) => panic!(
                "sparkflash-kernels: the clang CUDA syntax probe failed; a Milestone 4 kernel \
                 does not parse or the combined probe does not compile:\n{}",
                failure.stderr
            ),
        },
        Err(failure) if failure.unusable_toolchain => println!(
            "cargo:warning=sparkflash-kernels: clang parsed the kernel but cannot run the \
             RoCEnante ABI probe for {arch} ({}); the probe's literal slot assertions were not \
             evaluated here",
            failure.stderr.trim()
        ),
        Err(failure) => panic!(
            "sparkflash-kernels: the clang CUDA ABI probe failed; the RoCEnante slot ABI, the \
             kernel signature and the kernel body do not agree:\n{}",
            failure.stderr
        ),
    }
}

/// Parses the fifty-three probed kernels and the combined probe with clang. Returns how many kernels were
/// found and how many were missing, so the warning can say which evidence was gathered.
fn check_probed_kernels_syntax(
    clang: &Path,
    arch: &str,
    groups: &[(String, String, Vec<String>)],
) -> Result<(usize, usize), ProbeFailure> {
    let kernels = Path::new("../../kernels");
    let instanced: std::collections::BTreeSet<&str> = groups
        .iter()
        .map(|(source, _, _)| source.strip_prefix("kernels/").unwrap_or(source))
        .collect();
    let mut checked = 0usize;
    let mut missing = 0usize;
    for (file, _) in PROBED_KERNELS {
        let path = kernels.join(file);
        if instanced.contains(file) {
            // Probe every group for this source, including a second-shape instance in its own
            // cubin. The source is one of the fifty-three; the groups are its shapes.
            let mut found = false;
            for (source, _, defines) in groups {
                if source.strip_prefix("kernels/").unwrap_or(source) == file {
                    clang_syntax_check(clang, arch, &path, defines)?;
                    found = true;
                }
            }
            if found {
                checked += 1;
            } else {
                missing += 1;
            }
            continue;
        }
        if path.is_file() {
            clang_syntax_check(clang, arch, &path, &[])?;
            checked += 1;
        } else {
            missing += 1;
        }
    }
    if checked > 0 {
        let probe = out_dir()?.join("m4_kernels_probe.cu");
        std::fs::write(&probe, combined_probe_source(groups))
            .map_err(|e| ProbeFailure::new(e.to_string()))?;
        clang_syntax_check(clang, arch, &probe, &released_defines(groups))?;
    }
    Ok((checked, missing))
}

/// Turns a clang probe result into either a portability warning or a hard build failure.
fn clang_outcome(failure: ProbeFailure, arch: &str) {
    if failure.unusable_toolchain {
        println!(
            "cargo:warning=sparkflash-kernels: clang++ cannot run the CUDA syntax probe for \
             {arch} ({}); the kernel sources are UNVERIFIED by this build",
            failure.stderr.trim()
        );
    } else {
        panic!(
            "sparkflash-kernels: the clang CUDA syntax probe failed; \
             kernels/rocenante_oneshot_sm121.cu does not parse:\n{}",
            failure.stderr
        );
    }
}

/// Parses the kernel alone: the weakest clang check, and the one that must pass before the
/// probe is worth running.
fn check_kernel_syntax(clang: &Path, arch: &str) -> Result<(), ProbeFailure> {
    let kernel = Path::new("../../kernels/rocenante_oneshot_sm121.cu");
    if !kernel.is_file() {
        return Err(ProbeFailure::new(format!(
            "{} is missing",
            kernel.display()
        )));
    }
    clang_syntax_check(clang, arch, kernel, &[])
}

/// Parses the RoCEnante ABI probe: the same source the nvcc path compiles, with the trace
/// macros enabled and the kernel's signature re-declared before its definition.
fn check_roce_probe_syntax(clang: &Path, arch: &str) -> Result<(), ProbeFailure> {
    let kernels = Path::new("../../kernels");
    if !kernels.is_dir() {
        return Err(ProbeFailure::new(format!(
            "{} is missing",
            kernels.display()
        )));
    }
    let probe = out_dir()?.join("roce_abi_probe.cu");
    std::fs::write(&probe, ROCE_PROBE).map_err(|e| ProbeFailure::new(e.to_string()))?;
    clang_syntax_check(clang, arch, &probe, &[])
}

/// Runs clang's CUDA device-only syntax check on one translation unit against the stub headers.
fn clang_syntax_check(
    clang: &Path,
    arch: &str,
    source: &Path,
    defines: &[String],
) -> Result<(), ProbeFailure> {
    let stub = Path::new("cuda_stub");
    if !stub.is_dir() {
        return Err(ProbeFailure::new(format!(
            "{} is missing; the clang probe needs the stub CUDA headers",
            stub.display()
        )));
    }
    let mut command = Command::new(clang);
    command.args([
        "-x",
        "cuda",
        "--cuda-device-only",
        &format!("--cuda-gpu-arch={arch}"),
        "-nocudainc",
        "-nocudalib",
        "-std=c++17",
        "-fsyntax-only",
        "-DSPARKFLASH_CUDA_SYNTAX_STUB=1",
        "-I",
        "../../kernels",
        "-I",
        "cuda_stub",
    ]);
    for define in defines {
        command.arg(define);
    }
    command.arg(source);
    let output = command
        .output()
        .map_err(|e| ProbeFailure::new(format!("failed to run {}: {e}", clang.display())))?;
    if output.status.success() {
        Ok(())
    } else {
        Err(ProbeFailure::new(
            String::from_utf8_lossy(&output.stderr).into_owned(),
        ))
    }
}

fn which_nvcc() -> Option<PathBuf> {
    which("SPARKFLASH_NVCC", "nvcc").or_else(cuda_toolkit_nvcc)
}

/// `nvcc` from an installed CUDA toolkit that is not on `PATH`.
///
/// A non-interactive shell — an `ssh` command, a CI job, a build spawned by an editor — never
/// reads the profile that puts `/usr/local/cuda/bin` on `PATH`. On such a host a complete
/// toolkit used to build "CPU reference kernels only": every model image stayed empty and the
/// runtime then refused each staged part as unloadable, which reads as a wiring fault and is a
/// `PATH` fault (milestone 4's A.4). The search is the toolkit's own install layout, newest
/// version first, so the newest installed toolkit wins and a bare `cuda` symlink (which points
/// at one of the versioned directories) is only a fallback.
fn cuda_toolkit_nvcc() -> Option<PathBuf> {
    let mut roots: Vec<(usize, usize, PathBuf)> = Vec::new();
    for base in ["/usr/local", "/opt"] {
        let Ok(entries) = std::fs::read_dir(base) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy().into_owned();
            let version = match name.strip_prefix("cuda") {
                Some("") => (0, 0),
                Some(rest) => match rest.strip_prefix('-') {
                    Some(number) => {
                        let mut parts = number.split('.');
                        let major = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
                        let minor = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
                        (major, minor)
                    }
                    None => continue,
                },
                None => continue,
            };
            roots.push((version.0, version.1, entry.path()));
        }
    }
    roots.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    roots
        .into_iter()
        .map(|(_, _, root)| root.join("bin").join("nvcc"))
        .find(|candidate| candidate.is_file())
}

fn which_clang() -> Option<PathBuf> {
    which("SPARKFLASH_CLANG", "clang++")
}

fn which(env: &str, program: &str) -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os(env) {
        let path = PathBuf::from(explicit);
        return path.is_file().then_some(path);
    }
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|dir| dir.join(program))
        .find(|candidate| candidate.is_file())
}
