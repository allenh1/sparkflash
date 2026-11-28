#!/usr/bin/env python3
# Copyright (c) 2026 Hunter L. Allen
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Reads kernels/instances.toml for the shell build scripts.

The file is the single list of kernel instances (source, entry symbol, the shapes one rank
sees). The Rust build scripts parse it too; this is the shell scripts' reader, so
scripts/build-cubins.sh and the baseline scripts compile a source with the same defines the
Cargo build probes it with.

    scripts/instances.py --cubin-plan          cubin<TAB>source<TAB>defines per compile group
    scripts/instances.py --sources             the sources that have instances, one per line
    scripts/instances.py --defines-for-cubin N the defines for one cubin (empty when not listed)
    scripts/instances.py --check               validate; print a summary or fail
    scripts/instances.py --world-builds W      released-stem<TAB>cubin a second shape loads at W

A define is SPARK_INSTANCE_<ENTRY>_<ARG>=<value>u. Instances that share a cubin are compiled in
one translation unit, which is what keeps the released multi-symbol cubins whole.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INSTANCES = ROOT / "kernels" / "instances.toml"
IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
FAMILIES = {
    "router": ("hidden", "experts", "top_k"),
    "routed": ("hidden", "intermediate", "padded", "experts", "top_k"),
    # The layer seams: the hidden width is required; hc is the residual-stream count the
    # hyper-connection bodies are compiled for, omitted by the runtime-width seam entries.
    "seams": ("hidden",),
    # The DSpark drafter's one-rank geometry: the stream width and its copies, the tap layers,
    # the attention latent and window, and the Markov head's rank.
    "drafter": ("hidden", "hc", "taps", "latent", "window", "markov_rank"),
    # The multi-row/bulk sources: every body is built for a hidden width; the routed-expert
    # bodies also name the intermediate width, the expert count and the selected slots.
    "rows": ("hidden", "intermediate", "experts", "top_k"),
    # The certified head and the device reduction: the hidden width, this rank's vocabulary
    # shard, and the four rank shards the reduction folds. The total vocabulary is the product.
    "head": ("hidden", "vocab_per_rank", "ranks"),
    # The vision tower's one-rank shape: its width, query heads and patch side, the MLP and
    # aligner widths, and the expert count the image-token route selects over.
    "vision": (
        "hidden",
        "heads",
        "patch",
        "intermediate",
        "out_hidden",
        "experts",
        "top_k",
    ),
    # MLA / CSA2 attention: the latent width the three CSA2 entries read, the query and index
    # head shapes the indexer prologue addresses, the sliding window and the HSI block pool.
    "mla": (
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
    ),
    # Candidate selection: the indexer's head shape, the compiled position bound and the part
    # geometry the SparseIndexer catalogue rule claims.
    "select": (
        "hidden",
        "index_heads",
        "index_head_dim",
        "index_topk",
        "positions",
    ),
    # CSA2 compression: the released hidden width, the latent width the append packs, the
    # compression ratio and the position bound the claim states.
    "csa2": ("hidden", "head_dim", "ratio", "positions"),
    # The grouped attention output projection: the query heads, their width, the output-group
    # count and one group's output rank. The reduction width is heads / o_groups * head_dim.
    "woa": ("heads", "head_dim", "o_groups", "o_lora_rank"),
}
# Capacities the device body fixes and the Rust launch code must not spell twice: the routed
# dedup plan's row table (OPT_MOE_PLAN_MAX) and the batched score launch's block cap. They are
# optional because only the entries whose launch reads the capacity carry it.
OPTIONAL = {
    "seams": ("hc",),
    "routed": ("plan_rows",),
    "select": ("score_blocks",),
}
# The fields whose per-rank value changes with the world: the routed and row bodies' expert
# intermediate (and the routed padding) and the head's vocabulary shard and rank count. Every
# other field is the whole model's - the attention, select, seam and drafter bodies take the
# global head count and offset by rank at run time - so a cubin whose rows carry none of these
# is the same build at every world.
PER_RANK = {
    "rows": ("intermediate",),
    "routed": ("intermediate", "padded"),
    "head": ("vocab_per_rank", "ranks"),
}
# A second shape's builds: `<stem>_s2` is the four-rank build, `<stem>_s2w2` and `<stem>_s2w1`
# the two- and one-rank builds of a cubin whose rows carry a per-rank field.
SHAPE_SUFFIX = "_s2"
WORLDS = (1, 2, 4)
# The catalogue generator understands these dimensions as shape claims. A key may name a subset
# with catalogue_dims; a key without it keeps the router/routed convention.
CATALOGUE_DIMS = {"hidden", "head_dim", "intermediate", "experts", "top_k", "ratio", "positions"}
# The stored formats an instance may state: the values, the block a scale covers and the layout
# an entry's body reads. sparkflash-ops' build script is the other reader; the two lists agree.
FORMATS = {
    "bf16",
    "f32",
    "fp8",
    "mx-fp8",
    "mx-fp8-tiled",
    "mx-fp8-row",
    "nvfp4",
    "nvfp4-folded",
    "nvfp4-inkling",
    "mx-fp4",
    "mx-fp4-row",
    "mx-fp4-grid",
    "fp8-bf16",
}
ALLOWED = {
    "source",
    "entry",
    "cubin",
    "family",
    "format",
    "catalogue",
    "catalogue_intermediate",
    "catalogue_hidden",
    "catalogue_dims",
    "intermediate_multiple",
    "max_top_k",
    *{key for keys in FAMILIES.values() for key in keys},
    *{key for keys in OPTIONAL.values() for key in keys},
}


def load() -> list[dict]:
    """The validated instances, with a cubin default and a per-entry define list."""

    if not INSTANCES.is_file():
        raise SystemExit(f"{INSTANCES} is missing: the kernel instance list is the build's input")
    document = tomllib.loads(INSTANCES.read_text())
    if document.get("version") != 1:
        raise SystemExit(f"{INSTANCES}: expected version = 1")
    rows = document.get("instance")
    if not isinstance(rows, list) or not rows:
        raise SystemExit(f"{INSTANCES}: no [[instance]] tables")

    kernels = (ROOT / "kernels").resolve()
    seen: set[str] = set()
    result: list[dict] = []
    for number, row in enumerate(rows, 1):
        unknown = set(row) - ALLOWED
        if unknown:
            raise SystemExit(f"{INSTANCES}: instance {number}: unknown fields {sorted(unknown)}")
        source = row.get("source")
        entry = row.get("entry")
        family = row.get("family")
        if not isinstance(source, str) or not isinstance(entry, str):
            raise SystemExit(f"{INSTANCES}: instance {number}: source and entry are strings")
        if family not in FAMILIES:
            raise SystemExit(
                f"{INSTANCES}: instance {number}: family {family!r} is not one of {sorted(FAMILIES)}"
            )
        if not IDENTIFIER.match(entry):
            raise SystemExit(f"{INSTANCES}: instance {number}: {entry!r} is not a symbol")
        path = (kernels / source).resolve()
        if path.parent != kernels or not path.is_file():
            raise SystemExit(f"{INSTANCES}: instance {number}: kernels/{source} does not exist")
        text = path.read_text()
        if entry not in text:
            raise SystemExit(
                f"{INSTANCES}: instance {number}: {entry} does not appear in kernels/{source}"
            )
        cubin = row.get("cubin", path.stem)
        if not isinstance(cubin, str) or "/" in cubin or not IDENTIFIER.match(cubin):
            raise SystemExit(f"{INSTANCES}: instance {number}: bad cubin {cubin!r}")
        # An entry symbol is unique inside its cubin. A second shape exports the same symbols
        # from its own cubin, which is what lets one loader name a symbol at two shapes.
        if (cubin, entry) in seen:
            raise SystemExit(f"{INSTANCES}: instance {number}: {entry} is listed twice in {cubin}")
        seen.add((cubin, entry))
        defines = []
        shapes = {}
        for key in FAMILIES[family] + OPTIONAL.get(family, ()):
            value = row.get(key)
            if value is None and key in OPTIONAL.get(family, ()):
                continue
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise SystemExit(
                    f"{INSTANCES}: instance {number} ({entry}): {key} is a positive integer"
                )
            defines.append(
                f"-DSPARK_INSTANCE_{entry.upper()}_{key.upper()}={value}u"
            )
            shapes[key] = value
        stored_format = row.get("format")
        if stored_format not in FORMATS:
            raise SystemExit(
                f"{INSTANCES}: instance {number} ({entry}): format {stored_format!r} is not one "
                f"of {sorted(FORMATS)}"
            )
        catalogue = row.get("catalogue")
        if catalogue is not None and (not isinstance(catalogue, str) or not catalogue):
            raise SystemExit(f"{INSTANCES}: instance {number}: bad catalogue key")
        catalogue_hidden = row.get("catalogue_hidden")
        if catalogue_hidden is not None and not isinstance(catalogue_hidden, bool):
            raise SystemExit(f"{INSTANCES}: instance {number}: catalogue_hidden is a boolean")
        dims = row.get("catalogue_dims")
        if dims is not None:
            if (
                not isinstance(dims, list)
                or not dims
                or any(not isinstance(dim, str) or dim not in CATALOGUE_DIMS for dim in dims)
                or len(set(dims)) != len(dims)
            ):
                raise SystemExit(
                    f"{INSTANCES}: instance {number}: catalogue_dims is a non-empty subset of "
                    f"{sorted(CATALOGUE_DIMS)}"
                )
            if catalogue is None:
                raise SystemExit(
                    f"{INSTANCES}: instance {number}: catalogue_dims needs a catalogue key"
                )
        for key in ("intermediate_multiple", "max_top_k"):
            value = row.get(key)
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
            ):
                raise SystemExit(
                    f"{INSTANCES}: instance {number}: {key} is a positive integer"
                )
        result.append(
            {
                "source": f"kernels/{source}",
                "entry": entry,
                "cubin": cubin,
                "family": family,
                "catalogue": catalogue,
                "catalogue_hidden": catalogue_hidden,
                "catalogue_dims": dims,
                "intermediate_multiple": row.get("intermediate_multiple"),
                "max_top_k": row.get("max_top_k"),
                "defines": defines,
                "shapes": shapes,
            }
        )
    return result


def groups(rows: list[dict]) -> list[dict]:
    """One compile group per (source, cubin), in file order."""

    order: list[tuple[str, str]] = []
    defines: dict[tuple[str, str], list[str]] = {}
    for row in rows:
        key = (row["source"], row["cubin"])
        if key not in defines:
            order.append(key)
            defines[key] = []
        defines[key].extend(row["defines"])
    return [
        {"cubin": cubin, "source": source, "defines": defines[(source, cubin)]}
        for source, cubin in order
    ]


def world_suffix(world: int) -> str:
    return SHAPE_SUFFIX if world == 4 else f"{SHAPE_SUFFIX}w{world}"


def per_rank_fields(row: dict) -> list[str]:
    return [key for key in PER_RANK.get(row["family"], ()) if key in row["shapes"]]


def world_builds(rows: list[dict], world: int) -> dict[str, str]:
    """What a second-shape run at `world` loads under each released cubin name.

    Every cubin with a four-rank second-shape build maps to a build of that shape: its own
    `<stem>_s2w<world>` when its rows carry a per-rank field, else the `<stem>_s2` build, which is
    the same at every world. A world-dependent cubin with no build at this world is refused by
    name, never left to the released cubin, which is compiled for another shape.
    """

    if world not in WORLDS:
        raise SystemExit(f"world {world} is not one of {WORLDS}")
    by_cubin: dict[str, list[dict]] = {}
    for row in rows:
        by_cubin.setdefault(row["cubin"], []).append(row)
    plan: dict[str, str] = {}
    missing: list[str] = []
    for cubin, members in by_cubin.items():
        if not cubin.endswith(SHAPE_SUFFIX):
            continue
        stem = cubin[: -len(SHAPE_SUFFIX)]
        dependent = sorted({key for row in members for key in per_rank_fields(row)})
        if world == 4 or not dependent:
            if world != 4 and stem + world_suffix(world) in by_cubin:
                missing.append(
                    f"{stem + world_suffix(world)} repeats {cubin}, whose rows carry no per-rank "
                    "field, so one build serves every world"
                )
            plan[stem] = cubin
            continue
        built = stem + world_suffix(world)
        if built not in by_cubin:
            missing.append(f"{cubin} (per-rank {', '.join(dependent)}) has no {built} rows")
            continue
        plan[stem] = built
    if missing:
        raise SystemExit(
            f"{INSTANCES}: the second shape's builds at {world} ranks: " + "; ".join(missing)
        )
    return plan


def check_world_builds(rows: list[dict]) -> None:
    """Every world's builds exist, and a world build differs from its four-rank build only in
    the per-rank fields: same entries, same family, every other value equal."""

    by_cubin: dict[str, dict[str, dict]] = {}
    for row in rows:
        by_cubin.setdefault(row["cubin"], {})[row["entry"]] = row
    for world in WORLDS:
        for stem, cubin in world_builds(rows, world).items():
            if cubin == stem + SHAPE_SUFFIX:
                continue
            base = by_cubin[stem + SHAPE_SUFFIX]
            built = by_cubin[cubin]
            if set(base) != set(built):
                raise SystemExit(
                    f"{INSTANCES}: {cubin} states entries {sorted(set(built) ^ set(base))} "
                    f"that {stem + SHAPE_SUFFIX} does not, or the reverse"
                )
            for entry, row in built.items():
                other = base[entry]
                allowed = set(per_rank_fields(row))
                for key in set(row["shapes"]) | set(other["shapes"]):
                    if key in allowed:
                        continue
                    if row["shapes"].get(key) != other["shapes"].get(key):
                        raise SystemExit(
                            f"{INSTANCES}: {cubin} {entry}: {key} = {row['shapes'].get(key)} "
                            f"but the four-rank build states {other['shapes'].get(key)}; only "
                            f"{sorted(allowed) or 'no field'} may change with the world"
                        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cubin-plan", action="store_true", help="print compile groups")
    parser.add_argument("--sources", action="store_true", help="print sources with instances")
    parser.add_argument("--defines-for-cubin", metavar="NAME", help="print one cubin's defines")
    parser.add_argument("--check", action="store_true", help="validate and summarise")
    parser.add_argument(
        "--world-builds",
        metavar="WORLD",
        type=int,
        help="print released-stem<TAB>cubin for what a second-shape run at WORLD loads",
    )
    args = parser.parse_args()

    rows = load()
    if args.sources:
        for source in sorted({row["source"] for row in rows}):
            print(source)
        return 0
    if args.defines_for_cubin is not None:
        found = [group for group in groups(rows) if group["cubin"] == args.defines_for_cubin]
        if len(found) > 1:
            raise SystemExit(
                f"{args.defines_for_cubin} names more than one compile group: "
                + ", ".join(group["source"] for group in found)
            )
        print(" ".join(found[0]["defines"]) if found else "")
        return 0
    if args.world_builds is not None:
        for stem, cubin in sorted(world_builds(rows, args.world_builds).items()):
            print(f"{stem}\t{cubin}")
        return 0
    if args.cubin_plan:
        for group in groups(rows):
            print(f"{group['cubin']}\t{group['source']}\t{' '.join(group['defines'])}")
        return 0
    if args.check or not any(vars(args)[name] for name in vars(args)):
        compile_groups = groups(rows)
        check_world_builds(rows)
        print(
            f"{len(rows)} instances in {len({row['source'] for row in rows})} sources, "
            f"{len(compile_groups)} compile groups"
        )
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())