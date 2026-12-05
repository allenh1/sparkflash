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
"""Checkpoint skeletons for the release open gate and the plan pins (crates/sparkflash-deepseek-forward/tests/release_open_gate.rs, plan_pins.rs).

A skeleton is a checkpoint with every *.safetensors file's data left as a hole: the 8-byte length and
JSON header, then a sparse extent to the stored size. Every plan, shard rule and claim reads only
headers, so the gate runs on a host without the weights, in a few hundred MB of disk.

  dump TAG=DIR ...   on the host holding the checkpoints: write a tar of the headers and every other
                     file under 64 MiB to stdout. Reads only.
  build OUT < tar    unpack under OUT and turn each header into its sparse file.

  ssh host 'python3 release-skeleton.py dump qwen=/path/to/snapshot' | python3 scripts/release-skeleton.py build skel
  SPARKFLASH_RELEASE_SKELETON=skel/qwen cargo test -p sparkflash-deepseek-forward --test release_open_gate -- --ignored
  SPARKFLASH_RELEASE_SKELETON=skel cargo test -p sparkflash-deepseek-forward --test plan_pins -- --ignored
"""
import io
import os
import struct
import sys
import tarfile

SMALL = 64 << 20


def dump(pairs):
    tar = tarfile.open(fileobj=sys.stdout.buffer, mode="w|")

    def add(name, data):
        info = tarfile.TarInfo(name)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))

    for tag, root in (pair.split("=", 1) for pair in pairs):
        for dirpath, _, files in os.walk(root, followlinks=True):
            for name in sorted(files):
                path = os.path.join(dirpath, name)
                rel = os.path.join(tag, os.path.relpath(path, root))
                size = os.path.getsize(path)
                if name.endswith(".safetensors"):
                    with open(path, "rb") as handle:
                        length = struct.unpack("<Q", handle.read(8))[0]
                        header = handle.read(length)
                    add(rel + ".head", struct.pack("<Q", length) + header)
                    add(rel + ".size", str(size).encode())
                elif size < SMALL:
                    with open(path, "rb") as handle:
                        add(rel, handle.read())
                else:
                    sys.stderr.write(f"skip {rel} ({size} bytes)\n")
    tar.close()


def build(out):
    os.makedirs(out, exist_ok=True)
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as tar:
        tar.extractall(out, filter="data")
    count = 0
    for dirpath, _, files in os.walk(out):
        for name in files:
            if not name.endswith(".safetensors.head"):
                continue
            base = os.path.join(dirpath, name[: -len(".head")])
            with open(base + ".size") as handle:
                size = int(handle.read())
            with open(base + ".head", "rb") as handle:
                header = handle.read()
            with open(base, "wb") as handle:
                handle.write(header)
                handle.truncate(size)
            os.remove(base + ".head")
            os.remove(base + ".size")
            count += 1
    print(f"{count} sparse safetensors files under {out}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "dump":
        dump(sys.argv[2:])
    elif len(sys.argv) == 3 and sys.argv[1] == "build":
        build(sys.argv[2])
    else:
        sys.exit(__doc__)
