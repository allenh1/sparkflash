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

"""List where the engine's image front end differs from each producer's processor (doc 11 V1).

Usage, in an environment with the producers' processors (transformers, torch, numpy, Pillow):

    SPARKFLASH_DUMP_CANVASES=<dump> cargo test -p sparkflash-api --test image_front_end \\
        the_corpus_dumps_for_the_producer_diff
    python3 -I scripts/image-producer-diff.py <dump> \\
        --release glm53-flash=<GLM snapshot> --release qwen4-fp8=<Qwen4 snapshot> \\
        --release inkling2-small=<Inkling snapshot>

The dump holds, for each release, the canvas the engine plans for each corpus image and the sample
table its patch kernels read (bf16, as the device sees it). For each named release the producer's
own image processor, loaded from the snapshot's processor documents, runs on the same source file,
and the script compares the two as the tower receives them: the grid, then every value of the
patch input, the producer's f32 value rounded to bf16 against the engine's table entry.

A difference is a listing, not a failure: the decode (the engine's decoders against Pillow's), the
resize (the engine's bicubic against Pillow's) and the alpha rule are where the two may part, and
the owner reads the list (rule 1). DeepSeek's canvases are held byte-equal to its reference's
`load_image` by `crates/sparkflash-vision/tests/fixtures/prep_cases.txt`, so it is not run here.

Inkling's processor is written against torchvision, which the producer environment may lack; then
the calls it and its backend make into torchvision are stood in for by a package of torch's own
calls with torchvision's arithmetic (see `stand_in_torchvision`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def bf16_bits(values: np.ndarray) -> np.ndarray:
    """f32 values rounded to nearest-even bf16, as bits."""
    bits = values.astype(np.float32).view(np.uint32).astype(np.uint64)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return rounded.astype(np.uint16)


def bf16_values(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def engine_planes(dump: Path, release: str, name: str, padded: tuple[int, int] | None):
    """The engine's patch input as [3, H, W] bf16 bits: its canvas through its sample table, and
    past the canvas's edge (a padded grid) the table's pad."""
    grid = json.loads((dump / f"{release}-{name}.json").read_text())
    table = np.frombuffer((dump / f"{release}.samples.bf16").read_bytes(), dtype="<u2")
    height, width = grid["height"], grid["width"]
    canvas = np.frombuffer((dump / f"{release}-{name}.canvas").read_bytes(), dtype=np.uint8)
    canvas = canvas.reshape(height, width, 3)
    out_h, out_w = padded or (height, width)
    planes = np.empty((3, out_h, out_w), dtype=np.uint16)
    for channel in range(3):
        planes[channel] = table[768 + channel]
        planes[channel, :height, :width] = table[channel * 256 + canvas[:, :, channel].astype(int)]
    return grid, planes


def merge_major(pixel_values: np.ndarray, grid_h: int, grid_w: int, patch: int, merge: int,
                temporal: int) -> np.ndarray:
    """The Qwen2-VL family's patch rows (block-major merge cells; channel, frame, row, column in a
    row) back to [3, H, W], from frame 0."""
    rows = pixel_values.reshape(grid_h // merge, grid_w // merge, merge, merge, 3, temporal, patch,
                                patch)
    planes = rows[:, :, :, :, :, 0].transpose(4, 0, 2, 5, 1, 3, 6)
    return planes.reshape(3, grid_h * patch, grid_w * patch)


def load_source(path: Path):
    from PIL import Image

    image = Image.open(path)
    image.load()
    return image


def producer_glm(snapshot: Path):
    from transformers.models.glm5_next.image_processing_pil_glm5_next import (
        Glm5NextImageProcessorPil,
    )

    processor = Glm5NextImageProcessorPil.from_pretrained(str(snapshot))

    def run(image):
        out = processor(images=[image], return_tensors="np")
        t, h, w = (int(v) for v in out["image_grid_thw"][0])
        merge = processor.merge_size
        planes = merge_major(np.asarray(out["pixel_values"], dtype=np.float32), h, w,
                             processor.patch_size, merge, processor.temporal_patch_size)
        return (h // merge, w // merge), planes

    return run


def producer_qwen(snapshot: Path):
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
        Qwen2VLImageProcessorPil,
    )

    processor = Qwen2VLImageProcessorPil.from_pretrained(str(snapshot))

    def run(image):
        out = processor(images=[image], return_tensors="np")
        t, h, w = (int(v) for v in out["image_grid_thw"][0])
        merge = processor.merge_size
        planes = merge_major(np.asarray(out["pixel_values"], dtype=np.float32), h, w,
                             processor.patch_size, merge, processor.temporal_patch_size)
        return (h // merge, w // merge), planes

    return run


SHIM = """\
\"\"\"torchvision's functional calls the producers' backend makes, in torch (image-producer-diff.py).\"\"\"
import enum

import numpy as np
import torch


class InterpolationMode(enum.Enum):
    NEAREST = "nearest"
    NEAREST_EXACT = "nearest-exact"
    BILINEAR = "bilinear"
    BICUBIC = "bicubic"
    BOX = "box"
    HAMMING = "hamming"
    LANCZOS = "lanczos"


def pil_to_tensor(image):
    array = np.asarray(image)
    if array.ndim == 2:
        array = array[:, :, None]
    return torch.from_numpy(array.copy()).permute(2, 0, 1).contiguous()


def pad(image, padding, fill=0, padding_mode="constant"):
    if padding_mode != "constant":
        raise NotImplementedError(padding_mode)
    left, top, right, bottom = padding
    return torch.nn.functional.pad(image, (left, right, top, bottom), value=fill)


def normalize(image, mean, std, inplace=False):
    mean = torch.as_tensor(mean, dtype=image.dtype, device=image.device).view(-1, 1, 1)
    std = torch.as_tensor(std, dtype=image.dtype, device=image.device).view(-1, 1, 1)
    image = image if inplace else image.clone()
    return image.sub_(mean).div_(std)


def grayscale_to_rgb(image):
    return image.expand(3, *image.shape[-2:]) if image.shape[-3] == 1 else image


def to_dtype(image, dtype, scale=False):
    if not scale or image.dtype == dtype:
        return image.to(dtype)
    if image.dtype == torch.uint8 and dtype.is_floating_point:
        return image.to(dtype) / 255
    if image.is_floating_point() and dtype == torch.uint8:
        return (image * 255).clamp(0, 255).to(dtype)
    raise NotImplementedError((image.dtype, dtype))


def resize(*args, **kwargs):
    raise NotImplementedError("resize: the shim stands in no resample; run with torchvision")


def crop(image, top, left, height, width):
    return image[..., top:top + height, left:left + width]
"""


def stand_in_torchvision():
    """When torchvision is absent, a package standing in for the torchvision calls the producers'
    torch backend makes (Inkling's processor among them), put on the path before transformers is
    imported. Each keeps torchvision's arithmetic: a byte copy, a constant fill, normalisation as a
    subtraction then a division, and the byte scale; a resample it does not stand in is refused."""
    import importlib.util
    import tempfile

    if importlib.util.find_spec("torchvision") is not None:
        return
    root = Path(tempfile.mkdtemp(prefix="tvshim-"))
    package = root / "torchvision"
    (package / "transforms" / "v2").mkdir(parents=True)
    (package / "__init__.py").write_text('__version__ = "0.0+shim"\nfrom . import io, transforms\n')
    (package / "io.py").write_text(
        "def decode_image(*args, **kwargs):\n"
        "    raise NotImplementedError('decode_image: the shim decodes nothing; the script hands PIL images')\n"
        "class ImageReadMode:\n    RGB = 'RGB'\n")
    (package / "transforms" / "__init__.py").write_text(
        "from .v2.functional import InterpolationMode\nfrom . import functional, v2\n")
    (package / "transforms" / "functional.py").write_text(
        "from .v2.functional import pil_to_tensor, pad, normalize, resize, crop\n")
    (package / "transforms" / "v2" / "__init__.py").write_text("from . import functional\n")
    (package / "transforms" / "v2" / "functional.py").write_text(SHIM)
    sys.path.insert(0, str(root))


def producer_inkling(snapshot: Path):
    from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor

    config = json.loads((snapshot / "processor_config.json").read_text())["image_processor"]
    config.pop("image_processor_type", None)
    processor = Inkling2ImageProcessor(**config)
    cell = processor.size["height"]

    def run(image):
        out = processor(images=[image], return_tensors="pt")
        _, rows, columns = (int(v) for v in out["image_grid_thw"][0])
        values = out["pixel_values"].float().numpy()
        planes = values.reshape(rows, columns, cell, cell, 3).transpose(4, 0, 2, 1, 3)
        return (rows, columns), planes.reshape(3, rows * cell, columns * cell)

    return run


PRODUCERS = {
    "glm53-flash": producer_glm,
    "qwen4-fp8": producer_qwen,
    "qwen36-fp8": producer_qwen,
    "qwen38-fp8": producer_qwen,
    "qwen38-nvfp4": producer_qwen,
    "inkling2-small": producer_inkling,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dump", type=Path)
    parser.add_argument("--release", action="append", default=[],
                        help="RELEASE=SNAPSHOT, the snapshot holding its processor documents")
    args = parser.parse_args()
    stand_in_torchvision()
    index = json.loads((args.dump / "index.json").read_text())
    print("release image: grid | values differing in bf16 | largest difference | mean difference")
    for spec in args.release:
        release, snapshot = spec.split("=", 1)
        if release not in PRODUCERS:
            print(f"{release}: no producer known", file=sys.stderr)
            return 2
        run = PRODUCERS[release](Path(snapshot))
        for listed, name in index:
            if listed != release:
                continue
            image = load_source(args.dump / f"{name}.src")
            try:
                (rows, columns), producer = run(image)
            except Exception as error:  # the producer refusing an image is a listing too
                print(f"{release} {name}: the producer refused: {error}")
                continue
            grid, engine = engine_planes(args.dump, release, name, producer.shape[1:])
            if (rows, columns) != (grid["n_llm_h"], grid["n_llm_w"]):
                print(f"{release} {name}: grid producer {rows}x{columns}, engine "
                      f"{grid['n_llm_h']}x{grid['n_llm_w']}")
                continue
            ours = bf16_values(engine)
            differ = engine != bf16_bits(producer)
            delta = np.abs(ours - producer)
            print(f"{release} {name}: grid {rows}x{columns} equal | {differ.sum()} of {differ.size} "
                  f"({100 * differ.mean():.3f}%) | {delta.max():.5f} | {delta.mean():.6f}"
                  + ("" if differ.any() else " | identical"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
