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

"""Write the producer's goldens for Inkling's device tower (the `inkling_vision_golden` example).

Usage, in an environment with transformers, torch (CUDA), numpy and Pillow:

    python3 -P -s scripts/inkling-vision-golden.py SNAPSHOT OUT NAME=IMAGE...

For each image the release's own image processor (`processor_config.json`) cuts the pixel values
and transformers' `Inkling2VisionModel`, built from the snapshot's `vision_config` and loaded
from its `model.visual.` tensors under transformers' own renames, encodes them twice: in bf16 as
the release runs (`<name>.rows.bin`) and in f32 (`<name>.rows32.bin`). `<name>.canvas.bin` is the
image's RGB rows, the canvas the engine plans for an opaque image (a 40-pixel cell pads, never
resizes), and `<name>.json` its sides and cell grid.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

# transformers' renames from the release's names (conversion_mapping.py, "inkling2").
RENAMES = [
    (r"^model\.visual\.backbone\.embeddings\.position_embedding$", "embeddings.position_embedding.weight"),
    (r"^model\.visual\.backbone\.embeddings\.", "embeddings."),
    (r"^model\.visual\.backbone\.ln_pre\.", "pre_layernorm."),
    (r"^model\.visual\.backbone\.layers\.", "layers."),
    (r"^model\.visual\.proj_in\.", "merger.linear_1."),
    (r"^model\.visual\.proj_out\.", "merger.linear_2."),
    (r"^(layers\.\d+)\.ln_1\.", r"\1.layernorm_before."),
    (r"^(layers\.\d+)\.ln_2\.", r"\1.layernorm_after."),
    (r"^(layers\.\d+)\.mlp\.c_fc\.", r"\1.mlp.fc1."),
    (r"^(layers\.\d+)\.mlp\.c_proj\.", r"\1.mlp.fc2."),
    (r"^(layers\.\d+)\.ls_1\.gamma$", r"\1.lambda_1"),
    (r"^(layers\.\d+)\.ls_2\.gamma$", r"\1.lambda_2"),
]


def rename(name: str) -> str:
    for pattern, target in RENAMES:
        name = re.sub(pattern, target, name)
    return name


def stand_in_torchvision():
    """image-producer-diff.py's stand-in, when the environment has no torchvision."""
    path = Path(__file__).with_name("image-producer-diff.py")
    spec = importlib.util.spec_from_file_location("image_producer_diff", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.stand_in_torchvision()


def main() -> int:
    if len(sys.argv) < 4:
        print(__doc__, file=sys.stderr)
        return 2
    snapshot, out = Path(sys.argv[1]), Path(sys.argv[2])
    images = [spec.split("=", 1) for spec in sys.argv[3:]]
    out.mkdir(parents=True, exist_ok=True)
    stand_in_torchvision()

    import torch
    from PIL import Image
    from safetensors import safe_open
    from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
    from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor
    from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel

    config = json.loads((snapshot / "config.json").read_text())
    vision = dict(config["vision_config"])
    vision["text_hidden_size"] = config["text_config"]["hidden_size"]
    model_config = Inkling2VisionConfig(**vision)
    model_config._attn_implementation = "eager"
    processor_config = json.loads((snapshot / "processor_config.json").read_text())["image_processor"]
    processor_config.pop("image_processor_type", None)
    processor = Inkling2ImageProcessor(**processor_config)

    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    names = [name for name in index if name.startswith("model.visual.")]
    state = {}
    for shard in sorted({index[name] for name in names}):
        with safe_open(str(snapshot / shard), framework="pt") as handle:
            for name in names:
                if index[name] == shard:
                    state[rename(name)] = handle.get_tensor(name)
    model = Inkling2VisionModel(model_config)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [name for name in missing if "rotary" not in name]
    if missing or unexpected:
        print(f"missing {missing}, unexpected {unexpected}", file=sys.stderr)
        return 1
    model = model.to("cuda").eval()

    for name, path in images:
        image = Image.open(path)
        image.load()
        canvas = np.asarray(image.convert("RGB"), dtype=np.uint8)
        batch = processor(images=[image], return_tensors="pt")
        _, cells_h, cells_w = (int(v) for v in batch["image_grid_thw"][0])
        rows = {}
        for dtype in (torch.bfloat16, torch.float32):
            model.to(dtype)
            with torch.no_grad():
                output = model(pixel_values=batch["pixel_values"].to("cuda", dtype),
                               image_grid_thw=batch["image_grid_thw"])
            rows[dtype] = output.pooler_output.float().cpu().numpy()
        bf16 = torch.from_numpy(rows[torch.bfloat16]).to(torch.bfloat16).view(torch.int16).numpy()
        (out / f"{name}.rows.bin").write_bytes(bf16.astype("<i2").tobytes())
        (out / f"{name}.rows32.bin").write_bytes(rows[torch.float32].astype("<f4").tobytes())
        (out / f"{name}.canvas.bin").write_bytes(canvas.tobytes())
        height, width = canvas.shape[:2]
        (out / f"{name}.json").write_text(json.dumps(
            {"height": height, "width": width, "cells_h": cells_h, "cells_w": cells_w}))
        print(f"{name}: {width} x {height}, {cells_h} x {cells_w} cells, rows {rows[torch.float32].shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
