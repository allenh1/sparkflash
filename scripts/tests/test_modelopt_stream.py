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

"""Unit tests for scripts/modelopt_stream.py: NVFP4 codes, the activation recipe, the loop.

Needs torch (the producer venv); skipped without it. No checkpoint, no GPU. Run with:

    python3 -m unittest discover -s scripts/tests -p 'test_modelopt_stream.py'
"""

import sys
import unittest
from pathlib import Path

try:
    import torch
except ImportError:  # pragma: no cover - the Mac has no torch
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@unittest.skipIf(torch is None, "needs torch")
class ModelOptStreamTests(unittest.TestCase):
    def setUp(self):
        import modelopt_stream

        self.m = modelopt_stream

    def test_the_low_nibble_is_the_even_column(self):
        codes = torch.tensor([[0x21, 0xF7]], dtype=torch.uint8)
        self.assertEqual(self.m.unpack_e2m1(codes).tolist(), [[0.5, 1.0, 6.0, -6.0]])

    def test_a_weight_is_code_times_group_scale_times_tensor_scale(self):
        codes = torch.full((1, 16), 0x22, dtype=torch.uint8)  # 32 columns of 1.0
        scale = torch.tensor([[2.0, 0.5]]).to(torch.float8_e4m3fn)
        weight = self.m.dequant_nvfp4_weight(codes, scale, torch.tensor(3.0))
        self.assertEqual(weight[0, :16].tolist(), [6.0] * 16)
        self.assertEqual(weight[0, 16:].tolist(), [1.5] * 16)

    def test_rounding_takes_ties_to_the_even_code_and_saturates(self):
        x = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0, -0.75, 0.3, 2.6])
        self.assertEqual(
            self.m.round_to_e2m1(x).tolist(), [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, -1.0, 0.5, 3.0]
        )

    def test_the_recipe_keeps_grid_values_and_zero_blocks(self):
        # input_scale 1/6: a block whose amax is 6 takes block scale 6 / (6 * 1/6) = 6, a step of 1.
        input_scale = torch.tensor(1.0 / 6.0)
        grid = torch.tensor([[6.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.5, 0.0] * 2])
        zero = torch.zeros(1, 16)
        out, saturated = self.m.fake_quant_nvfp4_activation(torch.cat([grid, zero], dim=1), input_scale)
        self.assertEqual(saturated, 0)
        torch.testing.assert_close(out[:, :16], grid, rtol=0, atol=1e-6)
        self.assertEqual(out[:, 16:].abs().sum().item(), 0.0)

    def test_a_block_past_the_calibrated_range_is_counted(self):
        out, saturated = self.m.fake_quant_nvfp4_activation(torch.full((1, 16), 1e6), torch.tensor(1e-3))
        self.assertEqual(saturated, 1)
        self.assertTrue(torch.isfinite(out).all())

    def test_the_streamed_loop_is_the_producers_loop_at_w4a16(self):
        torch.manual_seed(0)
        experts, hidden, inter, tokens, top = 4, 32, 16, 5, 2
        # Small integers: exact in BF16 and in f32, so the two GEMM types agree bit for bit.
        gate_up = torch.randint(-2, 3, (experts, 2 * inter, hidden)).float()
        down = torch.randint(-2, 3, (experts, hidden, inter)).float()
        x = torch.randint(-2, 3, (tokens, hidden)).to(torch.bfloat16)
        index = torch.tensor([[0, 2], [1, 2], [3, 0], [2, 1], [0, 3]])
        weights = torch.full((tokens, top), 0.5, dtype=torch.bfloat16)
        act = torch.nn.functional.silu

        def load(e):
            ones = torch.tensor(1.0)
            return {"gate": (gate_up[e, :inter], ones), "up": (gate_up[e, inter:], ones), "down": (down[e], ones)}

        counters = self.m.Counters()
        streamed = self.m.StreamedExperts(experts, act, load, "w4a16", counters)(x, index, weights)

        reference = torch.zeros_like(x)
        for e in range(experts):
            tok, pos = torch.where(index == e)
            if len(tok) == 0:
                continue
            g, u = torch.nn.functional.linear(x[tok], gate_up[e].to(torch.bfloat16)).chunk(2, dim=-1)
            h = torch.nn.functional.linear(act(g) * u, down[e].to(torch.bfloat16))
            reference.index_add_(0, tok, h * weights[tok, pos, None])
        self.assertTrue(torch.equal(streamed, reference))
        self.assertEqual(counters.expert_reads, experts)

    def test_an_unknown_mode_is_refused_by_name(self):
        with self.assertRaisesRegex(self.m.StreamError, "w4a4"):
            self.m.StreamedExperts(1, None, None, "w4a8", self.m.Counters())

    def test_ngram_rows_cross_shards_and_scale_once(self):
        first = torch.tensor([[1.0, 2.0], [3.0, 4.0]]).to(torch.float8_e4m3fn)
        second = torch.tensor([[5.0, 6.0]]).to(torch.float8_e4m3fn)
        shards = [(2, lambda i: first[i : i + 1]), (1, lambda i: second[i : i + 1])]
        table = self.m.ShardedNgramEmbedding(shards, torch.tensor(0.5), 3, 2, self.m.Counters())
        out = table(torch.tensor([[2, 0]]))
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertEqual(out.float().tolist(), [[[2.5, 3.0], [0.5, 1.0]]])
        self.assertTrue(table.weight.is_meta)


if __name__ == "__main__":
    unittest.main()
