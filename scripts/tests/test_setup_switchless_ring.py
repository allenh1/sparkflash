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

"""Tests for the read-only switchless ring setup helper."""

from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parent.parent / "setup-switchless-ring.sh"


def run_script(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        check=False,
        capture_output=True,
        text=True,
        env=env if env is not None else dict(os.environ),
    )


class PrintTests(unittest.TestCase):
    def test_print_emits_netplan_and_sysctl_for_four_ranks(self) -> None:
        result = run_script("print", env={"SPARK_NODES": "n0 n1 n2 n3"})
        self.assertEqual(result.returncode, 0, result.stderr)
        for rank in range(4):
            self.assertIn(f"# === Rank {rank} (n{rank}) ===", result.stdout)
        self.assertEqual(result.stdout.count("# /etc/netplan/60-sparkflash-ring.yaml"), 4)
        self.assertEqual(result.stdout.count("# /etc/sysctl.d/60-sparkflash-ring.conf"), 4)
        # Rank 0's f0 cable goes back to rank 3 (cable 4); its f1 cable goes to rank 1 (cable 1).
        self.assertIn("addresses: [10.200.4.2/24]", result.stdout)
        self.assertIn("addresses: [10.200.4.12/24]", result.stdout)
        self.assertIn("addresses: [10.200.1.1/24]", result.stdout)
        self.assertIn("addresses: [10.200.1.11/24]", result.stdout)

    def test_wrong_node_count_is_refused(self) -> None:
        result = run_script("print", env={"SPARK_NODES": "n0 n1 n2"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must name exactly 4 nodes", result.stderr)

    def test_unknown_mode_is_refused(self) -> None:
        result = run_script("apply", env={"SPARK_NODES": "n0 n1 n2 n3"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unknown mode", result.stderr)


if __name__ == "__main__":
    unittest.main()
