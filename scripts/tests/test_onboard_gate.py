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

"""The onboarding gate's flag contract."""

import os
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = os.path.join(ROOT, "scripts", "onboard-gate.sh")


class OnboardGateTest(unittest.TestCase):
    def run_gate(self, *args):
        return subprocess.run(
            ["bash", SCRIPT, *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )

    def test_help_prints_the_comment_block_only(self):
        done = self.run_gate("--help")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("first-reference gate", done.stdout)
        self.assertNotIn("set -euo pipefail", done.stdout)

    def test_url_and_port_must_name_one_server(self):
        done = self.run_gate(
            "Dory", "--dry-run",
            "--url", "http://127.0.0.1:9000",
            "--port", "9100",
        )
        self.assertEqual(done.returncode, 2, done.stdout)
        self.assertIn("different servers", done.stderr)

    def test_a_non_loopback_url_is_refused(self):
        done = self.run_gate("Dory", "--dry-run", "--url", "http://192.0.2.1:8000")
        self.assertEqual(done.returncode, 2, done.stdout)
        self.assertIn("not loopback", done.stderr)

    def test_a_named_fixture_that_is_missing_is_refused(self):
        with tempfile.TemporaryDirectory() as scratch:
            missing = os.path.join(scratch, "not-written-yet")
            done = self.run_gate("dense", "--dry-run", "--fixture", missing)
        self.assertEqual(done.returncode, 2, done.stdout)
        self.assertIn("is not a directory", done.stderr)
        self.assertNotIn("dense-synthetic-checkpoint", done.stdout)

    def test_the_dory_refusal_names_the_step_that_does_not_exist(self):
        done = self.run_gate("Dory", "--dry-run")
        self.assertEqual(done.returncode, 2, done.stdout)
        self.assertIn("no generated conformance checks yet", done.stderr)
        self.assertNotIn("nothing to gate", done.stderr)
        self.assertIn("scripts/numerics.py capture", done.stderr)

    def test_an_unknown_arm_names_the_crate_flag(self):
        done = self.run_gate("no-such-arm", "--dry-run")
        self.assertEqual(done.returncode, 2, done.stdout)
        self.assertIn("pass --crate", done.stderr)

    def test_a_url_without_a_port_is_refused(self):
        done = self.run_gate("Dory", "--dry-run", "--url", "http://127.0.0.1")
        self.assertEqual(done.returncode, 2, done.stdout)
        self.assertIn("explicit port", done.stderr)


if __name__ == "__main__":
    unittest.main()
