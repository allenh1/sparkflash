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
    def run_gate(self, *args, env=None):
        merged = dict(os.environ)
        merged.update(env or {})
        return subprocess.run(
            ["bash", SCRIPT, *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            env=merged,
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
            done = self.run_gate(
                "dense", "--dry-run", "--fixture", missing, "--crate", "sparkflash-model-dense"
            )
        self.assertEqual(done.returncode, 2, done.stdout)
        self.assertIn("is not a directory", done.stderr)
        self.assertNotIn("dense-synthetic-checkpoint", done.stdout)

    def test_a_dry_run_names_the_crate_the_arm_states_and_runs_nothing(self):
        # The gate reads an arm's conformance crate from the registration; --crate names one for an
        # arm the registration does not carry yet. A dry run prints the commands and starts nothing.
        done = self.run_gate(
            "Dory", "--dry-run",
            "--crate", "sparkflash-model-dory",
            "--model", "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16",
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("sparkflash-model-dory", done.stdout)
        self.assertIn("scripts/numerics.py capture", done.stdout)

    def test_the_conformance_command_runs_every_test_target(self):
        # An emitted crate writes its generated checks in tests/conformance.rs, which a --lib run
        # never builds; the gate would then report "produced no check result" for a crate the
        # generated checks do hold.
        done = self.run_gate(
            "runtime", "--dry-run", env={"SPARKFLASH_BIN": os.path.join(ROOT, "no-binary-here")}
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("cargo test -p sparkflash-runtime --tests", done.stdout)
        self.assertNotIn("--lib", done.stdout)

    def test_an_unknown_arm_names_the_crate_flag(self):
        # With no binary the gate cannot read the registration, and it says how to proceed.
        done = self.run_gate(
            "no-such-arm", "--dry-run", env={"SPARKFLASH_BIN": os.path.join(ROOT, "no-binary-here")}
        )
        self.assertEqual(done.returncode, 2, done.stdout)
        self.assertIn("pass --crate", done.stderr)

    def test_a_named_crate_does_not_need_a_model(self):
        # --crate names an arm the registration does not carry yet; a binary that answers for
        # other arms must not send the operator back for --model.
        with tempfile.TemporaryDirectory() as scratch:
            binary = os.path.join(scratch, "sparkflash")
            with open(binary, "w", encoding="utf-8") as handle:
                handle.write(
                    "#!/bin/sh\n"
                    "case \"$1 $2\" in\n"
                    "  'arms --list') echo '| id | arm | model |'; "
                    "echo '| 1 | other | org/other |' ;;\n"
                    "  'arms --crate') exit 1 ;;\n"
                    "esac\n"
                    "exit 0\n"
                )
            os.chmod(binary, 0o755)
            done = self.run_gate(
                "acme",
                "--dry-run",
                "--crate",
                "sparkflash-model-acme",
                env={"SPARKFLASH_BIN": binary},
            )
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("sparkflash-model-acme", done.stdout)

    def test_a_url_without_a_port_is_refused(self):
        done = self.run_gate("Dory", "--dry-run", "--url", "http://127.0.0.1")
        self.assertEqual(done.returncode, 2, done.stdout)
        self.assertIn("explicit port", done.stderr)


if __name__ == "__main__":
    unittest.main()
