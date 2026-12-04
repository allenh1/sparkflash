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

"""The launch trace's test-target contract."""

import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = os.path.join(ROOT, "scripts", "launch-trace.sh")


class LaunchTraceTest(unittest.TestCase):
    def test_the_record_command_runs_every_test_target(self):
        # An emitted family writes its generated checks in tests/conformance.rs, which a --lib
        # run never builds: the trace would then hold no launch and the crate would be refused
        # for recording nothing rather than for tracing nothing.
        with open(SCRIPT, encoding="utf-8") as handle:
            text = handle.read()
        self.assertIn(
            "cargo test -q -p \"$crate\" --tests bits_equal_the_record", text
        )
        self.assertNotIn("--lib bits_equal_the_record", text)
        self.assertIn("--include-ignored", text)

    def test_a_failed_record_test_fails_the_trace(self):
        # A record test can issue launches and still fail; comparing them and exiting 0 would
        # report a trace as equal while the bits the test records moved.
        with open(SCRIPT, encoding="utf-8") as handle:
            text = handle.read()
        self.assertIn("tested=$?", text)
        self.assertIn("the record test failed", text)


if __name__ == "__main__":
    unittest.main()
