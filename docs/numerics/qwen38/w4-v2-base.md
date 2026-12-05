<!--
Copyright (c) 2026 Hunter L. Allen

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->
# Qwen3.8-Flash-Next NVFP4, world 4, numerics version 2: the base engine

**Registry state: registered, uncaptured** (2026-12-05). Version 1 at world 4 (the crate's TP
driver, `references/qwen38-tp4-sm121a.json`, `007e7046…`) is retired with "the crate's TP driver is
retired; version 2 serves the release on the base engine". The crate's world-1 host driver
(version 3) and world-2 TP driver (version 1) are retired with their references kept: the release
serves only as the base's four-rank group now (doc 11 C1c).

## What moves the bits

* The base move (milestone 5, doc 09): the release's own arithmetic on the base's bodies, the
  low-rank mix on the bulk tiles (D144), the widened residual's prompt chunks split by rows over
  the ranks (D151) and 8192-row prompt chunks (D152, the owner's). Drift against version 1 was
  accepted at 97.43% top-1 (D149, the owner's).
* After D149 was measured, D169 moved the base's bits again, so this version is captured fresh on
  the base rather than carried from the milestone 5 measurement.

## Capture

Captured at temperature 0 on a freshly booted group, cold prefill (`SPARKFLASH_PREFIX_CACHE=0`, a
neutral field), at the shipped profile. The capture, its check and the teacher-forced comparison
against version 1's world-4 reference are recorded below when the cluster window runs.
