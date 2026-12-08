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
# Version 1: the memory utilization

This report is the evidence the declaration check asks for when the serving side adds a field to
`sparkflash_model::numerics::NEUTRAL_FIELDS`. It covers `runtime.memory_utilization`, which joined
the list when the lanes' memory budget became the share of each node's memory the serve may keep
in use (D222: the lane budget sized to the node). The standard is section 5 of [docs/NUMERICS.md](../NUMERICS.md): a field is neutral
only if a profile may change it without recapturing a reference, and the entry has to say which
statement in the code makes that true.

### `runtime.memory_utilization`

Read once, at `size_lanes` (`crates/sparkflash-deepseek-forward/src/tp4_forward/lanes.rs`), after
setup. Each rank turns the share into the number of MiB its lanes may hold
(`utilization_budget`: the share of MemTotal, less what the node already holds outside the lanes);
the ranks exchange the figures and every rank takes the smallest (`agreed_budget`). The result is
the lanes' pool budget, the same quantity `runtime.lane_memory_mb` names by hand, and it is read
where that one is: when a step would not fit, the scheduler refuses or holds the newest sequence,
which recomputes its tokens when it resumes. No value derived from the share reaches a kernel's
arguments, a tile choice or a reduction order; it bounds how many positions the lanes hold
together.

A smaller share can therefore change when a sequence is admitted, held or resumed, and which
sequences share a step, never a row's arithmetic. That is the invariance `runtime.lane_memory_mb`
already rests on ([v1-profile-neutral-fields.md](v1-profile-neutral-fields.md)). A share no node
can back refuses the boot by name instead of serving with a different budget.

Gates:

- the batch and concurrency invariance of section 1: every rows-step row is computed as if alone
  and the sampler's noise is a function of (seed, position, id)
  (`crates/sparkflash-deepseek-forward/src/tp4_forward/batch.rs`, the module comment's step 3);
- `the_lanes_take_what_the_share_leaves_and_every_rank_the_tightest` (`lanes.rs` tests), which
  pins the budget arithmetic, the tightest-rank agreement and the refusal by name.
