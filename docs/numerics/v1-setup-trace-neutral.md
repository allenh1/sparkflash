# The setup-trace switch cannot move a token

`diagnostics.setup_trace` joins `sparkflash_model::numerics::NEUTRAL_FIELDS` with this change. It
replaces the direct `SPARKFLASH_SETUP_TRACE` environment read the forward used to make in
`crates/sparkflash-deepseek-forward/src/tp4_forward.rs` (`setup_trace_on`), so the switch is a typed
profile field with an `ENV_OVERRIDES` alias (`crates/sparkflash-model/src/profile.rs`) instead of a
point-of-use environment lookup.

## Why it is neutral

`setup_trace_on` has one reader: the setup milestone printer that writes progress lines to stderr
while a wide second shape opens. It selects no launch, sizes no buffer, changes no allocation, and
no kernel reads it. Turning it on adds `eprintln!` calls between phases; turning it off removes
them. The lines carry phase names and elapsed milliseconds, never tensor values.

## The gate that holds it

* `sparkflash_model::numerics::tests::every_profile_override_is_classified_once` pins the field in
  exactly one of `ARITHMETIC_FIELDS` and `NEUTRAL_FIELDS`, so a later edit cannot move it into the
  arithmetic list silently.
* `sparkflash_model::profile`'s override tables pin the `SPARKFLASH_SETUP_TRACE` alias to this
  field, so the environment name cannot drift to another setting.

No reference under `numerics/` needs recapturing for either position of the switch.