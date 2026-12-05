# DeepSeek-V4.1-Flash-1017 encoding

`encoding.py`, `test_encoding.py` and `tests/` are the `encoding/` directory of
the DeepSeek-V4.1-Flash-1017 release, copied unchanged (MIT, Copyright (c)
DeepSeek; see `NOTICE` section 6). `../encoding/` holds the first V4.1 release's
encoder. The server picks between them by the sha256 of the
`encoding/encoding.py` a checkpoint ships (`Release` in
`crates/sparkflash-model-deepseek-v41/src/encoding/release.rs`).

What 1017 changes from the first release:

1. **Effort table.** `"low"` -> 50, `"high"` -> 75, `"max"` -> 100; there is no
   `"xhigh"`. A request that names no effort gets 75 (the first release: 25, 50,
   75 for xhigh, 100, default 50).
2. **Tool namespaces.** A tool may carry a `namespace` (a string, or
   `{name, description}` whose description prefixes the function's), and a name
   renders as `namespace::name`. A name with two `::` separators, or a call whose
   namespace disagrees with its name's, is refused.
3. **Tool results continue the turn.** A user message holding only tool results
   does not start a new turn, so the turn's reasoning is kept through an agent
   loop even when no tools are offered.
4. **Content blocks.** A tool message's `content_blocks` stand in for content that
   is not a string, and a user message's content list is kept as its blocks.
5. **Order of checks.** Image placeholders are validated before messages merge,
   and the merge and sort run before images are processed.

`proof/prompt/deepseek-encoder/v41-1017.json` holds prompts this encoder builds
(`scripts/deepseek-encoder-fixtures.py`); `crates/sparkflash-api/tests/deepseek_releases.rs`
checks the server builds the same ids.
