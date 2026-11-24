<!-- SPDX-License-Identifier: MIT -->
# Original Harbor parser reference

`terminus_json_plain_parser.py` is an unmodified research snapshot from the
installed Harbor0.20.0package used by the original Mini. It remains licensed
Apache-2.0;see the exact copied `license-LICENSE`. It is not first-party MIT
code or a new LIE runtime dependency. No original Harbor file is changed.

`source-intake.json` records the source path, original package identity, SHA256,
size and verification against the installed wheel RECORD. The file is first
read and inspected before the CPU-only replay. It imports only Python standard
library JSON/regex/dataclasses/types;its parser returns command strings as data.
The review never executes generated commands.

`review-terminal.py` is first-party MIT diagnostic code. It checks the exact
frozen Mini/boot, source and finished receipt/trajectory hashes, replays the
original parser and exports fixed category counts only. No prompt, command,
response or feedback text is exported. Three synthetic parser checks precede
the saved-response replay. `category-replay.json` retains actual exit0 and the
reader hash. No model/GPU call, install, benchmark mutation or new window occurs.

This source reference/classification is separate from qualified model numerics,
performance and final Mini collection. A parser error class does not identify
whether model state, MTP, cache, sampling or another engine path caused it.

The later `original-harbor-error-step-source-20261107T143613925878Z.json`
contains only original Harbor source lines1307–1391 from
`agents/terminus_2/terminus_2.py`, SHA256
`c6b72b8c6289809b2ff3a3009b8f118fa1edb1da205f48d0b56c6938a49cb12f`.
The full source hash matches the frozen plan. These excerpts retain the original
Apache-2.0 license, covered by `license-LICENSE`; they are not first-party MIT.
The bounded first-party source reader is retained as exact bytes separately.
No original Harbor file is edited or installed.

`review-response-shapes.py` and `review-response-token-metadata.py` are
first-party MIT read-only diagnostics. They bind the same finished receipt and
trajectory hashes as the original replay. Seven fixed shape controls precede
the inspection. Output contains sizes, token counts and fixed protocol-tag
categories only. Source excerpts contain public implementation code, never
task interactions. No response/command/feedback content is exported.
The token reader retains the exact validated prefix of the shape reader.
`response-shapes-projection.json` binds both observations and the source excerpt;
it explicitly leaves HTTP byte equivalence, finish reason and causal origin
unverified. These diagnostics do not change the server, model or benchmark.
