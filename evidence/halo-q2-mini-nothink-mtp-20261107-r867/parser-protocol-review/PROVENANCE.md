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
