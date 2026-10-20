<!-- SPDX-License-Identifier: MIT -->

# Native benchmark corpus

`promessi_sposi.txt` is Alessandro Manzoni's *I promessi sposi*, independently
retrieved from the official antirez/ds4 `speed-bench` corpus at commit
`0aaea5a238fb41a35106a551e73c8409dfb751ac`. Its SHA-256 is
`f53e0d80cb2d4492d24ebd63c7000c397b16ae70f9bf09b3763e5d8323ec209f`,
identical to the corpus observed in the owner's DS4 qualification on .157.
See `config/bench-promessi-sposi.json` for the exact source URL and size.

The novel is third-party public-domain text, not first-party MIT source.
Original bytes are preserved, without normalization, padding or rewriting.
The native benchmark tokenizes the raw text and slices exact token prefixes;
it does not apply a chat template, estimate words per token or repeat the
corpus when it is too short. Tokenizer IDs, source hash and actual counts are
recorded separately from inference timings. Token counts depend on the model.

## Literal single-prompt catalog

`prompts.yaml` and its provenance/licenses are the byte-identical catalog from
`feature/develop-features@c3628496`. The thirteen keys include the fully
materialized Gufo `mixed` and `repetitive` recipes (seed100000,2048-word budget),
published individual requests, and `repeat_red_10`, which is a documented
instruction rather than a recovered HTTP payload. Each value is literal raw
text; there is no runtime expansion, padding or executable YAML. The complete
catalog has mixed third-party licenses; see `prompts.provenance.json` and
`licenses/`. Do not relabel all entries as first-party MIT.

The shared-core bench accepts `--prompt-type KEY` and an optional
`--prompt-catalog FILE`. This source slice does not import the other branch's
per-job telemetry or its pending SSD-streaming implementation. No original-model
quality or official-Gufo benchmark equivalence follows from catalog selection.
