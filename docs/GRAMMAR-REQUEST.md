<!-- SPDX-License-Identifier: MIT -->
# Original structured request admission — source WIP

The later source-only [prompt normalization increment](PROMPT-MESSAGES-SOURCE.md)
extracts existing syntax, Unicode, duplicate grouping, number reading and JSON
formatting into `json_document.c`, shared with prompt-message admission. Grammar
whole-body/schema-string readers use private adapters; public options, original
two-body decoded ceiling, constraint precedence and owner/loan policy stay.
This new extraction is uncompiled/unrun; earlier results below qualify their
recorded source only. All new parser/lifetime checks remain postponed.

The shared C17 `lie_grammar_request` library supplies original TensorFold v0.6.1
`engine/grammar.py` field selection, readers and required-tool refusal. The
actual collective benchmark selects it with `--grammar-fields FILE`; the model
core exposes cached compiler preflight separately from reply/matcher creation.
All new source is **uncompiled, unrun and unqualified**. Prepared CPU controls
are admission/lifetime evidence only when run; they are never original-weight
inference, a real tokenizer, GPU parity or performance evidence.

## Field selection and normalization

Selection preserves this order:

| Original field | Preserved rule |
|---|---|
| `response_format` | `json_object` or `json_schema` wins; `text` falls through; malformed non-null format refuses |
| `guided_json`, `guided_regex`, `guided_choice`, `guided_grammar` | First non-null field in original insertion order wins, even when its reader refuses |
| `structured_outputs` | Refuse unknown non-null/non-`false` fields first; select `choice`, `grammar`, `json`, `regex` in original sorted-key order; truthy `json_object` last |

JSON schema strings undergo a second counted JSON parse. Boolean `true` becomes
`{}`; `false`, null and non-object schemas refuse. Choices are nonempty arrays of
nonempty strings. Regex/EBNF are nonempty counted strings. A numeric zero is not
the Python boolean singleton `False`: it remains a given structured field.
Duplicate object keys preserve the first insertion position and last value.
Fixed stable-sort scratch avoids quadratic duplicate/unknown-key scans.

Schema/choice output retains original `json.dumps(..., ensure_ascii=False)`
separators `, ` and `: `, key order, raw valid UTF8, string/control escaping and
large integer digits without conversion to uint64/double. Negative integer zero
becomes `0`; binary64 negative zero remains `-0.0`. Escaped U+0000 is counted
through normalization and the private original backend's `std::string` ABI.
No generic embedded-NUL rejection remains on counted regex/EBNF specifications.

The recorded reference uses Python3.12.3. Ten official CPython files/licenses
are independently retained at commit
`f6650f9ad73359051f3e558c2431a109bc016664`; `source.json` records their exact URLs,
byte lengths and SHA256. Unchanged whole `Python/dtoa.c` supplies binary64 parse
and shortest digits; unchanged `Python/pystrtod.c` shortest formatting definitions
are materialized in `src/json_float_pinned.c`. Original `_json.c` handling of
NaN/Infinity precedes float repr. Private first-party headers bind allocation and
state to a finite C17 request owner, without a Python interpreter. These are
CPU JSON admission numbers, never CPU model forward or CPU logits arithmetic.

The materializer verifies every original file and records the unchanged slice
SHA256 `f39a7cb5957fbe7fba26459994954c78e2d61fe5df43922a335718ec300ef992`.
Source identity is not runtime numerical qualification. No model payload,
heavyweight model hash, SDK initialization, build, conversion or GPU is involved.

## ABI, lifetime and finite scope

ABI1 uses version/size-checked options and an immutable normalized spec owner.
Counted body loans end at parse return; output spec loans last until close.
Creator-thread checks apply to get/snapshot/hold/release/close; held loans refuse
close. Failure leaves the output NULL. Pointer spans and aliased output/close
targets are checked before mutation. No new queue, event, inference worker,
thread pool, scheduler or HTTP-owned model feature is introduced.

The admitted arena covers owner, original numerical state, AST, two stable-sort
buffers, counted decoded strings, normalized output and number scratch. Original
dtoa pool/free-list/powers-of-five operations are unchanged. Its actual malloc
ledger has a separate finite ceiling, including tracking headers; all retained
numerical blocks are freed at admission completion. libc allocator overhead is
not reported as an exact count. Floating expressions require IEEE754 binary64
with no excess precision and round-to-nearest, ties-to-even; unsupported modes
refuse instead of tuning the host or silently selecting libc conversion.

Body/node/depth/text/number ceilings explicitly refuse excess. Current ABI caps
depth at256 and number literal bytes at4300; it preserves integer digits within
those admitted limits. Lone surrogates refuse at the counted valid-UTF8 boundary.
Malformed-input diagnostics are bounded US English; the invalid
`response_format.type` diagnostic omits Python's arbitrary-value repr suffix.
No complete equivalence for those excluded encodings, larger inputs or unbounded
Python diagnostic text is claimed.

## Concrete client and model preflight

`--grammar-fields FILE` accepts the original JSON request fields; it is mutually
exclusive with typed `--grammar-kind`/`--grammar-spec`. A selected constraint
requires the exact original `--grammar-tokenizer-info FILE` artifact. A plain
request selects no grammar and constructs no compiler. The existing optional
XGrammar build selection still gates the benchmark grammar mode explicitly.

After normalization, truthy tools beside original required/named-function
`tool_choice` refuse. Original string strip/case behavior is retained, including
Unicode whitespace and dict `type or mode` precedence. Configured model
preflight calls the same original compile/cache operation, with no matcher or
mask. Reply creation reuses that compiler/cache and constructs its own matcher.
Original ordered stop IDs and vocabulary remain checked against the model.
Compiler preflight remains a core API reusable by future HTTP/chat/eval clients.

The additive `grammar_request` JSONL event reports wire selection, present
constraint, source field, parsed nodes, normalized bytes, client arena bytes and
actual original numerical scratch high-water mark. Client metadata is separate
from collective grammar/compiler/mask resources and GPU timings. Previously
recorded grammar counters/checked reactive frontiers remain unchanged.

## Remaining acceptance

Finish remaining original configuration/single-engine execution branches before
one grouped compilation, focused CTest and ASan/UBSan lifetime/parser/metrics
campaign. Then verify installed original SDK/XGrammar/tokenizer identities,
construct original artifacts under fresh coordinated admission, run full
original-weight state/logit/token/grammar/failure parity, and repeat matched
original/native performance. Terminal Bench remains last. Historical GPU
measurements do not qualify this source or demonstrate a new speedup.

## Original numerical notice

CPython's full license is retained at
`third_party/cpython-f6650f9ad7-json-float/LICENSE`. Original dtoa.c requires the
following entire notice in supporting documentation as well as software copies:

> The author of this software is David M. Gay.
>
> Copyright (c) 1991, 2000, 2001 by Lucent Technologies.
>
> Permission to use, copy, modify, and distribute this software for any
> purpose without fee is hereby granted, provided that this entire notice
> is included in all copies of any software which is or includes a copy
> or modification of this software and in all copies of the supporting
> documentation for such software.
>
> THIS SOFTWARE IS BEING PROVIDED "AS IS", WITHOUT ANY EXPRESS OR IMPLIED
> WARRANTY. IN PARTICULAR, NEITHER THE AUTHOR NOR LUCENT MAKES ANY
> REPRESENTATION OR WARRANTY OF ANY KIND CONCERNING THE MERCHANTABILITY
> OF THIS SOFTWARE OR ITS FITNESS FOR ANY PARTICULAR PURPOSE.
