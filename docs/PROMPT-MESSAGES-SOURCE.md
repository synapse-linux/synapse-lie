<!-- SPDX-License-Identifier: MIT -->
# Shared original prompt-message normalization — source only

Following `195f6eb6`, the shared C17 core gains `lie_prompt_messages` and the
private `jp_tree` reader/serializer extracted from `grammar_request.c`.
This translates complete `server/messages.py` normalization and late-system
probe bodies from TensorFold v0.6.1 commit
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`. Existing numerical JSON parsing,
duplicate-key resolution and serialization serve both grammar and prompt input.
No configure/build/preparation/test/sanitizer/SDK/GPU/model/remote-host execution
ran. All checks remain postponed by the owner. These bodies are uncompiled and
not selected by the actual tokenizer/template/serial/HTTP model path.

## Original operations and source binding

| Original operation | Native source |
| --- | --- |
| `validate_modalities` truthy media and `None/["text"]` acceptance | Explicit request-body input mode uses shared JSON truth and exact modality array shape |
| `normalize_messages` nonempty list/objects/roles | Same ordered semantic guards, without an HTTP parser dependency |
| Missing/null content | Counted empty string |
| Text content parts | Validate all parts then concatenate without separators |
| Optional visual user parts | Same original visual/type/text checks, retain immutable parts; no media loading/encoding/inference |
| Leading system/developer instructions | Preserve first instruction metadata, override role to system and join all contents with two newlines |
| Later instructions | Retain conversation order and use the supplied actual-template probe role |
| Caller-preserving dictionary copies | Native immutable input tree plus owned shallow projections of effective fields; arbitrary message metadata stays |
| `_normalize_tool_call_arguments` | Run after leading merge/role/content normalization, on all surviving messages as the original body does |
| String arguments decoded as a dictionary | Parse with the shared counted JSON reader, copy function/call metadata and replace only arguments |
| Invalid JSON or valid non-dictionary arguments | Preserve the original string, retire the private parse tail |
| Falsy `tool_calls` | Preserve unchanged |
| String/object `tool_calls` | Preserve unchanged, matching original character/key iteration with no dictionary call |
| Truthy non-iterable `tool_calls` | Refuse native input; do not silently invent calls |
| `late_system_role` | Exact five-message sentinel probe, generation prompt false; rendered sentinel selects system, absence/render refusal selects user |

Normalization retains a native value graph that the future C template consumer
can borrow directly. No serialization/reparse phase is inserted into that
original structured rendering flow. JSON export is separately optional: get
materializes it with shared original grammar separators/number representations;
a zero output ceiling disables export and reserves no JSON output storage.
This export is not a rendered prompt or the Jinja `tojson` filter.
A separate native graph preserves values rather than Python object
identity, which does not survive original JSON transport. No guessed model
template, separator, late-system role or tokenizer is substituted.

## Shared JSON extraction

`json_document.c` now owns counted Unicode decoding, JSON lexical/numeric rules,
stable duplicate-key grouping, first key position with last value, truth/member
readers and JSON formatting. Grammar request readers use thin private adapters
for whole input and embedded schema-string parsing. Original request constraint
precedence, required-tool refusal, raw string formatting and public grammar
options/lifetime remain. Original grammar decoded capacity remains two times
its body ceiling; prompt construction supplies a separate admitted decoded
ceiling for transformed strings and embedded argument dictionaries.

Original CPython C binary64 parsing/shortest representation is reused without
an interpreter. Integer digits are retained within explicit admitted limits;
negative integer zero serializes as zero. Escaped NUL and Unicode scalar pairs
stay counted. Lone surrogates remain explicitly unsupported, as in the existing
native grammar ABI. Resource/unsupported refusals during argument parsing abort
admission; they are not misreported as malformed JSON with an unchanged string.
These native boundaries still require corpus and installed frontend acceptance.

## Ownership and reactive core

One admitted arena owns raw input, native values, stable sort scratch, instruction
indices, decoded/transformed strings, optional JSON output and numerical metadata.
Original-number temporary allocation has its separately bounded scratch budget,
is retired before publication and reports its peak. Options independently bound
nodes, depth, body, decoded/output/number bytes and total metadata. No truncation
or hidden growth occurs. Failure frees the private arena and leaves output NULL.

Input loans end at create return; the native graph and requested JSON export
stay immutable through close. JSON export state/count publishes only after a
complete successful write; a refused export leaves graph/view availability
unchanged. Creator owns create/get/document/snapshot/close and retires every borrower before
release. The probe callback lends rendered text through the complete synchronous
probe call. It receives no GPU/model/HTTP authority. Model State/KV cache, PP/TG
timing, workers, queues and reactive credit/publication policy stay unchanged.
Core-only source binding uses C17 plus existing C numerical/pthread components,
without JSON-C, Python/Rust runtime, HTTP or CUDA dependencies. TensorFold-derived
`prompt_messages.c` retains MIT AND Apache-2.0 and capsule LICENSE/NOTICE.

## Remaining work

Actual checkpoint/template selection, native Jinja rendering and prompt encoding,
probe/normalizer client selection, original text streaming/stop consumers and
complete reply serialization remain. Existing HTTP message admission is not
silently switched to an unqualified or guessed template role. This increment
does not implement MTP/vision forward or close their separate-fork integration.

Focused parser/alias/budget/lifetime HOST/ASan/UBSan, original normalization and
tool/Unicode/duplicate-number corpora, actual model State/token/logit parity and
repeated matched PP/TG performance remain deferred until functional integration.

[Derivation and source identities](../third_party/tensorfold-prompt-messages-source-audit.json).
[Full conversion checklist](ALGORITHM-PARITY.md).
