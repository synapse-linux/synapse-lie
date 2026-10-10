<!-- SPDX-License-Identifier: MIT -->
# Shared native ByteLevel output decoding

Following `c27ed22b`, the shared C17 core gains `lie_tokenizer_decoder` for
actual BPE/ByteLevel `tokenizer.json` output vocabulary. It has source bodies
and a core library binding; no client yet selects it. Rendering, prompt
encoding and original-model HTTP integration remain incomplete. All builds,
preparation, tests, sanitizers, SDK/GPU/model and remote-host execution remain
postponed. Only source/Git metadata and official upstream reference text were
read or fetched; no dependency was installed.

## Original operations

TensorFold v0.6.1 server uses Tokenizers0.23.1 and calls decoder with special
token skipping disabled; its StreamDecoder removes the explicit end-token set
before decoding shared windows. The new immutable primitive supplies that
decoding operation. Shared [streaming and stop bodies](TOKENIZER-STREAM-SOURCE.md)
now consume it; template, prompt encoding and actual client selection remain.

Official Tokenizers tag v0.23.1 resolves to
`7f1623b90b5adfb9bc327d4c3468d2f70bbce262`. Unchanged source/license files
are retained under `third_party/tokenizers-v0231-decoder/reference`. ByteLevel
preserves bytes33..126,161..172,174..255 as Unicode values and assigns the
remaining bytes to codepoints256..323. The C inverse implements this mapping.
If any character in a token has no inverse, the entire token stays literal;
an already converted prefix is discarded. All token bytes join before lossy
UTF8 conversion, preserving characters split across token boundaries.

Added IDs override model vocabulary regardless of JSON field order. Unknown
IDs are omitted and special tokens are retained. Counted token/output strings
can contain NUL. Existing metadata `string` remains NUL-free; its additive
`string_counted` helper is selected only for tokenizer values and skipped
fields. The existing default UTF8/escape/surrogate rules stay.

## C17 ownership and binding

Construction borrows the bounded JSON buffer, admits owner/table/transient
scratch and retained original encoded UTF8 token allocations against an explicit HOST ceiling,
and publishes only a completed owner. Replacement storage is admitted while
the preceding entry remains live. Partial failures free private storage.
Retained bytes count requested owned payload, excluding allocator overhead,
stack and caller-owned JSON. Scratch retires before the retained-byte view.

The decoder is immutable and can be shared through completed callers. Metadata
layout sums original encoded token lengths as the conservative raw extent and
three times that extent for UTF8 output. Caller-owned raw workspace and output
are separate admission scopes. Every decode converts tokens to ByteLevel bytes
again and produces the complete joined raw vector before UTF8 conversion; no
cold token-byte cache replaces this original phase. Conversion discards an
already written token prefix on whole-token literal fallback. Count/write UTF8
passes then preserve original joined replacement boundaries without allocation.
Short raw workspace is refused before required/output writes. Short output
publishes the required length and leaves output untouched; raw work may have
been filled. Closing requires the creator
after all consumers retire. Public ABI1 is additive; existing model/State/HTTP
ABI and C17 reactive scheduling/resources/workers remain unchanged.

`lie_tokenizer_decode` links through `lie_core`, including core-only builds,
without JSON-C, Python, Rust runtime, CUDA or HTTP dependencies. UTF8 decoding
uses the original joined-byte replacement boundaries. The BPE vocabulary
reader does not replace complete HF pipeline deserialization or encoding:
original serializer token keys must be unique, recognized duplicate fields/
model IDs are refused, and physical IDs/token lengths/JSON nesting are bounded.
Other selected model/decoder kinds are explicitly unsupported.

## Remaining work and deferred acceptance

Actual checkpoint tokenizer metadata has not been read or selected in this
increment; no inference or benchmark text is produced. Original StreamDecoder
windows/end-token filtering and StopStrings now have complete source bodies
in the shared library. Message normalization, Jinja template, full prompt
encoding and real serial/HTTP consumers remain to be connected.
Encoding/decoding for other tokenizer kinds remains outside this decoder body.

Original/native corpus and byte-boundary identity, metadata/duplicate/alias/
budget/failure/lifetime checks, focused HOST/ASan/UBSan, complete SDK/model
parity and repeated matched performance stay deferred. Source conversion does
not establish a throughput change or whole-engine1:1 acceptance.

[Derivation and textual identities](../third_party/tokenizers-decoder-source-audit.json).
[Full conversion checklist](ALGORITHM-PARITY.md).
