<!-- SPDX-License-Identifier: MIT -->
# Shared C17 original text streaming and stopping — source only

Following `c27ed22b`, `tokenizer_stream.h` and `tokenizer_stream.c` translate
TensorFold v0.6.1 CUDA `reply_text.StreamDecoder`, `reply_text.StopStrings`
and `server.stopping.StopPolicy.visible` into the shared C17 output-decoder
library. Original capsule commit is `17c73e189f5e6a5304cda7ea37f086f9c49b4788`.
Complete source bodies are present, not selected by an actual model/client.
The translated reply body retains TensorFold Apache-2.0 attribution and the
original capsule LICENSE/NOTICE; `tokenizer_stream.c` is MIT AND Apache-2.0.
Native public contracts and ownership additions are MIT.
All configuration/build/preparation/tests/sanitizers/SDK/GPU/model/remote-host
execution remains deferred by the owner. No performance or whole-engine1:1
acceptance follows from this increment.

## Original operations

| Original | Shared native body |
| --- | --- |
| `StreamDecoder.ids.extend`, with explicit skip set | Retain all non-skipped generated IDs in order; no history pruning |
| `before=decode(ids[prefix:read])`, `after=decode(ids[prefix:])` | Both windows invoke the shared ByteLevel decoder, with special skipping disabled |
| `len(after)>len(before)` | Compare Unicode codepoint counts, including embedded NUL |
| `not after.endswith(U+FFFD)` | Withhold the entire new suffix if the joined decoded window ends in replacement |
| `text+=after[len(before):]` | Slice by codepoints, then append the corresponding UTF8 bytes |
| `prefix,read=read,len(ids)` | Update only on the same original publication branch |
| `final()` | Concatenate the retained text with the pending window suffix, including a trailing replacement; do not mutate or seal the stream |
| `StopStrings.tail` | `max(UTF8 stop byte lengths, default=0)+8` |
| `tokens[-tail:]`, then filter skip set | Preserve physical-tail selection before filtering EOS/skip IDs |
| `StopStrings.hit` | Decode the filtered tail and search the stop strings; the client must call after every physical generated token |
| `StopPolicy.visible` | Earliest full match, otherwise optional longest proper Unicode stop-prefix matching the current suffix |

ByteLevel conversion is not cached at construction: each before/after/tail
decode completes original raw-byte production before joined lossy UTF8.
An actual U+FFFD also triggers original withholding; no special distinction
between a literal replacement and an incomplete character is invented.
Byte searching valid UTF8 counted strings preserves the original character
match positions. Partial prefixes end at Unicode boundaries, never inside
a multi-byte character. Duplicate skip IDs retain set-membership semantics.
Native membership uses a bounded linear scan of copied integer IDs rather
than Python's frozenset storage; this is explicit host representation, not
an unmeasured speedup. No full tool/think reply parser is supplied here.

## Reactive ownership and bounded storage

Stream construction admits owner, fixed generated-ID history, copied skip IDs
and retained text against an explicit requested HOST payload ceiling. History
capacity concerns generated reply tokens, not prompt tokens or KV positions.
Logical `count/prefix/read/text` is creator-owned. On refusal these frontiers
stay unchanged; reserved history slots and caller workspaces can be written.
The immutable vocabulary decoder is borrowed until every stream/stop owner
retires. No implicit refcount, decoder close, GPU wait or cancellation is added.

Metadata-only planning exposes conservative raw/before/after extents for each
add or final. Callers admit disjoint workspace loans and hold them through
return. Hot operations allocate nothing. Final output is a separate caller
loan, so snapshot bytes are not silently charged as retained text. A final
snapshot may be larger than the admitted retained-text capacity without
advancing that retained owner. Counted output can contain NUL; it has no
implicit terminator. A borrowed text view expires at the next add/close.

Stop construction separately admits owner, copied string descriptors/payloads
and skip IDs. Strings are nonempty valid counted UTF8, as request `stop_options`
requires; zero strings is permitted. Immutable stop calls can be shared through
independent caller workspaces. Tail planning exposes filtered-ID/raw/text extents.
There is no hidden physical history: the engine must lend its complete generated
token history, including skipped IDs, after each new token even within a batch.
EOS stopping and `ignore_eos` remain caller policy; supplied skip IDs are not
silently changed. Creator closes stop ownership after every consumer retires.

These are bounded synchronous CPU text phases in the shared reactive owner,
not a CPU model forward. No new thread, callback, queue, event or inference
State commit is introduced. They require no HTTP, CUDA, JSON-C, Rust or Python
runtime. Existing model/network/State ABIs and worker/resource scheduling stay.
The new text ABI1 is additive and includes no upstream object types.

## Remaining integration and deferred checks

Native prompt BPE encoding, message normalization/Jinja rendering, actual model
metadata selection and real serial/HTTP consumers remain. Tool/think extraction
and OpenAI reply serialization still need the actual text path. Original artifact
bindings alone do not finish that frontend. MTP and vision remain separate forks.

Deferred checks include before/after Unicode windows, incomplete and literal
replacement, EOS positions, every-token stopping, UTF8/NUL/full/partial matches,
zero-string/empty windows, budget/alias/failure/lifetime and creator constraints.
Focused HOST/ASan/UBSan and complete original-model/SDK/long-context performance
follow functional integration, not this source checkpoint.

[Decoder source](TOKENIZER-DECODE-SOURCE.md).
[Source identities](../third_party/tokenizers-decoder-source-audit.json).
[Full conversion checklist](ALGORITHM-PARITY.md).
