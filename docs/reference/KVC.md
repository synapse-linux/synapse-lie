<!-- SPDX-License-Identifier: MIT -->
# DS4 KVC interchange

The shared C17 `lie_kvc` library reads/writes KVC v1, payload ABI 2, in owned
RAM records and regular files. `LIE_KVC_INTERCHANGE=ON` builds it and the offline
`synapse-lie-kvc` tool, including in `LIE_CORE_ONLY` builds. The default-ON
`LIE_DS4_RUNTIME_CACHE` now selects the exact Qwen payload for live checkpoints
in the state-capable HIP adapter. SSD remains an explicit opt-in.

Runtime capture, binding, RAM reuse and KVC persistence are implemented. CPU
fixtures, local HIP compilation and [15/15 GPU arms](../archive/KVC-GPU-RESULT.md) pass
through 128K. The larger state has a measured RAM-hit latency cost at 128K;
this is not an unconditional performance promotion. Foreign DS4-to-LIE restore
and bilateral interoperability remain separate gates. A parsed file or a synthetic round-trip does not authenticate
its model or prove equivalent next-token inference.

The envelope/store is model-neutral. Qwen is the first typed payload codec and
host mapper, not the cache's universal state schema. Further model families add
their own exact payload codec and state binding while reusing the same RAM/SSD
policy, budgets and reactive lifecycle. Live codec selection must follow a
validated loaded-model binding; foreign header identifiers alone cannot admit a
restore. See the [multi-model contract](STATE.md#multi-model-requirement).

## Offline use

```sh
build/kvc-sanitize/synapse-lie-kvc inspect /absolute/checkpoint.kv --max-mib 8192
build/kvc-sanitize/synapse-lie-kvc copy /absolute/checkpoint.kv /absolute/new-copy.kv --max-mib 8192
```

These commands open no model and run no GPU work. `inspect` prints bounded JSON
metadata, never prompt text, tensor contents or client extensions. `copy` retains
every input byte, including unknown reason/flag/reserved bytes and opaque trailers.
It creates a private temporary file beside the requested output, flushes its
contents and publishes with a hard link that refuses an existing destination.
Temporary files are removed on normal completion/failure. A crash can leave a
temporary file; directory durability across power loss is not promised by this
offline tool. No serving cache directory is created or scanned implicitly.

The default allocation budget is 256 MiB; `--max-mib` sets the explicit maximum
for descriptor plus wire bytes. Text is capped at 8 MiB and trailer at 1 MiB.
Oversized records fail before payload allocation. Exit codes are 0 for success,
1 for I/O/format/budget refusal and 2 for invalid command syntax.

For Qwen structural validation add `--qwen-geometry /absolute/geometry.txt`.
That file contains exactly these 13 decimal integers, separated by whitespace:

```text
trunk_layers mtp_layers attention_interval attention_heads_kv attention_head_dim index_dim value_heads linear_head_dim conv_rows conv_channels ple_rows hidden_width vocab
```

Values must come from the corresponding model binding. Several are absent from
the payload header and cannot safely be inferred from its family identifier.
For example, the tiny **synthetic test fixture only** uses:

```text
4 1 2 1 4 3 2 3 2 5 2 6 32
```

`qwen_layout_validated=true` means complete structural validation, including
outer/inner token and context agreement. `text_positions` distinguishes ordinary
positions from position-adjusted records; `mtp_tokens` describes retained MTP
rows. Neither field enables MTP or vision execution. `inference_qualified` remains
false. Without a geometry file the model payload is opaque and is reported as such.

## Shared API and ownership

`include/lie/kvc.h` owns envelope framing and bounded file I/O. `kvc_qwen.h`
owns the model-specific plan, parser and serializer. Neither links an executor,
HTTP, Gufo, HIP, C++ or a CPU forward implementation. OpenSSL supplies SHA-1
for the interoperable text filename; that name is not a payload checksum.

`lie_kvc_parse` returns borrowed, immutable byte spans. An owned `lie_kvc` retains
one exact wire allocation until `lie_kvc_destroy`. Success publishes complete
objects; failure leaves outputs unchanged. Allocated bytes are observable through
`lie_kvc_memory_bytes`. Caller-owned input buffers, stack/allocator overhead and
OpenSSL internals are outside that explicit allocation budget. No hidden tensor
expansion or compression occurs. Quantization metadata accepts 2/4/5/6/8; it is
not interpreted as KV precision or authorization for cross-weight reuse.

File operations preserve FD positions. Reads use an already-open regular file,
preflight length/budget checks and before/after size/time/header checks. The
caller must still keep the input immutable: KVC has no content checksum and
these checks are not authentication against concurrent malicious writers.
Writes require an empty private owned regular file and may leave partial bytes
on failure. Publication belongs to the caller. Completed I/O and memory copying
check cancellation between at most 1 MiB transfers; token scans check every
64 KiB. Filesystem syscalls are not forcibly preempted. Serving integration must
use the existing bounded I/O worker and preserve the single device owner.

Qwen spans use the existing typed component vocabulary but retain the wire
order and exact byte offsets, including unaligned sections. F16/F32 tensor bits
are never numerically converted. The serializer requires every planned span;
it refuses missing/short components and overlap with its caller-owned output.
It preserves MTP rows, full index history, pooled keys, PLE and n-gram state,
signed position delta and position tuples. This is a serialization API, not an
implicit adapter from native `lie_state`.

## Native component conversion

`lie/kvc_qwen_map.h` exposes the shared `lie_qwen_kvc` C17 library. It maps a
validated text AR record into native QF1 component bytes, and exports raw native
components into the DS4 payload layout. The caller supplies the model geometry,
indexer threshold, ring capacity and EOS identifier. No HTTP, executor or GPU
entry point is called. Generic state-layout validation/building is now in
`src/state_layout.c`, independently linkable from sequence capture/restore.

Projection handles these representation differences:

| Component | Conversion |
|---|---|
| GDN recurrent state | Copy the inspected GPU `[head][value][key]` layout without transpose |
| Convolution and PLE | Preserve oldest-first rows and all F32 bits |
| Physical tokens, logits, K/V | Preserve contents and precision; repack into native alignment |
| N-gram history | Validate all eight wire slots against tokens/EOS, retain the configured native window; absent predecessors become native `-1` |
| Index before/at the threshold | Retain every raw row, with native pooled-block count zero |
| Index above the threshold | Retain `tokens % 4` raw rows and the complete pooled-key array |

The output descriptor has **domain zero**. It is deliberately detached from any
live model and fails ordinary `lie_state_validate`; it is not a restorable
`lie_state` object. A shape match cannot authenticate model weights, tokenizer,
RoPE settings or the producer's numerical policy. Positive MTP frontiers and
noncanonical text positions are refused by the mapper; the lower-level wire
codec still preserves those records without interpreting them for inference.

Reverse conversion checks the native descriptor against the expected model
layout. It reconstructs all eight n-gram slots from the complete physical token
history and emits canonical text positions. Numerical tensor values are copied,
never recomputed. Full raw index arrays or pooled keys missing from the native
representation must be supplied through typed auxiliary spans. Duplicate,
wrong-sized, unknown or inconsistent auxiliary spans are rejected; any known
native tail/pool must match them byte-for-byte. Prefixes shorter than four tokens
have no missing pooled keys and can be exported without auxiliary history.
Longer complete exports depend on an actual source for the missing arrays.

Projection allocates no memory; the caller owns output bytes. Export's only
allocated scratch is `16 * tokens` bytes for positions. Its limit bounds scratch
plus output; borrowed inputs, output descriptors and stack storage remain the
caller's accounting responsibility. Inputs must remain immutable until completion.
Byte copies/comparisons are cancellable between 1 MiB chunks. A failed operation
publishes no descriptor; any partially written output bytes must be discarded.
The mapper accepts native little-endian binary32 hosts. No new serving thread,
active KV allocation or per-token inference work is introduced by building it.

## Runtime payload and SSD binding

`lie/kvc_qwen_state.h` and `src/models/kvc_qwen_state.c` build a live-domain component
layout around the exact DS4 Qwen payload. Capture writes directly to those offsets:
F16 K/V, F32 recurrent/conv/PLE/index/pool state and logits retain their bits.
Tokens supply all eight n-gram slots and canonical text positions. Restore
validates geometry, frontier, positions and EOS history before device mutation.
MTP uses the typed auxiliary continuation extension. Vision validates positions
and image scope from the independently prepared prompt; joint state retains both
that scope and the MTP predictor/controller. The original DS4 tensor payload is unchanged.

Generic envelope framing is built in `lie_kvc`; Qwen plan/decode, mapping and
live-state interpretation belong to `lie_qwen_kvc`. The inspection tool links
the latter explicitly because its optional geometry check interprets Qwen
payloads. The common state allocator, RAM cache, SSD worker and persistence
envelope do not include a family contract. `lie/kvc_state.h` remains a legacy
forwarding include for source compatibility; it is not the generic state API.
Other providers use `lie/state.h` and supply their own component descriptors.

The independently materialized Gufo `lie-ds4-state-v1` variant retains every raw
index row (`bit_ceil(context)` capacity), included in `SessionBytes`, and pools
completed groups of four before the sparse-selection threshold. The original
kernels are reused, but pooling schedule and allocation have changed: numerical
and cost qualification is separate. The [completed experiment](../archive/KVC-GPU-RESULT.md)
finds exact logits/tokens but a 128K latency regression. Capture performs no second complete tensor
reformat and creates no new thread. `LIE_DS4_RUNTIME_CACHE=OFF` selects the old
ring/native representation for a controlled comparison. Current runtime binding
is Qwen Flash Next (DS4 model id 5), AR, explicit MTP, vision and joint MTP/vision,
with supported weight quantization
labels 2/4/5/6/8. It is not a binding for every DS4 model.

The shared C store retains the payload unchanged in RAM and SSD. KVC payloads
bypass LIE's optional Zstandard packing, so restore needs no expansion buffer.
The SSD file is `[KVC header][text][model payload][client trailer][LIE binding]`.
Its filename is `SHA1(text).kv`; token-prefix lookup has a separate SHA-256 key,
including after process restart. Physical-token requests render text only for
storage metadata and retain their original token IDs. Different models add their
own payload binding without adding Qwen geometry to generic policy or I/O.

The LIE binding is an opaque trailer extension, outside the DS4 model payload:
a 64-byte descriptor per component followed by a 192-byte `LIEKVC1` footer.
Footer version 1 remains byte-identical for ordinary AR checkpoints. Version 2
adds an authenticated auxiliary-byte length and format tag. Its disk order is
`[header][text][unchanged DS4 payload][client trailer][auxiliary components][table][footer]`.
The header payload length still describes only the DS4 payload. In RAM, typed
auxiliary sections follow that payload in the same immutable allocation; every
byte counts toward retention and staging budgets. Model-specific codecs own
auxiliary geometry; the store has no predictor or image topology. Vision uses
an 8-byte `LIESCP1` marker plus a typed 32-byte semantic scope. Scoped files keep
the normal SHA-1 text-name shape, hashing the text plus a versioned scope domain
and scope; zero-scope legacy text names keep exactly their prior SHA-1 input.
Steered text uses the checked policy scope. The token index
also adds scope only when nonzero. Neither changes the DS4 tensor payload.
It records state ABI/representation/chunk, model frontier data, exact stable
identity, token-prefix key, client-trailer length and SHA-256 integrity. The hash
covers envelope, text, payload, client trailer, auxiliary components, descriptors and footer, excluding
only mutable hit-count/last-used header fields and the digest itself. User trailer
bytes remain untouched. This is exact DS4 envelope/payload layout with an extra
LIE extension, not a claim that complete files equal a particular DS4 writer's
output. The private binding is required for safe LIE process restart; an ordinary
foreign DS4 file without it is refused by the live store.

Writes reuse the retained state; reads allocate one payload plus descriptor.
I/O checks cancellation between at most 1 MiB transfers; the existing single
bounded I/O worker handles persistence. Descriptor-table stack storage (up to
16 KiB), allocator/OpenSSL internals and ordinary metadata buffers remain outside
payload accounting. Stable identity includes the provider variant and all prior
model/executable/DSO bindings. No source model id, text SHA-1 or shape match can
replace that identity. See [SSD ownership and budgets](SSD-PREFIX.md).

## Remaining interoperability qualification

The next cross-engine gate requires an independently DS4-produced checkpoint
with recorded revision, model/tokenizer identities, geometry and frontier, plus
an explicit authenticated import binding. Validate GDN orientation, PLE order,
EOS history, both sides of index pooling and context growth with full restored
logits and subsequent tokens against independent replay. Export additionally
needs DS4 to load a LIE-produced file. Current CPU fixtures and planned LIE GPU
restart tests do not establish either direction. Cross-quantization reuse,
frontend history serializers and second-family GPU qualification remain open.
No extra high-ratio compression is required. GPU work follows
[COORDINATION.md](../COORDINATION.md).

## Evidence and provenance

`tests/test_kvc_fixture.py` constructs an independent Python `struct` wire oracle.
The C test decodes and re-encodes it; Python compares all resulting bytes.
Tests cover every truncated prefix, invalid/overflowed lengths, budget edges,
malformed geometry/tokens/history, incomplete components, overlap, zero/partial
MTP, adjusted positions, unknown metadata preservation, cancellation, short I/O,
EINTR, ENOSPC, a changing source, sparse oversized files and 4,000 deterministic
mutations. CLI tests check JSON, exclusive publication and nonblocking refusal
of special inputs. These are explicitly **NOT-INFERENCE** fixtures.

`test_kvc_map_fixture.py` additionally constructs both wire and native expected
bytes independently. Thirteen wire→native→wire pairs cover 1/2/3/4/7/8/9/11/12
tokens with threshold 8 and 2047/2048/2049/131072 with threshold 2048. All use
tiny synthetic tensor geometry, not full-model memory/performance evidence.
They check raw-tail boundaries, exact component order/alignment, non-symmetric
GDN data, EOS/unset history, auxiliary mismatch/refusal, overlap, budgets and
cancellation throughout conversion. Whole rebuilt KVC files must match the
independent inputs byte-for-byte.

Original first-party MIT implementation; no upstream implementation was copied.
Wire facts were inspected read-only in official
[DS4 Qwen payload code](https://github.com/antirez/ds4/blob/0aaea5a238fb41a35106a551e73c8409dfb751ac/ds4.c)
and [payload constants](https://github.com/antirez/ds4/blob/0aaea5a238fb41a35106a551e73c8409dfb751ac/ds4.h),
at the revision returned by official `git ls-remote` on 2026-10-02.
The outer envelope was checked in
[the pinned store](https://github.com/antirez/ds4/blob/6289c516273979173abbc062209a81dd3706b804/ds4_kvstore.c)
and the [2026-10-02 main store review](https://github.com/antirez/ds4/blob/main/ds4_kvstore.c)
for its expanded quantization list. The older pin has no Qwen payload and must
not be cited as Qwen qualification. No local DS4 source, build, cache, service,
model or qualified artifact was modified or imported.

The additional GPU layout audit used the official
[Metal Qwen kernels](https://github.com/antirez/ds4/blob/main/metal/qwen4.metal)
as observed on 2026-10-02: GDN uses value-major rows, convolution/PLE retain
chronological history. That file was available through the dated main web
snapshot; its immutable-pin fetch was unavailable, so this is not a pinned
Metal qualification. Gufo's independently fetched `f783fedb` ROCm kernels and
ngram code confirm the destination layout. The DS4 **CPU reference** uses the
opposite GDN matrix orientation and is not the source of this GPU payload mapping.
