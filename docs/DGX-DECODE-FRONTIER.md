# Selected native decode and committed recurrent state

The subsequent [QMM dispatch correction](DGX-PLE-DISPATCH.md) traces the initiating
PLE projection difference and restores all1,534 observed fields at161 plus
all873 GDN1 frontier fields. The source identities and failures below remain
historical evidence from the preceding policy.

The first two native AR decode steps now match all 1,513 observed computed
fields of the unchanged complete v0.6.1 engine, including all 48 MoEs and
their writebacks, every DeltaNet replay input and all 248,320 BF16 logits.
The first two linear layers' observed committed input states also match.
Later decode remains numerically different: the complete 256-output control
first differs at the 98th sampled output. These captures preserve that failure;
they do not qualify complete decode or native performance.

## Fixed comparison

The physical prompt has 64 tokens, SHA-256
`57240133c192a5afb25d24ea6e5d701ef9a9188a6a2b59cbf954c33a2cc3395f`.
Capacity 262144, prefill chunks 2048, int8 KV, C1, T1/top-k 20/top-p 0.95/seed 1234
and native I/O workers 16 remain fixed. Captures use the existing host sampler.
Position 64 produces the first sample from prefill; position 65 is the first
decode and position 161 produces the 98th sampled output. Neither capacity nor
selected position is a long physical-prefill measurement.

All 179 production source/build files retain their qualified MoE-policy
hashes. Only the diagnostic observer target and its controllers change.
The original numerical source/recipe/patch and caches remain unchanged.
Dedicated GPU copies and waits are diagnostic overhead; their durations
must not be interpreted as throughput measurements.

## Observe the same logical state

The original multi-decoder delays folding a previously accepted row into
committed DeltaNet state until its next numerical call. Native commits the
candidate state after successful completion. Comparing their raw state
buffers before both calls would therefore compare different frontiers.

The native observer saves `STATE_IN` before the selected numerical call.
The original observer saves its committed buffer after that call has folded
the previous accepted row, while its current-row update remains private.
Both observations represent the current row's input frontier. Convolution
history and computed K/V/decay/beta are captured separately. No state is
modified by either observer.

| Position | Linear layer | Exact observed fields | Exact F32 state values | State RMS error |
|---|---:|---:|---:|---:|
|65|1|1513/1513|786432/786432|0|
|66|0|1513/1513|786432/786432|0|
|66|1|1513/1513|786432/786432|0|
|161|0|107/1513|786432/786432|0|
|161|1|106/1513|394826/786432|2.0323219808411e-7|

Each recurrent-state observation contains 786,432 F32 values; convolution
history contains 30,720 BF16 values. Every listed convolution history matches.
All 48 MoE input/intermediate/writeback fields match at the two early steps.
The expanded position 65 observation also preserves all 1,794 files of the
previous qualified first-decode capture, byte for byte.

At position 161, preceding 97 sampled IDs match and both captures reproduce
their respective complete controls. The first linear layer remains exact.
The second has an exact projection and exact current K/V/decay/beta, but its
incoming recurrent state already differs: maximum absolute error
`3.0562980100512505e-5`. Its output is the first observed DeltaNet output
difference; subsequent HC003 and MoE001 inputs also differ. Selected logits
have 18,044/248,320 exact values, maximum error 0.3125 and RMS 0.0508238180908109.

This localizes an incoming difference from earlier rounds; it does not yet
identify its initiating operator or prove that recurrent-update arithmetic
alone caused it. Equal early states do not prove all intermediate frontiers
or every other layer's state. The next gate must locate the earliest changed
input/state and isolate its numerical operation on equal saved GPU operands.
No sampler substitution or relaxed full-ID requirement resolves this evidence.

[Command exits and frontier comparisons](benchmarks/2026-10-04/dgx-decode-frontier/qualification.json),
[comparison scope and all selected points](benchmarks/2026-10-04/dgx-decode-frontier/summary.json).
Every computed field is retained for the
[first decode](benchmarks/2026-10-04/dgx-decode-frontier/native-gdn1-first-r1-fields.json),
[second decode](benchmarks/2026-10-04/dgx-decode-frontier/native-gdn1-second-r1-fields.json),
[late first-layer state observer](benchmarks/2026-10-04/dgx-decode-frontier/native-decode-late-r1-fields.json) and
[late second-layer state observer](benchmarks/2026-10-04/dgx-decode-frontier/native-gdn1-state-r1-fields.json).

## Preserve reactive inference

Production demand/credit, cancellation, lifetime pins, state publication,
stream guards and completion ownership remain unchanged. The shared C17
generator reserves output credit before submitting a numerical window.
Native session advancement submits one bounded graph stage or handles a
completion transition without blocking for GPU/I/O. The creator reactor
waits on shared I/O and completion descriptors when no session is runnable.
Cancellation retires submitted work before borrowed buffers can be released;
it does not preempt running GPU kernels.

These contracts live in shared inference code, independently of HTTP.
The complete-original C gate has separate qualified demand/output evidence;
native uses the shared C17 generator/session path. Neither this capture
campaign nor unchanged scheduling establishes a reactive speedup.
Native numerical parity, long-context comparisons, numerical batching and
the final production shared-core provider remain open.

## Source and evidence identity

Native numerical ports retain their recorded MIT ancestry; unchanged v0.6.1
source at pin `17c73e189f5e6a5304cda7ea37f086f9c49b4788` retains Apache-2.0 notices.
Observer capsules `0f15d7ee658b26b8`, `20923b19cc178806` and `ae32b514d1ca2d0f`
each verify 386 files. Two observer builds succeed; three later captures reuse
their verified executables and identical 180 compiled source files. All five
native/original GPU pairs and diagnostic controllers exit 0. Late-field
inequality remains explicit; controller 0 means the observation completed.
The retained complete-output quality controller exits 125 with both GPU arms 0.

Source/build/cache/raw evidence persists outside `/tmp` under the exclusive
unchanged .158 lease. The reference remains stopped with complete
configuration/image/mounts preserved. Independent collection verifies source
capsules, all raw-file hashes, retired owned processes and observer/native
executables before local extraction and per-file verification.
The collection verifies 15,359 raw files, 12 capsules and 285 retired owned
process identities. Independent postflight verifies 286 including collector
retirement and all five observer executable bindings. Archive SHA-256
`92ffaf908a1fea53b761878f5d2f71777ead2d625fbf718922c048c6efe2a099`
and every extracted hash pass locally. Current GPU/ACPI peaks are 64/62.3 C,
minimum firmware headroom 22 C, with no monitor violations. Historical default
C-entry receipts are excluded from those thermal aggregates.

[Collection verification](benchmarks/2026-10-04/dgx-decode-frontier/verification.json),
[independent executable/postflight checks](benchmarks/2026-10-04/dgx-decode-frontier/postflight.json),
[local archive verification](benchmarks/2026-10-04/dgx-decode-frontier/local-verification.json).
