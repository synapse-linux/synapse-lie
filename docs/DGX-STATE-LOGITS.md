# Complete logits and equivalent state frontiers

The corrected native runtime matches all 548 paired fields in this dedicated
.158 campaign. It observes every one of the 256 complete vocabulary logits,
the full committed state after the physical 131072-token prefill and equivalent
late decode frontiers. All three build/native/original arms and the numerical
controller exit0. No production file changes against the router checkpoint.

|Observed fields|Count|Frontier|
|---|---:|---|
|Every linear layer recurrent state and convolution history|72|131072|
|Every attention layer K/V, scales, index keys and complete pools|72|131072|
|PLE tail and physical token history|2|131072|
|Every linear layer recurrent input and convolution history|72|131326|
|Every attention layer appended K/V, scales, index keys and complete pools|72|131327|
|PLE tail and physical token history|2|131327|
|Full BF16 vocabulary logits, one vector per output|256|131072 through131327|

Each logit vector contains all248320 BF16 values: 63569920 values in total.
The byte comparison reads every byte of each paired file and requires exact
equality, without a numerical tolerance. SHA-256 additionally binds each raw
file. Captured witnesses total5154648640 bytes, including256 device sampling
results with zero numerical status. All256 emitted IDs, actual device-selected
IDs, current original IDs and retained uninstrumented control IDs match.

The original MultiDecoder leaves the latest accepted recurrent row pending
until the following tree round. The late recurrent observation therefore runs
after the unchanged original tree folds the preceding accepted row, and compares
that state with native input for the current row. It does not compare an old
original state with a new native candidate. The final original pending recurrent
candidate remains excluded. Convolution/PLE history and cache appends are compared
after their respective commits. Only complete consumed pooled blocks are read;
unused cache capacity and partial pool scratch are excluded. Host physical token
history uses a lossless signed64 witness on both sides; original storage already
uses signed64, while native storage uses signed32.

The prompt is the retained actual128K control, SHA-256
a558fc0029d4c9fc36bfa900507aafb2fe5d3e68cc60ef69bca4d3e10e6186ce.
Both runs use capacity262144, chunk2048, int8 KV, C1, drafting off, temperature0,
top-k20, top-p0.95 and seed1234. Native loading retains16 I/O workers and one
inference owner. Original five-slot eager execution, patches and compiler caches
are unchanged. These observers add diagnostic waits and copies, so their timings
are excluded from performance evidence and do not demonstrate reactive gains.

The separately linked native observer and benchmark driver build with
ASan/UBSan; the full model run uses LeakSanitizer enabled and all arms exit0.
Focused local CPU contracts/lifetimes pass five ordinary and five ASan/UBSan
CTest cases. Local LeakSanitizer startup fails under the ptrace sandbox; its
initial CTest exit8 is preserved separately and the local retry disables only
leak detection. These CPU fixtures are separate from actual GPU inference.

The original849-file capsule, qualified391-file native source,179 production/
build hashes and five CUDA artifact hashes are checked before and after the run.
Observer capsule0b18639916552b9d contains three named MIT diagnostic sources;
the complete imported numerical engine stays immutable with its own licenses.
The persistent exclusive lease retains device66306/inode35395086. Reference
STOP/full configuration/image/mounts are preserved and the GPU is free afterward.
The native/original monitor saves279/136 samples, peaks74/76 C and no violations.
No source uses/tmp; no dependency install, host tuning, HTTP restart, foreign
signal, model modification or .157 action occurs.

Evidence is in [the saved capture](benchmarks/2026-10-04/dgx-state-logits/capture.json),
[all paired fields](benchmarks/2026-10-04/dgx-state-logits/field-comparison.json)
and [all output witnesses](benchmarks/2026-10-04/dgx-state-logits/output-comparison.json).
The fixed approved dgx-parity-remote.py entry point is reused for reads, bounded
named-source transfers, leased runs and archives without changing command prefixes.

Two per-arm archives preserve all1352 activation files and the complete command,
monitor and result records. The native/original archives contain827/571 members,
2272232279/2272223023 bytes. Their SHA-256 values are respectively
b0782b02c93023d97a4718784bf2860d0b0c18e6f46396a20705284d7bdbe228 and
a46f432c1b40b8784c83f5fd7175e2642a39d997bb9c8d6cceeea2b1402cfe3d.
Both collection/postflight pairs exit0, verify all1352 activations, preserve
original849/native391 sources and five qualified artifacts, and check4/5 retired
owned identities. Both downloads and every archived member verify locally
without extraction. The separate archives keep each transfer below4 GiB.

This gate closes the observed numerical comparison at these frontiers. It does
not prove all per-layer scratch at every decode step, the final pending recurrent
candidate, 2048-output/other-context/concurrent quality, complete GPU batching,
identical execution branches or performance parity. The remaining original HC
fusions, pending branch reuse, multi dispatch, read-ahead and workspace/replay
gaps stay listed in [the execution audit](DGX-EXECUTION-PATH.md). The preceding
uninstrumented128K control remains native/original prefill1720.745/2342.860 and
decode25.829/30.978 tok/s. One-to-one execution/performance acceptance stays open.
