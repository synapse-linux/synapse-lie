# Original HC tiled/fragment loading — 2026-10-04

The C17 weight owner now preserves both original HC layouts, from one verified
read of each matrix. All97 HC connections match the unchanged TensorFold v0.6.1
packer byte-for-byte:388 matrices and1164 word/scale/bias fields,866304000 bytes.
The selected CUDA loads match108 fields,80076800 bytes. This qualifies packing,
device loading and accounting; no new model forward or performance is measured.

Tiled words use `[ceil(N/64), K/32, 64, 4]`, with zero row padding. Scales and
biases use unpadded `[K/32, N]`. Fragment layout is retained for the existing
executor and original fallback. Matrix bytes are transposed/copied without
dequantization or CPU inference. Keeping tiled copies adds429260800 bytes of
packed HC payload across this model; group arena alignment is also accounted.
Admission and staging plans include both layouts before allocation. Upload
completion precedes staging reuse and loan publication.

`lie_qwen_hc_weight_layout` appends `down_tiled`/`up_tiled` after its old fields.
`lie_cuda_qwen_hc_weights` retains old `down`/`up` fragment views and `scale`
offsets, then appends tiled views. Its size and enclosing layer/global views
change: rebuild all static consumers together. Model numerical kernels,
state transactions, shared C17 reactive scheduling and metrics are unchanged.
The independent prefill upmix candidate remains unselected.

All14 qualification arms/controller exit0: Debug/Release/ASan each pass11
focused CTests; the full CUDA client/fixture build passes; original97-HC capture,
ordinary/ASan host comparisons, ordinary/ASan selected device loads and CUDA
memcheck/initcheck/racecheck/synccheck pass. The actual-model ASan executable
instruments the C fixture while linking release libraries. Separate focused
CPU ASan/UBSan suites instrument the packer and owner with deferred-CUDA fault
injections. Remote leak detection is enabled; local8+8 CTests pass with the
documented ptrace-related leak-detection exclusion. These are weight-byte
checks, not numerical model inference or full-model GPU fault qualification.

Capsule63938847657c4421 contains14 named files. The fresh403-file source binds
all183 production/build files, with seven explicit preceding runtime changes
and four added runtime files including the already qualified dormant candidate.
All preceding numerical CUDA sources and shared reactive sources retain their
hashes. Six new binaries are rebuilt consistently; the original849-file import,
prior391-file source and five preceding artifacts stay immutable. Initial
attempt125 was a capture-directory collision before packing; its complete
receipts remain preserved. The corrected campaign uses a separate arm directory.

Collection/postflight exit0, verify1224 archive members,1164 raw model-layout
witnesses and250/251 retired owned identities. Archive718817033 bytes,
SHA-25608efff80b0102ccb214fff183a63c3aa0f9b675c118b53c2de190951ca17d6fc,
and every member verify locally without extraction. All evidence/source paths
persist outside`/tmp`. Persistent .158 lease device66306/inode35395086,
reference STOP/full configuration/image/mounts and GPU-free postflight are
verified. Across109 samples, GPU/ACPI peak46/59.1 C, fan maximum5/12 and no
violations. No .157 action, installation, tuning, foreign signal, HTTP restart
or publication occurs; the saved helper prefix is reused.

[Qualification](benchmarks/2026-10-04/dgx-hc-tiled-loader/qualification.json),
[actual comparisons](benchmarks/2026-10-04/dgx-hc-tiled-loader/comparisons.json),
[all original hashes/shapes](benchmarks/2026-10-04/dgx-hc-tiled-loader/original-layouts.json),
[compiled source](benchmarks/2026-10-04/dgx-hc-tiled-loader/compiled-source.json),
[archive verification](benchmarks/2026-10-04/dgx-hc-tiled-loader/members.json).

Regenerate the complete source/receipt audit with:

```sh
python3 -B tools/tensorfold-execution-audit.py --hc-tiled-loader \
  --output docs/benchmarks/2026-10-04/dgx-hc-tiled-loader/execution-audit.json
```

This verifies exact full rebuilt-source hashes and preserves the preceding
primitive/state/logits evidence as historical bindings. Earlier audit flags
reject this new loader rather than accepting stale qualification. New full
model controls must precede fusion activation, followed by original eligibility,
owner self-check/fallback and full numerical/performance recapture. Prior128K
prefill remains1720.745/2342.860 tok/s and decode25.829/30.978 native/original.
Complete execution conversion and performance acceptance remain open.

The subsequent [full128K model controls](DGX-HC-TILED-MODEL.md) now qualify the
unchanged rebuilt loader's548 observed fields and complete256 AR outputs.
Use `--hc-tiled-model` to include that fresh numerical/benchmark evidence.
