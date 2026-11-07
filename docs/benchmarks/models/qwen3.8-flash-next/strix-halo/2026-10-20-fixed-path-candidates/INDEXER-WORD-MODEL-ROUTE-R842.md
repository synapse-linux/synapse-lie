<!-- SPDX-License-Identifier: MIT -->
# Actual shared indexer model route: R842

Four original-Qwen Q2 C1 model profiles pass the frozen independent reviewer.
The256K ON trace launches exactly12word marks,one final512-query subcall
per attention layer. Every earlier subcall and the complete8K OFF/ON
and AR/capture/replay routes retain native masks. The common four-query
scorer,all other kernel counts and launch geometries match the retained
selected model census. This is actual runtime evidence,not a catalog entry.

| Diagnostic | Physical IDs | TG | Four-query score calls | Native PP marks | Word PP marks | Native AR marks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| profile-control-8192 | 8192 | 4 | 48 | 144 | 0 | 48 |
| profile-candidate-8192 | 8192 | 4 | 48 | 144 | 0 | 48 |
| profile-control-262144 | 262144 | 1 | 6000 | 6096 | 0 | 12 |
| profile-candidate-262144 | 262144 | 1 | 6000 | 6084 | 12 | 12 |

Both arms use the same R840 captured client SHA256
`2192f706fca1b8b5f86bec4de1008af3454cefb7b26638287d651173298a1c45`.
Original physical tokens,core corpus-walk-v2,PP/chunk2048,ctxalloc262273,
Yarn2,cacheRAM0/liveOFF,restoreauto,noMTP and all other environment
controls are fixed. No model payload hash,copy,re-encoding or conversion.
Read-only extent/cache-inventory checks and unchanged model metadata pass.

Eight complete actual loaded-image snapshots bind the three required
native/scorer/word modules. Their complete bytes,lengths and SHA256 match
the R840 linked images. No unused module was force-loaded. This is not
a claim that all40statically linked images were dumped at runtime.

Saved full CSV replay reproduces every remote trace verdict and all
per-kernel/interval deltas close exactly. Output-ID equality diagnostics:
`[True, True]`;no output-ID or task-quality gate.

**No unprofiled model performance gain is established.** The independent
complete-operator R838 gain applied only at256K;the actual model curve
still needs a separate warmup+ABBA PP2048/TG128 walk through256K.
Normal R757 remains selected;MTP optimization remains paused.

All87collected hashes and two external retirement scans pass.
Owned PID/start/groups and KFD are empty;boot/registry/model-stat match.
Observed thermal peaks(C):`{"amdgpu/temp1_input": 93.0, "k10temp/temp1_input": 89.875}`.
Strong SHA256:`74a4d0aba5f3a284e1784fd7aee682d2e6ffe8c739a64965b43d236ef099a5a0`.
Release SHA256:`f46adcc18ea3150a526dc95b41ae9682098d3d941b0d8354039016e6373a8aa5` at`2026-11-07T01:03:59.598331+00:00`.

The method rejects69CPU-only mutations;the first CPU fixture role-order
failure is preserved and corrected before freeze. No remote retry or
harness,clock,fan,installation,cleanup or default change occurred.
Evidence:`evidence/q2-ar-prefill-recovery-20261019/r842-indexer-word-model-route/`(plan,method logs,case commands,
original CSVs,loaded images,review,strong/release and external check).
