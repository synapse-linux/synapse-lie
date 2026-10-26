<!-- SPDX-License-Identifier: MIT -->
# Current indexer carry through 256K — R403 frozen plan

Status: frozen comparison scope, not GPU admission or performance evidence.
This continues the existing P07 carry comparison. R399 retained R393.
R402 restores that qualified early-feature/native-late IQ2 policy.

Run `lie-q2-indexer-carry-qualified256k-20261026-r403`; plan SHA256 `428b64972ef3106caf9196af135f1db40bb00f6cc7ee91a3c55e4dc4506de794`.
Source `68e52e6b329b3e0032e3ec5a8b5341d16611b76c`.
Both arms execute `build/q2-indexer-carry-qualified-r402/synapse-lie-bench-captured`
with SHA256 `e59a3b9c2378be24c7f6161c84f0c3e04c8f4af8f217485ad58a9ad6b7a4e948`.

Only `LIE_DIAG_INDEXER_FLOAT_CARRY=0/1` changes. The current original-row
reader and qualified early/native-late IQ2 stay in both arms. F32 query arithmetic,
the original reduction and mask/rank stage, and original F16 keys widened
exactly to F32 are retained. The native path remains below 8K, in decode,
MTP, batching, vision and captured graphs. Normal delivery is unchanged.

| Sequence | Processes | Purpose |
|---|---:|---|
| Paired 8K,16K,256K traces | 6 | TG1, actual images/calls and complete score plus mark cost |
| Whole256K warmup per arm | 2 | Declared process warmups, retained |
| Whole256K control/candidate/candidate/control | 4 | Unprofiled PP2048/TG128 |

Every full walk visits all 128 frontiers in 2048-token increments. C1 AR,
chunk2048, capacity262273, YaRN2, RAM0/liveOFF/SSD0 and the established
temporary-checkpoint protocol are fixed. Capture/restore stay outside
suffix PP/TG and inside retained total/counters. All 768 complete output
vectors must match the hash-bound R399 control warmup and fresh control.
The six separate traces never supply throughput-table samples. Total
774 frontiers:512 measured,256 warmup,6 diagnostic. Retained-route parity
is distinct from original F32 fidelity and task quality.

Actual ON score counts must be native96/carry48 at8K, native96/carry240
at16K, native96/carry6000 at256K. OFF uses native144/336/6096. Original
mark counts are144/336/6096 in both arms. Check every chunk, both selected
whole images, all unrelated normalized counts/geometry and unchanged AR.
Complete per-kernel, overlap and gap deltas must close the profiled span.
Publish every warmup, slow sample, pair and cell range. No minimum-gain
cutoff or fitted context envelope is introduced.

The CPU method passes 143 rejecting controls,31 trace controls, the exact
14-file archive roundtrip and two masked build-info preflights. All21
owner helpers plus main/stage are inherited exactly. The publisher
reproduces128 saved rate cells and768 samples. The initial local copied
rates-key failure is preserved; no frozen GPU run used that version.

Predecessor strong `b0a4bca9bd1d7dc16715d8c88365f41b61e3761b50cbd79ad811b16dffca917a`;
release `96a6abb90986e4033c9220d05ecfa32ae5e3894dddff4e23154f90d16cba1f40`.
Fresh boot/registry/KFD/model-stat/storage/RAM/thermal checks repeat before
stage. Whole window13000s; full walks1500s, long traces900s, short traces300s,
CPU100C. Stop on the first failed command; retain its actual exit and
review, retire owned groups only, strong-close/release and verify twice.
Leases=[]/owner-waived-five-fds; no waived-lock operation is claimed.
No model hash/copy/mutation, remote build/install/tuning, foreign cleanup,
service change, MTP resumption or future grant.

Local evidence: `evidence/q2-ar-prefill-recovery-20261019/r403-indexer-carry-qualified256k`.
