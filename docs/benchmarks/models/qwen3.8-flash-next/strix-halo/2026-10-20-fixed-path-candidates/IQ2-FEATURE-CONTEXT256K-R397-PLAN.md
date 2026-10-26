<!-- SPDX-License-Identifier: MIT -->
# Original IQ2 late-context qualification through 256K

Status: frozen method only. No admission, completed inference, measured gain,
normal default change or future GPU window is claimed by this document.

R397 replaces the failed [R396 diagnostic qualification](IQ2-FEATURE-CONTEXT256K-R396-FAILURE.md).
R396 original-model256K exits0; its frozen reviewer exits1 on the invalid
inherited gridY<=160 bound. Model binary, inputs, numerical source and benchmark
are unchanged. The new checker uses the original-route-derived maximum315,
not observed162. All2049per-expert counts and an actual C17route reaching315
pass normally and with ASan/UBSan/LSan. The corrected method accepts315,
rejects316, and rechecks the hash-bound actual216971-row R396trace. Its four
earlier short diagnostics remain actual exit0; no R396throughput samples ran.
The frozen R396checker is not edited or relabeled as passing.


Run `lie-q2-iq2-feature-context256k-20261026-r397`, source `e34d7a20fe0d495f07dbdd35094e6310894c1cc9`, frozen plan SHA256
`63b523e7a7a6c6723548960d3c2fcbd7d2a1016ffff8b76ae9ba75d969e15735`. The accepted ordinary2K..8K feature producer remains selected in
both arms. Only the private extension above8K differs. This follows the
[local preparation](../../../../../development/validation/qwen-iq2-feature-context-preparation-2026-10-26.json)
and [actual normal delivery/fallback through16K](IQ2-FEATURE-WIDE-NORMAL16K.md).

## One comparison axis

Both arms use the same executable path and SHA256
`e32be61d991e3f50384a27ae2f306efd9c05ba6dfaaa07aee75353fa86ab6c98`. The sole option delta is the internal
`LIE_DIAG_IQ2_FEATURE_LONG_CONTEXT=0/1` selector. OFF retains nativeBN128
above8K; ON selects the existing, numerically qualified featureBN128 through
256K. NativeBN64, decode, MTP, batch, vision and steering gates are unchanged.
All1241GPUfunctions and34whole images match the accepted R393 build. There
is no additional model compression, activation narrowing or numerical compile.
Normal product remains R393. MTP optimization stays paused.

## Original benchmark protocol

Every full walk uses shared-core `synapse-lie-bench` corpus-walk-core, the
same original262144physical IDs, PP2048/chunk2048/TG128, C1AR/noMTP,
capacity262273/YaRN2, RAM0/liveOFF/SSD0, restoreauto and the existing forced
temporary checkpoint. Checkpoint capture/restore remain separate counters,
excluded from new-suffix PP/TG. The bench implementation is unchanged.

Two complete256Kprocess warmups precede four complete256K ABBA walks:
OFF/ON/ON/OFF. All128frontiers per process are retained. This yields512
measured and256warm frontiers; each arm has two samples per physical depth.
Publish every cell, both paired signs and raw spread, including slow samples.
No previous timing is reused and no minimum-gain cutoff is applied.

Six separate diagnostic traces use OFF/ON at2K,16K,256K with TG1. They are
launch/attribution diagnostics, never throughput samples. The total scope is
12fresh model processes and774frontiers. Actual target census must be:

| Trace depth | OFF new/native calls | ON new/native calls |
|---|---:|---:|
| 2K | 48/0 | 48/0 |
| 16K | 192/192 | 384/0 |
| 256K | 192/5952 | 6144/0 |

Each physical2048chunk must contain48target calls. Own-pair complete normalized
kernel counts and target geometry must agree; no feature kernel may enter
decode. OFF16K/256K binds native and feature whole images separately. Both2K
and allON alias loader labels to the actually selected feature image; unused
native128 residency is not claimed. Signed per-kernel/overlap/gap attribution
must close the full profile span delta exactly.

Every physical prefix and all128unprofiled output IDs are checked against the
validated current OFFwarmup. Its first8depths also match retained R394native
outputs. Diagnostic first tokens must match ownOFF and the corresponding
fullwalk. This is parity to the retained route, not originalF32 or task quality.
The original precision debt stays open.

## Method gates and ownership

CPU-only full-depth synthetic records, actual archive sender/receiver roundtrip,
141rejecting controls and one GPU-masked executable
preflight pass. The21protected owner functions are AST-exact; only the exact
stage inventory and single-binary preflight loop change. Late selection
inversions at the last256Kchunk, wrong image/input/output/grid/cache/phase/
command/scope and incomplete ledgers must fail. CPUpeak95.375C, limit98C.
These method fixtures are not inference or new numerical/performance evidence.

Fresh registry/boot/KFD/model-stat/storage/RAM/thermal gates remain required
before stage. Predecessor is preserved failed R396 strong
`34077e3d271f5350ed54111669990579f90e9baeb97d24f88c1a9741fae63546` and release
`4a69a640945858700eb76c843da79f8d54ecb4c9abe68e15402cafb74278fa75`. Whole bound13000s, each walk1500s,
256Kprofile900s, short profile300s, remoteCPU100C; stop first failure. Owned
retirement, strong closure/release, collection/hash, exact frozen CPU replay
and two independent external scans are required. Standing owner waiver:
leases=[]/owner-waived-five-fds. No acquired/held/released/reacquired lock
claim, remote build/install/tuning/cleanup, model mutation/hash/copy, HTTP or
new quality-suite scope. Frozen is not admission and grants no future window.

Local evidence: `evidence/q2-ar-prefill-recovery-20261019/r397-iq2-feature-context256k`.
R396 failed qualification/101hashes/actual strong/release/external two-scan pass
and initial local errors remain retained in its separate evidence directory.

The wider eligibility decision remains open until actual results and closure.
Targets2300PP/37AR remain open; no aggregate speed promise follows from this plan.
