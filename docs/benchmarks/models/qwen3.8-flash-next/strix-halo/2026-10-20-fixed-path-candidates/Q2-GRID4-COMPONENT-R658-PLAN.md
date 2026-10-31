<!-- SPDX-License-Identifier: MIT -->
# R658: bounded original-Q2 grid traversal operator comparison

Run `lie-q2-grid4-20261031-r658`, frozen plan SHA256
`a74be124baf76921a335d5e760a6c24b8844ac40b59215424ff648251d4c5138`.

One synthetic complete-operator comparison reuses the exact R657 native and
candidate numerical objects; no numerical recompilation or original-model
inference. The new client only adds full loaded-code-object capture around
the same fixture. Normal R654 remains selected.

- One GPU-masked build-info preflight, followed by one bounded fixture command.
- Original Q2_K, M2560/logical K640/physical K768, BM128/BN48/BK2,
  block256/wave32. Same weights, reconstruction, F32 accumulation, epilogue,
  source inputs and grid; the candidate changes coordinate traversal only.
- All 33 complete output-array pairs, 1,056 encoded FP64 witnesses, sparse
  descriptors, zero input, unpadded rows, misaligned output and guard checks.
- Three changed-input graph replays; two actual functions, exact original
  12-argument prefix and typed uint32 argument13, and one dependency edge.
- Both actual full loaded images, not merely a host binary or function name.
- Uniform40 and skewed distributions each retain two declared warmup pairs
  and six alternating AB/BA measured pairs. Both arms have two conditioning
  calls and eight complete eager calls per timing. Stream synchronization is
  included; copies, oracles, compression and image inspection are outside timing.
- Preserve every sample and both order signs. No minimum gain floor, fitted
  context cutoff or transfer of operator milliseconds to model tok/s.
- Fixture600s, whole1800s, CPU100 C. Collection/hash, independent frozen CPU
  review, owned process/group strong closure, release and two external scans.
  Complete arrays remain remote and are independently CPU-replayed after release.

The reader passes 41 new and 76 inherited refusal controls. The keeper passes
47 scope/frame/stage/failure controls, preserving all 24 owned helpers and the
exact nonzero child exit. Seventeen fresh-state refusal controls pass.
R655 strong/release, all148 artifacts and exact saved review replay are rechecked.
Fresh read-only .157 boot/registry/KFD/model-stat/CPU/RAM/disk gates pass; runtime
repeats them before stage. Owner-waived `leases=[]`, `ports=[]`; no waived-lock
action, peer ACK, GPU admission or future grant is implied by this preparation.

No remote build, installation, tuning, model access beyond metadata, model hash,
conversion, service, foreign cleanup, MTP or task-quality test. The broader
2300 PP / 37 ordinary-AR objective remains open.

## Actual completion (frozen scope unchanged)

Admitted `2026-10-31T13:56:51.308126+00:00`, supervisor PID/start
`191886/85617907`. Fixture, masked preflight, frozen review and driver exit 0.
All 38 hashes, exact full saved CPU replay and two external scans pass.
Strong SHA256 `2f3dc9ca68eb5d11fcf40fa0b3fc66b89652e6c4c0553e5e362b3fc17a903e4b`;
release SHA256 `55d87881ae85a8a80061c4d67a0f6df6a795f1de25ed315f7239739c06a79832`
at `2026-10-31T13:57:15.709142+00:00`.
Latency +2.397271% uniform40 / -2.051434% skew, all six pairs per distribution
with the respective sign. [Complete actual result](Q2-GRID4-COMPONENT-R658.md).
Normal R654 remains selected; no future grant or new model-quality claim.
