<!-- SPDX-License-Identifier: MIT -->
# R639: one complete attention GPU comparison

Frozen run `lie-q2-attention-wave-staging-20261031-r639`, SHA256
`f450f44031586b6da046acc12f32253e1dc942e35b6e1d9a835d3aada2c0ae56`.
R638 source/fixture commit `5733da744`; the binary and both complete device
images are frozen. This is a synthetic complete-operator comparison, not model
inference or model PP/TG. The production selector remains unchanged.

The sole axis is K packet ownership plus the corresponding loop-entry
synchronization. Both arms retain four-query packing, original operand formats,
K/V reuse, tile order, softmax and reductions. Exact-to-parent output bits are
required; the existing independent FP64 witnesses remain required as well.

- 23 numerical records, complete output arrays, last-group ownership, immutable
  inputs and guard regions; sparse/partial/empty and compact/fallback cases.
- Three changed-input graph replays; actual function, launch dimensions and all
  ten explicit kernel arguments verified for both arms.
- Eight timed complete-operator cells: 8K/32K/128K/256K, each with a retained
  actual mask and an identical-query-mask control. Four warmups and two ABBA
  blocks per cell; all device-event and completed-wall samples retained.
- Both complete loaded images must match their frozen bytes. No numerical
  equivalence claim can follow from an envelope or a missing array archive.
- One GPU-masked preflight, one bounded GPU fixture command, independent CPU
  review, owned process/group retirement, strong closure, release, two external
  scans and exact saved-review replay.

Limits: 900 seconds per fixture, 1800 seconds whole window, CPU100 C. Stop on
the first failed command. No minimum gain floor or timing-fitted context cutoff.
Owner-waived `leases=[]`, `ports=[]`; no waived check is claimed. No remote
build, model payload hash/conversion, installation, host tuning, service change,
foreign cleanup or future grant. Original model metadata is checked read-only.

R636's exact strong/release, 147 artifact hashes, independent replay and two
external scans are verified before freezing. A fresh read-only boot/registry/
KFD/model-stat/CPU/RAM/disk check passed; the keeper repeats live admission
checks before any stage. A frozen plan is not admission or an executed result.

Preparation rejects 56 malformed scope/stage/preflight/frame conditions and
16 invalid fresh states on CPU. The initial combined method test exited1 while
trying to read its still-running thermal result; a subsequent retry refused to
overwrite the existing check receipt. Both failures and initial sources remain.
Final scope and fresh-state checks run as separate completed thermal commands,
both exit0. No GPU work occurred during those failures.

Latest selected normal build is R627. MTP stays paused. The broader
2300 PP / 37 ordinary-AR objective remains open.
