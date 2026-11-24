<!-- SPDX-License-Identifier: MIT -->
# Original-Q8 SSM buffer: full-model comparison method — R580

Compare the saved selected R509 captured executable with the R579 shared-model
buffer candidate. This includes host integration costs relative to the selected
reference, rather than hiding them behind an OFF/ON comparison in the new image.
R578 already qualifies the exact numerical body and records a 0.689177% complete
component latency reduction. No whole-model gain is established yet.

Use the unchanged original physical corpus and canonical shared-core corpus walk:
C1 AR, PP2048/chunk2048/TG128, every 2048-token frontier through 262144 tokens,
capacity 262273, RAM/live/SSD cache off and the original temporary checkpoint
capture/restore accounting. MTP remains paused. The original walk, full-output
oracle, timing arithmetic and 24 keeper/stage/retirement helpers are unchanged.

Two separate 256K/TG1 diagnostic traces must verify 36 selected SSM projections
and 36 unchanged convolution boundaries per chunk, exact complete loaded SSM
images, unchanged other phase/count/geometry and signed kernel/gap span closure.
Those timings are not throughput samples. Two complete process warmups precede
four complete unprofiled ABBA walks; retain every sample and all 128 output IDs
at each of the 128 frontiers. No fitted context threshold or minimum-gain veto.

CPU-only method validation passes 204 negative controls and a complete archive
roundtrip. Nineteen altered live states are rejected. Actual child exit7 is
preserved. The first local method exit1 is retained: R579 stores build-info as
raw stdout, which must be decoded to the identity dictionary. Corrected exact
identities match the saved R509 identity. Binaries and numerical code did not
change. Local GPU visibility stayed masked; peak CPU95.5C under98C.

Fresh read-only boot/registry/R578 strong and release/KFD/model-stat/storage/
memory/disk/CPU/profiler checks pass. No model payload hash or remote build.
One bounded scope: profiles900s each, model walks1500s each, whole12000s,
CPU100C, stop first failed command. Owner waived original locks and peers:
leases are empty; no lock operation or port check is claimed. Retain strong
owned closure, release, two external scans and unchanged independent CPU replay.

Frozen plan: `a3d05d3ba5bc5d14e6d85a44d8364edbf29815b09fa057eee7e19eeaa553da8a`.
This is preparation, not admission, model acceptance or normal selection.
[Method receipt](../../../../../development/validation/qwen-ssm-q8-buffer-model256k-method-2026-10-29.json).
