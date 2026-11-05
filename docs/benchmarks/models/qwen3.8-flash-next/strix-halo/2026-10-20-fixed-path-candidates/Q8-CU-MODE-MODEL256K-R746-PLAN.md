<!-- SPDX-License-Identifier: MIT -->
# R746: frozen full-context Q8 CU-mode qualification

This frozen scope is now complete:all eight commands/review/hash/replay and
external retirement pass. See the [complete R746 result](Q8-CU-MODE-MODEL256K-R746.md).
The preceding short comparison is [R745 through8K](Q8-CU-MODE-MODEL8K-R745.md).
NormalR718 remains selected and MTP optimization remains paused.

At the historical2026-11-05T18:48:31Z live checkpoint, both actual GPU-masked
preflights pass; both256K profiles,both full256K warmups and measured control-a/
candidate-a/candidate-b,including their frozen per-case reviews, exit0:7/8 model commands complete.
Each proves128 prefill chunks and48ordinary-AR target calls, including
36M16384 and12M13312. OFF uses native48/CU0 andON native0/CU48.
The final control walk remains at that checkpoint. The supervisor PID/start260333/130077534
and the local launch-child PID/start1216386/12336360 match their live processes.
Existing observer/tool session68901 is retained; no second job or restart.

## Fixed scope

- Exact saved R744 captured bench, SHA
  `7d03d7ef86f30a40b21b8cf1b29316e70da9000dd0ca7caa68d81eedd610d167`.
  Same binary and loaded native/CU images OFF/ON; no rebuild or numerical change.
- Two256K TG1 profiles, two full process warmups, four full ABBA walks.
  All128 physical frontiers2K..256K are required in each unprofiled walk.
- Shared C17 `corpus-walk-core`, C1 ordinary AR/noMTP,
  PP2048/chunk2048/TG128, capacity262273/Yarn2, same physical IDs.
- RAM0/liveOFF/SSD0/restoreauto and the established temporary-snapshot policy
  remain unchanged. Each PP cell measures the new2048-token suffix.
- Only `LIE_DIAG_Q8_CU_MODE=0/1` differs. The canonical native body, original
  formats, reduction arithmetic, launch shape and prefill path are preserved.
- CPU100C, profiled command900s, unprofiled command1500s, whole window12000s.
  Bounded owner retirement/review/strong closure, release and external checks.
  Owner-waived leases=[]/ports=[]; all other live ownership gates remain.

The method passes212 corrupt-scope/data/trace refusals,22fresh-state refusals,
full synthetic128-frontier/output records, archive roundtrip, actual nonzero
child-exit preservation and24unchanged lifecycle helpers. These CPU fixtures
are separate from the actual model test. Local preparation syntax/path errors
and a corrected ledger-depth label remain recorded; all happened before freeze.
Full CPU validation was rerun after the depth-label correction. Postprocessing
has six sign controls so positive, negative and mixed results remain publishable.

Final acceptance required all768complete128-token output streams,
both actual256K dispatch/image proofs, every measured context/order and signed
profile ledger,147artifact hashes, exact CPU replay, independent integer-time
publication and two external retirement scans. No gain floor or fitted context
selector. The small8K/component positive is retained even if the long result
does not support normal admission. No speed claim is made from this plan.

Plan SHA `ac5f30ff4deeb759a61f78cc89cd092174136cac491e4021260bda181c030139`.
Admission2026-11-05T17:26:55.044432Z. Predecessor R745 release
`290b2a3a4dca7ddfbe35943494f6fa2c0bf531ff86bbfa812fc8d9f4eb5fe93a`.
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r746-q8-cu-mode-model256k/`.
Final review and release now pass;the complete result above binds their exact
receipts. This scope grants no future window.
