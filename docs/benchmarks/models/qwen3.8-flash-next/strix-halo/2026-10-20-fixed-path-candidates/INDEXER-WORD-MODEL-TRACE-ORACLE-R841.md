<!-- SPDX-License-Identifier: MIT -->
# R841: original-model dispatch oracle prepared from retained traces

This is local GPU-masked CPU qualification of the next profile reviewer.
No remote contact,model request,GPU execution,build or admission occurs.

The reviewer successfully reads the real retained R822 control8K/TG4 trace
(14291dispatches) and R785 selected-control256K/TG1 trace(217067dispatches).
It derives physical2048-token chunks from actual Embed dispatch geometry,
preserves startup/decode work,and checks all normalized kernel counts and
geometries against a saved complete reference census.

The actual selected model skips indexer work at the first2K chunk. It uses
48native score/mark calls per later chunk before8K,then48four-query score/mark
calls per chunk from8K through256K. Twelve attention layers each have four
512-query subcalls. Native decode has12mark calls per actual forward;the8K
trace includes the existing eager/capture/replay sequence.

For the new candidate,the reviewer requires exactly12word-mark calls at256K:
the fourth subcall in each layer of the last2048-token chunk. Earlier chunks,
other subcalls,8K and decode/capture/replay must stay native. It verifies actual
score-before-mark ordering and exact launch grids. The paired comparison
normalizes only the changed mark name,requires all other work/geometry to match,
and closes per-kernel duration deltas against interval unions and gaps.

Twenty-five negative controls reject missing/duplicate records,bad timestamps,
wrong scorer/grid,misplaced word calls,control-arm word work,missing candidate
work,decode escape and a corrupted reference. The positive candidate rows are
**explicit CPU mutation fixtures** over the saved traces. They prove that the
checker accepts the intended shape;they are not new GPU launch evidence.

The original raw CSV hashes are retained in
`evidence/q2-ar-prefill-recovery-20261019/r841-indexer-word-model-route-preparation/oracle-attempt1/verification.json`.
The complete normalized reference census is separately hashed. CPU test exit0;
observed peak72.125C under the local98C guard.

## Next diagnostic design,not admission

The exact R840 captured client SHA256 is
`2192f706fca1b8b5f86bec4de1008af3454cefb7b26638287d651173298a1c45`.
It needs no rebuild. Four proposed profiled requests use the original262144
physical IDs,PP2048/chunk2048,C1,cache RAM0/liveOFF,restoreauto,Yarn2 and
context allocation262273:OFF/ON at8K/TG4 and OFF/ON at256K/TG1. MTP stays off.

The existing capture wrapper supports two complete module identities per case.
Fallback cases will bind the native mark plus shared four-query scorer;256KON
will bind the shared scorer plus word mark. Do not force-load or execute a
disabled module merely to make capture pass. Full linked40-image checks from
R840 remain distinct from actual loaded-image/dispatch checks.

- [x] Real saved-trace parsing and complete selected-work reference census.
- [x] Twenty-five discriminating CPU controls,including exact subcall ordering.
- [x] Exact client,module and physical-input identities recovered from R840.
- [ ] Freeze a new R840-predecessor-bound GPU diagnostic scope and repeat live gates.
- [ ] Run the four actual profiles and qualify loaded images/model dispatch.
- [ ] Run the separate unprofiled PP2048/TG128 warmup/ABBA curve through256K.

The proposed bounds are900seconds per profile,600seconds review,4800seconds
whole window and CPU100C. Owner-waived leases/ports stay empty. This design
creates no reservation or future grant. Latest actual release remains R840;
normal selected artifact stays R757. No new model performance or quality claim.
