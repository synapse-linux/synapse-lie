<!-- SPDX-License-Identifier: MIT -->
# R651: actual current SSM fixed-grid GPU operator comparison

Fixture, frozen independent review, keeper/driver and exact post-release
full-array CPU replay all exit0. All32 artifact hashes verify:31metadata
files locally,one complete compressed array archive remotely before/after
the independent replay. No new GPU run was required for the replay.

Complete operator: **4.741735 -> 4.610621 ms**
(**-2.765112% latency**); 6/6 measured pairs improve.
Retain this component benefit for actual shared-model qualification.
Normal R648 remains selected and MTP optimization remains paused.
This is operator latency, not model PP/TG or task-quality evidence.

## Actual numerical, graph and module checks

The exact R650 object is linked without recompiling numerical kernels.
The current LDS-colour native and fixed4 candidate retain original Q8 codes/
scales, existing F16 operand reconstruction, F32 accumulation/convolution,
BM256/BN128/BK2/WM8/WN1, wave32/block256,211VGPR/48KiBLDS and zero spills.
Both have the full12-argument160-byte ABI. All26native functions/metadata
remain exact. Only the fixed16x64block mapping differs in numerical source;
the compiler also changes address/dual-issue scheduling. No new precision
conversion, allocation, stream or extra operator launch.

- Eleven cases and22 complete allocation-array pairs pass exact bits,guards,
  required stores and inactive tails. Five2048-row cases/10pairs execute the
  private variant; six native-tail controls are explicitly separate.
- All44independent FP64 witnesses pass. The checker rejects22deliberate
  one-bit complete-array corruptions; poisoned matching outputs cannot pass.
- Three changed-input graph replays pass. Captured proof covers16actual
  kernel nodes,152argument values and13dependency edges across numerical/
  timing graphs. Exact function identities and actual loaded complete code
  images pass for both symbols. Neighboring shapes refuse without stores.
- All48timed complete-array comparisons pass. The full4,800,633,024-byte
  uncompressed paired archive remains losslessly retained remotely.
- Sixteen focused CPU CTests/sanitizers,60method refusals and20fresh-state
  controls pass before GPU admission. All numerical/FP64/store/graph/timing
  oracle bodies are preserved; the shared fixed-row descriptor names the
  actual grid4 variant and keeps legacy qualification kinds intact.

## Every timing sample

HIP events cover three complete projection+boundary operators per arm,
using three distinct44.56MBweight banks and separate output buffers.
Eight conditioning graph replays/24calls per arm per round are excluded
from events. Both declared warmups are retained and excluded from the mean.
No measured sample is dropped, no gain floor or fitted cutoff is used.

| Round | Warmup | First | Native ms/operator | Fixed4 ms/operator | Latency change |
|---:|---|---|---:|---:|---:|
| 0 | yes | native | 4.583632 | 4.404797 | -3.901619% |
| 1 | yes | candidate | 4.691856 | 4.584566 | -2.286734% |
| 2 | no | native | 4.757855 | 4.591286 | -3.500928% |
| 3 | no | candidate | 4.735242 | 4.631524 | -2.190325% |
| 4 | no | native | 4.740122 | 4.587072 | -3.228803% |
| 5 | no | candidate | 4.709562 | 4.621432 | -1.871299% |
| 6 | no | native | 4.755628 | 4.621791 | -2.814288% |
| 7 | no | candidate | 4.752001 | 4.610618 | -2.975234% |

[All raw event and normalized samples](SSM-GRID4-FIXED-COMPONENT-R651-SAMPLES.csv).

| First arm | Native ms/operator | Fixed4 ms/operator | Latency change |
|---|---:|---:|---:|
| native | 4.751201 | 4.600050 | -3.181338% |
| candidate | 4.732268 | 4.621192 | -2.347221% |

This is the complete operator effect in the synthetic matched problem.
No cache/LDS-conflict/occupancy/bandwidth cause or model-throughput gain is
inferred from static packets or this timing. Original logical source-request
bytes are unchanged. The next model comparison must retain current R648 HC/
SSM defaults, verify actual new launches and measure the canonical corpus.

## Subsequent actual-model follow-up

[R652 completes the first shared-model comparison](SSM-GRID4-FIXED-MODEL8K-R652.md):
PP+0.396871%through8K,both orders/all8PPpairs improve,148hashes/replay/closure
pass. Its exact functions/metadata preserve this operator qualification and
normal HC. Full256K and normal delivery remain open;R648selected,MTPpaused.

## Closure and remaining gate

Run `lie-ssm-grid4-fixed-20261031-r651`,planSHA256 `ba57d3a7b780c36f5055f2493c23b00b69b4e6de8ce80c9d3f59afd0f564aa06`.
StrongSHA256 `c4e554b1c85a343352847c4f4fcb025da658892fd0ef581c4367154b6e8225f8`.
ReleaseSHA256 `474dcb51d5fe89efce50c58d59ccdfe6ee89ca2af410e9c723aae5382ee75030` at `2026-10-31T09:47:06.255656+00:00`.
Keeper elapsed 35.420762s; all actual exits0.
Two external scans verify ownedPID/start/groups absent,empty KFD,unchanged
boot/model stat and exact registry release tail. Scans precede CPU replay;
no later fresh scan claimed. Owner-waivedleases=[]/ports=[];no waived action,
port availability check,peer notice or future grant is claimed.
Observed peakCPU 72.375C; no tuning.

- [x] Execute complete GPU numerics,actual graphs/loaded image and all timings.
- [x] Strong closure/release,external scans,hashes and exact full CPU replay.
- [x] Qualified private operator wired into actual shared caller by R652.
- [x] R652 measures PP2048/chunk2048/TG128 C1AR corpus against selected R648,
      retaining warmups,ABBA,all outputs,unchanged decode guard and closure.
- [ ] Complete the existing full-context/normal-delivery gates before default.
Overall P01/P05 and2300PP/37ordinaryAR remain open.

[Bound result receipt](../../../../../development/validation/qwen-ssm-grid4-fixed-component-r651-2026-10-31.json).
[Frozen scope](SSM-GRID4-FIXED-COMPONENT-R651-PLAN.md).
[R650 implementation/CPU/ISA](SSM-GRID4-FIXED-PREPARATION-R650.md).
