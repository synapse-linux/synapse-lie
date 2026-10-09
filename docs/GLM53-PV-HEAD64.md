<!-- SPDX-License-Identifier: MIT -->
# GLM sparse-PV 64-head value-sharing source import

`LIE_GLM53_PV_HEAD64` is a default-OFF original-weight PREFILL candidate.
The existing two-pass DSA path computes QK/statistics for two 32-head
blocks, then launches two PV CTAs for each query row. Both PV CTAs gather
the same selected 16-key × 512-half value tile; their probabilities and
accumulators differ by head. The candidate uses one 512-thread CTA for all
64 heads, stages each selected value tile once, and retains separate
per-head F32 accumulation and the original output layout. QK, selection,
scores, statistics, source values and decode are unchanged. This is a
first-party layout of the existing LIE/Qwen WMMA numerical path; no Kyojin
weight reader, executor or model state was copied.

Two changes balance the larger CTA: 16 waves replace eight, so each wave
handles two 16-column value tiles instead of four; each lane still owns
eight F32 WMMA accumulator vectors. The probability LDS plane doubles from
32 to 64 rows. The value LDS plane and its aligned 16-byte global loads
remain unchanged. The candidate can be composed with the earlier paired
probability-store option; the static build here enables both.

An exhaustive host ownership enumeration covers all 32,768 output cells,
1,024 head/key probabilities and 8,192 staged value cells for one 16-key
tile exactly once. It proves index coverage, not numerical equivalence.
With GPU visibility masked, the gfx1151 build succeeds. The control built
from the new source with this option OFF has all three device functions
byte-identical to the saved paired-probability control. With the option ON,
only PV changes; QK and query narrowing are byte-identical. PV grows from
12,060 to 14,712 code bytes, keeps 136 VGPR/thread and zero private bytes,
and uses 27,648 instead of 26,112 LDS bytes. The workgroup changes from
256 to 512 threads. Code size and resource fields do not establish
occupancy or runtime throughput.

## gfx1151 resource check

The static code object puts both PV layouts in WGP mode with wave32 and
136 VGPR/thread, zero scratch and no spill. On gfx1151, the LLVM target
models 1,536 physical VGPRs per SIMD allocated in multiples of 24, so 136
rounds to 144 and permits at most ten waves per SIMD *from registers alone*.
A WGP has four SIMD32 units: a 256-thread CTA has eight waves, nominally two
per SIMD; a 512-thread CTA has 16, nominally four per SIMD. The register
ceiling therefore allows at most five control CTAs or two 64-head CTAs per
WGP. This is a capacity bound, not measured occupancy: LDS allocation
granularity, barrier/CTA limits, wave placement and live dispatch can lower
either count. In particular, the 128-KiB WGP LDS pool holds at most five
26,112-byte control CTAs or four 27,648-byte candidate CTAs before allocation
rounding; rounding may reduce those bounds. A claim of 10 versus 8 *actual*
resident waves per SIMD would need a profiler or occupancy query on the
target machine.

Three 512-thread CTAs would need twelve waves per SIMD and an allocated
VGPR footprint of at most 120 per wave, at least sixteen below the current
136. The HIP `__launch_bounds__` second argument denotes minimum **waves per
execution unit**, not minimum CTAs. Local masked builds with values 3 and 12
both exited zero and produced the same gfx1151 device-bundle SHA256 as the
saved value-1 candidate (`6285e481840f02e452d5618440a933de1635f8dbc4b64fb613ddc86b3743cdeb`);
PV remained at 136 VGPR and zero spill. The source is restored to value 1.
These hints provide no separate candidate or evidence of higher residency.
The grouped model gate already isolates the 64-head arm from its lossless
control; additional speculative rate arms would obscure that comparison.

An isolated follow-up tested a pair-interleaved value LDS layout. It writes
two adjacent F16 dimensions in one 32-bit store and reconstructs the same
16-key WMMA fragment; a host enumeration checks all 8,192 values in one
tile. Both masked gfx1151 builds pass. The candidate lowers LDS allocation
27,648→19,456 bytes and VGPR 136→132, with no spill and unchanged QK,
global-load and WMMA opcode counts. But its PV body grows 2,453→2,729
static instruction mnemonics, and static LDS load opcodes rise 12→24 as
stores fall 9→3. Both VGPR counts still round to 144, so the register
ceiling remains two 512-thread CTAs per WGP. The smaller LDS footprint does
not unlock another resident CTA under that bound. This screen does not prove
the candidate slower, but it offers no grounded throughput advantage and
adds substantial load work; it remains unapplied and will not consume a GPU
window. [Patch](../experiments/glm53-pv-pair-layout.patch),
[source, codegen and command receipt](../evidence/glm53-pv-pair-layout-static-r1.json).

This resource model follows the [LLVM gfx1151 VGPR allocation rules](https://www.llvm.org/docs/doxygen/AMDGPUTargetParser_8cpp_source.html),
[LLVM WGP workgroup/LDS limits](https://llvm.org/docs/doxygen/AMDGPUBaseInfo_8cpp_source.html),
[AMD's WGP topology](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/7.13.0-preview/conceptual/rdna/wgp.html),
and [HIP launch-bounds semantics](https://rocm.docs.amd.com/projects/HIP/en/develop/how-to/hip_cpp_language_extensions.html).
[Local command exits and hashes](../evidence/glm53-pv-head64-occupancy-r1/analysis.json).

At the saved 16K point, the source requests about 616 GiB of sparse value
payload across both head CTAs. Sharing those requests would halve the
*nominal* payload to about 308 GiB. This is a source traffic calculation;
the repeated reads can hit GPU cache, so it is not a measured DRAM saving
or a speedup estimate. The previous 32-head PV kernel took 8.056 seconds
in the `.155` trace; its recoverable fraction is unknown. A 512-thread CTA
may also reduce scheduling flexibility.

The same selected-value source geometry can be counted through the full
prompt, using 2,048 selected pool IDs plus `visible % 4` causal tail IDs per
sparse query, 512 F16 values per selected ID and eleven DSA layers. The
control launches two head CTAs that each request the value tile; head64
launches one:

| Physical prompt | Sparse query rows, all DSA layers | Control logical value requests | Head64 logical value requests |
| ---: | ---: | ---: | ---: |
| 16K | 157,696 | 616.451 GiB | 308.226 GiB |
| 128K | 1,419,264 | 5,548.061 GiB | 2,774.030 GiB |
| 256K | 2,861,056 | 11,184.186 GiB | 5,592.093 GiB |
| 1M | 11,511,808 | 45,000.936 GiB | 22,500.468 GiB |

These are logical load requests under valid selected IDs, **not measured
DRAM bytes**; cache reuse and memory transactions are unknown. The 1M row is
source arithmetic, not an admitted prompt-plus-TG128 benchmark or fit proof.
Head64 removes half these source requests at every depth, but its share of
whole-model time can shrink as all-row index work grows. The `.155` sparse-PV
fixture includes a 128K boundary case of 17 queries, which is component
numerical evidence; it is not a full original-model 128K curve.
[Reproducible source/hash audit](../config/glm53-pv-head64-depth-traffic.json)
and [generator](../tools/glm53-pv-head64-traffic.py).

The local candidate and a composed lossless benchmark build both succeed
with GPU visibility masked. The [r3 grouped gate](../config/glm53-source-import-final-gate-r3-plan.json)
froze this fourth arm and its same-window lossless comparator. At import time,
no GPU numerical fixture, original-model integration or performance run had
been made. The proposed gate would
first compare the existing sparse-PV numerical fixture and all 129
original-model F32 frontier arrays against the saved lossless control, then
measure the unchanged physical 16K IDs, PP and TG in the same window. A
regression or quality mismatch leaves the option OFF.

[Source and code-object receipt](../config/glm53-pv-head64-import.json),
[local ownership and build evidence](../evidence/glm53-pv-head64-local-r1/mapping-check.json),
[pinned two-pass Kyojin reference](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/modules/attention_fn/dsa_triton.py#L462).

The later canonical .157 single-sample 16K comparison measured 284.971
prefill tokens/s for the lossless plus head64 arm versus 269.832 for the saved
index control and 272.096 for lossless imports alone. That is +5.610%
versus control and +4.732% versus imports on this physical input. Decode is
11.889 versus 11.896 tokens/s for control; all 128 output IDs match. The
window's collection hashes, independent review and five-lease strong closure
pass. These rates do not establish repeatability or long-context gain, and
the option remains default OFF pending those gates.
[Rate result](../config/glm53-lossless-rate-157-r3-results.json).

The sparse PV loop caps selected keys at 2,051 after 2K, so its 128K/16K
query-row count grows 9.0x. The index scorer's complete score cells grow
65.0x over the same prompt depths. The 16K head64 gain therefore cannot be
assumed to persist as the same percentage at 128K; stage timing on the
original model is the next useful long-context diagnostic.
[Source-count audit](../config/glm53-16k-timer-long-context-audit.json).
