<!-- SPDX-License-Identifier: MIT -->
# Original-code Q2 weight panels — R549 preparation

Status: private source/CPU/ISA preparation passes. Actual GPU packing,
numerics,graph binding,complete cold/warm timing and model admission remain
unverified. R509/R520 remains selected;MTP stays paused. No speed claim.

## Paid stage and distinct mechanism

Retained R508 first2K:48 Q2-down calls151.127138ms,within378.228494ms routed
experts/preparation and1222.283691ms total. Reached stored Q2_K down is
M2560/logicalK640/physicalK768,BM128/BN48/BK2,256threads/wave32. C17 remains
the eligibility/grid owner;the normal entry and caller are unchanged.
This is P03 original panel delivery,not a new roadmap family.

One change: permute original84-byte Q2 superblocks into128-feature-row
panels in global memory. Each superblock panel has8192code,2048scale and
512d/min bytes. Three panels total32256bytes/128rows,identical to original
storage. All codes,scales,d/min and unreached tail padding are retained;
no decoded F16/F32 mirror,new quantization or changed weight choice. The
native decoder then reads exactly the same raw words through new addresses.
Its original shifts,F32 affine boundary,rounded F16 operands,WMMA order,
existing F16 output,inverse scaling,tail stores,LDS layout and barriers stay.

This differs from R433 temporal raw reuse,R524 compact LDS and R446 fixed
runtime arguments. Those results remain evidence for their own mechanisms;
none tested this global original-byte layout. Native fallback remains intact.

## Exact byte/memory/preparation price

Each expert is645120bytes;512experts330301440bytes(315MiB),same mirror size.
Keeping mirrors for all48layers would add15854469120bytes(14.765625GiB);
this upper bound is not a memory-fit or residency qualification. A bounded
C17 model/cache owner is still required before model integration. Original
model files remain read-only;this source block accesses no model payload.

The pack is a GPU integer word permutation,one CTA/128feature rows,not a
model forward. A full512expert cold pack reads and writes at least660602880
logical bytes,which must be charged. Native and candidate consumer payload
requests remain760bytes/output row,unique original used bytes212. There is
no fewer-request-byte claim. At base alignment0,the low-code source address
bins across1600warp-stage groups change30400to6400;high codes likewise,
scale25600to6400,d/min25600to1600. Six base alignments were checked. These
are logical64-byte address bins,not physical cache transactions/DRAM traffic,
achieved bandwidth,occupancy or predicted speed.

## Source/CPU/ISA checks

Four CTests pass(normal and ASan/UBSan/LSan map/binding). The independent
byte-coordinate oracle checks1290240bijective bytes,three synthetic banks,
1228800native-versus-panel source fetches and all512expert boundaries. This
proves the tested integer layout,not numerical GPU output or model quality.
Tests compile the literal pack and consumer entries:12consumer/2pack actual
arguments,stream and grids,27bad requests/views and both launch failures.
Five global-flag/mixed-axis compilations refuse. First host-only pack recorder
alias failure is preserved;actual HIP source needed no change to resolve it.

All42selected complete GPU functions and metadata remain byte-exact. Removing
only new private conditionals restores the entire original header byte-exact.
The native public launcher and C17 selector are unchanged. Native/candidate
matrix ABI stays12args/96bytes,LDS18560,barriers8,WMMA12. Candidate100VGPR/
42SGPR versus96/38,2665packets versus2641;both zero scratch/spills. The integer
pack uses20VGPR/11SGPR/noLDS/no barriers,147packets/two args. These static costs
are charged,not treated as performance proof. [Resources](Q2-WEIGHT-PANEL-R549-RESOURCES.csv).

## Next qualification boundary

Link the saved objects without rebuilding shaders. Reuse the original complete
Q2 array and FP64 oracle;add complete raw pack/source/mirror/guard checks and
actual pack-to-consumer dependency/12+2argument/image gates. Measure pack alone,
pack+consumer cold,and resident consumer separately,with identical operands,
banks,conditioning,warmups and balanced orders. Include original routing/count
cohorts;do not select an envelope after seeing its timings. A real warm benefit
needs a bounded shared C17 mirror lifetime and original PP2048/chunk2048/TG128
through256K/AR qualification before any normal promotion. Cold preparation and
extra memory may outweigh the consumer gain. No future-input preparation or
unaccounted mirror reuse is permitted.

Local GPU masked,nice10/max2jobs,peak84.25C/98;sanitizers outside sandbox.
No .157 command,GPU/model access,stage,FD/lease/waiter/reservation/future grant.
R548 remains the latest actual release;no fresh remote availability claim.
