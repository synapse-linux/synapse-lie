<!-- SPDX-License-Identifier: MIT -->
# GLM decode Q8 packed-weight traffic audit

The original GLM Q8_0 decode path is the retained Qwen vector kernel:
`mul_mat_vec_q_moe<Q8_0,1>` launches one 32-lane block per output row,
forms Q8_1 activations, uses the ROCm integer dot primitive, and performs a
warp reduction. The 16K/TG128 saved `.155` trace records 56,320 such Q8
calls. This audit joins their exact role counts with the original antirez
GGUF tensor geometries and the active `34 bytes / 32 weights` Q8_0 row rule.
It counts the **packed tensor footprint addressed once per call**, not the
device's measured DRAM traffic. Repeated header loads, cache hits, memory
transactions and occupancy are not in these traces.

The saved full-model 16K/TG128 profiler already separates activation packing
from Q8 vector execution. In decode, **all** activation-packing formats and
roles together take 0.121765 s across 65,664 launches, only 0.69% of the
17.685 s executor time; Q8 vectors take 5.654797 s across 56,320 launches.
Q8-only packing is a subset of that 0.121765 s. In prefill, all activation
packing takes 1.822 s, while dense Q8 I8 kernels take 7.374 s. The complete
memory-copy trace has no host-to-device copy record; after decode begins it
records 128 device-to-host copies totaling 0.001628 s. The profiler does not
record demand reads of mapped Q8 weights as copies. Weight reads, scale and
integer dot remain inside the Q8 kernel and cannot be separated from this
trace. [Offline phase/copy receipt](../evidence/glm53-q8-graph-cost-offline-r1.json).

## ROCm arithmetic and weight placement

Q8 time does not mean that LIE bypasses ROCm. The frozen `.157` binaries
contain native `v_dot4_i32_iu8` in Q8 decode and
`v_wmma_i32_16x16x16_iu8` in dense Q8 prefill, as verified below. The
remaining question is whether their original packed weights are delivered
efficiently. `session.c` maps the complete GGUF; `numeric.hip.inc` registers
that mapping with `hipHostRegisterMapped` and obtains a device pointer. Each
tensor is a view of the registered range. State and workspace instead use
`hipMalloc`. Thus both arithmetic and weight access use HIP/ROCm, but the
weights are not copied into a separate `hipMalloc` allocation.

AMD [documents mapped page-locked memory as a zero-copy option for integrated
GPUs](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/performance_guidelines.html#memory-throughput-optimization)
and [defines the `hipHostRegisterMapped` device-pointer contract](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api/modules/memory_management.html).
On this APU, a device allocation is therefore **not automatically faster**:
the CPU and GPU share physical memory. Neither those API descriptions nor
our launch trace establishes cache policy, actual DRAM transactions, page
residency or the effective bandwidth of this particular file mapping.
`hipMemAdvise` is documented for managed allocations; applying it to the
registered GGUF is not a proven substitute for measuring the mapping.

The original catalog fixture contains **450 Q8_0 tensors, 7,023,919,104
bytes (6.542 GiB)**. The autoregressive path excluding MTP layer 45 uses
**6,872,399,872 bytes (6.400 GiB)**. KDA value and output alone total
2,424,307,712 bytes; the shared gate/up/down matrices total 1,149,763,584
bytes including MTP. These are unique encoded tensor extents, whereas the
6.198 GB per decode token below counts repeated logical visits. Duplicating
every active Q8 tensor would add up to 6.400 GiB to the existing full-file
mapping. The nominal 1M memory envelope has only 18.659 GiB left before
driver, page-cache and other costs, so this is not a default memory policy
or a demonstrated 1M fit. [Catalog-only inventory](../config/glm53-q8-placement-audit.json),
[memory envelope](GLM53-LONG-CONTEXT-MEMORY.md).

The subsequent admitted component used the **same original Q8 bytes,
kernel image and output oracle** with two allocation placements on 28
original tensors across KDA output/value, DSA output, shared FFN and the
vocabulary head: registered mapping versus `hipMalloc` plus one untimed copy.
Rotate enough distinct weights to
avoid a cache-resident microbenchmark, retained all outliers, and recorded
both kernel time and allocation/copy cost. All 28 outputs match, but the
[complete result](GLM53-Q8-PLACEMENT-RESULTS.md) finds no consistent material
copied-weight gain and identifies a measurement-order confound in the
shared-expert medians. A full-model mirror therefore lacks a component
benefit to justify its memory cost; measured 128K/256K headroom would also
be required. The original [component contract](GLM53-Q8-PLACEMENT-COMPONENT.md)
and [offline role priority join](../config/glm53-q8-placement-priority.json)
remain available. The saved 16K prefill trace puts dense Q8 at 7.374 of 62.902
GPU-kernel seconds (11.7%), behind routed IQ2/Q2 (28.7%) and sparse PV
(12.8%). Q8 remains a meaningful decode target, but a Q8-only prefill fix
cannot explain the entire gap to Kyojin. The original audit itself made no
GPU run; the later component measurement is linked above.

Reproduce the catalog count without opening the model:

```sh
python3 tools/glm53-q8-placement-audit.py \
  --catalog tests/data/glm53-tensors.json \
  --output config/glm53-q8-placement-audit.json
```

| Q8 role | Logical packed bytes over 128 tokens | Diagnostic GPU kernel time | Logical bytes / time |
| --- | ---: | ---: | ---: |
| KDA output | 155.156 GB | 0.812 s | 191.0 GB/s |
| KDA value | 155.156 GB | 0.721 s | 215.3 GB/s |
| DSA output, other 1,407 calls | 100.324 GB | 0.511 s | 196.3 GB/s |
| Vocabulary head | 86.277 GB | 0.379 s | 227.5 GB/s |
| Shared expert gate + up | 95.832 GB | 0.535 s | 179.0 GB/s combined |

Across every Q8 role, the addressed packed footprint is **793.390 GB** over
128 tokens, or **6.198 GB per token**. Excluding the one 1.403-second DSA
output call *only for diagnosis* leaves 793.319 GB over 4.252 s of Q8 kernel
time, a 186.6 GB/s logical quotient. The outlier and all original PP/TG
measurements remain unchanged. The large roles have similar quotients,
consistent with weight reads being important; these numbers alone cannot
prove a DRAM-bandwidth limit or predict a speedup from code changes.

The source already uses the integer dot path, so replacing scalar multiplies
is not an untried fix. Kyojin's multi-projection GEMV is conceptually
transferable, but LIE already launches both original-weight projections
after one shared input pack. Shared expert gate plus up totals only 0.535 s:
even deleting both kernels at zero cost would remove just
3.03% of the saved 17.685-second decode. A real fused kernel must still read
both weight matrices. The earlier Q2 four-row Q8 component gave no general
speedup on its four tested shapes; GLM's generic four-row template would put
four row sums sequentially in one warp, so neither result justifies a blind
dispatch switch.

Calling a different ROCm library is not by itself a Q8 decode optimization.
This HIP kernel calls `__builtin_amdgcn_sudot4`; its inspected gfx1151 code
object emits native `v_dot4_i32_i8` in the inner loop. The original Q8_0
weights also carry a separate scale for every 32 values, which the kernel
applies after the integer dot. AMD's rocWMMA int8 matrix interface uses at
least 16×16 tiles; a single-token vector would need padding or enough
independent requests to fill its second dimension. Its current published GPU
support list does not name gfx1151. These are compatibility and geometry
reasons to prototype and time any rocWMMA alternative instead of assuming it
beats the current native dot4 path. The source trace has no DRAM, cache or
stall counters, so the 6.198 GB/token packed footprint remains a logical
read count, not proof of a memory-bandwidth bottleneck.
[AMD rocWMMA type/tile reference](https://rocm.docs.amd.com/projects/rocWMMA/en/docs-7.14.0/api-reference/data-type-support.html),
[AMD supported GPU list](https://rocm.docs.amd.com/projects/rocWMMA/en/docs-7.14.0/install/source-build.html).

### Why a plain hipBLASLt INT8 GEMM is not the original Q8 projection

The separate hipBLASLt library has supported gfx1151 on Linux since ROCm
6.4.2, and its type catalog includes INT8. That is a useful possibility for
ordinary dense INT8 matrices, but it does not establish an available fast
solution for this original GGUF format. The selected LIE prefill body already
uses native `v_wmma_i32_16x16x16_iu8`. For each 32-value K block it computes
an integer dot, multiplies by **both** the F16 Q8_0 weight scale for that
output row and the F32 Q8_1 activation scale for that token, and only then
adds the F32 result to the output. In symbols, its contract is
`y[t,m] = sum_b (dW[m,b] * dX[t,b]) * dot32(qW[m,b], qX[t,b])`.

A single ordinary INT8 matrix product sums the `dot32` terms before its
output scale. For block scale products 1 and 2, partial integer dots
`(1,0)` and `(0,1)` both sum to 1 but require final outputs 1 and 2.
An output-only epilogue cannot recover which block contributed. hipBLASLt's
documented 32-element block-scale mode is
restricted to listed low-bit floating-point input types and UE8M0 scales;
it is not a documented match for the original INT8 codes with independent
F16/F32 per-block scales. This is an arithmetic and layout mismatch, not a
claim that hipBLASLt or gfx1151 lacks INT8 support.
[AMD hipBLASLt gfx1151 release note](https://rocm.docs.amd.com/en/docs-6.4.2/about/release-notes.html),
[data types](https://rocm.docs.amd.com/projects/hipBLASLt/en/docs-7.2.4/reference/datatypes.html),
[matmul and block-scale contract](https://rocm.docs.amd.com/projects/hipBLASLt/en/docs-7.2.4/reference/api-reference.html).

Splitting the K dimension into ordinary 32-value GEMMs would require 128
partials for the saved `N2048/K4096/M8192` shape and 256 for
`N2048/K8192/M4096`. Materializing all INT32 partial output matrices would
write 8 GiB per **single** projection of either shape, versus a 64 or 32 MiB
final output. Streaming them instead avoids that peak but still requires
128/256 library operations and a separate scaled accumulation. These are
hypothetical source counts, not measured device traffic. Unpacking every
active Q8 tensor to F16 would allocate 12.048 GiB in addition to the still
mapped GGUF under the current session policy; F32 would allocate 24.096 GiB.
Either route changes the numerical path and needs independent quality and
memory-fit evidence. The next credible Q8 prefill experiment should therefore
screen the **existing fused W8A8** tile/staging choices on the two frequent
shapes above, then demand a measured whole-prefill gain. The higher-cost
IQ2 pair, sparse PV and high-context index remain the primary priorities.
[Reproducible geometry and limits](../config/glm53-q8-library-contract-audit.json).

An offline gfx1151 codegen check resolves an apparent source ambiguity.
`vendors/hip.h` defines both `RDNA3` and `RDNA3_5` for this target; the
`RDNA3` branch in `ggml_hip_dp4a` therefore selects `sudot4`. In the
available local scalar executable, the Q8 vector body contains two native
`v_dot4_i32_i8` instructions in its inner loop, with 18 VGPR, no private
spill and no allocated LDS. The inspected code object matches bundle 1 of
the executable's ten embedded gfx1151 bundles byte for byte; bundle 0 is
another translation unit. The Q8 kernel also uses a 64-bit weight-address
multiply per loop; changing that arithmetic may affect addressing cost, but this disassembly
does not establish a speed gain. The saved r1 source archive matches the
current relevant source hashes. The exact r1/r2 candidate device image is
not retained here, so the opcode claim is for the available scalar image,
not a direct disassembly of that candidate.

The later **frozen `.157` r3 benchmark executables are retained**, with hashes
matching their admission plan. An offline extraction of their embedded gfx1151
code objects finds the same 812-byte Q8 decode vector function in all three
arms, byte for byte. That function contains two native
`v_dot4_i32_iu8 ... neg_lo:[1,1,0]` instructions in its static inner loop.
The `iu8` opcode and signedness modifiers are the exact form in these r3
images; the preceding `i8` observation belongs to the different scalar image.
Each r3 executable also contains the same three byte-identical W8A8 dense
prefill kernels, each with 32 static `v_wmma_i32_16x16x16_iu8` instructions.
This directly rules out an uncompiled scalar Q8 dot path in those retained
device images. The source launch paths and saved Q8 launch trace support their
use in the model, but static ISA alone cannot attribute runtime, stalls or
memory traffic. In the same-window r3 comparison, prefill changes from
269.832 to 284.971 tokens/s while decode stays 11.896 to 11.889 tokens/s;
the four inspected Q8 function bodies do not change. That single ordered
sample does not establish statistical repeatability or the cause of the
prefill change. [Frozen-image audit](../evidence/glm53-q8-frozen157-isa-r1.json),
[reproducible offline extractor](../tools/glm53-audit-q8-frozen-device.py),
[same-window rate result](../config/glm53-lossless-rate-157-r3-results.json).
Reproduce without opening the model or running the GPU:

```sh
python3 tools/glm53-audit-q8-frozen-device.py \
  --plan run/glm53-lossless-rate-157-r1/bench-ready/plan.json \
  --binary-dir run/glm53-lossless-rate-157-r1/bench-ready \
  --output evidence/glm53-q8-frozen157-isa-r1.json
```

An isolated local gfx1151 build also tested a Q8-only uniform loop for
widths divisible by 256, retaining the original loop for the 128-wide tail.
The unchanged local control emits the same complete Q8 function instruction
bytes as the saved scalar image. The candidate reduces the selected steady
loop from 33 to 29 instructions, but still has four global loads, two native
dot4 operations and the 64-bit weight-address multiply per iteration. Its
complete Q8 function grows from 151 to 241 static instructions because it
also contains the fallback, and register use rises from 18 to 20 VGPR with
no spill. Enumeration of all 65 accepted Q8 one-row widths preserves each lane's
block order. This is a static screen only; it gives no numerical or latency
result and does not justify changing the active dispatch. The larger paired
IQ2/PV prefill costs and long-context index work remain ahead of this loop.
[Reapplicable experimental patch](../experiments/glm53-q8-uniform-loop.patch),
[code-object and geometry receipt](../evidence/glm53-q8-uniform-loop-static-r1.json).

A second isolated gfx1151 screen tested whether the Q8_0 reader's two
16-bit pieces per 32-bit word could be replaced with an unaligned-safe
`__builtin_memcpy` word load. The pinned control and candidate both compile
without spills and use 18 VGPR. The original compiler **already combines**
the source halfword reads into a 64-bit global load. The candidate still has
four global loads, two native dot4 operations and one 64-bit weight-address
multiply in its 32-value inner loop. Its loop grows from 33 to 34 assembly
mnemonics solely through an additional scheduler-delay instruction; the
other opcode names are identical. This eliminates a proposed load-count gain
before GPU testing. The active kernel is unchanged; no numerical, latency or
rate result is claimed. [Reapplicable patch](../experiments/glm53-q8-wordload.patch),
[masked build and opcode receipt](../evidence/glm53-q8-wordload-static-r1.json).

A third local, GPU-masked screen changes only the original Q8_0 one-row
vector loop's address calculation. It starts at the same weight and Q8_1
activation blocks, then advances their pointers by eight blocks only when
another block is in range. The Q8 dot, scale, accumulation and reduction
expressions are unchanged; the 65 accepted Q8 widths and all 32 lanes visit
the same block indices. The local control's complete function encoding
matches the earlier retained control. On gfx1151 the candidate removes the
per-iteration 64-bit weight-address multiply, but adds pointer increments:
the selected steady loop has **32 rather than 33** static instructions, the
complete function 149 rather than 151, VGPR use 15 rather than 18, SGPR use
26 rather than 24, and neither image spills. Both still use four global loads
and two native dot4 operations per iteration. This is a small static result,
with no GPU numerical or performance run; it does not reduce weight traffic
and stays outside the active model path. [Reapplicable patch](../experiments/glm53-q8-pointer-step.patch)
and [code-object receipt](../evidence/glm53-q8-pointer-step-static-r1.json).

For GLM decode, measure a Q8 change against its unchanged one-row control
on the large KDA output/value and DSA output shapes first, with exact output
and full-model gates. Pursue a change that reduces repeated weight reads or
improves memory transactions without altering the original Q8_0 values;
simple launch fusion and bit-operation rearrangement have narrower evidence.
No GPU run, model read or new benchmark is part of this audit.

Reproduce the source calculation:

```sh
python3 tools/glm53-q8-logical-traffic.py \
  --roles config/glm53-decode-q8-role-attribution.json \
  --output config/glm53-q8-logical-traffic.json
```

[Full roles, geometry, source hashes and limits](../config/glm53-q8-logical-traffic.json),
[offline validation receipt](../evidence/glm53-q8-logical-traffic-validation.json),
[gfx1151 source and codegen audit](../config/glm53-q8-gfx1151-codegen-audit.json),
[gfx1151 codegen validation](../evidence/glm53-q8-gfx1151-codegen-validation.json),
[Q8 role timing](GLM53-DECODE-Q8-ROLES.md),
[paired same-binary timing](GLM53-PAIRED-STALLS.md),
[Q2 four-row component result](Q2-DECODE-128K.md),
[Qwen port provenance](../config/glm53-qwen-quant-port.json).
