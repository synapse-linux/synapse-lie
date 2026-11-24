<!-- SPDX-License-Identifier: MIT -->
# R710: private wholly-masked-QK tile pruning

This block implements, compiles and CPU/static-tests a distinct part of R432's
reuse-preserving proposal. Its later [actual GPU test R711](ATTENTION-QK-PRUNE-R711.md)
passes exact numerics but regresses in every cell. The preparation itself has
no GPU timing or model PP/TG; normal R654 remains selected.

The retained R702 original-model profile prices the late sparse attention
instance at166.589499ms/chunk2048,9 calls/chunk on its full-prefix average.
R432's historical48 masks have2.597-6.846% wholly masked row tiles; those
counts are not a current histogram, dynamic instruction count or speed estimate.
R637 was already completed by R638/R639/R641; that staging hypothesis was not
missing and is not retried. QK-only work removal is a different axis.

Four integer producers test each query against the current four gathered
selection blocks, respecting original order, ratio4, causal visibility,
incomplete tails and nonlive queries. Their four flags occupy16 new LDS bytes
and use the existing post-K block barrier. A row tile covers queries(0,1),
(1,2) or(2,3); only when both flags are zero is its eight-WMMA QK chain bypassed.
Scores are still explicitly zero-published, rather than left uninitialized.
K/V loads/reuse, tile order, softmax, PV including multiplication by zero,
all seven barriers and existing numerical formats remain their one shared
source. This is not new weight/activation compression or a new softmax.

The first count-bounded helper forced its addressable Tile to24 bytes of
private memory/thread, with actual scratch loads/stores despite zero reported
VGPR spills. That object was not run. A fixed four-iteration unroll retains
the same integer result and removes private memory. Initial source/ISA/failure
and corrected compile/tests remain separate.

| Static property | Native early | Candidate early | Native late | Candidate late |
|---|---:|---:|---:|---:|
| Used VGPR | 231 | 226 | 223 | 222 |
| SGPR | 41 | 45 | 41 | 45 |
| LDS bytes | 29744 | 29760 | 29744 | 29760 |
| Scratch/spills | 0 | 0 | 0 | 0 |
| Block-barrier sites | 7 | 7 | 7 | 7 |
| Static WMMA sites | 14 | 14 | 14 | 14 |

All seven native functions and full metadata are byte-exact against the
selected R654 archive/module; the qualifier imports that retained parent,
not the rebuilt sibling. The private module has two actual early/late
instances,256 threads,wave32 and the original328-byte kernarg surface.
Full-function disassembly binds the real conditional branch around exactly
eight QK WMMA and16 K-fragment LDS128 reads, before score stores. All six PV
WMMA sites and all barriers remain outside that conditional region. Forty-eight
mutated machine controls are rejected; no dynamic frequency/occupancy/speed
claim follows from these static checks.

Six CTests pass: visibility oracle, shared C17 span/geometry plan and exact
borrowed-entry recorder, each normal and ASan/UBSan/LeakSanitizer. Visibility
is independently enumerated over physical keys, partial query groups, sparse/
future/padding bits, empty work and depths through256K. Each entry mode records
120 actual calls over early/late/partial/last-only forms, rejects27 malformed
loans before enqueue, preserves stream/ten arguments and injected enqueue errors.
The underlying C17 owner supplies more than76million geometry/ownership checks
per mode. GPU remains masked during preparation, CPU limit98 C.

The implementation stays diagnostic and is not a model/server default. R711
separately records the full GPU arrays, graphs/images, operator timings,
independent saved replay and release. No model benchmark or quality claim is
substituted by these CPU and ISA tests; MTP optimization remains paused.
