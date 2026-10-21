<!-- SPDX-License-Identifier: MIT -->
# HC cooperative epilogue publication — October21

The complete synthetic HC up/mix operator is faster with parallel publication
of the two K16 accumulation chains. R204 measures a1.717% latency reduction
for materialized F32 input with Q8 publication and1.470% for deferred F32
normalization with F16 publication. Every measured pair is favorable in both
modes. This qualifies the component for shared-model integration; it does not
measure a model PP/TG gain or enable a product default.

| R204 operator,2048rows | Native ms | Candidate ms | Latency delta | Favorable pairs |
|---|---:|---:|---:|---:|
| Materialized norm, F32/F16/Q8 outputs |0.953432|0.937063|-1.717%|6/6|
| Deferred norm, F32/F16 outputs |0.933150|0.919434|-1.470%|6/6|

These are per-operator GPU event times, not tokens/s. Each arm executes eight
untimed three-bank graphs before its event window, then32 three-bank graphs
(96operators) inside the measured interval. Order alternates across eight
pairs per mode; the first two pairs are declared warmups. Every slow sample is
retained. Timed outputs are compared in full with the retained fixed-operand
reference after each pair. No power, clock, fan or driver setting changes.

The first protocol, R203, used12operators per arm without the per-arm graph
warmup. Its aggregate deltas were-2.085%/-0.464%, but only3/6pairs were favorable
per mode. The sign followed first/second-arm order. Those samples are preserved
and do not independently qualify a benefit. R204 changes only host timing;
the exact native and candidate numerical bodies are identical to R203.
No unique clock/cache cause for the earlier interaction is claimed.

The native kernel publishes the low K16 sum, synchronizes, adds the high sum
through LDS, synchronizes, then computes sigmoid/mixing and retires readers.
The candidate publishes both sums in separate LDS planes before one barrier.
Consuming lanes add low+high with the native F32 rounding, then execute the
same sigmoid, ordered FMA, existing RN-half copy and optional tiled-Q8 output.
Every reader retires before the next publication. Source arithmetic, GEMM
geometry, original F16 weights and global tensor traffic are preserved.

The compiled static barrier count is26->18, corresponding to eight fewer
epilogue barriers per tile. LDS grows24576->33280bytes. Both kernels use242VGPR
and zero private scratch; this is compiled resource evidence, not an occupancy
or achieved-bandwidth measurement. All42 native device functions and metadata
remain byte-identical to the retained R201 product. Captured graph nodes verify
the actual native/candidate function identities and512-thread geometry.

Each frozen window passes36cases,108full-array pairs,576independent FP64
witnesses(maximum absolute error5.432e-8),six changed-input graph replays,
16kernel-node bindings and96timed complete-output checks. Cases include
rows16/17/95/96/127/128/2047/2048/2049, zero/cancellation/subnormal operands,
guards and immutable inputs. The independent reader rejects108single-bit
array corruptions and576wrong numerical controls. Focused CTest passes the
reader and normal/ASan/UBSan binding checks. The initial local unsigned-literal
compile error and sandbox LeakSanitizer ptrace startup failure are retained
with their real exits; the corrected checks pass without weakening sanitizers.

Each window independently verifies20artifact hashes and replays all saved
arrays on CPU. Large raw arrays remain under the frozen remote run, with
their hash and replay receipt retained locally. R204 peaks at CPU78.5C/GPU61C.
Strong closure is
`2567b3f6ebf8fc21a92e8cbe9da5533f8ece685838342d435091876c9b6e2943`;
release is
`b8402533040b858cdc5c298ff2e83404558a250ca61f544d38bf661d2bb49e2a`.
Two external scans verify no owned process/group, empty KFD, unchanged model
metadata and the matching release registry tail. Standing owner FD waivers
apply; no held/released-five-FD claim or future grant.

The next gate is the actual `Executor::HcMixPrepared` shared bench/server
caller, scoped to qualified ordinary2048-row materialized-Q8/deferred-F16
branches. Preserve injection reuse, row/stage identities and native fallbacks.
Bind the exact qualified module, trace selected and excluded routes, close
per-kernel deltas, then run matched PP2048/TG128 corpus walks before default
admission. MTP optimization remains paused. The selected build remains
`build/q2-hc-moe-next-product-r201/synapse-lie-bench`, SHA256
`178aaea95bd15085bcc514e6a8e84689618c86f6eedc70efb67aa297840ada6a`.

[All samples, resources, hashes and closure](../../../../../development/validation/qwen-hc-mix-parallel-qualification-2026-10-21.json).

R205 now implements that shared caller as a default-OFF diagnostic. C17 checks
borrowed spans, exact2048-row qualification, publication mode and live injection
reuse before the GPU call. It publishes the same F16/Q8 row identities; native
paths handle decode, MTP, batched and other-shape calls. The complete build
preserves1235parent GPU bodies and1233metadata entries, while both added bodies
and ABIs match R204. Bench/server use the same module. All four source
compositions and three focused CTests, including ASan/UBSan, pass.

The owner extends actual-model qualification through128K. R207 is admitted with
64physical depths2K..128K by2K, unchanged canonical PP2048/chunk2048/TG128,C1AR,
noMTP. Two declared process warmup walks precede four measured ABBA walks;
two separate TG1 profiler walks check selection/geometry and per-kernel delta
closure at every depth. All samples and identical-output checks are retained.
No model speedup, regression envelope or product default is established yet.
R206's masked preflight catches a fixture timing-macro mismatch before admission
or GPU; that host-only correction and failure are retained. It does not change
the model binary, numerical body, benchmark implementation or measurement scope.

[Shared-caller build and pending128K gate](../../../../../development/validation/qwen-hc-mix-parallel-integration-2026-10-21.json).
