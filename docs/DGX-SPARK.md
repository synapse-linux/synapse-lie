# DGX Spark engine port

`feature/dgx-spark` starts from `develop` and incorporates qualified checkpoint
`07427b1`. The owned C17/CUDA text engine executes all 48 original layers
through the shared session/generation/physical-token benchmark path. The
[latest complete-model comparison](DGX-HC-FUSION.md) qualifies small-row HC
fusion but establishes no throughput gain. GPU sampling, graph replay, native
batching and tokenizer/production HTTP binding remain; HTTP still uses the
transitional Gufo provider. This engine is the implementation reference for the
Qwen3.8 Spark path; its ModelOpt weight binding is not yet adapted to the
Antirez Q2 checkpoint in this branch. MTP/vision belong to another fork. Source,
builds and evidence remain in persistent linked worktree and isolated remote
capsules.

The [TensorFold extraction](TENSORFOLD-EXTRACTION.md), [C17 shard/affine4 loading](WEIGHTS.md)
and [numerical qualification](CUDA-QMM.md) document earlier stages. The platform
preparation records below describe those stages; they are separate from current
complete-model generation evidence, general quality and performance acceptance.

## Platform facts and consequences

NVIDIA lists GB10 with a 20-core Arm CPU, 128 GB unified LPDDR5x and 273 GB/s
memory bandwidth. GB10's compute capability is 12.1. Sources:
[hardware guide](https://docs.nvidia.com/dgx/dgx-spark/hardware.html),
[compute capability](https://developer.nvidia.com/cuda/gpus).

The NVIDIA build guide uses CUDA architecture `121-real` and recommends CUDA
13.0 or newer for the described cross-build route. Those are future numerical
provider settings, not switches that turn the current HIP provider into CUDA.
Source: [NVIDIA build guide](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/compilation.html).

Shared physical memory is one budget: model buffers, active state, RAM prefix
checkpoints, I/O staging, driver workspaces and the OS compete for it. Do not add
host and device free memory as two independent pools. NVIDIA also warns that
`cudaMemGetInfo` does not account for all reclaimable memory. Admission must
retain both observations and explicit accounting rather than treating either
number as a memory-fit guarantee. Source:
[UMA guidance](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/optimization.html).

Unified system memory does not make every CUDA allocation coherently CPU/NIC
accessible. NVIDIA documents that the relevant GPUDirect RDMA paths are not
supported on Spark and requires capability checks. Keep completed host staging
for SSD checkpoints; do not assume GPUDirect Storage, RDMA or SSD-backed active
KV from the presence of ConnectX-7. Source:
[CUDA porting notes](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/cuda.html).

ARM's weaker memory ordering makes synchronization part of qualification. The
current core uses pthread mutexes and C atomics; an x86 pass does not establish
ARM race freedom. Do not introduce volatile-based synchronization or extra
threads as a portability fix. Source:
[memory ordering](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/memorder.html).

## Existing build boundary

The headless C17 core already avoids protocol and GPU libraries. The opt-in
Gufo provider uses HIP device copies/quiescence, ROCm BLAS and a Qwen recipe
fixed to `gfx1151`. The original pinned Gufo top-level build requires Linux
x86-64; its model target uses wave64, AMD builtins and inline ISA. A metadata
audit verified all 1019 original files against LIE's existing upstream manifest,
without modifying them. This is source provenance, not an ARM or GPU test.

`cmake/LiePlatform.cmake` now provides:

- Default `portable`: preserves the ordinary C core/protocol composition.
- Explicit `dgx-spark`: requires Linux AArch64, little-endian, LP64 and a compiler
  that actually defines the target macros. A processor label alone is refused.
- Explicit rejection of the pinned HIP provider/header check for the Spark
  profile; runtime builds also reject non-x86 Linux targets before dependencies.

There is no fake CUDA provider, no CPU model fallback and no unused public
platform ABI. The profile name is a target check, not proof that the host is GB10.
HTTP/bench behavior, engine scheduling, executor/state layouts and metrics are
unchanged by this build preparation.

## Prepared builds and checks

Presets configure Debug, GPU provider off, and at most two build jobs. Use
`host-core` / `host-core-asan` for editing-host fixtures. The ARM presets are
`dgx-spark-core`, `dgx-spark-core-asan` and `dgx-spark-protocol`; they use Unix
Makefiles so they do not depend on Ninja, absent from `.158`'s observed PATH.
They do not install dependencies or configure CUDA.

On an admitted ARM host with its existing compiler/dependencies:

```sh
cmake --preset dgx-spark-core
cmake --build --preset dgx-spark-core
ctest --preset dgx-spark-core
```

The protocol preset additionally requires the existing libuv/json-c/llhttp/curl
and crypto development packages. Native headless core checks now pass on `.158`,
including ASan/UBSan; the protocol preset has not been exercised there.
These qualify synthetic contracts only. `make spark` configures and compiles the
native CUDA Qwen engine for SM 12.1 using the existing CUDA 13 compiler, with at
most two build jobs. It builds the headless physical-token client and does not
execute a model or build the HTTP server. The `dgx-spark-cuda` preset selects the
same engine profile. Ordinary CTest never launches GPU operators.

`tests/test_platform_config.py` checks wrong platform/provider combinations and
rejects a toolchain that merely labels the x86 compiler as ARM. It retains actual
configure exits, including expected nonzero refusals. The metadata inspector has
synthetic malformed/duplicate JSON, file/shape bounds, overlap, index membership
and Hugging Face symlink tests. No tensor payload is a fixture.

All local build/test commands in this fork use a thermal supervisor: at most
`-j2`, refusal/owned-child stop at 85 C or a lower sensor limit, no power/fan/clock
changes. A local pass is not ARM64, CUDA or model evidence. The verification
receipt is recorded in [PROGRESS.md](PROGRESS.md).

## Shared contracts for the SSD/core thread

Do not transfer the live-process RAM state domain to disk as stable identity.
Stable identity must include model/checkpoint representation, KV dtype and
packing, numerical provider/build and context/rotary profile. The CUDA affine32
and rotated-int8 KV paths are distinct from the current HIP GGUF/F16 layout.
Portable descriptors do not imply cross-provider payload compatibility.

Keep generic I/O/resource accounting in C17 and model row-ID/layout logic in a
model module. Prefix persistence writes complete immutable state; PLE SSD
access reads sparse immutable weight rows. Both may use a future shared bounded
I/O service, with different namespaces, identities and cancellation lifetimes.
GPU copies belong to the sole device owner, HTTP only translates requests/events,
and direct benchmark/chat/eval must consume the same core.

## Hardware coordination

On 2026-10-02 the operator explicitly dedicated `.158` to this worktree only.
This assignment supersedes the earlier pending ownership handover: main/Q2
thread acknowledgement is not a prerequisite for this fork's target work.
The existing `.157` leases remain host-specific and are not used on `.158`.

Fresh host/process/GPU/memory observations and a host-local nonblocking lease
still precede GPU execution, heavy I/O or remote GPU builds, preventing this
fork's own jobs from overlapping. Keep read-only model input and isolated,
persistent LIE source/build/cache/evidence roots. The existing TensorFold service
on port 8000 is the reference; preserve its configuration, local recipe edits
and writable cache. Dedicated hardware does not make its active workload a clean
performance baseline for a simultaneous LIE run, or authorize foreign process
termination, installation, tuning or deployment. Record coexistence or an
explicit reference lifecycle before attributing any performance result.

The inter-thread connector in this session currently fails at its saved local
endpoint; that communication fault is independent of `.158` ownership and does
not block offline development or properly admitted target work. Shared-core API
integration still needs compatible contracts and isolated changes.

The same-format index/shard reader, typed Qwen configuration, affine32 host
staging/packing and dense/grouped-expert CUDA primitives are implemented. The
native metadata probe accepts all 3747 tensors in the real 22-shard snapshot;
MoE gate/up/down also pass selected original-weight operator tests; the
[C17 composition](CUDA-MOE.md) now verifies the complete first-layer MoE branch
with the original router and all 513 expert entries. The
[DeltaNet state/operator port](CUDA-GDN.md) also passes native synthetic
continuation, accepted-prefix reconstruction and memory/race checks through a
C17 asynchronous composition. Its [original-weight branch](CUDA-GDN-BLOCK.md)
now includes both projections and model-specific loading with native numerical,
chunk/graph and memory/race checks. The [HC primitives](CUDA-HC.md) add C17-owned
normalization/readout/writeback with native synthetic numerical, chunk/graph and
memory/race checks. Its original HC weight binding and normalization-convention
detector pass native first-layer attention/MLP and final-mixer tests. The complete
graph includes attention/QSA/RoPE, GDN, MoE, HC, PLE and vocabulary head; original
text generation and small-row fusion are qualified separately from performance.
PLE uses a fixed C17 read pool and sessions support int8 KV. The full recipe
target still requires repeated matched long-context/concurrent measurements and
the remaining base-engine fast paths/client integration; MTP/vision remain with
the other fork.
