<!-- SPDX-License-Identifier: MIT -->
# R674: qualified IQ2 header reuse reaches the shared model caller

The exact R671 numerical object, GPU-qualified in R673, is now linked to the
same C17 model owner for bench, server and captured-bench clients. This closes
source/build integration only. No original-model GPU command, PP/TG result or
normal-default promotion is claimed by R674. Normal R654 remains selected.

## Actual caller and unchanged work

The existing shared `Executor::MoeExperts` gate/up lambda still selects the
feature-wide producer using the original C17 target, format, geometry and
ordinary-prefill policy. Its selected branch now calls
`lie_qwen_iq2_header_reuse_model_submit`. That owner reuses the same BN128
selector and qualified physical 2K–8K, chunk2048 scope. Dimensions do not infer
session phase. Unsupported qualification envelopes retain the original
feature-wide entry; native64 tails and all other executor paths are untouched.
The private environment comparison is `LIE_DIAG_IQ2_HEADER_REUSE=0/1` in one
executable, not a public optimization switch or a normal default.

Both eligible arms query residency of the same retained candidate. The wrapper
borrows the exact original request, weights, activation, maps, output and
stream. It adds no allocation, weight mirror, wait, numerical conversion or
thread. An accepted producer failure returns directly, without native retry.
Existing ordinary-AR, non-MTP, non-speculative, no-vision and steering guards
remain at the same common executor boundary. Session signatures are unchanged.

The object SHA256 is
`dabb61ce0b56622c54e48ab2e33f9b759d3a8862fc849e80026145d0ebc2f115`.
Its complete numerical image remains
`42f1791b5e07e3fe58b67838c9ecc8a022b8aa0a0f1b71283dc0efac9f2cd4ab`.
The import helper pins this qualified instance internally, rejects a different
object, and never schedules its numerical source for recompilation. The C++20
residency bridge is compiled host-only and adds no device module.

## Executed CPU, composition and link checks

All three focused CTests pass: normal C17 owner, ASan/UBSan with leak detection,
and the actual canonical source recipe. Each owner mode checks eight admitted
arms, 52 native fallback recordings and 20 null/binding refusals, exact borrowed
pointers/stream, equal residency and failure propagation without retry.
These recorders are CPU contracts, not inference or numerical GPU evidence.
The recipe reverses exactly its two declared edits to recover the normal
executor byte-for-byte and refuses wrong target, nonoptimized format and a
second diagnostic axis. The actual runtime leaf configures successfully and
selects the C17 source, host-only bridge and retained external numerical object.
Four actual object refusals cover absent, relative, wrong-byte and symlink inputs.

The real shared executor and C17 submit source compile. Bench, server and
captured bench actually link and pass GPU-masked build-info/help. Each contains
one definition of all three new entry points and the same HIP fatbin. All 37
current normal GPU images and every unrelated model-archive member remain
byte-identical; exactly the qualified R671/R673 image is added. The independent
verification re-extracts these complete images and checks the actual client,
archive and source bytes. This is an incremental build, not a clean full rebuild.

Three setup failures remain with their actual exit1: an initially wrong CPU
source path, an unnecessary core translation unit introducing an unrelated
link dependency, and the residency bridge missing the explicit HIP half-type
include. The C17 recipe was reduced to its actual inline-policy dependencies;
the bridge now includes `hip_fp16.h`. Successful executor/C17 objects were
retained rather than rebuilt. The final CPU, bridge, runtime and link checks
pass. No numerical-object failure or GPU run occurred in these attempts.
Observed local peak CPU temperature is 91.000 C under the 98 C local bound.

## Remaining measurement

Freeze a fresh bounded model window against the latest actual release, with
live boot/registry/KFD/model-stat/resource checks. Trace the actual OFF/ON
launches and both loaded images; keep every unchanged path and full output
guard. Then run matched ordinary C1 AR corpus-walk PP2048/chunk2048/TG128
through physical 2K/4K/6K/8K, including process warmups and all ABBA samples.
Measure full-model overhead and rates; do not convert R673 milliseconds to t/s.
Further contexts and automatic normal delivery remain independent gates.
MTP optimization remains paused and the larger PP/AR objective stays open.

[Actual GPU operator result](IQ2-HEADER-REUSE-COMPONENT-R673.md).
[Latest complete model table, for the preceding Q2 experiment](Q2-REUSE4-MODEL8K-R662.md).

[R677 actual original-model follow-up](IQ2-HEADER-REUSE-MODEL8K-R677.md) closes the model-launch and2K..8K PP/TG test gate. All147hashes/replay/retirement pass;the small mean PP rise has opposite AB/BA signs,so normal admission is not established. Earlier checkpoint-time pending fields remain historical.
