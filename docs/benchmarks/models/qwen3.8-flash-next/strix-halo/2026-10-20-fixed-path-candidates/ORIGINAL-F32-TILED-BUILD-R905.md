<!-- SPDX-License-Identifier: MIT -->
# Original-F32 tiled projection build and ISA — R905

2026-11-09. The original-F32 candidate from
[R903](ORIGINAL-F32-ATTRIBUTION-R903.md) now compiles and links on `.157`,with
GPU visibility masked throughout. One HIP unit and its shared C++20 matrix
caller are compiled. The candidate captured shared-core bench and isolated
numerical client link successfully;no linked client is executed in this scope.

Independent review/driver/collection/external retirement exit0;144collected
artifact hashes verify. The captured client retains all39previous numerical
modules and adds one;the numerical client retains all6and adds the same one.
Old archives are not rewritten. Actual pre/post compiler-header and link-input
dependencies are retained. The original-F32 loader,frontends,remaining numerical
images and model bytes remain unchanged. No speed or GPU numerical result is
claimed from compilation.

## Byte-checked static ISA

The new55144-byte gfx1151module has two specialized functions. Full ELF function
extents and kernel-descriptor entry addresses match actual disassembly bytes;
trailing alignment packets are excluded. Metadata and both VOPD operation
slots are checked. No F16/BF16 arithmetic/conversion or scratch instruction
appears in either complete function.

| Static field | M96/K2560 | M513/K2560 |
|---|---:|---:|
| Function bytes | 1916 | 2000 |
| Instruction packets | 311 | 309 |
| F32 FMA operations,including both VOPD slots | 128 | 128 |
| 128-bit global-load packets | 2 | 2 |
| Barrier packets | 2 | 2 |
| VGPR / SGPR count | 87 / 14 | 87 / 14 |
| Static LDS,bytes | 8448 | 8448 |
| Private segment / VGPR / SGPR spills | 0 / 0 / 0 | 0 / 0 / 0 |
| Maximum workgroup / wave size | 256 / 32 | 256 / 32 |
| Kernarg bytes | 24 | 24 |

These are static per-function packets/register metadata,not dynamic execution,
occupancy or elapsed performance. The87VGPR count is a concrete register-pressure
consideration for the later measurement;zero spills does not establish good
occupancy. The initial scalar-FMA-only counter is retained separately;counting
both operations in each validated VOPD packet closes128FMAs in each function.

## Preserved transport failures and retirement

R904 never creates SSH:its controller argument exceeds the system's argument
limit. Its original E2BIG/exit1is preserved. R905 removes duplicated contract
data from the controller by binding canonical data hashes;16scope mutations
still refuse,and its controller is21106bytes/28144base64bytes. The initial
R905SSH connection then exits255before admission. A read-only connection check
succeeds;the exact same frozen plan/source bytes are transported again with
separate local logs. Only the successful transport creates an admission/build.
No failed trace or workload is overwritten or represented as successful.

Remote CPU peak54.375C<100C;local collection72.25C<98C. External two-scan own
PID/start/group/KFD,boot/model-stat and exact registry checks pass. FDs/ports
remain owner-waived;no acquired locks or future grant are claimed.

- Plan:`b4d8ff53a4f49ce69923c8f28ac18e8fae30179c639b743e351586b83268ce0a`.
- Module:`6160aefae9b1824ad0bf6bb4bdff9c95e74a2ac8dad51761387d3073f2c437a4`.
- Strong:`e6a4d0116e22168c914e87836c095a7efa878f6cb7bd0f0371fdfea0e3d9cd23`.
- Release:`5909aa2fa5477e7db58deed0895d7b6cf8c98673be35b2fcef438e38a2b6fbf6`.

Successful local transport/collection/ISA evidence is retained under
`E/r905-original-f32-tiled-build-transport2/`;the canonical frozen scope and
initial failed connection stay under`E/r905-original-f32-tiled-build-retry/`.
Original R904failure stays under its own directory.

The next acceptance step is actual original-F32 GPU arrays/FP64/guards and
changed-input graph replay,followed by reached model/image proof and matched
unprofiled PP2048/TG128 comparison. Original-task quality remains open;normal
defaults and accepted server binaries are unchanged.
