<!-- SPDX-License-Identifier: MIT -->
# Original-Q8 wide projection: Kyojin shape-policy trial

Kyojin selects a GEMM strategy for each matrix shape rather than treating all
projections alike. Its pinned [`hgemm.cu`](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/exllamav3_ext/hgemm.cu)
is the algorithmic reference; no EXL3 decoder or weight artifact was copied.
The latest LIE original-model 16K trace assigns 7.373959 s of 62.902 s GPU
kernel time to all 2,368 Q8 dense calls. Only 12 original tensors have this
wide shape, yielding 96 expected calls across eight chunks. Their mixed
profiler grid bucket totals 2.548 s including other K widths, so the actual
recoverable time is below that already modest 4.05% ceiling.
[Shape bound](GLM53-Q8-WIDE-I8-BK4.md).

`LIE_GLM53_Q8_WIDE_F16=ON` changes only the C17 dense planner's
K16384/M4096 geometry for batches of at least 96 tokens, the original Q8
attention-output projection in full-chunk prefill.
It selects LIE's existing `DenseF16GEMMKernel` and F32-to-F16 input pack;
all original GGUF Q8 weight blocks remain in place. Other geometries and the
one-token decode phase retain their earlier dispatch. The option is OFF by
default, requires batched prefill, and changes the 2048-token scratch extent
from 37,748,736 to 67,108,864 bytes. The C17 batch planner accounts for the
larger extent before execution. This trial changes activation preparation and
matrix arithmetic, so weight-format compatibility alone does not establish
numerical equivalence.

Host Release layout/graph tests pass 4/4, as do the same focused tests with
ASan/UBSan and LeakSanitizer disabled because the local ptrace sandbox blocks
LSan. The offline gfx1151 HIP benchmark and numerical fixture compile. The
first local build failure (a missing compile definition in the direct-source
test target) and the LSan sandbox failure remain in
`evidence/glm53-q8-wide-f16-host-r1/`; both were corrected or isolated before
the passing checks. No local GPU was exposed.

The first .157 original-format K16384/M4096/T2048 numerical run is a **failed
qualification**. It exits 1 in 1.0 s: independently prepared input bytes
match, grouped and single projection output arrays match byte for byte, and
all outputs are finite, but 42 of 136 sampled F16-conditioned FP64 dots
exceed the existing `8e-5 + 5e-5 * abs(expected)` fixture tolerance. The
first reported differences range from about 0.00061 to 0.00314. The newly
added `--dense-wide-only` route also attempted to `munmap` a host mapping
which that route never created, masking the final numerical summary. That
cleanup error and the summary routing are fixed locally; the corrected
fixture has only been compiled, not rerun on a GPU. The numerical flags remain
real observations and are not waived or interpreted as proven model damage.

The frozen [window plan](../config/glm53-q8-wide-f16-157-r1-plan.json) uses the
unchanged 16K physical IDs and freezes both baseline and candidate binaries,
but the runner stopped after this numerical arm. **No original-model control
or candidate benchmark was started, so there is no PP/TG result or quality
claim.** A post-run dispatch audit then found that this frozen candidate
would have selected F16 for one-token decode; the local C17 condition now
requires at least 96 tokens. The corrected offline candidate benchmark is
SHA256 `ce1726b4785a3fe1e702e2d4ba80cd3907a3c074dd1f3889b7ecd5443fb4c458`.
The frozen r1 binary is retained only as evidence
and must not be used for a model comparison. The actual child exit,
stdout/stderr, admission, collection and
release are in `evidence/glm53-q8-wide-f16-157-r1/`. Release SHA256 is
`b34feeab49f835cc0437d6c55a15cd859436e4cbe77214097fd926f800cf0d61`;
independent strong closure SHA256 is
`f1fb345358d3a80ef72360bbac6234b68bdeefc5c17c3d4ff390e1944de74f11`.
It confirms the five original .157 leases are free, KFD empty, owned
supervisor/child/group retired, artifact hashes verified and original model
metadata unchanged. The .155 host refused SSH, and the next .157 window was
handed to core; GLM has no queued GPU job. Four start and four final thread
notices were attempted, but MCP transport failed and delivery is not claimed.

The corrected, prefill-only candidate has now completed a separate frozen
same-host original-model comparison. The only effective build option delta was
`LIE_GLM53_Q8_WIDE_F16=OFF/ON`; the original Q8_0 blocks, physical 16,384 IDs,
C1/chunk2048/TG128/cache0/no-MTP geometry and one-token decode dispatch were
unchanged. All four ABBA requests and independent review exited 0. Aggregate
prefill measured **455.254→449.121 tok/s (−1.347%)**; the two candidate
samples (449.097 and 449.144) were below both controls (456.082 and 454.429).
AR decode measured 14.481→14.471 tok/s, a guard on its unchanged path. The
old FP64 fixture flags were not used as a performance veto. This option
remains OFF for 16K prefill; the result does not establish behavior at 128K.
The generated-ID diagnostic is also unambiguous for this prompt: both
controls produced the same 128 IDs, both candidates produced the same 128
IDs, and the candidate differs from the control at token 0. This establishes
a model-output change, not whether the change helps or harms task quality.
[Frozen plan](../config/glm53-q8-wide-f16-core16k-157-20261013-r1-plan.json),
[full result](../config/glm53-q8-wide-f16-core16k-157-20261013-r1-results.json).

All 47 final collection hashes verified. Strong closure SHA256 is
`21b74d703784a27b74390c51cfc64849dfee0cafc3f7092484b1e1cafce6ae37`;
five-FD release SHA256 is
`037b5bf73c716ec8197bf3e20395578352b4ce174e1fc66809ecf995bfb1334b`.
An external checker found both owned-process scans empty, KFD empty, ports
8000/19880 free, model metadata unchanged and all five original locks free.
The reactive inference path was not changed.
