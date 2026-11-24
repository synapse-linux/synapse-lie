<!-- SPDX-License-Identifier: MIT -->
# Selected deferred HC caller specialization — R528

Status: private source, C17 refusal tests, sanitizers and exact native/static
ISA qualification complete. No candidate GPU execution, numerical parity,
operator timing, model inference or normal-default admission is claimed.
Selected R509 and its last complete R520 throughput curve remain unchanged.
MTP stays paused; approximately 2300 PP / 37 AR remains open.

## Correct selected target

The retained R508 first2048-token diagnostic attributes 305.265933 ms /24.975%
of kernel time to the HC family. That is historical attribution, not a fresh
profile. Its deferred mixer has46 calls /40.796161 ms; its separate normalized
view mixer has48 calls /43.845808 ms. These are distinct actual functions.

The initial proposed `HcMixParallel<true>` target is absent from all36 embedded
R509 function tables. The actual deferred function is
`lie::qwen_hip::hc::HcMixDeferredNormKernel`, reached by the selected
`lie_hip_qwen_hc_mix_deferred` entry after `lie_qwen_hc_plan_make`. Exact selected
executable, all36 retained code images, full function extents and host call
disassembly bind this correction. No GPU run was spent on the absent target.

The native deferred entry already requires hidden2560, streams4 and rank320.
It passes M10240/K320 and null Q8 publication. The actual full-chunk geometry
is16x40 CTAs of512 threads. The private binding narrows only the already-paid
2048-row ordinary-prefill surface; other rows and production paths remain native.
The older parallel-publication experiment and R436 current-view negative do
not qualify this distinct fixed-caller axis. The earlier HC fixed-surface
variant specialized the opposite, down-projection M320/K10240 operation.

## One axis and unchanged numerical source

Fix `batch=2048`, `m=10240`, `k=320` and `mixed_q8=nullptr` in a private wrapper.
Remove these four runtime arguments. Keep BM256/BN128/BK1/WM4/WN2, both K16
chains, stage ownership, row-group8, every barrier and sigmoid/normalization/
F32 addition/FMA/RN-half publication order.

Extract the exact360-line original body into `hc_mix_deferred_body.inc` and
include it from both wrappers. Restoring the include reproduces the original
header byte-for-byte. The original24 GPU bodies/full metadata and20 public host
entries remain exact in both rebuilt objects. The combined object adds just
one function and two private qualification entries; there is no root option,
normal selector or alternate arithmetic body. Original F16 low-rank/weights,
F32 residual/scales/gamma and existing F32/F16 publications retain their types.

## Static resources, not speed

| Field | Selected native | Private fixed surface |
|---|---:|---:|
| Explicit arguments | 11 | 7 |
| Static instruction packets | 3817 | 2890 |
| VGPR | 242 | 254 |
| SGPR | 33 | 22 |
| LDS bytes | 24576 | 24576 |
| Private scratch bytes | 0 | 0 |
| Static barrier packets | 26 | 28 |
| Wave / workgroup | 32 /512 | 32 /512 |

Every disassembled packet is checked against the entire ELF function extent,
including all return blocks and excluding trailing alignment. Fewer static
packets do not prove fewer dynamically executed instructions or lower latency.
The register increase is a material tradeoff. The source barrier topology is
unchanged; static packet counts can change with loop unrolling. No physical
traffic, bandwidth ceiling or achieved occupancy is measured.

## Checks and remaining work

Two focused CTests pass in C17 normal and ASan/UBSan/LSan modes. Each checks
8245 refusals, exact existing C17 launch-plan geometry and a640-tile bijection.
Bad rows, missing/short/misaligned/overlapping/overflowing spans and incompatible
publication modes are refused. Opaque CPU addresses are never dereferenced;
these are binding checks, not original-weight or GPU numerical evidence.
The final opaque misalignment control uses integer address arithmetic rather
than arithmetic on a fabricated C object pointer. Its first CPU rebuild exits1
because the follow-up driver omits the owned TMPDIR and global /tmp is full;
the dependent publisher also exits1without its proof. Preserve both failures,
set that driver's owned TMPDIR,then rebuild/rerun both CPU modes successfully.
Both numerical objects remain byte-identical to the static audit.

The exact R509 compiler recipe is replayed locally with GPU visibility masked,
nice10, sequential numerical compiles and at most two CPU build jobs. Peak CPU
75.875 C under a98 C bound. Missing optional `msgpack` in initial read-only
probes required no installation: the retained LLVM/YAML metadata reader works.
Global `/tmp` is full; use the new owned build's `TMPDIR`. No foreign cleanup.
The first CPU publisher exits1 because it expects an older CTest success-line
spelling. Preserve that source/failure, bind the actual five command exits and
current two-test transcript, then resume publication only. No test or GPU retry.

Next build the rejecting full-output/FP64 reviewer and loaded-image/actual
graph-argument proof for these exact seven- versus eleven-argument functions.
Then perform a freshly bounded .157 component comparison, balanced conditioning
and AB/BA timing with all slow samples. A useful numerical/performance result
still needs shared ordinary-prefill caller delivery and canonical
PP2048/TG128 corpus-walk through256K plus unchanged AR guards before admission.
Do not rerun an unchanged full-model curve or promote from static counts.

No .157 stage/job/reservation, model read, remote build, install, tuning,
precision reduction or future grant was created. The last verified release
remains R527. [Machine-readable preparation](../../../../../development/validation/qwen-hc-deferred-surface-preparation-2026-10-28.json).
