# Original private HC self-check inputs

Current worktree source adds the [HC prompt integration candidate](DGX-HC-PROMPT.md).
The GPU/source-audit receipts below remain bound to their preceding qualified
snapshots; `--hc-check-rng` does not qualify the changed integration build.

The native C17/CUDA helper now reproduces the original private CUDA generator,
its launch mapping and counter progression without a PyTorch/Python runtime.
It remains an independent candidate: the model has not enabled the prefill
fusion. The complete conversion and performance gates stay open.

The actual installed PyTorch distribution is
`2.13.0a0+9186a08b2c.nv26.7.59513937` (Python reports
`2.13.0a0+9186a08b2c.nv26.07`), in the existing pinned qualification container.
Its `git_version` is `Unknown`; the port binds the installed header hashes
instead of inventing a source commit. Read-only CPU inspection obtains those
headers and the BSD license without importing Torch or initializing CUDA.
The preserved [package receipt](benchmarks/2026-10-04/dgx-hc-check-rng/installed-package.json)
binds to the complete archived inspection log. The original engine remains at
17c73e189f5e6a5304cda7ea37f086f9c49b4788 with its official default recipe patch.

The C17 planner owns checked geometry, offset progression and borrowed spans.
The CUDA implementation uses SDK `curand_init`, `curand4` and `curand_normal4`:
256 threads, original grid cap `SMs * floor(maxThreadsPerSM/256)`, unroll2 for
the original int64 randint and unroll4 for F32 normal values. Grid rounding is
by256 elements, not256 times unroll. Integer range/base and int32 conversion
preserve the original words. Scale and bias use separate F32 operations and
BF16 rounding; activation and normed inputs round from F32 to BF16. There is
no process-global random state, host generation, model sampling or CPU forward.

| Coverage | Exact fields | Exact counter transitions |
| --- | ---: | ---: |
| Upmix self-check, private seed2639, actual weights and rows17/32 | 7 | 7 |
| Writeback/norm self-check input generation, private seed1927 | 7 | 7 |
| Five distributions across ten launch/tail boundaries, private seed0 | 50 | 50 |
| Original tiled and fragment weight planes, generated/packed on GPU | 6 | — |
| Fresh original inputs versus both frozen unchanged upmix self-check cases | 10 | — |

All64 generated fields/16,281,026 bytes, six layout fields/4,096,000 bytes and
ten frozen input fields/5,130,880 bytes are exact. The fresh oracle's original
bytes also match the failed attempt's original bytes. Tests include F32 output,
BF16 output, original signed randint words and transformed scale/bias, through
the actual capped-grid boundary294912±1 elements. GPU packing keeps distinct
tiled/fragment loans and leaves generated raw source bytes unchanged.
Qualification of writeback/norm **inputs** does not port its fused operator.

The initial attempt exits125: disabling FMA while compiling SDK normal
generation changes eight F32 fields and one additional BF16 bias field. All
original upmix self-check inputs, layouts and counters already match, but that
does not pass the broader byte gate. The correction changes only the private
generator compilation to `--fmad=true`; explicit `__fmul_rn`/`__fadd_rn` preserve
the separate HC transforms. Both source capsules, artifacts, failures and raw
original/native outputs remain intact. No tolerance or reduced coverage is used.

All ten corrected arms/controller exit0: CUDA build, ordinary and ASan/UBSan
CPU contract, fresh original private RNG, standalone C GPU driver in ordinary
and ASan/UBSan, and CUDA memcheck/initcheck/racecheck/synccheck. The dedicated
container uses `detect_leaks=1`; the standalone ASan GPU driver links the
ordinary candidate library, while the separate CPU contract is fully
instrumented. Local four focused CTests pass ordinary and ASan/UBSan. The
initial local LeakSanitizer ptrace failure is preserved; local leak checking
remains disabled, without replacing the dedicated leak-enabled gate.

Seven-file capsule7336b51df651e5b0 and preceding failed capsule313713d49c5fd832
verify against the original849-file capsule and current403-file production
source. All183 compiled runtime/build files and six qualified model artifacts
remain unchanged on .158. CMake adds only three exact independent contract,
candidate-library and CPU-fixture blocks; the candidate is not linked into
the model. The source audit removes only those complete blocks and hashes the
entire reconstructed preceding build, then validates the candidate proofs.

The C ABI is isolated in `cuda_hc_check_rng.h`. Both calls enqueue, borrow a
nondefault stream and retain no buffers. The caller commits the private next
offset exactly once per successful submission and abandons/drains it on
failure. Packing validates all nine disjoint spans before any launch. Existing
HC intermediate promises, state, C17 reactive scheduling and metrics remain
unchanged. The runtime integration must preserve the original automatic
capability/shape eligibility, once-per-device self-check and fallback.

Collection and independent postflight exit0, verify141 corrected raw witnesses,
all356 archived members and45/46 retired identities. The73,111,427-byte archive
SHA-256 is7331e841b92deb1e29f1be7f857f5573ad94f06860757c94ee07b4be59f21ff4;
transport and every member verify locally without extraction. Reference STOP,
full configuration/image/mounts and the existing lease device66306/inode35395086
are preserved; GPU/lease are free. Sources, builds and proofs remain outside
`/tmp`. There is no .157 mutation, install, tuning, foreign process signal,
HTTP restart or publication.

[Corrected qualification](benchmarks/2026-10-04/dgx-hc-check-rng/qualification.json),
[all fields and counters](benchmarks/2026-10-04/dgx-hc-check-rng/primitive.json),
[initial failure](benchmarks/2026-10-04/dgx-hc-check-rng/initial-failure.json),
[collection](benchmarks/2026-10-04/dgx-hc-check-rng/collection.json),
[postflight](benchmarks/2026-10-04/dgx-hc-check-rng/postflight.json),
[every archived member](benchmarks/2026-10-04/dgx-hc-check-rng/members.json).

Regenerate the latest source audit without CUDA/model initialization:

```sh
python3 -B tools/tensorfold-execution-audit.py --hc-check-rng \
  --output docs/benchmarks/2026-10-04/dgx-hc-check-rng/execution-audit.json
```

Older audit flags reject these further CMake additions. This flag also binds
all preceding full128K state/logits/AR controls. No new model forward or timing
is claimed: latest native/original prefill remains1722.700/2338.477 and decode
25.795/31.011 tok/s in one uninstrumented paired trial. Next, reproduce the
native self-check's released projection/mix oracle and both fused output modes,
then connect the original automatic selection to the C17 model owner and
repeat full-model numerical/performance controls. Remaining writeback/norm
fusion, pending branches, multi dispatch, buffer reuse/growth, read-ahead and
single-slot graphs remain [full-path obligations](DGX-EXECUTION-PATH.md).
