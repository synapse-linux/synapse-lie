<!-- SPDX-License-Identifier: MIT -->
# R704: private fixed6144 Q8 implementation and actual local tests

**Subsequent actual GPU test:** [R705](Q8-FIXED6144-COMPONENT-R705.md)
passes45 full pairs,53760 FP64 rows, graphs, loaded-image checks and saved
CPU replay. Operator76.329950 ->76.350845 us (+0.027374%) supplies no
observed gain; both order means are slower. Private OFF, no unchanged model
retry. The preparation-time statements below retain R704's original scope.

This is implemented and locally built, with no new GPU execution or PP/TG
measurement. The normal R654 artifact remains selected. R702 is still the
latest completed model benchmark. MTP optimization remains paused.

The current full256K trace attributes18.989995ms/step (50.961802% of summed
kernel intervals) to Q8/small-dense decode. R703 prices48 reached M2560/K6144
SSM/attention output calls as802160640 original weight bytes/step. Its
3.637345ms assignment is source-order inference from the shorter R701 trace,
not direct argument capture. These are priced requests, not a physical
bandwidth ceiling or a predicted speedup.

## One numerical owner and one changed axis

The original generic Q8 body is now shared in `q8_vector_body.inc`. Its generic
branch reconstructs the retained source exactly. Both local objects preserve
all96 selected native functions byte-for-byte and their full ABI/resource
metadata. A single new private kernel fixes M2560/K6144/rows1/wave32.

Each lane's original block sequence has24 entries. The specialization spells
that same sequence as a uniform24-group loop. All768 lane/block entries and
all192 encoded blocks/four subgroups are checked. No new packing, quantization,
scale conversion, prefetch, split, dot order or reduction is introduced.
The same original two dot4 operations, scale multiply, F32 FMA and16/8/4/2/1
butterfly sequence appear in the emitted code. This is static evidence;
full-array GPU numeric qualification remains required.

| Compiler/code-object metadata | Generic control | Fixed6144 |
|---|---:|---:|
| Wave size / block threads | 32 /32 | 32 /32 |
| VGPR | 14 | 13 |
| SGPR | 12 | 10 |
| Kernarg bytes | 48 | 24 |
| Static LDS / scratch | 0 /0 | 0 /0 |
| Static packets, including setup/padding | 82 | 81 |
| Per-lane EXEC retirement inside loop | Present | Absent; scalar24-iteration branch |

These are compiler metadata and static packets, not measured occupancy or
speed. The earlier constant-bound-only local version retained the per-lane
loop; its source, ISA and audit stay preserved.

## Actual tests and caller status

- Six serial CTests pass: original vector policy and actual borrowed-span
  entry in normal and ASan/UBSan/LSan1 modes, exact selected-profile source
  composition, and four explicit configuration refusals.
- The actual entry refuses41 invalid bindings/regimes per CPU mode before
  enqueue, records exact three-pointer/grid/stream delivery and retains HIP
  enqueue errors. CPU launch recording is not a GPU launch.
- The real selected-profile executor compiles as C++20 with the private macro
  OFF and ON. Only ON references the new HIP entry and C17 selector. Actual
  bench/server/captured linking and loaded-image observation remain open.
- One shared C17 selector requires original Q8_0, rows1/M2560/K6144 and the
  caller's explicit ordinary non-MTP semantics; spans, alignment, overflow
  and aliasing are checked before the private enqueue.
- Only the private model recipe carries existing session semantics into SSM
  and attention output calls. Prefill, speculative/MTP sessions, their tail
  call and all unsupported shapes retain the normal route. The native build
  profile requirement does not enable runtime MTP or require `--mtp`.

The comparison option is OFF by default. In a private build,
`LIE_DIAG_Q8_FIXED6144=1` selects the candidate; absence or0 retains control.
No public optimization switch or normal performance admission is introduced.

## Preserved failures and limits

The first HIP build exposed a non-template discarded-branch static assertion;
the dependent wrapper corrects that without changing the body. LSan refused
the sandbox ptrace environment; the same tests pass outside ptrace with GPU
visibility masked. The base build-profile OFF source composition separately
fails an existing indexer header anchor before these edits. It is not claimed
qualified; the private comparison explicitly requires the current selected
native build profile. Broadening that profile remains separate work.

The first executor compile exposed GCC16/HIP's `__noinline__` macro collision
with libstdc++ format. Parsing chrono before HIP fixes the private compile
recipe, without changing system/provider headers. Both successful objects
retain the existing HC max-half-columns narrowing warning. No new model
forward or runtime result is inferred from compilation. An initial audit's
mangled/demangled trace-key mismatch is preserved; its corrected exact binding
passes against the actual R702 symbol. All source/build/test exits are retained.

## Qualification gates at the R704 checkpoint

1. Complete GPU arrays, FP64 checks, guards, input immutability and changed-input
   graph replay with a reviewer that rejects deliberately corrupted output.
2. Measure the complete original-format operator in matched orders; retain
   slow samples and distinguish hot operand reuse from the actual model route.
3. If qualified, build/link shared clients, bind the exact loaded module and
   prove ordinary AR selection and prefill/MTP fallback in the model.
4. Measure C1 corpus-walk PP2048/chunk2048/TG128 before any normal admission.
   Keep all context/order strata; use no minimum-gain floor or fitted cutoff.

No numerical GPU pass, operator latency, model PP/TG, quality result or future
GPU window is claimed by R704.
R705 subsequently closes gates1/2; linked-model gates3/4 were not run for
this non-improving operator instance. No missing model result is reported as PASS.

[Typed validation](../../../../../development/validation/qwen-q8-fixed6144-preparation-r704-2026-11-01.json).
[Current source pricing](Q8-CURRENT-SHAPE-PRICE-R703.md).
[Latest complete model benchmark](SSM-GROUP8-MODEL256K-R702.md).
