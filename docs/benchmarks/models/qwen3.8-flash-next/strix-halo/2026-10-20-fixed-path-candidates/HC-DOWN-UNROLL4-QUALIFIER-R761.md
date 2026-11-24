<!-- SPDX-License-Identifier: MIT -->
# R761: complete HC unroll fixture and CPU verifier construction

## Actual follow-up completed: R763/R764

The preparation below is now followed by actual HIP compilation,10executed
CTests and complete GPUqualification. Numerical checks pass;operator latency
regresses1.285531% in both orders,so the variant stays OFF. Original failures
and exact saved CPUrecoveries remain visible. No model-throughput gain claimed.
[Complete result and all timing pairs](HC-DOWN-UNROLL4-COMPONENT-R764.md).


The private R760 numerical source now has a complete-array GPU fixture,
strict reader, graph observer and static-audit path prepared. Actual CPU
composition, reader, graph, allocation-view and sanitizer tests pass. HIP
compilation and device execution have not happened. R758 is still the only
active GPU window; no second stage, lease or GPU request was created.

## Preserved contract and controlled allocation envelope

The original canonical HC fixture still supplies asymmetric F16 inputs,
random/sign/zero/subnormal cases, complete F32/F16 stores and guards, FP64
witnesses, changed-input graphs, three distinct operand banks and balanced
conditioning/timing. Six numerical/graph oracle functions retain identical ASTs.
The reader's event windows, predeclared warmups and slow samples are unchanged.
No tolerance is relaxed and no original-model input is read or generated.

The first prepared fixture inherited guarded payload offsets: 32 bytes for F16
and 64 for F32 relative to raw allocations. [Earlier output-projection work](OUTPUT-ALLOCATION-ORIGIN-R688.md)
demonstrated that this can matter. That is evidence about another operator,
not a measured HC-down mechanism or HC model pointer capture.

The final prepared envelope therefore aligns every logical payload to 256
bytes in both arms. It reuses the existing C17 `lie_output_origin_plan` through
a small typed allocation adapter. Raw allocations get at most 255 extra bytes;
the original owner retains and frees their original bases. All 16 logical
guards, host values, encoded array extents and numerical oracles remain exact.
This changes the fixture's allocation view, not the numerical kernel or model.
The only kernel axis remains the K16 unroll hint 2 versus 4.

Actual graph-bank W/X/F32/F16 addresses must satisfy the aligned envelope. A
deliberately shifted, internally consistent four-pointer graph passes the old
ABI/geometry checks but is rejected by the full new reader. Actual HC model
pointer origins are still unobserved; this envelope is not a model speed claim.
Any useful result still needs shared-core original-model qualification.

## Actual CPU evidence

| Check | Executed result |
|---|---|
| Four strict fixture/reader compositions | 11 reversible edits; 31 missing/duplicate/guard-geometry refusals |
| C17 four-pointer graph parser | Normal and ASan/UBSan/LSan pass; 46 refusals per mode |
| Exact typed allocation-view adapter | C++20 normal and ASan/UBSan/LSan pass; 1536 views and six overflow/range refusals per mode |
| Real complete-array reader | 120 CPU fixture array pairs, 216 FP64 witnesses, 36 deliberate array faults, 98 graph/protocol refusals |
| Alignment discriminator | Consistently shifted graph accepted by old ABI checks and rejected by the full new review |
| Static ABI/resource validator | 48 corruptions of retained real native metadata refused; candidate metadata is explicitly a test fixture |

These are actual host programs and encoded reader fixtures, not actual GPU
arrays or an original-model quality test. The complete numerical reader test
takes 13.886 seconds locally. Final preparation/reader/sanitizer peaks are
61.25/91.125/89.625 C under the 98 C bound, with GPU visibility masked. Initial
guarded-envelope checks are retained separately. The alignment insertion first
failed the AST gate because of indentation; its source, actual exit1 and log
remain under `alignment-attempt1-failure`. Corrected compositions pass without
changing the numerical oracle.

## Binding and remaining gates

`hc-down-unroll4-audit.py` requires the complete retained native function,
metadata and descriptor resource bytes to stay exact. Descriptor entry offsets
are resolved independently. The private function must keep all four explicit
arguments, wave32/256 threads, WGP mode, 50,688 static LDS bytes and zero
scratch/spills. Whole function bytes, not padding, drive the ISA inventory.
The candidate's real machine code remains unexamined until compilation.

- [x] GPU fixture, immutable numerical-reader composition and typed graph path
  prepared; all affected actual CPU/sanitizer tests pass.
- [x] Numerical CMake target requires the pinned native metadata record;
  no missing-reference skip. Four numerical and six qualifier CTests are defined.
- [ ] Execute both CMake/HIP builds and all ten CTests on the qualified toolchain
  after R758 closes. Local tests used system C/C++ compilers, not CMake/HIP.
- [ ] Audit the exact native/private object, ABI, ISA and linked/loaded images.
- [ ] Freeze and execute one bounded GPU numerical/graph/complete-operator
  comparison with the declared aligned allocation envelope.
- [ ] If useful, integrate through the shared C17 owner and qualify the normal
  artifact with PP2048/chunk2048/TG128 corpus-walk through 256K.

No current artifact is selected from these CPU checks. R718 stays selected,
MTP optimization remains paused, and the broader PP2300 / ordinary-AR37 goal
remains open. No future window is granted.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r761-hc-down-unroll4-qualifier-preparation`.
[Source preparation](HC-DOWN-UNROLL4-PREPARATION-R760.md).
