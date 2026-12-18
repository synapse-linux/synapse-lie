<!-- SPDX-License-Identifier: MIT -->
# Original Q4 expert projections at 10K

G01.B / ECO-P0-02 and ECO-P0-05. The [automatic selector](../README.md)
was qualified through 8K in C1 at capacity 262273. Its fifth block
uses a different arithmetic path. On the final prompt token in layer
zero, **all ten experts** produced a smaller down projection error with
the extended profile. This comparison uses the original quantized
weights and a common input. It measures local arithmetic fidelity.
The model's answer quality and the cost of decoding the same sequence
remain open.

## Matched operands

Use the original Halo Q4 C1 text weights and a fresh 10,240-token AR
request with five 2,048-token chunks, YaRN2, live retention off, zero
RAM cache and three greedy outputs. The only profile intervention is
`G01_Q4_PROFILE_20K=0/1` in the private control. The [host observer](observe.hpp)
copies row 2047 of chunk five, at absolute position 10239, before
the ten expert results are combined. This observer synchronizes the
stream. Exclude both runs from timings.

The two runs match on all 2,560 F32 input bit patterns, route order
and 30 original expert slice hashes. All 2,560 narrowed values agree
with conversion to F16. All six full logits hashes reproduce the
[earlier controls](../README.md#fifth-block-decisions-at-10k) within
the respective profile. The retained original HIP image is identical
in both binaries. The observer sees the separate gate and up outputs
only in the standard profile. The wide pair fuses them with SwiGLU.

[projection.py](projection.py) reads the pinned 12 MiB GGUF prefix
and the 27,136,000 bytes for the matched routes. It verifies all
slice hashes before scoring the respective expert. Decode Q4_K gate
and up using their affine group parameters and MXFP4 down with its
shared exponent. Use F64 dot products and SwiGLU against the same
F32 input. Check 90 products with a second scalar decoder and
`math.fsum` at the first, middle and last row of each matrix.
This is a component reference to the stored values. It cannot assess
loss relative to an unquantized checkpoint.

## Results

For each boundary concatenate the ten vectors before computing
`L2(observed - reference) / L2(reference)`. Centered values subtract
each expert's mean separately for each vector before concatenation.
The reference for every down measurement is the same 25,600-element
F64 projection. The middle has 6,400 elements.

| Relative error | Standard after 8K | Extended |
|---|---:|---:|
| SwiGLU output | 0.879373% | 0.060347% |
| Exact down multiplication on observed SwiGLU output | 0.806839% | 0.055639% |
| Observed down minus that exact product | 0.961201% | 0.0000091% |
| Observed down | 1.249697% | 0.055639% |
| Observed down, centered | 1.249618% | 0.055635% |

The two down contributions add as vectors. Their norms need separate
interpretation. The standard-to-extended down error ratio is 22.46
overall and 15.82 to 33.59 per expert. The result is specific to one
row in one layer.

- The standard MMQ gate and up differ from their F64 references by
  1.04735% and 1.16474%. Modeling Q8_1 activation rounding, packed
  affine parameters and the original block sum leaves relative
  residuals of 2.06e-7 and 2.13e-7. Recomputing SwiGLU from the two
  observed projections leaves 4.97e-8. See
  [MMQ tile loading](../../../../../../../kernels/hip/mmq_matrix.hpp)
  and [operand packing](../../../../../../../kernels/hip/mmq_quantizer.hpp).
- The standard [vector](../../../../../../../kernels/hip/qwen_flash/vector.hip)
  down step quantizes the middle to Q8_1 again. Modeling that conversion
  leaves 4.45e-8 relative error against the observed down result,
  normalized by the original reference. The wide F16 input product
  leaves 9.10e-8.
- The [wide pair](../../../../../../../kernels/hip/qwen_flash/routed_wide_pair_body.inc)
  narrows both input and affine parameters, decodes half weights,
  accumulates into F32 and writes a half activation. Modeling those
  inputs with F64 accumulation and final half rounding leaves 3.00e-4
  relative residual in the middle. WMMA reduction order and device
  activation math remain unresolved. No bit-exact emulation is claimed.
- Two offline substitutions isolate the operand choice. Feeding the
  standard middle through half operands gives 0.809759% down error.
  Feeding the wide middle through Q8_1 gives 0.961981%. Neither
  substitution ran on the GPU.

## What the long walk measured

The earlier fixed TG128 runs ignore end markers. The first
`<|im_end|>` (ID 248046) is at the following zero-based positions.
Each profile repeats all IDs across AR, MTP and reversed order.

| Depth | 10K | 12K | 14K | 16K | 18K | 20K | Tokens after the first marker / 768 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard | 4 | absent | 10 | 6 | 19 | 13 | 583 |
| Extended | absent | absent | absent | 4 | 3 | absent | 247 |

At 10K both profiles first produce a comma and newline. The next
choice changes from a comma to ` di`. The held-out corpus begins
with ` e` (ID 378), outside both first-step top pairs. A hash cannot
recover that token's probability. The corpus ends at 20K, so there
is no held-out next ID there. Preserve the fixed-length throughput
results. Distinguish them from a same-continuation cost comparison
and a graded task with natural stopping.

## Offline replay

Use the unified worktree, the original Q4 GGUF as `Q4_MODEL`, Python
3.11+ with NumPy (recorded 2.4.6), LLVM readelf and the adjacent
roadmap worktree. No active device or remote access is needed.

```bash
set -euo pipefail
r=tools/qualification/row-backing/residency/late/profile
k=$r/experts
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
export PYTHONPATH="$r:$k:$q${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m unittest discover -s "$k"
python3 -B -m unittest discover -s "$r"
python3 -B -m unittest discover -s "$q" -p test_halo_storage.py
python3 -B "$r/compare_frontiers.py" evidence | cmp - "$v/g01-halo-q4-10k-scores-2026-12-17.json"
python3 -B "$k/cut_report.py" evidence "$Q4_MODEL" "$v" | cmp - "$v/g01-halo-q4-10k-experts-2026-12-17.json"
```

Local directories under `evidence/` are
`g01-q4-profile-routing-20261217-r1` and
`g01-q4-expert-cuts-20261217-r1`. The latter retains
`build.py`, compiler and linker command JSON files, frozen plan,
observer, complete sealed inventory under `remote/`, a second
verified archive, review, failed attempts, release, copy checks and
settled inventory. [cut_report.py](cut_report.py) regenerates the
host edits from the pinned parent, checks the embedded HIP section,
verifies both copies and replays the review before numerical scoring.
Never replay the remote runner as part of this check.
