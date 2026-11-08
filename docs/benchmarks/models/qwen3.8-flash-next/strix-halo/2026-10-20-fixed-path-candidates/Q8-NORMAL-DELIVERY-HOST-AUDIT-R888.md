<!-- SPDX-License-Identifier: MIT -->
# R888 normal Q8 delivery: host-input investigation

This CPU-only audit narrows the open prefill guard. It does not identify its
cause, change a kernel or clear the guard. The complete R888 benchmark and its
hash-bound publication remain unchanged. R891 is the sole active `.157` Mini.

The matched 2K prefill result remains 1710.733712 to 1706.874896 tokens/s
(-0.225565%, both order pairs negative). The mean measured phase latency grows
by 2.7064495 ms. Ordinary AR improves at every one of the 128 context cells in
both orders; that small improvement remains retained independently.

## Actual linked objects

The audit checks the two captured executables against the frozen R888 plan and
the R886 build receipt against its plan-bound SHA. It rehashes the original and
replacement archives, compares every member and requires the exact frozen
changed-or-added member inventory. The parent copies retained under R816 have
the exact required archive hashes; their directory name is not used as an
implementation identity. All 104 inputs shared by the two retained input
manifests have identical path, size and hash records.

| Archive | Original/replacement members | Unchanged members | Changed or added members |
|---|---:|---:|---|
| Core | 124 / 124 | 123 | `qwen_kernel_plan.c.o` |
| Matrix | 53 / 53 | 52 | `qwen_kernel_plan.c.o` |
| Model | 56 / 57 | 54 | executor, bound Q8 numerical object, new capability object |
| Adapter | 3 / 3 | 2 | `gufo.cpp.o` |

The HTTP response replacement belongs to the server link. It is not an input
to the captured benchmark link. Current source changes elsewhere in the core
are not evidence that those objects were rebuilt or changed in R888.

The already completed R886/R887 image checks establish that all 38 original
numerical GPU images are unchanged. The additional/replaced native-CU versus
weight-hint image is scoped to ordinary decode. This host audit does not repeat
the image qualification or substitute for its actual loaded-image evidence.

## Source and machine-code findings

- The complete composed executor source differs by exactly one line: the
  cooperative-decode observation route changes from a constant to
  `lie_qwen_model_q8_cu_route()`. The conditional still uses the existing
  `k_cooperative` selector. This is not a new prefill numerical algorithm.
- The sole adapter call to `bind_model_matrices` is inside
  `LIE_MODEL_OPEN_BIND`. Its catalog scans are model-binding work, not scans
  added by the per-dispatch observer. No timing of model opening is attributed
  to the measured new-suffix prefill phase.
- Of 2,387 common sized adapter functions, 2,386 have identical text bytes.
  Only `bind_model_matrices` changes text. There are 198 other functions with
  changed relocation records but identical text; these are not 198 new bodies
  or 198 measured extra operations.
- Of 187 common executor functions, 158 have identical text and 155 also have
  identical relocation records. The float-input `Dense`, `DenseF16Route` and
  `GatedDense` functions have exact text and relocations. The Q8-input `Dense`
  body grows from 2,507 to 2,523 bytes.
- `ForwardBody` has 5,973 bytes in both objects. Its 1,279 printed instruction
  lines agree after removing leading instruction addresses and the absolute
  addresses of printed symbolic targets. Opcodes, registers, constants and
  symbol-relative offsets are preserved by that normalization. This is a
  static comparison, not dynamic equivalence or a timing measurement.
- The C17 observer's record function grows from 520 to 679 bytes, including
  checks for the generic/hinted Q8 routes. It remains bounded, without an
  allocation, synchronization or catalog-resolution loop. Added guarded code
  can affect layout; static size does not price its runtime cost.

ELF function extents are checked against independent `nm` symbol sizes for each
changed or added host object. Both malformed-ELF negative controls reject.
This covers sized x86-64 relocatable host functions, not data equivalence,
linked addresses, device occupancy or dynamic call counts.

## Preserved failure and successful recovery

The initial CPU reader exits 1 because it incorrectly requires identical archive
member sets. The frozen recipe deliberately adds the capability object.
Its source and actual failure remain retained. The corrected reader permits
only the frozen changed-or-added members and still rejects removed members;
archive inspection, independent symbol checks and the source annotation exit 0.
The audit and annotation CPU peaks are 55.25 C and 50.75 C respectively.
No GPU request, remote build or model execution is part of this audit.

Evidence under `evidence/q2-ar-prefill-recovery-20261019/r888-q8-normal-delivery-model256k/`:

- `audit-host-inputs-initial.py` and `host-audit-thermal/`: original failed reader.
- `audit-host-inputs.py`, `host-audit-recovered/summary.json` and its thermal
  record: verified archives and sized function inventories. The complete
  `functions.json` and extracted objects remain local, outside Git.
- `annotate-host-audit.py`, `host-audit-conclusions.json` and
  `host-audit-annotation-thermal/`: exact source delta, machine-code findings,
  original failure binding and successful replay.

## Remaining decision

- [x] Check actual retained inputs and changed archive members.
- [x] Separate model-opening binding from per-dispatch work.
- [x] Check sized host function code and independent symbol extents.
- [ ] Attribute the 2K PP delta with matched phase/device/API/host timing and
  close the measured difference before assigning a cause.
- [ ] Clear the PP guard before broad normal-default promotion.

Do not remove correctness checks, roll back the retained AR gain or promote a
kernel on the strength of this static audit. No new GPU comparison is admitted
while R891 is active. Future attribution requires its own frozen scope after
the Mini's actual collection and independent retirement.
