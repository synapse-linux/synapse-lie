<!-- SPDX-License-Identifier: MIT -->
# Generic Q8 extraction-neutrality preparation: R799

The next numerical experiment remains the generic single-row Q8 CU-mode
candidate. The closed R785 trace attributes 4.531560 ms / 122 calls to this
generic family, separately from the already specialized cooperative Q8 path.
The selected native control is the unchanged R757 object recovered in R797.
No model selector, arithmetic, stored tensor format or current Mini binary
changes in this preparation.

An isolated source extraction can change compiler output independently of CU
mode. The previous preparation did not yet discriminate that effect. The
private build now requests two objects from the same directly included native
body and the original 16 definitions / 12 ordered compiler-option tokens:

| Role | New numerical compilation | Mode | Runtime role |
| --- | --- | --- | --- |
| Retained selected native object | None | WGP | Exact control |
| Private extraction sentinel | Planned, not executed | Explicit WGP | Static audit only; never link or execute |
| Private candidate | Planned, not executed | Explicit CU | Candidate after static and numerical gates |

The shared generated-command guard requires exactly the CU and WGP rows,
distinct target outputs, matching native options and opposite mode guards.
It rejects missing/duplicate roles and unsafe compiler-option changes. The
original control is not rebuilt. These are source recipes and generated-command
fixtures: CMake, Ninja and HIP have not actually executed this new build.

## Static artifact gate

`q8-generic-cu-images.py` requires the exact native object and whole image,
plus the two newly compiled private objects and their standalone images. It
checks the object/image containment, unique kernel identities, complete ELF
function extents, eight arguments / 48-byte kernarg ABI, wave32/block32 and
zero LDS, private segment, dynamic stack or spills. The sentinel's complete
instruction bytes must match the selected native function. All kernel metadata
lines remain compared, allowing only the name and explicit CU/WGP field.

The shared ELF reader validates the descriptor's signed entry displacement
against its exact function address before any address normalization. The WGP
sentinel must retain the other descriptor bytes. The CU descriptor may differ
only in that validated displacement and WGP-mode bit; floating-point settings
and other hardware fields remain compared. This follows the
[LLVM AMDGPU kernel-descriptor ABI](https://llvm.org/docs/AMDGPUUsage.html#kernel-descriptor).
No descriptor edit is performed on real code objects by the auditor.

The component CMake recipe now requires the hashed passing static audit before
link and binds its native/CU object hashes to the objects actually imported.
Its explicit executable source list excludes the WGP sentinel. Actual generated
link inspection and complete linked/loaded-image custody remain open. The
static auditor explicitly does not claim to have inspected a client link.

The selected control remains:

- Native object SHA256 `a008486bb96e6d2bd78c23a0544632bab937ee44abc78d83fb80687e5ca399fa`.
- Whole native image SHA256 `c01bc61e12889382d01573c2415f58657a8167df43316b580074cce74658844e`.
- Selected function: 464 bytes, 82 instruction packets, 14 VGPR / 12 SGPR.

Those are static artifact facts, not achieved occupancy, bandwidth or speed.

## Actual local checks

Four directly executed CPU check programs pass. They cover seven ELF-reader
test methods, six image-contract methods, the original native-command custody
and the two-role generated-command guard. The image checks include 24 metadata
mutants, 112 descriptor byte mutations, eight invalid entry-displacement
mutations in the actual retained native image, altered instructions and object
binding failures. The command guard retains 28 invalid command and eight invalid
role-pair refusals, including actual CLI success/failure exits 0/1. A separate
source-composition check also passes with its eight numerical/declaration
mutants. No synthetic record is presented as a newly compiled GPU artifact.

The first host-check batch retained an invocation error: the fourth script was
called without its required custody-record argument and returned 2. The
corrected batches return 0; the original failed logs and actual exits remain.
Final host-check peak is 76.875 C, below the 98 C local bound. No GPU API, module
load, model forward, remote build or selected-control rebuild occurs. Focused
CTest entries are defined; local CMake/CTest are unavailable, so no actual CTest
execution is claimed for this block.

## Completion checklist

- [x] Add WGP sentinel without rebuilding or replacing the selected control.
- [x] Check both requested compiler rows and mode guards with negative controls.
- [x] Implement byte-level function/descriptor/metadata and object-image audit.
- [x] Check the actual retained native image/object and invalid descriptor entries.
- [x] Require the audited native/CU object identities in the component link recipe.
- [x] Package the complete bounded build inputs and driver: [R800](Q8-GENERIC-CU-BUILD-PREPARATION-R800.md).
- [ ] Actually configure/build both private HIP objects with the pinned compiler.
- [ ] Prove actual WGP extraction neutrality and inspect the generated native/CU link.
- [ ] Qualify complete eager/graph arrays and loaded images with the R795/R796 reader.
- [ ] Measure the retained AB/BA operator cells, then qualify any model promotion.

R792 remains the sole `.157` owner: the same keeper/server/runner7 were verified
live at 11:13:18 UTC. Six original Mini tasks have terminal receipts, four pass;
`cobol-modernization` is active. No new build or GPU window starts in parallel.
The overall performance objective remains open; this block claims no gain or
promotion.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r799-q8-extraction-neutrality-preparation/`.
