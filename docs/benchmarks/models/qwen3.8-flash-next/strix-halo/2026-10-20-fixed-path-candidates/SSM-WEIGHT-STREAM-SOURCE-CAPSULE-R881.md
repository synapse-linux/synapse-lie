<!-- SPDX-License-Identifier: MIT -->
# SSM weight-policy source and native-code capsule: R881

R881 makes the R878–R880 experiment transferable as one checked local capsule.
It does not execute the HIP build, reserve a device or select a new kernel.
The only candidate axis remains the original Q8 weight-load cache policy,
aux0 to aux2/SLC, in the reached SSM prefill projection. Original values,
addresses, load widths, arithmetic, geometry and convolution boundary remain
the comparison invariants. The complete HIP intake must still prove them.

## Actual preparation and independent readback

The capsule contains1023 owned-repository source files and seven code/input
records:1030 files,35294838 uncompressed bytes (10065042 compressed bytes).
It includes the selected
R757 numerical archive, its C17 matrix archive, the exact native SSM object
and complete native image. These are compiled code artifacts, not model
weights. No model payload is read or hashed. Provenance and license files
travel with the source envelope.

The native object is extracted with actual `ar t`/`ar p` commands. The archive
must contain exactly one `f16_projection.hip.o`; both commands exit0 and the
extracted object matches the qualified R812 object. Both complete imported
archives match their retained R757 receipts.

An independent reader checks the compressed archive and every member against
the inventory, rejects unsafe/duplicate/non-file entries, and unpacks into a
new owned temporary directory. Every source member matches the current tree.
It then imports the packaged builder's input checker without invoking its
build function, reextracts the native GPU image and compares the complete image
bytes. Both native function bodies match their qualified hashes:

| Native function | Bytes | SHA256 |
|---|---:|---|
| Projection |19936|`5191cbe2afcc10f95829ec25097ccce70c860e225bd383abab7033f5ffee8176`|
| Convolution boundary |784|`5d0e63bee77ea0438e5cab9a7cffe4a607f6981b6490f2e78719cf390c6a1b07`|

The eight SSM numerical/interface sources match the retained native inputs.
The shared `qwen_matrix.h` has later Q8 declarations and is **not** claimed
byte-identical to the older header. Its current and retained hashes are both
recorded. No old full-model ABI or normal-client compatibility is inferred
from this capsule check.

Four checker processes run from the unpacked source:4 qualifier controls,
6 WGP/cache-intake controls,12 original numerical-review controls and7 build
method controls, all passing. A fifth process repeats the real normal and
ASan/UBSan/LSan host recorder executions and the helper-only AMDGPU compiler
checks from that same unpacked tree. Its18 command results pass. This helper
code generation is not compilation of the complete HIP numerical operator.

Both thermally guarded preparation/verification commands and children exit0;
observed CPU peaks are61.125C and62C, below the98C local guard. No remote
access, CMake/CTest, complete HIP build, client link, GPU forward or timing
occurs. The normal default and R871 Mini server remain unchanged.

## Retained identities

Evidence directory:
`evidence/q2-ar-prefill-recovery-20261019/r881-ssm-weight-stream-source-capsule/`.

| Record | Identity / digest |
|---|---|
| Source commit |`848f38784354bb7de11615b3aab4fc794e029c93`|
| Local `package/workspace.tar.gz` |`3876a867a9071caca62c64051f9f85b196639f80f47024102261cf346dc12579`|
| `package/workspace-inputs.json` |`08d8aaeb8af311f6cba8596c678e197f1751e7952b1e5797697e7242a4542f42`|
| `preparation.json` |`1397f4f2b2192fdd2613536bee174ab3cba01fdd5dd26e4d4a86786f4465781d`|
| `verification.json` |`151f837517a79d1d83732776853b139139a3166676cc2a7fe052048e97c61d32`|

The compressed capsule and embedded code artifacts remain local. The recipes,
inventory and small actual result/journal files are retained for review.

## Remaining work on this same experiment

- [x] R878 isolated cache-policy source and host/helper checks.
- [x] R879 complete numerical verifier, native extraction sentinel and WGP intake.
- [x] R880 masked build/intake/link procedure and CPU method controls.
- [x] R881 source/code capsule, independent extraction and packaged CPU checks.
- [x] R882 separate actual-build review procedure and CPU method controls;
  its complete build/artifact review remains unexecuted.
- [x] R883 bounded build/collection/retirement kit and predecessor/freezer
  controls; actual freeze returns wait75 before target contact.
- [ ] Fresh predecessor-bound build scope after the active Mini and pending
  normal-Q8 delivery, with live target gates; no build is admitted here.
- [ ] Actual complete HIP candidate/sentinel compilation, original CTests,
  full-image/function/descriptor/cache-policy intake and complete fixture link.
- [ ] Separate device scope: full numerical/tail/graph/loaded-image checks,
  then balanced complete-operator timing against the exact native code.
- [ ] If qualified and faster, shared-core integration and the canonical
  unprofiled PP2048/TG128 corpus-walk regression comparison through256K,
  preserving the independent ordinary-AR and MTP routes.

No speedup, numerical GPU equivalence, physical bandwidth limit, normal
promotion, admission or future window is claimed. R874's already-prepared
normal Q8 delivery remains next; this capsule creates no competing waiter.
