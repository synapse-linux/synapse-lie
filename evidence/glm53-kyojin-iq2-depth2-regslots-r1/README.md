<!-- SPDX-License-Identifier: MIT -->
# IQ2 depth-2 prefetch register-slot refinement

Date: 2026-10-12. State: local build and static device-code comparison only.
No model file was opened and no GPU kernel was run.

The first depth-2 candidate used `array[slot][row]` with a runtime slot.
Exact AMDHSA function metadata showed 43,264 bytes of LDS versus 35,072 in
control. The compiler emitted stores into the added LDS region. A first
replacement using a `uint4` pair removed that frame but produced a 20-byte
private segment and scratch accesses. Both were stopped before device
evaluation.

The retained implementation uses two separate per-stage arrays for encoded
groups and scales. The matched Release build pair differs only in
`LIE_GLM53_IQ2_PREFETCH_DEPTH2` OFF/ON. Both builds and `--build-info` exit 0.
The candidate with `IQ2_SCALE_REUSE=OFF` also compiles the routed target with
exit 0.

The exact target is
`RoutedF16GEMMKernel<WeightType::kIQ2_XXS,256,64,2,true>`:

| Resource/instruction count | Control | Register-slot candidate |
| --- | ---: | ---: |
| LDS bytes | 35,072 | 35,072 |
| Private bytes | 0 | 0 |
| VGPR / SGPR | 217 / 32 | 217 / 31 |
| Global loads | 48 | 50 |
| `s_waitcnt` | 108 | 106 |
| `s_barrier` | 10 | 10 |
| WMMA | 32 | 32 |
| LDS read/write | 117 | 117 |
| Scratch loads/stores | 0 | 0 |

This removes the compiler-created 8 KiB LDS frame without adding private
scratch. Two extra global loads remain; counts are not throughput evidence.
The paired original-model `.157` screen must use a newly frozen plan with the
new source and binary hashes after fresh Point and Q2 plan-specific
coordination and five-FD admission. The previous `r1` plan is superseded and
must not be staged.

## Build outcomes

- Control configure/build/build-info: 0/0/0.
- Candidate configure/build/build-info: 0/0/0.
- Candidate routed-target build with scale reuse disabled: 0.
- Scale-reuse-OFF depth-2 target assembly: exit 0; 35,072 B LDS, zero private
  bytes/scratch, 217 VGPR, 32 WMMA and 10 barriers. Its static wait count is
  104 versus 106 for the scale-reuse-ON candidate.
- Initial control compile after the first source edit exited 2 because
  `iq2_slot` was unused under `-Werror` with the feature OFF. Marking the
  variable `[[maybe_unused]]` corrected it.
- The `uint4`-pair iteration built, then was replaced before qualification
  after static code showed private scratch.
- The first final-plan/hash validation command exited 1 because its helper
  treated a binary path string as a `pathlib.Path` when reading the CMake cache
  (`AttributeError: 'str' object has no attribute 'parent'`). The corrected
  validation then exited 0 and verified the plan/source/binary hashes,
  `--build-info` exits, 68 effective options per arm and the single intended
  cache delta.

See [the machine-readable receipt](../../config/glm53-kyojin-iq2-prefetch-depth2-regslots-codegen-20261012-r1.json).
