<!-- SPDX-License-Identifier: MIT -->

# GLM53 IQ2 prefetch-depth-2 local build/codegen screen

Date: 2026-10-12. Branch: `feature/glm53-dsa-decode-split`.
Source commit: `431285827620fd782210b80e501d3e7677a9bc8c`.

No model was opened and no GPU workload was run. HIP/ROCR visibility was
masked during builds and device-only assembly emission.

## Build pair

Control:

```sh
HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 cmake --build run/glm53-mpw2x-prefetch-control-20261012 --target synapse-lie-bench -j4
```

Exit 0. Binary SHA256: `b1162ea4d5eadef50dd6072c0545f4a92ee5dd346e072851176d25ea3f7c8c49`.

Candidate:

```sh
HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 cmake --build run/glm53-mpw2x-prefetch-depth2-20261012 --target synapse-lie-bench -j4
```

Exit 0. Binary SHA256: `447e9ed85cd57ebf95c5de3a01b12b95a51d1d64456d1dec3c4d0b5e476f030d`.

`--build-info` exited 0 for both binaries. Their only LIE GLM53 cache delta is
`LIE_GLM53_IQ2_PREFETCH_DEPTH2=OFF` to `ON`.

## Static target-kernel inspection

Target: `RoutedF16GEMMKernel<WeightType::kIQ2_XXS,256,64,2,true>` on gfx1151.
The HIP device-only assembly command exited 0 for each arm. Resource metadata
and instruction counts are recorded in
`config/glm53-kyojin-mpw2x-prefetch-build-pair-20261012-r2.json`.
The current candidate retains 32 WMMA instructions and has no spills, but uses
8,192 additional LDS bytes and emits more waits. These counts do not predict a
rate result; the matched A/B GPU test remains necessary.

## Failed local attempts retained

- The first runtime-slot draft failed its strict HIP build with exit 2 on an
  unused `kb0` lambda parameter. The parameter was removed and the affected
  callers were corrected before the passing build above.
- An initial direct clang assembly command omitted `/opt/rocm/include` and
  failed with exit 1 (`hip/hip_runtime.h` not found). Re-running the same
  device-only command with the ROCm include root exited 0.
- The earlier compile-time-slot schedule built, but static inspection showed
  96 WMMA instructions and 173 VGPRs; it was replaced before GPU testing.
