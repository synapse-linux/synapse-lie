<!-- SPDX-License-Identifier: MIT -->
# Decode-only mHC split/collapse local build

Date: 2026-10-12 UTC  
Source branch: `feature/glm53-dsa-decode-split`  
Source base: `a06f5b11` plus uncommitted decode-only mHC fusion.

## Scope

Local HIP/C compilation only. No model was opened and no GPU kernel,
benchmark, fixture or quality test was executed. This receipt establishes that the
new opt-in graph and HIP source compile; it makes no performance or numerical
claim.

## Configuration and commands

```sh
cmake -S cmake/glm53 -B run/glm53-hc-split-collapse-decode-r1 \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DCMAKE_C_COMPILER=/usr/bin/cc \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
  -DLIE_GLM53_HIP=ON -DLIE_GLM53_HC_SPLIT_COLLAPSE_DECODE=ON
cmake --build run/glm53-hc-split-collapse-decode-r1 \
  --target lie_glm53_gpu -j 8
cmake --build run/glm53-hc-split-collapse-decode-r1 \
  --target lie_glm53_executor -j 8
```

Configuration exited 0. The initial GPU-target build exited 2 because Clang
promoted one unused local alias to an error. After deleting that alias, the
GPU target and C executor both built successfully. `git diff --check` passed.

## Artifacts

* `liblie_glm53_gpu.a`: SHA-256
  `e05eaeb635237d6cf53acb241dc99e2214f50d9eadf97c8da3f2fca7729055ca`
* `liblie_glm53_executor.a`: SHA-256
  `928fd2c308d3e8281482ce17f6ffc3d5f6c72739cd5234dee130b5e5a619dcc2`
* `numeric.hip.inc` at receipt time: SHA-256
  `b445002513433d085cd500f5991330635781c9966aa10dce33bee6750c2f0920`

The archive files are under the ignored local build directory
`run/glm53-hc-split-collapse-decode-r1/` and can be recreated from the branch.
