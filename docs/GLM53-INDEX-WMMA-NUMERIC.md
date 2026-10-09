<!-- SPDX-License-Identifier: MIT -->
# GLM WMMA refinement: F16 subnormal gate

The default-OFF bounded WMMA indexer converts each F32 query element to an
F16 high/low pair, multiplies both against the original pooled F16 key with
`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`, and refines scores above an
input-scaled rank-512 cutoff with the original F32 scorer. AMD's
[RDNA3 WMMA guide](https://gpuopen.com/learn/wmma_on_rdna3/) and
[GFX11 instruction reference](https://rocm.docs.amd.com/projects/llvm-project/en/docs-7.2.3/LLVM/llvm/html/AMDGPU/AMDGPUAsmGFX11.html)
identify the F16 inputs and F32 accumulator. Those references do not give
this code a verified gfx1151 error envelope for F16 subnormal inputs. The
current cutoff derivation explicitly covers finite **normal** operands;
original pooled keys and query low halves can also be subnormal. The hardware
behavior remains an experimental question, not an assumed flush-to-zero rule.

`test_glm53_index_wmma_gpu --bound-subnormal-edge` now prepares 1,024 pooled
rows and one query. Its first 512 rows have 64 F16 normal keys near `1e-4`
and 64 zeros; the other 512 have 64 F16 normal keys near `9e-5` and 64 F16
subnormal keys near `5e-5`. The first head has 128 unit query elements and
weight 32; other heads have zero weight. The fixture checks its half-rounded
inputs on the host before launching either scorer. In the idealized
flush-to-zero counterfactual, the approximate rank-512 score is about
`0.0032005`; the challengers' approximate score is about `0.0028801`, below
the current cutoff `0.0031972`. The original F32 challenger is about
`0.0044804`, so it must enter the exact top-512. This conditional example
shows why a generic F32 accumulation argument alone cannot establish the
cutoff's safety for subnormal inputs.

The fixture compares the existing original-order F32 GPU scorer with the
WMMA scorer, applies the actual device cutoff and refinement kernels, and
fails if the final ordered top-512 differs. It does not change the model
executor, threshold, CLI or public ABI. The gfx1151 executable compiles with
GPU visibility masked; the case has **not run**. Passing one synthetic case
would rule out this particular failure on that device, not prove the bound
for every original-model input. Failing would require a conservative fallback
or a new demonstrated error envelope before promotion. The next admitted
non-performance `.155` fixture window should run this mode alongside the
existing 2K-boundary and 16K comparison, then retain stdout, exit code,
binary hash and host closure. Original-model 128K quality and matched PP/TG
remain separate gates.
