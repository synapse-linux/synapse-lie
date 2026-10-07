<!-- SPDX-License-Identifier: MIT -->
# Qwen projections in the owned GLM5.3-Flash graph

The explicit `LIE_GLM53_QWEN_PROJECTIONS=ON` composition now connects the
selected LIE/Qwen numerical kernels to GLM's C17 graph. The default remains
the recorded original F32-activation scalar graph. This candidate does not
change or convert the original GGUF weights: IQ2_XXS, Q2_K and Q8_0 use their
retained packed kernels with Q8_1 activation preparation. That activation
conversion is an arithmetic change requiring original-model qualification.

`matrix_pair` groups dense, shared and routed FFN gate/up projections reading
the same completed normalization output. The private numerical interface
validates every descriptor, owner, extent and cross-descriptor alias before
launch. It prepares Q8_1 once, launches the projections on the owned stream
and waits once for the complete group. No pointer-identity cache or prepared
activation survives the call. The session allocates one18436-byte scratch
buffer at open and reuses it only after device completion; no new per-token
allocation or weight representation is introduced.

Q4_K, BF16/F32 and Q8 projections whose input is not a multiple of256 retain
the existing numerical path. In particular, KDA's128-wide low-rank outputs
must not be sent to the copied candidate's256-column contract. GLM's clamp10,
sigmoid/bias top8/288 routing, normalization, scale2.5, F16 latent cache and
FP32 recurrent state remain in the owned graph. The initial graph candidate
uses the copied one-row projection control; four-row dispatch remains a
separate measured selection rather than an assumed GLM speedup.

The existing `synapse-lie-bench` reports a distinct candidate build ID and
backend name, and preserves its workload and timing definitions. The existing
functional generation CLI also identifies the selected numerical path. No
new benchmark tool or HTTP transport is required for these tests.

## Current evidence

- Local explicit-gfx1151 Release builds succeed with the candidate enabled
  and disabled. Host CTest passes5/5 in both compositions. Unsuppressed native
  ASan/UBSan/LSan passes5/5; the additional late-allocation cleanup fixture
  passes in both builds and under sanitizers.
- A fresh coordinated .155 synthetic GPU window runs only the new Qwen
  projection checks, without repeating the previously qualified scalar,
  mHC, router or DSA suites. All759 checks pass, maximum absolute error
  `5.4016709327697754e-7` against independent FP64 formulas for the explicitly
  prepared activations. One-row/four-row and grouped/separate outputs agree
  byte-for-byte. Invalid late descriptors and overlapping outputs/weights
  reject before output mutation. These are operator facts, not original-model
  quality or token throughput.
- The synthetic command and supervisor exit0. Release23:15:56.577732UTC,
  SHAfe3432e425ac7330ce91ef2b7086b0cd9de008b67c09c550aa396d076a7ed7a6;
  strong closure23:16:09.615004UTC verifies retired supervisor/child/group,
  empty global KFD, original lease52/110474256 free and all artifact hashes.
  CPU peak49.75°C. No model file is accessed.

Original-model response/termination and the unchanged .157 native2048/TG128
comparison remain acceptance steps. A short answer alone cannot establish
broad task quality, long-context behavior or no quality degradation. Sources
follow the owner order LIE/Qwen → Gufo/DeepSeek → kyuz0 `main-gfx1151`, solely
for GLM5.3-Flash; this slice requires no further numerical import.

[Selected numerical source receipt](../config/glm53-qwen-quant-port.json),
[synthetic frozen plan](../config/glm53-qwen-group-155-plan.json),
[reuse priorities](GLM53-Q2-REUSE.md).
