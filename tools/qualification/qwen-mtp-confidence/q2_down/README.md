<!-- SPDX-License-Identifier: MIT -->
# Q2_K routed down at sixteen verification positions

This synthetic qualification probe compares the original four-row wave
in `kernels/hip/qwen_flash/moe_vector.hpp` with a fixed layout and a
packed read of the scale bytes. It retains all three physical blocks of
the K640 activation and accumulates the same full dot products. The
Q2_K format and arithmetic follow the ggml routines via the pinned Gufo
port. See the MIT notices and provenance in `kernels/hip/packed_dot.hpp`
and `kernels/hip/quantized_dot.hpp`. The probe is outside production
dispatch.

Replay both sealed runs without accessing a GPU from the unified checkout.

```sh
python3 -B tools/qualification/report-g01-c8-down.py evidence --q2-dot
```

The two local evidence directories have prefix
`evidence/g01-unified-q2-down-dot-20261212-`. The replay matches the
48 route rows in `observed.hpp` with the original capture. For layer
`i` use the 160 consecutive slots from full call `floor(75*i/47)`,
layer `i`, in the sequence of 76 sixteen-position target calls.
Weights and activations are synthetic. Preserve the seed, guards, tails,
special scale cases, original quantizer, dispatch geometry and reduction.
The two arms each have their own generic control. Compare the sum of
layer medians across the six alternating pairs and each order separately.

The second run used these three source files and the route header.
For an isolated rebuild, place copies in a fresh staging directory next
to the evidence scopes. Use the retained r2 build.sh with a private tmp
directory, the local ROCm headers and clang-22, and the retained provider
vector and planner objects. The build masks devices. Check the original
source and binary digests in the sealed plan before interpreting the logs.
Only coordinated GPU windows may execute the numeric or timed probes.

The optional `LIE_Q2_DOWN_REPLAY_REJECTED` compile definition adds the
factored integer correction and its combination with packed reads for
negative testing. The original r1 files remain the authority for that
failed build. On a numeric mismatch, reject the arm and skip timing.
A successful probe can qualify only the isolated arithmetic and operators.
