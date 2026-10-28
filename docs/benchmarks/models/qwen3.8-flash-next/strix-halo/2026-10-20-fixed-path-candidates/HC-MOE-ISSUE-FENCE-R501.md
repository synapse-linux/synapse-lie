<!-- SPDX-License-Identifier: MIT -->
# Clock-free HC MoE compiler-boundary qualification — R501

The complete operator improves from 1.812073191 to 1.704925736 ms/call (-5.912976%), with all six measured pairs favorable. Original numerical outputs, actual graph arguments, loaded image and independent saved-array replay pass. This qualifies the component for shared-model integration; it is not a measured model PP/TG gain or an automatic default admission.

| Comparison | Control ms/call | Candidate ms/call | Latency delta | Pairs |
|---|---:|---:|---:|---:|
| All measured | 1.812073191 | 1.704925736 | -5.912976% | 6 |
| AB order | 1.831672708 | 1.698475997 | -7.271862% | 3 |
| BA order | 1.792473673 | 1.711375475 | -4.524373% | 3 |

Two predeclared warmup pairs and all six measured AB/BA pairs remain. Each event covers two complete in-place continuations after identical host resets on the owned stream. Transfers, full-array checks, FP64 review, graphs and image capture are outside events. No timer or diagnostic stamp buffer/store exists in this candidate. No slow sample is removed. [All warm and measured pairs](HC-MOE-ISSUE-FENCE-R501-PAIRS.csv).

## Scope and numerical contract

The private control retains compiler issue/memory boundaries at the six R499 mark positions. Expert/shared FMA order, runtime normalization width, residual/square-sum rounding, normalized-half publication, next-injection order and all four CTA barriers remain in the shared source. This is an independently measured clock-free mechanism; it does not retrospectively identify the cause of R499 instrumentation timing, prove a hardware ceiling or predict an end-to-end gain.

All96complete F32/F16 array pairs match exactly across12encoded cases, two in-place continuations and three changed-input graph replays. Independent FP64 witnesses cover737,856first-continuation values. Zero/asymmetric/tail cases, guards, negative bit controls and32timed complete-output checks pass. No new dtype narrowing, weight quantization or model mutation occurs. Parity is to the selected parent, not a new task-quality claim.

Two actual graph nodes bind all32argument values/22pointers, correct native256thread geometry and distinct functions. Original112byte/16argument ABI and allowed INJECT/NEXT alias remain. Both whole loaded HSA roles match the same audited12function image after timed work. All eleven parent function bodies and complete metadata match selected R482; static register/LDS/ISA data remain documented in the preparation, not treated as performance proof.

## Verified retirement and next action

Fixture, frozen independent review and driver exit0. Thirty artifact hashes verify:29local metadata/code files and the complete remote raw archive. GPU-masked CPU replay of every saved array is identical. The raw archive is 1,669,204,888 bytes; it is retained remotely and not copied locally. Its complete bytes also match R499. Twelve preparation CTest/sanitizer cases with leak detection and the additional loaded-image reader negative controls pass.

Plan `e6b8072265e762826ec9380b6b13db95f3989ec07674ca7c2fd45b3159c1df5f`. Admission `2026-10-28T01:43:17.684506+00:00`, supervisor132364/start55295558. Strong `96bcc32d9a39e8cef7f7090f4347ea8be075c0e858dd016ed1360cf0a47ce8c6`; release `8e6031260b6c9443d7347c2fa73f29c554fcac8f430ccffda9bca05a235d6bfe` at `2026-10-28T01:43:47.447659+00:00`. CPU/GPU peaks 83.750/40.000C.

Two independent external scans verify owned PID/start/groups absent and KFD empty; boot/model-stat/registry receipts match. Leases=[]/owner-waived-five-fds, no waived locks operated. No ports assigned or checked. No owned job, transfer, reservation or future grant remains.

Next connect the qualified body through the shared C17 model selector and the existing HIP entry, preserve all phase/shape/target fallbacks, and compare the canonical original-Q2 C1 PP2048/chunk2048/TG128 corpus walk. Bench and server must use the same code/core archives. NormalR482 remains selected until model qualification. MTP is paused;2300PP/37ordinaryAR remain open.

[Complete sources, bindings, samples and receipts](../../../../../development/validation/qwen-hc-moe-issue-fence-component-2026-10-28.json).
