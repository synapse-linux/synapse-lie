<!-- SPDX-License-Identifier: MIT -->
# E09 C++ boundary audit

This is a source inventory, not evidence that each source is reached in every
product. The first-party control core stays C17. C++ remains permitted at the
transitional Gufo boundary and inside HIP numerical code.

| Source | Current role | Refactor decision |
| --- | --- | --- |
| `adapters/gufo.cpp` (2,005 lines) | Qwen/Gufo model and session bridge, provider calls, sampling/state/vision glue and remaining host decisions | Extract model-neutral admission, transition, ownership and output-publication decisions into C17 before retiring any reached provider path. Keep Gufo types and numerical calls inside the adapter until an owned executor passes its acceptance gates. |
| `adapters/gufo_device.cpp` (46 lines) | Gufo device validation bridge | Keep as provider glue until the provider is retired. |
| `adapters/gufo_reference_bench.cpp` (155 lines) | Optional reference benchmark bridge | Keep isolated from the production core. |
| `src/grammar_xgrammar.cpp` (99 lines) | C ABI around the C++ grammar dependency | Keep the external C++ type behind this boundary; do not spread it into C17 core callers. |
| `src/models/glm53/*.hip.cpp`, `adapters/*.hip`, `adapters/hip/*.hip` | HIP numerical kernels and fixtures | Keep numerical HIP/C++ where required by the GPU toolchain. Do not rewrite kernel algorithms as a file-organization task. |

Completed host-policy extractions: [live frontier](validation/refactor-e09-1a-live-frontier-2026-10-18.json),
[prefill/EOS setup](validation/refactor-e09-1b-setup-policy-2026-10-18.json),
and [shared generation ranges](validation/refactor-e09-1c-generation-range-2026-10-18.json).
These are host checks only. They do not qualify model inference, cache-OFF
products or performance.

Next serial boundaries:

1. Finish the remaining Qwen C++ host admission decisions as one cohesive
   E09.1 block: constraints, forced-token frontier and source-state eligibility.
   Keep provider sampling, grammar construction and state copies unchanged.
2. Prove one C17 sequence/decode/KV transition owner and repair both E09.1
   cache-OFF source/product gates.
3. Complete the E09.2 MTP session integration without changing proposal,
   commit or rollback algorithms. Use E09.V and E11 for linked/model acceptance
   before provider retirement.
4. Handle Vision host ownership in E10. HIP image/attention math remains a
   numerical port, not part of the C17 host-policy extraction.

Do not claim that all C++ can disappear before E12: the opt-in Gufo adapter
still holds required provider types, and HIP numerical translation units are
allowed by the repository architecture. No GPU inference or benchmark was
run for this audit.
