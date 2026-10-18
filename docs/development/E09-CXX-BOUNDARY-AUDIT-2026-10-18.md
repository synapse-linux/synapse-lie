<!-- SPDX-License-Identifier: MIT -->
# E09 C++ boundary audit

This is a source inventory, not evidence that each source is reached in every
product. The first-party control core stays C17. C++ remains permitted at the
transitional Gufo boundary and inside HIP numerical code.

| Source | Current role | Refactor decision |
| --- | --- | --- |
| `adapters/gufo.cpp` (2,009 lines) | Qwen/Gufo model and session bridge, provider calls, sampling/state/vision glue and remaining host decisions | Extract model-neutral admission, transition, ownership and output-publication decisions into C17 before retiring any reached provider path. Keep Gufo types and numerical calls inside the adapter until an owned executor passes its acceptance gates. |
| `adapters/gufo_device.cpp` (46 lines) | Gufo device validation bridge | Keep as provider glue until the provider is retired. |
| `adapters/gufo_reference_bench.cpp` (155 lines) | Optional reference benchmark bridge | Keep isolated from the production core. |
| `src/grammar_xgrammar.cpp` (99 lines) | C ABI around the C++ grammar dependency | Keep the external C++ type behind this boundary; do not spread it into C17 core callers. |
| `src/models/glm53/*.hip.cpp`, `adapters/*.hip`, `adapters/hip/*.hip` | HIP numerical kernels and fixtures | Keep numerical HIP/C++ where required by the GPU toolchain. Do not rewrite kernel algorithms as a file-organization task. |

Completed host-policy extractions: [live frontier](validation/refactor-e09-1a-live-frontier-2026-10-18.json),
[prefill/EOS setup](validation/refactor-e09-1b-setup-policy-2026-10-18.json),
and [shared generation ranges](validation/refactor-e09-1c-generation-range-2026-10-18.json).
The [remaining host-admission block](validation/refactor-e09-1d-host-admission-2026-10-18.json)
now covers constraints, forced-token frontier and source-state eligibility.
These are host checks only. They do not qualify model inference or performance.

The [format-only cache-OFF product receipt](validation/refactor-e09-1e-format-cache-off-2026-10-18.json)
closes that product's missing `Model::device_` friend-access defect. The
[optimized cache-OFF receipt](validation/refactor-e09-1f-optimized-cache-off-2026-10-18.json)
closes the source-composition and bench/server link gate; the selected cache-ON
source identity remains unchanged. Shared sequence/decode/KV ownership and
all original-model checks remain open. Extract host control decisions from
`gufo.cpp` before considering
provider-object retirement; retain HIP numerical code and the required Gufo
type bridge until their own qualification gates.

The [E09.1g host slice](validation/refactor-e09-1g-sequence-control-2026-10-18.json)
moves the four sequence-control flags and their
live, prefill, sampling, forced-token and completed-decode transitions into
`lie_sequence_control` in C17. The adapter still reads borrowed state and
performs Gufo sampler/session operations in their original order. This does
not retire the provider `Session`, centralize KV ownership, or close E09.1.

The following E09.1h host slice moves the adapter's EOS choice, terminal-token
slot, prefill chunk override and 32-byte prefill scope into that C17 control
value. The provider still writes the terminal token into the borrowed slot;
state serialization still uses the provider's numerical/state-copy leaf. The
change removes parallel C++ policy fields without changing provider-call or
copy order. Linked product verification is recorded separately in the
[E09.1h receipt](validation/refactor-e09-1h-host-config-2026-10-18.json).

The [E09.1i owner receipt](validation/refactor-e09-1i-owner-thread-2026-10-18.json)
removes the bridge's separate `std::thread::id`. The existing C17 model root
is initialized by the same `Runtime` constructor and already owns a
`pthread_t`; its read-only check now serves ordinary calls and Vision prompt
retirement. The bridge retains the prior error string and observer cleanup
exception. This consolidates owner identity but does not transfer numerical
session/KV storage from Gufo.

The source tree still contains four non-HIP `.cpp` translation units:
`gufo.cpp`, `gufo_device.cpp`, `gufo_reference_bench.cpp` and
`grammar_xgrammar.cpp`. The other twelve `.cpp` translation units in `src`
are GLM HIP kernel implementations. The `.hpp` files are chiefly adapter and
HIP interfaces; their extension alone does not prove that they own host policy.
The extraction order is host decisions in the production Gufo bridge first,
then session/MTP and Vision ownership, and only then qualified provider
retirement. The device, reference and grammar bridges stay narrow C++ leaves
while their external types are required. Numerical HIP/C++ is a separate
kernel task, not a C17 control refactor.

Next serial boundaries:

1. Prove one C17 sequence/decode/KV transition owner. Both E09.1 cache-OFF
   source/product gates are checked independently.
2. Complete the E09.2 MTP session integration without changing proposal,
   commit or rollback algorithms. Use E09.V and E11 for linked/model acceptance
   before provider retirement.
3. Handle Vision host ownership in E10. HIP image/attention math remains a
   numerical port, not part of the C17 host-policy extraction.

Do not claim that all C++ can disappear before E12: the opt-in Gufo adapter
still holds required provider types, and HIP numerical translation units are
allowed by the repository architecture. No GPU inference or benchmark was
run for this audit.
