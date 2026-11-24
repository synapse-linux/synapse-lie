<!-- SPDX-License-Identifier: MIT -->
# Q2 native16 metadata preparation

R382 implements a C17 adapter for the existing Q2 down operator. It separates
the descriptors with exactly16 padded rows remaining from a native48 map.
Native48 descriptors stay first in their original order; native16 descriptors
follow in their original order. Every appended IQ2 descriptor is copied
unchanged at the original offset. No weight, activation or numerical kernel
is converted or replaced. This is preparation, not GPU or model admission.

The native16 descriptor uses `new_index = 3 * old_index`, so its first local
row is exactly `new_index *16 == old_index *48`. The current device decodes
the index using a signed arithmetic shift. A rebase above32767 therefore
stays native48. The first such tail occurs at524320 rows in one expert;
the existing host encoder admits up to1048576. The small captured model
indices are safe, but an unsigned16-bit test would be an incorrect general
contract. The negative implementation control detects this mistake.

| CPU verification | Result |
|---|---:|
| Historical original PP2048 maps | 48 |
| Down descriptors, unchanged total | 28,956 |
| Retained native48 descriptors | 20,879 |
| Rebased native16 descriptors | 8,077 |
| Valid synthetic gather modes per map | 2 |
| Live assignments checked, both modes | 1,966,080 |
| Generic boundary cases per test | 281 |
| Padded row coordinates per test | 2,916,400 |
| Refusal/immutability cases per test | 43 |
| Signed-index fallback cases per test | 2 |

Normal and ASan/UBSan/LSan standalone CTests both pass, including the real
captured maps. Three canonical CPU core CTests pass: the new adapter, the
unchanged original map/call-limit oracle and10,872 original routed host launch
comparisons. The new symbol is present exactly once in the shared
`lie_qwen_matrix` archive used by both clients. Canonical builds disable both
GPU providers; they are not inference or original-weight performance evidence.
The guarded local build/test peak is76.25C, below its98C bound.

Four deliberately broken implementations compile and fail their specific
assertions: wrong stride, unsigned device-index limit, lost appended map and
acceptance of noncanonical source descriptors. These are rejecting checker
controls, not retained product failures. Original logs and exit codes remain.

The adapter owns no allocations, events or process-global state. Its borrowed
request/counts/source/destination/result spans must be naturally aligned,
bounded and disjoint. All geometry, conservation, canonical order, integer
limits and aliases are checked before the first write. Refusal changes no
output; successful writes cover exactly the declared map length and leave
extra capacity untouched. The synchronous call retains no pointers. A future
asynchronous upload must keep the workspace alive through its consumers;
that GPU lifetime is not proved by these CPU tests.

Still required: actual native48/native16 launch and graph/full-argument/module
binding; complete GPU arrays, encoded-weight FP64 witnesses, changed-input
replay and guards; then full-operator timing including metadata/transfer and
extra-dispatch cost. Only a qualified positive may proceed to the shared model
caller and PP/AR guards. No model default, additional quantization or PP/TG
number is admitted here. Existing precision narrowing remains a separate gate.

The capture contains historical counts/maps, not original weights, activations
or gather locality. The two CPU gather layouts are explicitly synthetic.
Native48 already skips dead16-row WMMA fragments; this adapter does not claim
new skipped compute or infer physical occupancy from static resource sizes.

[Source hashes, exact checks and remaining gates](../../../../../development/validation/qwen-q2-native-tail16-preparation-2026-10-25.json).
