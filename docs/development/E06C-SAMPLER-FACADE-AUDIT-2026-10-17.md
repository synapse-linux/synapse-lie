<!-- SPDX-License-Identifier: MIT -->

# E06c selected sampler facade audit

This audit fixes the implementation boundary for E06c at Gufo pin
`f783fedb9bea2ec7de941f6da4e02f4a4596b29e`. The inspected generated
source is `.deps/gufo-state-access-ref-e-mtp-entry-r193-20261017`. It is a
host/source inventory, not original-model parity or GPU evidence.

The selected call chain begins with the `lie_sequence::sampler` member in
`adapters/gufo.cpp`. Both bench and server reach it through the same sequence
ABI. The member is still a provider `gufo::sampling::SamplerState` even when
its mutable policy, history, grammar, DRY and draw state are C17-owned. Qwen
`Session::DecodeStep` and `DecodeBatch` accept that type publicly; the batch
path saves/restores its nested `DrawState`. The Qwen MTP helper accepts the
same type for compact distribution, proposal verification and deterministic
draft sampling. `adapters/gufo_sampling_observer.hpp` borrows its history,
penalties, mask and draw state. Replacing only the local sequence member would
break this complete call chain.

| Inspected source | SHA256 | Remaining role |
| --- | --- | --- |
| `src/core/sampling.hpp` | `b4fe6e1f8adf516fd0ef3d15d2dbee793b61ddb51b43e9f824c44e65a440669f` | Provider type and public methods, including generic residual API. |
| `src/core/sampling.cpp` | `2306984129bff5740b5c199bec67b5179403f44b6ab59bb70b6fe583a3086cc3` | C17 forwarding plus borrowed mask/rank/numerical leaves. |
| Qwen `engine.hpp` | `2d52d74645f9e320be988bfd99debdc0e339ac1580be95585f646d43a541a7e7` | Decode request and batch sampler type. |
| Qwen `engine.cpp` | `f8d6c9c1df2d95a6da6d711cec07f2be6d511a7d40700076879b08b6d500d141` | Draft sampler copy, decode callbacks and batch draw snapshots. |
| Qwen `mtp_sampling.hpp` | `42171050d07a535633518af8d0c9d991115d66bcfb3299e7435c69e58b2c4a58` | Selected MTP entry and borrowed distribution/sample leaves. |
| LIE `gufo_request_sampler.hpp` | `60b2aa4d6a14ec4b665aa493219b04b9c1ab1cdcdd7733390ff2905b6335cf10` | Transitional C++ loan and exception projection over the C17 request state. |

The selected Qwen sampled-proposal residual already uses the C17 verifier.
The provider's generic `SamplerState::SampleResidual` and
`SamplingDistribution::SampleResidual` remain reachable from generic Gufo
speculative verification in `src/core/speculative/speculative_verifier.hpp`
and `.cpp`. They must not be deleted as a side effect of retiring the selected
Qwen facade. Its C17-enabled numerical residual calculation is already in
`lie_sampling_distribution_residual_draw`; the remaining generic provider API
is a separate compatibility caller.

E06c implementation must replace the selected sequence/request sampler type
at the C ABI boundary, then Qwen decode and MTP signatures, batch draw-state
loans and observer calls as one coherent source change. The replacement must
borrow immutable grammar/configuration and the existing numerical rank/mask
leaves while C17 remains the sole mutable state and decision owner. The OFF
path and generic Gufo speculative callers stay available. Host checks must
compare errors, history, RNG, deferred draws and output IDs for grammar,
tools, AR and MTP; normal and ASan/UBSan lifetime checks cover copy, reset,
partial failure and rollback. Source-bound HIP and linked bench/server must
pass before the source boundary is considered implemented.

The original-model parity gate remains open until the phase-E implementation
boundary is ready for GPU work, as directed by the owner. E11 then verifies
the selected grammar/tool/MTP paths with original weights. E06c cannot be
marked complete from host checks or compilation alone; this dependency must
remain visible when later implementation blocks begin.
