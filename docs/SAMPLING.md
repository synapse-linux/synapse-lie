# Shared C17 position-keyed sampling

`lie_sampling` and `lie_sampler` select a token from a completed host vocabulary
row. They are shared engine components with no HTTP, model-family or CUDA types.
The library is available through `lie_core`; the [shared generator](GENERATION.md)
connects its result to output credits and state acceptance. The production C
worker now derives TensorFold's prompt seed when a stochastic request omits an
explicit seed; direct sequence callers retain the documented entropy sentinel.
Sampling is host postprocessing of GPU logits, not a CPU model forward.

The rule follows TensorFold `engine/exact_sampling.py` at
`191188075bca56a7c71074a79375eb4c1cb22e1c`, with its contributor MIT notice
retained in `third_party/TensorFold-LICENSE`. The separate binary64 reduction
helper derives from NumPy v2.4.3 `DOUBLE_pairwise_sum` and retains BSD-3-Clause
in `src/sampling_sum.h` and `third_party/NumPy-LICENSE`. Source/license hashes are
recorded in the corresponding audit JSON files. First-party ownership, selection,
validation and seed hashing remain MIT. Neither Python nor NumPy is linked into
LIE; an already installed NumPy is used only to generate reference fixtures.

## Selection and ownership

Creation copies immutable seed, temperature, top-k and top-p settings, fixes the
vocabulary, plans requested heap bytes and checks the caller's budget before one
allocation. Vocabulary IDs range from zero to `vocab-1`, with vocab at most
`INT32_MAX`. The workspace holds at most `min(top_k, vocab)` candidates, or the
whole vocabulary when top-k is zero. Greedy selection needs only handle metadata.
Allocator/runtime overhead is outside this requested-byte total.

Calls accept an exact-length BF16 or F32 host row and an absolute position. Input
and output spans must be disjoint. One exclusive caller uses each workspace at a
time, without thread affinity. Selection allocates nothing and preserves input
logits. Errors preserve the output token; a later valid call can reuse the same
workspace. NaN, positive infinity and all-masked rows fail. Negative infinity is
an excluded-token mask. Configuration must be finite and top-p within `[0,1]`.
Selection requires round-to-nearest arithmetic and does not change the rounding
mode. Fast-math and floating contraction are disabled for this component.

For temperature at or below zero, select the largest finite logit and resolve
ties by the lowest token ID. Otherwise:

1. Retain the best top-k candidates with a bounded heap; sort retained candidates
   by descending logit then ascending ID. Top-k zero includes all eligible IDs;
   values above the vocabulary are clamped.
2. Divide logits in binary64 by `max(temperature, 1e-6)`.
3. For `0 < top_p < 1`, normalize exponentials using the fixed pairwise reduction
   order, accumulate probabilities in sorted order and include the first token
   that reaches the nucleus threshold. Top-p zero or one disables this filter.
4. For each retained ID, derive a uniform value from `(seed, position, token_id)`
   using the reference's modulo-2^64 SplitMix operations. Add its Gumbel value
   and choose the first maximum in sorted order.

The uniform conversion follows the reference exactly. Its largest midpoint can
round to `1.0` in binary64; that produces an infinite winning Gumbel score rather
than a hidden clamp. `lie_sampling_seed` separately streams SHA-256 over decimal
physical IDs joined with commas, then `|` and a signed decimal salt. It returns
the first eight digest bytes interpreted little-endian and masked to 63 bits,
without constructing a prompt-sized string. The C worker's omitted-seed path
uses `lie_sampling_seed_from_environment`, which applies integer
`TENSORFOLD_SEED_SALT` (unset or blank means zero) to physical prompt IDs before
configuring stochastic generation. Explicit seeds and greedy generation remain
unchanged; direct sequence callers that pass `-1` still request provider
entropy. This is a sampling seed, not a persisted model identity or a general
cryptographic API.

## Reactive and speculative integration

There is no advancing RNG state. Repeating the same completed row at the same
position yields the same choice, even after other positions were sampled.
Reordering sessions or discarding speculative positions therefore cannot consume
random draws needed by the accepted path. This is a necessary sampling property
for MTP verification, not an implementation of draft execution or rollback.

The model caller must observe READY and valid logits before sampling. It must
reserve output capacity and handle cancellation before publishing a token.
Accepted model position counts absorbed input tokens; the selected next token
has not yet been absorbed by the following forward. Sampling alone neither
accepts a CUDA state window nor commits a `lie_flow` output. A poisoned or
cancelled window has no eligible row to sample.

The selected Qwen collective groups rows by candidate width, extracts
`top_k+8` candidates on GPU, then applies the pinned host rule before the
reactive caller publishes tokens. A separate direct CUDA sampler keeps the
same margin and performs the keyed draw on GPU. The host `lie_sampler` remains
the complete-vocabulary reference and fallback. OpenAI frequency/presence
penalties, logit bias and returned logprobs have separate shared-core paths;
they do not change this reference rule.

## Reference scope

`tools/generate-sampling-golden.py` verifies the exact pinned Python source hash
and invokes its `choose` and `choose_rows` functions directly. It generates
synthetic F32/BF16 logits, including ties, masks, underflow, temperature flooring,
top-k clamp/full-vocabulary cases, top-p boundary values and absolute positions
through `UINT64_MAX`. A full 248320-token vocabulary is included. Seed fixtures
cover empty, single/multi-block prompts, extended padding and signed salt extremes. Uniform
fixtures include both conversion endpoints.

These compare the canonical host rule on complete vocabulary inputs. The
upstream CUDA path first selects `top_k+8` candidates with `torch.topk`; the
pinned CUDA gather keeps equal-threshold inputs in input-index order. In the
world-one text path, column order is physical token-ID order, matching the C
tie rule before `choose_rows` sorts and trims to `top_k`. The selected
collective uses that pinned top-k translation; the direct device sampler now
also retains the eight-candidate margin. Binary64 transcendentals may differ
across math libraries near a decision boundary; the qualification proves the
recorded vectors on the tested platform, not universal cross-platform
floating-point identity or original-model quality.

Original-model generation, sampled-token comparisons, GPU candidate extraction,
MTP verification and matched performance remain required. Fixture durations are
not prefill/decode throughput or evidence of a reactive speedup.

The 2026-10-10 worker seed-default connection is a source-only change and has
not been built or tested. Existing qualification counts below describe the
earlier sampler source snapshot.

## Qualification on the dedicated Spark

Final native Debug and ASan/UBSan suites pass **37/37**, including leak checking.
The sampler matches **436 choice vectors, 128 raw uniform bit patterns and 22
prompt seeds**. Every choice is repeated after sampling another position; BF16
inputs also agree with their exact F32 expansion. Budget/allocation refusal,
invalid inputs, alias rejection, nonfinite rows, rounding-mode refusal and
successful reuse after failures are covered. The reference header was generated
with already installed NumPy 2.5.3 on the development host; C qualification runs
on ARM64 `.158`, without installing NumPy there.

The first Debug run passes; the initial ASan run is deliberately interrupted
through its verified owned supervisor after excessive runtime. An eight-second
parent-debugger diagnostic captures repeated ASan fake-stack allocation through
the candidate-swap helper. Replacing struct-value helper arguments/temporaries
with pointer comparisons and scalar swaps preserves all numerical decisions and
removes that overhead. The same complete final fixture finishes in 0.43 seconds
Debug and 0.75 seconds ASan. Final sanitizer settings, including leak detection,
are unchanged; the ptraced diagnostic alone disables leak checking.

The [receipt](benchmarks/2026-10-03/dgx-sampling/verification.json) retains
**13 native attempts (11 pass)**, the controlled interruption (exit125/child
SIGTERM) and timed diagnostic (exit124), two immutable 290-file capsules and
**59 hash-verified files**. The only capsule change is `src/sampling.c`'s helper
rewrite. A refused debugger attach and premature collection are also retained;
no host ptrace setting is changed. At **2026-10-03 01:52:39.401867222 UTC**, all
27 recorded owned identities are absent and the same lease is free. Reference
identity and checkpoint metadata/shard stats are unchanged. GPU/platform peaks
are 45/58.9 C; minimum sampled MemAvailable is 14186840064 bytes. No original
checkpoint payload is read and no GPU computation is run in this increment.
