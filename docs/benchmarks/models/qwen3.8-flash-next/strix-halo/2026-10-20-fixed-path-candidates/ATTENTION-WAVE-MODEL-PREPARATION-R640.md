<!-- SPDX-License-Identifier: MIT -->
# R640: shared attention model entry built and host-tested

The private model caller is implemented, compiled and linked into bench,
server and captured-bench clients. **No original-model GPU request or PP/TG
benchmark has run with this caller yet.** R639 remains the latest actual GPU
operator test; R636 remains the latest original-model PP/TG comparison. Normal
R627 stays selected and MTP stays paused.

## Tests actually executed

| Test | Actual result | Evidence limit |
|---|---|---|
| C17 model-entry contract | PASS, 1,130 checks; 65 accepted, 106 refused, 4 propagated failures | Recording GPU stubs, no inference |
| Same entry with ASan/UBSan/LSan | PASS, same counts | Host loans and failure handling |
| Existing span/tail/ownership compatibility | PASS, 76,680,365 checks | Original scalar launch rules |
| Same compatibility with ASan/UBSan/LSan | PASS, 76,680,365 checks | Host ownership, not GPU numerics |
| Actual provider source composition | PASS; eight wrong target/format/state/F32/conflicting envelopes refused | Exactly two shared-executor edits; unchanged header and unrelated sources |
| Host-only HIP residency reference | Compile PASS; exact qualified kernel symbol, no new device image | Runtime residency still unverified |
| Three actual client links and masked preflights | All exit 0; 21 build/link/preflight commands exit 0 | No GPU/model launch |
| Complete image preservation | All 36 selected images exact; exact R639 candidate added once | Shared identical 37-image fatbin, not proof of runtime selection |

The first CTest invocation exited 8: its four C17 tests passed, but the
source-contract reader expected a one-line CMake error. CMake wrapped the
correct rejection across a newline. The original source, JUnit and raw output
remain. Only the reader normalizes whitespace; only that failed test was
repeated, and passed. No numerical source or runtime contract was changed for
this retry. The compiled executor retains an existing narrowing warning in
the unchanged HC `max_half_cols()` expression; no warning-free claim is made.

Local work used a GPU-masked environment, nice 10, at most two compile jobs,
and a 98 C guard. Sampled CPU peak was 89.750 C. All sessions are terminal;
no remote stage or GPU window was started by R640.

## One shared owner and qualified numerical object

The borrowed-view descriptor and validator now have one C17 definition. The
historical typedef names and entry shim retain the R639 ABI: 112-byte view,
60-byte plan, with checked field offsets and alignment. The validator body
is unchanged apart from owned names/include. There is no allocation, retained
descriptor, stream wait, new model/KV owner or CPU model forward.

The new entry borrows the actual scratch, active KV prefix, sparse mask,
output and ordered stream from `Executor::Attention`, shared by bench/server.
It uses the existing ordinary-prefill signal, excluding MTP, speculation,
steering, tracing and vision. C17 admission also checks scratch/context bounds.
Only full 2,048-row sparse 24/2-head, d256, ratio4 work in the **existing late-V
regime, start_pos >= 65536**, is eligible. The first affected full chunk ends
at 67,584. Earlier prefixes, partial rows, other shapes and AR stay native.
This boundary already existed in the native selector; it is not fitted to
the R639 timing signs. Early-V and identical-mask regressions remain retained.

Both OFF and ON validate identical loans and call the same residency query.
OFF enqueues the retained native entry; literal internal
`LIE_DIAG_ATTENTION_WAVE_STAGING=1` selects the retained private entry. A
failure returns to the existing error path without launching another producer.
This is a private opt-in build, with no public CLI/HTTP option or default change.

The actual linked GPU object is reused from R638/R639 without recompilation:
object SHA256 `f6c2387c49dd8859df1d2d1fe4f211372f1e1cd1821a76ee08823db6c1d94a63`,
whole candidate image SHA256
`189d2d0b0da924d898e20fbd2f5eb8e817f94748c6c6ab965795b9befe2f4f51`.
All other archive members remain exact, except the two edited host executor
sites and additive host C17/residency objects. The linker maps confirm the
single C17 policy owner comes from core, not a duplicate matrix instance.

## Remaining GPU gates

- [x] Implement the shared C17 caller and preserve the qualified ABI/body.
- [x] Run focused normal/sanitizer/source-contract tests.
- [x] Build all three clients and verify exact complete GPU images.
- [ ] Observe actual native/candidate dispatch and equal loaded residency in
  original-model traces beyond the first late-V boundary.
- [ ] Measure the matched PP2048/chunk2048/TG128 C1 AR corpus walk through 256K,
  with cache off, warmups, ABBA, all per-context results and opposing signs.
- [ ] Replay the saved review, close/release and verify externally.
- [ ] Decide on normal admission using actual model results. Small gains remain
  eligible; component milliseconds are not a model tok/s claim.

[R639 actual GPU operator timings and all controls](ATTENTION-WAVE-STAGING-R639.md).
[R640 test/build receipt](../../../../../development/validation/qwen-attention-wave-model-preparation-r640-2026-10-31.json).
