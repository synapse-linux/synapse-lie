<!-- SPDX-License-Identifier: MIT -->
# Tool-constrained decoding

Status: core/CUDA qualification passed on feature/tool-constrained-decoding;
corrected serving build is live on .156 as r10. Original-model HTTP and Pi
read/edit/read with thinking pass. Integrate these corrected commits into develop
and hand off the exact merge to the Strix Halo owner for HIP qualification.

On bound providers, the shared tool-format policy constrains every nonempty tool list. Non-strict
functions enforce call names, framing and valid JSON objects; argument-schema
validation remains with the client. strict:true retains full schema enforcement.
The isolated parser/event/header/test fixes from dd9e37d6f and35fb558df are
prerequisites. No unrelated benchmark evidence or numerical optimization is ported.

lie_generation_grammar is owned C17: existing schema frontend, immutable tool
and reasoning composition/predicates, per-request state, original vocabulary
trie and bounded mask cache. No Python, Gufo type or CPU model forward is added.
The model supplies reasoning delimiters and optional native syntax. Composition
accepts leading whitespace before required JSON calls and permits only whitespace
or additional allowed calls after a call, matching final output parsing.

The owned CUDA executor creates independent grammars and an original-GGUF
vocabulary trie. Its admission reserves128MiB for shared vocabulary and transient
construction plus64MiB per request for grammar/state/cache storage. These are
ceilings, not measured live consumption. Numerical model formats are preserved.
Allowed bits mask original BF16 logits before greedy/temperature GPU sampling
using the existing queue and completion bridge. Transfers advance nonblocking;
request controls poll existing descriptors. Mixed cohorts use compact ascending
row indices and independent state. Only committed tokens advance grammars.
Invalid forced tokens refuse before consuming logits. Unconstrained greedy
requests retain original argmax. Pending masks retire before completion/allocator.

The HIP adapter already binds grammar-aware sampling. The shared selection fix
also enables syntax constraints on its optional non-strict tools. Its actual GPU
qualification belongs to the Strix Halo owner; CPU/CUDA results do not prove it.
An additive provider capability preserves optional non-strict behavior on
unbound providers such as GLM; strict/required/structured requests still refuse
when unsupported. The shared core does not silently relax explicit constraints.

Nine focused ASan/UBSan CTests pass: generation grammar, tool-format selection,
composition, renderer, semantic events and actual executor control with simulated
completions/IDs. They cover malformed array values, reasoning, independent state,
forced-token rejection, stop policy, mixed requests and lifetime. The scripted
fake backend deliberately emits raw faulty streams to test the parser independently
of sampling. Inert HOST syntax checks are not actual CUDA SDK or GPU evidence.
Initial build/test failures are retained in evidence/tool-grammar-20261022-r1/.
The additional sampling-owner and two HTTP contracts also pass. All changed
production C17 units and both CUDA masking units compile with the real CUDA SDK.
The GPU fixture's initial warning-as-error initialization failure is retained;
it occurred before any GPU command.

Actual CUDA qualification passes full, partial and skipped masking, GPU greedy
selection and abort of a pending upload. All1161 BF16 output values are retained
and independently compared, including wrong-bit rejection and actual kernel
traces (spark-tool-grammar-gpu-20261022-r5;21 collected hashes).
Original Qwen Q2 direct-executor qualification also passes four fresh turns:
optional non-strict JSON, required non-strict JSON, strict native and required
thinking. They generate20/20/34/48 tokens, terminate normally and each returns
exactly one edit with newText "# replacement". Saved argument JSON is checked
independently (spark-tool-grammar-model-20261022-r4;37 collected hashes).
Initial fixture failures remain retained: missing braces, manual link inputs,
skip-counter expectation, empty tool definitions and zero message byte spans.
They do not establish product failures. Corrected model inputs require a decoded
prompt witness containing both original messages and the tool schema.
The valid-native-tag regression was reproduced separately and corrected: a
literal </tool_call> inside a parameter must not close its streamed frame.
Core/HTTP ASan/UBSan tests pass after the correction.

The composed .156 r10 server preserves all existing numerical GPU objects,
QSA preparation flags, cache identity v4, context262144/chunk2048/C1, RAM4GiB,
SSD80GiB and untruncated diagnostics. Readiness, the exact binary hash, original
held lease and model metadata pass verification. A real HTTP response retains
complete raw/physical-ID witnesses. Pi then passes read/edit/read on an isolated
fixture with thinking, no assistant errors and the expected final file contents.
The first Pi attempt was sent during LOADING and returned503; it remains retained
separately from the ready-state pass. No cache files were deleted.
Build ID: spark-156-tool-constrained-df162d73-20261022.
Binary SHA256:146026b39231753991e5730b539d8f927412e236c1df579d598fa8d6318c3dc0.
The serving CPU runner's shortened source label contains a typo; the immutable
archive/inventory, full feature pin, commands and binary hash remain authoritative;
the correction is retained separately without rewriting its frozen receipts.

HIP original-weight qualification belongs to the Strix Halo owner after merge;
CUDA qualification does not establish that result. No publication, throughput
improvement, broad task-quality verdict or elimination of token-limit truncation
is claimed. Original malformed client requests remain private evidence.
