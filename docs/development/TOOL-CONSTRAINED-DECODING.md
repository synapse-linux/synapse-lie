<!-- SPDX-License-Identifier: MIT -->
# Tool-constrained decoding

Status: implementation/qualification on feature/tool-constrained-decoding;
no develop merge or production activation yet. User requests merge after
correction, followed by a commit-specific handoff to the Strix Halo owner.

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

Remaining: actual SDK build; discriminating full/partial GPU mask and sampling
checks including pending-transfer abort; original-model optional/required/strict
calls and reasoning; HTTP/Pi verification and honest failure/resource reporting.
Keep actual exits and original failures. Only after qualification merge this
feature into develop and ask the Strix Halo owner to fetch the exact commits.
No publication, performance or task-quality promotion is implicit.
