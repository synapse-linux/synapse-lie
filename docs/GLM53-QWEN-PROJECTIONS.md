<!-- SPDX-License-Identifier: MIT -->
# Qwen projections in the owned GLM5.3-Flash graph

The explicit `LIE_GLM53_QWEN_PROJECTIONS=ON` composition now connects the
selected LIE/Qwen numerical kernels to GLM's C17 graph. The default remains
the recorded original F32-activation scalar graph. This candidate does not
change or convert the original GGUF weights: IQ2_XXS, Q2_K and Q8_0 use their
retained packed kernels with Q8_1 activation preparation. That activation
conversion is an arithmetic change requiring original-model qualification.

The source selection now also instantiates the already retained Q4_K core
for Flash's68 KDA query/key weights; no new quantization or numerical import
is introduced. These query/key pairs share prepared input. This extension
has its own actual-geometry GPU checks, separate from the first three-format
qualification below.

`matrix_pair` groups dense, shared and routed FFN gate/up projections reading
the same completed normalization output. The private numerical interface
validates every descriptor, owner, extent and cross-descriptor alias before
launch. It prepares Q8_1 once, launches the projections on the owned stream
and waits once for the complete group. No pointer-identity cache or prepared
activation survives the call. The session allocates one18436-byte scratch
buffer at open and reuses it only after device completion; no new per-token
allocation or weight representation is introduced.

BF16/F32 and Q8 projections whose input is not a multiple of256 retain
the existing numerical path. In particular, KDA's128-wide low-rank outputs
must not be sent to the copied candidate's256-column contract. GLM's clamp10,
sigmoid/bias top8/288 routing, normalization, scale2.5, F16 latent cache and
FP32 recurrent state remain in the owned graph. The initial graph candidate
uses the copied one-row projection control for prefill. The explicit phase
API selects four-row Q2 routed-down projection only during decode; it never
infers decode from a one-token prefill tail. Legacy session steps use the
conservative prefill grouping. Actual GLM row geometry and end-to-end speed
still require separate qualification; Qwen timings are not inherited.

The existing `synapse-lie-bench` reports a distinct candidate build ID and
backend name, and preserves its workload and timing definitions. The existing
functional generation CLI also identifies the selected numerical path. No
new benchmark tool or HTTP transport is required for these tests.

## Current evidence

- Local explicit-gfx1151 Release builds succeed with the candidate enabled
  and disabled. Host CTest passes5/5 in both compositions. Unsuppressed native
  ASan/UBSan/LSan passes5/5; the additional late-allocation cleanup fixture
  passes in both builds and under sanitizers.
- A fresh coordinated .155 synthetic GPU window runs only the new Qwen
  projection checks, without repeating the previously qualified scalar,
  mHC, router or DSA suites. All759 checks pass, maximum absolute error
  `5.4016709327697754e-7` against independent FP64 formulas for the explicitly
  prepared activations. One-row/four-row and grouped/separate outputs agree
  byte-for-byte. Invalid late descriptors and overlapping outputs/weights
  reject before output mutation. These are operator facts, not original-model
  quality or token throughput.
- The synthetic command and supervisor exit0. Release23:15:56.577732UTC,
  SHAfe3432e425ac7330ce91ef2b7086b0cd9de008b67c09c550aa396d076a7ed7a6;
  strong closure23:16:09.615004UTC verifies retired supervisor/child/group,
  empty global KFD, original lease52/110474256 free and all artifact hashes.
  CPU peak49.75°C. No model file is accessed.
- The new actual-geometry Q2 down2048→4096 and Q4 KDA4096→8192 checks also
  pass36981 comparisons, maximum independent error2.491287887096405e-6.
  One/four-row and grouped/separate outputs are byte-exact. These run only
  the new geometries/formats; earlier Q8/IQ2 suites are not repeated.
  GPU/supervisor0, CPU peak66.5°C, release23:41:23UTC/SHA8a42ea3a and
  strong23:42:59UTC verify full closure and artifacts.
  [Actual-geometry receipt](../config/glm53-qwen-flash-extra-qualification.json).

At checkpoint198fa267, the first three-format graph candidate also completes
the retained original USB model prompt on .155:24 prompt tokens/eight generated,
`</think>2 + 2 = 4`, then the original stop. GPU and supervisor exit0;
release23:24:58.922660UTC/SHAd119a122 and strong23:25:47.815784UTC verify all
owned identities/groups retired, empty KFD, original lease free, artifact
hashes and unchanged six-field model identity. CPU peak83°C. Its text differs
from the earlier F32 control's13 generated tokens; correctness of this answer
does not establish exact continuation/logit parity or broad task quality.
The load/PP/TG durations remain .155 functional diagnostics, never a .157
throughput comparison. [Original-answer receipt](../config/glm53-qwen-answer-qualification.json).

At checkpoint7db7422a, the Q4/phase candidate reproduces the saved short control
response byte-for-byte: `Simple: 4</think>2 + 2 = **4**`,24 prompt/13 generated
tokens and a genuine stop. GPU/supervisor0, release6f710892 at23:48:08UTC and
independent strong23:50:12UTC verify artifacts, retired processes and unchanged
original USB model identity. This checks one answer, not token/logit parity or
broad quality. [Response receipt](../config/glm53-qwen-q4-phase-answer-qualification.json).

The unchanged .157 native2048/TG128 benchmark now completes on this candidate:
PP8.471241574/TG3.766202211 tokens/s versus the saved original
PP3.635596961/TG2.349629638. The observed increases are133.008%/60.289%.
All2048 input IDs, chunk2048/context4096/C1/greedy/Low/cacheoff and full128
outputs match the timing contract; the qualified control is not rebuilt or
rerun. Both runs record performance120W and the same fan curves. This is one
observation of the complete candidate, not attribution to any one kernel.
The long continuation differs from the F32 control, so quality neutrality
remains unqualified. [Full timings and closure](GLM53-LIE-BENCH.md),
[benchmark receipt](../config/glm53-qwen-native2048-qualification.json).

The next C17 prefill slice follows the retained LIE/Qwen last-`n_logits`
contract: all45 causal trunk/state updates run for every known prompt token,
but final collapse, output normalization, vocabulary projection and download
run only at the final token of each submitted suffix. The existing provider
publishes its frontier only after the whole suffix completes; invalid late
token IDs reject before device mutation and partial execution failures poison
the session. One-token tails remain prefill. No GPU matrix batch is introduced.
Focused lifetime/ABI CTest and native ASan/UBSan/LSan pass2/2. This slice is
not in the frozen7db7422a benchmark and has separately measured original-model
results. Checkpoint25478550 now passes the retained
original24-token .155 prompt too: the same13-token control text, position37
and genuine stop. GPU/supervisor0, CPU peak76.25°C, release79787b40 at
00:28:24UTC and strong00:28:51UTC verify full closure and unchanged model
identity. These .155 durations remain functional diagnostics, not a performance
comparison or full logit/state parity. The unchanged .157 benchmark now completes
at PP8.885479445/TG3.775221353 versus saved8.471241574/3.766202211, observing
+4.890% PP and0.239% TG variation. All128 output IDs match that Qwen-path control;
one observation does not establish a decode gain or broad model quality.
No submission scopes are included. All phases0, release9fef948a00:52:18UTC
and independent strong00:59:01UTC verify36 artifacts,72 retired IDs/groups,
empty KFD, five leases free and unchanged model stats. Qualified controls
are not rebuilt or rerun. [Full timings](GLM53-LIE-BENCH.md),
[performance receipt](../config/glm53-prefill-head-native2048-qualification.json).
[Original-model receipt](../config/glm53-prefill-head-answer-qualification.json).
[Host contract receipt](../config/glm53-prefill-head-host-qualification.json).

A short answer alone cannot establish broad task quality, long-context behavior
or no quality degradation. Sources
follow the owner order LIE/Qwen → Gufo/DeepSeek → kyuz0 `main-gfx1151`, solely
for GLM5.3-Flash; this slice requires no further numerical import.

[Selected numerical source receipt](../config/glm53-qwen-quant-port.json),
[synthetic frozen plan](../config/glm53-qwen-group-155-plan.json),
[reuse priorities](GLM53-Q2-REUSE.md).

## Explicit completed-token GPU submission candidate

`LIE_GLM53_GPU_SCOPES=ON` is a separate default-OFF candidate. It follows
the retained LIE/Qwen execution pattern: queue dependent kernels in the same
owned stream, wait for host data dependencies and the completed public result.
No new numerical body, arithmetic, format, thread or stream is introduced.
The C17 session opens a submission scope and always drains it before advancing
position or returning an error/cancellation. Native reads/writes still finish
before return, including router IDs/weights consumed by the CPU and final
logits. Scratch consumers remain ordered in the same stream. Close also drains
before freeing buffers or unregistering original weights. Scope end is allowed
to drain a poisoned context; no nesting or further model execution is permitted.

The private ABI now distinguishes successful admission inside a scope from
completed success outside it. The public session/provider ABI still returns
completed outcomes. Default-OFF numerical wrappers preserve individual waits.
Host ON/OFF lifetime/ABI pass2/2 and native ASan/UBSan/LSan pass2/2. The lifetime
fixture verifies that a numerical rejection still closes the admitted scope.
These mocks are not GPU scheduling, fault or performance evidence.
[Host receipt](../config/glm53-gpu-scopes-host-qualification.json).

The existing numerical fixture's new-only `--scopes-only` case is compiled,
not yet GPU-run. It checks a dependent Q8 chain with shared prepared scratch,
byte comparison to its own unscoped chain, an independent prepared-activation
formula, nested/late-invalid calls, host read during a scope and close with
pending work. It does not rerun earlier full projection suites. Original-model
and .157 performance acceptance remain pending. The frozen head-only .157
benchmark at25478550 does not contain this new candidate.

This investigates a specific inference scheduling hypothesis. Any C1 gain must
come from fewer unnecessary waits; extra callbacks/threads alone imply no gain.
True GPU matrix-batched prefill remains a distinct, larger change. Gufo's
DeepSeek mHC split/collapse/norm fusion remains the next numerical reference
when LIE/Qwen does not cover the Flash operation, followed by kyuz0 Flash only.
