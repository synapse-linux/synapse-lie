<!-- SPDX-License-Identifier: MIT -->
# R794: original Mini call-contract audit during the live R792 test

R792 remains the sole `.157` workload. The exact keeper and server are live
at the retained07:27:36Z observation; task1 is still running. No task has a
final reward. Executor failures and reasoning tokens remain0, while native
trajectory repetition/JSON feedback and one token-loop episode are preserved.
This source audit neither fixes nor attributes those observations.

Read-only capture verifies the frozen hashes of original Mini's CLI and five
Harbor files. The original task configuration is captured as exact bytes and
re-hashed against its remote receipt, rather than trusting a reformatted copy.
No source, task, prompt, runtime flag or configuration is modified. Third-party
source/configuration copies remain local audit inputs, outside Git.

## Findings from the actual configured source path

- One original `terminus-2` agent, one attempt, concurrency1 and10800s timeout.
- No explicit temperature, response format or per-call override in the task
  configuration. Its `llm_kwargs` contain only the local API key and timeout.
- The original agent's parser default is `json`. It expects JSON in generated
  text; that does not itself request a constrained JSON decoder from LIE.
- Both original normal and context-summary calls forward only their prompt
  and the configured per-call kwargs. The default kwargs are empty.
- Original LiteLLM temperature and response-format defaults are `None`.
  Temperature is forwarded only when explicitly configured. No JSON format
  is introduced by the audited configured call path.
- The original `Chat` source appends each user prompt and assistant response
  to message history. This source fact does not prove correct transmission,
  tokenization, cache restoration or device state during a particular call.
- LIE's parser initializes omitted temperature to0; its adapter forwards that
  value to the sampler. The pinned Gufo `SamplingConfig` also defaults to0.
  This is no demonstrated greedy-default regression introduced by refactoring.
- The four audited LIE parser/sampler/adapter/constraint source files are
  byte-identical to those retained with selected R757. R790's host descriptor
  correction did not change these sources or their sampling defaults.

LIE's JSON-format parser and grammar provider exist, and MTP's fast verification
policy refuses a constraint-bearing request. The original task configuration
does not request that format. Invalid JSON feedback in the native trajectory
therefore cannot by itself prove that a requested grammar was ignored. This
does not establish that every supported grammar path is correct on GPU.

## Evidence limit and next required distinction

The frozen R792 server does not enable `--debug-request-dir`. Original Harbor
also defaults to no complete message or physical-ID collection here. The
normalized native trajectory is useful failure evidence, but it cannot be
silently substituted for exact raw HTTP requests or token histories.

After this original run retires, a separate bounded diagnostic must retain
private request/prompt/output-ID witnesses and compare matched AR/MTP and
cache-reuse paths. It must distinguish generated-text behavior from actual
numerical/state divergence. No new temperature, repetition penalty, grammar,
benchmark prompt or harness patch is applied to make the current run pass.
No new GPU window is frozen or admitted by this audit.

Initial AST audit exits1 because it incorrectly expected a single original
`chat.chat` site. Both normal and fallback-summary sites actually exist.
That failure is retained; the corrected audit checks both and exits0, with
exact source/configuration hashes. CPU peak50.375C<98C, GPU visibility masked.
This is configuration/source evidence, not a numerical or performance gate.
R757 remains the performance reference; the broader optimization goal stays
open and private generic-Q8 device qualification remains pending behind Mini.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r794-mini-live-contract-audit/`.
