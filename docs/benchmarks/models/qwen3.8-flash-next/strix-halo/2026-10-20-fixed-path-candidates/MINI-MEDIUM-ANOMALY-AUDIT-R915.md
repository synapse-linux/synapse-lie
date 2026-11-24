<!-- SPDX-License-Identifier: MIT -->
# R913 medium Mini: original-parser and completion audit R915

Read-only analysis of the completed original suite. The score remains17/19:
one setup exception and one assessed verifier failure. No original task,
Harbor parser, model, response, timeout, reward or source binary is modified.
No inference or GPU work is added. The [source-bound validation](../../../../../development/validation/mini-anomaly-audit-r915-2026-11-11.json)
retains counts and hashes without private prompts, reasoning text or token IDs.

## What the original trajectories actually preserve

The official Harbor0.20.0 wheel is fetched without installation. Its Terminus
entrypoint matches the exact source hash recorded in R913. With the recorded
default `raw_content=False`, an accepted primary step stores normalized
analysis/plan prose and parsed commands. A rejected response instead stores the
raw final content and original parsing-error feedback. Parsing every primary
message as raw JSON would therefore manufacture failures in accepted turns.
The companion parser comes from the same official wheel; its original-host
file hash was not separately recorded in R913, which remains a provenance
limit rather than an assumed exact capture of every original dependency.

All19receipts/configs and before/after counters are hash-bound. Eighteen primary
trajectories exist; the OCaml setup exception occurs before any model request.
Across240agent steps,236accepted normalized turns are deliberately not replayed
as JSON. The four native rejected raw responses are replayed through the
unmodified same-version parser: **all four are empty final content with
nonempty reasoning**. No malformed nonempty JSON is established by those four
rejections. This does not exclude accepted formatting warnings or errors in
responses absent from the primary trajectory.

| Task | Empty-final rejected steps | Accepted-output token counts in those steps |
| --- | ---: | --- |
| break-filter-js-from-html | 2 | 11758;2246 |
| fix-git | 1 | 259 |
| mteb-retrieve | 1 | 588 |

Five asymmetric controls verify that normalized prose is not re-parsed,
rejected raw content is handled separately, private text is not exported,
parser disagreement stays visible and invalid evidence is refused. The
original parser also accepts a synthetic trailing Markdown fence with a
warning; strict JSON rejection alone is not native Harbor rejection.

## STOP and LENGTH are distinct

All251retirement metadata lines are read from the verified server log; four
belong to unscored admission probes. The four empty responses naturally STOP
with a known selected terminal token, no observed close marker, no pending
close bytes and no stop-string match. Those terminal values also occur in
successful answer completions. Native core metadata and parser rejection agree
on absent final content. This narrows the investigation to generation/accepted
state before protocol parsing; it does not prove an MTP, numerical, tokenizer
or cache cause and does not justify fabricating an answer.

Seven other responses reach **16384output tokens while reasoning remains
open**. The original `_query_llm` catches OutputLengthExceededError and
recursively requests recovery before appending a primary agent step. Each
task's gap between completed core calls and primary steps exactly matches its
reasoning-LENGTH count:247completed calls versus240primary agent steps.
The counters/source explain this coverage gap; complete truncated raw responses
are not present for independent replay. These seven events are kept separate
from the four natural empty STOPs and from backend failures (zero).

## Repeated waiting is a separate observation

Headless passes but has13consecutive identical normalized message/action/
feedback roundtrips: one empty-keystroke terminal wait of30seconds per turn.
They request390seconds of waiting and span496.304767seconds between the first
and last recorded timestamps. This is neither a GPU timing nor proof that the
waits were unproductive. It is separate from within-response token repetition;
the native feedback and external process state must be checked before claiming
a semantic loop or fixing model behavior. The current audit does not alter the
agent's original waiting policy.

## Remaining diagnosis

TB-A01/A02/A07/A08 stay open. Exact replay of a failed HTTP request needs its
original request bytes and physical IDs; reconstructing them from normalized
successful turns would invent missing history. The next separately admitted
original-task diagnostic should use LIE's existing private
`--debug-request-dir` capture, preserving the original benchmark, followed by
matched-input MTP/AR or verifier-state comparison. This is a local preparation,
not a frozen grant or an executed task. `.157` is currently unreachable, and
no host restart, new admission or task retry has been performed. Full Mini
quality qualification remains required after any demonstrated product fix.
