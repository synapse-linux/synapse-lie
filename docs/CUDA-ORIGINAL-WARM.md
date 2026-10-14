<!-- SPDX-License-Identifier: MIT -->
# Original startup, sampling configuration and statistics — source WIP

Later unqualified source adds accepted GDN operand ownership across omitted/
waiting cohorts and same-queue restoration into the original tree. The work
lists below retain this checkpoint's historical scope; new links and pressure
behavior remain unqualified. [Current advancement](CUDA-PENDING-PRESERVATION.md).

This functional source follows f0410d7c on feature/dgx-spark. Per owner
instruction, remaining functional blocks precede grouped verification. These
sources have **not been compiled, tested, sanitized or run with CUDA/model
weights**. Earlier component or GPU receipts do not qualify the new links.

Reference: frozen TensorFold v0.6.1 commit
17c73e189f5e6a5304cda7ea37f086f9c49b4788 under
third_party/tensorfold-v061-path. The local multi.py, cuda/streams.py,
gdn_multi.py, State, prefix and sampling sources supply the control reference.
The upstream MIT notice remains in third_party/TensorFold-LICENSE. First-party
files carry MIT SPDX markers; no frozen source or CUDA numerical body changes.

## Shared original startup

cuda_qwen_warm.c implements MultiDecoder.warm with the actual shared C17
collective, State/buffers, request controllers and sampling producers. It
creates the original synthetic zero-token prompt with
N=min(prefill_rows+18+1,capacity-depth-2), requested count2, absent/greedy
sampling and draft1. Original count clipping and EOS are retained. MTP warms
when a head/depth exists even if subsequent requests are AR.

The room policy runs once before the synthetic round. Standalone prompt passes
use original selection, read-ahead, shifted MTP absorption and checked commit.
The kept point one token before the end takes the existing interior-cut path.
Prompt joining samples/takes the first token before initial serial MTP. If the
Stream still decodes, exactly one live decode round verifies/commits/drafts/
takes; count clipping or EOS can skip it. The original timing estimate observes
that actual completed decode. The helper then drops real kept-prefix references,
resets/shrinks the State to FIRST256 and returns it to the original free stack.
This cleanup runs even if that State had already been returned idle.

The caller starts warmup once at exclusive prepared startup and supplies
monotonic timestamps to step. The helper uses existing collective/request
phases and completion/fd/wake observation. It adds no worker, numerical queue,
event, implicit HOST wait, model reconstruction or CPU neural forward.
Mutation by other clients is refused while warm owns progress. Status remains
readable; cancellation and checked close remain possible. The helper accounts
its retained metadata, zero prompt and Stream before allocation. Partial
failure poisons the collective, retaining ownership until the collective drains
its own queue and releases controller holds before freeing the helper.

## Sampling profiles between retired rounds

sampling_configure copies original per-physical-State profiles. Changing a
FILLING/LIVE Stream is refused; unchanged profiles are a no-op. Pure profile
planning and idle producer/completion checks precede replacement. Changed
configuration closes retired mapped/initial/grouped/main private producers and
re-admits the same families using actual remaining resource budgets. No second
complete live sampling allocation set is admitted speculatively.

Model weights, State/cache, shared buffers, pending metadata, queue/completion,
cache policy and its captured initial room survive. Actual new sizes are added
after successful constructors; old sizes leave only after successful close.
The frozen HOST/DEVICE draft-ID maps stay borrowed. Prior sampled/verified/draft
loans expire. From the first close, a partial failure leaves a poisoned owner
with attached retained resources for checked close; mixed profiles are never
published. This admission happens outside numerical inference.

Warmup saves/restores the original coherent per-Stream profiles. A deliberately
inconsistent main/draft profile family is refused before ownership changes.
The device bench prepares absent profiles, warms once per constructed owner,
then configures its real requests. Resident trials retain the warm owner.

## Original Stream statistics

stream.h adds lie_stream_prefill and lie_stream_stats_original beside the raw
nanosecond snapshot. Prompt accounting retains ordered binary64 additions of
admission time and spent/piece durations supplied by the caller. Cached length
is fixed at first accounting. There is no implicit engine clock. Raw prefill
nanoseconds project the summed seconds; decode raw timestamps stay available.

The original view rounds own prefill/decode seconds to four decimal places,
then adds an already rounded continued() carry and rounds again. Counters add,
cached comes from carry, and min_rows ignores zero. Exact significand*625 and
power-of-two division implement decimal ties to even for bounded binary64
durations; a scaled-double half-tie approximation or locale text is not used.
continued() retains raw and original rounded carry independently. Raw counter
overflow refuses a snapshot. Binary64 is required and fast math/contraction
are disabled for this target.

The device bench accounts admission/cached metadata and shared prompt pass
time. It observes decode time before serial prompt joining, matching round's
original timing frontier. Requests expose original_stats beside raw metrics.
Run records expose warmup_flow, warmup_performed, warmup_ns, prompt rows,
prefill passes, interior cuts, decode rounds and outputs. Generation counters
start after warmup, so synthetic work is not attributed to the measured request.
The explicit older HOST sampling path retains its separately labelled scope.

## Remaining functional work and acceptance

Concrete optional grammar/logprob/copy providers and configurable/single-engine
branches remain. Waiting-State GDN operands also remain unresolved: local
source inspection shows original held indices reference shared two-bank Scratch,
while other live streams can continue flipping/writing those banks. The current
C core refuses an omitted pending cohort. This is a source-derived potential
upstream limitation, not a reproduced GPU failure. The refusal stays until
operand preservation and pressure behavior can be implemented and qualified;
accepted state is never erased to admit peers. This checkpoint does not claim
complete pressure parity or fix that path by silently changing recurrence.

After functional completion, perform one coherent grouped build/control/
lifetime/statistics/sanitizer pass including these new sources. Then obtain
fresh coordination admission/lease for installed SDK/vendor qualification and
integrated original-weight State/logit/token/fault/pressure comparisons. Matched
repeated original/native startup/warmup/performance follows; Terminal Bench
remains last. No benchmark campaign, remote action, model download/hash/
conversion, upstream fetch, dependency install, tuning or reference restart
occurs in this source block.

Persistent source archive and exact read/patch failures live under
evidence/warm-startup-dev-r1. The source-bound
[receipt](benchmarks/2026-10-07/warm-startup-source/verification.json) labels every
unperformed qualification explicitly.
