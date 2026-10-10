<!-- SPDX-License-Identifier: MIT -->
# Original indexed copy drafting — functional source WIP

This source follows d23e40ce on feature/dgx-spark. It completes the concrete
CopyIndex provider path rather than requiring client-generated continuations.
It has **not been compiled, tested, sanitized or run with CUDA/model weights**.
The owner's sequence remains functional blocks, grouped checks, integrated
original-weight GPU qualification and matched repeated performance. Earlier
receipts do not qualify these new links.

Reference: frozen TensorFold v0.6.1 commit
17c73e189f5e6a5304cda7ea37f086f9c49b4788, qwen4_exp/cuda/multi.py
MultiDecoder.copy/admit/_draft_all, imported qwen3_5/cuda/decode.py CopyIndex
and cuda/streams.py. Frozen bytes and third_party/TensorFold-LICENSE remain
unchanged. First-party C17 control is attributed; no CUDA numerical body changes.

copy_index.h/c implement frozen tuple keys with chronological occurrence chains
in a bounded open-addressing dictionary. Proposals visit newest starts first,
choose strictly longer continuations, stop at max_nodes and require min_match
tokens. This preserves original longest/latest selection rather than using
its separate backward-scan copy_chain or retaining only the latest occurrence.
update indexes [indexed,len(context)-min_match), excluding the trailing query;
shortening context never rewinds indexed or rewrites keys. Current context
bounds continuation slicing. propose returns before update for contexts shorter
than twice min_match. Positive min_match is the admitted domain; I32 equality
requires no full-context validation scan per query, and Stream owns vocabulary
validation.

The planner reserves table, per-start predecessor/key storage and a proposal
buffer under a finite metadata ceiling, checking products/sums/size bounds
before calloc. No update/propose allocation occurs. Fixed reservation can
exceed Python's populated dictionary size at long contexts; native fit and its
performance effect remain qualification gates. Disabled Streams have no index.

Stream adds copy_plan/prepare/propose/resources_get without changing public
ABI1 option/status layouts. copy_plan returns TOTAL Stream+index bytes; prepare
uses the existing total ceiling before start/retention. Resources distinguish
total/index bytes, indexed starts and unique keys. Retained/callback-active
close remains refused. continued() starts a new Stream without its old index,
matching a newly admitted original Stream. Before take, copy_propose temporarily
writes fresh accepted IDs after context, queries max(room,min_match), clips to
room and leaves logical context length unchanged. The index retains newly seen
grams. max(room,8) is required when room/depth is below8. This provider changes
no output/count, emits nothing and uses no callback, clock, device or RNG.

Draft chain adds ABSORBED and computed_begin/copies/computed_finish; existing
computed remains begin+finish with supplied proposals. Actual request control
queries retained Streams with verified fresh IDs AFTER initial MTP compute
enqueue/length updates, BEFORE remaining head row selection. Copied peers
still perform first MTP absorption. Later chain generations and serial initial
prompt drafting add no query. Remaining cohort order and original logit/
residual indices are retained. Python's CPU index runs after asynchronous
enqueue, so the C binding adds no synchronization, event, queue or worker.
Existing checked retirement still publishes actual MTP frontiers. Failure
after submission poisons retained ownership for checked own-queue close.

requests_copy_configure is startup-only/default0, before warmup/first admission.
The engine reads no environment. Every drafting Stream prepares min_match8
before admission timing/prefill; AR Streams have none. Bindings reject a
mismatched configuration and owned-index/explicit-copy coexistence. Existing
lower-level supplied proposals remain supported. Warmup admits/closes its
configured index; original count2 leaves no extra drafting-room query.

The actual device collective bench reads TENSORFOLD_MTP_COPY=="1", with explicit
--mtp-copy 0|1 override. Default remains0. Only collective/device accepts the
option. AR user Streams have no index while draft1 warmup follows configuration.
Pure plan includes requested Stream/index bytes and actual prepare has a finite
ceiling. JSONL copy_drafting and stream_resources report configuration, query
placement and observed retained metadata. They are not DEVICE completion,
acceptance or throughput evidence. These copies are distinct from KV/SSD cache
and accepted GDN operand preservation.

Concrete logprob/grammar providers, pre-forward constraint.window/decode masks
and configurable/single-engine branches remain. Then perform ONE grouped
coherent rebuild/control/lifetime/metric/sanitizer pass including preceding
unqualified sources. Copy controls must compare unchanged original indexed
behavior across ties, short contexts, temporary extensions, shrink/mutation,
collisions, clipped room, mixed/all-copied cohorts and failure/retirement.
No new copy fixture or test run is claimed here. Installed SDK/link inventory
must include lie_copy_index and rebuild header consumers; historical qualified
artifact/hash inventories are not rewritten or silently reused.

Fresh global admission/ownership/lease precedes original-weight State/logit/
token/native-fit/fault/pressure qualification. Matched repeated performance
follows; Terminal Bench is last. No model/hash/conversion/download, fetch,
dependency installation, tuning, reference restart or remote action occurs.
Persistent archive, command exits and read/patch failures:
evidence/copy-drafting-dev-r1. The source-bound
[receipt](benchmarks/2026-10-07/copy-drafting-source/verification.json) labels
all unperformed qualification explicitly.
