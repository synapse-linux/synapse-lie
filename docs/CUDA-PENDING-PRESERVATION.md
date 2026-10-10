<!-- SPDX-License-Identifier: MIT -->
# Accepted GDN operands during waiting — functional source WIP

This source follows e0e43377 on feature/dgx-spark. Remaining functional blocks
precede grouped build/control/sanitizer and original-weight GPU checks, per
owner instruction. The new source and prepared CPU fixture changes are
**uncompiled and untested**. Earlier receipts do not qualify these links.

The local reference is frozen TensorFold v0.6.1 commit
17c73e189f5e6a5304cda7ea37f086f9c49b4788: gdn_multi.Scratch/Tables/block/keep,
MultiDecoder.round/_make_room and State. Its MIT notice remains in
third_party/TensorFold-LICENSE. Frozen files and CUDA numerical bodies are
unchanged; no upstream acquisition occurs in this block.

## Original numerical operations and extended operand lifetime

Original held indices refer to accepted K/V/G/beta rows in two shared Scratch
banks. A waiting stream is absent from round's live segments while other
streams can write/flip those banks. Local source inspection therefore exposes
a potential operand-lifetime limitation; this is not a reproduced GPU failure.
The prior C path refused any omitted pending stream to prevent silent loss.

The new path retains the accepted operands when a stream is omitted. It copies
exact K(F32), V(BF16), G(F32) and beta(F32) bits from all linear layers, then
restores them into the current preceding bank when that stream rejoins. The
original tree folds those same inputs at the original numerical frontier.
There is no eager recurrent fold, repeated forward, replacement recurrence,
query/projection snapshot, HOST neural arithmetic or alternative GPU kernel.

This is an operand-lifetime extension for waiting cohorts, not a claim of
identical behavior when unmodified upstream loses its operands. Defined
all-selected numerical source/order remains unchanged; pressure behavior and
whole-engine algorithm/performance equivalence still require qualification.

## Shared C17 replay ownership

pending_rows.h adds replay_info, replay_detach and replay_attach. These are
device/model/HTTP-independent metadata operations, with one bounded creation
allocation and no per-call allocation, numerical work, thread, event or wait.
Resident info describes the preceding bank/base/count. Detached info names a
saved ticket with no scratch address. Caller-owned complete exact copies must
already be successfully queued before detach; restoration copies must precede
the future consumer on the same ordered queue before attach.

Detach transfers accepted-prefix ownership rather than clearing that context.
Status pending_streams counts resident and externally retained prefixes. A
detached stream cannot begin a selected cohort until attach restores its count.
Stable ID, owner, monotonic nonwrapping serial, complete extent and disjoint
resident ranges reject stale/foreign/overlapping restoration before mutation.
Other detached streams may remain absent across arbitrarily many peer rounds.
Ordinary resident-cohort completeness checks remain in the generic core.

IDLE close refuses a detached loan. A finished/abandoned context explicitly
removes it with discard_state1 after consumers retire. Checked FAILED close
still requires the enclosing owner's actual drain. No metadata counter or
queued transfer substitutes for successful numerical/commit completion.

## Model plane binding and normal-path cost

cuda_qwen_collective_replay.c binds the actual shared GDN banks. One exact
private DEVICE loan per retained prefix packs four planes of
[linear_layers,kept_rows,vector]. Four same-queue cudaMemcpy2DAsync submissions
capture or restore a prefix; full plane spans/strides are checked. The shared
native allocator/queue remain pinned by the collective. Dynamic loans and their
peak are charged to actual collective DEVICE budgets; inline owner metadata is
part of the normal plan. Pure budget refusal precedes allocation/copy/mutation.

When waiting streams rejoin, selected resident prefixes are first captured too:
old and new held positions can overlap. Every capture precedes every restore.
Restored prefixes are packed in original decode segment order, updating only
HELD base indices. Recurrent pointers, parity, front/tree/back, accepted counts,
convolution/PLE/KV/history commit and actual acceptance frontiers stay original.
Queued restoration precedes ordered saved-loan retirement without a HOST wait.

An ordinary all-selected cohort has no preservation allocation, DEVICE copy,
new event or worker. Prompt-only work uses separate original prefill scratch,
so it needs no preservation even while decoded prefixes remain pending. Peers
continuing while all omitted prefixes are already detached also need no new
preservation copy. Added bounded HOST bookkeeping is still a performance
hypothesis until measured; zero extra DEVICE submissions does not prove a gain.

State reset, remembered-prefix restore, finished-Stream reset and checked
collective close retire retained loans. From first resource acquisition, any
partial allocation/copy/metadata/retirement failure poisons the owner and keeps
attached resources for its own-queue drain/checked close. There is no uncertain
transfer rollback, automatic re-forward, new CPU model path or SSD cache.
The existing oldest-first growth/newest-end cache policy is retained. Extra
waiting loans can affect fit under pressure; exact fit/termination behavior is
an explicit GPU qualification gate rather than inherited evidence.

## Observability and prepared checks

Additive replay_snapshot reports current detached slots/row counts, actual
logical DEVICE loans and owner peak, and submitted transfer/ownership counters.
Copy counters are checked before overflow and count successful submissions,
not completed arithmetic. Device bench pending_replay records per-trial deltas,
current loans, owner peak and whether its final snapshot was observed. Failed
observation does not fabricate a fresh successful status. No extra JSON event
or benchmark schema replaces the existing record stream.

Prepared CPU controls cover a detached context across two accepted peer
generations, overlap/extent refusal, selected-before-restore refusal, stale
serials, suppression, explicit abandonment and close retention. The model
owner fixture now covers two omitted contexts, repeated selected-peer advance
without new preservation copies, ordered rejoin and zero remaining saved loans.
Its new 2D endpoint checks symbolic spans/queue/failure only; DEVICE payload is
not dereferenced and it proves no bit preservation or numerical inference.
These fixtures have not been executed in this block.

## Remaining work and qualification

Concrete optional grammar/logprob/copy providers and configurable/single-engine
branches remain. Grouped checks must cover these new lifetimes/metrics and the
preceding unqualified prompt/prefix/warm/configuration/statistics sources.
Then fresh coordination admission/lease precedes coherent installed SDK/vendor
build and original-weight State/logit/token/fault/pressure acceptance. Verify
the actual preserved planes and original tree on identical inputs, ordinary
no-copy traces, repeated wait/rejoin, newest termination, budget/transfer/
retirement faults and complete drain. Preserve any difference from the
unmodified original waiting path rather than silently calling it parity.

Matched repeated original/native startup/warmup/performance follows integrated
acceptance; Terminal Bench remains last. No build/test/SDK/GPU/model/hash/
conversion/download, remote action, fetch, dependency installation, tuning or
reference restart occurs here. Evidence is persistent under
evidence/pending-preservation-dev-r1, with a source-bound
[receipt](benchmarks/2026-10-07/pending-preservation-source/verification.json).
