<!-- SPDX-License-Identifier: MIT -->
# Original text prefix State — functional source WIP

Later unqualified source adds accepted GDN operand ownership across omitted/
waiting cohorts and same-queue restoration into the original tree. The work
lists below retain this checkpoint's historical scope; new links and pressure
behavior remain unqualified. [Current advancement](CUDA-PENDING-PRESERVATION.md).

Later unqualified functional source connects shared original startup/warmup,
per-Stream sampling reconfiguration and rounded statistics. The remaining-work
lists below retain this checkpoint's scope; they do not qualify the later links.
[Current advancement](CUDA-ORIGINAL-WARM.md).

This source follows checkpoint9222e4d5 on feature/dgx-spark. The owner requests
completion of functional blocks before grouped verification. This block has
**not been compiled, tested, sanitized or executed with CUDA/model weights**.
Earlier component controls and GPU results retain their recorded source scope;
they do not qualify this implementation or establish performance gains.

The reference is the frozen TensorFold v0.6.1 commit
17c73e189f5e6a5304cda7ea37f086f9c49b4788 under
third_party/tensorfold-v061-path: State, forward, multi, mtp, prefixes and
markers are read locally. The upstream MIT notice remains in
third_party/TensorFold-LICENSE. Existing CUDA numerical bodies are unchanged.

## Shared core selection

cuda_qwen_collective_prefix.c implements selected world1 text prefix ownership
in C17 against actual State/cache/buffer/queue owners. The device collective
bench calls additive admit_text and reports cached_tokens. Length-only
admission retains its uncached behavior. AR disables remembered states;
MTP enables them. Eight entries match MultiDecoder's default keep8. Arbitrary
keep configuration and tokenizer-derived message markers remain outside this
selected entry. Callers provide physical prompt IDs and optional message points.

Points are sorted/unique and filtered by begin+256 <= point < entry_end,
with entry_end=max(1,prompt_length-1). Original priority selection stops pieces
at supplied message points; read-ahead still forecasts the configured-width
slice. The final entry_end can lie inside a piece. Submitted prompt IDs must
equal the admitted immutable slice before the core associates a snapshot with
that prefix. No HTTP/client scheduler or upstream type owns the model State.

## Numerical cut and snapshot

Main projection and GDN front process the complete piece. An interior point
uses the original prefill chain from the current bank into the other bank,
then the prefix back. Lazy snapshot rec/conv allocation follows that back.
The intermediate recurrent result and old conv window are copied; that copied
window shifts with only prefix rows. The suffix runs from the intermediate
bank back into the original bank, followed by its separate back. Active-bank
parity follows the original cut; full-piece convolution window shift remains.
There is no decode replay, repeated front or replacement recurrence.

After main forward, all selected last residuals are saved before cloning point
tails and before prompt MTP overwrites STREAMS. Interior cut_snapshot updates
the copied prior PLE window using prefix PLE_NROW and forms its token history.
Boundary State.snapshot follows full prompt commit and clones one consistent
recurrent bank, conv and PLE tail. Its MTP frontier was calculated before
absorption: base MTP length + point row -1, excluding the point's last token.
Snapshots contain no KV or per-State scratch clone. Payload and metadata are
budgeted before numerical mutation, retaining original lazy allocation order.

Checked main commit retirement precedes remembering. Exact duplicate IDs are
removed, the new entry is appended, and the oldest entry leaves at the bound.
Entries, cuts and resume hold snapshot references. Zero-reference payload
retires on the same ordered queue; partial failure keeps unretired allocations
closable. Copy submission alone never publishes accepted HOST State frontiers.

## Prefix selection and resume

Longest exact match wins with first-entry tie order and a strictly longer new
prompt. Occupied sources, or States also holding longer prefixes, fork into a
free LIFO spare when available. Spare growth protects the source from eviction.
On bounded refusal the spare returns and selection retries excluding busy
States. In-place reuse first removes incompatible/longer entries of that State.
With no free State or match, the oldest idle kept State is released for LIFO
acquisition. Kept slot references are registered with the shared cache policy;
its drop callback releases actual snapshots and IDs. Retirement failure is
retained and refuses subsequent State reset/growth rather than publishing reuse.

copy_prefix copies accepted K/V, optional scales, index keys and
**floor(prefix_length/ratio)** complete pool blocks. MTP uses its independent
frontier and the same rule. State.resize intentionally retains ceil blocks.
restore copies rec[0], sets cur0, copies conv/PLE windows and token history,
fills main position/zero text RoPE, discards held rows and resets drafted
metadata, then restores MTP position. rec[1] and unrelated cache/scratch remain
as in State.restore. State.reset now follows original conv/rec/PLE/history/
main-position/RoPE/MTP ordering. Finished streams discard held GDN rows even
when an earlier prompt snapshot keeps their physical State alive.

A stored tail and MTP head absorb the new prompt token at the restored main
position using mtp_stage and original prefill-buffer mtp_forward without logits.
Additive RESUME_STAGE/RESUME_DEVICE use nonblocking observation and the existing
queue/completion bridge. Accepted HOST frontiers publish after checked
completion. The bench drives resume before another admission or forward. There
is no new inference worker, compute queue, CPU neural forward or SSD cache.

## Remaining functional and acceptance work

Constructor warm/full-chunk/partial-cut/one-round/reset still needs its startup
controller. Sampling reconfiguration, concrete grammar/logprob/copy providers,
original rounded statistics and actual waiting-State scratch suspension/resume
under pressure remain. The existing full-pending-cohort refusal remains.
Vision belongs to the other fork. This block does not establish full engine
algorithm/performance parity.

After the remaining functional blocks, run a coherent grouped build/control/
sanitizer campaign covering cut parity, snapshots, restore, cache copies,
lifetimes, pressure and faults against original source. Fresh SDK/vendor and
integrated equal-input original-weight GPU State/logit/token qualification
follow coordinated ownership/admission/lease, then matched repeated startup/
warmup/performance comparisons. Terminal Bench remains last.

Only local source reads/edits/checkpoint operations occur here: no upstream
fetch, build/test/SDK/model/hash/conversion/GPU campaign, dependency install,
reference restart or remote action. No own .157/.158/.161/TB process, build,
client, lease, window, waiter, reservation or live remote handle exists.
