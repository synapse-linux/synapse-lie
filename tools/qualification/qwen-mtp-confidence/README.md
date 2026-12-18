# Greedy vector proposal confidence on Halo

## Qwen C1 first draft boundary

The [December 18 build](../../../docs/PROGRESS.md#december-18--qwen-predictor-starts-in-decode)
removes prompt predictor forwarding from the normal provider. Replay
the evidence with the same Python path as the reader diagnostic.

```sh
export PYTHONPATH=tools/qualification/qwen-mtp-confidence:tools/qualification
python3 -B -m unittest test_c1_decode_seam
python3 -B tools/qualification/qwen-mtp-confidence/c1_decode_seam.py evidence
```

Generate the private observer with `python3 -B tools/qualification/qwen-mtp-confidence/c1_decode_seam_probe.py`.
Use the recorded `link.json` in the device evidence directory. The
capture adds one mark per returned prompt call and hashes the final
state only. A draft between two calls fails the check even when its
inside-prefill flag is clear. The MTP decode arm must produce a
positive witness. Compare only identical physical tokens, model and
chunk size across decoders. Preserve cross-chunk differences separately.

## Q4 prompt read diagnostic

Replay the [December 18 reader comparison](../../../docs/PROGRESS.md#december-18--q4-prompt-read-boundaries)
with the three retained windows from the branch root.

```sh
export PYTHONPATH=tools/qualification/qwen-mtp-confidence:tools/qualification
python3 -B -m unittest test_c1_prompt_io
python3 -B tools/qualification/qwen-mtp-confidence/c1_prompt_io.py evidence
```

The C17 probe is private to the C1 benchmark relink. Compile with
`cc -O2 -Wall -Wextra -Werror -std=c17 -Iinclude -Isrc -c`. Use the
saved `link.json` in `evidence/g01-q4-prompt-io-20261218-r1/` for the
six linker wrappers. Verify the 47 device bundles against the native
bench before use. `G01_READ_CLOCK=1` collects process reads, reader
counters, monotonic clocks and a digest of the submitted row indices.
The final mark precedes first decode publication. It is separate
from the prompt clock and client TTFT. This observer is specific to
the single-chunk BF16/160 prompt, a single owner and buffered I/O.

When comparing storage, verify the recorded source and table metadata
before admission. The isolated direct environment omits both home
variables. Only the backed arm supplies the verified `XDG_CACHE_HOME`.
Require the actual storage event to match the plan. A missing table
can trigger expensive preparation. Do not run that arm with an empty
directory. This is separate from the benchmark's KV cache switches.

## C1 Q2 prompt continuation after 8K

Run the following checks from the qualification checkout with its
retained evidence. The first uses a private host relink. The second
replays the integrated build and requires the original failed GPU
review and a corrected offline review. Preserve both outcomes.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/c1_q2_boundary.py evidence --table
python3 -B tools/qualification/qwen-mtp-confidence/c1_q2_integrated.py evidence --table
python3 -B tools/qualification/qwen-mtp-confidence/c1_q2_boundary_http.py evidence
python3 -B tools/qualification/qwen-mtp-confidence/c1_q2_boundary_state.py evidence
python3 -B tools/qualification/qwen-mtp-confidence/c1_q2_boundary_default.py evidence
```

Compare MTP with its own adjacent controls for PP and TG separately.
Keep the AR observations on either side of the four pairs. These
are incremental costs. SSD tests use new processes for each cold
seed, partial hit and full hit. Count actual prefill calls and
validate committed IDs, proposer counts and the final dispatch
event. Exclude SSD startup and instrumented probes from both clocks.

The HTTP and state checks require the release of the preceding window.
HTTP compares three tasks across five profiles with no cached tokens.
The instrumented walks count host submissions and hash typed sections
and logits. Compare AR and MTP logits at corresponding positions.
Only MTP has the seven additional predictor sections. Neither check
can establish general model quality or throughput.

The last check compares the rebuilt automatic profile with all five
prior state probes. On the new build, explicitly disable both paths
to reproduce the old control. Disable either one to isolate the
other and leave both unset for the default. Match every chunk,
state and output to its previous role. A changed image digest
requires separate attribution even if the comparison passes.
Keep timing results attached to the measured build.

Run the uninstrumented comparison separately.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/c1_q2_auto_time.py evidence --table
```

Check the benchmark against the preceding probe by build ID,
physical input and HIP image digest. Bracket four MTP pairs with
two AR walks. In each pair A disables both continuations and B
is automatic. Keep each frontier and both clocks separate. The
historical bands in the JSON report sum seconds on the older
256K walk to locate follow-up work. They cannot extend the rebuilt
benchmark beyond its six measured increments.

## C8 predictor transition at 8K

`c8_resume8k.py` isolates the diagnostic fixed depth from the
automatic controller. The previous narrow and wide 8K comparison
fixed `LIE_QWEN_MTP_DS4_DEPTH=2`. The integrated batch-to-solo
transition requires automatic depth, so switching only
`LIE_DIAG_QWEN_Q2_C8_RESUME` under that setting cannot select it.
Run fixed depth, unset depth with the seed disabled, then unset
depth with the seed enabled. Preserve the eight physical prompts,
sequence order, native capacity, greedy policy and prefix misses.

The wrapper in `seed_peers/observe-transition.c` records the previous
hidden base, token count, predictor position, batch seed, new solo
seed and pending flag. Require a single marker inside the first
solo call for user 5 when enabled. Match previous target progress,
committed IDs, typed prompt state and logits, with proposals
counted independently from acceptances. The extra proposal at 8K
did not change committed progress. No throughput inference follows.

~~~sh
q=tools/qualification/qwen-mtp-confidence
python3 -B -m unittest discover -s "$q" -p 'test_c8*.py'
python3 -B "$q/c8_resume8k_result.py" evidence
~~~

This offline check requires the three handoff probes, the prior
wide verifier and ordinary clock inventories, and the 2K cold
handoff controls including their retained failure.

## C8 prompt ownership and final decode batches

From the unified checkout, replay the sealed December 17 and 18
cohorts with no model or network access.

~~~sh
q=tools/qualification/qwen-mtp-confidence
python3 -B -m unittest discover -s "$q" -p 'test_c8*.py'
python3 -B "$q/c8_drain.py" evidence
~~~

The reader requires the narrow 8K, wide-down and wide-clock inventories
and their verification inputs. It audits one whole prompt at a time
and one decode batch between consecutive grants in these fixed traces.
It checks each user's cursor, budget, committed output and retirement
against the shared service clock. The cold turns each have four chunks.
A serial prompt can release into a multi-row decode.

Trace IDs 1–8 correspond to physical job indices 0–7. Each counts entry
holds calls, drafted tokens and accepted tokens. The one-draft vector
witness binds row counts to clipped credit. Debit these drafts from each
job's proposal ledger to count solo proposals. A solo credit alone does
not witness a proposal. Service time excludes prefill and queueing.
Compare common aggregate counts and the distribution of completed IDs
per user together. Only the complete 1,024 IDs match across all users.
The ordinary runs have individual submission origins. Their duration
spreads do not give exact timestamps for the last batch.

For local asynchronous ownership checks run CTest
`expert-stream-core-region-lifetimes` and `core-scheduler-mixed-arrival`.
The region fixture holds the first operation through seven more admissions.
It includes eight cold prompts, alternating cold and partially restored
prompts in both starting orders, one restore and all restores. Only cold
turns suppress decode. Full hits skip prefill.

## Q2 C8 verifier phase clocks

Run the following offline from the unified checkout once the two
December 18 scopes have been collected and independently released.

~~~sh
q=tools/qualification/qwen-mtp-confidence
python3 -B -m unittest discover -s "$q" -p 'test_c8*.py'
python3 -B "$q/c8_down16_clocks.py" evidence
~~~

First replay the separate verifier audit. Verify identical device
payloads in the ordinary and observed links of this build. Require
`cold-exclusive` in both identity and readiness. Check the same
historical corpus, per-user outputs, cache settings, commands and
proposal counts. Time only unwrapped cohorts in R ABBA R BAAB R
order. R uses AR, A uses narrow MTP and B sets the additional
`LIE_DIAG_QWEN_Q2_VERIFY_DOWN16` switch. Each cohort makes 32
prefill calls and emits eight sets of 128 tokens. Include startup
queueing in the per-user first event interval measured from cohort
admission. Sum executor phase clocks once per cohort. Sampling
per-user decode times and adding them would double count shared work.

Report paired PP, TG and wall deltas separately. Retain the earlier
combined speed screen for comparability. It needs all four positive
TG pairs, less than 0.5% absolute pooled PP change and a positive
wall change. A phase result remains visible whatever the combined
outcome. Neither this screen nor the two diagnostic traces qualify
other context lengths or model families.

## Q2 C8 verifier down audit

From the unified checkout, use the retained diagnostic scopes offline.

~~~sh
q=tools/qualification/qwen-mtp-confidence
python3 -B -m unittest discover -s "$q" -p 'test_c8*.py'
python3 -B "$q/c8_down16_result.py" evidence
~~~

Compare the narrow GDN control with the same MTP configuration plus
`LIE_DIAG_QWEN_Q2_VERIFY_DOWN16=1`. The latter combines two 80-slot
routed down launches into one only for 16 verifier positions. It leaves
the two epilogues separate. Inspect the 15-position tail independently.
Require eight exclusive FIFO turns, four chunks each, zero decode
starts within any turn and 1 through 8 eligible rows after each release.
Check output IDs, state and logits against the prior control. Resolve
host addresses separately in each build. Compare loadable sections,
resource metadata and dynamic bindings across all 47 device objects.
The full bundles differ across builds. The two arms within this probe
share one binary. Timing requires a separate unwrapped run.

## C8 host submissions

Replay the Q2 C8 diagnostic from the unified checkout without a GPU.

~~~sh
q=tools/qualification/qwen-mtp-confidence
python3 -B -m unittest discover -s "$q" -p 'test_c8*.py'
python3 -B "$q/c8_target_shapes.py" evidence
~~~

`g01-q2-c8-target-paths-20261218-r1` contains the exact commands and
link inputs. Compile `c8_launch_observer.c` separately as C17 with
the HIP headers. The diagnostic executable links it with the original
four-chunk observer and wraps `hipLaunchKernel`. The two batch hooks
run on the owner thread at eight-row DECODE_BEGIN and DECODE_END.
The wrapper forwards arguments once and retains successful submissions
only. A bounded table encodes executable-relative symbol offsets,
grids in blocks, block sizes and dynamic shared memory. The parser
converts grids to global work items before comparing to rocprof.
An unresolvable symbol, missing return or overflow invalidates the run.
No timing from this link enters the ordinary comparison.

Validate prompt grants independently of the launch log. Reconstruct
the accepted drafts as well as decode rows. The leading draft block
can have the same embedding extent as the target. Split by markers,
then isolate the 76 full sixteen-position targets from the final
fifteen-position case. Match exact demangled symbols and grid/block
sizes in order for the 689 Q8 projections and routed IQ2/Q2 launches
per full target. Distinguish the two 81920-work-item Q8 paths using the
associated quantizer. One uses K6144 and two slices. Shared down has
K640 padded to 1024 and one slice per quantization. Compare the
executable GPU sections and dynamic bindings separately. Host
submission is evidence of selection. All kernel times in the JSON
originate from the older device trace on `6975adca9`.

## Fixed C8 serial prompt comparison

Use the Q2 input archive from the first two-position resume trial.
Its first remote review rejected an unexpected identity field.
The offline inventory check preserves that failure and verifies user
order and IDs. The old prefill capacity was 4096. Use only its input
and output identities. Never pool its timings with this comparison.

~~~sh
q=tools/qualification/qwen-mtp-confidence
python3 -B "$q/q2_resume_report.py" evidence
python3 -B -m unittest discover -s "$q" -p 'test_c8*.py'
python3 -B "$q/c8_fixed_2k.py" evidence
~~~

The new comparison fixes eight users, one cold 2048-token chunk per
user, native context 16384, TG128, thinking on and prefix retention off.
In each trace require one complete FIFO prompt before resuming the
eligible rows. Check both edges of each chunk and decode batch, including
the identity of the owner, and reject skipped serial numbers. Keep the
four-chunk 8K controls for coverage of inter-chunk waits. A single
chunk cannot exercise those waits. Compare shared state by layer and
role, including the predictor cursor relative to the actual prompt.

R is ordinary AR. A and B are MTP with narrow verification disabled and
enabled respectively. Only unwrapped runs enter the R ABBA R BAAB R
comparison. Match the first A with the first B and so on. Compute PP
from 16384 prompt tokens per cohort and aggregate TG from 1024 generated
tokens. The wall rate includes both phases. Each phase uses its own
timer. A shared decode interval contributes once even with eight users.
The three AR runs provide a bracket for drift across the MTP blocks.
These controls do not establish C1 throughput or general task quality.

The frozen reviewer exited 1 when raw demand grants differed. Keep that
failure visible. The offline audit reproduces it before comparing each
row's consumed positions and emitted IDs. This two-position rule applies
only to the traced fixed-depth batch. It rejects a grant that crosses the
one-position boundary, changed singleton budgets and compensating changes
between users. No selector default follows from this offline audit.

## Four-chunk C8 credit review

Run from the unified checkout after collecting the released 8K inventory.

~~~sh
q=tools/qualification/qwen-mtp-confidence
python3 -B "$q/c8_multi_result.py" evidence
python3 -B -m unittest discover -s "$q" -p 'test_c8*.py'
python3 -B "$q/c8_http_turns_result.py" evidence --table
python3 -B "$q/c8_http_ssd_result.py" evidence --table
~~~

The C17 core, multiuser bench and HTTP server default to
`cold-exclusive`. FAIR and SWEEP remain explicit controls. At C8
each of the eight distinct cold prompts owns prefill from grant
through return of the fourth 2048-token chunk. Require contiguous
trace sequence numbers, matching begin/end events and no decode
start before the matching release. Check the first eligible decode
batch after each turn, reaching eight rows after the eighth. The
negative fixture injects a new decode or another user's prefill at
all five boundaries of each prompt, retaining event numbers.

Keep the three traced runs separate from the eleven ordinary runs.
Use the same two-position credit rule and predeclared speed screen
as at 2K. Report both the elapsed time across 1,024 outputs and the
mean service time per executor call needed to match AR. Compare
per-cohort means since AR and MTP have different repetition counts.
The partial cache exemption applies to decode during a serial suffix.
Verify it separately in the HTTP replays, including cold cancellation.

## Fixed C8 credit recheck

~~~sh
q=tools/qualification/qwen-mtp-confidence
python3 -B "$q/c8_credit_result.py" evidence
python3 -B -m unittest discover -s "$q" -p 'test_c8*.py'
~~~

R2 fixes the reviewer before launch. Rebuild its source from the
hash-pinned R1 parser with `c8_credit_review.py` and compare it with
the sealed bytes. Verify all hashes, predecessor, cloned executables,
inputs, options, effective targets and exact output IDs. Preserve
each unequal raw reservation. Only the fixed one-draft multirow path
uses the two-position bound. Singleton credits must match exactly.
The replay refuses adaptive depth. Review every traced prompt and
its next decode separately from the eleven ordinary timings above.

The speed screen requires four positive paired TG changes, positive
pooled wall change and less than 0.5% absolute pooled PP change.
The selector affects decode. A passing screen alone cannot promote it.
The host test `core-gdn-narrow-cancel` uses the real C core and resource
ledger with a synthetic provider. It does not certify device retirement.

## Full two-position verification at eight users

Run `python3 -B tools/qualification/qwen-mtp-confidence/c8_full_target.py evidence`
to recheck the separate HC/GDN witness at `6975adca9`. Its scheduler
predates the current cold ownership checks. Its 416,424 dispatches
include prompt chunks and predictor work. A grid for 16 positions
alone is ambiguous. Exclude draft bodies, require the full target
census, and verify packed up projections and adjacent down launches.

Across 76 target blocks (1,216 positions examined), the mean sum of
kernel durations was 110.760 ms. The rows below use this sum as the
denominator. They cover only the seven largest families.

| Target operation | Mean ms per block | Share of kernel time |
|---|---:|---:|
| Q8 projection | 26.363 | 23.80% |
| Q2 down | 20.960 | 18.92% |
| IQ2 gate/up | 19.978 | 18.04% |
| Attention | 11.528 | 10.41% |
| HC down | 8.568 | 7.74% |
| HC up | 6.505 | 5.87% |
| GDN recurrence | 4.826 | 4.36% |

Within each block, take the union of timestamp intervals before
counting gaps. Across all blocks 15,622 ns of apparent overlap and
817,935,140 ns of uncovered intervals separate the inclusive sum from
the measured spans. The trace cannot identify the cause of those gaps.
Trace timings exclude draft blocks and must stay apart from ordinary
throughput and the number of tokens actually emitted.

The two successive eight-row HC down launches per projection took
62.55 and 25.77 microseconds on average across 7,372 pairs.
The sum of positive gaps between halves is just 15.40 ms over the
entire capture. Removing that gap alone would save about 0.20 ms per
full call at this cadence. Any larger gain requires reducing the
work of the launches. No cache-hit rate or bandwidth follows from
their time difference. Prioritize Q8 projection and routed experts
when comparing the full target at fixed prompt and accepted output.

## Narrower Q2 verification

Use the composed provider source from the narrow build for the
selector fixture. The previous provider still uses `--paired`.

```sh
q=tools/qualification/qwen-mtp-confidence
python3 -B "$q/c8_phase_routes.py" .deps/gufo-state-access-g01-q2-gdn-narrow-prov-r1 --narrow
python3 -B -m unittest discover -s "$q" -p test_c8_narrow.py
python3 -B "$q/c8_narrow_result.py" evidence --table
```

In the matched 8K diagnostic, only `LIE_DIAG_QWEN_GDN_NARROW` changes
between controls and candidates. Hold cold grants through all four
chunks. Check per-user accepted counts and IDs, target widths,
all 135 prompt sections per user, and the 99 service intervals.
Separate narrower calls from subsequent mixed groups that can pay
for pending state. The first call and six final singleton calls keep
ordinary verification. Interpret the clocks as diagnostic only.
Each `batches` entry contains participating users, emitted IDs and
elapsed nanoseconds. The first call is at index zero. Index the
per-user ledger independently, since shared intervals count once
per participant there.

## Decode service by width

Use the released eight-user controls and diagnostic ABBA on the same
provider build. Every cold prefill holds a single prompt turn through
all four chunks. Each of the first seven releases allows one decode
batch before the next prompt. Start counts those batches. Full counts
eight participating users. Tail covers the remaining batches once a
user completes. Keep these stages separate from HTTP latency.

```sh
q=tools/qualification/qwen-mtp-confidence
python3 -B -m unittest discover -s "$q" -p test_c8_width_cost.py
python3 -B "$q/c8_width_cost.py" evidence --table
python3 -B "$q/c8_width_result.py" evidence --table
```

In the first comparison each executor interval contributes once to
the shared service clock and once to each selected user's ledger.
The ratio of summed user time to shared time gives a duration-weighted
row count. No start, full or tail duration can be read from this
ratio alone. The second comparison uses separate instrumented probes
that capture the existing `LIE_TRACE_DECODE_END` duration and serial
number. Replay checks every row against the original trace, each user
timer against its participating batches and the sum of unique batches
against the service counter. Keep these probes out of release rates.

For these two greedy Q2 probes, `verify_transition` also matches
each multi-user target width to the sum of the per-user budgets
capped at two. Calls 82–85 cover the 16, 16, 15, 14 transition.
The CPU `qwen-gdn-pair-lifetime` fixture uses the emitted counts for
calls 82 and 83 to check pending state on the first ordinary call.
Only 11 narrower calls have two target positions for every user,
six between complete prompt turns and five after the first user
finishes. Of the three six-user calls in the tail only two qualify
by shape. These counts establish neither numerical parity for a
wider dispatch rule nor any speedup.

The original remote parser rejected the additional record. The replay
first verifies the closed inventory and reproduces the exact failure.
It then passes the original stream to the cost validator and omits only
its cost lines from the legacy trace parser. For any future capture
build the reviewer with `corrected_reviewer(reviewer(original))` before
freezing. Preserve the earlier reviewer for historical replay.

## Matched Q2 corrected requests

Run from the qualification tree with the retained December 17 receipts.

```sh
q=tools/qualification/qwen-mtp-confidence
python3 -B -m unittest discover -s "$q" -p test_c1_corrected.py
python3 -B "$q/c1_corrected_result.py" evidence --table
```

`c1_corrected.py` is the frozen reviewer. The eight single-user AR
commands derive from the C8 corrected arm with cohort-only flags removed
and cold-exclusive selected explicitly. The cohort had that default.
The comparison binds both releases, the same executable and tokenizer,
each physical input, the host routes, complete observed state sections
and generated IDs. Output digests cover signed little-endian 32-bit IDs
excluding the stop. A natural stop includes a final zero-output decode.
A matching answer can fail the task oracle. No rate comes from these
instrumented processes. Use the paired timing runs for PP and TG.

## Mixed C8 prompt replay

From the qualification worktree with retained evidence, run

```sh
python3 -B tools/qualification/qwen-mtp-confidence/c8_mixed_turns_result.py evidence --table
bash evidence/g01-q2-c8-mixed-turns-20261217-r1/restart.sh
```

The bounded diagnostic driver primes only users 0, 2, 4 and 6.
It preserves the benchmark source. Verify the generated input IDs
and link receipts before interpreting the trace. Each of four probes
has four seed jobs, followed by eight measured requests. The offline
reader reconstructs each prompt by job ID, checks that no other
prefill began before completion and counts the decode starts only
between chunks of validated suffixes. Compare the end state and
stop-aware output of each user to the earlier all-cold AR or combined
MTP task. Preserve every failed grade even when the controls agree.

## Rebuilt eight-user controls

Run these checks at the qualification worktree root with the archived
inputs. They perform offline verification only.

```sh
q=tools/qualification/qwen-mtp-confidence
python3 -B -m unittest discover -s "$q" -p 'test_c8*.py'
python3 -B "$q/c8_integrated_result.py" evidence --table
bash evidence/g01-q2-c8-integrated-20261217-r1/restart.sh
```

The replay checks build receipts, 47 gfx1151 objects, raw logs,
review and release. It compares default and explicit values of
the four C8 options for Panel16, prompt HC, paired GDN and packed
verifier HC. Each of four orders has both configurations under AR
and MTP. Other options stay fixed. Only the sixteen regular benchmark
processes enter the clocks. Four separate observers check prompt
ownership, ordered chunks, release, state and decode width. A passing
replay does not qualify a different build, HTTP or cache configuration.

## Q2 C8 verification at fixed prompt selection

Replay the released experiment from the root of the qualification
checkout. Keep the two AR brackets separate from the four paired MTP
blocks. Each process runs one cohort of eight distinct 8K physical
inputs. PP counts 65,536 tokens, aggregate TG counts 1,024. The
separate diagnostic processes supply event order and prompt state.
The verifier compares all timed rows to the same users in the earlier
serial campaign.

```sh
q=tools/qualification/qwen-mtp-confidence
python3 -B -m unittest discover -s "$q" -p 'test_c8*.py'
python3 -B "$q/c8_serial_decode_result.py" evidence --table
python3 -B "$q/c8_phase_routes.py" "$paired" --paired --sanitize
```

In the final command `paired` is the matched provider source with
per-executor verification options. The unset mask selects the prompt
pair and verifier pair in the eligible configuration. Diagnostic
`LIE_DIAG_QWEN_GDN_PAIR=0` and `LIE_DIAG_QWEN_BATCH_HC_UP=0`
independently restore ordinary verification. They leave the prompt
switches alone. The fixture checks the unset mask and all 16 explicit
combinations, C8 boundaries and route exclusions. It runs on the CPU.
Use a full rebuild after changes to executor options.

## Automatic Q2 C8 prompt check

Use the composed gfx1151 provider with the same options as the retained
serial control, including C1 greedy vocabulary and fused router. Compare
the host selectors in two separate processes. The extractor pins all
three source files. These checks do not run inference.

```sh
q=tools/qualification/qwen-mtp-confidence
python3 -B "$q/c8_phase_routes.py" "$control" --sanitize
python3 -B "$q/c8_phase_routes.py" "$candidate" --automatic --sanitize
```

In the intermediate prefill-only revision the unset mask selects the prompt pair only.
`LIE_DIAG_QWEN_Q2_MTP_C8_PANEL16=0` and
`LIE_DIAG_QWEN_Q2_MTP_C8_HC=0` retain independent controls.
At 16K context and 2K chunk capacity, the first four aligned target
chunks can use the two prompt routes. Slots other than eight retain
their previous policy. GDN pair verification and wide packed HC
remain independent. The four switches do not alter AR prefill.
Before comparing GPU timings check the uninstrumented binary and
the separate route witness against the previous explicit mask,
including restored state and the SSD policy identity.

## Q2 eight-user partial RAM diagnostic

Replaying the same eight requests with ordinary benchmark repetitions
can hit the entire prompt. To require a new suffix, the [diagnostic
driver](c8_ram_driver.py) generates a temporary C17 client from the
pinned core driver. A single substitution in its caller runs two samples
with independent witnesses. Keep the production source and samples
unchanged. This diagnostic inherits the core build ID and has its own
executable digest. Never use its times for a throughput claim.

1. Use the same 65,536 physical IDs per group as the cold task control.
   Submit the first 6,144 IDs of each slice with a one-token output cap.
   Require a separate grant covering three successive chunks per user.
2. With the same core submit all eight 8,192-token inputs. Use automatic
   RAM accounting, no live reuse and no SSD. Require a completed RAM
   restore of 6,144 tokens, a reuse event and one 2,048-token suffix.
   Match every dispatch and decode credit to its owner. No cold grant
   may be acquired on an actual hit. A miss invalidates this comparison.
3. Match the captured state by job ID, then compare typed descriptors,
   payload hashes, actual output IDs, stop reasons and grades against
   the original cold probe with identical mode and physical input.
   The [independent review](c8_ram_review.py) checks commands and jobs.
   The [replay](c8_ram_result.py) checks the released evidence and traces.

From the qualification checkout with its private evidence retained, run

```sh
q=tools/qualification/qwen-mtp-confidence
python3 -B "$q/c8_ram_result.py" evidence --table
python3 -B -m unittest discover -s "$q" -p 'test_c8*.py'
```

## Q2 eight-user tasks with ordinary stops

Use the released private evidence tree from the same qualification checkout.
The [task probe](c8_serial_tasks.py) keeps the instrumented binary from
the [matched run](c8_serial_compare.py). Test direct and corrected prompts
independently with empty cache. Each arm uses eight distinct 8,192-token
requests, four 2,048-token chunks, native 16K context, greedy selection,
thinking off and an output limit of 128. Preserve stop handling. The
prompt arm enables Panel16 and deferred HC prefill. The combined arm
also requests GDN pairing and packed HC verification. Count full-width
GDN pair witnesses separately from requested switches.

```sh
q=tools/qualification/qwen-mtp-confidence
python3 -B "$q/c8_serial_task_result.py" evidence --table
python3 -B -m unittest discover -s "$q" -p 'test_c8*.py'
```

The [replay](c8_serial_task_result.py) verifies the released chain and
the auditor before reconstructing every physical input independently.
It checks the token decoder against 16 shorter archived completions.
An EOS-only row may return zero tokens once at the end of a stopped
sequence. Reconcile positions and requested credits, compare emitted IDs
with AR and grade the decoded arrays against the task oracle including
types, order and length. No output ID is inferred for an unreported stop.
Compare typed state at the last prefill return, before any decode for
that user. Keep this instrumented quality run separate from throughput,
HTTP transport and cache restore tests.

## Automatic Q4 C8 dispatch

The [automatic test](c8_q4_auto.py) uses the same eight original
PP2048 slices as the cold timing test. Run AR off, MTP automatic,
MTP off and AR automatic with the sealed row file and no KV retention.
Only the controls set `LIE_DIAG_QWEN_Q4_C8_F32_PREFILL=0`. Use the
private [observer](seed_peers/c8-auto.c) linked with GNU `--wrap` for
the four functions named by its wrappers. Keep the native benchmark
and server unchanged. Verify the HIP image against the same-build
native client. The previous timing build has a different image hash.

Each bracket must contain one full prompt on the selected sequence.
Record only successful grouped host returns inside the bracket. Require
12 decisions, admissions and returns per automatic prompt and zero
in controls. The [archived comparison](c8_q4_auto_result.py) checks
every output, draft count and batch count against the previous study.
These observations cannot establish GPU symbol execution or a speedup.

With the same environment and archives as the timing replay below, run

```sh
python3 -B "$q/test_c8_q4_auto.py"
python3 -B "$q/c8_q4_auto_result.py" evidence
```

## Eight-user Q4 cold-exclusive timing replay

The [frozen reviewer](c8_q4_exclusive.py) uses the multi-user default
on the native core client. Only the four host client objects were
rebuilt at `3b3ea9ea5`. The HIP image from `3a881efe6` is unchanged.
Use `reviewer().commands(stage, model)` to reconstruct the ordered
argument vectors and per-arm environment. Keep the original eight
disjoint 2,048-token slices, chunk 2,048, TG128, 16,384 positions and
the same sealed Q4 row file. The file backs model weights. All KV
retention is off. Both policy records must say `cold-exclusive`.

From the unified checkout with private archives, NumPy and
`llvm-readelf`, the following commands run offline.

```sh
q=tools/qualification/qwen-mtp-confidence
r=tools/qualification/row-backing/residency/late/profile
export PYTHONPATH="$q:$r:$r/experts:$r/integrated/shared${PYTHONPATH:+:$PYTHONPATH}"
python3 -B "$q/test_c8_q4_exclusive.py"
python3 -B "$q/c8_q4_exclusive_result.py" evidence
```

In each series compute PP with 16,384 input tokens per cohort and
aggregate TG with 1,024 outputs. Pool token counts over total phase
time for the two cohorts per setting. Require improvement in both
pairs and a pooled gain greater than the spread of the two control
rates (fast / slow minus one). Repeat in reverse order. Assess AR
and MTP independently, with separate PP and TG decisions. Require
matching output IDs and proposal counts. Preserve each slow job,
delivery wall time and batch counts. Use the earlier FAIR records
only to check model, backing, numerical image, IDs and counts.
The [HTTP replay](#eight-user-q4-http-replay) checks the behavior
between chunks that single-chunk timings cannot show.

For each cohort, `latency` contains arrays indexed by the same
zero-based user as the output hashes. `queue_ns` spans admission to
the first worker step. `first_token_ns` and `total_ns` start before
individual submission and end when the native client observes the
first token-bearing event and the terminal event, respectively.
Report medians by submission position. These overlapping clocks
cannot be added to compute throughput.

## Eight-user Q4 HTTP replay

Use the local `evidence/g01-q4-c8-http-20261217-r1` archive. Run
`bash evidence/g01-q4-c8-http-20261217-r1/restart.sh` from the unified
checkout with the existing NumPy and llvm-readelf prerequisites. For
just the HTTP receipt, with no GPU, use

```sh
q=tools/qualification/qwen-mtp-confidence
shared=tools/qualification/row-backing/residency/late/profile/integrated/shared
python3 -B "$q/test_c8_q4_http.py"
PYTHONPATH="$shared" python3 -B "$q/c8_q4_http_result.py" evidence
```

The private server link uses the flags of the retained server objects,
`-Isrc` and `seed_peers/c8-http.c`. Add one linker `--wrap` for each of
its six wrappers. Check the original build identity and exact HIP image.
Only this diagnostic link enables and drains the trace at record time.
Do not install it or report its timing. The driver binds loopback and
never executes a tool. Its three inputs match the C1 fixtures. The last
input repeats eight times behind a barrier. Compare the output streams
in admission order only after verifying that all eight peers match the
single typed answer. The offline check binds the frozen failed reviewer,
the exact server and driver hashes, ordered events, per-job responses,
Actuator snapshots, closure and independent external scans. Preserve the
original exit 1 when reporting the corrected offline result.

## First Q2 residual at C1

The default HC residual route in AR admits aligned 2,048-token blocks.
The C1 MTP path admits the second through fourth blocks at capacity
262273 and the first block at capacity 4096. On the original trial build
`3f7fb6094`, `LIE_DIAG_QWEN_Q2_MTP_SHORT_HC=1` opted in. The current
default selects that path. Set the variable to `0` for the control. This still
requires shared lazy target prefill, the parent MTP HC selector, exact
Q2 expert types, full layers, text only and a valid resident panel.
The selected policy gets a distinct SSD suffix. No decode selector
changes. The suffix is conservative across sessions in a model instance.

For the private comparison, build [c1_hc_witness.c](c1_hc_witness.c) with
`cc -std=c17 -O2 -Wall -Wextra -Werror -Iinclude -Isrc -c`. Put its object
before the libraries on the native benchmark link line. Add one
`-Wl,--wrap=` argument for each of `lie_sequence_prefill`,
`lie_hip_qwen_hc_moe_register_even`, `lie_hip_qwen_hc_q4_residual_produce`
and `lie_hip_qwen_hc_moe_half_resume`. Keep this relink out of installed
clients. Verify device instructions, read-only data and entry descriptors.

Use the frozen physical IDs with `--suite core --ctx-alloc 4096
--prefill-chunk 2048 --gen-tokens 128 --users 1 --ignore-eos
--kv-live-session-cache off --kv-cache-ram-mb 0`. Run three separate
diagnostic processes with `G01_CAPTURE_HC=1 --warmups 0 --repetitions 1`
(set the variable in the environment). Record successful host submissions,
all finite logits and typed section hashes. Compare state within MTP only.
AR has no predictor history. Never include these captures in timing.

Unset `G01_CAPTURE_HC` and use one warmup plus three measured fresh
requests per process. Bracket control, trial, trial, control with AR.
Keep the process medians, both pair deltas, all individual times and
the first requests. The two orders share a binary and a corpus. This
screen cannot establish general task quality or a release rate.

After closure, replay from the repository root.

```bash
python3 -B tools/qualification/qwen-mtp-confidence/c1_hc_start.py \
  evidence/g01-q2-hc-start-20261217-r1
python3 -B tools/qualification/qwen-mtp-confidence/c1_hc_quality.py evidence
python3 -B tools/qualification/qwen-mtp-confidence/c1_hc_auto.py evidence
python3 -B -m unittest discover -s tools/qualification/qwen-mtp-confidence -p 'test_c1*.py'
```

The HTTP check on `3f7fb6094` uses the retained Q2 fixture and grader for
exact recall, JSON arithmetic and a typed tool request. The client never
executes that request. Check the three task outcomes under AR, MTP and
MTP with the short route enabled. Compare the two MTP answers, completion
and speculation counts separately. Only the generated call ID can vary.
This tests the first block followed by a suffix at capacity 4096.

On `d5d67001f` the control sets `LIE_DIAG_QWEN_Q2_MTP_SHORT_HC=0`
and the trial leaves it unset. Use the same probe and timing protocol.
Compare the first three frontiers against the earlier trial too. Preserve
both orders if the speed criterion fails.

To keep remote staging small, repack the HIP objects for the HTTP and
automatic checks with the LLVM offload bundler. For each member of each
provider archive preserve the target IDs in order, unbundle the gfx1151
image, then rebundle it with the original empty host entry using
`--type=o --compress --bundle-align=4096`. Use compression level 7 for
the server and 15 for the automatic witness. Check each extracted image,
replace the member's `.hip_fatbin`, rebuild in order and relink locally.
The model files are unchanged. Replay uses Python's Zstandard decoder
or the `zstd` CLI to reconstruct the complete original section from
sealed files without the build directory. Check all 47 device objects,
including the six relocated router descriptors and their resolved entry
addresses, before comparing the two builds. The private witness rates
are specific to this relink.

## Automatic Q4 selection

From the unified checkout with the private receipts present, run
`python3 -B tools/qualification/qwen-mtp-confidence/c1_q4_key_auto.py evidence`.
The replay checks the prior HTTP release, source `c3e7edde6`,
observer, benchmark identity, automatic workload and release hashes.
It uses the shared device comparator to check 47 objects across builds.
The comparison allows compilation unit ID changes while checking
normalized symbols, code, descriptors and other allocated data.
It also verifies the typed frontiers for both AR arms and MTP against
the prior Q4 run. The two binaries have different raw HIP hashes.

The private run is `g01-q4-ar-key-auto-20261217-r1`.
Keep the process order, workload, clocks and warmup rule below.
A sets `LIE_DIAG_F32_AR_KEY_PREFETCH=0`. B and M have no override.
Recalculate the PP and TG decisions separately. A clean replay
checks the report's accuracy even if a performance criterion fails.

## Q4 AR control and HTTP confirmation

Run from the unified checkout with the private receipts present.

```sh
q=tools/qualification/qwen-mtp-confidence
python3 -B "$q/c1_q4_key_target.py" evidence
python3 -B "$q/c1_q4_key_quality.py" evidence
```

The first replay checks `g01-q4-ar-key-target-20261217-r1` on
`3cd7e3c8f`. A uses ordinary keys, B requests early loads with
`LIE_DIAG_F32_AR_KEY_PREFETCH=1`, M preserves automatic MTP.
Three separate probes precede M ABBA BAAB M. At native C1 4,096,
PP2048, chunk2048 and TG128, take the median of three measured
turns after one warmup per process. All 30 timed turns have a zero
process read ceiling. The median PP rose from 1,716.80 to 1,730.60
tokens/s, with 28.99 TG on both arms. Four pairs improved PP
and reduced the sum of phase times. First-turn observations are
separate and do not establish cold storage behavior. All 43 output
streams match by mode. Compare all 248,320 logits and 128 AR state
sections. Keep MTP's 135 sections independent.

The second replay checks `g01-q4-ar-key-quality-20261217-r1`
against the measured build and plan. Three 3,051 to 3,369 token
prompts cover recall, integer JSON and a typed tool call without
execution. Each mode shows 36 successful first-block submissions
on its expected route. All nine visible answers and counts match.
This tests three tasks with reuse disabled. It cannot qualify C8,
long contexts or a general quality guarantee.

## Q2 AR control and HTTP confirmation

The later `d5d67001f` Q2-only test keeps the 4,096-position allocation
and runs MTP, AR ABBA BAAB, then MTP on the same binary. A leaves
`LIE_DIAG_F32_AR_KEY_PREFETCH` unset, B sets it to `1`. Record the
effective policy when reproducing this with later defaults. The timing
gate uses the median of three fresh jobs per process after one recorded
warmup. Three independent single-job captures compare the full vocabulary
and typed state. Never include these captures in PP.

The HTTP observer links only into a private server. Use
`-Wl,--wrap=lie_hip_qwen_attention_head_quad_scatter_ar` and
`-Wl,--wrap=lie_hip_qwen_attention_head_quad_scatter_prefetch`
with `c1_ar_key_observer.c`. Both wrappers call the original entry and
return its result. Check 36 host submissions per process and the three
answers independently. This confirms host binding, with no device
timing inference. HTTP and benchmark reuse identical packed device
images. From the unified checkout with the private receipts present,
replay with

```sh
q=tools/qualification/qwen-mtp-confidence
python3 -B "$q/c1_ar_key_target.py" evidence
python3 -B "$q/c1_ar_key_quality.py" evidence
python3 -B -m unittest discover -s "$q" -p 'test_c1_*.py'
```

### Automatic Q2 selection

On `3cd7e3c8f`, repeat the same order and token stream. A now sets
`LIE_DIAG_F32_AR_KEY_PREFETCH=0`, B leaves it unset and MTP stays
automatic. Reuse the timing and output checks above. Compare each
frontier with its earlier capture by mode. The expected MTP state
includes the predictor sections.

The private bench observer combines `c1_hc_witness.c` with the two
attention wrappers in `c1_ar_key_observer.c`. Log key submissions
only when `G01_CAPTURE_HC` is set. The executor loads a function pointer
before its indirect call. Count returned calls in the three probes
instead of counting direct call instructions. Require twelve successful
ordinary submissions in A and twelve successful prefetch submissions
in each of B and MTP. The linked observer shares the native device
image. Both AR arms use the same host instrumentation. Keep the
instrumented measurements separate from deployment claims.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/c1_ar_key_auto.py evidence
```

## C1 key prefetch in AR

Use the native C1 bench link line of `41dc051f6` with the C17 object
from [c1_ar_lookahead.c](c1_ar_lookahead.c) before its libraries. Pass
`-Wl,--wrap=lie_hip_qwen_attention_head_quad_scatter_ar` and
`-Wl,--wrap=lie_hip_qwen_attention_head_quad_scatter_prefetch`. Check
the HIP image against the unmodified benchmark. This link is private
to a single owner and a single 2K increment. It counts successful host
submissions. It cannot establish GPU kernel time.

Run the same physical IDs under `--suite corpus-walk-core --ctx-start 2048
--ctx-max 2048 --ctx-alloc 4096 --step-incr 2048 --prefill-chunk 2048
--gen-tokens 128 --users 1 --warmups 0 --repetitions 1 --restore replay
--ignore-eos --kv-live-session-cache off --kv-cache-ram-mb 0` with separate
output files. The sealed plan pins model, input, binary and order. Within
each of Q4 then Q2 run ABBA, two MTP controls, BAAB. A sets
`G01_AR_LOOKAHEAD=0`, B sets it to 1. Only the two controls pass `--mtp`,
with the switch off. The selector in `src/models/qwen_attention.c` normally
routes AR to the scatter implementation without key prefetch. The wrapper
changes only that final submission in B.

Replay locally from the checkout root after collection.

```sh
q=tools/qualification/qwen-mtp-confidence
d=evidence/g01-ar-key-lookahead-20261217-r1
python3 -B "$q/c1_ar_lookahead.py" "$d"
python3 -B -m unittest discover -s "$q" -p 'test_c1*py'
```

| Model | AR A PP / TG | AR B PP / TG | Native MTP PP / TG | PP wins | Median paired PP change by half |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q2 | 1682.31 / 30.68 | 1700.70 / 30.70 | 1679.25 / 36.64 | 4/4 | +10.92%, +1.26% |
| Q4 | 1506.05 / 28.84 | 1721.77 / 28.71 | 1659.88 / 36.78 | 3/4 | −13.79%, +26.92% |

Rates are medians in tokens/s. All AR launches used 128 decode calls,
zero drafts and zero accepted drafts. All 128 IDs match the archived
output per model across every arm. Q2 passes this screen. The first
Q2 control was slow (1403.94), so the remaining paired changes of
+0.78%, +1.42% and +1.09% are important context. Q4 fails. In its first
trial, at least 1,011,286,016 bytes of process reads fall between the
first full poll after observed readiness and the earliest possible PP
completion. The comparison uses the poll before readiness as an early
bound on PP start. This is a conservative interval, not an attribution
to a file or a measured wait duration. Zero measured bytes does not
exclude reads outside it. Do not remove any launch or promote from
these timings alone.

## Warm-process control

`corpus-walk-core` admits one pass per process. To measure repeat
requests separately use the exact same binary, token file and weights
as the crossover, but switch to `--suite core --ctx-alloc 4096
--prefill-chunk 2048 --gen-tokens 128 --users 1 --warmups 1
--repetitions 3 --ignore-eos --kv-live-session-cache off
--kv-cache-ram-mb 0`. Use a separate output per process. Order ABM
then MBA per model, where M is native MTP. This measures the prepared
prefill phase. Keep it separate from the checkpoint walk timer.

The [reducer](c1_ar_steady.py) checks 48 successful host calls per
process, the full physical input and output and per-mode counts. For
each process, retain the first request and compute the median of the
next three. Report the median of those two process medians per arm.

| Model | AR A PP / TG | AR B PP / TG | Native MTP PP / TG | B vs A PP changes | B vs A TG changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q2 | 1681.78 / 30.76 | 1697.83 / 30.73 | 1678.78 / 37.37 | +0.90%, +1.01% | −0.26%, +0.05% |
| Q4 | 1719.56 / 29.00 | 1735.95 / 28.97 | 1731.03 / 37.05 | +1.07%, +0.84% | −0.09%, −0.13% |

Both pass the prespecified two-order timing screen. The roughly 1%
improvement cannot explain the entire cold-run spread. Q2 with the
same dense attention leaf still trails Q4. The measurement does not
isolate the routed experts or the recurrent path.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/c1_ar_steady.py evidence/g01-ar-key-steady-20261217-r1
```

In a provider built with the later C17 binding, set
`LIE_DIAG_F32_AR_KEY_PREFETCH=1` for the candidate and leave it
unset for the control. Do not link the private wrappers in this
comparison. Require a dispatch witness, numerical and task checks
and controlled timings before changing any default. The release
capacity and MTP selections do not consult this setting.

## Native short C1 replay

Build `923475623` for gfx1151. Use the warm-process command above with
the native provider and no private relink. A is ordinary AR, B sets
only `LIE_DIAG_F32_AR_KEY_PREFETCH=1` in AR and M adds only `--mtp`
to A. Run Q4 ABM, then Q2 MBA. One process per arm, one recorded
warmup and three fresh measured requests per process. Report medians
in tokens/s for the prepared prefill phase and decode service.

| Layout | A PP / TG | B PP / TG | M PP / TG | B vs A PP | B vs A TG |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q2 | 1,685.98 / 30.79 | 1,693.48 / 30.64 | 1,679.43 / 37.38 | +0.45% | −0.49% |
| Q4 | 1,723.50 / 28.99 | 1,719.16 / 28.99 | 1,733.30 / 37.12 | −0.25% | +0.01% |

Q4 B ranged from 1,659.45 to 1,734.03 PP. No sample was removed.
The first Q4 A and B submissions accumulated at least 100,532,224
and 537,804,800 bytes of process reads before the first emitted token.
For the slowest measured B the corresponding lower bound is zero and
the whole-turn upper bound is 21,745,664 bytes. The six frequency polls
inside that initial interval span 2,783–2,786 MHz. These samples
establish neither a cause for the delay nor the instantaneous kernel
clock. The replay uses the previous sample's publication, the job's
publication and its duration to bound the interval.

All 24 requests matched 128 archived IDs. AR made 128 decode calls with
zero proposals. MTP proposed / accepted 78 / 57 in 71 calls on Q2 and
89 / 67 in 61 calls on Q4. The four predictor entries had zero dispatches
in the prefill ledger. The 20 common dense entries agree across all six
processes, with 696 calls per process. Attention reports 12 scalar dense
calls per request. These counters do not resolve individual attention
or expert kernels. Keep the switch off pending direct selection, quality
and repeated timing checks.

For the AR decision, add the two phase durations within each measured
request, then take the median. On Q2 that sum was 5,372.411 ms by
default and 5,386.655 ms with key prefetch. The prefill saving of
5.385 ms coincided with 20.281 ms more decode time when each phase
was considered separately. On Q4 the respective sums were 5,603.791
and 5,608.216 ms with overlapping ranges. This single order cannot
attribute the TG change to a prefill selector. The AR option was
introduced as a diagnostic in `923475623`. The independent Q2 MTP
residual change became automatic in `d5d67001f`.

Replay using both the sealed native evidence and its sibling
`g01-ar-key-lookahead-20261217-r1/remote/bench`. The two HIP containers
differ by eight bytes in size. The replay compares executable and
read-only sections of all 47 device objects and all 1,381 entry signatures.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/c1_ar_native.py evidence/g01-ar-key-native-20261217-r1
```

## Routed work and hyperconnections

Replay the original short prefill traces without touching a model.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/c1_expert_costs.py evidence
python3 -B tools/qualification/qwen-mtp-confidence/c1_expert_shapes.py evidence
```

Each trace has one 2,048-token prompt and TG1. The clock runs from
the first 2,048-row embedding to the first one-row embedding on one
ordered stream. The replay verifies full dispatch order for 48 routed
groups, groups both Q4 down launches once each and reconciles every
nanosecond including the gaps. The two common setup launches per layer
are outside the expert columns. HC covers all 290 hyperconnection and
residual launches. Attention here means the 12 four-head calls only.

| Source | Model | Mode | Gate/up ms | Pack ms | Down ms | Expert total ms | Attention ms | HC ms | Span ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0ac672d25 | Q2 | AR | 210.22 | 14.26 | 148.25 | 372.73 | 124.00 | 285.51 | 1285.19 |
| 0ac672d25 | Q2 | MTP | 210.65 | 14.38 | 149.48 | 374.51 | 112.94 | 301.14 | 1296.11 |
| 0ac672d25 | Q4 | AR | 197.17 | 0.00 | 141.38 | 338.56 | 123.38 | 298.01 | 1211.03 |
| 0ac672d25 | Q4 | MTP | 197.23 | 0.00 | 141.56 | 338.79 | 111.84 | 298.13 | 1199.01 |
| 261df4eb9 | Q2 | AR | 213.22 | 14.35 | 150.19 | 377.76 | 124.37 | 282.89 | 1238.49 |
| 261df4eb9 | Q2 | MTP | 212.36 | 14.39 | 151.01 | 377.77 | 113.96 | 298.70 | 1249.01 |

Q2 uses two IQ2 gate/up calls, one scaled activation pack and one
Q2_K down call per layer. Q4 uses one paired gate/up and two down
calls without a separate pack. The full row maximum in
`PackQ2ScaledWaveRowsKernel` determines a common scaling factor before
conversion. Removing that launch would require preserving its scale and
inverse for every row. The wave-max variant is absent from the native
image. Do not equate an isolated pack cost with achievable time saved.

Q2 AR uses 46 residual-resume calls while MTP uses 46 issue-fence
calls. Q4 keeps 46 dimension-owner injections in both modes. The HC
group includes downstream work, so attribution to one call would need
a controlled comparison. The traces share input and model metadata
with the native diagnostic. Their 67 routed and packing symbols have
matching entry signatures in that binary. This does not show which
path the later provider selected. Keep profiled TG1 evidence separate
from unprofiled TG128 results.

The shape replay also checks the ordered kernel names and grids across
AR and MTP within each layout. It separates the Q4 down widths, checks
their tile count against each layer's mixed gate/up launch, and requires
the same complete expert durations as the original disjoint totals.
All four Q2 traces match in shape, including both GDN panel traces.
The two Q4 traces agree with each other. Shape agreement alone leaves
expert identity, tile fill, elapsed time and other kernel families open.

| Same-source Q2 minus Q4 | Gate/up | Pack | Down | Expert sum | Rest of span |
| --- | ---: | ---: | ---: | ---: | ---: |
| AR, ms | 13.051 | 14.255 | 6.866 | 34.173 | 39.992 |
| MTP, ms | 13.417 | 14.383 | 7.918 | 35.718 | 61.387 |

These are historical single-prompt costs at `0ac672d25`. The two
IQ2 calls split the rows of the paired projections into two tile widths.
They do not repeat the same calculation for the whole prompt. Each of
the 48 Q2 scaling launches covers 20,480 routed rows of 640 values. The
five feature workgroups on the 128-row path and ten on the 64-row path
produce partial rows independently. A producer cannot infer the full
row maximum from a local maximum. Preserve the power-of-two scale,
rounding and matching inverse before accepting any alternative.

## Confidence diagnostic

This G01 diagnostic measures the probability of the draft head's local
winner before verification. The target still makes the same decisions.
It adds device work, a larger readback and host logging. Do not use
these runs for timing or ship the instrumented binary.

The numerical reference is Gufo
[`ArgmaxConfidenceKernel`](https://github.com/gufo-org/gufo/blob/4e65a596212dcc9e19c7918fc7c02923432e6202/src/families/qwen/qwen4exp_engine/rocm/kernels_moe.hip.cpp#L898-L940)
under the [MIT license](../../../third_party/gufo/LICENSE).
Keep the existing argmax and reduce finite exponentials relative to
the selected logit using 32 waves of 32 lanes. On the subset path the
distribution covers 98,304 prefix rows plus 1,024 table entries. Its
denominator can differ from a softmax over the full 248,320 rows.

## Q2 C8 transition replay

The two sealed C8 row and component inventories exercise 4K and 16K
capacities, cold starts, exact restores and growth. To check one policy
decision at a time, use an existing CPU Debug build from this revision.

```bash
set -euo pipefail
q=tools/qualification/qwen-mtp-confidence
b=build/g01-q2-gdn-normal
cmake --build "$b" -j2 --target test-qwen-decode-cycle test-qwen-mtp-seeds test-qwen-mtp-retry
ctest --test-dir "$b" --no-tests=error --output-on-failure \
    -R 'qwen-(decode-cycle-validity|mtp-(seed-groups|retry-isolation))$'
cmake -DREPOSITORY="$PWD" -P tests/qwen_attention_recipe.cmake
out=$(mktemp -d)
cc -std=c17 -Wall -Wextra -Wpedantic -Werror -UNDEBUG -Iinclude \
    "$q/seed_peers/transition.c" "$b"/{liblie_qwen_session_control,liblie_session_storage,liblie_qwen_mtp_batch}.a \
    -lm -o "$out/transition"
python3 -B "$q/q2_transition_report.py" evidence "$out/transition"
python3 -B -m unittest discover -s "$q" -p test_q2_transition_report.py
```

For sanitizer builds link the driver with `-fsanitize=address,undefined`.
The driver checks the recorded control width and seed, forks its policy
before each preparation and advances only with the recorded outcome.
The branch assumes predictor rewind to the previous base, as implemented
in the provider's `MtpRewind`. No predictor buffer is read by this test.
It cannot tell whether a new proposal would be accepted. A changed width
may shift all later positions in a real run.

`LIE_DIAG_QWEN_Q2_C8_RESUME=1` opts into an isolated greedy gfx1151
comparison. Inspect the first single after a batch and verify the actual
predictor position, prepared and accepted counts, per-user output IDs,
cache behavior and dispatch before considering a default change. Preserve
the initial solo seed and clipped grants. Check both prior acceptance and
rejection. A mixed trace must include a real transition.

### Cold handoff audit

Run the following offline from the unified qualification worktree.
The three sealed captures under
`evidence/g01-q2-mtp-resume-c8-20261217-r{1,2,3}` include the failed
first review. Preserve those inputs and the preceding reference
inventories. Only the verified transfer archives are disposable.

```sh
q=tools/qualification/qwen-mtp-confidence
python3 -B "$q/q2_resume_report.py" evidence
python3 -B -m unittest discover -s "$q" -p test_q2_transition_report.py
```

In the diagnostic build, use the row observer and link
[`observe-transition.c`](seed_peers/observe-transition.c) with
`-Wl,--wrap=lie_qwen_mtp_length_enter_from_batch`. Each marker records
the previous base, current frontier, actual predictor position, previous
batch seed, new serial seed and pending flag. Check the original user
after reversing the permutation. Entries in `singles_by_user` give
output offset, drafted tokens and accepted tokens. The audit checks
release hashes, physical inputs, exact output IDs, the handoff after
acceptance and rejection, and the space retained on the same volume.
The identity carries `output_drift_policy=report` when the diagnostic
flag is present. Every output still has to match its reference.

## HC task replay

Use the unified worktree with its three retained
`evidence/g01-q2-hc-mixed-quality-20261217-r{1,2,3}/` inventories.
The reader checks the preceding numerical and C8 releases and the
December 16 server used for the reflink. It regrades each response
from the three completed cohorts with the existing task oracle.
The two interrupted windows remain failures. In R2 only the first two
arms have complete HTTP receipts. The partial trace and request records
are diagnostics. R3 checks only the unprofiled replacement. The reader
also checks the archived profiler fragments and all eight Q2 comparisons
from the retained December 13 summaries.

```bash
set -euo pipefail
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
python3 -B "$q/hc_task_report.py" evidence "$v" |
    cmp - "$v/g01-halo-q2-hc-task-2026-12-17.json"
python3 -B -m unittest discover -s "$q" -p test_hc_task_gate.py
```

The client runs only under a private supervised window. The qualified
inputs, controls and observed exits are in the frozen plans and logs.
Keep the online review separate from the offline comparison, which
joins the completed arms across releases. Do not resubmit those plans.

## HC numerical replay

The private HIP fixture at `fbec82834` compares the two HC directions
using zero, seeded dense, sparse and subnormal-weight cases. It poisons
the output before each comparison, including separate graph launches.
The numerical reviewer also requires the expected kernel symbol and
grid at each dispatch, including the misaligned fallback. The prior
control is the C8 run below. Replay both from their retained inventories.

```bash
set -euo pipefail
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
python3 -B "$q/hc_tail_report.py" evidence |
    cmp - "$v/g01-halo-hc-tail-numeric-2026-12-17.json"
python3 -B -m unittest discover -s "$q" -p test_hc_tail_gate.py
```

In the local ROCm toolchain the HIP link driver required an explicit
standard library. Configure the isolated target with the pinned SDK
and toolchain file, Release, `-DCMAKE_HIP_ARCHITECTURES=gfx1151` and
`-DCMAKE_HIP_STANDARD_LIBRARIES=-lstdc++` under
`tools/qualification/hc_cache`. The masked `--build-info` only identifies
the executable. GPU qualification requires a new coordinated window.
The closed window's plan, capture arguments, failures and registry
receipts are in `evidence/g01-q2-hc-tail-numeric-20261217-r1/`.

## Q2 C8 packed HC with deferred GDN

Use the unified qualification worktree and the retained originals. The
reader checks the first failed capture, the replacement window and the
release chain including the source of the cloned executable. It matches
the profiled groups and tails to their neighboring kernels. Only the ten
unprofiled cohorts enter the comparison. Two AR and four observations per
MTP arm require normalization by delivered tokens before pooling.

```bash
set -euo pipefail
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
python3 -B "$q/c8_hc_gdn.py" evidence --check-table docs/PROGRESS.md |
    cmp - "$v/g01-halo-q2-hc-gdn-c8-2026-12-17.json"
python3 -B -m unittest discover -s "$q" -p test_c8_hc_gdn.py
```

## Recheck Q2 C1 MTP restarts with a private SSD store

The six consecutive `--suite core` processes share a single private
directory, the same native 4K allocation and a 2K physical input. The first
process in each pair must compute the entire prefix and write a checkpoint.
The second must read all 2,048 tokens without calling prefill or replay.
The reviewers compare the 128 output IDs and proposal counts within each
pair. Live retention, RAM and capture at finish are disabled.

| Pair | Panel16 and deferred HC | Shared target prefill |
| --- | --- | --- |
| A | On | On |
| B | Off | On |
| C | Off | Off |

Use the local inventory from the unified qualification worktree.

```sh
q=tools/qualification/qwen-mtp-confidence
python3 -B -m unittest discover -s "$q" -p test_q2_ssd_restart.py
python3 -B "$q/q2_ssd_report.py" evidence --check-table docs/PROGRESS.md --table
```

`q2_ssd_restart.py` checks the frozen invocation, physical input and
per-process receipts. The original reviewer exited 1 because its fixture
event list omitted the final host dispatch snapshot. This version requires
the snapshot for every real trial and checks its counters against the
prefill calls. `q2_ssd_report.py` verifies the sealed inventory, original
failure and retirement scans, then repeats the checks offline. Its JSON output
includes the last observed process I/O sample. Process I/O spans model
loading, cache identity checks and generation. Use `ssd_read_ns` for the
store worker and `cache_restore_ns` for the restore call. Neither clock
includes the cost of starting the model.

## Reconcile a C8 restart by user and token position

Use the strict inventory first. It preserves the failed count comparison
even when all generated tokens match. The second report checks a separate
diagnostic with two private stores and one cross-capacity restart.

```sh
q=tools/qualification/qwen-mtp-confidence
python3 -B -m unittest discover -s "$q" -p test_q2_ssd_rows.py
python3 -B "$q/q2_ssd_cohort_report.py" evidence --check-table docs/PROGRESS.md --table
python3 -B "$q/q2_ssd_row_report.py" evidence --verify-storage --check-table docs/PROGRESS.md --table
python3 -B "$q/q2_ssd_component_report.py" evidence --verify-storage --check-table docs/PROGRESS.md --table
```

Use `--verify-storage` after disposal to check the inventories against both
receipts. Omit `--table` to see per-user counts and the first changed proposal at a
shared frontier. Offsets count tokens emitted after the 2,048-token prompt.
The comparison matches complete, unique output streams to job IDs. Comparing
row indices directly would shift all later rows after one extra acceptance.
The verification checks all selected rows against the per-job counts and the
batch and single-call totals. It keeps output and proposal parity separate.

The component report uses three cold starts. It compares all eight
checkpoints by physical prompt digest. A normalized Qwen header still
requires three correct capacity words. Inspect `transitions` for every
change in proposed or accepted tokens at a shared position and any
step that appears on just one side.

### Limit temporary storage during these C8 checks

Before admission, record `df -B1 /home` in `space.log`. Both two-store plans
use a minimum of 10 GiB available and cap each private store at 3 GiB.
Reuse an identical closed executable via a verified copy-on-write clone
where possible. Keep separate inodes. The initial storage receipt belongs
to the sealed collection. Record the inventory of each private store
under its own lock. Preserve section hashes for the component comparison.

After review, retirement and release, independently verify both copies of
the evidence and the external scans. Match the private inventories to the
released window before removing any scratch. Preserve failures and every
file in the sealed collection. Record inspection, removal and confirmation
separately. Wait for deferred filesystem reclamation before recording
`space-settled.log`. Compare the two readings on the same volume. Other
writers can affect the difference. File lengths alone cannot measure
physical recovery. The offline checks never delete files or access a host.

```sh
python3 -B -m unittest discover -s tools/qualification/qwen-mtp-confidence -p 'test_q2_ssd_storage.py'
```

The test binary links `seed_peers/ssd-rows.c` with
`-Wl,--wrap=lie_qwen_decode_prepare -Wl,--wrap=lie_inference_run` against
the unchanged benchmark objects. Its fixed buffer assumes one synchronous
owner, one C8 cohort, 128 generated tokens each and zero warmups. Use the
sealed binary for replay. The observer records the batch, position, proposal
budget and acceptance on the host. It cannot certify device state or speed.

Run the observer alone with synthetic outcomes to check the wrapper order
and clipped final rows. The last line should report nine groups, sixteen
rows and eight distinct flows.

```sh
q=tools/qualification/qwen-mtp-confidence
tmp=$(mktemp -d)
cc -std=c17 -Wall -Wextra -Werror -Iinclude -O1 -g -fsanitize=address,undefined \
  -fno-omit-frame-pointer "$q/seed_peers/ssd-rows.c" \
  "$q/seed_peers/ssd-rows-fixture.c" -o "$tmp/fixture"
"$tmp/fixture"
rm "$tmp/fixture"
rmdir "$tmp"
```

## Verify the December 16 C8 measurements and the December 12 C1 reference

From the unified qualification worktree, use the local evidence and
the sibling roadmap worktree. These checks do not start a GPU job.

```sh
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
python3 -B "$q/c8_pairs.py" evidence --check-table docs/PROGRESS.md --table
python3 -B "$q/c8_start.py" evidence --check-table docs/PROGRESS.md --table
python3 -B "$q/c8_modes.py" evidence --check-table docs/PROGRESS.md --table
python3 -B "$q/c8_dispatch.py" evidence --check-table docs/PROGRESS.md --table
python3 -B "$q/c8_factorial.py" evidence --check-table docs/PROGRESS.md --table
python3 -B "$q/c8_selector_trace.py" evidence --check-table docs/PROGRESS.md --table
python3 -B "$q/c1_factored_walk.py" evidence "$v" |
  cmp - evidence/g01-physical-long-reference-20261216-r1/verified.log
```

The [C8 report](../../../docs/PROGRESS.md#physical-c8-comparison-on-december-16)
uses simultaneous, distinct prompts under FAIR. Pool diagnostic time once
per batch even if several users advance. Check accepted tokens plus actual
row calls against generated tokens. The break-even time divides AR decode
time by the observed MTP dispatch count for the same output length.

For the [reversed starts](../../../docs/PROGRESS.md#halo-c8-start-order-on-december-16),
compare adjacent launches in each window before pooling. The first pair
follows model selection. The last follows four MTP runs. Each window uses
the same binaries, eight inputs, sampling and storage. Check all 128 output
hashes and proposal counts per window. The two windows ran on the same day.
Only one includes page residency and process sampling. Neither is a
cold-boot measurement.

The row stage accumulates submission to ready across 32 reads, including
queueing. The owner collects completions later. The broader observed wait
overlaps computation. Never add those clocks to PP or subtract them as a
correction. In the second window the last flushed JSONL record stays at
`core_ready` until the cohort ends. The read counter difference between
the first and last samples with that extent covers part of PP and TG
together. Whole-file page counts do not identify which rows are cached.

### Fixed-build C8 mode order

The [Q2 control](../../../docs/PROGRESS.md#q2-c8-mode-order-on-december-16)
changes mode order while holding the B executable, storage, environment,
eight physical inputs and output length fixed. Keep the first launch.
Compare MTP with AR inside each adjacent pair. Report a consistent loss
only when all four differences are negative and the ranges are disjoint.
Check the archived outputs and speculation counts for each mode separately.
Run `bash evidence/g01-c8-q2-mode-order-20261216-r1/replay.sh` with the
retained evidence and both documentation worktrees to verify the review,
tables, JSON copies and earlier controls.

The CPU selector check requires the composed provider from that exact build.
It extracts hash-pinned expressions and tests four full chunks for each
capacity and width. It assumes eligible text input and compatible tensors.
The [separate device traces](../../../docs/PROGRESS.md#q2-c8-prefill-dispatch-on-december-16)
verify all 36 recurrent layers and 46 residual opportunities per chunk.
The replay checks dispatch IDs, stream ordering and immediate neighbors.
It rejects incomplete blocks, changed outputs and inconsistent rollback
counts. Never use profiled samples for the throughput table.

```sh
provider=$(sed -n 's/^GUFO_SOURCE:PATH=//p' build/g01-c8-client-new-r1/CMakeCache.txt)
python3 -B "$q/c8_prefill_gates.py" "$provider"
python3 -B "$q/c8_prefill_gates.py" "$provider" --sanitize
python3 -B "$q/c8_prefill_gates.py" .deps/gufo-state-access-g01-c8-q2-prefill-prov-r1 --candidate --sanitize
```

The candidate test launches a fresh process for each pair of switches.
`LIE_DIAG_QWEN_Q2_MTP_C8_PANEL16=1` and `LIE_DIAG_QWEN_Q2_MTP_C8_HC=1`
independently select the recurrent panel and deferred HC opportunity for
the first four aligned 2,048-row lazy Q2 MTP target chunks at capacity
16,384 and width eight. Both default off. Separate SSD identity suffixes
isolate the diagnostic selections. Keep the two opt-ins out of deployment
until the numerical, restore, task and unprofiled performance checks pass.

The [unprofiled selector comparison](../../../docs/PROGRESS.md#q2-c8-prefill-selectors-on-december-16)
changes only these two switches within one build. The mask assigns
Panel16 bit zero and HC bit one. Replay all eight cohorts in order
`0 1 3 2 2 3 1 0`. Use the archived physical sequences and per-user draft
counts, even for the first launch. Both halves must improve PP. Compare
the pooled effects to the preceding MTP spreads fixed before launch.
`further_validation` identifies candidates for more tests.
With the retained evidence and sibling worktrees, run
`bash evidence/g01-c8-q2-prefill-factorial-20261216-r1/replay.sh` to check the review, data, tables and earlier controls.

The [paired MTP profiles](../../../docs/PROGRESS.md#mtp-selector-traces-on-december-16)
compare each launch by dispatch index, full symbol, grid and workgroup.
Sort by dispatch ID before aligning the traces. Check the startup
multiset independently. Compare the expected substitutions only within
full prompt calls and fail on any other post-startup mismatch. This
does not check pointer values, register contents or memory traffic.

### MTP checkpoint identity

Run `python3 -B "$q/q2_mtp_identity.py" --sanitize` from the unified
worktree. This compiles the adapter's suffix calculation with a synthetic
runtime. It checks both target prefill settings with the Panel16 and HC
selectors for Q2/Q4, simulated gfx1151/gfx1150, widths 1/2/7/8 and five
chunk capacities. Each process starts with a clean selector environment.
It checks the [SSD policy](../../../docs/reference/STATE.md#numerical-provider-identity).
Actual checkpoint capture and restore require separate model evidence.

### Q2 C1 prefill at 10K and 12K

From the unified qualification checkout, run the following commands
against the locally retained, released window. The tests also run
without the private receipts.

```sh
q=tools/qualification/qwen-mtp-confidence
PYTHONPATH="$q:tools/qualification" python3 -B -m unittest test_c1_q2_boundary
python3 -B "$q/c1_q2_boundary.py" evidence --table
```

The timing and probe executables are private relinks of the
`e689239b5` host path. Compare the binary digests as well as the
embedded base revision. Restore the December 12 corpus and stream
hashes, then check every input, token, draft count and core timer.
The middle eight runs use the order AB BA BA AB. A is the retained
8K gate. B permits both continuations. Compare only adjacent MTP
pairs. The two AR brackets expose start-order sensitivity.

The five probes isolate AR, MTP control, Panel16 alone, HC alone and
both. They count successful host submissions and hash each typed
section and the finite logits. These probes cannot establish individual
speedups or device duration. Use `LIE_DIAG_QWEN_Q2_MTP_12K_PANEL16`
and `LIE_DIAG_QWEN_Q2_MTP_12K_HC` independently in a new process for
each integrated diagnostic. The private binary used the corresponding
`G01_Q2_12K_PANEL` and `G01_Q2_12K_HC` switches. Neither affects
the 8K control, verification or correction. Qualify integrated restore
and real tasks separately before changing the default.

The integrated controls above use the opt-in build at `758edba95`.
In the subsequent automatic profile, leaving both variables unset
selects the continued prefill for Q2 C1 text at 262,273 positions
with 2,048-token capacity. Use explicit zero for both switches to
recreate the 8K gate on that build. The two environment variables
are independent. Keep the decode path and serial C8 policy fixed.

### December 12 C1 archive

The separate December 12 C1 archive stores the corpus once. Each input
array in the eight JSONL streams carries its original byte length between
two `@` delimiters. Restore the exact bytes before checking the digest
against the pinned strong closure. Verify the two original executables
against the copies retained in the 8K evidence. This replay checks all
128 increments, timing denominators, physical prefix hashes and outputs
on the historical builds. It cannot qualify a newer executable.

## C1 after the singleton repair

On Halo, compare the retained `795e47d80` bench with `36c51ff1f`, the
build containing the repair for the last remaining AR row. This is a
multi-change integration check. Use the same allocation of 262,273 tokens,
YaRN2, 2,048-token increments, 128 generated IDs and original Q2 and Q4
GGUFs. Each ABBA invocation visits 2K, 4K, 6K and 8K. Persistent reuse
is off. The last three points restore temporary snapshots outside PP/TG.

```sh
tool=tools/qualification/qwen-mtp-confidence
python3 -B "$tool/c1_release.py" \
  evidence/g01-unified-ar-tail-first2k-20261213-r1 \
  evidence/g01-unified-halo-walk256k-20261212-r1
```

The reader checks the plans, artifacts, release, original token prefixes,
timers, 128 output IDs and MTP counts against the first four points of
the long walk. All 64 comparisons match. A separated loss requires both
new samples below 97% of the slower control. No row crosses that screen.
Keep both paired deltas. At 2K Q2 AR PP changes by +22.22% and +0.35%.
Q4 AR changes by +31.98% and −31.24%. The controls themselves vary
by 104.65% on that Q4 block. System VM counter deltas cover whole
commands including load. They cannot assign a cause to the PP interval.
The prior 256K results still describe the earlier build.

## First block at 262273 positions

`ceb75776f` adds a diagnostic selection for the first dense block at the
release allocation. With the existing plan guards satisfied, setting
`LIE_DIAG_F32_LONG_QUAD=1` selects four F32 attention heads per group.
The default keeps three. The 4,096-position policy is independent. The
device code is unchanged across the 47 compared text sections.

```sh
tool=tools/qualification/qwen-mtp-confidence
python3 -B "$tool/c1_long_quad.py" \
  evidence/g01-unified-long-quad-first2k-20261213-r1 \
  evidence/g01-unified-long-quad-build-20261213-r1 \
  evidence/g01-unified-ar-tail-first2k-20261213-r1 \
  evidence/g01-unified-halo-walk256k-20261212-r1
```

Four paired PP2048/TG128 measurements per model and mode use the same
binary, corpus, YaRN2 and zero persistent cache. The eight TG1 traces
check each leaf and its grid on all twelve layers. The other prefill
dispatches and the trace suffix from the single-token embedding agree
within each pair of traces. Those traces do not cover the full decode.

All timed jobs match the archived 128 IDs and counts. Q2 AR passes
with +7.393% paired median PP, Q4 MTP with +4.366%. Q2 MTP (+3.910%)
and Q4 AR (+8.579%) fail the worst-pair TG limit. The outlying pairs
add 208.02 and 123.39 ms inside completed executor calls respectively.
They add only 0.28 and 0.08 ms outside those calls. Service time includes
host work and waits. The current evidence cannot attribute those losses
to a particular kernel. Keep this option diagnostic.

### Opposite order at the first block

Replay the two cells with an original TG exception. This also rechecks
the preceding four-cell screen and its release chain. Run from this tree
with the retained receipts. The command performs no inference.

```sh
tool=tools/qualification/qwen-mtp-confidence
python3 -B "$tool/c1_reverse.py" \
  evidence/g01-unified-long-quad-reverse-20261213-r1 \
  evidence/g01-unified-long-quad-owner-build-20261213-r1 \
  evidence/g01-unified-long-quad-first2k-20261213-r1 \
  evidence/g01-unified-long-quad-build-20261213-r1 \
  evidence/g01-unified-ar-tail-first2k-20261213-r1 \
  evidence/g01-unified-halo-walk256k-20261212-r1
```

In the timed A/B pairs, A uses three heads and B uses four. Q2 MTP
uses BAABABBA and Q4 AR uses ABBABAAB. Before and after these blocks,
two A/A pairs per cell measure the variation with no change. Compare
right relative to left in both pairs, even when right ran first. Keep
the original worst-pair TG limit of 2%. An A/A excursion warrants
investigation. It cannot retroactively qualify an A/B failure.

The eight final calls use a separately linked observer, excluded from
rates. To reproduce the link, use the same CMake benchmark link command
and compile flags with the four C sources listed in the observer
`proof.json` from `seed_peers/`. Define `G01_PLE_IO=1` and
`G01_DECODE_WAITS=1`. Insert the probe objects and one
`-Wl,--wrap=SYMBOL` per entry of `wrappers` before the existing inputs.
Preserve the original bench and use a separate output. Verify the HIP
image digest and build information before admission. The retained
`relink.py`, command arguments and exit codes are in the owner build
directory. The operator must supply the matching ROCm and YAML libraries.

Compare calls at identical positions, reservations and emitted counts
within a single mode. Report every call more than 10 ms over the median
for its position across the four probes. This diagnostic cutoff has no
effect on admission. The outermost wrapped calls, remaining time inside
inference and other executor time partition the service interval. Thread
CPU time overlaps these durations. Category medians need not sum to the
median service time. A host wait can include device work. Process read
counters and prompt-stage waits cover separate intervals from decode.

### C1 reader clock isolation

The clock fixture compiles the pinned C17 reader in a separate build
directory. It exercises a real eight-worker pool with synthetic BF16
rows, 713 duplicates and 128 small requests. Run again with
`-DCLOCK_SANITIZE=ON` in a separate directory for ASan and UBSan.
The host test requires no weights or GPU.

```sh
tool=tools/qualification/qwen-mtp-confidence
cmake -S "$tool/row_clock" -B build/c1-reader-test
cmake --build build/c1-reader-test
ctest --test-dir build/c1-reader-test --output-on-failure
python3 -B "$tool/c1_row_clock.py" \
  evidence/g01-unified-row-clock-20261213-r1 \
  evidence/g01-unified-row-clock-build-20261213-r1 \
  evidence/g01-unified-long-quad-reverse-20261213-r1
```

The last command replays archived original-weight diagnostics. Use the
provider archive's reader object and its own C flags. In this build
the application archive has another copy with different flags. Check
the unmodified object digest, ordinary relink digest and link map first.
The retained build directory contains the GPU-masked `relink.py`,
compile commands, both maps and the exact diagnostic input sources.
Replace the provider reader at link time with the private object from
`instrument.py` and preserve the rest of the preceding owner probe.
Verify that the HIP image and reported identity are unchanged. The
test rejects a source hash mismatch. No clock hooks enter a default build.

The diagnostic assumes a single reader pool. The fixed arrays allow
257 tickets and 12,288 batches. Overflow aborts that process. Existing
mutex boundaries serialize claims. Each worker records service in its
own batch slot. File output occurs after retirement. The clock from
submission through readiness excludes earlier hash and sort work.
Worker union counts an interval once when any worker is servicing this
ticket. For each batch only the longest synchronous read has both
endpoints. The union of these reads bounds the time inside reads from
below. Summed read durations overlap. All figures include any relevant
host scheduling delays. None measures raw drive bandwidth.

### PLE wait and mapping-only control

`c1_ple_storage.py` joins the two sealed observer inventories from
December 13 to a separate CPU control on December 16. The replay reads
local receipts only. Keep the original timings and failures in both
windows. Use the consumer's own wait endpoints for the two write
bounds. A counter sampled across a boundary cannot tighten the inner
bound. Worker times overlap, so the analysis merges the longest timed
read from each batch before measuring coverage.

The storage control varies one operation on an empty anonymous inode.
B uses the same Q4 range and offset as `primary_cold/generate.py`.
Both arms keep the descriptor open for at least 37 seconds and sample
for at least 37 seconds after close. The measurement requires a
separate coordinated window. Neither the probe nor its review starts
the engine. The frozen decision requires both ordered pairs to add
at least 128 MiB of partition writes before close and independently
during retirement. The result describes this setup on this filesystem.
Do not infer a production speedup or individual write ownership.

Run in the unified tree with the three evidence directories restored.
The local archive of the hint run may be opened in temporary space
with the commands below. The source archive is retained.

~~~bash
set -euo pipefail
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
python3 -B -m unittest discover -s "$q" -p 'test_c1_ple*.py'
python3 -B - "$q" "$v" <<'PY'
from pathlib import Path
import hashlib
import subprocess
import sys
import tempfile
q, v = map(Path, sys.argv[1:])
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    name = 'g01-unified-ple-hint-20261213-r1'
    archive = Path('../../evidence/archives-20261215') / (name+'.tar.zst')
    with archive.open('rb') as src:
        digest = hashlib.file_digest(src,'sha256').hexdigest()
    if digest != '9c5332b0ca34f201c68745a42be205d8033d1d47dd43a4465c376d320ddebea0':
        raise ValueError('Hint archive changed')
    subprocess.run(['tar','--zstd','-xf',archive,'-C',root], check=True)
    for name in ('g01-unified-ple-paced-20261213-r1','g01-unified-ple-view-20261216-r1'):
        (root/name).symlink_to(Path.cwd()/'evidence'/name)
    data = subprocess.check_output([sys.executable,'-B',q/'c1_ple_storage.py',
                                    root,'--check-table',v/'G01-RETAINED-BASELINES-2026-12-10.md'])
    subprocess.run(['cmp','-',v/'g01-halo-ple-views-2026-12-16.json'],input=data,check=True)
PY
~~~


### Counterbalanced Q2 MTP control

~~~sh
q=tools/qualification/qwen-mtp-confidence
python3 -B "$q/serving_pairs.py" evidence --table
python3 -B "$q/serving_pairs.py" evidence --check-table docs/PROGRESS.md
~~~

Both sealed servers run the same Q2 prompts on the same host in one
session. Compare adjacent starts. A is always the December 10 executable
and B the December 16 executable, including in the reverse order.
Require both pairs' ranges to separate in the same direction for
a repeated drift signal. This is a screen with two starts per binary
per policy. The device image check compares entry instruction bytes and
64-byte descriptors after resolving their relative addresses. The report
covers code presence. Dynamic selection, external calls and launch costs
need separate evidence.

### Independent replay of the retained 8K C8 inputs

The December 16 offline check covers the December 11 `67bce4242`
executions only. The read-only collector verified 37 hashes per
model, checking the executable in place. Both scopes used corpus
`9488e607efd1ff261f446f984f94af8c71383b2e8a911cf6ca3055e3e27fe796`.
The reducer reconstructs eight distinct 8,192-ID slices, each row's
four 2,048-token prefill calls, 128 generated IDs and zero reuse.
It verifies the Q4 backing and Q2 unbacked route separately. All
64 streams match their corresponding output receipts and agree
within each model. Harmonic aggregate TG is 89.27 AR / 80.20 MTP
on Q2 and 72.86 / 71.13 on Q4. In these longer prompts MTP accepts
330/686 drafts on Q2 and 344/667 on Q4. The staggered HTTP test
has a different workload and acceptance rate.

The historical frontend SHA256 is
`79d2465ca0d1476f423b5290daa2fdef6cc0580760b8cb901117d9e179fa5c94`.
The original path was absent after cleanup. None of the 91 reachable
`tools/core-bench.c` blobs supplies that hash or `--cohort-stride`.
A new run needs the retained client source or a separately qualified
replacement that reproduces the physical cohort, diagnostics, output
streams and phase boundaries against the retained build. Keep the
historical result separate until then.

From `worktrees/g01-unified-qualification`, run
`python3 -B tools/qualification/qwen-mtp-confidence/c8_retained.py evidence`.
Raw inputs and the search log are in
`evidence/g01-c8-reference-audit-20261216-r1/`.

### Host replay of the reconstructed physical cohort

Build `test-synthetic-lie-bench` and `synapse-lie-bench-report` in the
chosen test build. With the verified December 11 receipts in place, run

~~~sh
q=tools/qualification/qwen-mtp-confidence
out=$(mktemp -d)
python3 -B "$q/c8_client.py" evidence build/g01-q2-gdn-normal "$out/replay"
~~~

The verifier reuses the eight recorded argument vectors, substitutes
local paths and the synthetic provider, and pins `--thinking on` to match
the recorded reasoning mode. The test provider accepts the archived token
range and emits a predictable first ID for each user. The ordinary byte
fixture keeps its original limits. Both reporters must agree on every
input hash and output stream within each file, archived or synthetic.

On December 16 all 64 input slices matched in Debug, ASan/UBSan and Release.
This tests the host interface only. Before comparing GPU timings, verify
real output IDs, accepted drafts, cache state, Q4 backing, phase boundaries
and selected execution paths against the original build. Keep the retained
and reconstructed frontend identities distinct.

### Rebuilt C8 binary control

The December 16 control applies the 49 inserted and 17 deleted lines
of the cohort change to the December 11 source. It preserves the earlier
clock implementation. The current build keeps its additional
`decode_service` counters. Both builds retain their own original HIP
sections byte for byte across the frontend change.

The December 11 archived executable and its rebuilt parent differ in
binary identity. All 1,373 kernel entry signatures match across 46
device objects. In the one differing object the diagnostic filename
moved relative to the error strings. The nine changed instruction words
outside the entry bodies match those offsets. This comparison checks
static content. The per-user and dispatch checks still require live logs.

~~~sh
q=tools/qualification/qwen-mtp-confidence
scope=evidence/g01-c8-binary-bridge-20261216-r1
python3 -B "$scope/check.py"
python3 -B "$q/c8_images.py" "$scope"
python3 -B -m unittest discover -s "$q" -p test_c8_pairs.py
~~~

The standalone reviewer reads each physical input, output and phase
record. The offline reducer independently cross-checks the raw rows and
the archived clocks. It pairs both orders and keeps prompt processing,
aggregate decode and output divided by cohort wall time separate.


## Staggered HTTP policy comparison

Use the sealed local evidence directories listed in the December 16
progress entry. These commands only read the archives. The first
command checks the historical owner and cache events. The second
compares two uninstrumented server builds.

~~~sh
q=tools/qualification/qwen-mtp-confidence
python3 -B "$q/serving_controls.py" evidence
python3 -B "$q/serving_metrics.py" evidence --table
python3 -B "$q/serving_metrics.py" evidence --check-table docs/PROGRESS.md
python3 -B -m unittest discover -s "$q" -p 'test_*.py'
~~~

The trace reader checks contiguous event serials and matching dispatches.
Count a decode at submission. For historical executor ITL, include the gap
that crosses the first late arrival. Assign one timestamp to all tokens
in a return. Keep both token intervals and intervals between nonempty
returns. All owner percentiles use nearest rank.

The HTTP reader pins both deployments' build identities, the driver,
ordered commands and model metadata. It checks all four repetitions,
including the warmup, and reconciles SSE frames with terminal counts,
admitted clients, refusals and return counters. It compares visible
text by case and repetition. These text checks cannot detect a change
in tokenization with identical visible bytes.

For each measured cohort, compute PP from 4,114 prompt tokens and the
union of prepared prefill time. Compute aggregate TG from 672 tokens
and completed executor time. Count a batch once. HTTP output rate
divides 672 by elapsed time from first submission to last completion.
The per-role experienced TG denominator runs from first content to
completion. The JSON includes the four samples in order. Discard sample
zero only when aggregating. HTTP p50 uses the median and p95/p99 use
nearest rank. For peer SSE gaps, pool the six clients' within-stream
intervals per cohort first. The comparison uses medians of three
cohorts and records disjoint ranges in either direction. A drift flag
requires investigation before attributing a change to one implementation.

### Cold Q4 handoff timing

`cold_hold/generate.py` adds a timed handoff to the private diagnostic
reader. Both arms share the same executable. A proceeds immediately.
B waits 37 seconds after cloning the anonymous extent and before checking
all pages with `mincore`. The small CPU fixture uses 10 ms. Only the
test reader accepts `G01_VIEW_HOLD`. No release binary needs this variable.
The [earlier mapping control](#ple-wait-and-mapping-only-control)
motivated the delay. It adds to process time even when PP excludes it.

The offline replay checks the generated reader, reference object,
HIP image identity, exact PP row signatures, dispatch counters, output
IDs, reader timestamps and release receipts. It needs the local December
16 hold, hold-build and automatic Q2 GDN directories. The latter pins
the production binary built before the test reader was linked. The hold
directory includes `rows.json` extracted from the archived December 13
PLE residency run and verified against the retained SHA256.

~~~bash
set -euo pipefail
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
python3 -B -m unittest discover -s "$q" -p 'test_c1_ple*.py'
python3 -B "$q/c1_ple_hold.py" evidence \
  --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" |
  cmp - "$v/g01-halo-ple-hold-2026-12-16.json"
~~~

The two ordered pairs must each show writes during the immediate
arm's wait, writes during the hold, a quiet subsequent wait and at
least one second saved. Each predeclared bound is in the result.
Neither immediate arm saw writes during the wait. Keep the negative
result separate from ordinary original-file benchmarks.

### Q4 startup page transitions on the original GGUF

The private C1 build uses the row clock on the ordinary reader. The
wrapper in `ordinary/generate.py` opens the same file read-only before
model load. `ordinary/residency.inc` queries a PROT_NONE mapping with
mincore in 64 MiB intervals. The initial vector costs about 24 MiB.
After sorting the first ticket it checks only required pages, including
both ends of a spanning row. It samples them again when main returns.
Each page contributes once to a three-bit histogram, with the oldest
observation in bit 2. No backing, clone, advice, sleep or forced eviction
is requested by this probe. Concurrent changes during each scan are
possible. The probe changes timing and memory use.

The input set comes from the earlier hold directory. Reconstruct the
page list independently and match its signature and every worker batch
against the ordinary run. A long readiness wait begins at 50 ms for
classification. Assign its absent pages to an interval only for a strict
majority. A long wait with no misses remains unexplained. The stage timer
less that wait includes all remaining work in the sequence-prefill call.
It excludes the survey, which precedes the call. Preserve the observed
checkpoint rates as diagnostics.

~~~bash
set -euo pipefail
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
python3 -B "$q/ordinary/fixture.py"
CC=clang python3 -B "$q/ordinary/fixture.py" -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
python3 -B -m unittest discover -s "$q" -p 'test_c1_ple*.py'
python3 -B "$q/c1_ple_ordinary.py" evidence \
  --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" |
  cmp - "$v/g01-halo-ple-ordinary-2026-12-16.json"
~~~

### Q4 residency during session creation

The private startup build adds link wrappers to the ordinary probe.
`startup/generate.py` derives the expected prompt page order from
the retained PP rows independently of the observer. It also picks
one other page per stratum of the original table for context. The
auxiliary 4,096 pages have a different starting residency. Do not
extrapolate their miss rate to the prompt.

`startup/startup.c` observes the device construction callback,
upload completion, executor construction and sequence creation.
Entry and issue reuse the corresponding ordinary observations of
the 34,002 prompt pages. Samples are sequential. The system memory
counters follow each sample. Successful HIP allocations are cumulative
requested bytes. The advice counters cover calls from linked objects,
excluding activity internal to shared libraries and other processes.
Check the page balances, times, pressure and matching ticket in
`startup/check.py`. Preserve the original reader and HIP image.
The observer adds work and must stay outside performance builds.

Run the CPU fixture in two fresh build directories. The replay needs
the retained local evidence and validation tree used above.

~~~bash
set -euo pipefail
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
b=$(mktemp -d)
cmake -S "$q/startup" -B "$b/plain"
CC=clang cmake -S "$q/startup" -B "$b/san" -DSTARTUP_SANITIZE=ON
for target in "$b/plain" "$b/san" ; do
  cmake --build "$target"
  ctest --test-dir "$target" --output-on-failure
done
python3 -B -m unittest discover -s "$q" -p 'test_*.py'
python3 -B "$q/c1_ple_startup.py" evidence \
  --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" |
  cmp - "$v/g01-halo-ple-startup-2026-12-16.json"
~~~

### Q4 capacity with YaRN2 held fixed

The second startup plan varies only `--ctx-alloc` in release, short,
short, release order. The short control uses the same YaRN2 as the
release shape. In each adjacent pair require an allocation gap of
at least 8 GiB, every prompt page present through sequence start
and no observed table advice. Look for more background scans during
creation and more missing pages by issue in both larger arms.
Report the consumer wait separately. Neither counter implies a stall.

`c1_ple_capacity.py` compares the other identity fields and the host
dispatch records. It partitions the 128 completed calls in each
process using the existing owner clocks. The stream category can
include GPU work. An equal host summary cannot identify the device
function. Use the same evidence layout as the startup replay.

~~~bash
set -euo pipefail
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
python3 -B "$q/c1_ple_capacity.py" evidence \
  --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" |
  cmp - "$v/g01-halo-ple-capacity-2026-12-16.json"
~~~

### Current Q4 AR first-block attention

Recheck the original long-allocation Q4 AR comparison on the current
uninstrumented bench. Preserve the earlier BAABABBA timing order,
same original GGUF, YaRN2, 262,273 positions, PP2048, chunk2048,
TG128, one user, no warmup and no persistent cache. Arm B adds only
`LIE_DIAG_F32_LONG_QUAD=1`. All 1,024 generated IDs must match the
reference. Keep every pair. Require at least 1% device attention time
saved, three positive PP pairs, at least 0.1% paired median PP gain
and no TG loss greater than 2% in any pair.

The three separate TG1 traces identify the release control, override
and a short control with the same YaRN2. Compare the other prefill
launches and the trace suffix from the single-token embedding.
In timed samples, `observed_wait_ns` spans submission through observed
completion in `src/models/qwen_preparation.c`. It can overlap compute.
Never subtract it to derive an alternative gate or an exposed stall.
Use the [session probe](#q4-residency-during-session-creation) for a
separate observation of consumer readiness.

~~~bash
set -euo pipefail
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
python3 -B "$q/c1_q4_capacity_quad.py" evidence \
  --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" |
  cmp - "$v/g01-halo-q4-quad-capacity-2026-12-16.json"
~~~

The [HTTP quality replay](c1_q4_quad_quality.py) checks the same
server revision and device image, with the benchmark-only snapshot
flag removed. Both private servers must use cold-exclusive C1,
two PP calls per request, no reuse, greedy AR and the original
three fixtures. Check status, choices, finish reason, typed arguments
and counts through the retained task grader and independent receipts.
Only generated tool call identifiers are ignored in visible answers.
Require all six answers correct and retain differences against both
December 13 arms. No per-request kernel trace is inferred from HTTP.

~~~bash
set -euo pipefail
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
python3 -B "$q/c1_q4_quad_quality.py" evidence |
  cmp - "$v/g01-halo-q4-quad-quality-2026-12-16.json"
~~~

### Halo Q4 automatic first-block selection

Compare the automatic route at `a34d51395` against its same-build
opt-out. The [forced comparison](#current-q4-ar-first-block-attention)
above fixes all eight unprofiled commands, the three separate TG1
traces and the gate. Here A sets `LIE_DIAG_F32_LONG_QUAD=0`, B
leaves it unset and the short control retains its own default.
Use the same physical IDs, phase clocks and capacity. Confirm all
1,024 output IDs, the attention symbol, launch grids and surrounding
work. The retained build proof also checks the 47 device code
sections against the previous binary.

~~~bash
set -euo pipefail
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
python3 -B "$q/c1_q4_quad_auto.py" evidence \
  --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" |
  cmp - "$v/g01-halo-q4-quad-auto-2026-12-16.json"
~~~

### Q4 automatic HTTP check

Replay the unchanged three HTTP prompts under both selections on the
same revised server. The grader verifies the environment against the
benchmark, the build ID against the masked preflight and the answer
and count comparisons against the retained controls.

~~~bash
set -euo pipefail
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
python3 -B "$q/c1_q4_quad_quality.py" evidence --automatic |
  cmp - "$v/g01-halo-q4-quad-auto-quality-2026-12-16.json"
~~~

### Q4 automatic selection through 8K

Use the original Q4 AR and MTP walks from the December 12 comparison.
Keep all 8,192 physical input IDs, four 2,048-token increments, TG128,
C1, chunk 2,048, YaRN2 and 262,273 allocated positions. Each fresh
process starts at 2K and uses temporary prefix snapshots to reach 4K,
6K and 8K without replay, persistent KV hits or a warmup. Time capture
and restore separately. Preserve the full Q4 release environment.

* AR compares `LIE_DIAG_F32_LONG_QUAD=0` (A) with the default (B),
  both on `a34d51395`. Run ABBABAAB.
* MTP compares `261df4eb9` (A) with `a34d51395` (B) in BAABABBA
  order. Both use `--mtp` and leave the quad override unset. Neither
  arm requests a new MTP kernel.
* Run TG1 traces separately for all four combinations. Check kernels,
  launch order and geometry at each boundary, including the first AR
  block against the standalone traces. Allow exactly twelve three-head
  to four-head substitutions there. Keep all other dispatches in the
  comparison. Each timing point must match the 128 archived output IDs
  plus draft, acceptance and decode call counts. Each profile must match
  the first ID.

Reuse the Q2 walk limits. The changed AR point needs at least three
positive PP pairs and a paired median gain of at least 0.1%. Other PP
points allow at most 1% median and 3% individual loss. Every TG pair
allows at most 2% loss. A failed gate stays in the report. The replay
can succeed for a valid negative result. Check `passed` and each
`timing_pass`. From the unified worktree with the sealed archives run

~~~bash
set -euo pipefail
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
python3 -B "$q/c1_q4_quad_walk.py" evidence \
  --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" |
  cmp - "$v/g01-halo-q4-quad-walk8k-2026-12-16.json"
~~~

### Q4 raw index storage at release capacity

`c1_index_storage.py` reconciles successful allocation requests from
the four fixed-YaRN2 capacity controls and panel reservations from
eight uninstrumented Q4 processes. In the adapted KVC session, the
raw index holds one F32 vector of width 128 for each position in 12
attention layers, plus a thirteenth layer with the predictor. The
kernel mask rounds the number of positions up to a power of two.
With 262,273 positions the mask covers 524,288 rows. The last 262,015
rows in each layer are unreachable. Power-of-two capacities have no
padding. The storage experiment preserves the mask and bounds both the
allocation and the admission estimate by the actual context.

The trunk, batch and predictor reject positions past the context.
Pooling reads complete blocks only. Snapshot restore checks the trunk
frontier against the destination capacity and the draft frontier
against the trunk. The auxiliary C tests exercise raw and pooled wire
lengths at 4,096 and 262,144 positions, on both sides of each boundary,
and at release capacity with no draft, a lagging draft and a full draft.
These host checks do not qualify GPU execution at the last position.

The measured executables use `a34d51395` (control) and `4224c0e07`
(compact). From `ce25ffb8d` onward the original layout is the default.
To reproduce the experimental layout, add
`-DLIE_QWEN_KVC_COMPACT_INDEX=ON` to **both** the provider build
and client configuration for optimized gfx1151 with DS4 runtime cache.
A mismatched provider must fail verification. This affects storage for
both Q2 and Q4. The comparison below exercises only original Q4 C1.

Run the same automatic selection and corpus as the preceding walk.
Use ABBABAAB in AR and BAABABBA in MTP. A denotes control. Use one
fresh process per walk without a warmup. Require all output IDs, draft
counts, accepted counts and decode calls to match at each point.
Check the HC panel reservation, row backing and tile choices within
each mode. For every depth require a paired PP median loss of at most
1%, no individual PP loss over 3% and no TG loss over 2%. Keep every
outlier. Total PP uses 8,192 divided by the sum of the four PP times.
Exclude checkpoint capture, restore and TG from that denominator.

From the unified checkout with the sealed archives, run

~~~bash
set -euo pipefail
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
python3 -B "$q/c1_index_storage.py" evidence
python3 -B "$q/c1_index_walk.py" evidence \
  --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" |
  cmp - "$v/g01-halo-q4-index-storage-2026-12-16.json"
~~~

The replay uses `readelf` and `objcopy` to compare the archived device
images without running either binary. Check `timing_pass` in the
result even when the replay succeeds.

### Ordered bitmap score reduction at release capacity

`c1_bitmap.py` compares `LIE_DIAG_F32_BITMAP_DPP=0` and `=1` on
the same Q4 executable from `a34d51395`. Keep the original index layout,
262,273 positions, YaRN2 and the physical prefix of the 8K walk. Both
arms use 2,048-token increments and TG128 with temporary snapshots
outside the phase timers. Each run starts a new process. Capture
ABBABAAB for AR and BAABABBA for MTP. Only the 4K, 6K and 8K
increments exercise the sparse leaf. Each needs three of four PP
wins and at least +0.1% paired median PP. The unchanged dense 2K
control allows a 1% median loss. No pair may lose over 3% PP or 2% TG.

Build the synthetic fixture with C17 and `__HIP_PLATFORM_AMD__`,
using the same HIP headers as the release build. Reproduce the original
benchmark hash with the retained linker command before adding only
`c1_bitmap_fixture.o` and `-Wl,--wrap=main` to a separate test binary.
The local `evidence/g01-q4-sparse-dpp-build-20261216-r1/` archive
retains the build and link commands, an image check and `proof.json`.
The fixture tests the production entry points on finite operands and
512 selected four-token blocks per row with a stride of 2,050 mask
words. Reject non-finite results, changed guards or any changed bit.
It exercises no model forward pass.

The replay checks the embedded attention image with LLVM tools.
Compare exact kernel names, grids and resources in the separate
TG1 profiles. Only normalize the two sparse symbols for the
cross-arm launch signature. Every launch must bind to exactly one
stage. The sum of busy time and inter-launch gaps must equal each
measured span. A trace describes device costs on that run. It cannot
assign a cause to the timings of a different, unprofiled process.

```sh
tool=tools/qualification/qwen-mtp-confidence
python3 -B -m unittest discover -s "$tool" -p test_c1_bitmap.py
python3 -B "$tool/c1_bitmap.py" evidence
python3 -B "$tool/c1_bitmap.py" evidence --table
python3 -B "$tool/c1_bitmap.py" evidence --stages
```

### Q2 control for the same bitmap reduction

`c1_bitmap_q2.py` reuses the Q4 executable and numeric proof. It binds
each Q2 command to the original Q2 weights and archived Q2 outputs,
then verifies each phase clock, launch signature and attention grid.
The dense MTP control is `AttentionScalarHeadQuadScatter` for Q2.
Q4 uses `AttentionScalarHeadTripleDenseFinalized` at that boundary.
Mixing those contracts must fail the replay.

```sh
tool=tools/qualification/qwen-mtp-confidence
python3 -B "$tool/c1_bitmap_q2.py" evidence
python3 -B "$tool/c1_bitmap_q2.py" evidence --table
python3 -B "$tool/c1_bitmap_q2.py" evidence --stages
```

The explicit override improved every affected Q2 pair. The per-depth
median gain was 3.27–3.39% PP in AR and 3.11–3.47% in MTP. None of
these measurements changes the default Q4 timing decision.

### Automatic Q2 bitmap selection

`c1_bitmap_auto.py` reconstructs the comparison from both explicit
switch archives. It removes the override, requires the two measured
executables, compares all 47 embedded HIP code and read-only sections,
and checks all 16 walks against the archived Q2 outputs. The four Q2
and two Q4 single-output traces must match their respective launch
sequences. Use the Q4 traces for dispatch verification only.

```sh
tool=tools/qualification/qwen-mtp-confidence
python3 -B "$tool/c1_bitmap_auto.py" evidence
python3 -B "$tool/c1_bitmap_auto.py" evidence --table
python3 -B "$tool/c1_bitmap_auto.py" evidence --stages
```

### Extended HTTP checks for sparse Q2

`c1_bitmap_quality.py` compares the automatic setting with the bitmap
override disabled on the same rebuilt server. It verifies the only
fixture change against the earlier HTTP driver, 370 numbered lines
in place of 130. The extra 5,760 tokens bring each request beyond
8K. Require four complete blocks, a partial tail and no cache hits.
Compare responses, structured arguments and speculation counts using
the earlier task grader. Preserve the two-call limit in short replays.
Use the benchmark traces for launch identity. The HTTP checks only
grade the server outcomes.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/c1_bitmap_quality.py evidence
```

## Reproduction

Run the log tests without ROCm from the repository root.

```sh
tool=tools/qualification/qwen-mtp-confidence
python3 -B "$tool/test_analyze.py"
```

With a matching HIP compiler, the isolated numerical probe can be built
separately. Follow [coordination](../../../docs/COORDINATION.md) before
any GPU operation. This example only builds the fixture.

```sh
kernel=kernels/hip/qwen_flash/mtp_confidence
hipcc -std=c++20 --offload-arch=gfx1151 -Iinclude -O2 -ffast-math -fno-finite-math-only \
  -c "$kernel/confidence.hip" -o "$scratch/confidence.o"
hipcc -std=c++20 --offload-arch=gfx1151 -Iinclude -I"$kernel" -O2 "$tool/fixture.cpp" \
  "$scratch/confidence.o" -o "$scratch/fixture"
```

Run the fixture under the assigned keeper before the model. Require
18 cases against host FP64 (relative error at most 2e-6 and matching
threshold decisions), three invalid layout refusals and exit zero.
Cases include ties, nonfinite logits, table boundaries, 0.5999 and 0.6001.

Use `python3 -B "$tool/instrument.py" "$batch" "$scratch/batch.cpp"`
on a private copy of the composed ROCm translation unit at LIE
`25eb42d45` (embedded Gufo `f783fedb`). The SHA check prevents applying
the edit to a different source. Recompile that object with the original
provider flags and `-I"$kernel"`, replace it in a private provider archive
and link the extra HIP object into the target-commit trace harness.
Retain input and output hashes and the exact build commands.

## Trace contract

The original single-word token buffer is too small for a score. Borrow
four idle top-k words on the same stream for greedy heads only. Remap
the first word with the original device function. Check it against
the independently indexed table entry after synchronization. No new
buffer lifetime crosses that boundary.

Each `G01_CONFIDENCE` line carries vector size, head index, base position,
logit count, local ID, physical ID and probability bits. `analyze.py`
joins these to `G01_DRAFT` in order by group, position and physical ID.
Scalar heads are reported separately. Require all output IDs, accepted
counts and positions to agree with the sealed reference. Bins include
their lower edge. The final bin includes one.

The [upstream policy](https://github.com/gufo-org/gufo/blob/4e65a596212dcc9e19c7918fc7c02923432e6202/src/families/qwen/qwen4exp_engine/engine.cpp#L2790-L2815)
can drop the last greedy draft below 0.60F after stop and lookup checks.
Here the count below 0.60F is descriptive. It cannot predict later
positions, rescheduling, a different draft distribution or net throughput.
Any intervention needs a separate uninstrumented comparison.

Rebuild the diagnostic report offline from the closed scope with
`python3 -B "$tool/report.py" "$scope" "$plan_sha256"`. The input digest
comes from the published validation note. The check covers inventory
hashes, retirement, both numerical checks and committed trajectories.
`frozen_layout` counts target rows after removing low scores only at the
observed positions. Scalar offers remain untouched. Crossing the eight-row
boundary could affect sliced operators. The count alone cannot show how
many operations would launch under a different schedule.

## Applied filter

The later experiment at `77b40bd85` links the same HIP object into the
provider and its fixture. Start from the guarded Halo recipe on that
revision. Use the same mixed C8 greedy cohort and target commit probe,
enable `LIE_DIAG_QWEN_BATCH_FILTER=1` and batch witnesses, and leave
pricing, KV-only catch-up and second proposals disabled. See the
[state contract](../../../docs/reference/STATE.md) for admission.
The earlier instrumentation script is specific to the score-only build.

Replay an externally released scope with its independently recorded digest.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/report.py --filtered "$scope" "$digest"
```

Every vector proposal now has a decision before target verification.
Match the request index within that pass to the stream identified by the
target anchor. Check the original user, position and next token separately.
A discarded hit means that the proposed ID equalled the next reference ID.
It does not count towards target acceptance. Unscored scalar heads stay in
the ledger. The full-group histogram counts actual target positions after
rescheduling. Use a separate witness-free binary for performance.

Run `python3 -B tools/qualification/qwen-mtp-confidence/compare.py "$fixed" "$filtered"`
on the December 12 mixed-input scope directories. The comparison checks
the seals, common observer, inputs and outputs, then joins target commits
to provider witnesses in order. It counts logical partitions of up to
eight positions in vector passes. Scalar seed and tail calls are separate.
This models the row split of specific operators. It cannot count measured
GPU dispatches, bytes or elapsed time.

## Q4 target and route audit

Run the offline checks on the sealed sibling directories for the plain
timing control, the full-width profile and the route observer.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/test_analyze.py
python3 -B tools/qualification/qwen-mtp-confidence/q4_profile.py evidence/g01-unified-q4-wide-profile-20261212-r1
```

The report matches HIP submissions by correlation ID and checks the four
expert dispatches per layer against their launch geometry. It keeps the
failed route review as a negative control. Two extra width-nine calls
precede complete targets at other widths. The replay accounts for them
separately and rejects missing layers, wrong occupancy and ambiguous
boundaries. Occupancy counts describe the captured routing. Use separate
unprofiled runs to measure throughput.

## Single-pass Q4_K comparison

The measured executable used a link-time wrapper. To qualify the
composed provider separately, set `LIE_DIAG_QWEN_Q4_GATE_ONE=1`
before process startup. Omit it for the original split. The guarded
gfx1151 provider admits only an MTP target with Q4_K gate/up, MXFP4
down, 512 experts, ten routed slots, 16 positions, stride 80 and
K=2560, M=640. The launch list uses the ordinary grouping pass followed
by one shared-fragment projection across all groups. The packed input,
scratch lifetime, output slots and wave reductions are unchanged.
Check both arms against the same physical output IDs and trace separately
to confirm selection. The split-profile parser rejects single-pass traces.

The source audit can compare just this kernel against the reference
directory in `third_party/gufo/qwen-moe-vector-port.json`. Run
`python3 -B tools/audit-qwen-moe-vector-extraction.py --wave64-only --output wave64.json`
from the root with a fresh output path. Use `--reference PATH` for the
same pinned ROCm tree in a different location. All reference file hashes
are required. The full audit also covers older vector and dot ports.

Run the following checks after collecting the pair, one-pass and model
scopes alongside the preceding route observation. The report verifies
the predecessor chain, raw command and result records, route descriptors,
ISA resource counts, both orders of the synthetic screen and the
independent model gate.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/test_analyze.py
python3 -B tools/qualification/qwen-mtp-confidence/q4_gate.py evidence/g01-unified-q4-gate-one-model-20261212-r1
```

All operator samples use 16 positions, ten slots, 640 output rows and
K=2560. The sample takes layer i from full target floor(i × 68 / 48).
The order of group appends comes from the earlier route observer.
Each timing includes the projection calls for the 48 descriptor lists
already on the device. Grouping and activation packing are outside this
timer. The full model uses normal device grouping. Its once-per-process
marker identifies the host choice. It cannot count device launches.

The follow-up uses the composed `b766f0962` provider. Its C entry
observers forward all arguments and report the first successful
full-width dispatch for each route. They never select the algorithm.
The host check rejects missing, contradictory and fallback markers.
Run the following command in the unified worktree with the corresponding
builds, generated provider tree and sealed local receipts available.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/q4_gate.py --integrated evidence/g01-unified-q4-gate-integ-c8-20261212-r1
```

## Whole-cohort phase attribution

The [link recipe](phase/link.py) records the exact diagnostic wrappers
for the original mixed 8K C8 frontend at provider revision `b766f0962`.
The C17 entry opens one interval per scheduler call. The typed C++ probe
wraps the existing ROCm executor symbols at link time. It records the
caller of each wide Q4_K gate/up dispatch, including predictor calls
outside proposal rounds. It introduces no device synchronization.
This probe stays outside the production targets.

To reproduce the diagnostic executable, copy the three files from
`phase/` to a new empty directory directly under `evidence/` in the
unified worktree. Write `git rev-parse b766f0962` to `source.sha` there
and run the copied `link.py` with Python 3.11 or later. This requires
the retained application and provider builds, generated ROCm headers,
December 5 cohort frontend and the original release discovery receipts
named by the recipe. Check the source and build identities and HIP image
digest before use. A new measurement needs its own coordinated window.

For CPU tests and replay of the released measurements from this worktree,
run the following commands.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/test_phase_cost.py
python3 -B tools/qualification/qwen-mtp-confidence/phase_cost.py evidence/g01-unified-c8-phase-split-20261212-r1
```

Each `G01_PHASE` line follows the positional schema in `phase_cost.FIELDS`.
Sum catch-up, draft rounds, target, batch completion and the residual
once per call. Some short cohorts take a single-session path. The
residual includes that work. Head and rollback times can be nested.
Intervals include existing host waits and may charge earlier asynchronous
work to the first consumer. They cannot establish GPU memory bandwidth.

Use `phase_cost.py --by-width` on that same sealed window to group target
batches by the number of users. A batch of eight users can verify sixteen
positions. Divide by the user steps plus accepted drafts to compare time
per emitted token. Keep scalar arrivals out of these groups. The report
retains widths found in only one arm without inventing a matching rate.
The estimated gap after removing draft or restore costs assumes all other
durations, outputs and group sizes stay fixed. Only a separate model run
can measure a change. The nested head, selection and restore intervals
are already included in their parent phases.

## Q4 arrivals with ready peers

At `3d80e7482`, `LIE_DIAG_QWEN_Q4_SEED_PEERS=1` opts into a split only
on the automatic Q4 text path with greedy verification, at least two
ready rows and at least one initial row. Each new arrival keeps its
individual step. Ready peers retain their relative order and original
result and sampler pointers. The outer batch still owns cancellation
and outcome publication. The nested dispatch contains only seeded rows,
so it cannot split again. C1, C2, explicit diagnostic targets and sampled
requests keep their old path. The default retains the original behavior.

The CTest `c17-qwen-mtp-seed-groups` covers the C17 grouping policy.
The additional CPU fixture extracts the adapter fragment from a generated
engine, stubs the numerical steps, and checks delivery and single-row
failures with the switch both off and on. It then drains a permuted
cohort from eight sessions to one, resetting one predictor at each
width and retiring alternating initial and ready rows. This checks slot
ownership and order. Live server disconnection and GPU graph recovery
need separate evidence. Build the sanitized
`lie_qwen_mtp_batch` library before invoking it.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/seed_peers/fixture.py \
  .deps/gufo-state-access-g01-unified-q4-seed-peers-prov-r1/src/models/qwen38_flash_next/engine.cpp \
  build/g01-unified-host-sanitizer/liblie_qwen_mtp_batch.a
```

For the retained mixed C8 frontend, copy `observer.c` and
`relink-cohort.py` from `seed_peers/` to a new directory directly under
`evidence/`. Save the output of `git rev-parse 3d80e7482` as `source.sha`
in that directory. The copied recipe requires the named provider and
application builds and the retained release inputs. It checks the
device image against the ordinary bench and adds a host witness on
each split, including the number of rows reaching batch completion.
This observer belongs to the qualification executable only.

The sealed comparison brackets MTP A/B/B/A with two AR runs. It
requires 1,024 ordered output IDs per run. Each candidate must account
for six mixed arrivals with two through seven ready peers and one
initial row, each with a matching batch completion. The controls must
have no split markers. The independent replay also checks both retained
ordinary executables, including all 47 device instruction sections and
the entry addresses and other bytes in six relocated descriptors.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/test_q4_seeds.py
python3 -B tools/qualification/qwen-mtp-confidence/q4_seeds.py evidence/g01-unified-q4-seed-peers-c8-20261212-r1
```

A positive timing decision qualifies the variant for further testing.
The two MTP pairs must each beat the relative control spread in decode,
with neither prefill loss exceeding the corresponding prefill spread.
The per-user call, offer and acceptance counters must repeat within
each arm. The surrounding AR runs measure a separate comparison.

The transfer check uses the very same binary on two other C8 inputs.
Run it offline with the first mixed cohort retained alongside the new window.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/q4_transfer.py \
  evidence/g01-unified-q4-seed-transfer-c8-20261212-r1
```

Each cohort starts with **one** greedy AR control. The only repeated
comparison is MTP ABBA. Short uses eight distinct 2,048-token windows
starting at offset 65,536 in the mixed corpus. Repeat uses the retained
December 4 prompts of 8,192 tokens each. The report checks all ordered
output IDs against the same-input AR run. It separately checks the older
AR outputs for repeat. Both MTP arms must do the same work per user.
Only the enabled arm may split arrivals and it must reach all six splits.
Keep individual prefill and decode gates even when one improves. A single
AR run cannot establish an AR speedup. Repetitive outputs are an input
sensitivity check and provide no independent quality score.

## Q4 prefill order and service intervals

For the traced follow-up use the same parent build and historical frontend
as the ready-peer experiment. Include `seed_peers/intervals.c` with the
two relinker inputs in a fresh evidence directory and invoke
`python3 -B relink-cohort.py --intervals` there. The wrapper enables the
public trace on the client thread. Set `G01_COHORT_POLICY=inherited` for
the historical FAIR policy or `cold-exclusive` for exclusive prefill.
This only measures the core under that policy. It excludes HTTP and SSE.

Replay the retained window and check the report without touching a GPU.
Keep the original seed build inputs, transfer window and interval build
inputs in their sibling evidence directories.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/intervals.py \
  evidence/g01-unified-q4-prefill-policy-20261212-r1 \
  --check-table docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md
```

Each chunk contributes once to PP. Check the sum against the core ledger.
Count all PP calls before the first decode with at least three rows, the
earliest point at which the ready-peer split can run. Check the split
witness separately. The reader's submit-to-ready intervals overlap other
work. Do not subtract these intervals from PP or assign the residual to a
kernel. In this diagnostic only the short FAIR comparison repeats both
arms. The 8K cases establish ordering and path coverage for one run each.

## Exclusive owner and next-chunk reads

The next experiment fixes the policy at exclusive prefill, disables MTP,
and compares the original owner (`3d80e7482`) with the shared eligibility
rule (`a2c114c58`). The 8K C8 inputs, context allocation, cache policy,
greedy AR output lengths and all HIP device code match the previous
`cold-ar` control. Preserve the seed-peers parent and the interval build.
Use a checkout with the same production sources as the fix. For a fresh
**masked local relink** choose an unused directory directly under
`evidence/` and pass it to `seed_peers/relink-reads.py`. The two builds
share the observation code. The relinker verifies source scope, both
build IDs and the unchanged HIP image. It does not submit a GPU job.

The C wrapper observes the single preparation owner. It checks for a
detached hint before each demand and verifies that a successful submit
consumes it. A hint alone earns no credit. After the worker joins,
the wrapper emits the ordinal, physical end, hint flag, prior availability
and return code. The report matches each hint to exactly one demand.
Eight 8K prompts have 32 demands and at most 24 eligible hints.
The first chunk of every prompt is mandatory. A one-chunk request
cannot exercise this change.

```sh
q=tools/qualification/qwen-mtp-confidence
python3 -B -m unittest discover -s "$q"
python3 -B "$q/reads.py" evidence/g01-unified-q4-owner-lookahead-20261212-r1 \
  --check-table docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md
```

Both orders compare the repaired arm with its adjacent original control.
Pool rates by total time for equal work. Report the two-control spread
and both paired deltas. Wall time covers the benchmark sample. The reader
can overlap computation. Service time and independent quality require
their own comparisons. This diagnostic cannot justify a release speed claim.

### Reverse-order timing

Pass `--timing` after the fresh evidence directory argument to
`seed_peers/relink-reads.py`. This replaces all additional wrappers with
a single call to select cold-exclusive policy during setup. The benchmark
keeps its native counters. The replay requires unchanged production
objects, HIP image, per-user outputs, row counts, storage and invocation.
Compare candidate b with control a and candidate c with control d,
executed in the order b, a, d, c. Within this window each pair must
stay within the control spread for PP, TG and wall rate independently.
Keep the earlier traced results separate. A signal in only one order
does not establish causality.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/owner_timing.py \
  evidence/g01-unified-q4-owner-timing-20261212-r1 \
  --check-table docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md
```

### Q4 HTTP disconnect and return

Run this replay in the unified qualification worktree. It reads a closed
HTTP window and needs no GPU. The plan pins the server, driver and reviewer.
The inventory includes nested per-request witnesses and the release chain.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/q4_serving.py \
  evidence/g01-unified-q4-serving-20261212-r1
python3 -B -m unittest discover -s tools/qualification/qwen-mtp-confidence
```

Each arm starts one traced server with eight slots, context 4096,
512-token chunks and no cache reuse. A 24-token C1 control precedes
six active streams. The loopback driver waits for two new prefill calls
and one return before closing the cold socket. Establish the exact
disconnect interval from the scheduler clock. Require safe retirement,
all six peers to resume and a successful follow-up. Next keep six
clients decoding while two four-chunk prompts arrive. Check the ninth
HTTP request, decode between owners, width eight, drain and C1 again.

Compare all completed prompt and output IDs in client order. Only
the third arm enables `LIE_DIAG_QWEN_Q4_SEED_PEERS=1`. Its completion
witness must show the split at width eight. This proves which host
path completed. Graph selection, speed and general output quality
require separate evidence.

### Q4 consumer wait and dispatch overlap

The link probe in [ple-intervals.c](seed_peers/ple-intervals.c) is for one
synchronous C8 cohort with exactly one prepared 2,048-token prompt per
user. It timestamps the call to collect the rows inside the stage finish
and prints after the owner has joined. Reader activity starts earlier.
A ready ticket can skip the wait entirely. The remainder of stage finish
includes the host copy, bookkeeping and retirement.

The first four runs use MTP with the peer split off, on, on, off. Two
separate runs p and q repeat a and b under rocprofv3. Only the first
three prefills precede any possible three-row split. In these six marked
intervals the replay counts the union of kernel spans and bounds the
overlap with the consumer wait using the marker enclosure. It assumes
the same time scale, permits different clock origins and rejects marker
slack above one millisecond. Neither CPU wait nor kernel dispatch time
measures idle device time. Avoid adding overlapping work.

Run from the unified qualification worktree with the retained inputs.
A local masked relink uses the documented seed-peer prerequisites and
`seed_peers/relink-reads.py <unused-evidence-directory> --ple`. It checks
call sites, the masked identity and the pinned device image. The replay
uses the original receipts and requires no relink or GPU.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/ple_intervals.py \
  evidence/g01-unified-q4-ple-intervals-20261212-r1
```

### All eight Q4 prefills

Use the same masked relink with `--ple-io`. The process samples
`/proc/self/io` before row submission and after stage finish. Eight
marker ranges per arm cover the late waits missed in the first traces.
Replay without running a model.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/ple_intervals.py --io \
  evidence/g01-unified-q4-ple-io-20261212-r1
```

Check ordered kernel names and launch geometry by prompt, including
the four controls and variants. Stage totals sum individual kernels.
The overlap bounds use the union of intervals. Neither attributes time
to a particular storage device. Process I/O samples include unrelated
reads and omit work between brackets. Keep the lifetime row-reader
traffic separate, including decode, and check its own bytes per call.
All four cohorts use tracing and are excluded from throughput gates.

### Q4 C8 dense attention

#### Native prompt selector, December 17

The two frozen plans use the same integrated gfx1151 build
`3a881efe6`, original Antirez Q4 and one model instance per process.
Each process consumes eight distinct contiguous 2,048-token slices
of a retained physical stream. Each job generates 128 tokens.
Use native RoPE, 16,384 positions, 2,048 scratch rows, zero warmups
and no live, RAM or SSD hits. The bench uses shared core diagnostics.
There is no profiler. See [the command matrix](c8_q4_prompt.py) for
the exact arguments and environment. [The counterbalanced run](c8_q4_repeat.py)
exchanges AR and MTP positions in the matrix. It retains all r1 data.

The only within-mode switch is `LIE_DIAG_QWEN_Q4_C8_F32_PREFILL`.
Score each mode and phase independently in each window. Pool equal
token counts over the two elapsed times per arm. Use 16,384 prompt
tokens per cohort for PP and 1,024 generated tokens for aggregate TG
and wall rate. Phase clocks come from sample diagnostics. Per-job
prefill clocks include extra overhead and serve only to check order
effects. Require both pair gains positive and the pooled gain greater
than the control spread (faster rate divided by slower rate minus one).
Keep the gain in the phase where it qualifies. Report output identity,
drafts, accepted tokens, and executor call counts separately. Two
repeats measure order sensitivity and cannot establish general quality.
Both grouped and ordinary attention contribute to the same scalar
dispatch counter. It cannot identify a device symbol.

Replay from the unified checkout with the private receipts, both
archives and the original physical input in their evidence folders.
The shared helpers require NumPy and `llvm-readelf`. These commands use no GPU.

```sh
q=tools/qualification/qwen-mtp-confidence
r=tools/qualification/row-backing/residency/late/profile
export PYTHONPATH="$q:$r:$r/experts:$r/integrated/shared${PYTHONPATH:+:$PYTHONPATH}"
python3 -B -m unittest test_c8_q4_prompt
python3 -B "$q/c8_q4_prompt_result.py" evidence
```

#### Per-prompt crossover inside one process

The [link-only observer](seed_peers/c8-prompt.c) reuses the C8 row
reader probe. It calls the native selection function first. It can
veto a granted prefill decision on selected slots. It cannot grant
an ineligible prompt or change the decode selector. A second hook
counts successful dense triple-head host submissions independently.
Require 12 decisions per admitted 2K prompt. An enabled prompt needs
12 successful grouped calls. An excluded one needs zero. The same
HIP image and these counts alone cannot prove device kernel time.

For a diagnostic build start from the native bench link command
in `CMakeFiles/synapse-lie-bench.dir/link.txt`. From the checkout
compile the observer with the following command using a fresh
private output directory. Set `out` to its absolute path.

```sh
q=tools/qualification/qwen-mtp-confidence
cc -O2 -std=c17 -Wall -Wextra -Werror -Iinclude -c "$q/seed_peers/c8-prompt.c" -o "$out/probe.o"
nm "$out/probe.o" | awk '$2 == "T" && sub(/^__wrap_/, "", $3) {print "-Wl,--wrap=" $3}'
```

In the original build directory insert the object and all seven
printed flags immediately after the linker driver. Remove its
`-Wl,--dependency-file=...` argument and redirect `-o` to the private
binary. Keep the masked build identity and verify that the
`.hip_fatbin` section matches the native bench. This executable
refuses model work without a valid `G01_C8_ORDER`.

[The frozen schedule](c8_q4_cross.py) uses AR 01100110,
MTP 10011001, MTP 01100110, AR 10011001. Each position sees each
setting once per mode. Pair by physical slice and require matching
reader tags. Time spent inside the row wait includes potential host
descheduling and overlap with other work. Process read bytes span
preparation submit through copy completion. The remaining interval
includes all other work and can still include I/O. Use the same
Python environment as above for offline reconstruction.

```sh
python3 -B -m unittest test_c8_q4_cross
python3 -B "$q/c8_q4_cross_result.py" evidence
```

#### Native C8 prefill with a sealed row table

The [backed crossover](c8_q4_backed.py) repeats the first native order.
Set the same XDG_CACHE_HOME on all eight commands to expose the
already verified PLE rows. This tests the initial prefill route with
either decoder. The backing is independent of KV reuse, which stays off.
Do not infer a storage speedup by comparing separate windows.

The qualified host already has both the 102,400,491,520-byte data file
and its 256-byte receipt. Before admission require the original data
and receipt identities from the physical C8 comparison. Recheck them
throughout the window. An arbitrary empty cache directory could initiate
a large copy and is unsuitable for this protocol. Reject any run with
creation, a fallback, copy time, setup verification time or scratch space.
Keep the same native binary and prior command order. Check raw streams,
proposals and calls against the first native run. Score each phase against
its own control spread and both paired orders. Include every job.

Replay locally with the same dependencies as the native crossover.

```sh
set -eo pipefail
q=tools/qualification/qwen-mtp-confidence
r=tools/qualification/row-backing/residency/late/profile
v=../eco-p00-roadmap/docs/development/validation
export PYTHONPATH="$q:$r:$r/experts:$r/integrated/shared${PYTHONPATH:+:$PYTHONPATH}"
python3 -B -m unittest test_c8_q4_backed test_c8_q4_prompt
python3 -B "$q/c8_q4_backed_result.py" evidence |
  cmp - "$v/g01-halo-q4-c8-backed-2026-12-17.json"
python3 -B "$q/c8_q4_backed_result.py" evidence --repeat |
  cmp - "$v/g01-halo-q4-c8-backed-reverse-2026-12-17.json"
```

The repeat exchanges the AR and MTP positions with unchanged settings.
Check the eight physical prompts by user against the corresponding
native order. Use the job deltas to describe variation, never to drop
the slowest job. Each PP and TG decision retains its own two pairs
and spread. A timing gain on a prefill switch gives no evidence that
the decode kernels changed.

#### Earlier linked diagnostic, December 12

The private masked link uses `seed_peers/relink-reads.py <empty-evidence-dir> --c8-f32`.
It pins the composed Gufo engine, executor and provider library,
replaces one host member in a temporary archive, then checks the linked
HIP image. The original source, archive and application remain intact.
This binary requires `LIE_DIAG_C8_Q4_F32=0` or `1` for model execution.
Both arms require C8 text MTP, 48 original Q4_K / MXFP4 routed layers,
capacity 16,384 and prefill capacity 2,048. The observer limits the
input to one first chunk per user. Only arm 1 opts into the ordinary
C1 automatic selector. The C plan still validates the request. This
diagnostic does not enable the path in the shipping provider.

Replay the profiled four-arm comparison and the unprofiled two orders
separately. Both use the same private binary and AR oracle with no
experimental peer split. The unprofiled run retains the host clocks,
event ledger and process reads. All values use physical prompt IDs.

```sh
tool=tools/qualification/qwen-mtp-confidence/ple_intervals.py
python3 -B "$tool" --c8-f32 evidence/g01-unified-q4-c8-f32-20261212-r1
python3 -B "$tool" --c8-timing evidence/g01-unified-q4-c8-f32-timing-20261212-r1
```

In the first replay require the selected kernel on every one of the
twelve layers in each prompt, and compare the other dispatches in
order. In the second, check that each order independently beats the
control spread for pooled PP while any TG loss stays inside its own
control spread. A tie fails the strict PP test. These are screening
criteria. Keep quality, continuation state and server tests separate.
Use `--check-table <validation-report>` on either replay or `--io` to
verify the corresponding table against the raw data.

### Q4 C8 decode waits

The private `seed_peers/relink-reads.py <empty-evidence-dir> --decode-waits`
link uses the same automatic selector and device image. For this single
synchronous owner only, bracket each of at most 128 inference calls.
Time outer calls to row-reader wait, HIP stream, event and device
synchronization, graph launch and asynchronous copy. Count a nested
call in its parent only. Emit `G01_TG` after join. Thread CPU time
overlaps the wall intervals. HIP synchronization includes pending GPU
work. The remainder includes unwrapped operations. The probe cannot
separate kernel time from idle time or observe other threads.

Replay the original timing window alongside the diagnostic window.

```sh
tool=tools/qualification/qwen-mtp-confidence/decode_waits.py
doc=docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md
python3 -B "$tool" evidence/g01-unified-q4-c8-waits-20261212-r1 --check-table "$doc"
```

Match each session, position, usable budget and completion by dispatch.
A DECODE_BEGIN token count is a credit reservation. In the fixed-depth
two-row comparison only the first two slots can be used. Keep the range
of differences in raw credit. Report intervals at least 10 ms longer
than the median of the four original controls at the same ordinal. This
diagnostic threshold never excludes observations or changes the earlier
gate. Preserve nulls where no clock sample falls inside an interval.

### Q4 C8 control variation

Run the sealed control replay from the qualification worktree.

```sh
tool=tools/qualification/qwen-mtp-confidence/c8_variation.py
doc=docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md
python3 -B "$tool" evidence/g01-unified-q4-c8-generic-20261212-r1 --check-table "$doc"
```

The eight controls all use the same timing executable, dispatch flags,
input IDs and FAIR order. Check the original selector runs against the same
AR oracle and ordered credit ledger. Partition generation into seven calls
during admission and 90 later calls. The first 64 of those 90 have eight
rows. A pending prefill can separate calls during admission.

For each phase, enumerate the three ways to partition every four runs into
two pairs. With summed durations A and B the absolute gap is
`200 * abs(A-B) / (A+B)` percent. Report median, median absolute deviation
and nearest-rank p95. The signed historical contrasts use the candidate
as A. Keep all trials and the original acceptance decision. The 210
partitions reuse eight controls and provide a descriptive scale only.

### Q4 C8 cold owner and attention

The cold window repeats the unprofiled ABBA and BAAB orders with the
same binary. Only the core scheduling policy changes from FAIR to
`cold-exclusive`. Use the original pooled PP and TG gates separately
in each order. The generic control variation describes FAIR only.

```sh
tool=tools/qualification/qwen-mtp-confidence/c8_exclusive.py
doc=docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md
python3 -B "$tool" evidence/g01-unified-q4-c8-exclusive-20261212-r1 --check-table "$doc"
```

For these eight cold prompts with one chunk each, require one FIFO
acquisition per user, a prefill pair owned by that user, a release and
a decode opportunity before the next prompt. Check the full dispatch
ledger against FAIR. Keep the owner interval separate from the prefill
timer and client-visible ITL. This trace exercises the core directly.
Refer to the staggered HTTP and longer multi-chunk evidence for queue
saturation, cancellation, backpressure and work between chunks.

### C1 native MTP prefill at 2K

From the unified qualification worktree, replay the seven closed runs and
two fixture builds without keeping extra trees on disk. The archive option
checks each compressed input against a pinned digest before extraction.
Use a temporary volume with at least 2 GiB available. The private tree
is discarded on return, including failed checks. No model access is needed.

```bash
set -euo pipefail
tool=tools/qualification/qwen-mtp-confidence/c1_attention.py
v=../eco-p00-roadmap/docs/development/validation
TMPDIR=/tmp python3 -B "$tool" --archives ../../evidence/archives-20261215 \
    --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" |
    cmp - "$v/g01-halo-c1-softmax-2026-12-12.json"
```

For retained unpacked trees with the original sibling layout, use the
same reader directly.

```sh
tool=tools/qualification/qwen-mtp-confidence/c1_attention.py
doc=docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md
scope=evidence/g01-unified-c1-softmax-model2k-20261212-r1
python3 -B "$tool" "$scope" --check-table "$doc" |
    cmp - docs/development/validation/g01-halo-c1-softmax-2026-12-12.json
python3 -B -m unittest discover -s tools/qualification/qwen-mtp-confidence
```

The report verifies each plan, its commands, released inventory, model
metadata and exact input IDs. Historical rates include both the pooled
rate and the median of individual rates. Keep changed token IDs visible
across builds. The oracle for the isolated prefill change is the integrated
build, with the same model and 128 IDs per request. Each matched pair must
also agree on draft, accept and decode call counts.

The HIP fixtures in the two local `g01-unified-c1-*-build-20261212-r1`
directories cover three input distributions and a one-bit negative
control before four ABBA cycles. The first variant branches on a wave
vote for nonzero probabilities. The second keeps the value path unchanged.
It replaces the XOR shuffles in the lane maximum and denominator with
`xor_lane` (offsets 16, 8, 4, 2, 1) and `warp_reduce_sum<32>`
from `q8_native_math.hpp`. The inter-wave reduction order and F32 query
stay fixed. Use the fixture hashes and ISA receipts for those exact
variants. The private model overlay in `$scope/source` only switches the
score-prefetch kernel via `LIE_DIAG_F32_SOFTMAX_DPP`. Its build receipt
and all four overlay files must agree with the sealed plan. This switch
is confined to the experiment.

For the throughput screen, each Q2 group follows ABBA, each Q4 group
BAAB, with two groups per model. Keep the four pairs in acquisition
order, including the first process for each model. Check the worst
TG pair separately. Four TG1 traces verify the 12 attention launches
per prompt and the ordered geometry of all other prefill kernels.
Never combine profiled durations with unprofiled token rates.

### Reversed order and PLE timings

Use the same archive layout as the C1 replay. These checks cover one
additional unprofiled comparison with separate TG1 traces and one
instrumented experiment. Keep these populations separate.

```sh
q=tools/qualification/qwen-mtp-confidence
v=docs/development/validation
z=$v/G01-RETAINED-BASELINES-2026-12-10.md
python3 -B "$q/c1_order.py" evidence/g01-unified-c1-softmax-order-20261212-r1 \
    --check-table "$z" | cmp - "$v/g01-halo-c1-order-2026-12-12.json"
python3 -B "$q/c1_ple.py" evidence/g01-unified-c1-softmax-ple-20261212-r1 \
    --check-table "$z" | cmp - "$v/g01-halo-c1-ple-2026-12-12.json"
```

The timing checker compares all 21 commands, arguments and overrides
after substituting the stage path. Q4 runs first in ABBA order followed
by Q2 in BAAB order. Each model switches the initial arm relative to
the preceding measurement. The worst TG pair remains binding. Order
the rocprofv3 records by device start time before comparing dispatch
positions. Require a single agent, queue and stream during the prefill
and increasing dispatch IDs in that order. Keep the 12 attention
positions in the comparison alongside all other launch shapes.

The diagnostic reuses the same GPU image. Its local build receipt is
under `evidence/g01-unified-c1-softmax-observer-build-20261212-r1/`.
The host link wraps the row reader with `row-residency-probe.c` and
`row-dependency-probe.c` and records scheduler events through
`seed_peers/intervals.c`. In the private copy of the dependency probe,
only the stage completion event threshold changes from 512 rows to one.
The residency probe still covers the large request only. Run with
`--diagnostics`, `G01_COHORT_POLICY=inherited` and one
`LIE_DIAG_ROW_SERVICE_EVENTS` file per process. Verify the call count,
ordered lifecycle, emitted tokens and wall time outside decode service.
Missing small-copy witnesses leave the corresponding wait unknown.
Page masks are observations at the read boundary. The earlier backing
experiment supplies a separate control for first-use effects.

### Integrated C1 Q2 softmax and three controls

Replay the sealed C1 comparison in the unified tree. The untracked local
build receipt, both earlier comparisons, PLE probe and sibling Halo AR
plan are required. The report retains individual rates in the
[portable results](../../../docs/development/validation/g01-halo-c1-q2-dpp-2026-12-12.json).

```sh
q=tools/qualification/qwen-mtp-confidence
v=docs/development/validation
z=$v/G01-RETAINED-BASELINES-2026-12-10.md
python3 -B "$q/c1_integrated.py" evidence/g01-unified-c1-q2-dpp-model2k-20261212-r1 \
    --check-table "$z" | cmp - "$v/g01-halo-c1-q2-dpp-2026-12-12.json"
python3 -B -m unittest discover -s "$q" -p test_c1_integrated.py
```

At source `592bcad5d`, B uses the unmodified environment. A disables
`LIE_DIAG_F32_SOFTMAX_DPP` for Q2 MTP and requests it on the three
ineligible controls. The latter must keep the original Q4 MTP score
prefetch or the dense AR kernel. Keep the two Q2 MTP orders, all first
uses and the three controls. Compare all timed outputs and speculation
counts with the pinned references. Reconcile separate TG1 traces by
dispatch order, geometry and kernel identity. The performance gates
apply to the unprofiled TG128 pairs and the Q2 MTP attention duration
in its own trace. A failed gate is a valid result of a successful
replay. Inspect `passed` per case and for the combined decision.

### Q4 MTP first request and repeats

Keep the inputs for the first-block check below, the sealed
`evidence/g01-q4-mtp-quad-repeat-20261217-r1/remote/` inventory and
the adjacent offline review and storage receipts. Run from the unified
checkout with the canonical roadmap worktree beside it.

```bash
set -eo pipefail
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
python3 -B "$q/c1_q4_mtp_repeat.py" evidence \
  --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" | cmp - "$v/g01-halo-q4-mtp-repeat-2026-12-17.json"
python3 -B -m unittest discover -s "$q" -p 'test_*.py'
```

The original review compared a filtered set of variable names to the
full preflight masks and failed before scoring. Preserve that exit 1.
The offline check pins the exact one-line correction and all command
environments. A successful replay can reproduce a rejected candidate.
Check `passes` in the output and in each group.

One process contributes one first rate and one median of three repeats
per metric. Use the four paired changes within each group. The core
suite measures prepared PP and TG with prefix retention off. Process
read bounds and GPU polls describe activity within the recorded timing
brackets. They cannot isolate blocking time or establish a cause.

### Q4 MTP first block at release capacity

Replay the December 17 comparison from the unified checkout. The
evidence root must retain `g01-q4-mtp-quad-first2k-20261217-r1`, the
December 13 `g01-unified-long-quad-first2k-20261213-r1` control and the
December 16 `g01-q2-sparse-dpp-auto-walk8k-20261216-r1` source image.
The latter supplied the identical executable for both Q4 arms.

```sh
q=tools/qualification/qwen-mtp-confidence
val=../eco-p00-roadmap/docs/development/validation
python3 -B -m unittest discover -s "$q" -p test_c1_q4_mtp_quad.py
python3 -B "$q/c1_q4_mtp_quad.py" evidence --table
set -o pipefail
python3 -B "$q/c1_q4_mtp_quad.py" evidence \
  --check-table "$val/G01-RETAINED-BASELINES-2026-12-10.md" |
  cmp - "$val/g01-halo-q4-mtp-quad-2026-12-17.json"
```

The first request in each process uses the corpus walk with no restored
tokens. Only arm B sets `LIE_DIAG_F32_LONG_QUAD=1`. Record PP/TG outside
the profiler. Use the TG1 captures to check dispatch identity. Replay
also verifies the stage inventory against the read-only post-release
count. It leaves the host and the campaign registry untouched.

For these serial C1 jobs the supervisor starts before the load timer.
The bench publishes the input record after job completion. Let E be
the load-to-ready duration, P and T the checkpoint PP and TG durations.
Bound completion above by the earlier of the first observed publication
and process exit, allowing for rounding and excluding the pre-launch
residency scan. Call this limit L. All unassigned time S = L − E − P − T
could precede or follow a phase. The guaranteed windows therefore run
from E + S to E + P and from E + P + S to E + P + T. Each counter read
lies between the previous timestamp and the end of the current sampled
millisecond. Use differences only between two or more fully enclosed
samples. Missing coverage remains unknown. These lower bounds include
all process reads charged to storage. They cannot establish a PLE wait.

### C1 four-head F32 score reduction

At `0ac672d25`, run A with `LIE_DIAG_F32_SCORE_SCATTER=0` and B
with the variable absent. These settings describe the tested revision.
Check the retained decision before using a later build. Neither mode
changes the softmax, the order of the value updates or the KV format.
The MTP control reads the next key early. The AR control reads the
current key. Each candidate retains its own load order.

The stand-alone [HIP regression fixture](c1_scores.hip) includes the
production kernels. For a fresh build use the HIP compiler recorded
in the configured gfx1151 provider tree. The following example reads
the trusted Unix Makefiles configuration from that build. It compiles
two temporary executables with GPU visibility masked and inspects
only their identities. Preserve the compiler arguments, output hashes
and individual device symbol hashes for a new comparison.

```sh
export HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1
provider=build/g01-unified-c1-scatter-native-prov-r1
out=$(mktemp -d)
python3 -B - "$provider" "$out" <<'PY'
import os, shlex, subprocess, sys
from pathlib import Path
provider, out = map(Path, sys.argv[1:])
compile_file, = provider.glob("CMakeFiles/*/CMakeHIPCompiler.cmake")
compiler, = (line.split('"')[1] for line in compile_file.read_text().splitlines()
             if line.startswith("set(CMAKE_HIP_COMPILER "))
flags = provider / "src/models/qwen38_flash_next/CMakeFiles/gufo_qwen38_flash_next.dir/flags.make"
args = []
for key in ("HIP_DEFINES", "HIP_INCLUDES", "HIP_FLAGS"):
    row, = (s for s in flags.read_text().splitlines() if s.startswith(key + " = "))
    args.extend(shlex.split(row.split(" = ", 1)[1]))
sdk, = (Path(s.split("=", 1)[1]) for s in args if s.startswith("--rocm-path="))
for mode in ("ar", "mtp"):
    target = out / mode
    subprocess.run([compiler, "-DLIE_QWEN_F32_HEAD_PAIR_ENABLED=1", *args, "-x", "hip",
                    "-DLIE_QWEN_ATTENTION_ORDERED_DENSE_GFX1151=1", "-Ikernels/hip/qwen_flash",
                    f"-DSCORE_TEST_AR={int(mode == 'ar')}",
                    "tools/qualification/qwen-mtp-confidence/c1_scores.hip",
                    f"-L{sdk}/lib", "-lamdhip64", "-lstdc++", f"-Wl,-rpath-link,{sdk}/lib",
                    "-o", target], check=True)
    subprocess.run([target, "--build-info"], check=True,
                   env={**os.environ, "LD_LIBRARY_PATH": str(sdk / "lib")})
PY
```

Running either binary without arguments submits GPU work. Follow
[coordination](../../../docs/COORDINATION.md) first. Compare every
finite F32 word across three patterns and require detection of a
one-bit error before timing four ABBA groups. A generator supplied
the original private fixtures. The versioned fixture uses the same
inputs and emitted the same four per-symbol code hashes in a masked
build. Only the original fixtures have recorded GPU timings.

Replay the closed windows from the unified tree using local evidence.
The model run has four pairs per model and mode, retaining first uses,
with separate TG1 traces. Validate total dispatch order and geometry,
input and output IDs, draft counts, historical device code and single
variable overrides. Preserve failures per case even if the others pass.

```sh
q=tools/qualification/qwen-mtp-confidence
v=docs/development/validation
d=evidence/g01-unified-c1-scatter-native-20261212-r1
python3 -B "$q/c1_scatter.py" "$d" --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" |
    cmp - "$v/g01-halo-c1-scatter-2026-12-12.json"
python3 -B -m unittest discover -s "$q" -p 'test_c1*.py'
```

### Q2 direct HC output for the two packed SSM readers

Use these commands from the unified qualification tree with the local
archives present. They read collected data and do not start a GPU job.

```sh
set -eo pipefail
q=tools/qualification/qwen-mtp-confidence
v=docs/development/validation
base=evidence/g01-unified-ssm-q2
python3 -B "$q/c1_ssm.py" evidence/g01-unified-c1-scatter-native-20261212-r1 |
    cmp - "$base-build-20261213-r1/attribution.json"
python3 -B "$q/c1_ssm_model.py" "$base-native-20261213-r2" \
    --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" |
    cmp - "$v/g01-halo-c1-ssm-2026-12-13.json"
python3 -B -m unittest discover -s "$q" -p 'test_c1*.py'
```

The first command separates the two early groups and the 34 deferred
groups on the previous Q2 and Q4 paths. The second verifies release
identities, synthetic bounds and paired timings, the selected function
bytes, physical model inputs, all emitted IDs and draft counters. It
compares both Q2 arms within each mode. Keep the adjacent R1 and R2
directories together. R1 failed independent review because both arms
selected the fixed readers. The replay verifies its failure and release
separately. Only R2 contributes to the comparison. The control explicitly sets
`LIE_DIAG_QWEN_Q2_SSM_PANEL=0` on the measured build. In each deferred
group only the mixer and the two readers may change. The convolution
boundary remains inside the cost. The separate one-token profiles
establish dispatch and device time. Only unprofiled TG128 runs supply
PP and TG rates. A held result remains a valid experiment and does
not qualify that mode for promotion.

### First-block GDN cost on original Q2 and Q4

Use the native, packed-reader and release profiles to distinguish the GDN
selection from the upstream change to the SSM input. The first 2,048 tokens
contain 36 recurrent layers. For each layer, count only the GDN update and
its immediately following output projection. Other generic GEMMs are outside
that cost. Reject any unaccounted GDN operation. Verify the three experiment
reports and the original dispatch order before reading kernel durations.

Run from the unified qualification worktree with the verified receipts present.

```sh
set -eo pipefail
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
python3 -B -m unittest discover -s "$q" -p test_c1_gdn_costs.py
python3 -B "$q/c1_gdn_costs.py" evidence \
    --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" |
    cmp - "$v/g01-halo-gdn-costs-2026-12-13.json"
```

The eight one-token profiles establish selection and cost. Native Q2 uses
five calls per layer even with the packed SSM input. Native Q4 and the Q2
release recipe both use two. The release environment already requests fused
GDN. Testing a new native default requires its own same-model control with
matching context allocation and unprofiled timings.

### Automatic Q2 first-block dispatch at release allocation

The December 16 comparison loads the original Q2 GGUF on gfx1151. Arm A
uses `059984a8a` and arm B uses `4df7fe6a3`. Both retain the December 13
release environment. Neither sets the two long-allocation overrides. The
test compares automatic selection against the earlier control and checks
both arms against the corresponding December 13 launch sequences.

The benchmark runs C1, four 2,048-token increments, 262,273 allocated
positions, YaRN2, 128 generated tokens and no warmup. Each pair starts in
fresh processes. The four additional TG1 profiles qualify the kernel
sequence only. Capture and restore sit outside the PP/TG intervals. The
controls for AR and MTP have different histories and must be paired within
each mode. The two historical columns come from the pinned release CSV.
Only the current pairs enter the timing decision.

Run the offline replay in this worktree with the sealed inventories present.
The report includes the result under `passed`. The process can exit zero
for an intact comparison that failed a timing criterion.

```bash
set -euo pipefail
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
out=$(mktemp -d)
python3 -B -m unittest discover -s "$q" -p 'test_*.py'
python3 -B "$q/c1_ssm_auto.py" evidence \
    --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" \
    --stages "$out/stages.csv" > "$out/report.json"
cmp "$out/report.json" "$v/g01-halo-ssm-auto-2026-12-16.json"
cmp "$out/stages.csv" "$v/g01-halo-ssm-auto-2026-12-16-stages.csv"
```

### Native Q2 GDN and output projection

The December 16 R4 experiment changes only
`LIE_DIAG_QWEN_GDN_SSM_PANEL16=1` on B at 4,096 positions. Use the
archived plans and receipts from the unified checkout for offline replay.

```sh
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
for part in native native_quality; do
  python3 -B "$q/c1_gdn_$part.py" evidence \
    --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" |
    cmp - "$v/g01-halo-gdn-$(echo "$part" | tr _ -)-2026-12-16.json" || exit 1
done
```

The timing check verifies physical IDs, proposal counts and four pairs
per mode. Separate one-token traces must replace all 36 GDN and Q8
projection chains and preserve the order, geometry and names of all other
prefill launches. The HTTP replay grades three tasks per arm and mode,
including the typed call arguments without executing the tool. A later
build must show the same dispatch without the override to qualify the
automatic route. Keep the 262,273-position comparison below separate.

For the `261df4eb9` confirmation, A instead sets
`LIE_DIAG_QWEN_GDN_SSM_PANEL16=0` and B has no overrides. Compare the
complete prefill launch sequences against the two earlier traces in each
mode. Check both HTTP arms against their original results, including the
decoded lengths and draft counters. Replay the two released plans with

```sh
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
table="$v/G01-RETAINED-BASELINES-2026-12-10.md"
python3 -B "$q/c1_gdn_auto.py" evidence --check-table "$table" |
  cmp - "$v/g01-halo-gdn-auto-2026-12-16.json"
python3 -B "$q/c1_gdn_auto.py" evidence --quality --check-table "$table" |
  cmp - "$v/g01-halo-gdn-auto-quality-2026-12-16.json"
```

### Checking HTTP answers on the automatic build

Replay the original Q2 GGUF on the same release allocation. Each of six
temporary loopback servers handled the same three requests in order.
Exact recall used 3,051 prompt tokens, structured arithmetic 3,062 and
typed function selection 3,369. Each request used two prefill calls with
no cached tokens, thinking off, greedy sampling and a 96-token output cap.
The scorer checks the tool name and typed arguments without executing it.

| Arm in each mode | December 13 build | December 16 build |
| --- | --- | --- |
| base | Previous defaults | Disable long SSM and four-head attention |
| control | Force long SSM | Disable four-head attention only |
| quad | Force both | Use the new defaults |

The selectors are `LIE_DIAG_QWEN_Q2_SSM_LONG_PANEL` and
`LIE_DIAG_F32_LONG_QUAD`. The verifier checks the original driver, grader,
plan, recorded environment and both binary identities. It compares each
case once across builds, ignoring only ephemeral call IDs in the visible
tool results. It also checks the stop reason and the counts for output,
drafts, accepted tokens and decode calls. The command exits nonzero on
any failed task or mismatch. Keep these records separate from timing.

```bash
set -euo pipefail
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
out=$(mktemp -d)
python3 -B "$q/c1_ssm_auto_quality.py" evidence \
    --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" > "$out/quality.json"
cmp "$out/quality.json" "$v/g01-halo-ssm-auto-quality-2026-12-16.json"
```

## Q2 C8 positions and recurrent rollback

From the qualification worktree, replay the retained windows without a GPU.

```sh
q=tools/qualification/qwen-mtp-confidence
python3 -B -m unittest discover -s "$q"
python3 -B "$q/c8_positions.py" evidence
python3 -B "$q/c8_gdn.py" evidence
```

The position report joins the December 12 Q2 traces by input, output,
full-group order, width and rejection count. It keeps timings separate
for the two source revisions. The host trace prices all eight-user
verifications against AR at the observed number of emitted tokens.
The device trace covers 16 groups after four skipped groups per arm.
Kernel times must partition the observed device union. Unclassified
symbols, unexpected copies and missing restores fail the replay.

The [fixture](gdn_pair/fixture.cpp) runs synthetic data only. It writes the
first position's GDN state in place and retains the second position as
an update. On acceptance the next pair consumes it before the first
iteration. On rejection the stored first position is ready. Two disjoint
banks prevent a writer from overwriting an input still being read. The
last accepted update is materialized inside the timed interval. The
[generator](gdn_pair/compose.py) checks the source hash before reusing
the existing recurrence and rollback formulas. See the [Gufo license](../../../third_party/gufo/LICENSE).
The device entry has no production registration.

Retain both `g01-unified-gdn-pair{,-build}-20261213-r1` evidence directories.
The replay verifies the source manifest, generated include, control
device symbol hashes, pinned reviewer, four warmups, six ABBA blocks,
final states and release. A new measurement needs its own coordinated
window. The observed 308.864 to 154.932 ms medians cover a 16-step GDN
chain including final materialization. Model scheduling, other layers,
cache exports and quality still require independent checks.

### Guarded provider trial

`LIE_DIAG_QWEN_GDN_PAIR=1` opts into the Halo Q2 eight-user, two-position
greedy verification experiment. Only a complete eligible group can issue
the paired recurrence. An outstanding update lives in rollback row zero
until the next pair or explicit materialization. A mixed group, a serial
tail, a provider snapshot or LIE cache export requires canonical state.
Rejection keeps the first position and still restores convolution and PLE.
Session reset drains work before discarding scratch. A partial application
failure invalidates the update to prevent duplicate application.

Run the CTest cases `qwen-gdn-pair-lifetime`, `qwen-gdn-rollback-views`,
`qwen-recurrent-original-launches` and `qwen-f32-prefill-source-contract`
before a new device comparison. The first is a scalar ownership test. The
original synthetic replay reads the immutable recurrence from
`d98062ae6` and verifies it against the frozen manifest. For a provider
comparison verify the linked device code independently. Enable
`LIE_DIAG_QWEN_BATCH_WITNESS=1` only in a separate diagnostic to count
`LIE_QWEN_GDN_PAIR` dispatches. Both diagnostics default to off.

### Q2 C8 original-weight comparison

Replay the retained comparison from the qualification worktree.

```sh
q=tools/qualification/qwen-mtp-confidence
python3 -B -m unittest discover -s "$q"
python3 -B "$q/c8_gdn_model.py" evidence
```

Keep both `g01-unified-gdn-c8{,-build}-20261213-r1` directories, the
preceding fixture evidence and the sibling Halo serving worktree's
`g01-halo-q2-combined-c8-8k-20261211-r1` reference. The reader binds
the release chain to the build, physical prompt IDs and eight output
sequences. It checks draft and acceptance counts per user. Only the
separate witness can log activations. Each of the 76 full pairs must
match a 16-position verification. The final 15-position group follows
the ordinary path.

The AR control is a separate single observation. The two comparisons
pair MTP off/on and on/off for the **deferred update switch**. Both
arms use MTP. Report 65,536 tokens divided by prefill time, 1,024
emitted tokens divided by decode time and the whole sample duration
separately. A decode improvement in both orders qualifies this screen
only. Recheck prefill, quality and state handoff before any default change.

The reverse run adds three independent MTP controls before the BAAB
sequence, followed by one AR comparison. It reuses the same binary,
model, prompts and options. Preserve `g01-unified-gdn-c8-reverse-20261213-r1`
alongside the original evidence. Run the following from the qualification
worktree.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/c8_gdn_model.py evidence --reverse
```

For each timer, divide the largest of the first three control durations
by the smallest and subtract one. This defines the variation allowed for
that clock. Each decode pair must improve and the reduction in median
decode duration must exceed the control variation. Neither prefill nor
wall duration may regress beyond its own allowance. The reader checks
these criteria against the sealed review. It also checks that prefill
bucket totals and owner phase times reconcile, and that confirmed host
attention counters agree across all runs. Clock changes, device execution
and task quality require independent observations.

### Q2 HTTP handoff

The diagnostic links [observer.c](gdn_pair/observer.c) only into a
qualification server. The GNU linker wraps `lie_inference_run` and
`lie_qwen_gdn_pair_{begin,finish,flush}`. The server also uses the retained
scheduler witness. The original C8 image and this server have the same
HIP fat binary. Use ordinary executables for timing.

Each `G01_GDN` record contains an ordinal, monotonic nanoseconds,
operation, anonymous storage slot, previous pending and issued bank,
argument, resulting pending and issued bank, and success bit. The argument
is a layer count for begin/flush, kept positions for finish, or selected
width for decode. A decode summary has slot zero. Slot identity is local
to storage and can be recycled. The observer emits no client identifiers.

After checking the frozen inventory, [the replay](gdn_serving.py) joins
these records to lossless scheduler intervals, checks legal bank
transitions and counts distinct flushes in the first narrower decode.
It checks each request's original input and generated token IDs, including
the single stream before and after the cohort. The run has no KV retention.
An accepted bank last observed at retirement gives no evidence about later
cache export. The prior Q4 receipt uses the same inventory and token checks.

```sh
q=tools/qualification/qwen-mtp-confidence
python3 -B -m unittest discover -s "$q"
python3 -B "$q/gdn_serving.py" evidence/g01-unified-gdn-http-20261213-r1
python3 -B "$q/q4_serving.py" evidence/g01-unified-q4-serving-20261212-r1
```

### Mixed output and decode disconnect

The [client cases](gdn_pair/http_cases.py) run an initial C1 probe,
four distinct free-response tasks alongside four repetitive streams,
a drained boundary, seven peers and a disconnecting eighth client, then
the same C1 probe. The client duplicates its own socket before receiving
the HTTP headers because Python transfers ownership on `Connection: close`.
The separate loopback fixture verifies EOF after eight content events.

[Replay](gdn_mixed.py) checks the continuous clock and serial order
across the idle boundary. The observer tracks anonymous storage separately
per cohort because a new session may reuse an address. The mixed cohort
must exercise both kept lengths. The disconnect cohort must show eight
pending banks at shutdown and seven distinct successful flushes on
resumption. The offline check additionally places both client timestamps
inside the last wide dispatch and checks the per-row outcomes.
Only completed replies enter the physical ID and text comparison.

```sh
q=tools/qualification/qwen-mtp-confidence
python3 -B "$q/gdn_pair/test_http_close.py"
python3 -B "$q/gdn_serving.py" --mixed evidence/g01-unified-gdn-mixed-20261213-r2
```

### Q2 generated checkpoint export and RAM restore

The [HTTP case](gdn_pair/cache_cases.py) uses eight distinct short prompts
and caps each repetitive stream at 96 tokens. After every job retires, it
replays each complete assistant turn with a follow-up that requests 16
output tokens. The test fixes the history format with `preserve_thinking`
and disables thinking, live sessions and SSD. Two fresh controls use AR
and MTP. Two more processes use ordinary and deferred MTP with 3,072 MiB
of RAM retention, a 64-token minimum, a continued interval of 96, zero
cold maximum, trim and alignment, text lookup off and finish capture off.

[The verifier](gdn_cache.py) checks caller IDs, prompts, sampled tokens
and visible text in submission order. A RAM hit must match the generated
frontier from the same conversation, skip cold ownership and account for
every token in the suffix. Each deferred export must flush exactly once
inside its own capture interval after a two-token commit at width eight.
The eight storage identities must be distinct. The observer separately
counts flushes during decode. A later prompt capture alone cannot satisfy
the generation check.

Run from the unified qualification checkout with the released inventory.
The observer is specific to the LIE state transfer through the adapter.
This case does not exercise Gufo's separate native snapshot API.

```sh
q=tools/qualification/qwen-mtp-confidence
python3 -B -m unittest discover -s "$q"
python3 -B "$q/gdn_serving.py" --cache evidence/g01-unified-gdn-cache-20261213-r1
```

### Q2 generated checkpoint export and SSD restore

The SSD replay uses the same eight prompts and continuations as the
RAM test. Both live reuse and RAM retention are disabled. Each SSD
process uses its own empty temporary directory with a 3,072 MiB quota
and 1,024 MiB staging limit. Check eight completed writes before the
follow-ups, eight reads with the expected per-request SSD token counts,
and zero outstanding operations, errors, skipped writes or evictions.
The async store publishes `prefill_reused` after the upload. RAM uses
the owner's restore events. A suffix after verified reuse must run
without cold ownership in both cases.

The first window retains both cold controls. SSD readiness exceeded
the client's 100 s limit before any SSD request. The client stopped its
own server after the shutdown grace interval. The second window raises
only the readiness wait in the client to the previous SSD limit of 480 s.
It checks the output hashes of the two cold controls without rerunning
them. The offline replay also checks the release chain, original model
identity, instrumented server, failed startup, trace and scratch retirement.
This tests session turnover within one process per arm. Restart durability
and the independent native provider snapshot remain separate.

**Frozen review failed.** The expected eight simultaneous deferred
exports did not occur. During asynchronous writes other peers progressed.
The last producing batch for each exported row had width 8, 8, 7, 6, 5,
4, 3 and 2 in capture order. The separate diagnostic checks each job's
last two-token commit. Two captures flush a deferred bank. Seven flushes
occur during the seven-row decode. Neither those transitions nor the six
narrower captures count as additional deferred exports. The strict RAM
check still rejects this geometry.

Both SSD arms read 775 tokens and compute 585 across eight continuations.
All four arms give the same 896 output IDs and streamed text. Ordinary
MTP accepts 438/438 proposals on both controls and the deferred run
accepts 435/435. The latter has six more singleton outputs. The replay
checks each count against actual two-position advances. Its exit code
covers reproduction of these observations including review exit 1.
That fixture leaves the all-eight SSD gate open.

~~~sh
q=tools/qualification/qwen-mtp-confidence
r=evidence/g01-unified-gdn-ssd-20261213
python3 -B "$q/gdn_serving.py" --ssd "$r-r1" "$r-r2"
~~~

### Q2 SSD export at a common terminal batch

The two interval runs first reached eight rows at positions 76, 73, 69,
65, 61, 57, 53 and 49. The terminal fixture uses the same eight 47-token
requests in parse order. Cap their outputs at 49, 46, 42, 38, 34, 30, 26
and 22 tokens respectively. Ten further accepted pairs per row would
then end the cohort together. The driver waits only for each request
witness before submitting the next. The trace determines whether this
geometry actually occurred.

Enable finish capture with a 64-token minimum. Disable continued and
cold capture, live state and RAM retention. Both SSD arms must export
eight distinct frontiers after the **same** width-eight call, with
two committed tokens on every row and no intervening decode. Only the
experimental arm must flush eight distinct pending banks inside those
capture intervals. Verify a separate SSD read per continuation, with
27 new prompt tokens and 16 output tokens. Compare the complete prompt
and output IDs and streamed text with cold AR and MTP. This protocol
tests semantic continuity. The observer changes timing.

The December 13 run passes. In 11 full pair batches 88 updates commit,
80 chain to a later pair and eight flush on export. Both SSD arms
reuse 663 of 879 continuation tokens and prefill 216. Each records 24
writes. The first eight preserve the generated prefixes. The other
16 preserve the eight resumed prompts and their final outputs. All 415
output IDs and streamed text agree across the four arms. There is no
claim of a speedup or persistence across a GPU process restart.

~~~sh
q=tools/qualification/qwen-mtp-confidence
python3 -B -m unittest discover -s "$q"
python3 -B "$q/gdn_serving.py" --ssd-finish evidence/g01-unified-gdn-ssd-cohort-20261213-r1
~~~

## Matched Q2 AR and MTP with eight serial prompts

The comparison uses the preceding serial test's two executables. The
timed one has no capture wrappers. A is AR, M is ordinary greedy MTP and
B is MTP with Panel16 and deferred HC enabled for eligible target prompt
chunks. To reproduce B, set `LIE_DIAG_QWEN_Q2_MTP_C8_PANEL16=1` and
`LIE_DIAG_QWEN_Q2_MTP_C8_HC=1` on the optimized gfx1151 build at
16,384 positions and eight slots, with shared target prefill enabled.
Use zero for both switches in M. The input corpus is the same in A, M
and B. These switches do not enable deferred GDN pairs or packed HC up
projection during verification. The CPU check compiles the corresponding
predicates from the pinned provider. Each selector combination gets its
own process because some selectors are read once. This checks eligibility
only. In particular a packed HC call requires more than eight target
positions, whereas a deferred GDN pair requires eight eligible sessions
with two positions each.

The three probes compare eight cold prompts per mode. Each trace starts
with eight admissions. The replay pairs the grant with the same user's
four host returns, the final state, the release and the next decode.
It checks each reservation, token advance and input position. The
frontiers use role and layer as keys because the predictor adds sections
to the layout. The scalar in the AR layout is zero. Lazy MTP sets the
predictor cursor to 8,191, with four zero-filled layer 48 histories.
Both MTP probes must agree on every section. A matching frontier checks
this prompt and does not qualify different inputs or restored state.

The 18 timed starts cover each permutation once. Keep all six
observations in each mode. The phase rates use 65,536 processed input
tokens and 1,024 delivered output tokens per cohort. Pool equal work by
summing nanoseconds before dividing. Each batch counts once in the
executor cost. Break-even divides AR service time by the number of MTP
calls at equal output length. Per-user gaps include service for peers.
Summing gaps can count the same pause many times. Use the wall clock
for whole-cohort throughput.

From the unified worktree with the retained December 16–17 evidence,
including `g01-q2-c8-mode-serial-20261217-r1` and the controls below,
replay locally without adding a GPU window.

```sh
q=tools/qualification/qwen-mtp-confidence
provider=.deps/gufo-state-access-g01-q4-key-auto-prov-r1
python3 -B "$q/c8_phase_routes.py" "$provider" --sanitize
python3 -B -m unittest discover -s "$q" -p 'test_c8_serial*.py'
doc=../eco-p00-roadmap/docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md
python3 -B "$q/c8_serial_compare.py" evidence --table --check-table "$doc"
```

### Long task inputs for the next Q2 check

The earlier packed HC HTTP test used 4K capacity and 512-token chunks.
Even with the switches set it could not qualify the two C8 prefill
selectors. Use a distinct fixture for task checks at 16K capacity.
Start from the 16 archived short prompts. Reproduce their exact IDs
using the original template before constructing longer inputs. Prefix
the first user turn with unrelated, deterministic numbered records.
For each task the direct and corrected prompts have identical first
three chunks, then differ within the fourth. The corrected turn keeps
the original fixed acknowledgement. These are separate task variants.
Keep the original scores separate.

The optional native replay builds a temporary metadata fixture from
the pinned 12 MiB GGUF prefix with a single stub tensor. It runs only
the C17 tokenizer against the trusted rendered text and compares every
ID with the independent ASCII BPE result. Neither encoder runs the model.

```sh
q=tools/qualification/qwen-mtp-confidence
build=build/g01-q2-gdn-normal
cmake --build "$build" --target test-qwen-gguf-tokenizer
"$build/test-qwen-gguf-tokenizer"
python3 -B "$q/c8_serial_quality_inputs.py" evidence --check-native "$build"
```

Use the corresponding sanitizer build with `--sanitize`. The inputs
require `g01-q2-sparse-dpp-auto-quality-20261216-r1/q2-prefix.bin`
and the `g01-q2-hc-mixed-quality-20261217-r3/remote` request witnesses.
With an explicit `--output` pointing to a new directory, the generator
also writes two JSON arrays of 65,536 tokens each. Expected SHA256

* `direct.json` — `2f8f3b8ef9bc8fd528e0b3f5f009574fcab5526a74b5d89dbbfb3236b350bc66`
* `corrected.json` — `5e6d4bc43894781fa159c3e6f75f78abaf002bed5c773f6cabdabea0f221db54`

For a future coordinated comparison keep eight users, 8,192 physical
tokens per user and stride 8,192, chunk 2,048, native RoPE, thinking
off, greedy output capped at 128 and ordinary stopping. Compare the
same eight answers per group in AR, ordinary MTP and prefill-only MTP
with the independent `gdn_quality.oracle()` and `score()` checks.
Report all errors and terminal IDs. Run cold comparisons before testing
reuse. For a suffix test confirm an actual compatible 6,144-token hit
and report recomputation separately. Common text alone proves no hit.

## Eight serial Q2 prompts on December 17

The direct core uses the default multi-user scheduler. Eight users each
have a different 8,192-token input, four chunks, 128 generated tokens and
16,384 positions. No KV reuse. The four selector masks follow the same
order as the December 16 FAIR comparison. Record the first control even
if it looks unusual. Use the two controls in this window for deltas.

The CPU fixture extracts selection conditions from the measured provider.
It checks the two independent switches at widths 1, 2, 7 and 8. At width
eight and 16K capacity, AR already admits both paths for the first four
full chunks. The two MTP switches act on eligible prompt work. The
fixture rejects the MTP choices outside prefill and in verification or
correction. Shape eligibility alone cannot establish device execution.

The separate probe drains the scheduler trace, counts host calls at
each provider return and hashes all typed sections and logits before
the first decode. It links wrappers only into the diagnostic executable.
The timing executable contains no wrappers. The replay checks each cold
interval from acquisition through release, all seven gaps, batch width,
token positions, reservations, per-user outputs and speculation counts.
The two probes contribute no times to the table.

```sh
q=tools/qualification/qwen-mtp-confidence
provider=.deps/gufo-state-access-g01-q4-key-auto-prov-r1
python3 -B "$q/c8_prefill_gates.py" "$provider" --serial --sanitize
python3 -B -m unittest discover -s "$q" -p test_c8_serial.py
doc=../eco-p00-roadmap/docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md
python3 -B "$q/c8_serial_result.py" evidence --table --check-table "$doc"
```

The replay requires the retained private directories
`g01-q2-c8-serial-20261217-r1` and the December 16 factorial controls.
Inspect the individual PP and TG pairs before interpreting the pooled
rates. A selection that clears the original screen needs independent
task and restore checks before changing a default.

## Uneven C8 answers and the last AR row

The [client](gdn_pair/quality_cases.py) issues eight different questions
concurrently. A second cohort repeats the initial questions with a fixed
assistant acknowledgement and a user correction. This isolates the revised
instruction from differences in earlier generated answers. It does not test
live history reuse. The server uses cold-exclusive scheduling, context 4096,
chunk 512, temperature zero, 128 output tokens maximum, thinking off, no
live or RAM retention, and eight slots. No model output is executed.

The [scorer](gdn_quality.py) independently derives all 16 arrays and checks
element type, order and value. Truncation, invalid syntax, extra prose and
wrong values count as failures. Tests also compare the derived key with
hand-written answers. Token equality includes the terminal token and finish
reason. Equal wrong answers are still wrong. Record differences across AR
and MTP separately from the effect of enabling deferred GDN. Q4 is the
negative control for the Q2-specific switch. The server logs batch widths
and physical IDs, so these runs cannot establish throughput.

The first Q2 AR control stopped on an uneven tail. The second linked a
host-only wrapper around `lie_qwen_matrix_observer_record` and logged the
first transition into the failed state after returning from the real
observer. Both controls retained eight request records, six normal stops
and two backend failures. Compare only the available prefix of an interrupted
output. Never include these controls in task scores. The host regression in
`tests/test_qwen_matrix.c` also verifies the return to a wider batch, while
`tests/qwen_attention_recipe.cmake` checks the selected provider source.

On the clean `36c51ff1f` server both AR cohorts reached eight rows,
drained to one and refilled between groups. All comparable pre-repair
prefixes match. The six successful processes use the same physical input
(584 + 914 tokens). Every stream ends in a normal stop.

| Model | Direct | Corrected | Output IDs per arm | Accepted / drafted, MTP | Accepted / drafted, switch on | Deferred calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q2 | 8/8 | 4/8 | 537 | 257/277 | 256/277 | 17 |
| Q4 | 8/8 | 5/8 | 540 | 252/272 | 252/270 | 0 |

Within each model, the three output sequences, finish reasons and streamed
texts agree by task. Both models missed corrections to filtering, last
occurrence and ranking. Q2 also misplaced a negative integer during the
revised sort. None of these failures is unique to speculation. The small
sample and varying batch membership limit the conclusion. Keep deferred
GDN opt-in. Replay locally without model weights or network access.

```sh
q=tools/qualification/qwen-mtp-confidence
r=evidence/g01-unified-gdn-quality-20261213
python3 -B -m unittest discover -s "$q"
python3 -B "$q/gdn_quality_report.py" "$r-r1" "$r-r2" "$r-r3"
```

### Retained December 5 server

The [offline comparison](gdn_baseline.py) verifies the two release bench
plans and hashes the entire HIP image in each executable. The retained
server matches the later December 5 client inventory and both bench images.
Its host hash differs from the original server entry in the release plans.
The older executable lacks scheduler selection and policy telemetry.
Keep its default distinct from the repaired server's explicit FAIR policy.

In the first run the old Q2 AR server reaches eight rows and then a
singleton. The worker exits with a matrix catalog mismatch. Six replies
finish normally and two fail. All 262 emitted IDs match their respective
prefixes in historical C1 and repaired FAIR C8. Exclude that incomplete
cohort from task scores. The original process has no first-mismatch trace.

The next run uses the same fixed turns, with one active slot and one
client for serial AR. Each MTP arm uses eight clients and reaches a
16-position verification batch. The two additional FAIR AR arms exercise
the eight-to-one transition. Every completed arm uses 584 direct and
914 correction prompt tokens. No answer or output ID changes within
each format, including the comparison to repaired cold-exclusive C8.

| Model | Direct | Correction | Accepted / drafted, old MTP | Accepted / drafted, FAIR MTP |
| --- | ---: | ---: | ---: | ---: |
| Q2 | 8/8 | 4/8 | 257/277 | 257/276 |
| Q4 | 8/8 | 5/8 | 252/270 | 252/270 |

This bounds the attribution of the errors to before the repair. A shared
failure could still originate in the model or a shared runtime component.
The number of wide batches varies with arrivals. Do not compare timings
from this diagnostic or treat the old default as observed policy.

Run from the unified checkout with the sibling December 5 evidence tree.

```sh
q=tools/qualification/qwen-mtp-confidence
r=evidence/g01-unified-alpha-c8-quality-20261213
python3 -B "$q/gdn_baseline.py" ../q4-deepseek41-integration/evidence \
  evidence/g01-unified-gdn-quality-20261213-r3 "$r-r1" "$r-r2"
```

### Independent check of the C8 correction prompts

Use the first 12 MiB of each original GGUF, identified by the released
plan. The Q4 prefix from the Spark snapshot has the exact Halo header hash.
The replay uses local Jinja2 and Python BPE over the ASCII fixture only.
It checks each request against the sealed messages and generation settings,
renders the embedded template with thinking disabled and preserved history,
then compares the token sequence with the physical input. Removing preserved
history must change each corrected prompt. Generated IDs must decode to
the concatenated content frames.

All 96 inputs (8,988 IDs) and outputs (3,231 IDs) match. All 48 history
controls differ as expected. Template, vocabulary and merge hashes match
between Q2 and Q4. The value errors remain. This excludes a dropped
correction or a rendering mismatch on this fixture. It gives no result
for tool calls, media, non-ASCII input, or live multi-turn KV reuse.

~~~sh
q=tools/qualification/qwen-mtp-confidence
python3 -B "$q/gdn_template.py" evidence/g01-unified-gdn-quality-20261213-r3 \
  evidence/g01-unified-template-20261213-r1/header-q2.bin \
  ../g01-spark-serving/evidence/g01-spark-q4-core-snapshot64k-20261211-r1/header-prefix.bin
~~~

## December 18 serial C8 audit

Run from the unified qualification worktree alongside the roadmap
checkout. The offline reader pins the original release, separate
December 12 and 16 walks, December 17 native controls and physical
C8 trials. It verifies the timed streams, prompt ordering in
dedicated probes and independent release records. No GPU is needed.
The Q4 C8 source is `e689239b5` to match the measured Q2 executable.
Keep the explicit FAIR control separate from the cold-exclusive
cohorts. Only the latter should show eight whole prompt turns.

~~~sh
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
python3 -B "$q/halo_release_audit.py" evidence --table
python3 -B "$q/halo_release_audit.py" evidence --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" | cmp - "$v/g01-halo-release-audit-2026-12-18.json"
PYTHONPATH="$q:tools/qualification" python3 -B -m unittest test_halo_release_audit test_c8_serial test_c8_serial_compare test_c8_serial_decode
~~~

## December 18 Q2 route check from 14K through 32K

Use the private `g01-q2-32k-route-20261218-r1` receipts alongside
the previous 12K selection and timing evidence. The reader checks
the released plan, the original and modified host objects, device
images, mode switches, all sixteen incremental prompt calls per arm,
committed IDs and counts. Starting at 8K it checks typed checkpoint
and logits hashes at every step. Compare MTP state only within MTP.
These probes cannot establish throughput or C8 behavior.

~~~sh
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
python3 -B "$q/c1_q2_routes32.py" evidence | cmp - "$v/g01-halo-q2-boundary-32k-2026-12-18.json"
PYTHONPATH="$q:tools/qualification" python3 -B -m unittest test_c1_q2_routes32 test_c1_q2_auto_time test_c1_q2_boundary
~~~

For C8 use the separate serial audit above. Exercise all eight
users with cold, mixed and restored prefixes in each configured
CPU build, including the sanitizer build. The fixture checks that
one prompt owns all its chunks across asynchronous waits. Only a
cold prompt excludes decode. A complete hit has no prefill.

~~~sh
ctest --test-dir "$build" -R '^expert-stream-core-region-lifetimes$' --repeat until-fail:5 --no-tests=error --output-on-failure
~~~

## Paired timing after the 32K route check

The private Q2 C1 MTP trial changes two prefill decisions together
for full blocks ending at 14K through 32K. The first six blocks are
an unchanged control. The reader binds all eight uninstrumented walks
to the corresponding instrumented commands and original release IDs.
It retains raw phase clocks in acquisition order. Compare per-walk
rates over equal work before taking medians. A single frontier cannot
promote the whole path. The PP gate includes order, pair wins, control
spread and early variation. TG has a separate regression limit.

~~~sh
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
python3 -B "$q/c1_q2_timing32.py" evidence --table
python3 -B "$q/c1_q2_timing32.py" evidence | cmp - "$v/g01-halo-q2-boundary-time32-2026-12-18.json"
PYTHONPATH="$q:tools/qualification" python3 -B -m unittest test_c1_q2_timing32 test_c1_q2_routes32
~~~

### Recheck the integrated continuation policy

Use `LIE_DIAG_QWEN_Q2_MTP_32K=1` only for the Q2 C1 release profile.
Toggle the 12K parent options separately to test independent rollback.
For a CPU check of the actual adapter key construction, run
`python3 -B tools/qualification/qwen-mtp-confidence/q2_mtp_identity.py`
and repeat with `--sanitize`. Compare the [key versions](../../../docs/reference/STATE.md)
before reusing SSD entries. Verify GPU dispatch separately.

### Cold Q2 C1 at release capacity

The first 2,048 tokens in the release walk use 262,273 positions.
Keep the native 4,096-position comparison separate. The second
2K step controls for unrelated changes. Two AR clocks bracket
four MTP pairs. Wrapped probes are for call counts, state and
logits only. Retain the timing and output checks independently.

~~~sh
q=tools/qualification/qwen-mtp-confidence
v=../eco-p00-roadmap/docs/development/validation
python3 -B "$q/c1_q2_first_release.py" evidence --table
python3 -B "$q/c1_q2_first_release.py" evidence | cmp - "$v/g01-halo-q2-boundary-first-2026-12-18.json"
PYTHONPATH="$q:tools/qualification" python3 -B -m unittest test_c1_q2_first_release
~~~

In an integrated build, `LIE_DIAG_QWEN_Q2_MTP_FIRST_HC=1` selects
the release first-block trial with its own SSD marker. Record the
effective switches at model construction. Keep the 32K extension
off when measuring the isolated first block.

## Integrated first and late MTP prefill paths

From the qualification worktree, replay the original Q2 C1 run with
the 262,273-position allocation and 16 increments through 32K.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/c1_q2_split_state.py evidence
PYTHONPATH=tools/qualification/qwen-mtp-confidence:tools/qualification python3 -B -m unittest test_c1_q2_split_state
```

Check `verified` and the individual verdicts in `checks`. The AR control
sets both MTP switches. The four MTP arms cover the default, each
switch alone and their combination. Compare output IDs and counts to
each mode's history. Compare state hashes within MTP and logits across
all five arms at each boundary. Count host submissions separately from
GPU execution. The wrapped runs capture state and do not measure speed.
