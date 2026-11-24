<!-- SPDX-License-Identifier: MIT -->
# Q2 arithmetic: real task qualification

## Bounding medium reasoning during a Mini run

For the measured Qwen Q2 configuration, the reasoning and decode arguments to the LIE server were `--mtp --thinking on --reasoning-effort medium --reasoning-budget 8192`. The budget applies to each reply. At the limit LIE generates the model’s closing sequence and can continue with visible answer tokens. Keep the original task, client and parser for comparisons.

Four original tasks passed with these settings and with uncapped medium reasoning. Total elapsed time was 1 h 25 min 06 s with the limit and 3 h 04 min 55 s in the controls. Harbor rejected four intermediate replies in the capped runs and two in the controls. The three replies on which LIE actually forced the close were accepted. Each pair was unseeded. For a reproducible configuration use the actual command line in the corresponding frozen plan. Only the regex pair added `[` to the DRY breakers. [Per-task timings and limits of the comparison](Q2-TERMINAL-BENCH-ANOMALIES.md#medium-reasoning-on-the-four-original-tasks-with-long-replies).

## Preparing the recording packages for a Mini trial

The original Harbor terminal agent installs `tmux` and `asciinema` during setup. The download is inside its 120-second command limit. When testing the prepared-cache configuration with `fix-ocaml-gc` or `overfull-hbox`, prepare a private directory on the Docker host before starting the trial. Read the expected image digest from the frozen trial plan. The command reads the image tag from the original task’s `task.toml`.

```sh
python3 tools/qualification/prepare_mini_recording_cache.py "$task_dir" "$image_digest" "$new_trial_cache_dir" > recording-mounts.json
```

Append the three returned entries to the trial’s native `environment.mounts` array. Use one prepared directory per trial. The package lists and archives are writable during installation. The APT configuration file is mounted read-only. The dedicated archive directory keeps the image’s APT post-update hook from discarding the prepared packages. Harbor checks the repositories and runs its original installer under the usual deadline.

The preparation command uses an already present image with the specified repository digest. It downloads the packages in a temporary CPU container and records package hashes and signed index hashes in `receipt.json`. Keep the receipt, preparation time and Harbor setup time with the run. Label runs using this infrastructure configuration when comparing elapsed times. [Setup measurements and original failure records](Q2-TERMINAL-BENCH-ANOMALIES.md#recording-tool-setup-on-the-original-task-images).

## GDN state and original headless handoff — 2026-11-18 (R1186–R1191)

The first complete2048-token GDN block now passes independent GPU recurrence,
Q/K-statistic and epilogue comparisons under predefined diagnostic thresholds.
Native decay/beta/scales and sigmoid are held as stated input axes; full-model
accuracy and generation quality are not established. No original task is retried.
The final headless source inventory also reconciles all73saved native replies
and the extra valid reply before the command-transport timeout; the original
agent saves accepted steps after commands return. It is not evidence of a lost
LIE response. Exact Docker/Tmux blocking and verifier lifetime causes remain open.
Eight normal/sanitized HOST HTTP/core tests complete R1180's source-budget HTTP
validation using already cached dependencies. Original scores and3closed/5open
issues remain. [Numerical and source proof](development/validation/mini-gdn-state-r1186-r1189-2026-11-18.json),
[headless reconciliation](development/validation/mini-headless-final-handoff-r1190-2026-11-18.json),
[HTTP qualification](development/validation/mini-source-budget-http-r1191-2026-11-18.json).

## Independent fixed-operand GDN arithmetic — 2026-11-16 (R1183–R1185)

Independent FP64 gfx1151 kernels validate all49,152 captured raw projection
values and10,240 convolved/activated values within predefined local FP32 bounds.
Five deliberate wrong-row/channel/scale/nonfinite comparisons are rejected.
Normal/sanitized HOST checks and actual GPU/replayed reviews pass. The earlier
rocBLAS synthetic-gate failure remains exit1. Native SiLU is shared; this is not
full-graph or generation-quality qualification. Original suite16/19 and stable
anomaly3closed/5open remain. No new original task or production default changed.
[Sources, numerical results and limits](development/validation/mini-gdn-fp64-r1183-r1185-2026-11-16.json).

## Actual first GDN operand capture — 2026-11-16 (R1181/R1182)

One passive diagnostic uses the exact original regex 10 EMPTY_FINAL prefix,
without rerunning the task or restoring its original entropy. Six private
artifacts retain the Q8 weights, paired F32/F16 inputs and raw/convolved output
tails. The complete retained frontier stays bit-identical; the 10,240 half inputs
match expected rounding. All 97 collected hashes and native/local review pass;
the GPU process is strongly closed, released and externally verified.

This is input/capture qualification, not a numerical oracle or quality repair.
The source-declared rounding reconstruction is separate from actual GPU weight-
tile observation. Next compare the captured full operator against independent
GPU arithmetic. Original suite scores and all failed responses stay unchanged.
[Source, executed checks, data provenance and remaining work](development/validation/mini-gdn-projection-capture-r1181-r1182-2026-11-16.json).

## Diagnostic source-budget correction — 2026-11-16 (R1180)

The selected writer's source budget is now independent of stored records:
16Mcallbacks after rebuild, still4Mrecords and unchanged byte/scratch bounds.
Twelve normal/sanitized HOST CTests pass, including the historical callback
volume and retained cap/I/O failures. The original failed trace still fails
under its own recorded4Mbudget. Complete HTTP requalification remains pending
the unavailable YAML dependency. No model/task is retried, no numerical or
generation policy is changed, and no task-quality improvement is claimed.
[Executed qualification and source bindings](development/validation/mini-sampling-source-budget-r1180-2026-11-16.json).

## Original later MTP verifier versus causal AR — 2026-11-16 (R1177/R1179)

Two exact original prefixes are reconstructed with the unchanged current C17
numerical client and selected producer archives. Their original accepted target
verification rows lie three physical tokens after operation start. This reaches
later verification state that the prior first-proposal-rejection controls did
not cover. No original task is rerun and no numerical object is recompiled.

| Original reply | Prompt / generated prefix | Native parser | Original MTP versus fresh AR |
| --- | ---: | --- | --- |
| fix-ocaml-gc,23 | 24338 / 125 | Accepted; positive control | All248320F32entries bit-identical |
| regex-log,10 | 18376 / 646 | EMPTY_FINAL | All248320F32entries bit-identical |

In the actual regex failure, both rows put EOS first with raw probability
0.9998875378961799. This control finds no target-row discrepancy in that MTP
verifier or the preceding original state. It does not prove all MTP/long-context
states or independent model accuracy, explain every empty answer or justify
masking EOS. Generation-quality/termination issues stay open.

Both actual processes, preflights, independent reviews and external keeper
checks exit0. Each90-file collection rehashes and local review equals native
review. Both windows release; no GPU job remains. Original rewards, responses,
Harbor/parser/verifier, model weights and policies are unchanged.
[Exact rows, source/provenance, limits and release receipts](development/validation/mini-original-later-verifier-ar-r1177-r1179-2026-11-16.json).

## Complete rejection-boundary audit — 2026-11-16 (R1174)

All49high-suite rejected responses match their original physical generated
answer and reasoning channels, with final inventory hashes and unique actual
prompt/output count joins. Forty-eight C17metadata decoder processes pass;
the one zero-token physical sequence has no bytes to decode. All49finish by
natural stop. No output-limit truncation or HTTP/UTF8/channel corruption is
observed. The original parser and task results are unchanged.

| Original rejection | Count |
| --- | ---: |
| Empty final (14empty,1whitespace-only) | 15 |
| No extracted JSON object | 22 |
| Invalid JSON object | 7 |
| Missing required fields | 5 |

Of the22no-object cases, one has no object start and21are object-like. All21
also fail strict whole-root JSON decoding; valid nested fragments do not make
their full responses valid. The7extracted invalid objects retain four comma-
delimiter failures, two invalid escapes and one invalid control character.
The audit runs no task-generated code or command and justifies no parser fix,
repair, rescore, quality promotion or original retry.
[Actual original byte joins, structural categories and limitations](development/validation/mini-contracts-rejection-boundaries-r1173-r1176-2026-11-16.json).

## Independent first-target numerical comparison — 2026-11-15 (R1172)

The reference frontend qualified in R1171now runs on the GPU. It reproduces
one old auto baseline bit for bit before two original-Q2 Cython forwards on
the exact31184-token prompt, empty generated prefix, native262144context and
chunk2048. All three processes bind the actual HIP/BLAS runtime and five
canonical reference modules. The original Mini task is not rerun.

| Same first-target row | EOS raw rank | EOS raw probability | EOS filtered probability |
| --- | ---: | ---: | ---: |
| Original LIE, also equal to cold/partial/exact RAM | 3 | 0.1055204784 | 0.1196801391 |
| Independent auto | 16 | 0.0002264879 | 0 |
| Independent F32 control | 1 | 0.4616873749 | 0.4871974623 |

Filtered values use the original retained history, compiled DRY policy and
sampling settings. Reference and C17 CPU samplers agree; both independent
rows choose non-stop under the particular original entropy. This replay is
not producer-libm qualification. Full-row centered RMS differences against
LIE are1.711624(auto)/1.151158(F32), beyond a uniform offset. The control
observes first-forward HC BLAS precision, not a whole-graph F32 accuracy oracle.
It does not determine which implementation is correct. F32 is not promoted;
it raises EOS probability here. The next step is locating the first numerical
divergence with identical operator inputs, not suppressing EOS or retrying tasks.

Preflight, workload, independent review and external release verification
exit0. All63collected hashes verify and local review equals native review.
No LIE inference/kernel/policy, model weight or original harness is changed.
Original suite results and stable **3 closed / 5 open** issues remain unchanged.
[Exact numerical, runtime, source and retirement evidence](development/validation/mini-cython-independent-reference-r1172-2026-11-15.json).

## Final original high profile — 2026-11-15 (R1118/R1164)

**19/19 original tasks completed: 16 PASS, 3 FAIL, one exception.** All 19 original CLI commands exit 0; original task rewards and the headless timeout remain unchanged. High is not promoted. Medium also passed 16/19, on the same original task checksums. High passes Mailman/OpenSSL but fails ELF/MTEB, which medium passed.

The complete native audit retains 546 saved replies/547 backend completions, 49 parser rejections and 37 empty terminal waits. The one native/backend count gap belongs to the interrupted headless task; it is not repaired or automatically labeled a lost response. No bounded exact nonempty action cycle proves or excludes semantic loops.

| Original task | High wall (s) | Medium wall (s) | Historical Gufo wall (s) | High outcome | High parser rejections |
| --- | ---: | ---: | ---: | --- | ---: |
| break-filter-js-from-html | 3458.824 | 1034.757 | 1043.912 | PASS | 1 |
| fix-ocaml-gc | 2099.728 | 1475.389 | 4073.976 | PASS | 1 |
| pypi-server | 1059.193 | 354.876 | 991.903 | PASS | 0 |
| nginx-request-logging | 503.100 | 323.958 | 375.858 | PASS | 0 |
| git-leak-recovery | 322.321 | 180.753 | 347.466 | PASS | 0 |
| fix-git | 300.205 | 244.713 | 303.541 | PASS | 0 |
| cobol-modernization | 7712.767 | 436.133 | 8722.055 | PASS | 3 |
| regex-log | 2032.789 | 803.255 | 1003.946 | PASS | 4 |
| headless-terminal | 11753.775 | 3912.160 | 5029.657 | FAIL | 11 |
| mailman | 9715.029 | 4142.358 | 3983.871 | PASS | 3 |
| sqlite-with-gcov | 755.394 | 396.088 | 938.278 | PASS | 0 |
| sparql-university | 1386.088 | 534.765 | 1255.815 | PASS | 1 |
| llm-inference-batching-scheduler | 5391.892 | 2420.017 | 7339.840 | PASS | 13 |
| configure-git-webserver | 1245.328 | 358.137 | 1473.760 | PASS | 1 |
| build-cython-ext | 4187.408 | 1478.647 | 5646.987 | PASS | 3 |
| extract-elf | 3528.960 | 1146.448 | 3603.616 | FAIL | 2 |
| openssl-selfsigned-cert | 648.837 | 274.411 | 643.870 | PASS | 0 |
| overfull-hbox | 2299.948 | 913.696 | 890.271 | PASS | 5 |
| mteb-retrieve | 3533.301 | 1097.597 | 2046.749 | FAIL | 1 |

Task-wall sums: high **61934.888s**, medium **21528.157s**, historical Gufo **49715.371s**. These are different stochastic trajectories; the stored Gufo Q4/MTP7/context 133760 snapshot was exported 2026-09-26. They are observed task costs, not matched engine or kernel throughput. LIE uses original Q2, context 262144, chunk 2048, embedded MTP, auto RAM/live cache and high (original-template xhigh) thinking.

All 3007 collected artifact hashes verify. The original selected-trace review and server exit 1remain failed: the source recorder reaches 4194304 events and reports 493331 missed callbacks/77540 incomplete scopes. The 750 saved selected records pass framing/checksum checks, but source coverage and final-I/O qualification fail. This is not a complete sampling-source or numerical-accuracy claim.

The original external checker also exits1because 19880 is not bindable at its first check; original process/group/KFD/container/model checks are clean. A separate later unchanged checker exits0with both ports free. All original failed receipts, collector/watch exits and their bytes remain preserved. The corrected summary changes only the stale medium label to configured high; task times, rewards and CSV are unchanged.

The 19 original input artifact hashes for the prepared first cold/RAM case now join the final strong inventory. That authenticates copied inputs, not neural correctness. A fresh numerical scope must explicitly preserve this failed diagnostic predecessor, independently recheck retirement/live ownership and compare cold/restored first rows; the old all-positive predecessor recipe cannot be reused. No new GPU run or future grant is implied.

[Final native audit, exact source pins and limitations](development/validation/mini-high-final-native-r1164-2026-11-15.json). Stable anomaly register: **3 closed / 5 open**; no numerical or quality correction is claimed.

## Actual first-target cache diagnostic — 2026-11-15 (R1165)

R1165 subsequently executes the retained first-target cold/RAM diagnostic, not
an original task retry. Cold9911-token prefill, partial RAM restore6144plus3767
prefill, and exact9911-token reuse all produce bit-identical248320-entry first
logit rows, selected token and RNG-after. It does not qualify later accepted-
prefix/MTP state, the separate Cython zero-token case or task quality.
The frozen reviewer wrongly equates three DRY strings with three compiled
records; the original tokenizer actually produces1714. A corrected offline
reader binds their exact ordered contents. Twenty-one HOST cases pass normally
and with ASan/UBSan/default LSan; re-review of93hash-verified artifacts succeeds.
All original failed review/strong/release/external receipts remain unchanged;
later independent retirement checks pass. No inference/kernel/sampling or
Mini/Harbor/task/parser/verifier changes, retry, rescore or speed claim.
[Exact numerical observations and retained failures](development/validation/mini-initial-target-cold-ram-r1165-2026-11-15.json).

## Matched-prefix numerical state — 2026-11-15 (R1167)

R1167also completes a bounded actual matched-prefix AR/MTP comparison on the
same64provider archives. The original9911-token prompt plus32accepted outputs
precedes four MTP cycles emitting8tokens, with accepted chains up to2. Three
independent reconstruction phases and nine first-verification rows match bit
for bit. Actual arm drafts reach4and all inspected arms reject the first
proposal; deeper accepted verification is not qualified. All roles/external
retirement exit0,282collected hashes verify and local replay matches. This is
same-implementation numerical-state evidence, not original terminal/entropy
replay, model accuracy, a new Mini result or a quality fix. The earlier masked
R1166plan-field failure is preserved.
[Exact reached depths, state comparisons and failures](development/validation/mini-matched-prefix-r1166-r1167-2026-11-15.json).

## Original zero-token first-row comparison — 2026-11-15 (R1169/R1170)

The preserved Cython reply21case is now measured. Cold31184-token prefill,
partial28672-token RAM reuse plus2512prefill, and exact31184reuse yield identical
first rows, selected token and RNG-after. The actual original zero-output row
also matches bit for bit, joined to final original record622and its native step.
Two saved draws on the same row reproduce independently in reference and C17:
the original stop and the seed42non-stop choice. All effective non-seed controls/history/
compiled breakers match; recorded entropy differs. Original stop mass is0.119680
after filtering, raw rank3. This diagnoses that choice, not model accuracy or
a quality correction. Both servers/review exit0;96collected hashes and local
replay pass. The original external-port failure1and later retirement0remain
separate. No original task or harness changes, retry, rescore or EOS mask.
[Exact bindings, observed choices and remaining accuracy gate](development/validation/mini-cython-first-row-r1168-r1170-2026-11-15.json).

## Historical high-profile checkpoints before final collection

R1133 checkpoint, 08:30 UTC: **8/19 PASS, zero exceptions**, headless-terminal
active. Regex passes in33m53s but has four parser rejections, including a
physically empty final after646reasoning tokens. Eleven originals remain,
including the active ninth; no full high-profile promotion.
The optional initial-target diagnostic now passes26HOST CTests but is not
linked/selected in this immutable active server. It changes no generation
algorithm and still needs independent original-model qualification.
[Server integration and exact remaining gates](development/validation/mini-initial-target-anchors-server-r1124-2026-11-15.json).

R1126now audits the six completed native trajectories. All six pass in both
profiles, but high has two parser rejections versus medium's one. OCaml high
reply8 is NO_JSON_OBJECT in both the native record and unchanged-parser replay.
Empty terminal waits are separate valid protocol actions, not automatically
empty LLM finals or semantic loops. Completed command exits remain0; no task,
parser or verifier is repaired. Metadata hashes await the final strong inventory.

| Original task | Medium wall (s) | High wall (s) | Medium/high parser rejections |
| --- | ---: | ---: | ---: |
| break-filter-js-from-html | 1034.757 | 3458.824 | 0 / 1 |
| fix-ocaml-gc | 1475.389 | 2099.728 | 0 / 1 |
| pypi-server | 354.876 | 1059.193 | 0 / 0 |
| nginx-request-logging | 323.958 | 503.100 | 1 / 0 |
| git-leak-recovery | 180.753 | 322.321 | 0 / 0 |
| fix-git | 244.713 | 300.205 | 0 / 0 |

Totals3614.446s medium/7743.371s high; reasoning35638/142343tokens. Original
environment, agent and verifier phases remain separately available. These
different stochastic trajectories are observed task costs, not a paired
fixed-input benchmark or proof of an engine slowdown. High has not demonstrated
a quality correction; thirteen original tasks, including the active seventh,
remain. No full high result or profile promotion.
[Per-task phases and exact parser evidence](development/validation/mini-high-next-completed-tasks-r1126-2026-11-15.json).

The completed seventh task, cobol-modernization, extends that comparison:

| Profile | Original outcome | Wall (s) | Replies | Reasoning tokens | Parser rejections / empty finals |
| --- | --- | ---: | ---: | ---: | ---: |
| Medium R1094 | PASS | 436.133 | 12 | 5,577 | 0 / 0 |
| High R1118 | PASS | 7,712.767 | 52 | 213,767 | 3 / 1 |

High spends 6,733.881s in core decode and 126.425s in prefill; the original
verifier takes 11.996s. Different stochastic trajectories preclude an isolated
engine-speed claim. Six actual prompts match the original template, including
the 80,679-token prompt before the empty reply. Six physical/native output
boundaries match exactly. The empty reply naturally stops after 9,385 reasoning
tokens, with no numeric cap or forced token; two more answers have invalid
format. Neither the passing reward nor high thinking resolves A01/A02. No exact
bounded action/feedback cycle is detected; semantic cycles remain unqualified.
[Completed seventh-task phases and physical/template controls](development/validation/mini-high-cobol-completed-r1131-2026-11-15.json).

The completed regex task adds:

| Profile | Original outcome | Wall (s) | Replies | Reasoning tokens | Parser rejections / empty finals |
| --- | --- | ---: | ---: | ---: | ---: |
| Medium R1094 | PASS | 803.255 | 4 | 24,552 | 0 / 0 |
| High R1118 | PASS | 2,032.789 | 13 | 54,089 | 4 / 1 |

Seven physical prompts match the original template and seven output boundaries
match native evidence. Reply10 is physically empty after646reasoning tokens;
reply2 is malformed without any RAM/live-prefix hit. Neither long thinking nor
RAM restore explains every rejected response. Core decode takes1694.208s,
prefill27.588s and the original verifier24.502s. No bounded exact nonempty
action/feedback cycle is found; semantic loop freedom is not established.
Across the first eight passing tasks, high has9rejections/147replies versus
medium1/89. Different stochastic trajectories preclude an isolated engine
performance claim or completed high-quality verdict.
[Closed regex/native/physical audit and aggregate counts](development/validation/mini-high-regex-completed-r1133-2026-11-15.json).

R1127checks four actual original OCaml calls around rejected reply8. All prompt
bytes, including13/15/17message histories, match the original xhigh template.
The356-byte answer and11026-byte thought match physical generation exactly;
the answer has no JSON object. R1128associates its actual terminal and replays
the ordinary target draw: token/RNG/history agree, filtered stop probability1,
also with DRY0on that same row. This rules out no earlier state or generation
cause and does not justify masking EOS, repairing output or patching Harbor.

The next numerical comparison is prepared with **two actual original raw rows**
plus an unchanged positive-control input. Earlier cold-only checks lacked those
original rows. Exact prompt-plus-committed-output positions are19133and13022;
the separate terminal token is not included in the committed outputs. No new
GPU plan is frozen or admitted. Full original source/prefix/final-I/O inventory
reconciliation must precede a fresh cold-prefix scope. Those rows will help
test a state/precision discrepancy; they do not already prove one.
[Original prompt/output/stop controls and prepared comparison](development/validation/mini-high-ocaml-template-stop-r1127-r1129-2026-11-15.json).

R1130 adds the shared offline original/fresh row reader: 12 synthetic HOST cases
and one CTest pass, including mismatched case/frontier, private-file, row and
mid-review-change refusals. Actual original inputs also refuse absent fresh
capsules. The two malformed calls restored 6,144 RAM-cache tokens each; no cache
bug or numerical fix is proven. No original attempt, core/numerical change or
new GPU scope occurs. Source and GPU authentication remain external gates.
[Exact data contract, controls and private-binding receipts](development/validation/mini-original-frontier-offline-reader-r1130-2026-11-15.json).

R1132 now checks the reached cache route and14retired numeric witnesses: all
nine RAM hits are aligned2048and every request still prefills before decode.
The typed component path differs from native session snapshots. A residual-flag
metadata difference is identified, but explicit hidden input ignores that flag
and subsequent cache-only prefill invalidates it; original runtime values remain
unobserved. Normal/sanitized HOST controls do not establish a causal cache bug.

Before interpreting the original terminal-versus-singleton row comparison,
prioritize the prepared **same-HTTP first-target cold/RAM control**. It observes
the target before generated-prefix/MTP scheduling can confound the result,
reuses the existing optional diagnostic candidate and adds no runtime code.
The two prepared requests preserve original messages/model and add only
seed42/max_tokens1. No original task retry, new frozen scope or GPU admission.
Source/inventory/release gates remain mandatory; fingerprints are not raw-row
cryptographic equality, numerical equivalence or task-quality evidence.
[Reached path, metadata controls and exact prepared geometry](development/validation/mini-original-cache-state-audit-r1132-2026-11-15.json).

R1133 refines that **unfrozen preparation**: with max_tokens1, the existing full
trace can retain complete raw first-target rows rather than only FNV metadata.
The current original server suffices; two lifecycles/four derived calls reuse
the same request inputs for cold/6144RAM/exact9911RAM comparison. The earlier
five-call diagnostic-candidate/FNV draft was never staged or admitted and is
superseded. This does not start a numerical scope or qualify any row comparison;
original final reconciliation/release and fresh frozen/live gates remain.

R1125also completes the new diagnostic's real-provider HOST link without
changing that active binary:59C17archives rebuilt, six numerical archives
preserved; masked no-model startup and ELF interface comparisons pass. Target
loading and actual original-model anchor equivalence still need a separate
frozen scope after the original suite completely releases.
[Qualified local candidate and remaining gates](development/validation/mini-initial-target-anchors-provider-link-host-r1125-2026-11-15.json).

R1118is admitted03:31:21UTC on November15:19original tasks, one attempt each,
retained order, same Q2/MTP/cache/sampling/DRY8 and saved binary as R1094.
The generation-policy change is medium to high. Existing selected-terminal
observation is enabled to retain actual decision state; its cost is included
and its partial coverage must pass final I/O/receipt checks. No numeric cap,
model/algorithm change or benchmark/parser patch. Doctor0; first task begins
03:32:03UTC. The full high result is pending, while original medium stays16PASS/3FAIL.
[Actual start and immutable scope](development/validation/mini-high-selected-full-original-start-r1118-2026-11-15.json).

R1119 independently renders the original model template for the four completed,
unscored admission calls. All physical prompt bytes match original **xhigh**;
LIE's **high** is its instruction alias, while original Jinja rejects literal
high. All medium negative controls differ. This CPU-only check leaves the active
task dialogue and original results untouched; reconcile copied inputs with the
final strong inventory after release. It is not a quality result or a reason to
run a duplicate high/xhigh comparison.
[Template comparison, retained local refusals and scope](development/validation/mini-high-admission-template-r1119-2026-11-15.json).

High has not removed every format error: first-task reply5 is already rejected
by the original parser. R1120 matches the complete physical answer/reasoning to
that native rejected turn; an independent JSON parser also finds malformed
syntax near the answer's end. No HTTP/UTF-8 corruption is observed in this case,
and no response/parser repair is applied. This was the R1120snapshot before the
first verdict; R1121below adds a provisional actual stop replay, while final
capture/inventory qualification remains pending.
[Single retired-response evidence](development/validation/mini-high-first-rejection-r1120-2026-11-15.json).

R1121 replays the actual terminal decision for that reply from complete records
in an unchanged live-file prefix. The accepted MTP stop has configured target
mass1; independent token/acceptance/RNG and physical history match. Same-row
DRY-off mass also stays1. This does not explain the earlier malformed JSON or
validate the complete generation. No footer is invented: final writer closure,
source coverage and inventory-prefix reconciliation remain pending.
[Provisional actual stop replay](development/validation/mini-high-retired-stop-prefix-r1121-2026-11-15.json).

R1122 verifies the first completed original task, break-filter-js-from-html:

| Profile | Original outcome | Task wall time |
| --- | --- | --- |
| LIE medium R1094 | PASS | 17m15s |
| LIE high/xhigh R1118 | PASS | 57m39s |
| Gufo retained public reference | PASS | 17m24s |

High has17replies,82637reasoning tokens, one parser rejection and one empty wait;
medium has14replies/19633reasoning tokens and no rejection. High supplies no
outcome improvement on this task and is not promoted. Gufo's retained weights,
quantization/context and unrecorded sampling differ; this table is descriptive,
not an isolated engine-speed claim. The high suite continues at fix-ocaml-gc,
with18original tasks remaining and final inventory reconciliation pending.
[Original receipt, per-phase times and comparison limits](development/validation/mini-high-first-original-task-r1122-2026-11-15.json).

The new initial-RNG diagnostic is a C17 qualification-only prototype. Its private
first-target metadata and raw-bit fingerprints preserve the word omitted by
terminal-only capture under automatic seeds. Normal and sanitized HOST fixtures,
I/O/resource/privacy refusals and unchanged downstream selected bytes pass.
It has no production server/bench caller, no GPU/model result and no effect on
the original suite. Lifecycle/CLI/HTTP integration and a fresh admitted original
scope after R1118release remain required; do not treat it as an anomaly fix.
[HOST proof, absent CTest limitation and pending gates](development/validation/mini-initial-target-anchors-host-r1123-2026-11-15.json).

The preceding CPU-only audit checks401original calls. All32parser-rejected
replies have at most1324reasoning tokens; a long-thinking cap alone does not
explain or repair those malformed replies. The existing issue register stays
three closed/five open.
[Budget scope counts and explicit limits](development/validation/mini-generation-budget-audit-r1116-2026-11-15.json).

## 2026-11-15 — qualified precision diagnostic, unchanged original quality score

R1115's six independent-reference processes pass complete native/local review
and89hash checks. The no-graph-callback observer preserves all three original
R1110auto rows exactly. F32-BLAS reference places stop first at both critical
prefixes, as does LIE; native-auto places it second. This is a conditional
precision observation, not a full-graph accuracy oracle or original task replay.
No LIE arithmetic/default change or new Mini attempt; original16/19score and
three closed/five open issue IDs remain unchanged. Earlier R1112and R1114failed
controls and successful external retirement are preserved, without rescoring.
[Full scalar results, source provenance and limitations](development/validation/mini-reference-blas-control-r1112-r1115-2026-11-15.json).

## Latest closed selected diagnostic, 2026-11-14

R1092 runs the original scheduler once with DRY allowed length8, otherwise the
same saved server/medium/MTP/ROCm10 configuration. **PASS, reward1, no exception.**

| Original scheduler attempt | R1088, DRY4 | R1092, DRY8 |
| --- | ---: | ---: |
| Native task wall | 47m00s | 25m58s |
| Original replies | 39 | 18 |
| Parser rejections | 11 | 0 |
| Parser warnings | 11 | 0 |
| Empty final replies | 2 | 0 |
| Reasoning tokens | 69,873 | 32,125 |

All18 physical/native boundaries match. Independent conditional reconstruction
checks all18 actual terminal decisions/history tails. No observed token-repeat
episode or bounded nonempty tool-feedback three-cycle; semantic-loop freedom
is not proved. Application PP/TG is1194.383/42.040 token/s. Different generated
work prevents an isolated kernel-speed or paired completion-speed claim.

All406 inventory hashes and review pass. The original external port check and
initial collector/observer fail; the later unchanged checker passes both ports
and explicit reconciliation collects the same original bytes. These failures
stay retained, including the local final-report provenance-helper failure before
the successful unchanged audit. No original harness patch, model/task retry,
default promotion or full-suite score. Three issue IDs closed/five open;
the next gate is the complete original suite with this unchanged candidate.
[Final result, configuration, exact comparison and receipts](development/validation/mini-dry-length8-original-result-r1092-2026-11-14.json).

The complete original19-task confirmation **R1094 is finished and released**,
with **16 PASS, three genuine FAIL and zero task exceptions**. All19original
commands complete with exit0; the failed rewards remain failed. The unchanged
profile was admitted
18:55:29 UTC with the same DRY8/medium/MTP generation profile. One attempt/task,
retained order, all outcomes kept. Doctor0; the first task starts18:56:07 UTC.
Physical witnesses remain; the qualified noninterfering detailed EOS observer
is disabled. No default promotion follows. The earlier R1093 transport
failure occurs before any stage/model/task attempt and remains preserved.
[Full original qualification scope and live admission](development/validation/mini-dry-length8-full-original-start-r1094-2026-11-14.json).

All19task receipts, timings and outcomes are now collected and verified against
the final strong inventory. Task-wall sum is5h58m48s; these clocks include setup,
agent, tool and verifier work and are not fixed-input GPU throughput.

| Finished original task | R1094 LIE | Published Gufo reference | Outcome |
| --- | ---: | ---: | --- |
| break-filter-js-from-html | 1034.757s (17m15s) | 1043.912s (17m24s) | Both PASS |
| fix-ocaml-gc | 1475.389s (24m35s) | 4073.976s (1h07m54s) | Both PASS |
| pypi-server | 354.876s (5m55s) | 991.903s (16m32s) | Both PASS |
| nginx-request-logging | 323.958s (5m24s) | 375.858s (6m16s) | Both PASS |
| git-leak-recovery | 180.753s (3m01s) | 347.466s (5m47s) | Both PASS |
| fix-git | 244.713s (4m05s) | 303.541s (5m04s) | Both PASS |
| cobol-modernization | 436.133s (7m16s) | 8722.055s (2h25m22s) | Both PASS |
| regex-log | 803.255s (13m23s) | 1003.946s (16m44s) | Both PASS |
| headless-terminal | 3912.160s (1h05m12s) | 5029.657s (1h23m50s) | LIE FAIL; Gufo PASS |
| mailman | 4142.358s (1h09m02s) | 3983.871s (1h06m24s) | LIE FAIL; Gufo PASS |
| sqlite-with-gcov | 396.088s (6m36s) | 938.278s (15m38s) | Both PASS |
| sparql-university | 534.765s (8m55s) | 1255.815s (20m56s) | Both PASS |
| llm-inference-batching-scheduler | 2420.017s (40m20s) | 7339.840s (2h02m20s) | Both PASS |
| configure-git-webserver | 358.137s (5m58s) | 1473.760s (24m34s) | Both PASS |
| build-cython-ext | 1478.647s (24m39s) | 5646.987s (1h34m07s) | Both PASS |
| extract-elf | 1146.448s (19m06s) | 3603.616s (1h00m04s) | Both PASS |
| openssl-selfsigned-cert | 274.411s (4m34s) | 643.870s (10m44s) | LIE FAIL; Gufo PASS |
| overfull-hbox | 913.696s (15m14s) | 890.271s (14m50s) | Both PASS |
| mteb-retrieve | 1097.597s (18m18s) | 2046.749s (34m07s) | Both PASS |

The final R1109audit covers401native task replies; four server completions
precede the first task baseline and are excluded. It finds32native parser
rejections, two EMPTY_FINAL responses and one answer-repeat episode. No failed,
cancelled or output-validation backend call is recorded. There are76empty
terminal waits; these are not automatically unproductive loops. Bounded exact
cycle projections do not prove semantic-loop freedom.

MTEB passes, but its fourth reply contains67physical reasoning tokens and zero
answer bytes, yielding native EMPTY_FINAL. All20physical/native response
boundaries match. Its580.040185s agent execution and476.246497s verifier time
are separate clocks. No new repeat episode occurs there, and the PASS does not
close the empty-response anomaly.

All2419artifact hashes verify. Final reconciliation binds606early native files,
the17early closed-task records and all three prepared numerical frontiers to
the completed inventory. Release is00:56:38UTC on November15. The original
external check exits1 on port19880 alone; the unchanged later checker exits0
with both ports free, empty owned PID/group/KFD scans and unchanged model
metadata. The failed external receipt and collector/observer failures are kept;
collection-only recovery changes no original reward or task. The local final
reader's incorrect405-task-reply assertion is retained before its correction
to401with the actual four-completion pre-task baseline. No model/task retry,
harness patch or quality fix is claimed; the register stays3closed/5open.
[Final original outcomes, per-task phases, Gufo reference and native anomaly counts](development/validation/mini-dry-length8-full-original-result-r1094-2026-11-15.json).

The subsequent R1110exact-prefix comparison finishes six saved-client GPU
commands without another Mini attempt. All461hashes and complete native/local
review pass; three LIE cold repeats are bit-identical. On two current headless
frontiers LIE ranks stop first (raw mass85.7461/82.1156%), while independent
original-Q2 ranks it second (24.6068/36.1060%). The third control ranks it second
in both, below0.1%. All33initial sampling rows match their common frontier;
the first two cases stop before any MTP draft in all eleven arms.

These are conditional observations, not original live-state replay or proof
of faulty arithmetic. Earlier HC precision controls demonstrate why the
independent backend is not itself a full-precision accuracy oracle. No EOS
mask, JSON injection, harness edit, global MTP disable or numerical replacement
is justified merely by matching its output. The current stage/accuracy
localization remains open. Strong/external retirement succeeds at01:34:43UTC;
no future window or quality fix is granted by this diagnostic.
[Frozen inputs, complete comparisons and limitations](development/validation/mini-headless-fresh-reference-r1110-2026-11-15.json).

The earlier diagnostics below retain their original preliminary status. Their
listed native sources are now bound by the final reconciliation above; no
historical report or failed outcome is rewritten.

OpenSSL's original verifier passes five tests and fails execution of the
generated Python verification script: child exit1/ModuleNotFoundError:
cryptography, line146. No task exception or backend error is recorded.
Its eight model replies include one NO_JSON_OBJECT rejection, with a diagnostic
invalid control character at429of435lstripped characters, before EOF. All eight
physical/native boundaries match. The rejected reply mentions neither the
dependency nor its installation; a causal link to the later failure is unproved.
Accepted command-pattern evidence does not establish successful installation
or grader environment equality. No script, package, harness or score is repaired.
[Native OpenSSL failure and bounded dependency/format evidence](development/validation/mini-openssl-closed-native-r1108-2026-11-15.json).

Cython's completed native audit finds34replies, no parser rejection/empty final/
empty wait/backend failure/token-repeat episode; all eleven original verifier
tests pass. No bounded exact nonempty three-cycle is observed, without proving
semantic-loop freedom. Reasoning10,404of21,183output tokens accompanies66.424113s
core prefill and505.807607s core decode. Native agent execution1408.078992s and
verifier12.241043s are separate clocks; the remaining interval is not attributed
to tools or GPU. Early hashes still await final collection. Local report
preparation exits1/2 are retained separately from the successful native task.
[Cython native audit and timing definitions](development/validation/mini-cython-closed-native-r1106-2026-11-15.json).

The completed scheduler has27native replies, no parser rejection/empty final,
three empty terminal waits and zero backend failures/token-repeat episodes.
All six original verifier tests pass. Agent execution2349.429076s and42,885
reasoning tokens account for a long task, not an isolated GPU slowdown or a
proven avoidable thinking cost. No exact bounded nonempty three-cycle is found;
semantic-loop freedom remains unproved. No original task is retried or repaired.
Its receipt/trajectory/state/verifier hashes await final full-scope collection.
[Completed scheduler native audit](development/validation/mini-scheduler-closed-native-r1104-2026-11-15.json).

Mailman fails without exception. Its27native replies have zero parser rejections
or empty finals; this is distinct from headless formatting. The original
verifier passes local delivery/list existence and fails the join/announce/leave
flow:0announcement messages where1is expected. Failed flow test84.110589s,
whole verifier109.869061s. No generated solution or original test is repaired.
The task spends3588.923732s in decode for138,089output tokens,128,318of them
reasoning;55.361393s is model prefill. Three replies account for29m39s decode.
This is observed application cost, not a kernel-regression or avoidable-time
claim. No bounded exact nonempty three-cycle is observed in27turns; semantic
loop freedom is not proved. Final native hash reconciliation remains pending.
[Original mailman assertion and cost attribution](development/validation/mini-mailman-closed-native-r1101-2026-11-14.json).

Headless has no exception: its original verifier passes six of seven tests and
fails`test_cancel_command`, because the asserted output path exists after the
keystroke/cancellation sequence. This tests the agent-produced HeadlessTerminal
solution; it does not establish a failure in LIE request cancellation. Native
agent execution is3454.789364s (57m35s), verifier403.417409s (6m43s); the failed
test itself takes60.202070s. Its shorter wall than a successful reference is
not a speed win. No generated solution, original test or score is repaired.

The completed-task CPU audit finds one native parser rejection among the first
eight tasks (nginx, an object ending inside a string), followed by29 in headless:
27NO_JSON_OBJECT, oneINVALID_JSON, oneEMPTY_FINAL. All original parser replays
agree with native rejection feedback. Headless has135 model replies,63 empty
terminal waits and46,907 reasoning tokens; no bounded exact nonempty three-cycle
at periods1..32 is observed. This does not prove semantic-loop freedom.
The later R1099 check below verifies these two physical HTTP boundaries; final
native hash reconciliation remains pending. These are diagnostics of completed tasks, not active
mailman packets or a full-suite qualification.
[First-eight native counters](development/validation/mini-completed-native-counts-r1097-2026-11-14.json) ·
[Original headless failure, parser counts and verifier timing](development/validation/mini-headless-closed-native-r1098-2026-11-14.json).

R1099 reuses the qualified C17 metadata decoder and unchanged original parser
on private copies of these two completed trials: **all146 physical/native
responses match**, including all30 rejections. The malformed text already
exists in generated output; no HTTP/channel truncation or parser-projection
disagreement is found for these replies. Headless also has19 accepted replies
with parser warnings. Its rejected replies account for450.434344s (7m30s),
22.769% of observed decode time; this is associated cost, not measured avoidable
time. The empty final contains31 reasoning tokens and zero answer bytes.

The answer-repeat signal binds to headless reply44: one accepted14-command
answer includes six Ctrl-C calls and six newline-only calls. The recorded
33-token period and six complete repeats match the physical output IDs exactly.
This identifies the signal's content class without proving usefulness, a
cross-turn semantic cycle or the cause of the failed cancellation test.
No active mailman packet, numerical forward or original task retry is used.
Detailed EOS logits were off in this full run, so no actual conditional terminal
probability or DRY/neural cause is claimed. Final collection must reconcile the
300 copied input hashes. [Boundary equality, repeat classification and cost](development/validation/mini-closed-physical-boundaries-r1099-2026-11-14.json).

R1100 checks terminal DRY eligibility on synthetic flat logits with the reused
independent original/C17 implementation. Of all30 rejected replies,15complete
reconstructed64-token histories have no eligible penalty. The other15 affect
only newline/five-space tokens, with no EOS or JSON-closer penalty. The empty
reply uses its sealed33-token prompt tail plus31output tokens. Actual producer
state and terminal probabilities are not captured or replayed, and earlier
generation-path effects remain possible; this is no demonstrated correction.
The27headless NO_JSON_OBJECT finals end at`{`, with at most one trailing
whitespace byte. A separate diagnostic JSON parser finds the first error at
EOF in26; the other has an earlier invalid escape. The original INVALID_JSON
case is a second invalid escape, and nginx has an earlier control-character
error. Original parser categories remain unchanged; those earlier syntax faults
need separate attribution from incomplete EOF cases. No trailing-whitespace
runaway is observed.

All146original request bodies contain only messages/model, with ordinary
role/content history. They inherit the frozen medium/DRY8 server defaults;
no request stop/output limit, tools or response constraint is supplied. After
full retirement, the selected empty/no-penalty/whitespace-penalty frontiers need
numerical attribution; another policy or original-task trial is not started.
[Narrow terminal eligibility and completed-request controls](development/validation/mini-closed-terminal-dry-eligibility-r1100-2026-11-14.json).

R1102prepares exact physical frontier inputs for headless10/23/14, with
5548/8948/6474total tokens. Existing qualified numerical clients suffice:
the LIE client shares the recorded six numerical archives, while its full
C17core/HTTP/cache image is not identical to the current server. The independent
original-Q2 executable matches its retained hash read-only. These are cold
numerical reconstructions to be executed later, not original cache/RNG resumes
or the published Gufo task comparison. Actual R1094logits were not captured;
no original/fresh raw-bit equality can be asserted. Final original inventory
reconciliation and fresh live admission must precede any GPU run. No new model
call, original task retry, build, stage, reservation or quality fix.
[Exact input preparation and provenance limits](development/validation/mini-headless-frontier-preparation-r1102-2026-11-14.json).

R1103qualifies a fresh-only data reviewer on three retired numerical capsule
pairs, with13corruption refusals and unchanged scalar math. Valid empty EOS
outputs are retained; a deliberate one-element repeat difference is reported,
not silently rejected. This is CPU reader qualification, not new inference or
a current headless result. The outer frozen scope must still verify actual
argv/case hashes, process start identities, KFD/runtime and source retirement.
[Data-review controls and explicit limits](development/validation/mini-fresh-prefix-review-host-r1103-2026-11-15.json).

R1105also qualifies the execution binding on retired records: six exact input
argv, KFD PID/start/group identities and captured ROCm/scalar-math mappings;
29corruptions are refused and the real review CLI preserves expected failures.
No current frontier is run. Final source/retirement verification and fresh
admission remain separate; absent mappings and original R1094logits are not
invented. [Execution reader controls](development/validation/mini-fresh-scope-review-host-r1105-2026-11-15.json).

R1107adapts the input contract to those three current prefixes without requiring
an unavailable original-logit file. Exact DRY8/native-RoPE input validation passes;
34invalid cases are refused and seven diagnostic modules remain unchanged.
Full source validation still refuses missing actual retirement/reconciliation.
No current frontier is executed or missing row invented; the complete frozen
scope and actual native preflights remain pending.
[Input-only checks and limits](development/validation/mini-fresh-terminal-input-kit-r1107-2026-11-15.json).

The finished regex task uses24,552 reasoning tokens. Live numeric observations
show one response accumulating more than16,000 reasoning tokens before it
finishes, without a token-loop alert or backend failure. The long thinking
remains evidence for the open generation-cost investigation; PASS alone does
not qualify formatting or exclude semantic/action cycles. Completed native
counts above are preliminary until final collection reconciles their hashes.

**Live A02 signal:** first observed20:24:57 UTC during`headless-terminal`,
the core counters reach one`reasoning_only_stops`and one`empty_open`;
backend failures and token-loop episodes are zero at that observation. The closed
headless native audit now confirms one empty rejected final. These counters
do not establish an EOS probability or numerical cause; physical output agreement
is now checked, while actual conditional logits and final collection remain pending.
The length8 profile therefore does not close the
empty-final anomaly and remains unpromoted; the full frozen suite continues.

**Live token-repeat signal:** first observed20:42:13 UTC in the same headless
task, the core records one answer-channel episode, zero reasoning-channel
episodes and zero detector-stopped jobs. Backend failures remain zero.
R1099 now binds the repeated pattern to Ctrl-C/newline calls in an accepted
reply; their usefulness and the reason for generating them remain unproved. This is a signal
under A01, not proof that repetition caused the subsequently observed task FAIL.

R1096 checks the reasoning/history HTTP hypothesis from pinned sources. Gufo
and LIE use the same separate reasoning/final field names; original Harbor
does not preserve separate reasoning with its default interleaved mode off.
Although Harbor preserves raw final text, both Qwen templates strip the two
leading LF bytes behind R963's retained raw-answer mismatch before rendering
ordinary assistant content. That byte failure is not rewritten, and this
specific separator difference supplies no justification for a history patch.
This source audit reuses the existing parser/template qualifications; it is
not a new whole-trajectory test or a cause for current A02.
[Source audit and explicit limits](development/validation/mini-reasoning-http-history-source-r1096-2026-11-14.json).

The finished OCaml receipt attributes511.398516s (8m31s) to the original
verifier,906.789503s to agent execution,27.278990s to agent setup and7.653279s
to environment setup. The read-only19:35:41 UTC process observation, with an
owned Docker Compose child and no task arguments inspected, falls inside that
verifier interval. Core PP44.450488678s and TG397.395508682s are separate
phase-counter measurements; do not add them to the native wall phases.
Another22.269201s of task wall lies outside the four named native intervals;
no cause is assigned to those gaps. This is finished-task timing attribution,
not a harness change or proof of the historical installer timeout's cause.

The Gufo reference is the previously retained official snapshot generated
2026-10-27, commit`60739af2`, UD-Q4_K_XL/MTP7/context133760/ROCm10; its
sampling/thinking controls are not recorded. R1094 uses original Q2/medium/
embedded MTP/context262144. These task-wall times include environment, tools
and verifier work; they are descriptive, not paired engine-speed measurements.
All7 unfinished LIE rows remain pending; no old LIE durations are substituted.
[Current finished-task timing projection and pinned source hashes](development/validation/mini-dry-length8-full-original-progress-r1094-2026-11-14.json).

## Earlier selected R1088 diagnostic

R1088 runs the original scheduler once, medium/MTP/ROCm10/DRY4, with bounded
selected end-of-turn capture. **PASS, reward1, no exception,47m00s**. All491
collected hashes, native review and owned strong closure/release/external
retirement pass. Diagnostic application PP/TG is1157.397/38.414 token/s; it is
not a fixed-input kernel benchmark. The earlier qualified-cache R1081 attempt
passed in33m39s with47,076 reasoning tokens; this attempt uses69,873, so these
single application times do not isolate a kernel or cache regression.

The task nevertheless contains11parser rejections across39original replies:
8NO_JSON_OBJECT,2empty finals,1invalid JSON. Their native/physical
boundaries agree. No exact token-loop episode or bounded nonempty tool-feedback
three-cycle is found, without proving semantic-loop freedom. PASS does not
close those generation anomalies or replace a full-suite score.

R1090 associates all39actual terminal decisions and correct bounded histories
with the saved physical requests. Independent/C17 conditional reconstructions
and captured choices/acceptance/RNG agree. In both empty cases the raw EOS is
already rank1; DRY leaves the row unchanged, and target EOS probability remains1
with DRY disabled on that same row. R1091 now verifies all three actual rows
against fresh causal LIE AR, bit for bit, including both empty stops and the
nonempty control. The independent original-weight engine also strongly prefers
EOS at both empty histories (99.99529% / 99.99946% full-softmax mass). This
narrows the cause at those frontiers beyond a row-changing cache/MTP fault;
earlier trajectory/model/policy causes remain open. All six diagnostic commands,
native/local review, 216 collection hashes and external retirement pass.

The eight NO_JSON_OBJECT replies actually contain unfinished JSON: all leave an
object open, seven also an array, one a string. DRY increases same-row EOS
probability in six of them. Length8 removes that increase on all eight saved
rows, but no changed generation is qualified yet. This is separate from the
two truly empty stops and the invalid-JSON case. No quality fix is claimed;
the stable checklist remains3closed/5open.

Exact retired request sums associate18m29s of decode with the11 rejected
replies (48.388% of decode), including9m02s for the six DRY-sensitive incomplete
JSON responses and6m25s for the two empty responses. These are observed costs,
not a claimed candidate speedup or complete task-wall decomposition. R1092's
single original length8 qualification subsequently completes as reported above.
[Original result/configuration/retirement](development/validation/mini-selected-terminal-original-result-r1088-2026-11-14.json) ·
[Actual terminal evidence and retained local-reader failure](development/validation/mini-selected-terminal-offline-r1090-2026-11-14.json).
[Fresh LIE/independent numerical comparison](development/validation/mini-actual-terminal-paired-result-r1091-2026-11-14.json).

## Historical full-suite and earlier diagnostics

**Completed experiment,2026-11-14:** R1035 has19original single-attempt receipts:
**16PASS/3FAIL/one exception**. Git-leak and configure fail with zero reward;
the scheduler task times out. The no-quote DRY policy is not promoted.
External retirement and2784artifact hashes pass, while the frozen full-capture
review remains exit1because one physical capture is incomplete. A supplemental
native-receipt/release review keeps that failure and the missing IDs explicit.
[All task times and phase rates](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-DRY-NO-QUOTE-R1035.md),
[final validation](development/validation/mini-no-quote-suite-final-r1056-2026-11-14.json).

[Complete anomaly reconciliation](development/validation/mini-final-anomalies-r1058-2026-11-14.json)
finds87original rejections/89warning turns/26empty STOP finals.491native replies
match their physical boundaries; one additional original LENGTH recovery is
separately bound.28rejections occur in passing tasks. No exact nonempty tool
feedback three-cycle is found, but the known SPARQL reasoning cycle remains.
The remaining causal diagnosis is generation/sampling, not a parser rewrite.

[Actual conditional/EOS diagnosis](development/validation/mini-real-sampling-result-r1057-r1059-2026-11-14.json)
passes on54506observations and27494output IDs. The49-token empty final remains
a correctly replayed natural EOS; the fixed-row DRY projection is sensitive,
without proving a changed full trajectory or qualifying neural/KV state.
The [R1060 quote-preserving/no-newline screen](development/validation/mini-newline-only-original-screen-r1060-2026-11-14.json)
now runs two original tasks once,without Mini/Harbor/parser changes. At06:34UTC
break-filter passes in1596.657525s and the scheduler is active. One reasoning-only
STOP is already recorded; no complete-screen quality promotion follows. These
results do not replace the original16/19experiment or17/19baseline.
Its closed first-task native audit finds17received replies and exactly one
EMPTY_FINAL rejection with1504reported completion tokens and nonempty reasoning.
No exact nonempty tool/feedback three-cycle is found; physical-output replay
remains pending whole-window retirement. The task PASS does not close TB-A02.

[R1062preparation](development/validation/mini-actual-eos-frontier-inputs-r1062-2026-11-14.json)
retains the actual short-case terminal logits and physical prefix. That case had
no RAM/live-prefix hit. A client linked to the same producer archives is ready
for a numerical comparison after the active Mini window releases; no additional
GPU scope, numerical result or quality repair is claimed yet.
[The R1063 numerical capsule](development/validation/mini-actual-eos-prefix-window-host-r1063-2026-11-14.json)
now passes HOST guards and preserves original retirement failures. Its freeze
gate confirms R1060still owns the device, so no new numerical scope is admitted.
At 07:51 UTC the active Mini counters retain 7 reasoning-only STOPs and 1 whitespace
completion. The current candidate remains unpromoted and TB-A02stays open.
The [R1064 independent table check](development/validation/mini-actual-dry-table-reference-r1064-2026-11-14.json)
matches every breaker record in both retired EOS decisions. No policy or neural
state equivalence beyond those two tables, and no generation repair, is claimed.
[R1065](development/validation/mini-actual-EOS-reference-law-r1065-2026-11-14.json)
also reproduces the two captured terminal decisions using the independent
original sampler. The short case's DRY-sensitive EOS support is now quantified;
this is not a full changed-generation replay or a proven quality correction.

The [R1045 metadata replay](development/validation/mini-http-prompt-replay-r1045-2026-11-13.json)
reconstructs identical physical prompts for all182completed requests and
identical upstream template bytes in normal/sanitized controls. No model forward
runs,so neural/KV/MTP/RNG continuation remains open. The active request adds
230,888reasoning tokens over80minutes without completing; one repetition
detector episode is already present,not a newly increased counter. This is
separate from literal-token leakage and does not classify the active task.

The [completed first-task audit](development/validation/mini-dry-first-task-r1036-2026-11-13.json)
preserves its remaining original rejection:valid JSON missing `plan`. All nine
physical/native boundaries match;no empty final or literal-token episode is
observed. No task or parser is repaired by the audit. These are independent
attempts with different generated content,not a paired kernel benchmark.

| First original task:break-filter-js-from-html | Completed R959baseline | Current R1035candidate |
| --- | ---: | ---: |
| Outcome | PASS | PASS |
| Original task wall | 55:49 | 7:41 |
| Reasoning tokens | 79913 | 7644 |
| Native turns | 34 | 9 |
| Original parser rejections | 3 | 1(missing `plan`) |
| Empty finals | 2 | 0 |
| Shared-core PP/TG t/s | 1301.703/34.610 | 1265.881/36.699 |

Current completed candidate task walls,retaining original fractional seconds:

| Original task | Outcome | Task wall seconds | Boundary audit |
| --- | --- | ---: | --- |
| break-filter-js-from-html | PASS | 461.516596 | All9turns match;one missing-`plan` rejection,no empty finals |
| fix-ocaml-gc | PASS | 1417.940597 | All21turns match;no parser rejection or empty final |
| pypi-server | PASS | 311.796583 | All7turns match;no parser rejection or empty final |
| nginx-request-logging | PASS | 184.717078 | All3turns match;no parser rejection or empty final |
| git-leak-recovery | FAIL | 483.037335 | All14turns match;one malformed JSON rejection;four verifier checks pass,one fails |
| fix-git | PASS | 254.666078 | All8turns match;one accepted missing-newline warning,no rejection or empty final |
| cobol-modernization | PASS | 1078.157558 | All22turns match;three malformed-answer rejections,eight warning turns,no empty final |
| regex-log | PASS | 3966.511378 | All20turns match;six empty finals and one malformed JSON rejection |
| headless-terminal | PASS | 1342.869761 | All24turns match;four accepted warning turns,no rejection or empty final |
| mailman | PASS | 2824.931488 | All36turns match;two malformed/non-JSON rejections,no empty final |
| sqlite-with-gcov | PASS | 488.790599 | All18turns match;no parser rejection,warning or empty final |
| sparql-university | PASS | 6704.876845 | All20native turns match;one additional physical LENGTH recovery,2empty-final STOPs,3malformed-answer rejections |

[R1046 SPARQL audit](development/validation/mini-sparql-repetition-r1046-2026-11-13.json)
accounts for all 21 physical outputs, including the length recovery omitted
from primary trajectory steps by the original client. One reasoning response
alone takes 5116.746179 s of recorded decode and repeats a 39-token period
6,252 times. Offline DRY deductions are zero throughout that cycle. Removing
only newline restores deductions at 243,835 positions, but actual generation
and task quality have not been tested for that candidate. No policy is promoted.
The passing task still contributes two empty-final and three malformed-answer
rejections. The complete suite remains active; no task is retried or rescored.

[R1043 completed-packet and HOST-provider audit](development/validation/mini-live-provider-host-r1043-2026-11-13.json)
extends coverage to182turns/11tasks. The six regex-log empty finals match six
completed-task thinking-only stops. One further global stop is not attributed
without its completed packet. No rejected answer executes a tool, and no exact
nonempty command-feedback three-cycle is found; this does not exclude semantic
retries. Regex-log improves from8257.636095s to3966.511378s but introduces those
empty finals. Headless regresses from379.890242s to1342.869761s despite PASS;
mailman changes from FAIL5878.956584s to PASS2824.931488s. These independent
generated attempts do not isolate a kernel or policy effect. The candidate is
not promoted, and the live original suite remains unchanged.

[R1040 completed-packet audit](development/validation/mini-dry-next-completed-r1040-2026-11-13.json)
brings coverage to all 84 physical/native turns of the seven completed tasks.
Five original rejections and nine warning turns remain: six accepted warning
turns and three rejected warning turns. Fix-git's warning identifies a nonfinal
command missing a newline; it is not a core transport failure. Cobol has five
accepted answers with text before and after JSON. Its three rejected answers
are nonempty and contain opening objects, but JSON decoding from those objects
still fails. The original parser's NO_JSON_OBJECT category does not mean the
HTTP answer was absent. No rejected turn executes a tool.

At each malformed position, reconstructed chosen-token and generic quote-probe
DRY deductions are zero under both profiles. This does not establish the cause
or rule out earlier history effects. No exact nonempty command-feedback
three-cycle is found in these two packets. Historical Cobol passed in
704.592687 s with no original rejection, versus 1078.157558 s and three
rejections here; this is an independent-attempt regression, not isolated
performance or policy causality. The active regex-log replies still require
their own completed-packet audit. No policy promotion or task retry occurs.

[R1038 completed-task evidence](development/validation/mini-dry-completed-batch-r1038-2026-11-13.json)
adds 24 canonical physical/native turns, bringing inspected coverage to 54
turns across the first five tasks. Git-leak-recovery fails a source-bound
pytest assertion, with no native exception or recognized bootstrap marker.
Its independent baseline passed in 229.147641 s; the candidate fails in
483.037335 s. This is an observed outcome regression, not proof of DRY causality.
One response is invalid JSON in both the whole answer and the original parser's
extraction; zero tool calls execute on that rejected turn. No transport or
thinking/answer boundary mismatch is found. No exact nonempty three-cycle is
found in the inspected projections; semantic usefulness remains unqualified.
The full suite continues unchanged and the candidate is not promoted.

[R1039 saved-history analysis](development/validation/mini-dry-answer-history-r1039-2026-11-13.json)
uses the exact C17 DRY implementation and canonical metadata decoder on those
54 saved outputs. On the same accepted histories, removing quote changes the
chosen-token penalty at 71 thinking positions and 246 answer positions, with
an added answer penalty up to 9.37890625 logit units. These are reconstructed
deductions, not measured neural logits or alternative selection probabilities.
The first 64 positions of each output are excluded because prompt history is
unknown. The malformed JSON starts an object where a property name is expected;
both the chosen-token and generic quote-probe penalties are zero at that point
under both configurations. Earlier policy effects remain possible. This does
not prove the cause of the syntax or artifact failure.

Both normal and ASan/UBSan/default-LSan CTests pass, including 18 input/output
refusals per mode; their annotations and all 54 canonical channel reconstructions
match. No production policy, kernel or harness changes. Two global thinking-only
stops are observed during the active regex-log task, while all seven completed
task deltas are zero. Their original physical/native packet remains pending;
do not count them as a confirmed parser diagnosis yet. The candidate remains
unpromoted and TB-A02 remains open.

The [OCaml phase audit](development/validation/mini-dry-ocaml-r1037-2026-11-13.json)
separates its529.056335soriginal verifier interval from model work. Seventeen
in-phase snapshots have unchanged counted PP/TG across506.796952s. Its three
empty terminal polls request60seach;these are not empty LLM responses or
independently measured poll durations. No exact nonempty command-feedback
three-cycle is found. This does not explain historical recording failures or
qualify general semantic correctness. The suite continues unchanged.

**2026-11-13 — original R959 complete:** medium thinking, embedded MTP,
ROCm10/native RoPE, C1/chunk2048/context262144. The original19tasks finish
**17PASS/twoFAIL/no exceptions**, one attempt each. All519physical/native turns
match the original parser and agent, preserving40parser rejections and15empty
finals. Final inventory:2889hashes verified, owned closure/release and external
verification passed. A task PASS does not close generation anomalies.
[Full reconciliation](development/validation/mini-full-suite-r1002-2026-11-13.json).

[R1032 saved-logit DRY comparison](development/validation/mini-dry-no-quote-r1032-2026-11-13.json)
finds that removing the quote sequence breaker penalizes synthetic extensions
of the observed repeated fragment. It leaves all46saved empty-final rows
unchanged. The [R1034 natural GPU comparison](development/validation/mini-dry-natural-continuation-r1034-2026-11-13.json)
now reduces the fragment26->10occurrences and the longest identical run10->3
over the same first41emitted tokens. One prefix/seed is not a task-quality
result;the candidate is not promoted. Both arms have32cycles but different
total emissions122/41,so this is not a throughput comparison. Original suite
score and task attempt counts remain unchanged. All100hashes/external checks pass.

The [R1024 complete short-prefix diagnostic](development/validation/mini-prefix-support-r1022-r1024-2026-11-13.json)
checks all963accepted-token transitions of one original case. All have positive
reconstructed target-law support;EOS enters only at the final frontier,and
final logits are bit invariant to observation. This is a numerical/sampling
diagnostic,not a task retry or proof of the original HTTP/cache/MTP/entropy
trajectory. The score and five open anomaly IDs are unchanged.

[R1026 first-HC observations](development/validation/mini-layer0-operands-r1025-r1026-2026-11-13.json)
now show identical embedding/normalization and a differing activated low-rank
output at the same physical row. Both final vectors stay bit invariant to
observation. The precise producing operation,accuracy and task impact remain
unqualified;this adds no original task attempt or new score.

[R1029 fixed-operand GPU controls](development/validation/mini-hc-precision-r1027-r1029-2026-11-13.json)
now show only0.001501%relative L2 between native HC-down and F32 with the same
rounded input after activation. Using exact normalized F32 input does not
remove the larger0.281495%reference discrepancy. Native SiLU replay and final
logits remain bit identical. This does not qualify a numerical/quality fix,
change the production binary or add an original task attempt. All scopes retired.

[R1031 reference call observation](development/validation/mini-reference-hc-precision-r1030-r1031-2026-11-13.json)
records F16 BLAS inputs/output and an at-least16-bit compute request. The raw
reference difference precedes SiLU;all prior reference endpoints/final logits
remain bit invariant. This comparison does not justify replacing a LIE kernel,
prove original generation correctness or change17PASS/twoFAIL. No task retry.

Task wall times below include environment, agent and verifier work. Gufo's
[published results](https://kyuz0.github.io/terminal-bench-mini/) use Q4, MTP7 and
context133760; its sampling/thinking controls are not recorded in the public
run metadata, including nested fields. This is a descriptive task-time
comparison, not a paired engine or PP/TG benchmark. Gufo passes19/19; LIE's
failed tasks remain failed. Published data is pinned to official commit60739af2,
generated2026-10-27, rather than the stale search-engine snapshot.

| Original task | LIE outcome | LIE wall h:mm:ss / m:ss | Gufo published wall h:mm:ss / m:ss |
| --- | --- | ---: | ---: |
| break-filter-js-from-html | PASS | 55:49 | 17:24 |
| fix-ocaml-gc | PASS | 30:24 | 1:07:54 |
| pypi-server | PASS | 6:19 | 16:32 |
| nginx-request-logging | PASS | 3:44 | 6:16 |
| git-leak-recovery | PASS | 3:49 | 5:47 |
| fix-git | PASS | 4:56 | 5:04 |
| cobol-modernization | PASS | 11:45 | 2:25:22 |
| regex-log | PASS | 2:17:38 | 16:44 |
| headless-terminal | PASS | 6:20 | 1:23:50 |
| mailman | FAIL | 1:37:59 | 1:06:24 |
| sqlite-with-gcov | PASS | 9:02 | 15:38 |
| sparql-university | PASS | 35:48 | 20:56 |
| llm-inference-batching-scheduler | PASS | 50:21 | 2:02:20 |
| configure-git-webserver | PASS | 8:05 | 24:34 |
| build-cython-ext | PASS | 1:28:07 | 1:34:07 |
| extract-elf | PASS | 39:49 | 1:00:04 |
| openssl-selfsigned-cert | FAIL | 10:08 | 10:44 |
| overfull-hbox | PASS | 13:50 | 14:50 |
| mteb-retrieve | PASS | 25:31 | 34:07 |

Summed original task walls: LIE **10:39:24**,
including its two failures; Gufo **13:48:35**,
all passes. These totals do not establish a speedup with different weights,
profiles/outcomes and unrecorded reference sampling. [Pinned comparison fields](development/validation/mini-published-gufo-times-r1003-2026-11-13.json).

For MTEB, the original verifier-script exec accounts for 471.069112 s of its
475.266903 s native verifier phase, after agent execution. These measured
intervals explain verifier time separately from LIE generation; they do not
attribute every second to downloads.
[Phase/event attribution](development/validation/mini-mteb-phase-attribution-r1011-2026-11-13.json).

The subsequent independent-prefix diagnostic has operational/numerical-state
checks passed, but its separate sampling reviewer retains exit1 for a naturally
terminal case with no MTP proposals. Eleven ordinary reference draws match; the
other case matches37sampling rows/nine rejections. No accepted verification or
DRY-adjusted model row is covered. This is not a generation quality fix or the
long-context qualification. [Completed diagnostic and explicit exclusions](development/validation/mini-independent-prefix-completed-r1004-2026-11-13.json).
The [stable anomaly checklist](Q2-TERMINAL-BENCH-ANOMALIES.md) now has three closed
and five open items. R1007 closes the source-bound diagnostic/framing discrepancy with
all519original turns and ten focused regressions; R1011 closes timing attribution
and measured external limits. Malformed generation remains
open; the original benchmark and saved production runtime are unchanged.
R1005 subsequently completes the actual58K/72K prefix diagnostics:41causal rows
and the independent state/first-forward comparisons are bit equal;111original-law
sampling rows match, including30DRY-adjusted rows,33acceptances and eight
rejections. This broader bounded result still does not reconstruct the original
HTTP/cache/entropy session or prove independent model arithmetic/general quality.
The GPU is released; no further scope is reserved.
[Long-input numerical and sampling evidence](development/validation/mini-long-prefix-completed-r1005-2026-11-13.json).
R1008 additionally finds declared EOS probability 1 after top-k/top-p at the
reconstructed short empty frontier; the long empty frontier has probability
0.1324000842. These saved-row probabilities are not the original HTTP entropy/
cache trace. [Terminal distribution analysis](development/validation/mini-terminal-probability-r1008-2026-11-13.json).
R1009 builds a separate independent reference solely to admit the original
qwen4exp metadata catalog with no allocations/tensor data. The positive case
passes; an invalid routed-down dimension is rejected. This opens a same-artifact
reference route but is not a weight load, GPU result, memory-fit or quality
qualification and adds no production dependency.
[Executed independent metadata admission](development/validation/mini-independent-metadata-admitted-r1009-2026-11-13.json).
The independent HIP build subsequently passes its source/link checks, but its
first actual same-weight diagnostic fails before target decode: full-context
compute reservation requests81933.35MiB. Zero reference logits are obtained;
this does not qualify numerical equivalence or repair either failed task.
The failed scope is collected and externally retired, with no retry.
[Independent context refusal](development/validation/mini-independent-prefix-context-r1014-2026-11-13.json).

R1016 applies only the demand-scratch diagnostic patch to a new independent HIP
reference. R1017 completes all three unchanged same-weight cases at full context,
with zero CPU neural graphs. Review, 45 artifact hashes and external retirement
pass. At the short empty frontier, both engines give EOS probability 1 after
top-k/top-p. At the long empty frontier, EOS ranks second in both, with
probability 0.1324000842 in LIE and 0.1561743869 in the reference. The leading
candidate before the repetition also matches. Raw logits differ; this is neither
an arithmetic-equivalence claim nor a replay of the whole generated trajectory.
Original Mini, sampler and production remain unchanged. The next numerical
investigation is the first significant intermediate difference on the fixed
short case, retaining the live cache/MTP/entropy cause gap.
[Executed GPU comparisons and limits](development/validation/mini-independent-prefix-logits-r1017-2026-11-13.json).

R1021 subsequently compares96matched internal attention/HC-FFN rows at physical
position2047 while completing the same whole short input. Each engine's final
logits remain bit identical to its unobserved baseline. The first captured
attention output differs before the first routed expert block; later numerical
variation grows. This localizes further investigation without proving arithmetic
equivalence, a sampling defect or a quality repair. The original Mini task score,
inputs, harness and production runtime remain unchanged; five anomaly IDs stay
open. [Paired activation proof and retained failed attempts](development/validation/mini-activation-frontier-r1018-r1021-2026-11-13.json).


Earlier dated checkpoints below are historical.

**Historical owner request, 2026-11-06:** original Mini Core-19 with thinking OFF
and embedded MTP ON is prepared as R787 using the selected normal R757 server,
C1/chunk2048/context256K/Yarn2 and automatic RAM cache/liveKV. A tested CPU-only
handover observer is running; it waits for the active R785 model comparison's
complete verified closure before freezing and admitting Mini. No new task
result or GPU admission is claimed yet. Original Mini/Harbor sources and
verifiers remain unchanged. See the retained scope and checks in
`evidence/halo-q2-mini-nothink-mtp-20261106-r787/README.md`.
The older results and serving profiles below are historical records.

**Thermal policy update, 2026-10-03:** after the preserved full-campaign stop,
the owner clarifies that 98 C applies to CPU and requests new fan curves with
maximum at 82 C. The [applied configuration](Q2-FAN-CURVE.md) records that change.
Earlier receipts retain their original shared CPU/GPU cap. Future cohorts must
identify the corrected guard and cooling policy, with identical settings across
compared variants. The failed/incomplete baseline is not reclassified as complete.

The owner selected [Terminal-Bench Mini](https://github.com/kyuz0/terminal-bench-mini)
to test whether the scaled-input numerical error causes practical failures.
The prepared comparison is qualified Q2, retained `hc-up-chains` Q2 and
experimental `scaled-input` Q2, using the same original weights on `.157`.
The paired smoke comparison is complete: **all three variants pass the one
original git-leak-recovery task on attempt one**. The full Core-19 baseline
was interrupted by its thermal guard after two completed tasks; retained/scaled
full arms have not started. Neither that one smoke task nor a KL threshold establishes general quality
equivalence or harm.

## Frozen benchmark and scoring

The independently fetched benchmark is pinned to
`07034484346dc724d0e2c47c821fd196add1d6fb`. It supplies Core-19 1.0.0,
Harbor 0.20.0 and Terminus-2 2.0.0. Original task instructions, environments,
verifiers and solutions are unchanged. Solutions are never sent to the model.
Its own manifest validates task content digests before execution.

The full tier contains 19 tasks; smoke contains only `git-leak-recovery`.
Report those denominators separately. One task runs at a time. Preserve the
default three-hour agent timeout and up to two attempts, with attempt two only
after failure. That conditional task policy does not authorize retrying a GPU
fault or restarting a poisoned inference process.

An attempt passes only with final reward exactly one. Compare pass@1 and
pass@2 separately, including baseline-only passes and candidate-only passes.
Equal aggregate rates can hide different failing tasks. Distinguish verifier
failures, model/agent timeouts, output/context truncation and infrastructure
errors. Preserve original transcripts, rewards and actual command exits.
Sampling/serving differences and nondeterministic task state can also change
results; a small paired suite cannot prove general numerical equivalence.

## Actual serving path

The endpoint uses the first-party C17 LIE HTTP/worker/flow implementation from
commit `ae9c34ef26b0bb12ae5c995cb2ec99131da5aefd`, with its explicit in-process
Gufo HIP adapter linked to each experimental Q2 numerical target. It does not
use a Python HTTP proxy or a CPU model forward. The core thread worktree and
qualified provider-verification mechanism remain unchanged. This is an
experimental composition, not a released LIE provider qualification.

Common settings are port 8000, C1, context capacity 262144, prefill chunks 2048,
MTP/thinking/prefix cache off. A shared three-file serving patch advertises the
actual worker capacity in `/v1/models` and changes the omitted-max-tokens
default from 128 to the existing maximum of 4096. All arms use the same patch.
The existing per-response ceiling is **4096 output tokens** and the HTTP
request timeout ceiling is **1800 seconds**. These limits are recorded in the
profile: this is not an uncapped serving comparison. Truncation must never be
attributed to arithmetic without further evidence.

The running server also reports an **8 MiB request body** ceiling and at most
**1024 messages**, preserved in the timestamped
[serving observation](../config/q2-terminal-serving-observation.json).
At 11:25:25 UTC on 2026-10-03, 26 POST requests have completed with 2xx status,
no POST 4xx/5xx, and no scheduler failure or cancellation. The separately
counted 132 GET 4xx have no path attribution. Recorded trajectories reach
28883 prompt tokens and at most 1771 output tokens per response; none reaches
4096. ATIF does not retain finish_reason here, and metrics/trajectory reads
are consecutive snapshots. These observations do not qualify the advertised
262144-token depth. HTTP latency includes acceptance through response enqueue,
so it cannot be reported as separate prefill/decode timing.

The [source manifest](../config/q2-terminal-core-source.json) preserves both
base and serving-variant hashes; the [patch](../experiments/q2-terminal-core.patch)
and [preparation tool](../tools/prepare-q2-terminal-core.py) reproduce the
changes. The [composition](../cmake/terminal/CMakeLists.txt) checks all frozen
core files before building. Every model variant retains a full MMQ compilation;
no archive from a different arithmetic route is reused.

## Admission and durable execution

Runtime checks use `.157` only. Every GPU build/run takes fresh nonblocking
leases on the original four lock identities, with KFD/process observations,
model stat witnesses and the 98 C inclusive thermal guard (or lower exposed
hardware threshold). Only owned processes and exact benchmark Compose projects
may be stopped. No foreign service, cache, model, source or hardware policy
is changed. The owner explicitly approved private Harbor dependencies and
benchmark container images; no system package or driver installation follows.

Harbor lives under the persistent task-owned `run/q2-terminal-bench/uv-cache`,
with its Python runtime under `run/q2-terminal-bench/python`. Sources, jobs,
transcripts and reports are outside `/tmp`. The launcher requires a detached
persistent supervisor for scored task runs. A successful launch receipt says
`DETACHED_STARTED_NOT_COMPLETE`, never that the benchmark passed.

Completed supervisor and task evidence are collected separately:

```sh
python3 tools/q2-remote.py collect q2-terminal-qualified-full-r1
python3 tools/collect-q2-terminal.py q2-terminal-qualified-full-r1
```

Full Core-19 collections permit at most **2 GiB of uncompressed file content
per archive**, plus up to 1 MB of task-manifest overhead for the second command.
The mode-specific bound accommodates long telemetry and task transcripts
without truncation; exceeding it still fails. Short supervisor collections
retain 128 MB (the existing PLE first-access exception is 384 MB); smoke task
content retains 256 MB. File digests stream through bounded memory. The task
collector requires matching completed local/remote modes, exact export tags,
regular safe archive paths and file hashes, and refuses overwrites.

On `.157`, `q2-terminal-collection-host-r1` passes 15/15 Debug and ASan/UBSan
checks, including seven synthetic task-collection cases. The GiB boundary tests
use synthetic member sizes; the archive round trip uses small real files and
a mocked SSH transport. No real GiB campaign archive has yet been collected.
All seven host-run artifacts are collected/hash verified; see the
[test receipt](../config/q2-terminal-collection-host.json). CPU checks run
during the task-quality campaign, another reason not to interpret task wall
times as controlled kernel-performance measurements.

Qualified Q2 endpoint admission `q2-terminal-qualified-probe-r1` passed on
2026-10-03: full server/MMQ build, original-model HTTP response `45` to `17+28`,
EOS after two output tokens, and the pinned benchmark's `doctor`. Its input
was **28 tokens**. Advertising/reserving 262144 tokens does not establish
correctness or performance at that actual prompt depth.

The unchanged core and shared serving patch each pass 25/25 Debug and
ASan/UBSan tests. Revised Q2 launch guards pass 13/13 in both profiles. Initial
benchmark unit-test attempts lacked upstream documentation/result fixtures;
their nonzero exits are preserved, and the original pinned fixtures are then
staged. The complete pinned suite subsequently passes 107/107 tests on `.157`.
Such harness-preparation failures are not model-quality failures.

The first scored smoke cohort is launched with:

```sh
python3 tools/q2-remote.py q2-terminal-smoke q2-terminal-qualified-smoke-r1 --detach
```

Its persistent directory on `.157` is
`/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/q2-terminal-qualified-smoke-r1`.
Read `results/result.json`, `results/terminal-session.json`,
`results/terminal-command-1.log` and `runner-console.log`; inspect live process
identities as well as receipts. The exact Harbor job is
`run/q2-terminal-bench/benchmark/jobs/q2-terminal-qualified-smoke-r1`.
Its conditional second attempt, if needed, has suffix `-attempt2`.

The underlying original runner command uses:

```sh
python3 terminal_bench.py run --endpoint http://127.0.0.1:8000/v1 --tier smoke \
  --platform strix-halo --model-name Qwen3.8-Flash-Next \
  --engine synapse-lie-q2-experiment --backend rocm \
  --engine-version ae9c34ef-gufo-f783fedb --quant Q2 \
  --inference-profile ar-thinking-off-prefix-off-output4096 \
  --tag q2-terminal-qualified-smoke-r1 --job-name q2-terminal-qualified-smoke-r1
```

The three smoke arms now establish the complete request/agent/container/
verifier path. The [plan](../config/q2-terminal-bench-plan.json) records the
sequential full-suite comparison; full-suite scores remain pending.

The saved-export [comparison tool](../tools/analyze-q2-terminal.py) refuses
incomplete denominators, missing conditional attempts, changed task provenance
and mismatched agent/serving settings. It computes exact-reward pass@1/pass@2,
baseline-only/candidate-only outcomes and a task matrix in JSON/CSV; it does
not modify the upstream scores or waive numerical gates. The completed three-arm smoke export is validated in
[JSON](../config/q2-terminal-smoke-results.json) and
[CSV](../config/q2-terminal-smoke-results.csv).

## Completed paired smoke result

Each variant passes all five original verifier checks: recovery output, clean
committed history, preservation of legitimate commits, clean unreachable
objects, and repository contents checksum.

| Arithmetic route | Pass@1 | Original verifier checks | Agent steps | Output tokens | Peak context | Task seconds |
|---|---:|---:|---:|---:|---:|---:|
| Qualified Q2 | 1/1 | 5/5 | 8 | 1691 | 4113 | 325.667 |
| Retained hc-up-chains | 1/1 | 5/5 | 8 | 1792 | 4645 | 279.337 |
| Scaled input | 1/1 | 5/5 | 9 | 2159 | 5374 | 304.758 |

Pass@2 is also 1/1, because a first-attempt pass skips the conditional second
attempt. This is **one task across three implementations**, not three distinct
tasks or five independent benchmark tasks. All 69 raw job/export files and 33
supervisor artifacts are collected/hash verified. No exception, GPU/thermal
stop, model stat change or postflight KFD client is observed. All three
model/agent/serving profiles and task provenance agree after removing only the
arm tag. Maximum per-response output is 302/327/358 tokens, below 4096.

The candidate has no observed functional regression on this task, while using
one extra agent step and 20.48% more output tokens than the retained path.
Trajectories differ. This is not evidence that every numerical difference is
harmless, nor a general efficiency improvement. Task durations include agent
commands, environment preparation and verifier work; the first run also pulls
the image. Do not substitute these times for the controlled C1 PP/TG results.
The maximum exercised context here is 5374, not 256K or 128K.

The runtime inventory records ROCm 7.2.4, kernel 7.2.2-1-cachyos, Python 3.12.13
and all 90 private Harbor packages in
[environment metadata](../config/q2-terminal-harbor-environment.json). The
[setup record](../config/q2-terminal-bench-setup.json) preserves exits 1/1/0 for
the missing-fixture unit-test sequence and 107/107 final success. Final Q2
CTest/ASan/UBSan also passes 14/14, including six synthetic scoring guards.
Those fixtures are not additional model-task passes.

Full Core-19 started in persistent job `q2-terminal-qualified-full-r1`.
The full server/MMQ build completed at 2026-10-03 10:52:24.873 UTC and the
benchmark command started at 10:52:38.079 UTC. A live observation confirms
Harbor has started the first task, `break-filter-js-from-html`, with 19 tasks
selected and the owned supervisor alive. Retained and scaled full arms follow
sequentially; they have not started. Each full arm uses the same serving limits
and the original up-to-two-attempt policy. It may run for many hours; this
report does not contain a completed 19-task score. The following observations
precede the thermal stop and verified window release recorded below.

At the 2026-10-03 10:59:36 UTC observation, the qualified baseline has completed
one first attempt: `break-filter-js-from-html` receives reward 0 from its
original verifier, with no task exception. `build-cython-ext` is next. The
conditional second attempt is pending; this partial outcome is neither a final
Core-19 score nor evidence of a scaled-input regression.

At 2026-10-03 11:56:34 UTC, the same supervisor/session/server/wrapper remain
live. `build-cython-ext` has completed with reward 1 and no exception at
11:45:52.746 UTC after 32 agent steps. The baseline now has two completed
first attempts out of 19, one pass and one verifier failure;
`cobol-modernization` is active. The conditional second attempt and both other
full arms remain pending. The [partial progress record](../config/q2-terminal-full-progress.json)
preserves this timestamp and original outcomes without presenting a final score.

## Engine feature audit and interrupted full campaign

The owner asks whether missing engine features could explain the failure.
In the frozen serving composition, `adapters/gufo.cpp` fixes
`ChatTemplateOptions.enable_thinking` to false and `src/chat.c` rejects an
`enable_thinking: true` request. This is an integration limitation, not an
established limitation of the model. It could affect task quality; no paired
thinking-on comparison has measured that effect. All three arithmetic arms
share the same limitation, so their results apply only to this serving profile.
The omitted temperature also defaults to greedy zero. Profile equality helps
isolate arithmetic changes, but does not establish full model capability.

Terminus requests JSON with analysis, plan, shell keystrokes and a completion
flag. It executes those commands and sends terminal observations back to the
model. This task does not require native API `tool_calls`: the ATIF trajectory
normalizes its command protocol into tool-call records. The observed commands
and their outputs are present. Missing native tool features therefore do not
explain this failure. This run also does not qualify native tool compatibility.

For `break-filter-js-from-html`, the qualified baseline reads both source files,
creates an HTML candidate and twice invokes `python /app/test_outputs.py`.
That file only defines a pytest test; it has no entry point that invokes it.
The agent interprets the silent return to the shell as successful verification.
The original task instruction suggests running that file to verify, without
specifying pytest, so the instruction is ambiguous as well. The official
verifier does invoke pytest, collects one test and observes no alert within
five seconds. It reports one failure in 7.70 s, reward 0, no task exception.
The precise browser-level reason for the missing alert is not established.
No solution, correction or diagnosis is supplied to subsequent evaluated agents.

This failed task reaches 4806 prompt tokens and 1771 output tokens, below the
configured 262144/4096 ceilings. ATIF lacks finish_reason, so this is not a
complete wire-level truncation audit. Cache, MTP and native batching are off;
their absence is not an observed cause of this task failure. Any future thinking,
template or core-feature experiment must use a separate matched cohort, retaining
the original task instructions, graders and arithmetic comparison profile.

At 2026-10-03 12:25:27.557 UTC the full baseline supervisor records FAILED:
GPU 99 C exceeds 98 C; CPU 96.5 C remains within its limit. The session exits -15
under the thermal guard and exact-task container cleanup exits 0. The older
terminal-session receipt still says READY because termination interrupted its
normal finalizer; the terminal supervisor receipt and fresh process checks
determine the actual state. This is distinct from the earlier HTML task failure.
Only two first attempts finish (one pass, one fail). COBOL is interrupted after
31 agent steps, with peak prompt 57330 and peak output 1806. No final Core-19
score, conditional second attempt or retained/scaled full result exists.

All 11 supervisor artifacts and 34 raw job files are collected with verified
hashes. The failed job archive is explicitly partial and has no normalized
successful-run export. At 12:30:15 UTC, ten recorded PIDs and owned process
groups are absent, no owned task containers remain, readable KFD is empty and
all four original lease identities are acquired EX|NB and released. GPU 50 C,
CPU 51.125 C. Restricted proc visibility remains recorded. The persistent remote
`run/q2-terminal-thermal-window-release.json` and shared registry record release;
the outgoing core-thread message failed at the local transport, so delivery is
not claimed. No GPU restart or other arm is queued. The
[audit receipt](../config/q2-terminal-engine-audit.json) preserves outcomes,
collection identities, feature evidence and closure. Task data and scores remain
unchanged; these documentation/evidence updates require no new runtime test.
