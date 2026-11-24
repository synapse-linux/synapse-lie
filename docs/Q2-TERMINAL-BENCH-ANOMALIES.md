<!-- SPDX-License-Identifier: MIT -->
# Original Mini: anomaly and correction checklist

## Two high-thinking empty replies recovered with a cached prompt

The original Cython turn stopped before emitting a token. The scheduler turn
closed its reasoning and emitted two whitespace bytes. Both controls repeated
the empty endings on the .157 GPU. In both tasks the full 248,320 target
scores matched the original saved row bit for bit after RAM prefix restore.

| High-thinking turn | Cached prompt tokens | Additional tokens with the JSON object option | Visible answer | Original Harbor parser |
|---|---:|---:|---:|---|
| build-cython-ext, 21 | 28,672 | 177 | 554 bytes | Accepted, 2 commands |
| llm-inference-batching-scheduler, 17 | 32,768 | 680 | 2,073 bytes | Accepted, 1 command |

Both responses ended naturally. Harbor parsed both without warnings and the
token-loop detector found zero episodes. The Cython pair used the recorded
first-draw random state. The scheduler pair used seed 42 after replaying its
42 original output tokens. Both proposed action lists differed from the next
accepted native turn when compared with durations. The diagnostic executed
zero commands and added zero scored tasks. TB-A02 remains open for full-suite
validation. [Paired outputs, parser checks and release receipts](development/validation/mini-high-empty-object-r1363-2026-11-22.json).

## November 22 — The OpenSSL repeat passed all six verifier checks in four replies

The same ROCm 10 Q2 medium MTP profile used for the latest regex trial
completed `openssl-selfsigned-cert` in 3 min 30 s. The control without the
additional square-bracket DRY breaker passed in 5 min 41 s. Gufo Q4 MTP7
recorded 10 min 44 s. The two LIE trials used the same saved executable and
original task. Fresh sampling in each trial limits attribution of the time
difference.

| Original OpenSSL measurement | Control | With the additional breaker |
|---|---:|---:|
| Verifier checks passed | 6/6 | 6/6 |
| Agent replies | 11 | 4 |
| Replies rejected by Harbor | 1 | 0 |
| Output tokens, including reasoning | 7,092 | 3,703 |
| Core decode time | 164.20 s | 86.22 s |

In the control, turn five spelled the required key `commands>`. A replay
of its 884 visible draws found identical DRY deductions under both policies.
At the physical token that emitted `>`, every candidate had zero deduction.
The new trial's four replies matched the original trajectory. Harbor
accepted all four without warnings. The server recorded zero empty endings,
exact token loops or executor failures.

The earlier full-medium OpenSSL failure had a different cause. The agent
tested its `cryptography` import successfully with `python3`. The original
verifier invoked `python` on the submitted script, which raised
`ModuleNotFoundError` on that import. Five checks passed and only the Python
script check failed. Both subsequent trials submitted scripts that used the
standard library and invoked OpenSSL. The full-suite score remains 16/19.
[Original receipts, verifier failure and fixed-token replay](development/validation/mini-openssl-object-bracket-r1362-2026-11-22.json).

## November 22 — The first submitted regex passed the original and supplemental cases

The Q2 medium repeat with `[` added to the DRY sequence breakers passed in
10 min 08 s. The preceding control took 28 min 11 s. Gufo Q4 MTP7 recorded
16 min 44 s. The largest difference came after the first reply.

| Measured on the original task | Control | With the additional breaker |
|---|---:|---:|
| First reply, core decode | 461.37 s | 464.43 s |
| Later replies, core decode combined | 1,024.98 s | 43.09 s |
| Output tokens, including reasoning | 61,864 | 20,141 |
| Reasoning tokens | 55,510 | 18,593 |
| Replies | 10 | 3 |
| Mismatches on 2,894 supplemental inputs for the first submitted expression | 228 | 0 |

The repeat wrote one literal expression. Its next command read the file and
printed three expected dates. Turns two and three confirmed completion. The
original verifier passed. The independent checks used the literal argument
of the only write. Harbor accepted all three replies and forwarded one
warning about prose before the JSON object. The opt-in object grammar permits
leading prose. No empty finish or exact token loop was recorded.

Both runs used the same saved server and original task. The rendered initial
prompts differed in the shell hostname (1,000 versus 998 tokens). The initial
target score fingerprints and random states also differed. The 18 min 04 s
gap is an observed task-time difference across two unseeded attempts.
[Native receipts, phase timings and first-submission checks](development/validation/mini-regex-object-bracket-r1361-2026-11-22.json).

Replaying four earlier GPU score rows with the current length-eight DRY
settings isolates the effect of the breaker on individual decisions. On one
date digit the correct zero went from 6.72% to 100% after filtering. In a JSON
syntax case the legal parenthesis went from 4.68% to 100%. A second date digit
already had 100% probability in both settings. The incorrect period after a
JSON escape also retained 100% in both. These four histories are distinct
from the seven copy errors in the preceding trial.
[Fixed-row sampler comparison](development/validation/mini-bracket-target-scores-2026-11-22.json).

## November 22 — Correct regex after ten turns and a measured penalty on seven copy errors

The original `regex-log` verifier awarded 1 in 28 min 11 s on the same Q2
medium MTP profile as the three recovered medium tasks. Published Gufo Q4
MTP7 took 16 min 44 s. LIE spent 21.02 s on prefill and 24 min 46 s on
decode, generating 55,510 reasoning tokens out of 61,864 output tokens. All
ten physical replies matched the Harbor trajectory. Harbor accepted each
without a parser warning. The server recorded zero exact token loops and zero
empty endings.

The first response took 7 min 41 s of decode. Its literal here-document and
the subsequent terminal readback matched byte for byte. That expression missed
148 IPv4 cases and 80 calendar cases in the existing independent controls.
At seven malformed range spellings, the deployed DRY history penalized the
token used earlier in a correct copy by 3.0625 to 9.3789 logit units. The
emitted token at each of those draws had zero deduction. Adding the square
bracket to the breaker list removed all seven deductions on the original
histories. This replay did not capture neural probabilities or an alternative
sample.

The next two proposed patterns had an invalid character range and unbalanced
parentheses. Bash subsequently reported five history-expansion errors. The
full terminal feedback reached the next physical model prompt in each checked
case. On turn seven the agent disabled history expansion, wrote and printed the
expression, then compiled it. The agent's 15 checks read the final file. Its
pattern independently passed the original log, all 396 calendar dates and
all 2,498 ASCII inputs. [Original receipt, timings, physical errors and final solution](development/validation/mini-regex-object-r1360-2026-11-22.json).

A CPU comparison using the same saved server found changed candidate scores
at 1,624 reasoning positions and 70 visible-answer positions on regex-log.
On the three passed repeats of the previously failed tasks, two visible-answer
positions on OpenSSL changed, and none on headless-terminal or Mailman. The
deduction on the actually emitted token stayed identical at both OpenSSL
positions. These counts measure exposure on fixed histories. The native task
run with the extra breaker uses a separate window.
[Four-task comparison by phase](development/validation/mini-bracket-phases-2026-11-22.json).

## November 22 — Warning sources in the native verifiers

The 19 pytest summaries recorded 591 warnings on medium and 596 on high.
In each suite, 581 came from RDFLib/pyparsing on the passing SPARQL task,
nine from dependencies used by Mailman and one from an escape sequence in
the Git verifier. All five additional high warnings came from the generated
headless application forking in a multithreaded process. The passing headless
repeat also emitted five warnings of this kind. Their presence alone cannot
explain the historical timeout.

The passing Mailman repeat had nine dependency warnings in pytest and zero
parser warnings in its 26 agent replies. OpenSSL had zero pytest warnings
and one rejected agent reply. [Verified stdout and task receipts for 41 trials](development/validation/mini-verifier-warnings-2026-11-22.json).

## November 22 — Three failed medium tasks passed in separate trials on the same LIE profile

Each repeat used the same saved Q2 server, ROCm 10, embedded MTP, medium
thinking and the visible JSON object option. The model alias and observation
directories were specific to each trial. Task checksums and the original
Harbor files matched. Each task had one unseeded attempt.

| Original task | Full LIE medium trial | LIE repeat | Verifier checks | Published Gufo Q4 MTP7 |
| --- | ---: | ---: | ---: | ---: |
| headless-terminal | Fail · 1:05:12 | Pass · 7:38 | 7/7 | Pass · 1:23:50 |
| openssl-selfsigned-cert | Fail · 4:34 | Pass · 5:41 | 6/6 | Pass · 10:44 |
| mailman | Fail · 1:09:02 | Pass · 17:04 | 3/3 | Pass · 1:06:24 |

On Mailman turn 23, Postfix rejected the subscription address. The complete
SMTP error reached the next physical GPU input. On turn 24 the agent updated
the recipient map, reloaded Postfix and reran the task's subscription helper.
The confirmation reached turn 25. The independent verifier then checked local
delivery, list creation and the join–announcement–leave sequence that had
failed in the full medium trial. Harbor accepted all 26 replies without
warnings. The core recorded 48.61 s of prefill and 573.21 s of decode.

The latest complete suites each scored 16/19. These repeats measure recovery
on the three failed medium tasks. Task timing also depends on the sampled
actions and the different quantizations used by LIE and Gufo. [Task receipts, matched settings, physical feedback and timings](development/validation/mini-three-medium-reruns-r1359-2026-11-22.json).

## November 22 — The shell prompt disappeared for 36 min 41 s in the failed medium headless trial

On turn five the model ran a recursive content search from the filesystem root,
followed by a filename search from the same root. The recorded shell echoed
the command at 116.348 s. Its next primary prompt appeared at 2,317.335 s.
The terminal echoed subsequent input, went silent for 29 min 56 s, then printed
two paths under /proc and three matching log paths. The recording does not
identify the running process at every instant. The 77 complete agent turns
inside the interval used 51,412 output tokens, 91.54 s of prefill and
1,465.90 s of decode. Those model times overlap the prompt gap.

The PTY recorded 13 actual interrupt bytes and 80 occurrences of the literal
characters `C-c` followed by a newline during the gap. On returning to the
prompt Bash reported ten literal `C-c` commands as unknown in that turn.
The original instructions described the special key and the newline convention.
The actual physical model inputs for turns 10 and 11 retained those instructions
and the complete preceding warning or parser feedback.

The two matched numerical recoveries for turn 10 both proposed the same three
key strings. The first included a newline after `C-c`, exactly as in the
original turn 11 where the PTY recorded literal text. Harbor accepted both
recovered replies. Their proposed commands were never executed. The passing
nine-turn LIE trial and Gufo's published 46-turn trial both avoided the
specific root search. [Turn timings, physical inputs, PTY recording and reference](development/validation/mini-headless-terminal-input-2026-11-22.json).

## November 22 — Recovery after two more reasoning tokens on headless-terminal

On the retained input for turn 10, both GPU runs generated the same two tokens
before sampling end of turn. Without recovery the answer was empty. Reopening
at position 5,550 preserved all 248,320 target logits. After the model's
reasoning separator, it generated 149 tokens and 450 visible bytes. The stock
parser accepted three proposed commands without warnings. The actual next
turn of the original trial proposed two different commands. This replay
executed zero commands and earned no task score. The separate C17 policy
replay selected the empty stop and left the completed reply alone. [GPU capture, native parser and closure receipts](development/validation/mini-medium-delayed-eos-r1358-2026-11-22.json).

## November 22 — Matched recovery on both archived empty medium turns

For headless-terminal turn 10 and MTEB turn 4, seed 42 reproduced an
immediate end of turn with an empty answer. The paired runs had identical
initial target logits. Accepting the model's three separator tokens and
resuming yielded 160 and 209 generated tokens respectively. The original
parser accepted three proposed commands per answer, without warnings. Both
command sequences differed from the next accepted reply in the original
trials. No command was executed in this numerical experiment. At seed 19
MTEB answered naturally. Headless generated two additional reasoning tokens
and then stopped with an empty answer. The matched protocol only intervened
at the initial position. Recovery at that later position remains unmeasured. [Matched inputs, outputs and receipts](development/validation/mini-medium-eos-resume-r1357-2026-11-22.json).

## November 22 — MTEB passed without invoking empty-reply recovery

All 17 physical outputs matched the 17 original Harbor turns. The stored
result existed and its contents passed the native ranking check. LIE reported
zero empty completions and zero token-repeat episodes. Harbor accepted every
reply without warnings. Two terminal wait commands had empty keystrokes.
The only repeated action list was the completion marker on turns 16 and 17.
No complete message, action and observation combination repeated. The earlier
full medium trial also passed (18 min 18 s), and a separate medium attempt
failed the ranking check (25 min 39 s). The current single trial took
17 min 30 s. The published Gufo Q4 trial took 34 min 07 s. [Original receipt, counters and phase times](development/validation/mini-mteb-open-eos-r1356-2026-11-22.json).

## November 22 — Core time spent on rejected replies

On the full medium run, the two empty replies eligible for recovery consumed
7.17 s of prefill and decode. Harbor rejected another 29 replies without a
JSON object (477.52 s) and one with invalid JSON (21.05 s). Headless-terminal
accounted for 27 of those 29 missing objects and 464.63 s of core work.
The other two occurred once each on nginx and OpenSSL. On high, the 13
eligible empty replies consumed 930.73 s. Eleven separate sequences contained
those 13 replies. These timings count each recorded model call once. The
time saved by a successful recovery depends on the replacement answer and
subsequent turns. [Per-category times and native retry sequences](development/validation/mini-empty-retry-cost-2026-11-22.json).

## November 22 — Empty replies after ordinary reasoning at medium effort

The two medium replies ended after 31 reasoning tokens on headless-terminal
and 67 on mteb-retrieve. Both sampled end of turn before the answer separator.
The draft-only recovery matched neither reply. Replaying the wider open-frame
condition on 401 medium and 547 high physical requests selected both medium
replies and 13 of 15 empty high replies. Every selected turn was an original
Harbor rejection. The two other empty high replies had different endings.
One had already closed reasoning and delivered two whitespace bytes. One
sampled end of turn before emitting any token.

The server and bench share the opt-in recovery. The CPU replay measures which
requests would reach it. Task reward and reply quality require model runs.
[Per-turn coverage, build and sanitizer checks](development/validation/mini-open-reasoning-eos-r1355-2026-11-22.json).

## November 22 — Original OpenSSL task passed with one recoverable field-name error

The original verifier passed all six checks in 5 min 41 s. The Python
verification script passed in the verifier environment, where the full medium
run had failed to import a dependency. On turn five the model produced valid
JSON with a `commands>` field. Harbor required `commands`, rejected the
reply, and accepted the following turn. That rejected reply used 22.37 s of
core decode. All eleven replies had visible output. The counters recorded
zero token loops and zero empty terminal waits.

The named-field error remains possible when the caller requests a JSON object
without a schema. This unseeded trial tests task recovery. The full medium
suite score is still 16/19. [Native verdict, rejected reply and timings](development/validation/mini-openssl-object-r1354-2026-11-22.json).

## November 22 — Does text after the first JSON object explain the rejections?

The original Harbor parser rejected 32 of 401 recorded medium replies and 49
of 546 recorded high replies. None of those 81 rejected replies had extra text
after a complete first JSON object. One accepted medium reply had a suffix.
The latest single headless-terminal pass had one more such warning in nine
replies. At the first whole token containing the closing brace, the parser
recovered the same action, command durations and completion flag in both
examples. The two suffixes occupied two and five additional tokens.

Stopping after the first object would have removed those two warnings in this
replay. It would have recovered zero rejected turns. One additional physical
high request had no corresponding native reply and is excluded. The more
frequent problem was failure to produce a complete object in the first place.
[Coverage and token boundaries](development/validation/mini-object-end-coverage-2026-11-22.json).

## November 21 — Original headless-terminal passed with the medium JSON-object policy

| Original headless-terminal trial | Wall time | Agent turns | Parser rejections | Task reward |
|---|---:|---:|---:|---:|
| Full medium suite, DRY length 8 | 1:05:12 | 135 | 29 | 0 |
| Earlier single task, DRY length 11 | 4:39 | 7 | 0 | 1 |
| New single task, DRY length 8 and visible JSON-object constraint | 7:38 | 9 | 0 | 1 |

The new trial passed all seven verifier checks, including command cancellation,
which had failed in the full suite. The nine replies had no empty answer or
detected token loop. Harbor issued one warning on the third reply. After the
complete JSON object, the model emitted another closing bracket and brace.
The relaxed object grammar allows this suffix. The original parser accepted
the action. The full-suite scores remain 16/19 at both medium and high.

The plan reviewer had inherited the earlier trial's DRY settings and exited
one. A local replay against the frozen settings passed after verifying the
365 collected hashes. A fresh external check verified release. The native
verifier result, failed review and first external check remain in the evidence.
One unseeded trial does not isolate the effect of the constraint on wall time
or task reward. [Task receipt, timings and independent checks](development/validation/mini-headless-object-r1353-2026-11-21.json).

## November 21 — Premature stops in headless-terminal at medium thinking

Stock Harbor rejected 29 of 135 replies on the failed medium run. Those replies
accounted for 488.219 seconds of measured core prefill and decode during a
3,912.160-second task. There were also 19 warnings on accepted replies and 31
terminal wait calls with empty keystrokes.

Five saved GPU target rows were replayed with their physical prompt and prefix
at the original sampling settings. At seed 42 the unconstrained sampler
reproduced all five archived draws. The JSON object constraint selected a
newline at four premature ends and preserved the originally selected token in
the fifth case. The MTP target verifier rejected both injected stop IDs at
each position. This checks a single decision per position. The outcome of an
original scored attempt must be measured separately.
[Per-position decisions and native task costs](development/validation/mini-headless-json-frontiers-2026-11-21.json).

## November 21 — Recovering on the GPU after the model actually selects end of turn

Three high-thinking histories were reconstructed on .157 with the original model
and input tokens. Each untreated control sampled end of turn and returned zero
bytes. Each treated arm sampled the same stop, reopened the committed sequence,
and reproduced the starting target logits byte for byte for all 248,320 tokens.
It then consumed the three model-defined separator tokens and sampled an answer.
Stock Harbor accepted all three answers without a parser warning.

| Source turn | New answer tokens | Visible answer bytes |
|---|---:|---:|
| regex-log 10 | 648 | 1,722 |
| build-cython-ext 19 | 201 | 649 |
| build-cython-ext 25 | 214 | 693 |

Each continuation matched the sampled IDs of the earlier same-seed experiment
that closed reasoning before the stop. None reproduced the subsequent native
retry's complete action. The test ran zero generated commands.

Across the two complete scored suites, a CPU replay found the production trigger
eligible on six of 547 high requests and zero of 401 medium requests. Medium's
two empty replies occurred on headless-terminal and mteb-retrieve. The historical
medium and high scores both remain 16/19. [Replays and receipts](development/validation/mini-draft-eos-resume-r1352-2026-11-21.json).

## 2026-11-21 — Recovery after a hidden JSON draft at end of turn

The shared core can commit the model's reasoning separator after a sampled end
of turn on a complete hidden JSON draft. The model generates the visible reply.
A CPU replay of six archived empty high-thinking turns recognized all six
boundaries from their original token IDs. Four focused tests passed in normal
and sanitizer builds, including AR and MTP lifecycle coverage. The Qwen HIP
server compiled with GPU visibility masked. The option defaults to off. The
last full Mini runs scored 16/19 each at medium and high.
[Native boundary and build evidence](development/validation/mini-terminal-draft-recovery-r1351-2026-11-21.json).

## November 21 — Reproducing empty replies after a complete hidden draft

Three original high-thinking turns ended with the end-of-turn token while their final JSON drafts were still in reasoning. On Strix Halo, a replay of each exact physical history reproduced the archived full target vocabulary row byte for byte. It rebuilt a checkpoint at the recorded cache boundary, using the original physical prompt. The raw end-of-turn probabilities below precede penalties and sampling filters.

| Original turn | Raw end-of-turn probability | Unchanged history, seeds 42 and 19 | Three-token reasoning close, seeds 42 and 19 |
| --- | ---: | --- | --- |
| regex-log 10 | 99.9888% | Two immediate stops, zero bytes | Two accepted replies, one parser warning |
| build-cython-ext 19 | 99.9488% | Two immediate stops, zero bytes | Two accepted replies |
| build-cython-ext 25 | 99.9960% | Two immediate stops, zero bytes | Two accepted replies |

Only the three-token separator differed within a pair. No JSON grammar constrained either arm. Each treated continuation sampled a fresh answer of 200–648 tokens. One of six reproduced the command sequence, durations and completion flag in the hidden draft. All six differed from the next accepted action in the original trajectory. Those original retry requests also had a different input, including Harbor’s parser feedback. The experiment ran zero generated commands and added zero scored tasks.

This localizes the empty response to the model’s end-of-turn decision on these three histories. The evidence supports testing recovery at that boundary. Its effect on task correctness remains open. The last complete runs scored 16/19 at both medium and high thinking. [Matched continuations and release receipt](development/validation/mini-hidden-eot-continuations-r1350-2026-11-21.json).

## November 21 — Reserving the last 512 tokens at the Cython context limit

The original Cython request consumed all 246,432 output tokens in reasoning, with 89 min 55 s of core decode. Its next request recovered by editing the NumPy compatibility script. That accepted repair occupied 630 physical tokens after the answer separator. Replaying its first 512 answer tokens yielded a parser rejection.

Four original-weight continuations resumed the first request at reasoning token 245,917 with the same earlier physical prompt and history. The two controls spent all 515 remaining positions in reasoning and produced zero visible bytes. Closing reasoning with the model's three-token separator left 512 positions for a new answer.

| Seed | Newly sampled answer tokens | Stock Harbor result | Proposed action |
| --- | ---: | --- | --- |
| 42 | 127 | Accepted | Print a status marker |
| 19 | 281 | Accepted with warnings | Send two interrupts, a newline, then print a marker and the working directory |

Neither response proposed a source edit or claimed task completion. The late reserve recovered a visible action in both samples. It did not recover the time already spent in reasoning or demonstrate a successful repair. The archived early close at token 1,551 produced source edits for both of these seeds. The original task passed with the native retry. No command from the four continuations was executed or scored.

Across the two historical full suites, 893 of 948 physical replies closed reasoning after emitting at least one reasoning token. Of these, 891 used exactly the three token IDs supplied by the intervention. Another 39 replies closed immediately and 16 never emitted the close token. This checks the separator against spontaneous output. The position of an intervention remains a separate choice. [Physical replay, source retry, cohort counts and verified release](development/validation/mini-cython-late-reserve-r1349-2026-11-21.json).

## November 21 — Commands in six hidden drafts and their native retries

Six high-thinking replies ended naturally after a complete JSON draft in the reasoning channel. Each delivered zero visible bytes. Stock Harbor rejected all six and executed zero commands on those turns. The offline comparison joined each draft and its next parser-accepted response to the original physical tokens and native trajectory. Only one draft matched the later command inputs, order, durations and completion flag. Ignoring durations gave the same one match. It occurred in `extract-elf`, whose final verifier awarded zero.

In all six cases the next HTTP request carried an empty assistant message and the same 176 bytes of native parser feedback. None of the six requests included the complete hidden draft. The six recovery sequences generated 7,260 additional tokens and spent 191.865 seconds in core decode, including one intervening rejected reply. The original task verifier did not evaluate any hidden draft. Forwarding hidden reasoning to the agent would change five of these six observed actions. [Per-turn counts, action digests and original outcomes](development/validation/mini-hidden-draft-retries-2026-11-21.json).

## November 21 — Closing reasoning after a correct regex draft

The first complete passing pattern identified in the second recorded reply ended at output token 18,091. Two original-weight continuations from that exact prefix consumed 2,048 more tokens each with reasoning still open. Asking the model to finish its reasoning at that same point produced two visible replies, in 974 and 449 tokens. Stock Harbor accepted both. Both proposed working on day-of-month fragments. Neither action delivered the complete pattern to the requested file. In both replies at least one 30-day expression omitted days 10, 11, 19, 20, 21 and 29.

The prefix was selected retrospectively using the verified original log and held-out inputs. Finding a correct solution inside recorded reasoning therefore does not establish when the server should stop reasoning, or whether the next action will deliver the solution. Twelve continuations across R1347 and R1348 produced six parser-accepted replies when closed and six still-thinking controls. These are single-reply diagnostics. The original full task passed in 25:59. [Per-seed commands, component checks and receipts](development/validation/mini-regex-correct-draft-r1348-2026-11-21.json).

## November 21 — An 8,192-token reasoning budget on the two slow regex-log replies

The first two responses used 22 min 33 s of core decode in the 25 min 59 s original trial. The second response already contained a pattern passing the original log, all 396 calendar checks and all 2,498 ASCII checks in a fenced draft at token 18,091. The exact expression eventually written in turn three was also present in turn two by token 27,461. The expression actually sent in turn two acquired one extra space at byte 187. It missed all 366 valid calendar cases and failed the original log.

In the first visible reply, three references used `OCLET` for `OCTET`. The archived repetition penalty applied zero adjustment to every candidate at each of those three draws and at the draw that inserted the space in turn two. The independent sampler replay agreed on all four rows. These checks isolate the four spelling decisions only.

On the original Q2 weights, two fresh seeds resumed each captured turn after exactly 8,189 generated reasoning tokens. In four control continuations, reasoning was still open after another 2,048 tokens. Supplying the three Qwen close tokens yielded four replies that stock Harbor accepted, after 211 to 800 new tokens. One proposed writing an uncompilable expression. One printed another uncompilable expression. Two proposed inspecting the filesystem or printing an IPv4 component. This gives direct evidence of earlier answers on matched prefixes and leaves end-to-end task correctness open. [Per-seed outcomes, original patterns and verified release](development/validation/mini-regex-matched-budget-r1347-2026-11-21.json).

## November 21 — Constrained MTP target sampling on three archived turns

The Qwen target sampler can read the vocabulary mask and the current penalty history directly while ranking a constrained distribution. This removes a request-state clone per call and a 993,280-byte float row from each dense call on this vocabulary. The speculative draft still has its own sampler. The local replay matched ordered probabilities bit for bit, reproduced each archived first draw and rejected the two prohibited end tokens in the simulated proposals.

| Saved turn | Baseline dense ranking (ms/call) | Updated dense ranking (ms/call) |
| --- | ---: | ---: |
| SQLite 8 | 1.945 | 2.010 |
| nginx 3 | 1.915 | 1.505 |
| Cython 36 | 3.216 | 2.176 |

Each entry is the median of four batches of 96 CPU calls on one core. SQLite took longer in this comparison. Four focused tests passed in both normal and sanitizer builds. The effect on a full Mini task and the frequency of empty replies remain unmeasured. [CPU replay, timings and source hashes](development/validation/mini-constrained-ranking-r1346-2026-11-21.json).

## November 21 — Can two previous replies predict the required JSON fields?

The local replay matched 1,034 physical model replies to their original Harbor turns in five runs. Harbor accepted 952. Of the 82 rejected replies, 51 lacked a JSON object, 17 had an empty visible answer, eight had invalid JSON, five lacked required fields and one used an object where an array was required. Two additional model calls had no corresponding agent turn and are outside these counts.

All 1,034 native HTTP requests supplied only `model` and `messages`. The replay used only the last two assistant messages in each incoming HTTP request to predict field names and types. Of 952 accepted replies, 769 had earlier fields available for comparison. Requiring every recurring field would have flagged five of the six field errors. It would also have rejected a valid `headless-terminal` reply because the two previous replies had included optional `task_complete`. Checking only the types of fields present would have flagged the one wrong-type reply and zero accepted replies. These counts describe the saved bytes. They do not measure the answers a constrained model would generate.

For Cython turn 18, inserting two brackets around the original command object made Harbor accept a request to uninstall pyknotid with a warning about trailing text. On turn 19 the actual retry instead requested an editable installation. The audit executed zero commands. Keep the original rejection visible and leave historical field inference and automatic object wrapping out of the serving path. [Per-cohort counts and native command comparison](development/validation/mini-history-shapes-2026-11-21.json).

## November 21 — Original Cython task with the repeated-draft policy

The original `build-cython-ext` verifier passed all 11 checks in one attempt on Strix Halo. Harbor recorded 22 min 38 s from trial start to finish with medium thinking, embedded MTP and ROCm 10. All 25 agent turns matched the saved physical model outputs. The parser accepted all 25 without warnings. There were zero empty replies, detected token loops or repeated terminal input/feedback cycles.

The runtime forced zero reasoning-close tokens. A replay of this trial's 25 outputs found zero adjacent drafts at every tested MTP alignment. The trial therefore demonstrates ordinary execution with the option enabled. Direct evidence about the intervention on the historical stalled request is in the preceding CPU replay and original-weight continuations.

| Same original task | Wall time | Core decode time | Terminal waits requested |
| --- | ---: | ---: | ---: |
| LIE Q2 with repeated-draft policy, R1345 | 22:38 | 8:03 | 616.6 s |
| Earlier LIE Q2, R1336 | 25:08 | 9:08 | 705.8 s |
| Published Gufo Q4 | 1:34:07 | — | — |

The two LIE trials followed different sampled trajectories. R1345 generated 19,513 tokens versus 22,166 in R1336. Requested terminal waits describe the arguments that Harbor received. The actual trial time comes from the native task receipt. [Per-turn checks, core rates, historical references and release verification](development/validation/mini-cython-draft-scored-r1345-2026-11-21.json).

## November 21 — Native close at the second reasoning draft

The optional shared-core policy found the Cython job 11 boundary at exactly output token 1,551 in all eight replayed alignments. It found zero matches in the other 1,047 original requests. The matching request needed 736–743 one-token steps in the second draft. Across all the other requests together the detector requested at most five extra single steps for a given alignment. These are replayed dispatch widths. New sampled trajectories and real MTP wall time require separate measurements.

Normal and ASan/UBSan CTest covered strict parsing, malformed and out-of-bounds drafts, the stale-match guard, AR and MTP life cycles, room for a complete close and answer, and configuration parity between the server and bench. The policy defaults off. [Per-scope requests and physical trigger positions](development/validation/mini-native-draft-boundary-r1344-2026-11-21.json).

## November 21 — Effect of the MTP commit position on Cython repair

LIE can first request a reasoning close at the next committed decode boundary. An eight-token MTP burst can extend seven tokens past the end of the draft. The original trial retained the physical IDs but omitted individual burst boundaries. R1343 therefore sampled each possible delay using the same model, original prompt, original continuation prefix and two seeds. The previous R1342 experiment covers the zero-token delay. At delay seven the open controls each exhausted 2,048 generated tokens with zero answer bytes.

| Additional original tokens before closure | Seed 42 | Seed 19 |
| ---: | --- | --- |
| 0 (R1342) | Full source edit | Full source edit |
| 1 | Changed zero files | Full source edit |
| 2 | Full source edit | Left six integer aliases |
| 3 | Full source edit | Full source edit |
| 4 | Full source edit | Called undefined `re.seb` before the first write |
| 5 | Full source edit | Full source edit |
| 6 | Full source edit | Full source edit |
| 7 | Full source edit | Full source edit |

“Full source edit” means the literal substitutions reproduce the same bytes as both zero-delay samples on all 47 package sources of the observed pyknotid 0.5.3 commit. The edit removes 32 obsolete NumPy names on 30 lines in 11 files. The literal replacements in the two historical reasoning drafts at tokens 808 and 1,551 also produce these exact bytes. The original request spent 5,395 s in decode and returned no visible reply. The two expressions that differ from the native retry are discussed below. All 14 delayed close samples stopped naturally within 494–843 new tokens and produced a response that the original Harbor parser accepted. One response contained text outside its JSON. Eleven of the 14 proposed the full source edit. At delay one the seed-42 expression over-escaped its pattern and matched no targeted name.

Accepting an answer at the next available MTP boundary fixed the empty output in these samples. The source comparison exposed three incomplete or invalid repairs among those accepted responses. The study covers one historical request, reconstructed penalty history and fresh seeds. It did not execute generated commands, exercise production burst scheduling or produce a new task reward. The late-close behavior remains unpromoted. [Per-position outputs, upstream-source replay and release receipts](development/validation/mini-cython-draft-burst-r1343-2026-11-21.json).

## November 21 — Cython continuations at the second structured draft

The original Cython request contained the terminal's Python error and printed a second complete repair draft inside reasoning by output token 1,551. Its first exact-cycle alert occurred at 28,838. R1342 compared four original-weight continuations at the earlier boundary. Every arm shared the original 15,712-token prompt and 1,551 output IDs. The close arms supplied the three existing reasoning-close IDs before sampling. Each arm had 2,048 new output tokens available.

| Seed | Continue reasoning | Close at the draft |
| --- | --- | --- |
| 42 | 2,048 tokens, no visible answer | 650 tokens, one accepted command |
| 19 | 2,048 tokens, no visible answer | 696 tokens, one accepted command |

Both close arms proposed rewriting and running the repair script. Each proposed script parsed as Python and contained 12 compilable NumPy alias substitutions. All 12 intended aliases mapped to the expected spelling in each arm. Seed 42 also changed four legal names, including `np.floating` to `np.float64ing`. Seed 19 preserved all 12 legal control names. A static replay then applied their literal replacements to the 47 Python and Cython sources at the exact upstream commit recorded in the trial. Both samples produced byte-identical edits on this source. They changed 30 lines across the same 11 files as the original agent retry, removed all 32 targeted legacy names, and preserved the other observed NumPy member names. Compared with the native retry, two expressions in the samples use NumPy integer conversion for rounded node indices where the retry uses Python integer conversion. Another line differs only in spacing. The candidates have no build or task-verifier result. [Pinned source comparison](development/validation/mini-cython-pyknotid-source-repair-2026-11-21.json). The earlier sampled closures at token 28,838 returned a search or a working-directory query.

A CPU replay across 1,048 hash-verified requests also tested a rule independent of Harbor field names. It looked for two complete JSON objects starting on separate lines, separated only by JSON whitespace, with the same keys and value types. The only hit was this Cython request at tokens 808 and 1,551. It hit none of the 1,016 requests with a visible response and missed the other nine that exhausted their output without an answer. This measures the frequency of the pattern in these requests. A serving implementation would also need to act at an actual committed MTP burst boundary. [Replay and per-scope counts](development/validation/mini-adjacent-objects-2026-11-21.json).

[Four continuations, original parser results, literal substitutions and closure](development/validation/mini-cython-second-draft-r1342-2026-11-21.json).

## November 21 — Repeat of regex-log with medium thinking and a 1,024-token loop period

Stock Harbor awarded 1.0 in 25 min 59 s. All five physical responses matched the native trajectory. Harbor accepted all five and warned on three about text before the JSON object. It also warned about a missing command newline in turn one. The model twice wrote a script with an undefined `OCLET` name and sent two interrupts at a ready shell. The next physical prompt contained the complete 1,110-byte native feedback including the misspelling. The replacement script in turn two required an unintended space between the last two IPv4 octets. Its own terminal checks printed four failures. In turn three the model corrected the separator and all 16 of its printed checks passed.

The first two responses took 8 min 19 s and 14 min 15 s of core decode. The five responses used 55,015 reasoning tokens among 58,722 generated tokens. No exact loop, forced closure, empty reply, failed inference or parser rejection was recorded. Exact-loop detection had no trigger on this long trajectory.

| Original regex-log trial | Native time | Reward | Invalid dates accepted in 396 separate calendar checks |
| --- | ---: | ---: | ---: |
| LIE Q2, medium, R1341 | 25:59 | 1 | 0 |
| LIE Q2, medium, 8,192 reasoning tokens and additional DRY breaker, R1317 | 6:41 | 1 | 4 |
| Published Gufo Q4 MTP7 | 16:44 | 1 | 0 |

The final R1341 pattern also passed all 2,498 existing ASCII probes. R1317 accepted the 31st of April, June, September and November. The three profiles and sampled trajectories differ. This single task supports the observed time and quality differences. Their cause remains open.

[Original reward, physical turns, timings and calendar checks](development/validation/mini-regex-loop1024-r1341-2026-11-21.json).

### A02 — stop before a plain-text answer

Seed 43 exposed a natural stop while reasoning was open in the original
nginx turn. LIE now has an opt-in that withholds model stop tokens until the
reasoning marker closes and answer text begins. Harbor can send the same
request body. Local tests cover a split close marker, whitespace, two stop
IDs, speculative state copies, an exhausted output budget, text without
thinking and an existing tool request. The native sampler and core fixtures
passed in normal and ASan/UBSan builds. A byte replay of the four retained
GPU outputs held the stop at token 93 for the empty seed-43 text but allowed
the stop at all three observed nonempty endpoints.
[Archived endpoint results](development/validation/mini-nginx-reasoning-answer-host-2026-11-21.json).
The option is off by default. Four original-weight plain-chat requests
subsequently tested it on the exact 5,843-token nginx input. Both controls
reproduced the physical output of the earlier server build. At seed 43
both arms generated the same first 93 reasoning tokens. The control then
stopped with an empty answer in 7.33 s. The guarded request finished in
11.38 s with 241 tokens and 553 visible bytes. Harbor's original parser
accepted the completion declaration, matching the next action from the
archived trial. At seed 42 all 230 tokens matched between arms and the
two replies took 10.63 and 10.67 s. All four used embedded MTP, recorded
zero cache hits and had zero detected token loops.
[Per-request counts, timings, parser outcomes and receipts](development/validation/mini-nginx-stop-policy-r1327-2026-11-21.json).

One original Mini `nginx-request-logging` trial then ran with the option,
medium thinking and embedded MTP on ROCm 10. It passed all eight verifier
checks in 219.79 s. Harbor accepted five agent turns with zero parser
warnings. LIE counted zero empty answers and zero token loops. The last
two turns declared completion as part of Harbor's confirmation exchange.
Core rates were 1,204.99 prefill and 43.88 decode tokens/s.
The previous unguarded medium trial took 189.54 s over three turns. The
published Gufo Q4 trial took 375.86 s. The trials followed different
trajectories and their wall times include commands and verification.

The frozen LIE reviewer failed to import a trace-reader dependency. A
local replay using the matching reader passed on the collected artifacts.
The initial external check found ports 8000 and 19880 temporarily
unavailable for binding. Both were bindable on recheck, the original
external checker passed and all 351 artifact hashes verified. The two
initial failures remain in the receipts.
[Original reward, checks, turns, rates and review records](development/validation/mini-nginx-answer-r1328-2026-11-21.json).

Two more original empty turns were reproduced on the GPU with embedded
MTP. Each pair started from the same physical prompt, generated reasoning
prefix and fresh sampling seed. The raw next-token scores matched the
previous capture bit for bit. Switching on the answer guard changed the
result in both cases.

| Original turn | Guard off | Guard on | What Harbor could do next |
| --- | --- | --- | --- |
| SQLite with gcov, turn 8, seed 19 | Immediate stop, empty answer | 1,680 new tokens, 430 answer bytes | Parsed one command. It differed from the command in the original recovery. |
| Build Cython extension, turn 36, seed 42 | Immediate stop, empty answer | 79 new tokens, 333 answer bytes | Parsed a completion declaration. The original trial still needed a source edit. |

The physical Cython prompt contained the pytest summary of one failure
and 17 passes, including the `KeyError` for `pos`. The original trial
reached 18 passes at turn 38 after the edit at turn 37. The guard fixed
the premature stop at these two sampled positions. Cython still shows a
task-correctness error. These four diagnostic continuations executed zero
generated commands and added zero scored trials. All four had zero detected
token loops. [Physical inputs, timings and reviewed outputs](development/validation/mini-answer-continuations-r1329-2026-11-21.json).

The stock SQLite task then passed all three verifier checks on the same
server binary as the R1336 Cython trial. Both SQLite runs used medium
thinking, embedded MTP and a 64-token DRY history.

| SQLite measurement | Earlier medium (R1260) | Object and loop guards (R1337) |
| --- | ---: | ---: |
| Native trial time | 9 min 15 s | 5 min 38 s |
| Agent execution | 412.12 s | 255.14 s |
| Turns matched to physical generation | 17 | 10 |
| Terminal commands | 25 | 20 |
| Empty answers rejected by Harbor | 1 | 0 |
| Generated tokens | 4,430 | 2,835 |
| Core prefill / decode (tokens/s) | 1,126.57 / 38.26 | 1,126.54 / 38.19 |

The old turn 8 stopped after 192 tokens with reasoning open and zero
visible bytes. R1337 recorded zero parser warnings, exact loops and
forced reasoning tokens. Fewer turns and generated tokens account for
part of the shorter wall time. The runs followed independently sampled
trajectories. The published Gufo Q4 SQLite trial took 15 min 38 s.
The fixed-prefix replays isolate the early-stop behavior. The stock
task measures success on a new trajectory. Output-limit exhaustion and
the correctness of generated commands remain separate open questions.
[Native phase timings, verifier checks, per-turn audit and receipts](development/validation/mini-sqlite-scored-guard-r1337-2026-11-21.json).

**Output length while thinking.** An offline check compared a 512-token
answer reserve to all 1,043 physical task requests in six recorded runs,
including requests absent from the agent trajectory. It reached nine
16,384-token replies in R917 and one 246,432-token Cython reply in R1332.
Each had ended at its length limit with every output token in reasoning.
The first differing token would occur at offsets 15,869 and 245,917
respectively. The other 1,033 requests stopped or closed reasoning earlier.
These include every request in the R1094 medium and R1118 high suites.
In those two suites, 179 of the 932 naturally stopped replies with both
channels used more than 512 tokens after reasoning. A reserve guarantees
room to start the answer. The space needed to finish it varies by turn.
The replay measures which original generations would change. A new
generation is required to measure the answer, task result and elapsed time.
[Physical counts, affected requests and receipt hashes](development/validation/mini-answer-reserve-exposure-2026-11-21.json).

R1338 exercised the reserve on original weights with ROCm 10, medium
thinking and embedded MTP. Four application probes used a 512-token output
limit with 480 tokens reserved. Each generated the full three-token
reasoning close at offset 29. The cold request matched the control's
7,347 input tokens and first 29 output tokens with seed 42 and zero cache
hits. The candidate returned 757 visible bytes and the control returned
740. Both reached the output limit. Each server's subsequent probes used
its own conversation history.

In the separate stock SQLite task the reserve triggered on zero of 11
requests. Harbor accepted all 11 replies and the three verifier checks
passed. The task took 436.73 s, compared with 338.21 s for R1337. The
current run generated 1,647 more tokens, including 1,528 more reasoning
tokens. The two independent trajectories do not isolate a speed effect.
Whether the reserve produces a usable answer on an originally empty
length-limited request remains open.
[Both scopes, verifier outcomes, timings and physical probe results](development/validation/mini-sqlite-answer-reserve-r1338-2026-11-21.json).

The production loop detector identified an exact reasoning cycle in four
of the ten length-exhausted replies before the 512-token reserve boundary.
Replaying the same 1,043 physical requests (2,605,517 tokens) with the
supported maximum period of 512 added three alerts. All three occurred in
reasoning on R917 requests that exhausted the output limit. The 948 requests
in the complete medium and high suites produced the same alerts at both
settings. Each new cycle persisted through every possible end of the next
eight-token MTP burst.

| R917 job | Exact period | Tokens emitted at first alert | Output positions left at latest burst boundary |
| --- | ---: | ---: | ---: |
| 8 | 321 | 10,983 | 5,394 |
| 9 | 387 | 3,091 | 13,286 |
| 14 | 471 | 3,967 | 12,410 |

This makes `--loop-detection close-reasoning --loop-max-period 512` a
candidate for earlier intervention in seven of the ten recorded failures.
The other three still warrant the output reserve. The replay establishes
the trigger position. Answer quality and time saved require generation.
[Physical requests and both detector settings](development/validation/mini-loop-256-512-2026-11-21.json).

A subsequent replay used the same archived requests to check longer
exact cycles. Of the ten length-exhausted reasoning replies, the core
could have intervened before the 512-token answer reserve in four at
maximum period 256, seven at 512, and all ten at 1,024. The three
previously missed requests entered cycles of different lengths.

| R917 job | Exact period | Tokens at first alert | Output positions left after allowing a full MTP burst |
| --- | ---: | ---: | ---: |
| 6 | 817 | 6,320 | 10,057 |
| 10 | 695 | 6,883 | 9,494 |
| 11 | 646 | 4,165 | 12,212 |

At 1,024 there was also an earlier alert on job 8. Every extra alert at
this setting occurred on a reply that exhausted its budget. At 2,048
the detector also identified a later 1,594-token cycle in job 6 and a
1,209-token cycle in job 30, which eventually closed reasoning and
generated a visible answer. Neither wider setting added any alerts to
the 948 requests in the full medium/high suites. All repeated spans were
independently checked against the captured physical IDs.

The shared C core supports the wider periods via `--loop-max-period`.
For the next original-model comparison the candidate is 1,024 with
`--loop-detection close-reasoning`. A synthetic 817-token cycle triggered
the provider's complete close sequence and continued into a visible answer
through the ordinary AR and MTP core paths. Original-model answer quality
and seconds saved remain unmeasured at this setting.
[Archived comparisons and committed-burst bounds](development/validation/mini-long-loop-periods-2026-11-21.json).

The separate Cython late-boundary replay now fits the original context
exactly. R1332 used 15,712 prompt tokens and 246,432 reasoning tokens.
At output offset 245,917 there are 515 positions left. Forcing the three
closing IDs leaves 512 positions for the answer. The continuation client
previously required 17 spare positions for follow-up measurements that a
continuation never runs. The corrected client accepted both arms at two
seeds in GPU-masked input checks and rejected all four one-token overruns.
The replay cold-prefills earlier reasoning and forces the last 64 history
tokens. The original request had 12,288 cached prompt tokens and its RNG
state is unavailable. Generation at this late boundary remains pending.
[Case identities, positions and validation outcomes](development/validation/mini-cython-length-boundary-2026-11-21.json).

Stock Terminus asks the model to confirm its first completion declaration.
Across the 15 selected-medium trials with an agent trajectory, each follow-up
request contained the same terminal observation Harbor recorded. Its physical
prompt contained the confirmation question in the final user turn. All 15
agents confirmed. The verifier awarded one to 13 and zero to two.
Those 15 follow-ups used 6,819 output tokens and 172.33 seconds of core decode
in total. Two follow-ups also issued commands. A repeated completion mark alone
therefore cannot identify an agent loop or predict the score.
[Original receipt hashes and per-task confirmation turns](development/validation/mini-completion-confirmations-2026-11-21.json).

An original `build-cython-ext` trial then used the answer guard, medium
thinking, embedded MTP and ROCm 10. The agent continued after pytest
reported one failure. Pytest showed 18 passes at turn 30. The model
declared completion at turn 32 and confirmed at turn 33. Harbor independently
passed all 11 verifier checks, including the repository tests.

| Cython profile, one original trial each | Wall time | Agent turns | Empty replies | Parser rejections |
| --- | ---: | ---: | ---: | ---: |
| Selected LIE medium | 43 min 20 s | 40 | 1 | 1 |
| LIE medium, 8,192 reasoning tokens | 34 min 32 s | 35 | 0 | 2 |
| LIE medium, answer guard | 24 min 25 s | 33 | 0 | 1 |

The guarded trial generated 25,248 tokens. Core prefill and decode measured
1,179.64 and 40.29 tokens/s. Harbor recorded 79 commands requesting 533.4 s
of terminal waits. The selected medium trial generated 53,928 tokens and
requested 889.7 s of waits. Fresh sampling and different agent trajectories
limit attribution of the wall-time difference. Published Gufo Q4 passed
the same task in 94 min 7 s.

At turn 27 the 627 visible bytes decoded from the GPU output matched the
text Harbor rejected. A string contained a literal newline at byte 594.
Generation also stopped before closing the commands array and outer object.
In an offline copy, escaping the newline and adding `]}`
preserved the two command arguments and gave the stock
parser a valid object. Harbor executed zero commands on the rejected turn
and accepted two newly generated commands at turn 28. The task recorded
zero token-loop episodes, zero scheduler failures and zero repeated
message/action/observation sequences.

The original workload review passed. The initial external check exited 1
when neither service port could be bound. The same check later exited 0,
with both ports available, the keeper absent and two empty process-group
and KFD scans. All 464 artifact hashes verified.
[Original receipts, verifier checks and physical parser diagnosis](development/validation/mini-cython-answer-r1330-2026-11-21.json).

With the optional embedded-object policy, the LIE sampler rejected the literal
newline at answer byte 594 in a host replay of Cython turn 27. Across the
298 archived replies the grammar accepted all 291 stock-parser successes,
including three with prefatory text. The other six syntax or empty-answer
cases were rejected or incomplete. A seventh reply passed JSON syntax but
omitted task fields. The replay measures the original bytes and cannot predict
which replacement token the model will sample.
[Replay counts and offsets](development/validation/mini-prefixed-object-cohort-r1331-2026-11-21.json).

Two earlier full Mini runs supplied 947 additional original agent turns for a
compatibility check. Each turn was matched to the physical prompt and output
token counts, then its decoded answer and reasoning were checked against the
native trajectory. The high-effort run also recorded one backend request
without a corresponding native turn, which is excluded below.

| Archived run | Stock replies | Accepted by Harbor and grammar | Rejected byte | Stop held on incomplete reply | Complete JSON missing fields |
| --- | ---: | ---: | ---: | ---: | ---: |
| R1094 medium | 401 | 369 | 4 | 28 | 0 |
| R1118 high | 546 | 497 | 14 | 30 | 5 |

The stock parser rejected 81 replies. The new grammar blocked a recorded byte
in 18 replies and withheld natural stop at the saved endpoint in another 58.
All 866 stock-parser successes remained possible. Checking the full Qwen
vocabulary at the three control-character errors from the separate 298-reply
replay confirmed that the literal tab or newline token was masked and a token
for its JSON escape remained eligible.

All five high-effort objects with missing fields and the separate Cython
budget-8192 example received the original instructions for `analysis`, `plan`
and `commands` in the physical prompt. The first user message matched the HTTP
body after trimming its 41 trailing whitespace bytes in each case. These six
omissions occurred despite the field instructions reaching the model. An
original GPU trial is needed to measure what the model generates after a token
is blocked. [Results and original receipt hashes](development/validation/mini-object-grammar-stock-suites-2026-11-21.json).

In six archived missing-field failures, the omitted keys also remained absent
from nested objects and from alternative capitalizations of the top-level keys.
The replies contained no subsequent complete object that Harbor could select.
Harbor executed zero commands on these six turns and accepted the immediately
following reply in five cases.

Three recorded requests reached LIE’s 8,192-token reasoning budget, one each
in Cython, regex-log and the batching scheduler. At each forced-close boundary,
the object grammar accepted the physical close-marker IDs, withheld natural
stop and allowed the answer to start with an object. It also accepted all
three complete answers that the stock Harbor parser had accepted. In the
longest reasoning turn of the previous Cython trial, the nonempty and object
policies allowed exactly the same vocabulary IDs at all 6,637 positions
through the close marker. Both allowed the standalone close at every position.
This CPU
replay establishes compatibility for these recorded paths. Timing and task
quality with both controls enabled require fresh model generation.
[Original reply hashes and replay outcomes](development/validation/mini-object-budget-compatibility-2026-11-21.json).

In an original medium Cython trial with the embedded-object policy, the
seventh request received a Python regular-expression error from the sixth
turn. At 14:04 UTC the server had generated 180,340 tokens on this request.
An exact 130-token sequence had repeated 1,123 times in reasoning and was
still repeating. There was one active request, one established HTTP connection
and zero queued requests or blocked outputs. The server reported four
reasoning-loop episodes and zero answer-loop episodes at this point. The
selected DRY history covers 64 tokens and the loop detector only reports.

The request subsequently exhausted its 262,144-token context. The prompt
used 15,712 tokens. All 246,432 generated tokens went into reasoning. Core
prefill took 2.84 s and decode took 5,395.24 s. The saved output IDs contain
1,631 complete copies of the final 130-token sequence, followed by the first
101 tokens of another copy. The next HTTP request carried an empty assistant
message and stock Terminus's output-length warning. That retry generated 693
tokens and became agent turn seven in Harbor's trajectory. The preceding
246,432-token request has no separate trajectory step. Counting only recorded
agent steps misses almost 90 minutes of model work in this trial.

On a full cycle well inside that run, the selected 64-token DRY history
penalized zero of 130 positions. Increasing the history to 256 tokens
penalized 16 positions. A 1,024-token history penalized those same positions
with the same range of logit deductions, from 5.36 to 87.96. The independent
sampler reproduced all 390 deductions on the fixed physical history.
Generating a different continuation requires a fresh sample.

Changing only DRY history from 64 to 256 broke the observed 130-token
cycle on both tested seeds. Four cold GPU continuations used exactly the
same 51,053 physical IDs. The first 50,013 were processed as prefill and
the final 1,040 as forced decode. The paired raw next-token logits matched.
At 64 both seeds reproduced the next 1,024 original tokens exactly.
At 256 the first difference came after 34 tokens for seed 42 and 35 for
seed 19. Neither new sequence contained four exact repetitions spanning
at least 128 tokens (periods 1–512). All four reached the 1,024-token
limit with reasoning still open. The original KV state and RNG were not
restored. A separate replay found that the wider history also increased the
deduction on 151 of 9,085 emitted answer tokens across 17 of 30 parser-accepted
Cython turns. These counts describe changes to token scores on saved replies.
[Paired continuations, original-turn exposure and release receipts](development/validation/mini-cython-dry-cycle-r1333-2026-11-21.json).

The original Cython trial with a 256-token DRY history passed all 11 checks in
27 min 19 s. All 32 model requests matched recorded agent turns. LIE counted
zero token loops, empty replies or requests that exhausted the output budget.
The previous trial on the same binary with 64-token history passed in
1 h 56 min and spent almost 90 minutes decoding one repeating request. These
were independent, unseeded trials. The earlier answer-guard configuration
also passed in 24 min 25 s. The published Gufo Q4 trial took 1 h 34 min 07 s.

Harbor rejected turn 18. The prompt showed `commands` as an array. The model
returned one command as an object. Its JSON syntax was valid. On turn 19 the
agent sent a valid array and executed one command. Harbor and the benchmark
remained unmodified. LIE's offline audit now identifies this original parser
error as a command-schema rejection. During the task the agent saw 17 tests
pass and one fail on turn 24, then all 18 pass on turn 29. The independent
verifier subsequently awarded the task its full reward.
[Trial timings, parser replay and closure receipts](development/validation/mini-cython-dry256-r1334-2026-11-21.json).

On the rejected turn, both 64-token and 256-token DRY histories assigned
zero penalties to every candidate at all 184 draws up to and including the
`{` that opened the command object. On the following accepted turn the
same check covered all 168 draws through the opening `[`, also with zero
penalties. Changing DRY history therefore gives identical adjustments on
both recorded prefixes. Harbor received the same field type as the
physical model output on each turn.
[Physical token boundaries and replay counts](development/validation/mini-cython-commands-array-2026-11-21.json).

At the first Cython reasoning-loop alert, after 28,838 output tokens, six
original-weight GPU continuations compared three actions at two seeds.
Each replay used the same 44,030 prompt tokens and four periods of 130
accepted reasoning tokens. The model's close sequence was three tokens.

| Action at the alert | Seed 42 | Seed 19 |
| --- | --- | --- |
| Continue with DRY history 64 | 2,048 tokens, no visible answer, 1,870-token exact cycle | 2,048 tokens, no visible answer, 1,203-token exact cycle |
| Use DRY history 256 | 2,048 tokens, no visible answer or detected cycle | 2,048 tokens, no visible answer or detected cycle |
| Close reasoning with history 64 | Natural stop after 336 new tokens, four commands accepted | Natural stop after 139 new tokens, two commands accepted |

Both accepted replies triggered Harbor's missing-newline warning. Neither
declared task completion or reproduced the original recovery command list.
The diagnostic executed zero commands. It reconstructed the physical prefix
and resampled the continuation. The original live cache and RNG state were
unavailable.

In the original request, the physical final user turn contained the full Python
traceback and the returned shell prompt. The model identified the unescaped
parenthesis and produced two complete repair drafts inside reasoning, ending
at output tokens 808 and 1,551. Each draft proposed rewriting and running
the script and contained 12 compilable literal regular expressions. Neither
reached the client. When the two diagnostic continuations closed reasoning at
token 28,838, seed 42 proposed interrupting and searching the source for
NumPy aliases. Seed 19 proposed interrupting and printing the working
directory. Neither proposed a repair in that reply. The original client
retry generated 693 tokens, rewrote the script and reported 11 modified
source paths. Whether an earlier close preserves the proposed repair in a
visible response remains untested. [Token boundaries, sampled actions and
observed retry](development/validation/mini-cython-error-recovery-2026-11-21.json).

Across 1,043 archived requests from six scopes, seven contained a
line-start JSON object in reasoning with the three required stock fields
and commands accepted by the original parser when examined separately.
Six were high-effort turns that sampled the end-of-turn token immediately
after the object's final physical token. Each delivered an empty answer.
The seventh was the Cython loop above. It alone emitted a second complete
draft immediately after the first. The same test found no complete draft
in the reasoning of the 1,011 requests that delivered visible text,
including 65 whose final response the parser rejected. The other nine
length-exhausted requests had no qualifying draft. This distinguishes two
intervention points for original-model tests: the first draft followed by
an actual stop, and a second adjacent draft during sustained reasoning.
[Per-scope counts, physical offsets and stop IDs](development/validation/mini-reasoning-draft-boundaries-2026-11-21.json).

A separate replay with the stock parser found six rejections of syntactically
valid objects across 1,009 recorded agent turns. Five lacked required fields.
One supplied a command object where the client expected an array. Five of
these six were followed immediately by an accepted turn. The counts cover
four selected cohorts. [Per-seed results, parser counts and release receipts](development/validation/mini-cython-loop-action-r1335-2026-11-21.json).

All three missing-newline warnings in those two diagnostic replies applied
to `C-c`. In turn 59 of a separate scored Cython run, the terminal recorded
the expected interrupt byte and returned a shell prompt before the next input.
The diagnostic replies themselves were never executed.

In the four scored cohorts, Harbor forwarded 23 command-level newline
warnings across 16 of 1,009 agent turns. Eighteen identified Ctrl+C, one
identified Ctrl+Z and two identified a literal `q` followed by a shell prompt.
The other two were adjacent shell commands in turn 9 of `pypi-server` and
`break-filter-js-from-html`. Both scored tasks eventually passed. In each
case the physical output IDs decoded to a closed JSON string without a line
feed. The accepted calls matched the full recorded terminal input and the
terminal echoed the two pieces together. At these two token decisions the
DRY repetition penalty changed neither the sampled closing-quote score nor
any token that could begin the JSON spelling of a line feed. In `pypi-server`
it lowered the score of one other token. [Per-turn audit and checksums](development/validation/mini-command-boundaries-2026-11-21.json).

Replaying the current report-only detector on all 547 physical requests in
the high suite and 401 in the medium suite found zero reasoning-loop alerts.
One medium request triggered an alert in the visible answer. In the 31-request
Cython trial, all four alerts occurred in reasoning on the same request.
The first fired at output token 28,838. The final sustained cycle fired at
34,821. This gives a narrower point at which to intervene than applying a
longer penalty history to every answer. It does not predict the answer or
score after an intervention.
[Historical episode offsets and source hashes](development/validation/mini-cython-loop-trigger-exposure-2026-11-21.json).

The Cython server could commit at most eight tokens per MTP step. On the
recorded request the 130-token cycle was still active at all eight possible
step boundaries from output token 28,838 through 28,845. The original
request went on to produce another 217,587 tokens after the last of those
positions. This count measures the original continuation. How long a
replacement answer takes, and whether it passes the verifier, depend on a
fresh trial. The audit checks every physical request, including retries
absent from the native agent trajectory. It distinguishes a trial in which
the intervention fired from a pass in which no loop occurred.
[Scored controls and two forced-prefix diagnostic controls](development/validation/mini-cython-loop-burst-boundaries-2026-11-21.json).

The original Cython task then ran once with `--loop-detection close-reasoning`,
medium thinking, embedded MTP and the original 64-token DRY history. It
passed 11 of 11 verifier checks in 25 min 08 s. All 25 physical model
requests matched Harbor turns. There were zero empty answers, parser
rejections, parser warnings, exact token loops or forced closing tokens.
The intervention remained idle throughout this scored trial. The earlier
64-token report-only trial took 1 h 56 min, the 256-token report-only trial
took 27 min 19 s, and the published Gufo Q4 trial took 1 h 34 min 07 s.
The three LIE runs had independent agent trajectories and unspecified seeds.
[Scored trial, physical request counts and core timings](development/validation/mini-cython-loop-close-r1336-2026-11-21.json).

Some previously accepted replies exceeded an 8,192-token reasoning cap.
Ten of 401 turns in the archived medium suite exceeded it. Harbor accepted all
ten. In the high-effort suite, 54 of 546 exceeded it and Harbor accepted 46
of those. These counts measure exposure to an earlier close. Task outcomes
under that change require fresh generation.
[Original loop offsets, server counters and archived threshold counts](development/validation/mini-cython-reasoning-loop-2026-11-21.json).

The original Cython verifier passed all 11 checks in a trial lasting
1 h 55 min 59.55 s. The previous answer-guard trial took 24 min 25 s.
The long request accounted for 77.52% of the new trial's wall time in core
decode alone. Harbor accepted all 30 recorded agent turns. LIE completed
31 model requests, including the one that exhausted the context. Terminal
pytest reported one failure and 17 passes at agent turn 25, then 18 passes
at turn 27. The original task recorded reward 1.0 and zero exceptions.

Across all 246,432 reasoning steps in that request, the answer guard and
the embedded-object guard allowed the same token IDs over the full 248,320-ID
vocabulary. Both allowed the reasoning-close token at every step. This replay
identifies no mask difference inside reasoning. Average core prefill and
decode throughput were 1,169.53 and 45.31 tokens/s, respectively.
The initial external port check exited 1. The same checker later exited 0
with both ports free and the owned processes and GPU clients gone. The
collection verified all 456 hashes.
[Task receipts, model and agent counts, phases and sampler replays](development/validation/mini-cython-object-r1332-2026-11-21.json).

For a new first-draw capture, build the reader entries from
`python3 -B tools/qualification/check_mini_first_draw_bundle.py --current-inputs`.
The command imports the two selected files together in an isolated interpreter
and outputs their paths and hashes. Run the same tool with the assembled plan
path to check the files that will actually be staged. The reader pair from the
failed nginx review reproduces the import error in this check.
Long reasoning and incorrect actions remain separate open issues.

### Stop eligibility across the 19-task medium cohort

The selected Qwen sampler accepted all 400,561 recorded nonterminal tokens
in 230 replies. At the original stop position both Qwen stop IDs remained
eligible in 226 replies accepted by Harbor. The rule held both stop IDs in
the three empty finals. These occurred at nginx turn 3 (40 tokens), SQLite
turn 8 (192) and Cython turn 36 (62). It also allowed the stop in the one
nonempty reply that Harbor rejected for invalid JSON. Each of the four mask
snapshots was checked against all 248,320 vocabulary IDs. These results
establish which token choices remain possible at recorded prefixes. A fresh
draw can take a different path when a stop token is removed.
[Archived cohort replay](development/validation/mini-reasoning-answer-cohort-2026-11-21.json).

On the three original empty reasoning histories, the selected production
sampler also reproduced the first draw from each seed-42 GPU continuation.
Before the fix, the conditional probabilities of an immediate end of turn
were 41.91% for nginx, 12.02% for SQLite and 87.41% for Cython. The opt-in
reduced these probabilities to zero at those positions. With the same seed,
nginx and SQLite kept their first token. Cython continued with a newline.
For each history the MTP verifier rejected both deliberately proposed stop
tokens and retained a valid replacement. These host checks cover one token
decision. Generation through a visible answer still requires a model run.
[Per-turn sampler results](development/validation/mini-reasoning-frontiers-2026-11-21.json).

### JSON syntax and command fidelity

Across the same 230 original replies, LIE’s existing JSON-object grammar
accepted 223 of the 226 replies Harbor accepted. It rejected the first
prose before the object in regex-log turns 1 and 3 and Cython turn 39.
Its stop remained unavailable on the three empty answers. This replay
used the captured output bytes, including reasoning, up to the first
refused byte or the original end.

On scheduler turn 29 the grammar first refused the literal tab at offset
1601 in the visible answer (counting from zero). In an offline copy, encoding that tab as `\t`
preserved every decoded JSON field. The original Harbor parser then
accepted both commands. In the measured next-token distribution at that
position, 94.38% of the probability yielded parseable JSON when the
recorded suffix was kept fixed. Every such substitution changed the
decoded command arguments. Whether those changes would solve the task
is unknown. The original trial, including its recovery turn and passing
verifier, keeps its recorded outcome.
[First refused bytes and conditional probabilities](development/validation/mini-json-prefix-cohort-2026-11-21.json).

### JSON mode on the reproduced empty nginx reply

The LIE HTTP server received the exact 5,843-token input from nginx turn 3
four times. Each same-seed pair used the same messages, medium thinking and
embedded MTP. Only one request in each pair specified `response_format`
as `json_object`. All four had zero cache hits.

| Seed | Default chat | JSON object | Original Harbor parser |
| ---: | --- | --- | --- |
| 42 | 230 tokens, 722 visible bytes | 230 tokens, 722 visible bytes | Both declared completion. Every output token matched. |
| 43 | 93 reasoning tokens, empty answer | 241 tokens, 553 visible bytes | JSON mode declared completion. The first 93 output tokens matched the default reply exactly. |

The three accepted replies proposed the same action as turn 4 of the
original passing task. Both JSON requests ended naturally. Token-loop
detection found zero episodes across the four replies. The original Harbor
client omitted the response format, so its default path can still produce
this empty reply. This diagnostic isolated the stop on a known seed. It
executed no proposed action and scored no task.
[Per-request times, physical output comparisons and receipts](development/validation/mini-nginx-http-format-r1325-2026-11-21.json).

### Empty nginx answer on the exact historical input

Four fresh Q2 generations started from the physical prompts of nginx turn 3
and SQLite turn 8. Each seed pair had identical initial vocabulary scores.
The historical turns used provider entropy. Their original seeds are unknown.

| Task and input size | Seed | Output tokens | Visible bytes | Original Harbor parser and next action |
| --- | ---: | ---: | ---: | --- |
| nginx, 5,843 tokens | 42 | 235 | 697 | Accepted. Declared completion, matching the next original action. |
| nginx, 5,843 tokens | 43 | 93 | 0 | Empty. The model sampled end of turn with reasoning still open. |
| SQLite, 5,176 tokens | 42 | 149 | 462 | Accepted. Proposed inspecting the coverage setting in the build configuration. |
| SQLite, 5,176 tokens | 43 | 247 | 470 | Accepted. Proposed the same coverage configuration command and duration as the next original turn. |

All four stopped naturally, with zero detected token loops. The empty nginx
reply shared the first token with the historical 40-token reply and diverged
at the second. This reproduces the failure on the same prompt with a known
seed. Regenerating the entire turn can still return an empty answer.
These diagnostic proposals received no task reward. A02 remains open.
[Input and output hashes, timings and review](development/validation/mini-empty-fresh-turn-r1324-2026-11-21.json).

On November 21 the original `nginx-request-logging` task passed all eight
verifier checks in 189.54 seconds with medium thinking and embedded MTP.
Harbor accepted all three model replies. LIE recorded zero empty replies and
zero token-loop episodes. The two consecutive completion declarations included
Harbor’s confirmation step. Three first-draw records matched the first physical
output token and prompt length of their respective task requests.

The earlier medium runs on this task took 203.16 seconds (one empty final)
and 214.91 seconds (zero empty finals). In all three runs the first user
message differed only in the container hostname in the shell prompt.
Neither repeat reached the exact 5,843-token input of the original empty reply.
The result qualifies the capture on the original workload. The frequency of
empty replies on that historical input remains unknown.
[Original trial, input comparisons and review receipts](development/validation/mini-nginx-first-draw-r1323-2026-11-21.json).

**November 21 status. Five of eight investigations are closed.** A01 (long reasoning), A02 (empty final answers) and A04 (incorrect task output) remain open. A03 has a verified infrastructure correction for the two affected task images. [Native setup results](#recording-tool-setup-on-the-original-task-images). A08 closes the investigation of repeated terminal actions on the retained traces. The remaining observed repetitions are agent behavior: three historical action cycles and, under selected medium, repeated polling while Git installed. [Command and poll evidence](development/validation/mini-native-command-and-poll-cycles-2026-11-19.json).

With an optional tool declared, LIE could repeat all reasoning in the last Chat streaming event when the turn ended before producing an answer or a tool call. The server now emits those bytes once. All 230 archived requests in the selected-medium cohort used non-streaming responses and omitted tools, so this defect cannot explain its three empty answers. The model spent all 40 generated tokens on reasoning in nginx turn 3, all 192 in SQLite turn 8 and all 62 in Cython turn 36. [Original cohort](development/validation/mini-selected-medium-core19-2026-11-19.json). [Per-request hashes and stop tokens](development/validation/mini-stop-prefix-delivery-2026-11-21.json).

The original empty turns consumed 2.73 seconds of core prefill and decode in
nginx, 6.82 seconds in SQLite and 3.34 seconds in Cython. This measures the
rejected replies only. All three requests used provider entropy and their
runs omitted first-draw capture. The server can now save each initial draw
in a private bounded file independent of the full sampling trace. The CPU
HTTP fixture exercises a reasoning-only stop in this mode. A02 remains open.
[Per-request timings and hashes](development/validation/mini-empty-turn-core-times-2026-11-21.json).

First-draw capture now skips continuing-only decode batches. The synthetic
two-request AR test recorded six source callbacks for the same first draws
and output IDs that previously required 24. The original three empty turns
still lack their initial RNG state.

LIE could discard the last visible bytes when they matched the start of a requested stop string and the model ended on a separate step. The core now delivers those bytes before closing the stream. Seven CPU tests passed in both the normal and sanitizer builds. All 314 archived Mini requests omitted the stop field. In the three empty replies the model ended the turn with reasoning still open.

On SQLite turn 8, the LIE sampler assigned 12.02% to ending the turn and 87.98% to continuing with ` Use`. On the continuation branch, the next two saved LIE distributions allowed only ` --` and then `init`. The archive ends before a final answer on that branch. [CPU checks, request counts and conditional probabilities](development/validation/mini-stop-prefix-delivery-2026-11-21.json).

Four GPU replays resumed SQLite turn 8 after the same 5,176 input tokens and 192 recorded reasoning tokens. All four reproduced the original vocabulary scores, chose “ Use” and generated the same next 18 tokens. Two later closed reasoning and produced visible replies that the original Harbor parser accepted, with one command each. The other two stopped after 320 and 1,445 additional tokens with reasoning still open and zero visible bytes. All four stopped naturally before the 4,096-token limit. The token-loop detector reported zero episodes. Continuing past the first period therefore still allows the same empty-answer failure later in this turn. These four fixed seeds do not estimate its frequency in the suite. [Per-seed outcomes, controls and release receipts](development/validation/mini-sqlite-continuation-2026-11-21.json).

A paired diagnostic resumed three original empty turns from SQLite, nginx and Cython. Each pair used the same prompt IDs, reasoning history, KV restoration and new sampling seed. Free continuation produced visible text in 3 of 8 cases. Appending Qwen's three reasoning-close tokens to the saved history produced new visible text in all 8. Harbor's original parser accepted 6 of those 8 replies. It rejected invalid JSON on SQLite seed 45 and missing fields on Cython seed 43. Three accepted replies contained a command and three marked the task complete. No generated command was executed and no task was scored. All 16 continuations ended naturally and the token-loop detector reported zero episodes. The original seed state was unavailable. Whether a live server can recover at a naturally sampled end of turn and improve task outcomes remains open. [Paired results and closure receipts](development/validation/mini-original-empty-close-2026-11-21.json).

The next accepted turn of each original passing trial gives a reference for the action proposed after an empty reply. On nginx, both forced-close seeds marked the task complete, exactly as the original agent did. On Cython, seed 42 also marked completion. Before the empty reply on turn 36, the last pytest run showed 17 passes and one failure with `KeyError: 'pos'`. On turn 37 the original agent changed the field names in `representation.py`. On turn 38 it reinstalled the package and observed 18 tests pass. These were tests run by the agent. Harbor scored the original trial later. Of the three accepted SQLite forced-close replies, one reproduced the original keystrokes with a different requested duration. Across the eight forced-close replies, Harbor accepted six, three matched the next original action when duration was ignored, and two matched it including duration. Different actions can still solve a task. Their reward requires an original trial. [Actions and outcomes by seed](development/validation/mini-native-recovery-actions-2026-11-21.json).

Immediately before the final period, end of turn ranked second in both engines.
Its score was 4.06 logits below the sampling cutoff in LIE and 3.69 below in the
reference. After the same period it ranked second in LIE, 1.16 logits above
the cutoff, and fourth in the reference, 2.72 below. On each of ten archived
score vectors the LIE and reference samplers agreed on the two adjacent float32
values where end of turn became eligible. This localizes the difference in
eligibility to the scores supplied to the samplers. Its upstream cause remains
open. [Scores and cutoffs at five positions](development/validation/mini-sqlite-stop-margin-2026-11-21.json).

On SQLite turn 8, matching the four current residual streams and both previous-token history buffers reduced the block 46 projected-attention RMS difference from 0.13423 to 0.00188 (98.60%). At the next block the attention RMS difference was 0.02239, or 70.83% of its original value. The end-of-turn sampling probability was 0% in the reference control, 5.68% with only the current input replaced, 0% with only the histories replaced, and 5.53% with both replaced. Original LIE gave 12.02%. The earlier inputs account for most of the block 46 discrepancy at this token. The remaining stop-score difference is still under investigation. Three controls reproduced all 96 saved activations and 248,320 logits each. [Four original-weight replays and closure](development/validation/mini-sqlite-matched-input-r1301-2026-11-21.json). [Host qualification](development/validation/mini-sqlite-matched-input-host-r1301-2026-11-21.json).

At the last block (47), supplying LIE’s four input streams to the reference gave end of turn a 6.73% probability. Replacing only the projected attention kept it at 0%. Supplying both gave 11.98%, versus 12.02% in original LIE. The stop-minus-continuation score differed by 0.00456 logits with both inputs matched, down from 3.95864. The final four-stream RMS difference fell from 0.21593 to 0.00044. This confines almost all of the measured score difference on this token to the inputs and projected attention at or before the last block. It does not establish which engine is more accurate. [Final-block factorial and GPU receipts](development/validation/mini-sqlite-last-block-r1302-2026-11-21.json).

On 180 archived Cython prefill rows, applying LIE’s whole-block rule to the reference indexer scores selected 2,048 keys. The reference retained those keys plus three more. Both rules agreed on the 12 shorter rows. For SQLite turn 8 we measured the effect of removing precisely those three extra keys at the last query of block 47. With reference input, the end-of-turn probability stayed at 0%. With LIE input, it moved from 6.734% to 6.829%, compared with 12.023% in LIE. This rules out the three extra keys at this position as the main cause of the empty reply. The identities of keys chosen from LIE’s own scores and the effect of earlier attention history remain open. [Captured reference keys and whole-block replay](development/validation/mini-qsa-whole-block-membership-2026-11-21.json). [Four SQLite replays, masks and paired score changes](development/validation/mini-sqlite-qsa-budget-r1303-2026-11-21.json).

The score rows from these SQLite replays also show how the last block responds to its input. With LIE's four input streams, 13 of the reference's 512 selected whole blocks left the set and 13 entered. At the original 2,051-key budget, 1,999 keys were common to both inputs. The 13 blocks that entered had previously ranked from 517 through 566. Both masks came from the reference engine. A standalone native LIE client now reads the final query, pooled keys, block scores and bit mask after the original selector. Four host checks passed. A model run is still needed to compare the selected blocks with LIE's actual set. [Verified reference overlap and native client qualification](development/validation/mini-sqlite-indexer-membership-r1304-host-2026-11-21.json).

The native measurement now covers all 1,342 complete blocks at SQLite position 5,367. A CPU reconstruction from the captured query and pooled keys reproduced every GPU score. The native mask contained exactly the 512 highest-ranked blocks, including the specified tie order. Its intersection with the reference was 486 blocks on the original reference input and 494 on the LIE input. Thus 18 blocks per side still differ on matched current input. Both the full vocabulary and 96 activation rows matched the earlier LIE forward exactly. [Native scores, masks and receipts](development/validation/mini-sqlite-native-indexer-r1304-2026-11-21.json).

Two reference replays then isolated those 18 blocks on the final SQLite query. Each saw the same current LIE input and attended to 2,048 keys. Selecting LIE's blocks replaced 72 keys and raised the probability of ending the turn from 6.829% to 7.389%. The original LIE probability was 12.023%. This accounts for 0.08486 of the remaining 0.62303 logit difference between ending and continuing with “ Use”. Most of the difference persists with identical key membership. The original task has not been rerun by these diagnostics. [Per-token probabilities, activation differences and release](development/validation/mini-sqlite-native-mask-r1305-2026-11-21.json).

All 18 native-only and all 18 reference-only pooled keys belonged to the 5,176-token prompt when the reference received LIE’s current input. The first 2,048 tokens accounted for 14 native-only and seven reference-only keys. The second chunk accounted for four and five, and the final chunk for zero and six. Both engines selected the same 45 of the 48 groups covering the 192 reasoning tokens. This identifies which keys changed membership at the final query. A difference in the query can also change the rank of an older key. [Counts, score errors and physical token ranges](development/validation/mini-sqlite-indexer-key-age-2026-11-21.json).

Two forced-close replays generated visible replies that Harbor rejected. SQLite seed 45 closes the JSON string for `analysis` at character offset 98 and emits a letter at offset 99, where the parser expects a delimiter. Cython seed 43 produces valid JSON with `analysis`, `commands` and `task_complete` but omits `plan`. Both errors occur in decoded model output. The independent fix to profile/request precedence for reasoning history is qualified on CPU. Its effect on original tasks remains unmeasured. [Paired replay evidence](development/validation/mini-original-empty-close-2026-11-21.json).

### Effect of empty reasoning frames on the original failure positions

Six original-weight continuations used cold prefill and seed 42. Each pair
used the same completed reasoning tokens and sampler. The three controls
preserving history exactly reproduced the vocabulary scores and generated
token IDs from the previous seed-42 runs that had restored KV. Removing
only the historical empty frames gave the following outcomes.

| Task and original turn | Stop probability, preserve → discard | Preserve | Discard |
| --- | ---: | --- | --- |
| nginx, 3 | 41.91% → 0% | Completion accepted | Same completion accepted |
| SQLite, 8 | 12.02% → 0% | One command accepted | Invalid JSON after 1,759 new tokens |
| Cython, 36 | 87.41% → 0% | Empty | Completion accepted while one test was failing |

These probabilities apply to the first draw following the original reasoning
prefix. All six continuations ultimately stopped naturally, with zero recorded
token-loop episodes. In SQLite's rejected response the JSON decoder expected
a comma at line 2, column 72. In the original Cython trajectory the agent
edited the program on the following turn, then observed all 18 tests pass.
Keep the default history policy. This comparison supplied no task rewards.
[Physical outputs, per-case probabilities and closure](development/validation/mini-history-cold-continuation-2026-11-21.json).

Both physical Cython prompts contained the failing test name, `KeyError: 'pos'`
and the last pytest summary of one failure and 17 passes. The original task
requires the repository tests to pass with two named exclusions. The failed
test, `test_reconstructed_space_curve`, is in the included set. Both arms
were given the same 62 recorded reasoning tokens, which already proposed
marking the task complete. The discard replay then claimed that the planarity
API was fixed and proposed zero commands.
The original LIE trial changed the field access and observed all 18 tests pass.
Gufo encountered the same failure on turn 29, installed planarity 0.6 on turn
34 and observed 18 passes on turn 35. Both original tasks passed. LIE Q2
took 43 min 20 s and the published Gufo Q4 trial took 1 h 34 min 7 s.

In the SQLite replay, two literal quotes around the configure help text
terminated the JSON analysis string early. On a private copy of the decoded
reply, escaping just those two quotes let the original parser read one command.
The recorded reply remains a rejection. The diagnostic executed zero commands
and supplied no new scores. [Physical prompt, verifier and parser evidence](development/validation/mini-history-failure-controls-2026-11-21.json).

A second comparison started Cython turn 36 at its first response token. All
four replies ended naturally, passed the original parser and proposed changes
to `representation.py`. None declared completion or triggered the loop
detector. The two settings produced the following command counts.

| Sampling seed | Preserve history | Discard empty frames |
| --- | ---: | ---: |
| 42 | 4 | 4 |
| 43 | 3 | 12 |

Both preserve replies and the discard reply with seed 43 specified all 11
line and field pairs observed in the original repair. The fourth located
fields by loop type, so its exact edits depend on the file. Each fresh
response diverged from the 62 recorded reasoning tokens at the first or
second token. The early completion seen when those tokens were supplied
therefore does not justify a global change to history handling. The four
diagnostic replies received no verifier score.
[Physical outputs, static edit comparison and release](development/validation/mini-cython-fresh-turn-2026-11-21.json).

### When regex-log shows an invalid date to the agent

In the 6m41s medium trial, the terminal showed that the submitted expression
matched April 31. The subsequent request contained that line in the model's
physical input. A replay of this turn on the original Q2 weights used two
seeds per Qwen thinking preset. All three presets included the full feedback.
The native tokenizer reproduced the reference input exactly at each preset.

| Thinking preset | Corrected expressions | Outcome with seed 42 | Outcome with seed 43 |
| --- | ---: | --- | --- |
| Low | 2/2 | Corrected | Corrected |
| Medium | 1/2 | Corrected | Accepted the invalid date |
| Xhigh | 0/2 | Misread the terminal output | Reached the 4,096-token diagnostic ceiling before a visible reply |

All three corrections passed 396 calendar cases and 2,498 labelled ASCII
inputs. Harbor parsed five of the six replies. The token-loop detector found
zero episodes. The two previous full medium trials already described their
different month rules before reaching the 8,192-token reasoning limit.
These replays measure the response to one piece of feedback. Each was a
single model turn and executed zero generated commands.
[Per-seed results, physical inputs and closure receipts](development/validation/mini-regex-feedback-effort-2026-11-21.json).

The subsequent full low-effort trial passed the original verifier in 9m09s.
The submitted file rejected April 31 and passed all the same independent
inputs as Gufo's published expression. The two matched medium trials took
6m52s and 6m41s. The latter accepted April 31. Gufo's published trial took
16m44s on its own configuration. All four received the official reward of 1.

The low trial recorded four replies, zero token loops, zero empty replies
and zero Harbor parser rejections. Its first self-check printed nine failure
marks. Six came from comparing an empty match list with `None`. Three
expected results contradicted the task's ASCII address-boundary or date
rules. The command also emitted a Python warning for a backslash in a
non-raw string. The agent read the same file back and wrote a new check,
which passed. That second turn took 162.88s of core decode for 6,853
tokens. Across the trial, low generated 17,628 tokens versus 11,775 for
the 6m41s medium run. Time per generated token was slightly lower with low.
[Original receipt, read-back and per-turn timing](development/validation/mini-regex-low-original-2026-11-21.json).

### Medium reasoning on the four original tasks with long replies

All four original tasks passed with and without the 8,192-token reasoning limit. Within each LIE pair the server binary, model, MTP and sampling configuration matched. Elapsed times below come from the original task receipts. Gufo used a different quantization and its published first prompt counts match the `xhigh` template. Each cell represents one attempt.

| Original task | LIE medium | LIE medium, limit 8,192 | Published Gufo | Harbor rejections with limit |
| --- | ---: | ---: | ---: | ---: |
| regex-log | 0:16:32 | 0:06:52 | 0:16:44 | 0 |
| llm-inference-batching-scheduler | 1:17:35 | 0:25:19 | 2:02:20 | 0 |
| mailman | 0:47:28 | 0:18:23 | 1:06:24 | 2 |
| build-cython-ext | 0:43:20 | 0:34:32 | 1:34:07 | 2 |
| **Total** | **3:04:55** | **1:25:06** | **4:59:35** | **4** |

The eight frozen server argument lists identify `regex-log` as the only pair that used the additional `[` sequence breaker. The scheduler used the standard three breakers in both runs. This corrects the selection note in the archived aggregate. In the capped runs the closing sequence triggered on regex turn 1, scheduler turn 13 and Cython turn 6. Each reply produced a visible answer that Harbor accepted, with 3, 1 and 4 recorded tool calls respectively. All four pairs first differed in their generated tokens within the first 29 positions, before a forced close was possible. The container hostname in each first prompt also differed. Six control replies exceeded the 8,191 reasoning tokens recorded on a forced close, by 34,523 tokens in total. The overall reduction was 136,992 reasoning tokens across different trajectories. [First prompts, forced turns and effective arguments](development/validation/mini-budget-exposure-2026-11-21.json).

The LIE runs generated 296,223 and 120,061 tokens respectively. Core decode time fell from 7,374 s to 2,961 s. Both sets recorded zero token-loop episodes. Empty replies fell from one to zero, while native parser rejections rose from two to four. Generating the rejected replies took 54 s of core time in the controls and 204 s in the repeats. The limit forced reasoning to close on three of the 84 replies in the repeats. `mailman` never reached it. Sampling was unseeded and each rerun followed its own trajectory. The original medium first-attempt score remains 13 passes in 17 attempted tasks. [Original receipt checks, elapsed times and parser counts](development/validation/mini-budget-four-original-tasks-2026-11-21.json).

`build-cython-ext` passed all 11 verifier checks. Both rejected messages matched the visible text decoded directly from LIE’s output IDs. Turn 8 contained an unescaped newline inside a JSON string. Turn 17 returned a valid JSON object that omitted `commands`. Each following turn executed four commands. The limit applied only to turn 6. The initial post-release check found both service ports unavailable for binding. The same checker later verified both ports and retirement, and all 468 collected artifacts passed their hash checks. [Per-turn measurements, native errors and release verification](development/validation/mini-cython-budget-r1293-2026-11-21.json).

An independent backend replayed the exact inputs at the three selected medium
replies that ended during reasoning. Each probability below is the chance of
drawing the end-of-turn token at that single recorded position, with the same
weights, physical input and sampler settings. Each reference column shows two
fresh processes. The Cython measurements come from the earlier R1255 run.

| Original empty reply | LIE | Reference, automatic BLAS precision | Reference, F32 BLAS |
| --- | ---: | ---: | ---: |
| nginx, turn 3 | 41.91% | 0% / 0% | 24.22% / 2.18% |
| SQLite, turn 8 | 12.02% | 0% / 0% | 0% / 0% |
| Cython, turn 36 | 87.41% | 18.74% / 14.14% | 69.89% / 79.43% |

On SQLite, all four reference draws had a single eligible token, a space
followed by “Use”. LIE retained both that token and end of turn. On nginx and
SQLite, removing DRY left every probability identical across both backends.
On each of these two cases, two independent reconstructions of the Q8 output
projection recovered identical codes and scales for each observed row. The
maximum error on held-out logits was below 0.000003. The input to the final
projection already differed, across all 80 quantization blocks. Conservative
rounding intervals give opposite signs for 238–284 of 2,560 coordinates on
nginx and 259–303 on SQLite. A change in a positive scale factor alone cannot
reverse those signs. SQLite's two F32 reference processes produced identical
full-vocabulary rows, making that pair a repeatable control for inspecting
the computation before the output projection. The first divergent operation
remains unknown, and A02 remains open.
[Token probabilities, reference repeats and held-out checks](development/validation/mini-empty-reference-r1282-2026-11-20.json).

At the SQLite stop, the main difference is the score of end of turn itself.
A CPU replay reproduced all ten original SQLite and nginx distributions, then
exchanged individual scores between backends. Scores were aligned against
the total raw probability mass of the other 248,318 tokens. Replacing only
the LIE end-of-turn score with either F32 reference value took its sampling
probability from 12.02% to zero. Replacing only the score for “ Use” raised
it to 15.63%. Transferring just the LIE end-of-turn score in the reverse
direction raised the reference probability from zero to 15.63%. The same
single-token transfer from reference to LIE on nginx gave 23.89% and zero
across the two F32 processes, from a LIE baseline of 41.91%.
These are interventions on saved scores at two fixed positions. The origin
of the score change in model execution remains open.
[Per-process probabilities and transfers in both directions](development/validation/mini-stop-score-transfer-2026-11-20.json).

SQLite turn 8 also reproduces when the diagnostic reads the model’s retained target
residual after the final period. All 248,320 logits matched the archived run at both
adjacent positions. On the same four residual streams, an FP64 calculation of
the final mixer and output projection gave an end-of-turn minus “ Use” margin of
−1.984010. LIE measured −1.990229. Applying the regular Q8 activation rounding
to the FP64 mixer reproduced LIE’s margin within 0.000001. The F32 reference
margin was −5.948866. Increasing precision in the final mixer and projection
therefore leaves the 3.96-logit discrepancy on this position. The investigation
continues at the input to the final mixer. [Component check, reference controls and release](development/validation/mini-sqlite-final-head-r1283-2026-11-20.json).

After the .157 reboot, all four SQLite control/readback replays reproduced the
same 248,320 logits, including the −5.948866 reference margin. In both exports,
coordinates 2,560 through 10,239 of the reported four-stream input were
byte-identical to output logits 0 through 7,679. Exclude the stream differences
and shadow projections based on those exports. This identifies a diagnostic
failure. The original evidence about the sampled SQLite stop still stands.
[Residual rejection and original receipts](development/validation/mini-sqlite-nextn-output-alias-r1286-2026-11-20.json).

The corrected reader captured the reference GPU tensors at the same SQLite
position. All four replays reproduced the same 248,320 scores. Both observed
copies of the four residual streams and the normalized output row matched
byte for byte. Reconstructing 34 logits from the normalized row gave a maximum
absolute error of 0.000000668. Before the final mixer, 1,053 of 10,240
coordinates had opposite signs between LIE and the reference. Applying the
same FP64 final mixer and projection to the two saved inputs retained a
3.9631-logit gap between their stop-versus-continuation margins. The measured
native gap was 3.9586. This places a discrepancy upstream of the final mixer
for this position. The first divergent layer and its effect on task reward
remain open. [Typed captures and local reviewer replay](development/validation/mini-sqlite-typed-head-r1287-2026-11-20.json).


Replaying SQLite turn 8 through both engines at position 5,367 produced 96
measured rows per engine. Each engine reproduced all 248,320 archived scores
and its own final residual exactly. At the first attention output, the
relative L2 difference was 0.31%. The table shows the difference across the
four residual streams after each selected block. Percentages use the norm of
the F32 reference row as denominator.

| Decoder block (zero-based) | Relative residual difference |
| ---: | ---: |
| 0 | 0.20% |
| 15 | 5.55% |
| 31 | 19.98% |
| 34 | 27.41% |
| 35 | 34.40% |
| 36 | 39.69% |
| 47 | 26.56% |

At block 47, fitting a separate scalar to each reference stream left 92.83%
of the original squared difference. At block 0 the post-attention values
already differ, so this comparison cannot assign the difference to a specific
kernel. The later blocks also receive different inputs and state. R1272 had
already reproduced the same native output scores both cold and with the
2,048-token prompt restore. A02 remains open.
[Per-layer measured values, scalar fits and GPU receipts](development/validation/mini-sqlite-decode-layers-r1289-2026-11-20.json).

#### SQLite turn 8 residual updates

Subtracting the incoming residual at each block removes the difference already
present at its entrance. For the same decode position (5,367), the three
largest absolute update differences occur at blocks 44–46. The signed
projection measures the alignment of each update difference with the final
residual difference, divided by the squared norm of that final difference.
The projections across blocks 2–47 plus the block 1 starting state sum to 1.
Block 1 has a separate PLE input and its update is excluded.

| Block | RMS difference between updates | Signed projection | Squared difference outside both attention directions |
| ---: | ---: | ---: | ---: |
| 44 | 0.07136 | 12.66% | 1.72% |
| 45 | 0.09092 | 21.19% | 1.45% |
| 46 | 0.13315 | 42.45% | 1.88% |
| 47 | 0.04460 | 5.29% | 64.60% |

The direct attention update for each stream is a scalar multiple of its
engine's recorded attention vector. A change outside the span of both vectors
therefore requires a change in the feed-forward update, up to rounding.
Changes inside the span can come from either branch. After removing each
engine's own attention direction, the four stream updates agree with a single
feed-forward direction to a relative residual below 0.000001 at every measured
block. The attention outputs and their gates at blocks 44–46 are the next
places to compare with identical inputs. The projection does not measure a
kernel's causal effect on the stop score. [CPU analysis](../tools/qualification/decoder_residual_updates.py) · [Per-block results](development/validation/mini-sqlite-residual-updates-r1291-2026-11-21.json).

Four independent F32 GPU replays used the same physical token history. Each
replaced one projected recurrent attention output at position 5,367. Writing
the reference's own output back at block 46 reproduced all 96 archived rows
and all 248,320 vocabulary scores bit for bit. The following rows give the
end-turn score minus the score of the token ` Use`, before sampling.

| Source of the replacement row | Stop margin | Change from reference | End-turn probability after filtering |
| --- | ---: | ---: | ---: |
| F32 reference, self-control | −5.949 | 0.000 | 0% |
| LIE block 44 | −5.679 | +0.270 | 0% |
| LIE block 45 | −3.748 | +2.201 | 0% |
| LIE block 46 | −4.997 | +0.952 | 0% |
| Original LIE execution | −1.990 | +3.959 | 12.02% |

Block 45 had the largest individual effect on this decision. Its replacement
recovered 55.6% of the measured score gap in the reference computation. Each
replay retained its own upstream state and used the reference gates downstream.
The joint effect and the origin of the block 45 difference remain open.
[Full vocabulary hashes, sampler output and release](development/validation/mini-sqlite-gdn-row-transfer-r1292-2026-11-21.json).

In a second set of independent replays, the reference received all four LIE residual streams after a single block, on the final token only. Its own state from preceding tokens stayed intact. Writing back its own block 46 streams reproduced all 96 reference activation rows and all 248,320 logits exactly. Each subsequent run replaced the streams at one boundary.

| Block after which LIE streams were supplied | Stop margin | End-turn probability | Next block’s attention RMS difference from LIE, before → after |
| --- | ---: | ---: | ---: |
| 44 | −4.622 | 0% | 0.08724 → 0.06415 |
| 45 | −2.809 | 5.68% | 0.13423 → 0.12772 |
| 46 | −2.628 | 6.73% | 0.03161 → 0.02187 |

The full block 45 boundary made end of turn eligible in the reference sampler at this position. The earlier experiment that supplied only block 45’s projected attention output left it ineligible. At the input to block 46, matching the four streams for the current token left 95.2% of the original RMS difference in that block’s projected attention output. A comparison of recurrent state entering block 46 and its computation on identical state can distinguish prior-token effects from arithmetic on the current token. The experiment did not change production inference or rerun the original SQLite task. [Independent review, sampler probabilities, activation differences and release](development/validation/mini-sqlite-residual-transfer-r1294-2026-11-21.json).

For the same SQLite token, fitting one multiplier to all 2,560 coordinates of the
reference block 46 attention output explains only 3.70% of the squared difference
after matching the current input. The best multiplier is 0.94846. The two
diagnostic clients can now capture block 46's recurrent state and three convolution
history rows immediately before and after that token. The convolution history is
lag-major in LIE and channel-major in the reference. Comparing adjacent snapshots
requires transposing the reference history and checking that the two overlapping
lags are bit-identical within each engine. [Scalar fits, source rows and host tests](development/validation/mini-sqlite-gdn-boundary-r1295-2026-11-21.json).

The state comparison reproduced the archived layer 0 RMS error of `7.31e-8`
against the independent fixed-input FP64 calculation. Swapping the two 128-wide
matrix axes raised RMS to `0.06548` and increased the error in every one of the
48 heads. A separate synthetic check detected a single changed value in the V
history and rejected a misaligned pair of snapshots. These checks qualify the
reader. [Host results and physical token hashes](development/validation/mini-sqlite-gdn-history-r1296-2026-11-21.json).

Four original-weight captures at positions 5,366 and 5,367 verified the overlapping convolution history byte for byte in both engines. The block 46 recurrent states differed before the final period. RMS decreased from 0.001338 to 0.001330 after the period. The two state updates differed by 0.000432 RMS. The cross term between the existing difference and the update difference was negative. Head 21 contributed about 24% of the squared state error at both positions. [Four captures, per-head measurements and 264 verified artifacts](development/validation/mini-sqlite-gdn-history-capture-r1296-2026-11-21.json).

A controlled replay copied the previous token’s two block 46 history buffers into a fresh reference process before evaluating the final period. Each replay compared the original device bytes to the captured reference data before writing and verified the replacement bytes on the device. The self-control reproduced all 96 activations and 248,320 scores. Exactly four activation rows changed in each intervention, all at blocks 46 and 47.

| Prior-token block 46 history supplied to the reference | Block 46 attention RMS difference from LIE | End-turn minus continuation score | End-turn probability after filtering |
| --- | ---: | ---: | ---: |
| Reference control | 0.13423 | −5.949 | 0% |
| LIE recurrent state only | 0.10636 | −5.516 | 0% |
| LIE convolution history only | 0.10510 | −5.545 | 0% |
| Both LIE histories | 0.07846 | −5.089 | 0% |
| Original LIE | 0 | −1.990 | 12.02% |

Both transfers together moved the stop margin by 0.8603 of the 3.9586-logit gap, or 21.73%. The interaction on that margin was +0.0243 logits. Both histories contributed at this position. The reference still selected only the continuation token after filtering. This leaves a measured residual difference to investigate across the current input and other blocks. All 446 collected artifacts matched and the independent review reproduced locally. [Per-arm scores, sampler results, activations and closure](development/validation/mini-sqlite-gdn-state-transfer-r1298-2026-11-21.json).

The four state captures also identify which heads shared a key at the final period. We estimated a key direction from even rows and tested it on odd rows. In each engine, all 48 value heads grouped with their two expected peers. Each native head matched the same physical group in the reference, with a minimum absolute cosine of 0.984 against that group. The worst held-out relative update error was 0.012%. This checks the grouping at block 46 on that token.

Projecting the recurrent-state difference after the period onto its contributing terms attributed 93.74% to the incoming states, 2.63% to the key direction, 3.61% to the value update amplitude and 0.024% to decay. These are signed shares of the state difference. The corresponding change in stop probability requires a controlled model replay. To locate when the difference appears, compare states immediately after the original 5,176-token prefill and during the 192 recorded reasoning tokens. [Head matches, held-out fits and signed decomposition](development/validation/mini-sqlite-gdn-head-groups-2026-11-21.json).

Both diagnostic clients now accept the original prompt with zero, one or 64 recorded output tokens in addition to the existing 191- and 192-token checkpoints. The reference observer requires the full 1,080-row final prefill batch at position 5,175. Eighteen CPU checks passed, including rejection of a shortened prompt that reached the same total length by decoding its last token separately. Replaying the archived GPU data reproduced all 96 per-head RMS measurements at the two existing checkpoints. The subsequent GPU measurements are recorded below. [Host checks, input identities and archived replay](development/validation/mini-sqlite-gdn-frontiers-host-2026-11-21.json).

**SQLite turn 8 already diverges at the end of its 5,176-token prompt.** The
following measurements use the same original prompt and the specified number
of recorded reasoning tokens on both engines. State difference is the L2 norm
of the difference across block 46's 48 recurrent heads, divided by the
reference state's L2 norm. Probabilities use the original sampler settings and
the next token recorded in the original task.

| Recorded reasoning tokens consumed | State difference | Recorded next token, LIE | Recorded next token, F32 reference | End of turn, LIE / reference |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 27.14% | 36.49% | 3.70% | 0% / 0% |
| 1 | 25.92% | 44.84% | 42.17% | 0% / 0% |
| 64 | 22.66% | 100% | 100% | 0% / 0% |
| 191 | 20.51% | 100% | 100% | 0% / 0% |
| 192 | 20.31% | 12.02% | 0% | 12.02% / 0% |

The final row's recorded token is end of turn. The recurrent-state difference
was largest at the earliest sampled position. An investigation confined to the
192nd decode step would miss it. The measurements leave the first affected
prefill operation and the causal effect on the empty reply open.

R1306 completed both prefill calls, then failed between processes when its
driver-retirement check raised an exception outside the retry handler.
The failure receipt and failed six-call review are preserved. R1307 executed
only the four missing calls, with the original numerical clients and input
hashes. Its runner waits up to ten seconds for the reaped PID's driver entry
and rejects another registered PID immediately. All four calls and independent
review passed. Both windows passed external retirement. The combined CPU replay
verified the original and reference samplers and the two overlapping convolution
history rows across each adjacent pair. [State and sampling measurements, run
hashes and outcomes](development/validation/mini-sqlite-recurrent-frontiers-2026-11-21.json).

**Restoring the first 2,048 tokens reproduced the cold prefill on this SQLite
turn.** At physical position 5,175 the same native executable produced identical
bits for all 248,320 logits, 10,240 final head inputs, 786,432 recurrent-state
values and 30,720 convolution-history values. The native trace reproduced the
cold final residual and logits. The F32 reference also reproduced its traced
logits in a separate process with the graph callback disabled.

| Block | Output residual difference relative to the reference norm |
| ---: | ---: |
| 0 | 0.70% |
| 4 | 1.50% |
| 16 | 1.73% |
| 17 | 4.42% |
| 46 | 71.85% |
| 47 | 74.60% |

At block 17, subtracting each engine’s incoming residual isolates the increment
it adds at this token. For each of its four streams, a fit allowed independent
scalar weights on both measured attention output vectors and the reference
increment. Even this fit left 99.69% of the squared difference between the two
increments unexplained. The per-engine check of the two-branch combine held
within 0.000002 relative error across the tested blocks. Block 1 contains PLE
and was excluded from the fit. The result motivates comparing the block 17
feed-forward inputs, selected expert IDs, routing weights and outputs on the
same physical row. It does not establish that the router is faulty or assign a
cause to the later end-of-turn draw. [Observer controls, per-block values,
projected differences and source receipts](development/validation/mini-sqlite-cold-prefill-2026-11-21.json).

At block 17 on this prompt, both engines chose the same first nine experts.
LIE ranked expert 386 tenth and expert 471 eleventh, with a score difference
of +0.021124 for 386 minus 471. The F32 reference reversed them, with a
difference of −0.004846. Each engine selected the ten highest scores that it
actually computed. The selected tenth expert carried 5.24% and 5.19% of the
routed weight respectively.

The router inputs already differed by 3.28% in relative L2. Recomputing
just those two dot products on the CPU, using the same original F32 weights
and each engine’s recorded input, reproduced both orderings. The incoming
difference suffices to change this pair’s ranking.

Requesting extra intermediate tensors from the reference changed 61 of the
96 recorded activation rows. The replacement probe observed the backend’s
ordinary fused top-k operation. It reproduced all 96 baseline rows and all
248,320 vocabulary scores bit for bit. This replay and the native passive
trace provide the comparison above. [Routing scores, observer controls and
receipts](development/validation/mini-sqlite-router-2026-11-21.json).

Four reference replays tested the effect of switching the tenth expert on
the final prompt token. The probe wrote either the original ID (471) or
the ID selected by LIE (386). Both runs used the same ten routing weights.
The two controls reproduced all 96 archived activation rows and the full
vocabulary scores at their respective checkpoints.

With expert 386, the L2 distance to LIE at the output of block 17 fell from
0.06210 to 0.02696. By the last block the reduction was only 3.1%.
The probability of the recorded first reasoning token fell from 3.70% to
2.38%, further from LIE’s 36.49%. After the same 192 recorded tokens, the
reference sampler allowed only “ Use” in both runs. LIE assigned 12.02%
to end of turn there. This single expert change did not reproduce the
observed empty reply on the recorded history. Free generation and original
task completion were outside this replay.

The keeper rejected the review receipt because it reported the last tensor’s
hash in the plan field. The offline audit verified all 469 collected hashes,
reproduced the faulty receipt, and replayed the review with only the plan
field corrected. All numerical results agreed. The original failed receipt
is retained, and the independent release check passed.
[Measurements, sampler probabilities and receipt hashes](development/validation/mini-sqlite-router-transfer-2026-11-21.json).

On the archived first recurrent block, independent evaluation of the saved
gate inputs found maximum absolute errors of `1.86e-7` for decay and `1.04e-7`
for beta across 98,304 token/head pairs. Of the 6,144 last-token outputs,
6,143 matched the independently calculated F16 bits. The remaining value was
one F16 step away, near a rounding midpoint.

The final query in three of the 48 heads retained more than half its
sensitivity to the incoming state across all 2,048 tokens. The maximum was
96.40% in head 3. This calculation holds the recorded keys, gates and query
fixed and propagates a perturbation backwards. The recorded initial state was
zero. For the SQLite comparison the relevant quantity is the actual state
difference at layer 46 and its effect on the last token.
[Gate errors, rounding discrepancy and sensitivity by context length](development/validation/mini-gdn-independent-gates-r1297-2026-11-21.json).

The November 20 regex-log repeat passed in 6 min 52 s with a server-side limit
of 8,192 reasoning tokens per reply. With the same binary and settings apart
from this limit, R1270 passed in 16 min 32 s. The first agent step arrived in
4 min 03 s versus 11 min 12 s. The new run generated 12,078 tokens in four
replies. Only the first needed forced closure. All four had visible content.
Harbor reported zero parser warnings or rejections. The first expression
gave a wrong match on the original sample. The agent revised it on turn 2,
and the final expression passed the original verifier and 396 calendar checks.
Across the separate first-attempt medium cohort, 6 of 230 replies exceeded
8,192 reasoning tokens. They occurred in regex-log, mailman, the scheduling
task and build-cython-ext. The four matched comparisons appear above.
[Receipts, physical close-token check and historical counts](development/validation/mini-regex-budget-r1280-2026-11-20.json).

On November 21 a second original trial with the same binary, model and 8,192-token
limit passed in 6 min 41 s. All four replies had visible content and the parser
accepted them without warnings. The first turn wrote the final expression. It
matched all 366 valid dates in the calendar probe and also accepted four impossible
ones. It selected November 31 over an earlier valid date on three of the 2,498 ASCII
checks. The agent's own terminal check matched April 31. The CPU decoder recovered
the 851 bytes of user feedback, including the match, from the 3,203 physical input
IDs of turn 3. The comparison excludes eight trailing linefeeds. On turn 3 the
agent accepted the result and requested completion, which it confirmed on turn 4.
A04 stays open. These two unseeded trials cannot attribute the difference in the
saved expressions to the reasoning limit.
[Trial, captured feedback and independent checks](development/validation/mini-regex-budget-repeat-r1317-2026-11-21.json).

An offline check also exercised decimal octets 0–300 in each position,
leading zeros, ASCII boundaries, the last valid date and isolation between
log lines. On 2,498 inputs the first saved R1280 expression failed 12
checks involving multiple dates. For example, it returned `2023-02-29`
from `192.0.2.255 2023-02-29 2100-11-30`. The task allows February 29
in every year and asks for the last date. The expression written on turn
2 returned `2100-11-30` and passed all 2,498 checks. The final R1270
and published Gufo expressions also passed every check. These are checks
of the saved answers. The three original Harbor rewards remain one each.
[Source hashes and results by input family](development/validation/mini-regex-input-boundaries-2026-11-21.json).

On the original batching scheduler, the selected-medium control and the 8,192-token
repeat both passed all six verifier checks and received reward 1.

| Scheduler measurement | Medium control | Medium with 8,192 reasoning tokens per reply |
| --- | ---: | ---: |
| Wall time | 1 h 17 min 35 s | 25 min 19 s |
| Model calls | 32 | 20 |
| Generated tokens | 134,563 | 47,766 |
| Core decode throughput | 40.75 tok/s | 41.00 tok/s |
| Requested terminal waits | 1,014.3 s | 148.7 s |
| Rejected JSON replies | 1 | 0 |

The repeat reached the limit on turn 13. Harbor forwarded one warning about
missing command-terminating newlines. All replies contained visible text.
The first prompts differed and the outputs diverged on their eleventh token,
so the shorter trajectory cannot be attributed entirely to the reasoning limit.
Gufo’s published Q4 trial took 2 h 02 min 20 s with a different reasoning
configuration. [Original receipts, physical replies and comparison](development/validation/mini-scheduler-budget-r1285-2026-11-20.json).

Both original mailman attempts passed local mail delivery, list creation and
the join/announce/leave flow. Gufo's published first attempt took 1 h 06 min
24 s on its separate Q4 configuration.

| Mailman measurement | Medium control | Medium with an 8,192-token limit |
| --- | ---: | ---: |
| Wall time | 47 min 28 s | 18 min 23 s |
| Verifier time | 45.14 s | 36.44 s |
| Model replies | 30 | 25 |
| Generated tokens | 71,965 | 24,050 |
| Requested terminal waits | 602.2 s | 209.5 s |
| Rejected JSON replies | 0 | 2 |
| Empty replies / repeated command cycles | 0 / 0 | 0 / 0 |

The first prompts differed, and the repeat never hit the reasoning limit.
The shorter time therefore cannot be attributed to forced reasoning closure.
At turn 6 the generated JSON repeated the end of the previous field outside
its string. At turn 8 it contained a second opening brace where the object
needed a property name. Reconstructing the visible text from the physical
tokens reproduced Harbor's input byte for byte in both cases. The next turns
executed four and two tool calls respectively. The original external checker
initially failed to bind port 19880 after release and passed on repeat.
[Original timings, rejected-response hashes and external receipts](development/validation/mini-mailman-budget-r1290-2026-11-21.json).

All 25 original requests carried the JSON instruction in the user message.
Their two HTTP body fields were `model` and `messages`. None requested
`response_format`. Turn 8 also omitted the comma between the plan and the commands. A CPU
replay located the three syntax defects in the physical token sequences.
Across all 20 token decisions covering the defects, the selected DRY policy
applied zero deduction to every possible continuation. The older policy
penalized two tokens near the end of the duplicated field, after the invalid
line had already begun. Neither policy penalized any continuation at the
duplicate brace or missing separator. These checks apply only to the recorded
histories. Both original replies retain their parser rejections.
[Per-token runtime and independent replay](development/validation/mini-mailman-json-decisions-r1290-2026-11-21.json).

Six of the 230 captured first-attempt medium replies produced more than 8,192 reasoning tokens. All six went on to produce an answer that Harbor accepted, with 19 tool calls in the native trajectories. The following counts cover only the reasoning after token 8,192 and exclude the natural close marker.

| Original task | Long turns | Reasoning tokens beyond 8,192 | Tokens ending a previously seen 32-token span | Observed tokens penalized by DRY, history 64 | Same tokens, history 1,024 |
| --- | ---: | ---: | ---: | ---: | ---: |
| regex-log | 1 | 33,686 | 2,519 | 53 | 2,802 |
| mailman | 1 | 3,502 | 6 | 0 | 51 |
| llm-inference-batching-scheduler | 3 | 12,326 | 71 | 20 | 193 |
| build-cython-ext | 1 | 938 | 0 | 2 | 29 |

The server’s DRY implementation replayed every recorded token in those tails with history lengths 64, 256 and 1,024. The independent sampler agreed on all 1,288 spot checks. Each of the six natural close markers received zero deduction at all three settings. Changing the history length primarily affected regex-log. In the scheduling task, only 71 of 12,326 tail tokens ended an exact repeated 32-token span anywhere in the available history. Verbal restatements may use different tokens. Those three turns motivated the original scheduler repeat reported above. [Physical token joins, sampler controls and per-turn results](development/validation/mini-long-reasoning-tail-2026-11-20.json).

Harbor returned visible assistant messages to LIE on the following turns.
Across the 230 selected medium requests, the 2,526 historical assistant
messages contained zero reasoning fields and zero literal thought delimiters.
The model template still wrapped each of those messages in an empty four-token
thought frame. Re-encoding with `preserve_thinking=false` removed those exact
four tokens each time and preserved every other token ID, including the
opening of the new reply.

Of the 10,104 frame tokens in the recorded prompts, 8,552 fell in a prefix
already covered by the cache and 1,552 fell among 525,415 tokens processed
in prefill. For the scheduler, 140 fell among 134,251 prefill tokens. Its
longest input would shrink from 100,391 to 100,267 tokens. The recorded
32 requests took 112.49 s in prefill and 3,302.38 s in decode. The budgeted scheduler repeat used the same prompt template. Cache behavior, timing and quality with a different
template still require a model run.
[Exact token comparisons and task timings](development/validation/mini-reasoning-history-physical-cost-2026-11-20.json).

The native C17 renderer and tokenizer reproduced every ID in all 230 original inputs with the default profile. For the three empty finals, the two history settings share 1,198 leading tokens on nginx, 802 on SQLite and 1,159 on Cython. Each common prefix ends inside the first 2,048-token cache block. The prepared comparison therefore starts both arms cold and keeps the same recorded reasoning prefix within each pair. Whether either policy changes the final reply remains open. [Per-turn measurements and input hashes](development/validation/mini-native-reasoning-history-2026-11-21.json).

The three empty replies in the selected first attempts ended after 40
reasoning tokens on nginx, 192 on SQLite and 62 on Cython. The 8,192-token
budget used in the regex repeat would never trigger on those observed replies.
Earlier replies in the same nginx and SQLite trials also stayed below the
threshold. Cython exceeded it on turn 8, before its empty reply on turn 36.
Changing that earlier turn would require a new task run to measure the
subsequent behavior. [Physical request counts and original parser results](development/validation/mini-native-rejections-budget-2026-11-20.json).

A lower reasoning limit would also change many replies that Harbor accepted. The medium cohort has 226 accepted replies, three empty finals and one other parser rejection. The Qwen close sequence occupies three tokens. The table compares its IDs with the next recorded tokens at the point where the core would begin closing. Each row assumes the preceding physical history stays fixed.

| Reasoning budget | Empty replies reached strictly before their stop (of 3) | Accepted replies with different token IDs at the forced close (of 226) |
| ---: | ---: | ---: |
| 42 | 3 | 195 |
| 64 | 2 | 181 |
| 194 | 1 | 121 |
| 8,192 | 0 | 6 |

The accepted replies at risk at 42 tokens had genuine visible output. Whether a lower cap would preserve their answers or task rewards requires generation. The four existing 8,192-token repeats recorded the full three-token forced suffix on three of 84 replies. Keep this cap as a measured option for long reasoning. [Physical comparisons and original capped trials](development/validation/mini-early-reasoning-budget-2026-11-21.json).

Gufo and LIE also agree on how a parser rejection enters the next prompt in the observed recoveries. For each of seven published Gufo recoveries, only the encoding with an empty historical thought frame matched the next prompt’s token-count increase. Dropping the frame predicted four fewer tokens every time. Resending the recorded reasoning predicted 68 to 4,620 added tokens on the two empty Gufo replies, both of which actually added 51. All four LIE recovery inputs were reproduced in full, ID for ID, with the empty frame. Gufo publishes token counts, so its result is limited to distinguishing the three tested encodings. Keep the existing history behavior for comparisons with these runs. [Per-turn counts and LIE physical-input checks](development/validation/mini-rejection-history-gufo-lie-2026-11-21.json).

The November 20 nginx repeat passed in 3 min 35 s. All four replies contained
visible content and matched the original Harbor parser and command records.
Each reply ended at a position where the target sampler retained only the
end-of-turn token. One used a direct target draw and three accepted an MTP
proposal. The CPU replay reproduced all four recorded token choices, acceptance
decisions and subsequent random states. Harbor recorded zero parser warnings
or rejections. LIE recorded zero token-loop episodes. The earlier nginx pass
in 3 min 23 s included an empty third reply. That historical decision still
lacks a live sampling trace, so A02 remains open.
[Four native replies and end-of-turn decisions](development/validation/mini-nginx-stop-capture-r1277-2026-11-20.json).

The original scheduling task passed with the additional `[` repetition-penalty
breaker in 51 min 27 s. The selected medium control passed in 1 h 17 min
35 s and an earlier medium trial passed in 40 min 20 s. Harbor accepted all
21 replies in the new trial. On turn 16 it extracted JSON from mixed content
and forwarded one warning. LIE recorded zero empty replies and zero token-loop
episodes. The trial still spent 73,829 tokens on reasoning. This single
repeat leaves the cause of long reasoning open.
[Original receipts, native phases and Gufo timing](development/validation/mini-scheduler-bracket-r1274-2026-11-20.json).

On turn 5 of the failed regex repeat, the first token determined whether the
following period had a valid JSON escape. An apostrophe alone had 51.79%
probability. After it, the target selected a token containing two backslashes
and a period with probability one. An apostrophe and one backslash in a
single token had 48.21% probability. After this token, the target selected
a period with probability one. The original reply followed the second path.
The first path adds exactly one backslash to the saved response when the
subsequent bytes are held fixed. Harbor accepted that copy and parsed its
two commands offline. The original rejection executed zero commands.

The rebuilt RAM and cold target rows matched across the full vocabulary.
The additional `[` breaker left both branches unchanged. The same trial's
turn 4 provides a control in which the valid double backslash had probability
one. These observations locate the ambiguity in the model's first draw at
this specific prefix. The historical random state is unavailable.
[Token probabilities, original parser check and GPU receipts](development/validation/mini-regex-two-token-paths-r1275-2026-11-20.json).

An independent backend evaluated the same weights and 13,560 input tokens
in four processes. Both backends ranked the apostrophe alone first and the
apostrophe with a backslash second. Under the same sampler the second token
had 48.21% probability in LIE. The reference assigned it 21.54% and 16.84%
with automatic BLAS precision, and 30.52% and 20.69% with F32 BLAS. Repeats
varied within each reference mode. These four measurements establish a
backend difference at the first draw. They leave the responsible operation
and the reference's next-token probabilities unmeasured.
[Four reference processes, logits and within-mode variation](development/validation/mini-regex-escape-reference-r1276-2026-11-20.json).

For that same draw, a reconstruction from the logits puts the difference
upstream of the final matrix multiplication. Two independent sets of 5,120
output-weight rows recovered identical Q8 codes and scales for each backend
run. The largest logit error on 2,071 held-out tokens was 0.00000207.
Under the two backends' block quantization rule, between 1,993 and 2,079 of
2,560 coordinates had disjoint ranges of possible input values when comparing
LIE with the four reference runs. Repeats within the reference also differed.
The first divergent operation remains unknown.
[Held-out predictions, controls and six comparisons](development/validation/mini-regex-output-head-2026-11-20.json).

Four independent reference processes also measured the input and output of the
final mixer directly at token position 13,559, after the original 255 singleton
steps. Even with the same BLAS precision, the input differed between repeats.
The summaries give lower bounds on the RMS difference across its 10,240
values of 0.00464 for automatic precision and 0.00148 for F32 (rounded).
All four processes ranked the same two
tokens first and second. The variation therefore starts upstream of the final
mixer in the reference. A direct measurement at the corresponding LIE input is
still missing. [Reference tensor fingerprints and logit margins](development/validation/mini-regex-final-mixer-r1279-2026-11-20.json).

### Recording-tool setup on the original task images

Harbor’s original `install_only` mode reproduced the 120-second recording-tool timeout in both images with empty APT caches. Preparing the package indexes and archives before the trial let the same native installer and recorder complete in all four prepared runs. Each trial used a fresh CPU container and the same 96 KiB/s APT HTTP limit. Cache preparation used an unrestricted download in a separate container.

| Original task | Empty cache, setup | Prepared cache, setup | New cache from LIE helper, setup | Helper preparation outside trial |
| --- | ---: | ---: | ---: | ---: |
| overfull-hbox | 120.32 s, timeout | 7.32 s | 7.55 s | 10.92 s |
| fix-ocaml-gc | 120.32 s, timeout | 7.20 s | 5.65 s | 8.91 s |

The helper verifies the local image against its repository digest and prepares separate writable lists and archives for each trial. A read-only APT configuration selects the dedicated archive directory. Harbor receives the paths via its public environment mounts. The first version of the helper specified `read_only: false` on writable mounts. Harbor rejected that configuration before creating a trial. The corrected helper omits that field and both repeat trials passed setup.

All six receipts record zero agent and verifier phases. Docker recorded installer exit 0 and recorder startup on each prepared trial. Both cold trials reached the native timeout and produced no recording. The package hashes matched between independent downloads of each image. The verifier checked the six trial receipts, recording files, original task checksums, ten Harbor source hashes and retirement of the six containers. The original failures still count. Their historical link speeds remain unknown. [Per-trial receipts and image digests](development/validation/mini-recording-native-cache-r1300-2026-11-21.json). [Using the prepared cache](Q2-TERMINAL-BENCH.md#preparing-the-recording-packages-for-a-mini-trial).

The two tasks that previously exceeded Harbor's 120-second recording-tool deadline
both passed on November 20. The same original installer exited successfully in
7.70 s on OCaml and 11.61 s on overfull-hbox. The retries used the original
task checksums, server binary, medium generation settings and embedded MTP.
The November 19 failures still count in the first-attempt score. The historical link speed remains unknown. The prepared-cache correction was qualified separately above.

In a CPU diagnostic on the two original images, both cold APT acquisitions
hit the 120 s deadline with the HTTP downloader limited to 96 KiB/s.
Overfull was still retrieving indexes. OCaml had completed the index update
and was downloading packages. Each image runs a post-update hook that clears
`/var/cache/apt/archives/*.deb`. With freshly prepared indexes and the stock
archive directory, both clients contacted their repositories and downloaded
their recording packages again.

| Image | Cold acquisition | Prepared stock cache | Prepared cache in a dedicated archive directory |
| --- | ---: | ---: | ---: |
| overfull-hbox | Timeout at 120 s | 104.44 s | 1.69 s |
| fix-ocaml-gc | Timeout at 120 s | 86.13 s | 1.83 s |

The last column used a fresh container, indexes prepared for that exact image
and `Dir::Cache::archives "/var/cache/lie-mini-recording/archives";`. All four
signed release records were rechecked. All 21 Overfull and 13 OCaml archive
hashes matched the unrestricted downloads. Preparing the dedicated caches
took 9.52 and 5.79 seconds respectively at unrestricted speed.
These measurements cover acquisition. The failing historical containers have
no measurements of their link speed.
[Per-phase outcomes, received bytes and package hashes](development/validation/mini-apt-acquisition-cache-r1281-2026-11-20.json).

A second CPU test on the .155 used both original amd64 image manifests and
Harbor's complete recorded command to install tmux and asciinema. APT used
the same 96 KiB/s HTTP limit for the cold and prepared comparisons.

| Original task image | Cold install | Prepared install | Independently prepared repeat |
| --- | ---: | ---: | ---: |
| overfull-hbox | 120.00 s, timed out fetching indexes | 6.64 s | 4.78 s |
| fix-ocaml-gc | 120.00 s, timed out fetching packages | 6.42 s | 4.36 s |

Preparing each cache at unrestricted speed took 4.80–9.96 s. Both repeat
containers created a tmux session and recorded the expected output in an
asciinema event. An exploratory probe had forced the C locale and failed after
a successful installation. The recorder started with each image's inherited
locale. All package hashes matched the earlier .157 acquisition. The signed
repository metadata changed between the host experiments. The subsequent native Harbor setup comparison appears above.
[Command timings, recorder checks and package hashes](development/validation/mini-recording-install-cache-2026-11-20.json).

The host journal covers both failed setup intervals on their original boot.
It contains 62 entries during OCaml setup and 321 during overfull-hbox setup.
The only kernel or network-service entry during either failure was a blocked
UDP packet on port 5355 during OCaml setup. The successful ELF setup on the
same boot also recorded such a packet. On the next boot OCaml setup succeeded
through a WLAN disconnect and reconnect. The host journal does not identify
a mirror, DNS lookup or transfer that consumed the 120 s timeout.
[Boot IDs, native setup timestamps and journal counts](development/validation/mini-setup-host-journal-2026-11-20.json).

| Original Mini task | LIE Q2 retry | Published Gufo Q4 | LIE agent setup | LIE agent execution | LIE verifier |
| --- | ---: | ---: | ---: | ---: | ---: |
| fix-ocaml-gc | 27:20 | 1:07:54 | 25.86 s | 17:44 | 8:40 |
| overfull-hbox | 13:15 | 14:50 | 29.87 s | 11:38 | 0:38 |

Wall time also includes environment preparation and retirement. All 38 model
replies reached the original parser. OCaml had one accepted reply with extra
text before its JSON object and four empty terminal polls. Neither task
recorded an empty final answer, a parser rejection or a token-loop episode.
The initial external check found port 19880 busy. After it became available,
the same checker passed and collection verified 508 artifact hashes.
[Native receipts, setup evidence and phase timings](development/validation/mini-recording-setup-r1271-2026-11-20.json).

On the three selected-medium empty replies, both LIE and Gufo's published
response parser returned zero visible bytes from the same saved LIE output.
Cython turn 36, nginx turn 3 and SQLite turn 8 all ended with token 248046
while the reasoning channel was still open. Gufo's tokenizer treats this ID
as end-of-turn on the same Q2 metadata. Across 230 first-attempt replies,
15 replies from the separate regex repeat and 81 earlier rejected replies,
the two sets of visible answers produced identical results in Harbor's
original parser, including commands, warnings and errors. Gufo removed leading
line breaks from 307 answers. The six rejections on the selected first attempts
and repeat persisted. This establishes how the recorded outputs were presented.
The three original sampling decisions remain unresolved.
[CPU replay of 326 replies and controls](development/validation/mini-http-answer-framing-2026-11-19.json).

The selected Q2 profile has first-attempt receipts for 17 of the 19 original tasks. Across six sequential windows, 13 passed, 2 received reward zero and 2 stopped during agent setup. On the 13 tasks passed by both LIE and Gufo, summed wall time was 4:10:33 for LIE and 11:03:59 for Gufo. These times include the agent, setup and verifier. LIE used Q2 with embedded MTP, medium thinking and a 262,144-token context. The published Gufo trial used Q4 with MTP-7 and a 133,760-token context. [Per-task timings, native outcomes and parser counts](development/validation/mini-selected-medium-core19-2026-11-19.json).

Gufo's published first prompt matched the `xhigh` template length on all
17 tasks. On each task the `medium` rendering was 42 tokens shorter.
The same CPU renderer and tokenizer reproduced all physical input IDs for
49 captured LIE first requests with known effort settings. Gufo publishes
the token counts. Its deployment arguments and physical IDs are unavailable.
[Pinned renderer](https://github.com/gufo-org/gufo/blob/439a73a3bdd3b2cbb2ddbe75bec73260343b6af6/src/models/qwen/chat_template.cpp) · [Per-task counts and receipts](development/validation/mini-gufo-first-effort-and-parser-2026-11-19.json).

On the 15 tasks where both systems reached inference, Gufo had seven
intermediate parser rejections in 379 replies. Selected LIE medium had four
in 230. Both recovered on the following turn in every case. On Cython both
systems produced a zero-byte final answer and then a valid reply with two
tool calls. Gufo also produced an empty answer on COBOL. LIE produced two
others on nginx and SQLite. Neither selected-medium verifier failure (Git or
MTEB) had a parser rejection. The original sampling cause of the empty LIE
answers remains open. [Original feedback, recovery times and task outcomes](development/validation/mini-gufo-first-effort-and-parser-2026-11-19.json).

The batching scheduler passed in 1 h 17 min 35 s. The previous medium attempt
passed in 40 min 20 s and Gufo passed in 2 h 02 min 20 s. LIE generated
134,563 tokens across 32 calls, up from 62,140 across 27. Its decode rate
rose from 37.67 to 40.75 tokens/s. Model calls accounted for 28 min 26 s of
the 37 min 15 s increase. Across the first 27 replies, 2,998 of 81,472
reasoning tokens lay in repeated passages of at least 16 tokens within the
same reply. None lay in a repeated passage of 64 tokens. On turn 29 the
model emitted a literal tab inside the first command's JSON string. Harbor
rejected that reply and accepted the following turn. The saved output IDs
reproduce the tab. The trial also had three warning-only turns.
[Scheduler receipts, token counts and parser evidence](development/validation/mini-scheduler-medium-r1263-2026-11-19.json).

The scheduler repeat with the additional `[` breaker took 35 min 07 s from
the initial user step to the thirteenth agent step. The selected medium run
took 22 min 25 s to that step and the published Gufo Q4 run took 51 min 32 s.
They generated 68,115, 39,724 and 30,963 tokens respectively. The agents
can reach different stages of the task by the thirteenth step.

In the repeat, turn 13 alone generated 21,340 tokens. Its prefill took
3.68 s and its decode took 586.95 s. Of its 18,657 reasoning tokens, 361
belonged to exact passages of at least 16 tokens already present in the
physical input or earlier in that reasoning. No such passage reached 64
tokens. This measure leaves paraphrases unclassified. At turn 9, all six
candidate plans that the agent evaluated exceeded the task's sequential-time
limit. Three also exceeded the cost limit. These figures describe the agent's
own checks while the original verifier result was still pending.
[Token coverage, terminal measurements and native timestamps](development/validation/mini-scheduler-first13-r1274-2026-11-20.json).

At the scheduler's invalid tab, the repetition penalty deducted 16.413 logit
units from a token that would have opened a parenthesis. Replacing the tab
with that parenthesis made the original JSON parser accept the saved reply.
Adding `[` as a sequence breaker removed the deduction. The original token
probabilities at this position are unknown. On turn 5 of the failed regex
repeat, a backslash followed by a period formed an invalid JSON escape.
Both decisions had zero penalty on every eligible token in all three profiles.
[Physical token IDs and independent CPU replay](development/validation/mini-json-syntax-decisions-2026-11-20.json).

On the scheduler’s turn 29, the unpenalized model favored the legal token
`(l` over the tab followed by `l` by 16.231 logit units. The selected
repetition penalty reversed their order. Adding `[` as a sequence breaker
restored the legal token to probability one. Replacing just that token in
a copy of the saved reply made Harbor accept the JSON. On the regex repeat’s
turn 5, the model favored the period that completed the invalid escape by
9.048 logit units over the tested legal alternative. Both settings retained
only that period. The bracket change addresses the scheduler error at the
measured position. The regex escape needs a separate correction. The
97,940-token scheduler prefix and 13,561-token regex prefix each gave
bit-identical results with a rebuilt RAM prefix and with cold evaluation.
[Model probabilities and original parser results](development/validation/mini-json-bracket-transfer-r1273-2026-11-20.json).

The invalid escape on regex turn 5 was inside the JSON `analysis` string.
Harbor rejected the whole response before executing its commands. At the
recorded prefix, increasing `top_p` from 0.95 to 0.99 still selected the
invalid period with probability one. At `top_p=1` the period retained
99.739% probability. With the recorded suffix, 0.057% of draws produced a
response Harbor accepted. Even with both filters removed, the probability of
a token whose first byte could continue a JSON escape was at most 0.088%
at temperature 1. This makes the preceding choice of a backslash the next
decision to examine.

Across 1,235 replies from 57 archived trajectories there were ten native
JSON syntax rejections. Four invalid backslash escapes all occurred in
`analysis`. Two literal control characters occurred in command strings.
On four further replies the parser reported that it expected a comma. The 52 captured client
requests from the scheduler and both regex repeats contained only `model`
and `messages`. Harbor had requested the JSON in its prompt.

The model had already written five correctly escaped period examples in
the analysis fields of turns 3 and 4 of the same regex trial. Both original
JSON responses occurred verbatim in the HTTP messages and physical input
for the rejected turn 5. In overfull-hbox, a correctly escaped example on
turn 10 also reached the input for the later rejection on turn 21. At the
eight physical decisions that started or continued the four invalid escapes,
the earlier and selected repetition penalties changed zero candidate logits,
including with the additional bracket breaker. The successful bracket regex
retry had no such period escape in its five analysis fields.
[Native parser, HTTP fields and sampler checks](development/validation/mini-regex-escape-support-2026-11-20.json).

The November 19 transfer run shows two different timing regressions. On COBOL the two medium profiles both passed. The newer run took 249.50 s longer, of which 246.73 s came from the model API calls. On the Git task the newer run took 168.35 s longer and its model calls took 35.20 s less. The SSH account check failed on this run. OCaml exhausted its setup deadline before its first call. [Wall time, agent time and model API time from the original receipts](development/validation/mini-medium-transfer-timings-r1263-2026-11-19.json).

The original SQLite incident and its live replay used the same 5,176 input
tokens and restored 2,048 tokens from RAM. They diverged on the first
generated token. The original produced 192 reasoning tokens and an empty
answer. The replay produced 108 reasoning tokens, closed the reasoning
channel and returned 431 visible bytes. At this later endpoint the MTP
proposal and target each assigned probability one to end-of-turn after
sampling filters. CPU replay of the saved decisions reproduced the token,
acceptance and RNG state. The original endpoint's logits and RNG are still
unavailable. TB-A02 remains open.
[Live stop decisions and source bindings](development/validation/mini-sqlite-live-stop-r1262-2026-11-19.json).

For SQLite turn 8, a separate GPU diagnostic forced the recorded 5,176-token
prompt and the original reasoning up to the last period. Before the period,
the target assigned it probability one after filtering. After the period the
two remaining choices were a space followed by “Use” (87.98%) and end of
turn (12.02%). Turning the repetition penalty off produced identical logits
and probabilities. Cold evaluation and a 2,048-token RAM restore matched bit
for bit across all 248,320 logits at both positions.

With seed 42 the MTP draft proposed a newline, which the target rejected.
A residual draw then selected end of turn. Direct target sampling with the
same initial seed selected “ Use”. On 1,048,576 CPU draws using the measured
distributions and the production sampler, AR stopped 12.027% of the time and
MTP stopped 12.041%. The original turn's random state remains unavailable.
[GPU comparisons, sampled probabilities and CPU replay](development/validation/mini-sqlite-original-stop-r1272-2026-11-20.json).

Lowering the nucleus threshold from 0.95 to 0.85 removed the stop token
after the final period on SQLite. On the corresponding Cython prefix the
same change raised the probability of stopping from 87.41% to 100%.
The nginx probability stayed at 41.91%. On 18 scored scheduler endings
and two SQLite replay endings with visible answers, the stop token
retained probability one in every case at both thresholds. The selected medium
profile keeps `top_p=0.95`.
[Eight thresholds on 26 saved positions](development/validation/mini-empty-nucleus-controls-2026-11-20.json).

The ten selected trajectories contain five warning-only turns and three
parser rejections whose repair messages also carried warnings. The latter
occurred on Cython, nginx and SQLite. Earlier counts of forwarded warnings
included only the warning-only message format. [Per-task counts](development/validation/mini-sqlite-live-stop-r1262-2026-11-19.json).

The selected medium profile has produced three empty final answers in 137
agent replies across ten scored tasks. The latest occurred on SQLite turn
8. The model emitted 192 reasoning tokens, ended with a period and stopped
before closing the reasoning channel. The parser feedback reached turn 9,
which produced an accepted reply. The task passed in 9 min 15 s. PyPI passed
with nine accepted replies. Both tasks had zero token-loop episodes.

The selected LIE first attempt and its unseeded repeat used the same binary,
model and generation settings on `regex-log`. Both reached the original
verifier. Its first attempt passed in 25:10. The repeat failed in 23:33.

| Original trial | Wall time | First user step to first agent step | First response tokens | Later turns and other trial time¹ |
| --- | ---: | ---: | ---: | ---: |
| Earlier LIE Q2 medium | 13:23 | 8:28 | 20,192 | 4:55 |
| Selected LIE Q2 medium | 25:10 | 17:31 | 43,201 | 7:39 |
| Published Gufo Q4 MTP-7 | 16:44 | 2:10 | 4,824 | 14:34 |
| Selected LIE Q2 medium, repeat | 23:33 | 7:39 | 17,758 | 15:54 |
| LIE Q2 medium with additional `[` sequence breaker | 16:32 | 11:12 | 27,272 | 5:19 |

¹ The last column includes time before the first user step and after the final agent step. The first interval includes model and terminal work. LIE's measured first-call prefill took 1.06 s on the selected profile and 1.14 s previously. Gufo's published transcript gives step timestamps and token counts. Its initial terminal display adds a Podman banner, ANSI formatting and CRLF line endings. [Native LIE request timings](development/validation/mini-regex-reasoning-history-r1261-2026-11-19.json) · [Published Gufo trajectory](https://github.com/kyuz0/terminal-bench-mini/blob/60739af26cf4714792e215675a0e033eff042c12/results/suites/core19-8db507125de192b10b0930110efe9e014696fa30c274dc8e76c8337a84e23cf7/strix-halo/Qwen3.8-Flash-Next-UD-Q4_K_XL-2b5b4e93-Gufo-rocm-UD-Q4_K_XL-mtp-7-terminus-2-041be57b1df36c2202e6a7f69423c7c391b6f9e42882228a13ea3046888f67c8_results/transcript-regex-log.json).

The agent wrote a day range of 01–29 in five commands. Its own checks expected
valid January 30 and December 31 dates to be rejected. The verifier found
eight of nine expected dates across 25 log lines. It missed `2016-12-31`.
Replaying the generated expression on CPU reproduced all eight matches.
On the same broadcast IP, changing only the day to 29 yielded a match.
Harbor also rejected turn 5 for invalid JSON and turn 7 for missing fields.
The repeat took 15 replies, with zero empty replies or detected token-loop
episodes. The first-attempt suite counts still cover 17 distinct tasks.
[Native timings, verifier evidence and date controls](development/validation/mini-regex-original-repeat-r1266-2026-11-19.json).

An offline calendar check applied each saved expression to the same IPv4
address with days 00–32 in each month of 2024. The task allows February
29. Of 396 probes, 366 dates are valid.

| Saved regex-log solution | Original verifier reward | Valid dates matched out of 366 | Invalid dates accepted out of 30 |
|---|---:|---:|---:|
| Earlier LIE medium, DRY length 8 | 1 | 366 | 0 |
| Selected LIE medium, DRY length 11, first attempt | 1 | 358 | 0 |
| Selected LIE medium, DRY length 11, repeat | 0 | 348 | 0 |
| LIE medium, DRY length 11 with additional `[` breaker | 1 | 366 | 0 |
| Published Gufo Q4 MTP-7 | 1 | 366 | 0 |

On November 20 the new attempt passed in 991.70 s, 12.25 s shorter than
Gufo's published run. The agent sent five replies. Harbor accepted the
first with a warning about text before the JSON object. There were zero
parser rejections, empty replies or detected token-loop episodes. The
saved expression reproduced the nine expected matches on the 25 original
log lines. It also passed all 396 additional date probes. This single
unseeded repeat leaves the first-attempt suite totals unchanged.
[Original timings, calendar checks and release](development/validation/mini-regex-bracket-r1270-2026-11-20.json).

In the expression written by the passing run, the extra breaker changed
at least one score at four of 87 token positions. Three emitted tokens
lost a deduction. The `3` that starts the `30` alternative would have
lost 16.413 logit units under the previous settings. The correct `0` in
the 30-day months' `[12][0-9]` range had zero deduction with either
setting on this run's history. The original model probabilities at these
positions are unknown.

The first selected solution used `[12][1-9]` for days 10–29 of 30-day
months. It missed the 10th and 20th in April, June, September and November.
In the repeat the agent applied February's 29-day limit to every month.
The instruction survived all 20 original requests across these two trials.
The independent tokenizer reproduced all 286,953 physical input IDs.
Decoding the recorded output IDs and replaying Harbor's original parser
reproduced all 23 terminal commands and both parser rejections.

Two of the 15 archived trials with the same regex task checksum reached the
verifier and missed December 31. Eleven passed and two ended with exceptions.
Both expressions accepted 348 of the 366 dates in 2024. They missed all
18 valid dates on the 30th or 31st. Both also missed December 30 and 31
with either of two IPv4 addresses, in either order.
One trial used thinking off on November 7. The other used medium on November
19. The profiles and binaries differed.

On the medium repeat the agent saw its December 31 self-test fail on turns
3, 4, 8 and 10. Turn 11 also showed that the broadcast address matched on
its own. All five observations reached the physical model input on turn 12.
The agent then changed the expected answer to an empty list. Its own test
passed and the official verifier still failed. At all 53 output positions
that wrote those five expectations, the selected repetition policy applied
zero deductions to all candidate tokens. On the final decision the earlier
policy would have penalized the start of a nonempty list by 3.0625. The
original probabilities at that decision are unavailable.
[Original failure receipts, feedback and fixed-history sampler checks](development/validation/mini-regex-selftest-feedback-2026-11-19.json).

Adding `[` to the three selected DRY sequence breakers removed the
9.37890625 deduction on the correct zero in the first selected calendar
expression. In the later failed repeat both configurations gave every
candidate zero deduction when the agent ended the day range at 29.

Across 230 first-attempt replies and the 15-reply repeat, the additional
breaker removed deductions from 132 emitted reasoning tokens and 61 answer
tokens. Every competitor kept its score at all 245 recorded stops, including
the three empty finals. On six saved diagnostic model rows from Headless,
Cython and nginx, all adjusted logits and filtered probabilities stayed
identical. On the separate SPARQL reasoning cycle, both settings penalized
243,817 of 243,842 emitted tokens.
[Policy, per-task counts and full-row comparisons](development/validation/mini-dry-square-bracket-2026-11-19.json).

R1268 reconstructed the two calendar prefixes on the GPU. On the first selected
prefix, the raw score for `0` exceeded the score for `1` by 8.389. The DRY
deduction of 9.379 reversed their order. After top-k and top-p filtering, the
probabilities were 6.72% for `0` and 18.08% for `1`. Adding `[` to the
breakers changed one score and left only `0` in the sampling distribution.
On the earlier medium prefix, both breaker settings gave `0` a probability
of 100%. In the saved first expression, editing that digit in the capturing
group recovered all eight missing dates with zero false positives on the 396
probes. The original verifier's 25 lines returned the same nine dates for both
expressions. The original random draw is unavailable. A full task score with
the extra breaker remains unmeasured. [Numerical results and calendar checks](development/validation/mini-regex-day-targets-r1268-2026-11-20.json).

At the first selected solution's incorrect digit, both DRY settings
deducted 9.37890625 from the logit for `0`. They left the emitted `1`
unchanged. On a different prefix in the earlier medium run, the model
emitted the correct `0` despite a smaller deduction of 1.75. In the repeat
neither setting applied any deduction to any
candidate across the 20 positions that wrote the day range. The original
pre-penalty probabilities are unavailable. Across 15 paired first attempts
that reached inference, the earlier profile passed 12 and the selected
profile passed 13. [Token, parser, sampler and calendar checks](development/validation/mini-regex-command-and-calendar-2026-11-19.json).

On all 15 tasks that reached inference in both medium profiles, the same binary and Q2 model produced different first replies. The first differing token occurred between positions 3 and 33 inclusive. The archived first inputs differed only in their terminal container identifiers after decoding the physical IDs. Neither run supplied a seed. Through the first different token, replay of both DRY settings on each accepted token history gave zero deductions for every possible target token. In `regex-log` the replies diverged at token 29. The R1264 plan targets a later repeat after 343 generated tokens on the selected trajectory. The original speculative draft histories and random draws are unavailable. [Per-task comparisons and timing definitions](development/validation/mini-paired-first-turns-2026-11-19.json).

The proposed repetition control would extend DRY history to 256 tokens when a 16-token reasoning sequence repeats. That condition stayed false at all 297 recorded decision positions across the three empty replies, including the three stop decisions. The repetition issue and the empty-answer issue still need separate qualification. [Per-turn checks against the original token streams](development/validation/mini-empty-final-history-trigger-2026-11-19.json).

For the first `regex-log` reply the longer history would increase the
penalty on 991 of 41,622 eligible LIE tokens and 106 of 4,321 re-encoded
Gufo tokens. The two rates are close despite the difference in duration.
Restricting the change to reasoning after 8,192 tokens retained 815 of
the LIE positions on that reply. It also affected 39 positions across three
later LIE replies from other tasks and zero observed Gufo positions across
the 379 matched replies. These counts use physical IDs for LIE and
re-tokenized public text for Gufo. The effect on answers and latency needs
an inference measurement. [First and later turn counts](development/validation/mini-regex-conditional-history-transfer-2026-11-19.json).

The R1264 diagnostic was admitted on the previous boot. After the reboot
the masked preflight receipt survived, the capture-session file had zero
bytes, and neither numerical row survived. The previous registry ends at
admission. At 13:07 UTC both service ports were free, and the new boot had
a ComfyUI process registered with KFD. [Boot and capture inventory](development/validation/mini-regex-post-reboot-2026-11-19.json).

On the first selected-medium `regex-log` reply, the repetition trigger first changed a deduction after 343 generated reasoning tokens. It affected one of 248,320 possible next tokens. The token actually emitted would receive a deduction of 87.96 with the longer history. At the preceding position the trigger stayed off. Both C17 and the independent reference reproduced the deductions across the vocabulary. The model probabilities and effect on task duration at those positions remain unmeasured. [Exact input prefixes and deduction checks](development/validation/mini-regex-reasoning-history-r1261-2026-11-19.json).

The SQLite reply also tests the completion-phrase hypothesis from Cython
and nginx. None of the previously specified phrases occurred in its last
512 reasoning characters. The selected and previous DRY profiles applied
zero deductions at all 193 recorded positions on this turn. This reply spent
4.11 s in model decode. The 159.17 s increase from the previous medium SQLite
run included 49.90 s in model API calls, 52.80 s elsewhere in the agent phase
and 56.47 s outside that phase. The original terminal logits and RNG were
unavailable. [SQLite incident, parser feedback and measured timings](development/validation/mini-heldout-medium-r1260-2026-11-19.json).

On nginx turn 3 the replay assigned 41.91% to ending the turn after the last
period and 58.09% to a newline. Following the newline made the reasoning-close
token the sole retained choice. At both measured positions all 248,320 F32
logits matched bit for bit between a freshly restored 4,096-token checkpoint
and a full 5,843-token prefill. Both repetition settings and a disabled-DRY
control gave the same distributions.

After the period the MTP draft assigned 21.55% to stop. The verifier accepted
a proposed stop with probability one. Accounting for rejected drafts gave
the same overall 41.91% stop probability as ordinary decoding. Nine runs
exercised this path with the same seed. The original trial's randomness and
checkpoint contents are unavailable. TB-A02 remains open.
[Paired GPU rows, independent sampling replay and seven negative controls](development/validation/mini-nginx-restored-target-r1259-2026-11-19.json).

For all five nginx turns and eleven Git turns, the original GGUF chat template
reproduced the physical prompt bytes. The independent tokenizer reproduced
all 84,811 input IDs, including the prefix of nginx turn 3.
[Template, tokenizer and original request checks](development/validation/mini-git-nginx-input-parity-2026-11-19.json).

The selected medium profile reproduced a reasoning-only stop on a second
original task. On nginx turn 3, 40 reasoning tokens preceded end-of-turn.
The model generated zero answer bytes. The physical input contained 5,843
tokens, including 4,096 restored from cache. Neither repetition setting
applied a deduction on any of the 41 observed positions. The next request
contained Harbor's complete parser feedback and produced an accepted reply.
Live terminal logits and RNG were unavailable, so the reason for that draw
remains open. Git turns 2 and 5 triggered a warning for missing newlines
between commands. Both tasks passed on the first attempt.
[Per-turn measurements and original scores](development/validation/mini-heldout-medium-r1257-2026-11-19.json).

Eight distinct tasks now have results on this selected profile. The server
recorded zero token-loop episodes across 111 replies. Two replies ended with
an empty final and five accepted turns received parser warnings. Regex remains
slower than the published Gufo trial. [Eight-task comparison](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-MEDIUM-SELECTED-R1257.md).

The independent HIP backend also gave the end-of-turn token positive
probability on the Cython turn-36 input. The saved LIE cold target gave
87.41%. Two fresh reference processes in automatic BLAS mode gave 18.74%
and 14.14%. Two fresh processes using F32 for the observed HC BLAS call
gave 69.89% and 79.43%. All five rows retained the same three choices
after sampling filters. The close-reasoning token was outside the retained
set at this position. The original live terminal draw remains unavailable.

The original GGUF template reproduced all 3,781,983 prompt bytes from
the 40 scored Cython requests. The independent tokenizer reproduced all
1,193,893 input IDs. A template or tokenizer discrepancy cannot account
for the empty answer on this trajectory. Numerical differences affect
how likely the stop is, and the reference itself varies between processes.
[Input audit, four process receipts and post-filter distributions](development/validation/mini-cython-reference-r1255-2026-11-19.json).

In the first selected-medium `regex-log` reply, 6,000 of the 41,878 tokens
before the reasoning close occurred in a passage of at least 32 tokens
seen earlier. Only 79 had a matching passage starting within the previous
64 positions. The same measure covered 2,130 of 18,701 tokens on the earlier
medium run. A distant repeated passage can contain useful code. These
counts cannot determine how many seconds a shorter answer would save.

On the six scored trials of the selected profile, extending DRY history from
64 to 256 would have penalized the observed token at 2,995 additional
reasoning positions and 362 additional answer positions. All 95 observed
stop decisions and all 94 reasoning-close tokens had zero deduction at both
lengths. Headless and OpenSSL gained only answer deductions on their recorded
paths. The evidence supports testing a longer history selectively during
reasoning before promoting a global setting.
[Original timings, overlap measurements and independent sampler checks](development/validation/mini-regex-repeated-passages-r1256-2026-11-19.json).

An offline test activated the longer history only when the previous 16
reasoning tokens matched an earlier disjoint passage within 256 tokens.
Across the eight original selected-medium tasks, it would add deductions to
1,623 observed reasoning tokens. Of those, 978 fell in exact repeated passages
of at least 32 tokens. The global extension would also add deductions to 393
visible answer tokens. The selective rule left all recorded visible answers,
reasoning closes and stop tokens at their original deduction on these fixed
paths. Its effect on generated output, elapsed time and task scores is open.
[Per-task coverage and exhaustive short-sequence controls](development/validation/mini-regex-reasoning-history-r1261-2026-11-19.json).

On Cython turn 36 the reproduced Q2 target favored ending the turn while
the reasoning channel was still open. At the last two observed positions,
the prompt and all earlier output tokens came from the original request.

| Cold target position | Tokens retained after top-k and top-p |
| --- | --- |
| Before the last period | Period 100% |
| After the period | End of turn 87.41%, one newline 6.53%, two newlines 6.06% |
| After the period and one newline | Reasoning close 100% |
| After the period and two newlines | “Actually” 50.91%, “Wait” 40.99%, “Looking” 4.27%, “The” 3.83% |

The last two rows are conditional continuations. The original trial stopped
after the period. All 39 other Cython replies on this profile emitted the
reasoning-close token and a nonblank answer. In 36 replies a period and up
to three newline tokens immediately preceded the close marker.

With the selected, previous and disabled DRY settings, all 248,320 scores on
each of the first two rows were unaffected by DRY. Nine captured MTP
verification paths reached the post-period row after emitting the period.
Their target scores and 64-token histories matched the independent singleton
replay bit for bit. The draft proposed two newlines. After rejection, all
residual sampling probability was on the end-of-turn token.

These measurements reproduce the symptom with a cold prompt. The live request
restored 43,008 prompt tokens, and its terminal row and random draw were not
saved. A comparison on the same weights and physical prefix with an independent
backend can distinguish model behavior from LIE-specific numerical variation.
TB-A02 remains open. [Target probabilities, native receipts and original trial counts](development/validation/mini-cython-empty-conditional-r1253-r1254-2026-11-19.json).

The selected medium profile reproduced an empty final on Cython turn 36.
The server recorded 62 reasoning tokens, a natural stop and zero answer
bytes. Replaying the original parser on the physical output reproduced its
rejection. The corrective text reached the next 44,715-token physical input,
and Harbor accepted turn 37. Both DRY settings applied zero deductions at
every accepted target position and the stop. The original sampling draw and
logits are unavailable. TB-A02 remains open.

Regex passed with two forwarded warnings about extra text before JSON and zero
rejected replies. Its first reply spent 17 min 22 s in decode at 41.46 tok/s.
The earlier medium run spent 8 min 20 s at 40.39 tok/s. Reasoning token counts
were 41,879 and 18,702 respectively. Both current tasks had zero repeated-token
episodes, failed requests and empty terminal polls.
[Original receipts, timing and physical reply checks](development/validation/mini-heldout-medium-regression-r1250-2026-11-19.json).

On the original `build-cython-ext` task, 11 min 34 s of the high run elapsed
with the shell prompt visible and a quiet terminal before the next command
in the same agent reply. This covered 16 of 18 adjacent pairs whose first
command requested at least ten seconds. The earlier medium run accumulated
1 min 35 s across four of six such pairs. Each interval ends at the next
recorded input, so a subsequent model call cannot account for these seconds.
Background processes could still be working. The recordings do not establish
how much time shorter waits would save.
[Original terminal intervals and inclusion rules](development/validation/mini-shell-prompt-timing-r1252-2026-11-19.json).

In the original high `mteb-retrieve` run, changing the embedding API's query
role changed the document at rank five. The agent received both ranked lists
in the next physical model input. It selected the default role, read back the
written document, and confirmed completion. The original verifier expected
the result produced with the explicit query role. Medium used separate query
and passage roles and passed.

On high `extract-elf`, the agent checked that its file contained 698 integer
entries. The original verifier reported zero coverage of the required addresses.
The submitted extractor added a fixed base to position-independent ELF files.
On a fresh host build of the verifier's C sample, that shift preserved zero of
119 reference keys. Using the addresses from the file matched all 119 keys and
values. A fixed-address build matched all 115 keys with either convention.
The host builds are separate from the original verifier binary.
[Archived decisions, physical feedback and independent static check](development/validation/mini-high-verifier-decisions-r1251-2026-11-19.json).

On the failed medium `headless-terminal` trial, 36 min 41 s elapsed between
the agent starting a recursive search at the filesystem root (turn 5) and the
next recorded shell prompt (turn 83). The PTY received 80 literal `C-c` strings
followed by Enter and 13 actual Ctrl+C bytes during that interval. The two
subsequent source submissions reached the PTY before the shell displayed a
fresh prompt. The recording cannot identify which process received a signal.
Of 31 turns that requested only a poll, six contained terminal output. Harbor
labelled all 25 silent intervals “New Terminal Output”.

The original task instructions require a newline after every command and also
list bare `C-c` as the Ctrl+C key. On turns 9, 30, 44 and 61 the parser told
the agent to append a newline to ten commands that had already sent Ctrl+C.
All four warnings appear in the next physical model input. In each case the
next input submitted to the PTY was the four-byte literal `43 2d 63 0a`.
Two of those submissions followed intervening rejected replies. The failed
verifier separately reported that a file still existed after cancellation.

Later in the same trial the model emitted the duration as a JSON string
13 times. The original parser accepted each response, used its one-second
fallback and forwarded a warning. All 13 warnings reached the next physical
model input. The passing seven-reply follow-up had zero polls and zero
forwarded warnings. The LIE audit now counts warning-bearing turns separately
from rejected responses and warnings printed by task programs.
[PTY and model-input evidence](development/validation/mini-headless-terminal-polls-r1249-2026-11-19.json).

R1247 completed the original medium Mailman and OpenSSL tasks with two
rewards in two attempts. Mailman's verifier confirmed subscription, mailbox
delivery and unsubscription. The agent used 30 replies and one empty terminal
poll. The transcript includes intermediate Python configuration errors and
the verifier emitted nine deprecation warnings. OpenSSL took four replies
and passed six checks. Across both tasks, Harbor rejected zero replies and
the server recorded zero failed requests and zero repeated-token episodes.
The two unseeded runs first diverged from their respective baselines before
the target repetition penalty changed a score. The latest full medium suite
score is 16/19. [Retired transfer trials](development/validation/mini-original-transfer-result-r1247-2026-11-19.json).

The original medium run issued 44 terminal calls with a zero-length payload.
The original high run issued 22. LIE's earlier audit counted whitespace as
empty, which added 32 Enter inputs on medium headless and 15 on high ELF.
The nonblocking Harbor path preserves the newline when it constructs the
tmux command. Inferring a stalled agent still requires the surrounding
terminal output. [Recount of 40 original trajectories](development/validation/mini-native-terminal-waits-r1248-2026-11-19.json).

The R1094 medium Mailman agent ran the task's `eval.py` helper. The helper
sends a join request and checks that the user becomes a subscriber. The
original verifier also sends a post, opens the subscriber's mailbox and then
tests leaving. After the helper reported a successful subscription, the
agent marked the task complete twice as Harbor requires. The whole successful
helper observation reached the next 37,383-token physical prompt. The
verifier subsequently found zero announcement messages and expected one.
In the passing high trial the agent independently posted a message and
observed it in the subscriber mailbox. The failed trial's final mail queue
and moderation state remain unknown.

On the medium OpenSSL failure, LIE delivered both the initial missing-module
error and the later successful shell self-check in full to the next model
inputs. The generated certificate script ran with `python3` in the agent's
shell. The verifier ran it with `python` and reported a missing
`cryptography` module. R1247's first task passed all six original checks in
165.070 seconds. Its generated script imported four standard-library modules
and called OpenSSL. One trial establishes that this failure was avoided on
this occasion. [Physical inputs and self-check coverage](development/validation/mini-application-feedback-openssl-mailman-r1247-2026-11-19.json).
[Original OpenSSL outcome](development/validation/mini-transfer-original-openssl-r1247-2026-11-19.json).

On November 19 the medium profile with DRY allowed length 11 and multiplier
5.359375 passed the original headless and SPARQL tasks in one attempt each.
Headless passed all seven checks, including cancellation. Across 16 replies
there were zero parser rejections, empty waits, repeated-token episodes and
backend request failures. The agent encountered a Python import error on
headless and a missing `pip` executable and module on SPARQL. SPARQL's
verifier emitted the same 581 deprecation warnings as the previous medium run.

On each original target history, both DRY settings gave zero deductions up
to and including the first differing output token. The first headless replies
differed at token 19 and the first SPARQL replies at token 16. Neither run
specified a seed, and the physical prompts include different container
hostnames. The candidate produced a passing headless trajectory. The cause
of the time difference and the general rejection rate remain open.
[Two-task receipts and replay](development/validation/mini-dry-onset11-original-result-r1246-2026-11-19.json).

The medium and high runs produced 81 rejected replies. In all 81 cases the next
physical prompt contained the rejected answer and Harbor's correction, and its
decoded bytes matched the embedded model template. In the medium run,
`headless-terminal` accounts for 29 of 32 rejections. **26 of its 29 rejected
answers end after closing one JSON object and opening another.** Turns 47–54
produced eight different answers with this ending. They took 133.907 seconds
of decode time. Turn 55 passed the parser. In turn 52, the same 30 output
token IDs occurred both before a continuation and before the recorded stop.
R1245 reproduced both prefixes on the GPU. After filtering, the earlier row
gave newline 27.98%. On the final row, DRY subtracted 3.0625 from the newline
logit and top-p retained only the stop token. Removing that deduction restored
5.63% probability for newline. Both rows selected stop with the diagnostic seed.
The original draw and the historical model row for turn 52 are unavailable.

A candidate using the existing DRY options sets allowed length to 11 and
multiplier to 5.359375. In medium, newline was eligible for a penalty at 10
of 32 rejected replies under the baseline and at zero under the candidate.
On the saved SPARQL cycle it preserved exactly the same deductions at 243,817
positions and removed six short-match deductions. On 18 original scheduler
terminal rows, the entire filtered probability distribution matched.
These measurements concern individual decisions. R1246 supplies the first
original free-generation results for this candidate on the two tasks above.
[Paired GPU measurements and policy controls](development/validation/mini-headless-paired-stop-r1245-2026-11-19.json).

The one difference from the historical Gufo tokenizer occurs *after* an OCaml
rejection. LIE treats the two tool delimiters in the assistant's quoted history
as literal text. Applying the same rule with Gufo reproduces all 10,066 IDs.
The restored cache covered 8,192 tokens. The first differing global-tokenizer
ID was at position 9,931 (zero-based), inside the newly computed suffix.
[Recovery evidence for both runs](development/validation/mini-parser-recovery-inputs-r1244-2026-11-19.json).

On the saved 31,184-token Cython prefix, two unmodified F32 reference processes
gave different first-token decisions with the original random draw. The first
assigned 8.63% to the recorded end token and selected it. The second filtered
it out. The LIE row assigned 11.97% and reproduced the recorded stop in both
sampler implementations. With a separately recorded draw, the same LIE row
continued. The three reference pairs all chose different token IDs within
each pair under the original draw, but only the unmodified pair disagreed on
whether to choose the recorded end token. This establishes reference
variability at a decision that can produce an empty reply. TB-A02 remains
open. [CPU replay and controls](development/validation/mini-reference-stop-choices-r1243-2026-11-19.json).

The completed R1094 medium run and the published Gufo reference have a
[19-task timing and anomaly comparison](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-MEDIUM-CORE19-R1094-COMPARISON.md).

R1242 expands the reference comparison to every prefix row at the first five
layers' HC-down boundaries: **623,680 row hashes match**, while final logits
still differ (centered RMS 1.004285). The last observed boundary precedes the
layer-4 FFN body; later layers and hidden state remain unobserved. R1240's
layer-4 divergence is therefore not a stable first-fault localization across
these observation modes. No original task, harness or production numerics change;
**high/medium 16/19, three closed / five open** remain. Both processes and
external closure pass; 685 hashes, local replay and nine negative controls verify.
[Exact evidence and limitations](development/validation/mini-reference-prefix-hashes-r1241-r1242-2026-11-19.json).


Owner request, 2026-11-10: retain anomalies for subsequent investigation and
correction while the original medium/MTP/ROCm10 Core-19 R913 continues unchanged.
That original run subsequently completed; see the final reconciliation below.
This is the issue register linked from [task qualification](Q2-TERMINAL-BENCH.md),
not a replacement implementation roadmap or a new GPU/test scope. Keep IDs
stable; add evidence and closure results to the same item. A task PASS does not
close an anomaly. No item below is fixed by this documentation change.

## Checkpoint and scope

R1240 completes two matched reference BLAS captures: the same saved binary,
input, runtime and probe produce 18 identical leading saved endpoints. The
first difference is HC-down normalized input for the FFN after layer 4 recurrent
attention (relative L2 1.338e-7); the final logit centered RMS is 1.162888.
All 425 hashes and local review agree, six malformed controls fail, and the
external closure passes. No quality fix or original task rerun. Only one query
position was sampled: earlier query rows and recurrent state may already differ.
The next numerical check must use this bracket and include those missing rows
or states. Do not repeat qualified first-block/SGEMM/top-k membership checks.
[Evidence and exact limitations](development/validation/mini-reference-blas-repeat-r1240-2026-11-19.json).

R1239 identifies a concrete close-order defect in the saved generated headless
application: `close()` sets `_closed = True`, causing `terminate()` to return
before signaling, then enters an unbounded `waitpid(pid, 0)`. Literal-only
reconstruction matches the observed 1,633-line intermediate file and final
`forkpty` warning at line 787; relevant lifecycle methods are unchanged through
the offered patches. This is not a captured final disk file. An isolated
owned-child witness reproduces the skipped termination when the child survives
SIGHUP; the order-only control closes it. The actual historical child's state
and blocked stack are unavailable, so the 879.219-second gap is not conclusively
attributed. The reader is daemonized; a non-daemon-thread cause is not proven.
No task/harness patch, new model request, reward change or TB-A04 closure.
[Exact evidence and limits](development/validation/mini-headless-generated-lifetime-r1239-2026-11-19.json).

The R1180 diagnostic correction now reaches the real original-weight HTTP
server. A coherent C17 rebuild changes only four diagnostic source files;
all six retained numerical archives and imported ELF interfaces are unchanged.
Existing R1191 normal/ASan/UBSan/default-LSan results cover the same sources.
The new masked build and link checks pass; HOST peak temperature is 93 C.

Two sequential MTP-enabled requests (16 physical prompt tokens, eight output
tokens each) produce identical physical IDs and finish state, with seven draft
tokens each. Both server exits are zero. Selected capture forwards nine source
callbacks while permitting just one stored record; this request selects no stop
record. Its 16M source ceiling, one initial-target anchor, complete source
coverage and final I/O all pass. This is integration evidence; the >4M callback
boundary is covered by the earlier 4,687,635-callback HOST fixture, not this
short GPU request. No original task or throughput claim is made.

All 79 collected hashes and the independent local review agree; eight invalid
saved controls are rejected. The immediate external checker returned exit1
because both port binds failed, despite empty owned-process/group/KFD scans.
The unchanged checker later returned exit0, with both ports free and exact
registry/boot/model/receipt checks. Both receipts are retained separately; the
initial port-failure cause was not captured. No original failed trace is repaired.

This closes the pending diagnostic integration, not a generation-quality issue:
**high/medium remain 16/19; three stable anomalies closed / five open**.
No original Mini retry, harness patch, numerical policy or deployment change.
[Exact qualification and limits](development/validation/mini-source-budget-server-r1237-r1238-2026-11-19.json).

The actual failed-prefix QSA observation records 192 final query rows (12 layers
across 16 chunks), after an 80-row GPU observer copy check passes byte for byte.
Every observed cutoff has four equal scores; 180 cut through that group, but
none has the broad cutoff tie that varied in R1232's synthetic test.

R1236 replays four captured score vectors (4,096 / 16,384 / 31,232 columns) in
two independent GPU processes: 128 graphs and 4,096 selected rows. Membership
is stable and equals the original capture in every checked row. The replay
replicates each captured row 32 times; it does not reproduce the original
2,048/464-query grid or inspect the other original query rows. This is negative
evidence for the proposed mechanism on this cohort, not whole-model accuracy.
No tie-break algorithm or production policy is changed.

Eight normal/sanitized HOST CTests and six saved-review methods pass. The
private C17 observer forwards the original top-k call, reads after device
drain and preserves pending-copy lifetime. No graph callback is added. Timing
changes, and final-logit invariance is not claimed for the previously unstable
reference. Both scopes pass review/strong closure/external retirement;
977 capture plus 189 replay hashes and independent local reviews match.
Five capture and four replay invalid saved comparisons are rejected.

Original high/medium stay **16/19; three anomalies closed / five open**.
No original task retry, harness/parser patch or quality promotion. Do not
repeat unchanged top-k/SGEMM/first-block tests. The complete reference remains
unqualified as an accuracy oracle; pending source-budget GPU/server integration
and the original generation/external-wait anomalies remain separate work.
[Exact evidence and limitations](development/validation/mini-reference-topk-actual-r1233-r1236-2026-11-19.json).

R1225 narrows the repeatability investigation: 112 fixed-input synthetic SGEMMs
on the exact target runtime are bit-identical within and across two processes.
Independent FP64 comparisons pass; actual atomics mode is zero. This does not
qualify the unstable whole-model reference or recover its past environment.
All 195 collected hashes, local review and external retirement pass; no model
or original task is run and no production fix is justified by this alone.

R1226 identifies a source-supported alternative to test: reference radix top-k
uses arrival order to select equal boundary keys, while QSA expands block scores
and selects a fixed top_k+ratio-1 width. A synthetic HOST witness demonstrates
permitted differing memberships, not an observed GPU race or an original-task
cause. Verify actual cutoff ties/selected sets before any fix; changing only the
order of the same IDs does not change the downstream attention mask. Do not
repeat the completed unchanged SGEMM or first-block checks.
**High/medium 16/19, three anomalies closed / five open remain unchanged.**
[Source/runtime audit, actual numerical check and next hypothesis](development/validation/mini-reference-sgemm-r1223-r1226-2026-11-18.json).

R1222 exposes a missing prerequisite in the reference comparison: two executions
of the exact saved R1172 F32 frontend, input and runtime, without the new operand
observer, do not reproduce each other or the historical row. All 248,320 values
differ between repeats (centered RMS 1.414881, maximum absolute difference
7.298150). That historical target had only one F32 execution. Consequently the
R1217/R1221 mismatch alone cannot prove observer interference. Their frozen
failed reviews remain unchanged and their reference operands stay unqualified;
no tolerance is relaxed and no LIE production defect is inferred.

R1221's graph-preserving BLAS probe captures all 95 full-tail HC calls/190 rows;
the source's last-layer gather excludes the singleton FFN/head calls. The
96-call R1219 plan was withdrawn before stage. Four normal/sanitized HOST CTests
pass. R1221/R1222 workload exits are 0, reviews are 1, local replays match,
228/44 collected hashes verify, and both external retirement checks pass.
The next analysis must identify a concrete reference repeatability defect or
deterministic path before another paired capture. Do not repeat unchanged
full-prefix or completed first-block checks. **No original task retry or quality
fix: high/medium 16/19, three anomalies closed / five open.**
[Reference control, probe limits and receipts](development/validation/mini-reference-repeatability-r1218-r1222-2026-11-18.json).

The diagnostic now separates absolute token position from the current graph's
row count. It captures the last prompt token (31,183) in the 464-row tail after
fifteen canonical 2048-token chunks. Normal and ASan/UBSan/default-LSan CTests
cover partial tails, single-token batches, invalid geometry and device-buffer
refusal. No production numerical object or default client body changes.

R1216 stops in masked preflight because the reference frontend linked the host's
Crypto4 instead of the retained Crypto3 runtime. No model process starts. That
failure remains preserved; R1217 uses the corrected, loader-checked frontend.

Both R1217 forwards exit 0 and capture 96 endpoints. **LIE's complete 248,320
logit row is bit-identical to the original Cython failure. The reference's is
not** (centered RMS 0.7576903). The frozen reviewer therefore exits 1; local
replay agrees and all 238 collected artifact hashes verify. External retirement
passes for both scopes; no owned GPU workload remains. Workload completion is
not a passed numerical comparison or a quality repair.

Source inspection shows that the reference graph callback submits graph views
ending at observed tensors and synchronizes between them. This can alter fusion
boundaries. R1112 already recorded a failed callback-invariance case; do not
repeat that method or promote these layer distances as causal evidence. The
invariant LIE tail capture is retained for later work. A reference observation
must preserve its original graph execution before another paired comparison.
**Original high/medium remain 16/19; three anomaly IDs closed / five open.**
[Exact records, failure boundaries and receipts](development/validation/mini-prompt-tail-r1215-r1217-2026-11-18.json).

R1212/R1214 completes the observed first routed-MoE interval. The 20,480
token/expert slots and all tile maps agree; top-ten IDs and activation packing
match exactly. Independent FP64 GPU comparisons meet predefined local bounds
for routing weights, IQ2 gate/up, Q2 down and MoE combination. The passive
capture preserves all final logits. Both scopes are externally retired;
130 capture and 58 reference files rehash locally, with matching local reviews.

This checks four rows of the first prefill block using captured native inputs
at each stage. It does not qualify later layers or establish a whole-graph
precision/quality result. No production correction is justified by these
passes alone. Stop repeating this completed interval; the next comparison
must isolate a causal difference at a retained failed generation prefix.
**Three closed / five open; original high and medium 16/19.**
[Completed routed interval, numerical contracts and limits](development/validation/mini-moe-routed-r1211-r1214-2026-11-18.json).

R1208/R1210 now binds and independently checks the first router/shared path.
Actual router input is F32; the shared gate/up consumes the captured Q8 view,
and shared down consumes its native F16 output. All three fixed-input FP64 GPU
comparisons pass their predefined bounds. The shared-output input-precision
axis differs from F32 by 0.07602% for Q8 and 0.008115% for F16. Neither result
proves a generation cause or a quality fix. The original final logits remain
identical; 105 capture and 53 reference files verify, reviews agree and both
scopes are externally retired. R1212/R1214 subsequently checks actual routing
selection/normalization, routed IQ2/Q2 experts and MoE combination. **3 closed / 5 open;
high and medium 16/19** remain unchanged.
[Captured calls, numerical contracts and exact limits](development/validation/mini-moe-input-r1207-r1210-2026-11-18.json).


R1204/R1206 checks the first reached FFN HC block after the previously qualified
GDN/combine boundary. Actual down/up weights and sixteen-row operands are
captured passively; all final logits and earlier combine files remain identical.
Independent GPU FP64 checks pass predefined bounds for down, isolated
SiLU(native down/4), up/mix and inject partials. The packed Q8 view is correctly
encoded but lossy: relativeL2 error0.00654552 versus its F32 producer fits the
half-step envelope. This alone does not explain a generation failure.
Twenty-one negative comparisons are refused.110capture and55reference files
rehash locally, reviews match and both scopes are externally retired.
Source tracing shows the routed IQ2 branch consumes F16, while the shared pair
can consume Q8. Next bind these actual downstream calls and precision axes;
do not repeat unchanged first-HC/GDN/cache/sampler checks. No production or
original task change: **3 closed /5 open; high and medium16/19** unchanged.
[Actual capture, independent reference and limits](development/validation/mini-hc-ffn-r1203-r1206-2026-11-18.json).
The [preceding post-GDN combine/norm qualification](development/validation/mini-hc-combine-r1198-r1202-2026-11-18.json)
remains valid within its four-row scope.

R1195/R1197 now checks the first GDN output projection with actual captured
Q8_0 weights, F16 inputs and F32 outputs. All 10,240 values from four rows meet
predeclared independent FP64 GPU bounds (relative L2 1.87799e-5); wrong
channel/token/scale/nonfinite comparisons are rejected. The passive capture
preserves the original final logits and matches the qualified GDN last input.
The initial diagnostic-loader failure before inference remains failed; corrected
capture/reference scopes and both local reviews pass with verified retirement.
The residual/injection/normalization boundary is subsequently checked above;
FFN HC is checked above; downstream expert work remains. This is one operator boundary, not a whole-model accuracy or
generation-quality claim. **3 closed / 5 open**, original high **16/19**, unchanged.
[Numerical evidence and precise limits](development/validation/mini-gdn-output-r1193-r1197-2026-11-18.json).

The named-thinking source check confirms that Qwen effort selects prompt
instructions, separately from `reasoning_budget`. `minimal`/`low` and
`high`/`xhigh` are aliases within their respective instruction groups;
`medium` adds no effort instruction. No runtime/policy change or quality fix
follows from this check. The output projection identified after R1189 is now
checked by R1195/R1197 above. Preserve those qualified first-block controls;
later residual/HC/expert stages and later layers remain unqualified.

R1187/R1189 now checks the first complete2048-token GDN block: all12,582,912
raw outputs,786,432 final-state entries,32,768 Q/K rows and6144 epilogue values
pass predefined GPU-reference diagnostic thresholds. Native decay/beta and
sigmoid remain shared, so this is not full-model or quality proof. R1190 also
joins the final original headless inventory:73native replies exactly match
physical output, and the extra valid response is accounted for by the original
agent's command-await-before-step-recording order. It does not demonstrate a
lost LIE reply; the exact Docker/Tmux stall and post-verifier wait remain open.
R1191 completes the R1180 HTTP/core validation with8normal/sanitized HOST CTests,
using the already cached SDK. No original task, parser, reward or production
generation changes. **3 closed / 5 open** unchanged.
[State check](development/validation/mini-gdn-state-r1186-r1189-2026-11-18.json),
[handoff proof](development/validation/mini-headless-final-handoff-r1190-2026-11-18.json),
[HTTP budget checks](development/validation/mini-source-budget-http-r1191-2026-11-18.json).

R1183–R1185 independently validates the captured first GDN projection and
four-tap convolution against FP64 GPU arithmetic. All49,152 raw and10,240
convolved/activated entries meet predefined local bounds; five negative
comparisons are rejected. The initial rocBLAS synthetic-gate failure is retained;
the independent gfx1151 kernel and local replay succeed. This narrows arithmetic
attribution at that boundary, not full-model quality or the original empty-final
cause. Native SiLU is still shared. Next inspect the GDN recurrent-state/gating
transition, preserving all original failures. **3 closed / 5 open** unchanged.
[Independent arithmetic evidence and limits](development/validation/mini-gdn-fp64-r1183-r1185-2026-11-16.json).

R1181/R1182 reaches the actual first GDN projection on the original regex 10
EMPTY_FINAL prefix. The native final row remains bit-identical and all 10,240
paired F32/F16 inputs have the expected half rounding. Six private operand
artifacts and 97 collection hashes/local review verify, with clean external
retirement. This narrows wrong/stale-input attribution in that projection;
neither matrix/convolution correctness nor the model's empty-answer cause is
established. A numerical oracle must use these captured operands next, rather
than repeat unchanged cache/template/HC/final-row checks. No original task,
parser, numerical default or reward changes. **3 closed / 5 open** unchanged.
[Actual passive GDN capture and precise limits](development/validation/mini-gdn-projection-capture-r1181-r1182-2026-11-16.json).

R1180 corrects a diagnostic budget problem, not generation quality. Rebuilt
selected writers separate a16Msource-callback ceiling from the unchanged4M
stored-record ceiling and retain strict source/I/O failures. Twelve normal/
sanitized HOST CTests pass. The actual historical trace still fails coverage
under its recorded4Mbudget and its server exit1 remains unchanged. Complete
HTTP requalification is pending the unavailable YAML dependency; no original
model/task is rerun or repaired. **3 closed / 5 open** unchanged.
[Actual source-budget qualification and limits](development/validation/mini-sampling-source-budget-r1180-2026-11-16.json).

R1177/R1179extends actual row comparisons beyond the first MTP verification.
Two consumed original accepted verifier rows lie three tokens after operation
start. The OCaml accepted reply23is a positive control; the regex reply10is an
actual EMPTY_FINAL after646thought tokens. Both original rows equal fresh
current-provider causal AR bit for bit. Regex EOS raw mass remains0.999887538
in both paths. This actual failure does not show a verifier/preceding-state row
discrepancy. General neural accuracy, other rows and the cause of stopping
without a valid answer remain open. No original task retry, repair, EOS mask,
model/policy change or quality promotion. Both actual GPU scopes/reviews/
external checks pass;180collected hashes/local replays verify.
[Actual later-verifier positive and failed-reply controls](development/validation/mini-original-later-verifier-ar-r1177-r1179-2026-11-16.json).

R1173/R1176extends the physical/native audit to **all49high-suite rejections**.
Final source hashes, globally unique prompt/output count joins and exact C17
decoded answer/reasoning bytes agree. All49finish naturally; no output limit
or HTTP/UTF8/reasoning-channel corruption is observed. The original parser's
15empty/22no-object/7invalid-JSON/5missing-field rejections reproduce unchanged.
All21object-like replies that its extractor refuses also fail strict root JSON
decoding. Those are generated format failures, not evidence to relax Harbor.

The current first-HC numerical entry's archive member is identical to the
earlier fixed-input qualification. The186unchanged archive members are not
186GPU kernels and do not establish whole-model accuracy. A later-verifier
control now uses an actual consumed accepted EOS row joined to its physical
history; the original trace's source-cap failure remains failed. No original
task or parser edits/retries, numerical/policy changes or quality correction.
**3 closed / 5 open** unchanged.
[Full physical-boundary coverage and retained numerical contracts](development/validation/mini-contracts-rejection-boundaries-r1173-r1176-2026-11-16.json).

R1172completes the independent first-target comparison. The new frontend
reproduces its retained auto baseline exactly before either Cython forward.
For the original31184-token Cython input, EOS raw probability is0.105520(LIE),
0.000226488(reference auto),0.461687(reference F32). Centered full-row RMS
differences remain1.711624/1.151158against LIE. The precision control changes
the independent distribution substantially; it is not a whole-graph accuracy
oracle and does not identify the correct implementation.

With original policy/history/entropy, reference and C17 samplers agree on
filtered EOS mass0(auto)/0.487197(F32), original LIE0.119680. Both independent
draws are non-stop for that entropy. No quality correction, EOS mask, task
retry or F32 promotion follows. A02remains open: localize the first numerical
divergence with matched operator inputs instead of repeating unchanged cache
and sampler checks. Actual preflight/workload/review/external release exit0;
63collected hashes and local/native review match. **3 closed / 5 open** unchanged.
[Actual independent comparison and precise limits](development/validation/mini-cython-independent-reference-r1172-2026-11-15.json).

R1171corrects only the independent diagnostic client's empty-prefix limitation.
Its C17 parser accepts the actual31184-token prompt with no generated prefix,
while empty prompts and invalid token types/ranges remain refused. Four normal/
sanitized CTests and twelve masked actual CLI checks pass. Reference shared
libraries and successful-forward body are unchanged; no model/GPU run, original
task/harness change or numerical/quality verdict. The independent same-weight
GPU comparison is still pending. **3 closed / 5 open** unchanged.
[Source and executed HOST/CLI gates](development/validation/mini-reference-empty-prefix-r1171-2026-11-15.json).

R1169executes the preserved Cython zero-token31Kcase. Cold, partial28672-token
RAM restore and exact31184-token reuse match bit for bit, including the actual
original reply21row. Its record622and native step join final original evidence.
R1170replays the two real saved draws: equal rows, non-seed controls, histories and compiled
breakers; differing recorded entropy. Independent reference and C17 samplers
both reproduce the original stop and the new non-stop draw exactly. The original
stop has filtered mass0.119680/raw rank3. No cache/sampler discrepancy is observed
for that first decision; neural-distribution accuracy and other empty answers
are still open. No EOS mask, repair, retry/rescore or original harness change.
Both real servers/review exit0;96collected hashes and local replay pass. Original
external-port failure1is retained beside later independent retirement0.
[Actual row/draw evidence and scope](development/validation/mini-cython-first-row-r1168-r1170-2026-11-15.json).

R1167compares actual MTP state with a fresh singleton-AR reconstruction on the
same current provider. With the original9911-token OCaml prompt and32accepted
outputs, four MTP cycles emit8more tokens (accepted chain lengths up to2).
Rows before/after warmup and after the confirmed seed are bit-identical;
nine first-verification rows also match AR at their exact causal prefixes.
Actual arm drafts reach4, not the requested budget maximum8; every arm rejects
its first proposal. No deeper accepted verification, original entropy/terminal,
independent architecture, task quality or general MTP correctness is established.

Preflight/client/review/external retirement exit0,282collected hashes verify,
and local replay equals native review. R1166's missing diagnostic collection-
limits field caused a masked preflight failure before inference; its real
failures remain preserved. Scope validation now checks all referenced fields.
No Mini/Harbor/task/parser/verifier or numerical-model changes, retry or rescore.
Stable issues remain **3 closed / 5 open**. Next numerical evidence must join
actual captured terminal rows/prefixes, including the preserved Cython zero-token
case; do not repeat unchanged first-row/DRY checks.
[Matched-prefix result and precise coverage](development/validation/mini-matched-prefix-r1166-r1167-2026-11-15.json).

R1164 reconciles the final original high suite: **19/19 complete, 16 PASS/3 FAIL,
one exception**. Medium also passes 16/19, with the same original task checksums.
High gains Mailman/OpenSSL and loses ELF/MTEB; headless still times out. MTEB
fails the original `test_data_matches` assertion. The final native audit has
546 replies/547 backend completions, 49 parser rejections and 37 empty terminal waits.
The one count gap remains in interrupted headless, without inventing a missing
handoff. Fourteen rejected answers have zero answer bytes; one is whitespace-
only. No task retry, repair or rescore; no high promotion. **3 closed / 5 open**.

The selected source recorder exhausts 4194304 events, then reports 493331 missed
callbacks/77540 incomplete scopes. Its 750 saved frames pass checksums/framing,
but server exit 1/original review false and incomplete source/final-I/O remain
failures. The original external checker also exits 1 on port 19880; a later
unchanged checker independently exits 0 with clean original identities, groups,
KFD, containers, model metadata and ports. Collection verifies 3007 artifacts and
retains all failed receipt bytes. This does not make incomplete sampling data
complete or establish neural-state accuracy.

Nineteen first-case input artifacts join the final strong inventory. R1165 then
executes the retained OCaml cold/RAM case with a fresh failed-diagnostic/positive-
retirement contract, preserving all original failures. Cold, partial6144-token
RAM restore and exact9911-token reuse yield bit-identical first rows (248320F32
values), selected token and RNG-after. No first-row restore defect is observed
in that case. Later accepted-prefix/MTP state and the separate Cython zero-token
case remain unqualified; no generation issue closes.

The frozen diagnostic reviewer itself wrongly assumes three compiled records
for three DRY strings. Original tokenizer compilation yields1714records. A
corrected offline reader binds those exact ordered records, including tails;
21normal and21sanitized HOST cases pass. Re-reading the93hash-verified collected
artifacts succeeds without another model request. Original review1and initial
external-port failure1stay preserved; a later unchanged external checker0
confirms retirement. No original task/parser/verifier or model arithmetic changes.
[Actual cold/RAM result and correction scope](development/validation/mini-initial-target-cold-ram-r1165-2026-11-15.json).
[Final full-suite native/source/receipt reconciliation](development/validation/mini-high-final-native-r1164-2026-11-15.json).

R1162 closes original `overfull-hbox` as PASS in 2299.948407 s, preserving five
parser rejections among 26 native/backend replies. Six actual retired calls
(all rejected replies plus one accepted control) have exactly equal physical/
native answer and reasoning bytes, including LaTeX backslashes. The unchanged
original parser reproduces the same five failures. HTTP/UTF-8/JSON escape
alteration is not observed in those frames; this is scoped byte agreement,
not proof that earlier cache/MTP neural state or every response is correct.
Zero empty terminal waits/backend error deltas and no bounded exact nonempty
action period are recorded; semantic loop freedom remains unproved.

Medium/historical Gufo PASS clocks are 913.695918/890.271 s with different
trajectories/configurations. No task, parser, response or environment repair,
new original attempt, high-profile promotion or numerical fix. HOST metadata
checks exit 0 under 98 C. Checkpoint: **18/19 complete, 16 PASS/two FAIL
(including one timeout)**, final task `mteb-retrieve` active; **3 closed / 5 open**
unchanged. Actual final inventory/contract joins, release and KV numerical
comparison still precede any numerical conclusion.
[LaTeX result and inspected boundary scope](development/validation/mini-high-overfull-boundaries-r1162-2026-11-15.json).

R1161 closes original OpenSSL as PASS with all six assertions, reward 1/no
exception in 648.837453 s. Eight native replies match eight backend completions;
zero parser rejections, empty terminal waits and backend error deltas. Medium
failed the same original task checksum with a generated `cryptography` import.
The current 4049-byte script has only standard-library static imports and no
direct `cryptography` import; it is inspected as data, never imported/executed.
This is a different generated program, not a demonstrated LIE numerical fix.

The bounded observer preserves ten initial file-not-created reads (exit 1),
then ten successful reads of five declared paths with stable paired hashes.
The later snapshot starts inside the actual verifier phase; per-file finish
times and an atomic final application image are unavailable. Source, key and
certificate remain private. No installation, task retry, environment repair,
rescoring or high-profile promotion. Checkpoint: **17/19 complete, 15 PASS/two
FAIL/one exception**, next `overfull-hbox`; **3 closed / 5 open** unchanged.
[Original verdict and precise source-retention boundaries](development/validation/mini-high-openssl-closed-r1161-2026-11-15.json).

R1160 closes original `extract-elf` as reward 0/no exception in 3528.959681 s:
one original assertion passes, `test_output_matches_reference` fails. All 48
native replies match 48 backend completions, with 2 parser rejections, 30 empty
terminal waits and zero backend failure/cancel/output-validation events.
The failed reward remains unchanged. Medium passes the same original task
checksum in 1146.447626 s with 12 replies and zero parser rejections; high is not
promoted. A point-in-time process census observes active application CPU work,
not whole-command lifetime or a causal application fix. No bounded exact
nonempty period is observed; semantic loop freedom remains unproved.
Checkpoint: **16/19 complete, 14 PASS/two FAIL/one exception**, OpenSSL active;
stable issues remain **3 closed/5 open**.
[Closed ELF result and exact timing limits](development/validation/mini-high-extract-closed-r1160-2026-11-15.json).

R1159 prepares, but does not execute, the separate actual zero-token Cython
cold/RAM case: prime 30703/target 31184, warm frontier 28672/exact repeat 31184.
Two private helpers change only their case-specific lengths; 29 keeper functions
and five other helpers stay unchanged. HOST checks accept those real inputs
and reject the stale OCaml case. R1142 stays unchanged and still precedes this
additional comparison. No seal/admission/stage/GPU run, numerical result,
original task retry or quality correction is inferred. Final source joins,
actual latest closure and fresh live gates remain required.
[Additional actual-case preparation](development/validation/mini-zero-token-cache-case-preparation-r1159-2026-11-15.json).

R1157 closes the original Cython task as PASS in 4187.408448 s with 68 native/
backend replies, three empty answers and no backend errors or empty terminal
waits. API latency recorded by original Harbor totals 1972.654367 s; 155 terminal
commands request nominal minimum durations totaling 1788.5 s. About 359.27 s
of agent wall remains outside these two quantities. The source really waits
for requested minima, but nominal input durations are not measured sleep or
shell time; the remaining cause and full CPU/GPU decomposition are unproved.
Medium passes the same original task checksum in 1478.646637 s with 34 replies,
79 commands and no parser rejection. Historical Gufo takes 5646.987 s with
different weights/context. These are unmatched free-generation clocks.

The closed native turn and nine artifact hashes join the retained zero-token
case/preceding input; the exact selected record/header still match. No full
sampling-source inventory or neural-state qualification follows yet. The
read-only process check stops at the task transition. The suite continues to
`extract-elf`: **15/19 complete, 14 PASS/one headless timeout**. Stable issues
remain **3 closed / 5 open**; no model, benchmark, response or task retry changes.
[Closed Cython evidence and timing boundaries](development/validation/mini-high-cython-closed-r1157-2026-11-15.json).

R1155 retains the real preceding input for the zero-token case. Its 30703-token
prompt and the 31184-token target share exactly 30702 physical tokens; the
chunk2048 frontier is 28672, matching the observed RAM hit. This rules out a
token-prefix-length mismatch for that retained pair, without proving payload
identity or numerical cache correctness. Data-only one-token/seed42 probes
preserve model, messages and physical input; their closed GPU run has not
occurred. The existing initial-row reader's source handles empty output via
the witness terminal. R1142 remains unchanged; no new admission/reservation,
original task retry or numerical fix is claimed. Stable status remains
**3 closed / 5 open**.
[Actual prefix binding and preparation limits](development/validation/mini-cython-cache-inputs-r1155-2026-11-15.json).

R1154 isolates an actual zero-token answer in retired `build-cython-ext` reply
21: the ordinary first target draw selects a terminal at the 31184-token prompt
frontier, before any emitted token or proposal verification for that decision.
RAM prefix reuse is 28672 tokens; live reuse is zero. Native/physical counts,
history, original selected-record checksum and independent reference/C17 draw
agree. The raw terminal is rank 3 with probability 0.1055204784; after filters
it is 0.1196801391, unchanged by zero DRY on that fixed row. The 100273 prompt
bytes exactly match the original xhigh template for the actual 41 messages.
This narrows this empty answer to a genuine first-target stop, without proving
the neural row or earlier cache/MTP state correct. Cold/RAM numerical comparison
remains necessary, alongside the existing R1142 case. No task retry, output
repair, benchmark mutation, numerical change or new GPU work occurs. CPU checks
exit 0 under 98 C. Source-inventory reconciliation remains pending and the
stable status stays **3 closed / 5 open**.
[Actual zero-token decision and precise numerical limits](development/validation/mini-cython-zero-token-first-target-r1154-2026-11-15.json).

R1152 closes `configure-git-webserver` as original PASS in 1245.327555 s,
retaining one exactly empty final answer rejected after 2379 generated tokens.
All 16 native reply counts match backend completions; no backend error,
empty terminal wait or bounded exact nonempty action period is observed.
An empty answer remains a generation anomaly despite PASS. Checkpoint:
14/19 complete, 13 PASS/one headless timeout. R1153 starts a passive observer
for five instruction-declared files in the existing OpenSSL task, reusing
unchanged bounded archive reads. It adds no inference, task retry, container
execution or mutation; actual captures/final source retention are still pending.
Model-state numerical qualification and the stable **3 closed / 5 open** status
are unchanged.
[Webserver result and precise passive-observation scope](development/validation/mini-high-git-webserver-r1152-2026-11-15.json).

R1150/R1151 close the original batching task as PASS in 5391.892073 s, retaining
13 parser rejections: five exactly empty answers, one whitespace-only answer
and seven other non-JSON answers. All 29 final native steps match 29 backend
witnesses by prompt/completion usage. All 13 original error feedbacks and
rejected answers match the next request's user/assistant messages exactly.
The earlier 19/27 snapshot's prefix matches the final trajectory. The pinned
Harbor error branch appends a step then continues before its disk dump; seven
consecutive later rejections explain the delayed saved-step count. A missing
HTTP response or auxiliary compaction is not established by that count gap.
This does not prove accepted raw JSON parity, correct neural state or an output
fix. Rejected answers use 23265 generated tokens, 18905 in empty/whitespace
cases; zero backend errors are not zero generation anomalies. No bounded exact
nonempty command period is found; semantic loop freedom remains unproved.

The original verifier event is observed, but a later source collector correctly
refuses to inspect the next task: final application source was not captured.
R1149's earlier snapshot remains partial. No original task, parser, application
or model is repaired/retried. Medium's 2420.017 s and historical Gufo's 7339.840 s
are different trajectories/configurations, not matched throughput evidence.
Suite checkpoint: 13/19 complete, 12 PASS/one headless timeout; the stable
checklist remains **3 closed / 5 open**. The cold/RAM numerical comparison
still requires the current full suite's actual release and final inventory.
[Closed batching result, native/backend handoff joins and limits](development/validation/mini-high-batching-handoffs-r1150-r1151-2026-11-15.json).

R1149retains six named changed source files plus two contract-declared output
plans from the exact active batching container. All16read-only archive reads
exit0and both hashes match for every path (206816bytes per copy set). Data is
private and is not executed or rescored. This is a partial point-in-time state,
not a final/atomic complete application or valid solution. A bounded verifier-
event observation follows only that original runner/project for a later
snapshot, without task control or GPU lease/reservation. It does not recover
headless's deleted source or close any anomaly;**3closed/5open** is unchanged.
[Source/output retention and limits](development/validation/mini-high-batching-partial-source-retention-r1149-2026-11-15.json).

R1146/R1148close SQLite and SPARQL with original PASS/no exception in755.394s
and1386.088s. SQLite has16replies/zero parser rejections; SPARQL has13replies/
one `INVALID_JSON` rejection after369completion tokens. Both have zero empty
terminal waits/backend error deltas and matching final native/backend counts.
The earlier SPARQL7/8active snapshot becomes13/13after completion; this resolves
that numerical gap, not arbitrary content coverage. Physical/native parity of
the new rejected reply is not claimed. Neither task shows a bounded exact
nonempty action/feedback period; semantic loop freedom remains unproved.
Source-only proposal storage/seed checks do not demonstrate the two inspected
alias hypotheses or establish neural/RNG correctness. No code or harness patch,
original retry or new GPU work follows. Suite:12/19complete,11PASS/1FAIL/
1exception;**3closed/5open** unchanged. Task wall comparisons with retained
medium/published historical Gufo remain explicitly unmatched trajectories.
[Two closed tasks and exact limits](development/validation/mini-high-sqlite-sparql-completed-r1146-r1148-2026-11-15.json).

R1145closes the original high Mailman task: reward1/no exception, all3unchanged
verifier assertions PASS in9715.029192s wall (agent9626.601349s, verifier31.826975s).
All73native replies match73backend completions;3parser rejections and1empty
terminal wait remain. Medium had failed this task in4142.358063s with27replies
and zero parser rejections. Source hashes of the task and verifier match;
different stochastic trajectories prevent a causal kernel/performance claim.
High passes one previously failed task but is2.345times slower here, and is not
promoted. The pinned historical Gufo Q4/MTP7 row passes in3983.871s; high
is2.439times its wall with different weights/context, not a matched speed claim. Five closed artifact hashes join retained source/receipts; full suite
inventory remains pending. The second passive global-configuration report is
timestamped inside the original verifier phase, without container exec or
mutation; complete list/database state and causal application repair are not
claimed. Suite:10/19complete,9PASS/1FAIL/1exception;**3closed/5open** unchanged.
[Original closed task and exact limits](development/validation/mini-high-mailman-completed-r1145-2026-11-15.json).

R1144retains an actual provisional Mailman snapshot at13:29:15UTC:38saved
native replies, two original `NO_JSON_OBJECT` rejections, no empty terminal
waits and no detected bounded exact nonempty action period. Backend deltas
report202860generated/192609reasoning tokens (94.947%), with zero failed,
cancelled or output-validation events. Semantic loop freedom and the final
task verdict are not established. Two same-hash reads each of the owned
container's global Mailman/Postfix configurations are retained privately from
12:47:51UTC; they are not final/list-level state or causal evidence. No task,
harness, model or kernel change follows; the existing verifier-event wait and
original suite continue. Stable IDs remain **3closed/5open**.
[Provisional native counts, actual sources and limits](development/validation/mini-high-mailman-provisional-r1144-2026-11-15.json).

The R1142follow-up completes local transport preparation for the same four-call
cold/RAM diagnostic. Launcher/library bytes remain unchanged; four two-path
synthetic collection controls and two unsealed entry guards pass. Reused HOST
qualifications are checked against their actual source pins. The real sealer
returns75until final R1118data exists, without target contact or a plan. Its
post-release branch and the numerical comparison remain unexecuted. No new
original task, GPU work, quality fix or stable-ID closure is claimed.
[Prepared transport and remaining real gates](development/validation/mini-first-target-window-transport-r1142-2026-11-15.json).

R1143closes the original headless observation, not an anomaly: FAIL with
AgentTimeoutError after10800.013s agent time, followed by900.087s verifier time.
Seven original assertions pass in7.078s, but no reward file/native verifier
result completes. The subsequent879.219s wait needs command/process-lifetime
investigation without patching Mini/Harbor. The agent timeout stack is inside
tmux/Docker command sending, not the LLM query. There are73saved replies,
11parser rejections and74backend completions; the separate observer preserves
the count gap and its initial failed equality check. The last retired response
has170tokens and parses into three commands. No complete missing-call handoff,
quality repair or high-profile promotion is claimed. Suite checkpoint:
9completed,8PASS/1FAIL/1exception;3closed/5open remain unchanged.
[Closed-task phases, genuine failure and remaining causes](development/validation/mini-high-headless-timeout-r1143-2026-11-15.json).

R1142adds the local, unsealed cold/RAM keeper recipe: two servers/four derived
one-output-token requests, seven unchanged helpers/bundle and29unchanged keeper
functions. Six HOST controls pass after two retained local checking errors.
The missing final R1118 receipts deliberately prevent validation/admission;
final source reconciliation, fresh live gates and transport/collection binding
remain pending. Source inspection finds explicit prefill/verify separation at
the inspected entry/guard boundaries, not proof of all numerical paths. No new
model request, original task retry, numerical result or issue closure follows.
[Keeper preparation and limits](development/validation/mini-first-target-window-preparation-r1142-2026-11-15.json).

R1141checks two already-retired headless replies inside the still-live task.
Both raw/channel/native boundaries match exactly, including199487thought bytes
and20897answer bytes in reply13. Its JSON comma error is7characters from the
end; reply12's well-formed object omits `commands`. Histories of23/25messages
match the original template. No large-field transport loss is observed in these
packets. Final source joining is still pending: use immutable packet and full
selected-step hashes, not the mutable whole-trajectory snapshot SHA. No whole
task verdict, neural-state correctness or quality fix is inferred;3closed/5open.
[Long-packet proof and remaining model-state comparison](development/validation/mini-high-headless-large-boundary-r1141-2026-11-15.json).

R1140checks remaining accessible historical setup logs for TB-A03: no matching
old container and no Docker journal records in the exact failed-task interval
plus60seconds. All three read-only queries exit0with no stderr. This does not
prove the old environment healthy or reconstruct its daemon identity; cause
remains unknown and the failure stays preserved. No reinstall/task retry or
environment patch. Repeat this search only if new retained evidence appears.
[Historical evidence availability](development/validation/mini-ocaml-retained-service-logs-r1140-2026-11-15.json).

R1139completes local integration of the prepared cache diagnostic: eight real
loopback HTTP attempts/five owned Python fixture servers, success plus two
failure scenarios. Actual client/receipt/owner/close/review code passes with
synthetic C17 row/history data; incomplete workflows stop without retry and
remain refused. Scope-validation/runtime-proof stubs are explicit and accepted
only by the HOST test; no real model/GPU or original task runs. Actual numerical
and quality causes remain open;3closed/5open is unchanged.
[Integration checks and exact limits](development/validation/mini-first-target-local-HTTP-r1139-2026-11-15.json).

R1138finds that the frozen final-summary projection still labels this high
scope as medium. A separately prepared local postprocessor reads configured
high from the actual plan and preserves original verdicts, clocks, CSV and the
stale original JSON. HOST AST/data checks pass; the real helper returns75while
final collection is absent. The original observer/helper/task is not patched,
and no final high result or generation-quality fix is claimed. Stable IDs and
3closed/5open are unchanged.
[Reporting preparation and limits](development/validation/mini-high-summary-profile-correction-r1138-2026-11-15.json).

**Historical10:00UTC checkpoint:** headless-terminal was active,15native saved replies and
two original parser rejections after96m27s. Core phase deltas are5542.690s decode
versus38.765s prefill, with no backend failure/cancel/output-validation event.
No bounded exact nonempty action cycle is observed; this does not prove semantic
progress or a final task result. Original same-owner read-only record:
`evidence/halo-q2-mini-high-selected-full-20261115-r1118/native-progress-20261115T100042157431Z.json`.

R1137binds the actual terminal of the short empty regex reply10(646reasoning
tokens/zero answer bytes). Its accepted MTP verification agrees with independent
HOST token/acceptance/RNG replay. The raw row already gives stop99.98875%mass;
filtered mass1remains1without DRY on that same row. No observed terminal-draw
disagreement is found in this case, and a long-thinking cap is not a general
correction. Earlier neural/cache/history/DRY effects remain unproved, as do
producer-math and final original source-inventory qualification. No EOS mask,
original retry, quality promotion or stable issue closure.
[Actual short-empty terminal and scope](development/validation/mini-high-short-empty-regex-terminal-r1137-2026-11-15.json).

R1136corrects another unstarted data-contract assumption: all51checked actual
decisions record `min_keep=0`, while the reader/fixture had expected normalized1.
The runtime sampler already handles0as an effective minimum of1and is unchanged.
The corrected reader retains recorded0, refuses recorded1and passes17normal,
17sanitized HOST cases and15closed-review controls. No model/GPU request, quality
correction or stable issue closure. [Actual recorded controls and regression](development/validation/mini-first-target-recorded-policy-r1136-2026-11-15.json).

**R1134/R1135 local preparation:** the first-target reader has16normal and16
sanitized synthetic HOST cases. Client and closed-review checks pass. Reviewing
the actual keeper integration then reproduces a missing process-group field in
the unstarted client: capture would pass but final identity joining would fail.
The corrected wrapper binds PID/start/group while the owned child is live,
preserves the original HTTP receipt and passes the unchanged keeper join with
two real HOST child processes. Seven ownership controls and15closed-review
controls pass; no actual model request, original retry or GPU scope. Original
R1134results remain unchanged. R1118still runs headless-terminal at09:37UTC,
with8/19PASS and zero exceptions. This repairs preparation, not generation;
three stable issues remain closed and five open.
[Bounded data/client readiness](development/validation/mini-initial-target-data-review-r1134-2026-11-15.json) ·
[Owner integration correction and regression](development/validation/mini-initial-target-owner-integration-r1135-2026-11-15.json).

**R1133 checkpoint, 08:30UTC:** 8/19 original high tasks PASS, zero exceptions,
headless-terminal active. Regex has four native parser rejections, including a
physical empty final after646reasoning tokens; its cold reply2 is malformed too.
Seven prompt/template and output/native boundaries match. The first eight tasks
already pass in both profiles, while high has9rejections/147replies versus
medium1/89. Higher thinking is not promoted; RAM restore and long reasoning do
not explain all observed failures. No stable issue closes. The next unstarted
cache-control preparation reuses current-server full trace for bounded raw
first-target rows, superseding the earlier FNV draft without any GPU admission.
[Closed eighth-task evidence and scope](development/validation/mini-high-regex-completed-r1133-2026-11-15.json).

**R1131 checkpoint, 08:01 UTC:** 7/19 original high tasks PASS, zero exceptions,
regex-log active. COBOL passes but contains three parser rejections, including
one actual empty final after 9,385 reasoning tokens. All six inspected prompt
templates and physical/native response boundaries match. Core decode accounts
for 6733.881s of its 7712.767s task wall; the verifier takes11.996s. This is not
an isolated engine benchmark, and higher thinking is not a demonstrated fix.
No bounded exact nonempty action/feedback cycle is found, which does not prove
semantic loop freedom. Stable IDs remain three closed/five open.
[Completed COBOL anomaly and phase evidence](development/validation/mini-high-cobol-completed-r1131-2026-11-15.json).

R1130 completes only offline reader readiness: 12 synthetic HOST cases, one
CTest and two missing-fresh-capsule refusals pass. It binds the actual original
rows without promoting source hashes to execution proof. Both malformed calls
restored 6,144 RAM tokens, but cache correctness has not yet been compared with
the cold state. All 585 qualified native-provider inputs remain unchanged.
No original retry, generation repair, GPU scope or newly closed anomaly.
Final original inventory reconciliation and the actual-versus-cold comparison
remain pending; terminal agreement would not validate the first-answer frontier.
[Reader controls and remaining gates](development/validation/mini-original-frontier-offline-reader-r1130-2026-11-15.json).

**R1124checkpoint:** six original high tasks pass, zero exceptions,
cobol-modernization active at06:04UTC. The C17 first-target diagnostic now has
an explicit default-off server integration, with13normal and13sanitized HOST
CTests passing. Source caps, private startup, final I/O and retained-owner
failures remain visible; no RNG/algorithm or original harness is changed.
The active original server remains immutable. R1125subsequently completes the
real-provider HOST link and masked local loading; target loading and actual
original-model qualification are still pending. This addresses missing initial
random-word evidence, not malformed generation or empty-final quality. Stable
IDs and3closed/5open are unchanged.
[Integrated HOST checks and exact remaining work](development/validation/mini-initial-target-anchors-server-r1124-2026-11-15.json).
[Earlier prototype qualification](development/validation/mini-initial-target-anchors-host-r1123-2026-11-15.json).
[Actual-provider HOST readiness, without a new model scope](development/validation/mini-initial-target-anchors-provider-link-host-r1125-2026-11-15.json).

R1126finds two native parser rejections among82replies in the first six high
tasks; medium has one among73replies for the same six tasks. Both profiles pass
all six. The new OCaml reply8 rejection replays with the unchanged original
parser; its physical boundary and actual sampler association remain to be bound
separately. Four empty terminal waits in each profile are not relabeled as empty
LLM finals. No exact command/feedback cycle is found by the bounded projection;
semantic loop freedom and a quality improvement are unproved. Stable IDs and
3closed/5open remain unchanged; finish and inventory-bind the full original run.
[Completed-only comparison and scope limits](development/validation/mini-high-next-completed-tasks-r1126-2026-11-15.json).

R1127/R1128now bind the OCaml rejection more closely: four actual prompts match
the original template; answer and thought match physical generation. The
356-byte answer contains no JSON object. Its terminal is an ordinary target
draw with matching replayed token/RNG/history and filtered stop probability1;
fixed-row DRY0also gives1. This does not exclude earlier DRY/MTP/cache/neural
effects, recover initial entropy, validate the producer's math runtime or close
TB-A01. No EOS mask or response/parser repair is applied.

R1129prepares two actual original full logit rows, exact physical prefixes and
an unchanged positive control for a later cold-prefix comparison. This addresses
the evidence gap behind the earlier cold-only controls, not an already proven
state defect. Source inventory reconciliation and fresh numerical qualification
remain open. Three closed/five open IDs are unchanged.
[Case-specific evidence and exact remaining comparison](development/validation/mini-high-ocaml-template-stop-r1127-r1129-2026-11-15.json).

**R1116/R1118checkpoint:** the401original calls all have numeric reasoning
limit0. All32parser rejections use at most1324reasoning tokens, so a long-thinking
cap is not a demonstrated format correction. Current core/model source still
matches the selected server. R1118now tests the next distinct named level,
high, with the same original weights, saved numerical server and DRY8; the
previous medium16/19result is preserved. Exactly19original tasks, one attempt
each, no original harness/parser repair. The full high result is pending; its
first original task passes (R1122below).

The existing selected-terminal recorder now retains actual current-core
logits/history/RNG, subject to its explicit partial-coverage/record/source/byte
bounds and final I/O checks. R1117without this observation is withdrawn before
stage. R1118admits03:31:21UTC; first original task starts03:32:03UTC. A live
observer follows the same keeper only. Do not substitute more cold-frontier
comparisons for an actual live-state/conditional-law check after collection.
[Closed-call budget audit](development/validation/mini-generation-budget-audit-r1116-2026-11-15.json) ·
[Actual high-suite start and observation bounds](development/validation/mini-high-selected-full-original-start-r1118-2026-11-15.json).

R1119 verifies four retired unscored admission prompts, not active task history.
All match the original GGUF **xhigh** rendering exactly; LIE **high** maps to that
instruction, and original Jinja refuses literal high. All medium controls differ.
This removes a configuration ambiguity for those four calls only. It closes no
anomaly and adds no inference; the copied witness hashes still require final
strong-inventory reconciliation. Do not treat high/xhigh as distinct model
policies or claim the active suite has passed.
[CPU-only template proof](development/validation/mini-high-admission-template-r1119-2026-11-15.json).

R1120 records an actual NO_JSON_OBJECT rejection in high first-task reply5.
The3042-byte physical answer and complete reasoning exactly match native Harbor;
whole-answer JSON independently fails at an expected colon22characters before
the end. This is generated malformed syntax, not observed HTTP/UTF-8 boundary
loss. It follows10115reasoning tokens, so high is not a universal format fix.
The sampler/neural-state cause and actual selected-stop replay remain unproved;
the original first-task verdict is still pending. No stable issue is closed.
[Retired response proof, HOST check and remaining limits](development/validation/mini-high-first-rejection-r1120-2026-11-15.json).

R1121 associates that retired reply with its actual complete terminal record.
The accepted MTP verification independently matches token/acceptance/RNG and
both physical-end histories; configured target stop mass1also remains1without
DRY on that fixed row. This is evidence about the recorded terminal, not the
earlier malformed syntax, full entropy history or neural/KV state. The9175457-byte
record prefix is explicitly footerless and provisional: full-source/final-I/O
qualification and final inventory reconciliation remain pending. Neither A01
nor A02 is closed by this result.
[Actual stop-prefix replay and refusal controls](development/validation/mini-high-retired-stop-prefix-r1121-2026-11-15.json).

R1122 verifies first-task PASS/no exception in3458.824122s, with17replies,
82637reasoning tokens, one parser rejection, one empty terminal wait and zero
backend failed/cancel/output-validation/reasoning-only-stop deltas. Medium had
already passed this task in1034.756615s without a parser rejection. High is not
promoted from this result. The observed exact nonempty command/feedback period
is absent, which is not semantic loop freedom. Only1/19originals is complete;
the same keeper now runs fix-ocaml-gc. No stable anomaly is closed.
[Completed first-task audit and historical comparison](development/validation/mini-high-first-original-task-r1122-2026-11-15.json).

**R1115 precision control:** all three native-auto rows reproduce R1110 exactly
when the observer installs no graph callback. Six actual GPU processes, observed
BLAS APIs, complete local/native review and89inventory hashes pass. The existing
F32-BLAS reference also ranks the terminal first in both critical prefixes
(66.1769% and95.5859% raw mass); saved LIE ranks it first too. This does not
identify an erroneous LIE kernel or justify lowering its numerical precision.
The precision option affects multiple eligible operators, not only the first HC.
Original live HTTP/KV/RNG state remains unobserved in this cold reconstruction.

R1112's third-row invariance failure stays FAIL. R1114's versioned-ELF-path
observer refusal also stays failed, with successful independent retirement.
R1115 fixes that observation contract and is a new frozen scope. No Mini retry,
score change, original harness patch or production policy/kernel change.
A01/A02remain open; the register remains3closed/5open. The full original outcome
remains16PASS/three genuineFAIL. Do not turn independent-backend disagreement,
or agreement under a different precision option, into a quality verdict.
[Actual precision controls and retained failures](development/validation/mini-reference-blas-control-r1112-r1115-2026-11-15.json).

**R1110numerical follow-up:** three exact closed R1094prefixes, six saved-client
GPU processes, all461hashes/native and complete local review pass. Cold LIE
repeat rows are bit-identical. For the empty/bare-object frontiers, raw terminal
rank is1in LIE versus2in independent original-Q2; masses85.7461/82.1156% versus
24.6068/36.1060%. The whitespace control is rank2in both, below0.1%mass.
These are raw full-softmax observations, not final filtered probabilities.

All33actual initial sampling rows match the common cold frontier. In each of
the first two cases, eleven arms stop before any MTP proposal/verification row.
This does not establish original live-cache/RNG causality or a broken kernel.
R1029/R1031already expose a reference HC precision difference and a close native
fixed-operand F32 control; backend agreement is not an accuracy oracle. Locate
the current numerical cause before proposing an arithmetic change. No EOS mask,
forced JSON, original retry or quality/default promotion; A01/A02stay open.
The scope is strongly closed and externally retired; no current .157owner or
future grant. [Qualified conditional comparison](development/validation/mini-headless-fresh-reference-r1110-2026-11-15.json).

**Final R1094/R1109checkpoint:** all19original tasks finish once,16PASS/three
genuine FAIL/zero exceptions. The failed rewards are headless cancellation,
Mailman announcement flow and OpenSSL's missing script dependency. All2419
collection hashes verify;606early native files and the three prepared exact
frontiers reconcile to the final inventory. No task retry, harness patch or
score change. The stable register remains3closed/5open.

Final native audit:401task replies,32parser rejections, two EMPTY_FINALs and
one headless answer-repeat episode. Four pre-task server completions are
excluded. MTEB passes but its fourth reply has67physical reasoning tokens and
zero answer bytes; all20physical/native boundaries match. No backend failure,
cancel or output-validation error is recorded. Seventy-six empty terminal
waits and bounded exact-cycle projections are not semantic-loop freedom.
The empty-response and reasoning-quality issues remain open.

Strongb9e8edd7/releaseb222451c closes at00:56:38UTC. The original external
check exits1 on port19880only; a later execution of the unchanged checker
exits0 with both ports free and clean owned PID/group/KFD/container scans.
Original failed receipts and collection/observer failures remain unchanged.
Collection-only recovery succeeds without new inference. The initial final
reader's wrong405-reply assertion is preserved before its401-reply correction.
[Final original outcome and native audit](development/validation/mini-dry-length8-full-original-result-r1094-2026-11-15.json).

The following paragraphs retain dated intermediate observations. Their native
source bindings are now finalized above; their original diagnostic limits and
failed outcomes remain unchanged.

R1094 was admitted as the full original Core19 qualification of the unchanged
length8 generation profile:19 tasks in retained order, one attempt each, no
retry or stop at first reward failure. Admission18:55:29 UTC, plan`2de8987f`;
doctor0 and original tasks execute sequentially. Physical request witnesses stay
enabled; the qualified noninterfering EOS diagnostic is off for the full suite.
R1093's shell-quoting failure is verified pre-stage with zero task attempts and
is preserved, then corrected with actual sh/fish/native byte-roundtrip checks.
No original harness or numerical change, full-suite score or issue closure is claimed.
The stable count remains three closed/five open until broader evidence exists.
[Full original admission and limits](development/validation/mini-dry-length8-full-original-start-r1094-2026-11-14.json).

At00:43:14 UTC on November15, eighteen original tasks are finished: fifteen PASS,
three FAIL, no exceptions;only`mteb-retrieve` is running. Headless fails its original cancellation test
in3912.159976s (65m12s), with six verifier tests passed and one failed. This
is an agent-produced solution failure under A04, not evidence of broken LIE
request cancellation. Its verifier consumes403.417409s, separately from
3454.789364s agent execution. The original reward0 remains unchanged.

The CPU audit of completed tasks retains one native nginx format rejection in
the first89 replies, then29 in135 headless replies:27NO_JSON_OBJECT,
oneINVALID_JSON, oneEMPTY_FINAL. Original parser replay agrees in all rejected
cases. Headless also has63 empty terminal waits, but no exact nonempty
three-cycle at periods1..32 is observed; this is not semantic-loop freedom.
R1099 subsequently verifies all146 physical/native turns for these two cases,
including every rejection: the malformed output is already generated, without
channel/HTTP/native projection truncation. Final inventory reconciliation remains pending.
No active mailman packet is read, test rerun or original harness modification
is performed. The stable register remains3closed/5open.
[First-eight native counts](development/validation/mini-completed-native-counts-r1097-2026-11-14.json) ·
[Original headless failure and bounded analysis](development/validation/mini-headless-closed-native-r1098-2026-11-14.json).

The same R1099 audit retains19 accepted headless warning turns and binds the
empty final to31 physical reasoning tokens/zero answer bytes. Rejected headless
replies consume450.434344s (22.769% of observed decode), without establishing
an avoidable-time counterfactual. Answer repetition belongs to native reply44:
one accepted14-command answer contains six Ctrl-C and six newline-only calls;
the physical33-token period/six repeats match the detector. Utility and any
causal link to the failed test remain unproved; this is not an established
cross-turn semantic loop. Detailed EOS logits were not captured in this scope.
No original test, task score, producer or active mailman packet is changed/read.
[Closed physical boundaries, repeat association and associated cost](development/validation/mini-closed-physical-boundaries-r1099-2026-11-14.json).

R1100 narrows A01/A02 without another generation attempt. All30complete
source-defined terminal histories are reconstructed on a synthetic flat row:
15have no DRY-eligible penalty;15penalize only newline/five-space tokens. The
empty reply's missing33prompt-tail IDs are read from its sealed prompt, with
no padding. Original/C17 adjusted F32 bits agree. This does not capture actual
producer history/logits or prove that earlier DRY effects are absent.
The27headless NO_JSON_OBJECT finals end at`{`, with at most one trailing
whitespace byte. A separate diagnostic JSON parser finds26first errors at
EOF and one earlier invalid escape. A second invalid escape retains its native
INVALID_JSON category; nginx has an earlier control-character error. Those
earlier faults need separate attribution from premature ends; no native parser
category is rewritten and no trailing-whitespace runaway is observed.

All146sealed requests inherit the frozen medium/DRY8 profile: no stop/limit,
thinking/sampler override, tools, response constraint or extra history fields.
The next numerical attribution should separate no-penalty and whitespace-penalty
frontiers after the full suite retires. No blind penalty change, EOS mask,
harness edit, retry or quality fix is introduced. Final inventory reconciliation
remains required; stable count3closed/5open.
[Exact eligibility scope and completed control bindings](development/validation/mini-closed-terminal-dry-eligibility-r1100-2026-11-14.json).

R1101then inspects the completed mailman FAIL in4142.358063s (69m02s):27native
replies, no parser rejection, empty final, token episode, backend failure or
bounded exact nonempty three-cycle. This does not establish semantic-loop
freedom. Original verifier2PASS/1FAIL: local delivery/list existence pass,
announcement flow observes0messages where1is expected at line193. The failure
is distinct from headless formatting and the historical bootstrap fault.
Reasoning128,318of138,089output tokens dominates3588.923732s model decode;
whole verifier is109.869061s. No numeric cap, harness/task repair or causal
quality fix follows. SQLite subsequently passes in396.088149s. Final hashes
remain pending; preserve both genuine failures and the stable3closed/5open.
[Closed mailman assertion and long-generation attribution](development/validation/mini-mailman-closed-native-r1101-2026-11-14.json).

R1102prepares headless10/23/14at exactly5548/8948/6474physical frontier tokens,
without new inference or numerical binaries. The old qualified LIE client's
recorded six numerical archives match, while its full C17/HTTP/cache image does
not equal the current server. The independent original-Q2 executable matches
its retained hash. Cold reconstructions are not original cache/entropy resumes;
R1094has no captured actual terminal logits for an original/fresh bit check.
The original full inventory must reconcile before fresh GPU admission. No
stage, current scope change, test retry, future grant or issue closure.
[Exact frontier preparation](development/validation/mini-headless-frontier-preparation-r1102-2026-11-14.json).

R1103adds only the prepared fresh-only data review: three retired pairs match
their prior HOST math,13corruptions are refused, and a deliberate one-element
repeat discrepancy remains visible. Empty EOS artifacts are accepted without
repairing native empty finals. No new model/GPU work or R1094numerical result;
actual argv/PID-start/KFD/runtime/final-source bindings remain outer-scope gates.
No anomaly closes. [CPU reviewer qualification](development/validation/mini-fresh-prefix-review-host-r1103-2026-11-15.json).

R1105qualifies the execution binding on six retired GPU records, including exact
reference input argv and KFD start/group identity, with29refusals and unchanged
pair math. The CLI preserves existing output and failed-plan receipts. This
does not execute a current frontier or close A01/A02; source reconciliation,
new producer qualification and fresh admission remain required. Unrecorded
reference mappings are not inferred.
[Execution binding qualification](development/validation/mini-fresh-scope-review-host-r1105-2026-11-15.json).

R1107adapts only the exact current input contract: DRY8/native RoPE/zero warmup,
three actual prepared prefixes and34HOST refusal cases. Original R1094logits
remain unavailable; none are invented. Full validation refuses missing actual
source retirement/reconciliation. Seven diagnostic modules are unchanged;
complete-plan/native-preflight qualification and GPU execution remain open.
No A01/A02closure or quality fix follows.
[Prepared input validator](development/validation/mini-fresh-terminal-input-kit-r1107-2026-11-15.json).

R1104inspects the now-completed original scheduler PASS in2420.016974s:
27native replies, no parser rejection/empty final/backend failure/token-repeat
episode, three empty terminal waits. All six verifier tests pass. Reasoning
42,885tokens and2349.429076s agent execution remain a cost observation, not a
proved semantic loop or avoidable time. The qualified periods1..32projection
finds no exact nonempty three-cycle;27turns cannot cover three cycles of every
period. Native hashes must reconcile after the full scope retires. No active
task packet, new inference, harness change or quality promotion;3closed/5open.
[Current scheduler native audit](development/validation/mini-scheduler-closed-native-r1104-2026-11-15.json).

R1106reads the completed Cython PASS:34replies, zero format rejection/empty
final/empty wait/token episode/backend failure, eleven original verifier tests
passed. No bounded exact nonempty three-cycle is observed; this does not prove
semantic-loop freedom. Its10,404reasoning/21,183output tokens and66.424113s/
505.807607s core PP/TG are separate from1408.078992s native agent execution;
the remaining interval has no demonstrated cause. Final hashes remain pending.
Local report-preparation exits1/2 remain preserved and do not change the task.
No issue closes;3closed/5open.
[Cython native and phase evidence](development/validation/mini-cython-closed-native-r1106-2026-11-15.json).

R1108retains OpenSSL's FAIL in274.411448s/no exception. Five original verifier
tests pass; the generated verification script exits1 with missing cryptography
at the line146return-code assertion. Eight model replies contain one separate
NO_JSON_OBJECT rejection, diagnosed as an earlier invalid control character;
all eight physical/native boundaries match. The rejected reply contains no
dependency-install mention. Installation outcome/environment equivalence and
causal relation to the format failure remain unproved; no harness or solution
repair/rescore. Native20private-file/verifier hashes await final reconciliation;
local publication exit1 is retained separately. No issue closes.
[OpenSSL dependency and generated-format evidence](development/validation/mini-openssl-closed-native-r1108-2026-11-15.json).

Overfull subsequently passes in913.695918s. Its immutable after-metadata and
the MTEB-before snapshot are byte-identical, with reasoning-only stop/empty-open
counts1; live counts2locate a new A02signal during MTEB. This remains numeric
telemetry, not a classified native parser failure or task verdict. No active
interaction is read, no new repeat episode/backend failure is recorded, and
no issue closes. The latest progress record pins the exact counter observation.

Regex finishes in803.254708s (13m23s), with
24,552 reasoning tokens. Live counters establish one response growing by more
than16,000 reasoning tokens during the captured regex interval, with no
token-loop/backend/empty-final alert in that interval.
This retains a concrete long-thinking observation under TB-A01; native JSON
warnings on accepted turns and semantic/action cycles remain unqualified.
No anomaly ID closes and the candidate remains unpromoted.
At20:24:57 UTC the subsequent headless task exposes a live A02 signal:
`reasoning_only_stops=1`and`empty_open=1`, while backend failures and token-loop
episodes are zero. The closed headless native audit confirms one empty rejected
final. Physical output/native equality is checked; conditional terminal logits and final collection remain pending;
the counters establish no EOS probability or numerical cause.
The length8 candidate does not close empty-final generation.
First observed20:42:13 UTC, the headless task also records one answer-channel
token-repeat episode, zero reasoning-channel episodes and no detector-stopped
job. Backend failures remain zero. R1099 identifies repeated Ctrl-C/newline
calls in an accepted answer; utility and unproductive-loop cause remain
unproved. Retain this A01 signal without claiming an
A08 semantic/action cycle or that repetition caused the native task FAIL.
[Finished-task checkpoint, pinned timing reference and numeric evidence](development/validation/mini-dry-length8-full-original-progress-r1094-2026-11-14.json).

R1096 narrows a separate A02 history hypothesis without changing the active
run. Pinned Gufo and LIE return separate reasoning/final fields; original
Harbor stores final text verbatim while interleaved reasoning defaults off.
Both Qwen renderers strip leading CR/LF from ordinary assistant content, so
R963's known two-leading-LF response difference is normalized before prompt
tokenization. The original strict byte failure remains preserved. This is a
bounded source audit with existing R962/R963/R1089 qualification reused, not
new HTTP/trajectory equivalence, a current empty-final cause or a quality fix.
No A02 closure, benchmark patch or new GPU work.
[Pinned reasoning/history source audit](development/validation/mini-reasoning-http-history-source-r1096-2026-11-14.json).

R1092's original scheduler qualification is now closed: PASS in1558.099747 s,
18physical/native replies, zero parser rejections/warnings/empty finals. All18
actual terminal decisions and history tails match independent conditional
reconstruction. No exact token episode or bounded nonempty tool-feedback cycle
is found; semantic loop freedom remains unproved. The prior R1088 DRY4 attempt
had39 replies/11rejections/two empty finals and took2820.250405 s. Only allowed
length4 to8 changes generation; numerical server and original harness remain.
Different generated work means no isolated kernel-speed claim. This supports
full original-suite qualification, not closure of all generation/content items.
The stable count stays three closed/five open. All406 hashes verify after
explicit port-only reconciliation; native external/observer/collection failures
and a local provenance-helper report failure remain retained separately.
[Closed candidate result and exact limits](development/validation/mini-dry-length8-original-result-r1092-2026-11-14.json).

R1081 is fully retired and collected: both original tasks PASS once, without
exceptions. R1085 reconciles all 43 physical/native response boundaries but
retains 16 parser rejections in scheduler, including three real reasoning-only
end-of-turn stops after RAM prefix hits. Task success does not close those
generation anomalies. R1089 now checks those same 43 retired HTTP inputs in
normal and native ASan/UBSan/default LSan builds: all physical prompts and
resolved limits match, with zero pristine Gufo template byte differences.
No model forward, new task attempt or active task packet is used by that check.
[Collected original outcomes](development/validation/mini-qualified-cache-original-result-r1081-2026-11-14.json) ·
[Closed response audit](development/validation/mini-qualified-cache-completed-native-audit-r1085-2026-11-14.json) ·
[Pristine input/template audit](development/validation/mini-qualified-cache-pristine-prompt-r1089-2026-11-14.json).

R1088 is now fully retired/collected: one scheduler PASS in2820.250405 s, no
exception, native review/retirement and491hashes pass. R1090 reconciles39
physical/native replies and retains11parser rejections:8 NO_JSON_OBJECT,
2 EMPTY_FINAL,1 INVALID_JSON. No bounded nonempty exact feedback cycle is
found; semantic loops remain open. Selected capture binds39 actual terminals,
with correct effective history tails and independently reproduced conditional
choices/acceptance/RNG. Neither uncommitted proposals nor deferred tokens are
substituted for actual stops.

Both current empty stops have raw EOS rank1 and target probability1 even on
the same row with DRY disabled; raw/adjusted row bits are identical. Their
offline full-softmax EOS mass is99.99553%/99.99994%. One is accepted and the
other a residual rejection. These cases differ from the older DRY-sensitive
R1057 case. No neural/KV equivalence or universal model-policy conclusion
follows. The next question is fresh causal AR/independent original-weight rows
at these exact frontiers, not a parser rewrite, EOS mask or guessed penalty
change. Stable count remains three closed/five open; no quality repair is claimed.
[Released original result](development/validation/mini-selected-terminal-original-result-r1088-2026-11-14.json) ·
[Actual terminal associations and explicit limits](development/validation/mini-selected-terminal-offline-r1090-2026-11-14.json).

The R1090 format follow-up separates the other rejected replies: all eight
NO_JSON_OBJECT finals contain a lexically unclosed object; seven also leave an
array open, and one stops inside a string. The replies are distinct, not an
identical-response cycle. On these saved rows DRY increases EOS probability in
six cases; zero DRY removes EOS support in three. Allowed length8 matches the
zero-DRY EOS mass on all eight, with independent F32 adjustments and retained
FP64 distributions checked across all39 terminal rows. This is pointwise
policy sensitivity, not a new generation or a qualified fix. Both empty finals
and the separate invalid-JSON stop retain EOS support under all three controls.
The earlier R1068 screen still penalizes all78 inspected long-cycle positions
at length8; that historical observation is not a whole-trajectory guarantee.

All1521 messages in the39 retired inputs have only role/content fields and
string content, with no explicit reasoning-history field to discard. Original
Harbor explicitly defaults interleaved thinking off, as used by this frozen
scope. No HTTP parser, harness, numerical kernel or production policy is changed.
R1091 now completes the paired neural check: all three actual rows equal fresh
LIE causal AR and its fresh-prefix repeat bit for bit. The independent engine
also ranks EOS first, with 99.99529% and 99.99946% full-softmax mass at the two
empty frontiers. Its raw rows differ from LIE, so engine numerical equivalence
is not claimed. These observed stops do not require a row-changing cache/MTP
state fault; earlier generation divergence and model/policy behavior remain open.
Six commands, native/local review and all216collected hashes pass; external
retirement completes. No task retry or generation repair; stable count stays3/5.
[Paired original-weight result](development/validation/mini-actual-terminal-paired-result-r1091-2026-11-14.json).

R1092 was admitted to qualify the length8 candidate in one original scheduler attempt,
same server, medium/MTP/ROCm10 and qualified EOS capture. Only the allowed
length changes generation. Admission is17:32:22 UTC, plan`b04ea0a7`; all42HOST
scope controls and fresh live gates pass. Its final outcome is now above.
No original harness change, automatic retry or promotion;
three stable IDs remain closed/five open.
[Actual candidate scope](development/validation/mini-dry-length8-original-start-r1092-2026-11-14.json).

R1090's closed request-cost join exactly matches all39 native task phase
counters: the11 rejected replies take1109.440 s of decode,48.388% of the task's
decode phase, plus17.857 s of prefill. The six DRY-sensitive JSON stops account
for542.058 s of decode and the two empty stops385.117 s. This makes generation
error cost material even though serving stays healthy. It is an attribution,
not an avoidable-time estimate: changed policy changes subsequent history and
generated work too. No current R1092 response, task or harness is modified.

R1079 qualifies the corrected C17 RAM cache on 32 derived original-weight calls,
not original task attempts: all 24 initial target rows are bit-identical and all
24output streams agree, eight reuse checks and complete local replay pass.
All 288 artifacts/six traces are collected; the native failed port check and
separate successful unchanged-checker reconciliation remain intact. This closes
the two newly introduced cache regressions for the inspected AR/MTP cases,
without closing the older TB-A01/A02/A08 generation anomalies or increasing the
three-closed/five-open issue count.
[Original-weight cache result and limits](development/validation/mini-cache-native-partition-original-result-r1079-2026-11-14.json).

R1068 compares DRY allowed lengths 2/4/8 on the two retired EOS rows. The short
case loses EOS support at 4; the complete long case retains its correct EOS.
Original/C17 adjusted logits and distributions agree bit for bit. All 78
checked phases of the saved long reasoning cycle still receive a penalty at 4.
The configured threshold reaches the synthetic core provider, and an explicit
request override is respected, in normal and native sanitizer checks. These
HOST controls do not replay a changed generation.
[Saved thresholds and binding evidence](development/validation/mini-dry-threshold-controls-r1068-2026-11-14.json).

R1069 completes the two original tasks under only the allowed-length-4 change,
same numerical server/cache, one attempt each: both PASS with zero exceptions.
Break-filter takes 1929.203424 s versus the earlier 1596.657525 s; scheduler
takes 3418.245346 s versus an earlier AgentTimeoutError at the 10800-second
agent limit. All 587 collected hashes and external retirement pass. This is
not a complete-suite score or a paired completion-speed estimate.
R1075 reconciles all 58 physical/native turns and retains 16 parser rejections:
3 EMPTY_FINAL, 12 NO_JSON_OBJECT, 1 INVALID_JSON. No bounded nonempty exact
command/feedback three-cycle is found, without proving semantic-loop freedom.
The candidate is retained, unpromoted, and does not close TB-A01/TB-A02/TB-A08.
[Final original scope and outcomes](development/validation/mini-dry-length4-original-screen-r1069-2026-11-14.json) ·
[Closed boundary/parser/cycle audit](development/validation/mini-length4-completed-native-audit-r1075-2026-11-14.json).

The separately prepared R1070 cache pair shares current C17 layout/provider
archives, differing only in the three cache-policy core members. Masked HOST
startup passes; the pair is not model/GPU-qualified and does not alter R1069.
[Pair construction and pending state/performance gates](development/validation/mini-stable-cache-paired-host-build-r1070-2026-11-14.json).

R1071 completes that policy before model qualification: retain the complete
prompt too when it fits alongside the protected stable prefix. It first
reproduces a stable-only exact-repeat regression under ample space, then passes
seven focused normal and seven native ASan/UBSan/default LSan tests. Under
pressure the stable prefix retains priority. R1072 refreshes the paired C17
candidate and passes masked HOST startup with unchanged numerical archives;
it supersedes the interim candidate, without changing the running Mini.
Neither HOST result closes a generation anomaly or measures a model speedup.
[Cache completion](development/validation/mini-stable-and-complete-cache-host-r1071-2026-11-14.json) ·
[Final paired build](development/validation/mini-completed-cache-paired-host-build-r1072-2026-11-14.json).

R1073 prepares the pending original-weight cache check: two retired changed-tail
input pairs, below 2K and above the 30K cold limit, AR and MTP, fresh references
and exact repeats. Its 87 HOST controls cover scope, owned lifetime, closed
review and complete bounded collection. It subsequently completes 32 calls after
R1069 retirement, but review fails: stable-prefix reuse succeeds while exact-repeat
retention and numerical/output equality expose new-candidate gaps. The original
frozen external port check also fails; its later read-only recheck passes.
R1076 subsequently collects all 286 artifacts and six traces, then replays the
same failed review identically. The native failed external receipt stays intact.
R1077 reproduces and corrects cache-only numerical cuts and complete-input
eviction under two-/three-record pressure; 13 normal and 13 native sanitizer
checks pass. Fresh original-weight qualification remains required. Neither the
cache repair nor the two task PASSes close TB-A01/TB-A02.
[Collected failed scope](development/validation/mini-cache-failed-diagnostic-reconciliation-r1076-2026-11-14.json) ·
[HOST correction](development/validation/mini-cache-native-boundaries-retention-host-r1077-2026-11-14.json).
[Prepared diagnostic and remaining gates](development/validation/mini-stable-cache-original-readiness-r1073-2026-11-14.json).

R1060 is now complete and externally retired: one original break-filter PASS
and one scheduler AgentTimeoutError at the 10800-second agent limit. Whole-task
times are 1596.657525/10868.793766 s. Fifteen aggregate reasoning-only STOPs
were observed before release. The frozen independent review fails with
UnclassifiedExecutorOutcome; false strong/release result flags remain intact.
Retirement and all 932 inventory hashes pass. The no-newline policy is not
promoted and the two selected tasks are not a full Core-19 score.
[Final task outcomes, timing and failed review](development/validation/mini-newline-only-original-screen-r1060-2026-11-14.json).

The subsequently admitted R1063 numerical capsule reproduces the actual short
EOS row on the exact 5744-token prompt plus 49 accepted tokens: all 248320 raw
F32 logits are bit-identical. The three independent reconstructed prefix controls
also agree; eleven native arms complete. Preflight/workload/review/launcher
exit 0; all 326 artifacts and strong/release/external retirement pass. No
row-altering prefix/state discrepancy occurs at this observed frontier.
R1065 already reproduced its original sampler law and positive EOS mass.
This is not a replay of the whole entropy trajectory, a universal MTP proof
or a quality fix. The client predates the R1067 cache patch, so that patch
still needs original-weight qualification. Three stable IDs closed/five open.
[Actual row equality and explicit limits](development/validation/mini-actual-eos-prefix-result-r1063-2026-11-14.json).

R1066's separate timing investigation rehashes 1027 retired R1035 inputs and
finds exactly one changed final token in all 473 consecutive prompt pairs.
None can reuse the previous complete prompt as an exact prefix. This is an
actual token comparison, not a decoded explanation of that token or an eviction
replay. The 492 completed requests executed 9.411 million prefill tokens;
capture/restore sums are only 178.862/3.451 seconds. Potential earlier-prefix
savings remain hypothetical.
[Retired counts and timing attribution](development/validation/mini-retired-prefix-reuse-r1066-2026-11-14.json).

R1067 implements an earlier exact serving-cache checkpoint in the shared C17
core. A changed-tail HOST regression fails before the patch; all seven focused
tests then pass normally and with native ASan/UBSan/default LSan. RAM pressure,
SSD restart, canonical prompt/output identity, cache-off, temporary checkpoints
and reactive preparation are covered by synthetic providers only. The patch is
not deployed into the active Mini, changes no numerical kernel or original task,
and still requires original-weight state/performance qualification. It is not
an empty-final/repetition fix; stable issue count remains three closed/five open.
[Implementation and preserved failures](development/validation/mini-stable-prompt-checkpoint-host-r1067-2026-11-14.json).

R1057 completes the two exact original-body diagnostics:workload0, independent
review 0, successful strong closure/release and external verification. All75
remote inventory hashes verify;74small artifacts are collected. The raw trace
stays remote and is not claimed locally replayed. The actual C17 replay checks
54506observations,10469scopes and27494emitted IDs, including selected EOS,
initial DRY history and proposal/verification/deferred associations. Server and
replay use identical libc/libm. Neural/KV state, original RNG trajectory and
whole-policy reconstruction remain outside this conditional proof.

The fresh long response has27445output tokens,26250reasoning tokens and a
nonempty parser-accepted answer. The short response has49reasoning/output
tokens, no final content and natural EOS. That EOS is a real original stop,
raw-logit rank2, target probability0.2422819916422131; the largest raw-logit
candidate is an ordinary ASCII digit, not a reasoning-close token. C17 DRY
subtracts5.359375from that candidate and0from EOS. Disabling DRY at this fixed
observed row/history/proposal changes the computed selection. This is local
sensitivity, not a changed-generation replay or proof DRY alone caused the
original failure. Repeated-token fingerprint counts are not semantic-loop proof.
No EOS masking, forced answer, parser repair or quality promotion is introduced.
[Actual conditional/EOS result and CPU projections](development/validation/mini-real-sampling-result-r1057-r1059-2026-11-14.json).

R1064 checks the previously unqualified full breaker tables at both retired
EOS decisions. All 1064 captured records equal the independently executed
pinned overlap reference and current C17 construction. The default 1914-record
control also agrees. The planned R1060 no-newline configuration compiles to
1714 matching records, but its active sampler packets are not read. Six intended
record defects are detected; metadata-only build/check exits 0, HOST peak
87.375 C. This removes the compiled-table mismatch hypothesis for those two
decisions; it does not reconstruct neural state or fix empty/malformed answers.
[Actual EOS table/reference binding](development/validation/mini-actual-dry-table-reference-r1064-2026-11-14.json).

R1065 then checks both actual EOS decisions with the unchanged independent
original sampler. Adjusted F32 rows, target FP64 distributions, terminal choice,
acceptance and RNG agree. HOST and original-server libc/libm differ, while the
two computed terminal FP64 probabilities also match the saved native replay.
In the short case, target EOS mass is 24.2% and its residual-draw probability
after rejection is 85.6%. Accepted-plus-residual mass reconstructs 24.2%; the
conditional figure alone is not MTP bias. With DRY zero at the same raw row,
target EOS mass is zero. No changed generation is replayed and no DRY-zero
repair is promoted. Neural/KV state and the whole trajectory remain open;
the current Mini test and harness are untouched.
[Actual original-sampler/EOS evidence](development/validation/mini-actual-EOS-reference-law-r1065-2026-11-14.json).

R1060 now tests the previously prepared narrower policy:retain quote and remove
only newline from the original four DRY breakers. Same saved original server,
weights,ROCm10,native RoPE,medium/MTP,cache,context and sampling settings.
Two original tasks run once:break-filter-js-from-html and the previously timed
out scheduler. This is a selected screen, not a new full-suite score. The Mini
session/executor outcome policy are byte-identical;20ownership functions keep
their qualified bodies. Thirty HOST refusals and fresh live gates pass. Admitted
06:06:52UTC,doctor0,first task active; outcomes remain pending. The waiver is
retained:zero leases,no peer admission or future grant claimed. Issue count
remains3closed/5open.
[Two-task frozen scope and actual admission](development/validation/mini-newline-only-original-screen-r1060-2026-11-14.json).

At06:34UTC the first R1060task passes in1596.657525s with no exception; the
original scheduler task is active. Aggregate telemetry nevertheless retains
one reasoning-only STOP. No forced answer or retry is introduced, and no issue
is closed by the task PASS. The whole window remains owned and unpromoted.

R1061's closed first-task native audit corroborates17received replies and one
EMPTY_FINAL parser rejection:1504reported completion tokens,5732reasoning
bytes, zero answer bytes. The final receipt, runner exit and after-snapshot gate
the read; no active trajectory is inspected. No exact nonempty command-feedback
three-cycle is found, without proving semantic/reasoning-loop freedom. Source
physical-token replay waits for the full window to retire. The audit exits0;
no original parser, task or quality verdict changes.

The two retired R1057EOS frames also match the requested scalar options,
neutral ordinary penalties and1064no-quote breaker records, rather than1914
default records. The CLI replaces defaults on its first custom breaker, in
both current and retained source; an initial `none` is unnecessary. The first
audit's raw min_keep1 assumption correctly fails and remains recorded; the
source initializes0 and the distribution imposes floor1. Corrected query0,
HOST peak93.125C, no GPU work or active packet access. This does not independently
reconstruct every breaker record, seed, ordinary history or neural/KV state.
[Source-bound query and preserved failed assumption](development/validation/mini-real-sampling-result-r1057-r1059-2026-11-14.json).

R1062 narrows TB-A02using the retired actual49-token case:cached/live-cached
prompt tokens0, one lookup/miss, zero hits/reused tokens. Direct RAM prefix
restoration is absent in this case; broader KV/reset correctness is unproved.
The actual EOS row and5744+49physical prefix are preserved for a fresh numerical
comparison, rather than substituting one of the earlier reconstructed frontiers.
A HOST-only client now uses the same64producer archives; only its existing C17
entrypoint is compiled. This is preparation, not a new model run, GPU admission,
numerical-equivalence result or quality fix. R1060continues unchanged.
[Actual-EOS input binding and current-producer client](development/validation/mini-actual-eos-frontier-inputs-r1062-2026-11-14.json).

R1063now has HOST-qualified scope, row, stage and original-Mini retirement
controls, with28unchanged keeper functions and actual exec identity/exit checks.
The read-only freeze gate observes the exact R1060keeper live and returns75;
no new scope is frozen/admitted or GPU run started. This prepares the actual-row
comparison and is not an executed neural equivalence or quality correction.
The actual closed EOS row's 64-token history matches the exact saved prefix,
including all 49 accepted tokens; the tested position shifts are distinct.
The row therefore binds to frontier 5793, while its original scope begins at
5791. This input-boundary check does not establish neural-state equivalence.
[HOST capsule and strict retirement-schema interpretation](development/validation/mini-actual-eos-prefix-window-host-r1063-2026-11-14.json).

At 07:51 UTC R1060's aggregate reasoning-only STOP counter reaches 7 and its
whitespace-only completion counter is 1. The original scheduler task is still
active; its native rejections cannot yet be classified. Core failure/validation
counters remain0. No literal detector event is observed, without proving absence
of semantic loops. The candidate does not eliminate empty responses;no promotion
or issue closure follows.


R1058 reconciles all19original completed tasks:491native primary replies
match their physical outputs and independent whole-buffer channel splits.
A separately proved original SPARQL LENGTH recovery accounts for one additional
physical response; the cancelled output remains unavailable and its early
zero-ID metadata stays unbound. No missing packet is invented.

There are87original parser rejections across nine tasks,89warning turns and
26empty finals, all recorded STOPs. Categories:50NO_JSON_OBJECT,26EMPTY_FINAL,
eight INVALID_JSON, two COMMAND_SCHEMA and one MISSING_FIELDS. The retained
baseline has40rejections/15empty finals over519native turns, versus491here;
these independently generated runs are not a causal policy comparison.28of
the87rejections occur in tasks that ultimately pass. No exact nonempty
command-feedback three-cycle is detected across19tasks, while the separately
proved SPARQL reasoning cycle remains. Thus task PASS does not mean loop-free
or valid JSON, and absence of exact tool cycles is not semantic progress.

The experiment stays unpromoted. Malformed/empty replies already exist at the
physical generation boundary; changing the original parser would hide them.
At this earlier R1058 checkpoint, causal sampler/EOS capture R1057 was still
active and uninspected; its subsequent closed results are recorded above.
No original test/harness/runtime or quality verdict changes;3issues closed,
5open. The first equal-count join correctly refuses SPARQL's21physical/20native
packet; the revised audit binds its retained source-proved recovery explicitly.
CPU metadata decoding/review exits0, peak94.625C, no model forward or GPU work.
[Full per-task counts and bound methods](development/validation/mini-final-anomalies-r1058-2026-11-14.json).


R1035 is now terminal:19attempts,16PASS/threeFAIL/one overlapping timeout.
The no-quote DRY candidate is not promoted. External retirement and2784hashes
verify; the frozen full-capture review remains exit1.496physical captures are
complete and one metadata record lacks a complete vector and usable job ID.
It is not joined to the separately counted retired cancellation or fabricated
as a received answer. A supplemental review establishes native results and
release readiness only. Loops, empty finals, malformed replies and genuine
verifier failures remain distinct open findings; no issue closes.
[Final results and per-task evidence](development/validation/mini-no-quote-suite-final-r1056-2026-11-14.json).


R1055 separates current TB-A04 quality failure from TB-A01/A02/A07 generation
symptoms. Configure's11replies/52commands are faithfully delivered with no
parser rejection or warning, but one original verifier check fails. Cython
passes with68replies/131commands despite five rejections and one empty-final
STOP. All79physical/native and independent channel boundaries match.
Cython's3684.269516s agent phase includes1021.123461s PP and1783.504718s TG;
unattributed time is not declared framework overhead. No exact nonempty command
feedback three-cycle is found, which does not prove semantic progress.
At02:50UTC runner16 remains live with15receipts/12PASS/threeFAIL/one exception.
No test, harness, model, reward or policy is changed, and no issue closes.
[R1055 completed-task distinctions and evidence](development/validation/mini-configure-Cython-audit-r1055-2026-11-14.json).

R1054 refreshes and HOST-qualifies the actual capture recipe with the current
selected-EOS reviewer; its stage hashes now match. Bounded read-only collection
checks the closed receipts, rehashes every inventoried remote file and transfers
only smaller artifacts. A retained large trace is explicitly outside local
collection. Nineteen refusal cases and actual child exits0/9/7/0 pass; none is
original-model evidence. Both no-scope gates return75 without target contact.
At02:28UTC the original suite has15receipts/12PASS/threeFAIL/one exception and
runner16 live. Actual capture and causal/task correction remain pending verified
suite release; no stable anomaly closes or model policy changes.
[R1054 current recipe and collection boundaries](development/validation/mini-real-sampling-ready-r1054-2026-11-14.json).

R1053 implements the missing selected-EOS check for pending TB-A02 capture.
An optional private tokenizer/terminal policy requires the omitted selected
head/verified/residual EOS to match the retired physical witness; arbitrary
last-token omission is insufficient. The standalone tool still does not
authenticate tokenizer/witness provenance or qualify inference. Six focused
CTest combinations and14composite HOST positive/refusal cases pass, including
native sanitizers without suppressions. Real capture remains unexecuted.

The prepared reviewer requires this new gate. R1050's retained unfrozen draft
has a stale staged replay hash and must be refreshed/qualified before stage;
no old declaration or inventory is silently reused. At02:12UTC the original
runner15 remains live,14receipts/11PASS/threeFAIL/one exception. No issue closes,
sampler policy changes or overlapping GPU window occurs.
[R1053 source and qualification limits](development/validation/mini-selected-eos-r1053-2026-11-14.json).

R1052 narrows the pending TB-A01 candidate: retain the original double-quote
breaker and remove only newline. On the same saved SPARQL cycle it produces
243835positive deductions/243842positions, identical to removing both quote
and newline. All six earlier controls reproduce, and normal/sanitized results
match with22refusals per mode. The initial restricted LSan ptrace failure is
retained; identical binaries pass outside that restriction without suppressions.
This preserves the configured quote exemption but proves neither improved JSON
quality nor corrected live generation. R1035 remains unchanged; no issue closes.
[R1052 narrower policy control](development/validation/mini-dry-quote-newline-r1052-2026-11-14.json).

R1051 identifies a concrete rejected-output cost in the completed scheduler
task, which fails with AgentTimeoutError after10868.352214s. All115received
replies match their physical IDs and independently reconstructed channels.
Of58rejections,27have unterminated JSON strings,16unbalanced objects, two
invalid command schemas and13empty finals; all58record STOP. A consecutive
run of35rejections executes no tools. Rejected turns consume3561.418575s of
prefill and1428.096507s of decode. This localizes observed malformed output
before the native parser; DRY, MTP, EOS and numerical causality remain open.

The cancelled final call is explicitly separate:670counted reasoning tokens,
no completed native response and no retained complete physical vector. The
original collector's exit1 is retained. A separate completed-only reader proves
115bound replies without manufacturing the116th packet. Post-task active/queued
counts are zero; no hung core job is shown. No exact nonempty command-feedback
three-cycle is observed, which does not establish semantic progress.

R1050's outer supervisor/freezer is now HOST-qualified, including66scope
refusals and preserved real child exits, but its hardware checks are modeled
in those controls. The actual freeze gate returns75 without target contact;
there is no frozen/admitted diagnostic while R1035 remains live. At01:49UTC
the original suite has11PASS/threeFAIL/one exception in14receipts and runner15
active. No issue closes, policy is promoted or original harness/server changes.
[R1050 scope and remaining execution gates](development/validation/mini-real-sampling-supervisor-r1050-2026-11-14.json),
[R1051 physical/native and syntax evidence](development/validation/mini-scheduler-timeout-r1051-2026-11-14.json).

R1049 prepares the ordinary HTTP session needed for actual diagnostic capture.
Both original bodies and physical inputs are hash-bound; empty answers remain
observations, and actual child/trace failure exits are preserved without retry.
Four new synthetic responses bind through the C17 HTTP pipeline normally and
with sanitizers; 42 scope refusals pass. The canonical tokenizer confirms the
saved catalog's248320-ID vocabulary and two stop IDs without tensor access.

The review source checks original physical inputs and matching server/replay
libc/libm. Full target capture, outer keeper/freezer and selected-terminal
semantics remain unqualified. At00:30UTC R1035 still has11PASS/oneFAIL/no
exceptions with runner13 live; global thinking-only stops are16, pending the
completed packet. No active output is read, numerical policy changes or issue
closure occurs.
[R1049 session controls and explicit remaining work](development/validation/mini-real-sampling-session-r1049-2026-11-14.json).

R1048 closes a diagnostic boundary gap: scope emissions are checked against the
retired HTTP physical output, not only the internal sampler replay. A private
hash-bound manifest binds prompt/output/request witnesses, trace bytes, actual
successful server exit and its exact post-close I/O report. The reader hashes
its consumed frames in one pass. Unknown terminal metadata stays incomplete.
Conditional laws, original HTTP policy, EOS semantics, provenance and task
quality are deliberately separate evidence requirements.

Six focused CTest combinations and normal/sanitized C17 HTTP/core fixtures
pass, including twelve exported synthetic responses and 27 refusal cases per
standalone run. No numerical/provider code or original task changes. At
00:06 UTC the original R1035 runner13 remains live, with eleven PASS, one FAIL
and zero exceptions in twelve completed tasks. Actual model capture and the
newline candidate remain pending verified original-suite strong release.
No issue closes or policy is promoted.
[R1048 physical boundary and I/O evidence](development/validation/mini-physical-trace-binding-r1048-2026-11-14.json).

R1047 prepares the missing conditional-decision/controller verifier for actual
HTTP/MTP traces. It reuses the unchanged C17 numerical helpers and checks the
source-confirmed MTP seed draw, root/draft RNG chains, observed proposal binding,
deferred residuals, DRY history and covered emitted order. Initial DRY history
can be bound to private physical prompt arrays; other initial RNG/request-policy,
neural/KV and final I/O gates remain separate. Five positive wire profiles and
refusal/incomplete controls pass normally; the full native fixture also passes
ASan/UBSan/default LeakSanitizer. No actual model trace is replayed yet.

The selected cached-vector controller is explicit, not assumed for other
providers. Capped, unobserved deterministic/forced and source-less deferred cases
remain incomplete. At 23:48 UTC the unchanged R1035 suite still has 11 PASS/one
FAIL/no exceptions and runner13 live. No issue closes or generation policy changes.
[R1047 implementation and remaining causal gates](development/validation/mini-sampling-law-replay-r1047-2026-11-14.json).

R1046 finds a concrete TB-A01 configuration gap in the completed SPARQL packet.
The task passes in 6704.876845 s, but a 245,788-token reasoning-only LENGTH
response consumes 5116.746179 s of recorded decode. Its physical suffix has
a 39-token period repeated 6,252 times. Both original and no-quote DRY profiles
reconstruct zero deduction throughout that cycle. Removing only newline restores
deductions at 243,835 of 243,842 positions; removing colon or asterisk does not.
Normal/sanitized projections and 44 refusal controls pass. This identifies
a fixed-history policy blind spot, not actual live sampler/RNG causality or
a qualified correction. The newline candidate still needs model/task testing.

All 21 physical outputs are retained: 20 exact native turn matches and one
independently proved original output-length recovery, which has no primary
trajectory step. Two empty-final STOPs and three malformed-answer rejections
remain despite PASS. Cumulative completed-packet coverage is 203 physical
outputs/202 native turns, 19 rejections and 23 warning turns. At 22:41 UTC,
the unchanged suite has 11 PASS/one FAIL/no exceptions and task 13 active.
No issue closes; actual HTTP/MTP capture waits for verified strong release.
[R1046 repetition, recovery join and candidate limits](development/validation/mini-sparql-repetition-r1046-2026-11-13.json).

R1045 finds identical physical input tokens for all182retired requests from
the11completed R1035tasks through actual HTTP parsing/shared-core preparation.
Rendered bytes match the pinned upstream template in all364normal/sanitized
comparisons. The fixture stops before model forward; this is input-boundary
evidence, not KV/MTP/RNG or generation qualification. The two empty-final
requests also pass AR/profile controls; changed-ID/unknown-field refusals work.

At22:16UTC the suite still has10PASS/oneFAIL/no exceptions,task12active. Over
80minutes,230,888new confirmed tokens are all reasoning,with no response
completion. Sampled consumer-blocked counters are zero. One reasoning repetition
episode was already present at the first snapshot and stays unchanged; literal
control-token leakage and semantic cross-turn loops remain separate questions.
The latest core snapshot has eight additional completions and one reasoning
length finish;the corresponding completed task packet is still pending.
The active packet is not read. No issue closes or policy changes; target loading
and actual bounded HTTP/MTP sampling capture remain open after strong release.
[R1045 input replay and active-generation evidence](development/validation/mini-http-prompt-replay-r1045-2026-11-13.json).

R1044 matches the diagnostic candidate to the actual live engine source,
defines, HC activation, cached-vector MTP and numerical cache identity.
R1043's unexecuted HOST-only candidate had not closed that gate and is not used.
The43C17sampler units differ only by passive tag/history additions;all104Qwen
model-owner sources match. Twenty-four normal/sanitized HOST checks pass for
startup capture budgets, actual HTTP/cap behavior and existing lifecycle/MTP
regressions. Caps change diagnostics only. Actual target loading and HTTP/MTP
capture remain open; no GPU scope or generation correction occurs.

Two completed empty-final requests are now privately bound with their physical
witnesses. Both report zero cached/live-cached tokens, no forced reasoning and
unexhausted output limits;their thinking-only lengths are14114and426tokens.
These counters narrow those cases, not universal cache correctness or EOS
causality. Original bodies contain no seed, so future replay cannot claim exact
original RNG reproduction. At21:28UTC the unchanged suite remains10PASS/oneFAIL,
no native exceptions,task12active. Three IDs closed/five open;none closes here.
[R1044 matching proof, private bindings and remaining gates](development/validation/mini-live-profile-match-r1044-2026-11-13.json).

R1043 reconciles all11completed R1035packets:182physical/native turns match,
with14genuine parser rejections and20warning turns retained. Regex-log PASS
contains six empty finals, each matching a thinking-only stop, plus one invalid
JSON answer. Mailman PASS has two real malformed/non-JSON answers. Headless
PASS has four accepted warning turns. No rejected turn executes a tool and no
exact nonempty command-feedback three-cycle is found; semantic loops are not
ruled out. At20:49UTC the unchanged suite is10PASS/oneFAIL/no exceptions; one
additional global thinking-only stop has not joined a completed packet.

The actual adapter/engine now compile with real HIP headers and cross-link with
the current C17 core/writer/sampler and retained numerical archives. All56
non-engine model members and every HIP object are unchanged. No old embedded
sampler member is selected. The local cross-link permits unresolved transitive
SDK DSO symbols, so target loading and actual HTTP/MTP capture remain open.
No binary is run or installed, no policy changes, and no stable ID closes.
[R1043 source-bound evidence and limits](development/validation/mini-live-provider-host-r1043-2026-11-13.json).

R1042 adds the bounded private writer, wire reader and explicit server startup
attachment. Scope ABI2 borrows the actual DRY window independently of ordinary
repeat/frequency history; no numerical algorithm or generation policy changes.
All32focused normal/sanitizer HOST checks pass, including raw-bit preservation,
caps/I/O failures, actual C17 HTTP/core lifetime and unchanged synthetic AR/MTP
output/counts. These are not original-weight inference or a generation fix.
Real provider linkage, fresh actual HTTP/MTP observation and causal trajectory
replay remain under TB-A01/A02. The unchanged R1035 checkpoint at20:21UTC has
10completed tasks,9PASS/oneFAIL/no exceptions and six global thinking-only stops
pending reconciliation. No issue closes; no policy is promoted.
[R1042 source-bound implementation and remaining gates](development/validation/mini-sampling-trace-writer-r1042-2026-11-13.json).

R1041 implements passive observation around ordinary shared-core dispatch;
it is disabled by default and has no bounded writer/server attachment yet.
C17 integer tags associate cloned MTP samplers with their root job, actual
controls accompany decisions, and capture faults/caps cannot retry or change
inference. Four sampler/five core HOST controls pass normally and with default
ASan/UBSan/LSan. Adapter compilation uses fake HIP declarations, not an actual
SDK/provider build. Coherent real linkage, fresh bounded HTTP/MTP capture and
causal reconciliation remain under TB-A01/A02. No issue closes or policy is
promoted. The unchanged R1035 checkpoint at19:24UTC has eight completed tasks,
seven PASS/one FAIL/no native exceptions, and six global thinking-only stops
pending packet reconciliation; regex-log passes in3966.511378s. The dated
seven-packet audits below retain their narrower reconciled coverage.
[R1041 implementation, controls and pending gates](development/validation/mini-live-sampling-scope-r1041-2026-11-13.json).

R1035 is the current original-task qualification of the no-quote DRY candidate.
At 18:15 UTC, seven original tasks are complete: six PASS, one FAIL, no exceptions;
regex-log is live. One attempt each, same saved server and
medium/MTP/nativeRoPE/runtime/cache/harness. Actual receipts verify232original
source files,six Harbor pins and actual MTP/thinking/cache admission. No new
score or quality fix exists yet. The completed17/19baseline and all its anomalies
remain preserved. This advances the TB-A01 policy hypothesis to task testing;
it does not close TB-A02 or turn a passing task into a generation repair.
[Current frozen scope and admission](development/validation/mini-dry-no-quote-suite-r1035-2026-11-13.json).

R1036audits that first completed task:PASS7:41versus55:49baseline,reasoning
79913->7644and turns34->9. All nine physical/native boundaries match. One real
rejection remains:valid JSON missing `plan`. There are no empty finals,parser
warnings or literal-token episodes. A two-turn identical-action run contains
only completion markers and no shell calls;no exact three-cycle is found.
These observations do not repair the omission,prove policy causality or close
the five open IDs. R1035 remains active;the audit adds no GPU scope or retry.
[Completed first-task evidence](development/validation/mini-dry-first-task-r1036-2026-11-13.json).

R1037adds completed OCaml PASS1417.940597s,with all21physical/native boundaries
matching,zero parser rejections/warnings and zero empty finals/literal episodes.
Its three identical actions are empty60s-requested terminal polls;no exact
nonempty command-feedback three-cycle is found. The529.056335snative verifier
phase contains17snapshots with no new counted PP/TG across506.796952s;edge
intervals remain explicit. No all-GPU,network/installer or semantic-loop cause
is inferred. Historical recording-install failure remains unexplained,and the
missing-`plan` failure from task1remains preserved. Three IDs closed/five open.
[OCaml timing and residual limits](development/validation/mini-dry-ocaml-r1037-2026-11-13.json).

R1038 audits pypi-server, nginx-request-logging and git-leak-recovery. All 24 new
physical/native boundaries match; inspected coverage totals 54 turns/five tasks.
git-leak-recovery is FAIL/reward 0, despite an earlier mistaken PASS update that
was explicitly corrected. The native verifier has four passed checks, one failed
assertion and one warning, no exception or recognized bootstrap marker. One
malformed-JSON rejection remains; no tool executes on that rejected turn.
No parser warning, duration cap, empty final, literal-token episode or exact
nonempty three-cycle occurs in these three completed packets. This does not
prove semantic progress or explain the artifact failure. The independent
baseline passed git-leak-recovery; the candidate is not promoted and the suite
continues unchanged. Three IDs closed/five open.
[Actual failure and boundary evidence](development/validation/mini-dry-completed-batch-r1038-2026-11-13.json).

R1039 narrows the DRY policy's scope using all 54 saved outputs, with no model
forward. The same C17 history reconstruction changes penalties at 71 thinking
positions and 246 answer positions when quote is removed. First-64 positions
per output are excluded. The actual malformed token and a generic quote probe
have zero penalty under both configurations at the syntax boundary; earlier
effects and alternative neural scores remain unknown. This does not establish
DRY causality or a repair. Normal/sanitized annotations and canonical channels
match; two CTests and 18 refusal controls per mode pass, peak CPU 93.25 C.
Cobol is PASS with three original parser rejections and no empty finals. Two
new global thinking-only stops are observed while regex-log is active; all
seven completed-task deltas are zero, and the active task's physical/native
packet is pending. TB-A01/A02/A04 remain open; no policy is promoted.
[Saved-history scope and live counter limits](development/validation/mini-dry-answer-history-r1039-2026-11-13.json).

R1040 adds all 30 fix-git/Cobol turns, bringing completed-task coverage to 84
matching physical/native boundaries. Five genuine rejections and nine warning
turns remain across the seven packets. Fix-git has one accepted warning for a
nonfinal command missing its newline. Cobol has five accepted answers with
extra surrounding text and three rejected, nonempty malformed answers. Objects
are present in the latter, but decoding from their first object still fails;
NO_JSON_OBJECT is the original parser category, not evidence of a missing HTTP
body. No rejected reply executes a tool. No exact nonempty three-cycle is found.
Both DRY profiles have zero reconstructed deductions at the three detected
malformed positions, without proving the earlier selection cause. The baseline
Cobol attempt was faster and had no rejection; the difference is preserved.
The active regex-log packet and three global thinking-only stops remain pending.
CPU reads/replay/projectors pass, peak 90.375 C; no original task or code changes.
[Completed boundaries, warnings and residual limits](development/validation/mini-dry-next-completed-r1040-2026-11-13.json).

R1034 now tests the quote-breaker candidate in real GPU generation. Both arms
start from bit-identical saved-prefix logits and share their first14output
tokens. Over the same first41emissions,fragment occurrences fall26->10and the
longest identical-token run10->3. Each arm uses32MTP cycles,but total emissions
differ122/41;this is no throughput comparison. Neither reaches EOS. One seed
and prefix do not establish task quality,semantic progress or the original
HTTP/cache/RNG cause. TB-A01 retains the candidate for task-quality qualification;
TB-A02 is unaffected. No policy promotion or original task retry. Both commands/
review/runner0,100hashes/external0;all owned scopes retired,CPUpeak81.875C.
[Real continuation and matched-count analysis](development/validation/mini-dry-natural-continuation-r1034-2026-11-13.json).

R1032 isolates the default quote-breaker exemption under TB-A01 using saved GPU
logits and artificial identical-token history extensions. Removing only that
breaker penalizes the repeated fragment;at eight added entries its probability
leaves top-k/top-p support. This is not a natural continuation or a quality fix.
Across74actual saved dense states,one unique distribution changes without any
initial maximum changing;all46empty-final states remain unchanged. The candidate
needs real-generation qualification before promotion. Two focused CTests,
ASan/UBSan/defaultLSan and12input/output refusals pass. No GPU/model forward,
production policy change or original task retry. Three IDs closed/five open;
original Mini17PASS/twoFAIL is unchanged.
[Counterfactual proof and scope](development/validation/mini-dry-no-quote-r1032-2026-11-13.json).

R1031 observes the actual reference first-HC BLAS call and raw/scale endpoints.
It requests F16 inputs/output and at least16-bit compute; this does **not** prove
exclusive F16 accumulation. All320raw values are exactly representable in F16.
The raw reference row already differs from native LIE by0.742995%relativeL2
(denominator:native LIE),before SiLU. All four prior reference endpoints and the
complete-case final logits are unchanged by observation. This documents the
comparison's precision mismatch;it is not a demonstrated inaccurate LIE kernel
or the cause of empty finals. No full cross-backend operand/FP64 oracle is claimed.

One reference command/review/runner0,42hashes/external0,CPUpeak62.875C;all owned
scopes retired. Original Mini stays17PASS/twoFAIL;three IDs closed/five open.
Continue the original live-generation/MTP/cache/entropy gaps under TB-A01/A02,
without changing LIE merely to match a lower-precision reference contract.
[Executed call observation and limitations](development/validation/mini-reference-hc-precision-r1030-r1031-2026-11-13.json).

R1029 qualifies fixed-operand GPU precision controls for that first HC-down.
Native BK256 F16 output is copied without replacing its numerical call. Existing
F32 SGEMM compares the same weights with exact normalized F32 input and actual
F16 input widened losslessly; the same native GPU SiLU runs on all three arms.
The native activation replay, all four prior HC rows and final logits match
bit for bit. A small asymmetric GPU fixture and corrupted-output refusal pass.

Native versus F32 with rounded input differs by **0.001501%** relative L2 after
activation. The separate input-rounding effect is **0.002081%**. The independent
reference discrepancy remains **0.281495%** and is not removed by exact F32
input. This does not establish an inaccurate LIE kernel or a quality fix. The
reference is not an accuracy oracle; its raw HC-down result and actual compute/
output precision need observation before attributing the larger difference.
Original live HTTP/cache/MTP/entropy-state causes remain open.

R1028 failed before forward on its stale reference preflight key and is retained
with 15 hashes/external0. R1029 model/review/runner0, 89 hashes/external0, CPU
peak73.5C. Original Mini remains17PASS/twoFAIL; three stable IDs closed/five open.
No production change, original task retry or throughput claim.
[Executed controls and limits](development/validation/mini-hc-precision-r1027-r1029-2026-11-13.json).

R1026 narrows the first measured discrepancy to the first HC-down interval,
before recurrent attention and experts. For the same physical2047row in the
whole4633+963case,embedding and grouped normalization match **bit for bit**.
The activated low-rank output has relativeL2 difference0.002814949(0.281495%),
maximum absolute0.063623905;the mixed output differs0.001549720(0.154972%).
The interval still includes matrix/input precision,scale and SiLU. Differences
between backends do not establish which is more accurate;their compute/output
precision and fixed operands need separate qualification before a numerical fix.
Both complete-case final logits stay identical to their own unobserved baseline.

Two real model commands/review/runner0,92hashes/external0;CPUpeak72.875C. No
numerical GPU unit is rebuilt,the original Mini is not retried,and the score
stays17PASS/twoFAIL. Three stable IDs closed/five open. Live HTTP/cache/MTP/
entropy and task-quality cause remain open under TB-A01/A02.
[Actual first-HC observations and limits](development/validation/mini-layer0-operands-r1025-r1026-2026-11-13.json).

R1024 observes all963accepted-token transitions in the complete original short
case. Every accepted token has positive reconstructed dense target-law support:
zero exclusions,301singleton supports,715rank-one choices,maximum rank12.
DRY changes79rows. The declared EOS is absent from every preceding support and
enters at the already verified final frontier. The final logits remain bit
identical to the unobserved baseline. This finds no impossible acceptance in
that reconstruction; it does not reproduce original HTTP/cache/entropy/MTP
selection or rule out selection bias. Matched layer0 operands and those live
trajectory gaps remain open under TB-A01/A02.

The initial diagnostic failed before forward because it assumed one stop token.
The tokenizer recognizes endoftext as well as the GGUF-declared im_end EOS;
source-bound metadata and synthetic callbacks now select that declared EOS
explicitly. R1023 stays failed/externally retired; R1024 workload/review 0,
77hashes/external0,CPUpeak76.25C. Four focused normal/ASan/UBSan/default-LSan
CTests pass and74saved dense target distributions,including15DRY-adjusted rows,
match the original FP64 law. Original Mini stays17PASS/twoFAIL;three stable IDs
closed/five open. No production change,task retry or quality/performance claim.
[Executed prefix support and retained limits](development/validation/mini-prefix-support-r1022-r1024-2026-11-13.json).

R1021 qualifies a paired activation observation at the first batch's last token
of the same complete original short case. All96matched attention/HC-FFN rows are
finite; both complete-case final logits stay bit identical to their unobserved
baseline. This validates the observation method, not equality between engines.
The first captured attention output already differs before the first expert
block: RMS0.001075727,relative L2 0.0092230. Layer7->8 has the largest measured
relative-error rise in FFN residuals (2.5575x). Original PLE metadata lists only
layer1, ruling out a PLE injection at layer8; the producing operation is not yet
isolated. Keep original trajectory/HTTP/cache/MTP/entropy and quality gaps open.

R1019's reference refusal and R1020's closed GDN-name/shape refusal are preserved.
The diagnostic now separates source-proven internal GDN/view nodes from projected
endpoints. It reuses LIE's valid96rows without rerunning that side. R1021 forward/
review 0,128hashes/external0;all scopes retired. Original Mini stays17PASS/twoFAIL;
three stable IDs closed/five open.
[Actual localization and qualification limits](development/validation/mini-activation-frontier-r1018-r1021-2026-11-13.json).

R1016/R1017 complete the independent same-weight GPU route without reducing
context262144/chunk2048 or precision. All three actual target-prefix cases and
independent review pass;45collected hashes and external retirement pass, with
zero CPU neural graphs. The short frontier gives EOS probability1after top-k/
top-p in both engines. The long empty frontier gives EOS rank2in both, with
probabilities0.1324000842(LIE)/0.1561743869(reference). Before the repetition,
the top candidate also matches; this does not reproduce the entire loop.

Raw logits differ: maximum errors3.852947/2.047615/1.585858 and centered RMS
0.708923/0.347836/0.249915. No numerical-equivalence or quality-fix claim follows.
The result narrows conditional terminal selection at these three accepted
histories, not the cause of reaching them or every live HTTP/cache/MTP state.
Next locate the first significant intermediate difference on the fixed short
case before changing production arithmetic or sampling. Three issue IDs remain
closed and five open; original Mini remains17PASS/twoFAIL/no exceptions.
[Actual comparisons and retained limitations](development/validation/mini-independent-prefix-logits-r1017-2026-11-13.json).

R1015 prepares an allocation-only diagnostic patch for that reference failure.
Default/enabled host syntax checks pass; full KV capacity, fusion probes and
actual-batch graph allocation remain. No target build/retry or numerical
qualification follows yet; five issue IDs stay open.
[Prepared patch and limits](development/validation/mini-reference-demand-compute-r1015-2026-11-13.json).

R1013's independent HIP build and ROCm10 loader binding pass, with3911verified
artifacts. R1014 opens/binds the original weights but cannot initialize its
full-context compute buffers: an81933.35MiB PP allocation fails. Zero target
logits are obtained; only the first of three cases starts. The failure and clean
external retirement are both preserved. This is a reference memory-planning
gap, not evidence that LIE arithmetic is correct or wrong. Keep context262144,
chunk2048, precision and numerical operations while qualifying demand scratch
allocation. No original task or benchmark is modified/retried; five IDs stay open.
[Build and runtime binding](development/validation/mini-independent-reference-build-r1013-2026-11-13.json),
[failed context and measured allocation](development/validation/mini-independent-prefix-context-r1014-2026-11-13.json).

R1011 closes **TB-A05's timing attribution and measured external-limitation
scope**. The final passive inventory pairs all 120 observed original container
execs; its 471.069112-second verifier-script execution lies entirely inside the
475.266903-second native verifier phase, after agent execution. The 4.194191 /
0.003600-second boundary gaps stay explicit. No unmeasured remainder is assigned
to downloads, GPU work or transport. Historical install uncertainty and mailman's
unknown package-mutation origin remain recorded external limitations; no benchmark
repair or quality fix is claimed. Three issue IDs are closed; five remain open.
[Original phase/event join and retained limits](development/validation/mini-mteb-phase-attribution-r1011-2026-11-13.json).

R1010 adds the standalone C17 CPU-graph refusal guard for the pinned independent
reference. Normal and ASan/UBSan/default-LSan synthetic tests pass: both CPU
factory routes, direct/planned/scheduler execution, unchanged output sentinels
and retained host transfers. No original CPU compute callback is invoked.
The initial sandbox LSan/ptrace failure stays preserved. The new helper is not
wired into production and does not qualify model or GPU execution. Six issue
IDs remain open. [Scope and executed checks](development/validation/mini-reference-cpu-guard-r1010-2026-11-13.json).

R1008 examines the saved target distributions using the unchanged original-law
reader: the short reconstructed empty frontier gives EOS rank 1 / probability 1
after top-k/top-p; the long empty frontier gives rank 2 / probability 0.1324000842.
The pre-repetition frontier excludes EOS from its truncated support. All saved
draws match the reference; this is not a replay of original HTTP/cache/entropy
state or proof of correct model arithmetic. R1009 opens a concrete independent
reference route: the original qwen4exp catalog passes a no-allocation metadata
load, while a block-valid but wrong routed-down width is rejected. No tensor
payload, model context, forward or GPU is used. Its numerical/GPU qualification
is still pending; six issue IDs remain open.
[Saved terminal distributions](development/validation/mini-terminal-probability-r1008-2026-11-13.json),
[independent metadata admission](development/validation/mini-independent-metadata-admitted-r1009-2026-11-13.json).

R1007 closes **TB-A07 only**: all519original physical/native boundaries match,
including all40native parser rejections, and ten focused diagnostic regressions
pass. Accepted ATIF prose is not reparsed as raw JSON; native parser rejection,
warning, decoded commands and actual execution/verifier outcome stay separate.
The first discovery invocation ran zero tests because the file names contain
hyphens; it is retained and not counted. Explicit loading runs all ten tests.
This closes the diagnostic/framing discrepancy, not malformed generation or
model arithmetic. TB-A06/TB-A07 are closed; six issue IDs remain open.
[Closure scope and actual regression proof](development/validation/mini-parser-diagnostic-closed-r1007-2026-11-13.json).

R1005 completes the preserved58K/72K input diagnostic with the unchanged numerical
binary and original sampling controls. Both first-forward/state comparisons and
all41causal verification rows are bit equal. The unchanged original-law reader
matches111captured model rows, including30DRY-adjusted rows,33acceptances and eight
rejections. All581collection hashes and external retirement pass. This bounds
the tested state/sampling paths; fresh deterministic reconstruction does not
recover the old HTTP/cache/entropy state or independently qualify complete model
arithmetic. No original quality failure is reproduced/fixed and no original task
is retried. All seven open IDs remain open; no next GPU scope is reserved.
[Actual long-input coverage and remaining limits](development/validation/mini-long-prefix-completed-r1005-2026-11-13.json).

R1002 closes the original full19 inventory:17PASS/twoFAIL/no exceptions,
519physical/native turns checked,40original parser rejections and15empty finals.
MTEB passes in25:30.867, including7:55.267of verifier work; one early cold-prefix
empty reply selects declared EOS after81reasoning tokens without forced thinking.
All2889collection hashes and external retirement pass. Original verdicts and
harness are preserved. [Full-suite reconciliation](development/validation/mini-full-suite-r1002-2026-11-13.json).

R1004's independent-prefix capture finds no bit difference in its short-prefix
state/first-forward and nine causal verification comparisons. Its separate
sampling review remains exit1: natural EOS prevents MTP coverage in the first
case, while all11ordinary draws match. The other case matches37reference rows,
17proposals and nine rejections, with no accepted verification or DRY-adjusted
model row. This does not close A01/A02/A07/A08 or independently qualify model
arithmetic, HTTP/cache/entropy state or the58K/72K failures. Seven issues stay
open; no production fix follows from this passing bounded state comparison.
[Completed diagnostic and retained refusal](development/validation/mini-independent-prefix-completed-r1004-2026-11-13.json).

Earlier dated checkpoints below are historical.

R1001 reconciles the eighteenth original task, overfull-hbox: PASS in13:50.481,
with all12physical/native turns equal,27commands/two completion markers and no
parser rejection, empty final or literal-token episode. The unchanged cycle
projection finds no exact three-cycle here; semantic loops remain unqualified.
The completed subset has16PASS/twoFAIL/no exceptions,489checked turns,
39original parser rejections and14empty finals. The last original mteb-retrieve
task, final inventory and independent numerical comparison remain pending.
Runtime, suite and qualified post-suite handoffs are unchanged; seven issue IDs
remain open. [Completed original boundary and scope](development/validation/mini-hbox-completed-boundary-r1001-2026-11-13.json).

R1000 completes OpenSSL: original reward0/no exception in10:08.085, with29calls/
3802reasoning tokens. All physical/native boundaries match, preserving one
NO_JSON_OBJECT; no empty final or literal-token episode is recorded. The original
verifier reports five passed/one failed test. Its failed source assertion requires
an application subprocess to exit0; that failure section includes a missing
cryptography module in an application Python path. The same module error is
already visible at native turn16 before verification. A later pip-install command
does not prove a completed install or the verifier's Python environment. The ten
terminal polls occur earlier; their requested17seconds are not measured latency.
The17completed cases have477checked turns/39rejections/14empty finals and
15PASS/twoFAIL/no exceptions. This is distinct from mailman bootstrap failure.
No dependency/task/harness/runtime change or quality fix follows; two original
tasks, final inventory and numerical qualification remain pending.
[Original assertion failure and closed diagnostic/source joins](development/validation/mini-openssl-failure-r1000-2026-11-13.json).

R999 completes extract-elf: original PASS/reward1/no exception in39:48.723,
61968reasoning tokens/29calls. All29physical/native boundaries match, including
55commands/three completion markers and five original rejections (one
NO_JSON_OBJECT, two INVALID_JSON, two EMPTY_FINAL). The two empty replies have
6996/771reasoning tokens and coreSTOP before output limits, without forced
thinking; both select the EOS declared in independently read original metadata.
This identifies the terminal, not the generation cause or a quality fix. No
literal-token episode or exact three-cycle is recorded here; semantic loops
remain unqualified. The16completed cases have448checked turns/38rejections and
14empty replies,15PASS/oneFAIL/no exceptions. Three original tasks, final
inventory and numerical comparison remain pending; seven issue IDs stay open.
[Completed original outcome and exact scope](development/validation/mini-extract-completed-boundary-r999-2026-11-13.json).

R998 checks the actual long requests behind the preserved Cython failures:
125/139messages and56904/71661physical prompt tokens. All template bytes and
independently encoded original Gufo token IDs match exactly. The original
metadata template's8952bytes are also confirmed by the unchanged independent
record reader; the explicit medium/thinking-on controls and original default
thinking preservation are retained. These two cases show no input serialization
or tokenization discrepancy, without qualifying cached/numerical state, DRY,
probabilities, selected EOS or quality. No runtime, original suite or qualified
post-suite capture changes; all seven unresolved issue IDs remain open.
[Actual long-input template/tokenizer comparison](development/validation/mini-long-template-tokenizer-r998-2026-11-13.json).

R997 preserves two exact retired long-context Cython frontiers privately:
58275tokens before the first repeated token,71802before the first subsequent
emptySTOP. Prompt/output/witness hashes bind them to R994; no future token or
answer is imposed. These are not a frozen replay plan, original RNG/cache state,
new GPU request or quality result. The existing short-prefix comparison stays
unchanged; later investigation must retain the larger-context scope explicitly.
[Exact long-failure inputs and limits](development/validation/mini-long-failure-inputs-r997-2026-11-13.json).

R996 compares current official GDN source with the recorded R971 reference:
the last-update and state-restore bodies are identical; forward adds two lane
transport changes and an optional checkpoint write, with other arithmetic text
unchanged. Intended index mapping is not an executed DPP/ISA/numerical proof.
The dense MTP header retains its target-distribution entry; complete changed
executor behavior is not imported or declared equivalent. No direct numerical
repair, runtime change or issue closure is established.
[Current upstream state-source scope](development/validation/mini-current-upstream-gdn-r996-2026-11-13.json).

R995 verifies the official upstream source as of commit6858788b (2026-11-13),
not only the old dependency pin. Flash-Next's format and checked tensor-binding
functions are byte-identical to the old reference; its three expert bindings
retain the same format list. R988's retained canonical inventory therefore still
has145of147routed tensors outside that list. Seven downloaded source blobs match
the explicitly bound canonical Git tree; MIT and an initial metadata-identity
failure are preserved. No new pristine same-artifact model reference, numerical
result, runtime upgrade or GPU scope follows. The existing independent-prefix
comparison remains necessary and unchanged. [Current source evidence and limits](development/validation/mini-current-upstream-reference-r995-2026-11-13.json).

R994 completes Cython: original PASS/reward1/no exception in1:28:07.122, with
39673reasoning tokens/88calls. All88physical/native boundaries match, including
158commands/two completion markers and15original rejections (two INVALID_JSON,
ten NO_JSON_OBJECT, three EMPTY_FINAL). The three quoted-token suffixes and three
reasoning-only STOPs remain; the earlier partial hashes match the completed
trace. The identical three-turn roundtrip is empty parser recovery, with no tool
calls; the unchanged projection finds no nonempty command/feedback three-cycle
at periods1..32. The fifteen completed cases have419checked turns/33rejections,
14PASS/oneFAIL/no exceptions. The original extract-elf task is active; four tasks,
full collection and independent numerical comparison remain pending. Original
runtime, suite and qualified handoffs are unchanged; no issue closes on PASS.
[Completed original task, exact boundary and limits](development/validation/mini-cython-completed-boundary-r994-2026-11-13.json).

R993's later Cython snapshot has77recorded turns/14original rejections:
two INVALID_JSON, nine NO_JSON_OBJECT and three EMPTY_FINAL. The identical
three-turn native roundtrip is empty parser recovery with no tool calls, not
executed commands. No nonempty command/feedback cycle reaches three repetitions
at periods1..32. Nine recent rejections join to retired witness/output counters.
Three long suffixes repeat the same DRY-exempt token8138/1678/2296times; three
later empty replies have141/235/98reasoning tokens and coreSTOP before limits,
without forced thinking. Their sequence does not establish causality or a fix.
Complete-task decoding/results and numerical state remain pending. The active
original suite and qualified post-suite handoffs continue unchanged.
[Partial native/repetition/recovery evidence](development/validation/mini-active-cython-recovery-r993-2026-11-13.json).

R992 finds one within-response literal repetition in the active Cython task:
8138 copies of one punctuation token in a retired answer, before the original
parser rejects it. Canonical decoding matches the native input exactly. Core
STOP precedes the output limit; no forced thinking cap or command execution is
recorded for that reply. The configured report-mode detector does not truncate.
The repeated token is a default quote-containing DRY breaker: original DRY and
C17 both apply zero penalty to a scalar score with its actual recorded history.
A no-breaker scalar control penalizes it, without replaying model generation or
establishing a quality fix. Actual logits/runtime sampler state remain unmeasured.
This active-task episode is outside R991's completed14snapshot. Original suite,
policy, runtime and qualified post-suite capture remain unchanged; seven issue
IDs are open. [Observed repetition, exact boundary and reference-policy scope](development/validation/mini-observed-repetition-breaker-r992-2026-11-13.json).

R991 separates actual nonempty command/feedback cycles from repeated empty
parser-rejected replies. It reviews 52 retained cases/3603 native turns, with no
new model task. All four old full-roundtrip positive cases reproduce. The new
projection preserves exact commands and full feedback while omitting model prose
and only bash duration; polls/rejections/completion-only turns remain unique
barriers. It detects three historical no-thinking command-cycle cases, including
mailman's period-22/four-cycle sequence. The old thinking-on signal is three
empty rejected replies without tool calls. In the first 14 current completed
tasks/331 turns, no nonempty command/feedback cycle reaches three repetitions
within periods 1..32; one nonconsecutive pypi pair is retained separately.
Nine projection tests and the retained-data analysis exit 0. Exact-cycle absence
does not exclude semantic loops, establish useful retries or identify a causal
runtime fix. The active Cython task and remaining cases still need this review.
Seven issue IDs stay open; suite and numerical handoff are unchanged.
[Completed-subset cycle evidence and scope](development/validation/mini-command-feedback-cycles-r991-2026-11-13.json).

R990 confirms 14/19 completed original tasks: 13 PASS, mailman FAIL, no exceptions.
Git passes in 8:04.502; all 18 physical/native turns match, including one EMPTY_FINAL
before the inspected transport boundary. The completed subset has 331 checked
turns/18 original rejections. The passive Git observer finishes 0: 46 observing/
finished snapshots include 13 regular HEAD-reflog samples, all owned by the expected
original SSH account and owner-writable. The source verifier matches the retained
historical case. No continuous/all-branch/ACL coverage or causal historical repair
is claimed. This original PASS does not close the empty-final or other issues.
The full suite and qualified post-suite review controllers continue unchanged.
[Completed Git task, exact output boundary and passive permission limits](development/validation/mini-git-boundary-permissions-r990-2026-11-13.json).

R989 confirms 13/19 completed original tasks: 12 PASS, mailman FAIL, zero exceptions.
The scheduler task passes in 50:21.403 with 34121 reasoning tokens. All 50 physical/
native turns, 111 commands and two completion markers match, including one
INVALID_JSON and three NO_JSON_OBJECT replies before the inspected transport
boundary. No empty final is recorded. The completed subset now has 313 checked
turns and 17 original parser rejections. Exact complete-roundtrip longest run is
one; semantic loops and numerical causes remain open. The original Git task and
its passive permission observer are active; an early writable/expected-owner
reflog sample is not a verdict or a historical fix. Seven issue IDs remain open.
[Completed task and exact reconciliation](development/validation/mini-scheduler-boundary-r989-2026-11-13.json).

R988 bounds a future reference choice: 145 of 147 routed tensor descriptors in
the retained original catalog are outside the pristine upstream expert loader's
accepted format list. The source files match their recorded pin. This is executed
metadata inventory plus static admission analysis, not a pristine model run,
numerical defect or inference result. A different Q4/UD artifact is not the same
weight reference; the adapted LIE provider is not pristine independent arithmetic.
The existing R967 state comparison remains separate, necessary and unchanged.
[Format compatibility and exclusions](development/validation/mini-pristine-format-compatibility-r988-2026-11-13.json).
R995 independently checks the official2026-11-13commit6858788b: the Flash-Next
FormatOf/Binder::Get bodies and expert allowed list still match the recorded pin,
so145of147routed tensors remain outside its static admission. Generic dense
Qwen support is not substituted for this model. Selected blobs are Git-tree-bound;
no pristine model load or numerical comparison is executed. The dependency pin
and qualified post-suite scope remain unchanged.
[Current official-source check](development/validation/mini-current-upstream-reference-r995-2026-11-13.json).

R985 binds the current mailman package inconsistency to feedback that predates
verification: native turns 46/47 report dpkg configuration/dependency errors for
the same package/dependency identified by hashes in the later original APT
verifier diagnostics. Verifier files still match R982 byte for byte. A clean
starting image and the originating package mutation remain unproven; no
image/setup/agent causal attribution, benchmark patch, package install or task
retry is inferred. Original reward0 is preserved, and no artifact assertion or
LIE generation fix is claimed. Seven issue IDs remain open.
[Completed native/verifier error join](development/validation/mini-mailman-native-package-join-r985-2026-11-13.json).

R984 reconciles SQLite and SPARQL, both original PASS, in 542.498319/2148.372173 s.
Their 44 physical/native turns, 57 commands and four completion markers match.
SQLite has one COMMAND_SCHEMA and one EMPTY_FINAL; SPARQL has five EMPTY_FINALs.
Five empty replies contain reasoning only; one generates zero output tokens.
All six record core STOP, zero forced-reasoning tokens and ample output allowance.
One SPARQL empty has no cached prefix: prefix reuse is not necessary for that
instance, without qualifying numerical state or cache correctness. Repeated
nonconsecutive native empty/error projections are not a nonempty command loop;
semantic loops remain open. The 12 completed tasks have 263 checked turns and 13
original rejections, 11 PASS/one FAIL/no exceptions. No runtime/harness change,
task retry, issue closure or change to the qualified post-suite handoff.
[Completed-task proof and exact scope](development/validation/mini-sqlite-sparql-boundaries-r984-2026-11-13.json).

R983 compares persistent sampling state with the unchanged original Gufo and
DRY algorithms on synthetic rows: 48,393 checks per normal/sanitized mode pass,
including clones, RNG/pending draws, resets and deferred residuals. Three
deliberate C17 state defects are detected. Current C17/driver sanitizer coverage
does not instrument the retained C++ reference library; actual HTTP lifetime,
active grammar constraints and independent GPU/model state remain unqualified.
Fixture/reference/ptrace failures are preserved, not labelled production bugs.
Seven issue IDs remain open. The original suite reports 12/19 completed tasks,
11 PASS/one FAIL, zero exceptions; its qualified post-suite handoff is unchanged.
[Executed persistent-state comparison and exclusions](development/validation/mini-stateful-sampling-reference-r983-2026-11-13.json).

R982 records10/19completed original R959 tasks:9reward1, mailman reward0,
zero exceptions. Mailman finishes in1:37:58.957with119043reasoning tokens and
56calls. All56physical/native turns match, including one NO_JSON_OBJECT;
178commands/two completion markers are preserved. Every full action/observation
list and complete roundtrip is distinct; semantic loops remain open.
The original FAIL is not rescored: missing curl/uv errors match the pinned
verifier's installer-fetch and uv run pytest source lines, so the test runner
could not be invoked. No failed artifact assertion is established. Verifier
markers identify unmet dependencies/fix-broken advice; one native agent turn
already has curl missing. The dependency inconsistency's origin is unknown;
no image/setup/agent cause or test patch/install/rerun follows.
A raw-copy rejection is retained; only safe remote counts/categories/hashes are
exported instead. The ten completed cases have219checked turns/six rejections;
the full suite and numerical handoff continue unchanged.
[Original result, exact boundary and bootstrap proof](development/validation/mini-mailman-boundary-bootstrap-r982-2026-11-13.json).

R981 adds a separate offline sampling-law review for the forthcoming DRY capture,
without editing the qualified R967 kit. It reuses the unchanged original DRY/MTP
references and independently reconstructs recorded history from physical case,
warmup, seed and accepted/proposed tokens. Four synthetic DRY/no-DRY accept/reject
cases pass; eleven deliberate defects refuse. Both actual historical no-DRY
captures replay148rows/63verifications/22draws. Current-DRY model data, independent
GPU state and generation quality remain unqualified. R986 arms a separate local
one-shot observer to apply this reader after the existing R967 collection and
full inventory/retirement rehash. Eight changed-scope controls refuse, and actual
early execution exits 75 before target access or any child. It adds no GPU window
and does not modify R967/R969; the eventual CPU replay preserves the original
operational-review outcome separately. Actual current capture sampling is still
pending; declared classification alone is not model-execution provenance.
No runtime fix or issue closure.
[Local handoff qualification and limits](development/validation/mini-post-capture-sampling-handoff-r986-2026-11-13.json).
[Qualified separate review and exclusions](development/validation/mini-current-dry-sampling-review-r981-2026-11-13.json).

R980 independently checks the input that R978 supplied precompiled: all248,320
vocabulary pieces agree with the original Gufo tokenizer, and the unchanged
upstream overlap algorithm produces the same1,914unique default DRY records as
current C17 and the saved configuration. Empty/mixed/long-tail controls agree,
including actual39-to20-token tail truncation; six intended record defects are
detected. Duplicate identical reference records are not missing separators.
This excludes that bounded construction mismatch, not actual history transport,
whole-prefix GPU state or a generation cause. No production change or issue
closure. [Executed metadata-only reference and exclusions](development/validation/mini-dry-breaker-reference-r980-2026-11-13.json).

R979 observes the active original `mailman` runner advancing39to41model calls
between03:37:53and03:39:35UTC, with no failed/cancelled/output-validation or
literal-token-loop delta. At the first snapshot3316.653of4141.571runner seconds
are accounted decode and352.798prefill; unaligned clocks prevent an exact wall
partition or transport-wait claim. Forty fully retired/native replies contain
99,057reasoning tokens, maximum9267. The fresh40-step native snapshot has zero
parser rejections or empty finals and no exact consecutive action/roundtrip
repeat; semantic loops and the final task verdict remain open. This is passive
attribution, not a runtime fix, task result or benchmark.
[Count-only observations and exclusions](development/validation/mini-mailman-passive-attribution-r979-2026-11-13.json).

R978 narrows the sampler-math hypothesis with independently executed unchanged
DRY and original Gufo MTP algorithms. All 600 synthetic cases and 148 saved rows
per condition match the current C17 F32 transform/FP64 distributions; the recorded
no-DRY condition also reproduces 63 proposals/verifications and 22 ordinary draws,
including RNG. Three intended input defects are detected. Two pointwise DRY
controls pass the same mathematical comparison, but are not current generation
replays or measured production rejection rates. Supplied breaker tokenization,
whole-session state and the failing generation remain outside this result.
Fixture-route and recorder failures are retained; no production fix or issue
closure is claimed. The original Mini and qualified post-suite handoff continue
unchanged. [Reference bindings, actual exits and exclusions](development/validation/mini-dry-mtp-law-reference-r978-2026-11-13.json).

R977 narrows the C17 control-refactor hypothesis:10,625scripted-leaf comparisons
match the unchanged original MTP finish method, normally and with sanitizers;
three intended kept-prefix/residual/defer mutations refuse. Actual native-profile
source/override bindings pass. This does not execute numerical leaves or qualify
whole-prefix GPU state, DRY or generation quality. The real independent state
comparison remains pending; seven issue IDs remain open.
[Host-control result and precise exclusions](development/validation/mini-mtp-finish-host-oracle-r977-2026-11-13.json).

R976 confirms9/19completed original R959 tasks, all PASS/no exceptions.
`regex-log` takes2:17:37.636with260942reasoning tokens; `headless-terminal` takes
6:19.890and preserves one recovered INVALID_JSON. All55new turns/226commands
match fresh physical/native replay with the unchanged original parser/agent;
all nine completed tasks now retain five parser rejections. Neither new task
repeats an identical full action list or complete roundtrip. Semantic loops,
the excessive reasoning cause and complete model/KV/MTP numerics remain open.
No harness/runtime change or full-suite score. [Completed-task proof and times](development/validation/mini-r959-regex-headless-boundaries-r976-2026-11-13.json).

At02:22:16UTC, R973 joins44retired `regex-log` replies to44native turns:
260,942reasoning tokens, task verdict still pending. The largest reply already
uses39,728reasoning tokens on its first998-token cold prompt, with no RAM/live
prefix reuse or forced reasoning close. Prefix reuse is therefore not necessary
for this instance of excessive reasoning; neither cache correctness nor a
generation cause is established. [Count-only saved metadata and limits](development/validation/mini-r959-reasoning-frontier-r973-2026-11-13.json).

R975 now tests the existing saved GDN forward/restore code on local `.155`
synthetic operands:21partial restores/16,515,072elements are bit-exact to their
respective forward prefixes;24negative controls refuse. Exit0, peak93.375C,
no model or benchmark work, and KFD empty after retirement. This uses retained
ROCm7.2, separately from R959's ROCm10 model scope. It does not qualify host
snapshot selection or complete rejected-prefix MTP state. The legacy serial
width2/3 guard is coherent; the native path is vectorized. All63measured R941
verification proposals accepted, while32warmup cycles include seven partial
rejections. The initial source analysis omitted that warmup coverage; later
compared paths share the post-warmup state, so independent state qualification
still remains pending. No
generation fix or stable-issue closure is claimed; the current suite/handoff
continue unchanged. [Actual primitive result and precise limits](development/validation/mini-gdn-partial-device-r975-2026-11-13.json).

R971 checks another bounded hypothesis: three recurrent forward/restore source
bodies equal the original reference, and the saved server's code preserves the
expected FP32 rounding dependencies. Static mutation controls and both ISA
extraction gates pass. This is not executed GPU-state/snapshot qualification;
the live mapping observation retains an unresolved VMA/file device difference
and denied direct map-file inspection. The prepared accepted-token frontier
also excludes the separately selected terminal. No kernel change is justified
by these checks, and the actual independent model comparison is still needed.
[Static source/ISA result and limits](development/validation/mini-gdn-state-static-r971-2026-11-13.json).

R970 now joins every physical/native output across the seven completed original
tasks: 108 turns, 214 commands and 15 completion markers all match fresh
canonical C17 decoding and the unchanged original parser/agent rules. Four
rejections remain before the inspected transport boundary: two EMPTY_FINAL,
one INVALID_JSON and one MISSING_FIELDS. This is a completed-subset check,
not numerical/cache qualification or the final 19-task score. Seven issue IDs
remain open; the active suite and post-suite numerical handoff are unchanged.
[Extended completed-task proof](development/validation/mini-seven-task-boundaries-r970-2026-11-13.json).

At the R968 checkpoint, the R959 watcher reports 7/19 completed original tasks,
all PASS/no exceptions; `regex-log` is active and the full suite is unfinished.
Its 2,260.528 s recorded decode occupies approximately 95% of the 2,379.545 s
observed runner interval. The remainder is unassigned, not a proven HTTP/GPU
wait. A bounded scan of the 34 completed first-task reasoning channels finds
no long exact byte repeat; semantic loops remain unqualified.
[Passive timing and precise repetition bounds](development/validation/mini-reasoning-attribution-r968-2026-11-13.json).

The [R967 real-provider kit](development/validation/mini-independent-prefix-local-kit-r967-2026-11-13.json)
is prepared with both actual frontier cases, current controls and full review.
Eleven local scope controls pass; early execution returns 75 before SSH while
the parent collection remains pending. No next GPU plan is frozen or admitted.
A [local one-shot controller](development/validation/mini-after-suite-controller-r969-2026-11-13.json)
now waits for that actual collection before invoking the qualified fresh
freeze/live-gate path once; it holds no device waiter/reservation and cannot
automatically retry GPU work. The original suite is not interrupted.
R966 qualifies the additional saved
independent-prefix reviewer:13CPU methods/four synthetic C17 writer cases per
mode pass normally and with ASan/UBSan/default LSan. It recomputes the actual
three independent row comparisons and refuses missing coverage; numerical
differences stay diagnostic. The historical all-row reviewer remains required
alongside it. No original-model independent-state result is available yet.
[Review qualification and scope limits](development/validation/mini-independent-review-r966-2026-11-13.json).
Its [prepared full-review hook](development/validation/mini-independent-review-hook-r966-2026-11-13.json)
passes the original R941all-row review 0and correctly refuses the stronger
independent scope1on those old captures. This closes the offline hook check,
not the missing original-model numerical comparison or fresh GPU admission.

R965 additionally executes the unchanged original Gufo server renderer, distinct
from the earlier embedded-Jinja comparison. Five actual empty-final inputs
match127667prompt bytes/42621IDs, at medium with original history preservation;
all five xhigh negative controls differ. The bound plain-text message projection
uses original ParseRole, not a fabricated prompt. Full HTTP ParseRequest/model
execution is not claimed. The input-rendering mismatch hypothesis is unsupported
in these five cases; numerical state/generation causes remain open.
[Exact original renderer reference](development/validation/mini-original-renderer-input-parity-r965-2026-11-13.json).

The second R959 task passes too:2/19completed, both PASS, without a full-suite
score. OCaml takes30:23.546and retains one format rejection/three terminal waits,
zero empty finals/literal-loop episodes, longest identical full roundtrip1.
The original verifier-related exec takes507.968sof its512.131sphase, not an
automatically inferred GPU delay;4.164sstays unassigned. The successful9.092s
install does not repair/explain the historical timeout.
[Passive task/phase proof](development/validation/mini-native-ocaml-phase-r959-2026-11-13.json).

R964 checks the proposal probability law separately from target-logit parity:
63old R941proposals/verifications,126FP64distribution rows and RNG match the
unchanged original Gufo implementation; all actual verifications accept.
189separate synthetic corrections and63invalid-mass controls exercise rejection
and refusal. No discrepancy is found in these no-DRY saved rows. Current DRY
integration, whole-prefix state and generation quality are still unqualified;
this does not close any stable issue or change the active suite.
[Saved probability-law proof](development/validation/mini-mtp-proposal-law-r964-2026-11-13.json).

R959's first original task passes in55:49.251, while preserving two EMPTY_FINAL
and one INVALID_JSON across34turns. All51commands and two original completion
markers match physical/native replay. R962/R963 run the unchanged original
Gufo HTTP output parser on the same accepted token sequences: all decoded/UTF8
bytes match, and both unmodified answer versions yield identical complete
original Harbor ParseResult dataclasses for34/34turns, including all three
rejections. A strict raw-answer check remains failed because Gufo removes two
leading LF bytes in32answers; the separate semantic check does not repair them.
These failures are already present before the inspected HTTP output boundary.
No generation/numerical cause or full-suite quality result is proven; seven
stable issue IDs remain open. The second unchanged original task was active
at that earlier recorded checkpoint.
[Reference and limits](development/validation/mini-original-http-empty-parity-r962-2026-11-13.json),
[first-task timings and complete boundary](development/validation/mini-r959-first-boundary-r963-2026-11-13.json).

R961 subsequently observes a retired EMPTY_FINAL in native-RoPE R959 too:
963reasoning-only tokens, selected message-end, no prefix reuse or output-limit
hit; physical answer and original parser agree. The4633input IDs/17677bytes
match the original tokenizer/template. This disproves RoPE alone as a complete
repair. R960's independent prefix/state diagnostic is now host-linked with
the real qualified provider; masked loading and five pre-model refusal controls
pass. No original-model oracle result or new GPU admission is claimed, and the
unchanged original suite continues. [Native failing frontier](development/validation/mini-native-empty-frontier-r961-2026-11-12.json),
[qualified host link](development/validation/mini-independent-prefix-host-link-r960-2026-11-12.json).

Admission checkpoint,22:07UTC2026-11-12: R945 is retired incomplete, preserving
7completed receipts(6PASS/1FAIL), the failed full-scope review,1017verified
hashes and clean external resource retirement. Native model metadata already
supports the requested262144context; explicit static YaRN2 unnecessarily changes
17/32frequencies and attention scaling. Fresh original19-task R959 is admitted
with only `--rope-scaling native`, keeping context/output capacity262144,
medium/MTP/DRY/cache/sampling and original harness unchanged. This is a proven
configuration discrepancy, not a causal generation fix or quality promotion.
[Exact diagnosis, retirement and new scope](development/validation/mini-native-rope-r958-r959-2026-11-12.json).
All37988prompt IDs for the four completed empty-final inputs also match the
independently pinned original tokenizer, excluding that input mismatch in those
cases. [Metadata/tokenizer proof](development/validation/mini-original-tokenizer-parity-r957-2026-11-12.json).
Seven issue IDs remain open; TB-A06 alone stays closed. Older checkpoints below
are historical and are not combined into the new scope's results.

The [sanitized checkpoint](development/validation/qwen-mini-anomalies-r913-checkpoint-2026-11-10.json)
binds the private observation, frozen plan and historical sources by SHA256.
At **2026-11-10 12:23:02 UTC**, six of nineteen new R913 tasks have completed:
five PASS and one exception; `cobol-modernization` is active. These are partial
observations, not the final collected inventory or score. The final R913 report
must reconcile these findings with complete task receipts and per-task deltas.

R913 uses the saved original-F32 server, medium, embedded MTP and portable
official ROCm10 on `.157`. Neither MTP nor a kernel/runtime cause is established
by these observations. Original Mini/Harbor, prompts, verifiers and attempt
counts stay unchanged. Runtime/harness fixes are not applied during this scope.
Raw model output, commands and logical request identifiers remain private.

## 2026-11-12 — R945 three tasks; physical/native boundary and original waits

R945 now has three original receipts: first FAIL, OCaml/PyPI PASS, zero exceptions.
The three tasks have one parser rejection, no empty finals/LENGTHs/literal loops,
and longest identical full native roundtrip1. All prior failures stay retained.
The shared audit checks137completed turns across five separately retained R943/
R945 task cases: all52original rejected responses and122commands/10completion
markers match fresh canonical C17 decoding and original native projection rules.
Thirteen Python test methods pass, including mutation/privacy controls. No
production runtime or benchmark change, task-quality or universal transport claim.

The original OCaml verifier consumes605.84s, including one601.70s native exec/0.
Counter snapshots inside its phase prove587.19s without new LIE forward work;
18.65s of boundary gaps remain unqualified. The recording-tool install succeeds
in9.59s; the historical120s timeout is not retroactively fixed. All seven issue
IDs remain open. [Evidence](development/validation/mini-physical-boundary-r948-2026-11-12.json).

## 2026-11-12 — R943 retired; R945 first failure with exact accepted-command transport

R943 is retired incomplete:3completed PASS results,56parser rejections and two
empty finals. Original review/summary failure remains retained. Collection
verifies981hashes; external resource retirement passes. The subsequent R945
full19suite is live with the same model/server/numerics and unchanged benchmark;
only existing standard DRY breakers replace explicit-none. No default promotion.

R945's first task fails reward0/no exception in628.337516s. The original
filter-bypass artifact assertion fails despite zero parser errors, empty finals
or literal loops. All13commands and two completion markers match the physically
decoded answers through the original parser/native rules; all eight reasoning
channels match too. The audit's initial command-only assumption fails1 and is
preserved; its corrected saved-output reader passes0, with15sensitive mutation
controls. This narrows the first failure to task/artifact quality without proving
a numerical cause or a general transport exclusion. The full suite continues;
seven issue IDs stay open. [Evidence and limits](development/validation/mini-dry-r943-retired-r945-live-2026-11-12.json).

An offline C17 screen of existing allowed-length8/16/32retains the same saved
primed-row support change as allowed2, while avoiding penalties on386/735selected
tokens in32actual R943/R945 responses after a complete64-token output window.
Other candidate logits and counterfactual choices at those positions are not
available, so this is not a quality fix or proof that normal distributions stay
unchanged. CPU exit0, no new forward; current R945/defaults stay unchanged.
[Less invasive threshold evidence](development/validation/mini-dry-long-sequence-r947-2026-11-12.json).

## 2026-11-12 — R943 three-task checkpoint (historical)

All three completed original tasks pass. OCaml's 42 native rejections comprise
23 unrecognized JSON objects,14 command-schema errors,3 invalid JSON and2 empty
finals. All 42 match their accepted physical output/reasoning before HTTP; the
full campaign still has no final inventory/retirement qualification. Four CPU
sampling contracts pass normally and sanitized, including the new compact-ID/
DRY/full-target probability-law fixtures. This does not establish model quality.

OCaml setup succeeds this time, with the original recording-tool install 9.16 s.
Its original verifier command takes 628.743008 s of the 632.905769 s phase; counter
samples prove no new LIE forward dispatch over 619.447683 s, leaving 13.458086 s
boundary gaps explicit. Passive Git owner/mode and MTEB exec-timing observers
await those unchanged original tasks. No test, permission or runtime default
is patched; seven items remain open. [Partial original evidence](development/validation/mini-native-progress-r943-2026-11-12.json).

## 2026-11-12 — R943 correction narrowed without benchmark changes

Canonical metadata-only C17 reconstruction proves all nine first-task malformed
answers/reasoning already exist in accepted physical-token bytes. The HTTP
boundary does not introduce them. Existing standard DRY syntax breakers preserve
the saved-row anti-loop support change while avoiding110selected syntax-token
penalties,37within rejected replies. No logits at those syntax failures were
saved, so counterfactual selection and quality remain unproven. R945 is a local
CPU-checked full19draft restoring those standard breakers, not a new default or
admitted scope. R943 continues: second-task native audit17:36:11records22parser
rejections/one empty final; later17:41:24core telemetry records two reasoning-only
STOPs. No task2verdict or general loop/JSON fix is claimed. Automatic review
rejected early keeper interruption; no signal/watch/workaround was executed.
[Evidence and correction limits](development/validation/mini-dry-standard-breakers-r942-2026-11-12.json).

## 2026-11-12 — R943 partial observation, not issue closure

The first original task passes in872.158470s; zero literal loop episodes,
empty finals and reasoning LENGTHs are recorded. Native parser replay still
finds nine distinct nonempty NO_JSON_OBJECT rejections. The candidate records more formatting rejections than R927 (nine versus one),
despite this shorter task duration. Different sampled trajectories prevent
attribution to DRY alone. No promotion is made.
The original OCaml recording-tool installation succeeds in9.159682222s/exit0
in the next task; its verdict and the earlier timeout's cause remain pending.
[Bound observations and limits](development/validation/mini-dry-qualified-r943-first-task-2026-11-12.json).
Seven issue IDs remain open; no historical failure is overwritten.

## Stable issue register (updated 2026-11-21)

**Five closed / three open.** R1094 is fully collected:19 original attempts,
16PASS/three genuineFAIL/zero exceptions,2419verified hashes. R1100 reconciles
all606early native files and the three exact prepared frontiers to final data.
R1110/R1115 are retired numerical diagnostics, not new Mini task attempts.
The table is the current actionable checklist; dated observations elsewhere
remain historical and must not reset completed gates to pending.

R1197–R1214 narrow the numerical work in A01/A02/A08. First-block GDN output,
HC combine/normalization, FFN HC, router/shared and routed IQ2/Q2 arithmetic,
selection/normalization and MoE combination now have fixed-input FP64 controls.
Actual input bindings and compaction/tile maps agree. The next work is a
causally isolated comparison at a retained failed generation prefix, after
auditing existing full-prefix variants. Local representation errors are not
demonstrated generation causes. This adds no issue closure or task attempt,
does not qualify later layers and must not reset completed gates to pending.

R1222 limits every use below of the R1172 F32 whole-prefix divergence: the exact
unmodified reference is not bit-repeatable for this input. Its historical row
is retained evidence, not a deterministic oracle. Before using internal paired
distances for A01/A02/A08 attribution, locate a source-supported repeatability
defect or deterministic path. Do not count this methodological finding as an
original Mini anomaly closure or change a failed reward.

| Stable issue | Current status | Remaining work |
| --- | --- | --- |
| TB-A01 | **Open.** Final high R1118 retains 49 parser rejections among 546 saved native replies; medium retains 32 among 401. Both pass 16/19 on identical task checksums. High changes which tasks pass and spends 61934.888 s versus medium 21528.157 s in distinct stochastic trajectories; it is not promoted. R1174 joins all 49 original high rejections to exact physical answer/reasoning bytes and final inventory. Every rejection finishes naturally; no byte/channel corruption or output-limit termination is observed. | Original collection and the actual R1165 cold/RAM first-target comparison are complete. The retained OCaml cold/partial/exact rows agree bit for bit. R1167 now finds bit-identical matched-prefix state after eight generated tokens and nine first-verification rows, with accepted chains up to two. R1169reproduces the actual original Cython zero-token row exactly across cold/partial/exact RAM; R1172compares it with the independent backend and exposes substantial precision-sensitive row differences. R1177/R1179 also qualify the retained actual later accepted verifier rows against causal AR. R1214 completes the observed first-block routed interval, including exact slot/tile maps, top-ten selection and packing, and independent IQ2/Q2/combine comparisons. R1244 verifies delivery of all 81 corrections and binds the two turn-52 contexts where the same 30-token suffix preceded different outcomes. R1245 isolates a newline penalty that makes stop certain at the reproduced final prefix. R1246 completed the first two original length-11 trials with two rewards and zero parser rejections in 16 replies. Test transfer to other failure cases before drawing a suite-wide conclusion. Later layers and other original terminal states remain unqualified. Preserve all original diagnostic/reviewer failures. No blind cap, EOS mask, output repair or high-profile promotion. |
| TB-A02 | **Open.** Final high has 15 EMPTY_FINAL rejections: 14 exactly zero answer bytes and one whitespace-only. The actual Cython zero-token reply stops on its ordinary first target with raw terminal rank 3/probability 0.10552, filtered 0.11968; the retained regex stop after 646 thought tokens has raw stop probability 0.9998875/filtered 1. Independent fixed-row sampling agrees, not proof of the preceding neural/cache state. | R1165/R1167/R1169 now complete the bounded OCaml first-row, matched-prefix and Cython31K comparisons. The actual original Cython empty row equals cold/restored rows, and both saved choices independently replay with only entropy differing. No cache/state/sampler discrepancy is found in this subcase. R1172completes that independent GPU/runtime comparison: the retained old baseline is bit-identical before Cython auto/F32. EOS raw probability becomes0.000226488/0.461687 versus LIE0.105520; centered full-row RMS against LIE is1.711624/1.151158. Both independent rows draw non-stop under original entropy, while F32 raises filtered EOS mass to0.487197. R1243 then finds opposite stop choices in two unmodified F32 reference processes with the same original draw. The earlier single reference row cannot establish which kernel caused the stop. R1173reconciles current archives with the earlier accurate native HC fixed-input control; do not repeat it to match lower-precision reference auto. R1179also reproduces the actual regex EMPTY_FINAL later accepted verifier row exactly through causal AR, with EOSraw0.999887538. Next investigate the remaining generation/termination causes and demonstrable numerical-contract defects; do not repeat these unchanged cache/sampler/actual-verifier controls. The original selected source cap failed at 4194304 callbacks and must not be relabeled complete. No EOS mask, invented original entropy or harness edit. |
| TB-A03 | **Closed for the original installer on the two affected images using the prepared cache.** Both cold controls hit 120 s. Four prepared native setups finished in 5.65–7.55 s and started recording. | Preserve the original setup failures. Use per-trial, image-bound mounts for this infrastructure configuration and record preparation time. The original OCaml subcommand and historical network speeds remain unknown. [Six receipts](development/validation/mini-recording-native-cache-r1300-2026-11-21.json). |
| TB-A04 | **Open generated-application correctness and command-lifetime cause.** High fails headless (agent 10800.013 s timeout in tmux/Docker sending; verifier 900.087 s with seven passing assertions but no reward), ELF (output differs from reference) and MTEB (`test_data_matches`). Final high score remains 16/19. High Mailman/OpenSSL pass; the retained OpenSSL script has no direct cryptography import, unlike the failed medium program. Different generated programs do not establish a LIE correction. | Keep all failed rewards. R1190reconciles the headless74/73count gap with exact physical replies and deferred native step recording; it does not establish the blocked command/pipe cause. Headless final generated source was deleted before capture. R1239 reconstructs the offered source and identifies premature `_closed` state, skipped termination and unbounded `waitpid`; an isolated owned-child witness confirms the mechanism. Matching line anchors support the source lineage, but do not prove final disk identity or child survival. The exact 879.219 s after pytest remains unattributed. Actual MTEB process census stops at task transition without inspecting another container. In R1246 the original headless cancellation check passed with six other checks. Baseline and candidate headless responses first diverged before either target repetition policy applied a deduction. The original failure remains recorded. R1247 passed both the original Mailman delivery and OpenSSL Python checks at medium, using different generated configurations and programs. R1251 attributes the high MTEB mismatch to the selected query role and identifies the address bias behind the high ELF coverage failure in a separate host build. The historical headless command-lifetime question remains open. |
| TB-A05 | **Closed for phase attribution and measured external limits.** R1011 pairs all120observed execs;471.069112s of original verifier-script execution lies within475.266903s native verifier phase. Final task clocks separately retain setup, agent and verifier work. | Preserve the historical installer gap under A03 and genuine failed rewards. Do not count verifier execution as generation latency or imply an environment fix. |
| TB-A06 | **Closed for telemetry/lifecycle.** R918 focused core tests and all three full HTTP fixtures pass normally and with ASan/UBSan/defaultLSan. Final R1094records zero backend failed/cancel/output-validation events. | Keep historical warnings visible. This qualification does not establish model-generation loop freedom. |
| TB-A07 | **Closed for diagnostic/native classification and inspected framing.** R1002reconciles519historical turns/40rejections/2889hashes; R1007has ten regression tests. Current146nginx/headless turns, eight OpenSSL turns and20MTEBturns have matching inspected physical/native boundaries. Final source/hash reconciliation is complete. | Retain malformed generated content under A01/A02. Boundary agreement is scoped to inspected records and is not universal numerical accuracy, command success or permission to patch the benchmark. |
| TB-A08 | **Closed for the recorded command and feedback cycles.** The selected medium profile produced six identical empty polls while the Git installation was running. Every intervening terminal observation reached the next LIE request. | Use the offline trajectory reader for future runs. Repetition with altered commands or semantic equivalence requires separate inspection. [Evidence](development/validation/mini-native-command-and-poll-cycles-2026-11-19.json). |

[Final original suite and native audit](development/validation/mini-dry-length8-full-original-result-r1094-2026-11-15.json) ·
[Cold frontiers and initial MTP boundary](development/validation/mini-headless-fresh-reference-r1110-2026-11-15.json) ·
[Qualified precision controls and retained failures](development/validation/mini-reference-blas-control-r1112-r1115-2026-11-15.json).

### Historical R913/R914 checkpoint (2026-11-13)

R913 completed17PASS, one reward-zero native verifier failure and one setup
exception, with19original receipts/790hashes verified. Its
[complete report](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-MEDIUM-CORE19-ROCM10-R913.md)
and [R914 repair/classification record](development/validation/mini-anomaly-repair-r914-2026-11-11.json)
remain historical. They do not replace the current final R1094or R1115 status.

R914 changes only loop-lifetime observation and its projection. It does not
change generation, initial credits, MTP width, numerical kernels, prompt policy,
reasoning budget or Mini/Harbor. Five focused CTests pass normally and under
ASan/UBSan/LeakSanitizer; direct JSON-projection tests also pass in both modes.
The full HTTP server smoke has not run: this host lacks its YAML development
dependency and `.157` currently refuses routing. No dependency installation,
host restart, GPU job or automatic task retry is added. The original setup
exception and verifier failure are not relabeled as fixed.

### R915: generation boundary narrowed, not repaired by changing the parser

The [complete read-only audit](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-MEDIUM-ANOMALY-AUDIT-R915.md)
binds all19native receipts/configs,18primary trajectories and original scalar
snapshots. The same-version official parser rejects four recorded raw replies,
all empty final content with nonempty reasoning (break-filter twice, fix-git
once, MTEB once). The verified server log records known selected terminal
tokens, no close marker, no pending close bytes and no stop-string match in
all four. TB-A02 therefore concerns generation/accepted state before parsing,
with numerical/MTP/cache causality still open.

The236accepted primary turns contain normalized analysis/plan prose, not raw
JSON. They must not be counted as JSON errors or replayed as exact HTTP bodies
(TB-A07). The original entrypoint source pin matches the official wheel; its
companion parser's original-host hash is an explicitly retained provenance gap.
Seven additional reasoning LENGTHs each reach16384tokens. Original recursive
recovery explains247completed core calls versus240recorded primary agent
steps, with the per-task gaps matching LENGTH counts. Full truncated-response
replay is not claimed. Headless's13identical roundtrips are empty30s terminal
waits, a separate waiting-policy observation rather than proven GPU or semantic
loop failure (TB-A08). All issue IDs remain open; no harness patch or new task.

**Historical availability blocker, third goal-turn observation before the owner reboot:** escalated SSH still
exits255/No route to host. The host has a direct /24 route to `.157`, but its
target ARP entry is unresolved; this does not establish power state or remote
ownership. The remaining original-model/environment verification is blocked
until reachability is restored or the address corrected. CPU fixes/audits are
retained; no synthetic substitute closes the original-weight quality gates.
At that earlier checkpoint the next-capture draft remained local, unfrozen
and unadmitted, with all eight issues and the full objective incomplete.

### R918: host restored; TB-A06 HTTP qualification complete

The owner reboot restored SSH with a new verified boot. Persistent model
identity and the exact saved R913 server hash match. The old availability
observations above remain historical. A boot-started ComfyUI service holds KFD;
it has not been stopped and no new LIE GPU workload is admitted or staged.

R918 closes TB-A06's observation contract: coherent current C17 source builds
pass `openai-generation-state-http`, `token-loop-stop-http` and
`openai-generation-state-mtp-http`, then all three pass under ASan/UBSan with
LeakSanitizer left enabled. These CPU fixtures exercise retired versus live
loop projection, cumulative history, cancellation, subsequent requests, HTTP
framing and request-witness completeness. No provider/model runs; no GPU
libraries link into the fixtures. Peak CPU61.25C, all19collected hashes verify.
The [validation](development/validation/mini-http-lifecycle-r918-2026-11-11.json)
retains the initial missing-pristine-source configuration failure and subsequent
clean runs. Generation-loop/answerless-stop causes remain open in TB-A01/A02.
Seven items remain open; the overall goal is incomplete. A fresh original
break-filter capture wrapper is only locally prepared and CPU-checked, not
frozen/admitted. No original Mini/Harbor/parser/verifier modifications.

### R917: one original-task capture admitted after explicit service handover

The owner authorizes stopping only boot-started ComfyUI, without disabling it.
Fresh idle checks pass and the diagnostic is admitted22:01:31UTC under
[plan080e5dee](development/validation/qwen-mini-request-capture-r917-start-2026-11-11.json).
One original break-filter task uses the exact saved R913 binary/generation
settings and original Mini/Harbor/verifier. Existing private request capture
now preserves actual HTTP input and physical prompt/output IDs. The first live
check finds six requests and five completed, private, retired captures; the
task remains active with no verdict. No invented reconstruction of R913's
missing raw history, speed/quality promotion or benchmark patch is claimed.
This capture precedes matched-input diagnosis for TB-A01/A02; seven items
remain open. Automatic bounded collection/review/owned retirement/release
remains in place, with remoteCPU100C and the owner's standing waived locks.

### R919: completed R917 capture and source-default comparison

R917 is released and locally collected: original break-filter PASS4125.030831s
(68:45), no native exception,444verified hashes. Operational/independent review
and external retirement pass. All33request captures are complete/private:
4admission probes plus29scored requests. The original parser records6rejects,
5empty finals and1nonempty invalid JSON. Nine LENGTH recoveries account for
20primary steps versus29core completions. Replaying the canonical C17 exact
period detector reproduces8responses/9episodes, preserving historical warnings.
The [audit](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-CAPTURE-DIAGNOSIS-R919.md)
retains source/receipt/capture hashes without raw text, token or logical IDs.

The first anomalous captured input is2100tokens, with zero reported prefix
reuse. The original HTTP requests omit numeric sampling/output controls. LIE's
composition uses greedy and an explicit16K limit; verified pinned Gufo source
instead defaults to EOS/context and Qwen thinking temperature1/top-k20/top-p0.95.
Actual published Gufo-run sampling/cap are unknown. This establishes a real
serving-default difference and the nine16K boundaries, not an MTP/kernel cause.
R920 separately replays two captured inputs in AR and MTP, with all generation
settings retained; no benchmark patch, new native score or default promotion.
Seven items remain open and the goal is incomplete.

### R920: first reasoning truncation reproduced identically in AR and MTP

Four matched requests complete with63verified hashes and external retirement
pass. Both modes receive the same875-token warmup and2100-token target, with
identical physical prompt IDs and zero prefix reuse. Each target emits16384
reasoning-only tokens and LENGTH; every accepted ID equals the other mode and
the original R917 capture. The canonical detector finds no qualifying exact
period in this target: long reasoning/cap truncation must not be conflated
with the other repeated-output responses. This episode requires neither MTP
nor a prefix-cache hit. Other EOS/JSON causes and the overall goal remain open.
[Validation](development/validation/mini-ar-mtp-matched-r920-2026-11-12.json).
R921 separately varies only the cap or only the source-pinned sampling preset;
it does not alter native Mini/Harbor, numerical kernels or production defaults.

### R921/R922: more output space does not repair the first request

R921 retains its actual workload/reviewer failure after the frozen1800s HTTP
timeout. The interrupted2100-token target observes95,495reasoning-only tokens;
its physical capture is explicitly incomplete/nonretired. Only warmup completes;
the four preset requests do not execute.46collected hashes and external owned
retirement pass. Raising the output cap alone is not a demonstrated fix.
[Terminal receipt](development/validation/mini-generation-policy-r921-terminal-2026-11-12.json).

R922's CPU-only canonical vocabulary/UTF-8/reasoning reconstruction checks all
33R917captures. The one nonempty malformed JSON is byte-identical to the native
parser input; all five empty finals match both original reasoning and absent
answer. A known R920 HTTP reply independently validates both decoded channels.
This narrows TB-A02/A07 before HTTP serialization without proving their numerical
or sampling cause. Only11,025,350catalog bytes are read, no tensor payload/GPU.
[Validation](development/validation/mini-physical-text-audit-r922-2026-11-12.json).

R923 separates the two still-unattempted, predeclared sampling seeds into a
fresh exact-input scope after verified retirement. It leaves the16K cap,
medium/MTP/kernel paths and original benchmark unchanged. No preset/default
promotion or original-task qualification is claimed; all seven items stay open.

### R923/R924: missing numeric defaults isolated; original-task gate remains

Both predeclared sampling seeds produce a natural final answer for the exact
2100-token target:5829/10221tokens in148.062428/263.883045s. All four replies
pass the original parser without warnings or canonical exact-repeat episodes;
65hashes and external retirement pass. The saved server, kernels, MTP and16K cap
are unchanged. This controls the numeric sampling difference for this request;
it does not prove every model response or original task repaired.
[All observations](development/validation/mini-preset-matched-r923-result-2026-11-12.json).

R924 adds numeric server defaults resolved once by shared C17 core admission.
Explicit values, including zero, win; direct core/bench clients stay explicit.
Generic defaults remain greedy. Eight normal/eight ASan/UBSan/LSan core/parser/
HTTP fixtures and19CLI boundary checks pass, without model/GPU execution.
[Validation](development/validation/shared-sampling-defaults-r924-2026-11-12.json).
The source correction still needs a coherent original-weight server relink and
original Mini task qualification before a quality/default promotion. No original
task/parser/verifier patch, fabricated answer or removal of old failures.

### R927: original-task qualification active, no verdict yet

The coherent Release server includes all37current C17 HTTP units and43core
units, with192unchanged saved dependencies/numerical archives. No numerical
object is rebuilt. One original break-filter task is admitted13:25:35UTC with
the configured thinking sampling preset; medium/MTP/16K cap/cache geometry and
Mini/Harbor/parser/verifier remain unchanged. Two live recorded native steps
have no parser rejection; no backend failure/empty stop/repeat episode is
observed at the initial checkpoint. These partial observations close no issue.
[Frozen scope](development/validation/mini-sampling-qualified-r927-start-2026-11-12.json).
Prior R926 stopped locally before SSH because of an observer CLI bound; no
model/task ran under that plan. Its failure and the earlier relink failure
remain retained. No new task score, production-default promotion or future grant.

## Stable checklist (five closed, three open)

P1 means investigate first after collection; P2 is a separate investigation,
without changing native rewards or hiding warnings. These are investigation
priorities, not confirmed product-defect severities.

- [ ] **TB-A01 — P1: excessive reasoning and within-response repetition.**
  **R1133:** regex PASS retains four original parser rejections. Reply2 is
  already malformed with zero cached/live tokens; seven physical boundaries
  and original-template inputs match. Among the first eight tasks, high has
  nine rejections/147replies versus medium one/89. Different trajectories and
  partial task coverage do not establish causal policy or kernel quality.
  [Cold malformed reply and completed eighth-task audit](development/validation/mini-high-regex-completed-r1133-2026-11-15.json).
  **R1131:** high COBOL passes but generates213767reasoning tokens over52replies
  and has three actual parser rejections; medium passed with5577reasoning
  tokens/12replies and no rejection. Six prompt/template and response-boundary
  matches exclude observed framing loss for those calls. High is not promoted;
  different trajectories do not establish an isolated kernel regression.
  [Completed-task evidence](development/validation/mini-high-cobol-completed-r1131-2026-11-15.json).
  R1039 reconstructs both DRY profiles on 54 saved outputs: 71 thinking and
  246 answer positions have different chosen-token deductions. This rules out
  describing the no-quote candidate as thinking-only; neural logits, alternative
  choices and selection causality are absent. The candidate stays unpromoted.
  **R1036 first original task:** no literal-token episode in9turns/7644reasoning
  tokens;taskPASSin7:41. This is the first partial quality observation of R1035,
  not a full-suite or causal repair. The missing-`plan` rejection is retained.
  **R1034 natural continuation:** the no-quote candidate reduces fragment
  occurrences26->10and longest identical run10->3at the same41-token count.
  Initial logits match and the first14tokens agree.32cycles emit122/41tokens;
  no throughput or task-quality inference. Qualify the retained candidate on
  original tasks before promotion;keep the historical suite and failed tasks.
  **R1032 candidate:** removing only the quote sequence breaker makes DRY
  penalize the observed repeated fragment on fixed saved logits. The history
  extensions are artificial;natural generation and task quality are unqualified.
  No default change or promotion follows. See the R1032 checkpoint above.
  R913 `break-filter-js-from-html` passes in **3031.914219 s (50:32)** with
  **92,202 reasoning tokens**. The checkpoint has 24 reasoning-repeat episodes
  across two requests, zero answer-repeat episodes and zero detector stops.
  Counts are cumulative and cannot all be assigned to the first task. Exact
  token repetition is a symptom, not proof of a semantic loop; wall time also
  includes tools and verifier work. **Completed investigation:** R923's
  same-input numeric-preset comparison recovers natural final answers where
  greedy fails; R924 implements omitted-control inheritance in shared C17.
  R927 original PASS reduces exact-repeat episodes9->0 and reasoning tokens
  178165->83066, but still hits three16Klimits. R931 is now retired incomplete:
  its physical capture reaches257116reasoning tokens, with a four-token period
  extending from output5466to the actual context remainder. Corrected sampling
  and output bounds alone are therefore insufficient.
  **R935 scheduling proof:** the CPU core clips the next dispatch7vs8after a
  short first burst. This is allowed by the flow contract; the GPU provider
  still owes correctness for clipped widths. Two-burst credit is a diagnostic
  candidate, not an established model repair. R941 subsequently compares all63
  observed verification rows with their causal AR oracles through reached width7;
  all match. This does not independently validate every earlier cache/commit state.
  The [optional independent-prefix/first-forward diagnostic](development/validation/mini-mtp-restore-forward-r952-2026-11-12.json)
  now reconstructs the emitted warmup prefix on a fresh singleton sequence,
  without restoring that common state, and compares an actual forward after a
  confirmed seed with the restored-state path. Its19synthetic contracts pass
  normally and sanitized, including natural termination without forcing a seed;
  no original-weight use or prefix-state defect is yet established.
  [R954 diagnostic-control contracts](development/validation/mini-frontier-penalty-controls-r954-2026-11-12.json)
  add shared C17 penalty parsing so later numerical comparisons can retain the
  actual opt-in DRY settings. All28normal/sanitized synthetic cases pass; a bound
  empty-final prefix is prepared privately, with no real-provider run/admission.
  R960 subsequently host-links this exact current C17 diagnostic with the
  qualified numerical/provider archives unchanged,55pinned loader dependencies
  and five pre-model refusal controls. This closes the missing binary preparation,
  not original-model prefix-state qualification; fresh post-suite admission and
  the actual numerical comparison remain required.
  R966's additional reader now recomputes the independent comparisons instead of
  relying on the historical all-row reviewer for this newer method. Thirteen
  CPU methods and four synthetic writer cases per mode pass normally/sanitized;
  the real-provider window still needs fresh binding and actual execution.
  R967 now prepares both actual native-profile cases and that full review hook,
  reusing 19 qualified lifecycle functions. Eleven local scope checks pass;
  actual early execution returns 75 before SSH while parent collection is
  pending. No additional GPU scope is admitted. R968 separately rehashes all
  34 completed first-task reasoning channels (312,361 bytes) and finds no exact
  repeat with byte periods 1..4,096, span at least 4,096 bytes and four whole
  repetitions. Six synthetic controls pass. Byte periods are not runtime token
  periods; semantic loops and uninspected responses remain open. The active
  regex observation attributes about 95% of its runner interval to core decode,
  without claiming a GPU-kernel profile or a completed task duration.
  R943 is retired after three PASS results with56parser rejections/two empty
  finals. Its full-scope operational review remains failed. R945's first three
  completed tasks have no literal loop or empty final, but the first artifact
  check fails; existing DRY configuration is not promoted.
  R958 proves that R945 unnecessarily selected static YaRN2 at metadata-native
  capacity262144; its7completed receipts remain preserved after owned retirement.
  R992 records a new exact failure in the active R959 Cython task: one retired
  response has an8138-token repeated punctuation suffix in the answer channel.
  Canonical decoding matches the native rejected reply; core STOP occurs before
  output exhaustion, with no forced thinking tokens. The report-only detector
  records the episode without truncation. The token is a quote-containing
  default DRY breaker. Original and C17 algorithms both leave its scalar score
  unpenalized at four actual recorded-history positions; removing breakers in
  that offline scalar control changes both identically. This identifies a policy
  coverage limit, not an executed alternative generation or different DRY math.
  Actual logits/RNG/runtime history and the task result remain unqualified.
  [Retired repetition and exact limits](development/validation/mini-observed-repetition-breaker-r992-2026-11-13.json).
  R993 subsequently joins three such rejected responses:8138/1678/2296copies
  of the same exempt token. This is repeated exposure of the policy limitation,
  not a different DRY algorithm or an executed repair.
  R994's completed Cython PASS preserves all three runs and independently
  reconstructs all88physical/native boundaries, with39673reasoning tokens and
  15original rejections. The partial source hashes match the completed trace;
  the PASS does not repair the repetition or establish a numerical cause.
  R997 preserves the exact58275-token pre-repetition frontier privately, bound
  to the original prompt/output/witness and completed R994 audit. It is not a
  replay/admission or the original RNG/cache state; the existing short-prefix
  comparison is unchanged and cannot alone qualify this longer failure.
  R998 now checks both underlying long requests against the original embedded
  template and original tokenizer: every byte/physical prompt ID matches across
  125/139messages. This bounds input serialization for these actual cases; it
  does not explain the repeated token's probability or cached/numerical state.
  **Next:** R959's full19-task reconciliation and R1024/R1026/R1029/R1031
  support/operand/precision comparisons are complete. They do not justify
  replacing LIE HC-down to match a lower-precision reference. R1034 qualifies
  the bounded no-quote DRY coverage hypothesis;R1035 now tests that candidate
  on all19original tasks. Compare repeated fragments,reasoning,task outcomes
  and wall times before promotion. Keep original HTTP/cache/MTP/entropy gaps
  explicit;do not repeat completed observations as a pending implementation.
  CPU-only R947 shows
  less invasive existing thresholds on saved evidence, not a new admitted scope
  or a proven quality fix. Do not repeat the retired R931 capture or treat its
  absent task receipts as a pending full suite. Neither total reasoning nor a
  task PASS alone proves a semantic-loop repair.
  **Close when:** the trigger is classified, any applicable LIE fix has focused
  regression coverage, and a separately authorized original-task run records
  both task outcome and repeat/reasoning/time counters. Do not close on PASS
  alone or silently impose a thinking budget.

- [ ] **TB-A02 — P1: reasoning-only completions without a final answer.**
  **R1133:** regex reply10 is physically empty after only646reasoning tokens,
  natural STOP/budget0/forced0. This remains open beyond any long-thinking-cap
  hypothesis. Seven physical/native and original-template matches pass; actual
  neural/terminal cause is not replayed. Prioritize the unstarted bounded full-
  first-target cold/RAM control with the current server, not the superseded
  FNV-candidate draft; no original retry, new code or admission follows here.
  [Brief empty final and refined input preparation](development/validation/mini-high-regex-completed-r1133-2026-11-15.json).
  **R1132:** fourteen retired requests have aligned RAM frontiers and remaining
  prefill. The actual typed KVC route differs from native snapshot restore;
  its residual-validity metadata is not encoded, but explicit hidden input
  does not read the old flag. HOST admission controls do not prove a reached
  numerical defect or justify a format rewrite. Prioritize the prepared
  same-HTTP cold/RAM first-target control after original release: it avoids
  confusing cache differences with subsequent sampled/MTP-versus-singleton
  scheduling. Reuse the existing candidate, preserve source/final-I/O gates;
  FNV agreement alone is not raw-row equality or task-quality qualification.
  [Actual source route and prepared bounded inputs](development/validation/mini-original-cache-state-audit-r1132-2026-11-15.json).
  **R1131:** high COBOL reply44 physically contains9385reasoning tokens and
  zero answer bytes. Natural STOP, numeric reasoning budget0, forced-token0;
  the80679-token physical prompt matches the original template. The original
  parser's EMPTY_FINAL agrees with native and decoded physical output. No
  transport loss or numeric cap is observed; actual terminal/neural cause and
  final source inventory remain unqualified. Task PASS does not close A02.
  [Exact boundary and source bindings](development/validation/mini-high-cobol-completed-r1131-2026-11-15.json).
  **R1087:** the selected diagnostic passes 16 actual derived calls over the
  same32707-token input, cold/exact RAM repeat and AR/MTP. Outputs/terminal
  metadata and selected/full raw sampler state agree; actual MTP drafts and
  mapped math libraries are checked. All200hashes/six traces and identical
  local review verify. Initial external port failure stays false; a separate
  unchanged checker later passes. This closes the diagnostic nonintrusion
  prerequisite, not TB-A02. Actual original-task terminal capture, physical
  association and effective-history/conditional-law review still remain.
  [Original-weight observer qualification](development/validation/mini-selected-sampling-original-result-r1087-2026-11-14.json).
  **R1081/R1085:** both selected tasks PASS in 16m18s/33m39s, but the 43-turn
  closed physical/native audit retains 16 parser rejections in scheduler, three
  of them real empty end-of-turn STOPs. These new three have RAM-prefix hits,
  unlike the three older R1069 empty stops. They are not context/reasoning caps
  or transport loss; actual terminal rows/RNG remain uncaptured. Do not generalize
  the older no-cache finding to these cases or claim whole live-state equivalence
  from R1079's bounded qualification. Break-filter's 11 turns have no parser errors.
  [Final task result](development/validation/mini-qualified-cache-original-result-r1081-2026-11-14.json) ·
  [Closed original audit](development/validation/mini-qualified-cache-completed-native-audit-r1085-2026-11-14.json).
  **R1082:** all three R1069 empty finals are real end-of-turn STOPs with no
  RAM/resident cache hits, no requested stop string, no thinking/forced-token
  limit, and more than 240K remaining context tokens. Physical/native boundaries
  agree. This excludes those concrete cache/cap/transport explanations for these
  cases, without proving the remaining sampler/neural cause. Actual terminal
  logits/RNG were not captured; private physical frontiers alone cannot replay
  the original entropy or KV state. **Next bounded block:** opt-in selected-token
  diagnostic capture preserving raw rows/history/RNG and explicit partial-stream
  coverage; default generation, full-trace strictness and original harness stay
  unchanged. **R1084 implements and HOST-qualifies that diagnostic**: four normal
  and four native sanitizer CTests, 16 unchanged full-wire files, selected/full
  rows/RNG equality, explicit partial completion and real failure exits. It is
  opt-in and creates no overlapping GPU scope. R1086 completes coherent HOST
  real-provider linkage with unchanged numerical archives and matching ELF
  interfaces. Target-side preflight, bounded model equivalence/capture and actual terminal-witness binding remain;
  this instrumentation does not close TB-A02 or repair generation.
  [Selected capture HOST evidence](development/validation/mini-selected-sampling-capture-host-r1084-2026-11-14.json).
  [Exact retired classification](development/validation/mini-length4-empty-stops-r1082-2026-11-14.json).
  R1039 observes two new global thinking-only stops while regex-log is active;
  all seven completed-task deltas are zero. The active task's physical/native
  packet must complete before classifying these replies. The first 54 audited
  turns remain empty-free; this partial coverage does not close TB-A02.
  R1037adds21completed OCaml physical/native turns with no empty final.
  This keeps the candidate's first30audited turns empty-free,but does not
  resolve the15historical empty finals or complete the19task qualification.
  R1036finds no empty final among all nine physical/native turns of R1035's
  first task,versus two in its completed baseline. EOS,thinking and output
  bounds are unchanged. One independent attempt does not explain the15prior
  empty finals or qualify a universal fix;continue the same suite unchanged.
  R999 adds two completed extract-elf cases:6996/771reasoning tokens with coreSTOP,
  zero forced thinking and output counts below253378/250761limits. Both terminals
  equal the declared original GGUF EOS, using an independent raw metadata read.
  These are not proof of a correct probability or semantic completion. Cached
  prefixes4096/8192are observed, without proving causality. Full physical/native
  boundaries match; the first16completed tasks retain14empty finals.
  [Exact completed records and exclusions](development/validation/mini-extract-completed-boundary-r999-2026-11-13.json).
  R994 now completes the Cython boundary replay: all88physical/native turns,
  including the three reasoning-only empty STOPs below, match the unchanged
  original parser/agent. Original taskPASS does not close the generation issue.
  The first15completed tasks retain12empty finals in total.
  R997 also preserves the exact71802-token frontier immediately before the first
  Cython emptySTOP, including all141accepted reasoning tokens but no terminal ID.
  A later numerical method must retain that actual long input and bind controls/
  resources explicitly; no new window or quality replay is admitted by retaining
  it. [Original long input preservation](development/validation/mini-long-failure-inputs-r997-2026-11-13.json).
  R998 confirms that its71661-token prepared prompt, and the56904-token prompt
  preceding the first repetition, match original template bytes and independently
  encoded tokenizer IDs exactly. The unchanged independent metadata reader also
  verifies the embedded template bytes. This extends input coverage beyond the
  four earlier<=14640-token cases, without excluding an actual numerical/cache/
  sampling cause. [Long original-input parity](development/validation/mini-long-template-tokenizer-r998-2026-11-13.json).
  R993's partial Cython observation adds three consecutive empty native replies
  with141/235/98reasoning tokens. Each retired witness reports coreSTOP before
  the output limit and zero forced thinking. The three native empty/error
  projections are identical but physical output hashes differ; no identical
  reasoning or causal link to the preceding quoted-token repetition is proven.
  Full completed-task physical decoding and the independent-state comparison
  remain required. [Partial retired/native counts](development/validation/mini-active-cython-recovery-r993-2026-11-13.json).
  The historical partial R913 checkpoint records two LENGTH-in-reasoning
  increments and three reasoning-only STOPs; complete R915 reconciliation is
  **seven reasoning LENGTHs and four natural empty STOPs**. These are distinct
  finish classes; completion counters can overlap and must not be added as new
  responses. R908 also retained four
  empty-open increments and six LENGTH-in-reasoning increments despite 18 PASS.
  **Completed investigation:** R922 binds physical output/reasoning bytes to
  original parser inputs before HTTP serialization. R927 retains one natural
  empty STOP and three reasoning LENGTHs; each LENGTH recovery loses its prior
  reasoning and adds an empty assistant plus user recovery. The remaining
  empty STOP follows those recoveries, with a4096-token prefix hit; R917 also
  has three cold-cache empty STOPs, so cache reuse is not a universal cause.
  R931's larger bound still reaches its actual remainder and does not complete
  an original task. R943's completed subset retains two natural empty finals;
  R945's first three completed tasks have none. A later
  [19:42UTC partial Cobol observation](development/validation/mini-r945-cobol-empty-partial-2026-11-12.json)
  records one empty rejected final while its task verdict remains pending.
  A [later completed fix-git reconstruction](development/validation/mini-r945-fix-git-empty-r951-2026-11-12.json)
  proves selected target EOS after240reasoning-only tokens with no KV reuse,
  output-limit boundary or forced close. Its PASS does not erase this anomaly.
  [Original-metadata terminal classification](development/validation/mini-r945-terminal-role-r953-2026-11-12.json)
  identifies message-end in all eight completed fix-git calls, including that
  empty final. It is not a reasoning-close token misclassified as EOS, or a
  document-end token. Why the target selected message-end remains unresolved;
  this observation does not validate its probability or prior numerical state.
  The same record retains a20:03UTC Cobol partial snapshot with three empty
  finals; physical reconstruction of those new partial cases is not yet claimed.
  The subsequent [completed Cobol audit](development/validation/mini-r945-cobol-boundary-r955-2026-11-12.json)
  now reconciles all49physical/native turns, including6rejections and all three
  empty finals. Its original PASS takes68:10. The empty replies select message-end
  after35/9074/359reasoning-only tokens, all without KV reuse, output-limit hit or
  forced reasoning close. This completes that partial-case reconstruction but
  does not explain the numerical/generation cause or close TB-A02.
  [R956 original-template parity](development/validation/mini-original-template-parity-r956-2026-11-12.json)
  compares the actual four completed empty-final requests against the admitted
  GGUF's embedded Jinja template with the explicitly selected medium/thinking-on
  defaults. All2525/7765/13058/14640-token physical prompts match exact reference
  bytes. This rules out a template-byte divergence in those inputs, not every
  frontend/history or numerical-state cause. No prompts are repaired or fed back
  to the benchmark; the35-token failing prefix is only prepared privately.
  Physical reconstruction places
  the known rejected/empty replies before HTTP, without blaming cache universally.
  R957 additionally matches all37988physical input IDs with the original
  tokenizer across these four cases; the input-byte match is not mistaken for
  tokenizer equivalence without this independent check. R958's static-RoPE
  discrepancy is not a complete explanation: R961 binds a new native-profile
  empty final after963reasoning-only tokens/4026bytes, with selected message-end,
  zero prefix reuse and no output-limit/forced-close boundary. Its4633input
  IDs and17677bytes also match the original tokenizer/template. Two private
  causal-prefix inputs are prepared for the independent numerical oracle;
  neither is executed in the benchmark or resumes the original entropy state.
  R988 verifies that the pristine upstream expert loader does not admit 145 of
  this artifact's 147 routed tensor descriptors. Its enum knowing IQ2/Q2 names
  is not whole-model support. A different Q4/UD artifact cannot substitute for a
  same-weight control. This source/catalog check does not replace R967's
  current-provider independent-state comparison or qualify its numerical result.
  R984 adds six physical/native empty finals from completed SQLite/SPARQL:
  five reasoning-only and one zero-output reply, all recorded STOP with no
  forced reasoning close or output-limit boundary. One is cold-cache. Their
  original PASS results do not close this issue; the independent model-state
  comparison remains pending.
  **Next:** the completed native-RoPE R959 retains15empty finals;the sampling,
  tokenizer/template,accepted-prefix and conditional independent-frontier checks
  are already complete within their recorded scopes. Observe STOP/LENGTH/
  cancellation in current R1035. If an empty final recurs,bind its actual new
  history/state before any further causal comparison. The no-quote candidate
  leaves all46previously saved empty-frontier rows unchanged. Do not invent a recovered answer or repeat a
  historical output-cap increase already shown insufficient.
  **Close when:** failing captures have an explained lifecycle
  and focused empty-final/STOP/LENGTH/MTP regression checks pass without
  fabricating an answer or suppressing the original failure.

- [x] **TB-A03 — Recording-tool setup exceeds the command deadline before inference.** The prepared-cache path passed native setup twice per affected image under the constrained-link control. [Qualified correction](#recording-tool-setup-on-the-original-task-images).
  The original OCaml and Overfull containers had joined their Compose networks
  before agent setup began. The host recorded an mDNS hostname conflict at
  startup on both failures and on the successful ELF control. On November
  19 after reboot, eight isolated APT index updates using the original images
  and CPU and memory limits finished in 3.32–7.99 s. Four used Docker's default
  bridge and four used a dedicated bridge with its embedded resolver. The
  historical per-container DNS and transfer timings remain unknown.
  [Boot-specific journal and alternating bridge measurements](development/validation/mini-apt-bridge-timeouts-2026-11-19.json).

  During a live setup, sample the exact trial container from the Docker host with
  `python3 tools/qualification/mini_container_stats.py FULL_CONTAINER_ID EXACT_NAME --interval 2`.
  The tool checks container identity and reports changes in network bytes and CPU time.
  To identify the installer stage, use
  `python3 tools/qualification/mini_recording_install.py FULL_CONTAINER_ID FULL_EXEC_ID`
  with the exec ID from Docker's start event for the original installer. The
  observer checks the container, exact shell command and exec PID around each
  process sample. It continues to identify APT if the shell hands its PID to
  the final command. A missing root process is reported as a sample gap. The
  daemon's matching `exec_die` event supplies the final elapsed time and exit
  code even if no process was sampled at the transition.
  In an isolated Overfull index update the last 1.11 s included just 425 received
  bytes and 0.77 CPU seconds. Compare both series with the installer process
  samples when investigating the original 120 s deadline.
  [Counter validation and cleanup receipts](development/validation/mini-recording-setup-counters-2026-11-19.json).

  Of 41 archived preparations across three tasks, OCaml timed out twice in
  15 attempts and Overfull once in 13. All 13 ELF preparations reached the
  agent. In fresh CPU-only containers on November 19 at 21:18–21:23 UTC,
  all three original image tags resolved locally. APT updated indexes and
  downloaded the recording packages in 8.59 s (Overfull), 6.43 s (OCaml)
  and 5.92 s (ELF). Package installation state remained byte-identical.
  Overfull fetched 34.0 MB of indexes from an empty list directory. The
  other two fetched 12.2 MB. This comparison uses Docker's default bridge.
  The failed trial's transport conditions could not be recovered.
  [Image IDs, measured phases and 41 native receipts](development/validation/mini-recording-tools-image-network-2026-11-19.json).
  On November 19 the `overfull-hbox` trial ended after 2 min 36 s.
  Harbor spent 127.08 s in agent setup. Across 25 process observations, the installer was running
  `apt-get update` with two HTTP helpers. The last sample before setup ended was at
  08:02:37.547 UTC. The first sample after setup ended was at 08:02:43.973 UTC.
  Docker recorded exit 137 for that same command 21.49 s after setup ended, during container
  removal. LIE received zero requests. The original `extract-elf` task used the same setup
  command successfully in a setup phase lasting 54.38 s. These observations locate the delay
  in the index update for `overfull-hbox`. Its network and package-manager timings remain
  unknown. [Original receipts, process samples and Docker event chronology](development/validation/mini-recording-tools-apt-r1263-2026-11-19.json).
  The November 19 selected-medium attempt reproduced the 120-second command timeout inside the original Harbor recording-tool installer. The owned job log records the same combined apt update and installation of tmux and asciinema as the earlier timeout. The six retained trial files contain no APT transcript or package-manager log that identifies the failing subcommand. The trial lasted 156.342 s, with 127.065 s in agent setup. The native receipt has no agent-execution or verifier phase. Server metrics before and after the trial are byte-identical. The first-attempt result counts as an infrastructure failure. [Native receipt and counters](development/validation/mini-ocaml-setup-timeout-r1263-2026-11-19.json).
  Docker logged this trial's container joining the network at 06:31:41 UTC,
  before agent setup. The retired container and the retained Docker events
  provided no package-manager output. The stalled subcommand remains unknown.
  An earlier candidate's OCaml task passes in1417.940597s with27.926042sagent
  setup and no exception. This later success is not evidence of the original
  timeout's cause;R1037does not close this historical external-state gap.
  R913 `fix-ocaml-gc` ends after **156.152051 s**, with native **RuntimeError**,
  no reward and zero recorded reasoning tokens. This is an exception, not an
  evaluated reward-zero verifier result. **Completed classification:** original
  before/after snapshots prove zero model calls; no agent-execution or verifier
  phase starts. The source-bound exception reaches the official Harbor
  recording-tool install operation with a120s per-command limit inside its240s
  whole-install budget. The task explicitly allows internet; actual connection,
  package repository, installer and container-runtime causes remain unknown.
  This is stronger than inferring no model work from zero reasoning alone.
  [Classification](development/validation/mini-ocaml-setup-classification-r933-2026-11-12.json).
  **R1095 correction from the retained original job log:** the exact operation
  is recorded as noninteractive`apt-get update`followed by
  `apt-get install -y tmux asciinema`. Its log digest matches the retired
  strong inventory; the unchanged official command generator produces the
  same string. The task image declares`ubuntu:24.04`, without proving its
  runtime image digest. R933's old statement that the package manager/tools
  were unrecorded is therefore superseded; its original report stays intact.
  Which part of the combined command timed out, package-manager output,
  network/repository state and container/process cause remain unknown.
  No installer is executed or benchmark changed; TB-A03 remains open.
  [Recovered operation and exact source hashes](development/validation/mini-ocaml-install-operation-r1095-2026-11-14.json).
  **Later original outcomes:** OCaml passes in R943/R945; passive original
  recording installs exit0 in9.16s/9.59s. These observations establish successful
  installs, not the cause of the original timeout.
  **Before the native cache qualification:** retain the original failing operation/logs and distinguish any
  supported installer/container/network cause. Do not schedule another OCaml
  attempt merely to demonstrate that a later install can succeed; that evidence
  already exists. Historical missing network/process detail stays an explicit
  limitation.
  Do not patch Harbor, install host dependencies or infer a network failure
  from a timeout alone.
  **Close when:** the actual failing operation is established and the owning
  component is corrected and verified. Preserve this failed attempt; a later
  diagnostic or rerun must have a new identity.

- [ ] **TB-A04 — P1: task-content correctness is not guaranteed by healthy serving.**
  The 16 original MTEB trajectories contain 18 completion prompts. Fifteen
  received just a completion marker on the next turn. In R910 and R959 the
  agent issued more commands and confirmed on a later turn. In the historical
  F32 run R908, the agent both issued commands and confirmed on turn 16.
  Turns 14 and 15 had displayed the expected title from `/app/result.txt`.
  Turn 16 omitted the query and passage roles from the embedding calls,
  recomputed the ranking and overwrote the file with the HumanEval title.
  The original verifier then rejected the file. This identifies the point
  of failure in one of the five unsuccessful trials.
  [Per-trial trajectory hashes and confirmation counts](development/validation/mini-mteb-final-confirmation-2026-11-21.json).

  R1316 replayed turn 23 of R1263 with two fresh paired seeds. The reference
  tokenizer reproduced all 14,690 original input IDs for `medium`. The
  `xhigh` preset added 42 leading IDs and preserved both rankings and all
  45 messages. Both `medium` responses and one `xhigh` response proposed
  writing the fifth result from the default query encoding. The other
  `xhigh` response proposed inspecting both top-ten lists before deciding.
  All four stopped naturally and Harbor parsed them without warnings.
  The review classified the proposals without executing commands. An effort
  change at this turn leaves the earlier choice of query encoding unresolved.
  [Per-seed proposals, timings and release](development/validation/mini-mteb-ranking-effort-2026-11-21.json).

  Sixteen archived MTEB trials used the same task and verifier. Eleven passed.
  All five failures produced the same wrong fifth title, HumanEval. In the
  selected medium run, both ranked lists reached all six subsequent model
  inputs before the trial ended. In both Git trials, every input retained the
  SSH URL and the instruction about login. An independent render and tokenizer
  reproduced all 385,930 physical input IDs across these 69 requests. Both
  repetition policies assigned zero deduction to every eligible token at the
  22 sampled positions in the two tasks. Earlier decisions and the original
  sampling draws remain unresolved.
  [Input checks, sampled positions and 16 verifier receipts](development/validation/mini-task-decision-inputs-2026-11-19.json).

  **Full-history replay, November 21.** The CPU replay covered 34,418 emitted tokens
  and 69 terminal draws across the passing and failing Git and MTEB trials.
  On those histories, switching DRY configurations changed a candidate deduction
  at 92 positions, including 78 where the emitted token's deduction differed.
  The failed Git trial's first turn had zero deductions on all 561 draws, including
  the agent's assumption that SSH access was already set up. The failed MTEB
  trial's turn 23 had zero deductions on all 1,938 draws, including the complete
  final script that omitted the query role. On turn 19 the first change came at
  position 552, after both query variants had been written. The passing trial's
  query role on turn 16 also preceded the first deduction. This rules out a direct
  DRY penalty on those choices given the saved histories. Earlier turns could have
  altered later inputs. The replay does not reconstruct alternative trajectories.
  [Per-turn counts, channel totals and original run hashes](development/validation/mini-decision-histories-2026-11-21.json).

  On `mteb-retrieve` the agent ran a controlled comparison on turn 19. Both rankings used the
  same document embeddings and cosine computation. Encoding the query with `PromptType.query`
  put the expected MTEB document fifth. Omitting that argument put HumanEval fifth.
  The final script on turn 23 used the latter result. The original verifier accepted the file
  and rejected its contents. It took 7 min 51 s for verifier setup and execution combined.
  Pytest reported 0.03 s for both assertions. The task took 25 min 39 s in total.
  In the published Gufo trial, turn 22 encoded the query and passages with their explicit
  retrieval roles. That trial passed in 34 min 07 s across 24 turns.
  [Original rankings, final choice and verifier timing](development/validation/mini-mteb-ranking-r1263-2026-11-19.json).
  In the November 19 selected-medium run, `configure-git-webserver` failed the native verifier because the SSH account `user` was missing. The agent tested a clone and push against a local path. The complete original requirement, including the SSH URL, was present in the physical inputs at the first and final turns. The initial user messages from the two medium runs differed only in the shell hostname. Both used the same model file and server binary, with zero tokens restored for that request. Harbor accepted all 14 replies in the current run. The agent issued seven consecutive 30-second polls during the Git installation. The terminal recording measures 255.07 s from submitting the APT command to the return of the shell prompt, followed by 51.57 s before the next command. The first six polls returned the same terminal text. The seventh showed that Git had finished installing and returned to the shell prompt. The next agent turn issued commands. On the previous medium run the package command took 18.97 s with a different package list. Harbor recorded 8 min 46 s for the current task. The previous medium trial passed in 5 min 58 s and Gufo passed in 24 min 34 s. [Verifier receipt, physical input checks and waits](development/validation/mini-git-webserver-verifier-r1263-2026-11-19.json).
  Decoding the saved output IDs reproduced all 23 commands Harbor recorded
  across 14 turns. The last request retained the preceding 13 visible replies.
  The model issued a local clone at turn 11 and omitted the SSH account setup.
  On the previous successful attempt the same check reproduced all 50 commands.
  At turn 3 the model requested account creation and at turn 7 it used the
  target login. Both outcomes retain their original verifier results.
  R1040 preserves three nonempty malformed Cobol answers and a missing-newline
  warning in accepted fix-git output, despite both task rewards being 1. All 30
  physical/native boundaries match. No task repair or parser substitution is
  performed, and the warnings are not relabeled as successful generation.
  R1038 preserves current git-leak-recovery FAIL/reward 0: four verifier checks
  pass and one source-bound assertion fails, with no native exception or
  recognized bootstrap marker. All 14 physical/native boundaries match, including
  one malformed-JSON rejection with no executed tool calls. The independent
  baseline passed; this outcome regression blocks promotion but does not prove
  DRY caused it. No artifact repair, retry or rescore occurs.
  R1036preserves one source-bound `MISSING_FIELDS` rejection from the candidate's
  first original task. The generated JSON is valid but omits required `plan`;
  all nine physical/native boundaries match,no tool is executed for the rejected
  reply,and the task ultimately passes. No filler field,answer repair,harness
  patch or software-quality repair is inferred from that PASS.
  R908 `mteb-retrieve` and R910 low fail `test_data_matches` while passing
  `test_result_exists`, with zero native exceptions/backend failures. R895
  nginx failed one of eight native checks. Later R908 nginx and R911/R912 MTEB
  pass; each is only one independent generated attempt and does not establish
  a universal fix or a causal precision/thinking benefit.
  **R930 evidence:** the R913 configure-git-webserver verifier fails its SSH Git
  push because the repository cannot append to its reflog (permission denied).
  The enclosing `test_hello_html_exists` name is not proof that the file is
  absent. All790source artifacts verify;11requests/11steps have zero observed
  parser/backend/output-validation faults. Owner/user/mode values are unknown.
  [Diagnosis](development/validation/mini-native-permission-diagnosis-r930-2026-11-12.json).
  The native failed reward stays failed; no manual repository repair or new
  task run is performed by this analysis. R945's first filter-bypass assertion
  also fails, despite zero parser/backend faults. Fresh physical/native replay
  matches its accepted analysis/plan,13commands and two completion markers;
  this is not evidence that the artifact itself is correct.
  R990 completes the existing passive observation of original R959 task14:
  original PASS in 8:04.502; 13 regular HEAD-reflog samples match the expected SSH
  owner/write bit, with the same verifier source as R930. Other branch reflogs,
  ACLs and every instant remain unqualified; this is not a causal historical fix.
  **R1000 OpenSSL:** original reward0/no exception after608.085206s. Its verifier
  reports five passed/one failed test; the failed source assertion at line146
  requires an application process to exit0. That section contains a missing
  cryptography module in an application Python path, absent from verifier
  top-level imports. The same module error is visible to the agent at turn16;
  a turn17pip-install command does not prove successful installation or matching
  interpreter environments. All29physical/native boundaries match; there is one
  NO_JSON_OBJECT and no empty final, literal-token episode or nonempty command
  three-cycle. No artifact/dependency repair or rescore is performed, and no
  numerical/model-policy cause is proven. This is distinct from mailman's
  aborted verifier bootstrap. [Source-bound application failure](development/validation/mini-openssl-failure-r1000-2026-11-13.json).
  **Next:** R959's19outcomes are fully reconciled,including the distinct mailman
  bootstrap and OpenSSL application failures. Compare actual native outcomes
  and assertions from current R1035 as they arrive. R945 is retired,not pending.
  Retain its filter-bypass failure and R930's unknown historical owner/mode facts.
  Separate generated artifact quality from numerical and executor failures,
  without correcting the repository or supplying an expected task solution.
  **Close when:** a demonstrated LIE defect, if any, has focused coverage and
  independent original-task qualification; otherwise retain an explicit model
  quality limitation with evidence. Never edit the task or feed its expected
  answer to the model to close this item.

- [x] **TB-A05 — P2: long verifier/setup time and bootstrap uncertainty.**
  R1037reapplies phase attribution to current OCaml:529.056335soriginal verifier
  phase,with no new counted PP/TG across506.796952sbetween17in-phase samples.
  The14.171913s/8.087470sedges remain unassigned. No inference-delay,all-GPU-
  idleness,installer/network cause or task repair follows from this observation.
  Original MTEB verifier intervals are **483.277182 / 475.414674 / 476.100047 s**
  for low/medium/high, independently of their different agent times. Roughly
  eight minutes must not be reported as GPU inference or thinking overhead.
  Historical bootstrap failures also prevented some original checks from
  starting. **Completed attribution:** R913's native verifier takes470.965241s
  while two pytest checks take0.03s. Original bootstrap logs contain35reported
  download-size rows totaling3255933337bytes, including two Torch and fourteen
  NVIDIA rows;95packages install in1.49s. These are reported package sizes and
  one installer interval, not a measured network transfer or an attribution of
  the whole470s to network. R943/R945 now provide original OCaml verifier phases
  of632.91s/605.84s. Counter snapshots prove619.45s/587.19s without new LIE forward
  dispatch, with13.46s/18.65s boundary gaps explicitly unqualified.
  R968's current regex observation separately records 2,260.528 s decode and
  21.806 s prefill within 2,379.545 s runner wall. This is mostly model
  generation in the instrumented core; the 97.211 s arithmetic remainder is
  not automatically transport or GPU wait because intervals differ.
  **R982 current mailman:** original reward0/no exception after5878.956584s;
  verifier6.494534s. Missing curl/uv errors are joined by line number to the
  pinned original install/fetch and uv run pytest operations. The test runner
  could not be invoked; no artifact assertion verdict is established. Preserve
  the native FAIL and distinguish it from the older10800sagent timeout. Why
  the package state became inconsistent remains unknown. The verifier reports
  unmet dependencies and fix-broken advice; one native agent observation already
  has curl missing. This does not establish image/setup/agent responsibility.
  **R985 follow-up:** the same failed package and dependency are identified by
  hashes in native feedback at turns 46/47 and the later original verifier.
  The dependency error was already reported before verification; a clean
  baseline and originating mutation remain unproven. No artifact assertion or
  numerical LIE cause is inferred from that join.
  No benchmark patch or dependency installation is made.
  **R1000 OpenSSL:** its verifier does run and reports five passed/one failed
  test; cryptography is missing in an application process, not a verifier
  top-level import. Ten native empty terminal polls precede that error/install
  attempt; they request17seconds total, not ten measured minutes. Do not label
  them missing model answers, a pip-install delay or a whole-task GPU stall.
  **Closed attribution, R1011:** all 743 retained passive snapshots are
  reconciled. All 120 observed exec start/end pairs complete with exit0. The
  original verifier-script exec takes471.069112s entirely inside the native
  475.266903s verifier phase, after agent execution; boundary gaps are4.194191s
  before and0.003600s after. This is script execution including bootstrap/tests,
  not a network-transfer measurement or LIE generation time. Remaining package
  origin and historical installation uncertainty stay documented external
  limitations, not repaired dependencies or assessed artifact assertions.
  No LIE-owned environment/transport defect is established by these intervals.
  [Reproducible phase/event join](development/validation/mini-mteb-phase-attribution-r1011-2026-11-13.json).
  **Close when:** phase attribution is
  reproducible and any owned environment/transport cause has a verified fix,
  or an external limitation is documented with measured bounds. Keep aborted
  verifier setup distinct from an assessed model-quality failure.

- [x] **TB-A06 — P2: repetition telemetry can look live after retirement.**
  The cumulative detector retains `last.active_suffix` for a historical request;
  it must not be interpreted as a loop in the currently active task. R913's
  historical live observation and retired counters required request-lifetime
  reconciliation. **Closed by R914/R918:** core lifecycle and
  wire regression controls plus all three full HTTP smoke tests pass normally
  and with ASan/UBSan/default LSan. The generation detector remains unchanged.
  Completion, next request and cancellation preserve cumulative warnings while
  exposing the historical/live distinction. There is no outstanding repeat of
  that qualification; later generation anomalies belong to their own issue IDs.

- [x] **TB-A07 — P2: JSON/framing diagnostics and native parser outcomes differ.**
  Prior saved Mini audits distinguish incomplete/nonempty JSON, missing final
  content and failures of the original command parser. A strict diagnostic
  rejection is not automatically an original Harbor rejection. **Completed
  reconciliation:** R915/R929 distinguish accepted normalized ATIF prose from
  raw rejected replies. R922 reconstructs all33R917physical outputs and binds
  the malformed JSON plus five empty finals before HTTP. The original parser
  and tmux/agent source match the official same-version wheel. R932 independently
  reproduces all R917/R927 rejection categories, repetition counts and native
  phase times without reparsing accepted prose or modifying the benchmark.
  R948's shared helper adds mutation-sensitive controls and fresh C17 physical
  decoding:137turns across five completed R943/R945 task cases match, including
  all52rejected responses,122commands and10completion markers. This checks native
  projection, not actual shell execution or numerical correctness.
  R970 now applies the same unchanged qualified replay to all 108 turns across
  seven completed R959 tasks: all four rejections, 214 commands and 15
  completion markers match. These four rejected replies are already malformed
  before the inspected transport boundary. No native command is executed by
  the audit; task outcomes remain the original receipts.
  R976/R982/R984 extend this reconciliation to all 263 turns across the first 12
  completed R959 tasks, preserving 13 original parser rejections. The latest 44
  turns add one COMMAND_SCHEMA and six EMPTY_FINALs already present before the
  inspected transport boundary. Final full-suite inventory remains pending.
  R989 adds all 50 completed scheduler-task turns with four nonempty original
  rejections, 111 commands and two completion markers. The thirteen-task total
  is 313 checked turns/17 rejections; the physical/native boundaries still match.
  R990 adds all 18 original Git-task turns and one EMPTY_FINAL, reaching 331
  checked turns/18 rejections across fourteen completed tasks. No new boundary
  mismatch is observed; the original task PASS does not close generation issues.
  R994 adds all88completed Cython turns/15rejections, bringing the total to
  419checked turns/33rejections across15completed tasks. All physical/native
  boundaries match; the three empty STOPs and long token repetitions remain.
  R999 adds29extract-elf turns/five rejections, reaching448checked turns and
  38original rejections across16completed tasks, without a boundary mismatch.
  R1000 adds29OpenSSL turns/one NO_JSON_OBJECT, reaching477checked turns and
  39rejections across17completed tasks; all physical/native boundaries match.
  **Closed by R1002/R1007:** all519original turns and40native rejections match,
  with the final2889hash inventory verified. Ten focused regressions explicitly
  load and exercise normalized prose, rejected raw content, warnings/commands,
  completion-only turns, duration caps, wrong joins, byte/order/channel mutations
  and invalid UTF8. The initial zero-test discovery is retained and excluded.
  The diagnostic report now preserves the source-bound original parser result
  separately from strict JSON diagnostics and actual execution/verifier outcome.
  No LIE framing defect is found at these inspected boundaries; this does not
  declare malformed generated content correct, qualify universal transport or
  whole-model arithmetic, change Harbor, rescore tasks or close TB-A01/TB-A02.
  [Actual closure and regression scope](development/validation/mini-parser-diagnostic-closed-r1007-2026-11-13.json).

- [x] **TB-A08 — P2: cross-turn repeated terminal actions.**
  The offline LIE trajectory reader reports cycles of nonempty terminal
  input, input with identical feedback, and empty polls with identical
  feedback. It preserves submitted newlines, tool order and polling duration.
  Run `python3 tools/qualification/mini_trajectory_boundary.py TRAJECTORY.json`
  to obtain the period and its native turn indices.

  The three historical no-thinking positives cover 293, 3 and 88 distinct
  successful server completions. Their output counts match the native turns.
  The first invalid server jobs in the break-filter and Mailman trials came
  after those spans. The full R959, earlier medium, high, selected medium
  and separate regex repeat contain zero nonempty-input cycles at periods
  1–32 with at least three complete repetitions. Across these five groups all
  1,638 terminal feedback observations checked reached the next HTTP request.
  The high headless run had one additional trailing request without a native
  turn. The selected medium Git run polled the same terminal six times while
  APT was working. These outcomes classify the recorded repeats at the agent
  level. Exact fingerprints cannot establish whether reworded actions make
  progress. [Retained evidence and positive controls](development/validation/mini-native-command-and-poll-cycles-2026-11-19.json).

  Historical checkpoints follow.
  R1037classifies OCaml's three identical actions as empty terminal polling,
  each requesting60s,with no nonempty command in that run. The21-turn native/
  nonempty command-feedback projections have no exact three-cycle. Requested
  wait lengths do not establish actual wait cost or semantic usefulness.
  R1036finds a longest identical-action run2in the candidate's first task.
  Both calls are mark_task_complete with zero shell commands. Exact native/
  nonempty command-feedback projections find no three-cycle over those nine
  turns;this does not exclude semantic retries or later-suite cycles.
  The [complete R895 diagnostic](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-THINKING-DIAGNOSTICS-R895.csv)
  records long exact periodic roundtrips in no-thinking break-filter, regex and
  mailman, including cases with zero within-response token-repeat episodes.
  Thinking later changes outcomes but does not prove every semantic/action
  loop fixed. **Completed comparison:** R927 has longest identical-action run1
  and zero empty terminal waits. The current full-suite observer records these
  separately from token repetition; incomplete observations are not task
  verdicts. R945's first three completed tasks have longest identical complete
  roundtrip1; the four OCaml empty terminal waits are retained separately.
  Completed R945 Cobol likewise has longest identical action/observation/full
  roundtrip1 across49turns, despite its six original parser rejections. These
  counts do not qualify every command as productive or exclude semantic loops.
  R984 records five equal nonconsecutive native empty/error projections in
  SPARQL, with longest consecutive complete roundtrip 1. That equality does not
  establish repeated physical reasoning or an unproductive command loop.
  R991 reviews 52 retained task cases/3603 turns and reproduces all four known
  old full-roundtrip positives. Its separate nonempty bash/full-feedback
  projection removes model prose and only the duration argument; command bytes,
  order, other arguments and complete feedback remain exact. Ineligible turns
  remain unique position barriers, preventing false cycles across empty polls,
  rejected replies or completion markers. It detects historical no-thinking
  break-filter/regex/mailman cycles, including mailman's four period-22 cycles.
  The old thinking-on signal contains three empty rejected replies and no tool
  calls. Current14completed/331turns have zero three-cycle cases at periods1..32,
  with one nonconsecutive two-occurrence pypi action/feedback group recorded
  separately. Nine projection tests and recorded-data analysis pass; active and
  remaining tasks are outside the snapshot. This does not exclude semantic
  loops, establish retry usefulness or attribute a causal fix to profile changes.
  [Exact projections, source hashes and limits](development/validation/mini-command-feedback-cycles-r991-2026-11-13.json).
  R993 applies that same projection to77active Cython turns. Its three identical
  complete roundtrips contain only empty replies/parser errors and zero tool
  calls; no nonempty command/feedback three-cycle is observed at periods1..32.
  The separate three within-response token repetitions remain real observations
  under TB-A01, not evidence of executed-command cycles. Partial snapshots do not
  close this item. [Current partial classification](development/validation/mini-active-cython-recovery-r993-2026-11-13.json).
  R994 now confirms those same classifications on all88completed Cython turns.
  The partial hashes match; no nonempty command/feedback three-cycle is added,
  and the three literal within-response repetitions remain separate findings.
  [Completed classification](development/validation/mini-cython-completed-boundary-r994-2026-11-13.json).
  R999's29completed extract-elf turns contain no exact native/command-feedback
  three-cycle at periods1..32, despite61968reasoning tokens. This does not exclude
  semantic loops or explain that task's delay.
  R1000's completed OpenSSL task retains ten empty terminal polls with recorded
  feedback and no nonempty command/feedback three-cycle. They occur before the
  later module error/installation attempt; neither their count nor requested
  duration proves semantic-loop cause or measured terminal wait time.
  The November 19 reconciliation covers the complete 19-task R959 archive,
  with 519 native turns, 500 subsequent feedback checks and zero scheduler
  failures. The original failed task scores remain in their run records.

## Cross-platform reports awaiting independent confirmation

The CUDA `.158` owner has reported long reasoning-only STOP responses without
final content (TB-A01/A02), a trailing Markdown fence rejected by strict JSON
but accepted by the original command parser (TB-A07), and verifier bootstrap
timeouts (TB-A05). These are **peer reports**, not independently verified CUDA
findings by this register. Preserve their capture/source hashes before making
a shared-root-cause claim. A peer-reported reward-positive headless result also
retains an AgentTimeoutError: native reward and exception must both remain
visible; it is not an exception-free PASS. No `.158` changes or new CUDA scope
are authorized by this checklist.

**Later peer update, 2026-11-10:** the original CUDA MTP/thinking-ON suite is
still active, with 18 first-round receipts and 13 positive rewards reported;
COBOL remains active. The owner reports a seven-token reasoning cycle beyond
146,000 tokens with no backend failures. This strengthens the open TB-A01/A02
investigation but is not independently verified here or a final suite result.
The peer is preparing an offline, same-input AR diagnostic with MTP disabled;
preparation is not execution, and no AR result or MTP causal verdict exists.
Any such diagnostic must remain separate from the original benchmark and wait
for the active CUDA scope's verified retirement. This report adds no work on
`.157` and changes neither its running R913 suite nor its frozen policy.

**Subsequent peer checkpoint `490a6559b`:** that captured COBOL response has
now retired. The owner reports **21,939 prompt + 240,205 reasoning = 262,144
tokens**, LENGTH completion, no EOS/final answer and zero forced reasoning
tokens; the original parser rejects the empty final. Its retained repetition
suffix is historical. This supplies a reported context-exhaustion boundary for
this response, distinct from the earlier answerless STOP reports, and does not
prove an MTP cause. The COBOL task itself remains nonterminal in that report;
the suite still has 18 first-round receipts/13 positive rewards. Captures and
hashes are retained by the CUDA owner but have not been independently verified
here. The prepared AR diagnostic remains unexecuted and unadmitted.

**Peer first-round checkpoint `58d20ce06`:** all 19 first-round receipts are
now reported terminal: 13 positive rewards, five zero and one missing reward
(MTEB verifier timeout). Four exceptions overlap those reward categories,
including the reward-positive headless timeout; do not count them as four
additional tasks. COBOL has reward zero/AgentTimeoutError after10800.004279s,
one of three verifier checks passing and49.994548s verifier time. The reported
failed assertions concern a missing required file and a nonzero generated
program exit (TB-A03/A04); no numerical cause is established. Later captured
responses did contain final answers, so the retired context-exhausted response
must not be described as continuously active. The original peer benchmark has
started its conditional Mailman second attempt while retaining its original
window; this is not this thread's single-attempt R913 scope or a completed
paired ON/OFF comparison. All these CUDA findings remain peer-reported until
their receipt/CTRF/capture bindings are independently checked. Preserve first
attempt failures regardless of subsequent retry outcomes.

**Peer bounded AR result, plan
`79a69247650c44dd0cb1a159f73c373b69513fc1124a877e5b5b19c34f8d2edb`:**
the CUDA owner reports one completed same-input diagnostic, 6,430 prompt tokens,
MTP disabled and 6,000 accepted output tokens. The first 53 output IDs match
the retained MTP capture; divergence starts at zero-based index53, well before
the original repetition onset5102. The same period-two repetition is absent
at that position in the bounded AR output. Because the generated histories
have already diverged, this is not a causal MTP/precision conclusion, proof
that AR is loop-free, a performance comparison or task-quality qualification.
TB-A01/A02 remain open. The peer reports CPU review and external retirement
successful, with23public/22remote hashes verified; those bindings have not
been independently checked here. Full paired original Mini quality remains
open. No new `.157` work or change to its running suite follows.

**Peer text-boundary diagnostic, plan
`563fbc2be427bc8f921b63e030a8ae1ea2abd8a626c85c0d491956b415abe5b2`:**
the CUDA owner reports a completed three-context model process, but the frozen
reader exits1 because the original divergent MTP decision is not reproduced.
The matching first53output prefix is retained. Serial verifier and ordinary AR
logits reportedly match all248320cells exactly; fresh fixed-width-eight MTP
logits differ but select the same token as AR. Shared-core output credit can
clip the effective MTP width, so the fixed-eight probe and historical HTTP
capture do not establish matched verification schedules. This is an open
TB-A02 reproduction/method gap, not a passed causal diagnosis or quality gate.
The peer retains vectors, failed reader and separate successful offline
analysis, and reports verified retirement. Those artifacts remain independently
unchecked here. A useful next comparison must first bind the actual width,
accepted frontier, context state and output-credit schedule; differing logits
alone do not establish numerical harm or the cause of the original loop.

**Peer width-traced reproduction, plan
`52d73d8773eb7f6cfd79aeb0e64958e3408390fb8895b1aa62636f14d25d0acc`:**
the CUDA owner now reports that the unchanged original core-bench request
reproduces all6,000retained MTP output IDs, including the period-two loop.
The traced effective widths are1..7, never8. This supplies a reported
reproduction missing from the earlier fixed-eight probe; it does not close
TB-A01/A02 or prove scheduling, MTP or numerical causality. The earlier failed
probe remains failed and is not relabeled as successful. Sixteen native
fixture cases, sanitizers, original-model request, independent review and
external retirement reportedly pass;24public/50remote hashes are retained by
the peer and remain independently unchecked here. A proposed initial-credit
comparison is a future experiment, not a completed fix or quality promotion.

**Peer initial-credit experiment, plan
`a1e74feb633db0808fd1ff9a2da4a1d799bd3c21738ab4b5b904b8829cf09409`:**
the CUDA owner reports one same-input candidate request with initial credit16,
changing only one C17 submission object while42other archive members remain
byte-identical; no CUDA compile or numerical change. Effective verification
width is eight except a final four, with no early clipping or detected exact
repetition in6,000output tokens. The retained credit-eight control reproduced
the pathological capture in full. Candidate output shares53tokens with that
capture and77with retained AR, then diverges. Four native CTests, sanitizers,
model/review and external retirement reportedly pass, with24public/53remote
hashes retained. This is a bounded positive diagnostic, not proof of a general
loop fix, causal numerical explanation, throughput benefit or full-task quality.
TB-A01/A02 remain open pending independently bound evidence and fresh original
Mini qualification; no default change or old-PASS reuse is justified by it.

### R927: original task passes with corrected sampling; cap recovery still loses reasoning

Original break-filter PASS41:32, zero native exceptions;416hashes, operational
and independent review plus external retirement pass. The same CPU reader
compares R917->R927: parser rejects6->1, natural empty STOPs5->1, reasoning
LENGTHs9->3, exact-repeat episodes9->0. The wall reduction39.591% is descriptive
(one attempt/configuration), not an isolated kernel speedup.

Each of the three16Kreasoning-only LENGTHs is followed by the unchanged client's
empty-assistant recovery; physical prompt increases79tokens and excludes the
prior16384thought tokens. The one natural empty final follows these recoveries.
This is direct recovery-boundary evidence, not proof it causes the later EOS.
TB-A01/A02/A07/A08 therefore stay open. The next complete original19task suite
will use existing context-bounded output instead of16K, keeping corrected
sampling and original harness/tasks. No artificial answer, EOS masking, parser
patch, or old-score reuse. The contemplated stop sent no signal; normal PASS
and actual closure receipts take precedence over the earlier stop proposal.
[Count-only collected validation](development/validation/mini-sampling-qualified-r927-result-2026-11-12.json).

### R936: numerical-width diagnostic ready; no model fix claimed

The new C17 `lie-mtp-frontier-capture` SHA-binds one private physical prompt and
accepted prefix, teacher-forces it through singleton forwards and restores the
same typed numerical state for requested budgets1..8, repeating1/7/8. Actual
drafted/accepted counts and observed verification rows are retained: the adaptive
length controller can choose fewer rows than the requested budget. Full F32 rows,
proposal/RNG metadata and outputs stay private. Exact same-geometry repeated
rows/output must agree; cross-geometry bit differences are diagnostic only.
The destination sampler starts fresh at a recorded seed, so this is explicitly
not exact replay of R931's entropy-seeded HTTP/cache state.
An optional bounded adaptive warmup now records at most32cycles/256new tokens
before the common snapshot. It can explore deeper chains without changing the
policy or forcing acceptance; every new token and effective width stays in the
private evidence. The no-warmup and primed frontiers remain distinct.
[Thirteen CPU capture/rejection cases per normal/sanitized mode pass](development/validation/mini-mtp-frontier-warmup-r936-2026-11-12.json).

Four focused CPU contracts pass normally and with ASan/UBSan/default LSan,
including eleven capture/rejection cases per mode. The actual numerical probe
has not run. R931's persistent loop still awaits complete physical capture and
owned diagnostic retirement; its original19-task qualification remains
incomplete. No Mini/Harbor/parser change, output injection, numerical default
change or new quality score is introduced. TB-A01/A02 stay open.
[R936 source-bound validation](development/validation/mini-mtp-frontier-capture-r936-2026-11-12.json).

## Evidence and closure discipline

Current count-only evidence is in the linked checkpoint. Historical complete
sources are [R908](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-ORIGINAL-F32-R908.md),
[R910–R912](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-THINKING-PROGRESSION-R911-R912.md)
and their linked validation records. Record an issue's classification,
implementation commit, actual checks/exits and later run ID before checking it
off. A completed operational review or later task PASS must not rewrite the
original failed reward, exception or anomaly counts. Gufo timing comparisons
remain descriptive and separate from causal performance/quality qualification.
