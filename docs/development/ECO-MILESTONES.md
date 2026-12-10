<!-- SPDX-License-Identifier: MIT -->
# ECO milestone contracts

These contracts persist the December 10, 2026 owner direction. Each activation
requires the corresponding command from the owner. Activation leaves every
later goal dormant. For restart and requirement links see the
[canonical roadmap](ROADMAP.md). Apply the common evidence and coordination
rules there before executing an experiment. Public names, support claims and
attribution follow repository policy.

## G01 · P0 · Performance recovery, scheduler and documentation

**Requirements:** ECO-P0-01, ECO-P0-02, ECO-P0-03, ECO-P0-04, ECO-P0-05, ECO-P0-06, ECO-P0-07.

> /goal G01 Synapse-LIE. Recover and demonstrate the published execution paths before new features. Reconstruct matched Halo Q2/Q4 and Spark baselines and repair confirmed regressions. Independently implement exclusive cold prefill, a decode pause for its full duration once in-flight work ends, actual KV reuse exemption and up to eight eligible concurrent decode sequences. Qualify Point and reconcile README, reports and Pages source. Close only with verified P0 contracts and preserved SP gates. Update evidence and Resume here. Stop at this milestone.

### G01.A · Reconstruct matched baselines

Compare published source, installed/runtime binary if relevant, and the actual
candidate in isolated worktrees. Recover commands and receipts for the owner
leads (Halo Q2 ~1700 PP/~30 AR TG, Q4 ~1800/~28, Spark ~2400 PP). Interpret
30/28 as autoregressive decode. Keep [retained numbers and scope](ROADMAP.md#evidence-and-open-conflicts)
and reported targets separate. Record each row's comparability, uncertainty,
build/model identity and links. Keep C1, cohorts, direct benchmark and serving
distinct. Separate complete prompts from increments, TTFT from PP and
operator/profile time from owner elapsed time. The release walk has 128
frontiers and excludes capture, restore and prefix replay from PP/TG.
Investigate the 2K Q4 MTP row separately.

Freeze commit/diff, binary and model identities, toolchain/dependencies,
weights and revision, per-family encoding, actual dispatch, hardware,
firmware/runtime, OS, power/thermal profile, host/device memory, KV/RoPE,
physical inputs and output budgets, sampling/seed, capacity/frontier/chunk,
batch/mode, cache, warmups, repetitions and timer boundaries. Preserve raw
samples and commands. Repeat matched arms, retain the original aggregation,
and set tolerances from controls before evaluating the candidate. Seek another
verifiable pair if a historical peak lacks a receipt, leaving the original
lead unresolved.

### G01.B · Repair existing paths

Start with the smallest discriminating case. Rule out timing, binary and
dispatch mismatches, then locate last good and first bad with equivalent
protocols. Bisect if those endpoints support it. Use measured clues to isolate
provider/flags, attention, MoE, weights, memory, copies, synchronization, cache
or CPU owner gaps. On Halo verify HIP memory reporting, register-versus-copy
selection and fallback. The prior >16 GiB BIOS VRAM anomaly is a hypothesis.
Keep BIOS unchanged. Save a corrected matched point with original scheduling
before changing server policy. Distinguish numerical controls, task quality,
profiling and throughput. An editorial explanation requires matching data.

Spark follows [SP01–SP18](../DGX-SPARK.md). Identify the exact route among
affine4/group32, ModelOpt/NVFP4/FP8, Python/Triton and Antirez
IQ2_XXS/Q2_K/Q8/F16/F32/BF16. Preserve the reference execution structure,
licensing, tensor identity and independent PP/TG selection. Treat changed
numerics and routing as separate signals. Honor exactly 2,048 physical IDs,
chunk 2,048 and identical output lengths for prescribed gain comparisons.
Keep historic 8K/64K/128K rows separate. Finish required implementation
through SP18 before the overall comparison. Log separate porting gaps,
qualification and unresolved paths even when code builds.

### G01.C · Exclusive cold prefill (ECO-SCHED-02-P0)

**Parent** [ECO-SCHED-02](ECO-REQUIREMENTS.md#g04--batching-exact-reuse-and-observability)
remains a P1 latency and demand evaluation. This child is a P0 owner decision
with separate commit, tests and measurements from the C1 repair. Current
FAIR is default. SWEEP and FAIR are controls. The owner's preliminary CPU
provider fixture with six ready decodes and two cold prompts A/B (eight
tokens each, chunk two) reported A2, B2, A4, B4, A6, B6, A8, B8 and seven FAIR
or three SWEEP decode batches during incomplete prefill. Both reached eight
rows. Reproduce in-project with real core and a synthetic provider before
using it as a control. This is a scheduling observation.

1. Admit one eligible cold prompt FIFO per inference instance. Drain the
   already dispatched batch safely. Acquire exclusivity before the first
   chunk and retain it across all chunk gaps, region work and async tickets
   until the complete prefill retires safely. Forbid a second cold prompt
   advancing and any new decode in that interval. Let kernels finish. Verify
   the actual server path.
2. Resume normal multiuser decode batches outside the cold interval. Preserve
   up to eight eligible sequences under max-active, model/backend, memory and
   demand credits. The current base default is one, with eight configurable
   slots across preparation, queued and active work. Preserve a distinct HTTP
   limit and ordinary ninth-request `429 queue_full` at saturation.
3. Classify requests after validating actual live/RAM/SSD state reuse. A full
   hit needs no prefill. The owner interpretation also exempts the new suffix
   after genuine partial reuse from cold ownership. An enabled cache, miss,
   failed restore or replay from zero does not qualify. A hit cannot waive
   another prompt's ownership. Exempt work must obey resource/provider rules.
   Decode stays paused while any cold exclusive interval remains active.
4. Preserve HTTP/SSE ordering and buffers, backpressure, stop, deadlines,
   cancellation, KV, telemetry and owned credits. Support completion, error,
   cancellation and disconnect with safe retirement and recovery. No loop
   polling, network-loop blocking or duplicate model. Resume eligible decodes
   after release even with cold prompts queued. Document fairness between
   complete cold intervals and preserve fatal-error semantics.
5. Exercise six decodes plus two different cold prompts spanning at least
   three chunks, seven plus one, eight cold prompts, eight decode rows,
   ninth-request saturation, mixed cache, actual full and partial hits,
   misses, failed restore, slow client, cancellation in the middle,
   recoverable failure and async path where supported. Include AR and
   supported MTP. Use stable IDs, lossless traces, reuse/ownership reasons
   and ordered chunk events. Require zero new `DECODE_BEGIN` and zero other
   cold advancement inside the complete ownership interval. Verify resume
   and no credit loss. Previously buffered SSE is not new execution.
6. Compare FAIR, SWEEP and the new path under identical loads, including
   staggered arrivals. Measure PP, per-user/aggregate TG, TTFT, ITL
   p50/p95/p99 with adequate samples, queue wait, maximum pause, completion,
   memory, fairness and cancellation. Explain tradeoffs, including the
   intentional cold pause. Preserve historical fixture expectations in
   diagnostic modes.

### G01.D · Qualification and reporting

Child **ECO-P0-03-POINT** requires a brief gfx1150 checkpoint after shared
changes. Compare original Point load, selected GPU path, output, memory, PP
and TG with the same Point baseline. Preserve gfx1151 guards until qualified.
Use the canonical Point weight/backend profile, distinguish per-user from
aggregate C8, and keep Point outside the pool. If unavailable, record pending
evidence and finish the other platforms. No standalone Point tuning campaign.

Repeat affected Halo Q2/Q4, AR/MTP and C1/multiuser cases. Qualify Spark within
its supported SP matrix. Keep independent task quality, output integrity,
numerical tolerance, lifecycle and resource checks. Investigate token drift
under the component contract. Use focused sanitizers for lifecycle/parser
risk and one integrated performance campaign after focused checks.

Compare Pages revisions with README, installation docs and data origin.
Preserve existing navigation, English tone, identity, tables, graphs and site
history. Label release/master and develop correctly. Make total versus
incremental PP, historical Spark, Point and admitted capabilities explicit.
Prefer a shared data source and an automated consistency check. Produce a
navigable preview/build with links, desktop/mobile layout, axes and
denominators checked. Publication requires separate authority.

**Exit:** A before / published / after table per P0 case with rates, spread,
correctness, commit, command and raw links. Demonstrate cause or a documented
measurement mismatch. Confirm repaired regressions meet prefixed criteria.
Prove scheduler, cache, Point and publication-source consistency. Preserve
negative results and leave outstanding mandatory evidence open with the
precise unblock step.

## G02 · P1 · Codex as a local primary agent

**Requirements:** ECO-API-01, ECO-API-02, ECO-API-03. **Extension:** CODEX-LOCAL.

> /goal G02 Synapse-LIE. After G01 qualify a LIE-served model as the primary model in Codex CLI. Verify Responses, streaming, tools and continuation on an authorized node. Provide a user profile, an isolated edit-and-test fixture, capability matrix and explicit incompatibilities. Update evidence and Resume here. Stop at this milestone.

Discover the installed version, actual model list, provider and wire protocol.
Qualify Responses streaming and errors, cancellation, multi-turn input,
`include`, `text`, `reasoning`, `prompt_cache_key`, `client_metadata` and
`stream_options` if emitted, plus correlated results by `call_id`, native and
custom tools, schemas, and local compaction including remote-only requests.
The intake inspected Codex 0.172.0-alpha.2 and retained a failed read-only
attempt. That version and attempt do not identify the owner's installed CLI.
The pinned client emits `client_metadata` and
`include: ["reasoning.encrypted_content"]`. Audit what the actual client needs
against the existing LIE parser. Choose a native extension or isolated adapter
according to the measured gap. Treat optional fields, enforced semantics and
explicit rejections individually. Use sanitized fixtures.

Prove one interactive and one `codex exec` turn with a confined project read,
patch, test, tool result and final response, plus resume and cancellation.
Record model/version, context, profile, latency and faults. The client's
existing permissions govern tool effects. Supply a user-scoped
`~/.codex/synapse.config.toml` example if supported, dedicated provider, checked
`base_url` and `wire_api = "responses"`. Keep default Codex available and
cloud credentials out of local requests. Qualify compaction separately from
Chat Completions and Pi support.

[Examined client](https://github.com/openai/codex/blob/3abf31016e5dce07567454292571151829135df0/codex-rs/core/src/client.rs#L1330-L1398) ·
[LIE parser](../../src/responses.c) · [Codex profiles](https://developers.openai.com/codex/config-advanced/) ·
[Config reference](https://developers.openai.com/codex/config-reference/).

## G03 · P1 · Primary agents, delegations and exclusive benchmarks

**Requirements:** POOL-A, POOL-B, POOL-C, POOL-D, POOL-E, POOL-F. Depends on G01
and the needed compatibility from G02. These six additions are outside ECO.
They route jobs, while G14 studies distribution of inference itself.

> /goal G03 Synapse-LIE. Implement the authorized two-Spark and Strix Halo pool with benchmark reservations, sticky routing, automatic and fixed-node primary profiles and MCP delegation to Codex or lie-agent workers. Demonstrate two concurrent workers on distinct nodes and an isolated benchmark on the third, plus release, recovery and failures. Preserve the frozen Spark deployment. Update evidence and Resume here. Stop at this milestone.

| ID | Acceptance |
| --- | --- |
| POOL-A | `codex -p synapse`, `codex -p spark156`, `codex -p halo157`, `codex -p spark158` or compatible documented invocation, plus standard Codex. Explicit profiles reject reserved nodes with no hidden failover. |
| POOL-B | Validate inventory and mDNS candidates. Expose live model, backend, revision, memory/capacity, occupation, thermal state, queue, availability, affinity and reservations. |
| POOL-C | One benchmark owner per node. Atomically reserve before drain and stop new assignments including explicit profiles. Prove restoration before reopening. |
| POOL-D | Explicit MCP server mediates primary OpenAI delegation to independent workers. Inventory, submit, inspect status/result, cancel and manage restricted reservations. Suggested tool names `list_nodes`, `list_models`, `spawn_local_agent`, `agent_status`, `agent_result`, `cancel_agent`, `reserve_node`, `release_node`. |
| POOL-E | Two executor paths, `codex exec` local provider/JSONL and `lie-agent REMOTE` Chat Completions/JSONL. Preserve job/session identity, budgets, deadline, checkpoint, redacted logs and verifiable result. Bound delegation depth. |
| POOL-F | Least-privilege read-only jobs. For parallel changes assign disjoint files/worktrees, base, test and review owner. The area owner integrates verified changes. |

Record an ADR for a CPU coordinator independent of the inference GPUs.
Evaluate existing modules and an optional independent host. Keep routing,
shell/tool execution, inference and reservations distinct. Start with
coordinator-local tools and remote inference. Any remote executor must be
authorized and isolated, with effect locality recorded. An MCP client alone
does not expose server tools. For local primary and children verify common
provider/model alias handling. For OpenAI primary verify independent MCP
workers, because native subagents in the intake inherit their provider.
Preserve session prefix/model; failover requires compatible model and valid
history, with prior effects reconciled and no promise of KV migration.
Default to one managed job per node pending workload-specific capacity proof.

Use discovery, readiness and `/v1/models` with the coordination registry.
Represent available/agent/draining/reserved/benchmark/restoring/failed/offline
states or equivalent. Handle heartbeat, owner identity, expiry, coordinator
loss and double reservation. Exclude uncertain nodes. Freeze admissions,
drain/checkpoint managed jobs, transfer a primary's control path before
stopping its owned service, and verify processes, resources and thermals.
Restore only known managed state and prove readiness plus a useful turn.
Keep the frozen reference deployment intact.

Demonstrate an interactive local primary, an OpenAI primary submitting and
receiving a worker result, two workers on different nodes and exclusive bench
on the third with an isolated control. Qualify cancellation, fault, restart,
total unavailability, post-compaction resume, idempotency, recursion limits
and restoration. Surface assignments, queue, token/time, memory/cache,
idle, reservations, refusals and restoration through Actuator/Prometheus.
Separate simulation from three-node evidence. Report excluded nodes with reason.

[Discovery](../reference/agent/DISCOVERY.md) · [REMOTE execution](../guides/agent/INFERENCE.md) ·
[Subagents](https://developers.openai.com/codex/subagents/) ·
[Noninteractive Codex](https://developers.openai.com/codex/noninteractive/).

## G04 · P1 · Batching, exact reuse and observability

**Requirements:** ECO-SCHED-01, ECO-SCHED-02, ECO-CACHE-01, ECO-OBS-01, ECO-OBS-03.

> /goal G04 Synapse-LIE. Qualify native batching, AR/MTP, exact prefix/generated frontier reuse and decode latency under long prompts on real workloads. Complete Actuator/Prometheus signals and dispatch attribution. Preserve the P0 cold policy, backpressure, cancellation and counter consistency. Update evidence and Resume here. Stop at this milestone.

Evaluate each model/backend with C1 versus admitted cohorts, actual batches
versus alternating sessions, AR versus speculation, real hybrid-state hits
versus cold. Count proposed, verified, accepted and rejected tokens with each
shared cost once. Reconcile dispatch evidence, timeline, snapshots and bounded
metric labels. Measure TTFT, ITL, waits, pauses, cancellation and memory.
Separate diagnostic instrumentation from real rates. Record excluded
combinations and recommended profiles. Keep FAIR and SWEEP controls.

## G05 · P1 · Original memory, restart and compaction

**Requirements:** ECO-MEM-01, ECO-MEM-02, ECO-MEM-03, ECO-MEM-04, ECO-MEM-05, ECO-MEM-08, ECO-MEM-09.

> /goal G05 Synapse-LIE. Extend the lie-agent journal with search, original turn retrieval and export, exact token counting and checkpoint/branch work within LA14–LA16. Qualify restart and repeated compaction with pending effects. Then test JEV-like selection against a quality/cost baseline with originals recoverable. Update evidence and Resume here. Stop at this milestone.

Reuse SQLite journal, artifacts, hash projections and transactional publication.
Provide bounded search/intervals/export over session, branch, sequence, role
and source. Preserve `read_artifact` for large results. Keep durable text,
rebuildable index, active context and inference state separate. Local counts
use actual tokenizer/template with tools, media, framing and output reserves.
Label remote estimates. Audit LA15 first, preserving related LA14/LA16
responsibilities. Verify late corrections, initial facts, failed approaches,
tool bundles and pending effects after repeated compaction, restart and fork.
Use independent correctness witnesses. Protect uncertain effects against
duplication or loss. Baseline memory before selective pruning. Preserve
protected intent/instructions, critical facts, tool bundles and effects.
Selection keeps literal text, drops excluded context and retains originals
in durable history. Measure false drops, retention and whole-task cost
versus summaries. Accept, defer or reject selection with evidence.

## G06 · P1 · Qwen4 reference

**Requirements:** ECO-MODEL-01.

> /goal G06 Synapse-LIE. Integrate and qualify Qwen4-35B-A3B BF16/Q4 from verified ds4 structure and existing LIE paths. Prove tokenizer, template, tools, quality, memory and PP/TG per backend while preserving previous model results. Update evidence and Resume here. Stop at this milestone.

Check Qwen4Exp and actual architecture before claiming reuse. Record pins,
licenses/notices, dependencies and delta. Verify shapes, n-gram/PLE, routing,
memory, RoPE, sampler and draft head. Identify all tensor precisions,
including Q4 limited to routed experts where applicable. Test multi-turn tools
and planted facts. If full BF16 cannot fit, identify a trustworthy reference
elsewhere. Keep per-backend scope explicit and Q2 for G07.

## G07 · P2 · Qwen4 Q2 and reproducible manifests

**Requirements:** ECO-MODEL-03, ECO-MODEL-02. Depends on G06 reference.

> /goal G07 Synapse-LIE. Create reproducible manifests and a Qwen4-specific Q2 recipe after the BF16/Q4 reference. Validate tensor preservation, calibration, quality, tools, memory, PP/TG and speculation. Update evidence and Resume here. Stop at this milestone.

Pin weights, tensor selection, calibration, group/mixed precision, n-gram,
router, draft and conversion steps. Compare upstream converter, document
replay command/seed/input identity, keep calibration and evaluation datasets
distinct and measure equivalent QA and speed. Retain negative results and
diagnose degraded quality before recommending defaults.

## G08 · P2 · Summaries, retrieval and continuity

**Requirements:** ECO-MEM-06, ECO-MEM-07, ECO-MEM-10, ECO-API-04, ECO-API-05. Builds on G05.

> /goal G08 Synapse-LIE. Extend verified memory with separate summarizer, semantic retrieval/reranking, transcript portability, interrupted-turn recovery and durable HTTP retention where required. Prove accurate sourced recovery, adequate answer budget and no repeated effects after restart. Update evidence and Resume here. Stop at this milestone.

Compare lexical and semantic retrieval on sourced facts and corrections.
Keep summarization optional, isolated and separately budgeted. Separate text
export/migration, executable state and KV portability. Reject incompatible
resume. Specify retention duration, cancel semantics, bounds and record
rebuild. Verify replay, interrupted tools and answer space with reasoning.

## G09 · P2 · AMD NPU helper services

**Requirements:** ECO-NPU-01, ECO-NPU-02, ECO-NPU-03, ECO-NPU-04, ECO-NPU-05, ECO-NPU-06.

> /goal G09 Synapse-LIE. Qualify optional Halo NPU decision, embedding and reranking services. Admit JEV-like policy only if verified. Measure quality, whole-task benefit, GPU interference, RAM, bandwidth and power. Add bounded admission, fairness, fallback and failure recovery. Reserve cooperative prefill for research. Update evidence and Resume here. Stop at this milestone.

Pin device, firmware, driver, XRT and actual compatible models before
configuration work. Separate upstream/fork, Loom and documented decision
products. A JEV-shaped endpoint or fork plugin does not establish upstream
JEV support or available TypeSafe weights. Calibrate scores and thresholds
per judge and length. Compare separate service cost, task quality/latency
and overlap to controls. Bound queues, retries and restart behavior, distinguish
worker failure from host hang, and qualify Point separately if pursued.

## G10 · P2 · Layered cache and concurrent workload

**Requirements:** ECO-CACHE-02, ECO-CACHE-03, ECO-CACHE-04, ECO-CACHE-05, ECO-CACHE-06, ECO-SCHED-03, ECO-SCHED-04, ECO-OBS-02. Builds on G04 and G05.

> /goal G10 Synapse-LIE. Qualify coalesced in-flight prefixes, useful shared pages/copy-on-write, live/RAM/SSD state and handles, pressure admission and workspace reclamation. Preserve isolation, exactness and P0 scheduling. Measure successful work within latency targets. Update evidence and Resume here. Stop at this milestone.

Validate references, lifetime, pressure and revocation before sharing or
suspension. An in-flight prefix waiter becomes a hit only after valid state
publication. Key namespaces by model/revision, tokens/template, precision and
relevant request identity. Exercise cancellation of producer/consumers,
corruption, capacity, shared resources and restart. Distinguish goodput from
unqualified throughput under short, long and mixed loads.

## G11 · P2 · Model lifecycle, provenance and Loom kernel

**Requirements:** ECO-MODEL-04, ECO-EXT-01, ECO-EXT-02.

> /goal G11 Synapse-LIE. Add resource-governed model load/unload, trace ABI/component/licensing/assets and compare one selected Loom kernel against the existing profiled path. Record a measured adoption or rejection decision. Update evidence and Resume here. Stop at this milestone.

Separate local model lifecycle from G03 node routing. Check budgets, refusal,
hot changes, in-flight work, recovery and asset identity. Evaluate one
compiled operation under existing ownership, including layout, conversion,
transfer, synchronization, quality, process coexistence and end-to-end benefit.
libamdf/ROCr restrictions are runtime-specific. Full Loom adoption is separate.

## G12 · P3 · Advanced state and cooperative prefill research

**Requirements:** ECO-CACHE-07, ECO-CACHE-08, ECO-NPU-07.

> /goal G12 Synapse-LIE. Evaluate approximate post-compaction reuse, active-context offload and cooperative GPU/NPU prefill separately. Demonstrate matched evidence or verified blockers and decide each hypothesis using quality and whole-operation costs. Update evidence and Resume here. Stop at this milestone.

Use fresh prefill/recovery controls for moved segments. Separate retained
prefixes, live context paging and direct I/O. Select one profiled GPU/NPU
operation and include conversion, transfer, synchronization and contention.
Keep the exact fallback and avoid universal promotion from a microbenchmark.

## G13 · P3 · Optional model/media/runtime capabilities

**Requirements:** ECO-MODEL-05, ECO-MODEL-06, ECO-MODEL-07, ECO-API-06, ECO-EXT-03, ECO-EXT-04, ECO-EXT-05.

> /goal G13 Synapse-LIE. Qualify model/backend sleep-wake, LoRA, steering, result classification, vision/documents, asynchronous media and a possible Loom adapter as independent extensions. Distinguish shipped behavior from research. Update evidence and Resume here. Stop at this milestone.

Track independent exits and qualify existing paths first. Prove LoRA isolation
and cache identity on one family. Split ASR, TTS, image and video lifecycle,
limits, output, cancellation and QA. Classifiers require false-positive/miss
metrics and explicit observe/block modes without delegated authority. Pin
Loom SDK/package and qualify state ownership, batching, cancellation,
lifecycle and coexistence before use. RESEARCH may close with an evidenced
rejection. EXTEND requires evidence of the delivered product scope.

## G14 · P3 · Two-Spark inference distribution

**Requirements:** ECO-DIST-01, ECO-DIST-02, ECO-DIST-03.

> /goal G14 Synapse-LIE. Compare two-Spark replicas and model parallelism. Then evaluate prefill/decode disaggregation and remote shared state against complete controls. Measure traffic, latency, fit, quality, rebuild and failure. Preserve unauthorized services. Update evidence and Resume here. Stop at this milestone.

Measure actual transport, pin software/model/encoding, bound network use and
namespace/synchronize transferred KV. Compare full single-node and replica
baselines. Run on both nodes only with coordinated windows consistent with
the frozen Spark deployment. Qualify node failure, invalidation and rebuild.
Adopt, defer or reject each separately and keep the distributed path optional.
