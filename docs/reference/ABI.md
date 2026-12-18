## 2026-12-18 — Shared Halo target prompt

The guarded gfx1151 provider selects ordinary text prefill independently
of predictor availability. The C1 attention option is separate from the
AR-only F16 decode stack. F32 mask, context, Q2 wave keys, Q4 late GDN,
Q2 Panel16 and both residual routes use the same conditions with either
decoder. The 4,096-position short key prefetch remains enabled. The
Q4 extended profile remains opt-in for both. C8 retains isolated cold
turns and its existing admission and resource checks.

Prompt execution still has to publish the final target state. Lazy
sessions keep the bounded hidden tail and record the next predictor
position. The normal Qwen provider removes the upstream prompt
predictor call and its cursor prerequisite during source composition.
There is no lazy/eager runtime switch. Only the private full-replay
experiment composes the upstream call with its own KV-only semantics.
The first decode consumes the frontier. The decode verifier,
correction, session byte budget and MTP checkpoint payload are distinct.
The numerical identity includes a hash of the shared prompt recipes.
The old MTP-only panel, residual and attention switches no longer
control these routes. Old prefixes must miss. Existing decode options
continue to distinguish incompatible snapshots.

This contract covers the default F32 Halo provider. Separate full
predictor replay experiments, the fixed-surface compact-last-row build,
Point and the CUDA reference engines require their own qualification.

## 2026-12-18 — Diagnostic Q8 MTP output projection on gfx1151

The HIP C entry `lie_hip_qwen_q8_target_output_biased` uses the same
C17 plan, device pointers, stream and status convention as
`lie_hip_qwen_q8_target_output`. Both require Q8_0 weights with
K=6144, M=2560 and 9–16 target rows. The caller owns an already
quantized input and the output until stream completion. No allocation
or synchronization is added. An invalid direct request fails.

On the guarded build, `LIE_DIAG_QWEN_BATCH_Q8_OUTPUT=gufo` selects
the biased single tile in Q2 or Q4 target verification for eligible
SSM/attention outputs. Value `1` retains the earlier Q2 matrix control.
Unset, unsupported shape or other mode keeps the ordinary dense path.
This changes neither the prompt selector nor AR, draft or sampling policy.
No public server option or default changes.

## 2026-11-24 — Shared streamed-region execution ABI 2

`lie_core_options.expert_stream` configures the explicitly enabled,
core-owned expert cache. Rebuild callers that allocate this options
structure. The ordinary resident executor options are unchanged.
When streaming is requested, a capable provider accepts the versioned
`lie_model_load_options` envelope. It publishes its source catalogue
and resource budgets before initialization of resident operands.

For core-owned streaming the owner reads the first execution snapshot
before exposing `LIE_READY`. The core publishes the admitted slot and
byte budgets with the ready state under one gate. A failed initial
snapshot fails admission. Stopping and failed workers expose no
available stream.

`lie_region_resources.max_window_keys` gives the provider's maximum
number of routes per submission. The core copies the entire ordered key
list and bounds its submissions by both cache and scratch capacity.
After cancellation, a submitted window reaches `advance` only
after numerical completion and last-consumer retirement. The provider
retires any remaining local submission metadata and returns
`LIE_CANCELLED`. The call releases its pinned input only after this
transition. Explicit fault drains retain owners until proven retired.

## 2026-11-22 — Generation policy ABI 10

`lie_generation_policy.recover_reasoning_eos` enables recovery after a natural
stop with at least one reasoning token in an open frame. The core requires
a complete token boundary outside any partial closing marker, a validated
separator and room for at least one answer token. It resumes the same provider
sequence once. Client stop matches, output exhaustion, already closed frames,
and required-answer or explicit tool/format policies retain their own handling.
When both recovery flags are set the wider policy applies. Only the narrower
policy needs a hidden-object scanner. Rebuild callers allocating the generation
policy and model profile.

## 2026-11-21 — Generation policy ABI 9

`lie_generation_policy.recover_reasoning_draft_eos` enables per-job recovery
for ordinary text chat with thinking and native end-of-turn stopping. Rebuild
callers that allocate the generation policy or model profile. Explicit required
answer policies take precedence. A bounded JSON object must finish on the last
committed reasoning token. The budget must accommodate the model's full
separator and at least one answer token.

The additive owner-only `lie_sequence_resume_after_terminal(sequence, position, error)`
requires a sampled stop excluded from the physical history. The Qwen HIP adapter
checks the committed position before clearing the stop. The sampler, KV and
physical token history carry forward. Providers without the capability return
`LIE_UNSUPPORTED`. The core then publishes their ordinary stop.

## 2026-11-21 — Generation policy ABI 8

`lie_generation_policy.close_repeated_reasoning_object` opts plain thinking chat into the existing object-answer constraint and the adjacent-draft close. The server captures the setting on admission to the shared core. Each eligible job owns a bounded scanner until retirement. Raw completions, requests with tools, explicit response formats, and chat with thinking off bypass it. Rebuild callers that allocate the generation policy or model profile. Forced close tokens use the existing provider and accounting contracts.

## 2026-11-21 — Generation policy ABI 7

`lie_generation_policy.reasoning_answer_reserve` sets the requested number
of generation slots after the provider's complete reasoning-close sequence.
`lie_model_profile` stores the reserve and its presence flag. Rebuild users
of these structures. Each thinking chat without an explicit reasoning budget
uses the policy captured at admission. After prompt preparation,
`lie_job_info.reasoning_token_limit` reports the effective cap. The request
ABI and provider's forced-token interface are unchanged.

## 2026-11-21 — JSON object in a plain thinking answer

Generation policy ABI 6 adds `require_reasoning_object`, initialized to false.
The startup profile stores the value and a presence flag. Rebuild clients that
allocate either structure. In executor ABI 7, a nonnull `required_answer_close`
with `LIE_FORMAT_JSON_OBJECT` asks the provider to recognize the first object
after that marker and permits surrounding prose. The C17 composition imports
the provider's existing object grammar. Explicit JSON response formats have a
null marker pointer in this field and keep the existing response-format grammar.

## 2026-11-21 — plain thinking answer policy

Generation policy ABI 5 adds `require_reasoning_answer`, initialized to false.
Executor ABI 7 adds a trailing borrowed `required_answer_close` pointer to
`lie_generation_constraints`. The provider compiles the model-specific
marker during sequence configuration. The profile has two new trailing
boolean fields for this setting and its presence. Rebuild native providers
and callers together. The shared core validates the executor ABI at model
admission. The persisted KV representation and HTTP request schema are unchanged.

## 2026-11-21 — named effort in startup profiles

`lie_reasoning_set_effort` sets the mode and effort together on a
`lie_reasoning_options` value. An invalid name returns `LIE_INVALID` and
preserves the destination. The startup configuration structure
`lie_model_profile` gained two trailing fields, `reasoning_effort` and
`reasoning_effort_set`. Native consumers that embed or allocate the profile
or its enclosing configuration must rebuild with the updated header.

## 2026-11-14 — additive cache-anchor store entry, unchanged layouts

`lie_store_write_anchors` adds capture-local protection of stable and exact
complete-input records to the existing bounded asynchronous store ticket.
`write_prompt`, `write_ex` and `write` keep their old signatures and delegate
without an extra anchor. No public structure, executor/state ABI, KVC wire
version, model/provider ownership or metrics layout changes. The core uses this
same policy for HTTP and bench; generated captures can be skipped under quota.
[R1077 native HOST qualification](../development/validation/mini-cache-native-boundaries-retention-host-r1077-2026-11-14.json)
is not original-weight numerical or performance qualification.
The subsequent [R1079 actual-weight RAM comparison](../development/validation/mini-cache-native-partition-original-result-r1079-2026-11-14.json)
passes the current cache numerical/reuse contract with the same ABI and unchanged
numerical archives; this is not a task-quality or canonical performance result.

## 2026-11-10 — shared named reasoning effort parser

`lie_reasoning_effort_parse` is an additive C17 function. It accepts the exact
protocol spellings none/minimal/low/medium/high/xhigh; invalid text or pointers
return LIE_INVALID without changing the destination. The none spelling maps
to DEFAULT effort and requires the caller to select THINKING_OFF. HTTP and
server startup use the same mapping. Existing enums, structures, ABI versions
and default generation policy are unchanged. Named effort is a model prompt
policy and does not imply a fixed reasoning-token cap.

## 2026-11-07 — additive C17 prompt-budget observation

`lie/prompt_budget.h` defines version1 `lie_prompt_budget_info`, initialized by
`lie_prompt_budget_info_init`. `lie_core_prompt_budget_snapshot` validates the
version and complete structure size before copying the latest retired job's
observation under the existing core gate; invalid output headers remain
unchanged. It adds no pointer borrow, thread, tokenizer invocation or model
forward. Existing request/completion/executor/state ABI layouts are unchanged;
private core/job layouts require their normal coherent rebuild.

The preparation owner records the provider's required physical token count
and status, configured context, original explicit/automatic output request
and current output cap. BUFFER_SMALL may report a count larger than the prompt
allocation. Existing prepared-ID access stays invalid on such a refusal;
never use the requirement as a readable token array length. Non-counting
provider failures publish prompt_tokens_valid=false, not a fabricated zero.

Retirement publishes one bounded record even for early failures, with observed
false when preparation was not reached. The stable job ID must match any
separately sampled completion before correlation. Budget fit does not imply
successful inference or successful resource closure. No refusal, truncation,
automatic-output, cache, MTP, numerical or error-classification policy changes.

R875 compiles all43 current core sources in two configurations and runs eight
actual CPU fixture executables (normal and ASan/UBSan, LeakSanitizer enabled).
The seven budget cases include full/overflow prompts, explicit output refusal,
automatic clamping, opt-in truncation and a provider error; JSON and ABI
refusals and original scheduler/context regressions pass. Unchanged24 CPU
helper archives are digest-bound but not all sanitizer-instrumented. CMake
registers two focused CTests; actual CMake/CTest, final server link and live
original-model observations remain pending. This block is excluded from the
already frozen R874 capsule and active R871 server. No GPU qualification or
throughput improvement is claimed by these fixtures.

## 2026-11-06 — retained C++helper ABI and C17 ownership preserved

R819 shows an additional boundary:appending a private Moe argument removes
the old link symbol consumed by the untouched batch object. Preserve that
failed link rather than treating passing source tests as client compatibility.
R820 keeps all three legacy helper signatures as default-false delegates to
one new implementation. No numerical body or public C17 ABI is duplicated.
R821's actual full executor objects retain all61original strong exported
methods plus three overloads;all six clients link,13CTest/full images/member
review pass. This establishes host/link ABI compatibility,not actual GPU
selection or model performance. R757 remains selected.

## 2026-11-06 — Q8 caller semantics are an additional runtime boundary

R817 shows that policy admission and a linked key do not establish reached
execution:three admitted CU roles still execute native because their actual
callers omit the ordinary-AR argument. The frozen loaded-image gate rejects
the candidate before throughput tests. R818 repairs the private CPP/helper
header argument chain,keeping default false for other MTP/speculative/prefill
callers. Public C17 and the eight-argument numerical ABI remain unchanged.
Source-expression normal/sanitizer probes reproduce the old default-argument
failure;they mock the numerical leaf and do not establish actual model launch.
A fresh full matched model compile/header inverse/12CTest/image gate and a
separate actual GPU model gate remain required. R757 selection is unchanged.

## 2026-11-06 — actual selective Q8 host-delivery qualification

R816 compiles the shared C17 context/selector/admission and complete private
control/candidate executor/adapter. Actual imported HIP key/status/resource
and normal/sanitized ownership tests pass:10CTest,all40expected complete images
in each of six clients,unchanged selected archive members. Neither the kernel
body nor its eight-argument ABI is recompiled or changed. This proves host
delivery,not actual model launch,PP/TG or a normal-profile promotion.
[Actual build and remaining model witness](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-SELECTIVE-MODEL-BUILD-R816.md).

## 2026-11-06 — shared graph-body observation and private Q8 binding

The additive C17 `lie_gpu_graphs_current_body_route(stream)` reports UNKNOWN,
EAGER or CAPTURE only for the synchronous current creator-thread body and its
borrowed stream. Nested bodies restore the outer observation after return;
failed capture retirement remains owned but is not an active body. No backend
query, allocator, registry or owner reentry occurs. Existing graph/request
structures and `LIE_GPU_GRAPHS_ABI` are unchanged.

The private generic-Q8 model composition retains existing native call/fallback
and ordinary-AR semantics. Successful qualified submissions have additive
observed route12; only exact original-Q8 indexer key/query and shared-down
decode bindings admit it. Private pre-dispatch admission records policy13 in
their fingerprint; unadmitted observations, empty admission and late binding
are refused. Existing IDs remain unchanged. Normal R757 is not
rebuilt or promoted by source/host checks. Actual linked key/images, model
selection and model PP/TG remain required; see
[R815](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-SELECTIVE-CORE-CONTEXT-R815.md).

## 2026-10-31 — private HC packed-layout GPU qualification

The new qualifier reuses the C17 fixed-surface span/shape owner. Three
private four-pointer entries retain borrowed buffers/stream and32-byte ABI,
original F16 operands,ordered K16/F32 chains,SiLU and F32/RN-half outputs.
Actual graph checks observe each distinct grid and symbol before argument
decoding. All normal bench/server dispatch and public session/model contracts
remain unchanged;R680 numerical pass and performance regression do not admit
a production path. No new precision conversion or model packing.

## 2026-10-31 — Shared IQ2 caller actually model-qualified

R677 verifies R676's host-only native/candidate module residency in both arms
and the unchanged C17 borrowed-buffer/stream contract on original-model8K
profiles and PP2048/TG128 C1AR walks. All native tails/other dispatch geometry,
complete images and full outputs pass. This closes functional integration,
not normal performance admission:the private PP result has opposing order
signs and stays OFF. No public execution ABI/session/precision change.

## 2026-10-31 — Private IQ2 header-reuse model submission

The shared C17 `lie_qwen_iq2_header_reuse_model_submit` borrows the existing
feature-wide request/scope/bindings/stream after common executor admission.
Both eligible OFF/ON arms resolve the exact retained candidate module; accepted
failure never retries. Native tails and unsupported phase/context/shape paths
keep their existing owner. No public execution ABI,session signature,precision,
model format or normal default changes. Three focused CTests/sanitizers and
actual bench/server/captured links pass;original-model GPU/rate gate remains
open in R674. The host residency bridge has no device module.

## 2026-10-31 — IQ2 header lifetime actual GPU qualification

R673 verifies the unchanged original-format header lifetime on GPU:870full
array pairs,3264FP64,two graphs/384nodes/4608arguments,42refusals and actual
three complete images. Private same-feature protocol is explicit;normal model
ABI/selection remain unchanged. Keep exact object for later shared C17 model
delivery,not a production admission or model-quality result. All numerical
objects are reused without recompilation. No new lossy conversion or copy.

## 2026-10-31 — private IQ2 wide-header lifetime probe

The R671 qualifier-only entry preserves the existing C17 routed request and
borrowed binding contract, twelve numerical arguments, wave32/256threads and
the current wide128 geometry. The raw F16 header survives four BK2 fetches;
commit consumes it before the next fetch. No production ABI or selector changes.
Current control bytes/full metadata and other preprocessing modes are exact.
CPU transport and compiler checks do not qualify GPU arrays/graphs or timing.

## 2026-10-31 — current-model route observer qualification

R670 executes the existing R669 private C17 wrapper without numerical change.
One C1physical2048/chunk2048/TG1 shared-core request yields48bounded metadata
records;every count/state/expert-major map agrees with independent Python and
original C17 replay. Production ABI and concurrency contracts are unchanged;
this C1 diagnostic serialization is not a thread-safe production observation
API or a performance measurement. The actual wide128codeobject is observed;
the two identical image roles are not a complete loaded-module inventory.
NormalR654andMTPstate unchanged. No new GPUcopy/event/sync or model mutation.

## 2026-10-31 — current private C17 route observation,public ABI unchanged

R669 reuses the existing lie_qwen_route_prepare boundary and serializer;
no state structure,model route,scheduling/resource policy or production
callback changes. The private C1observer calls the original encoder once,
serializes only already-owned host counts/state/maps and preserves refusal.
It has a48-event/131072-byte bound,explicit overflow/log failure and no
production concurrency contract. It adds no GPU readback,event or wait.
Four CPU/sanitizer groups and the actual current host call binding pass;
all original archives/GPU code remain exact. Actual model capture is pending.

## 2026-10-31 — actual Q8 paired LDS qualification,public ABI unchanged

R668 verifies both actual3-pointer graph bindings,64threads,one output/CTA,
full loaded97-function image and full numerical outputs at both reached
shapes. This closes R667's separate GPU qualification gate. The complete
operator supplies no supported gain,so no model caller or normal selector
is introduced. Session/reactive/public provider ABI and stored weights stay
unchanged;the opt-in qualifier reuses original oracles and lifetime checks.

## 2026-10-31 — private Q8 paired LDS qualification,public ABI unchanged

R667 reuses the existing C17 vector shape policy,checked borrowed disjoint
Q8_0/Q8_1/output spans and actual three-original-pointer enqueue/error path.
Only a private qualification symbol and reversible LDS-layout recipe are
added. Its static24-byte frame,64threads,one barrier and current native
functions/metadata are verified;actual GPU/graph/model gates remain open.
No provider/session/reactive/metrics ABI,normal selector or stored weight
format changes. Product and scale stay F32;MTP and prefill remain native.

## 2026-10-31 — private SSM K32 qualification,public ABI unchanged

R664/R665 reuse the existing C17 SSM span/shape/alias owner and the complete
160-byte/12-argument HIP frame. Only an isolated compiler-unroll variant and
its qualification kind are added;no normal model selector,session state,
reactive completion owner,public provider ABI or production metrics change.
The shared fixed-row fixture routes2048 control calls to the exact current
fixed-grid enqueue and separate neighbor controls to the original dynamic
path. Complete arrays,graph functions/arguments and loaded images verify that
binding. Actual latency regresses,so the instance remains private OFF.

# Experimental transitional execution ABI 6

## Private reuse-aware Q2 shared model owner — R661

`lie_qwen_q2_reuse4_model_submit` uses LIE-owned routed request/binding types,
rows,ordinary-phase and candidate flags,and the borrowed stream. The C17 owner
reuses the existing exact ordinary-prefill policy and binding validation.
Both comparison arms pay the same candidate-module residency query;an accepted
submission failure is sticky with no native retry. No session,model tensor,
scratch,graph lifetime or public execution-ABI layout changes. The new entry
exists only in explicitly enabled private qualification builds. The numerical
entry is the exact retained13-argument/100-byte R660 object. All clients link
the same owner and fatbin;actual model launches remain a separate pending gate.

## Private reuse-aware Q2 qualifier — R659

The private `lie_qualify_q2_reuse4` entry reuses the existing C17 routed
plan/binding/error owner and the same 100-byte private frame: original12
arguments followed by a typed uint32 descriptor count. The public execution
ABI remains6. Expert equality is evaluated from current device descriptor
contents per physical group; no new mutable host state or borrowed buffer is
added. The fixture preserves addresses while changing descriptor order between
graph replays. CPU/static checks pass; actual GPU contents/replays, loaded
images and timing were pending at that checkpoint. R660 subsequently verifies
all three changed-descriptor GPU graph replays,complete arrays,typed count and
both complete actually loaded images. This remains a private numerical ABI,
not a normal-model admission or a public execution-ABI change.

## Private Q2 coordinate qualifier — R657

There is no change to the public execution ABI, routed request/binding contract
or normal model dispatch. The standalone `lie_qualify_q2_grid4` fixture reuses
the shared C17 exact-shape plan and validation. Its private numerical kernel
keeps the original 12-argument prefix and appends one uint32 descriptor count;
the checked device frame is 100 bytes, without implicit HSA grid arguments.
The native control remains byte-identical. CPU/static qualification does not
establish actual GPU numerical correctness, runtime image selection or speed.
R658 subsequently verifies complete GPU arrays, all original borrowed argument
values, the typed 13th count, graph edge/replays and both full loaded images.
Its timing is routing-dependent; this private frame is not a public model ABI
or a normal-dispatch promotion.

## Shared automatic SSM traversal — R654

The additive C17 `lie_qwen_ssm_grid4_fixed_plan` shares the existing checked
2048-row tensor/span owner. `LIE_QWEN_F16_CONV_GRID4_FIXED` is appended after
all existing route values; the32-byte projection plan layout is preserved.
Normal optimized gfx1151 builds select the qualified traversal without an
environment override. Existing tail/tile/native fallbacks and sticky enqueue
failure remain. The same owner links once for bench and server; numerical
argument frames, session/KV/reactive state, metrics and public execution ABI6
are unchanged. CPU/sanitizer, CMake binding, actual HIP compilation and three
links pass. R655 now verifies actual automatic original-model launches,
loaded images, outputs and PP/AR guards, selecting normal R654. No ABI or
numerical argument changes accompany that qualification.

## Shared automatic HC panel selection — R648

The additive C17 `lie_qwen_hc_up_panel_mode_resolve` selects the qualified
load-once mode. Normal builds ignore diagnostic environment settings; internal
comparison builds retain the strict parser. Existing mirror options, tickets,
views and enum values are unchanged. Actual original/uploaded F16 identity,
target, memory and ordinary-2048-row consumer checks still apply. Bench and
server share this model owner. No numerical argument, session/KV/reactive
contract, metrics schema, CLI option or public execution ABI version changes.
R648 verifies current source generation, host contracts, three product links
and all 37 complete unchanged GPU images. R649 completes its actual normal
model/launch/performance qualification; R655 preserves the HC route while
qualifying the subsequent SSM traversal. These are separate delivery tests.

## Private shared immutable weight mirrors — R645

The additive C17 `gpu_weight_mirror_owner.h` version1 contract extracts the
existing Q2 model lifetime into one format-neutral owner. The Q2 public names
remain typed policy wrappers/aliases with their previous options, view, info
and ticket layouts. Q2 retains its 48-slot policy; the common owner can also
hold the separate original-F16 HC inventory. Preparation validates registered
source extents, completes on the source-compatible queue before publication,
then seals immutable descriptors. Borrowed executor/graph tickets prevent
mirror retirement and source-root release. Failed preparation or close keeps
resources for explicit cleanup; no failed consumer is retried natively.

`gpu_weight_mirror_budget.h` shares the previous integrated-host reserve,
future-session and deferred-scratch accounting. HC adds an original-F16-only
source policy; it does not accept F32/BF16 narrowing. Its two private model
modes pay identical preparation/residency and borrow lifetimes. Original
DeviceTensor/DeviceMixer/DeviceLayer layouts stay exact; private model and
executor metadata is appended and their actual constructors/users recompile.
Bench/server/captured link the same C17 owner and exact qualified numerical
images. Forward lookup is device-free over a sealed source-address index.

Public execution ABI6, session/KV/reactive state and metrics schemas do not
change. R645 is CPU/source/link qualification only; original-model memory fit,
actual device launches, outputs and PP/TG are the remaining GPU milestone.


## Private shared attention staging model entry — R640

The additive C17 borrowed view preserves the qualified historical private ABI:
112-byte descriptor, 60-byte plan, exact checked field offsets/alignment. The
old typedefs and plan entry remain aliases/shim to one owned validator. A new
scalar request validates ordinary prefill and existing late-V/scratch/context
bounds; the shared submit owner validates loans, equal residency and exactly
one enqueue. Accepted failure never retries another producer. No C++ class,
session signature, CLI/HTTP contract, metrics schema or public ABI version
changes. Both clients link the exact retained R639 GPU object. Host tests and
builds pass; actual model dispatch/residency/performance remain pending.

## Private short-prefill Q2 policy — R558

Additive C17 mode resolution and consumer-context eligibility reuse the shared
kernel_plan frontier/overflow contract. Inputs are the existing actual core
prefix,chunk,capacity and ordinary-prefill facts;no retained duplicate counter.
A private build may select short-prefill by default;normal builds remain OFF.
Explicit diagnostic full/prepared-native/short overrides are strict and read
only at model finish. Allfive C++class users rebuild coherently;no class-layout
or public ABI version change. Actual model/launch/normal-plan guards are pending.

## Private matched Q2 residency control — R556

The additive C17 model-mode parser accepts disabled,prepared-native and panel
qualification states,with strict unknown inputs disabled. Model finish reads
the private environment choice once. Both resident states use the same typed
source validation,48packs,byte budget,immutable owner and executor loan. Only
the eligible consumer differs. Bench/server/captured rebuild all class users
against this one binding;no public CLI/HTTP or external ABI version changes.
The prepared-native control is host-qualified and R557verifies the actual
three-state GPU comparison through8K;R555panel launches/successful model retirement are qualified,
but that observed whole-model performance does not admit a normal default.

## Private shared Q2 model binding — October29,2026

`qwen_q2_panel_model.h` separates stored tensor K768 from logical consumer FF640.
Its C17 validator and memory plan refuse before allocation on swapped dimensions,
unknown observations,overflow or insufficient headroom. Reserve calculation uses
the existing `memory_live` contract. No original kernel arguments or numerical
body change;the saved R551 pack/consumer C ABI is reused directly.

The private model adapter prepares/seals once after executor allocation. Five
C++ class users are rebuilt together. The executor acquires the view loan at
finish and drops it only after successful resource close;the original Model
live-session guard closes sessions/graphs before executor/model retirement.
Normal builds do not select this private path. Public CLI/HTTP,session/KV and
reactive ABIs are unchanged. R555 verifies panel model launches/fit/successful
retirement;normal performance admission and real-device fault gates remain open.

## Private Q2 panel lifetime contract — October29,2026

`lie/qwen_q2_panel_owner.h` defines an additive,version1 C17 host contract.
An empty matching-device/queue child resource root transfers only on successful
open;the owner pins the original model root until all mirror cleanup succeeds.
Original Q2_K2560x640/stored768/512expert descriptors retain330301440bytes per
mirror;no numerical arguments,coefficient representation or decode order change.
Preparation publishes a view only after successful pack and queue completion.
Seal freezes pointers and generations. Owner/generation/ticket loans outlive
every executor/graph use;close refuses them and retains failed cleanup for retry.
The additive resource-span query validates registered device/pinned extents
without reading their contents or establishing GPU accessibility/completion.

The common C17 source is in both the product and transitional-provider source
and fingerprint lists. Normal numerical selection and all public CLI/HTTP,
session/KV/reactive ABIs remain unchanged. R552 qualifies host behavior only;
R553/R555 extend actual model/root/caller qualification. Normal performance
admission and real-device fault/retry qualification remain open.

## Private packed indexer query chunk — December 4, 2026

`lie_qwen_indexer_packed_chunk_workspace` validates a full 2,048-query
binding with one borrowed 512-query score window. The full query and mask
spans participate in the disjointness check. The device position and the
pooled key prefix must already be published on the launch stream. The HIP
entry prepares that prefix once, then consumes it in four ordered slices.
Only the prepared key view is reused across slices. Query bounds, exact
refinement scratch and scores are sequentially overwritten. The caller
must keep the full binding and workspace live until stream completion.

The diagnostic is available when the packed F16 provider is built, and
the existing ordinary-prefill and frontier selectors still apply. The
selector can continue on the usual per-slice path before submission.
After selecting the chunk path, an enqueue failure terminates the
operation so partially published masks cannot be used.

## Private shared indexer model comparison — October 28, 2026

R517 adds a C17 reuse planner over the unchanged borrowed-span binding. It
validates the original binding once and changes only score-grid x for qualified
512-row subcalls. The existing model selector still owns phase, context and
native fallback. The private HIP entry retains nine score/eight mark arguments,
one stream and two ordered enqueues, with no allocation or synchronization.
Four/eight-query bodies share one module and exactly match R516 instructions
and metadata. A private process-static diagnostic selects the arm; normal builds
retain four queries without that override. No public CLI, session, KV, reactive
or client ABI changes. CPU/sanitizer launch recorders pass; actual model GPU
launch and throughput qualification are pending.

## Private complete indexer graph qualification — October 28, 2026

R516 keeps the9argument scorer and8argument mark ABI. The private C17 host
checker compares all captured values and exact launch geometry without reading
device pointers:51joint values/5edges,153timing values/15edges per context.
GPU arrays,changed-input replay and complete image/review qualification pass;
normal indexer selection and shared client/session/KV/reactive ABI are unchanged.
R517 subsequently builds the shared private model comparison; its actual
model GPU launch and default admission remain pending. Source/provenance:
`third_party/gufo/qwen-indexer-query-reuse8.json`.

## Normal HC delivery policy — October 28, 2026

R513 qualifies the R509 automatic normal body and selects its shared artifacts.
An internal build policy enables it only for optimized gfx1151 without either
HC private comparison. The unchanged C17 owner retains phase/context/shape,
borrowed spans,alias/epsilon validation and native fallback before enqueue.
No16argument/112byte numerical ABI,session,KV,reactive or public CLI changes.
Normal mode has no issue-fence environment read.32policy cases and7actual
CMake configurations qualify build admission;existing normal/ASan/UBSan/LSan
entry recorders retain all arguments/refusals. Actual normal runtime evidence
is through8K;R508same-body256K evidence remains a separate lineage. No HTTP
or all-cell AR noninferiority claim. R514's eight-query scorer is private
preparation only;the four-query indexer ABI and automatic choice are unchanged.

## Private matched-binary HC policy — October 28, 2026

R504 preserves the original binding and112byte/16argument kernel contracts.
The private diagnostic reads its exact-string override once before capture and
feeds the cached bool to the same C17 shape selector for either body. Normal
mode excludes that override. Actual-entry CPU/sanitizer recorders verify both
arms,invalid/empty/default values,all arguments/refusals/alias and stable policy
after environment changes. All24device functions/full metadata and existing
C17 archives remain exact. No new public CLI,session/KV/reactive ABI or GPU
qualification. Same-executable actual-corpus-walk qualification is pending.
R505now verifies that actual path through32frontiers/32full128-ID vectors and
16whole loaded HCimages. PP+0.226226%has opposing aggregate pairs;normal R482
remains selected until full-context/delivery qualification. Actual-walk ledgers
separate each restored suffix and TG128;readiness timestamps remain CPU row
completion data,not an H2D/GPU-ready signal. PLEwait/upload correlation is next.

## Private shared C17 HC variant selection — October 28, 2026

R502 adds an internal C17 enum/selector over the existing HC MoE binding;
no binding layout or16argument numerical ABI changes. The model caller owns
phase/context/storage eligibility. Shape selection does not validate GPU loans;
the unchanged shared enqueue separately checks spans, aliases and epsilon.
Actual model C entry and native256thread launch are preserved. Both build modes
exercise that production entry in normal/sanitizer CPU recorders. HIP sticky
error handling stays with the existing caller. No new scheduler/session/KV ABI.
Private build diagnostic is optimized-gfx1151-only and defaults OFF. Bench,
server and captured bench link identical numerical/core archives and fatbins;
runtime model selection and speed still require the planned GPU comparison.
R503 now verifies184actual replacements and unchanged other dispatch geometry,
all26frontiers/full128-ID witnesses and loaded images. The model observation
regresses PP2.870%/ARguard1.163%;the private path remains unselected. No ABI,
session,KV,reactive or task-quality change is inferred;same-binary isolation
is required before a further performance/default decision.

## Private clock-free HC issue-boundary control — October 28, 2026

R500 retains the original112byte/16argument HC MoE contract, actual256thread
launch, shared C17 borrowed-span validator and exact INJECT/NEXT alias. No
marker pointer, diagnostic buffer or hidden argument is added. Existing entry
and actual graph validator are reused by symbol aliases;normal/sanitizer CPU
recorders pass every original value/refusal. All11private-parent functions
and metadata remain exact. R501now passes actual GPU numerical/graph/image/
timing gates:32argument values/22pointers across2distinct native256thread
nodes,whole12function loaded image,96complete arrays and exact CPUreplay.
Component latency improves5.913%; no public ABI, model caller, default,
session/KV or reactive change is inferred. Shared model integration is next.

## Private HC MoE issued-work diagnostic — October 28, 2026

R498 adds six private timestamps to the selected register-even producer through
one explicit output pointer: original112-byte/16argument prefix is exact,
marked120-byte/17argument ABI. Actual launch remains rows x256/wave32;
metadata1024 is an inherited maximum. All numerical borrowed-span/alias/error
checks remain; markers reject overlap and require rows16..2049/capacity98352
64-bit words with external guards. Calibration uses actual12-byte/twoargument
ABI and one32thread wave. No hidden grid arguments remain in the HC marker.
All23normal HC functions/full metadata and11private-parent functions stay
exact. Actual entry/graph CPU/sanitizer checks pass; device arguments, loaded
image, numerical arrays and clock/perturbation qualification now pass R499.
Two actual graph nodes bind all33argument values/23pointers; original16and
marked17remain explicit. Complete13-function loaded image includes the clock
probe;512independent checksum values/actual12-byte clock entry qualify. All
96complete numerical pairs/32stamp records and exact saved review replay pass.
Qualified issued-work intervals do not admit a new product route/default.
Shared SSM file/span and marker helpers preserve its strict three-mark policy;
all25old/new diagnostic function bodies and metadata match. No public ABI,
state/session/KV, reactive owner, model caller or default change.

## Private HC-down reuse qualification — October 28, 2026

R496 keeps the selected 32-byte/four-pointer ABI and original F16/F32/RN-half
values. The private C17 plan reuses the existing fixed-surface span validator,
rejects every row count except 2048 and selects exact grids 5x64 or 2x32 with
256 threads. Actual included-entry CPU/sanitizer tests check all values,
geometry, refusing inputs and launch-error propagation. No public executor
ABI, state ownership, normal model selector or default changes. R497 now
verifies actual graphs for all three comparisons: 24 nodes, 96 four-pointer
argument values and 15 edges, with both native-fallback and comparison images
bound. Complete numerical arrays/replay pass, but both private variants lose
to selected. The new four-pointer qualification policy is explicit; existing
10/4 and 10/10 policies retain their original strict behavior.

## Private shared MoE final-scale fold — October 28, 2026

R494 retains selected register-even MoE112-byte/16argument ABI and the same
C17borrowed-span,alias and phase/shape policy. Its shared private C++ entry
passes all values and256thread geometry;normal/sanitizer fixtures preserve
in-place injection and pre-enqueue/error behavior. Inherited metadata maximum
1024is not actual geometry. No public ABI/state/reactive-owner/model default
change. R495 now qualifies complete numerical arrays/FP64,actual graph nodes
with all16values/11borrowed pointers per arm,256thread geometry and loaded
12-function image identity. Complete latency1.815407to1.815697ms supplies no
measured benefit;the private variant remains unselected. No public ABI change.

## Private register-scale SSM GPU qualification — October 27, 2026

[R492](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-SCALE-REGISTER-R492.md)
now verifies all four actual full160-byte projection ABIs,12arguments including
72zero attention bytes,borrowed pointers,native grids/boundary and all loaded
images. Complete GPU arrays/CPU replay pass;all private variants are slower
than their matched controls. No public ABI,model caller or default changes.

## Private native-output SSM scale-register preparation — October 27, 2026

R490 adds three private full160-byte entries over the native borrowed binding:
compact-scale-LDS BK2 and register-scale BK2/BK4. The actual shared C++ entry
retains original pointers,native128-token projection/32-token boundary grids,
all refusing inputs and sticky-error semantics. CPU launch-recorder checks
pass;actual GPU argument/image/numerical and timing gates remain open.
No public executor ABI,state,K-cache,model caller or automatic route changes.

## Private complete SSM tile and K-stage qualification — October 27, 2026

The [R489 SSM qualification](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-SMALL-TILE-R489.md)
checks actual full160-byte projection ABIs,all12arguments including72zero
attention bytes,borrowed pointers,grids and native boundary in all three
comparisons. Both smaller tiles preserve outputs but are slower than native;
no public ABI or normal caller/default changes.

## Private wider-feature context qualifier — October 26, 2026

The additive `lie_qwen_iq2_feature_wide_context_select` is a pure C17 eligibility
predicate over the existing borrowed scope. It retains the normal2K..8K range
regardless of the extension flag; the flag may only add validated ordinary
PP2048 frontiers after8K through256K. Invalid metadata remains refused. This is
private qualification, not a wider-context performance/default admission.
No public executor ABI, session/KV/state layout or GPU argument changes.
Normal generated CPP/header remain exactR393. Private composition replaces one
host helper, without changing any model caller, batch interface or numerical
object. R395 CPU/static preparation passes; actual model qualification is pending.


## Internal ordinary-prefill IQ2 context — October 26, 2026

`lie_qwen_iq2_prefill_scope` carries borrowed prefix/chunk/capacity/phase metadata
only during the synchronous host invocation. It is not retained in a session,
GPU argument, graph binding or TLS. A NULL scope preserves batch/draft native
selection. The C17 wider-feature predicate validates overflow/capacity and the
measured normal2K..8K/PP2048 envelope; private wider-range qualification is
separate. The geometry contract reuses native IQ2 binding/refusal checks,
leaves the plan unchanged on refusal and adds no allocation or wait.

Private C++ Moe/MoeExperts signatures replace the old boolean with this typed
pointer. Every consumer in executor.cpp and batch.cpp must rebuild together;
public C execution ABI, model/session layout, KV/snapshots and numerical GPU
arguments are unchanged. R393 verifies normal source/build preparation;
R394 verifies no-override original-model selection at2K..8K and native fallback
through16K, full output vectors and independent retirement. Wider feature
eligibility, actual HTTP/serving/concurrency and original precision stay separate.


## Internal routed native16 metadata adapter — October 25, 2026

`lie_qwen_route_tail16_prepare` is an additive internal C17 host contract,
registered in the shared matrix library. It changes no existing request,
session, checkpoint, KV, metrics or public execution ABI layout. It is not a
normal model/phase selector and submits no GPU work.

The source is a canonical expert-major stride48 down prefix followed by an
opaque appended map. Success writes stable native48 then rebased native16
subsets, preserving the appended map at its original offset. A native16 tail
has exactly16padded remaining rows and uses old tile index times3. Because
the original device decodes signedint32 descriptors, a rebased index over32767
stays native48. Counts conserve tokens timesused; expert, row, capacity,
alignment, source order and integer limits are validated before writes.

All host spans, including request/result, are caller-owned and disjoint.
No allocation, readback, wait, conversion or retained pointer occurs. Failure
leaves destination/result unchanged; success leaves extra capacity unchanged.
Asynchronous uploads/graphs must retain the resulting workspace through their
last consumer. That GPU lifetime and numerical/cost admission remain unverified.
[Preparation and limits](../development/validation/qwen-q2-native-tail16-preparation-2026-10-25.json).

## Prospective encoded-row capacity admission — October 23, 2026

The private C17model-owner profile may be built for exactly context capacity
131201and chunk2048. In that profile only, an absent diagnostic mode admits
supported resources automatically; explicit0disables and1never bypasses the
metadata/target/resource/capacity predicate. The legacy262273diagnostic profile
keeps its original explicit opt-in behavior. Neither profile alters public C
ABI/state/KV layouts. Existing construction-before-work,immutable per-ticket
scope/hints and cancellation/restore/borrow rules are unchanged.

The real bench/server provider binding delegates both creation and request
selection to this same C17owner. No caller/HTTP/benchmark identity enters the
predicate. Larger unsupported capacities remain native from their first
request; actual eligible-model/performance and retained-reference qualification
must precede normal delivery. The compile profile remains private; this is
not an enabled product feature or new user option. Numerical GPU modules and
the current shared HTTPdeadline/cache-parser fixes are preserved.
[Qualification and outstanding gates](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-CAPACITY-ENVELOPE.md).

## HTTP receipt and execution deadlines — October 23, 2026

The shared C17 transport uses `--request-timeout-ms` as two independent total
budgets. Receipt starts at TCP acceptance; complete-request processing starts
at the parser's message-complete event. Headers and body share the receipt
budget. The default remains600000ms. Read progress updates observed idle time
without extending the configured total bound; there is no separate five-second
receive cutoff. Background stored jobs keep their admission-time deadline.

An incomplete request that expires before a response starts receives HTTP408,
`error.code=request_receive_timeout`. Started responses and expired execution
use the existing asynchronous close/cancel path. A pending write keeps its
event loan until its callback. Timeout-response writes close on completion or
at the next timer observation; no successful terminal event is fabricated.
Each expiry emits one `http_timeout` JSON record with phase (`headers`, `body`,
`inference`, `response`), connection start, elapsed/idle/limit nanoseconds,
wire/body byte counts, declared length (null when unknown/chunked), and
response/management flags. Request content, headers and URLs are excluded.
HTTP408 uses the existing4xxmetrics; core/provider ABI, KV format and public C
layouts are unchanged. Private connection layout changes require every HTTP/
server translation unit to rebuild together. HIP, CUDA and future backends
share this transport policy.

The isolated source correction is integrated from first-party MIT commit
`37dc8c5018cff9c30150072fab762244889d23da`, preserving this branch's automatic
KV-RAM parser and existing CMake targets. All35current HTTP/server source units
rebuild in normal and sanitizer compositions. Seven focused HTTP tests pass
in both, including pending-write lifetime and actual socket uploads over6s.
These use CPU fixtures, not model serving or throughput evidence. No service
deployment or numerical binary changes accompany this integration.
[Exact tests, failures and source provenance](../development/validation/http-deadlines-core-integration-2026-10-23.json).

## Internal exact HC normalized view — October 22, 2026

The additive `lie_qwen_hqv_binding` describes borrowed GPU spans only. Its
single-use stack ticket is shared by the composed bench/server executor; it
adds no persistent model/session field and changes no public execution ABI,
HTTP protocol, snapshot format or KV policy. Both new numerical entries validate
before enqueue and report HIP errors; an accepted producer failure cannot fall
back on its already mutated residual. The adjacent consumer requires the exact
binding and existing half-stage identity, including shared half-arena reuse.
The qualified functions retain the original F16 down input and native F32/F16/Q8
outputs while omitting one F32 materialization. R221 qualifies the diagnostic
actual-model path through8K; R222 confirms it through128K with all output IDs
and actual dispatches verified. Normal automatic caller delivery is prepared
with the identical numerical module and admitted by R224 actual-model
launch/output/PP/AR review. No new public ABI or configuration switch is needed.
The internal C17 enablement policy accepts the build's qualified
device/profile predicate. A diagnostic may disable it, never enable an
unqualified target. Normal builds do not read that environment override.
MTP stage tracing keeps the original normalized F32 materialization. Ordinary
activation observation reads the unchanged projected block/residual; profiler
tracing itself does not disable the qualified view.
## Shared tool constraints — October22, 2026

The additive owner query `lie_model_tool_syntax_supported` opts a provider into
syntax constraints for optional non-strict tools. CUDA/HIP bound providers return
one; the default zero retains legacy optional behavior for unbound providers.
Strict, required and structured-output requests still require the provider
constraint binding and refuse when unsupported. No struct layout or ABI version
changes. All static providers/callers are rebuilt together.

`lie_generation_grammar` owns compiled schemas, composed reasoning/tool programs,
request state and mask-cache storage under an aggregate host ceiling. Model
vocabulary is immutable and model-owned. Mask preparation does not accept a
token. Only a committed accepted token advances request state. Non-strict syntax
constraints preserve client-side schema-error feedback; strict schemas remain
mandatory. No CPU model forward or post-generation argument repair is added.

CUDA masks the accepted BF16 logits window on its existing queue before GPU
sampling. Mixed constrained/unconstrained cohort rows retain independent state;
only selected rows change. Host upload loans are copied into admitted pinned
storage, parent completion retirement precedes mask retirement, and pending
transfers retire before allocator/completion close. Unconstrained greedy callers
retain the original argmax path. See the [qualification record](../development/TOOL-CONSTRAINED-DECODING.md).

## Cache identity and queued cancellation — October 20, 2026

Prepared physical prompt IDs remain immutable during RAM, SSD and resident
cache selection. Equal text with different token IDs is a miss; a shorter
exact prefix remains reusable. Scope, key-kind, model geometry and scheduled
steering boundaries still apply. `lie_store_read_scoped_key_aligned` separates
lookup alignment from executor chunk geometry; existing store entry points
preserve their previous alignment default. Executor ABI is unchanged.

A cancelled queued job is runnable without a device sequence, even when every
active slot is occupied. It retires through the normal cancellation path and
does not create a sequence or bypass live-job FIFO admission.

The optional `LIE_C17_QWEN_TOKENIZER` composition preserves this executor ABI.
`lie/qwen_tokenizer.h` owns copied GGUF vocabulary/merges and stop/control/raw
byte views until tokenizer close. Encoding uses the shared C17 ranked BPE;
prompt encoding consumes the existing literal/framing segment plan without
adding BOS/EOS. Refusal or insufficient output capacity publishes no partial
output.
Its additive EOS-ID getter returns -1 for a missing or unrepresentable ID.
The selected transitional Qwen Model borrows encode/text/EOS/stop methods for
its full lifetime and skips a duplicate C++ tokenizer; a partial method table
refuses load. Standalone provider callers retain the native tokenizer.
The native text selection also supplies reasoning/DRY token views;
vision Prepare and private Gufo Model/Session uses remain transitional.
With ICU and the native chat renderer enabled, new configurations select it
by default after the recorded original text/reasoning/MTP comparison. The OFF
override retains the diagnostic reference.
Vision image/template assembly and the outer Model/Session remain transitional.
The selected optimized Vision encoder holder is closed and destroyed through a
C17 resource slot, including a partially opened sidecar. The provider still
implements Vision encoding and still defines the outer Model object. An absent optional
sidecar leaves an empty holder. This changes no public ABI or image algorithm.
The selected optimized Qwen weight-binding wrappers are destroyed by C17
resource slots after their GPU consumers and before their GGUF readers. This
does not change the public executor ABI, tensor descriptors or numerical
dispatch; the format-only provider variant is unchanged.
For selected LIE Qwen sessions, the adapter acquires a C17 model-root loan
before native construction and closes/destroys the Session before releasing
that loan. The Session borrows the provider `Model*` for this interval rather
than taking an additional `shared_ptr` pin. Standalone Gufo callers retain
their shared ownership pin. The public C executor ABI and close-retry behavior
remain unchanged; a failed close keeps the root loan and its model alive.
For the selected optimized adapter, a C17 resource slot also owns the outer
provider `Model` holder before load starts. The adapter borrows its typed
pointer. Last-loan close retires the preparation owner before the slot closes
and destroys the model; a failed close retains the holder for retry. This does
not move numerical forward or the `Model` type into C17, and the format-only
composition retains its prior holder.
The selected published sequence likewise owns its provider Session holder in
a C17 resource slot before session construction. It borrows `Session*` while
live; checked slot close precedes release of the sequence's model-root loan.
A partially published session and a failed close retain the same holder for
retry. This does not change the public executor ABI or numerical session
methods; the format-only composition keeps its prior holder.
For optimized Qwen isolated batches, the internal C17 controller visits up to
eight peers in caller order. A provider leaf reads each peer's live eligibility,
and the model anchor advances only after that peer passes the live cancellation
check. The public execution ABI and numerical forward are unchanged.
The internal decode-batch forward plan records each included peer and its
prefix offset before device execution. Excluded peers retain the same prefix
offset for ordered result handling; cancellation is checked again after the
forward. This adds no public ABI field or new numerical route.

The C17 retained-record API now provides additive owner-reactor calls
`lie_records_expire` and `lie_record_visible` for a single visibility pass
before a stored-list walk. Record layouts and existing executor/request ABI
versions are unchanged; callers must keep a record reference while reading
visibility and must not use these calls from another thread.

At model admission, the shared owner requires `lie_model_get_info` to report
the current executor ABI, at least the requested context, a nonzero vocabulary and
native batch capacity, and `speculative_supported` as zero or one. A provider
that violates these conditions enters FAILED before accepting a job. The
`lie_model_info` layout and ABI version are unchanged; both product clients
use the same check.

`lie_flow_return_empty` is the flow operation for a completed running
reservation with no emitted token or bytes. It frees the reservation while
leaving the flow active. The core uses it for a zero-token stop, then publishes
COMPLETE or ERROR only after the provider sequence and pending cache work
retire. `lie_flow_commit` retains its existing validation and `finish` option
for other producers. No executor or request structure changes.

`LIE_STOPPED` records that every provider sequence/model handle has cleared and
the core owner thread is ending. A nonempty `lie_core_info.error` remains after
STOPPED if release returned an error or succeeded only on a later attempt.
An earlier core failure remains before the close error.
Close success with a nonnull handle is a provider contract failure. Close
failure may clear an already released handle or retain it, exclusively for
owner-side release; it never permits inference reuse.

The additive retirement ABI1 (`lie_core_retirement_info`) exposes tagged
snapshots of retained sequence count, retained model, blocked state and shutdown
attempt count. The core uses its preallocated device-session reservation to
own failed job/admission/resident handles. Failed job closure pins the job's
host storage independently of consumer release; failed resident closure moves
its owned token/text buffers with the handle. These resources are released
only after that handle clears. An error terminal can retire the job from the
scheduler while its resources remain owned by this failure path.

After stop drains jobs/preparation, one shutdown attempt retries retained
sequences, retires idle slots and drains the independent writer/cache before
model close. A retained sequence prevents model close. Remaining handles keep
the original owner thread alive in FAILED with `blocked=true`, waiting on its
existing wake FD. `lie_core_retirement_retry` schedules one further owner-side
release attempt; it refuses while an attempt is pending/running, during normal
inference and after STOPPED. It never replays inference or clears error history.
`lie_core_stop` does not retry a blocked release. Destruction still requires
STOPPED and released consumer references. Snapshot/refusal and retry are
thread-safe CPU metadata operations, never cross-thread provider calls.
The native core bench and server read this stopped snapshot before core
destruction. A nonempty error makes their process exit nonzero; the bench
records a failed terminal event and preserves an earlier run error. A blocked
release makes both clients exit nonzero without destroying the retained core
or waiting forever. The process exit is not reported as successful SDK release.
CPU fault fixtures establish this core contract, not real GPU fault recovery.
Qwen's transitional destructor aborts and GLM's destructive close still require
their final checked-root integration; historical close-error causality remains
the separately deferred N2 investigation.

The shared GPU resource owner accepts additive nonblocking-stream flags and an
opaque BLAS resource kind. Existing device/pinned/event/default-stream values
and allocation/zero behavior are unchanged. C17 checks registered BLAS identity,
creator and active state before the vendor stream-binding leaf. A partial SDK
handle or failed destroy remains registered for checked retirement.
Balanced owner-side resource scopes pin a root through numerical/client
callbacks. Close and individual release refuse before any SDK drain/free while
scopes remain, without poisoning or closing an otherwise active owner. The
actual vision frame scope borrows the encoder root; checked encoder close
tests that root before touching child frame storage. This prevents an observer
from closing its active encoder. Scope return remains possible after poison.

The transfer ABI1 owns aligned host staging on the creator thread. Uploads may
borrow mapped weight sources whose caller retains their mapping; readbacks must
target owned staging. Bounds/budget refusals occur before SDK copy. Pending is
set before enqueue, so a failed partial copy cannot release its sources. A
successful drain permits individual staging release. Joint transfer/resource
retirement uses the resource owner's concrete drain; new pending work after an
older drain still requires completion. Close failure retains the owner and all
queued host storage. Vision uses this contract for decoded weights, patches,
pixels and observer readback; its final normal drain also prepares frame release.
An independent completed embedding keeps its original free operation and can
outlive the encoder stream. Parent callers must first retire later consumers.

For a provider whose admitted `lie_kernel_plan_info.supported` is true, the
owner validates each retirement snapshot against the admitted static
selection, including every entry identity, and checks that dispatch counters
and route-mask bits are monotonic. Read failure or drift is a backend error
before the request terminal. A validated host launcher return still does not
prove GPU execution; device traces remain the numerical-path witness.

Core request ABI13 withdraws the owner-fork session digest, retention class and
priority fields introduced by ABI12. It deliberately does not reuse ABI11's
tag. Rebuild all callers/providers; old requests are refused. Existing text
and trailer spans retain their copied ownership. No numerical state layout or
executor arithmetic ABI changes.

`lie/live_session.h` adds optional owner-only complete-frontier validation and
request rebinding. Unsupported providers keep create/close semantics. The ELF
weak defaults never perform inference; the strong implementation is in the
same selected provider object as model open. The shared core owns slot choice,
lifetime, compatibility and accounting. `lie_job_info.live_cached_tokens` is a
subset of `cached_tokens`, distinct from SSD reads/restores; rebuild consumers
of this unversioned observation structure. HTTP debug witnesses and the direct
core bench expose it. Request-local policies cannot survive rebind.

A zero `lie_core_options.prefix_cache_bytes` disables serialized host-RAM
snapshots only. `lie_core_options.live_session_cache` independently controls
idle device-session retention and rebinding; it defaults true. Setting both to
zero/false, with no SSD directory, disables cross-request KV reuse. None of
these controls disables the active sequence's attention KV. The options
structure changed and all static callers/providers must rebuild together; no
numerical state format changed.

This revision introduced executor ABI 6 with core request ABI 15 and Qwen chat
rendering ABI 2. `lie_tool_argument` adds `name_bytes` and `value_bytes`:
nonzero lengths describe exact borrowed spans, including decoded NUL in names
and string values; zero requests bounded legacy C-string input. Non-string
values are complete encoded JSON spans. The protocol owner releases parsed
argument trees after the core copies the spans. History serialization validates
and escapes the same spans without JSON-c key truncation or numeric
normalization. All binary providers and callers must rebuild together.
The legacy Gufo-backed vision renderer accepts only arguments safe in its
native XML-like tool frame; it refuses embedded NUL and frame delimiters until
that media path uses the common C17 renderer. Ordinary text rendering uses the
common renderer and its JSON fallback for those spans.

Core request ABI 15 adds `reasoning_history_set` for message inputs. Set it
when specifying `chat.reasoning.discard_history` explicitly, including zero
for preserve. An initialized request inherits the policy when this flag and
`discard_history` are both zero. Existing C callers that set `discard_history`
to one continue to select discard. Rebuild callers with the matching header.

Core request ABI14 adds `sampling_inherit`: a closed three-bit mask for omitted
temperature/top-k/top-p. `lie_core_request_init` leaves zero, preserving direct
client and bench numeric values. Chat/Responses parsing marks absent controls;
null temperature/top-p count as absent, while explicit zero remains explicit.
Generation policy ABI4 adds the corresponding numeric defaults, initialized to
the previous greedy0/top-k0/top-p1. Admission captures and resolves the policy
once, clears the inherited mask on its private request, and preserves queued
job settings across subsequent policy changes. Unknown bits and nonfinite or
out-of-range policy values refuse. Executor/generation numerical ABI and KV/MTP
formats are unchanged; all C17 core/protocol callers must rebuild coherently.
This is a host contract change; it has no original-weight GPU qualification or
performance claim. The focused source originated in this repository's MIT
`feature/sampling-penalties` commit `5d6eb848`; unrelated sampling and prompt
changes were not imported.

The unversioned `lie_job_info` snapshot structure includes
`queue_timing_valid` and `queue_ns` for admission-to-first-worker-step
timing. All consumers of this experimental static core API must rebuild
together. That earlier metric change did not alter the ABI; the tool-span
change above does. Queue clock validity is independent of completed
executor-call timing validity.

## Model profile ownership

`lie_model_config_load` parses an explicit YAML profile, `apply` supplies only
fields present in it, and `resolve` canonicalizes profile-owned model, MTP and
vision artifacts after CLI overrides. The config owns all borrowed path and ID
strings until `lie_model_config_clear`. The shared CLI opener retains a single
process-lifetime config for both server and canonical core bench; `--config-check`
prints the resolved settings without model/GPU access. This is a control-plane
contract and does not change the executor or request ABI. Legacy benchmark
suites retain their separate argument formats.

## GLM53 provider on the current executor contract

The earlier GLM53 integration was checked against executor ABI 5 and generation
ABI 3. The present source advances only the executor ABI to 6; its source must
be rebuilt and qualified again before original-model use.
It supports C1 and native RoPE only; unsupported controls fail explicitly.
AR EOS-ignore advances through a selected stop token; EOS-stop retains its
actual terminal ID without emitting it. Per-sequence chunk limits may shrink
below the reserved capacity before the first prefill. MTP terminal observation
and EOS-ignore remain unsupported. Optional async, vision, steering, state
transfer and forced-reasoning APIs refuse. See [GLM53 integration](../GLM53-CORE-INTEGRATION.md).


## Owner preparation ABI 3

`lie/preparation.h` adds an optional capability queried once on the inference
owner. A supported provider supplies a borrowed completion fd and bounded,
nonblocking submit/ready/bind/release/progress callbacks. ABI 2 added an optional
copied accounting snapshot (info ABI 1). ABI 3 adds an optional one-chunk
lookahead callback; rebuild providers and clients together.
Submit copies the
physical prefix and binds a unique ticket to its sequence generation and
frontier. Bind must reject stale input. No callback performs numerical forward.
Unsupported providers preserve their synchronous path; no fake asynchronous
wrapper or thread per request is introduced.

The core freezes a chunk between submission and its completed prefill. It can
dispatch another ready job while that ticket waits. Steering and further
sequence mutations wait until the current chunk has completed. Preparation
completion joins the existing owner poll set. Progress drains the notification
before inspecting the authoritative queue, including discarded reads.
Release detaches all sequence/input pointers before sequence destruction;
retained I/O buffers outlive cancellation. The core drains outstanding I/O
before model close and reports late read failures.

After the current chunk becomes ready, the core may hint the known next chunk
before numerical prefill. The same bounded provider pool retains copied data;
no second numerical owner is created. The core skips a hint across an immediate
cache/steering boundary or when an eligible peer is waiting to prepare its
current chunk. During exclusive cold prefill, peers that must wait for release
cannot suppress the owner's next read. Validated reuse and outstanding provider
work retain their priority. The provider may still decline a hint at capacity.
An ordinary later submit promotes only an exact frontier/history/token match
after successful parent consumption and release. Capacity refusal declines
the optional hint; other callback errors propagate. An accepted read's failure
is never hidden by falling back to synchronous I/O.

Nonconsumed parent release, sequence mutation and close discard dependent hints.
Already-issued reads still drain independently, and progress/accounting include
their storage even before the core owns a demanded ticket. A hint is not another
timed prefill phase: the next phase starts on demand/promotion. Its earlier I/O
may overlap the current phase and appears in the separate observed-wait counters.
The [lookahead host controls](../development/validation/qwen-lookahead-host-2026-10-10.json)
check promotion, boundaries, peer priority, cancellation and no double-counted
overlap. These are CPU lifecycle controls, not original-model qualification.

The [CPU receipt](../development/validation/core-preparation-host-2026-10-10.json)
covers both scheduler policies, C2 peer progress, C4 overlap accounting,
capacity, changing chunk defaults, cancellation, shutdown and late I/O errors.
These are synthetic ownership controls, not numerical C2/C4 qualification.
The Qwen binding below now implements this capability when state access,
DS4-format runtime state and the C17 row reader are enabled and the complete
prefill reservation fits its bounded reader/stage. It returns `LIE_UNSUPPORTED`
before admission for unsupported geometry; accepted work never silently falls
back to unprepared rows. Bounded next-chunk hints are implemented; asynchronous
GPU completion remains separate. The original-model gate has not run for this binding.

### Qwen preparation ABI 1

`lie/qwen_preparation.h` owns a registry of at most 64 live sequence identities
and four plan metadata slots; the borrowed stage defaults to two storage slots.
Model/sequence/generation/revision keys contain no session addresses. Every
mutation outside a selected prefill invalidates the revision; restore also
advances generation. Stale copied identities cannot submit new work or close
another sequence. IDs are never recycled during the model lifetime.

Submit retains the next chunk's exact physical token IDs, actual n-gram history
and expected tail. Select checks frontier/history; match checks the physical
IDs again immediately before forward, even when different IDs hash to the same
rows. Confirm checks the completed frontier/history and consumed stage ticket
before advancing the revision. Numerical execution and history updates remain
in the existing executor. The thin private binding borrows those values and
does not implement scheduling or forward policy.

The additive lookahead function checks the ready parent's physical IDs, derives
the next history from its expected tail and reserves revision + 1. At most one
future plan per sequence is allowed. It has no public demanded ticket until
the next submit promotes it; speculative planning never publishes a live
revision. A mismatched history, token or frontier is rejected, including row-hash
collisions. Releasing an unconsumed parent also discards its dependent plan.

Preparation owns at most 8 MiB by default for registry/plans/token copies and
transient row IDs. Stage storage defaults to 64 MiB including IDs/F32 and pool
metadata; reader storage is separate. Admission checks the empty reader's ID,
transient hash and output limits too. Occupied capacity defers admission; an
allocation failure on an empty, admitted pool is an error, not an endless wait.
Release drops token/history borrows immediately. Discarded metadata and buffers
remain charged until actual read completion, even after sequence close.

`lie_core_preparation_snapshot` returns the owner's copied counters under the
core gate; callers never enter the executor. The same copy feeds HTTP,
Prometheus, stdout and `synapse-lie-bench --suite core`. See the
[metrics contract](METRICS.md#prepared-row-accounting) and
[host qualification](../development/validation/qwen-preparation-host-2026-10-10.json).
These CPU checks cover the real row consumer and lifecycle rules, not model
continuation, GPU faults, C2 numerical parity or throughput gains.

## Row preparation ABI 1

The additive `lie_qwen_ngram_reader_io` C17 policy selects buffered reads at
cold open for the qualified gfx1151 BF16/160 table geometry when the caller
requests DIRECT_AUTO. Explicit BUFFERED/DIRECT_REQUIRED policies, other
formats/shapes and unknown architectures are preserved. This changes no
row-reader/ticket struct ABI, encoded values, request ordering, borrowing,
retirement, pool size or cache budget. The transitional HIP table owner calls
it for both bench and server; its owning translation unit receives the verified
target explicitly. Generic reader defaults and CUDA table owners are unchanged.
Performance and model qualification are recorded separately in the Qwen row-I/O
validation record; source integration is not other-device/long-context evidence.


`lie/row_reader.h` is a model-neutral C17 component shared by the core and the
transitional provider. It owns a reopened regular-file descriptor, encoded-row
cache, resident I/O pool and at most eight outstanding tickets. The file's
backing bytes must remain immutable for its lifetime. Defaults are two tickets,
8 MiB encoded cache, at most 32 readers bounded by online CPUs, 64 MiB owned
allocations and 128 MiB borrowed output. Owned accounting excludes thread
stacks and caller allocations. The Qwen binding expands the row/output limits
to cover the core's complete 32,768-token chunk bound, retaining bounded owned
metadata. It preserves one outstanding gather at its compatibility boundary.

Submission copies physical row IDs and borrows disjoint F32 output spans.
Tickets bind reader instance, slot and generation; caller tags identify retained
plans. Prefetch cannot occupy the last free admission slot. Demand reads take
priority over queued prefetch; already issued kernel reads are not preempted.
Small cache hits avoid I/O-pool wakeups. There is no per-request thread creation,
CPU model forward, network dependency or HTTP-specific policy.

An eventfd signals completion; it is a borrowed descriptor and notifications
may coalesce. Drain it before scanning authoritative tickets. `collect` never
waits for I/O; `wait` is an explicitly blocking compatibility join. A successful
collection returns a completion whose status must also be checked. I/O errors
include `errno`; partial output is invalid. Pending/stale collection preserves
the completion struct. Float output may be partially written while pending and
must not be inspected or reused. Cancellation alone never releases this borrow.
Collection is exactly once; reused/foreign-reader tickets refuse. Destruction
requires no concurrent API callers, cancels queued work and joins only owned
readers before retiring storage. An issued kernel read can delay destruction.

Collection ends only the I/O borrow. A GPU consumer must separately retain its
buffer until its own completion. This module does not yet bind sequence restore,
model identity or GPU completion to the core scheduler. Its counters describe
I/O resources, not PP/TG; the existing completed-work ledger stays authoritative.

`lie/qwen_ngram.h` ABI 1 plans immutable `[token][head]` rows from physical IDs
and newest-first history. The EOS cut and unsigned 64-bit wrapping hash match
the pinned Qwen behavior. Planning does not mutate live history; an explicit
tail output permits later commit. Refusal preserves row and tail outputs.
BF16/IQ4_NL row expansion is additive to `lie/weight_decode.h` ABI 1; existing
F16/Q8-to-BF16 entry points retain their finite-input contract.

`LIE_C17_ROW_READER=ON` selects the C implementation in the private provider.
OFF preserves the independent original path. Private `NgramTable` layout changes;
rebuild all provider and consumer archives together. Build receipts bind this
selection and every owned input; the Gufo reference requires an OFF row reader
and OFF sampler. Execution/request/event ABIs and persisted KV bytes do not
change. [CPU qualification](../development/validation/ngram-reader-host-2026-10-10.json)
is separate from original-weight and performance acceptance.

### Retained row staging ABI 1

`lie/row_stage.h` owns copied row IDs and F32 staging independently of the
numerical executor's reused buffer. It is single-owner C17 code; only its
borrowed reader uses I/O threads. Defaults reserve two plans within 64 MiB,
including pool metadata. Reader capacity must be at least `slots + 1`, leaving
an independent demand slot. The Qwen binding configures three reader tickets
without increasing its worker count. Its reader output budget covers the
maximum normal gather plus staging; allocated stage memory remains separately
bounded. Byte counters are reservation accounting, not process RSS; the peak
includes allocation attempts that later refuse.

A copied key binds model, sequence, generation, plan revision and absolute
begin/end positions. Claim also compares every actual row ID. Key fields are
caller-supplied; the integration must derive them from authoritative state and
invalidate generation on restore/reset. This module alone does not observe
sequence mutation. The stage ticket is exclusively owned by the pool; callers
must not collect or cancel it directly through the low-level reader. Poll
collects I/O once but retains ready storage. Claim returns a read-only loan;
release is required only after every consumer, including any device consumer,
has retired. A discarded pending plan becomes stale immediately, while its
storage remains charged until `reap` observes completion. I/O failure is still
reported after cancellation. Destroy performs a final blocking drain and must
precede destruction of the reader.

The private Qwen `NgramTable` now has owner-only staging/bind/unbind entries.
After an explicit selection, `StartRead` validates and copies the prepared rows
into the existing pinned, graph-visible buffer. It refuses a mismatched key or
row list; there is no automatic fallback after selection. `WaitRead` retires
that CPU staging claim. This preserves the old numerical staging address and
adds a host copy whose model cost remains unmeasured. The normal unselected
read path remains available. CPU tests exercise both paths and the pristine
control. The core now submits/selects the current chunk, polls this completion
fd and derives generation keys through the Qwen preparation registry above.
It can also hint the next known chunk through that registry. Full-model
continuation and performance remain separate gates.

## Model-declared reasoning format

`lie/reasoning_format.h` ABI **1** declares three bounded UTF-8 strings:
`open_text`, `close_marker` and `close_text`. The first belongs to prompt/history
rendering; the second ends the first active reasoning frame; the third is the
entire forced sequence, including leading bytes and answer separators. For Qwen
these are `<think>\n`, `</think>` and `\n</think>\n\n`. Other model modules supply
their own immutable description. An empty forced suffix allows natural framing
but does not authorize budget-forced closure. An unsupported description has
all three strings empty. Marker/opening bounds are 64 bytes; the full suffix is
bounded at 256 bytes. An enabled full suffix must contain the channel marker.

The GLM53 provider describes its existing Low template with `<think>` and
`</think>`, without an advertised forced suffix. Its literal-token API reuses
ordinary tokenization (special matching disabled, no added BOS/EOS); control
classification reads the tokenizer's existing type-3/type-4 special set.
Unused vocabulary entries refuse. These owner-thread queries preserve output
on refusal and do not execute model arithmetic or enable prefix-state support.

The additive owner-only `lie_model_get_reasoning_format` query runs once during
model loading, without forward computation. The core validates and publishes
the copied description with READY, then copies it into each admitted job. The
physical usage decoder and semantic-event decoder consume the same immutable
format. Unsupported thinking requests refuse; explicitly thinking-OFF and raw
token/text requests do not interpret markers. A malformed provider description
fails model readiness. Provider calls remain on the device owner.

When a reasoning budget is requested, the core checks that the complete
provider-declared token sequence contains no stop token and decodes to exactly
`close_text`, before sequence creation or prefill. The existing one-token
reactive forced-decode path, cancellation and credits remain authoritative.
Separators after the first close marker belong to answer usage. The Qwen
renderer and provider share `lie_qwen_reasoning_format`, preserving normal
prompt bytes; no format lookup, allocation or provider call is added per token.

The stream decoder moves from `src/models/qwen_reasoning.c` to shared
`src/reasoning.c`. Decoder ABI **2** expands its copied marker/pending storage
and replaces the old initializer with `lie_reasoning_decoder_init_format`.
Rebuild users of `lie/reasoning.h` and all core/provider source consumers;
the new symbol prevents an old two-argument initializer from binding silently.
Executor/request/generation/event layouts and their versions are unchanged.
Invalid initialization and short-buffer refusals preserve decoder state.

`lie_composition_reasoning_marker` lets model providers construct the C17
reasoning-to-answer grammar with their declared marker. Construction copies
the marker into the automaton. Admission and transition/candidate work buffers
share `LIE_COMPOSITION_MARKER_BYTES` (64). The long-marker
[sanitizer regression](../development/validation/reasoning-marker-bounds-host-2026-10-10.json)
covers the old 11-byte boundary, the maximum and bounded-work retirement.
The original composition entry point and the
transitional Qwen `WithReasoning` binding retain their Qwen spelling; new model
bindings must use the marker-aware entry point and include marker identity in
any grammar cache key. The complete chat/tool renderer is still a model-family
component. This contract covers one reasoning frame already opened by the
prepared prompt, not arbitrary Jinja, nested/reopened frames or token-only
channel protocols. Those formats must not claim this capability silently.

Model declarations are immutable for a core lifetime; there is no HTTP or
runtime file override. A provider adding configurable templates must bind the
format to its state/cache identity before enabling reuse. DS4KVC wire framing
and the current Qwen numerical cache identity are unchanged.

## Model-selected history ordering

`lie_chat_render_order` adds an allocation-free C17 rendering view without
changing message, generation or executor layouts. A model explicitly selects
chronological tool correlation or stable leading-system ordering. Qwen selects
the latter. Returned indices always address the original message/detail/media
arrays; input storage is not mutated. Capacity, unknown policy and invalid
history refuse atomically. The existing `lie_chat_tool_result_order` entry point
retains its chronological semantics.

Chat/Responses admit system/developer updates between pending tool results.
Responses also keeps reasoning and parallel function-call items together across
those updates. User/assistant interruptions and incomplete result groups still
refuse. The renderer, rather than the transport or scheduler, selects the final
model order. Future model modules can retain their own ordering rules.

## Repetition and DRY controls

Generation ABI **4**, core request ABI **11**, generation-policy ABI **3** and
dense/ranked sampler ABIs **2** append repetition/DRY state and controls.
Executor ABI 5 and event ABI 3 remain unchanged. Recompile source consumers and
providers together; old generation/request structures are refused before their
new fields are accessed. The DS4KVC wire format and numerical KV identity are
unchanged.

The selected Qwen adapter now borrows `lie_sampling_draw_state` for its RNG word
and deferred token. This adds C17 draw-state functions and storage without
changing the existing dense sampler options layout, its ABI 2 version, the
request ABI or a persisted KV format. The provider's `SamplerState` API and
unsupported-mode behavior remain transitional. The selected optimized Qwen
decode/MTP C++ signatures now use a LIE-owned adapter over that C17 state;
format-only and generic provider callers keep `SamplerState`. This private
source change requires a matched rebuild but changes no public C ABI or KV
bytes. Its [host/source receipt](../development/validation/refactor-qwen-selected-sampler-2026-10-17.json)
does not establish original-model parity.
The selected `SamplingConfig` scalar fields now occupy the model-neutral C17
`lie_sampling_policy` base. Source consumers of that private provider type
must rebuild with it; the public generation/request structures, dense sampler
options ABI and KV bytes are unchanged. C17 validates scalar controls before
the provider projects its existing field-specific error text.

`lie/penalties.h` owns fixed-size options and inline breaker strings. `set` bits
select overrides; an all-zero object inherits neutral defaults. Initialize a
policy before setting it. Admission snapshots policy, resolves request overrides
and copies every string. Frequency/presence bits distinguish explicit zero from
an omitted value; existing direct callers with nonzero generation values still
override defaults. Changes to a core policy affect later admissions only.
HTTP is a projection of these same controls, with no network-owned sampler state.

`top_p` admits finite values in `[0,1]` throughout request admission, the adapter
and both transitional sampler arms. Zero keeps the highest-ranked `min_keep`
candidates (at least one); it does not disable the filter. HTTP checks the parsed
double before provider float conversion. Standard optional `temperature`,
`top_p`, `seed`, frequency and presence controls accept null as omission; a null
penalty does not set an override bit. LIE extensions retain their explicit type
requirements. The wire seed range remains `0..INT64_MAX`; `-1` is the internal
default sentinel, so negative OpenAI seeds are still outside this contract.

The C17 sampler merges sorted sparse penalty counts during each ascending scan.
An unadjusted 64-token block may be skipped only when its finite maximum cannot
improve the retained candidate; blocks with penalties, bias or DRY still execute
their full checks. RNG, normalization order, tie rules and error semantics remain
covered by the [host parity receipt](../development/validation/gufo-functional-host-2026-10-10.json).

`lie/dry.h` ABI 1 owns bounded token history, reverse-Z scratch, compiled breaker
records and per-token penalties. It accepts prompt and committed generated IDs,
checks IDs before history mutation, allocates no memory per accepted token and
deep-clones speculative state. The provider rebuilds prompt history on prefix
restore instead of persisting sampler state in KV. Grammar masks remain binding;
dense/compact selection and reported logprobs consume the same adjusted logits.
Disabled DRY allocates no state and leaves existing numerical paths selected.

The transitional adapter caches one immutable compiled breaker table per model,
with at most 8 MiB of requested record capacity, and limits each DRY state to
32 MiB of requested object/array/record bytes. Allocator metadata, tokenizer
scratch, transient realloc/copy storage and concurrent speculative copies are
outside those per-object limits; these are not a process-wide memory ceiling or
the KV retention budget. Invalid controls and allocation refusal do not mutate
another sequence. C17-sampler OFF refuses enabled DRY rather than ignoring it.

The algorithm/reference pin, neutral defaults, history differences and pending
GPU gates are recorded in [C17 sampling](../development/C17-SAMPLING.md#dry-and-repetition-controls).

## C17 sequence admission and completed frontiers

`lie/sequence_policy.h` adds an allocation-free, owner-only policy library.
It accepts borrowed opaque model/sequence identities and copied scalar frontiers;
it never dereferences device/provider objects. Prefill checks cumulative physical
IDs, context, chunk size, validity and cancellation before submission. Batch
admission verifies every row, duplicate handles, model identity, output budgets
and forced-token reservations before atomically publishing the active row map.
Cancelled rows retain their cohort identity but consume no dispatch slot.

`lie_sequence_check_prefill_complete` checks the returned cumulative position,
retained token count, model/sequence identity, context, vocabulary and valid
non-stopped frontier. A malformed frontier is a backend failure, even if the
operation was also cancelled; a valid completed cancellation returns CANCELLED.
The transitional provider calls it after numerical synchronization and before
completion publication. No-op synchronization of an exactly restored prefix is
allowed. The caller still owns the snapshots and all provider storage.

Completed AR/MTP output is checked for token range, reserved output, stop flags
and exact position advancement before publication. Capacity arithmetic cannot
wrap at the context boundary. Both `lie_inference_run` and the transitional
provider use this same check. No existing executor structs/ABI versions change.
Callers still pin handles and recheck cancellation before submission/after
completion; a snapshot is not a cancellation latch or a device ticket.

This is a control extraction. Gufo still owns session storage, forward execution
and numerical synchronization. No async completion, kernel change, C2 parity
repair or GPU-performance improvement is claimed by these CPU checks.

## Completion observation ABI 2

`lie_job_completion_info` and `lie_completion_info` are additive tagged C17
snapshots, initialized with their corresponding `_init` functions. Invalid
destinations remain unchanged. The per-job snapshot is final at retirement;
its lifetime follows the retained job, independently of provider destruction.
The core retains one latest job and aggregate counters for all jobs. These
describe physical retirement, not subsequent consumer-side validation.
Completion ABI 2 adds `answer_whitespace_only` and the `whitespace_only`
natural-stop counter. Recompile callers; ABI 1 destinations are refused without
mutation. `has_answer` still means byte presence. Only the six ASCII whitespace
bytes count as whitespace; UTF-8 bytes remain content. No output is removed.

`lie_sequence_terminal_token` is an owner-only additive provider query. It
returns the actually selected terminal ID, or -1 when none was observed.
Unsupported providers refuse without modifying the destination. No existing
executor result/AR/MTP/request layout changes. Terminal IDs remain outside
accepted output and physical usage. The pinned transitional variant observes
the target stop predicate in both prepare and verification paths; a bounded
scoped mapping keeps scalar/batch/MTP rows separate without changing selection.
Its header and exact edit recipe are part of provider build provenance.

Completion observations and [prefill diagnostics ABI 3](METRICS.md#optional-pipeline-diagnostics)
have CPU fixture/sanitizer coverage. Original-weight observation and overhead
still require qualification; they are not repairs for Q2 numerical drift.

## Token-loop policy/report ABI 1; core-total snapshot ABI 2

`lie/token_loop.h` supplies a model-neutral C17 exact-period detector and tagged
policy/report/core-total structures. Policy and per-job report remain tagged
`LIE_TOKEN_LOOP_ABI=1`; the extended core totals use
`LIE_TOKEN_LOOP_INFO_ABI=2` and `lie_loop_info_init`. Core access uses `lie_core_set_loop_policy`,
`lie_core_loop_snapshot` and `lie_job_loop_snapshot`. Existing request, options
and per-job report layouts are unchanged. Old core-total tags/sizes are refused
without writing the destination. `last_job_retired` belongs to `last_job_id`,
not to the most recently completed unrelated job. Retirement preserves the
last detected suffix and counters; a new recorded detection clears retirement.
The existing worker gate publishes this state with no new thread or provider
call. Invalid tagged destinations remain unchanged.
Policies are copied during admission; changing one never mutates queued jobs.

The device owner feeds accepted output IDs after a completed decode operation.
Prompts, restored prefixes and rejected MTP drafts are excluded. One fixed
allocation at job admission holds one token and one match count per configured
period, up to 2,048 entries, plus metadata;
feeding needs at most the configured period's exact comparisons per token.
No model-specific type, provider call, token-time allocation or extra thread
is introduced. Metadata snapshots use existing gates without nesting them.

REPORT is the default and preserves generation; OFF allocates no detector.
STOP is explicit cancellation after the completed burst, with all physical
tokens counted, `LIE_FINISH_CANCEL` and `generation_loop_detected`. It does not
poison peers or pretend the model selected EOS. Existing semantic cancellation
and borrowed-event lifetimes apply. An already completed natural finish wins.
Diagnostic replay cannot infer the original ID sequence from normalized text.

## Reasoning and generation policy

Executor ABI **5**, core request ABI **11** and event ABI **3** require providers
and clients to be recompiled together. `lie_chat_template.reasoning` contains
thinking mode, effort and history policy; assistant-only
`lie_chat_details.reasoning_content` is copied at admission. Core/job snapshots
append physical reasoning-token counters, a subset of confirmed output tokens.
`lie_token_logprobs.reasoning` tags that same accepted-token stream. Persisted
DS4KVC framing is unchanged; the provider semantic cache identity advances and
rendered prompt tokens distinguish actual policies and history.

Initialize `lie_generation_policy` before set/snapshot. LOADING/READY accept
changes; failed/stopping cores refuse. The core gate captures policy at admission,
so changes affect later jobs only, with no provider call or extra thread.
Model serving defaults to thinking ON, effort xhigh and preserved history;
synthetic core fixtures default OFF. Request controls override captured defaults.
Output policy defaults to **16,384**, configurable from 1 to 1,048,576. Explicit
requests above policy refuse before executor work. AUTO resolves min(remaining
prepared context, captured ceiling), with bounded resource admission. This does
not qualify context fit or force fixed TG. [Semantic events](EVENTS.md) keep
reasoning separate from final answers/tools and credit accounting.

## Reasoning budget and generation policy ABI 2

Generation policy ABI **2** introduced `reasoning.budget_tokens` and `budget_set`;
current ABI **3** also includes the penalty defaults described above.
Zero disables forced closure. Requests inherit the captured core budget unless
`budget_set=1` explicitly selects their value, including zero. Positive budgets
require thinking ON and a chat request; they are counted in accepted tokens,
including closing tokens. Existing jobs retain their admitted policy.

The provider declares closing token IDs through `lie_model_reasoning_close_tokens`.
Preparation refuses a budget smaller than the close sequence or leaving no
answer token under the resolved total/context limit. Unsupported models refuse;
there is no HTTP-specific marker injection. On the existing reactive owner,
`lie_sequence_force_next_token` replaces only the next draw. A forced dispatch
has a one-token budget and advances actual inference, grammar, sampler history
and KV/state. The core verifies the accepted ID before publication. MTP bursts
are bounded before the close and resume after the entire declared sequence,
including any answer separator after `</think>`. The parser closing the
reasoning frame does not discard the remaining forced IDs. The Qwen provider
tokenizes the owned renderer's `\n</think>\n\n` sequence; the core contains no
Qwen-specific token IDs. Cancellation and consumer
credits retain their normal contracts; no extra worker is created.

Forced tokens count once within output and throughput, and additionally in
`forced_reasoning_tokens`. Only tokens accepted while the reasoning frame is
open also count toward reasoning; post-close separators belong to the answer.
The cap reserves the complete sequence, so the reasoning count can finish below
the cap by the number of post-close tokens. Their constrained logprob is zero. Job
`reasoning_token_limit` reports the resolved cap, zero when disabled.
The disabled path makes neither provider call. Natural EOS before the cap
still ends the response; budgeting does not guarantee a valid answer.
DS4KVC framing and persisted model state do not change. CPU fixtures and masked
adapter compilation do not qualify original-weight AR/MTP/cache quality.

## Diagnostic ABI 3 and retained output capacity

`lie/diagnostics.h` defines an additive tagged snapshot, independent of the
executor/request ABIs. `lie_core_diagnostics_enable` is default-off and refuses
mode changes with admitted/preparing jobs. `lie_core_diagnostics_snapshot` never
resets it. See [timing scopes](METRICS.md#optional-pipeline-diagnostics), including
overlap and partial-interval rules. No extra worker or model-specific contract
is introduced; source consumers must link the new core implementation.

`lie_job_output_capacity` returns the immutable admission-time output reservation
before prompt preparation. It includes AUTO policy/context resolution; later
policy changes cannot change it, while the prepared actual output limit may be
lower. AUTO records defer output reservation until `lie_record_attach`, which
charges the actual admitted job and journal atomically. Failure leaves the
record, quota and caller's job reference intact. HTTP's earlier explicit budget
resolution remains supported. Stored request AUTO semantics are preserved.

## Throughput ABI 2

`lie/throughput.h` is an additive C17 observation contract. Initialize
`lie_throughput_info` before `lie_core_throughput_snapshot`; invalid tags, sizes
or pointers refuse without changing output. The borrowed core must remain alive
through the call. Its existing gate serializes completed updates and snapshot
copying; a snapshot never waits for an executor or I/O result. Phase records now
include `scope` and `active`. Diagnostics ABI 3 embeds the updated phase type;
`lie_job_info` appends `prefill_timing_scope`. Rebuild static clients together.
Execution/request/checkpoint layouts and persisted cache bytes are unchanged.

`LIE_TIMING_EXECUTOR_CALLS` retains the existing completed-call clock.
`LIE_TIMING_PREPARED_PHASES` measures accepted preparation through completed
prefill or job cancellation, including I/O wait and ready dispatch delay. The
core publishes the interval union once a whole overlapping cohort closes;
rates are unavailable while `active` is nonzero. Completed cohort counters stay
visible. Job timings retain individual elapsed intervals and cannot be summed
for core throughput. I/O buffer draining after job cancellation is a lifetime
obligation, not confirmed prefill work. Serial call diagnostics retain their
own boundaries and never include the overlapping phase union.

`lie_throughput_rate` is the shared API/stdout arithmetic: `chunk=false` selects
the core-lifetime weighted mean, `true` selects the current service interval.
Unavailable rates return false and leave the output double unchanged. The
ledger uses the same monotonic source, allocates no per-token storage and
creates no thread. Unsupported providers take the original timing path without
additional clock samples. Counters saturate; validity identifies overflow, invalid
clocks or unknown work from failed calls. A failed/unknown interval permanently
invalidates that phase's rates for this core instance. Raw counts remain visible.
See [measurement semantics](METRICS.md#shared-core-throughput).

## Qwen text rendering ABI 2

`lie/qwen_chat.h` is an additive, transport-independent C17 model component.
Initialize `lie_qwen_chat_options` with its initializer; the tagged layout and
configured context (1 through 1,048,576 tokens) must be valid. The renderer
borrows immutable normalized messages/tools and applies the existing C17
tool-result correlation. It preserves Qwen thinking ON/OFF, effort and assistant history,
Unicode stripping and generation prefix. The `tool_format` member defaults to
AUTO and uses the shared tool policy below; JSON explicitly selects compatibility
guidance. Rebuild renderer consumers for the new tagged options layout.
It is a native family renderer, not a general Jinja interpreter or tokenizer.

`lie_qwen_chat_render` measures before writing. `LIE_BUFFER_SMALL` reports the
required byte count without changing the output; other refusals preserve both
output and required count. Success writes exact bytes and a trailing NUL,
excluded from the count. Borrowed inputs must remain immutable for both passes,
and output storage must not alias inputs or the required/error destinations.
Message, tool, call and argument counts use the existing bounded chat contract;
aggregate input is limited to 32 MiB. The existing conservative estimated-prompt
bound is retained: the larger of 1 MiB and 128 bytes per configured context token.
Strict-definition validation uses the shared C17 JSON value parser.

The adapter selects this text path with default-ON `LIE_C17_CHAT_TEMPLATE`; OFF
retains the original control. GGUF recognition, tokenization, image rendering,
model/session state and numerical execution remain provider responsibilities.
The CPU pristine-reference check qualifies bytes/refusals only. Existing
renderer options ABI is 2. This increment does not change executor or request
layouts. The separate reasoning increment above changes executor,
request and snapshot layouts; persisted DS4KVC framing remains unchanged.

### Shared tool format policy ABI 1

`lie/tool_format.h` supplies initialized, tagged `lie_tool_format_plan` values.
`lie_tool_format_select` borrows immutable normalized tools, validates bounded
definitions and records strictness for up to 128 tools. The core uses this
decision for required/strict admission; the renderer and sampler pass the same
model syntax and preference to choose their format. Refusals preserve the plan.
There is no global state, model access, worker creation or grammar compilation.

AUTO chooses native only for entirely strict lists with representable direct
object schemas. Other strict shapes use the full JSON schema compiler, without
relaxing validation. `lie_schema_frontend_native_shape` is a representability
probe, not schema validation; the selected compiler remains authoritative and
may refuse an invalid or unsupported schema. Explicit NATIVE refuses rather
than falling back. The compatibility sampler switch forces JSON in rendering
and generation together, including the legacy/image renderer binding.

Current semantic output/history strings are NUL-free. A schema containing
decoded U+0000 in a key or string value now refuses before core queue admission
(`lie_core_submit` returns its existing invalid-input code 3, leaving the job
NULL). The shared selector/renderer reports `LIE_UNSUPPORTED` with
`tool schema contains unsupported U+0000`, preserving output buffers/plans.
This includes nested const/enum/definition values and every syntax preference;
literal backslash-u0000 text is unaffected. The bounded scan adds no allocation
or thread. Generic C17 JSON and grammar primitives retain their wider domain.

This is an early refusal of known unrepresentable schema text, not complete
NUL support. Generic string schemas can still allow such output; final semantic
validation continues to reject it. End-to-end support requires length-aware
output values, tool history and transport validation together. The
[CPU receipt](../development/validation/schema-nul-admission-host-2026-10-10.json)
covers current admission and unchanged ordinary tool behavior; no model
qualification or performance claim follows from it.

Required/named non-strict tools use a JSON object grammar for their arguments,
with a constrained envelope/name and mandatory final argument validation.
Mixed lists retain exact strict constraints for their strict members. Optional
non-strict text requests remain unconstrained. Named selection filters the tool
list before both formatting and sampling. This adds no CLI format switch or
persisted cache layout; [CPU round trips and limitations](../development/validation/native-tool-format-host-2026-10-10.json)
do not establish original-model quality or performance.

### Literal content and typed cache continuation

The additive `lie_qwen_chat_render_spans` entry point returns the same bytes and
ordered `lie_prompt_span` ranges. Client/system text, retained reasoning, tool
results, serialized definitions, names and argument values are literal;
template delimiters and generated instructions are framing. `BUFFER_SMALL`
reports both byte and span counts without writing either buffer. Other refusals
preserve both counts. Input, output and count storage must be disjoint and
immutable throughout the measuring/writing passes. Empty content emits no span.

`lie/prompt.h` supplies the model-neutral ABI1 planner. A tagged description
borrows the rendered bytes, sorted nonoverlapping content ranges and actual
special spellings from the model vocabulary. Its `[begin,end)` plan uses absolute
offsets. Only content spans containing a complete spelling in that range are
split and encoded without special matching. Unaffected content stays attached
to framing, retaining BPE boundary merges when later history adds literal
markers. Empty ranges return no segments; no segment adds BOS/EOS. Limits are
65,536 spans, 4,096 special spellings and 1,024 bytes per spelling. Invalid
descriptions leave destinations unchanged; a short segment buffer updates only
the required count. The planner allocates nothing and performs no model or I/O
operation. The adapter copies vocabulary spellings once per model owner.

Two additive executor functions support typed cache rebasing:
`lie_model_token_is_control` classifies all tokenizer control IDs, not only stop
IDs; `lie_model_tokenize_literal` disables control matching and adds no BOS/EOS.
They follow the existing owner-only tokenizer contracts. Providers must export
these symbols when rebuilt with the core; unavailable providers return
`LIE_UNSUPPORTED`. No existing struct layout or persisted cache format changes.

The shared core first accepts an exact physical prefix without extra metadata
reads. When BPE segmentation differs, it compares decoded prefix bytes and each
control ID's byte range against the prepared prompt. The suffix's complete
physical IDs are copied. A cut inside an ordinary token encodes only that
token's remaining literal bytes, then verifies round-trip bytes and absence of
control IDs before publication. Incompatible/unknown framing refuses textual
rebasing; ordinary physical prefix lookup remains available. An opaque custom
text key cannot rewrite input unless it also matches the decoded prompt.
This same policy applies to RAM and SSD. All temporary work is unpublished until
validated, so a refused candidate leaves the physical prompt unchanged.

The new literal handling applies to default-ON C17 text rendering. The original
OFF renderer and provider image path remain reference/qualification gaps. CPU
tests with synthetic vocabulary do not qualify original-model IDs or speed.

## Scheduling and trace ABI 1

The additive `lie/scheduler.h` contract leaves existing executor, request and
core/job-info layouts unchanged. Initialize `lie_schedule_info` and
`lie_schedule_event` before snapshots or reads; invalid tags refuse without
changing the output. Calls borrow the core, whose lifetime must cover the call.
The existing core gate serializes configuration, snapshots and trace reads.

### Multi-user benchmark scheduling

`synapse-lie-bench --suite core` resolves the final user count after reading
the profile and Chat choices. With two to eight users the default is
`cold-exclusive`, as on the HTTP server. Single-user core samples keep
`fair`. Use `--scheduler fair` or `--scheduler sweep` for diagnostic controls
and `--scheduler cold-exclusive` to request exclusivity explicitly. The
single-user corpus walk keeps its existing policy and rejects this override.

The native `corpus-walk` sample in `tools/lie-bench.c` uses a fixed
sequence order. At C8 each of the eight sequences finishes every chunk
of its prompt increment before the next sequence starts. Only then can
the decode loop start. PP divides eight times the increment length by
the elapsed time of that serial phase. The timer excludes the subsequent
logits read, checkpoint capture and replay. In the reactive server,
eligible decode rows can also advance **between** complete cold prompts.
A validated partial hit keeps one serial prefill turn for the suffix
and allows eligible decode work when no cold prompt holds exclusion.

The requested `identity.scheduler_policy` and the observed
`core_ready.scheduler_policy` must match before sampling. The native and
Python reports accept legacy pairs with both fields absent. They reject
inconsistent receipts and comparisons across policies or between known
and unknown policies. A policy snapshot identifies configuration. Use
ordered owner events to prove that no decode started during a cold prompt.

The direct C17 core starts at revision one with `LIE_SCHEDULE_FAIR`
for `max_active=1` or `LIE_SCHEDULE_COLD_EXCLUSIVE` for two through
eight slots. The configured capacity determines this choice even when
only one user has arrived. The server requests cold exclusion at every
width by default. Callers relying on the former interleaving behavior
can explicitly select `LIE_SCHEDULE_FAIR` before submitting work.
`lie_core_set_schedule_mode` also accepts historical `LIE_SCHEDULE_SWEEP`
and `LIE_SCHEDULE_COLD_EXCLUSIVE`. A change applies at the next owner
turn. Switching into or out of exclusive mode requires an idle core,
including no queued or preparing jobs.
LOADING/READY accept eligible changes. Stopping and failed instances refuse.
The revision starts at one, increments for changes and is stable for
idempotent setters. The setter does not issue numerical calls.

FAIR checks decode, admits the oldest queued request when capacity permits,
and rotates active preparation/prefill jobs. It permits one progressing owner
action before reconsidering decode. A full cache restore reports readiness
progress even without a prefill call, so the owner does not await an unrelated
wakeup. An action
can still include synchronous preparation or cache work; this first slice
bounds prefill to one chunk per turn, not the cost of every owner operation.
SWEEP retains the previous live-slot scan followed by decode. Both use the
existing ready-row AR/MTP dispatcher and completed-return executor ABI.

With COLD_EXCLUSIVE the owner waits for any accepted decode ticket to retire,
then admits the oldest eligible cold prompt. The ownership interval spans
all chunks, including readiness gaps. No other prompt can prefill
and decode stays paused until the owner completes or safely retires.
The owner gives ready decode rows one batch opportunity before the next
cold prompt. The existing credit and provider limits still permit up to
eight rows. A validated full KV hit skips prefill. A validated partial
hit holds the same serial turn for its entire remaining suffix, without
acquiring cold ownership or pausing decode. Pending preparation and
region fences keep the turn until completion or safe retirement. A full
hit can restore and decode while an asynchronous suffix waits. During
a cold turn even a full hit must wait to decode. The cold grant and
release trace events continue to count only cold turns. Use the job IDs
on prefill begin/end events to check serialization across both types.

The eight-slot region fixtures in `tests/test_core_execution.c` hold
a restored suffix at a provider fence, admit seven cold peers and
verify that the suffix finishes before the next prompt starts. A second
fixture retires a full hit while another suffix waits, cancels the
current suffix and checks that the next one starts only after retirement.
These are synthetic provider checks.

The CPU control in `tests/test_core_scheduler.c` holds the first
two-token chunk until a second eight-token prompt arrives and six
existing decode rows have credit. FAIR starts seven decode batches
while a prompt is incomplete and SWEEP starts three. COLD_EXCLUSIVE
starts zero. It resumes the six peers and the first prompt together
before the second exclusive interval. All three controls reach eight
rows. These counts apply to this synthetic arrival sequence.

`lie_core_trace_enable` enables the preallocated 128-record ring, disabled by
default. Enabling/disabling neither clears pending records nor changes model
state. `lie_core_trace_next` returns one for a copied record, zero for empty,
or minus one for invalid arguments/tags. Reads allocate nothing and never lend
internal storage. Records bind stable per-admission job IDs, completed-return
prefill/decode calls, batch membership, output stalls, cache calls and retirement.
On numerical failure, reported frontiers remain last confirmed; zero confirmed
tokens does not prove that no device work occurred. Failed reporting preparation
before decode creates no numerical-call record. Saturating counters and explicit
overflow prevent a partial trace from masquerading as complete evidence.
Exclusive mode records `LIE_TRACE_COLD_PREFILL_ACQUIRED` once immediately
before the first preparation/dispatch and `LIE_TRACE_COLD_PREFILL_RELEASED`
after completion or safe retirement. The release status records completion,
cancellation or failure. `LIE_TRACE_PREFILL_REUSED` records the verified
number of reused tokens and their frontier, including full hits. All three
records carry the same stable job ID as the existing dispatch records.

This is a shared C17 policy/observation interface. It does not add asynchronous
GPU submission, owned model execution or an HTTP management endpoint.

Activation-observer ABI 1 (`lie/activation_observer.h`) adds owner-only model
geometry and `lie_sequence_prefill_observed`. The observer configuration is
copied for one ordinary cumulative-prefix prefill call. It borrows completed
host rows for the last physical prompt token, including a one-token tail.
Attention rows are projected hidden-width outputs; FFN rows contain all residual
branches. The private provider limits the host row allocation before submission.
Callbacks cannot reenter, mutate or retry executor work, and none remains after
return. Predictor/decode/verification rows are excluded. Unsupported providers
refuse without changing geometry output. Partial events do not prove completed
prefill, numerical equality, learned quality or performance.

C17 capture ABI 1 (`lie/steering_capture.h`) owns bounded component/layer matrices,
validates exact geometry/token identity and refuses duplicate or nonfinite rows.
FFN branches are averaged. Publication requires every selected row and successful
completion of the same physical prefix. Failure seals the collector; partial
counts remain available for diagnostics, without publishable learning input.
Direction ABI 1 (`lie/steering_direction.h`) owns bounded paired accumulation:
ordered compensated FP64 target-minus-contrast sums, unit L2 normalization per
layer and immutable binary32 output. Zero-norm layers refuse publication and
allow more pairs; rejected pairs preserve counts and accumulated values. No
model/platform type, device operation, HTTP dependency or thread enters either
primitive. Requested bytes include owners and owned arrays, excluding allocator
overhead and caller input. A file writer must encode headerless little-endian
binary32. Existing executor/request/core layouts and DS4 payload framing are
unchanged. HOST/sanitizer/syntax checks pass; HIP execution and learned-bank
quality remain pending.

The native C17 `lie-steering-build` client composes the activation/capture/direction
APIs without changing their ABI or existing structures. Its dataset and artifact
contract is [`synapse-lie.steering-build.v1`](../development/STEERING.md#native-bank-builder).
The authoritative preparation result requires process exit 0 and a terminal
`complete` journal event; captured rows alone do not authorize learning. Callback
I/O errors are checked after executor completion and never mutate its numerical
return status. No model/platform type enters the client or shared helpers.
The matching `4c703b3d`/r70
[HIP build](../development/validation/steering-build-point-build-2026-10-07.json)
verifies C17 builder/collector/learner objects and their primary-provider linkage
alongside both full providers. It does not execute these APIs on original weights;
activation and learned-quality qualification remain open.

Sampling-observer ABI 1 (`lie/sampling_observer.h`) is an additive diagnostic
contract. `lie_sequence_decode_mtp_observed` executes the ordinary single-row
MTP call on the device owner with a callback installed for that call only.
Each completed target draw, compact proposal or target verification borrows
raw logits, compact ID mapping, history, generated-token penalties, grammar
mask, exact RNG before/after and the actual proposal/result. A deferred target
draw is identified explicitly and consumes no second RNG draw.
Copy needed data inside the callback; do not retain pointers, throw, destroy
state or reenter executor APIs. A callback cannot veto, edit or retry work.
The callback configuration is copied for the call; its context must remain live.
Writer failures belong to the client and are checked after numerical return.
Invalid observer/owner/nested admission preserves the output. Unavailable
backends and adapters without the verified state-access provider explicitly
refuse; no observer remains after failure.
GPU greedy verification can omit host rows, so missing events cannot qualify
those predictions. Existing executor/request/core/state layouts and reactive
scheduling remain unchanged. Capture I/O is excluded from throughput claims.
The observation path and native MTP capture/replay pass HOST checks. The
[matching Point build](../development/validation/mtp-capture-point-build-2026-10-07.json)
also compiles both coherent providers and all six consumers, without GPU or
model execution. The [selected original Q4/Q8 text capture](../development/validation/sampling-mtp-text-point-2026-10-07.json)
subsequently passes complete original/C17/OFF probability/RNG/controller replay
in Release and unsuppressed sanitizers. The
[selected required-tool MTP capture](../development/validation/sampling-mtp-tools-point-2026-10-07.json)
also passes complete target masks, probability/RNG/controller replay and all
six natural-EOS calls. Proposals intentionally borrow no grammar mask; target
verification enforces it. Wider tool/quality/fault/resource/cost acceptance
remains open; greedy is host-head only.

Sampling-scope ABI 2, additive in the same header, lends passive observation
around a caller-owned operation through `lie_sequences_sampling_observed`.
It preserves ordinary AR, MTP and batch dispatch. Complete owner/row/ABI
validation precedes the one operation invocation. Admission refusal preserves
the info structure and executes no operation. Actual policy, DRY breaker
records and bias accompany each borrowed decision. Capture/allocation/callback
failure marks the separate scope info incomplete; it cannot replace a sampled
token, consume another RNG draw, retry work or change the operation's status.
Its separate two-span DRY view borrows the actual effective window, which can
differ from ordinary repeat/frequency history. The additive `lie_dry_history`
getter performs no allocation, preparation or numerical-state change. ABI 2
supersedes R1041's unqualified scope ABI 1; legacy observation ABI 1 is unchanged.
An opaque C17 integer tag correlates root samplers and their MTP clones without
retaining a scope pointer. Roots restore their previous tags on exit; stale
clones cannot acquire a later scope's identity. Classic samplers and other
providers explicitly report unsupported observation.

Core-sampling-observer ABI 1 (`lie/core_sampling_observer.h`) adds owner-only
configure/snapshot entry points without changing public core/request options.
The copied callback configuration can be installed or removed only with no
admitted, preparing or executing jobs. A new configuration resets counters and
increments its revision; removal preserves counters. Borrowed BEGIN, DECISION,
MISSED and END records correlate immutable job/output identities, initial
position/reasoning state, forced status and actual reservation width. END is
an executor-cycle outcome, not request retirement or successful HTTP delivery.
The observer is disabled by default; both bench and server share the same C17
dispatch boundary. No HTTP request can enable it.

Event-cap drops, absent provider observation and capture failure invalidate
the diagnostic scope while ordinary inference proceeds exactly once. The
core never retries an operation that has been invoked, including failure.
`missed_events` includes unavailable provider decisions and undelivered trace
records; it is not a count of missing output tokens. Writer I/O errors must
also be recorded by the eventual capture client. Callback pointers/data remain
borrowed and callbacks cannot submit, cancel, close or reenter executor work.
The focused HOST controls pass normally and with ASan/UBSan/default LSan.
The R1042 bounded C17 writer and explicit server startup attachment serialize
the borrowed data to private, exclusive files; output caps and I/O failures
cannot veto numerical work. The context outlives the joined core owner, and
final diagnostic status includes capture completeness and final I/O. The
[wire/lifetime contract](../development/SAMPLING-TRACE.md) distinguishes a footer
from successful fsync/close and requires the independent final receipt.
Actual HIP/provider linkage and original HTTP/MTP capture remain pending.
No throughput or original-model qualification is claimed by HOST checks.
[R1041 source-bound validation](../development/validation/mini-live-sampling-scope-r1041-2026-11-13.json).
[R1042 scope-ABI2/writer/HTTP HOST qualification](../development/validation/mini-sampling-trace-writer-r1042-2026-11-13.json)
supersedes that unqualified scope layout without changing legacy observation.

R1084 adds `lie_sampling_trace_open_selectedat` and
`lie_sampling_trace_close_selected` without changing public structures, callback
ABIs or legacy wire bytes. An immutable 1..16-token selection is copied before
observer installation; a distinct exclusive owner-only policy sidecar declares
partial coverage and separate source/selected-record bounds. Only selected
DECISION records are serialized with their original raw data. The full
`info.complete` flag always stays false in this mode. Typed close supplies a
separate selection-completeness boolean; the wrong close API refuses without
consuming its handle or modifying output. Source gaps/caps, writer faults and
failed owner retirement are never hidden. Full-mode strict completion remains
unchanged. The separate reader requires the sidecar and hash-bound actual
server close log/exit before accepting selection completeness. Zero matching
decisions establish no inference; a selected proposal is not an actual terminal
token. Four normal and four native sanitizer HOST tests plus 16 byte-identical
legacy files qualify this diagnostic block only. Real-provider capture and
physical terminal binding require fresh independent qualification.
[R1084 HOST contract](../development/validation/mini-selected-sampling-capture-host-r1084-2026-11-14.json).

R1180 adds `lie_sampling_trace_open_selected_boundedat` with an explicit
1..16777216 source-callback budget. The existing selected opener now defaults
to that source ceiling; serialized trace records remain bounded at4194304.
Public structure layouts, callback ABI1, wire versions, default record/byte/
scratch allocations and full-trace semantics remain unchanged. The sidecar
retains its actual source budget and old failed captures remain failed.
Initial-anchor source budgets share the raised core ceiling. This is a HOST
diagnostic change, not model/server requalification or a generation-quality fix.
[Source-budget checks and HTTP qualification limit](../development/validation/mini-sampling-source-budget-r1180-2026-11-16.json).

Initial-anchor ABI 1 (`lie/sampling_initial_anchors.h`) is a separate optional
C17 diagnostic consumer of the unchanged core observer. Tagged options/info
and open/observer/snapshot/close entry points use caller-owned output records.
The wrapper copies an optional downstream observer and forwards every borrowed
callback exactly once, including after its own capture failure. Downstream
context lifetime extends through wrapper close; close requires an idle/detached
or stopped and joined source owner plus its real final sampling snapshot.
Invalid close arguments preserve handle/output; a valid close frees the writer
even on final I/O failure. Neither a footer nor source coverage proves producer
exit, prompt binding, full entropy coverage or model correctness.

The server enables this writer with an owner-private `--debug-sampling-dir`.
Select `--debug-sampling-initial-targets` to include a trace or
`--debug-sampling-initial-only` to configure first-dispatch capture with
`lie_core_sampling_observer_configure_initial`. This additive API takes the
existing observer structure. It observes the whole selected batch when at
least one selected job has no published output. Snapshot counters cover those
batches. The existing configure function still observes every decode batch.
The default is off. HTTP request fields cannot
enable it. It preserves the existing selected/full trace schema and closes the
wrapper before its downstream writer. Failed owner retirement retains both
contexts and emits no false terminal footer. This adds no core/request/executor
ABI fields or sampler algorithm; original-model qualification remains separate.
[Server lifecycle and HOST checks](../development/validation/mini-initial-target-anchors-server-r1124-2026-11-15.json).

Prefill ABI 1 (`lie/prefill.h`) adds tagged `lie_prefill_options` and
`lie_prefill_info` without changing executor ABI 3, request ABI 8 or existing
core/job-info layouts. Initialize both structures before use. The additive
`lie_core_create_prefill(options, prefill, steering)` copies the options and
accepts an optional steering bank. A NULL prefill configuration, or zero
`capacity_tokens`, reserves the initial `options.chunk`; existing factories
retain that behavior. Initial chunk and capacity are in 1–32,768 and chunk must
not exceed capacity. The provider must admit scratch for the reservation, bounded
by its context. An insufficient advertised capacity fails readiness explicitly.

`lie_core_set_prefill_chunk(core, tokens, error)` changes the READY engine's
selection under the metadata lock. It allocates nothing, calls no numerical
provider and creates no thread. Invalid ranges return INVALID; exceeding the
immutable capacity returns RESOURCE_LIMIT. Loading, failed and stopping engines
refuse. Refusal preserves configuration. Revision starts at 1, increments on a
change and remains unchanged for an idempotent setter; exhaustion refuses.
The selection is copied at successful request admission. Active and queued jobs
retain their immutable chunk, capacity and revision, including after retirement.
`lie_core_prefill_snapshot` and `lie_job_prefill_snapshot` require initialized
outputs; refusal leaves them unchanged. Hold a job pin for its snapshot and do
not destroy a core concurrently with its APIs. The setter signals the existing
core notice descriptor. HTTP only projects this shared-engine contract.

The additive provider-owner `lie_sequence_configure_prefill()` binds the job's
chunk and copied semantic scope after any image attachment and before inference.
The provider publishes the selected chunk and scope in captured state and checks
them independently before any restore mutation. The Gufo binding uses the existing
C17 scoped-state codecs and canonical text positions when no image is present;
the model's numerical scratch reservation remains immutable. The direct reference
bench explicitly refuses this shared-core namespace operation.

Larger reservations use the verified provider's `Model::PrefillCapacity`;
the original unmodified provider explicitly refuses reservations above 2,048.
All numerical providers and consumers must rebuild coherently after this change.
The coherent r45 provider now passes selected original-weight PP8192/TG32
greedy output parity at chunks 2048/4096/8192 and fixed reservation 8192
([Point receipt](../development/validation/prefill-original-point-2026-10-07.json)).
A subsequent PP32768/TG32 comparison also passes exact greedy parity at chunks
2048/16384/32768 with fixed capacity 32,768/context 65,536/C1
([32K receipt](../development/validation/prefill-original-32k-point-2026-10-07.json)).
Live changes with active/queued jobs, cache,
cancellation/fairness and broader correctness/resource/performance remain pending.
The later r50 native AR PP32768/TG32/C2 probe passes an actual in-flight setter,
immutable active/queued selections, full peer output against the baseline,
withheld-credit peer progress and borrowed-output stability. Cancellation during
prefill retires with zero output and a fresh complete request matches the baseline
([live Point receipt](../development/validation/prefill-live-original-point-2026-10-07.json)).
RAM/SSD/MTP and broader quality/fault/resource/performance acceptance remain open;
the selected functional pass does not change the ABI or qualify throughput.
Separate AR RAM/SSD PP8192/TG32/C1 probes now pass complete-prefix reuse across
2,048 → 8,192 → 2,048 selections at fixed capacity 8,192/context 16,384.
All five outputs per mode and all ten across modes match, with cold/hot calls
4/0/1/0/0. SSD has RAM disabled and performs real full-prefix reads
([cache Point receipt](../development/validation/prefill-cache-original-point-2026-10-07.json)).
This qualifies these selected namespace transitions; MTP and broader
quality/fault/resources/performance remain separate open gates.
The matching r50 original Q4/Q8 MTP probes subsequently pass live C2 and both
five-stage RAM/SSD C1 paths at PP8192/TG32/context 16,384/capacity 8,192.
All complete outputs match the same-runtime serial AR reference; SSD restores
the full prefix with RAM disabled. In-flight immutable selection, withheld-credit
peer progress, borrowed-output stability and prefill cancellation/recovery pass
([MTP Point receipt](../development/validation/prefill-mtp-original-point-2026-10-07.json)).
Broader MTP sampling/grammar, quality/fault/resource and performance gates remain
open. No ABI layout, numerical algorithm or worker-count change accompanies
these qualification results.
See [configuration](../guides/USAGE.md#context-and-concurrency) and
[cache identity](STATE.md).

Kernel-plan ABI 2 is an additive tagged C17 contract in `lie/kernel_plan.h`.
The provider resolves it on its owner thread during model admission and
`lie_model_kernel_plan_snapshot` copies the selected plan and owner-thread
host launcher counters. The shared
core validates its bounds, provider and entry names before publication;
`lie_core_kernel_plan_snapshot` copies it under the metadata lock for bench,
server or management clients. The core refreshes the counters only after a
sequence retires; HTTP and token callbacks do not call the provider. Clients
initialize their output first. Invalid
tags leave output unchanged. Unsupported providers return `supported=false`
with no entries. Each GLM entry identifies a matrix role, prefill/decode
phase, admitted GGUF storage type and dimensions, requested specialized route,
selected variant and fallback reason. The synthetic `kda.qkv.group` entry has
role `UINT32_MAX` and no single storage type; its three constituent entries
carry the actual Q/K/V types. Numeric role, variant and reason IDs are scoped
to `provider`. The fingerprint hashes these selections, not model bytes or counters.
At admission every supported entry has zero `dispatch_count` and zero
`observed_route_mask`; no request has run on the newly opened model. The core
refuses stale or incomplete launcher observations.
`compiled` means the selected implementation is present; the generic fallback
is present even when the specialized route was not requested. `dispatch_count`
counts successful host launcher returns for a role and phase, and
`observed_route_mask` identifies provider-scoped host paths. Paired/grouped
calls count once per participating role; the synthetic KDA group also counts
the grouped call. Zero means no completed request observed that path. This
snapshot does not prove GPU execution or model parity. It changes no existing
executor, request, core-info, state or cache structure layout.
The bench and Actuator use one JSON projection; its fingerprint is a fixed-width
hexadecimal string to preserve the full 64-bit identity in web clients.

Attention-dispatch ABI 1 is a separate tagged C17 contract in `lie/dispatch.h`.
`lie_model_attention_dispatch_snapshot` runs on the model owner and performs no
device call or wait, including after a provider fault.
`lie_core_attention_dispatch_snapshot` copies the last returned owner snapshot
under the metadata lock and is callable by clients through STOPPED. Initialize
outputs before either call; refusal leaves output unchanged. Unsupported
providers return an explicit `supported=false` view, not inferred zero work.
Existing executor, request, core-info, state and cache layouts are unchanged.
The private numerical producer adds a borrowed observer and host-helper argument;
its complete ON/OFF provider and consumer archives must rebuild together.
The build receipt requires a typed boolean observer selection and exact owned
source/header and recipe identities. Matching HIP compilation and GPU
qualification remain in the final combined phase.
See [dispatch measurement semantics](METRICS.md#prefill-attention-dispatch).

`lie_attention_mask_span_fits` adds a pure C17 host extent check without changing
dispatch ABI 1 layouts. It separates allocated mask-row pitch from the visible
word span and the provider's workspace capacity. Zero geometry, short storage,
excess live words and a uint32 token-frontier overflow refuse. It inspects no
mask memory and performs no allocation, device work or synchronization. Providers
retain pointer validity and their other geometry checks. The Point recipe uses
this check before sparse WMMA. Short visible spans retain the 2,048-word
workspace. Default-ON `LIE_LONG_CONTEXT_WMMA` admits a separate 8,192-word
specialization through 1M tokens, with 32 local words per thread and enough shared
union storage for wider noncompact masks. The compact-list threshold, mask-row
stride, key order and WMMA/softmax arithmetic stay unchanged. OFF retains the
short-workspace guard and scalar fallback at greater depths. The producer and
consumer must agree on the receipt's typed boolean `long_context_wmma`; old or
mismatched receipts refuse. Public ABI layouts, state formats, reactive scheduling
and worker counts are unchanged. Original-weight numerical/quality/resource and
performance qualification of the long specialization remains pending.

Executor ABI 3 adds `rope_profile` to `lie_model_options` (20 bytes, offset 16).
ABI 2 callers must rebuild: version and size checks reject the old structure.
The shared C17 `lie/rope.h` contract supplies immutable native/YaRN2/YaRN4
plans, frequency tables and cache identities. The adapter uploads the selected
plan for attention and indexer rotary lanes. Scalar AR, sampling, MTP and
vision operations keep their existing meanings.
See [context configuration and qualification](../guides/CONTEXT.md).

The additive `lie_backend_dense_sampling()` diagnostic identifies dense selector
ownership independently of request ABI 8 and generation ABI 3.
`lie/sampling.h` defines the separate model-neutral C17 sampling ABI 1:
borrowed rows/masks/counts, caller-owned bounded workspace and explicit RNG.
See [ownership and remaining delegated state](../development/C17-SAMPLING.md).

JSON value ABI 1 adds initialized `lie_json_value_slot` operations for owning
roots and borrowed nodes, including lazy initialization, copy/move, assignment,
root transfer and scalar queries. An owning move preserves the source's scalar
kind/value and transfers its exact root; a borrowed move preserves source identity
and clears payload only after success. Slots require caller synchronization and
cannot be copied with struct assignment. Later move refusal may materialize a
lazy pointer without changing logical values. Existing tree descriptions,
engine/state/cache/event/metric layouts are unchanged. HOST lifecycle/parity
checks and selected matching `dbdac28d` AR/MTP GPU controls pass
([receipt](../development/validation/c17-json-slot-point-gpu-2026-10-06.json)). See
[owned JSON values](../development/C17-SAMPLING.md#owned-typed-json-values).

Schema-number ABI 1 retains its existing layouts and adds default native
conversion semantics: each NULL serialize/parse hook independently uses the
owned C17 binary64 codec and ignores `conversion_context`. Overrides remain
caller-owned. Native conversion refusal preserves outputs and reports CALLBACK
with a static diagnostic; the private adapter projects the original typed error.
The initialized description still requires its borrowed schema reader.
[HOST controls](../development/validation/c17-schema-codec-host-2026-10-06.json)
pass; matching GPU qualification of this later source remains pending in the
owner-requested final phase after functional implementation.

`lie/schema_compiler.h` adds separate model-neutral compiler-context ABI 1.
It owns temporary builder, reference/predicate memos, derived-root store,
primitive IDs and container/enum counters. Child hooks inherit the paired
context allocator unless explicitly overridden. Caller serialization, opaque
identity lifetime and each child's bounds/accounting remain required.
Creation retires partial children without publishing the context. Initialization
registers whitespace once and builds primitives; publication uses the existing
schema-compile workflow. Explicit phases refuse reuse after failure/publication.
Program and prompt remain independently owned; their allocator/predicate hooks
must outlive them. Stable borrowed field views expire at context release.
Existing engine/state/cache/event/metric layouts and versions are unchanged.
This context and default-ON adapter integration pass combined HOST controls;
matching GPU remains pending. See [C17 compilation context](../development/C17-SAMPLING.md#compilation-context-and-bootstrap).

`lie/schema_frontend.h` adds complete native compilation ABI 1. A one-shot C17
context owns initialization, schema/leaf policy bindings, temporary/derived node
lifetimes, predicate registration and bounded retained diagnostics. Published
program and states borrow the independently owned sealed predicate table; retire
them before the table. Prompt has independent ownership. Inputs/context may
retire after successful publication; paired allocator hooks outlive output
dependencies. Failure preserves output and diagnostic details remain valid until
context release, even after input/staging retirement. Requested diagnostic detail
heap defaults to2MiB; existing private child limits apply separately. Source and
default-ON production integration pass combined HOST controls; matching GPU is pending.
Existing model/worker/cache/state/HTTP/event layouts remain unchanged. See
[native frontend](../development/C17-SAMPLING.md#native-production-schema-frontend).

`lie/schema_string.h` adds separate string-leaf construction ABI 1. Preparation
publishes a bounded value-copyable plan with borrowed pattern bytes and owned
format bytes. Compilation owns Unicode/regex staging and publishes a retained
immutable lexeme; native stage errors preserve ordered length/format/parse/DFA
failure classes. Optional caller-owned full-scalar programs enable explicit
unrestricted reuse without a mutable C global cache. Paired allocator hooks
inherit into child modules and outlive published dependencies; ICU allocations
remain outside their accounting. Refusals preserve plans/output handles. This
source passes combined HOST controls; matching GPU remains pending. Existing
worker/state/cache/HTTP/event layouts remain unchanged. See
[native string construction](../development/C17-SAMPLING.md#native-string-schema-construction).

`lie/schema_arena.h` adds separate native schema-staging ABI 1. It owns copied/
created JSON roots, exposes raw-node reader/writer callbacks and transfers exact
roots explicitly. Mutations target arena-owned staging trees; failed operations
require retiring the staging scope. Direct clone/put/append_member/append accept
a NULL copied source as JSON null, matching the JSON-value contract. Targets,
transferred roots and reader/writer schema-node handles must remain non-NULL;
use an explicit null node through the schema binding. Layouts and ABI version
remain unchanged. Child allocators/view hooks and limits keep
their JSON-value/store contracts. Taken roots retain those hooks independently;
borrowed source/error spans expire with their trees. No model, HTTP or thread
ownership enters the arena. Value/store refusal reasons remain typed C records;
private exception/facade translation is outside the core. Existing layouts stay
unchanged. Source integration and null-copy lifetime regressions pass combined
HOST controls; matching GPU remains pending. See
[native schema staging](../development/C17-SAMPLING.md#native-schema-staging).

Grammar-number ABI 1 adds `lie_number_compare`, `lie_number_multiple` and its
allocator/work-budget variant without changing existing layouts or versions.
Complete JSON decimal spans are compared exactly; divisibility requires a
positive step and admits negative values/signed zero. Inputs are borrowed and
disjoint from the result; invalid input, aliasing, resource, allocator and work
refusals preserve it. The existing 4,096-byte/exponent and bounded decimal
arithmetic limits apply. Comparison uses constant bounded stack storage and no
heap; divisibility owns/retires a temporary workspace through paired hooks.
These additions and their shared final-validator integration pass combined
HOST controls; matching GPU remains pending. See
[final decimal output validation](../development/C17-SAMPLING.md#final-decimal-output-validation).

`lie/schema_integer.h` adds standalone C17 ABI 1 calls for exact integral
binary64 magnitude, exact integer comparison and signed grammar compilation.
`lie_schema_integer_compare` borrows a complete JSON number span and compares
its mathematical integer to a represented finite binary64 boundary, returning
`-1`, `0` or `1`. Integral decimal/exponent forms are accepted; fractional or
malformed spans, nonfinite boundaries and input/output aliasing refuse without
changing the result. Work is linear in input length, with constant stack and
no allocation or exponent-sized intermediate. The shared final output validator
uses this comparison for integer classification and numeric bounds. It reuses the
existing borrowed schema reader and caller-owned private builder; failures
preserve results and failed builder mutations require retirement. Existing
engine, sampling, grammar, state and HTTP layouts are unchanged. Original/ON/OFF
HOST witnesses pass; the `050ae826` correction's matching HIP ON/OFF build and
37 general plus 66 integer checks in each original-weight AR/MTP mode pass. See
[signed integer bounds](../development/C17-SAMPLING.md#signed-integer-bounds).

The `1bff953` Point build keeps these layouts and versions unchanged. Its
private adapter include-path and full snapshot-initialization fixes add no
public ABI. [Original-weight AR/MTP controls](../development/validation/c17-sampling-point-gpu-2026-10-05.json)
qualify that frozen integrated build within the stated wire/profile scope;
they do not qualify an unfinished finite-value ABI or a complete owned executor.

The matching `20777005` source/provider/application passes selected
original-weight AR/MTP controls with the existing engine/state/worker/HTTP
layouts unchanged. The [receipt](../development/validation/c17-binary64-point-gpu-2026-10-06.json)
does not qualify individual branches, private resources/cost or a fully owned
model executor.

`lie/binary64.h` adds separate ABI 1. The synchronous, model-neutral C codec
formats finite IEEE754 binary64 into caller storage without a NUL and parses
full strict JSON number spans with nearest-even rounding. Signed zero survives;
overflow/nonzero underflow, invalid syntax, aliasing, insufficient capacity and
tagged text/work budgets refuse without publishing outputs. Defaults cap text
at UINT32_MAX bytes and work at 64 million units. No pointers are retained,
heap allocator is called, locale/FENV is changed or model/device/worker is
created by these public calls. Bundled pinned Ryu retains its separate license.
Existing engine/sampler/grammar/state/HTTP ABI and DS4 framing remain unchanged.
See [host validation](../development/validation/c17-binary64-host-2026-10-06.json).

`lie/json_parse.h` adds separate ordered-event parser ABI 1 through
`lie_json_parse_events`; the existing `lie_json_parse` tools API is preserved.
Callbacks copy borrowed spans before returning and discard all staging on any
refusal. Parser allocations retire before return. Defaults bound input and
owned heap at 64 MiB each, container levels at 128 and lexical/key work at
268,435,456 units. Complete syntax, decoded duplicate-key checks and strict
UTF-8/escape handling are C17; no upstream type enters this header.

`lie/json_value.h` adds separate typed-value ABI 1. Opaque roots own allocator
domains, scalar/string/key bytes and ordered array/object children. Borrowed
children keep their identity across sibling growth; payload replacement or root
release invalidates borrowed spans/views. Release accepts roots only. Copies
stage before replacement; moves retire the source only after success. Refusal
preserves content and output handles, while diagnostic counters may advance.
Duplicate append retains order and lookup selects the first exact byte key;
parsing rejects duplicate keys. Defaults are 64 MiB requested heap, 262,144 nodes,
512 value levels and 268,435,456 copy/output work units. Allocator and optional
aligned private-view hooks are paired, nonthrowing and outlive their roots.
Immutable reads may run concurrently; mutations/release require caller
synchronization. Serialization callbacks can receive partial staging, which
must be discarded on failure. Private C++ reference/string/error projections
remain adapter glue. Existing engine/request/generation/state layouts, DS4
framing and reactive worker contracts are unchanged. See
[ownership and limits](../development/C17-SAMPLING.md#owned-typed-json-values)
and the matching selected
[AR/MTP qualification](../development/validation/c17-json-value-point-gpu-2026-10-06.json).

`lie/json_store.h` adds independent root-collection ABI 1. C17 adopts exclusively
caller-owned live JSON roots and transfers them back unchanged with `take`.
Child and duplicate adoption refuse; cross-collection double ownership violates
the caller contract. Roots, child identities and private views survive table
growth. Refusal preserves caller ownership and outputs; release retires every
root still held. Defaults bound cumulative successful adoptions at 262,144
(taking a root does not refund this budget) and collection heap at 16 MiB,
including table growth overlap. Root domains retain separate allocators/budgets;
all allocator/view contexts outlive their respective collections and taken roots.
Operations require caller synchronization and non-reentrant hooks. The additive
`lie_json_value_is_root()` query changes no typed-value structure or version.
Existing execution/request/state/HTTP layouts and cache framing are unchanged.
See [derived value ownership](../development/C17-SAMPLING.md#derived-schema-value-ownership).

`lie/schema_compile.h` adds independent compilation ABI 1. Its descriptor binds
the native root/visitor, paired allocator and nonthrowing predicate callbacks.
Success publishes an independently owned prompt, immutable program and root;
refusal leaves the result untouched. The builder/input may retire after success;
predicate and allocator contexts have the documented longer lifetimes. Defaults
bound serialized schema bytes at 2 MiB and prompt heap at 8 MiB including growth
overlap. Existing public layouts/versions and cache framing are unchanged.
The private default-ON prompt getter/storage changes require complete matching
ON/OFF providers and frontend consumers to rebuild together. HOST checks and
matching selected HIP/original-weight AR37/MTP37 controls pass for private
LIE/model/reference consumers; the official Gufo HTTP frontend is not built.
See
[publication contract](../development/C17-SAMPLING.md#schema-compilation-and-prompt-publication).

`lie/grammar_lexeme.h` adds model-neutral primitive/table/memo ABI 1. Immutable
tagged predicates own their alphabet/options and retain C numeric/DFA policies;
the additive `lie_number_retain` and `lie_regex_retain` calls extend opaque
ownership without changing existing public structures or versions. Retain
requires an already-owned reference; final release retires dependencies.
Predicates default to 64 MiB text/state. Tables and construction-only identity
memos default to 262,144 items and 64 MiB direct requested bytes, including
their bodies and overlapping growth buffers. Retained predicates/policies,
allocator overhead, stack, C++ projections and process/device costs are excluded.
Refusals preserve logical contents and published outputs; table/memo capacity,
peak and allocation diagnostics may advance. Input/output payloads may overlap;
length/match metadata must be disjoint.

Sealed ordered tables reject mutations and export C-only grammar hooks. Clone
produces an independent mutable table retaining the same immutable predicates.
Memo keys are borrowed identities, never dereferenced, and first publication
wins. Memo reads require quiescent mutations. Mutation/release require caller
serialization and retiring all borrowers. Paired aligned allocators outlive
references and support caller concurrency. No worker, RNG, model or persisted
cache enters these calls. Existing engine/state/HTTP layouts and DS4 framing
remain unchanged. See [ownership and limits](../development/C17-SAMPLING.md#owned-primitive-predicates)
and the matching selected
[AR/MTP qualification](../development/validation/c17-lexeme-point-gpu-2026-10-06.json).

The additive `lie_grammar_state_duplicate()` call deep-copies an opaque snapshot
using its saved allocator and limits. No grammar program or predicate is accessed;
frame order/bytes are exact and successful copies have independent storage.
Refusals preserve input and output handles. The allocator context must outlive
all copies; borrowed frame spans expire on owner release. Existing public
structures and ABI versions remain unchanged. The default-ON private C++ request
type now owns this C snapshot and must match the provider's selected compile
option; it is not a public C ABI. See
[request snapshot ownership](../development/C17-SAMPLING.md#owned-request-grammar-snapshots).

`lie/schema_root.h` adds independent ABI 1 for synchronous root admission and
construction. The caller supplies immutable node readers, a body visitor and a
builder. Schema mode validates resolved local-reference root identities but
visits the original root; object-only mode uses initialized generic JSON
primitives and may receive a NULL schema. Temporary identity storage uses the
reader's paired allocator and retires before Visit/return. Defaults bound
identities at 262,144 and whole-chain reader work at 64 million units. Refusal
preserves outputs; earlier visitor/builder mutations require retiring failed
compilation. No pointer/device/worker/RNG or persisted state is retained.
Existing public structures and versions stay unchanged. See
[root ownership](../development/C17-SAMPLING.md#root-schema-admission).

`lie/grammar_composition.h` adds independent composition ABI 1. The synchronous
core constructs immutable reasoning/tool marker automata, quotes arbitrary name
bytes, reuses argument-program identities and remaps ordered tables/predicate
slots. `lie_grammar_program_describe()` additively exports a borrowed description
until program release. Source origins remain alive until imported predicates
are retained by the caller; the composed view itself owns tables/name copies.
Caller-bound predicates and an independent runtime program outlive construction
retirement. Paired allocators, bounded work/tables and refusal preserve published
outputs and retire partial work. Defaults retain 262144 rule/class/lexeme limits
and 64 million work units. The C17 predicate table now retains imported leaf
identities; the adapter still projects templates and translates exceptions.
Existing engine/sampler/grammar/state/HTTP
layouts, DS4 framing and reactive worker contracts remain unchanged. See
[host validation](../development/validation/c17-composition-host-2026-10-06.json).

### Native tool grammar construction

`lie/tool_syntax.h` ABI 2 declares bounded model syntax independently of HTTP
and provider types. Its eight delimiters and reserved parameter marker are
nonempty and at most 64 bytes each; construction copies their bytes. Rebuild
consumers of the earlier declaration. `lie_qwen_tool_syntax()` supplies Qwen's
data. The reserved marker must occur in the parameter's framing delimiter.
Raw values exclude NUL and that marker, including occurrences crossing into framing.
Typed JSON values may contain it inside quoted strings; the complete and
streaming output parsers apply the same quote/escape-aware scan.
The current contract describes one envelope per call; grouped envelopes and
explicit string/type attributes need a further declaration rather than an
implicit model-name condition. Native identifiers use the documented 128-byte
ASCII subset.

`lie_tool_syntax_key()` serializes the ABI and nine length-prefixed spellings
into caller storage bounded by `LIE_TOOL_SYNTAX_KEY_BYTES` (589 bytes). Its
identity is independent of addresses, padding and locale. Invalid declarations
preserve both output destinations. This additive entry point leaves ABI 2
layouts unchanged.

`lie_schema_frontend_compile_parameters()` reuses the existing schema validator
and publication/lifetime contracts. It supports direct closed object roots with
at most 128 directly typed properties; nested JSON values retain the existing
schema language. Strict mode still requires every property. Up to ten fields
permit any order without duplicates; larger objects retain schema order. Root
references/unions/finite objects and directly untyped/union/reference parameters
refuse. Raw strings retain Unicode, length, pattern, format and filtered
enum/const constraints, intersected with the delimiter's representable language.
Finite strings containing NUL or containing/overlapping a delimiter or reserved marker refuse. Other schemas
requiring reserved delimiters must remain on a separately validated format;
this compiler does not promise a general emptiness proof for that intersection.
The retained prompt describes the original schema, not a replacement chat
template. A failed construction must be retired; outputs publish atomically.

`lie_lexeme_delimited_create()` adds immutable `LIE_LEXEME_RAW_STRING` without
changing existing ABI layouts. It retains a quoted-string predicate's policy,
copies a delimiter, and consumes NUL-free literal UTF-8 plus the first complete delimiter.
Its fixed 24-byte state holds the quoted-string state and pending delimiter
length; quoted escapes are virtual input to the existing policy, never changes
to argument text. Scalar limits count content only. DFA scratch and work limits
remain in force. Canonicalization changes copied mask keys only. Predicates may
outlive compiler/input storage through the existing retained table contract.
The additive `lie_lexeme_delimited_excluding_create()` also copies an optional
reserved spelling and packs its partial match into the same 24-byte state.
Framing is excluded from content limits; a marker beginning in content and
ending in framing is rejected before publication. The older constructor keeps
its original delimiter-only behavior. See the
[reserved-marker regression receipt](../development/validation/native-tool-reserved-markers-host-2026-10-10.json).

`lie_composition_native_tools()` imports these native argument programs and
model delimiters. Required mode permits only whitespace before a call;
automatic mode permits preceding prose. After a call, only whitespace or an
explicitly permitted parallel call is accepted. Filtering the tool list selects
a named function. The normal reasoning composition wraps the result. Source
programs/tables remain alive until their lexeme origins are retained; then the
independent composition owns its tables and the caller owns its bound predicates.
The existing JSON composition entry point is unchanged. The transitional
provider selects these construction APIs through the shared format policy.
See [host controls and limits](../development/validation/native-tool-grammar-host-2026-10-10.json).

The private provider's `ToolParameters` and `WithNativeTools` factories project
these C17 programs into the existing sampler. They retain compiled parameters
and compositions in separate existing C17 caches keyed by complete syntax and
strictness. Mixing JSON parameters or a different native syntax is refused.
The private C++ handles do not implement schema policy, transitions or eviction.
The [sampler fixture](../development/validation/native-tool-provider-host-2026-10-10.json)
checks token masks, EOS, copied state and cache retirement. The format-policy
round trips additionally cover rendering and complete/streamed output parsing.
Original-model qualification remains pending; the admitted Mini runtime is frozen.

`lie/grammar_cache.h` adds separate compiled-schema cache ABI 1: copied byte
keys, bounded entries, opaque retained values and explicit release. Concurrent
calls serialize internally; retain/copy callbacks run under the lock and release
runs after unlock. Hooks must not throw or reenter; release/allocator contexts
support concurrency and outlive retired operations. Refusal preserves outputs
and entries. Destruction requires quiescence; client copies survive eviction.
No request/generation/engine, worker, RNG or persisted DS4 layout changes. See
[cache ownership and ordered eviction](../development/C17-SAMPLING.md#compiled-schema-cache).

`lie/sampling_history.h` adds separate model-neutral history ABI 1: tagged options,
caller-owned token/penalty storage and growth callbacks. Reset counts prompt tokens
only for repetition; accept counts all committed generated tokens independently
of the repetition window. Refusal preserves logical state; capacities/scratch may
change. Independent copy leaves RNG and grammar to their owners. The transitional
provider originally kept its ON/OFF vector layout; current unverified default-ON
source uses the additive native storage contract below. Public executor, request,
generation and persisted-state layouts are unchanged.

`lie/sampling_storage.h` adds separate model-neutral storage ABI 1. Initialized
inline owners hold bounded history/probability buffers, requested-byte diagnostics
and allocator hooks. They are move-only C ownership records: use native clone/
move, never shallow copy. Clone stages an independent allocator domain, preserves
the destination on refusal and leaves source ownership unchanged. Move transfers
exact buffers/hooks, rebinds history callbacks and leaves an empty initialized
source; move records must be disjoint or self. Default 64 MiB requested heap caps
include old/new growth overlap per owner; body/allocator/private overhead and
other owners are separate. Probability workspaces preserve unpublished capacity
and count is explicitly published without initializing entries. Reset changes
history options only on success. Paired hooks outlive owners and callers serialize
operations/retire borrowers. No RNG, device, thread or persistent KV state is owned.
Default-ON private sampler/distribution layouts change; all private provider and
consumer translation units require a matching complete rebuild. Public C engine/
HTTP/cache/event/metric contracts are unchanged. Source/fixtures remain unverified
until final qualification. See [native storage](../development/C17-SAMPLING.md#native-sampler-buffer-ownership).

`lie/request_sampler.h` adds request-sampler ABI 1. One opaque C17 owner holds
the policy copy, bounded history, DRY state, grammar snapshot and draw state.
Immutable grammar program and vocabulary are borrowed together and must outlive
all speculative clones. Create/clone produce independent mutable state; reset
preserves RNG but clears a deferred token; accept changes neither. Grammar and
DRY validation precede history publication, and a failed transition preserves
the logical request state. Callers serialize transitions and release borrowed
views before mutation. The selected Gufo sampler uses this owner through a
private C++ exception/span facade; the format-only OFF sampler retains its
previous layout. Numerical logits and bias loans remain outside this ABI.
For reporting, `prepare_report` prepares DRY before the provider's immutable
mask lookup; `report` adjusts the caller-owned masked row in place with the
same penalty, bias and temperature order. Neither function owns the mask or
row storage.
`lie_request_sampler_sample` takes borrowed full-row logits, bias and optional
mask plus a caller-owned probability workspace. It consumes a valid deferred
token before numerical work; otherwise it chooses the existing C17 greedy or
distribution/draw route. A rejected pending token or distribution leaves the
RNG and deferred token unchanged. The provider retains constraint-mask lookup
and exception translation; no workspace or input loan is retained.
`lie_request_sampler_verify_proposal` takes a borrowed target distribution and
prevalidated MTP proposal view. The C17 request owner supplies its RNG to the
existing proposal verifier; caller-owned draft/residual workspaces and outputs
are not retained. A refused proposal leaves the RNG and outputs unchanged.
No public executor, HTTP, metrics or checkpoint layout changes.

`lie/sampling_distribution.h` adds separate distribution ABI 1 for tagged ranked
rows, mutable proposal output and immutable proposal views. Caller-owned storage
and growth supply all workspace; borrowed sources stay disjoint. Builder refusal
publishes count zero, while normalization/proposal/verification refusal preserves
published input/result and RNG. Sparse duplicate IDs accumulate in source order;
compact positions are explicitly remapped to raw model IDs. Proposal creation
always consumes one draw; target singleton draws do not. Host verification owns
probability arithmetic only; model/controller state stays with its existing owner.
Provider ON/OFF layouts and executor/request/generation/persisted-state ABIs do
not change. See [exact numerical/draw rules](../development/C17-SAMPLING.md#ordered-distributions-and-mtp-probabilities).

`lie/grammar.h` adds separate grammar ABI 1: immutable copied program tables,
opaque owned snapshots, borrowed exported frame views and explicit release.
Tagged limits bound state/stack/work/primitive scratch; paired allocator hooks
must return fresh aligned storage and outlive program/state use. Predicate
contexts are immutable borrowed callbacks, not a claim that their algorithm is
C17. Advance supports exact input/output alias in predicate scratch; mask
application supports exact in-place logits but refuses other overlap. Refusal
preserves output ownership; empty snapshots are valid dead language prefixes.
Private provider grammar layout/source changes require matching archive/application
rebuilds and the current 45-file receipt. Executor/request/generation and DS4 payload
ABIs are unchanged. See [ownership and remaining compiler/predicates](../development/C17-SAMPLING.md#byte-grammar-and-logit-masking).

The additive snapshot-reader/writer ABI 1 in `lie/grammar.h` moves frame
traversal, construction, span/overlap checks, payload copies and temporary
planning into C17. Reader views remain valid until the next callback or call
completion. Writers allocate private staging containers; C validates every
capacity and input/output/plan overlap before copying any payload. Their storage
may change on refusal; publish only after OK and retire staging on every failure.
Callbacks are synchronous, nonthrowing and never retained. Successful read states
own their data; program/input release does not invalidate an exported snapshot.
Paired program/state allocator hooks retire import/plan storage on all paths.
Default frame/stack/lexeme limits remain 8192/16384/4160; counted heap-sort work
uses the state work budget. Provider vector/State layout remains unchanged,
with only view/growth/exception glue, and requires a matching 45-file rebuild.
No executor/request/generation or DS4 persisted layout changes. See
[snapshot bridge ownership](../development/C17-SAMPLING.md#snapshot-readwrite-bridge).

`lie/grammar_builder.h` adds construction ABI 1: opaque mutable copied rules/
classes, tagged limits and paired allocator hooks. It supplies byte JSON
primitives, repetition, generic values and decimal-prefix intervals. Finish
computes productive/nullable sets, uses iterative cycle validation, removes
dead alternatives and seals dense tables. The output description borrows tables
until builder release; `program_create` copies them. Predicate/allocator contexts
must outlive their use. Failure preserves output, latches mutation status and
requires builder retirement; successful earlier primitives may remain. An invalid
output argument can refuse before mutation. The default construction budget is
64 million counted units, distinct from runtime state work. This adds no engine,
request/generation, worker/event or persisted-state layout. The current 45-file
inventory and extended runtime recipe require matching sealed provider/application
builds. Typed provider templates/predicates remain transitional. See
[construction ownership](../development/C17-SAMPLING.md#grammar-construction-and-validation).

`lie/schema_transform.h` adds separate schema-transformation ABI 1. Tagged
limits and paired allocators bound synchronous structural equality, local JSON
pointer resolution, keyword validation and conjunction. Readers borrow stable
typed views; writers copy spans into caller-owned private staging. Refusal
preserves result arguments; retire staging on success or failure. Object keys
are unique and ordered. Output/error storage is disjoint from views/context;
error detail borrows the input tree. Equality is iterative; conjunction has a
64-level reference budget. Typed JSON payloads and child storage now belong to
the separate C17 value contract; private projections stay in the adapter. No model,
worker, RNG, engine or DS4 layout changes. Matching
provider/application rebuilds are required for changed private sources. See
[schema ownership](../development/C17-SAMPLING.md#json-schema-conjunction-and-reference-resolution).

`lie/schema_values.h` adds separate finite-value/container ABI 1 using the same
stable borrowed reader and private staging contracts. C17 owns type matching,
reference/branch filtering and ordered canonicalization, JSON string/key
quoting, finite-value traversal, object suffix states, array bounds and counted
characters. Defaults are 256 value/reference levels, 120,000 counted characters
and the transform's 64-million-unit work budget. Counts consume a private
construction state shared across nested visitor callbacks. Normalization and
other result arguments publish only on success; exclusion publishes
`{false, NULL}`. Refusal requires retirement of staging/builder/counts. Leaf
predicates, binary-double serialization and schema dispatch/reference memo
remain synchronous provider hooks. No engine, worker, event, RNG or persisted
DS4 layout changes. See
[finite-value ownership](../development/C17-SAMPLING.md#finite-values-and-container-rules).

`lie/grammar_number.h` adds separate numeric-grammar ABI 1: copied immutable
numeric policies, borrowed exact decimal spans and transactional match/value/LCM
outputs. Lower/upper bound selection, integer-grid reduction, prefix interval
intersection and decimal LCM belong to C17. Runtime prefixes retain 4096 bytes
and 1024 integer shifts; complete values additionally support exponents.
Bounded arithmetic/refusal and allocator lifetime rules are declared in the
header. JSON numeric representability checks stay in the adapter. Each call
owns a bounded workspace and adds no inference worker or persisted state.
See [numeric ownership](../development/C17-SAMPLING.md#exact-decimal-numeric-grammar).

`lie/grammar_vocabulary.h` adds vocabulary ABI 1: copied byte pieces/trie,
iterative token masking/acceptance and exact transition interning. Grammar ABI 1
adds snapshot clone, lexical comparison and internal hashing plus distinct
vocabulary/no-token/mask-work refusal codes without changing existing layouts.
A caller-synchronized bounded mask cache owns C snapshot keys and opaque retained
payloads; successful publication consumes incoming ownership, refusal consumes
nothing. Provider private vocabulary/cache layouts change in both ON/OFF arms;
matching archive/application rebuild and the 45-file source-bound receipt are
required. No executor/request/generation or DS4 persisted layout changes.

`lie/grammar_regex.h` adds separate Unicode-DFA ABI 1: tagged descriptions,
immutable copied scalar-class/transition/acceptance tables, owned successor
construction, accepting distances and bounded reachability/cycle queries.
`lie/grammar_string.h` adds string-policy ABI 1: immutable caller-owned options
borrow the DFA. State remains 20 native bytes for five uint32 fields; no wire or
persisted endian format is implied. UTF8/escape/surrogate/pending and whitespace
predicates and copied mask-key canonicalization are C17. Refusals preserve live
state/matches; caller-owned policies/allocator contexts outlive calls. See
[ownership and budgets](../development/C17-SAMPLING.md#string-and-unicode-dfa-runtime).
Private provider construction layout/source requires matching builds and the
45-file receipt; executor/request/generation/DS4 persisted layouts do not change.

`lie/grammar_regex_compile.h` adds separate compiler ABI 1. A mutable,
caller-synchronized construction context owns copied scalar classes, normalized
expression DAGs, nullable context bits and memoized iterative derivatives. Seal
builds the Unicode partition and BFS graph, copies an immutable runtime program
and retires temporary tables. Explicit expression/derivative/state/range/work
budgets refuse without publishing outputs; successful internal memo entries can
remain after a refused operation. Published programs never change. Syntax parsing
and assertion expansion now use C17. The Unicode context owns registry/input
storage using ICU C APIs; ICU remains the actual set/property/conversion dependency. This adds no executor/request/generation or persisted-state
layout; matching provider/application
builds and the 45-file inventory plus compiler recipe are required.

`lie/grammar_regex_parse.h` adds separate parser ABI 1. It borrows UTF16 units
and a model-neutral opaque Unicode-set callback table for one synchronous call.
C17 owns syntax parsing, bounded AST lifetimes and iterative assertion expansion.
Fresh set handles retire on every path; no callback exception may cross the C ABI.
The reusable `lie/grammar_unicode.h` context supplies UTF8 decoding and set
storage/full-set identity using ICU C APIs; ICU owns the actual property, set
and conversion semantics.
Syntax refusals have deterministic English reasons; resource/work/node/compiler
refusals preserve root and published programs. Successful compiler entries may
remain after a refused parse. Default AST/work limits are 65,536 nodes and
32 million work units; original 16,384-byte and 32-level group limits remain.
Matching provider/application builds and the 45-file inventory/parser recipe
are required; no executor/request/generation or persisted-state layout changes.

`lie/grammar_unicode.h` adds separate Unicode-context ABI 1. The context owns
its compiler, private copied full sets, range translations and temporary handles.
Its borrowed compiler permits expression construction/query/sealing; only the
context publishes classes. Calls are synchronous and caller-serialized. No ICU
or upstream type enters the public header. UTF8 replacement decoding preserves
explicit NUL lengths, with disjoint buffers/length output and a 16,384-byte limit.
Paired allocator hooks cover owned C storage, not ICU's internal allocations;
ICU C mutators do not expose complete internal OOM detection. The context retires
outstanding handles and compiler storage; sealed programs have independent
storage and retain the allocator-context lifetime. Diagnostic ICU/Unicode versions
are not model/cache identities. See
[Unicode-set and input ownership](../development/C17-SAMPLING.md#unicode-set-registry-and-input).

`lie/steering.h` defines bank ABI 1 and separate session-policy ABI 1.
The policy owns finite scales, bounded prepared transactions, owner-only commits,
confirmed retained-target history and locked metadata snapshots. Its scope hashes
are independent of chunk size and preserve steered history when scales become
zero. Bank/session references and plan resources remain shared C17 concerns;
there is no numerical operation or transport dependency in these interfaces.
This additive library does not change executor ABI 3 or generation ABI 3.
The current request ABI 8 budget semantics are documented below. Additive owner-only encode,
prepare-restore and staged cache-scope functions use explicit 192-byte version-1
metadata; they retain the existing policy ABI and structures. Captured capacity,
revision and runtime counters are not serialized. Restore validates the matched
bank and independently confirmed model frontier before live mutation, and requires
an exact completed transfer to commit. Host RAM/SSD fixtures qualify this protocol;
the actual GPU model-cache continuation remains unqualified.
See [format, policy and actual binding requirements](../development/STEERING.md).

Independent steering model ABI 1 adds bounded model options, an explicit C
factory composing predictor/projector admission, and model/sequence queries.
Initial scale configuration and C17 retained-forward prepare/complete are wired
into provider source; an independently observed frontier mismatch or failed
post-mutation commit poisons the model. Existing model opens keep their absent-bank
path. These additive functions do not change existing executor/request/generation
structures. Additive `lie_core_create_steered` copies the tagged options and file
path before return, admitting on the existing owner. `lie_core_steering_snapshot`
copies a READY-only admission record under the core gate; failure preserves the
tagged output. Existing unversioned core options/info layouts remain unchanged.
Server and native core bench use the same factory, scopes and CLI parser.
Additive job steering ABI 1 admits one copied asynchronous change and exposes
ticket completion and owner-confirmed policy snapshots. The owner-only direct
live operation preserves the retained frontier and sampled correction while
invalidating private graphs/controller state. Existing request/generation/state
and core option/info layouts remain unchanged. Stored-request HTTP controls
project this asynchronous API. Original-weight GPU qualification remains open.
Additive schedule ABI 1 admits 1–64 copied, strictly increasing physical
position/scale steps through `lie_core_submit_steering`, without changing request
ABI 8. A separately tagged `lie_job_steering_schedule_snapshot` records each
attempt/application, actual frontier and terminal unattempted cancellations.
Scheduled jobs refuse unscheduled changes; NULL schedule preserves normal submit.
Only planned jobs allocate the bounded schedule record, included in retention
accounting. The original device owner splits prefill and caps each row's AR/MTP
advance; no callback, thread or client polling chooses an application boundary.
`lie_core_submit_choices_steering` copies the same optional plan into independent
child jobs, preserving seed offsets and rollback. HTTP `dir_steering_plan` is
normalized before admission; JSON does not enter core contracts. Per-choice
controls and retained snapshots use the same job APIs, with extra retained bytes
charged only when a bank is present. Existing public layouts are unchanged.
See [direct binding](../development/STEERING.md#direct-modelsession-binding).

`lie/steering_activation.h` defines separate C17 activation ABI 1: bounded row
geometry, finite scale, checked span capacities and caller-owned output. Every
refusal preserves that output. It is not a model executor or a persisted state
format. The owned HIP operator and private provider hooks have host/syntax
validation only. Initial scales are immutable after numerical work. Native
provider snapshots refuse active steering; the owned typed state path below
validates history and scope before model transfer.
Executor ABI 3, generation ABI 3, request ABI 8 and DS4 payloads are unchanged.

`lie/steering_state.h` defines separate C17 binding ABI 1: canonical auxiliary
layout/view, actual-frontier capture and staged prefix restore. The model binding
revalidates actual geometry and numerical payload independently. Restore requires
matched initial scales/history/semantic scope before upload and commits exactly
the observed completed model frontier. Inactive unused directions preserve legacy
framing. Host RAM/SSD and real model-codec fixtures qualify this protocol with
synthetic tensors; actual GPU continuation remains pending.

`lie/weight_decode.h` defines independent C17 weight-decode ABI 1. F16/Q8_0
encoded bytes are borrowed, lengths are exact, and BF16 output is caller-owned.
There is no allocation or device dependency; overlap and nonfinite input are
rejected before output mutation. Existing inference/state contracts are unchanged.
The same ABI now also exposes exact BF16/IQ4_NL row-byte sizing and expansion
to caller-owned F32 for physical row preparation. `lie/row_reader.h` and
`lie/row_stage.h` define separate C17 ABI 1 contracts: copied row IDs, bounded
asynchronous file I/O, generation-bound tickets, exact staging keys and a
borrowed output lifetime that lasts through consumer release. These host
components do not perform model forward or GPU work. The selected Qwen
adapter has an opt-in binding to the original-model session, but its local
build/link check does not establish numerical or performance qualification.
`lie/preparation.h` ABI 3 is an
optional model capability. The shared owner validates the table at admission,
then owns the single ticket's submit, readiness, bind, prefill and release;
cancelled reads remain accounted until provider progress retires them. The
Qwen Gufo adapter reports the capability only with `LIE_C17_ROW_READER=ON` and
an admitted n-gram table; its default build and GLM report unsupported.
`lie/qwen_ngram.h` and `lie/qwen_preparation.h` hold Qwen-specific physical
row planning and ticket identity above those generic components. They do not
change the generic core or the GLM provider contract.
See [vision upload and resource limits](../development/VISION.md#core-and-reactive-behavior).

The adapter delegates to Gufo Model/Session. **This is permitted for bootstrap,
not proof of an autonomous LIE backend.** [BACKEND.md](../BACKEND.md) defines the
subsequent requirement-driven replacement gates. It now links into the optional
HIP server and is connected to the C worker/flow/HTTP path. A bounded original-weight
C1 HTTP/SSE smoke passed on Strix Halo (`t0-model-smoke-r4`); full numerical and
hardware qualification remain open. The eventual owned numerical ABI remains
separate; keep upstream types inside the adapter.

`include/lie/executor.h` is C17-compatible and contains only fixed-width types,
lengths, opaque handles and caller-owned error buffers. No C++ types are public.
`adapters/gufo.cpp` compiles against the pinned `f783fedb` composition only with the explicit
`LIE_GUFO_ADAPTER_OPT_IN` definition. The following describes the experimental
contract, not hardware qualification. `LIE_GUFO_HEADER_CHECK` remains object-only;
`LIE_GUFO_RUNTIME` explicitly links verified private upstream archives. ABI 1
receipts remain historical. `lie_backend_open` is the selected composition binding
(`adapters/gufo_binding.c` for Gufo), not an implicit fallback. Provider name,
source pin and ownership queries expose delegation; the explicit factory
`lie_gufo_open` remains available and is not relabelled as an owned engine.

The default-ON private grammar layout now contains program/table handles instead
of duplicate C++ rule/class containers. Provider identity includes the exact
storage recipe; matching providers and consumers must rebuild together. Public C
structures/versions are unchanged. See [ownership](../development/C17-SAMPLING.md#immutable-grammar-table-ownership).

## MTP branch extension

[MTP](../development/MTP.md) now has an additive, model-neutral C
contract in `include/lie/mtp.h`. Executor ABI 2 scalar AR entry points retain
their meanings. Capabilities have ABI 1 and an exact struct size. Upstream
model types remain inside the adapter.

## Vision branch extension

[VISION](../development/VISION.md) now has an additive, model-neutral C
contract in `include/lie/vision.h`. Executor ABI 2 scalar AR entry points retain
their meanings. Request ABI 3 introduced owned image spans; current
`LIE_CORE_REQUEST_ABI=8` owns parallel-tool policy, output format, schema, stop
sequences, oldest-turn truncation, the embedded generation ABI 3 and the explicit
EOS policy for raw benchmark requests and automatic output budgets. ABI 7 and
earlier callers must rebuild.
New capability structures have ABI 1 and an exact struct size;
upstream model types stay inside the provider adapter. This is CPU-contract
validation and provider linking, not original-weight qualification.
The additive `lie/vision_image_orientation.h` functions read bounded EXIF
orientation metadata and transform packed RGB8 into a distinct caller buffer.
They introduce no request, capability or executor ABI version change. The
selected Qwen image path calls them through the pinned provider bridge.
`lie/vision_image_decode.h` adds a caller-supplied RGB8 buffer callback for
bounded PNG/JPEG pixel decode. It changes no request, capability or executor
ABI version. The buffer callback must not throw across the C boundary.


## Additive state components

State ABI 2 gains `LIE_STATE_KVC_AUX` and the `LIE_STATE_AUXILIARY` boundary
role without changing existing structure layouts or enum values.
`lie_state_kvc_parts` validates the complete component map and returns separate
DS4-payload and auxiliary lengths. Invalid descriptors refuse before allocation
or transfer. Old AR files retain footer version 1; new auxiliary files use
version 2, require checksum admission and retain a fresh destination sampler.
MTP advertises `prefix_state_supported=1` only with the verified complete-history
DS4 provider. The legacy state variant advertises zero for MTP. Cache admission
checks this per-model capability before readiness; unsupported models require
RAM zero and no SSD directory. Joint admission through `lie_backend_open_mtp_vision`
requires both feature contracts on the same model; no extra inference worker or
HTTP-owned continuation state is introduced.
The vision binding now advertises complete prefix state only with the verified
DS4 complete-history provider. Legacy providers advertise zero and require
explicit cache-off configuration. The additive `LIE_STATE_CACHE_SCOPE` role and
`lie_vision_prompt_cache_scope` function do not change existing structure layouts
or enum values. Generic cache/SSD APIs gain scoped variants; existing wrappers
continue to select zero-scope legacy state. Steered text requires its checked
policy scope. Scope extraction is nonmutating and requires
an uncompressed U8[32] component. Generic layout validation rejects duplicate,
misplaced or malformed scope sections. GPU qualification remains separate.

`LIE_STATE_STEERING_POLICY=15` is an additive layer-zero U8[192] metadata
component with one required U8[32] cache scope. It follows the auxiliary boundary
in KVC and does not change any earlier role values, state ABI 2 structures,
DS4 tensor payload or existing envelope version. The generic validator checks
size/type/placement; the trusted provider must decode policy content and validate
the combined scope before transfer. Legacy state with no metadata is explicitly
unsteered and requires zero scales. [Wire and restore contract](../development/STEERING.md#state-metadata-and-staged-restore).

## Ownership and completion

Shared-core job/output notification and aggregate retirement counters have
separate publication points. Clients must wait for the required core counter
delta through core notifications within their deadline; observing job terminal
state alone does not make a cross-object snapshot atomic. The benchmark probe
checks full borrowed-byte stability during this bounded wait and cancellation.

- `lie_gufo_open` creates a model handle. Output handles must initially be NULL.
- The opening thread is the exclusive device worker. All operations except the
  cancellation latch require this thread. Wrong-owner calls refuse before work.
- Sequences pin the model runtime independently, so closing the public model
  handle cannot destroy a model still referenced by a sequence.
- Arguments are borrowed synchronously. Token/logit/text output is copied into
  caller buffers. Required size is reported on `LIE_BUFFER_SMALL`; token text
  is raw bytes, not NUL-terminated and not necessarily complete UTF-8. HTTP must
  assemble UTF-8 without reordering tokens; the current HTTP path does so with
  a shared streaming/nonstream replacement decoder.
- `lie_model_token_is_stop` adds owner-only vocabulary metadata without changing
  executor ABI 3 layouts. It validates the model, destination and token range,
  then copies exactly 0 or 1. Refusal leaves the destination unchanged. It calls
  no forward/device operation and does not touch sampler history or RNG. The
  selected adapter keeps upstream stop-token types private; raw pieces still
  use `lie_model_token_text`. The unavailable backend exports this query too,
  returning `LIE_UNSUPPORTED` with optional diagnostics and unchanged output.
  The focused ABI fixture exercises linkage and refusal in Release and
  sanitizer configurations without loading a model.
- Prefill takes a cumulative physical prefix, verifies the existing frontier,
  token ranges, context and configured delta before Sync. It cannot truncate a
  recurrent state by merely shortening a token list.
- Decode is AR (greedy by default), one confirmed token maximum, per-sequence SamplerState.
  No shared RNG/sampling state. Stop and output count are separate, each 0 or 1;
  a successful return either emits or stops. Position is the previous completed
  position plus emitted count, including un-emitted EOS (no position advance).
  Emitted tokens must be within the model vocabulary. The worker checks these
  invariants before token lookup/publication and fails closed on a contract
  violation. Reported token-text size must fit its caller buffer. MTP is admitted through its separate capability and burst entry point;
  native AR multirow submission uses the additive contract below.
- The inspected upstream Forward completes `hipStreamSynchronize` before
  returning host logits. This is a synchronous completion API, not enqueue.
  It must run off the HTTP loop. There is no exported async ticket/poll API yet.
- Cancellation is an atomic latch, not device preemption. No subsequent step is
  admitted; an already submitted step finishes and its output is suppressed.
  The caller must pin a sequence while any thread can cancel/use it, join/observe
  completion and only then close it. The worker/job gate serializes latch calls
  against sequence detachment, never holding the gate across blocking execution.
  Synthetic tests exercise deterministic lifetime edges. The original-weight
  `t0-model-lifecycle-r1` run also observed cancellation during prefill/decode
  owner dispatch, suppressed further publication and safely retired/reused the
  runtime. It does not prove GPU-kernel preemption or qualify GPU failure paths.
- Invalid parameters are nonmutating refusals. A backend exception/forward
  failure poisons the runtime; it cannot be retried or downgraded to a cache
  miss. Loaded-runtime failure drains HIP work before returning failure; an
  unsuccessful drain exits the process with 70, without retry or core dump.
  Successful operations add no new device-wide synchronization. Model loading's
  internal cleanup remains upstream-owned. Hardware/fault qualification is open.
  Cleanup is the only legal path. No CPU-forward fallback exists.

`lie_model_chat_tokens` retains its ABI-2 signature/layout and now delegates to
the additive `lie_model_chat_tokens_ex` entry point. The latter takes a borrowed
`lie_chat_template`: up to 1024 message spans with optional tool details, typed
argument values, up to 128 declarations and a required-call flag. No executor
struct layout/version change or numerical operation is introduced; older binaries
without the new symbol cannot be linked as the new adapter. The `LIE_CHAT_TOOL`
role is appended; developer messages map to leading system messages in C.

The C17 parser owns normalized JSON and message content. The HTTP shim copies
normalized input into the core and frees/zeros the parsed request on successful
admission; refusal preserves caller ownership. Schema strings and parallel-tool
policy belong to the core copy; HTTP retains only projected output. No admitted
core job retains a json-c object. Adapter translation bounds aggregate spans/strings
to 32 MiB (four times the body bound); HTTP requests have a separate 8 MiB cap. The native renderer applies its
context-derived output bound (at least 1 MiB). The adapter validates the GGUF
template before model load, then invokes the pinned Qwen renderer/tokenizer with
thinking disabled, structured calls/results and real tool declarations. Buffer/
physical-context refusal precedes session mutation. Plain formatting remains
byte-identical in the CPU formatter test. Strict function definitions also select
model-layer JSON call guidance matching the sampler's accepted call frames,
following the independently pinned upstream constrained-request behavior. This
guides representation without supplying function names, values or call counts.
Images attach using original message indices before guidance can prepend a
system message; their content, offsets and ownership are preserved. Exact
rendered bytes remain the text-prefix cache key, including this guidance.
With the selected native tokenizer, vision prompt preparation receives a
single-pass C17-owned token array through an adapter callback. The array is
released before the callback returns its provider token view. The existing
upstream tokenizer entry remains available for the diagnostic OFF selection;
neither entry changes the public ABI or the vision image/prefix algorithm.
No public structure, scheduler thread or numerical algorithm changes. Raw
tokenization remains distinct. Original-weight acceptance of the corrected
prompt policy remains open; both providers and all six consumers now have a
[coherent device-hidden HIP build](../development/validation/tool-prompt-guidance-point-build-2026-10-07.json)
at `acfb9d26`, without model execution or changes to public layouts.
The later original-weight greedy Chat JSON two-call case passes, but its
reversed-results continuation swaps values
([qualification](../development/validation/tool-transitions-ar-point-r3-2026-10-07.json)).
LIE retains actual IDs in the owned history and adapter messages; the pinned
renderer emits only tool content in received order. Model-prompt correlation
now uses the additive `lie_chat_tool_result_order` C17 helper in `lie/chat_history.h`.
It accepts borrowed history and a nonoverlapping caller-owned index buffer;
capacity must cover all messages. It reorders only complete contiguous result
groups by actual call ID, preserving all other positions and input storage.
Strings remain readable and NUL-terminated for the call. Invalid history or
insufficient capacity leaves the entire output buffer untouched. The helper
performs no allocation, JSON, model, transport, thread or GPU operation and is
available in the protocol-free C core build. The adapter reserves storage before
nothrow moves of complete messages; image attachment precedes the permutation.
[HOST checks](../development/validation/tool-result-correlation-host-2026-10-07.json)
pass; the [matching HIP build](../development/validation/tool-result-correlation-point-build-2026-10-07.json)
verifies C17 compilation and linkage into the server, bench and capture clients.
The [selected original-weight AR checks](../development/validation/tool-transitions-ar-point-r4-2026-10-07.json)
preserve reversed-result correlation in Chat JSON/SSE. Wider Responses,
sampling-profile and MTP acceptance remains open. Public call-ID
contracts, structure layouts and the frozen checking questions remain unchanged.
No tool code executes here. Exact-session snapshots remain absent;
MTP uses its separate admitted contract. Native decode batching uses the additive contract below.
An owned or selectively ported renderer must preserve the applicable, separately
qualified GGUF template/reasoning/tool semantics. Do not fabricate ChatML, normalize input
to gain cache hits, or leak upstream Model types into the HTTP/scheduler contract.

The server worker now measures `lie_sequence_prefill`/`lie_sequence_decode`
call wall time using `CLOCK_MONOTONIC`, retaining the completed-work semantics.
No additional device synchronization or executor ABI/version change is made.
Timing fields are internal worker snapshots, not additional fields in executor
ABI 2. The versioned JSON/SSE extension and invalid-clock/null rules are in
[HTTP.md](HTTP.md#per-request-executor-timings). They do not measure HTTP latency
or establish GPU performance qualification.

This experimental layout is not a stability promise. Keep engine selection
(e.g. `lie_gufo_open`) at the composition/binding boundary; neutral runtime clients
must not assume Gufo ownership/layout. Introduce capability/versioned changes for
batching, state and later owned implementations; never relabel delegation.
If reactive inference motivates an asynchronous ABI, add explicit submitted versus
completed outcomes, tickets and retained lifetimes. Do not change `LIE_OK` from
completed to enqueue-only silently. See [INFERENCE-REACTIVE.md](../INFERENCE-REACTIVE.md).

## Shared direction-bank ABI 1

`lie/steering.h` owns an immutable C17 bank with independent version/size checks.
Geometry has model-derived layer count, hidden width and an explicit host byte
budget; no model/platform type crosses the contract. Exact flat little-endian
f32 values and file/geometry digests are exposed only while an owned reference
is held. Failed loads/queries preserve output handles and fields. Reference
operations are thread-safe under the documented existing-pin lifetime rule.

This host primitive does not activate provider steering, change request or
executor ABIs, or alter state/KVC framing. Model-derived admission and session
history and typed model-state are now bound in provider and shared-worker source;
dynamic client controls and numerical GPU qualification remain required.
[Format, ownership and binding requirements](../development/STEERING.md).

## Additive generation configuration

`lie_generation_options` has its own ABI 3 version and exact struct size.
ABI 3 appends `top_k` (nonnegative signed 32-bit integer) and `min_p` (finite
double in 0..1); zero disables each filter. Request ABI 6 embeds this expanded
structure. Callers must rebuild and initialize both tags: request ABI 5 or
generation ABI 2, including truncated structures, is rejected before provider
mutation. Earlier ABI receipts retain their historical meaning.
`lie_sequence_configure` runs on the model owner before prefill; a started
sequence or invalid/nonfinite/range-invalid option is refused. Existing ABI-2
model/message layouts are unchanged. Parsed requests own their scalar controls;
there are no upstream types. Temperature, top_k, top_p, min_p, frequency/presence penalties
and seed bind a per-sequence sampler. Its penalty history is initialized from
the entire completed prompt immediately before first decode, not the first
prefill chunk. Ordinary benchmark callers may retain the default greedy sampler
without calling the additive entry point. Invalid configuration closes only the
new sequence; backend/close failure still poisons the runtime. Prepared vision
prompts are closed by the shared core on prompt refusal and after sequence
attachment. A failed close changes that request to a backend failure and stops
further admission; an earlier refusal reason remains in the error text. A
provider that returns a close failure remains responsible for its opaque
resource.

Both HTTP parsers normalize `seed` and frequency/presence penalties into this
existing configuration. A supplied seed must be an integer in 0..INT64_MAX;
an omitted seed retains the internal -1 default. Signed overflow, null and
noninteger values are refused. Penalties remain finite numbers in -2..2;
normalization preserves explicit null for strict refusal. Responses retains
these supplied controls in its completed and stored objects. No layout,
sampler algorithm, cache/state format or thread-count change is introduced.
The [parser and HTTP HOST checks](../development/validation/responses-generation-controls-host-2026-10-07.json)
include the original failed checking request, both Responses input forms,
positive boundaries, invalid types/ranges and native AR/MTP stored-object
fixtures. The [matching HIP build](../development/validation/responses-generation-controls-point-build-2026-10-07.json)
verifies actual C17 parser/server objects and their primary server linkage.
The current original-weight
[AR](../development/validation/tool-transitions-ar-point-r5-2026-10-07.json) and
[MTP](../development/validation/tool-transitions-mtp-point-r2-2026-10-07.json)
gates pass all 71 frozen transitions across greedy, DS4 and filtered profiles.
Collected Responses retain seed and filters. MTP verifies actual draft counters.
Wider acceptance remains pending; no public layout or generation algorithm changes.

## Additive completed batch contract

`lie_backend_open_batch(path, options, width, ...)` explicitly admits width 1..8
and binds upstream workspace policy before model load. The old open and all
ABI-2 layouts retain their original meanings and width 1. Model info reports
the admitted native batch capacity. `lie_sequences_decode` accepts unique
sequence handles from the same model/owner and one outcome per row. Cancelled
rows expose no tokens; cancellation is cooperative and completion-based.
Any non-cancellation execution failure poisons the model, suppresses all outputs
from that call, and is never retried by LIE. The pinned upstream implementation
may internally recover an untouched row; this remains delegated behavior.

`lie_inference_prepare` obtains bounded output reservations from ready rows.
`lie_inference_run` calls scalar decode for one selected row, batch decode for
multiple rows, and performs no work for zero rows. No waiting/coalescing timer,
background GPU thread or per-kernel callbacks are added. All completed frontiers
are validated before any caller can publish: token count/range, EOS and position.
The caller retains handles and commits/aborts every reservation after completion;
on a fatal return it must retire the model, not retry. The worker also validates
all token-text sizes before any batch output publication.

The reusable dispatcher is C17, independent of HTTP, used by both the worker
and `synapse-lie-bench --execution reactive`. Prefill remains completed bounded
chunks. Numerical kernels and upstream synchronization are unchanged. This
implements reactive admission of actual batched inference work; it does not
claim an asynchronous dependency graph inside a single model forward.

HTTP admission now permits 262144 total tokens, an 8 MiB JSON body and 1024
messages. These are bounded frontend limits; existing executor ABI-2 layouts
remain unchanged. `lie_model_tokenize` uses the same 8 MiB input bound. Model
admission and qualification remain specific to context and active sequence count.

## Implemented component-state extension (state ABI 2)

The additive store function `lie_store_write_prompt` accepts the original prompt
length/key kind to protect a reusable prefix during generated-state persistence.
It preserves existing struct layouts and file formats. See
[prompt-retention admission](../development/CACHE-PROMPT-RETENTION.md).

`lie/state.h` is an additive C17 contract; executor ABI-2 structs stay unchanged.
`describe(NULL)` plans capture; `describe(source)` validates a prospective restore
into an empty sequence without mutating it. Sections carry role/layer, dtype,
rank, dimensions, checked size and offset. `format=ALIGNED` keeps 8-byte section
alignment; `format=KVC` partitions the exact model payload without padding and
requires 4-byte token alignment. ABI 2 adds format, model-id and quantization-label
fields plus header/scalar roles; all static clients must rebuild together. Model
id and quantization labels never authenticate weights or indicate KV precision.
Generic C code validates
length arithmetic, unique components, physical-token/logit sections and complete
layout equality before allocating/copying or admitting a restore. Immutable
handles expose read-only descriptions/tokens. SSD reads verify stable identity,
framing and integrity before creating a live-domain state; providers validate
model payload semantics before device mutation. Unbound foreign KVC input remains
offline. `lie_backend_state_format` declares the compiled provider format, with
explicit synthetic labels for fixtures.

`lie_state_plan/capture/restore/destroy` own host storage and lifecycle;
`lie_sequence_state_describe/read/write` are provider bindings invoked only by
the device owner at a completed frontier. Read/write returns only after transfers
finish, including cancellation/error cleanup. A mutating failure is fatal and
never triggers fallback prefill. `LIE_RESOURCE_LIMIT` is a nonmutating optional
capture allocation/budget refusal. Existing executor status values retain their
numbers. The C17 Qwen layout module supplies the model-specific components;
Gufo types, private-field access and HIP copy operations stay inside the adapter.

`lie_core_options_init` defaults idle device-session retention on and serialized
RAM snapshots off. `prefix_cache_bytes` is the explicit host-snapshot byte
budget; zero disables that tier. `live_session_cache=false` selects cold slot
retirement independently.
`lie_core_options_check` is the shared, side-effect-free startup gate for the
server, native bench and core constructor. It validates generic geometry,
prefill ABI, storage bounds and compiled MTP/vision/cache availability, and
returns a typed problem code. `model_optional` is only for a management-only
server; MTP, vision and SSD still require a model. Model-specific capabilities
remain a separate check after provider admission.
All consumers of this experimental static core API must be rebuilt together.
Backend state capability is explicit; missing support with RAM enabled refuses
readiness. Model-open domains prohibit cross-instance/restart restores. SSD
uses a separate stable identity and versioned component codec.
See [STATE.md](STATE.md) for compatibility, budgets, exact prefix/chunk eligibility
and independent sampler semantics. The two new executor phases are `capture`
and `restore`; their wall durations are separate from executed PP/TG.

`lie_state_compress` optionally replaces a uniquely owned handle without changing
its model representation or any payload bit. `lie_state_bytes` reports retained
storage, `lie_state_expanded_bytes` its raw equivalent, and
`lie_state_restore_workspace` the temporary expansion requirement. The opaque
handle keeps physical tokens directly readable. Providers continue to receive
fully expanded typed payloads. KVC payloads bypass optional extra compression
and have zero expansion workspace. Executor ABI 2 remains unchanged.
Core/store snapshot structs grow in this experimental static API, requiring
all consumers to rebuild together. See [the codec contract](SSD-PREFIX.md#compressed-version-2).

## Planned state, MTP, vision and owned execution contracts

The remaining items below are requirements for future contracts. RAM prefix
state is implemented by the separate extension above; SSD/exact resume, MTP
and vision use additive capability contracts outside scalar executor ABI 2.
Keep completed scalar/batch semantics.
Negotiate state, MTP, vision, format/dtype, native batch capacity and context/RoPE
profiles explicitly; refusing an unsupported capability must precede mutation.

The client-facing core API is distinct from this provider/executor ABI. The
shared core owns jobs/sessions, scheduling and resource/cache policy; HTTP,
direct benchmark and future chat/eval consume owned normalized inputs and typed
events. Input paths must include physical tokens as well as messages, with
explicit capability-gated scoring/logit operations for evaluation when added.
The canonical core bench's `--chat-file` uses the same C Chat parser and
Chat-to-`lie_core_request` conversion as HTTP admission, then submits to this
client-facing core API. It accepts one text-only, non-streaming choice and
records `input_kind=chat-messages` plus the resulting physical IDs. Raw-text
and physical-token inputs remain separate benchmark modes. This adds no core
or executor ABI field. A matched synthetic HTTP/bench fixture confirms prompt
and completion counts and finish reason; exact IDs and retirement on original
weights still require an end-to-end witness.
Core headers and admitted jobs must not depend on HTTP parser trees, socket
types, SSE options or wire status codes. The implemented copy/release rules
below replace the former worker ownership of `lie_chat_request.json_owner`.
Historical low-level executor diagnostics remain labelled separately from full
core lifecycle tests. See [the core extraction contract](ARCHITECTURE.md#shared-core-and-client-boundary).

- State: exact model/input identity, kind and payload version, bounded immutable
  capture, pure validation before mutating restore and explicit component
  completeness. Only the device owner captures/uploads model state; C cache and
  disk workers consume immutable host payloads with pinned lifetimes. A failed
  mutating restore poisons the session/runtime according to the execution failure
  contract, never becomes an ordinary cache miss. See [STATE.md](STATE.md).
- MTP: bounded ordered vectors of verified committed output plus actual token
  count, completed position, stop status and per-row outcomes. Reserve output
  capacity for the maximum admitted burst, then commit actual tokens and release
  unused credit. Do not reinterpret scalar `emitted` (0/1), expose drafts, share
  RNG or let a blocked row consume a peer's credit. Separate draft/accept/reject
  accounting from committed token usage; represent pending accepted output and
  rollback lifetime explicitly.
- Vision: bounded owned/prepared image inputs, encoder/preprocessing identity,
  image placement and physical positions. Parsing/upload preparation is separate
  from device-owner encoder/forward work. Refuse unsupported modality before
  opening a mutable sequence; declare byte/pixel/patch/context/workspace budgets.
  Text-only token IDs cannot identify image state.
- Owned numerical boundary: versioned C buffer/tensor descriptors with dtype,
  packing, shapes/strides/alignment, residency, lifetime and arithmetic identity;
  explicit workspace and fused/native-batch capability. The C model layer owns
  topology/state and invokes qualified operations. Keeping an opaque whole Gufo
  Model/Session behind an operation table is still delegation.
- Async evolution: distinct submission/completion handles and per-row outcomes,
  device completion/failure, cancellation and retained buffers. Add only when an
  actual overlap implementation needs it; `LIE_OK` remains completed today.

Each contract must have a real producer/consumer and focused lifetime/parser
sanitizer checks before integration, followed by original-weight GPU gates.
Language/build ownership and feature qualification remain separate; see the
[separation assessment](../BACKEND.md#separation-assessment--2026-10-02).


## Shared core client API 1

[Semantic event ABI 2](EVENTS.md) is the common output contract for HTTP, Responses
and direct benchmarks. Current request ABI 8 retains `parallel_tool_calls=true` by
default; using initialization and exact version/size checks remains required.

`lie/core.h` is an experimental C client contract, distinct from executor ABI 3.
`lie_core_request_init` sets required version/size tags, greedy generation
(`temperature=0`, `top_p=1`, `top_k=0`, `min_p=0`, `seed=-1`) and output limit 128. The caller chooses
exactly one input: normalized messages/tools, physical token IDs, or raw UTF-8
text (no implicit chat template). Initialize `*out` to NULL before submit.

Request ABI 8 changes `max_tokens=0` to an explicit automatic-budget sentinel.
HTTP omission/null uses it; HTTP numeric zero remains invalid. The C initializer
retains its explicit 128-token default, and direct clients can choose zero.
Admission reserves at most min(configured context minus one, 4096) output IDs
and optional logprob entries. The copied reservation remains immutable once
published, so metadata/semantic consumers never race a changed request.
After preparing the full prompt on the single device owner, a separate limit
becomes min(admitted reservation, context minus physical prompt). Empty room
refuses before sequence creation. Explicit positive budgets retain their exact
meaning, including context refusal; automatic truncation reserves one output
position and preserves any history that still fits. Final MTP bursts use the
resolved remaining budget. No output beyond the existing advertised engine
ceiling or new thread is introduced.

`lie_job_info.output_token_limit` is zero before preparation and the resolved
limit after preparation. Natural EOS/stop/cancellation can produce fewer tokens.
Retained Responses reserve bounded text/events for an automatic request using
the existing 4096 ceiling, rather than a zero-byte buffer. Quotas and lifetime
charges still refuse without admitting unbounded retained storage.

`lie_core_submit` borrows input only during the call and deep-copies nested
arrays/strings into one bounded arena. Successful submission never steals caller
storage. Return codes are 0 admitted, 1 not ready/stopping, 2 admission full,
3 invalid input/allocation failure. Copy reservations plus queued/active jobs are
bounded to eight, with at most 32 MiB normalized input per admission. Vocabulary,
formatted physical context and provider checks precede sequence mutation on the
owner; asynchronous refusal is reported through the job terminal. No queue or
provider call runs on a protocol-owned JSON tree.

The core grants eight initial output credits. Clients release each output loan,
then return demand through `lie_job_event_request` (or `lie_flow_request` for
legacy raw clients); without more credit a row cannot
advance. A job has one consumer reference plus the core's in-flight reference.
`lie_job_release` cancels unfinished consumption; release outstanding output loans
first. After `lie_core_stop`, wait for STOPPED, release all consumer references
and quiesce every client API call (including concurrent submit) before destroy.
STOPPED alone does not authorize racing destruction against client calls.

`lie_job_prompt_tokens` requires a prepared job. Both it and
`lie_job_output_tokens` copy a metadata-protected snapshot and return
`LIE_BUFFER_SMALL` with the required count when capacity is insufficient. No
partial copy or provider call occurs. Output IDs describe validated generation,
not delivery; cancellation may discard an undelivered generated token. Physical
prompt storage (up to context times four bytes) and output IDs (up to output limit
times four bytes) remain until the last job reference. Retired jobs held by a
client therefore retain memory; clients must release them. These witnesses are
not reusable KV checkpoints. Request-copy storage remains until the last job reference too, because semantic
validation can follow numerical retirement.

The HTTP legacy submit shim preserves its transfer-on-success interface by
freeing the parsed request after the core accepts its independent copy. The
core and its public headers have no JSON, libuv, llhttp or socket dependency.
`lie_flow` retains Linux eventfd/pthread dependencies; this extraction does not
claim cross-platform portability. CPU acceptance is in [CORE-EXTRACTION.md](../development/CORE-EXTRACTION.md).

### Fixed-token benchmark completion

Request ABI 7 introduced `eos_policy`, retained in current ABI 8.
Initialization selects `LIE_EOS_STOP`.
`LIE_EOS_IGNORE` is allowed only for raw tokens/text, without stop strings or
constrained output; message, tool and vision requests refuse it before admission.
Unknown policies and ABI 6 requests also refuse before sequence creation.
HTTP clients retain the default policy; no HTTP request option enables this mode.

The additive `lie_sequence_set_eos_policy` must run on the device owner before
prefill, restore or sampling. It leaves existing executor ABI 3 structures and
generation ABI 3 unchanged. Invalid values or an already started sequence refuse
before mutation. Gufo stores the policy per sequence and passes it to scalar,
native batch and verified MTP calls; constraints cannot be combined with ignore.
EOS is sampled normally and, in ignore mode, is a confirmed token with its actual
ID, position and text bytes. Its text may be empty. No masking, retry or replacement
draw is introduced. A provider that reports EOS stop despite ignore poisons the
runtime under the existing failed-call rule and suppresses that shared result.
The token budget, credit, cancellation and context bounds still apply.

`synapse-lie-bench --suite core --ignore-eos` selects this mode explicitly.
The CLI and report both require the complete output budget with a length finish;
`eos_policy` is part of the result and comparison identity. Missing historical
fields mean `stop`. Current host checks do not qualify original-weight fixed
TG128 or change the retained physical 1M failure.


## State diagnostic terminal observations

The `--suite state` JSONL stream additionally emits `first_frontier` once for
each pair/arm, before its first sample: full-logit SHA-256, vocabulary size and
up to eight descending raw logits with token IDs and `is_stop`. A provider
without stop-token metadata reports JSON null, not false. Ties retain ascending
token ID. `decode_stop` records pair, arm, step, completed position, emitted count,
result token and the actual observed `terminal_token` (null if unavailable).
Matched state arms compare terminal identity as well as full logits and tokens.
An exact restored pair can legitimately stop immediately; parity is not an
answer-quality verdict. Observations neither mask EOS nor modify sampling and
their work is outside the measured prefill interval. These additive diagnostic
events do not change the executor or persisted-state ABI.

## Optional C17 SSD store contract

`lie/store.h` owns a versioned prefix file representation and one asynchronous
I/O operation at a time. `lie_core_options.ssd` is zero-initialized by
`lie_core_options_init`; enabling requires an absolute directory and independent
quota/staging limits. Recompile consumers of this experimental options struct.
The provider identity hook is called only for explicit SSD admission, before READY.
It supplies full bound-file identity and the current live domain; no upstream
snapshot types enter the common store. The C core now links OpenSSL Crypto for
SHA-256 even in the HTTP-free composition.

For exactly two readable bindings of the same regular file (for example
a GGUF with an embedded predictor), the store hashes the full payload
once under `weights-shared-pair-v1` with role count two. Both descriptors
must still match the original device, inode, size, mtime and ctime after
hashing. A previous double-stream identity safely misses. Distinct files
retain the ordered stream even when their bytes match. No digest is reused
between admissions. Policy, loaded code and environment remain part of
the identity. This work precedes readiness and both PP and TG timers.

`lie_state_retain` pins immutable host data across writer execution. A successful
`lie_store_take` transfers the result payload, keeping its operation slot and
staging reservation pinned. Call `lie_store_result_release` after upload or
discard; optionally retain the state into RAM first. Release taken results before
closing the store. Cancellation latches affect reads between bounded transfers;
no filesystem syscall or GPU operation is forcibly preempted. Provider calls
still run only on the device owner, and mutating failures never become misses.
See [SSD-PREFIX.md](SSD-PREFIX.md) for framing, durability and qualification limits.
## Strix Point device admission

The optional Gufo composition selects one verified HIP build architecture,
`gfx1151` or `gfx1150`. Model loading refuses a mismatched device or a configured
`HSA_OVERRIDE_GFX_VERSION` with `LIE_UNSUPPORTED`; inability to query HIP device
properties is `LIE_BACKEND_FAILED`. Validation precedes numerical weight upload.
No executor struct, ABI version, device-owner rule or reactive scheduling contract
changes. The [Strix Point report](../STRIX-POINT.md) separates CPU admission tests
from pending original-weight device qualification.

## Cache-policy client extension (request ABI 2)

`lie_core_request` now carries `lie_cache_metadata cache`: bounded byte text,
opaque trailer, purpose and extension/key-kind flags. Submit deep-copies these
bytes within the normalized-input arena. Callers must rebuild and use
`lie_core_request_init`; old request version/size tags are refused.
`lie_job_cache_metadata` returns an independent metadata copy after a successful
restore; initialize the output to zero and release it using
`lie_cache_metadata_clear`. A miss returns empty metadata. Do not reuse a live
owned output struct without clearing it first. Store results similarly own
metadata until `lie_store_result_release`.

`lie_core_options.cache_policy` controls shared capture/reuse behavior; snapshots
expose it and separate RAM/SSD index budgets. Consumers of these experimental
structs must rebuild together. `lie_model_chat_anchor` is an additive provider
query for the stable model-specific chat prefix; unsupported providers can
return no anchor. It performs no forward inference and exposes no upstream type.
State component ABI and executor ABI 2 are unchanged. Context growth must pass
the provider's layout checks before mutation; cross-weight/quantization restore
remains refused. [Policy and format details](CACHE-DS4-POLICY.md).

Capture may follow completed autoregressive generation or an EOS boundary;
`lie_sequence_state_describe(source == NULL)` validates the live token frontier
and component geometry. Restore continues to require a fresh, unstarted target.
Capturing a source with an active sampler does not copy that sampler or its RNG.
A capture failure publishes job error metadata before waking the flow consumer.

## KVC wire interchange API

`lie/kvc.h` and `lie/kvc_qwen.h` expose additive shared C17 codecs, built by the
default-ON `LIE_KVC_INTERCHANGE` option. Existing executor, request and state ABIs
are unchanged. The library owns envelope framing, byte budgets and Qwen wire
layout; it does not own or borrow an executor session. Byte views are immutable
and unaligned; owned records must outlive their borrowed views. Outputs publish
only on success, except caller-owned encode/write buffers, which must be discarded
after any error. No implicit file publication, model identity binding or restore
occurs. See [format, cancellation and lifetime contract](KVC.md).

`lie/kvc_qwen_map.h` adds completed host component projection/export. Projected
layouts have domain zero and cannot be admitted as live states. Byte output is
caller-owned; conversion never mutates a sequence or binds model identity.
Export requires complete auxiliary index/pool spans where native retention has
discarded them, with exact overlap checks against known native slices. Ordinary
state, request and executor ABIs are unchanged. State layout helpers were moved
unchanged to `state_layout.c` so offline mapping links without provider stubs.

## Model metadata view ABI 1

`lie/model_metadata.h` defines a borrowed, model-neutral lookup contract. The
reader owns value storage; metadata validators may retain returned strings and
array spans only until that validator call returns. `ABSENT` means the key does
not exist; a present value of the wrong type must be returned as `OTHER`. The
ABI adds no executor, state or request layout changes.

`lie/qwen4exp_config.h` owns the Qwen geometry value descriptor and C17 parser.
Its GGUF adapter copies bounded arrays into distinct stack spans for the full
parse, then returns a self-contained config value. The Q2 pre-device admission
API checks the pinned file before and after reading metadata, preserves the
profile's exact context/RoPE/predictor/PLE constraints, and does not bind tensor
weights or read tensor payload. `ple_rows` is the logical maximum head-range
extent; `ple_table_rows` is the physical GGUF table row count including padding.
The generic metadata parser leaves the physical count unset. The Antirez Q2
adapter validates that logical ranges fit the physical table and uses the
physical row count for GGUF tensor shape and SSD-table planning. Recompile Qwen
catalog consumers after the descriptor's appended fields; existing executor
and persisted-state ABIs remain unchanged.

## OpenAI generation and response records

Generation ABI 3 retains ABI 2's bounded token bias and optional target
log-probability reporting and adds top-k/min-p. Request ABI 6 retains ABI 5's
neutral JSON/schema controls, stop sequences and optional complete-turn
truncation, with the expanded generation options.
All borrowed strings and bias entries are copied at admission. Executor ABI 3
and DS4 state payloads retain their existing layouts. Schema/regex compilation
stays inside the explicitly selected transitional provider; byte predicates, token trie and mask-cache policy use the shared C17
grammar module. Snapshot read/write planning, validation and copies use C17;
provider vector storage stays private typed translation.

`lie_core_submit_choices` owns independently seeded jobs on the same device
worker. Failure cancels and releases its own admitted children. `lie_records`
owns typed input/history, validated text/calls and bounded retention. One client
reactor consumes each job, either through `lie_record_next` or background
`lie_record_pump`. No HTTP type enters either interface. Acquired records must
be released before destroying their store, and records before destroying the
core. `lie_record_attach` transfers a job reference only on success.

Logprob witnesses are copied under the job metadata gate. They correspond to
the completed target frontier, not drafts or transport receipts. Ordinary
requests allocate no scoring arrays and retain their existing burst width.

Replay uses `lie_record_event_count` / `lie_record_replay`: immutable borrowed
semantic views without loans or additional consumers. A pinned record retains
the journal and owned text/calls. Observer disconnect releases that pin and
never cancels the job. Live collection remains exclusively foreground or
background; only that collector releases loans and grants confirmed-token
credits. Stop-filtered probability copies omit hidden bytes while preserving
physical token witnesses and token usage. Automatic truncation changes only the
job-owned admission copy; the client retains the originally submitted history.

## Qwen4Exp dense split-K workspace ABI

The current descriptors and implementations compile/link together with
CUDA13.0.88/SM121 on Spark. October12 cluster/numerical fixtures pass104 exact
GPU cases and retained Q8/native comparisons. Original-model2K/8K outputs
preserve the preceding checkpoint. Full original-reference/performance gates
remain open; earlier compilation-only statements below describe prior states.

The direct Q8_0 CUDA matmul is ABI 5. Its explicit `mode` selects
`LIE_CUDA_QMM_DECODE` (0) or `LIE_CUDA_QMM_PREFILL` (1); other values reject.
The optional `partials` loan, introduced in ABI4,
provides F32 `[split_k, M, N]` storage for the shape-selected cross-CTA split-K
path (up to 32 K slices); the operator reduces slices in ascending order into
the requested F32 or BF16 output. A null span retains the standalone two/four
warp-local split-K policy. Partial storage is caller-owned, aligned to four
bytes, disjoint from inputs/output/status, and live through completion on the
borrowed stream. The loan is optional decode scratch: prefill uses one unsplit
K chain and neither requires nor writes it. The helper remains a conservative
decode envelope. `lie_cuda_q8_0_mm_partial_bytes` reports its required capacity
without inspecting a device or allocating memory.

Qwen4Exp GDN ABI **4** appends `projection_fused` (0 or1). When enabled,
qkv/z must be Q8_0 and beta/alpha matching Q8_0 or F32. All four raw spans must
be exact and adjacent in that order, with no padding; validation refuses any
type, extent, address, alignment or overlap mismatch before enqueue. Homogeneous
Q8 uses one N16480/K2560 projection directly into `packed_projection`. The
actual Q8/F32 model uses N16384 Q8 plus N96 native F32 projections and a two-plane
pack. Zero retains four projections plus pack. The existing `projected` scratch
remains reserved/validated. Stream, sticky status and state lifetimes are unchanged.
Composite versions are recurrent layer9, decoder6, compute9 and graph-init2;
rebuild all consumers together. Runtime ABI **4** appends `gdn_projection_fusion`
(bit0 prefill, bit1 decode) and zero `reserved`. Phase binding follows explicit
mode, including M1 prefill, after every graph bootstrap; choices are immutable.
Workspace planning/binding reserves native pair partials even for a separate
bootstrap, because later windows can select fusion in the other phase.

`lie_cuda_weight_source_upload` loads exact original bytes into an exclusive
caller-owned device slice without allocating, converting or taking a source
loan. ReadAhead-backed sources refuse before I/O. The caller retains the owning
allocation through actual stream retirement, including partial failure; the
source never frees the slice. Post-I/O failure poisons the source. Qwen's opaque
weight owner uses one raw parent per eligible GDN group; exact child views retain
their original types/extents. Only the parent retires; failed retirement preserves
it and all child views for retry. Resident bytes remain the original tensor sum;
added metadata and partial scratch are budgeted. Host contracts pass. Homogeneous
Q8 synthetic GPU cases pass; R1 refused the actual mixed model. Corrected R2
passes eight homogeneous/mixed GPU shapes and both original-model functional
arms, with changed fused greedy IDs and no reference-quality acceptance. Concatenation can change Q8 split
order and native F32 dispatch/accumulation, so numerical/quality and independent
PP/TG acceptance remain distinct.

Qwen4Exp dense descriptors now carry a `q8_partials` loan through HC readout,
QSA, GDN, MoE/router and PLE. The decoder workspace planner reserves one
maximum-sized span with a whole-forward lifetime and binds it to those
operators, including the final HC mixer. The scratch is reused because every
projection is ordered on the same stream. The nested descriptor layout changes
are versioned by their public ABI constants: Q8 matmul 5; HC readout 6;
attention 3; GDN 3; MoE 5; router 3; PLE 2; grouped HC 2; FFN 5;
recurrent layer 6; attention layer 5; head 3; decoder 3; and compute 6.
Rebuild all consumers of these
headers together. This contract describes the submitted implementation; CUDA
compilation and device qualification are separate evidence gates.

The original-format F16/F32 matmul (`cuda_qwen4exp_scalar_mm.h`, historical API
name) is ABI 2. It now reports selected M/N tile dimensions and split count,
and accepts an appended optional F32 `partials` loan. Wide K64-aligned matrices
use 16x64 or 128x64 Tensor Core tiles, two BF16 weight components for F16 or
three for F32, and up to 32 cross-CTA K slices. Prefetch has three staging
slots except wide F32 BM128, which uses two: its larger original source and
third component plane otherwise exceed the per-CTA shared-memory budget on
GB10 and select synchronous fallback. Source arithmetic, tile dimensions,
component order and ordered K reduction remain unchanged. A tile
whose source cannot be represented by those components recomputes from the
original weights. Narrow/irregular shapes use the scalar operator. No cast or
repacking changes the resident weight format. The legacy-named `q8_partials`
workspace loan now budgets native F16/F32 and BF16 projections as well as Q8_0;
BF16 dispatch uses the Spark split-K planner when a loan is supplied. Rebuild
all consumers of the native matmul header. No CUDA compilation or numerical
qualification follows from the host contracts.

The Q8/native BM16 and IQ2/Q2 short-route CUDA kernels now use the shared
Spark-derived `spark_decode_tile.cuh` register MMA/ldmatrix helper and LaneTile
geometry. This is private numerical implementation: descriptors, arena loans,
streams, split-K reduction order and public ABI versions do not change. Existing
K16/high/low/tail accumulation order and original resident source formats remain;
BM128/grouped prefill keeps its preceding WMMA body. Ten synthetic register/WMMA
GPU comparisons pass bitwise. The subsequent short-row implementation decodes
original weights into BF16 component pairs directly in each lane's registers
and uses XOR-swizzled activation chunks with matching ldmatrix addresses.
It removes shared dequantized weight planes, retaining raw-byte prefetch,
component order and native exceptional-value source recomputation. Twenty
additional direct/swizzled GPU comparisons, original-format fixtures, filtered
racecheck and2K/8K checkpoint-token preservation pass. The public contracts and
arena loans stay unchanged. BM128/grouped prefill still uses shared component
planes; cluster split-K remains open. See `docs/PROGRESS.md` for the qualified
scope and the measured per-CTA shared-memory reduction.

The subsequent cluster implementation preserves Q8 ABI4/native ABI2 and the
same required partial loan/capacity/lifetime. Eligible BM16 with2/4/8 slices
uses ordered distributed shared-memory reduction and leaves that loan untouched.
Capability/occupancy is checked before submission; unsupported geometry,
BM128 and larger splits retain the buffered reducer. Submitted launch errors
propagate without fallback/retry. Device cluster barriers are internal; no
host synchronization, allocation or thread is added. Native exceptional source
recomputation joins the same cluster barriers even when only one K slice
requires it. Final BF16/F32 output rounds only after ascending slice addition.
104 exact component cases, guard/scratch preservation, six graph replays and
filtered racecheck pass. Actual-model execution selects8,310 Q8 and1,440 F32
clusters; F16 BM16's32 slices retain buffered reduction.2K/8K checkpoint tokens
are preserved; this does not establish complete reference/performance parity.

The subsequent prefill adaptation extends direct lane fragments and XOR
activation swizzle to BM128 and grouped experts without changing public
structures, versions, arena loans or stream ownership. Dense BM128 reuses a
decoded fragment across eight M16 tiles and applies12 MiB L2 row bands with
64-bit flattened-grid arithmetic. The existing shared expert planner's
`route_tile=0` default selects64 routes; explicit16 remains supported, while
explicit64 remains rejected by the existing public planner contract. The C17
expert launch planner derives grid groups from the resolved tile, rather than
assuming16. CUDA stages route metadata cooperatively, reuses weight fragments
across four M16 tiles and skips wholly inactive tiles. Logical640/physical768
Q2 down padding, per-output accumulation/component order, final rounding,
sticky status and raw resident weight formats are retained. Shared decoded
weight planes are removed. Component comparisons, filtered racecheck and
three focused normal/ASan/UBSan CTests pass; the complete model executes1,132
new prefill calls and preserves all four2K/8K checkpoint outputs. Wider N tiles
and source shape policy remain open. This is execution/preservation evidence,
not complete original-reference or performance parity.

The additive `lie_cuda_qwen4exp_runtime_begin_no_logits` entry submits an
intermediate prefill window with the normal PLE/decoder/state transaction but
omits final HC readout and vocabulary projection. READY still means accepted
state commit; `logits_discard` retires that window, while `logits_copy` and
`argmax` reject it without consuming READY. Ordinary `begin` continues to
request a final-logit row. Headless windows never enter the decode graph cache,
including one-row chunks, so head-bearing captures cannot be replayed under
that mode. The additive compute suffix entry
`lie_cuda_qwen4exp_compute_enqueue_from_ple_no_logits` retains full descriptor
validation, PLE upload/decoder order and the aggregate 98-source status OR.
Logits storage remains untouched and contains no valid result for that window.
Public struct layouts/versions, allocation envelopes and numerical kernels are
unchanged. Benchmark schema v1 adds `prefill_windows`, `prefill_logit_windows`
and `prefill_no_logits_windows` to identify requested work; these counters are
host dispatch records, not a replacement for GPU execution traces.

The IQ2 codebook cache adaptation changes no public layout/version, resident
weight encoding, descriptor, dispatch predicate or mathematical operation.
The original 2 KiB module table uses immutable global storage and read-only u64
loads in place of lane-varying constant loads. The all 256-code GPU comparison
links the identical enhanced fixture to preceding/candidate archives and
compares 1,830,400 BF16 results byte-for-byte. A matched original-model 8K/TG256
comparison preserves all six full outputs, and its subsequent trace verifies
the existing imported paths/fusions/graphs. Median PP improves7.464% in the
recorded sequential trials; TG ranges overlap. These results do not establish
original-reference quality, algorithmic parity or physical 256K acceptance.

The original GGUF catalogue has native BF16 token/PLE embeddings, Q8_0 dense
projections, IQ2_XXS routed gate/up, Q2_K routed down, F16 HC and F32 auxiliary
tensors. `weights_view` preserves source type and byte extent. The separate
`weights_bf16_view` exposes an explicit derived runtime representation for 73
F32 GDN convolution/norm and PLE convolution tensors (3,040,256 device bytes),
retaining the original F32 spans; it must not be described as their stored
type. Quantized matrix kernels use transient BF16 components inside their MMA
implementation without changing original resident matrix encoding. BF16 KV
storage is a separate state contract. The unbound MTP block's Q4_K/MXFP4
sources are outside the current AR profile.

The Qwen4Exp weights ABI5 tensor view additionally carries its original model
owner/tensor identity and the admitted optional FP8 prefill budget. Only an
unchanged original Q8_0 view can request the owner's lazy E4M3 sidecar; derived
and joined views do not qualify. With a nonzero budget, unguarded PREFILL
dispatch may use TensorFold W8A8 when the planned shared scratch holds the
quantized activation rows and F32 row scales. Decode, guarded calls, and the
zero-budget profile keep native Q8_0 execution. The direct benchmark's
`--fp8-prefill-budget-mib` charges the full sidecar ceiling to memory admission.
This opt-in path has host contract coverage; CUDA numerical, model-quality and
performance acceptance remain pending.

### Qwen4Exp packed expert operands (SP02)

Weights ABI7 extends the snapshot with packed sidecar bytes; clients rebuild
against the corresponding header before creating a weight owner.

`lie_expert_pack_plan` and `lie_expert_pack` define a lossless 32-row tile
layout for original IQ2_XXS gate/up pairs and Q2_K down matrices. The plan
reports one source matrix's bytes, packed pair/down bytes and bounded host
staging. The IQ2 pair keeps each half scale and all code bytes plus the
complete sign/scale auxiliary word per group32. The Q2 tile keeps both F16
block scalars, each scale/minimum nibble and every 2-bit code per group16.
`logical_k` does not truncate physical-K payload. `lie_expert_unpack` is an
exact byte recovery check, not model forward.

The CUDA weight owner exposes `packed_experts_view(layer)` and
`packed_experts_release(layer)`. A view owns one layer's gate/up and down
sidecars in one allocation; the caller completes dependent work on the ordered
queue before release. The owner checks remaining `resident_budget_bytes` after
reserving `fp8_prefill_budget_bytes` and stages one expert at a time from the
pinned GGUF. Original `weights_view` spans remain unchanged. A failed
retirement retains the sidecar for a checked retry. `weights_snapshot` appends
`packed_expert_bytes`, included in loaded/resident totals. SP03 binds the IQ2
gate/up prefill consumer and SP04 binds Q2 down; SP06 still needs the decode
consumer in the last qualified release. The
direct bench also reports this resident subset as
`execution_profile.packed_expert_bytes` (zero until a caller stages a view).

### Qwen4Exp packed gate/up prefill ABI (SP03)

Gate/up ABI6 appends an optional 16-byte-aligned `packed_gate_up` span. It
must contain at least the lossless pair extent for all experts. At SP03 it was
accepted only in grouped prefill; SP06 extends it to decode. MoE ABI8 passes
the same loan through to gate/up. Runtime ABI9 appends `packed_gate_up_prefill`, an explicit
admission selector that stages all 48 layer sidecars before model execution
and binds them only for prefill. The CUDA weight owner exposes a gate/up-only
view/release pair, charges `packed_expert_bytes` before allocation, retains
original IQ2 views and rejects incomplete staging. Callers must close the
runtime before releasing a weight sidecar. The direct benchmark includes the
20,761,804,800-byte sidecar ceiling in memory admission when
`--packed-gate-up-prefill on` is selected; the default remains raw pending
SP16/17. Its plan emits `packed_gate_up_prefill` and
`packed_gate_up_bytes`; the trial's `execution_profile` emits direct and
capture enqueue counts for the selected packed path. Captured enqueues count
graph construction, not replayed GPU work. MoE ABI9 and runtime ABI10 append
the independent SP04 down loan and selector described below; ABI8/9 here
describe when the SP03 fields were introduced.

### Qwen4Exp packed Q2_K down prefill ABI (SP04)

Expert ABI8 appends an optional 16-byte-aligned `packed_weights` span of
exact original-Q2_K byte extent. It requires Q2_K and, at introduction,
grouped prefill; SP06 extends it to decode. The contract retains a
32-row-aligned output width and K64-aligned logical width; the original
weight span remains required. The contract checks the packed extent,
alignment and nonoverlap with all operands and route scratch. MoE ABI9
appends `packed_down`; at SP04 it rejected this loan outside prefill. Runtime ABI10 appends
`packed_down_prefill`; the C17 owner stages 48 down-only views from the
original GGUF, charges `packed_expert_bytes` and retains them until weight
owner retirement. Gate/up-only and down-only views can coexist without
duplicating either sidecar. The full SP02 combined view remains available
for future consumers.

The direct bench admits 15,854,469,120 extra device bytes when
`--packed-down-prefill on` is selected. Its plan emits
`packed_down_prefill` and `packed_down_bytes`; the trial profile emits
`packed_down_prefill.direct_enqueues` and `capture_enqueues`.
That SP04 result used original Q2_K for decode.

### Qwen4Exp packed expert decode (SP06)

Runtime-options ABI11 adds `packed_expert_decode`: bit0 selects the SP02
IQ2 gate/up pair, bit1 selects Q2_K down, and zero retains original decode.
The owner admits a sidecar when either its prefill flag or its decode bit is
set, then binds it only in the selected phase. The gate/up and down contracts
accept optional aligned spans in direct or grouped decode, preserve original
source spans for fallback, and check full extents and nonoverlap. CUDA decode
keeps the source N32/four-warp/two-register-stage schedule, loading packed
code/sign/scale or Q2 code/scale/minimum fields per group. Shared Q8_0 stays
independently fused or separate. Benchmark
`--packed-expert-decode off|gate-up|down|both` is a diagnostic selector; the
plan reports its selection and resident bytes, and trial diagnostics add
`packed_gate_up_decode`/`packed_down_decode` direct and capture enqueues.
The direct/grouped CUDA numerical fixture and the combined SP01–SP06
8K/C1/TG256 model gate pass with exact paired output tokens. That gate
measures a +12.40% median TG change with no new sidecar allocation when
prefill already admits both views. Long-context and default-policy acceptance
remain SP16/17; counters alone do not establish a performance gain.

### SP01–SP06 correction contracts

Weights ABI **8** adds `packed_resident` (IQ2 pair bit0, Q2 down bit1).
The plan reports the original expert bytes replaced as
`packed_resident_bytes`; replacement preserves the original total byte count,
whereas mixed-phase sidecars still add their full size. Load skips selected
raw GPU uploads and directly stages the lossless packed layouts. A typed
`packed_only` view retains its original catalogue/type/dimensions with an
empty `encoded` span. Runtime creation rejects such ownership unless **both**
prefill and decode select the corresponding packed consumer. The MoE and
leaf contracts require that packed loan and reject a missing raw fallback;
a failed load never exposes usable views. Allocations remain owned until
ordered consumer retirement, with checked retry on failed close.

Expert-launch ABI **3** adds four capacities prepared from the actual packed
CUDA template, covering down/gate-up with and without shared Q8 fusion.
Q2 expert ABI **9**, gate/up ABI **7**, MoE ABI **10** and FFN ABI **8** carry
those descriptors and admit typed packed-only storage. Launch preparation
still occurs before capture; no occupancy query enters the token loop.

`weights_fp8_prefill_projection_view` accepts an original Q8 matrix or the
exact registered contiguous Q8 prefix of a fused GDN/QSA projection bundle.
It checks the source catalogue, parent address, full Q8 extent and K geometry.
Native F32 rate suffixes are excluded. Joined entries have a separate cache
from their original children, preserve stream identity, share the admitted
FP8 budget, and participate in retryable owner retirement. This extends the
existing opt-in lossy prefill path; native Q8 decode remains unchanged.

### Qwen4Exp resolved execution diagnostics (SP01)

Weights ABI6 appends a borrowed creator-owned dispatch profile to tensor views;
runtime ABI8 appends graph statistics to the runtime snapshot. Rebuild clients
and all enclosing descriptors. The fixed 256-entry shape histogram records
successful host dense dispatches by phase, source type, M/N/K, selected kernel
family, FP8 decision, row tile, split count and output type. Zero BF16 row tile
means unspecified by this dispatcher. Joined typed views retain diagnostics;
only original source identity permits an FP8 derivative. Overflow and all
counters saturate; overflow makes the shape inventory incomplete.

`direct_enqueues` count submitted calls; `capture_enqueues` count graph
construction and are **not** extra device executions. Prefix/suffix capture
attempts, successful captures, replays, disable events and PLE-pointer/window
invalidations are separate runtime counters. MoE counts record actual grouped
and shared-fused selections. FP8 stages/hits/denials/failures reset per trial;
resident bytes describe the retained cross-trial sidecar cache. Snapshot/reset
are creator-thread-only; reset is permitted between retired trials, not during
capture. There are no diagnostic CUDA events, allocations, waits or logs in
numerical dispatch. CUDA traces remain authoritative for device kernel counts,
fused operators bypassing dense dispatch, and timing.

The direct bench appends `execution_profile` with schema
`synapse-lie.qwen4exp-dispatch.v1` after the measured interval. `prefill_tps`
uses all prompt tokens divided by PP-only time. `prefill_to_first_sample_s`
and `_tps` include first sampling for every session before decode begins;
for C1 that duration equals TTFT, while C>1 retains first-session TTFT
separately. `decode_tps` still excludes each session's first output token.
Configuration and existing timing fields are preserved. Profiling runs must
not be compared as throughput benchmarks against uninstrumented campaigns.

The preceding Q8 numerical adaptation retained ABI4/struct layout, shape/resource
planning, guard semantics and stream/buffer lifetime. Decode kernels use exact
signed-integer MMA operands followed by original F16 scales in K32 group order
(zero affine bias); prefill rounds original `q*d` to one BF16 operand and keeps
one FP32 accumulation chain. Cross-CTA/cluster/local reductions retain their
ordered slice addition. ABI5 supersedes row-count classification with explicit
mode. Every prefill uses an unsplit FP32 chain; only decode retains split-K.
Eligible decode now uses four K32 stages through
`kernels/cuda/qwen4exp_q8_decode.cuh`; prefill and no-partial local split
retain their preceding bodies. Original34-byte Q8 groups are read in place
through transient36-byte shared rows, aligned32-byte asynchronous bulk copies
and bounded native-half header/tail loads. Integer MMA operands and native
F16 scales retain ordered group FMAs; direct paired stores and ordered cluster
or buffered reductions preserve output boundaries. ABI5 and stream/buffer
lifetimes are unchanged. The existing16/128-row and K64-based split planner
still differ from the source16/32/64 decode policy. GPU comparisons cover21
new K32 and24 retained local-fallback cases; both sets match the preceding
decode bitwise. This does not establish complete source-policy parity.
Q8 semantic ABI6 retains the layout and selects source policy when a caller
supplies a partial loan: BM16/32/64, target160 column CTAs independent of M,
at least eight K32 groups/slice, split<=32 and N2560/K6144 override8. All three
row tiles permit ordered clusters for2..8 slices; the supplied partial buffer
supports ordinary fallback and larger splits. `partial_bytes` reports the
full fallback extent for every split>1. A nonzero four-byte loan selects the
source row policy for unsplit shapes without being read/written. The C runtime
workspace binder provides this marker for wide unsplit Q8 projections. No-loan
convenience calls retain preceding local split behavior. Prefill ignores the
decode loan and preserves its own geometry/arithmetic. Earlier ABI5 descriptors
are rejected. All648 policy shapes match the retained original C planner;
61 independent decode oracles cover odd K32 groups per slice too. The numerical
K64 test entry compares at the new requested slice order where representable;
it must not be described as a benchmark of the historical policy.
Component correctness does not qualify original-model quality
or speed. PP and TG performance acceptance must remain separate, and a benefit
limited to one path must not be discarded because the other path is unchanged.

The preceding IQ2/Q2 expert ABI5 and fused gate/up ABI3 retained their layouts, span validation,
status-word behavior and stream lifetime. The `grouped_prefill` flag now also
selects the phase's arithmetic: direct IQ2 has signed-magnitude K32 dots and
native-F16 group scales; direct Q2_K has unsigned K16 dots and ordered scale/
minimum FMAs using the activation-group sum. Zero-padded physical columns do
not contribute to either dot or bias. Grouped prefill reconstructs the affine
weight with F32 FMA, rounds to a single BF16 operand and accumulates FP32 over
all K. This is transient arithmetic, not a changed resident weight encoding.
Fused SwiGLU still rounds gate/up and SiLU to BF16 before its BF16 result.
The subsequent N32 decode removed the scalar unaligned fallback; bounded
register loads handle odd strides. Explicit caller mode selects grouped prefill for short pieces,
including one row; the expert contract accepts matching one-row grouped plans.
These numerical gates do not
qualify model quality or phase throughput. A PP-only/TG-only gain selects only
the corresponding optimized path and retains the other qualified baseline;
inconclusive performance remains unqualified.

Expert ABI5 and gate/up ABI3 retained their layouts and lifetimes while reporting
N32 decode warp units in `grid_output`; `grid_rows` remains the route count.
Decode flattens route/column units over four independent warps per block and
uses a64-bit stride loop with a65535-block bound. Prefill retains its64/128
column tiles and route-plan sizes. Two register stages load original IQ2 K32
or Q2 K16 groups; vector payload reads use nonallocating cache hints and safe
two-byte fallbacks. BF16 activations are loaded directly, respecting logical
K padding and odd strides. Scale/minimum FMAs stay ordered by group; fused
gate/up retains its BF16 epilogue. F32/BF16 paired stores handle odd output
strides and tails without a shared accumulator stage. Shared IDs produce zero;
other invalid signed IDs OR status and produce zero for their route. Existing
sticky-status and publication rules remain. CPU/sanitizer, independent GPU
phase oracles and short original-model checkpoint checks pass. Independent
PP/TG speed acceptance remains open; the compiled kernels report1024 static shared bytes despite
having no shared staging/access/barrier instructions or local spills.

Expert ABI6 and gate/up ABI4 add a mutually exclusive `grouped_decode` flag
and a value-owned `lie_cuda_qwen4exp_expert_launch` descriptor (ABI1).
Grouped decode requires a matching shared route plan with `prefill=0` and
`route_tile=0` (16 routes); prefill retains `prefill=1` and its64/16 policy.
`grid_groups` reports the route-item capacity; `grid_rows` remains the physical
route count. Each warp maps rows to `gq`/`gq+8`, reuses each original encoded
weight across up to16 routes and strides over actual device item counts.
The three prepared capacities are queried for the exact IQ2 projection,
Q2 projection and fused IQ2 gate/up symbols at128 threads/zero dynamic shared
bytes through `lie_cuda_kernel_setup_capacity`, before capture. A shared
registry can be borrowed for setup; no registry or allocation is retained.
Validation checks descriptor ABI/size, positive capacities and device identity
before enqueue. The caller must preserve the CUDA context/module lifetime.
Counts[2] faults suppress all grouped numerical writes and OR status; sticky
down enqueue preserves earlier gate/up status. Sentinel shared items write
zero to their member rows. Original arithmetic, output precision and stream
loan lifetimes are unchanged; all23 grouped/direct GPU comparisons are exact.

MoE ABI6 adds the prepared descriptor: all-zero retains direct-route decode,
nonzero selects grouped16 only for DECODE. Its scratch planner/validator now
covers single-row grouped decode. FFN/recurrent-layer/attention-layer/decoder/
compute versions are6/7/6/4/7. Runtime-options ABI2 replaces the first reserved
word with `expert_decode_grouped` (0/1), retaining the options size. The runtime
prepares once on creation and rebinds its immutable descriptor after each graph
bootstrap, before state/workspace binding or capture; there is no per-token
occupancy query or setup allocation. Each runtime's selection is immutable,
so captured graphs cannot mix choices. `--expert-decode direct|grouped` selects
the candidate independently in the physical-token benchmark; default is direct.
Trial schema v1 adds `expert_decode` to record that choice. Prefill remains on
its existing path regardless of the option. Numerical/functionality evidence
does not qualify separate PP/TG performance or original-reference quality.

Expert ABI7/gate-up ABI5 add optional original Q8 shared matrix loans.
Expert `shared_weights` is Q8_0 [N,logical_K] and requires a shared sentinel,
Q2_K routed weights, per-route input and logical_K divisible by32. Its byte
extent excludes routed padding. Gate/up requires both Q8 loans or neither.
Span/overflow/alignment/overlap and route-scratch checks include these loans;
they stay alive until the ordered stream completes. Empty loans preserve
zero shared slots and the separately dispatched shared FFN. With loans, the
sentinel consumes its own route activation on down and writes the original
slot directly. Other signed invalid IDs and sticky status retain their rules.
The original resident IQ2/Q2/Q8 encodings do not change.

Launch ABI2 adds `shared_q2_blocks` and `shared_gate_up_blocks` for the two
exact heterogeneous grouped-decode symbols. Preparation queries all five
symbols before capture; every capacity must be positive. Decode uses N32
warp units, two register stages, native F16 Q8 scales and one ordered F32
scale FMA after each K32 integer dot. Shared grouped prefill rounds each
scaled Q8 weight once to BF16 for the unsplit F32 MMA chain, reusing swizzled
activation fragments across routes. Its two encoded K64 stages use bounded
aligned4-byte copies plus U16 header/tail loads within original34-byte groups.
Gate/up keeps the existing BF16 SwiGLU epilogue. Routed-only specializations
remain selectable independently.

MoE ABI7 adds phase-local `shared_expert_fused` (0/1), requiring Q8_0 shared
views when enabled. It passes shared matrices to both routed launches and
skips separate gate/up/SwiGLU/down/pack calls. Existing workspace scratch
remains reserved for compatibility. FFN/recurrent-layer/attention-layer/
decoder/compute versions are7/8/7/5/8. Runtime-options ABI3 replaces its last
reserved word with immutable `shared_expert_fusion`: bit0 prefill, bit1 decode.
Options size stays unchanged; values beyond3 and older versions are rejected.
The C owner rebinds the phase choice after graph bootstrap, before bindings
and capture. `--shared-experts separate|prefill|decode|both` selects it in the
physical-token benchmark, default separate; trial v1 records `shared_experts`.
Each phase requires independent numerical, quality and performance acceptance.

The same benchmark's v1 plan/trial JSON adds `io_workers` (1..64),
`io_worker_stack_bytes` and `host_submission_threads` (1); the plan additionally
reports `io_queue_bytes`. `--io-workers 64` selects the native SSD profile,
using the existing shared C17 I/O task batch. Default4 preserves the preceding
Q2 profile because the matched8K comparison shows no observed gain for64.
The fixed FIFO worker participates
and the other workers are helpers; no model forward moves to those threads.
Requested512KiB stacks per participant enter the existing host/shared-memory
admission before allocation. The client creates one pool before the trial loop
and retains it through all result loans and checked close. Original Q2/IQ2/Q8
weights, BF16 PLE rows, CUDA kernels and runtime-options ABI3 are unchanged.
These additive JSON fields do not qualify throughput or reference-model quality.

HC grouped ABI3 retains ABI2's layout, storage flag, span validation and
borrowed lifetimes, while adopting source CUDA combination for BF16 prefill
too: all eleven router weights enter ordered F32 FMAs, the branch rounds once
to BF16 and residual blending uses one BF16 FMA. `expert_output_f32` selects
down storage only (0 BF16 prefill,1 F32 decode). Write-back does not recompute
the shared sigmoid; its logits descriptor retains validation/lifetime rules.
Plain and fused-normalization entries use the same arithmetic, matching the
unchanged generic Spark kernel in all42 cases. Earlier ABI2 clients must be
rebuilt and are rejected. The deliberate prefill rounding correction changes
functional token IDs; quality and independent PP/TG acceptance remain open.

`lie_cuda_qwen4exp_runtime_begin_window(runtime, ids, rows, mode, logits, error)`
is the preferred additive client entry. `logits=0` is allowed only for prefill.
The runtime threads mode through the new explicit compute/decoder state binders
and phase-aware dense bridge entries, then through every leaf descriptor and
the final sliced head. Compositions reject mismatched phases. State binders
validate and stage before publishing changes. Every prefill bypasses decode
capture even with one row and logits; decode alone admits that cache. Runtime
status reuses its reserved word as `mode` without changing status layout or
runtime-options ABI at that stage. Runtime-options ABI2 above adds the separate
expert-decode selection. Legacy runtime/state convenience entries infer decode
for one row; legacy dense conveniences retain their M128 boundary. They do not
replace explicit phase for model clients. There is no thread-local/global
execution phase, allocation, additional host worker or stream synchronization.

Grouped HC ABI2 uses the former padding word as `expert_output_f32` (0 or1).
Zero retains the BF16 prefill output/combination contract. One consumes F32
`expert_outputs[rows,11,2560]`, combines all eleven F32 route weights using
ordered FMAs, rounds the branch once to BF16 and blends with H using one BF16
FMA. Its expert span requires four-byte alignment/capacity; zero requires two.
Both plain and fused-normalization entries share the flag and sticky guard.
MoE ABI5 plans four-byte routed/shared down outputs for DECODE and two-byte
outputs for PREFILL. Shared packing copies the matching type without rounding.
FFN rejects a precision flag inconsistent with explicit execution mode. Graph
initialization, transactional state binding and workspace binding set it
coherently; nested consumers use the versions listed above. H/PSS remain
BF16/F32 and existing aliases/lifetimes remain. The42-case GPU comparison and
functional2048+1/TG4 transition pass; original-reference quality and independent
phase performance remain separate gates. Prefill still retains its preceding
separate routed/shared combination, rather than claiming source CUDA rounding
parity for that phase.

The wider-prefill implementation keeps those ABI versions and operand/arena
layouts. For M>128/N>=128/K64-aligned dense shapes, the host plan now reports
N128 grid geometry. The numerical kernel uses source-default128x128/eight
warps, four M16 fragments per warp and native K32 or Q8 K64 raw stages. All12
source shape variants (M64/128,N64/128/256,warp/stage table) are implemented;
optional variants are exercised through private GPU differential controls,
while normal inference selects source tile0. Requested stage depth is capped
by an88 KiB dynamic budget for the original source format. Unsupported opt-in
shared memory can fall back to a one-stage launch before submission; submitted
launch failures propagate. N64-based split selection/loan sizes and per-N64
native exceptional source-FMA fallback remain unchanged, independently of the
new grid width. Grouped64-route/N>=128 experts now report N128 grid geometry,
use the source64x128/eight-warp tile and store Q2/SwiGLU outputs directly from
registers.16-route/narrow output operation retains N64. GPU qualification
covers192 dense comparisons,65-row/137-column grouped tails and filtered
racechecks; the model executes940 dense and192 expert wide calls while all
four2K/8K checkpoint outputs remain exact. This closes the recorded prefill
mechanisms, not the original-reference/performance acceptance gates.

HC readout ABI 5 fuses Q8_0/F16 up projection and ordered stream mixing with
Tensor Core arithmetic. Its `up_output` loan is optional for a Q8_0/F16
`[320,10240]` up view: an empty span has zero planned bytes, while a supplied
span requires the full BF16 `[rows,10240]` extent and remains disjoint/live
through completion. A half-null, short or overlapping supplied loan is rejected.
BF16/F32 up source formats require this intermediate and retain separate
operators. Original F16 weights use two exact transient BF16 components and
two staging slots, retaining the Spark32x128/eight-warp prefill tile without
creating a second persistent weight representation. Nonfinite F16 source
weights trigger the native operator's source-FMA/warp-reduction recomputation
for the corresponding logical N64 tile. The numerical stage boundaries remain BF16 projection, BF16 sigmoid,
BF16 product, ascending-stream FP32 sum and BF16 averaged result. Large-tile
shared-memory rejection falls back to the small fused Tensor Core tile, with no
allocation or host synchronization. ABI 4 and older descriptors are rejected; rebuild
consumers together. The generic head workspace remains conservative. The new
GPU parity fixture compares Q8 and F16 projection/mix, optional intermediates,
unaligned sources, F16 subnormal/nonfinite weights and an M2048 prefill window.
Its current CUDA compilation/numerical results are tracked in `docs/PROGRESS.md`.

Within-layer HC branch/writeback and the following FFN readout use a private
paired continuation. It requires matching rows, stream, H and partial-sum
loans and a disjoint full normalization output. Validation occurs before any
parent-layer CUDA submission. Public descriptors and standalone operations
retain their existing ABI; the continuation skips only normalization already
produced by the paired writeback. There is no new allocation or host wait.

The decoder also pairs grouped-MoE writeback with the following layer's
attention normalization through private C17 continuations. All adjacent edges
are validated before submission; none crosses PLE or a capture-range boundary.
H/PSS, row count and stream must match, and the normalized output must be
disjoint from every live grouped-MoE operand. Standalone layer/FFN calls retain
their unfused public behavior. Both REC/QSA attention normalization outputs
use workspace family13 (slot0, lifetime0..4), shared across sequential layers
and disjoint from all other transient loans. The scratch is included in the
existing arena budget; public structures and ABI versions do not change.

Qwen4Exp decoder ABI1 retains its layout and caller-owned H/PSS loans. Before
layer0 and after the in-place PLE residual update, it now queues the existing
mode0 HC writeback reduction with HOUT==H. This produces ordered F32 partial
sums from the current BF16 residual without changing H, allocating storage or
waiting on the device. PSS need not be initialized before a fresh embedding
window; each producer and following readout stay ordered on the same borrowed
stream. A failed reduction submission prevents subsequent layer submission.

### Original-Q8 QSA projection contracts — October 12, 2026

Qwen4Exp attention ABI4 appends projection_fused (0/1). Selection1 requires
exact original Q8 child extents in q/k/v/index-q/index-k order, adjacent within
one parent; validation of all loans precedes the single N13952 enqueue into
prep.projected. Selection0 preserves five projections plus pack. Both choices
retain the complete declared scratch through completion. The opaque shared
weight owner retires each raw parent once; failed retirement retains all child
aliases for retry. No conversion, extra resident copy or numerical worker is
introduced. Containing attention-layer/decoder/compute/graph-init ABIs become
8/7/10/3; stale versions refuse. Runtime ABI5 appends qsa_projection_fusion
(PP1/TG2 mask, default0) and retains reserved0. Phase choices rebind after each
bootstrap, including M1 prefill; capture copies retain the selected descriptor.
Workspace plan/bind include joint split capacity regardless of initial phase.
Host evidence does not establish CUDA numerical, model-quality or speed parity.

Qwen4Exp attention ABI5 keeps the existing QSA refinement word and its
legacy 0/1 meaning. The same word also exposes independent full-warp
scoring and register selection bits (2 and 4). The C17 runtime admits
those bits for original Antirez Q2 C1 KV8 on GB10. The scorer uses full
aligned 256-row tiles at 32,768–131,072 positions and changes width from
16 to 32 at 98,304. Register selection uses the same tile shape with
ratio 4 and budget 2,048 at 65,792–131,072 positions. Both preserve the
generic score arena, status loans and stream barriers. Decode, cohort
and deep refinement keep their own dispatch. Eligible variants are
included in persistent checkpoint identity. Qualification builds enable
the two restored leaves independently.

### Antirez Qwen Spark exact FP32 workspace admission (runtime ABI12)

`lie_cuda_qwen4exp_runtime_options.native_f32_workspace_debit` records the
workspace capacity temporarily charged to an optional, bit-exact FP32 cache.
It includes the staging charge on a shared UMA budget. Zero is the original
weight path. The weight owner validates the debit against the shared admission
and lends the cache to a single runtime, which can still own multiple request
slots. Before a mandatory workspace can consume that debit, the runtime checks
the actual layout, closes its decode captures and retires the cache. Raw F32
views remain resident. Later windows and replacement runtimes use the original
views after reclaim. No reclaimed budget is published until the retirement
succeeds. A resource shortage before optional storage has been acquired also
preserves the original values and makes the debit available to the runtime.
Rebuild callers using the previous runtime structure.

### Antirez Q2 Spark joined shared Q8 gate/up (MoE ABI12, runtime ABI13)

`shared_pair_layer` identifies an admitted Q2 layer by its one-based index.
At M2048 the joined FP32 logits occupy `shared_gate_logits` and
`shared_up_logits` must be empty. The two planes have the same total byte
count as the separate path. The candidate uses the existing 32 MiB GDN
workspace on the same ordered CUDA stream and reuses the down output as
transient operand storage before the down projection writes it.

`shared_pair_enabled` selects the arithmetic before prefix identity is
published. `shared_pair_workspace_debit` records the optional resident
operands charged to workspace admission. A retirement refunds this debit
after it succeeds. Transient preparation reconstructs the same BF16 values
and feeds the same FP32 accumulator, so resident and transient execution
share a cache identity. Separate prefill has a distinct identity. The
candidate build admits original Q2 C1 with chunk2048 and an admitted GDN
arena. Decode and partial prefill retain their separate paths. Rebuild
callers against both current structures.

### Antirez Q2 request States (runtime ABI7)

`lie_cuda_qwen4exp_runtime_options` adds `state_slots` (zero selects the
original one-State behavior; maximum16). The runtime allocates one dynamic
Q2 State per slot from the shared memory/compute owner, dividing the total
State device and pinned budgets across slots. `begin_slot_window` selects one
slot for a normal forward; `slot_snapshot` and IDLE-only `slot_recycle` expose
the per-request lifecycle. Model weights, graph storage, workspace and queue
remain shared. This is serial per-slot execution and does not claim source
MultiDecoder cohort batching. Stale runtime ABI6 callers refuse.

### Antirez Q2 PLE futures (runtime ABI6)

`lie_cuda_qwen4exp_runtime_options` adds `ple_read_ahead` and `ple_workers`.
The prefetched-window entry validates both current/following geometry before
State begin; immutable future keys are copied before current row scratch reuse.
The typed `qwen4exp_ple_pipeline` borrows its table, direct queue and four pinned
outputs through checked close. Consumer release requires real H2D/state
completion. Its own dispatch/helper producers retire before scratch/output
parents. INVALID close preserves all remaining handles for FD-driven retry.
Runtime output/capture ownership includes the exact pinned source identity.
No HTTP dependency, CPU model forward or GPU speed guarantee is introduced.

### Antirez Q2 packed dense Q8 (weight ABI10, Q8 matmul ABI7)

`lie_cuda_qwen4exp_weights_options.packed_dense_decode` explicitly admits an
additive, decode-only lossless Q8 sidecar. The planner reports its exact
`packed_dense_decode_bytes` before payload I/O. Original GGUF Q8 spans remain
resident; `lie_cuda_qwen4exp_tensor_view` adds borrowed `packed_q8_codes` and
`packed_q8_scales` spans only when its original matrix has been packed.
`lie_cuda_q8_0_pack_plan/enqueue` lay out signed bytes as
`[K/32,ceil(N/64),64,32]` and native F16 scales as `[K/32,Npad]`, preserving
both K32 scales inside every K64 tile. Enqueue is ordered on the borrowed
weight-owner queue before graph capture. Q8 matmul ABI7 accepts the complete
pair only in decode, rejects overlapping/undersized loans, and retains the raw
span for prefill and explicit K64 comparison. SP08 extends the weight ABI to
10: `packed_joint_decode` bit0/bit1 admits a separate exact Q8 prefix for GDN/
QSA decode fusion and requires `packed_dense_decode`. The planner reports
`packed_joint_decode_bytes` separately. Only the first original child view
carries the borrowed joint code/scale pair and exact column count. GDN/QSA
composition validates original adjacency and that count before assigning the
joint planes; individual child packed spans are never reinterpreted as a
concatenated matrix. Version-6/8/9 descriptors are rejected rather than
silently interpreted with new fields.


### Raw DS4 Q8 decode selection — October 13, 2026

Q8 matmul ABI7 retains its argument layout and conservative scratch validator.
The default enqueue selects raw DS4 for aligned BF16 M1 N2560/K6144 or
N320/K10240 decode, the fixed-operand winners. Other shapes retain Spark;
`lie_cuda_q8_0_mm_ds4_decode_warps` reports4 independent output warps or8
cooperating warps for N<=1024/K>=4096, and0 for Spark fallback. It is a
eligibility query after validation, not an extent validator.
`lie_cuda_q8_0_mm_ds4_decode_selected` reports the automatic measured-shape
selection. Original Q8
codes and F16 scales remain unchanged; the original dot and XOR reduction
may round differently from K32 MMA. Optional packed planes and scratch stay
borrowed and validated but the raw path does not consume or modify them.
PREFILL selection is independent. Explicit K64 comparison bypasses DS4.
The immutable nonzero device guard suppresses all writes, including graph
replay. Stream, loan retirement, capture and C17 owner rules are unchanged.

Dispatch profile v1 gains additive `q8_ds4_raw` and `q8_ds4_raw_split8` path
names; existing numeric enum values and the ten-key bin layout are stable.
`rows_per_cta` is the1/2/4/8 token bucket and `split_k=1` means no cross-CTA
split; the split8 name identifies the internal eight-warp reduction.
`compiled_q8_decode_k` describes the native group/default fallback, not the
resolved kernel. Packed resident bytes do not assert those bytes were read.

### CUDA GDN weight convention

`lie_cuda_gdn_args`, IO, tree and replay descriptors append `convention`;
`struct_bytes` must match the rebuilt descriptor. Zero (`LIE_GDN_TENSORFOLD`)
keeps A_log and grouped value heads. `LIE_GDN_GGUF_TILED` consumes folded
`-exp(A_log)` directly and maps value head h to key head h modulo nk. Other
values are rejected. This immutable weight/state format is selected by the
GGUF binder, not a user performance switch. Cycle weights carry it to all
three stages; mixed front/tree/back conventions are invalid. State and saved
K/V/G/beta belong to the same convention for their entire lifetime.

## Owned Qwen4Exp CUDA executor binding

The existing executor ABI can also be selected at link time by full CUDA
builds. It keeps the completed-call owner contract and drives the same C17
runtime as the physical-token client. Initial exposed width is one; unsupported
batch, snapshot, grammar, penalty/logprob, MTP, vision and steering operations
refuse without synthesizing capability. Runtime/state/sampler retire before
the resident resource group; partial failed owners stay live until checked
retirement succeeds. HTTP and general bench both use this binding. Host
lifecycle tests are separate from pending CUDA/HTTP qualification.


## DS4 dense prefill contract

`lie/cuda_ds4_dense_prefill.h` ABI1 borrows original F16/Q8/F32/BF16 weights,
BF16 activations, an explicit CUDA stream and a model-owned cuBLAS handle.
Its C17 plan preserves the source two/three-product component and pedantic-F32
variants. The planner accounts for all activation, bounded weight, F32 output
and32-MiB cuBLAS scratch regions before enqueue; insufficient/misaligned or
aliasing loans fail without submission or output mutation. A guarded request
uses private result storage and leaves output unchanged when status is set.
Enqueue allocates no model buffer and performs no host wait. Create/close are
startup/retirement operations; a failed close preserves the handle for retry.
The caller must retire stream work before releasing scratch or the handle.
The library handle/context overhead remains part of CUDA startup overhead,
not an exact allocator-owned byte count. `cublasSetStream` is followed by
`cublasSetWorkspace` because the former resets the library workspace selection,
as documented in the [NVIDIA cuBLAS API](https://docs.nvidia.com/cuda/cublas/index.html#cublassetworkspace).

The Qwen shared dense bridge selects this path only for eligible prefill rows
in the source-bound qualification build. Linked-choice metadata and separate
F16/Q8/F32 profile IDs identify admission and actual enqueues respectively.
These additions do not change the executor ABI or the selected C1 decode path.

The Qwen CUDA executor exposes `lie_cuda_qwen4exp_model_profile_snapshot` as an
owner-thread, host-only diagnostic. Success publishes dispatch and weight
snapshots together with the currently live runtime's graph counters; failure
leaves the output unchanged. Dispatch totals are cumulative for the model
owner, while graph totals restart with each runtime. Absent runtime means zero
graph counters and `live_runtime=0`. The operation does not advance inference,
consume logits, reset counters or wait for CUDA. Benchmark clients share the
formatter and identify this scope explicitly in each diagnostic event.

`lie_cache_cold_checkpoint` is an additive policy helper: it returns an exact
eligible chat anchor or the trimmed full-prompt fallback, and zero when cold
capture is disabled/ineligible. No request, state or persisted metadata layout
changes accompany the centralized retention rules (request ABI remains13).


Phase-E source work adds model-neutral Qwen matrix binding and Dense row-policy
contracts in `lie/qwen_matrix.h`; the kernel-plan ABI remains2. Provider
`qwen-dense` reports a bounded ordinary-Dense catalog. `storage_type` is the
original GGUF type; policy IDs8/9/10/11 describe numerical Q8/F32/F16/BF16 row
families, including the uploader's existing conversions. Observed route bits
1..7 identify small, Q8-vector, Q8-F16, Q8-I8, F32-BLAS, F16-BLASLt and
BF16-BLASLt successful host launcher returns. A bounded original Qwen C1
bench/HTTP witness qualifies the40-entry ordinary-Dense catalog with identical
selection and reached route masks. This is partial graph coverage;
fused/routed/recurrent/attention routes remain the0b.1 integration gate.

For the opt-in gfx1151 greedy vocabulary, the `output` decode entry
uses policy ID 15 and permits observed route bit 14 for exact greedy
selection. The existing planar route bit 8 remains valid for full logits.
The prefill entry keeps its existing policy. A host enqueue witness includes
graph capture. Device traces are required to quantify replay.
The progressive preview selected by `LIE_DIAG_Q8_SESSION_PROGRESSIVE=1`
uses the same route and mailbox. It allocates one pair of F32
values per vocabulary row for bound tightening. Workspace sizing
and dispatch use the same process-level selection. The final score
still uses the original Q8_0 weights.

For the opt-in gfx1151 F16 router fusion, the `router.stack` decode entry
uses policy ID 16 and permits route bit 15. The F16 numerical view has
K2560 and M513. The semantic prefill entry retains its original F16
policy. The fused enqueue in `lie/hip_qwen_token_ops.h` writes the
complete logit row with the shared gate in slot 512 and returns ten
expert IDs and their weights. The executor owns one zero-initialized
publication counter for calls ordered on its stream, including graph
replay. A successful host enqueue contributes to the observation mask.


For the opt-in gfx1151 MoE Q8_1 reuse, the `shared.up` decode entry
uses policy ID 17 and permits route bit 16. The executor owns the device
row. The shared gated projection prepares the row and hands a typed
borrow to the routed gated projection in the same forward. Shared down
uses its own scratch and stream ordering keeps the borrow valid through
the routed consumer. Native fallback remains legal.

`lie/hip_qwen_small.h` exposes only borrowed weight/input/output device pointers,
canonical GGUF type IDs and an opaque borrowed HIP stream. Supported storage is
F32/F16/BF16; false refuses an invalid host binding before enqueue. True means
enqueue, not completion. The caller owns buffers and normal HIP completion/error
checks. No allocation, synchronization, conversion or CPU forward is added.
The component is bit-qualified against the immutable original archive, including
grouped tails and graph replay; this does not qualify all Qwen operators.

`lie/hip_qwen_activations.h` uses the same borrowed enqueue boundary for
narrowing F32 to F16/BF16, widening F16 to F32, SiLU(x*scale), SwiGLU F32/F16
and sigmoid multiplication. It preserves the selected GPU conversions and
arithmetic; no CPU conversion, allocation or synchronization is added. Widening
retains its zero-count no-op; other invalid/zero host bindings refuse before
enqueue.252 original-archive bit/tail cases cover direct and graph replay,
normal and edge operands; the separate C1 model witness covers its reached
subset, not all operator shapes or model quality. No existing ABI layout changes.

`lie/qwen_stage.h` defines the existing16-token/576-byte activation tile with
F32 scales at offset512 and128-token macro padding. This layout is distinct
from GGUF Q8_0 weight blocks. Its pure C17 planner preserves the4096-element
quantization threshold and unsigned grids; invalid geometry/overflow leaves
the output unchanged. Zero rows describes an empty allocation only.
Owner-thread scratch identities compare source pointer, row/column shape and
half type, with the original two alternating Q8 slots. Invalidation retains
dead shape metadata but clears the pointer. No pointer is dereferenced and no
allocation, lock, callback, synchronization or new cache algorithm is added.
The transitional executor still owns arena/container lifetime.
`lie/hip_qwen_q8_stage.h` enqueues the preserved Q8 encoding and fused SwiGLU
over borrowed device spans and stream. Inputs require the original16-byte
alignment and output4-byte alignment; model GPU arenas supply these. Completion
and resource bounds remain with the owner. Existing core/state ABI layouts and
the selected numerical cache identity are unchanged.

`lie/qwen_gemm.h` owns the selected Q8_0 GEMM shape plan: short128x64,
wide128x128, narrow64x128, and native wave64 only for batch>=1024 with
m2560/k6144. Fixed HC down m320/k10240 and shared gate/up m640/k2560 retain
batch>=96. Invalid operation/shape, signed dimension overflow or unsigned
launch/output range overflow leaves the plan unchanged. The plan is host-only
and carries no model/provider types, allocations or stream operations.
`lie/hip_qwen_q8_gemm.h` borrows Q8_0 weights, tiled Q8 activations, output and
stream. Ordinary output is F32; HC down and shared pair output are F16. Weight
blocks remain34 bytes; the existing activation layout is unchanged. The caller
retains device-buffer capacity, alignment, lifetime and completion ownership.
The shared pair retains its immediate HIP last-error check; ordinary/HC launches
retain their prior enqueue-only status. Separate wave64 compilation is internal,
not a precision switch. No core/state ABI layouts or numerical defaults change.

`lie/qwen_f16_projection.h` owns the selected ordinary/fused F16 launch plan.
It retains the96/1024 row thresholds, dense Q8_0 and raw-F16 template variants,
HC row grouping,512-thread raw HC projections and the separate256-thread inject
reductions. QKV and SSM have their original fixed model dimensions. The planner
checks positive/signed-index/output geometry before publishing a result; refusal
leaves the destination unchanged. Secondary SSM tile-boundary and HC inject
geometries have distinct fields, rather than inheriting the projection shape.

`lie/hip_qwen_f16_projection.h` borrows weights, F16 activations, optional HC
side outputs, convolution/history, QKV/KV outputs and the existing stream.
Ordinary results are F32; HC side views are F16/tiled-Q8; KV remains F16. Required
weights/storage are explicit per operation. The device owner retains capacity,
alignment, retirement and completion/error handling. Launches do not allocate,
synchronize, perform CPU forward or choose a new numerical algorithm. The raw
Q8-side-output HC specialization retains its original HIP last-error queries.

`lie/qwen_device_rope.h` is the owned C17-compatible borrowed device view for
physical image-axis positions, prefix/delta and optional frequency/attention
scaling. C++ aggregate defaults preserve attention1 and null/zero fields; C17
uses `lie_qwen_device_rope_default`. The transitional DeviceRope is an alias of
this view, with the same field layout. Device position/frequency/scale helpers
have one owned definition with unchanged arithmetic. This does not retire
vision preparation, persistent state codecs, or Gufo Model/Session lifetime.

`lie/matrix_runtime.h` is the C17 owner for exact-shape matrix plans and their
vendor resource storage. ABI1 options specify the allocator pair and optional
host metadata budget; zero preserves the existing unbounded cache. The budget
counts owner/context/node/plan storage, not opaque library allocations. Keys
contain variant, canonical storage and exact m/n/k. There is no bucket,
eviction, timing search, new GPU synchronization or worker. Calls and vendor
callbacks belong to the creator thread; callback reentry and another owner are
refused. A failed vendor open publishes a closable partial owner; an earlier
allocation failure leaves the output unchanged.

`lie/qwen_blas.h` retains the selected F32 hipBLAS, F16/BF16 zero-workspace Lt,
raw-half router/HC and HC BK256 predicates. Library plans retain T/N operands,
F32 computation/output and the first usable of16 heuristic candidates. The
HC shape bypasses Lt exactly as before. `lie/hip_qwen_matrix.h` keeps all vendor
types private to the C++20 bridge; the fixed HC body is owned HIP. Callers
supply borrowed operands/stream and retire graphs/queued users before close.

Checked close clears only released resources and retains failed storage for
retry; further execution is refused once closing starts. The explicitly named
`release_legacy` bridge preserves the transitional Executor destructor's old
failure policy, returning the failure while dropping host storage. It is not
checked retirement or fault qualification and must disappear with final C17
model-root ownership. Shared `lie/status.h` extracts the existing status/error
layout without changing codes or ABI. Bench and server use this same owner.

`lie/qwen_vector.h` owns the selected Q8_0 vector projection policy and Q8_1
activation layout. Q8_1 blocks are36 bytes (F16 scale/sum plus32 signed codes)
with512-element row padding, distinct from Q8_0 weight blocks and tiled WMMA
activations. The generic view preserves row/plane/group strides; the C17 plan
provides bytes, launch geometry and the original integer fast-division fields.
Signed flattened output, input span and weight-block capacities are checked
before publishing a plan. Refusal leaves the destination unchanged.

The vector planner preserves single/gated widths1..8, adjacent token waves,
small-batch integer WMMA and the HC/grouped-eight specializations. It retains
ragged predicates and the different single-token versus batched HC arithmetic.
`lie/hip_qwen_vector.h` borrows operands and stream; it allocates no memory and
performs no completion wait. The generic quantizer is enqueue-only and does
not consume HIP last-error state. Its existing caller retains that query.
The public contiguous quantizer and vector calls retain one last-error query
and existing status codes. Their C++/HIP implementations contain no Gufo or
GGML runtime types; the private Q8_0 layout reuses the owned definition.


## HC extraction candidate contract — October 16, 2026

`lie/qwen_hc.h` is a device-free C17 geometry/eligibility contract. A refused
shape leaves the output unchanged. It retains scalar versus vec4 selection,
decode versus prefill F32 selection, one-token F16 vector combine, the512-thread
deferred WMMA up and its distinct256-thread inject. F16 MoE accepts zero experts,
zero gate stride and zero inject parts; it does not inherit the F32 producer's
1..32 expert restriction. Invalid byte/index overflow is refused before launch.

`lie/hip_qwen_hc.h` borrows operands and an opaque existing ordered HIP stream.
Half pointers are opaque at the C ABI. There is no allocation or completion wait.
Ordinary mix/combine/MoE calls are enqueue-only; deferred producers and
reconstruction retain one HIP last-error query, and deferred mix retains its
first query plus the original final query whether or not inject is present.
False means invalid eligibility/binding, or the original queried enqueue error
where applicable. Shared reductions retain their original order/barriers.
This candidate builds but its GPU/model acceptance is pending; see PROGRESS.

## Attention/indexer extraction candidate contract — October 16, 2026

`lie/qwen_launch.h` supplies device-free grid dimensions. `lie/qwen_attention.h`
resolves existing preparation head grouping, scalar split/merge and sparse/dense
WMMA geometry; `lie/qwen_indexer.h` resolves pool/score/mark grids. These plans
perform no device read/allocation or numeric calculation. Refusal leaves plan
storage unchanged. Valid zero-row preparation and zero-grid pooling retain
explicit no-op status. The source selector's short/long mask capacities2048/8192,
deep-window65536 late-V threshold, four-query sparse and16-query dense groups,
last-only group and refusal reasons are preserved. Compiled long support is an
explicit input rather than an implicit capability assumption.

`lie/hip_qwen_attention.h` borrows the existing ordered stream, original F32
query/score/output spans, F16 pooled keys/KV and owned-layout DeviceRope. Its nine
entry points allocate/synchronize/query HIP errors nowhere. True means enqueue
or the documented no-op; false means invalid/unsupported binding. Transitional
void selectors retain silent no-launch behavior for their old unsupported shapes.
The existing opt-in F32-prefill policy remains outside WMMA admission and still
refuses it before any matrix launch. No data representation, mask/rank ordering,
softmax/reduction, split assignment or precision policy changes in this transfer.
Source/host/compiler/link checks pass; final E GPU/model acceptance is pending.

The opt-in `lie/qwen_indexer_packed.h` adds a gfx1151 binding for
full PP2048 chunks with a physical end position from 196,608 to
262,144. The input and output contracts remain F32 queries, original
F16 keys and native ranked masks. The binding validates the appended
score workspace, including 32-byte alignment, before enqueue. It
leaves the workspace result untouched on rejection. A submitted
operation keeps the borrowed score and mask spans live until stream
completion.

For the optional gfx1151 C1 ordered-mask composition, the shared executor
binds a one-row partition plan and compact split plan for the same position
and score allocation. The binder validates mask pitch and space for 512
ordered block IDs and one count before the live rank arrays. On the common
stream, the merge publishes the original bitmap and writes the list in the
retired score row. The split kernel reads that list before the next layer
can reuse the scratch. Graph key bit 48 identifies the composed route.

The compact two-head decode selector uses the Antirez variant, physical
position and session capacity. Both Antirez variants select paired
heads at positions 65,536–65,663 with capacity 67,584. Only Q2 selects
paired heads at positions 262,144–262,271 with capacity 262,273.
The planner still requires the ordinary one-row sparse geometry.
Graph key bit 52 distinguishes paired and single-head compact
captures. Their partial format and merge are the same.

The ordinary prefill expert selectors qualify aligned PP2048 chunks
whose end is at most 131,072. Q2 uses deferred residual retirement
and Q4 uses the expert-major gate/up map. Both retain native fallback
when the geometry, capacity or ordinary prefill checks refuse the
route. The Q4 diagnostic can request the earlier 8K control or the
256K test range independently of the ordinary limit.

On gfx1151, `LIE_DIAG_QWEN_GDN_NARROW=1` is sampled at executor
creation only for the eligible Q2 C8 MTP profile with GDN pairing
enabled. It permits two through seven participating users on the
same two-position verification path as eight. The existing
`lie_qwen_gdn_pair_shape` predicate still requires eight users.
`lie_qwen_gdn_pair_group_shape` checks the numerical dimensions
and total positions. The provider separately checks two speculative
tokens per session, ordinary storage orientation, no steering and
no vision prefix. A mixed group uses ordinary verification for all
rows after materializing their pending updates. Pending banks belong
to sessions, so a packed row index cannot identify an update after
a user leaves. The switch leaves prefill, AR, single-user decode,
saved-state layout and the cold prompt policy unchanged.

The separate gfx1151 C1 Q4 automatic prefill profile retains its
8K cutoff at capacity 262273. At engine creation the diagnostic
`LIE_DIAG_QWEN_Q4_PREFILL_20K=1` extends eligibility through 20480
for aligned 2048-token chunks only. It requires the automatic
profile to be enabled and all original text, trunk and expert
format checks to pass. It leaves the 4096 capacity rule unchanged.
Only prefill consumes the executor setting. Saved-state identity
includes the setting because prefill arithmetic may change the state
seen by subsequent decode. The public C selector
`lie_qwen_q4_prefill_qualified_chunk` retains the qualified range.
`lie_qwen_q4_prefill_chunk_selected` accepts an explicit extension
flag. Neither selector grants admission to a provider on its own.

On the earlier guarded gfx1151 build, the independent diagnostic
`LIE_DIAG_QWEN_Q4_MTP_LATE_PREFILL=1` required the preceding 20K
extension. At engine creation it opts in only the lazy MTP target
prompt to the two late AR checks for the GDN panel and deferred HC
residual. Both require the C1 automatic Q4 profile and shared full
prompt. The late checks start at prefix 8192. Their individual
overrides, expert formats and panel requirements still apply.
The option never admits predictor replay, correction, speculative
verification or decode. It participates in saved-state identity
through the Q4 diagnostic prefix. It is off by default. The
[10K host dispatch observations](../../tools/qualification/row-backing/residency/late/profile/integrated/README.md#separate-mtp-prefill-paths-at-10k)
confirm independent GDN and HC selection at the fifth chunk for
the guarded build. They do not qualify other chunk sizes or depths.

The optional gfx1151 C1 Q8 merge uses the same eight F32 partials
and admits a one-row Q8_0 output projection of shape K6144/M2560.
The ordinary adapter selects the route through the C17 planner and
sets trunk graph key bit 49 in both the PLE prefix and suffix. The
HIP entry borrows the stream and ordinary Q8_1 packing slot. The
selected split reader produces the same partials, then the merged
and gated row is rounded to F32 inside the packer. The existing
projection immediately consumes the packed row on the same stream.
The C17 default uses the 128-token suffixes starting at 2K, 6K
and 8K on Q2 and at 2K, 4K, 6K and 8K on Q4 with the ordinary
split reader. The compact reader is qualified at the Q2 8K suffix.
The opt-in comparison switch can override that bounded policy.
Prefill, MTP, steering, vision and observed activations use
their established paths.

The diagnostic gfx1151 shared-expert pack admits an ordinary Antirez
AR C1 row with Q8_0 gate and up of K2560/M640 and Q8_0 down of
K640/M2560. It uses trunk graph key bit 50 for both capture bodies.
The stream orders the original input quantizer, the fused gate and
up producer, the borrowed second Q8_1 slot, and the original down
projection. The packer writes padded 1024-column Q8_1 exactly.
The default selects ordinary split sessions at the 128-token
suffixes starting at 2K, 4K, 6K and 8K. The separate diagnostic
profile that shares the input with the routed experts uses its
own binding.

The gfx1151 routed-expert pack covers a raw 512-expert
Q4_K gate/up triplet with MXFP4 down in ordinary AR C1. It borrows
two distinct stream-ordered Q8_1 slots. The second slot must hold
ten padded 1024-column rows (11,520 bytes). The raw MXFP4 vector
consumes those rows before the original expert epilogue. Graph
key bit 51 distinguishes the gated route. The C17 default selects
the 128-token suffixes starting at 2K, 6K and 8K with ordinary splits.
The diagnostic selector can override that position gate. The
separate Plane128 representation, other formats and execution
phases retain their existing dispatch.

The internal `LIE_DIAG_QWEN_C1_EXPERT_INPUT_SHARE=1` comparison
reuses the exact shared gate/up Q8_1 activation for native IQ2,
native Q4_K or fused Q4_K routed gate/up. The ordinary shared
gate pack must already be selected. Shared down enqueues its
read of the alternate slot before a fused routed producer can
reuse that slot. The activation and alternate are borrowed by
one forward on the same stream. The diagnostic is fixed for the
process, and the shared-gate graph key still identifies its route.

The Q2 deferred-residual path borrows the ordinary prefill
F32 residual producer and resumes in the half-expert retirement
kernel. The C17 continuation validates the read-only prior attention
row and four prior weights per token against all existing scratch
spans. The ordinary F32 injection input and output may occupy the
same span. The adapter checks the PP2048 shape and adjacent F16
projection before handing off the deferred residual. PLE and the
final layer retain the established path. Once published, a failed
retirement aborts the forward before any scratch can be reused.
The source default covers the four aligned PP2048 chunks ending
from 2K through 8K. A diagnostic override can exercise the wider
context bound independently.


### Q4 C8 dense prefill control

On the optimized gfx1151 provider with grouped F32 attention, the
engine reads `LIE_DIAG_QWEN_Q4_C8_F32_PREFILL` at construction. An
explicit `1` forces the diagnostic candidate and any other explicit
value disables it. All settings require eight configured
decode slots, 16,384 positions, 2,048 scratch rows, text only and
all 48 routed layers in Q4_K / Q4_K / MXFP4 format. The existing
SSD identity includes the Q4 diagnostic environment.

With the override absent, require the C17 row reader to have selected
and reused the existing 102,400,491,520-byte table. This is weight
storage, separate from prompt KV. The synchronous core marks each
ordinary call of a cold owner after restore classification. The mark is
private to that sequence and is cleared on return, including errors.
Withhold it during replay, checkpoint operations, steering, image
requests and whenever live, RAM or SSD state retention is enabled.
Changing the scheduler while idle takes effect on the next prompt.
FAIR, SWEEP, direct calls without this mark and asynchronous region
execution retain their previous defaults.

The C17 guard `lie_qwen_attention_q4_c8_dense_prefill` validates
the initial full dense prompt chunk and the attention geometry.
Use the existing head-group dispatch only under ordinary prompt
admission. This includes AR and eligible shared lazy MTP target
prefill. The Q4 dense control does not select later sparse chunks, partial
rows, draft or verification work, decode or last-only calls.
The switch never sets the C1 MTP mode or enables speculation.
Compare the automatic route separately from forced diagnostic runs.
The cold owner still spans the entire prompt including later chunks.

### Isolated C8 prefill diagnostics

On the same gfx1151 provider, two independent switches default off.
`LIE_DIAG_QWEN_Q2_C8_F32_PREFILL=1` selects the dense first chunk
for original IQ2_XXS / IQ2_XXS / Q2_K routed layers.
`LIE_DIAG_QWEN_C8_F32_SPARSE=1` selects sparse chunks starting at
2,048, 4,096 and 6,144 on that layout or the Q4 layout above.
Both require the synchronous cold mark even when explicitly enabled.
The provider verifies all 48 layers. The C17 planner also checks
the 2,048-row geometry, 16K capacity and sparse mask coverage.
Neither switch changes decode or requests a different scheduler.
An eligible chunk never extends the mark to the next call.

### Qualified F32 head-group prefill on gfx1151

`lie_qwen_attention_head_pair_prefill_plan` selects a grid of 12
by 2,048 workgroups with 256 lanes for a complete ordinary AR C1
prompt chunk. The qualified frontiers are successive multiples of
2,048 through 65,536 physical tokens on the original Antirez Q2/Q4
tensor layouts. Sparse chunks require enough mask words for their
physical frontier, up to 512 words. The host checks mask pitch,
context and scratch extents before the launcher borrows Q, K, V,
mask, output and the stream position. The next full chunk ends at
67,584 physical tokens and uses scalar attention.
Each workgroup uses the same K/V and mask traversal for two query
heads. F32 probabilities and partial outputs remain independent.

`lie_qwen_attention_f32_prefill_plan` accepts the same request and
selects eight workgroups per query, each processing three heads, for
the four full chunks ending at or below 8,192 physical tokens.
`lie_hip_qwen_attention_head_triple` uses that plan with the same
borrowed pointers and stream lifetime. The ordinary gfx1151 provider
selects this route by default. `LIE_DIAG_F32_HEAD_TRIPLE=0` restores
the two-head geometry for comparison.

`lie_hip_qwen_attention_head_pair` consumes the resolved plan on the
existing stream. The prefill observer records the scalar dense or
sparse class and the GPU trace identifies the paired kernel. The
ordinary provider recipe and compiled source hashes are in the build
receipt. The F32 head-pair recipe has a distinct SSD numerical identity.

`lie_qwen_attention_head_pair_compact_workspace` qualifies a sparse
full chunk with a starting position from 32,768 through 63,488. It
requires space for 512 block IDs and one count per query row. The
executor borrows 4,202,496 bytes of indexer score scratch after the
last mask selector enqueue. `lie_hip_qwen_attention_head_pair_compact`
enqueues the compactor and attention consumer on the same stream.
The following layer may reuse that scratch after the consumer.
The original bitmap supplies the causal tail and handles overflow.
The packed IDs never enter session snapshots. The same recipe
fingerprint covers the compact variant and its fallback.

## Recurrent extraction candidate contract — October 16, 2026

`lie/qwen_recurrent.h` owns fixed128-wide GDN and PLE launch sequencing,
borrowed rollback/batch layouts and host-only pointer/stride validation. A
refused plan leaves output unchanged. Inactive higher batch bits and disabled
snapshot prefixes retain original semantics; enabled prefixes require every
used snapshot slot. C17 checks index/byte extents before publishing geometry.
The current model admission remains convolution4/head dimension128/PLE kernel4.

`lie/hip_qwen_recurrent.h` borrows operands, stable device descriptor storage
and the existing ordered stream. Stack binding/plan values are consumed during
enqueue; device buffers must survive queued users and graph replay. There is
no allocation/completion wait. Batch preserves one HIP last-error query; other
calls remain enqueue-only. Output selection remains Q8 before F16 before F32.
The private C++ adapter aliases the exact batch/rollback layouts to the C17
contract; no upstream runtime type enters owned kernels. Numerical/state/graph
GPU qualification is pending at final E acceptance.


## Routed extraction candidate contract — October 16, 2026

`lie/qwen_routed.h` owns canonical GGUF format/tile eligibility, exact grids,
original fixed IQ2 geometry, scaled-pack and compact-row capacity. Operations
explicitly distinguish IQ2 paired packed/unpacked output, Q2 residual/packed
input, scaled half input with F32/F16 output, and routed half-input single/pair
projections. This is original representation selection, not requantization.
Gated F16 admits only64/128 tiles; Q4_K/Q5_K single admits16/48; IQ2 paired
admits16/48/64/128; Q2 down admits16/48/64. Refusal leaves plans unchanged.

`lie/hip_qwen_routed.h` borrows route/bounds/row views, operands and ordered
stream. Invalid descriptor pointers refuse before enqueue; valid bindings use
the original numerical templates/arguments. Compact retains two ignored-status
ordered memset submissions followed by bounds/scatter kernels. Scaled pack,
scaled F32 and scaled-half Q2 retain one last-error query; remaining calls are
enqueue-only. There is no allocation/completion wait, route sorting, extra
conversion or precision/default change. Host actual-dispatch recording and
source/link checks pass; final E GPU/numerical/model qualification is pending.


## Token/route/MTP extraction candidate contract — October 16, 2026

`lie/qwen_token_ops.h` owns original embedding/grouped-RMS/router/counts/MoE/
MTP-hidden geometry. The scalar versus vec4 MoE fallback,512/1024 router
specialization, group dimension and original injection partitions are unchanged.
Invalid zero/overflow/unsupported formats or unsafe half-vector tails refuse
before publication; refused plans remain unchanged. Supported original model
bindings retain the same launches. `lie/gpu_launch.h` names the common device-
free value layout; the old Qwen name is an ABI-identical alias. The row helper
has one C17 implementation in qwen_launch.c, independent of attention ownership.

`lie/gpu_selection.h` owns the F32/signed-I32 candidate layout and fixed original
64-part argmax and1024-item/top-64 pass plans. The top selection plan records
source/destination buffer indices, sizes and final score publication, ending in
the caller's ID buffer. It does not contain RNG, vocabulary objects or CPU
sampling. Invalid zero or out-of-signed-ID vocabularies refuse; workspace counts
are overflow-checked. The private provider aliases the C17 candidate rather than
redeclaring a runtime type. Host ABI offsets/size/alignment are compared.

Both HIP ABIs borrow operands and the existing ordered stream. All calls are
enqueue-only: no allocation, wait or HIP last-error query. Expert counts retain
one ignored-status ordered zeroing memset before the count kernel. MTP's device
row selects base versus carried hidden data during execution, preserving graph
replay; the host neither reads nor freezes it. Candidate selection retains
original NaN/zero/tie behavior and sort/reduction order. Source/host/build checks
are separate from pending final E GPU arithmetic/graph/model qualification.


### MTP vector copies and penalized verification — October 18, 2026

MTP hidden/embedding launchers select the imported Vec4 leaves when every data
pointer is 16-byte aligned and the hidden width is divisible by four. Otherwise
they retain the scalar kernels. C17 owns the two-dimensional launch geometry;
row selection remains a device read, including the alternate-hidden sentinel.
No host-side row download, allocation or additional synchronization is added.

`lie_gpu_greedy_penalty_rows` borrows sorted, unique device history records using
the existing `lie_sampling_penalty` layout. Its eight inline offsets describe at
most seven rows and must start at zero and be monotonic; nonempty histories need
a device pointer. `lie_gpu_penalty_argmax_candidate` preserves the donor FP64
value plus signed index. Its C17 plan sizes FP64 scratch, while final output
retains the existing F32 original-logit candidate layout. The HIP launcher
borrows that scratch and the stream, rejects invalid metadata before enqueue,
and performs the original partial/finish kernels without a wait or last-error
query. The caller keeps device history, logits, scratch and output alive until
stream completion. Kernel import does not switch the retained model's penalty
policy path or qualify its state/grammar behavior.

## Routed vector decoder extraction candidate contract — October 16, 2026

`lie/qwen_moe_vector.h` owns original six-format MMVQ eligibility, row groups,
split/grouped and wave64 sequence, grid/block dimensions and scratch bytes.
The canonical grouped descriptor is72 bytes/alignment4, containing expert,
anchor, eight token rows and eight unsigned slot masks. Original limits remain:
Q4 gated up to64 rows, other admitted gated formats up to8, and32 gated slots.
Non-gated Q5_1/Q8 short-down row grouping and all per-format wave counts retain
the original predicates. Signed legacy dimensions/stride products and byte
extents are checked before publishing a plan; refusal leaves output unchanged.
Device IDs and exact operand extents remain the admitted caller contract.

`lie/hip_qwen_moe_vector.h` accepts borrowed original Q8_1 packed input, weights,
ID/slot maps, group scratch, output and ordered stream. It performs no allocation,
quantization, wait or last-error query. The adapter retains those original query
boundaries and temporary pool lifetime. Fixed Q2 down preserves logical640,
physical768, padded1024 and ten input planes. Wave64 remains a separately
compiled numerical module with32-lane dot reductions. Negative IDs, repeated
slots, nonfinite treatment, half scale products and original ordered sums remain
in exact-source bodies. No upstream tensor/backend/context type enters owned
numerical source. Source/host/compiler/link checks pass; final E GPU arithmetic,
graph, original-model and performance acceptance remains pending.

## Expert route preparation candidate contract — October 16, 2026

`lie/qwen_route.h` owns ten route-map fields as one per-executor C17 state.
It preserves16/48 down tiles, appended64/128 maps, IQ2 wide-before-tail spans,
the original cost comparison and strict tie rule. The caller supplies already
read-back counts and its existing host map reservation; no device observation,
allocation, new wait or kernel is introduced. Map preparation validates extents
before publication; refusal leaves the supplied map/state/count unchanged.
Expert/tile indices retain their original16-bit encoding. Current admitted
model shapes stay within those bounds; invalid external metadata cannot wrap
an index or capacity. An entirely empty nonmixed map retains max_rows1 and no
upload; mixed maps retain the original total-count requirement.

`lie_qwen_route_limits` is a by-value max-row/column pair carried explicitly
through all seven private typed MMQ wrappers. No process-global hint or setter
remains in that selected adapter. The original MMQ implementation still applies
the same limits to its grid and column request; kernels, allocation sequence,
quantization, reductions and error-query boundaries are unchanged. Host tests
compile the actual typed wrappers against a recorder and the original map
functions against recorded HIP boundaries. These checks do not establish GPU
numerical, graph or original-model qualification.

## Shared quantized-matrix policy candidate — October 16, 2026

`lie/quantized_matrix.h` provides device-free C17 MMQ LDS footprints, tile-width
selection and tiled/stream-K launch geometry. Device capabilities and compiled
WMMA row/column-wave constants are explicit values supplied by the backend;
they do not add a tuning interface. Encoded storage IDs retain the pinned GGUF
values. The21 footprint cases are representation metadata, not admission or
compiled support for21 model formats.

Qwen preserves the original usable-width predicate, caller-request fallback,
smallest-width strict tile-count improvement and early stop at one tile.
The exact DP4A/MMA footprint and warp-aligned144-byte activation blocks select
the same LDS bytes. Grid plans retain the separate logical column bound and
routed grid bound, row-tail flag, channel/sample ratios, stream-K units and
optional fixup bytes/grid. The original signed kbc extent is checked before
publication. Refusal leaves output unchanged; no HIP call, allocation or wait
occurs in the policy. Qwen wrappers retain their original kernel/template/
operand sequence and temporary pool scope. GLM consumes the same LDS calculator
for its existing matrix/head templates and keeps its current dispatch policy.

CPU original-policy comparisons and sanitized checks establish metadata
preservation. Final E original/owned arithmetic, changed-input graph replay,
real model feature and unchanged historical throughput acceptance remain open.

## Shared HIP matrix-fragment candidate — October 16, 2026

`kernels/hip/matrix_fragments.hpp` supplies the single original WMMA/MFMA
fragment representation and operations to Qwen and GLM MMQ. These C++20
device-only types remain internal numerical implementation; the model/core
contracts stay C17. Original data-layout IDs0/10/20/30/40, coordinates,
alignment, loads, transposes, conversions and MMA instructions are retained.
The original physical-warp/copy helpers and unsupported-device diagnostic
also reside in that owned namespace.35 temporary macro definitions are restored
after inclusion, preserving the caller's compilation context.

Private aliases bind existing numerical templates to those canonical types.
The arithmetic-free FP4 stub accepts a generic compile-time tag instead of an
upstream model enum; this adds no FP4 support. The sole unused WMMA lane
parameter is annotated without changing its body or suppressing diagnostics.
A compiler-only witness compares45 original/owned fragment size/alignment
pairs and instantiates both integer MMA paths. Standalone strict compilation
checks macro restoration. Source/compile checks do not establish execution,
numerical parity, GPU fault handling or performance.

## Shared quantized numerical support — October 16, 2026

The private C++20/HIP numerical layer shares encoded layouts/codebooks,
packed-word dots, MMQ activation quantization, reductions/scalar helpers and
compiled format traits. Upstream model/context objects do not enter these
owned headers or the C17 contracts. Private aliases retain the existing
numerical callers. Layout-only users include `quantized_formats.hpp`; codebook
users include `quantized_codebooks.hpp`. The27 declarations and11 tables
retain their original representation/bytes; this is not format admission.
`mmq_quantizer.hpp` retains the144-byte activation block, four-byte alignment
and16-byte values offset, including D4, DS4 and D2S6 union representations.
The original quantizer loads, padding, IDs, wave reductions and rounding remain.

`lie/quantized_geometry.h` provides the23 compiled trait geometries as a C17
value contract: storage ID, values per block, decoded ratio and packed words.
F16 uses words0; its private C++ trait retains the original absence of `qi`.
Geometry availability does not alter tensor-role, format, phase or shape
admission. `lie/fast_division.h` provides an inline host metadata operation over
three uint32 fields: multiplier, shift and divisor. Zero or oversized divisors
and null output refuse without changing output. The original calculation is
retained, including shift32 for large divisors. This does not qualify device
division across the full uint32 domain; kernel callers keep their original
admission. HIP uint3 construction stays inside the adapter. No allocation,
GPU call, wait, global mutable state, serialized state or metric is introduced.

Common HIP helpers preserve original arithmetic, reductions, half products and
barriers. The half2 block-max overload is forward-declared before its policy,
fixing a pre-existing C++ lookup failure without changing the reduction body.
Architecture definitions share one include body; each owner preserves/restores
its macro scope. Original-source/compiler comparisons and focused C17/C++
metadata/sanitizer checks establish only their recorded scope. Final E GPU
arithmetic, graph, model-feature, fault/lifetime and performance gates remain.


The private `quantized_dot.hpp` module owns22 encoded-format dot wrappers and
the Q4 expert fragment. Existing Qwen and GLM callers import the same symbols
and canonical encoded types; Qwen's vector/MoE ports reuse them as well. The
21 common wrappers and fragment retain exact original source bodies. IQ2_XXS
keeps separate `iq2_base` and `iq2_ordered` namespaces: the base fractional
eighths expression is preserved, while the ordered path retains Q8/8 followed
by its explicit weight-scale rounding boundary. The GLM option selects that
same distinction; no new public switch, tensor admission or default changes.
Original signed-byte subtraction and byte inequality helpers are retained.
All22 private geometry/iteration macro states are restored after inclusion.
These are numerical implementation contracts, not new public runtime ABI.

The extracted module contains no model/context/allocator or launch policy.
Its aliases leave mask/tail/split behavior and caller geometry unchanged.
Source hashes, inverse overlays, original compiler signatures/constants/layout
and no-launch device object compilation are preparation checks only. Final E
GPU numerical, graph, model-feature and performance qualification is pending.


## Shared MMQ numerical templates — October 16, 2026

`mmq_matrix.hpp` owns the common tiled/stream-K body, format loaders, integer
and matrix-fragment dots, write-back and fixup. Its storage tags are scalar
uint32 metadata bound to the original compiled geometries. Private names used
by the retained template text are local aliases, not upstream runtime enums,
contexts or allocators. Existing external C enqueue signatures are unchanged.
The module preserves source formats, weights, masks, tails, shared-memory
layout, tile order, split/fixup behavior, barriers and numerical expressions.

The shared definition retains the previously selected GLM Q4_K half-output
parameter. Its default remains false; ordinary Qwen callers keep float output.
The original explicit GLM specialization and its caller restrictions remain.
This refactoring admits no additional half-output or stream-K combinations.
A signed/unsigned loop-bound warning is resolved only by casting sizeof(int)
to its representable int constant; the original byte-loop iterations and body
are unchanged. The private gfx1151 sign-helper import uses the original device
condition. The Qwen MMQ HIP target now uses C++20, matching the owned numerical
contract and GLM; original floating-point flags remain unchanged.

Five original host compatibility helpers and the Qwen host/pool tail remain
transitional outside the numerical owner. Their presence does not close C17
context/model/session/root ownership or checked retirement. No serialized state,
public metrics, reactive lifecycle or model selection changes in this slice.
Original/compiler/source comparisons and no-launch device objects are
preparation only; final E numerical/graph/model/fault/performance gates remain.


## Explicit GPU scratch owner — October 16, 2026

`lie/gpu_scratch.h` ABI1 owns arena and LIFO loan metadata in C17. One root
binds a creator thread, device and borrowed stream; no process-global context
registry remains in the selected Qwen adapter. Open copies operations/options
and allocates host metadata only. Device addresses are opaque, never host
payloads. HIP glue supplies select/drain/allocate/release callbacks without
model, route, precision or scheduling decisions.

Allocation preserves 256-byte alignment, an initial 256-MiB arena and power-of-two
growth only when no loans remain. Backend order remains device selection,
drain on growth, release of the old arena, then allocation of the new one.
Metadata allocation happens before backend mutation. Release validates the
top loan and changes CPU metadata only; it is not GPU completion. Bind rejects
another device/stream; all calls reject another owner thread and callback
reentry. Public output destinations change only on successful calls.

Close starts retirement and refuses live loans. Release/inspect/retry-close
remain valid while new work is refused. Drain or backend release failure keeps
the root and its resource for retry. Callers must retire graphs and future
consumers before close; queued work is drained before arena release. Final
model/session/graph root integration remains separate unfinished E work.

Ten stateful private Qwen enqueue symbols are renamed `lie_qwen_mmq_*` and take
the explicit root first; old C symbol signatures are not silently changed.
Stateless quantization, bytes, prequantized vector and ID-map entries retain
their signatures. The tiny C++ pool/context view borrows the C root only.
GLM keeps its existing fixed C17 workspaces; its generated numerical common
header only loses unused owning context declarations. No serialized state,
public metrics, dispatch default or numerical expression changes.

The transitional Executor destructor aborts visibly on scratch-close failure;
that is not recoverable checked model-root retirement. Its existing matrix
`release_legacy` debt also remains. CPU allocation/source/sanitizer checks do
not qualify GPU arithmetic, graph lifetimes, model quality or throughput.


## Owned graph execution and retirement — October 16, 2026

`lie/gpu_graphs.h` ABI1 owns shape warmup, executable/captured graph handles,
lookup, capture state and retirement in C17. One creator-thread root borrows
its device/stream and synchronous backend operations. It is model-neutral;
Qwen binds the original HIP operations. GLM keeps its existing C17 session
workspaces and does not acquire an unqualified graph-capture implementation.

The original successful sequence is preserved: the first shape runs eagerly,
including a graph-disabled call; a later enabled call uses begin/body/end/
instantiate/captured-graph-destroy/launch. Replay skips the body. The optional
stream synchronization stays at the original Run boundary. No device-wide
barrier, alternate stream or instantiation flag is introduced. Lookup uses
owned hashed metadata, reserved before any body/capture mutation.

Callbacks retain every partial handle. An ambiguous end keeps both the handle
and capture state until a checked status/retry proves retirement. The HIP
bridge queries capture state only on failures/retirement retries. Failed
body/backend/destruction prevents new runs and presence lookups; inspect,
invalidation and close still permit cleanup. Close drains queued users and
retains failed resources and the root for retry. Callbacks cannot throw or
reenter; the C++ body bridge catches exceptions and completes capture cleanup.

Selective rollback invalidation preserves the original key predicate and warm
shape metadata, then permits the unchanged row-release body. It refuses row
release if graph retirement fails. Vision descriptor identity invalidation
uses the original completed DeviceInput transfer/drain, propagates failures
and retains handles; it does not implement Vision Prepare or numerical vision
qualification. Steering uses the same original stream drain before invalidation.

`host_allocator.h` centralizes the identical metadata-hook layout for matrix,
scratch and graph owners. Existing matrix/scratch aliases, option ABI values,
field sizes and calling representations remain. No serialized model/session
state, HTTP feature, sampler/RNG or public metrics changes are made here.
Final recoverable model/session/allocation/vision root close remains open;
transitional destructor fail-fast does not satisfy that contract. CPU event,
layout, failure and sanitizer oracles are not GPU or performance evidence.

## C17 allocation and execution-resource contracts — October 16, 2026

`lie/gpu_resources.h` ABI1 owns registration, admission and checked retirement
of device storage, pinned storage, streams and events. Callbacks receive narrow
resource kinds and LIE flags; HIP translates them to its unchanged default or
mapped/disable-timing flags. C17 never dereferences device addresses. The small
C++ typed bridge borrows this owner and publishes pointers only on success.

Metadata and optional byte budgets are admitted before backend allocation.
Unbounded zero budgets preserve the existing policy. Typed arrays retain
`max(1,count)*element_bytes` with checked overflow, then the original zero.
Returned partial allocations and failed-zero storage stay registered; failed
public outputs and byte counts remain untouched. Any refused allocation counts
as a failed creation request; a backend fault additionally refuses new
allocation/zero operations. Inspect, release and close still allow recovery.

Explicit release order preserves the caller's FIFO ordering within each group.
Checked close freezes admission, drains queued users and drops only resources
successfully released. Failed drain/free retains the exact root/address for
retry. Asynchronous zero is bound to the owner's queue, including the default
queue; synchronous initialization retains its original API. A release without
drain requires the caller to have retired all consumers first.

`gpu_execution_resources.h` composes checked allocation, matrix and scratch
close: validate creator ownership, freeze/drain allocations, close the numerical
children, then allocations/events/stream. Graphs, other queues and row readers
retire before this call. Actual Qwen Executor/Session/batch/resident-weight
consumers use these contracts. GLM retains its existing C17 session workspaces
and numerical profile. Final model/session roots, upload staging and vision
allocation ownership remain incomplete; transitional destructors still abort
visibly on unrecoverable close. This is not final GPU fault qualification.

## C17 vision input and integer layout — October 16, 2026

`qwen_vision_layout.h` defines the canonical three-uint32 image grid and owns
admitted validation, physical-axis placement, prefix length/delta and retained
grid count. Its C++ alias preserves the previous field layout/defaults/equality.
The selected adapter's methods call these C17 operations. Prefix keeps a full
grid once its offset precedes the requested frontier; it does not trim grid
dimensions. Refusal leaves outputs unchanged. These are integer position
metadata, not CPU model or image-encoder execution.

`qwen_vision_input.h` ABI1 owns descriptor/position device storage, capacity and
host sources of asynchronous transfers. Open transfers an existing resource
owner only on success and issues no backend call. Each root binds one creator
and borrowed queue. Position staging and the host descriptor stay owned after
failed/partial copies or failed completion; only successful retirement proves
their sources can be released. New work is refused after backend failure.

Retire drains pending host-source users and checks device-resource close.
Failed retirement retains remaining resources and metadata. Successful retire
keeps an inspectable tombstone that refuses mutation; final close drops only
that metadata. Session graph retirement precedes input storage retirement, and
executor storage/stream outlives both. A closing root exposes no new descriptor
view. The HIP bridge uses the same host-to-device copies and stream completion
API as the original caller, with no alternate stream or device-wide barrier.

Vision Encoder/Embedding, BLAS plans, preprocessing/Prepare delegation and final
model/session roots remain transitional. The adapter still projects committed
layout metadata for the existing codec. No vision GPU/model/fault qualification
or performance improvement follows from these CPU/compiler checks.

## C17 vision matrix policy and numerical plans — October 16, 2026

`qwen_vision_matrix.h` owns the selected vision BF16 projection policy and
strided QK/PV shape binding in C17. Vision variant IDs start at0x5601 and cannot
be confused with the text-matrix variants. Cached Lt plans use the existing
C17 matrix-runtime owner; BLAS fallback and strided attention remain uncached.
Canonical input storage isBF16(30), output/computeF32, with alpha1/beta0.

The preferred candidate rank remains the original vision rule: for rows>=256,
rank4 except the original tall branch(rank5); below256, the original128-row
threshold/tall rule selects rank5 or the last result. If that rank is missing
or unusable, select the first usable result in original order. At most16
candidates and workspace0 are reached. Algorithm indices are opaque signed
metadata; negative indices are not rejected. A shape without a usable Lt plan
or a failed Lt matmul retains the original BLAS fallback. Metadata/admission,
invalid binding and failed resource retirement do not become silent fallback.

QK/PV retain the original transposes,16 heads,72 dimensions, leading dimensions
and strides. Empty or oversized tiles refuse before SDK execution. The HIP
bridge owns only Lt vendor resources constructed in C17-managed raw storage;
the existing encoder BLAS handle/queue are borrowed until checked matrix close.
Partial descriptor/preference/handle closes retain exact handles. Queue users
retire before close. Encoder allocation/BLAS/stream use the C17 resource owner. Final parent-root
retirement remains transitional; a destructor abort is not completed recovery.

The selected caller had empty database/default workspace options and explicitly
ignored environment tuning. Those unreached machinery paths are not imported.
Optional compatibility telemetry preserves its existing values and hit identity;
names are borrowed during the callback, with enabled trace-time metadata lookups
rather than C++ string ownership in cached numerical plans. Default execution
adds no observer. CPU fake-SDK selection/lifetime tests do not qualify actual
library numerical results, GPU failures or performance.


## C17 vision launch geometry and borrowed HIP leaves — October 16, 2026

`qwen_vision_launch.h` owns integer flat/norm grids and Softmax specialization
selection. Flat launches preserve256 threads; norm launches preserve one block
per row; Softmax preserves16 heads per tile row and Values4/8/16/32 at lengths
up to1024/2048/4096/8192, then Values0 streaming. Zero/unsigned-overflow inputs
refuse without changing the output plan. Existing bounded RGB patch geometry
remains even in both dimensions with at most65536 patches.

`hip_qwen_vision_kernels.h` borrows device spans and stream through nine C ABI
enqueue leaves. BF16 spans use opaque pointers at the C boundary and the
original HIP BF16 type inside kernels. Callers retain all extents and resource
lifetimes until completion. A true return means binding accepted and enqueued;
it does not mean queue completion or successful device execution. A null stream
retains HIP default-stream meaning. Leaves do not allocate, drain, query the
last error or execute a CPU numerical fallback. Encoder's existing final error
query and C17 resource completion remain the completion boundary.

Original Round and nine GPU kernel bodies live under `kernels/hip/qwen_vision`.
They compile beside the original encoder under the same O2 options, not under
the text target's O3/fast-math options. The C++ error projection owns no policy
or storage. CPU enqueue fixtures shadow only GPU definitions and record actual
leaf arguments; they are not numerical or vision-quality evidence. Final
original-model/GPU qualification remains an E acceptance gate.


## Shared C17 ordered provider retirement — October 16, 2026

`release_plan.h` is an embedded, zero-initialized creator-thread owner with
immutable lifetime-long callbacks and context. Init allocates nothing. Run
freezes retirement, advances only after a successful callback and returns at
the first failure. The exact failed step remains pending; successful steps do
not repeat on explicit owner-side close. Complete plans are idempotent. The
first status/error stay recorded after eventual successful cleanup. Wrong-owner
and callback reentry refuse before executing another step. Callbacks must not
throw or destroy their containing plan, and must retain failed child handles.
This is cleanup progress, never inference retry or recovery of poisoned state.

Qwen's published model/session closes use this plan before C++ destruction.
Closing a model handle while sequence/prompt handles remain still drops only
that handle; the last external Runtime handle performs checked model close.
Preparation failure retains sequence. DeviceInput closes descriptor storage
and each independent embedding after graphs retire, before ordinary session
allocations. The retained handle is closing and cannot resume inference.
The selected LIE construction hooks also publish partial Qwen model/session
handles before GPU creation. Failed admission can return a non-null failed
handle: callers must close it, even when the operation returned failure.
Legacy convenience constructors remain transitional; full C17 model/reader
ownership is still open.

The internal `lie_qwen_model_construct` contract now orders selected optimized
Qwen model construction. A synchronous creator-thread callback receives one
stage at a time and must not throw across C17. C17 stops on the first non-OK
status and reports that stage. The caller keeps the published partial model
for checked close and may rethrow a captured provider exception after C17
returns. This changes neither the external model ABI nor numerical dispatch.

GLM GPU close uses drain, buffer/registration, optional BLAS and stream stages.
Failed release keeps the exact buffer node/handle linked; a failed drain frees
nothing. Partial GPU open can return an owner even with failure. Session-open
cleanup failure returns a retained partial session; executor-create failure
can likewise return a retained sequence. Callers must inspect/close non-null
outputs even when admission failed, preserving the borrowed model. Close keeps
payloads, model references and host buffers until all GPU and caller-stack
retirement succeeds. The common C17 worker already handles these outputs.
No automatic model replay, error clearing or new numerical dispatch is added.
CPU recording fixtures and sanitizer passes do not qualify actual GPU faults.

`lie/weight_upload.h` is an internal C17 upload-owner contract, not a new
executor ABI version. Region descriptors are borrowed only during open and
duplicated by the owner. Open can return a partial owner on failure. Allocation,
finish, enqueue and close are creator-bound; reader threads invoke only their
borrowed SDK copy/drain callbacks. Callback context and device destinations
must outlive checked close. Callbacks must not throw or reenter the owner.
Close joins readers before draining uncertain transfers and releasing stream,
pinned storage, descriptor and synchronization resources. It stops at the
first retirement failure and retains the exact owner; explicit retry never
replays a read or device copy. A failed work operation and a failed retirement
are distinct. Normal completed transfers require no additional SDK drain.

`lie_row_reader_close` and `lie_row_stage_close` add checked retirement without
changing row option/ticket layouts or executor ABI. These calls require exclusive
access, preserving the existing cross-thread destroy contract. Reader close
cancels queued work and joins issued reads before storage release. Failed join,
FD close or synchronization destruction retains the reader; retry skips completed
joins and releases. On Linux a failed close must not retry the numeric FD, which
may already refer to an unrelated resource. A failed create can return a partial
reader if its cleanup failed; the caller must check/close non-null output.
Stage close retains its slots on cancellation/wait protocol refusal. Recorded
IO/CANCELLED completion releases its borrow normally; retirement never rereads a
row. Selected Qwen construction retains the n-gram parent, and model close closes
it after Executor retires PLE consumers. Legacy void destroys and convenience
Open cannot return a retained root and therefore fail fast on retirement error.
Final C17 mapped-model/session ownership and hardware fault qualification remain
open; CPU temporary-file tests are not original-weight inference.

The R286 private asynchronous batch does not change that public ABI. With
`LIE_ROW_ASYNC_BATCH_DIAGNOSTIC=1` only, each reader may own an eight-entry
io_uring and encoded-byte buffers. Completion order does not define output
order. The kernel never borrows caller-owned float output. Infrastructure
failure poisons the ring; checked close must finish or synchronously cancel
issued operations before freeing kernel-visible storage or the backing FD.
Failed retirement retains the owner for an explicit retry. Mapped ring and
encoded-buffer bytes count against reader ownership; kernel metadata/stacks
are separately excluded from that accounting. The private describe contract
reports selection and batch/failure counts without changing public metrics.
The candidate is CPU-qualified and privately linked to both model clients;
actual model selection and performance remain open.

`lie/file_mapping.h` owns a read-only descriptor and optional MAP_PRIVATE view
for both model compositions. It preserves caller open flags, duplicates with
F_DUPFD_CLOEXEC, and applies sequential advice only when explicitly requested.
It performs no payload read, prefault, conversion or model checksum. Mutations
and close require exclusive access, preserving cross-thread compatibility;
borrowed immutable views must stop before retirement begins. A failed unmap
keeps its address/FD; a failed Linux close relinquishes its numeric FD once.
Retry never reopens/remaps. View access is refused once close begins.

Selected Qwen single/split factories publish their reader tree before mapping
or throwing descriptor construction; model close retires these readers after
all GPU/PLE consumers. Its C++ metadata/parser wrapper remains transitional.
GLM model admission retains its temporary catalog in the model. Checked model/
session close propagates catalog/payload failure before destroying host parents;
failed model close uses the existing failed latch to refuse new inference.
C17 catalog/payload open performs one checked cleanup on refusal: normal failure
keeps the previous NULL-output behavior. If cleanup blocks, it returns the
partial output and preserves both errors. Callers must close any non-null failed
output. Legacy void destroys/convenience/move operations are fail-fast wrappers;
they are not the selected retained-construction contract. No executor ABI,
metadata/tensor layout, numerical identity or GPU dispatch option changes.


`lie/gguf_metadata.h` owns decoded Qwen-compatible GGUF metadata in C17.
Strings borrow immutable source bytes; arrays and lookup descriptors belong to
an opaque store. Parse can return a partial owner on failure; every non-null
output must be closed. Close frees descriptors without dereferencing the input.
Queries return borrowed immutable values; no concurrent close/query is allowed.
The private Qwen wrapper keeps the file/shard source alive for all consumers.
Split parents borrow their owned first shard's store, including across moves.
Numeric spans are private adapter projections, not new executor ABI types.

The normalized kinds preserve the selected reader's v2/v3 rules, bounds,
scalar/array conversions and legacy skipped small-integer arrays. The existing
GLM encoded-value catalog API is unchanged; `lie_gguf_string` has the same layout
and now has a shared declaration. Tensor descriptors/geometry and execution
precision/dispatch remain unchanged. Full tensor/model/session ownership and
final GPU qualification are still pending.


`lie/gguf_tensor_store.h` owns parsed tensor records, inline rank1..8 dimensions
and exact-length name lookup in C17. It borrows names/payloads from immutable
mapped sources. Parsing receives the metadata prefix's reserved descriptor
budget, retains partial construction on failure, and exposes records only after
successful construction. Close frees storage without reading borrowed sources.
Split assembly reserves once and appends records in shard order; duplicate
names retain a failed destination for checked parent retirement. Source mappings
must outlive all record consumers. No payload data is read/copied/converted.

The private C++ reader now returns optional value projections and a non-owning
forward range. These types are not public executor ABI. Their dimensions borrow
C17 records; moves preserve the backing allocations. Shared C17 encoded block
geometry keeps the existing GLM API/table, while Qwen retains its original
storage-format acceptance subset and allows the same overlapping tensor extents.
Numerical execution, kernel launch/selection and public model/session ABI are
unchanged. The C++ reader root and split/file orchestration remain transitional.


`lie/gguf_reader.h` owns the complete mapped/borrowed GGUF source root and split
shard tree in C17. Both factories publish before acquisition and preserve any
partial output for checked close. Memory admission parses one image and does
not interpret split metadata as permission to open files. File admission uses
the original O_RDONLY mapping/sequential advice, bounded split count, metadata
identity/version/architecture checks, source order and filename decimal widths.
The filename grammar is a C17 port, independently compared with the selected
C++ regex/native path formatter. Numeric filename fields supply widths, not IDs.

Successful views borrow the retained root. Mutations and close require exclusive
access and refuse reentry. Retirement closes children, then mappings, then host
parents. Failure keeps *owner and all remaining resources, denies new views and
resumes without reopening/remapping. The legacy private C++ convenience/destroy/
move wrappers remain fail-fast on retirement failure; selected retained model
construction uses the checked path. Public model/session ABI is unchanged.

Owned-byte queries count actual root/tree/region/metadata/tensor/mapper host
storage, including partial construction and partial retirement. Mapped/borrowed
payload bytes, allocator overhead and OS page tables are excluded. Query outside
mutation. Metadata partial index/entry allocations are counted individually;
shared unsigned scalar projections preserve prior conversions and leave output
untouched on refusal. No kernel, dtype, execution algorithm or GPU dispatch change.

### Original Qwen GGUF configuration and catalogue

`qwen_gguf_config.h` and `qwen_gguf_catalog.h` are internal C17 loader contracts.
Configuration parsing preserves the selected original 41 fields, metadata
defaults/guards and MTP compatibility rules. Failed parsing leaves the caller's
configuration unchanged. The catalogue owns host descriptors only; tensor data
and names borrow a ready GGUF reader. That reader must outlive all view use.
No tensor payload is decoded or copied by binding.

Bind requires an empty output handle. After root allocation, even failed
construction publishes a closable partial handle. Partial catalogues expose no
info/layer views. Close frees host bookkeeping without inspecting mappings and
nulls the handle. Allocation failure before root creation leaves it null.
Owned bytes exclude borrowed payloads. Mutations require exclusive access.

The private C++ bridge is move-only and transfers its borrowed range with its
opaque catalogue owner. Tensor/layer projection remains transitional C++;
its cost is unmeasured and final layer-forward takeover remains open. The
cold loader grows context only after predictor compatibility/binding, as before.
This does not change public model/session ABI or qualify hardware inference.

### GLM GPU buffer registry

The private C17 `gpu_buffer_registry.h` owns host buffer descriptors and the
linked registry of device allocations, registered mappings and borrowed views.
Descriptor fields and order match the previous numerical leaf layout. New
pending descriptors remain caller-owned until link/discard; publication uses
the original LIFO order. Borrowed views never own device allocations. Recorded
addresses and byte counts retain the original format and SDK binding semantics.

The registry invokes one existing HIP release leaf per node and unlinks/frees
only after success. A failed node and the remaining suffix stay retained;
successful nodes are never released twice. Parent release still drains first,
closes buffers before BLAS/stream and preserves creator-thread/poison checks.
No payload access, extra device synchronization, SDK allocation or kernel call
occurs in the C17 module. Caller serialization and nonreentrant callbacks are
required. Owned bytes count linked descriptors only, excluding pending nodes,
payloads and the embedded registry body. Public model/session ABI is unchanged.

### Qwen session host storage

`session_storage.h` owns the persistent token, F32 logit and MTP-verification
buffers plus validity/frontier/stat metadata. Initialized native buffer records
are move-only and caller-serialized. Buffer count/capacity/allocation metadata
is mutated through C17 operations;
live values may be written by admitted callers. Growth/resize/append preserve the
selected GNU vector count/capacity policy and zero-initialize newly live values.
Clear and shrink retain capacity. Allocation refusal leaves the record and live
contents unchanged. Live self-source ranges are rebased across growth.

Same-type move frees the old destination, transfers its allocation without a
copy and empties the source. The restore temporaries still allocate/copy before
device-state mutation and move at the original publication point. Host close
releases verification, logits and tokens in their previous order. Owned-byte
queries count actual capacities only, excluding owner/view bodies and allocator
overhead. Retirement requires that every borrower has finished.

The complete Qwen host root is nonmovable because its private C++ views borrow
buffer records. The views/lifetime guard contain no second allocation policy.
The private statistics alias preserves default zero fields. Session control,
device state, image attachments and controller policy remain transitional;
moving their fields into C17 is not a claim that orchestration has been ported.
Public C ABI, snapshot format/version, numerical dispatch and state publication
order are unchanged. No GPU or performance qualification follows from this port.

The reduced proposal-head candidate adds an optional opaque C17 vocabulary
child to this internal host layout; dependent provider and product objects
must be rebuilt together. `qwen_mtp_vocab.h` owns bounded prefix/special/rare
ID selection, first-use ordering and the miss-window fallback. Its device
plan admits original Q8_0 rows without requantization. Host release retires
this child before the existing verification/logit/token buffers. Host-owned
bytes include the child's actual allocated body, table and bitset payload.
This is not a public engine ABI or serialized snapshot-layout change.

The C17 vocabulary child also owns a runtime-only pending-head tag: map epoch,
row count and subset mode. The numerical bridge may reuse a completed head only
after separately checking the pending parent and predictor position. It clears
the tag before replacing predictor work and publishes it only after a successful
head projection. Empty catch-up does not publish a fresh tag. Row-map growth,
mode changes and successful reset/restore force a new projection. The tokenizer
special-token predicate is supplied by the shared C17 tokenizer callback;
selected C17 models do not require a second native C++ tokenizer.

The internal host root also has an optional C17 prompt-lookup child. Close
retires it before the vocabulary and buffers; byte accounting includes its
complete fixed reservation. Sync resets request-local eligibility/resume even
when all physical tokens are reused, while retaining the committed index.
Reset clears the index only after its device reset succeeds. The current
provider has not yet allocated or selected this child. All dependent C17 and
provider C++ objects must be rebuilt together after this internal layout change;
do not link a prior provider archive into a newly built host root.

Lookup-aware snapshot entry points encode native-layout v15: the unchanged
120-byte v14 header followed by the two u32 fields (resume, request start),
then the existing image identity, token IDs, logits and executor payload.
Legacy entry points still emit/accept only v14, with byte parity tested.
Lookup-aware entry points accept only v15 and reject out-of-range fields
before publication. Restore rebuilds the index lazily and preserves both
fields; a lookup-enabled host refuses the legacy restore commit. This host
format is not yet selected by the provider or qualified on a GPU snapshot.

The optional lookup cycle adds explicit prepare leaves for sampler facts,
copy append, catch-up without a head, refreshed draft binding and final width
projection. The original no-lookup entry point does not invoke these leaves.
Its borrowed pending chain is disjoint from immutable committed history.
Successful append leaves add exactly one selected ID; failures preserve the
pending partial state for normal invalidation. Sampled copied proposals have
q(token)=1 and introduce no proposal draw or draft-sampler Accept operation.
The existing full-target verifier still owns acceptance and residual sampling.

Finish/commit metadata appends copied source/count, and internal session
statistics append copied/target-accepted copy counts. Source bounds
and exact copied IDs are checked before host mutation. Copy rejection does
not count as a neural failure; stop does not classify remaining rows as failed.
History/result/correction publication precedes feedback and rewind as before.
These internal layout extensions require rebuilding all dependent objects;
no public result layout or selected numerical path changes automatically.

### Qwen Reset/Sync/Evaluate control

`qwen_session_control.h` owns validation, common-prefix/restart choice, feed
chunking, catch-up-before-forward order and token/validity publication for these
operations. Immutable execution facts and selected nonthrowing leaves borrow
the current model/session. Reset still performs device reset, host history
clear/hidden-base reset, controller reset and rewind in that order; logits,
verification, draft token and statistics are preserved. No kernel/wait/retry
is added by the C17 controller. Callers serialize and retain all borrowers.

Forward failure retains its exact partial device state and leaves the session
invalid. Host append refusal happens after forward/hidden-base update, so the
operation returns `LIE_BACKEND_FAILED`, not a pre-mutation resource refusal.
The optional result reports the storage status. The private C++ binding
captures leaf exceptions and rethrows their original identity only after C
returns; storage refusal also preserves the original exception projection.
Full leaf messages are retained without a fixed-buffer round trip. Existing
public C ABI and successful/failed state publication behavior are unchanged.

Decode/batch, outer model/session lifecycle and controller/image/snapshot
objects remain transitional. CPU recording-leaf oracles are not GPU/model,
cancellation/graph or performance qualification.


`gpu_penalty_batch.h` is an internal zero-initialized C17 workspace/borrowed-leaf
contract, not a new public core ABI or snapshot format. Existing sampling policy
and candidate layouts are unchanged; the added verification-eligibility function
permits only supported deterministic penalties. No provider types enter this
contract. Device/host registrations belong to the existing creator-thread GPU
resource root, with checked queue drain and retained failure diagnostics.

### Experimental Qwen SSM output-tile boundary — October19

`lie_qwen_f16_ssm_variant_plan_make` owns the diagnostic prefill SSM shape
admission in C17. It preserves the existing planner's invalid-input/output
contract, and adds a separate128-feature output tile for the existing
M16384/K2560/n>=1024 SSM operation. The original planner and public entry retain
their original route. `lie_hip_qwen_f16_ssm_variant` borrows the same device
pointers and stream and enqueues the selected projection plus the unchanged
history-boundary kernel. It adds no allocation or synchronization. The
candidate keeps36,864 bytes of transpose storage even though its smaller
compute panels need less. New enum values are appended; no existing value or
POD layout changes. Both bench and server use the same numerical object and
C17 planner. Diagnostic selection is not default admission or a speed claim.

### Experimental Qwen AR Q8 row-wave geometry — October19

`lie_qwen_vector_row_waves_plan_make` takes the existing typed dense request
and admits only semantic non-prefill, original Q8_0, rows1, K2560,
M16384/13312, waves4/8. Unsupported requests leave output unchanged, allowing
an explicit original-route fallback. `LIE_QWEN_VECTOR_ROW_WAVES` is appended;
existing enum values and plan layout are unchanged. This is a diagnostic plan,
not a performance-admitted default.

`lie_hip_qwen_q8_vector_row_waves` borrows original encoded Q8_0 weights,
Q8_1 input, F32 output and stream. It returns-1 for null/misaligned spans or
an inadmissible request without enqueue;0 means successful enqueue, and-3
reports HIP enqueue failure. It neither quantizes nor allocates nor drains.
Each wave still owns one row and the retained native dot/FMA/reduction order.
The wrapper is shared by both clients at the phase-aware Q8Input dense call.
Its opt-in diagnostic environment is absent by default. Normal/sanitizer
host contracts and the exact-product full-output GPU gate pass; actual-model
selection and performance remain separately reported in the
[experiment](../../evidence/q2-ar-prefill-recovery-20261019/r7-ar-q8-row-waves/REPORT.md).

### Experimental Qwen AR encoded-load lookahead — October19

`lie_qwen_vector_lookahead_plan_make` shares the explicit one-row semantic AR
Q8_0/K2560/M16384-or13312 admission with the negative row-wave diagnostic.
It accepts only lookahead depths2/10, which exactly divide the ten original
K groups per lane. Unsupported phase/shape/depth leaves output unchanged;
existing native plans and fallbacks are unchanged. The appended route
`LIE_QWEN_VECTOR_LOOKAHEAD` keeps the existing POD layout and enum values.
`lie_hip_qwen_q8_vector_lookahead` has the same borrowed-span/stream and
status contract as the row-wave entry, with one row/wave and32threads/block.
It reuses the existing ordered native lookahead body rather than a new dot
algorithm. No allocation, quantization or synchronization is added at this
boundary. The original experiment was OFF by default; R45 now selects the
C17 `LIE_QWEN_VECTOR_DEFAULT_LOOKAHEAD` value10 when the private diagnostic
override is absent. Explicit0 disables it;2/10 retain diagnostic selection,
and other values retain the disabled behavior. The existing semantic phase,
storage and shape checks still apply; generic fallback and POD layout stay
unchanged. Both clients share this provider selection. Current AR benefit,
the inconclusive2K repeat and the open PP variability guard are recorded in
the R51 balanced comparison; building alone is not performance qualification.

### Experimental Qwen SSM tile and scratch schedule — October19

`lie_qwen_f16_ssm_schedule_plan_make` keeps the existing shape admission
(M16384/K2560,n>=1024) and32-token history/boundary contract. Its schedules
are original0,retile1 and compact2. The retile uses BM256/BN64/BK1; compact
uses that exact geometry and shares four private epilogue slices between two
complete-wave cohorts. A uniform block barrier retires every first-cohort
reader before reuse. Existing routes/POD layout are unchanged; new routes
are appended. Invalid shape/schedule/overflow leaves the output plan intact.
`lie_hip_qwen_f16_ssm_schedule` borrows the original Q8_0 weights, half input,
F32 history/taps/outputs and stream with the original enqueue-only status.
It allocates and drains nothing. Original APIs and the negative tile128
profile retain their selection. The shared provider is diagnostic OFF by
default; both clients use this same C17/HIP boundary. GPU correctness and
measured benefit are separate gates; no automatic promotion follows from
lower LDS/register metadata.

## Diagnostic same-area SSM aspect — October19

The shared `lie_qwen_ssm_schedule` appends `LIE_QWEN_SSM_ASPECT=3`; existing
values remain unchanged. C17 admits the same SSM M16384/K2560,n>=1024
guards and preserves output on refusal. Aspect geometry is ceil(n/256)x128
blocks,256threads, versus ceil(n/128)x64 originally. The32token convolution
boundary kernel is unchanged. No numerical speed/default admission follows
from host checks. The HIP boundary borrows identical spans and stream, adds
no allocation or synchronization and only enqueues the corresponding tile.
Original schedule remains the default; no API is added for model users.

R19–R22 later qualify the aspect route's complete outputs and actual model
selection, then measure a2K PP regression-2.649% (6K/8K also negative,4K
mixed). It remains diagnostic OFF. Exact-output qualification does not imply
speed admission. Original entry/enum meanings and defaults are unchanged.

## Diagnostic Q2 scaled-half stage depth — October19

`LIE_QWEN_ROUTED_Q2_SCALED_HALF_STAGE4` appends an operation without changing
existing enum values or request/plan/binding layouts. C17 admits only original
Q2_K M2560/logicalK640/BN48, no packed operand, and requires the inverse and
half output spans. Refusal leaves the caller plan untouched and enqueues no
work. HIP borrows exactly the original spans/stream; actual BK4 consumes four
K32 groups, not two groups under a changed launch tag. Original BK2 remains
default. Model/public CLI, persistent state and metrics contracts are unchanged.
R25 complete-output/FP64 numerical qualification passes; performance admission
and actual model selection remain separate requirements.

R26 later completes the unprofiled model comparison and regresses PP at all
four depths; BK4 stays OFF. Actual48-call prefill selection is checked offline
from the R27 traces after preserving a frozen checker resource-field error.
No original route or default is changed by the negative result.

## Diagnostic AR Q8 shared input — October19

`lie_qwen_vector_shared_input_plan_make` appends
`LIE_QWEN_VECTOR_SHARED_INPUT` without changing existing route values or
request/plan layouts. The C17 gate admits only the original native Q8_0
singleton K2560/M16384 or13312 envelope. `shared=false` resolves the existing
eight-row-wave geometry; `shared=true` adds2880 bytes of raw Q8_1 input staging
per workgroup. Refusal leaves the output plan untouched.
`lie_hip_qwen_q8_vector_shared_input` borrows original weights/input/output/
stream, checks pointer alignment, allocates nothing and performs no host
drain. One uniform block barrier publishes the raw input bits before any
inactive-row return. Ordered integer dots/scales/F32 accumulation and wave32
reduction remain unchanged. n1 alone does not exclude serial speculation;
qualification explicitly disables MTP, which remains paused.
R30 passes full-array/FP64/graph numerical checks. R31/R32 prove reached
model selection and a small AR regression. Both grouped and shared-input
diagnostics stay OFF; no public CLI, model file, cache/state or selected
MTP policy changes. ELF2880-byte LDS and profiler3072-byte allocation are
retained as separate resource fields, without an occupancy claim.

## Diagnostic AR Q8 register rows — October19

`LIE_QWEN_VECTOR_REGISTER_ROWS` is appended; prior route values and POD
layouts remain unchanged. `lie_qwen_vector_register_rows_plan_make` admits
only the existing non-prefill singleton Q8_0 K2560/M16384 or13312 envelope,
with2 or4 independent output rows per32thread workgroup. Invalid requests
leave the plan untouched; unsupported/tail shapes retain the native fallback.
`lie_hip_qwen_q8_vector_register_rows` borrows original spans/stream, checks
alignment and returns the existing enqueue-only0/-1/-3 statuses. It performs
no allocation, host synchronization, LDS publication or cross-wave exchange.
Every output retains the original per-lane K order, native rounded scale/FMA
sequence and full32lane butterfly. Input codes/scale are loaded once into
registers and reused. R34 qualifies complete outputs/graphs/FP64; actual model
selection and performance admission remain separate. This internal candidate
is OFF; no public CLI, cache/state policy or MTP default changes.
R35b/R36 later verify original-model selection and regress AR at every
measured2–8K context. Native remains selected. All6144 target launches per
arm execute in decode only with zero LDS; ELF and profiler VGPR fields are
retained separately. This numerical/selection qualification is not performance
admission or a hardware occupancy/DRAM verdict.


## Diagnostic plain-output prefill tile — October19

`LIE_QWEN_F16_OUTPUT_TILE128` is appended to the projection route enum.
`lie_qwen_f16_output_variant_plan_make` first applies the original dense-Q8
plan. With the diagnostic enabled, rows>=1024/M2560/K6144 selects the
BM128/BN128/BK2/WM4/WN2 instantiation; other valid shapes keep their original
plan. Invalid requests preserve the output plan. This is numerical eligibility,
not a performance admission across every row count.
`lie_hip_qwen_dense_f16_output_variant` borrows original weights/input/output/
stream, validates binding/alignment and enqueues without allocation or host
synchronization. The existing `lie_hip_qwen_dense_f16` entry is unchanged.
The shared provider wrapper uses internal diagnostic
`LIE_QWEN_PREFILL_OUTPUT_TILE128=1`; default remains the original path.
The original ordered K16 reconstruction/accumulation and F32 output are
unchanged. SSM convolution/history, attention, HC, routed, AR and MTP
selection are outside this change. Bench/server/fixture share an identical
numerical module. ELF LDS49152→32768 and VGPR221→256 are recorded separately;
these static resources establish neither occupancy nor speed.


### Experimental lossless Q8 planar vocabulary — October19

`lie/qwen_q8_planar.h` defines a descriptor version1 for immutable Q8_0
mirror sizing:32 original code bytes followed in a separate plane by2
original scale bytes per block32. C17 owns budget, overflow/index bounds,
exact offsets and launch extents. Invalid planning preserves caller output;
every descriptor field is revalidated before device work. No allocation or
model state is owned by this descriptor. Current consume eligibility is
explicit non-prefill Q8_0 singleton M248320/K2560 only.

`lie/hip_qwen_q8_planar.h` exposes borrowed nonoverlapping source/mirror/
Q8_1-input/F32-output spans plus a caller stream. Pack and consumers enqueue
only; status0 is enqueue success,-1 refuses without enqueue,-3 reports HIP
launch error. Caller orders pack completion before publication, budgets the
675430400-byte mirror alongside original weights and retires every graph and
consumer before freeing storage. Packing preserves all scale bits, including
NaNs/subnormals/signed zero; consumer qualification uses finite inputs and
exact current native-DPP outputs. No per-token or per-session repack is part
of this contract. R54 component qualification and R75 original-model launch/fit
pass; R76 measures a small AR gain with mixed prefill. R77 restricts selection
to ordinary decode; its final product qualification is recorded separately.
Existing executor/state ABI and native numerical routes are unchanged.

### Prepared planar vocabulary model lifetime — October19

`lie/qwen_q8_planar_owner.h` binds an immutable borrowed source/mirror/plan view
only after successful allocation, same-stream packing and resource-owner drain.
The existing C17 model GPU resource root owns the added675430400 bytes, retains
partial allocations on failure and closes after every graph/executor borrower.
Invalid/unsupported/budget failures allocate nothing; failed preparation never
publishes the view. Source-pointer identity and complete descriptor eligibility
are checked before the numerical launcher. No per-session or token packing.

The admitted singleton output policy has its own selection ID/fingerprint and
`LIE_QWEN_DENSE_Q8_PLANAR` observed route. Other rows use original paths. R77's
binding-match helper additionally requires explicit `ordinary_decode`, carried
from the forward operation through its body and Dense overloads. Numerical
singleton rows do not identify the semantic phase: final prefill logits retain
the native route. The observer admits planar only in its semantic-decode entry
and treats a mismatching reached route as sticky failure. Successful host
launcher returns remain distinct from traced GPU execution. R76's positive AR
result motivates automatic gfx1151 selection; final-build confirmation remains
separate. Private0 disables preparation for a matched control. MTP model upload
is excluded. Core/shared-client ABI version is unchanged.

The C17 `lie_qwen_ngram_cache_budget` helper is a cold-open resource-policy
query for immutable encoded PLE rows, not KV/session state. It performs no
allocation and changes no row-reader struct ABI. Private candidate selection
may expand the default8MiB BF16/160 budget to32MiB; disabled selection,
nondefault budgets and other formats/shapes retain the supplied value. The
reader's owned-memory accounting and64MiB cap still apply. The shared
bench/server binding reads the comparison override only during model load;
it is not a per-request API or automatic promotion.


## Temporary prompt checkpoints in the C17 core — October 20, 2026

`lie/core_checkpoint.h` adds opaque, reference-counted in-process checkpoints.
`lie_core_submit_checkpoint` shares the normal admission/flow/owner path. Its
borrowed resume handle is retained on successful admission; the caller may
release its reference immediately. `lie_job_prompt_checkpoint` acquires a
caller reference only after successful retirement. Release is safe after core
and job destruction. Handles cannot cross model lifetimes, contexts, prefill
choices, physical prefixes or semantic scopes. The current API admits raw IDs
without vision, steering or protocol cache metadata. No provider call runs on
the client thread, and normal requests retain their existing behavior.

`capture_prompt` requests a pre-decode checkpoint. `max_payload_bytes=0` records
IDs for replay; a positive limit admits an actual snapshot only when it fits.
The limit does not preallocate memory. Payload allocation/transfer errors fail
the job; only disabled, unsupported or oversized capture selects replay.
Metadata/physical-ID ownership is bounded by the admitted context separately
from the payload. Persistent prefix-cache quota and eviction policy do not
control these explicit handles. Numerical state/wire versions and request ABI
are unchanged. `lie_job_info` gains additive checkpoint counters/timers and
therefore grows: static core clients must be rebuilt with the matching header.
See [contract and qualification](../development/DS4-BENCH-CACHE-PARITY-2026-10-20.md).

## Automatic RAM retention request (October21)

`lie_core_options.prefix_cache_bytes` accepts `LIE_CACHE_RAM_AUTO` (`UINT64_MAX`)
as the default policy request; it is resolved before any allocation. Zero is
explicit off. `lie_prefix_cache_info` appends requested/desired byte counters,
largest complete state size, observed/context frontiers and budget status.
Rebuild consumers of this source API; no provider state, disk envelope or
GPU ABI changes. See [STATE](STATE.md#automatic-ram-budget-october21).


## Experimental SSM panel descriptor (October21)

`lie_qwen_ssm_panel_plan` is an additive, nonowning C17 source API with
`abi_version=1`, fixed16384x2560shape, eight blocks per272-byte panel and
44,564,480-byte source/mirror budgets. Planning allocates nothing; invalid
shape/budget/fields/spans/alignment/overlap refuse without publishing outputs.
This layout is distinct from the planar descriptor and cannot be substituted
for it. HIP pack/apply symbols are compiled only with
`LIE_QWEN_SSM_PANEL8_DIAGNOSTIC=1`;0means enqueued,not completed,-1invalid
binding before enqueue,-3HIP error. The caller owns storage, successful
preparation completion and every consumer/graph retirement. Original encoded
weights remain available. There is no automatic model selector, persisted-state
change or product metric field. Synthetic `panel_ms` is a separate qualified
operator timer, not owner PP/TG. [Negative qualification](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-PANEL8.md).


## HC-down chain descriptor and qualified normal route (October21)

The additive `lie_qwen_hc_down_chain_bindings`/`plan` source API borrows separate
originalF16 weights/input and activatedF32/half destinations. C17 accepts only
rows96..8192,M320,K10240,four streams, sufficient aligned nonoverlapping spans;
invalid input leaves the plan unchanged. Planning allocates nothing and fixes
the scale at0.25f. `lie_hip_qwen_hc_down_silu_half` was initially diagnostic-only under
`LIE_QWEN_HC_DOWN_CHAIN_DIAGNOSTIC=1` in the earlier component builds. The normal
qualified build additionally compiles it under `LIE_QWEN_HC_DOWN_CHAIN_ENABLED=1`;
true means enqueue success, not completed
output publication. The caller retains every buffer/graph lifetime and checks
completion. Existing ABI structs and state/cache/metrics formats are unchanged.
The initial component receipt selects no model route. Synthetic timing covers down/SiLU/
narrow only, not downstream HC up/mix or owner PP/TG.
[Exact numerical/component receipt](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-CHAIN.md).


The additive `lie_qwen_hc_down_chain_eligible(request, ordinary_prefill)` helper
adds semantic admission for the diagnostic original-model caller: the owner
must establish ordinary, non-MTP, non-speculative prefill; C17 checks2048rows
and the existing original-F16 raw HC projection contract. Passing a row count
alone is insufficient. Unsupported scopes retain the parent; accepted enqueue
failure is propagated without retry. No allocation, wire/state/cache layout or
public metrics change. A diagnostic wrapper counts accepted C17 calls at process
exit and requires its private comparison mode; it is not a product API, GPU
completion signal, or device-launch trace. Production selection remained native
at that earlier diagnostic checkpoint; normal R154 admission is specified below.


R149's private link-only C17 observers preserve arguments,return values and
buffer ownership of preparation submit,prefill androw-copy finish. Their
monotonic host intervals and owned-process `/proc/self/io` deltas are diagnostic
records,not new public metrics or GPU durations. They add no completion/state
publication and change no product ABI. R150 separately verifies actual96fused
GPU launches and removal of the two scalar consumer passes; the model launch
gate is closed without claiming that observer call counts alone prove it.


R151–R154 admit the same entry automatically in the normal shared executor on
gfx1151 for ordinary non-MTP/non-speculative2048-row original-F16 raw HC prefill,
M320/K10240/fourstreams, with max_half_cols>=10240. Both attention/FFN callers
supply semantic session ownership; unrelated callers default to native. Decode,
MTP sessions, other shapes and other targets keep their parent path. The
existing PrepareHalfInput/cache identity, buffers and downstream consumer are
retained; accepted enqueue failure never retries another kernel.

`LIE_QWEN_DENSE_HC_DOWN_SILU_HALF` is an appended provider-scoped observed-route
ID9 (mask0x200), not a new ABI layout or a claim that the normal F16 policy uses
BLAS. The normal C17 matrix observer records successful fused host enqueues only
for bound `hc.attn.down`/`hc.ffn.down` semantic-prefill entries at the exact
qualified shape/rows/staging capacity. Invalid role/phase/shape/type is sticky.
The selected static F16 storage-policy ID remains unchanged. No private
diagnostic observer is linked or private selector needed for normal operation;
actual96GPU launches and MTP exclusion are separately trace-verified. Host
counters are not GPU completion or graph-replay counts. Bench and server share
the same common archives/device module; masked server startup is not HTTP/model
serving qualification. [Normal-product receipt](../development/validation/qwen-hc-down-chain-product-2026-10-21.json).


## Diagnostic SSM input-delivery lifetime (October21)

`lie_qwen_f16_ssm_input_late_plan_make` is an additive C17 source helper for
M16384/K2560,1024..8192rows. It preserves native launch geometry and the
existing plan structure; a distinct appended diagnostic route ID does not
change existing enum values. Invalid inputs leave output unchanged. Actual
GPU numerical qualification covers1024..2049rows, not the whole descriptor
range. No normal model selector is added.

`lie_hip_qwen_f16_ssm_input_late` exists only with
`LIE_QWEN_SSM_INPUT_LATE_DIAGNOSTIC=1`. It borrows original Q8_0/F16 buffers and
stream, validates shape/channels/taps/alignment, and enqueues the one candidate
projection plus original boundary kernel. It allocates/synchronizes nothing;
true is enqueue success, not publication/completion. The complete operator is
12.810%slower, so no product route is admitted. The ordinary build retains22
original device and9public host functions exactly, with no candidate entry.
No wire,state/cache,metrics or request layout changes. The numerical checker
uses the same complete archived arrays and additionally rejects matching
unwritten/nonfinite required stores; no benchmark/Harbor behavior is patched.
[Qualification](../development/validation/qwen-ssm-input-late-2026-10-21.json).

## Diagnostic SSM useful-feature reuse (October21)

`lie_qwen_f16_ssm_feature_reuse_plan_make` appends a C17 diagnostic route
without changing existing enum values or the plan layout. Original M16384/K2560
at1024..8192rows uses512threads,grid_y32 and native token/boundary geometry;
refusal leaves output unchanged. GPU qualification covers1024..2049rows only.
`lie_hip_qwen_f16_ssm_feature_reuse` exists only under
`LIE_QWEN_SSM_FEATURE_REUSE_DIAGNOSTIC=1`. Borrowed buffers/stream, alignment,
channels/taps and enqueue-error semantics match the original contract. One
candidate projection and the original boundary are enqueued; no allocation,
host synchronization or fallback after an accepted enqueue is introduced.
No normal model selector or wire/state/cache/metrics/request layout changes.

The checked-in compiler scheduling anchor emits no extra device barrier.
The unfenced experiment binds a separately retained immutable source/object
image. Both pass exact arrays/graphs but regress latency and remain excluded.
Ordinary builds preserve22GPU/9public host functions byte for byte.
[Qualification](../development/validation/qwen-ssm-feature-reuse-2026-10-21.json).

## Diagnostic original-product Q8 K cooperation (October21)

`lie_qwen_vector_k_cooperative_plan_make` is an additive pure C17 descriptor
for original Q8_0 singleton non-prefill K2560/M16384-or13312. It appends a route
without changing existing values/layout; invalid inputs leave output intact.
One CTA remains one output row,64threads,grid_y1,input_stride80. The only HIP
entry `lie_hip_qwen_q8_vector_k_cooperative` is compiled under
`LIE_QWEN_Q8_K_COOPERATIVE_DIAGNOSTIC=1`. It borrows original Q8_0/Q8_1 spans
and stream, validates pointers/alignment, enqueues once and propagates actual
HIP error. No allocation,host drain or fallback after enqueue. Two wave
producers publish individual products/scales; the original lane FMA sequence
and32lane reduction remain exact. No model selector is added yet.

Full component qualification is positive on both real shapes. Actual session
semantic propagation,model launch/exclusion and canonical AR timing remain
open. Ordinary objects preserve95device/124host bodies,excluding the diagnostic
entry. No wire/cache/state/metrics/request layout change or MTP optimization.
[Qualification](../development/validation/qwen-q8-k-cooperative-2026-10-21.json).

## Shared Q8 K-cooperative input-caller binding (October21)

`lie_qwen_vector_k_cooperative_eligible(request,ordinary_decode)` is a C17
semantic gate separate from the numeric launch planner. The shared executor
passes only explicit ordinary/non-MTP/non-speculative/non-prefill session state
through both stacked-input methods. Base/native-MTP private signatures retain
false defaults; their batch caller is recompiled without changing its math.
The internal build/command selector remains diagnostic pending normal admission.

Dense route10 appends `LIE_QWEN_DENSE_Q8_K_COOPERATIVE`, preserving existing enum
values and request/plan layouts. The observer permits bit10 only for original
Q8 semantic-decode `ssm.input.stack` M16384 or `attn.qkv.stack` M13312 at K2560,
one row,matching role/device/source dtype and declared model capacity. The
existing Q8 storage policy remains unchanged. Host submission masks/counters
are not GPU completion or graph-replay counts; R164 separately traces the
48actual launches and prefill/MTP exclusion. No wire/cache/session/metrics
layout changes. Bench/server share common archives/module; no HTTP serving
qualification is inferred. Normal-default delivery remains a separate gate.
[Actual-model qualification](../development/validation/qwen-q8-k-model-2026-10-21.json).


## Automatic original-Q8 input decode selection (October21)

The qualified normal gfx1151 source sets `LIE_QWEN_Q8_K_COOPERATIVE_ENABLED=1`
on executor/vector compilation; `LIE_QWEN_Q8_K_COOPERATIVE_DIAGNOSTIC` remains
OFF. The entry/header guards accept either capability. Normal selection needs
no environment flag; internal `LIE_DIAG_Q8_K_COOPERATIVE=0` can retain native
for diagnosis. Existing C17 request/session/role gates still own eligibility.
Only singleton ordinary non-MTP/non-speculative stacked input Q8_0 x Q8_1
K2560/M16384-or13312 takes this path. Other architectures/shapes, prefill,
MTP and batch callers retain native selection. No request/wire/cache/state/
metrics layout or numerical-order change. All1234device function bodies and
1037kernel metadata entries match the qualified diagnostic image.

R166 proves48actual AR calls and zero in prefill/MTP without the private
selector; exact128output IDs,automatic-RAM MTP cold/hot behavior and host
route10 snapshots pass. Its slower unprofiled delivery is retained. R167
paired normal/diagnostic delivery returns normal AR to28.27through8K without
reproducing the marked slowdown; small negative cells remain reported. The
shared bench/server binding is verified, not HTTP/model-serving qualification.
[Normal qualification](../development/validation/qwen-q8-k-product-2026-10-21.json).


## Isolated Q2 paired raw-code transport qualifier (October21)

`lie_qwen_routed_pair_load_eligible` is an additive pure C17 diagnostic shape
gate for the existing scaled-half Q2 request,M2560/logicalK640/BN48. Existing
request/plan/enum layouts and binding/grid validation remain unchanged. The
standalone gfx1151 qualifier compiles `lie_hip_qwen_routed_pair_load` only with
`LIE_QWEN_Q2_PAIR_LOAD_DIAGNOSTIC=1`; it borrows bindings/stream,allocates/waits
for nothing and propagates the actual HIP last error after a single enqueue.
No executor,phase/session/model selector is added. The numerical template adds
an explicitly false-by-default private paired-code parameter; public wire/cache/
state/metrics layouts do not change. A templates-only include suppresses common
header-defined kernel emission in the isolated instance,not in normal builds.

The actual selected parent object supplies all42unchanged GPU bodies/metadata.
Candidate transports the same original raw halves through DPP[1,0,3,2]before
the original shifts,affine/palette/half rounding and ordered WMMA. Full30array/
960FP64/3graph qualification passes,but complete operator latency+5.192%/+2.938%
blocks promotion. It remains qualifier-only; normal R165 product is retained.
[Qualification](../development/validation/qwen-q2-pair-load-2026-10-21.json).


## Q2 activation-fragment diagnostic contract (October21)

`lie_qwen_routed_q2_down_diagnostic_eligible` centralizes the existing exact
scaled-half Q2 shape gate; `lie_qwen_routed_pair_load_eligible` remains a
compatibility entry delegating to it. No request/plan/enum/wire/cache/state/
metrics layout changes. The isolated gfx1151 qualifier adds borrowed-stream
`lie_hip_qwen_routed_live_act` only under
`LIE_QWEN_Q2_LIVE_ACT_DIAGNOSTIC=1`. It uses the common binding/grid validators,
enqueues once and propagates the actual last error without allocation/wait or
post-enqueue fallback. No executor/model selector is added at this checkpoint.

The private numerical-template live-store flag defaults false and excludes
combination with paired-code transport. It omits only t>=live_fragments*16
activation stores; zero padding inside the final live fragment remains defined
for padded and nonpadded buckets. The actual API's null alternate output binds
an epilogue that uses disjoint prefix scratch. Code values/affine/half rounding,
WMMA order,barriers and output maps remain unchanged. Static resources equal
native96VGPR/18560LDS/0private; all42selected parent bodies/metadata remain intact.

33fullarray/1056FP64/3graph/112refusal qualification passes. The64call internal
qualifier confirmation changes no kernel (all43bodies/ABI identical) or public
synapse-lie-bench measurement contract. Small mixed component means/order
correlation are retained; actual ordinary non-MTP prefill caller,matched model
comparison and launch/MTP-exclusion gates remain open before normal admission.
[Qualification](../development/validation/qwen-q2-live-act-2026-10-21.json).


## Q2 store-liveness shared diagnostic caller (R175, October21)

`lie_qwen_routed_live_act_eligible(request, rows, ordinary_prefill)` is an
additive C17 entry: it admits only the original exact-down shape and rows2048
with explicit ordinary non-MTP prefill semantics. It changes no request, plan,
enum, state, cache or metrics layout. ForwardBody derives semantics from its
session and speculative state; Moe and MoeExperts carry a default-false private
argument after all existing flags. Predictor, verifier, catchup, batched and
ordinary decode callers retain native defaults, including MTP trunk prefill.

The source composition and HIP instance require the internal compile option
`LIE_QWEN_Q2_LIVE_ACT_DIAGNOSTIC=ON`, default OFF and optimized gfx1151 only.
The private `LIE_DIAG_Q2_LIVE_ACT=1` comparison override is not a public CLI or
auto-tuning policy. The actual scaled-half caller preserves every original
weight/input/inverse/tile/bounds/slot/output binding. A failed candidate enqueue
is propagated without replaying a native fallback. Existing packing/epilogue
ownership, stream ordering and all kernels' arithmetic remain unchanged.

All four base/grouped/exact/native compositions,normal/sanitized C17 gates and
actual linked-owner checks pass. Parent GPU bodies/ABI entries and shared bench/
server fatbin are checked in the linked binaries. This is static/CPU integration
evidence: no model launch, MTP-exclusion trace, HTTP qualification or model speed
claim follows from it. Normal R165 remains selected pending the actual-model gate.
[Record](../development/validation/qwen-q2-live-act-model-integration-2026-10-21.json).


R176 subsequently verifies the actual Q2 diagnostic caller on the original model:
48new ordinary-prefill launches,identical other prefill/decode inventories,
48native/0new MTP Q2 launches and exact same-input outputs across39jobs. The
normal compile/default remains unchanged because matched PP means are mixed
(negative2K/4K/8K,positive6K); no per-checkpoint policy is inferred. The additive
C17 gate and default-false private arguments remain diagnostic-only.
[Actual-model record](../development/validation/qwen-q2-live-act-model-2026-10-21.json).


## IQ2 half-wave qualifier contract (R177, October21)

Additive C17 `lie_qwen_routed_iq2_halfwave_eligible` admits only the original
unpacked IQ2 pair,fixed640x2560,BN128 and nonempty original grid. Request,plan,
enum,state,wire/cache and metrics layouts remain unchanged. The opt-in standalone
gfx1151 HIP entry `lie_hip_qwen_routed_iq2_halfwave` requires
`LIE_QWEN_IQ2_HALFWAVE_DIAGNOSTIC=1`,borrows original gate/up/input/maps/output/
stream and retains the original IQ2 deferred last-error query by its caller.
No allocation,wait,new stream or normal model selector exists.

Private template flag kHalfWaveDecode defaults false. Only duplicate within-wave
F16 reconstruction is split; permlanex16 exchanges original rounded bits.
Compact LDS layout,scale/codebook/half arithmetic,K16 WMMA/barriers and paired
F32 SwiGLU remain. CPU/source/static/linked-image checks pass. Subsequent R178
executes the exact linked fixture:30logical full-output pairs,960independent
FP64witnesses,3graph replays and110refusals pass, including local full replay.
Complete component latency regresses0.989%/1.310%; no model selector/default
is admitted. The selected R165 product is unchanged. No shared ABI changed.
[Build record](../development/validation/qwen-iq2-halfwave-build-2026-10-21.json).
[GPU record](../development/validation/qwen-iq2-halfwave-2026-10-21.json).

## HC-down final-stage retirement diagnostic (R179, October21)

`lie_hip_qwen_hc_down_silu_half_retired` is an opt-in standalone diagnostic entry
under `LIE_QWEN_HC_DOWN_RETIRE_DIAGNOSTIC=1`. It uses the existing C17
`lie_qwen_hc_down_chain_bindings` and `lie_qwen_hc_down_chain_plan_make` without
changing their shape/span/alias/grid or successful-enqueue/lifetime contract.
There is no allocation,new stream,wait or normal model selector. The same
selected640WMMA K16terms,SiLU F32 publication and half narrowing are retained;
only terminal shared-stage reuse barriers are bypassed. Local source/CPU/static
checks are not device numerical or latency qualification. Normal parent machine
code and complete ABI remain identical. No public layout/state/cache/metrics
change or automatic promotion.
[Build record](../development/validation/qwen-hc-down-retire-build-2026-10-21.json).

## Private row-service credits qualification (October 22)

`LIE_ROW_READER_ABI` remains2 with unchanged options/info/ticket/completion
layouts. `row_service_credits.h` supplies only opt-in qualification declarations
under `LIE_ROW_SERVICE_CREDITS_DIAGNOSTIC=1`; normal builds omit the added
implementation fields/code and expose no new product CLI or environment key.
The copied generic policy owns bounded resident workers; global credits span
all requests, including nonmatching/small requests. Maximum pool allocation is
budgeted before creation; existing accounting excludes pthread stacks. Describe
copies under the existing mutex. Exclusive checked close and partial-create
retirement retain ownership on errors; no pointer into private state escapes.
Normal flag-zero machine bodies/relocation records match the retained source.
Actual-model qualification and any normal admission are separate gates.

## Private request-retention qualification (October 23)

`row_request_retention.h` is available only with
`LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC=1`. Reader/stage ABI2 and their public
records remain unchanged. A retained submit takes a copied private hint with
uint64 publication limit and minimum unique-row count;zero limit is native.
The reader checks the minimum against its existing dedup plan. No pointer to
a mutable policy is borrowed. The staging
variant preserves exact key/row and checked-retirement contracts. This private
variant rejects compilation with the older reader-wide cold-admission variant.
Flag0 omits all added implementation fields/code. Complete before/after object
bytes match for normal and both retained cold/service private configurations.
R273adds private `qwen_row_retention.h`: copied cold model/resource policy,
per-plan phase/width/MTP/vision scope and source/CPU-qualified context choice
in the shared preparation owner. Unscoped public submission remains native;
no public ABI changes. Both private clients are statically linked,while actual
GPU/performance selection and normal admission remain unqualified.
[Contract and remaining binding](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-REQUEST-RETENTION.md).


## Shared kernel eligibility helpers — R334

`lie_kernel_context_scope` and static inline overflow-safe context/override
helpers are shared by HC and the existing IQ2 policy. Kernel-plan ABI remains2;
no plan-entry/info layout, existing IQ2 external signature or borrowed GPU-span
contract changes. IQ2's existing context-scope type aliases the same two uint32
fields. Normal/sanitized boundary tests and actual old/new object differential
checks pass. This is selector reuse, not a complete live HC plan observer.

## Private Q8 local product transport qualification

The private R484 `lie_qualify_q8_local_owner` reuses the existing borrowed
Q8 one-row binding: two valid K2560 output widths16384/13312,three device
pointers,one64thread CTA per output row,no allocation/synchronization inside
the entry. Only peer products/scales use LDS; all values remain F32 and the
consumer preserves native source order. Sticky launch-error/refusal behavior
and the normal public ABI are unchanged. This is not a normal model selector
or GPU/performance qualification.

R485 subsequently qualifies that private entry on the GPU with complete
arrays/FP64/graphs and loaded-image identity. Its measured latency regresses
on both reached shapes; it remains outside normal model selection. See
`docs/development/validation/qwen-q8-local-owner-component-2026-10-27.json`.

## Private SSM tile and K-stage qualification

R487 preserves the original160-byte numerical kernel ABI and the shared C17
SSM borrowed-buffer/refusal envelope. Its private plan only changes grid_x to
ceil(rows/64),grid_y to128;the existing32-token boundary grid remains exact.
The two included entries select BK2orBK4 over BM128/BN64/WM4/WN2,then enqueue
the same native boundary with sticky-error propagation. There is no allocation,
model selection or production/public ABI change. GPU qualification remains open.

R506 PLE diagnostic preparation: private C17 wait/upload observer, ten cases
in three normal/sanitizer/CPU-marker tests, original return/loan contracts
and all36GPUimages unchanged. Actual-model HIP/memory-copy correlation remains
open; no speed or GPU qualification claim. NormalR482 remains selected. See
`docs/development/validation/qwen-ple-wait-diagnostic-preparation-2026-10-28.json`.

R507 actual PLE correlation passes8frontiers/69hashes/exact review replay.
All eight20MiB transfers bound through real HIP→HSA ancestry, pointers/stream
and25rejecting controls. Owner waits are hidden before preceding GPU completion;
observed0.328–0.335ms gap mostly H2Dcopy,12–15us residual. Historical long gaps
not reproduced/cause open. No throughput/default change;normalR482selected.
Receipt: `docs/development/validation/qwen-ple-wait-profile8k-2026-10-28.json`.

R509normal HCdelivery prepared only:39CPU tests,actual C17/16argument entry,
normal policy independent of diagnostic environment;24numerical bodies/metadata,
35other images and core/matrix unchanged. Shared bench/server/capture built.
No root CMake activation or normal-default/new GPU result;R508full256K and
normal delivery qualification remain. Receipt:
`docs/development/validation/qwen-hc-moe-normal-delivery-preparation-2026-10-28.json`.


R510 prepares an exact2048-token SSM projection variant without changing the
normal selector or numerical formats. Six CPU tests (normal and ASan/UBSan/LSan)
pass. All24 existing device functions/full metadata and12 native host entries
are byte-identical. The private variant keeps48 KiB LDS/220 VGPR/no spills after
correcting an initially observed compiler promotion to64 KiB LDS. Complete GPU
arrays/FP64/graph/image and matched operator/model timing remain pending; fewer
static instructions are not a measured speedup. R482 remains selected and the
active R508 benchmark is unchanged. Receipt:
`docs/development/validation/qwen-ssm-full-token-preparation-2026-10-28.json`.


R511 prepares the complete SSM verifier over the exact R510 image:15 CPU CTests
pass, including full-ABI graph/refusal parsers and ASan/UBSan/LSan. The shared
complete-array/FP64/timing oracles and GPU helper source remain exact. Five
private2048 cases and six native-only tail controls are distinguished; all25
invalid bindings will be checked on poisoned output buffers before timing.
No GPU numeric/timing qualification or normal selection is claimed. Receipt:
`docs/development/validation/qwen-ssm-full-token-qualifier-2026-10-28.json`.

SSM full-token qualification manifests now distinguish planned operator timing
(operator_performance_planned=true) from a pre-run outcome flag
(performance_assessed=false). Legacy numerical schemas retain their original
contract. R512 froze the new flags but used the inherited old assertion; its
review/window1 remains retained. A separate read-only CPU analysis uses the
corrected metadata contract with every numerical helper and nonmetadata checker
statement unchanged. This fixes qualification metadata only, with no executor,
model, numerical ABI, precision or normal selection change. Receipt:
`docs/development/validation/qwen-ssm-full-token-component-2026-10-28.json`.


### Qwen HC balanced-producer qualification

The internal HC variant enum appends `BALANCED_PREPARE`;existing values remain
0/1/2. The new C17 selector and private model comparison reuse the original
borrowed-span structure and16argument HIP enqueue. Public structure layouts,
persisted State,HTTP and metrics contracts are unchanged. Core and numerical
consumers must rebuild together to resolve the additive C symbol. Host/link and
component evidence do not establish original-model dispatch or serving parity.
## 2026-11-07 — shared Q8 weight-hint delivery identity

The additive pure C17 provider query `lie_qwen_model_q8_cu_route()` reports the
leaf compiled into the linked model provider. It performs no GPU work and is
not inferred from bench/server adapter flags. The normal provider always binds
this symbol, including OFF builds. Its shared owner and numerical entry ABI
remain unchanged; old provider artifacts require a new coherent build.

Pre-dispatch observer admission adds policy14 and successful host route13 for
the original-Q8 stacked input roles. Existing IDs and ABI2 structures retain
their values/layout. No eligible role returns UNSUPPORTED without mutation;
late admission and unadmitted observations fail. Ordinary/non-MTP semantic
selection remains in the actual caller. Native MTP, batch and prefill paths
remain valid observations of their existing route. Host counts are not GPU
execution proof. R872 local normal/sanitized checks pass; actual normal provider
link, CTest, GPU route and performance qualification remain pending.

### Spark Q2 shared route gate in multi-row decode

For the Qwen3.8 Antirez IQ2_XXS/IQ2_XXS/Q2_K profile, native decode
with 2–8 packed rows uses one CUDA block per row for the K2560 N1
original F32 shared gate. Each block uses the four-warp partition and
ordered merge of C1. The stream, output loans and subsequent router
selection are unchanged. The dispatch key is
`f32_shared_gate_cohort_decode`. A host record describes dispatch
or capture only. Check the actual MoE phase before choosing the path.
Q4 can request decode router math even on a prefill turn. Q4, prefill,
singletons and other source types keep their existing dispatch.

### CUDA Q2 prompt checkpoints with multiple slots

The C17 executor retains a separate accepted State and a copy of the
unsampled prompt logits for each live sequence. Capture at a retired
text-prefill frontier borrows that sequence's State synchronously. A
later peer can already own the shared device logits. No shared head,
pending decode, generated frontier or sampler state is serialized by
the cohort path. The identity includes slot format 1 and admitted width.
The aligned layout carries the width in model_data[2] and omits the
physical slot number. The single-slot representation is unchanged.

Restore requires an empty destination with matching scope, layout and
model identity. Check the physical token range and finite, exact BF16
logits before writing State. Republish the head for the destination
slot only, then use normal GPU selection and retire the shared head.
No borrow spans a dispatch, recycle or close. A cache miss or rejected
restore conveys no reuse. The original Q2 layout has logical width 640
and physical width 768. Its KV8 identity stays unchanged.

### CUDA Q4 prompt checkpoints with multiple slots

The same prompt-only contract applies to the validated original Q4 layout
with logical and physical width 640. Its Q4_K gate/up and MXFP4 down
weights and workspaces never enter the snapshot. Require KV8 and a BF16
head. Exclude FP8 prefill budgets and experimental down MMA. The model
file identity, semantic scope and admitted width still apply. The Q4
cohort policy adds `/q4-pp=GTS` with three binary digits for grouped full
chunks, grouped tails and the shared Q8 prefill option at full size.
The suffix `/tail-min=512` records the first grouped tail size, or
`/tail-min=0` when disabled. This separates incompatible prefix stores.
This does not enable Q2 attention variants on Q4. C1 is unchanged.
See the [Spark plan](../DGX-SPARK.md) for the scope of device evidence.
