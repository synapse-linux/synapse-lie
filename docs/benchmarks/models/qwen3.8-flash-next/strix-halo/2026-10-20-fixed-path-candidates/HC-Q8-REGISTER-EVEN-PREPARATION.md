<!-- SPDX-License-Identifier: MIT -->
# HC normalized-view producer: private register delivery preparation

R350 implements one P05 producer-delivery instance over the current R334
normalized-view path. The selected R335 profile records48producer calls,
62.583968/62.665168ms across the two retained arms. This is about5%of short-
context prefill kernel time, within the approximately26%HC family. These
profile costs are not a predicted saving or new model throughput.

The existing C17 owner validates hidden2560/four streams/three injection
parts and borrowed spans. The private producer reuses the numerical body and
the already verified register/LDS permutation used by the separate R325MoE
instance. It does not copy an alternative algorithm. Streams0and2 keep their
normalized float4 values in the original producer's `v[]`; streams1and3 publish
into half the previous LDS row. Consumer part `p` reads even chunks `p`and
`p+5`; the128inactive threads in the last part never read these slots.

Residual updates, the sum-of-squares tree, original F32 multiply roundings,
F16 publication, scales, ordered next-injection dot products and ascending
wave fold remain. All three CTA barriers remain: scale partial publication,
odd-stream normalized publication, final next-injection partial publication.
The only added entry is private; no product selector or model caller uses it.

|Complete compiled gfx1151 producer|Selected native|Private candidate|
|---|---:|---:|
|Instruction packets inside ELF extent|2609|2704|
|VGPR / SGPR|73 / 37|73 / 37|
|Static LDS bytes|41472|20992|
|Private scratch bytes|0|0|
|Kernarg bytes|88|88|
|CTA barrier opcodes|3|3|

The normalized LDS row publication falls40960to20480logical bytes per token.
Instruction count grows95. These are source/compiler facts, not achieved
occupancy, physical traffic, an instruction-bound verdict or a speedup.
The exact native22function bodies and complete ABI/resource metadata remain
identical in both the normal recompilation and private object.

Four focused C17 executions pass: the existing producer/consumer permutation
and the actual borrowed-span owner, each normal and ASan/UBSan/LeakSanitizer.
They cover10240scalar coordinates,5120unique odd stores,128tail lanes,
ten wrong even-stream maps and184malformed bindings per mode, plus every
admitted row count. Five ELF/disassembler parser tests and three native-body/
ABI/inventory refusal controls pass. Local GPU visibility stays masked,
nice10; build peak81Cunder98C. Current R334bench/server/captured hashes match.
Compilation and these CPU controls do not establish GPU numerical correctness.

Remaining gates within this same instance:

- [x] Current-parent cost/caller/type intake and one shared numerical instance.
- [x] C17 mapping/span/sanitizer controls and exact native ISA/metadata proof.
- [x] R351 complete selected-view versus private producer/down/mixer qualifier,
  preserving the actual half-arena and injection aliases; CPU/static checks pass.
- [x] R352 full GPU output/state/scale arrays, independent FP64 witnesses,
  changed-input graph/loaded-image checks, all35hashes and exact CPU replay.
- [x] R352 complete-chain timing and independent retirement:3.239573to3.186439ms,
  latency-1.640142%,5/6favorable pairs; both warm pairs and the slow pair remain.
- [ ] If useful, shared model binding, actual launch and canonical
  PP2048/TG128 corpus-walk plus ordinary-AR guards before normal admission.

R352is complete and released; the candidate is retained for the model gate.
This does not close P05, resume MTP, qualify cache256K or promote a default.
No remote build/install/tuning/model payload reads. R349's separate numerical
archive/replay is also closed; its frozen sources and all failures remain.
[Complete R352 numerical/timing/closure result](HC-Q8-REGISTER-EVEN-COMPONENT.md).

Provenance: the existing independently pinned MIT Gufo numerical port and its
notices remain. The new delivery uses the existing LIE integer permutation;
no additional donor source or model precision conversion is introduced.
[Source/build/ISA and outstanding gates](../../../../../development/validation/qwen-hc-q8-register-even-preparation-2026-10-25.json).

## R351 full-chain qualification program

The shared existing fixture keeps its legacy protocol and adds a private
build mode. Selected native and private producers precede the same production
down/SiLU and mixer kernels. Both producer arms use identical C17 validation
and the same HIP launch, avoiding a duplicate control-wrapper check in only
one arm. All five complete linked numerical images and four planned entry functions
match their exact audited objects. The three actual runtime-image roles mean
producer(native+private), unchanged mixer and unchanged down. No numerical
object is recompiled or product default changed for this program.

Four focused CTests pass: C17 actual-argument/dependency checks normal and
ASan/UBSan/LeakSanitizer,107new saved-data refusal controls and22legacy reader
controls. The C17 fixture accepts5862nodes across every admitted row count
and rejects90pointer/scalar/geometry/dependency faults per mode. Source
lifetimes and exact shared-half/injection alias rules stay with their owners.

Prepared GPU assertions, still unexecuted, require120full GPU output pairs
including scales and the entire shared half arena, plus15explicitly CPU-derived
normalized-row pairs. Independent FP64 checks require960scale/ordered-partial-dot
summaries against saved GPU results and immutable synthetic weights. Three
captured graphs/five changed-input replays retain all18actual nodes,15edges
and186raw pointer/scalar values; the independent reader checks them against
frozen exact symbols and borrowed spans. Both omitted F32buffers stay poisoned.

Eight alternating paired rounds include two declared warmups and six measured
pairs, four complete chains per timing arm. Every timed GPU output is compared
against a complete retained reference; no sample is dropped. GPU events also
include any eager host launch gaps, so this is whole-chain component time,
not isolated producer cost or model PP/TG. Repeated synthetic banks do not
reproduce the original model's allocation/cache context; useful results still
need actual shared model admission and canonical throughput guards.

Initial CPU transcript arithmetic expected63rows instead of the actual60;
that assertion is retained and corrected before any GPU work. A first static
helper call incorrectly supplied five roles to a one-to-three-role/function
contract. Its actual exit1 remains. Correct calls now bind the three executed
images/four functions and separately verify every one of the five embedded
images; no assertion is relaxed or shared frozen helper changed.

The preparation above records the pre-run state. R352now closes the bounded
GPU execution/replay/retirement gates; actual model selection and throughput
remain open. [Exact program identities and assertions](../../../../../development/validation/qwen-hc-q8-register-even-qualifier-2026-10-25.json).
