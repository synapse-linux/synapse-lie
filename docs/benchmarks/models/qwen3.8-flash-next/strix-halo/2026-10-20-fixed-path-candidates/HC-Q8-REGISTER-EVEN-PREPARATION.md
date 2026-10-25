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
- [ ] Complete selected-view versus private producer/down/mixer qualifier,
  preserving the actual half-arena and injection aliases.
- [ ] Full GPU output/state/scale arrays, independent FP64 witnesses, changed-
  input graphs and complete actual loaded-image checks, with exact CPU replay.
- [ ] Matched complete-chain timing, all warm/slow samples and retirement.
- [ ] If useful, shared model binding, actual launch and canonical
  PP2048/TG128 corpus-walk plus ordinary-AR guards before normal admission.

No GPU plan is admitted. This does not close P05, resume MTP, qualify cache256K
or promote the candidate. No remote build/install/tuning/model payload reads.
The ongoing R349frozen IQ2 source/reviewer and its retained failures are
untouched; its large evidence transfer is a separate pending gate.

Provenance: the existing independently pinned MIT Gufo numerical port and its
notices remain. The new delivery uses the existing LIE integer permutation;
no additional donor source or model precision conversion is introduced.
[Source/build/ISA and outstanding gates](../../../../../development/validation/qwen-hc-q8-register-even-preparation-2026-10-25.json).
