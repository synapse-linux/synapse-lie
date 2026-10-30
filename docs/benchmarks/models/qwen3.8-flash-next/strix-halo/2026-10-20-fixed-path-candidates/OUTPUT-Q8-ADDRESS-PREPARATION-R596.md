<!-- SPDX-License-Identifier: MIT -->
# Private recurrent-output Q8 address preparation — R596

The existing P01intake R595 prices this reached M2560/K6144projection at
561.015ms/5.353% of the saved16Kprefill diagnostic. Two private entries share
the complete original numerical body: pointer64matched native and bounded
buffer32weight loads. Normal dispatch and selected R584 artifacts do not change.

Original34byte Q8blocks, signed codes, F16scales/operand rounding, ordered
K16WMMA, dynamic token tails, all LDS/barriers and F32output stay. No model
copy/repacking, new quantization or F32weight narrowing. C17checks bind real
M2560/K6144, N1024..8192, aligned I/O and nonwrapping byte spans before enqueue.
A normal model caller is not implemented or admitted by this preparation.

| Complete shader | VGPR | SGPR | LDS bytes | Scratch | Static packets |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched native pointer64 | 221 | 25 | 49152 | 0 | 3198 |
| Private buffer32 | 214 | 25 | 49152 | 0 | 3218 |

All25existing complete GPUfunctions/fullmetadata and12public host entries are
exact to the R584numerical producer. The added matched native has byte-identical
complete instructions/fullmetadata to the reached normal output shader. Both
retain160byte/12argument frames,64WMMA and two CTA barrier sites. Buffer code
emits exactly eight128bit code loads/four unsigned16bit scale loads; native
input global loads remain. Both have271low/carry address-add pairs: the resource
route does not remove all other pointer arithmetic. Fewer registers with more
packets is not occupancy, dynamic issue, bandwidth or speed evidence.

Four normal/ASan/UBSan/LSan tests pass. Each normal/sanitized run checks128valid
shape/alignment/arm bindings,2304pre-enqueue refusals,128sticky enqueue failures
and491520reached weight offsets against an independent original64bit expression.
Null/overflow/misalignment, exact tail grids and unchanged output-on-refusal pass.
These are CPUrecording/offset checks, not executed GPU arrays or device faults.

The initial ISAreader exits1because it expects a b16mnemonic suffix, while the
actual shader emits buffer_load_u16. Exact initial source/log/exit are retained;
the corrected reader validates the four unsigned16sites against complete ELF
bytes. No numerical object or accepted CPUtest is rebuilt. No dropped failure.

Local peak87C<98C, all GPUvisibility masked. Both objects are stream-hash-verified
in qualified-numerical-objects.tar.zst. No .157stage/job/GPUrun or throughput
claim;R584selected,MTPpaused. Next complete numerical/alignment/FP64/graph/
loaded-image and full-operator timing gate, before any shared-model admission.
Broader P01/P05and2300PP/37ARremain open;no unchanged IQ2retry or future grant.

[Receipt](../../../../../development/validation/qwen-output-q8-address-preparation-2026-10-30.json).
