<!-- SPDX-License-Identifier: MIT -->
# Original serial text source audit, 2026-10-08

Scope is the selected single-GPU affine4 Qwen text path at TensorFold pin
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`, recipe
`4c0dea8ebe93a1d445d6a716b5a38995ff6e9362`. References below are the independently
retained source under `third_party/tensorfold-v061-path/src/tensorfold/`.
This is a manual source review. No preparation, configuration, build, HOST,
sanitizer, SDK, GPU, model or remote command was run. Tests remain postponed
by the owner's explicit instruction.

## Graph table correction

Original `families/qwen4_exp/cuda/engine.py` constructs the serial Engine with
`max_rows=max(8, depth+1)`, then explicitly warms `depth+1` rows. Those are
different limits: the cache can capture additional request shapes lazily.

Native resources and `lie_cuda_qwen_serial_graphs_enable` already used the
correct maximum. The engine's advance metadata plan instead passed `depth+1`
to `lie_cuda_qwen_serial_graph_plan`. It understated the actual graph table
for depth below seven. The plan now takes `s.model.resources.max_rows`, the
same admitted resource geometry as attachment. The table still reserves
`buckets * max_rows * (2 + has_mtp)` entries. Startup warm remains `depth+1`;
no capture, numerical kernel, cache capacity or inference worker is added.

This changes the known HOST metadata envelope and may correctly refuse a
ceiling previously admitted using the smaller table. It does not change ABI
layout or persisted State, and is not a measured throughput improvement.
Depth/graph/MTP envelope checks remain part of the deferred grouped campaign.

## Reviewed source correspondence

The current [QMM/expert source review](CUDA-QMM-EXPERT-SOURCE-AUDIT.md)
compares complete selected numerical bodies directly and records the exact
native guards, actual serial MoE-prefill binding and declared compiler options.
It narrows source work; generated/numerical/performance gates remain deferred.

These rows identify the original control/storage decisions and selected native
bodies inspected. They do not certify every numerical operation or branch.

| Original body | Selected C source | Decisions reviewed |
| --- | --- | --- |
| `decode.Engine.__init__/twin` | `cuda_qwen_serial_resources_contract.c`, `cuda_qwen_serial_resources.c`, `cuda_qwen_buffers.c`, `cuda_qwen_slots.c` | At least eight main rows; separate prompt/draft buffers; primary main expert arithmetic uses `moe_prefill=True`; independent twin State shares main/prompt scratch and has no draft buffer or graphs. |
| `state.State` and original cache construction | `cuda_qwen_slots.c`, cache storage owner | Independent State arrays; decoder KV, index and pooled cache groups precede tail/history/MTP metadata. Main and twin caches remain independent. |
| `experts.Plan` | `cuda_qwen_buffers_contract.c` | Item allocation keeps the original sixteen-pair plan geometry even when the selected expert kernel uses sixty-four-row tiles. |
| `glue._embed` | `embedding.cu`, actual serial/collective enqueue | One group/one warp and `[rows,D/32]` grid restored, D2560/copy counts constant, same affine4 FMA/BF16 and group nonfinite refusal. Native warp redistribution and generated equivalence remain unqualified. |
| `glue._hc_writeback`, `hc_fused._write_norm` | `hc.cu`, `hc_write_norm.cu`, actual shared HC entries | Selected D2560/S4/slots11/partial constants and static mode loops; same ordered FMA/add/BF16/PSS. Mode0 exact-alias stores omitted; distinct HOUT copy and partial-mode fallback remain LIE additions. Uncompiled/unqualified. |
| `glue._rmsnorm/_add_streams/_attn_gate` | `rmsnorm.cu`, `attention.cu` | RMS G2560/G10240 and stream-add D2560 constant dispatch restored; reductions and launches unchanged. Attention gate source reviewed unchanged. Runtime/whole-model acceptance remains open. |
| `glue._hc_writeback/_hc_normed/_hc_act/_hc_reduce_act/_hc_mix/_rmsnorm/_add_streams` | `hc.cu`, `rmsnorm.cu`, private `bf16_vector.cuh` | Complete separate HC four-channel producers retain each channel's ordered arithmetic. Selected RMS eight-channel BF16/F32 producers, paired F32 normalization and packed addition/output follow retained current original RMS/add TTGIR/PTX. Two-byte alignment/odd RMS strides and reactive owners stay. Actual generated HC producer text was not read; generated/resource/math acceptance remains open. |
| `hc_upmix._upmix`, `hc_fused._write_norm`, `qmm._qmm_hcdown/_qmm_upmix` | `hc_prefill_upmix.cu`, `hc_write_norm.cu`, `hc_fused.cu` | Full original prefill MMA→BF16→blocked conversion before gate/mix, complete vector producers and direct grouped-layout sums; fused write/norm complete vector producers and selected decode constants. Existing byte qualification/fallback, grids/shared declarations and reactive ownership stay. Native decode staging/layout mappings remain explicit; actual generated/model/performance acceptance remains deferred. |
| Subsequent `hc_fused._write_norm` producer phases and HC rounded output | `hc_write_norm.cu`, `hc.cu`, `hc_prefill_upmix.cu`, private `bf16_vector.cuh` | Full PAD branch/partial/slot/H/scale producer phases precede consumers. Rounded BF16 output is packed directly and supplies the same F32 reductions. Actual archived original five-mode TTGIR, selected PTX0..3 and SASS0 passages guide this source; fixture slots9/parts3 does not qualify model slots11/SK32. Native generated/resource/math acceptance stays open. |
| Subsequent `qmm._qmm_hcdown/_qmm_upmix` complete decode producers | `hc_fused.cu`, private `bf16_vector.cuh` | Complete normalized vector4 shared by NORMED/MMA/XS; selected GPI2 ordered loops; whole rounded-UP/NORMED producers before gate/stream consumers; final retained BF16 group conversion. Padded inverse/zero-XS restored. Native packed parameters, staging and implicit register mappings remain explicit; uncompiled/unqualified. |
| Shared `qmm.prefill_matmul`, `qmm.cpp`, `qmm_prefill.cu` | `cuda_qmm_contract.c`, `kernels/cuda/qmm_prefill.cu` | Full group32 tile0..11 source dispatch and original padded-column copy bounds; selected default stays0. Subsequent source now shares setup through the pinned memory parent; checked failure/lifetime and installed acceptance remain explicit differences. |
| Shared `qmm.cu/qmm_frag.cuh` and family `split_for` | `kernels/cuda/qmm_decode.cu`, `qmm_frag.cuh`, QMM/HC contracts | Complete original helper body and selected group32 decode source correspondence; original LaneTile/architecture branches restored. Selected shape/slice policy reviewed; standalone sums, generic dispatch and installed numerical acceptance remain separate. |
| Family `gdn.cu` chain/replay, shared `gdn_prefill.cu/gdn.cu` and family `gdn_io.cu` | `gdn_decode.cu`, `gdn_prefill.cu`, `gdn_tree.cu`, `gdn_multi_io.cu` | Numerical bodies retain the original recurrence, prefetch, FMA/shuffle and dispatch geometry; explicit uniform guards and C launch/ownership replace ATen. The legacy single-sequence IO front derives contiguous row windows directly; multi IO retains original tables/windows. No current execution acceptance follows from source review. |
| `cuda/moe.py` and `experts.cuh/experts.cu/experts_prefill.cu` | `kernels/cuda/moe.cu`, grouped expert numerical ports, `src/cuda_moe.c`, `src/cuda_experts.c` | Selected NE512/TOPK10 static-loop/parallel-weight source restored; standalone combination restores512/128 and S11. Router retains selected D2560/NE513 constants and compiler-inferred warp grids/stages4/3, three/two buffers, shared swizzle and complete x4 operand loads. Common C17 setup reaches router, three grouped-prefill setters and two grouped-decode capacity queries through the parent loan; grouped admission/device/dispatch control is C17. Numerical bodies retain original arithmetic with fault handling; model remains pair-output/deferred HC blend. Capacity retains original max(1,occupancy)*SM and min(need,capacity); eager/per-parent initialization differs from lazy/process-static setup. Generated layout/ldmatrix/waits and installed setup/dispatch acceptance stay open. |
| `glue._ple_embed/_ple_gate/_ple_conv` | `kernels/cuda/ple.cu` | Selected heads16/DH160 word/vector/group-sum flow and D2560/S4/taps4/dilation3 constants; ordered per-component taps and BF16 boundaries retained. Complete-head nonfinite rejection differs explicitly. BF16 table/nonunit scaling are outside this slice; source is uncompiled/unrun. |
| `glue._attn_prep`, `attention._pool_block/_scores/_select/_select_tiles` | `attn_prep.cu`, `qsa_score.cu`, `qsa_select.cu` | Compile-time BITS0/8/MODE and selected ratio4/top512/IDW2052 restored; text/offset omit axis selection. Original partner rereads and independent normalization/BF16 boundaries now replace normalized-channel shuffles in preparation/pooling. Native four/eight-channel vector inputs preserve aligned4 loans and score arithmetic/layout. Existing absolute image history is a LIE contract addition; multi still admits text only. Launch streams/loans stay; current generated/numerical acceptance remains open. |
| `attention._chunk/_tile`, imported by `attn_multi` | `attention.cu`, actual native storage entry | Current BF16 kWidth2 order reaches serial storage/multi; vec8 shared sectors, complete Q/K/P fragments, BF16 P matrix stores/transposed V loads and V-before-QK preparation are restored in source. BF16 Q/K/V global vectors and two N32 K shared exchanges follow original multi PTX; accumulator rescale precedes P, denominator follows PV. KV8 restores complete raw-code/scale conversions, final-register FP32x2 dequantization, original Q/P vector reads and retired raw-space reuse for P, preserving kWidth4 order. Historical BF16 standalone stays separate. Actual address/register/pipeline/footprint, current serial/multi compiler specialization and new numerical acceptance remain open. |
| `engine.FlashNextEngine.__init__` | `cuda_qwen_serial_engine.c`, `cuda_qwen_serial_prompt_warm.c` | Table reads retire before State; conditional locks follow State; graph warm precedes synthetic prefill/reset and request creation. |
| `attention._merge_row`, imported by `attn_multi` | `attention.cu`, current storage/multi private `merge_row` | Complete warp+4*j/eight-channel producers, independent metadata, paired accumulation, shared denominator conversion and explicit division; full KV8 H32 shared/matrix pipeline and packed BF16 output. Unique denominator writers, padded divisor1 and finite guards are explicit native differences. Existing four-warp launch/reactive ownership stay; current generated/numerical/performance acceptance remains open. Legacy standalone merge stays separate. |
| `attention._select/_select_tiles/_block_keys` | `qsa_select.cu`, guarded shared callers | Original parallel histogram total/prefix/max/above-count digit formula and full-position leading cutoff bytes; native shared cross-warp sum/prefix/max now use parallel trees. Existing33-halving/register and four-pass/tiled policy, stable ties/listing/tail and guards stay. Native sentinel encoding/histogram lowering/layout remain explicit mappings; source is uncompiled/unrun and generated/model/performance acceptance stays open. |
| `graphs.Graphs` | `cuda_qwen_serial_graphs.c`, `cuda_qwen_serial.c`, `cuda_graph_context.c` | Main keys include rows, recurrent parity and context bucket; MTP keys use rows/context; staging precedes capture; graph table maximum and explicit warm count remain distinct. |
| `decode.warm` | `cuda_qwen_serial_prompt_warm.c` | Zero prompt of `min(prefill_rows+18+1, capacity)`, kept point one token before the end, greedy first sample, kept release and State reset. |
| `engine._limit` | `cuda_qwen_serial_request.c`, `cuda_qwen_serial_fallback.c` | Reply room reserves primary `depth+1`, including the no-draft twin; nonpositive output requests clamp to one. |
| `engine._resume/_start_from/_remember` | `cuda_qwen_serial_cache.c`, its contract | Longest strict prefix and first tie; retain ancestors plus selected hit; remove equal keys and retain the last three plus new entry. |
| `decode.prefill_begin/chunk/prefill` | `cuda_qwen_serial_prefill.c`, its contract, kept owner | Reset/restore and optional resumed MTP tail; chunk/stop/Cut decisions; final logits and residual clones before shifted MTP; full main commit, then boundary snapshot and kept callback. |
| `engine._decode/_serial` | `cuda_qwen_serial_request.c`, `cuda_qwen_serial_fallback.c` | Primary lookup and lazy twin construction outside prefill timing; branch invalidation inside primary timing; first callback/EOS/count-one return before decode. |
| `decode.serial_decode` | `cuda_qwen_serial_decode.c`, sample owner | Forward, grammar mask, sample at next absolute position, raw capture, commit, grammar advance and callback order; final device sync precedes end clock. |
| `decode.mtp_decode` | `cuda_qwen_serial_decode.c`, draft/sample owners | Initial draft, trimmed verification, capture before full accepted-prefix commit, grammar advance over hidden overshoot, bounded returned callbacks, end clock before final unused absorb. |
| `decode.DecodeResult.tokens_per_second` | `cuda_qwen_serial_decode.c` | TPS uses returned token count minus the prefill token, rather than the internal speculative overshoot count. |

## Remaining completion work and qualification

The subsequent [shared Triton FP32 source](CUDA-TRITON-F32-SOURCE.md)
replaces HC `__expf`/ordinary denominator division with the pinned NVIDIA
exp/full-div lowering, preserving the original caller BF16 boundaries. Existing
attention/PLE/router explicit math delegates to the same private helper;
original CUDA GDN/expert `expf` bodies stay. Actual installed math/contraction/
FTZ/resource and model/performance acceptance remains deferred. Frontend/Jinja
work is excluded from inference completion with identical prepared IDs.
The later normalization extraction shares native root/inverse-norm bodies
across HC/RMS/PLE and preparation/pooling, preserving their distinct existing
mean-rounding sequences; no new original generated correspondence is inferred.

The subsequent [paired raw HC executor](CUDA-HC-DECODE-PAIRED-SOURCE.md)
selects through actual guarded/unguarded wrappers. Its direct-load policy has
two outer GPI2 pairs, raw down H/SCALE/words and up ACT/words, current-group
normalization and explicit register retirement before g+4 refill. Tail waits
decrease to full drain. Public four-byte SCALE alignment keeps a bitwise async
fallback. Native optimized commit grouping and actual installed specialization
remain unaccepted; this source does not close whole-engine algorithmic or
performance gates.

The subsequent [HC operand/parameter/grid increment](CUDA-HC-DECODE-STAGING-SOURCE.md)
produces complete raw/B/A tiles before ordered MMAs, applies the retained
compiler reference's N-first down repetition to every associated producer/
writer and restores original grid axes. Post-dot parameters and up/mix XS
load directly into registers; selected parameter/XS stage scratch is omitted.
Actual outer-GPI2 prefetch versus native group-ring buffers/waits is still a
specific remaining source/installed-layout correspondence, not certified by
matching the kernel's requested stage count. Source is uncompiled/unrun.

The subsequent [tiled HC decode selection](CUDA-HC-DECODE-TILED-SOURCE.md)
replaces the selected original fused branch's cold fragment weights with actual
resident tiled down/up loans and unpadded parameters. The explicit raw nibble
register mapping and N324 stride/mask are present. Original XS/UP stay internal;
the shared C17 topology admits empty corresponding global spans, including
deferred writeback/guard validation. Graph/serial/collective and mixer source
bindings are present; staging/implicit compiler layout and all execution
acceptance remain deferred. Jinja and native prompt encoding are separate
client work and do not block same-prepared-token inference conversion.

The subsequent shared rotary source checkpoint gives `attn_prep.cu` and
`qsa_score.cu` one private `rope_math.cuh` helper. Position selection/shuffles,
native math binding, explicit F32 multiply/FMA and caller BF16 boundaries stay.
Pinned compiler text shows that approximate trig selection depends on LLVM
flags; actual original/native instruction/range/FTZ identity remains deferred.
[Exact shared source scope](CUDA-ROPE-SOURCE.md).

The checklist distinguishes source conversion from installed acceptance.
The whole numerical/launch audit is still open; reading constructor/request
controls does not establish full algorithmic parity. Actual reference-version
markers, TokenizerInfo and Triton cubins have not been prepared or installed by
the artifact-loader checkpoint. Its input and consumer bindings are present.
The [prefill launch audit](CUDA-QMM-PREFILL-V061.md) completes missing explicit
variants in source. The subsequent [C17 setup binding](KERNEL-SETUP.md) implements
once-per-parent QMM/router/grouped-prefill setter and grouped-decode capacity
reuse in source. GDN tree keeps its original per-launch variable-size setter.
Installed identity/lifetime and eager/lazy initialization acceptance remain open.

The benchmark's physical-token-ID interface still relies on original external
rendering/tokenization. It does not provide a native C text frontend or prove
HTTP original-model integration. Vision and the separately developed MTP work
require their own integration; serial MTP control bodies here do not qualify
that fork. EXL3, NVFP4, KV4 and TP execution are outside this selected baseline.

LIE also retains explicit resource ceilings, creator ownership, checked partial
retirement and numerical guard readbacks/completion observations. Those controls
must remain visible as additions to the original Python runtime. In particular,
the graph-warm guard frontier precedes the original final device barrier; it is
not evidence of faster inference. SDK launch/private-pool semantics, installed
CPU pow, full State/logit/token identity and matched cold/warm long-context
performance remain deferred acceptance gates. C17 control and reactive progress
alone do not imply faster GPU kernels.

[Conversion and integration checklist](ALGORITHM-PARITY.md#source-conversion-and-integration-checklist).
