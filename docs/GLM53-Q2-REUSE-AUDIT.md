<!-- SPDX-License-Identifier: MIT -->
# GLM5.3-Flash reuse acceptance audit

This is the current requirement map for [GLM53-Q2-REUSE](GLM53-Q2-REUSE.md).
The goal remains incomplete. A source connection, an unchanged numerical file,
a host fixture or a prior vector result does not qualify the complete optimized
Flash graph. Further GLM GPU trials remain held by the owner.

| Requirement | Authoritative current source/evidence | Current conclusion and remaining acceptance |
|---|---|---|
| Exclusive original antirez GLM5.3-Flash target | glm53.c, glm53_roles.def, captured original tensor catalog and reference-policy.json | Binder requires actual45 trunk/46 total, hidden4096,288/top8, KDA64×128, latent512/no RoPE and mixed stored formats. Ordinary GLM is outside scope. Original metadata/first response are saved; broad full-model quality is open. |
| Reuse matching Qwen quantized numerical bodies | qwen-quant-port.json, qwen-mmq-port.json; preparation verifiers | Selected15 vector and6 matrix files remain exact. Original vector operator checks are saved. Matrix grouping/packing/maps/head strides still require actual GPU output and model qualification. |
| C17 model/executor/state/resource ownership | session.c, prefill.inc, executor.c, batch_layout.c and private GPU C ABI | LIE owns graph, allocations, state and publication. HIP implements numerical bodies privately. No upstream executor/context/allocator or CPU model forward is introduced. |
| Genuine layer-wise prefill | prefill.inc and batch_graph host receipt | Blocks up to2048 execute all45 layers with shared causal state. No generic scalar matrix fallback occurs in the candidate. The last known token alone uses the vocabulary head. Actual optimized model execution remains unrun. |
| Shared activation preparation | paired Q/K, dense/shared/routed gate/up; qwen_mmq_wrapper.hip.inc | Matching projection families reuse one packing within an ordered group. Mixed families retain their own encoding. Actual grouped/ragged arithmetic and activation-quantizer quality remain unqualified. |
| Device expert maps and distinct down rows | Prefill routes begin/end and prepared ticket; decode.inc/decode_experts.hip.inc with original vectors; existing --decode-experts-only fixture | Prefill reuses one288-bank/top8 map; decode uses sanitized device IDs, shared gate/up packing and distinct down columns in existing scratch. Seven coupled original-vector comparisons include packing, ordered outputs and active-map refusal. Host lifetime/publication checks pass; all new GPU cases remain unrun and map/output/order/fault/retirement remains unqualified. |
| Flash router and expert epilogue | route_top8, swiglu_vector, experts_combine | Sigmoid/bias top8, lower-ID ties, original normalization/floor×2.5 and clamp10 remain explicit; eight slots and shared sum retain order. The complete routed path still needs quality/state evidence. |
| All direct non-MMQ roles | BF16 grouping and direct_batch.hip.inc; exact C17 role checks | Actual BF16 mHC/indexer, Q8 K128 low-rank and F32 router use grouped original-format arithmetic. No new stored quantization or implicit activation narrowing. Prepared GPU comparisons are unrun. |
| mHC transfer with original arithmetic | hc_split_body.hip.inc, hc_batch.hip.inc and retained source audit | Original20-pass split, zero-initialized collapse, separate RMS and ordered expansion are retained. Fused/grouped GPU arrays and full-model quality remain unqualified. |
| Genuine causal KDA | selected Flash KDA prefill port and query-association correction | One F32 convolution/recurrent frontier evolves over the suffix. Qwen GDN is not substituted. Whole/split original-GPU and independent recurrence checks are prepared, unrun. |
| Flash DSA pool/cache/selector | dsa_batch, original dsa.hip.inc, index_scores_prefill, index_select_batch and DSA-state/score receipts | F16 latent/pool, F32 tail, pool4 and each query's causal frontier are retained. Prefill scores share keys while mapping the original128-lane tree onto32 lanes; scalar/decode is unchanged. Signed top512 ordering/non-finite behavior remain explicit. CPU address checks pass; actual score/state/selection/output and future exclusion remain unqualified. |
| Attention reuse without new precision | dsa_attention_batch.hip.inc and paired-attention source/compiler receipt | Two prefill heads share each latent load while retaining independent original F32 dot/softmax/output order. Decode/control is unchanged. Larger per-CTA LDS/register use is recorded. No runtime gain, parity or model acceptance is claimed. |
| Inference dependency and cancellation control | scoped actual C17 prefill/decode graphs, GPU complete/scope_end, pending logits/frontier publication; publication regression receipt | FIFO queues dependencies and drains before candidate publication. Decode removes intermediate route D2H. Prefill now matches its final cancellation check after finite/identity validation, correcting a native failing regression. Four final-boundary concurrent-cancel/identity cases preserve all outputs/frontiers and poison state. Host controls pass; actual GPU fault retirement, cancellation latency, C1 speed and concurrency gains remain distinct unqualified hypotheses. |
| Correct phase dispatch | step_phase/session_prefill; saved phase contract; mixed-phase shared-frontier host receipt | A one-token prefill tail remains prefill; Q2 four-row vector down is decode-only. Mixed calls retain34 KDA/11 DSA bindings across2048 and pool4 with exact committed/visible positions; all101 mock handles are distinct/fixed and context-full refusal is atomic. These host checks qualify no actual numerical state bytes. Speculative verification/MTP remain unsupported; GPU qualification of the new graph is open. |
| Bounded reusable resources | batch_layout.c, deferred_workspace_bytes, saved layout/resource receipts |44 workspace buffers total3018642180 bytes at2048/131072. Persistent state, host staging/registration and kernel LDS remain separate. Integer capacity through1M is not real fit or serving acceptance. |
| Existing canonical benchmark | ExistingBench.cmake, frozen333-file manifest, original2048 input and saved native receipt | No new benchmark tool or token/chunk/reference substitution. Latest measured partial graph remains PP8.885479445/TG3.775221353; the optimized batch graph has no new rate. Canonical performance follows permitted actual qualification. |
| Preserve model quality | original-weight answers and saved128-token continuations; prepared independent references | Matching a newer Q8 control is not no-degradation proof. Q8_1/Q8 matrix activation packing differs from F32. Independent full-model quality/state/continuation remains required before promotion. |
| Owner machines and persistent worktree | source branch/evidence and current ownership declarations | Local persistent feature worktree only. No GPU/remote/model access or new lease/window/reservation in these source turns; OWN NONE on every host. No remote cleanup or foreign resource mutation. |

Source scope also remains distinct from the shared executor's other features.
GLM HTTP wiring, tool/constrained templates, prefix/state transfer, MTP, vision,
sampling beyond the admitted greedy path and multisequence serving are still
explicitly absent or deferred in the GLM provider. The general LIE server's
capabilities do not prove those GLM paths. They are not silently replaced with
a new benchmark tool or an ordinary GLM engine.

The next required evidence is actual component output/state and independent
model acceptance after source alignment and permitted coordinated admission.
Saved controls are retained, not rerun merely because a new source slice builds.
Any performance comparison uses the existing unchanged benchmark and recorded
input, timed scope, phase, cache history, sampling and concurrency.
