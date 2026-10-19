/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_GPU_INTERNAL_H
#define LIE_GLM53_GPU_INTERNAL_H
#include "lie/executor.h"
#include "qwen_mmq_internal.h"
#include "qwen_routed_internal.h"
#include "qwen_dense_internal.h"
#include "mha_internal.h"
#include "latent_prefill_internal.h"
#include "batch_internal.h"
#ifdef __cplusplus
extern "C" {
#endif
int lie_glm53_bf16_matrix_launch(void *,float *,const void *,const float *,
    unsigned,unsigned,unsigned);
int lie_glm53_router_matrix_launch(void *,float *,const void *,const float *,
    unsigned,unsigned,unsigned);
/* Private numerical shim, not an executor/provider or a GPU admission grant.
 * Single calling thread. Operations complete before success outside an explicit
 * submission scope. Inside it, success admits ordered device work; scope_end,
 * host transfer or close completes it. A device failure poisons the context;
 * scope_end may drain an admitted scope, then only close is permitted. No global stream,
 * CPU-forward fallback or default device reset. Model registration is an
 * explicit operation under caller admission, never implicit at GPU open. */
/* A failed open may publish a partial owner for explicit checked close.
 * Failed close retains the exact owner/queue/registration handles. */
typedef struct lie_glm53_gpu lie_glm53_gpu;
typedef struct lie_glm53_gpu_buffer lie_glm53_gpu_buffer;
/* Experimental BF16 matrix, three transient activation terms, no allocation.
 * Original weights and F32 input remain immutable. Accumulation order changes. */
lie_status lie_glm53_gpu_bf16_matrix(lie_glm53_gpu *,lie_glm53_gpu_buffer *,
    const lie_glm53_gpu_buffer *,uint32_t,uint32_t,const lie_glm53_gpu_buffer *,
    uint32_t,lie_error *);
lie_status lie_glm53_gpu_router_matrix(lie_glm53_gpu *,lie_glm53_gpu_buffer *,
    const lie_glm53_gpu_buffer *,uint32_t,uint32_t,const lie_glm53_gpu_buffer *,
    uint32_t,lie_error *);
typedef struct lie_glm53_dense_projection {
    lie_glm53_gpu_buffer *out;
    const lie_glm53_gpu_buffer *weights;
} lie_glm53_dense_projection;
lie_status lie_glm53_gpu_qwen_dense(lie_glm53_gpu *,const lie_glm53_dense_plan *,
    lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *input,
    const lie_glm53_dense_projection *,uint32_t count,lie_error *);
lie_status lie_glm53_gpu_qwen_dense_kda_half(lie_glm53_gpu *,
    const lie_glm53_dense_plan *,lie_glm53_gpu_buffer *scratch,
    const lie_glm53_gpu_buffer *input,const lie_glm53_dense_projection *,
    uint32_t count,lie_error *);
lie_status lie_glm53_gpu_qwen_dense_prepared(lie_glm53_gpu *,
    const lie_glm53_dense_plan *,const lie_glm53_gpu_buffer *packed,
    const lie_glm53_dense_projection *,lie_error *);
lie_status lie_glm53_gpu_q8_reconstruct(lie_glm53_gpu *,
    const lie_glm53_q8_recon_plan *,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *weights,const lie_glm53_gpu_buffer *input,
    lie_glm53_gpu_buffer *workspace,lie_error *);
lie_status lie_glm53_gpu_open(lie_glm53_gpu **, lie_error *);
lie_status lie_glm53_gpu_close(lie_glm53_gpu **, lie_error *);
/* No nesting. Buffers must remain alive through end even after a launch,
 * validation or cancellation error. Reads/writes always complete before return;
 * end drains all admitted work, including a poisoned context. C17 owns the
 * submission policy and publishes no state/logits before completion. */
lie_status lie_glm53_gpu_scope_begin(lie_glm53_gpu *, lie_error *);
lie_status lie_glm53_gpu_scope_end(lie_glm53_gpu *, lie_error *);
lie_status lie_glm53_gpu_alloc(lie_glm53_gpu *, size_t, lie_glm53_gpu_buffer **, lie_error *);
lie_status lie_glm53_gpu_write(lie_glm53_gpu *, lie_glm53_gpu_buffer *, const void *, size_t, lie_error *);
lie_status lie_glm53_gpu_read(lie_glm53_gpu *, const lie_glm53_gpu_buffer *, void *, size_t, lie_error *);
/* Enqueue D2H within an active scope. The host destination is valid only after
 * scope_end; callers retain it and the source buffer until then. */
lie_status lie_glm53_gpu_read_deferred(lie_glm53_gpu *, const lie_glm53_gpu_buffer *, void *, size_t, lie_error *);
/* Borrowed subrange of an owned allocation. Shares its lifetime; no new device
 * allocation. Read-only mapped weights cannot be used as mutable output. */
lie_status lie_glm53_gpu_view(lie_glm53_gpu *, lie_glm53_gpu_buffer *, size_t, size_t,
                            lie_glm53_gpu_buffer **, lie_error *);
/* Explicit host mapping registration. Caller keeps the original read-only
 * mapping alive until GPU close has completed. Only called under GPU admission. */
lie_status lie_glm53_gpu_register(lie_glm53_gpu *, const void *, size_t,
                                lie_glm53_gpu_buffer **, lie_error *);
lie_status lie_glm53_gpu_copy(lie_glm53_gpu *, lie_glm53_gpu_buffer *,
                            const lie_glm53_gpu_buffer *, size_t, lie_error *);
/* Original GGUF weights, ne[0] contiguous. For rank3, bank selects one matrix.
 * AR BF16 projections retain F32 activations; explicit bf16_x rounds them for
 * a separately selected BF16 activation path. Never changes stored weights. */
lie_status lie_glm53_gpu_matvec(lie_glm53_gpu *, lie_glm53_gpu_buffer *,
    const lie_glm53_gpu_buffer *, uint32_t type, uint32_t columns, uint32_t rows,
    uint32_t banks, uint32_t bank, const lie_glm53_gpu_buffer *, int bf16_x, lie_error *);
/* Fixed original BF16 mHC 16384->24 vector candidate. F32 inputs, original
 * lane/FMA/reduction order; one wave per row, no scratch or narrowing.
 * Selected by the explicit C17 DECODE mHC roles, never by PREFILL length. */
lie_status lie_glm53_gpu_hc_decode(lie_glm53_gpu *,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *weights,const lie_glm53_gpu_buffer *x,lie_error *);
/* Explicit unqualified Qwen numerical candidate, not the default graph.
 * Original IQ2_XXS/Q2_K/Q4_K/Q8_0 weights; its original Q8_1 activation preparation
 * changes the F32 scalar baseline arithmetic and needs GLM qualification.
 * Scratch requires columns/32*36+4 bytes, disjoint from inputs/output.
 * rows_per_wave=1 is the copied control; 4 uses retained Q2 row grouping.
 * Widths are multiples of256, plus actual K128 only for Q8_0. Scratch,
 * input, output and weight bases require natural4-byte alignment. */
lie_status lie_glm53_gpu_qwen_matvec(lie_glm53_gpu *, lie_glm53_gpu_buffer *out,
    lie_glm53_gpu_buffer *scratch, const lie_glm53_gpu_buffer *weights,
    uint32_t type, uint32_t columns, uint32_t rows, uint32_t banks,
    uint32_t bank, const lie_glm53_gpu_buffer *x, uint32_t rows_per_wave,
    lie_error *);
/* An explicit bounded group shares one prepared input. All descriptors and
 * aliases are checked before any launch; one completion covers the group.
 * Inputs, scratch, outputs and weights must not overlap a live expert map.
 * Disjoint vector work may share its FIFO scope. All refusals precede packing.
 * No pointer-based activation cache survives this call. Original GGUF weight
 * types may differ; input width/encoding must match. At most16 projections. */
typedef struct lie_glm53_qwen_projection {
    lie_glm53_gpu_buffer *out;
    const lie_glm53_gpu_buffer *weights;
    uint32_t type, rows, banks, bank, rows_per_wave;
} lie_glm53_qwen_projection;
lie_status lie_glm53_gpu_qwen_matvecs(lie_glm53_gpu *,
    lie_glm53_gpu_buffer *scratch, const lie_glm53_gpu_buffer *x,
    uint32_t columns, const lie_glm53_qwen_projection *, uint32_t count,
    lie_error *);
/* Same validated group contract, explicitly selected only in DECODE. The
 * experimental Q8 pipeline keeps one-token PREFILL vocabulary heads separate. */
lie_status lie_glm53_gpu_qwen_matvecs_decode(lie_glm53_gpu *,
    lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *x,
    uint32_t columns,const lie_glm53_qwen_projection *,uint32_t count,
    lie_error *);
/* Deterministic greedy reduction over contiguous F32 logit rows. Writes two
 * I32 values per row: lowest-index argmax, then non-finite flag. */
lie_status lie_glm53_gpu_argmax(lie_glm53_gpu *,lie_glm53_gpu_buffer *result,
    const lie_glm53_gpu_buffer *logits,uint32_t width,uint32_t rows,lie_error *);
/* Explicit scoped Flash decode candidate. Reuses existing batch buffers,
 * original MMVQ bodies and scalar epilogues. Safe IDs and sticky fault stay
 * on device; caller checks fault after drain before publishing logits/frontier. */
lie_status lie_glm53_gpu_qwen_decode_experts(lie_glm53_gpu *,
    lie_glm53_gpu_buffer *const b[GB_BUFFERS],lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *shared,const lie_glm53_gpu_buffer *input,
    const lie_glm53_gpu_buffer *ids,const lie_glm53_gpu_buffer *route_weights,
    const lie_glm53_gpu_buffer *const weights[3],lie_error *);
/* Decode-only Q8_0 DSA head candidate,64 independent [M,K] matrices.
 * K/M must be256/512 or512/256. Reuses existing batch scratch:64*(K/32)*36
 * packed bytes followed by64 identity IDs. No allocation/map replacement;
 * original Q8_1 activation arithmetic remains explicitly unqualified. */
lie_status lie_glm53_gpu_qwen_decode_heads(lie_glm53_gpu *,
    lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *scratch,
    const lie_glm53_gpu_buffer *weights,const lie_glm53_gpu_buffer *input,
    uint32_t columns,uint32_t rows,lie_error *);
/* Explicit matrix numerical candidate. Reconstructs the canonical C17 layout
 * and checks every extent/alias before mutation. Scratch is caller-owned and
 * reusable only after completed consumption. This is a multi-token matrix
 * operation, not a session prefill implementation or inference qualification. */
lie_status lie_glm53_gpu_qwen_mmq(lie_glm53_gpu *,
    const lie_glm53_mmq_plan *,lie_glm53_gpu_buffer *out,
    lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *weights,
    const lie_glm53_gpu_buffer *input,const lie_glm53_gpu_buffer *ids,
    lie_error *);
/* An explicit ordered map lifetime inside an owned submission scope. Epoch
 * tickets cannot survive map replacement/end/scope completion or change owner.
 * They are not a pointer-keyed activation cache. Scope failure drains and
 * retires the ticket; buffers remain owned until close. */
typedef struct lie_glm53_gpu_routes_ticket {
    const lie_glm53_gpu *owner;
    uint64_t epoch;
} lie_glm53_gpu_routes_ticket;
static inline int lie_glm53_routes_ticket_valid(const lie_glm53_gpu *owner,
    const lie_glm53_gpu_routes_ticket *ticket,uint64_t epoch,int active) {
    return owner && ticket && active && epoch && ticket->owner==owner && ticket->epoch==epoch;
}
lie_status lie_glm53_gpu_routes_begin(lie_glm53_gpu *,lie_glm53_gpu_buffer *maps,
    const lie_glm53_gpu_buffer *ids,uint32_t tokens,uint32_t experts,uint32_t slots,
    lie_glm53_gpu_routes_ticket *,lie_error *);
lie_status lie_glm53_gpu_routes_end(lie_glm53_gpu *,const lie_glm53_gpu_routes_ticket *,lie_error *);
typedef struct lie_glm53_mmq_projection {
    lie_glm53_mmq_plan plan;
    lie_glm53_gpu_buffer *out;
    const lie_glm53_gpu_buffer *weights;
} lie_glm53_mmq_projection;
/* All extents/aliases checked before mutation. One packed input per encoding
 * family and one completion for at most16 independent projections. Routed
 * groups require a live explicit ticket; unique inputs use dst as source map. */
lie_status lie_glm53_gpu_qwen_mmq_group(lie_glm53_gpu *,lie_glm53_gpu_buffer *scratch,
    const lie_glm53_gpu_buffer *input,const lie_glm53_mmq_projection *,uint32_t count,
    const lie_glm53_gpu_routes_ticket *,lie_error *);
lie_status lie_glm53_gpu_qwen_mmq_kda_half(lie_glm53_gpu *,
    lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *input,
    const lie_glm53_mmq_projection *,uint32_t count,lie_error *);
/* Compact paired IQ2 + Flash clamp/SwiGLU + scaled Q2. Requires a live
 * route ticket. All views are checked before any scratch or output write. */
lie_status lie_glm53_gpu_qwen_routed(lie_glm53_gpu *,const lie_glm53_routed_plan *,
    lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *mid,lie_glm53_gpu_buffer *scratch,
    const lie_glm53_gpu_buffer *input,const lie_glm53_gpu_buffer *gate,
    const lie_glm53_gpu_buffer *up,const lie_glm53_gpu_buffer *down,
    const lie_glm53_gpu_routes_ticket *,lie_error *);
lie_status lie_glm53_gpu_qwen_routed_projections(lie_glm53_gpu *,const lie_glm53_routed_plan *,
    lie_glm53_gpu_buffer *gate_out,lie_glm53_gpu_buffer *up_out,
    lie_glm53_gpu_buffer *prepared,const lie_glm53_gpu_buffer *input,
    const lie_glm53_gpu_buffer *gate,
    const lie_glm53_gpu_buffer *up,const lie_glm53_gpu_routes_ticket *,lie_error *);
lie_status lie_glm53_gpu_embedding(lie_glm53_gpu *, lie_glm53_gpu_buffer *,
    const lie_glm53_gpu_buffer *, uint32_t type, uint32_t width,
    uint32_t vocab, uint32_t token, lie_error *);
/* MTP input fusion: output is [first | second], both F32 vectors of width. */
lie_status lie_glm53_gpu_concat(lie_glm53_gpu *,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *first,const lie_glm53_gpu_buffer *second,
    uint32_t width,lie_error *);
lie_status lie_glm53_gpu_concat_batch(lie_glm53_gpu *,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *first,const lie_glm53_gpu_buffer *second,
    uint32_t width,uint32_t tokens,lie_error *);
/* MTP prompt shift: row zero consumes carry, later rows consume the previous
 * target row; save the last shifted row as pending and update carry on-stream. */
lie_status lie_glm53_gpu_shift_hidden(lie_glm53_gpu *,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *target_rows,lie_glm53_gpu_buffer *carry,
    lie_glm53_gpu_buffer *pending,uint32_t width,uint32_t tokens,lie_error *);
lie_status lie_glm53_gpu_rms(lie_glm53_gpu *, lie_glm53_gpu_buffer *,
    const lie_glm53_gpu_buffer *, const lie_glm53_gpu_buffer *weight,
    uint32_t width, float epsilon, lie_error *);
/* Round an F32 activation through the source model's F16 output dtype. */
lie_status lie_glm53_gpu_round_half(lie_glm53_gpu *,lie_glm53_gpu_buffer *,
    uint32_t elements,lie_error *);
lie_status lie_glm53_gpu_swiglu(lie_glm53_gpu *, lie_glm53_gpu_buffer *,
    const lie_glm53_gpu_buffer *, const lie_glm53_gpu_buffer *, uint32_t width,
    float limit, lie_error *);
lie_status lie_glm53_gpu_add(lie_glm53_gpu *, lie_glm53_gpu_buffer *,
    const lie_glm53_gpu_buffer *, const lie_glm53_gpu_buffer *, uint32_t width,
    float b_scale, lie_error *);
/* Four-stream mHC, learned coefficients and 20 Sinkhorn rounds. Split has24
 * values (pre4/post4/comb16); residual is[4,width]. No residual alias on expand. */
lie_status lie_glm53_gpu_hc_split(lie_glm53_gpu *, lie_glm53_gpu_buffer *,
    const lie_glm53_gpu_buffer *mix, const lie_glm53_gpu_buffer *scale,
    const lie_glm53_gpu_buffer *base, lie_error *);
lie_status lie_glm53_gpu_hc_split_collapse_decode(lie_glm53_gpu *,
    lie_glm53_gpu_buffer *collapsed, lie_glm53_gpu_buffer *split,
    const lie_glm53_gpu_buffer *residual, const lie_glm53_gpu_buffer *mix,
    const lie_glm53_gpu_buffer *scale, const lie_glm53_gpu_buffer *base,
    lie_error *);
lie_status lie_glm53_gpu_hc_collapse(lie_glm53_gpu *, lie_glm53_gpu_buffer *,
    const lie_glm53_gpu_buffer *residual, const lie_glm53_gpu_buffer *split,
    uint32_t width, int mean, lie_error *);
lie_status lie_glm53_gpu_hc_expand(lie_glm53_gpu *, lie_glm53_gpu_buffer *,
    const lie_glm53_gpu_buffer *block, const lie_glm53_gpu_buffer *residual,
    const lie_glm53_gpu_buffer *split, uint32_t width, lie_error *);
lie_status lie_glm53_gpu_hc_repeat(lie_glm53_gpu *, lie_glm53_gpu_buffer *,
    const lie_glm53_gpu_buffer *, uint32_t width, lie_error *);
/* GLM sigmoid router:288 experts/top8, bias affects selection only; lower ID
 * wins ties, selected probabilities normalized with floor2^-14 and scale2.5. */
lie_status lie_glm53_gpu_route(lie_glm53_gpu *, lie_glm53_gpu_buffer *ids,
    lie_glm53_gpu_buffer *weights, const lie_glm53_gpu_buffer *logits,
    const lie_glm53_gpu_buffer *bias, lie_error *);
lie_status lie_glm53_gpu_project_heads(lie_glm53_gpu *, lie_glm53_gpu_buffer *,
    const lie_glm53_gpu_buffer *, uint32_t type, uint32_t columns, uint32_t rows,
    uint32_t heads, const lie_glm53_gpu_buffer *, lie_error *);
/* Original GLM no-RoPE DSA:512 latent values stored in F16, index keys128 in
 * F16, pool4 with layer norm epsilon1e-6, top512 pools plus up to3 tail tokens.
 * Context/frontier checked before mutation. Attention scale=1/sqrt(256). */
lie_status lie_glm53_gpu_store_latent(lie_glm53_gpu *, lie_glm53_gpu_buffer *,
    const lie_glm53_gpu_buffer *, uint32_t position, uint32_t capacity, lie_error *);
lie_status lie_glm53_gpu_pool(lie_glm53_gpu *, lie_glm53_gpu_buffer *pool,
    lie_glm53_gpu_buffer *tail, const lie_glm53_gpu_buffer *raw_key,
    const lie_glm53_gpu_buffer *gate, const lie_glm53_gpu_buffer *norm,
    const lie_glm53_gpu_buffer *bias, const lie_glm53_gpu_buffer *ape_bf16,
    uint32_t position, uint32_t capacity, lie_error *);
lie_status lie_glm53_gpu_index(lie_glm53_gpu *, lie_glm53_gpu_buffer *selected,
    lie_glm53_gpu_buffer *scores, const lie_glm53_gpu_buffer *pool,
    const lie_glm53_gpu_buffer *q, const lie_glm53_gpu_buffer *weights,
    uint32_t visible, uint32_t capacity, lie_error *);
/* Original score arithmetic followed by the existing parallel causal selector.
 * Decode-only session dispatch; no new allocation, cache change or precision.
 * The original lie_glm53_gpu_index entry remains the numerical control. */
lie_status lie_glm53_gpu_index_decode(lie_glm53_gpu *, lie_glm53_gpu_buffer *selected,
    lie_glm53_gpu_buffer *scores, const lie_glm53_gpu_buffer *pool,
    const lie_glm53_gpu_buffer *q, const lie_glm53_gpu_buffer *weights,
    uint32_t visible, uint32_t capacity, lie_error *);
/* Private candidate and original-body numerical reference over score fixtures.
 * No scoring, pool/cache mutation or allocation. Production batch uses the
 * parallel candidate; optimized decode reuses it for one causal query.
 * Non-finite rows retain the original strict-comparison selection semantics. */
lie_status lie_glm53_gpu_index_select_batch(lie_glm53_gpu *,
    lie_glm53_gpu_buffer *selected,lie_glm53_gpu_buffer *scores,
    uint32_t position,uint32_t capacity,uint32_t tokens,lie_error *);
lie_status lie_glm53_gpu_index_select_batch_reference(lie_glm53_gpu *,
    lie_glm53_gpu_buffer *selected,lie_glm53_gpu_buffer *scores,
    uint32_t position,uint32_t capacity,uint32_t tokens,lie_error *);
lie_status lie_glm53_gpu_latent_attention(lie_glm53_gpu *, lie_glm53_gpu_buffer *,
    const lie_glm53_gpu_buffer *qk_low, const lie_glm53_gpu_buffer *latent,
    const lie_glm53_gpu_buffer *selected, uint32_t visible, uint32_t capacity,
    lie_error *);
/* Experimental Kyojin-shaped decode split: 16 selected-key partitions per
 * head, caller-owned F32 (m,l,acc) scratch, then one online-softmax combine.
 * The original F16 latent cache and selected IDs remain unchanged. */
enum { LIE_GLM53_DSA_DECODE_SPLITS=16 };
#define LIE_GLM53_DSA_DECODE_SCRATCH_BYTES (64u*LIE_GLM53_DSA_DECODE_SPLITS*(512u+2u)*4u)
lie_status lie_glm53_gpu_latent_attention_split(lie_glm53_gpu *,
    lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *qk_low,
    const lie_glm53_gpu_buffer *latent,const lie_glm53_gpu_buffer *selected,
    lie_glm53_gpu_buffer *scratch,uint32_t visible,uint32_t capacity,lie_error *);
/* All buffers belong to the context; close frees them. Kernels mutate only
 * OUT, CONV and STATE. Exact buffer extents and non-aliasing are checked before
 * launch. A call is one causal token, never a batch of consecutive tokens. */
enum { GLM_KDA_OUT, GLM_KDA_CONV, GLM_KDA_STATE,
       GLM_KDA_Q, GLM_KDA_K, GLM_KDA_V, GLM_KDA_GATE, GLM_KDA_BETA, GLM_KDA_OUT_GATE,
       GLM_KDA_Q_CONV, GLM_KDA_K_CONV, GLM_KDA_V_CONV, GLM_KDA_A_LOG,
       GLM_KDA_DT_BIAS, GLM_KDA_OUT_NORM, GLM_KDA_BUFFERS };
lie_status lie_glm53_gpu_kda(lie_glm53_gpu *, lie_glm53_gpu_buffer *const *, uint32_t heads, lie_error *);
/* One causal suffix, not independent request rows. OUT/Q/K/V/GATE are
 * [tokens,heads,128]; beta[ tokens,heads ]. CONV and STATE are a single
 * shared frontier (9*projection and128*projection F32 respectively).
 * Q/K/V/GATE are mutable preparation scratch; persistent state remains F32.
 * Q normalization multiplies its two scale factors before the query value,
 * matching the original decode association; GPU byte parity is still open.
 * Every extent/alias is checked before any state mutation, then three ordered
 * kernels execute. Public session/frontier publication remains caller-owned.
 * Numerical, whole-model and performance acceptance remain unqualified. */
lie_status lie_glm53_gpu_kda_prefill(lie_glm53_gpu *,
    lie_glm53_gpu_buffer *const *,lie_glm53_gpu_buffer *conv_history,
    lie_glm53_gpu_buffer *state_history,uint32_t heads,uint32_t tokens,
    lie_error *);
/* Private chunk candidate: OUT/CONV/STATE and caller-owned scratch mutate.
 * Original projected Q/K/V/GATE are read-only; no model dispatch yet. */
lie_status lie_glm53_gpu_kda_chunk(lie_glm53_gpu *,
    lie_glm53_gpu_buffer *const *,lie_glm53_gpu_buffer *scratch,
    uint32_t heads,uint32_t tokens,lie_error *);
lie_status lie_glm53_gpu_kda_chunk_packed(lie_glm53_gpu *,
    lie_glm53_gpu_buffer *const *,lie_glm53_gpu_buffer *scratch,
    lie_glm53_gpu_buffer *packed,uint32_t heads,uint32_t tokens,lie_error *);
lie_status lie_glm53_gpu_kda_chunk_half(lie_glm53_gpu *,
    lie_glm53_gpu_buffer *const *,lie_glm53_gpu_buffer *scratch,
    uint32_t heads,uint32_t tokens,lie_error *);
lie_status lie_glm53_gpu_kda_chunk_packed_half(lie_glm53_gpu *,
    lie_glm53_gpu_buffer *const *,lie_glm53_gpu_buffer *scratch,
    lie_glm53_gpu_buffer *packed,uint32_t heads,uint32_t tokens,lie_error *);
/* Private multi-token primitives. Inputs/outputs are token-major F32; original
 * weight types and existing reduction bodies remain unchanged. T=1..2048.
 * A whole causal suffix is admitted before state mutation. No host expert
 * selection transfers, descriptor growth or allocation in the layer graph. */
lie_status lie_glm53_gpu_matrix_batch(lie_glm53_gpu *,lie_glm53_gpu_buffer *,
    const lie_glm53_gpu_buffer *,uint32_t type,uint32_t k,uint32_t m,
    uint32_t heads,const lie_glm53_gpu_buffer *,uint32_t tokens,lie_error *);
/* Original Q8_0 K128 low-rank and F32 router weights, F32 activations.
 * Four-token grouping reuses one decoded weight with the unchanged lane+32
 * FMA sequence and descending warp sum. No MMQ K-padding, weight conversion,
 * activation narrowing or allocation. Scalar decode remains unchanged. */
lie_status lie_glm53_gpu_direct_batch(lie_glm53_gpu *,lie_glm53_gpu_buffer *,
    const lie_glm53_gpu_buffer *,uint32_t type,uint32_t k,uint32_t m,
    const lie_glm53_gpu_buffer *,uint32_t tokens,lie_error *);
/* Selected Qwen Q8_0 MMQ over head channels. Preserves [T,H,K/M] without a
 * transpose; packed scratch and owned buffers live through ordered completion.
 * Exact extents, alignment and aliases are checked before the first launch. */
lie_status lie_glm53_gpu_qwen_heads(lie_glm53_gpu *,const lie_glm53_mmq_heads_plan *,
    lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *scratch,
    const lie_glm53_gpu_buffer *weights,const lie_glm53_gpu_buffer *input,lie_error *);
lie_status lie_glm53_gpu_embedding_batch(lie_glm53_gpu *,lie_glm53_gpu_buffer *,
    const lie_glm53_gpu_buffer *,const lie_glm53_gpu_buffer *,uint32_t tokens,lie_error *);
lie_status lie_glm53_gpu_rms_batch(lie_glm53_gpu *,lie_glm53_gpu_buffer *,
    const lie_glm53_gpu_buffer *,const lie_glm53_gpu_buffer *,uint32_t width,
    uint32_t tokens,lie_error *);
lie_status lie_glm53_gpu_swiglu_batch(lie_glm53_gpu *,lie_glm53_gpu_buffer *,
    const lie_glm53_gpu_buffer *,const lie_glm53_gpu_buffer *,uint32_t elements,lie_error *);
enum {GLM_HC_SPLIT_BATCH,GLM_HC_COLLAPSE_BATCH,GLM_HC_EXPAND_BATCH,GLM_HC_REPEAT_BATCH,
      GLM_HC_LAST_MEAN,GLM_HC_MEAN_BATCH};
lie_status lie_glm53_gpu_hc_batch(lie_glm53_gpu *,uint32_t operation,
    lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *a,
    const lie_glm53_gpu_buffer *b,const lie_glm53_gpu_buffer *c,
    uint32_t tokens,lie_error *);
/* Original BF16 mHC and DSA indexer projections of F32 token rows. Groups
 * four tokens in registers; each lane retains its original +32 FMA sequence.
 * K<=16384/multiple32, M<=4096; actual roles/shapes are admitted by C17. */
lie_status lie_glm53_gpu_bf16_batch(lie_glm53_gpu *,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *weights,uint32_t k,uint32_t m,const lie_glm53_gpu_buffer *input,
    uint32_t tokens,lie_error *);
/* Exact original24 split coefficients plus ordered four-stream collapse.
 * Shared coefficients are published for subsequent expansion in the same
 * stream. OUT/residual require16-byte alignment; other buffers4-byte.
 * Complete extent/owner/alias checks precede any output mutation. */
lie_status lie_glm53_gpu_hc_pre_batch(lie_glm53_gpu *,lie_glm53_gpu_buffer *out,
    lie_glm53_gpu_buffer *split,const lie_glm53_gpu_buffer *mix,
    const lie_glm53_gpu_buffer *residual,const lie_glm53_gpu_buffer *scale,
    const lie_glm53_gpu_buffer *base,uint32_t tokens,lie_error *);
lie_status lie_glm53_gpu_hc_fused_prefill(lie_glm53_gpu *,lie_glm53_gpu_buffer *out,
    lie_glm53_gpu_buffer *split,lie_glm53_gpu_buffer *scratch,
    const lie_glm53_gpu_buffer *residual,const lie_glm53_gpu_buffer *fn,
    const lie_glm53_gpu_buffer *scale,const lie_glm53_gpu_buffer *base,
    const lie_glm53_gpu_buffer *norm,uint32_t tokens,lie_error *);
lie_status lie_glm53_gpu_hc_apply_fused_prefill(lie_glm53_gpu *,
    lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *split_inout,
    const lie_glm53_gpu_buffer *residual,const lie_glm53_gpu_buffer *block,
    const lie_glm53_gpu_buffer *fn,const lie_glm53_gpu_buffer *scale,
    const lie_glm53_gpu_buffer *base,const lie_glm53_gpu_buffer *norm,
    uint32_t tokens,lie_error *);
lie_status lie_glm53_gpu_hc_fused_decode(lie_glm53_gpu *,
    lie_glm53_gpu_buffer *collapsed,lie_glm53_gpu_buffer *split,
    lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *residual,
    const lie_glm53_gpu_buffer *fn,const lie_glm53_gpu_buffer *scale,
    const lie_glm53_gpu_buffer *base,lie_error *);
lie_status lie_glm53_gpu_route_batch(lie_glm53_gpu *,lie_glm53_gpu_buffer *ids,
    lie_glm53_gpu_buffer *weights,lie_glm53_gpu_buffer *fault,
    const lie_glm53_gpu_buffer *logits,const lie_glm53_gpu_buffer *bias,
    uint32_t tokens,lie_error *);
lie_status lie_glm53_gpu_combine_batch(lie_glm53_gpu *,lie_glm53_gpu_buffer *,
    const lie_glm53_gpu_buffer *experts,const lie_glm53_gpu_buffer *weights,
    const lie_glm53_gpu_buffer *shared,uint32_t tokens,lie_error *);
lie_status lie_glm53_gpu_dsa_batch(lie_glm53_gpu *,
    lie_glm53_gpu_buffer *const batch[GB_BUFFERS],
    lie_glm53_gpu_buffer *latent,lie_glm53_gpu_buffer *pool,lie_glm53_gpu_buffer *tail,
    lie_glm53_gpu_buffer *tail_history,
    const lie_glm53_gpu_buffer *norm,const lie_glm53_gpu_buffer *bias,
    const lie_glm53_gpu_buffer *ape,uint32_t position,uint32_t tokens,
    uint32_t capacity,lie_error *);
lie_status lie_glm53_gpu_dsa_verify_batch(lie_glm53_gpu *,
    lie_glm53_gpu_buffer *const batch[GB_BUFFERS],
    lie_glm53_gpu_buffer *latent,lie_glm53_gpu_buffer *pool,lie_glm53_gpu_buffer *tail,
    lie_glm53_gpu_buffer *tail_history,
    const lie_glm53_gpu_buffer *norm,const lie_glm53_gpu_buffer *bias,
    const lie_glm53_gpu_buffer *ape,uint32_t position,uint32_t tokens,
    uint32_t capacity,lie_error *);
/* MTP prompt/cache priming: publish only layer-45 latent/index state. */
lie_status lie_glm53_gpu_dsa_cache_batch(lie_glm53_gpu *,
    lie_glm53_gpu_buffer *const batch[GB_BUFFERS],
    lie_glm53_gpu_buffer *latent,lie_glm53_gpu_buffer *pool,
    lie_glm53_gpu_buffer *tail,const lie_glm53_gpu_buffer *norm,
    const lie_glm53_gpu_buffer *bias,const lie_glm53_gpu_buffer *ape,
    uint32_t position,uint32_t tokens,uint32_t capacity,lie_error *);
/* Sparse prefill only. The standalone entry consumes selected IDs without
 * mutating the cache; the graph composition also retains original pooling. */
lie_status lie_glm53_gpu_latent_prefill(lie_glm53_gpu *,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *query,const lie_glm53_gpu_buffer *latent,
    const lie_glm53_gpu_buffer *selected,lie_glm53_gpu_buffer *workspace,
    uint32_t position,uint32_t tokens,uint32_t capacity,lie_error *);
lie_status lie_glm53_gpu_dsa_sparse_batch(lie_glm53_gpu *,
    lie_glm53_gpu_buffer *const batch[GB_BUFFERS],
    lie_glm53_gpu_buffer *latent,lie_glm53_gpu_buffer *pool,lie_glm53_gpu_buffer *tail,
    lie_glm53_gpu_buffer *tail_history,
    const lie_glm53_gpu_buffer *norm,const lie_glm53_gpu_buffer *bias,
    const lie_glm53_gpu_buffer *ape,uint32_t position,uint32_t tokens,
    uint32_t capacity,lie_error *);
/* Dense all-visible prefill only, 17..2048 rows and prefix<=2048. Updates
 * the original latent/pool/tail state, then expands original Q8 K/V and
 * returns final heads. Every descriptor is admitted before state writes. */
lie_status lie_glm53_gpu_dsa_mha_batch(lie_glm53_gpu *,
    lie_glm53_gpu_buffer *const batch[GB_BUFFERS],
    lie_glm53_gpu_buffer *latent,lie_glm53_gpu_buffer *pool,lie_glm53_gpu_buffer *tail,
    lie_glm53_gpu_buffer *tail_history,
    const lie_glm53_gpu_buffer *norm,const lie_glm53_gpu_buffer *bias,
    const lie_glm53_gpu_buffer *ape,const lie_glm53_gpu_buffer *wk,
    const lie_glm53_gpu_buffer *wv,uint32_t position,uint32_t tokens,
    uint32_t capacity,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
