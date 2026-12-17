/* SPDX-License-Identifier: MIT */
#include "lie/qwen_recurrent.h"
#include "lie/qwen_gdn_pair.h"
#include "lie/gguf.h"
#include <limits.h>
lie_qwen_gdn_host_route lie_qwen_gdn_host_route_make(
        lie_qwen_gdn_host_request r) {
    lie_qwen_gdn_host_route p = {0};
    p.probe_convolved_f16 = r.has_ssm_in && !r.projections_ready &&
        !r.speculative && r.rows >= 1024 && r.rows <= r.max_batch;
    p.tiled = r.matrix_rows && r.output_storage_type == LIE_GGUF_Q8_0 &&
        r.rows <= r.max_batch;
    p.half_output = p.tiled && r.output_rows == 2560 && r.output_cols == 6144;
    p.row_split = r.matrix_rows && !r.speculative;
    p.output = !r.project_output ? LIE_QWEN_GDN_OUTPUT_SKIP :
        p.half_output ? LIE_QWEN_GDN_OUTPUT_HALF :
        p.tiled ? LIE_QWEN_GDN_OUTPUT_Q8 : LIE_QWEN_GDN_OUTPUT_DENSE;
    return p;
}
static bool multiply(size_t a, size_t b, size_t *out) {
    if (b && a > SIZE_MAX / b)
        return false;
    *out = a * b;
    return true;
}
static bool step(lie_qwen_recurrent_plan *p, lie_qwen_recurrent_operation op, uint64_t x,
                 uint64_t y, uint64_t z, uint32_t threads) {
    if (p->step_count >= LIE_QWEN_RECURRENT_MAX_STEPS || !x || !y || !z || x > UINT32_MAX ||
        y > UINT32_MAX || z > UINT32_MAX)
        return false;
    p->steps[p->step_count++] =
        (lie_qwen_recurrent_step){op, {(uint32_t)x, (uint32_t)y, (uint32_t)z, threads}};
    return true;
}
static bool flat(lie_qwen_recurrent_plan *p, lie_qwen_recurrent_operation op, size_t work) {
    return step(p, op, work / 256 + (work % 256 != 0), 1, 1, 256);
}
static bool extent(uint32_t rows, uint32_t channels, size_t *elements) {
    return multiply(rows, channels, elements) && *elements <= SIZE_MAX / 4;
}
bool lie_qwen_ple_gate_plan(uint32_t rows, uint32_t hidden, uint32_t streams,
                            lie_qwen_recurrent_plan *out) {
    lie_qwen_recurrent_plan p = {0};
    size_t width;
    if (!out || !rows || !hidden || !streams || !multiply(hidden, streams, &width) ||
        width > UINT32_MAX || !extent(rows, (uint32_t)width, &p.elements))
        return false;
    p.channels = (uint32_t)width;
    if (!step(&p, LIE_QWEN_RECURRENT_PLE_GATE, rows, streams, 1, 256))
        return false;
    *out = p;
    return true;
}
bool lie_qwen_ple_conv_plan(uint32_t rows, uint32_t channels, uint32_t kernel, uint32_t dilation,
                            bool snapshots, lie_qwen_recurrent_plan *out) {
    lie_qwen_recurrent_plan p = {0};
    uint64_t hist = (uint64_t)(kernel ? kernel - 1 : 0) * dilation;
    if (!out || !rows || rows > INT_MAX || !channels || kernel < 2 || !dilation || hist > INT_MAX ||
        (snapshots && rows > 8) || !extent(rows, channels, &p.elements) ||
        !extent((uint32_t)hist, channels, &p.history_elements))
        return false;
    p.channels = channels;
    p.history = (uint32_t)hist;
    if (!flat(&p, LIE_QWEN_RECURRENT_PLE_CONV, p.elements))
        return false;
    if (snapshots && rows > 1) {
        size_t saved;
        if (!multiply(rows - 1, p.history_elements, &saved) || saved > SIZE_MAX / 4 ||
            !flat(&p, LIE_QWEN_RECURRENT_SNAPSHOT, saved))
            return false;
    }
    if (!flat(&p, LIE_QWEN_RECURRENT_HISTORY_SHIFT, p.history_elements) ||
        !flat(&p, LIE_QWEN_RECURRENT_COPY, p.history_elements))
        return false;
    *out = p;
    return true;
}
bool lie_qwen_ple_inject_plan(size_t count, lie_qwen_recurrent_plan *out) {
    if (!out || !count || count > SIZE_MAX / 4)
        return false;
    lie_qwen_recurrent_plan p = {0};
    p.elements = count;
    if (!flat(&p, LIE_QWEN_RECURRENT_PLE_INJECT, count))
        return false;
    *out = p;
    return true;
}
static bool gdn_plan(uint32_t rows, uint32_t kh, uint32_t vh, uint32_t dim, uint32_t kernel,
                     bool row_split, bool convolved, bool history_committed,
                     bool state_snapshots, bool conv_snapshots, lie_qwen_recurrent_plan *out) {
    lie_qwen_recurrent_plan p = {0};
    uint64_t channels = ((uint64_t)2 * kh + vh) * dim;
    if (!out || !rows || rows > INT_MAX || !kh || !vh || dim != 128 || kernel < 2 ||
        kernel > INT_MAX || channels > UINT32_MAX ||
        ((state_snapshots || conv_snapshots) && rows > 8) ||
        (convolved && (state_snapshots || conv_snapshots)) ||
        (uint64_t)rows * kh > UINT32_MAX - 7 || (uint64_t)rows * vh > UINT32_MAX - 7 ||
        !extent(rows, (uint32_t)channels, &p.elements) ||
        !extent(kernel - 1, (uint32_t)channels, &p.history_elements) ||
        p.elements > SIZE_MAX / 4 - p.history_elements)
        return false;
    p.channels = (uint32_t)channels;
    p.history = kernel - 1;
    bool saved_history = !convolved && kernel == 4 && rows <= 8;
    if (!convolved) {
        if (saved_history) {
            if (!step(&p, LIE_QWEN_RECURRENT_CONV4_SAVED, (channels + 255) / 256, 1, 1, 256))
                return false;
        } else if (kernel == 4) {
            if (!step(&p, LIE_QWEN_RECURRENT_CONV4, (channels + 255) / 256,
                      ((uint64_t)rows + 7) / 8, 1, 256))
                return false;
        } else if (!flat(&p, LIE_QWEN_RECURRENT_CONV, p.elements))
            return false;
    }
    if (!saved_history && !history_committed) {
        if (conv_snapshots && rows > 1) {
            size_t saved;
            if (!multiply(rows - 1, p.history_elements, &saved) || saved > SIZE_MAX / 4 ||
                !flat(&p, LIE_QWEN_RECURRENT_SNAPSHOT, saved))
                return false;
        }
        if (!flat(&p, LIE_QWEN_RECURRENT_HISTORY_SHIFT, p.history_elements) ||
            !flat(&p, LIE_QWEN_RECURRENT_COPY, p.history_elements))
            return false;
    }
    if (row_split && !state_snapshots) {
        p.delivery_window = 4;
        /* kn keeps its original allocation, now used for two alpha/beta values
         * per value head. Refuse a binding that would overrun that span. */
        if ((uint64_t)2 * vh > (uint64_t)kh * dim)
            return false;
        if (!step(&p, LIE_QWEN_RECURRENT_PREP_KQ, kh, rows, 1, 32) ||
            !flat(&p, LIE_QWEN_RECURRENT_PREP_AB, (size_t)rows * vh) ||
            !step(&p, LIE_QWEN_RECURRENT_ROW_SPLIT, 2, vh, 1, 256))
            return false;
    } else if (!step(&p, LIE_QWEN_RECURRENT_PREP, ((uint64_t)rows * kh + 7) / 8, 1, 1, 256) ||
               !step(&p, LIE_QWEN_RECURRENT_GDN, vh, 4, 1, 128))
        return false;
    if (!step(&p, LIE_QWEN_RECURRENT_EPILOGUE, ((uint64_t)rows * vh + 7) / 8, 1, 1, 256))
        return false;
    *out = p;
    return true;
}
bool lie_qwen_gdn_plan(uint32_t rows, uint32_t kh, uint32_t vh, uint32_t dim, uint32_t kernel,
                       bool row_split, bool convolved, bool state_snapshots, bool conv_snapshots,
                       lie_qwen_recurrent_plan *out) {
    return gdn_plan(rows, kh, vh, dim, kernel, row_split, convolved, false,
                    state_snapshots, conv_snapshots, out);
}
bool lie_qwen_gdn_projected_c1_plan(bool state_snapshots, bool conv_snapshots,
                                    lie_qwen_recurrent_plan *out) {
    return gdn_plan(1, 16, 48, 128, 4, false, true, true, state_snapshots, conv_snapshots, out);
}
bool lie_qwen_gdn_projected_c1_local_qk_plan(bool state_snapshots, bool conv_snapshots,
                                             lie_qwen_recurrent_plan *out) {
    lie_qwen_recurrent_plan p;
    if (!out || !lie_qwen_gdn_projected_c1_plan(state_snapshots, conv_snapshots, &p) ||
        p.step_count != 3 || p.steps[0].operation != LIE_QWEN_RECURRENT_PREP ||
        p.steps[1].operation != LIE_QWEN_RECURRENT_GDN ||
        p.steps[2].operation != LIE_QWEN_RECURRENT_EPILOGUE)
        return false;
    p.steps[0] = p.steps[1];
    p.steps[0].operation = LIE_QWEN_RECURRENT_GDN_LOCAL_QK_C1;
    p.steps[1] = p.steps[2];
    p.steps[2] = (lie_qwen_recurrent_step){0};
    p.step_count = 2;
    *out = p;
    return true;
}
bool lie_qwen_gdn_delivery_plan(uint32_t rows, uint32_t kh, uint32_t vh,
        uint32_t dim, uint32_t kernel, bool row_split, bool convolved,
        bool state_snapshots, bool conv_snapshots, uint32_t requested,
        lie_qwen_recurrent_plan *out) {
    lie_qwen_recurrent_plan p;
    if (!out || (requested != 4 && requested != 8) ||
        !lie_qwen_gdn_plan(rows, kh, vh, dim, kernel, row_split, convolved,
            state_snapshots, conv_snapshots, &p))
        return false;
    if (p.delivery_window && rows >= 16 && !conv_snapshots)
        p.delivery_window = requested;
    *out = p;
    return true;
}
bool lie_qwen_gdn_fused_half_plan(uint32_t rows,uint32_t kh,uint32_t vh,
        uint32_t dim,uint32_t kernel,bool row_split,bool convolved,
        bool state_snapshots,bool conv_snapshots,bool half_output,
        lie_qwen_recurrent_plan *out) {
    lie_qwen_recurrent_plan p;
    if (!out || rows < 16 || rows > 8192 || kh != 16 || vh != 48 ||
        !half_output || !row_split || !convolved || state_snapshots || conv_snapshots ||
        kernel != 4 || !lie_qwen_gdn_delivery_plan(rows,kh,vh,dim,kernel,
            row_split,convolved,false,false,4,&p))
        return false;
    uint32_t count = 0;
    for (uint32_t i = 0; i < p.step_count; ++i) {
        lie_qwen_recurrent_step s = p.steps[i];
        if (s.operation == LIE_QWEN_RECURRENT_EPILOGUE)
            continue;
        if (s.operation == LIE_QWEN_RECURRENT_ROW_SPLIT) {
            s.operation = LIE_QWEN_RECURRENT_FUSED_HALF;
            s.grid.x = 1;
            s.grid.threads = 512;
        }
        p.steps[count++] = s;
    }
    p.step_count = count;
    for (uint32_t i = count; i < LIE_QWEN_RECURRENT_MAX_STEPS; ++i)
        p.steps[i] = (lie_qwen_recurrent_step){0};
    *out = p;
    return true;
}
bool lie_qwen_gdn_prefill_fused_plan(uint32_t rows, uint32_t kh, uint32_t vh,
        uint32_t dim, uint32_t kernel, bool row_split, bool convolved,
        bool state_snapshots, bool conv_snapshots, bool half_output,
        lie_qwen_recurrent_plan *out) {
    lie_qwen_recurrent_plan p;
    if (!out || !lie_qwen_gdn_fused_half_plan(rows, kh, vh, dim, kernel,
            row_split, convolved, state_snapshots, conv_snapshots, half_output, &p))
        return false;
    /* The first two steps commit convolution history. Replace separate
       Q/K and gate preparation plus the full-head recurrence. */
    p.steps[2] = (lie_qwen_recurrent_step){0};
    p.steps[3] = (lie_qwen_recurrent_step){0};
    p.steps[4] = (lie_qwen_recurrent_step){0};
    p.step_count = 2;
    if (!step(&p, LIE_QWEN_RECURRENT_PREFILL_FUSED_HALF, vh, 1, 1, 256))
        return false;
    *out = p;
    return true;
}
bool lie_qwen_gdn_prefill_boundary_plan(bool row_split, bool state_snapshots,
        bool conv_snapshots, bool half_output, lie_qwen_recurrent_plan *out) {
    lie_qwen_recurrent_plan p;
    if (!out || !lie_qwen_gdn_prefill_fused_plan(2048, 16, 48, 128, 4, row_split,
            true, state_snapshots, conv_snapshots, half_output, &p))
        return false;
    const lie_qwen_recurrent_step recurrence = p.steps[2];
    p.steps[2] = p.steps[1];
    p.steps[1] = p.steps[0];
    p.steps[0] = recurrence;
    *out = p;
    return true;
}
bool lie_qwen_gdn_batch_plan(uint32_t count, uint32_t max_tokens, uint32_t kh, uint32_t vh,
                             lie_qwen_recurrent_plan *out) {
    lie_qwen_recurrent_plan p = {0};
    uint64_t channels = ((uint64_t)2 * kh + vh) * 128;
    if (!out || !count || count > 8 || !max_tokens || max_tokens > 8 || !kh || !vh ||
        channels > UINT32_MAX || (uint64_t)max_tokens * kh > UINT32_MAX - 7 ||
        (uint64_t)max_tokens * vh > UINT32_MAX - 7 ||
        !extent(max_tokens, (uint32_t)channels, &p.elements) ||
        !extent(3, (uint32_t)channels, &p.history_elements))
        return false;
    p.channels = (uint32_t)channels;
    p.history = 3;
    p.batch = true;
    if (!step(&p, LIE_QWEN_RECURRENT_CONV4_SAVED, (channels + 255) / 256, 1, count, 256) ||
        !step(&p, LIE_QWEN_RECURRENT_PREP, ((uint64_t)max_tokens * kh + 7) / 8, 1, count, 256) ||
        !step(&p, LIE_QWEN_RECURRENT_GDN, vh, 4, count, 128) ||
        !step(&p, LIE_QWEN_RECURRENT_EPILOGUE, ((uint64_t)max_tokens * vh + 7) / 8, 1, count, 256))
        return false;
    *out = p;
    return true;
}
static bool first_views_valid(const lie_qwen_linear_state *layers, size_t count) {
    if (!layers) return false;
    bool found = false;
    for (size_t i = 0; i < count; ++i) {
        const lie_qwen_linear_state *l = &layers[i];
        if (!l->state && !l->conv_state) continue; /* attention */
        if (!l->state || !l->conv_state || !l->state_snapshots.rows[0] ||
            !l->conv_snapshots.rows[0] || l->state == l->state_snapshots.rows[0] ||
            l->conv_state == l->conv_snapshots.rows[0]) return false;
        found = true;
    }
    return found;
}

enum { PAIR_WORDS = 16 * 128 + 48 * (128 + 2), PAIR_INVALID = 3 };
_Static_assert(2 * PAIR_WORDS <= 48 * 128 * 128, "updates must fit in the first full row");

bool lie_qwen_gdn_pair_group_shape(uint32_t count, uint32_t rows, uint32_t kh,
                                   uint32_t vh, uint32_t dim, uint32_t kernel) {
    return count >= 2 && count <= 8 && rows == 2 * count &&
           kh == 16 && vh == 48 && dim == 128 && kernel == 4;
}

bool lie_qwen_gdn_pair_shape(uint32_t count, uint32_t rows, uint32_t kh,
                             uint32_t vh, uint32_t dim, uint32_t kernel) {
    return count == 8 && lie_qwen_gdn_pair_group_shape(count, rows, kh, vh, dim, kernel);
}

bool lie_qwen_gdn_pair_begin(lie_qwen_gdn_pair *pair, const lie_qwen_linear_state *layers,
                             size_t count) {
    if (!pair || pair->issued || pair->pending > 2 || !first_views_valid(layers, count))
        return false;
    pair->issued = pair->pending == 1 ? 2 : 1;
    return true;
}

bool lie_qwen_gdn_pair_bind(const lie_qwen_gdn_pair *pair, const lie_qwen_linear_state *layer,
                            lie_qwen_rollback_rows *views) {
    if (!pair || !pair->issued || pair->issued > 2 || pair->pending > 2 ||
        pair->pending == pair->issued || !views || !first_views_valid(layer, 1)) return false;
    float *base = layer->state_snapshots.rows[0];
    *views = (lie_qwen_rollback_rows){0};
    views->rows[0] = base + (pair->issued - 1) * PAIR_WORDS;
    if (pair->pending) views->rows[1] = base + (pair->pending - 1) * PAIR_WORDS;
    return true;
}

bool lie_qwen_gdn_pair_finish(lie_qwen_gdn_pair *pair, uint32_t keep) {
    if (!pair || !pair->issued || pair->issued > 2 || pair->pending > 2 ||
        pair->pending == pair->issued || (keep != 1 && keep != 2)) return false;
    pair->pending = keep == 2 ? pair->issued : 0;
    pair->issued = 0;
    return true;
}

bool lie_qwen_gdn_pair_flush(lie_qwen_gdn_pair *pair, const lie_qwen_linear_state *layers,
                             size_t count, void *ctx, lie_qwen_gdn_apply apply,
                             lie_qwen_restore_wait wait) {
    if (!pair || pair->issued || pair->pending > 2) return false;
    if (!pair->pending) return true;
    if (!apply || !wait || !first_views_valid(layers, count)) return false;
    const size_t offset = (pair->pending - 1) * PAIR_WORDS;
    pair->pending = PAIR_INVALID;
    bool ok = true;
    for (size_t i = 0; i < count; ++i) {
        const lie_qwen_linear_state *l = &layers[i];
        if (!l->state) continue;
        lie_qwen_rollback_rows rows = {0};
        rows.rows[0] = l->state;
        rows.rows[1] = l->state_snapshots.rows[0] + offset;
        if (!apply(ctx, l->state, rows)) {
            ok = false;
            break;
        }
    }
    if (!wait(ctx) || !ok) return false;
    pair->pending = 0;
    return true;
}

static void exchange_first(lie_qwen_linear_state *layers, size_t count, bool *rotated) {
    for (size_t i = 0; i < count; ++i) {
        lie_qwen_linear_state *l = &layers[i];
        if (!l->state) continue;
        float *state = l->state, *conv = l->conv_state;
        l->state = l->state_snapshots.rows[0];
        l->conv_state = l->conv_snapshots.rows[0];
        l->state_snapshots.rows[0] = state;
        l->conv_snapshots.rows[0] = conv;
    }
    *rotated = !*rotated;
}

bool lie_qwen_gdn_take_first(lie_qwen_linear_state *layers, size_t count, bool *rotated) {
    if (!rotated || !first_views_valid(layers, count)) return false;
    exchange_first(layers, count, rotated);
    return true;
}

bool lie_qwen_gdn_restore_views(lie_qwen_linear_state *layers, size_t count, bool *rotated,
                                size_t state_bytes, size_t conv_bytes, void *ctx,
                                lie_qwen_restore_copy copy, lie_qwen_restore_wait wait) {
    if (!rotated) return false;
    if (!*rotated) return true;
    if (!copy || !wait || !state_bytes || !conv_bytes || !first_views_valid(layers, count))
        return false;
    bool submitted = true;
    for (size_t i = 0; i < count && submitted; ++i) {
        const lie_qwen_linear_state *l = &layers[i];
        if (!l->state) continue;
        submitted = copy(ctx, l->state_snapshots.rows[0], l->state, state_bytes) &&
                    copy(ctx, l->conv_snapshots.rows[0], l->conv_state, conv_bytes);
    }
    /* Even a partially submitted transfer must drain before any retry. */
    if (!wait(ctx) || !submitted) return false;
    exchange_first(layers, count, rotated);
    return true;
}

bool lie_qwen_gdn_restore_plan(uint32_t keep, uint32_t kh, uint32_t vh,
                               lie_qwen_recurrent_plan *out) {
    if (!out || !keep || keep > 7 || !kh || !vh)
        return false;
    lie_qwen_recurrent_plan p = {0};
    if (!extent(vh, 128 * 128, &p.elements))
        return false;
    if (!flat(&p, LIE_QWEN_RECURRENT_RESTORE, p.elements))
        return false;
    *out = p;
    return true;
}
size_t lie_qwen_gdn_rollback_floats(uint32_t row, uint32_t kh, uint32_t vh, uint32_t dim) {
    size_t x, y;
    if (row == 0)
        return multiply(vh, dim, &x) && multiply(x, dim, &y) ? y : 0;
    if ((uint64_t)dim + 2 > SIZE_MAX || !multiply(kh, dim, &x) ||
        !multiply(vh, (size_t)dim + 2, &y) || x > SIZE_MAX - y)
        return 0;
    return x + y;
}

bool lie_qwen_rollback_rows_valid(lie_qwen_rollback_rows s, uint32_t rows) {
    if (!s.rows[0])
        return true;
    if (rows > 8)
        return false;
    for (uint32_t i = 0; i + 1 < rows; ++i)
        if (!s.rows[i])
            return false;
    return true;
}
bool lie_qwen_gdn_bindings_valid(const lie_qwen_gdn_bindings *b, uint32_t rows, uint32_t channels,
                                 uint32_t vh) {
    return b && b->qkv && b->z && b->alpha_beta && b->a && b->dt && b->norm_w && b->conv_state &&
           b->conv_scratch && b->qn && b->kn && b->raw && b->state &&
           (b->out_q8 || b->out_half || b->out) && b->qkv_stride >= channels &&
           (uint64_t)b->z_stride >= (uint64_t)vh * 128 &&
           (uint64_t)rows * b->qkv_stride <= SIZE_MAX / 4 &&
           (uint64_t)rows * b->z_stride <= SIZE_MAX / 4 &&
           lie_qwen_rollback_rows_valid(b->state_snapshots, rows) &&
           lie_qwen_rollback_rows_valid(b->conv_snapshots, rows);
}
bool lie_qwen_gdn_batch_parameters_valid(const lie_qwen_gdn_batch_parameters *b, uint32_t count,
                                         uint32_t active, uint32_t channels) {
    if (!b || !count || count > 8)
        return false;
    return b->qkv_stride >= channels && (uint64_t)b->z_stride >= (uint64_t)b->v_heads * 128 &&
           (!(active & ((1u << count) - 1u)) || (b->conv_w && b->a && b->dt && b->norm_w));
}
