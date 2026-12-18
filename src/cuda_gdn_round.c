/* SPDX-License-Identifier: MIT */
#include "lie/cuda_gdn_round.h"
#include "cuda_gdn_factory_internal.h"
#include <stdio.h>

static lie_status bad(lie_error *e, const char *s) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", s);
    return LIE_INVALID;
}
static int overlaps(lie_cuda_span a, uint64_t n, lie_cuda_span b, uint64_t m) {
    uintptr_t x = (uintptr_t)a.data, y = (uintptr_t)b.data;
    return n && m && x < y + m && y < x + n;
}
static lie_status validate(const lie_cuda_gdn_round_args *a,unsigned before_y,lie_error *e) {
    if (!a || a->abi_version != LIE_CUDA_GDN_ROUND_ABI || a->struct_bytes != sizeof(*a))
        return bad(e, "Invalid original GDN round ABI");
    const lie_cuda_gdn_io_args *f = &a->front, *b = &a->back;
    const lie_cuda_gdn_tree_args *t = &a->tree;
    lie_cuda_gdn_io_sizes fs, bs; lie_cuda_gdn_tree_sizes ts;
    lie_status status = lie_cuda_gdn_io_validate(f, &fs, e); if (status != LIE_OK) return status;
    status = lie_cuda_gdn_tree_validate_mode(t, &ts,before_y,e); if (status != LIE_OK) return status;
    status = lie_cuda_gdn_io_validate_mode(b, &bs,before_y,e); if (status != LIE_OK) return status;
    if (f->kind != LIE_GDN_IO_FRONT || b->kind != LIE_GDN_IO_BACK ||
        f->convention != t->convention || f->convention != b->convention ||
        f->rows != t->nodes || f->rows != b->rows || f->streams != t->streams ||
        f->nk != t->hk || f->nk != b->nk || f->nv != t->hv || f->nv != b->nv ||
        t->dv != 128u || t->key_type != LIE_GDN_TREE_F32 || t->table_mode != 1u ||
        (t->save_final && (t->pending_nodes || t->nodes!=t->streams)) ||
        f->stream != t->stream || f->stream != b->stream ||
        f->launch.device != t->launch.device || f->launch.device != b->launch.device ||
        f->buffers[LIE_GDN_IO_P].data != b->buffers[LIE_GDN_IO_P].data ||
        t->buffers[LIE_GDN_TREE_Y].data != b->buffers[LIE_GDN_IO_Y].data)
        return bad(e, "Original GDN round geometry, owner or stage binding differs");
    for (unsigned i = 0; i < 5u; ++i)
        if (f->buffers[LIE_GDN_IO_Q + i].data != t->buffers[LIE_GDN_TREE_Q + i].data)
            return bad(e, "Original GDN round front/tree scratch binding differs");
    uint64_t fm = (uint64_t)f->streams * sizeof(lie_cuda_span);
    uint64_t tm = (uint64_t)t->streams * sizeof(lie_cuda_span);
    const lie_cuda_span *cs = f->conv_loans.data, *rs = t->state_loans.data;
    for (unsigned i = LIE_GDN_IO_Q; i <= LIE_GDN_IO_BETA; ++i) {
        lie_cuda_span p = f->buffers[i]; uint64_t n = fs.bytes[i];
        for (unsigned j = 5u; j < LIE_GDN_TREE_BUFFER_COUNT; ++j)
            if (!(before_y && j==LIE_GDN_TREE_Y) && overlaps(p, n, t->buffers[j], ts.bytes[j]))
                return bad(e, "Original GDN front overwrites a later tree loan");
        for (unsigned j = 0; j < t->streams; ++j)
            if (overlaps(p, n, rs[j], ts.state_bytes) ||
                (t->save_final && overlaps(p, n, ((const lie_cuda_span *)t->final_loans.data)[j], ts.state_bytes)))
                return bad(e, "Original GDN front overwrites committed state");
        if (overlaps(p, n, t->state_loans, tm) ||
            overlaps(p, n, b->buffers[LIE_GDN_IO_NORM_W], bs.bytes[LIE_GDN_IO_NORM_W]))
            return bad(e, "Original GDN front overwrites later HOST or weight loan");
    }
    lie_cuda_span y = t->buffers[LIE_GDN_TREE_Y]; uint64_t yn = before_y?0:ts.bytes[LIE_GDN_TREE_Y];
    for (unsigned i = 0; i < LIE_GDN_IO_BUFFER_COUNT; ++i)
        if (overlaps(y, yn, f->buffers[i], fs.bytes[i]))
            return bad(e, "Original GDN tree overwrites a front loan");
    if (overlaps(y, yn, f->conv_loans, fm) ||
        overlaps(y, yn, b->buffers[LIE_GDN_IO_NORM_W], bs.bytes[LIE_GDN_IO_NORM_W]))
        return bad(e, "Original GDN tree overwrites a HOST or weight loan");
    for (unsigned i = 0; i < f->streams; ++i)
        if (overlaps(y, yn, cs[i], fs.conv_bytes))
            return bad(e, "Original GDN tree overwrites convolution state");
    for (unsigned i = LIE_GDN_IO_OUT; i <= LIE_GDN_IO_XS; ++i) {
        lie_cuda_span p = b->buffers[i]; uint64_t n = bs.bytes[i];
        for (unsigned j = 0; j < LIE_GDN_IO_BUFFER_COUNT; ++j)
            if (overlaps(p, n, f->buffers[j], fs.bytes[j]))
                return bad(e, "Original GDN back overwrites retained front loan");
        for (unsigned j = 0; j < LIE_GDN_TREE_BUFFER_COUNT; ++j)
            if (!(before_y && j==LIE_GDN_TREE_Y) && overlaps(p, n, t->buffers[j], ts.bytes[j]))
                return bad(e, "Original GDN back overwrites retained tree loan");
        if (overlaps(p, n, f->conv_loans, fm) || overlaps(p, n, t->state_loans, tm))
            return bad(e, "Original GDN back overwrites HOST state loans");
        for (unsigned j = 0; j < f->streams; ++j)
            if (overlaps(p, n, cs[j], fs.conv_bytes) || overlaps(p, n, rs[j], ts.state_bytes) ||
                (t->save_final && overlaps(p, n, ((const lie_cuda_span *)t->final_loans.data)[j], ts.state_bytes)))
                return bad(e, "Original GDN back overwrites retained state");
    }
    /* A lazy fold writes the current bank. A paired round instead writes a
     * disjoint final bank. Check cross-stage loans in either case. */
    if (t->pending_nodes || t->save_final) for (unsigned i = 0; i < t->streams; ++i) {
        const lie_cuda_span written=t->save_final?((const lie_cuda_span *)t->final_loans.data)[i]:rs[i];
        for (unsigned j = 0; j < LIE_GDN_IO_BUFFER_COUNT; ++j)
            if (overlaps(written, ts.state_bytes, f->buffers[j], fs.bytes[j]))
                return bad(e, "Original GDN state write overlaps a front loan");
        if (overlaps(written, ts.state_bytes, f->conv_loans, fm) ||
            overlaps(written, ts.state_bytes, b->buffers[LIE_GDN_IO_NORM_W], bs.bytes[LIE_GDN_IO_NORM_W]))
            return bad(e, "Original GDN state write overlaps a HOST or weight loan");
        for (unsigned j = 0; j < f->streams; ++j)
            if (overlaps(written, ts.state_bytes, cs[j], fs.conv_bytes) ||
                (t->save_final && overlaps(written, ts.state_bytes, rs[j], ts.state_bytes)))
                return bad(e, "Original GDN state write overlaps an input bank");
    }
    return LIE_OK;
}
lie_status lie_cuda_gdn_round_validate(const lie_cuda_gdn_round_args *a,lie_error *e) {
    return validate(a,0,e);
}
lie_status lie_cuda_gdn_round_factory_validate(const lie_cuda_gdn_round_args *a,lie_error *e) {
    return validate(a,1,e);
}
lie_status lie_cuda_gdn_round_guard_validate(const lie_cuda_gdn_round_args *a, lie_cuda_span guard, lie_error *e) {
    lie_status s = lie_cuda_gdn_round_validate(a, e); if (s != LIE_OK) return s;
    s = lie_cuda_gdn_io_guard_validate(&a->front, guard, e); if (s != LIE_OK) return s;
    s = lie_cuda_gdn_tree_guard_validate(&a->tree, guard, e); if (s != LIE_OK) return s;
    return lie_cuda_gdn_io_guard_validate(&a->back, guard, e);
}
lie_status lie_cuda_gdn_round_factory_guard_validate(const lie_cuda_gdn_round_args *a,lie_cuda_span guard,lie_error *e) {
    lie_status s=validate(a,1,e);if(s!=LIE_OK)return s;
    s=lie_cuda_gdn_io_guard_validate(&a->front,guard,e);if(s!=LIE_OK)return s;
    s=lie_cuda_gdn_tree_guard_validate_mode(&a->tree,guard,1,e);if(s!=LIE_OK)return s;
    return lie_cuda_gdn_io_guard_validate_mode(&a->back,guard,1,e);
}
static lie_status run(const lie_cuda_gdn_round_args *a, lie_cuda_span g, int guarded, lie_error *e) {
    lie_status s = guarded ? lie_cuda_gdn_round_guard_validate(a, g, e) : lie_cuda_gdn_round_validate(a, e);
    if (s != LIE_OK) return s;
    s = guarded ? lie_cuda_gdn_io_guard_enqueue(&a->front, g, e) : lie_cuda_gdn_io_enqueue(&a->front, e);
    if (s != LIE_OK) return s;
    s = guarded ? lie_cuda_gdn_tree_guard_enqueue(&a->tree, g, e) : lie_cuda_gdn_tree_enqueue(&a->tree, e);
    if (s != LIE_OK) return s;
    return guarded ? lie_cuda_gdn_io_guard_enqueue(&a->back, g, e) : lie_cuda_gdn_io_enqueue(&a->back, e);
}
lie_status lie_cuda_gdn_round_enqueue(const lie_cuda_gdn_round_args *a, lie_error *e) {
    return run(a, (lie_cuda_span){0}, 0, e);
}
lie_status lie_cuda_gdn_round_guard_enqueue(const lie_cuda_gdn_round_args *a, lie_cuda_span g, lie_error *e) {
    return run(a, g, 1, e);
}
