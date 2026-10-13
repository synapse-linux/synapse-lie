/* SPDX-License-Identifier: MIT */
#include "lie/cuda_gdn_io.h"
#include "cuda_gdn_factory_internal.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>

static lie_status bad(lie_error *e, const char *s) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", s);
    return LIE_INVALID;
}
static int loan(lie_cuda_span p, uint64_t bytes, unsigned align) {
    uintptr_t at = (uintptr_t)p.data;
    return !bytes ? !p.data && !p.bytes : at && at % align == 0 && bytes <= p.bytes &&
           bytes <= SIZE_MAX && bytes <= UINTPTR_MAX - at;
}
static int overlaps(lie_cuda_span a, uint64_t n, lie_cuda_span b, uint64_t m) {
    uintptr_t x = (uintptr_t)a.data, y = (uintptr_t)b.data;
    return n && m && x < y + m && y < x + n;
}
static int mutable(unsigned kind, unsigned i) {
    return kind == LIE_GDN_IO_FRONT ? i >= LIE_GDN_IO_Q && i <= LIE_GDN_IO_BETA :
           i == LIE_GDN_IO_OUT || i == LIE_GDN_IO_XS;
}
static unsigned alignment(unsigned i) {
    if (i == LIE_GDN_IO_CONV_TABLE) return 8u;
    if (i == LIE_GDN_IO_P || i == LIE_GDN_IO_CONV_W || i == LIE_GDN_IO_V ||
        i == LIE_GDN_IO_Y || i == LIE_GDN_IO_NORM_W || i == LIE_GDN_IO_OUT) return 2u;
    return 4u;
}
lie_status lie_cuda_gdn_io_layout(const lie_cuda_gdn_io_args *a, lie_cuda_gdn_io_sizes *out, lie_error *e) {
    lie_cuda_gdn_io_sizes s = {0};
    if (!a || !out || a->abi_version != LIE_CUDA_GDN_IO_ABI || a->struct_bytes != sizeof(*a) ||
        a->convention > LIE_GDN_GGUF_TILED || a->kind > LIE_GDN_IO_BACK || !a->rows ||
        !((a->nk == 8u && a->nv == 24u) || (a->nk == 16u && a->nv == 48u)) ||
        a->rows > INT32_MAX / a->nv || a->rows > INT32_MAX / 4u ||
        (a->kind == LIE_GDN_IO_FRONT ? (!a->streams || a->streams > 65535u || a->epsilon != 0.0f) :
         (a->streams || !isfinite(a->epsilon) || a->epsilon <= 0.0f)))
        return bad(e, "Invalid original GDN IO geometry or ABI");
    uint64_t c = (2u * a->nk + a->nv) * 128u, pw = c + a->nv * 128u + 2u * a->nv;
    s.threads = 128u; s.grid_x = a->rows; s.grid_z = 1u;
    s.bytes[LIE_GDN_IO_P] = (uint64_t)a->rows * pw * 2u;
    if (a->kind == LIE_GDN_IO_FRONT) {
        s.grid_y = a->nk + a->nv; s.shared_bytes = 2u * 128u * 4u;
        s.conv_bytes = 3u * c * 2u;
        s.bytes[LIE_GDN_IO_CONV_TABLE] = (uint64_t)a->streams * 8u;
        s.bytes[LIE_GDN_IO_SID] = (uint64_t)a->rows * 4u;
        s.bytes[LIE_GDN_IO_WINDOWS] = (uint64_t)a->rows * 16u;
        s.bytes[LIE_GDN_IO_CONV_W] = c * 4u * 2u;
        s.bytes[LIE_GDN_IO_A_LOG] = s.bytes[LIE_GDN_IO_DT_BIAS] = a->nv * 4u;
        s.bytes[LIE_GDN_IO_Q] = s.bytes[LIE_GDN_IO_K] = (uint64_t)a->rows * a->nk * 128u * 4u;
        s.bytes[LIE_GDN_IO_V] = (uint64_t)a->rows * a->nv * 128u * 2u;
        s.bytes[LIE_GDN_IO_G] = s.bytes[LIE_GDN_IO_BETA] = (uint64_t)a->rows * a->nv * 4u;
    } else {
        s.grid_y = a->nv; s.shared_bytes = 129u * 4u;
        s.bytes[LIE_GDN_IO_Y] = s.bytes[LIE_GDN_IO_OUT] = (uint64_t)a->rows * a->nv * 128u * 2u;
        s.bytes[LIE_GDN_IO_NORM_W] = 128u * 2u;
        s.bytes[LIE_GDN_IO_XS] = (uint64_t)a->rows * a->nv * 4u * 4u;
    }
    *out = s; return LIE_OK;
}
lie_status lie_cuda_gdn_io_validate_mode(const lie_cuda_gdn_io_args *a, lie_cuda_gdn_io_sizes *out,unsigned before_y,lie_error *e) {
    lie_cuda_gdn_io_sizes s;
    if (!out) return bad(e, "Missing original GDN IO size output");
    lie_status status = lie_cuda_gdn_io_layout(a, &s, e); if (status != LIE_OK) return status;
    if(before_y && (a->kind!=LIE_GDN_IO_BACK || a->buffers[LIE_GDN_IO_Y].data || a->buffers[LIE_GDN_IO_Y].bytes))
        return bad(e,"Pre-factory GDN back requires an absent Y loan");
    if (!a->stream || a->launch.abi_version != LIE_CUDA_GDN_TREE_ABI ||
        a->launch.struct_bytes != sizeof(a->launch) || a->launch.device < 0 ||
        s.grid_x > a->launch.grid_x || s.grid_y > a->launch.grid_y ||
        s.grid_z > a->launch.grid_z || s.shared_bytes > a->launch.shared_bytes)
        return bad(e, "Invalid original GDN prepared IO launch");
    uint64_t metadata = (uint64_t)a->streams * sizeof(lie_cuda_span);
    if (!loan(a->conv_loans, metadata, _Alignof(lie_cuda_span)))
        return bad(e, "Invalid original GDN convolution HOST loans");
    for (unsigned i = 0; i < LIE_GDN_IO_BUFFER_COUNT; ++i)
        if (!loan(a->buffers[i], before_y && i==LIE_GDN_IO_Y?0:s.bytes[i], alignment(i)))
            return bad(e, "Invalid original GDN IO operand loan");
    const lie_cuda_span *states = a->conv_loans.data;
    for (unsigned i = 0; i < a->streams; ++i)
        if (!loan(states[i], s.conv_bytes, 2u))
            return bad(e, "Invalid original GDN pointed convolution state");
    for (unsigned i = 0; i < LIE_GDN_IO_BUFFER_COUNT; ++i) {
        if (!mutable(a->kind, i)) continue;
        if (overlaps(a->buffers[i], s.bytes[i], a->conv_loans, metadata))
            return bad(e, "Original GDN IO output overlaps HOST loans");
        for (unsigned j = 0; j < LIE_GDN_IO_BUFFER_COUNT; ++j)
            if (i != j && !(before_y && j==LIE_GDN_IO_Y) && overlaps(a->buffers[i], s.bytes[i], a->buffers[j], s.bytes[j]))
                return bad(e, "Original GDN IO output overlaps another operand");
        for (unsigned j = 0; j < a->streams; ++j)
            if (overlaps(a->buffers[i], s.bytes[i], states[j], s.conv_bytes))
                return bad(e, "Original GDN IO output overlaps convolution state");
    }
    *out = s; return LIE_OK;
}
lie_status lie_cuda_gdn_io_validate(const lie_cuda_gdn_io_args *a,lie_cuda_gdn_io_sizes *out,lie_error *e) {
    return lie_cuda_gdn_io_validate_mode(a,out,0,e);
}
lie_status lie_cuda_gdn_io_guard_validate_mode(const lie_cuda_gdn_io_args *a, lie_cuda_span guard,unsigned before_y,lie_error *e) {
    lie_cuda_gdn_io_sizes s;
    lie_status status = lie_cuda_gdn_io_validate_mode(a, &s,before_y,e); if (status != LIE_OK) return status;
    if (!loan(guard, 4u, 4u) || overlaps(guard, 4u, a->conv_loans, (uint64_t)a->streams * sizeof(lie_cuda_span)))
        return bad(e, "Invalid original GDN IO immutable guard");
    for (unsigned i = 0; i < LIE_GDN_IO_BUFFER_COUNT; ++i)
        if (!(before_y && i==LIE_GDN_IO_Y) && overlaps(guard, 4u, a->buffers[i], s.bytes[i]))
            return bad(e, "Original GDN IO guard overlaps operand");
    const lie_cuda_span *states = a->conv_loans.data;
    for (unsigned i = 0; i < a->streams; ++i)
        if (overlaps(guard, 4u, states[i], s.conv_bytes))
            return bad(e, "Original GDN IO guard overlaps convolution state");
    return LIE_OK;
}
lie_status lie_cuda_gdn_io_guard_validate(const lie_cuda_gdn_io_args *a,lie_cuda_span guard,lie_error *e) {
    return lie_cuda_gdn_io_guard_validate_mode(a,guard,0,e);
}
