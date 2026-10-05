/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* Host packing/keep translated from TensorFold gdn_multi.py at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788. Upstream Apache-2.0 notice:
 * third_party/tensorfold-v061-path/{LICENSE,NOTICE}. Checked loan/API additions
 * are first-party MIT. No numerical model arithmetic runs here. */
#include "lie/cuda_gdn_tables.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>

static lie_status bad(lie_error *e, const char *s) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", s);
    return LIE_INVALID;
}
static int loan(lie_cuda_span p, uint64_t n, size_t alignment) {
    uintptr_t at = (uintptr_t)p.data;
    return !n ? !p.data && !p.bytes : at && !(at % alignment) && n <= p.bytes &&
           n <= SIZE_MAX && n <= UINTPTR_MAX - at;
}
static int overlap(lie_cuda_span a, uint64_t n, lie_cuda_span b, uint64_t m) {
    uintptr_t x = (uintptr_t)a.data, y = (uintptr_t)b.data;
    return n && m && x < y + m && y < x + n;
}
static lie_cuda_span object(const void *p, size_t n) {
    return (lie_cuda_span){(void *)p, n};
}
/* Validate all inputs before any output mutation; no private workspace. */
static lie_status inspect(const lie_cuda_gdn_tables_args *a, lie_cuda_gdn_tables_info *s, lie_error *e) {
    if (!a || a->abi_version != LIE_CUDA_GDN_TABLES_ABI || a->struct_bytes != sizeof(*a) ||
        !a->streams || a->streams > 65535u || !a->layers || a->layers > INT32_MAX ||
        !((a->nk == 8u && a->nv == 24u) || (a->nk == 16u && a->nv == 48u)) ||
        a->saved_nodes > INT32_MAX / a->nv || a->current_parity > 1u ||
        !loan(a->segments, (uint64_t)a->streams * sizeof(lie_cuda_gdn_segment),
              _Alignof(lie_cuda_gdn_segment)))
        return bad(e, "Invalid original GDN tables ABI or geometry");
    lie_cuda_gdn_tables_info z = {0};
    z.streams = a->streams; z.layers = a->layers; z.width = 1u; z.current_parity = a->current_parity;
    z.conv_bytes = 3u * (2u * a->nk + a->nv) * 128u * 2u;
    z.state_bytes = (uint64_t)a->nv * 128u * 128u * 4u;
    uint64_t meta = (uint64_t)a->layers * sizeof(lie_cuda_span);
    const lie_cuda_gdn_segment *v = a->segments.data;
    for (uint32_t i = 0; i < a->streams; ++i) {
        if (!v[i].rows || v[i].rows > (uint32_t)(INT32_MAX / a->nv) - z.rows ||
            v[i].pending_count > INT32_MAX ||
            !loan(v[i].pending_rows, (uint64_t)v[i].pending_count * 4u, _Alignof(int32_t)) ||
            !loan(v[i].conv_loans, meta, _Alignof(lie_cuda_span)) ||
            !loan(v[i].state_loans, meta, _Alignof(lie_cuda_span)))
            return bad(e, "Invalid original GDN segment or HOST loans");
        z.rows += v[i].rows;
        if (v[i].rows > z.max_rows) z.max_rows = v[i].rows;
        if (v[i].pending_count > z.width) z.width = v[i].pending_count;
        if (v[i].pending_count) z.folds = 1u;
        const int32_t *held = v[i].pending_rows.data;
        for (uint32_t j = 0; j < v[i].pending_count; ++j)
            if (held[j] < 0 || (uint32_t)held[j] >= a->saved_nodes)
                return bad(e, "Original GDN held row is outside preceding scratch bank");
        const lie_cuda_span *conv = v[i].conv_loans.data, *state = v[i].state_loans.data;
        for (uint32_t j = 0; j < a->layers; ++j)
            if (!loan(conv[j], z.conv_bytes, 2u) || !loan(state[j], z.state_bytes, 4u) ||
                (uintptr_t)conv[j].data > INT64_MAX || (uintptr_t)state[j].data > INT64_MAX)
                return bad(e, "Invalid original GDN pointed conv or recurrent state");
    }
    /* The original tree uses signed stream*width indexing. */
    if ((uint64_t)a->streams * z.width > INT32_MAX)
        return bad(e, "Original GDN held table signed indexing overflow");
    z.windows = z.rows; z.plan = 5u * (uint64_t)z.rows; z.starts = 8u * (uint64_t)z.rows;
    z.held = z.starts + a->streams + 1u; z.counts = z.held + (uint64_t)a->streams * z.width;
    z.i32_bytes = (z.counts + a->streams) * 4u;
    z.state = (uint64_t)a->layers * a->streams; z.i64_bytes = 2u * z.state * 8u;
    if (z.i32_bytes > SIZE_MAX || z.i64_bytes > SIZE_MAX)
        return bad(e, "Original GDN table host capacity overflow");
    *s = z; return LIE_OK;
}
/* Inputs have been validated by inspect. Both HOST descriptors and pointed
 * device prefixes count as loans, even though device contents are not read. */
static int touches_inputs(const lie_cuda_gdn_tables_args *a, const lie_cuda_gdn_tables_info *s,
                          lie_cuda_span p, uint64_t n) {
    if (overlap(p,n,object(a,sizeof(*a)),sizeof(*a)) ||
        overlap(p,n,a->segments,(uint64_t)a->streams*sizeof(lie_cuda_gdn_segment))) return 1;
    const lie_cuda_gdn_segment *v = a->segments.data;
    uint64_t meta = (uint64_t)a->layers * sizeof(lie_cuda_span);
    for (uint32_t i = 0; i < a->streams; ++i) {
        if (overlap(p,n,v[i].pending_rows,(uint64_t)v[i].pending_count*4u) ||
            overlap(p,n,v[i].conv_loans,meta) || overlap(p,n,v[i].state_loans,meta)) return 1;
        const lie_cuda_span *conv = v[i].conv_loans.data, *state = v[i].state_loans.data;
        for (uint32_t j = 0; j < a->layers; ++j)
            if (overlap(p,n,conv[j],s->conv_bytes) || overlap(p,n,state[j],s->state_bytes)) return 1;
    }
    return 0;
}
lie_status lie_cuda_gdn_tables_layout(const lie_cuda_gdn_tables_args *a, lie_cuda_gdn_tables_info *out, lie_error *e) {
    lie_cuda_gdn_tables_info s;
    lie_status status = inspect(a,&s,e); if (status != LIE_OK) return status;
    lie_cuda_span info = object(out,sizeof(*out));
    if (!loan(info,sizeof(*out),_Alignof(lie_cuda_gdn_tables_info)) || touches_inputs(a,&s,info,sizeof(*out)))
        return bad(e,"Original GDN table info overlaps inputs or is invalid");
    *out = s; return LIE_OK;
}
static int outputs(const lie_cuda_gdn_tables_args *a, const lie_cuda_gdn_tables_info *s,
                   lie_cuda_span x, uint64_t xn, size_t xa,
                   lie_cuda_span y, uint64_t yn, size_t ya,
                   lie_cuda_span info, size_t ia) {
    return loan(x,xn,xa) && loan(y,yn,ya) && loan(info,info.bytes,ia) &&
        !overlap(x,xn,y,yn) && !overlap(x,xn,info,info.bytes) && !overlap(y,yn,info,info.bytes) &&
        !touches_inputs(a,s,x,xn) && !touches_inputs(a,s,y,yn) && !touches_inputs(a,s,info,info.bytes);
}
lie_status lie_cuda_gdn_tables_pack(const lie_cuda_gdn_tables_args *a, lie_cuda_span ints, lie_cuda_span ptrs,
                                  lie_cuda_gdn_tables_info *out, lie_error *e) {
    lie_cuda_gdn_tables_info s;
    lie_status status = inspect(a,&s,e); if (status != LIE_OK) return status;
    if (!outputs(a,&s,ints,s.i32_bytes,_Alignof(int32_t),ptrs,s.i64_bytes,_Alignof(int64_t),
                 object(out,sizeof(*out)),_Alignof(lie_cuda_gdn_tables_info)))
        return bad(e,"Original GDN table outputs overlap loans or are invalid");
    int32_t *d = ints.data; int64_t *p = ptrs.data;
    memset(d+s.held,0,(size_t)((uint64_t)a->streams*s.width*4u));
    const lie_cuda_gdn_segment *v = a->segments.data;
    uint32_t base = 0u; d[s.starts] = 0;
    for (uint32_t i = 0; i < a->streams; ++i) {
        for (uint32_t row = 0; row < v[i].rows; ++row) {
            uint64_t at = (uint64_t)base + row;
            d[s.sid+at] = (int32_t)i;
            for (uint32_t tap = 0; tap < 4u; ++tap) {
                uint32_t j = row + tap;
                d[s.windows+4u*at+tap] = (int32_t)(j < 3u ? j : base+j);
            }
            d[s.plan+3u*at] = (int32_t)at;
            d[s.plan+3u*at+1u] = row ? -2 : -1;
            d[s.plan+3u*at+2u] = -1;
        }
        base += v[i].rows; d[s.starts+i+1u] = (int32_t)base;
        if (v[i].pending_count)
            memcpy(d+s.held+(uint64_t)i*s.width,v[i].pending_rows.data,(size_t)v[i].pending_count*4u);
        d[s.counts+i] = (int32_t)v[i].pending_count;
        const lie_cuda_span *conv = v[i].conv_loans.data, *state = v[i].state_loans.data;
        for (uint32_t layer = 0; layer < a->layers; ++layer) {
            uint64_t at = (uint64_t)layer*a->streams+i;
            p[s.conv+at] = (int64_t)(uintptr_t)conv[layer].data;
            p[s.state+at] = (int64_t)(uintptr_t)state[layer].data;
        }
    }
    *out = s; return LIE_OK;
}
static lie_status kept_info(const lie_cuda_gdn_tables_args *a, lie_cuda_span kept,
                           lie_cuda_gdn_keep_info *s, lie_error *e) {
    if (!loan(kept,(uint64_t)a->streams*4u,_Alignof(int32_t)))
        return bad(e,"Invalid original GDN kept counts HOST loan");
    lie_cuda_gdn_keep_info z = {0}; z.width = 1u; z.next_parity = 1u-a->current_parity;
    const int32_t *k = kept.data; const lie_cuda_gdn_segment *v = a->segments.data;
    for (uint32_t i = 0; i < a->streams; ++i) {
        if (k[i] < 0 || (uint32_t)k[i] > v[i].rows)
            return bad(e,"Original GDN accepted prefix exceeds current segment");
        if ((uint32_t)k[i] > z.width) z.width = (uint32_t)k[i];
    }
    if ((uint64_t)a->streams*z.width > INT32_MAX)
        return bad(e,"Original GDN kept table signed indexing overflow");
    z.rows_bytes = (uint64_t)a->streams*z.width*4u; z.counts_bytes = (uint64_t)a->streams*4u;
    *s = z; return LIE_OK;
}
lie_status lie_cuda_gdn_keep_layout(const lie_cuda_gdn_tables_args *a, lie_cuda_span kept,
                                  lie_cuda_gdn_keep_info *out, lie_error *e) {
    lie_cuda_gdn_tables_info t; lie_cuda_gdn_keep_info s;
    lie_status status = inspect(a,&t,e); if (status != LIE_OK) return status;
    status = kept_info(a,kept,&s,e); if (status != LIE_OK) return status;
    lie_cuda_span info = object(out,sizeof(*out));
    if (!loan(info,sizeof(*out),_Alignof(lie_cuda_gdn_keep_info)) ||
        touches_inputs(a,&t,info,sizeof(*out)) || overlap(info,sizeof(*out),kept,s.counts_bytes))
        return bad(e,"Original GDN keep info overlaps inputs or is invalid");
    *out = s; return LIE_OK;
}
lie_status lie_cuda_gdn_keep_pack(const lie_cuda_gdn_tables_args *a, lie_cuda_span kept,
                                lie_cuda_span rows, lie_cuda_span counts,
                                lie_cuda_gdn_keep_info *out, lie_error *e) {
    lie_cuda_gdn_tables_info t; lie_cuda_gdn_keep_info s;
    lie_status status = inspect(a,&t,e); if (status != LIE_OK) return status;
    status = kept_info(a,kept,&s,e); if (status != LIE_OK) return status;
    lie_cuda_span info = object(out,sizeof(*out));
    if (!outputs(a,&t,rows,s.rows_bytes,_Alignof(int32_t),counts,s.counts_bytes,_Alignof(int32_t),
                 info,_Alignof(lie_cuda_gdn_keep_info)) ||
        overlap(rows,s.rows_bytes,kept,s.counts_bytes) || overlap(counts,s.counts_bytes,kept,s.counts_bytes) ||
        overlap(info,sizeof(*out),kept,s.counts_bytes))
        return bad(e,"Original GDN keep outputs overlap loans or are invalid");
    int32_t *d = rows.data, *c = counts.data; const int32_t *k = kept.data;
    const lie_cuda_gdn_segment *v = a->segments.data;
    memset(d,0,(size_t)s.rows_bytes); uint32_t base = 0u;
    for (uint32_t i = 0; i < a->streams; ++i) {
        c[i] = k[i];
        for (uint32_t j = 0; j < (uint32_t)k[i]; ++j) d[(uint64_t)i*s.width+j] = (int32_t)(base+j);
        base += v[i].rows;
    }
    *out = s; return LIE_OK;
}
