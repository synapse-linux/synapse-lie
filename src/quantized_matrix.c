/* SPDX-License-Identifier: MIT
 * Original MMQ host policy derived from Gufo f783fedb / llama.cpp 5c0e9468.
 * Numerical kernels and source-format encoding remain unchanged. */
#include "lie/quantized_matrix.h"
#include <limits.h>

static bool tile_storage(uint32_t type, uint32_t y, uint32_t *mma,
                          uint32_t *qs, uint32_t *dm, uint32_t *sc) {
    *mma = 76; *qs = 65*y; *dm = 8*y+y/4; *sc = 0;
    switch (type) {
    case 2: case 3: /* Q4_0 / Q4_1 */
        *qs=33*y; *dm=8*y+y/4; break;
    case 6: case 7: case 8: /* Q5_0 / Q5_1 / Q8_0 */
    case 16: case 18: case 19: case 20: case 21: case 23:
    case 39: case 41: /* Original IQ families, MXFP4 and Q1_0 footprints. */
        break;
    case 10: /* Q2_K */
        *mma=100; *dm=33*y; break;
    case 11: /* Q3_K */
        *mma=84; *dm=y; *sc=4*y+y/8; break;
    case 12: /* Q4_K */
        *qs=33*y; *dm=y; *sc=4*y+y/8; break;
    case 13: case 14: /* Q5_K / Q6_K */
        *dm=y+y/32; *sc=4*y+y/8; break;
    case 17: case 22: case 40: /* IQ2_XS / IQ2_S / generic NVFP4 */
        *mma=84; *dm=16*y+y/2; break;
    default: return false;
    }
    return true;
}

bool lie_mmq_shared_bytes(uint32_t type, uint32_t x, uint32_t y,
                          uint32_t warp, uint32_t waves, bool matrix_core,
                          size_t *bytes) {
    if (!bytes || !x || x>128 || x%8 || (y!=32 && y!=64 && y!=128) ||
        (warp!=32 && warp!=64) || !waves || waves>32) return false;
    uint32_t mma,qs,dm,sc;
    if (!tile_storage(type,y,&mma,&qs,&dm,&sc)) return false;
    const size_t alignment=(size_t)warp*waves*4;
    const size_t ids=(size_t)x*4;
    const size_t weights=matrix_core ? (size_t)y*mma*4 : (size_t)(qs+dm+sc)*4;
    const size_t packed=(size_t)x*144;
    const size_t aligned=(packed+alignment-1)/alignment*alignment;
    *bytes=ids+weights+aligned;
    return true;
}

static bool usable(uint32_t type,uint32_t x,uint32_t y,uint32_t max,
                    uint32_t ncw,const lie_mmq_device *d,uint32_t waves,
                    size_t *bytes) {
    const uint32_t granularity=(d->wmma||d->mfma) ? (x>=128?32u:16u) : 8u;
    return x>0 && x<=max && x%(granularity*ncw)==0 &&
        lie_mmq_shared_bytes(type,x,y,d->warp_size,waves,d->wmma||d->mfma,bytes) &&
        *bytes<=d->shared_per_block;
}

bool lie_mmq_tile_select(uint32_t type,uint64_t columns,int32_t request,
                         const lie_mmq_device *d,lie_mmq_tile_plan *out) {
    if (!d || !out || !columns || columns>INT32_MAX ||
        (d->warp_size!=32 && d->warp_size!=64) ||
        (d->wmma_rows!=32 && d->wmma_rows!=64 && d->wmma_rows!=128) ||
        (d->wmma_column_waves!=1 && d->wmma_column_waves!=2 && d->wmma_column_waves!=4))
        return false;
    const uint32_t max=d->wmma?80:64;
    const uint32_t y=d->rdna1?64:d->wmma?d->wmma_rows:128;
    const uint32_t waves=d->mfma?8:d->wmma?(d->wmma_rows/16)*d->wmma_column_waves:256/d->warp_size;
    const uint32_t ncw=d->wmma&&!d->mfma?d->wmma_column_waves:1;
    lie_mmq_tile_plan p={0};p.rows=y;p.warp_size=d->warp_size;p.waves=waves;
    size_t shared=0;
    if (request>0 && usable(type,(uint32_t)request,y,max,ncw,d,waves,&shared)) {
        p.columns=(uint32_t)request;p.shared_bytes=shared;p.requested_columns=true;
    } else {
        uint64_t best=INT_MAX;
        for (uint32_t x=8;x<=max && best>1;x+=8) {
            if (!usable(type,x,y,max,ncw,d,waves,&shared)) continue;
            const uint64_t tiles=(columns+x-1)/x;
            if (tiles<best) {p.columns=x;p.shared_bytes=shared;best=tiles;}
        }
    }
    if (!p.columns) return false;
    *out=p;return true;
}

bool lie_mmq_grid_make(const lie_mmq_grid_request *r,const lie_mmq_tile_plan *t,
                       uint32_t units,lie_mmq_grid_plan *out) {
    if (!r || !t || !out || !r->rows || !r->columns || r->rows>INT32_MAX ||
        r->columns>INT32_MAX || !t->columns || t->columns>128 || t->columns%8 ||
        (t->rows!=32 && t->rows!=64 && t->rows!=128) ||
        (t->warp_size!=32 && t->warp_size!=64) || !t->waves || t->waves>32 ||
        !r->channel_x || !r->channel_y || !r->sample_x || !r->sample_y ||
        r->channel_y>INT32_MAX || r->sample_y>INT32_MAX ||
        r->channel_y%r->channel_x || r->sample_y%r->sample_x) return false;
    const uint64_t columns=r->grid_column_bound>0 && r->grid_column_bound<r->columns
                            ? r->grid_column_bound:r->columns;
    const uint64_t x=(r->rows+t->rows-1)/t->rows;
    const uint64_t y=(columns+t->columns-1)/t->columns;
    const uint64_t z=r->channel_y*r->sample_y;
    if (x>INT32_MAX || y>INT32_MAX || z>INT32_MAX) return false;
    lie_mmq_grid_plan p={0};
    p.tiled=(lie_gpu_launch_grid){(uint32_t)x,(uint32_t)y,(uint32_t)z,t->warp_size*t->waves};
    p.block_x=t->warp_size;p.block_y=t->waves;
    p.channel_ratio=(uint32_t)(r->channel_y/r->channel_x);
    p.sample_ratio=(uint32_t)(r->sample_y/r->sample_x);
    p.column_tiles=(uint32_t)y;p.need_row_check=r->rows%t->rows!=0;
    if (r->stream_k) {
        if (!units || !r->weight_blocks_per_row || t->waves<2 || t->rows%t->warp_size)
            return false;
        /* Match the original signed kbc overflow invariant before products. */
        const uint64_t limit=(UINT64_C(1)<<30)-1;
        if (x>limit/y || x*y>limit/z || x*y*z>limit/r->weight_blocks_per_row)
            return false;
        const uint64_t tiles=x*y*z;
        p.stream=(lie_gpu_launch_grid){units,1,1,t->warp_size*t->waves};
        p.fixup=(lie_gpu_launch_grid){units,t->rows/t->warp_size,1,t->warp_size*(t->waves/2)};
        p.fixup_block_y=t->waves/2;
        p.fixup_needed=tiles%units!=0;
        if (p.fixup_needed) {
            const uint64_t floats=(uint64_t)units*t->columns*t->rows;
            if (floats>SIZE_MAX/sizeof(float)) return false;
            p.fixup_floats=(size_t)floats;p.fixup_bytes=(size_t)floats*sizeof(float);
        }
    }
    *out=p;return true;
}
