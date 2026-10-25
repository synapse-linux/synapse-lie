/* SPDX-License-Identifier: MIT */
#include "iq2-live-epilogue-probe.h"
#include "lie/qwen_route.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <stdio.h>
#include <string.h>

/* Independent logical store-domain/barrier-uniformity proof, not GPU
 * numerical/race/performance evidence. Include unpadded public descriptors. */
static unsigned check_span(unsigned raw, unsigned padded, unsigned bn) {
    unsigned covered = 0, omitted = 0;
    for (unsigned start = 0; start < padded; start += bn) {
        unsigned live = (padded - start + 15u) / 16u;
        if (live > bn / 16u) live = bn / 16u;
        for (unsigned j = 0; j < bn / 16u; ++j) {
            const bool skip = j >= live;
            /* All 256 threads derive this decision from the same descriptor
             * and bounds, before either CTA barrier. */
            assert(skip == (j * 16u >= padded - start));
            if (skip) ++omitted;
            for (unsigned row = 0; row < 16; ++row) {
                const unsigned t = start + j * 16u + row;
                const bool native_store = t < padded && t < raw;
                const bool candidate_store = !skip && t < padded && t < raw;
                assert(native_store == candidate_store);
                covered += candidate_store;
            }
        }
    }
    assert(covered == raw);
    return omitted;
}

int main(void) {
    int32_t storage = 0;
    lie_qwen_routed_request r = {LIE_QWEN_ROUTED_IQ2_PAIR,16,64,512,640,2560,false};
    lie_qwen_routed_bindings b = {&storage,&storage,&storage,NULL,NULL,
        &storage,&storage,&storage,&storage,&storage,NULL};
    lie_qwen_routed_plan p, before;
    memset(&before,0xa7,sizeof(before));
    for (unsigned bn = 64; bn <= 128; bn *= 2) {
        r.tile_rows = bn;
        assert(lie_iq2_live_epilogue_plan(&r,&b,&p));
        assert(p.fixed_iq2_bounds && p.grid.x == 10 && p.grid.y == 512 &&
               p.grid.z == 1 && p.grid.threads == 256 && p.tile_rows == bn);
        for (unsigned c = 0; c <= 8192; ++c) {
            (void)check_span(c,c,bn);
            (void)check_span(c,(c+15u)/16u*16u,bn);
        }
    }
    assert(check_span(1,16,64) == 3 && check_span(1,16,128) == 7);
    assert(check_span(64,64,64) == 0 && check_span(128,128,128) == 0);
    /* An off-by-one pruning threshold would drop the last live fragment. */
    for (unsigned remaining = 1; remaining <= 128; ++remaining) {
        unsigned live = (remaining+15u)/16u;
        assert((live-1u)*16u < remaining);
    }
    for (unsigned mutation = 0; mutation < 14; ++mutation) {
        lie_qwen_routed_request q = r;
        lie_qwen_routed_bindings missing = b;
        switch (mutation) {
        case 0: q.tile_rows=16; break;
        case 1: q.tile_rows=48; break;
        case 2: q.m--; break;
        case 3: q.k=2304; break;
        case 4: q.storage_type=10; break;
        case 5: q.tiles=0; break;
        case 6: q.packed=true; break;
        case 7: q.operation=LIE_QWEN_ROUTED_F16_PAIR; break;
        case 8: missing.up=NULL; break;
        case 9: missing.weights=NULL; break;
        case 10: missing.input=NULL; break;
        case 11: missing.output=NULL; break;
        case 12: missing.bounds=NULL; break;
        case 13: missing.rows_out=NULL; break;
        }
        p=before;
        assert(!lie_iq2_live_epilogue_plan(&q,&missing,&p));
        assert(memcmp(&p,&before,sizeof(p)) == 0);
    }
    assert(!lie_iq2_live_epilogue_plan(NULL,&b,&p));
    assert(!lie_iq2_live_epilogue_plan(&r,NULL,&p));
    assert(!lie_iq2_live_epilogue_plan(&r,&b,NULL));
    /* Exercise the real mixed-map encoder, not a second routing algorithm. */
    for (unsigned c=0; c<=2048; ++c) {
        uint32_t counts[2]={c,2048-c};
        int32_t map[64];
        lie_qwen_route_spans spans;
        assert(lie_qwen_route_mixed_tiles(counts,2,2048,1,map,64,&spans));
        unsigned covered[2]={0,0};
        for (unsigned i=0; i<spans.wide+spans.tail; ++i) {
            const unsigned bn=i<spans.wide?128:64;
            const unsigned e=(unsigned)map[i]&0xffffu;
            const unsigned start=((unsigned)map[i]>>16)*bn;
            const unsigned end=(counts[e]+15u)/16u*16u;
            assert(e<2 && start<end);
            const unsigned n=end-start<bn?end-start:bn;
            covered[e]+=n;
        }
        assert(covered[0]==(counts[0]+15u)/16u*16u);
        assert(covered[1]==(counts[1]+15u)/16u*16u);
    }
    /* The two timing cohorts stay in the real mixed-encoder width domain,
     * unlike the retained wider kernel's all40-row synthetic cohort. */
    for (unsigned bn=64; bn<=128; bn*=2) {
        for (unsigned pattern=6; pattern<=7; ++pattern) {
            uint32_t counts[512]={0};
            int32_t map[2048];
            lie_qwen_route_spans spans;
            unsigned slots=0;
            for (unsigned e=0; e<512; ++e) {
                if (bn==64) {
                    static const unsigned bands[]={0,1,15,33,49,57,57};
                    counts[e]=pattern==6?40:bands[e%7];
                } else if (pattern==6) {
                    counts[e]=e<256?80:0;
                } else {
                    counts[e]=e<64?65:e<128?97:e<169?113:e==169?475:0;
                }
                slots+=counts[e];
            }
            /* Pattern7 has15476 rows: use tokens15476/top1 for the public
             * mixed helper's8192-token admission bound by splitting its
             * logical row count as7738*2. Each expert count is below7738. */
            assert(slots==(pattern==6?20480u:15476u));
            assert(lie_qwen_route_mixed_tiles(counts,512,
                pattern==6?2048:7738,pattern==6?10:2,map,2048,&spans));
            assert(bn==64?spans.wide==0:spans.tail==0);
        }
    }
    puts("IQ2 live epilogue: exhaustive logical store domains and private refusals passed; no GPU work");
    return 0;
}
