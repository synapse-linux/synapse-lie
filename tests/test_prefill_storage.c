/* SPDX-License-Identifier: MIT */
#include "prefill_storage_fixture.h"
int main(int argc,char **argv) {
    assert(argc==1 || (argc==2 && !strcmp(argv[1],"--oracle")));int oracle=argc==2;fixture f;unsigned geometries=0;
    const unsigned fixed[]={128,1024,8199,262151,1048583},actual[]={17,256,8192,139264,262151,1048583},rs[]={1,33,257,513,2048,2083};
    if(oracle)printf("[");
    for(unsigned bits=0;bits<=8;bits+=8)for(unsigned x=0;x<5;++x)for(unsigned y=0;y<6;++y)if(actual[y]<=fixed[x])
        for(unsigned r=0;r<6;++r)if(rs[r]<=actual[y])for(unsigned end=0;end<2;++end) {
            init(&f,bits,fixed[x],actual[y],end?actual[y]-rs[r]:0,rs[r]);run(&f);if(oracle)emit(&f,geometries);++geometries;
        }
    if(oracle) { puts("]");return 0; }
#define REJECT(change) do {init(&f,8,262151,8192,1024,513);change;refused(&f);}while(0)
    REJECT(f.capacity=0);REJECT(f.capacity=f.a.prep.capacity+1);REJECT(f.capacity=f.first+f.a.prep.rows-1);
    REJECT(f.a.tile_rows=128);REJECT(f.a.input.mode=0);REJECT(f.a.output.output_f32=1);
    REJECT(f.a.prep.k.bytes--);REJECT(f.a.attention.k.bytes++);REJECT(f.a.index.keys.bytes--);
    REJECT(f.a.index.queries.bytes=0);REJECT(f.a.selection.scores.bytes--);REJECT(f.a.attention.q.bytes=0);
    REJECT(f.a.index.pooled.data=f.a.input.words.data);REJECT(f.a.attention.partial_o.bytes--);
    REJECT(f.a.prep.position.data=&f.a);REJECT(f.guard.data=&f.a);REJECT(f.guard.data=f.a.index.pooled.data);
    REJECT(f.a.index.pool_status.data=(char*)f.a.tile_control.data+4);REJECT(f.a.attention.plan_status.data=f.a.selection.ids.data);
    REJECT(f.a.prep.rope_mode=1);REJECT(f.a.index.rope_mode=1);
    init(&f,8,1024,256,0,33);f.a.index.scores=f.a.selection.scores=alloc(4);refused(&f);
    init(&f,8,262151,8192,1024,513);lie_cuda_span *spans[45];lie_test_attn_block_spans(&f.a,spans);
    for(unsigned i=0;i<45;++i)if(spans[i]->bytes) {
        lie_cuda_span before=f.a.index.pooled;f.a.index.pooled.data=spans[i]->data;
        if(spans[i]!=&f.a.index.pooled)refused(&f);
        f.a.index.pooled=before;
    }
    puts("Original prefill storage/windows and stopping order PASS (HOST ONLY)");
    printf("Prefill storage geometries: %u; injected failures: %u\n",geometries,failures);return 0;
}
