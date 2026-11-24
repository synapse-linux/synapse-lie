/* SPDX-License-Identifier: MIT */
#include "q8-k-parallel-pairs-binding.h"
#include "q8-k-parallel-pairs-map.h"
#include <assert.h>
#include <stdio.h>

static unsigned coordinates(void) {
    unsigned elements[2][2560]={{0}}, products[2][10][32]={{{0}}};
    unsigned scales[10][32]={{0}}, reducers[2]={0};
    unsigned checks=0;
    for(unsigned thread=0;thread<128;++thread) {
        const lie_q8_parallel_owner first=lie_q8_parallel_coordinate(thread,0);
        if(first.producer==0)++reducers[first.row];
        for(unsigned local=0;local<5;++local) {
            const lie_q8_parallel_owner c=lie_q8_parallel_coordinate(thread,local);
            const unsigned native_thread=thread%64;
            const unsigned native_lane=native_thread%32;
            const unsigned native_step=native_thread/32+2*local;
            assert(c.row==thread/64 && c.producer==native_thread/32);
            assert(c.lane==native_lane && c.step==native_step);
            assert(c.kb==native_lane/4+native_step*8 && c.kqs==2*(native_lane%4));
            ++products[c.row][c.step][c.lane];
            if(c.row==0)++scales[c.step][c.lane];
            for(unsigned word=0;word<2;++word)for(unsigned byte=0;byte<4;++byte) {
                const unsigned k=c.kb*32+(c.kqs+word)*4+byte;
                assert(k<2560);++elements[c.row][k];
            }
            ++checks;
        }
    }
    for(unsigned row=0;row<2;++row) {
        assert(reducers[row]==32);++checks;
        for(unsigned k=0;k<2560;++k){assert(elements[row][k]==1);++checks;}
        for(unsigned step=0;step<10;++step)for(unsigned lane=0;lane<32;++lane) {
            assert(products[row][step][lane]==1);++checks;
            if(row==0){assert(scales[step][lane]==1);++checks;}
        }
    }
    return checks;
}

int main(void) {
    unsigned checks=coordinates();
    for(unsigned shape=0;shape<2;++shape) {
        const uint32_t m=shape?13312:16384;
        lie_qwen_dense_request r={LIE_GGUF_Q8_0,2560,m,1,false,0};
        lie_q8_k_parallel_pairs_binding b={(void*)UINT64_C(0x10000000),
            (void*)UINT64_C(0x30000000),(float*)UINT64_C(0x40000000),
            (size_t)m*80*34,80*36,(size_t)m*4};
        lie_qwen_vector_plan p;
        assert(lie_q8_k_parallel_pairs_bind(&b,&r,&p));
        assert(p.grid_x==m/2 && p.grid_y==1 && p.threads==128);++checks;
        for(unsigned defect=0;defect<24;++defect) {
            lie_q8_k_parallel_pairs_binding q=b;lie_qwen_dense_request req=r;
            switch(defect) {
            case 0:q.weights=NULL;break;case 1:q.input=NULL;break;case 2:q.output=NULL;break;
            case 3:--q.weight_bytes;break;case 4:--q.input_bytes;break;case 5:--q.output_bytes;break;
            case 6:q.weights=(void*)UINT64_C(0x10000001);break;
            case 7:q.input=(void*)UINT64_C(0x30000002);break;
            case 8:q.output=(float*)UINT64_C(0x40000002);break;
            case 9:q.input=q.weights;break;case 10:q.output=(float*)q.input;break;
            case 11:q.output=(float*)q.weights;break;case 12:q.weight_bytes=SIZE_MAX;break;
            case 13:q.input_bytes=SIZE_MAX;break;case 14:q.output_bytes=SIZE_MAX;break;
            case 15:req.prefill=true;break;case 16:req.rows=0;break;case 17:req.rows=2;break;
            case 18:req.k=2592;break;case 19:req.m=13311;break;case 20:req.m=16383;break;
            case 21:req.m=16386;break;case 22:req.storage_type=LIE_GGUF_F16;break;
            case 23:q.output=(float*)(UINTPTR_MAX-3u);break;
            }
            lie_qwen_vector_plan saved;memset(&saved,0xa5,sizeof(saved));p=saved;
            assert(!lie_q8_k_parallel_pairs_bind(&q,&req,&p));
            assert(memcmp(&saved,&p,sizeof(p))==0);++checks;
        }
        assert(!lie_q8_k_parallel_pairs_bind(NULL,&r,&p));
        assert(!lie_q8_k_parallel_pairs_bind(&b,NULL,&p));
        assert(!lie_q8_k_parallel_pairs_bind(&b,&r,NULL));checks+=3;
        void *w=(void*)b.weights,*x=(void*)b.input,*y=b.output;
        void *arguments[]={&w,&x,&y};
        for(unsigned arm=0;arm<2;++arm) {
            uint32_t grid[3]={arm?m/2:m,1,1},block[3]={arm?128:64,1,1};
            assert(lie_q8_k_parallel_pairs_graph_node(&b,&r,arm,arguments,3,grid,block,0));++checks;
            for(unsigned defect=0;defect<14;++defect) {
                void *a[]={&w,&x,&y};uint32_t g[3]={grid[0],1,1},t[3]={block[0],1,1};
                size_t count=3,lds=0;unsigned which=arm;
                switch(defect) {
                case 0:g[0]=arm?m:m/2;break;case 1:g[1]=2;break;case 2:g[2]=2;break;
                case 3:t[0]=arm?64:128;break;case 4:t[1]=2;break;case 5:t[2]=2;break;
                case 6:a[0]=&x;break;case 7:a[1]=&w;break;case 8:a[2]=&x;break;
                case 9:a[0]=NULL;break;case 10:count=2;break;case 11:count=4;break;
                case 12:lds=4;break;case 13:which=2;break;
                }
                assert(!lie_q8_k_parallel_pairs_graph_node(&b,&r,which,a,count,g,t,lds));++checks;
            }
            assert(!lie_q8_k_parallel_pairs_graph_node(&b,&r,arm,NULL,3,grid,block,0));
            assert(!lie_q8_k_parallel_pairs_graph_node(&b,&r,arm,arguments,3,NULL,block,0));
            assert(!lie_q8_k_parallel_pairs_graph_node(&b,&r,arm,arguments,3,grid,NULL,0));checks+=3;
        }
    }
    printf("Q8 parallel-pair coordinates, spans and graph geometry: %u checks passed\n",checks);
    return 0;
}
