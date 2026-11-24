/* SPDX-License-Identifier: MIT */
#include "q8-k-row-pairs-binding.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
    unsigned checks=0;
    for(unsigned m_index=0;m_index<2;++m_index){
        const uint32_t m=m_index?13312:16384;
        lie_qwen_dense_request r={LIE_GGUF_Q8_0,2560,m,1,false,0};
        lie_q8_k_row_pairs_binding b={(void*)UINT64_C(0x10000000),(void*)UINT64_C(0x30000000),
          (float*)UINT64_C(0x40000000),(size_t)m*80*34,80*36,(size_t)m*4};
        lie_qwen_vector_plan p;
        assert(lie_q8_k_row_pairs_bind(&b,&r,&p)&&p.grid_x==m/2&&p.threads==64);++checks;
        void *w=(void*)b.weights,*x=(void*)b.input,*y=b.output;
        void *args[]={&w,&x,&y};uint32_t grid[]={m/2,1,1},block[]={64,1,1};
        assert(lie_q8_k_row_pairs_graph_node(&b,&r,1,args,3,grid,block,0));++checks;
        grid[0]=m;assert(lie_q8_k_row_pairs_graph_node(&b,&r,0,args,3,grid,block,0));++checks;
        for(unsigned mutation=0;mutation<16;++mutation){
            lie_q8_k_row_pairs_binding q=b;lie_qwen_dense_request req=r;
            switch(mutation){
            case 0:q.weights=NULL;break;case 1:q.input=NULL;break;case 2:q.output=NULL;break;
            case 3:--q.weight_bytes;break;case 4:--q.input_bytes;break;case 5:--q.output_bytes;break;
            case 6:q.weights=(void*)UINT64_C(0x10000001);break;case 7:q.input=(void*)UINT64_C(0x30000002);break;
            case 8:q.output=(float*)q.input;break;case 9:q.output=(float*)q.weights;break;
            case 10:req.prefill=true;break;case 11:req.rows=2;break;case 12:req.k=1280;break;
            case 13:req.m=16383;break;case 14:req.storage_type=LIE_GGUF_F16;break;
            case 15:q.weight_bytes=SIZE_MAX;break;
            }
            lie_qwen_vector_plan saved;memset(&saved,0xa5,sizeof(saved));p=saved;
            assert(!lie_q8_k_row_pairs_bind(&q,&req,&p)&&!memcmp(&p,&saved,sizeof(p)));++checks;
        }
        grid[0]=m/2;
        for(unsigned mutation=0;mutation<9;++mutation){
            void *bad[]={&w,&x,&y};uint32_t g[3]={grid[0],1,1},t[3]={64,1,1};
            unsigned arm=1;size_t n=3,lds=0;
            switch(mutation){
            case 0:g[0]=m;break;case 1:t[0]=32;break;case 2:g[1]=2;break;
            case 3:n=2;break;case 4:bad[0]=&x;break;case 5:bad[1]=NULL;break;
            case 6:bad[2]=&w;break;case 7:lds=16;break;case 8:arm=2;break;
            }
            assert(!lie_q8_k_row_pairs_graph_node(&b,&r,arm,bad,n,g,t,lds));++checks;
        }
        unsigned owners[2][2560]={{0}};
        for(unsigned thread=0;thread<64;++thread)for(unsigned j=0;j<5;++j){
            const unsigned lane=thread%32,wave=thread/32,step=wave+2*j,kb=lane/4+step*8,kqs=2*(lane%4);
            for(unsigned row=0;row<2;++row)for(unsigned word=0;word<2;++word)for(unsigned c=0;c<4;++c){
                const unsigned at=kb*32+(kqs+word)*4+c;assert(at<2560);++owners[row][at];
            }
        }
        for(unsigned row=0;row<2;++row)for(unsigned k=0;k<2560;++k){assert(owners[row][k]==1);++checks;}
    }
    printf("Q8 cooperative row-pair binding: %u checks passed\n",checks);
    return 0;
}
