/* SPDX-License-Identifier: MIT */
/* Completed synthetic HOST packets only; no model/GPU arithmetic. */
#include "lie/choose_rows.h"
#include <assert.h>
#include <errno.h>
#include <fenv.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sampling_timsort_pinned.h"
static uint32_t hot;
void *__real_calloc(size_t,size_t);
void *__wrap_calloc(size_t n,size_t m) {assert(!hot);return __real_calloc(n,m);}
static void oracle(void) {
    uint32_t rows,columns,mode,top_k;unsigned long long seed;double temperature,top_p,min_p;
    while(scanf("%u %u %u %llu %lf %lf %lf %u",&rows,&columns,&mode,&seed,&temperature,&top_p,&min_p,&top_k)==8) {
        assert(rows<=3 && columns && mode<=2);uint64_t stride=(uint64_t)columns+3;
        float *values=calloc((size_t)(rows?rows:1)*(size_t)stride,4);
        int64_t *ids=calloc((size_t)(rows?rows:1)*(size_t)stride,8);
        uint64_t positions[3];int32_t picks[3];assert(values && ids);
        for(uint32_t row=0;row<rows;++row) {unsigned long long p;assert(scanf("%llu",&p)==1);positions[row]=p;}
        for(uint32_t row=0;row<rows;++row)for(uint32_t col=0;col<columns;++col) {
            uint32_t word;assert(scanf("%u",&word)==1);memcpy(values+(uint64_t)row*stride+col,&word,4);
        }
        if(mode)for(uint32_t row=0;row<(mode==2?1:rows);++row)for(uint32_t col=0;col<columns;++col) {
            long long id;assert(scanf("%lld",&id)==1);ids[(uint64_t)row*stride+col]=(int64_t)id;
        }
        lie_choose_rows_options o={1,sizeof(o),3,columns,INT32_MAX,SIZE_MAX};lie_choose_rows *p=NULL;
        assert(lie_choose_rows_create(&o,&p,NULL)==LIE_OK);
        lie_choose_rows_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=rows,.candidates=columns,.values=values,
            .ids=mode?ids:NULL,.value_row_stride=stride,.id_row_stride=mode==2?0:stride,.positions=positions,
            .sampling={(uint64_t)seed,temperature,top_p,top_k},.min_p=min_p};
        hot=1;assert(lie_choose_rows_draw(p,&a,picks,NULL)==LIE_OK);hot=0;
        putchar('[');for(uint32_t row=0;row<rows;++row)printf("%s%d",row?",":"",picks[row]);puts("]");
        lie_choose_rows_close(&p);free(values);free(ids);
    }
    assert(feof(stdin));
}
static void sorts(void) {
    const uint32_t widths[]={1,7,8,31,32,33,63,64,65,129,5001,79591,248320};
    for(uint32_t w=0;w<13;++w)for(uint32_t kind=0;kind<4;++kind) {
        uint32_t n=widths[w];float *negative=calloc(n,4);int64_t *ids=calloc(n,8);
        intptr_t *order=calloc(n,sizeof(intptr_t)),*scratch=calloc(n,sizeof(intptr_t));assert(negative && ids && order && scratch);
        for(uint32_t col=0;col<n;++col) {
            ids[col]=kind==1?(int64_t)col%7:(int64_t)n-col;
            float value=kind==0?-(float)col/16.0f:kind==1?0.0f:kind==2?(float)((col*7919u)%101):
                col%7==0?NAN:col%7==1?INFINITY:col%7==2?-INFINITY:(float)(col%13);
            negative[col]=-value;order[col]=col;
        }
        assert(!lie_sort_i64_atimsort_(ids,order,n,scratch,n));assert(!lie_sort_f32_atimsort_(negative,order,n,scratch,n));
        printf("{\"columns\":%u,\"kind\":%u,\"order\":[",n,kind);
        for(uint32_t col=0;col<n;++col)printf("%s%lld",col?",":"",(long long)order[col]);
        puts("]}");
        free(negative);free(ids);free(order);free(scratch);
    }
}
static void lifetime(void) {
    lie_choose_rows_options o={1,sizeof(o),3,8,32,SIZE_MAX};size_t bytes=0;
    assert(lie_choose_rows_plan(&o,&bytes,NULL)==LIE_OK);o.metadata_budget_bytes=bytes-1;size_t marker=123;
    assert(lie_choose_rows_plan(&o,&marker,NULL)==LIE_RESOURCE_LIMIT && marker==123);o.metadata_budget_bytes=bytes;
    lie_choose_rows *p=NULL;assert(lie_choose_rows_create(&o,&p,NULL)==LIE_OK);
    float values[3][8]={{0,-1,-2,-3,-4,-5,-6,-7},{7,6,5,4,3,2,1,0},{0,0,0,0,0,0,0,0}};
    int64_t ids[3][8]={{7,6,5,4,3,2,1,0},{0,1,2,3,4,5,6,7},{0,1,2,3,4,5,6,7}};
    uint64_t positions[3]={8192,8199,8206};int32_t out[3]={-9,-9,-9};
    lie_choose_rows_args a={1,sizeof(a),3,8,&values[0][0],&ids[0][0],8,8,positions,{3,0.7,0.95,3},0.9};
    hot=1;assert(lie_choose_rows_draw(p,&a,out,NULL)==LIE_OK);hot=0;
    for(uint32_t fault=0;fault<8;++fault) {
        lie_choose_rows_args bad=a;int32_t held[3];memcpy(held,out,sizeof(out));
        switch(fault) {
            case 0:bad.rows=4;break;case 1:bad.candidates=9;break;case 2:bad.value_row_stride=7;break;
            case 3:bad.id_row_stride=UINT64_MAX;break;case 4:bad.min_p=NAN;break;
            case 5:bad.values=(float *)out;break;case 6:bad.positions=(uint64_t *)out;break;
            default:ids[2][7]=32;break;
        }
        assert(lie_choose_rows_draw(p,&bad,out,NULL)==LIE_INVALID && !memcmp(out,held,sizeof(out)));ids[2][7]=7;
    }
    int rounding=fegetround();assert(!fesetround(FE_DOWNWARD));
    assert(lie_choose_rows_draw(p,&a,out,NULL)==LIE_UNSUPPORTED);assert(!fesetround(rounding));
    a.rows=0;a.values=NULL;a.ids=NULL;a.positions=NULL;assert(lie_choose_rows_draw(p,&a,NULL,NULL)==LIE_OK);
    lie_choose_rows_close(&p);assert(!p);lie_choose_rows_close(&p);
    puts("Original choose_rows complete-order storage, atomic refusals and zero hot allocation PASS (HOST ONLY)");
}
int main(int argc,char **argv) {
    if(argc==1)lifetime();
    else if(argc==2 && !strcmp(argv[1],"--oracle"))oracle();
    else if(argc==2 && !strcmp(argv[1],"--sort-json"))sorts();
    else return 2;
    return 0;
}
