/* SPDX-License-Identifier: MIT */
/* Complete original multi equal-input GPU diagnostic, including both state/
 * scratch banks and retained inputs. No CPU model arithmetic or publication. */
#include "lie/cuda_gdn_round.h"
#include "lie/cuda_gdn_tables.h"
#include <cuda_runtime_api.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { FIELDS=17, HEADER=10, MAX_LAYERS=36, MAX_STREAMS=3, CASES=34 };
enum { P, CS, RS, CW, AL, DT, NW, Q, K, V, G, BETA, Y, OUT, XS, INTS, SELECT };
typedef struct { void *host,*expected,*device;size_t bytes; } blob;
typedef struct {
    uint32_t h[HEADER]; blob b[FIELDS]; void *poison[FIELDS],*table,*poison_table,*guard;
    lie_cuda_gdn_round_args round[MAX_LAYERS];
    lie_cuda_span cs_seg[MAX_STREAMS][MAX_LAYERS],rs_seg[MAX_STREAMS][MAX_LAYERS];
    lie_cuda_span cs_layer[MAX_LAYERS][MAX_STREAMS],rs_layer[MAX_LAYERS][MAX_STREAMS];
    lie_cuda_gdn_segment seg[MAX_STREAMS];
    lie_cuda_gdn_tables_args tables;lie_cuda_gdn_tables_info info;
    int32_t *ints;int64_t *ptrs;lie_cuda_gdn_tree_launch launch;cudaStream_t stream;
    uint64_t sizes[FIELDS];
} fixture;
static uint64_t le(const unsigned char *p,unsigned n) {
    uint64_t out=0;for(unsigned i=0;i<n;++i)out|=(uint64_t)p[i]<<(8u*i);return out;
}
static int cuda_ok(cudaError_t code,unsigned line) {
    if(code==cudaSuccess)return 1;
    fprintf(stderr,"CUDA failed at line%u: %s\n",line,cudaGetErrorString(code));return 0;
}
#define CU(expr) do { if(!cuda_ok((expr),__LINE__))goto done; } while(0)
static int path_for(char *out,size_t cap,const char *root,unsigned i,const char *suffix) {
    int n=snprintf(out,cap,"%s/case-%03u%s",root,i,suffix);return n>=0 && (size_t)n<cap;
}
static int geometry(fixture *f) {
    const uint32_t *h=f->h;uint64_t r=h[1],n=h[2],l=h[3],nk=h[4],nv=h[5],cap=h[6];
    if(h[0]!=1 || !r || r>2048 || !n || n>MAX_STREAMS || !l || l>MAX_LAYERS ||
       !((nk==8 && nv==24) || (nk==16 && nv==48)) || cap<r || cap>2048 ||
       h[7]>1 || !h[9] || h[9]>8)return 0;
    uint64_t c=(2*nk+nv)*128,pw=c+nv*128+2*nv;
    f->sizes[P]=l*r*pw*2;f->sizes[CS]=n*l*3*c*2;f->sizes[RS]=n*2*l*nv*128*128*4;
    f->sizes[CW]=l*c*4*2;f->sizes[AL]=f->sizes[DT]=l*nv*4;f->sizes[NW]=l*128*2;
    f->sizes[Q]=cap*nk*128*4;f->sizes[K]=2*l*cap*nk*128*4;f->sizes[V]=2*l*cap*nv*128*2;
    f->sizes[G]=f->sizes[BETA]=2*l*cap*nv*4;
    f->sizes[Y]=f->sizes[OUT]=l*r*nv*128*2;f->sizes[XS]=l*r*nv*4*4;
    f->sizes[INTS]=(8*r+n+1+n*h[9]+n)*4;f->sizes[SELECT]=(n+n*l)*4;
    uint64_t total=0;for(unsigned i=0;i<FIELDS;++i)total+=f->sizes[i];
    return total<=512u*1024u*1024u;
}
static int read_fixture(fixture *f,const char *root,unsigned index) {
    char path[4096];unsigned char head[48],word[8];
    if(!path_for(path,sizeof(path),root,index,".bin"))return 0;
    FILE *in=fopen(path,"rb");if(!in)return 0;int ok=0;
    if(fread(head,1,sizeof(head),in)!=sizeof(head) || memcmp(head,"LIEGMU1\0",8))goto done;
    for(unsigned i=0;i<HEADER;++i)f->h[i]=(uint32_t)le(head+8+i*4,4);
    if(!geometry(f))goto done;
    for(unsigned i=0;i<FIELDS;++i) {
        if(fread(word,1,8,in)!=8 || le(word,8)!=f->sizes[i])goto done;
        blob *b=&f->b[i];b->bytes=(size_t)f->sizes[i];
        b->host=malloc(b->bytes);b->expected=malloc(b->bytes);
        if(!b->host || !b->expected || fread(b->host,1,b->bytes,in)!=b->bytes ||
           fread(b->expected,1,b->bytes,in)!=b->bytes)goto done;
    }
    ok=fgetc(in)==EOF && !ferror(in);
done:
    if(fclose(in))ok=0;
    return ok;
}
static lie_cuda_span slice(fixture *f,unsigned column,uint64_t offset,uint64_t bytes,int poison) {
    void *base=poison && f->poison[column]?f->poison[column]:f->b[column].device;
    return (lie_cuda_span){(unsigned char *)base+offset,bytes};
}
static lie_cuda_span part(lie_cuda_span base,uint64_t offset,uint64_t bytes) {
    return (lie_cuda_span){(unsigned char *)base.data+offset,bytes};
}
static int bind(fixture *f,int poison,lie_error *error) {
    unsigned r=f->h[1],n=f->h[2],layers=f->h[3],nk=f->h[4],nv=f->h[5],cap=f->h[6],cur=f->h[7];
    unsigned c=(2*nk+nv)*128,pw=c+nv*128+2*nv;
    uint64_t cb=(uint64_t)3*c*2,sb=(uint64_t)nv*128*128*4;
    uint64_t kb=(uint64_t)cap*nk*128*4,vb=(uint64_t)cap*nv*128*2,gb=(uint64_t)cap*nv*4;
    int32_t *meta=f->b[INTS].host,*select=f->b[SELECT].host;
    uint64_t held_at=(uint64_t)8*r+n+1,counts_at=held_at+(uint64_t)n*f->h[9];
    unsigned sum=0;
    for(unsigned s=0;s<n;++s) {
        if(select[s]<=0 || (unsigned)select[s]>r-sum || meta[counts_at+s]<0 ||
           (unsigned)meta[counts_at+s]>f->h[9])return 0;
        sum+=(unsigned)select[s];
        for(unsigned li=0;li<layers;++li) {
            int32_t bank=select[n+s*layers+li];if(bank<0 || bank>1)return 0;
            f->cs_seg[s][li]=f->cs_layer[li][s]=slice(f,CS,((uint64_t)s*layers+li)*cb,cb,poison);
            f->rs_seg[s][li]=f->rs_layer[li][s]=slice(f,RS,(((uint64_t)s*2+(unsigned)bank)*layers+li)*sb,sb,poison);
        }
        unsigned pending=(unsigned)meta[counts_at+s];
        f->seg[s]=(lie_cuda_gdn_segment){(unsigned)select[s],pending,
            pending?(lie_cuda_span){meta+held_at+(uint64_t)s*f->h[9],pending*4u}:(lie_cuda_span){0},
            {f->cs_seg[s],layers*sizeof(lie_cuda_span)},{f->rs_seg[s],layers*sizeof(lie_cuda_span)}};
    }
    if(sum!=r)return 0;
    f->tables=(lie_cuda_gdn_tables_args){1,sizeof(f->tables),n,layers,nk,nv,cap,cur,
                                      {f->seg,n*sizeof(lie_cuda_gdn_segment)}};
    if(lie_cuda_gdn_tables_pack(&f->tables,(lie_cuda_span){f->ints,f->b[INTS].bytes},
        (lie_cuda_span){f->ptrs,(uint64_t)2*layers*n*8},&f->info,error)!=LIE_OK)return 0;
    if(f->info.width!=f->h[9] || f->info.i32_bytes!=f->b[INTS].bytes ||
       memcmp(f->ints,f->b[INTS].host,f->b[INTS].bytes))return 0;
    for(unsigned li=0;li<layers;++li)for(unsigned s=0;s<n;++s) {
        if(f->ptrs[li*n+s]!=(int64_t)(uintptr_t)f->cs_layer[li][s].data ||
           f->ptrs[layers*n+li*n+s]!=(int64_t)(uintptr_t)f->rs_layer[li][s].data)return 0;
    }
    lie_cuda_span ints=slice(f,INTS,0,f->b[INTS].bytes,poison);
    lie_cuda_span ptrs={poison?f->poison_table:f->table,(uint64_t)2*layers*n*8};
    float epsilon;memcpy(&epsilon,&f->h[8],4);
    for(unsigned li=0;li<layers;++li) {
        lie_cuda_gdn_round_args *a=&f->round[li];memset(a,0,sizeof(*a));a->abi_version=1;a->struct_bytes=sizeof(*a);
        a->front=(lie_cuda_gdn_io_args){.abi_version=1,.struct_bytes=sizeof(a->front),.kind=LIE_GDN_IO_FRONT,
            .rows=r,.streams=n,.nk=nk,.nv=nv,.launch=f->launch,.stream=f->stream,
            .conv_loans={f->cs_layer[li],n*sizeof(lie_cuda_span)}};
        a->back=(lie_cuda_gdn_io_args){.abi_version=1,.struct_bytes=sizeof(a->back),.kind=LIE_GDN_IO_BACK,
            .rows=r,.nk=nk,.nv=nv,.epsilon=epsilon,.launch=f->launch,.stream=f->stream};
        a->tree=(lie_cuda_gdn_tree_args){.abi_version=1,.struct_bytes=sizeof(a->tree),.nodes=r,.streams=n,
            .max_rows=f->info.max_rows,.hk=nk,.hv=nv,.dv=128,.key_type=LIE_GDN_TREE_F32,.table_mode=1,
            .launch=f->launch,.stream=f->stream,.state_loans={f->rs_layer[li],n*sizeof(lie_cuda_span)}};
        a->front.buffers[LIE_GDN_IO_P]=a->back.buffers[LIE_GDN_IO_P]=slice(f,P,(uint64_t)li*r*pw*2,(uint64_t)r*pw*2,poison);
        a->front.buffers[LIE_GDN_IO_CONV_TABLE]=part(ptrs,(uint64_t)li*n*8,n*8u);
        a->front.buffers[LIE_GDN_IO_SID]=part(ints,f->info.sid*4,r*4u);
        a->front.buffers[LIE_GDN_IO_WINDOWS]=part(ints,f->info.windows*4,r*16u);
        a->front.buffers[LIE_GDN_IO_CONV_W]=slice(f,CW,(uint64_t)li*c*4*2,(uint64_t)c*4*2,poison);
        a->front.buffers[LIE_GDN_IO_A_LOG]=slice(f,AL,(uint64_t)li*nv*4,nv*4u,poison);
        a->front.buffers[LIE_GDN_IO_DT_BIAS]=slice(f,DT,(uint64_t)li*nv*4,nv*4u,poison);
        lie_cuda_span scratch[5]={slice(f,Q,0,(uint64_t)r*nk*128*4,0),
            slice(f,K,((uint64_t)cur*layers+li)*kb,(uint64_t)r*nk*128*4,0),
            slice(f,V,((uint64_t)cur*layers+li)*vb,(uint64_t)r*nv*128*2,0),
            slice(f,G,((uint64_t)cur*layers+li)*gb,(uint64_t)r*nv*4,0),
            slice(f,BETA,((uint64_t)cur*layers+li)*gb,(uint64_t)r*nv*4,0)};
        for(unsigned j=0;j<5;++j){a->front.buffers[LIE_GDN_IO_Q+j]=scratch[j];a->tree.buffers[LIE_GDN_TREE_Q+j]=scratch[j];}
        a->tree.buffers[LIE_GDN_TREE_TABLE]=part(ptrs,((uint64_t)layers+li)*n*8,n*8u);
        a->tree.buffers[LIE_GDN_TREE_STARTS]=part(ints,f->info.starts*4,(n+1u)*4u);
        a->tree.buffers[LIE_GDN_TREE_PLAN]=part(ints,f->info.plan*4,(uint64_t)r*3*4);
        a->tree.buffers[LIE_GDN_TREE_Y]=a->back.buffers[LIE_GDN_IO_Y]=slice(f,Y,(uint64_t)li*r*nv*128*2,(uint64_t)r*nv*128*2,0);
        if(f->info.folds) {
            a->tree.pending_nodes=cap;a->tree.pending_width=f->info.width;
            a->tree.pending_row_stride=f->info.width;a->tree.pending_count_stride=1;
            a->tree.buffers[LIE_GDN_TREE_PENDING_K]=slice(f,K,((uint64_t)(1u-cur)*layers+li)*kb,kb,poison);
            a->tree.buffers[LIE_GDN_TREE_PENDING_V]=slice(f,V,((uint64_t)(1u-cur)*layers+li)*vb,vb,poison);
            a->tree.buffers[LIE_GDN_TREE_PENDING_G]=slice(f,G,((uint64_t)(1u-cur)*layers+li)*gb,gb,poison);
            a->tree.buffers[LIE_GDN_TREE_PENDING_BETA]=slice(f,BETA,((uint64_t)(1u-cur)*layers+li)*gb,gb,poison);
            a->tree.buffers[LIE_GDN_TREE_PENDING_ROWS]=part(ints,f->info.held*4,(uint64_t)n*f->info.width*4);
            a->tree.buffers[LIE_GDN_TREE_PENDING_COUNTS]=part(ints,f->info.counts*4,n*4u);
        }
        a->back.buffers[LIE_GDN_IO_NORM_W]=slice(f,NW,(uint64_t)li*128*2,128*2u,poison);
        a->back.buffers[LIE_GDN_IO_OUT]=slice(f,OUT,(uint64_t)li*r*nv*128*2,(uint64_t)r*nv*128*2,0);
        a->back.buffers[LIE_GDN_IO_XS]=slice(f,XS,(uint64_t)li*r*nv*4*4,(uint64_t)r*nv*4*4,0);
        if(lie_cuda_gdn_round_guard_validate(a,(lie_cuda_span){f->guard,4},error)!=LIE_OK)return 0;
    }
    return 1;
}
static int allocate(fixture *f,cudaStream_t stream,lie_cuda_gdn_tree_launch launch,lie_error *error) {
    f->stream=stream;f->launch=launch;
    for(unsigned i=0;i<FIELDS;++i) {
        CU(cudaMalloc(&f->b[i].device,f->b[i].bytes));
        if(i<=NW || (i>=K && i<=BETA) || i==INTS)CU(cudaMalloc(&f->poison[i],f->b[i].bytes));
    }
    size_t p=(size_t)2*f->h[2]*f->h[3]*8;
    f->ints=malloc(f->b[INTS].bytes);f->ptrs=malloc(p);if(!f->ints || !f->ptrs)goto done;
    CU(cudaMalloc(&f->table,p));CU(cudaMalloc(&f->poison_table,p));CU(cudaMalloc(&f->guard,4));
    return bind(f,0,error);
done:return 0;
}
static int reset(fixture *f,unsigned suppressed,int poison,lie_error *error) {
    for(unsigned i=0;i<FIELDS;++i)
        CU(cudaMemcpyAsync(f->b[i].device,f->b[i].host,f->b[i].bytes,cudaMemcpyHostToDevice,f->stream));
    if(!bind(f,poison,error))goto done;
    if(!poison)CU(cudaMemcpyAsync(f->table,f->ptrs,(size_t)f->info.i64_bytes,cudaMemcpyHostToDevice,f->stream));
    CU(cudaMemsetAsync(f->guard,suppressed?1:0,4,f->stream));CU(cudaStreamSynchronize(f->stream));
    return 1;
done:return 0;
}
static lie_status enqueue(fixture *f,unsigned guarded,lie_error *error) {
    for(unsigned li=0;li<f->h[3];++li) {
        lie_status status=guarded?lie_cuda_gdn_round_guard_enqueue(&f->round[li],(lie_cuda_span){f->guard,4},error):
                                  lie_cuda_gdn_round_enqueue(&f->round[li],error);
        if(status!=LIE_OK)return status;
    }
    return LIE_OK;
}
static int compare(lie_cuda_span gpu,const void *expected,FILE *out,uint64_t *fields,uint64_t *bytes) {
    void *actual=malloc((size_t)gpu.bytes);if(!actual)return 0;
    int ok=cuda_ok(cudaMemcpy(actual,gpu.data,(size_t)gpu.bytes,cudaMemcpyDeviceToHost),__LINE__);
    if(ok && memcmp(actual,expected,(size_t)gpu.bytes)) {
        size_t at=0;unsigned char *x=actual;const unsigned char *y=expected;
        while(at<gpu.bytes && x[at]==y[at])++at;
        fprintf(stderr,"Multi byte mismatch at%zu of%" PRIu64 "\n",at,gpu.bytes);ok=0;
    }
    if(ok && out && fwrite(actual,1,(size_t)gpu.bytes,out)!=gpu.bytes)ok=0;
    if(ok){++*fields;*bytes+=gpu.bytes;}free(actual);return ok;
}
static int check(fixture *f,unsigned suppressed,int poison,FILE *out,uint64_t *fields,uint64_t *bytes) {
    for(unsigned i=0;i<FIELDS;++i) {
        if(!compare((lie_cuda_span){f->b[i].device,f->b[i].bytes},suppressed?f->b[i].host:f->b[i].expected,out,fields,bytes)) {
            fprintf(stderr,"Multi field%u differs\n",i);return 0;
        }
    }
    if(!poison && !compare((lie_cuda_span){f->table,f->info.i64_bytes},f->ptrs,NULL,fields,bytes))return 0;
    uint32_t guard=suppressed?0x01010101u:0;
    return compare((lie_cuda_span){f->guard,4},&guard,NULL,fields,bytes);
}
static int release(fixture *f) {
    int ok=1;
    for(unsigned i=0;i<FIELDS;++i) {
        if(f->b[i].device && !cuda_ok(cudaFree(f->b[i].device),__LINE__))ok=0;
        if(f->poison[i] && !cuda_ok(cudaFree(f->poison[i]),__LINE__))ok=0;
        free(f->b[i].host);free(f->b[i].expected);
    }
    if(f->table && !cuda_ok(cudaFree(f->table),__LINE__))ok=0;
    if(f->poison_table && !cuda_ok(cudaFree(f->poison_table),__LINE__))ok=0;
    if(f->guard && !cuda_ok(cudaFree(f->guard),__LINE__))ok=0;
    free(f->ints);free(f->ptrs);memset(f,0,sizeof(*f));return ok;
}
int main(int argc,char **argv) {
    if(argc<2 || argc>3)return 2;
    int corrupt=argc==3 && !strcmp(argv[2],"--corrupt-expected");
    const char *destination=argc==3 && !corrupt?argv[2]:NULL;
    int rc=125;unsigned completed=0;uint64_t passes=0,fields=0,bytes=0;
    cudaStream_t stream=NULL;cudaGraph_t graph=NULL;cudaGraphExec_t exec=NULL;FILE *output=NULL;
    fixture f={0};lie_error error={{0}};lie_cuda_gdn_tree_launch launch;
    CU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    if(lie_cuda_gdn_io_prepare(&launch,&error)!=LIE_OK)goto done;
    for(unsigned index=0;index<CASES;++index) {
        if(!read_fixture(&f,argv[1],index)) {
            fprintf(stderr,"Multi fixture parse refused case%u before GPU allocation\n",index);goto done;
        }
        if(!allocate(&f,stream,launch,&error))goto done;
        if(corrupt)((unsigned char *)f.b[OUT].expected)[0]^=1;
        for(unsigned mode=0;mode<8;++mode) {
            unsigned guarded=mode==1 || mode==2 || mode==3 || mode==5 || mode==6 || mode==7;
            unsigned suppressed=mode==2 || mode==3 || mode==6;int poison=mode==3;
            if(!reset(&f,suppressed,poison,&error))goto done;
            if(mode>=4)CU(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
            if(enqueue(&f,guarded,&error)!=LIE_OK)goto done;
            if(mode>=4){CU(cudaStreamEndCapture(stream,&graph));CU(cudaGraphInstantiateWithFlags(&exec,graph,0));}
            unsigned replays=mode==7?3u:mode>=4?2u:1u;
            for(unsigned replay=0;replay<replays;++replay) {
                unsigned blocked=mode==7?replay==1:suppressed;
                if(mode>=4) {
                    if(replay && !reset(&f,blocked,poison,&error))goto done;
                    CU(cudaGraphLaunch(exec,stream));
                }
                CU(cudaStreamSynchronize(stream));
                if(mode==0 && destination) {
                    char path[4096];if(!path_for(path,sizeof(path),destination,index,"-native.bin"))goto done;
                    output=fopen(path,"wb");if(!output)goto done;
                }
                if(!check(&f,blocked,poison,output,&fields,&bytes)) {
                    rc=99;fprintf(stderr,"Multi differs: case%u mode%u replay%u\n",index,mode,replay);goto done;
                }
                if(output){int code=fclose(output);output=NULL;if(code)goto done;}
                ++passes;
            }
            if(exec){CU(cudaGraphExecDestroy(exec));exec=NULL;}
            if(graph){CU(cudaGraphDestroy(graph));graph=NULL;}
        }
        printf("{\"case\":%u,\"rows\":%u,\"streams\":%u,\"layers\":%u,\"nk\":%u,\"nv\":%u,\"passes\":13,\"all_bytes_exact\":true}\n",
               index,f.h[1],f.h[2],f.h[3],f.h[4],f.h[5]);fflush(stdout);
        if(!release(&f))goto done;
        ++completed;
    }
    if(completed==CASES && passes==(uint64_t)CASES*13)rc=0;
done:
    if(output && fclose(output))rc=125;
    if(stream && !cuda_ok(cudaStreamSynchronize(stream),__LINE__))rc=125;
    if(exec && !cuda_ok(cudaGraphExecDestroy(exec),__LINE__))rc=125;
    if(graph && !cuda_ok(cudaGraphDestroy(graph),__LINE__))rc=125;
    if(!release(&f))rc=125;
    if(stream && !cuda_ok(cudaStreamDestroy(stream),__LINE__))rc=125;
    if(rc)fprintf(stderr,"Multi qualification failed: %s\n",error.message);
    printf("{\"exit_code\":%d,\"cases\":%u,\"passes\":%" PRIu64 ",\"fields_exact\":%" PRIu64 ",\"bytes_compared\":%" PRIu64 "}\n",rc,completed,passes,fields,bytes);
    return rc;
}
