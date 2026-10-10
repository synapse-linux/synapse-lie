/* SPDX-License-Identifier: MIT */
/* Equal-input GPU operator diagnostic. No model, CPU arithmetic or owner
 * publication. Immutable fixtures come from the unchanged original extension.
 * Graphs/guards are exercised on the same sealed operands and retained loans. */
#include "lie/cuda_gdn_tree.h"
#include <cuda_runtime_api.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { BLOBS=39, HEADER=20 };
typedef struct { unsigned char *host; void *device; size_t bytes; } blob;
typedef struct {
    uint32_t h[HEADER]; unsigned count; blob b[BLOBS];
    void *states, *finals, *guard; size_t state_bytes, all_states;
    lie_cuda_span state_loans[12], final_loans[4];
    lie_cuda_gdn_replay_layer layer_loans[4];
    uint64_t table[28], final_table[4]; unsigned table_count;
    lie_cuda_gdn_tree_args tree; lie_cuda_gdn_replay_args replay;
} fixture;
static uint64_t le(const unsigned char *p,unsigned n) {
    uint64_t out=0;for(unsigned i=0;i<n;++i)out|=(uint64_t)p[i]<<(i*8);return out;
}
static int cuda_ok(cudaError_t code,unsigned line) {
    if(code==cudaSuccess)return 1;
    fprintf(stderr,"CUDA failed at line%u: %s\n",line,cudaGetErrorString(code));return 0;
}
#define CU(expr) do { if(!cuda_ok((expr),__LINE__))goto done; } while(0)
static int path_for(char *out,size_t cap,const char *root,unsigned index,const char *suffix) {
    int n=snprintf(out,cap,"%s/case-%03u%s",root,index,suffix);return n>=0 && (size_t)n<cap;
}
static int read_fixture(fixture *f,const char *root,unsigned index) {
    char path[4096];unsigned char header[88],word[8];size_t total=0;
    if(!path_for(path,sizeof(path),root,index,".bin"))return 0;
    FILE *in=fopen(path,"rb");if(!in)return 0;int ok=0;
    if(fread(header,1,sizeof(header),in)!=sizeof(header) || memcmp(header,"LIEGDN1\0",8))goto done;
    for(unsigned i=0;i<HEADER;++i)f->h[i]=(uint32_t)le(header+8+i*4,4);
    const uint32_t *h=f->h;
    if(h[0]!=1 || h[1]>1 || h[2]>1024 || !h[3] || h[3]>3 || !h[4] || !h[5] || h[5]>48 ||
       h[5]%h[4] || !h[6] || h[6]>513 || h[7]>1 || h[8]>32 || h[9]>1024 || h[10]>64 ||
       h[11]>3 || h[12]>7 || h[13]>3 || h[14]>1 || h[15]>1 || !h[16] || h[16]>3 ||
       h[17]>1 || h[18]>1 || h[19]>32 || (!h[1] && h[16]!=1))goto done;
    f->count=23+(h[1]?4*h[16]:0);
    for(unsigned i=0;i<f->count;++i) {
        if(fread(word,1,8,in)!=8)goto done;
        uint64_t n=le(word,8);if(n>64u*1024u*1024u || n>SIZE_MAX-total)goto done;
        total+=(size_t)n;if(total>128u*1024u*1024u)goto done;
        f->b[i].bytes=(size_t)n;
        if(n) {
            f->b[i].host=malloc((size_t)n);if(!f->b[i].host || fread(f->b[i].host,1,(size_t)n,in)!=n)goto done;
        }
    }
    if(fgetc(in)!=EOF || ferror(in))goto done;
    f->state_bytes=(size_t)h[5]*h[6]*128*4;
    f->all_states=f->state_bytes*h[3]*(h[1]?h[16]:1);
    if(f->b[18].bytes!=f->all_states || f->b[21].bytes!=f->all_states)goto done;
    if(h[1]) {
        if(f->b[19].bytes || f->b[22].bytes || f->b[20].bytes!=(h[17]?0:f->all_states))goto done;
    } else {
        size_t finals=h[14]?f->all_states:0;
        if(f->b[19].bytes!=(h[14] && !h[15]?finals:0) || f->b[22].bytes!=finals ||
           f->b[20].bytes!=(size_t)h[2]*h[5]*h[6]*2)goto done;
    }
    ok=1;
done:
    if(fclose(in))ok=0;
    return ok;
}
static lie_cuda_span span(blob b) { return (lie_cuda_span){b.device,b.bytes}; }
static int allocate(fixture *f,cudaStream_t stream,lie_cuda_gdn_tree_launch launch,lie_error *error) {
    const uint32_t *h=f->h;
    unsigned state_count=h[3]*(h[1]?h[16]:1);
    lie_cuda_gdn_tree_sizes ts={0};lie_cuda_gdn_replay_sizes rs={0};
    f->tree=(lie_cuda_gdn_tree_args){.abi_version=1,.struct_bytes=sizeof(f->tree),
        .nodes=h[2],.streams=h[3],.hk=h[4],.hv=h[5],.dv=h[6],.key_type=h[7],.slots=h[8],
        .max_rows=h[9],.pending_nodes=h[10],.pending_width=h[11],.pending_row_stride=h[12],
        .pending_count_stride=h[13],.save_final=h[14],.table_mode=h[18],.launch=launch,.stream=stream};
    f->replay=(lie_cuda_gdn_replay_args){.abi_version=1,.struct_bytes=sizeof(f->replay),
        .saved_nodes=h[2],.streams=h[3],.hk=h[4],.hv=h[5],.dv=h[6],.key_type=h[7],
        .layers=h[16],.width=h[11],.row_stride=h[12],.count_stride=h[13],.in_place=h[17],
        .launch=launch,.stream=stream};
    if(h[1]) {
        if(lie_cuda_gdn_replay_layout(&f->replay,&rs,error)!=LIE_OK)return 0;
    } else if(lie_cuda_gdn_tree_layout(&f->tree,&ts,error)!=LIE_OK)return 0;
    for(unsigned i=0;i<18;++i) {
        int generated=h[1]?i==0:i==5 || i==6 || i==16 || i==17;
        size_t n=h[1]?(i<4?(size_t)rs.bytes[i]:0):(size_t)ts.bytes[i];
        if(f->b[i].bytes!=(generated?0:n))return 0;
        if(generated && (!h[1] && (i==5 || i==16)))continue;
        if(n) {
            CU(cudaMalloc(&f->b[i].device,n));
            if(generated)f->b[i].bytes=n;
        }
    }
    for(unsigned i=23;i<f->count;++i) {
        unsigned column=(i-23)%4;
        size_t n=column==0?(size_t)rs.k_bytes:column==1?(size_t)rs.v_bytes:(size_t)rs.gate_bytes;
        if(f->b[i].bytes!=n)return 0;
        if(n)CU(cudaMalloc(&f->b[i].device,n));
    }
    CU(cudaMalloc(&f->states,f->all_states));
    if(h[14]) {
        if(h[15])f->finals=f->states;
        else CU(cudaMalloc(&f->finals,f->all_states));
    }
    CU(cudaMalloc(&f->guard,4));
    for(unsigned i=0;i<state_count;++i) {
        f->state_loans[i]=(lie_cuda_span){(unsigned char*)f->states+i*f->state_bytes,f->state_bytes};
        if(h[14])f->final_loans[i]=(lie_cuda_span){(unsigned char*)f->finals+i*f->state_bytes,f->state_bytes};
    }
    if(h[1]) {
        for(unsigned i=0;i<h[16];++i) {
            f->layer_loans[i]=(lie_cuda_gdn_replay_layer){span(f->b[23+4*i]),span(f->b[24+4*i]),
                                                       span(f->b[25+4*i]),span(f->b[26+4*i])};
            for(unsigned j=0;j<4;++j)f->table[f->table_count++]=(uintptr_t)f->b[23+4*i+j].device;
        }
        for(unsigned i=0;i<state_count;++i)f->table[f->table_count++]=(uintptr_t)f->state_loans[i].data;
        for(unsigned i=0;i<4;++i)f->replay.buffers[i]=span(f->b[i]);
        f->replay.layer_loans=(lie_cuda_span){f->layer_loans,h[16]*sizeof(f->layer_loans[0])};
        f->replay.state_loans=(lie_cuda_span){f->state_loans,state_count*sizeof(f->state_loans[0])};
        if(lie_cuda_gdn_replay_validate(&f->replay,&rs,error)!=LIE_OK)return 0;
    } else {
        for(unsigned i=0;i<18;++i)f->tree.buffers[i]=span(f->b[i]);
        if(h[18]) {
            for(unsigned i=0;i<h[3];++i) {
                f->table[f->table_count++]=(uintptr_t)f->state_loans[i].data;
                f->final_table[i]=(uintptr_t)f->final_loans[i].data;
            }
            f->tree.state_loans=(lie_cuda_span){f->state_loans,h[3]*sizeof(f->state_loans[0])};
            if(h[14])f->tree.final_loans=(lie_cuda_span){f->final_loans,h[3]*sizeof(f->final_loans[0])};
        } else {
            f->tree.buffers[5]=f->state_loans[0];
            if(h[14])f->tree.buffers[16]=f->final_loans[0];
        }
        if(lie_cuda_gdn_tree_validate(&f->tree,&ts,error)!=LIE_OK)return 0;
    }
    return 1;
done:return 0;
}
static int reset(fixture *f,cudaStream_t stream,unsigned suppressed,unsigned poison) {
    for(unsigned i=0;i<f->count;++i) {
        if(i>=18 && i<23)continue;
        if(f->b[i].host && f->b[i].bytes)CU(cudaMemcpyAsync(f->b[i].device,f->b[i].host,f->b[i].bytes,cudaMemcpyHostToDevice,stream));
    }
    CU(cudaMemcpyAsync(f->states,f->b[18].host,f->all_states,cudaMemcpyHostToDevice,stream));
    if(f->h[14] && !f->h[15])CU(cudaMemcpyAsync(f->finals,f->b[19].host,f->all_states,cudaMemcpyHostToDevice,stream));
    if(f->table_count) {
        unsigned i=f->h[1]?0:6;
        if(poison)CU(cudaMemsetAsync(f->b[i].device,0,f->b[i].bytes,stream));
        else CU(cudaMemcpyAsync(f->b[i].device,f->table,f->b[i].bytes,cudaMemcpyHostToDevice,stream));
    }
    if(f->h[14] && f->h[18]) {
        if(poison)CU(cudaMemsetAsync(f->b[17].device,0,f->b[17].bytes,stream));
        else CU(cudaMemcpyAsync(f->b[17].device,f->final_table,f->b[17].bytes,cudaMemcpyHostToDevice,stream));
    }
    /* cudaMemset is synchronous with respect to the scalar's host lifetime. */
    CU(cudaMemsetAsync(f->guard,suppressed?1:0,4,stream));
    CU(cudaStreamSynchronize(stream));return 1;
done:return 0;
}
static lie_status enqueue(fixture *f,unsigned guarded,lie_error *error) {
    lie_cuda_span guard={f->guard,4};
    if(f->h[1])return guarded?lie_cuda_gdn_replay_guard_enqueue(&f->replay,guard,error):lie_cuda_gdn_replay_enqueue(&f->replay,error);
    return guarded?lie_cuda_gdn_tree_guard_enqueue(&f->tree,guard,error):lie_cuda_gdn_tree_enqueue(&f->tree,error);
}
static int compare(void *gpu,const unsigned char *expected,size_t n,FILE *out,uint64_t *fields,uint64_t *bytes) {
    if(!n)return 1;
    unsigned char *actual=malloc(n);if(!actual)return 0;
    int ok=cuda_ok(cudaMemcpy(actual,gpu,n,cudaMemcpyDeviceToHost),__LINE__);
    if(ok && memcmp(actual,expected,n)) {
        size_t at=0;while(at<n && actual[at]==expected[at])++at;
        fprintf(stderr,"Byte mismatch at%zu of%zu: original%u native%u\n",at,n,expected[at],actual[at]);ok=0;
    }
    if(ok && out && fwrite(actual,1,n,out)!=n)ok=0;
    if(ok){++*fields;*bytes+=n;}free(actual);return ok;
}
static int check(fixture *f,unsigned suppressed,unsigned poison,FILE *out,uint64_t *fields,uint64_t *bytes) {
    unsigned output=f->h[1]?3:9;
    blob expected=suppressed?f->b[output]:f->b[20];
    if(!compare(f->b[output].device,expected.host,expected.bytes,out,fields,bytes))return 0;
    expected=f->b[suppressed?18:21];
    if(!compare(f->states,expected.host,expected.bytes,out,fields,bytes))return 0;
    if(f->h[14]) {
        expected=f->b[suppressed?(f->h[15]?18:19):22];
        if(!compare(f->finals,expected.host,expected.bytes,out,fields,bytes))return 0;
    }
    for(unsigned i=0;i<f->count;++i) {
        if(i==output || (i>=18 && i<23) || !f->b[i].host)continue;
        if(!compare(f->b[i].device,f->b[i].host,f->b[i].bytes,NULL,fields,bytes))return 0;
    }
    uint64_t zeros[28]={0};
    if(f->table_count && !compare(f->b[f->h[1]?0:6].device,(const unsigned char*)(poison?zeros:f->table),
                                 f->table_count*8,NULL,fields,bytes))return 0;
    if(f->h[14] && f->h[18] && !compare(f->b[17].device,(const unsigned char*)(poison?zeros:f->final_table),
                                      f->h[3]*8,NULL,fields,bytes))return 0;
    uint32_t guard=suppressed?0x01010101u:0;
    return compare(f->guard,(const unsigned char*)&guard,4,NULL,fields,bytes);
}
static int release(fixture *f) {
    int ok=1;
    for(unsigned i=0;i<f->count;++i) {
        if(f->b[i].device && !cuda_ok(cudaFree(f->b[i].device),__LINE__))ok=0;
        free(f->b[i].host);
    }
    if(f->guard && !cuda_ok(cudaFree(f->guard),__LINE__))ok=0;
    if(f->finals && f->finals!=f->states && !cuda_ok(cudaFree(f->finals),__LINE__))ok=0;
    if(f->states && !cuda_ok(cudaFree(f->states),__LINE__))ok=0;
    memset(f,0,sizeof(*f));return ok;
}
int main(int argc,char **argv) {
    if(argc<2 || argc>3)return 2;
    int corrupt=argc==3 && !strcmp(argv[2],"--corrupt-expected");
    const char *output=argc==3 && !corrupt?argv[2]:NULL;
    unsigned cases=0;char path[4096];int n=snprintf(path,sizeof(path),"%s/suite.txt",argv[1]);
    if(n<0 || (size_t)n>=sizeof(path))return 2;
    FILE *index=fopen(path,"r");if(!index)return 2;
    int valid=fscanf(index,"%u",&cases)==1 && cases==154;
    if(fclose(index))valid=0;
    if(!valid)return 2;
    int rc=125;cudaStream_t stream=NULL;cudaGraph_t graph=NULL;cudaGraphExec_t exec=NULL;
    fixture f={0};lie_error error={{0}};lie_cuda_gdn_tree_launch launch;
    uint64_t fields=0,bytes=0,passes=0;unsigned finished=0;FILE *native=NULL;
    CU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    if(lie_cuda_gdn_tree_prepare(&launch,&error)!=LIE_OK)goto done;
    for(unsigned i=0;i<cases;++i) {
        if(!read_fixture(&f,argv[1],i) || !allocate(&f,stream,launch,&error))goto done;
        if(corrupt) {
            blob *expected=f.b[20].bytes?&f.b[20]:&f.b[21];expected->host[0]^=1;
        }
        for(unsigned mode=0;mode<7;++mode) {
            unsigned guarded=mode==1 || mode==2 || mode==3 || mode==5 || mode==6;
            unsigned suppressed=mode==2 || mode==3 || mode==6,poison=mode==3;
            if(!reset(&f,stream,suppressed,poison))goto done;
            if(mode>=4)CU(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
            if(enqueue(&f,guarded,&error)!=LIE_OK)goto done;
            if(mode>=4) {
                CU(cudaStreamEndCapture(stream,&graph));
                CU(cudaGraphInstantiateWithFlags(&exec,graph,0));
            }
            for(unsigned replay=0;replay<(mode>=4?2u:1u);++replay) {
                if(mode>=4) {
                    if(replay && !reset(&f,stream,suppressed,poison))goto done;
                    CU(cudaGraphLaunch(exec,stream));
                }
                CU(cudaStreamSynchronize(stream));
                if(mode==0 && output) {
                    if(!path_for(path,sizeof(path),output,i,"-native.bin"))goto done;
                    native=fopen(path,"wb");if(!native)goto done;
                }
                if(!check(&f,suppressed,poison,native,&fields,&bytes)) {
                    rc=99;fprintf(stderr,"GDN differs: case%u mode%u replay%u\n",i,mode,replay);goto done;
                }
                if(native){int code=fclose(native);native=NULL;if(code)goto done;}
                ++passes;
            }
            if(exec){CU(cudaGraphExecDestroy(exec));exec=NULL;}
            if(graph){CU(cudaGraphDestroy(graph));graph=NULL;}
        }
        printf("{\"case\":%u,\"kind\":%u,\"slot_capacity\":%u,\"key_type\":%u,\"dv\":%u,\"passes\":10,\"all_bytes_exact\":true}\n",
               i,f.h[1],f.h[8],f.h[7],f.h[6]);fflush(stdout);
        if(!release(&f))goto done;
        ++finished;
    }
    if(finished==154 && passes==1540)rc=0;
done:
    if(native && fclose(native))rc=125;
    if(stream && !cuda_ok(cudaStreamSynchronize(stream),__LINE__))rc=125;
    if(exec && !cuda_ok(cudaGraphExecDestroy(exec),__LINE__))rc=125;
    if(graph && !cuda_ok(cudaGraphDestroy(graph),__LINE__))rc=125;
    if(!release(&f))rc=125;
    if(stream && !cuda_ok(cudaStreamDestroy(stream),__LINE__))rc=125;
    if(rc)fprintf(stderr,"GDN operator qualification failed: %s\n",error.message);
    printf("{\"exit_code\":%d,\"cases\":%u,\"passes\":%" PRIu64 ",\"fields_exact\":%" PRIu64 ",\"bytes_compared\":%" PRIu64 "}\n",
           rc,finished,passes,fields,bytes);return rc;
}
