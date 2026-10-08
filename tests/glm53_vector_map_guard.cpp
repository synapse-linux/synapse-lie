/* SPDX-License-Identifier: MIT */
/* Execute the production host wrapper/checks with byte-write launch spies.
 * No HIP runtime, device query, weight arithmetic or CPU model forward. */
#include "../src/models/glm53/gpu_internal.h"
#include "../src/models/glm53/qwen_quant_internal.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct lie_glm53_gpu_buffer {
    lie_glm53_gpu *owner;
    float *data;
    size_t bytes;
    bool readonly;
};
struct lie_glm53_gpu {
    void *stream;
    lie_glm53_gpu_buffer *routes_buffer;
    bool failed;
};
static unsigned checks,zero_calls,pack_calls,project_calls,completion_calls;
#define CHECK(x) do {if(!(x)){std::fprintf(stderr,"Check failed %d: %s\n",__LINE__,#x);std::exit(1);}++checks;} while(0)
#include "../src/models/glm53/gpu_buffer_checks.hip.inc"
enum hipError_t {hipSuccess=0};
static lie_status fail(lie_error *e,lie_status status,const char *message) {
    if(e)std::snprintf(e->message,sizeof(e->message),"%s",message);
    return status;
}
static lie_status owned(lie_glm53_gpu *g,lie_error *e) {
    return !g?fail(e,LIE_INVALID,"Missing mock context"):
        g->failed?fail(e,LIE_BACKEND_FAILED,"Poisoned mock context"):LIE_OK;
}
static lie_status checked(lie_glm53_gpu *,hipError_t status,lie_error *) {
    return status==hipSuccess?LIE_OK:LIE_BACKEND_FAILED;
}
static hipError_t hipMemsetAsync(void *out,int value,size_t bytes,void *) {
    ++zero_calls;std::memset(out,value,bytes);return hipSuccess;
}
extern "C" int lie_glm53_qwen_pack_launch(void *,const float *,void *packed,uint32_t columns) {
    ++pack_calls;std::memset(packed,0x3c,static_cast<size_t>(columns/32)*36);return 0;
}
extern "C" int lie_glm53_qwen_project_launch(void *,const void *,const void *,
    const int32_t *,float *out,uint32_t,uint32_t,uint32_t rows,uint32_t) {
    ++project_calls;std::memset(out,0x17,static_cast<size_t>(rows)*4);return 0;
}
static lie_status complete(lie_glm53_gpu *,lie_error *) {
    ++completion_calls;return LIE_OK;
}
#ifndef GLM53_VECTOR_WRAPPER
#define GLM53_VECTOR_WRAPPER "../src/models/glm53/qwen_quant_wrapper.hip.inc"
#endif
#include GLM53_VECTOR_WRAPPER

struct fixture {
    unsigned type,k,m;
    lie_glm53_gpu g{};
    std::vector<unsigned char> out_bytes,other_bytes,packed_bytes,input_bytes,weight_bytes,map_bytes;
    lie_glm53_gpu_buffer out,other,packed,input,weight,map;
    fixture(unsigned t,unsigned width,unsigned rows):
        type(t),k(width),m(rows),out_bytes(rows*4),other_bytes(rows*4),
        packed_bytes(width/32*36+4+64),input_bytes(width*4),
        weight_bytes(row_bytes(t,width)*rows),
        map_bytes(std::max({weight_bytes.size(),input_bytes.size(),out_bytes.size(),packed_bytes.size()})+64),
        out{&g,reinterpret_cast<float *>(out_bytes.data()),out_bytes.size(),false},
        other{&g,reinterpret_cast<float *>(other_bytes.data()),other_bytes.size(),false},
        packed{&g,reinterpret_cast<float *>(packed_bytes.data()),width/32*36+4,false},
        input{&g,reinterpret_cast<float *>(input_bytes.data()),input_bytes.size(),false},
        weight{&g,reinterpret_cast<float *>(weight_bytes.data()),weight_bytes.size(),false},
        map{&g,reinterpret_cast<float *>(map_bytes.data()),map_bytes.size(),false} {}
    void reset() {
        for(auto *v:{&out_bytes,&other_bytes,&packed_bytes,&input_bytes,&weight_bytes,&map_bytes})
            std::fill(v->begin(),v->end(),0xa5);
        zero_calls=pack_calls=project_calls=completion_calls=0;g.failed=false;g.routes_buffer=nullptr;
    }
    void unchanged() const {
        for(auto *v:{&out_bytes,&other_bytes,&packed_bytes,&input_bytes,&weight_bytes,&map_bytes})
            CHECK(std::all_of(v->begin(),v->end(),[](unsigned char b){return b==0xa5;}));
        CHECK(!zero_calls && !pack_calls && !project_calls && !completion_calls && !g.failed);
    }
    lie_status call(unsigned field,bool late=false) {
        lie_error e={{0}};
        lie_glm53_gpu_buffer alias=map;
        lie_glm53_gpu_buffer *p=&packed,*o=&out;
        const lie_glm53_gpu_buffer *x=&input,*w=&weight;
        if(field==0){alias.bytes=packed.bytes;p=&alias;}
        if(field==1){alias.bytes=input.bytes;x=&alias;}
        if(field==2){alias.bytes=out.bytes;if(!late)o=&alias;}
        if(field==3){alias.bytes=weight.bytes;if(!late)w=&alias;}
        if(!late)return lie_glm53_gpu_qwen_matvec(&g,o,p,w,type,k,m,1,0,x,1,&e);
        lie_glm53_qwen_projection d[]={
            {&out,&weight,type,m,1,0,1},
            {field==2?&alias:&other,field==3?&alias:&weight,type,m,1,0,1}};
        return lie_glm53_gpu_qwen_matvecs(&g,p,x,k,d,2,&e);
    }
};
int main() {
    const unsigned shapes[][3]={{8,128,8192},{8,256,4},{10,256,4},{12,256,4},{16,256,4}};
    for(const auto &shape:shapes) {
        fixture f(shape[0],shape[1],shape[2]);
        for(unsigned field=0;field<4;++field) {
            f.reset();f.g.routes_buffer=&f.map;
            lie_status status=f.call(field);
            if(status!=LIE_INVALID)std::fprintf(stderr,
                "Active map alias admitted: type%u K%u field%u status%d zero/pack/project=%u/%u/%u\n",
                f.type,f.k,field,static_cast<int>(status),zero_calls,pack_calls,project_calls);
            CHECK(status==LIE_INVALID);f.unchanged();
        }
        for(unsigned field=2;field<4;++field) {
            f.reset();f.g.routes_buffer=&f.map;
            CHECK(f.call(field,true)==LIE_INVALID);f.unchanged();
        }
        /* An active map is not a blanket ban on disjoint FIFO vector work. */
        for(unsigned count=1;count<=2;++count) {
            f.reset();f.g.routes_buffer=&f.map;
            CHECK(f.call(4,count==2)==LIE_OK);
            CHECK(zero_calls==1 && pack_calls==1 && project_calls==count && completion_calls==1);
            CHECK(std::all_of(f.map_bytes.begin(),f.map_bytes.end(),[](unsigned char b){return b==0xa5;}));
        }
        /* Exactly adjacent views are disjoint; packing/zero IDs must stop at
         * the recorded extent rather than overwrite the map's first byte. */
        f.reset();
        lie_glm53_gpu_buffer adjacent={&f.g,reinterpret_cast<float *>(f.packed_bytes.data()+f.packed.bytes),64,false};
        f.g.routes_buffer=&adjacent;
        CHECK(f.call(4)==LIE_OK);
        CHECK(std::all_of(f.packed_bytes.begin()+f.packed.bytes,f.packed_bytes.end(),
            [](unsigned char b){return b==0xa5;}));
        /* Once the ticket is retired, the former map range is reusable. */
        for(unsigned field=0;field<4;++field) {
            f.reset();CHECK(f.call(field)==LIE_OK);
            CHECK(zero_calls==1 && pack_calls==1 && project_calls==1 && completion_calls==1);
        }
    }
    std::printf("CPU Flash vector/map guard: %u checks pass; production host wrapper only, no GPU or numerical forward\n",checks);
    return 0;
}
