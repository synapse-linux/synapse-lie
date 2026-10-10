// SPDX-License-Identifier: MIT
// Diagnostic arithmetic alternatives on retained GPU logits; no model forward.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <vector>
#include <string>
namespace {
void check(bool yes) { if(!yes) { std::fputs("Router weights probe failed\n",stderr);std::exit(90); } }
std::vector<unsigned char> read(const std::string &path,size_t size) {
    FILE *f=std::fopen(path.c_str(),"rb");check(f!=nullptr);
    std::vector<unsigned char> bytes(size);check(std::fread(bytes.data(),1,size,f)==size);
    check(std::fgetc(f)==EOF);check(std::fclose(f)==0);return bytes;
}
__device__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ float divide(float x,float y,unsigned mode) {
    float z;
    if(mode==1 || mode==4) { asm("div.full.f32 %0,%1,%2;":"=f"(z):"f"(x),"f"(y));return z; }
    if(mode==2) { asm("rcp.approx.ftz.f32 %0,%1;":"=f"(z):"f"(y));return x*z; }
    return x/y;
}
__device__ float exp_probe(float x,unsigned mode) {
    if(mode==3 || mode==4) {
        float y=x*0x1.715476p+0f,z;
        asm("ex2.approx.ftz.f32 %0,%1;":"=f"(z):"f"(y));return z;
    }
    if(mode==5)return expf(x);
    return __expf(x);
}
__global__ void run(const float *logits,int *picks,float *weights,unsigned mode) {
    if(threadIdx.x)return;
    unsigned r=blockIdx.x;float top=0,total=0,ex[10];
    for(unsigned slot=0;slot<10;++slot) {
        float best=-CUDART_INF_F;int chosen=-1;
        for(unsigned id=0;id<512;++id) {
            bool used=false;for(unsigned j=0;j<slot;++j)used|=picks[r*11+j]==(int)id;
            float v=logits[r*513+id];
            if(!used && (chosen<0 || v>best)) { best=v;chosen=id; }
        }
        if(!slot)top=best;
        ex[slot]=exp_probe(best-top,mode);total+=ex[slot];picks[r*11+slot]=chosen;
    }
    for(unsigned slot=0;slot<10;++slot)weights[r*11+slot]=bf(divide(ex[slot],total,mode));
    picks[r*11+10]=512;
    weights[r*11+10]=bf(divide(1.f,1.f+exp_probe(-bf(logits[r*513+512]),mode),mode));
}
}
int main(int argc,char **argv) {
    check(argc==3);const size_t logbytes=2048u*513u*4u,outbytes=2048u*11u*4u;
    auto logits=read(std::string(argv[1])+"/moe-083-logits.bin",logbytes);
    float *dl=nullptr,*dw=nullptr;int *dp=nullptr;
    check(cudaSetDevice(0)==cudaSuccess);
    check(cudaMalloc(&dl,logbytes)==cudaSuccess && cudaMalloc(&dw,outbytes)==cudaSuccess && cudaMalloc(&dp,outbytes)==cudaSuccess);
    check(cudaMemcpy(dl,logits.data(),logbytes,cudaMemcpyHostToDevice)==cudaSuccess);
    for(unsigned mode=0;mode<6;++mode) {
        run<<<2048,1>>>(dl,dp,dw,mode);check(cudaGetLastError()==cudaSuccess && cudaDeviceSynchronize()==cudaSuccess);
        std::vector<unsigned char> bytes(outbytes);
        for(unsigned i=0;i<2;++i) {
            check(cudaMemcpy(bytes.data(),i?(void*)dp:(void*)dw,outbytes,cudaMemcpyDeviceToHost)==cudaSuccess);
            auto path=std::string(argv[2])+"/variant-"+std::to_string(mode)+(i?"-picks.bin":"-weights.bin");
            FILE *f=std::fopen(path.c_str(),"wb");check(f!=nullptr);
            check(std::fwrite(bytes.data(),1,outbytes,f)==outbytes && std::fclose(f)==0);
        }
    }
    check(cudaFree(dp)==cudaSuccess && cudaFree(dw)==cudaSuccess && cudaFree(dl)==cudaSuccess);
    std::puts("{\"exit_code\":0,\"rows\":2048,\"variants\":6,\"scope\":\"Diagnostic GPU arithmetic only\"}");return 0;
}
