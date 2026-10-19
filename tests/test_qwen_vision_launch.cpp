// SPDX-License-Identifier: MIT
// CPU launch/argument checks only; no numerical execution or inference.
#include "lie/hip_qwen_vision_kernels.h"
#include <hip/hip_runtime.h>
#include "reference/vision_launch_original.inc"
#include <cassert>
#include <cstring>
#include <limits>
#include <iostream>
using fake_vision_launch::calls;
namespace {
// Real distinct host addresses are passed through, never dereferenced by leaves.
float buffers[8]{};
void *p(unsigned n) {return &buffers[n];}
float *f(unsigned n) {return &buffers[n];}
void *stream=p(7);
unsigned checked=0;
void expect(const char *name,unsigned grid,std::initializer_list<std::uintptr_t> args) {
    assert(calls.size()==1);
    const auto &c=calls.front();
    assert(c.kernel==name && c.grid.x==grid && c.grid.y==1 && c.grid.z==1);
    assert(c.block.x==original_vision::kThreads && c.block.y==1 && c.block.z==1);
    assert(c.shared==0 && c.stream==stream);
    assert(c.arguments==std::vector<std::uintptr_t>(args));
    calls.clear(); ++checked;
}
std::uintptr_t ptr(unsigned n) {return reinterpret_cast<std::uintptr_t>(p(n));}
void image(unsigned height,unsigned width) {
    const unsigned count=height*width;
    assert(lie_hip_qwen_vision_patchify(reinterpret_cast<const uint8_t*>(p(0)),p(1),width*16,width,count,stream));
    expect("Patchify",original_vision::PatchGrid(count),{ptr(0),ptr(1),width*16,width,count});
    assert(lie_hip_qwen_vision_patch_position(f(0),f(1),f(2),height,width,count,stream));
    expect("PatchPosition",original_vision::HiddenGrid(count),{ptr(0),ptr(1),ptr(2),height,width,count});
    assert(lie_hip_qwen_vision_qkv_rope(f(0),f(1),p(2),p(3),p(4),count,width,stream));
    expect("QkvRope",original_vision::HiddenGrid(count),{ptr(0),ptr(1),ptr(2),ptr(3),ptr(4),count,width});
    for(unsigned norm_width:{original_vision::kHidden,original_vision::kMergeHidden}) {
        assert(lie_hip_qwen_vision_layer_norm(f(0),p(1),f(2),f(3),count,norm_width,stream));
        expect("LayerNorm",count,{ptr(0),ptr(1),ptr(2),ptr(3),norm_width});
    }
}
void plans() {
    // Integer geometry against the original expressions, including all patch
    // counts admitted by the existing 16M-pixel resize cap.
    for(uint32_t n=1;n<=65536;++n) {
        for(uint32_t width:{original_vision::kHidden,original_vision::kPatchDim,
                           original_vision::kFfn,original_vision::kMergeHidden}) {
            lie_gpu_launch_grid grid{};
            assert(lie_qwen_vision_flat_launch(n,width,&grid));
            assert(grid.x==(n*width+original_vision::kThreads-1)/original_vision::kThreads);
            assert(grid.y==1 && grid.z==1 && grid.threads==original_vision::kThreads);
            assert(lie_qwen_vision_norm_launch(n,width,&grid) && grid.x==n);
        }
    }
    lie_gpu_launch_grid grid{11,12,13,14},saved=grid;
    for(auto pair:std::vector<std::pair<uint32_t,uint32_t>>{{0,1},{1,0},{UINT32_MAX,1},{UINT32_MAX,UINT32_MAX}}) {
        assert(!lie_qwen_vision_flat_launch(pair.first,pair.second,&grid));
        assert(std::memcmp(&grid,&saved,sizeof(grid))==0);
    }
    assert(!lie_qwen_vision_flat_launch(1,1,nullptr));
    assert(lie_qwen_vision_flat_launch(UINT32_MAX-255,1,&grid));
    assert(grid.x==(UINT32_MAX-255u)/256u);
    grid=saved;
    assert(!lie_qwen_vision_norm_launch(2,UINT32_MAX,&grid));
    assert(std::memcmp(&grid,&saved,sizeof(grid))==0);
    assert(!lie_qwen_vision_norm_launch(0,1,&grid));
    assert(!lie_qwen_vision_norm_launch(1,0,&grid));
    assert(!lie_qwen_vision_norm_launch(1,1,nullptr));
    lie_qwen_vision_softmax_plan soft{{11,12,13,14},15},old=soft;
    for(auto pair:std::vector<std::pair<uint32_t,uint32_t>>{{0,1},{1,0},{1,2},{UINT32_MAX,1},{65536,65536}}) {
        assert(!lie_qwen_vision_softmax_launch(pair.first,pair.second,&soft));
        assert(std::memcmp(&soft,&old,sizeof(soft))==0);
    }
    assert(!lie_qwen_vision_softmax_launch(1,1,nullptr));
    for(auto pair:std::vector<std::pair<uint32_t,uint32_t>>{{0,2},{4,0},{4,1},{9,3},{6,2},{65540,2}})
        assert(!lie_qwen_vision_image_grid(pair.first,pair.second));
}
}
int main() {
    plans();
    for(auto shape:std::vector<std::pair<unsigned,unsigned>>{{2,2},{2,4},{4,2},{32,32},{64,64},{128,256},{256,256}})
        image(shape.first,shape.second);
    for(unsigned size:{1u,255u,256u,257u,1152u,4304u,4608u,147456u}) {
        for(unsigned width:{original_vision::kHidden,original_vision::kFfn,original_vision::kMergeHidden}) {
            assert(lie_hip_qwen_vision_bias_residual(f(0),f(1),f(2),size,width,stream));
            expect("BiasResidual",original_vision::SizeGrid(size),{ptr(0),ptr(1),ptr(2),size,width});
            for(bool approximate:{false,true}) {
                assert(lie_hip_qwen_vision_activate(f(0),f(1),p(2),size,width,approximate,stream));
                expect("Activate",original_vision::SizeGrid(size),{ptr(0),ptr(1),ptr(2),size,width,approximate});
            }
            assert(lie_hip_qwen_vision_finish(f(0),f(1),size,width,stream));
            expect("Finish",original_vision::SizeGrid(size),{ptr(0),ptr(1),size,width});
        }
    }
    for(unsigned length:{1u,1023u,1024u,1025u,2048u,2049u,4096u,4097u,8192u,8193u,65536u}) {
        for(unsigned rows:{1u,2u,64u,128u}) {
            if(rows>length)continue;
            assert(lie_hip_qwen_vision_softmax(f(0),p(1),length,rows,stream));
            const std::string name="Softmax<"+std::to_string(original_vision::Values(length))+">";
            expect(name.c_str(),original_vision::kHeads*rows,{ptr(0),ptr(1),length});
        }
    }
    for(unsigned rows:{1u,2u,63u,64u,65u,127u,128u}) {
        for(unsigned begin:{0u,1u,128u,65408u}) {
            assert(lie_hip_qwen_vision_attention_rows(f(0),p(1),begin,rows,stream));
            expect("AttentionRows",original_vision::HiddenGrid(rows),{ptr(0),ptr(1),begin,rows});
        }
    }
    // Refusal must enqueue nothing; caller pointers and output plans are not
    // modified. A null stream is valid HIP default-stream syntax.
    assert(!lie_hip_qwen_vision_patchify(nullptr,p(1),32,2,4,stream));
    assert(!lie_hip_qwen_vision_patchify(reinterpret_cast<uint8_t*>(p(0)),p(1),33,2,4,stream));
    assert(!lie_hip_qwen_vision_patch_position(f(0),f(1),f(2),3,2,4,stream));
    assert(!lie_hip_qwen_vision_layer_norm(f(0),nullptr,f(2),f(3),4,1152,stream));
    assert(!lie_hip_qwen_vision_bias_residual(f(0),f(1),f(2),1,0,stream));
    assert(!lie_hip_qwen_vision_activate(f(0),f(1),p(2),0,1152,false,stream));
    assert(!lie_hip_qwen_vision_qkv_rope(f(0),f(1),p(2),p(3),p(4),9,3,stream));
    assert(!lie_hip_qwen_vision_softmax(f(0),p(1),65536,65536,stream));
    assert(!lie_hip_qwen_vision_attention_rows(f(0),p(1),UINT32_MAX,1,stream));
    assert(!lie_hip_qwen_vision_finish(f(0),f(1),UINT32_MAX,1,stream));
    assert(calls.empty());
    stream=nullptr;
    assert(lie_hip_qwen_vision_finish(f(0),f(1),1,1152,stream));
    expect("Finish",1,{ptr(0),ptr(1),1,1152});
    std::cout<<"CPU enqueue metadata checks: "<<checked<<"; no GPU or numerical execution\n";
}
