/* SPDX-License-Identifier: MIT */
#include "lie/qwen_ssm_operand.h"
#include "lie/qwen_f16_projection.h"
bool lie_qwen_ssm_operand_plan_make(size_t m,size_t k,size_t budget,
    lie_qwen_ssm_operand_plan *out) {
    if(!out||m!=16384||k!=2560||budget<83886080)return false;
    const lie_qwen_ssm_operand_plan p={.abi_version=1,.m=16384,.k=2560,
      .blocks=1310720,.pack_grid=5120,.source_bytes=44564480,
      .operand_bytes=83886080};
    *out=p;return true;
}
bool lie_qwen_ssm_operand_plan_valid(const lie_qwen_ssm_operand_plan *p) {
    lie_qwen_ssm_operand_plan e;
    return p&&lie_qwen_ssm_operand_plan_make(p->m,p->k,SIZE_MAX,&e)&&
      p->abi_version==e.abi_version&&p->blocks==e.blocks&&
      p->pack_grid==e.pack_grid&&p->source_bytes==e.source_bytes&&
      p->operand_bytes==e.operand_bytes;
}
static bool span(const void *p,size_t n,size_t alignment) {
    const uintptr_t a=(uintptr_t)p;
    return p&&n&&a%alignment==0&&a<=UINTPTR_MAX-n;
}
static bool disjoint(const void *a,size_t an,const void *b,size_t bn) {
    const uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    return x+an<=y||y+bn<=x;
}
bool lie_qwen_ssm_operand_pack_valid(const void *source,size_t source_bytes,
    void *operand,size_t operand_bytes,const lie_qwen_ssm_operand_plan *p) {
    return lie_qwen_ssm_operand_plan_valid(p)&&
      source_bytes>=p->source_bytes&&operand_bytes>=p->operand_bytes&&
      span(source,source_bytes,2)&&span(operand,operand_bytes,16)&&
      disjoint(source,source_bytes,operand,operand_bytes);
}
static bool io_valid(const lie_qwen_ssm_operand_io *io,
    size_t operand_bytes,uint32_t m,uint32_t k) {
    lie_qwen_f16_projection_plan launch;
    if(!io||!lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_SSM,
         io->rows,m,k,&launch))return false;
    const void *ptr[]={io->operand,io->input,io->conv_weights,io->history,
      io->qkv,io->convolved};
    const size_t bytes[]={io->operand_bytes,io->input_bytes,io->conv_bytes,
      io->history_bytes,io->qkv_bytes,io->convolved_bytes};
    const size_t required[]={operand_bytes,(size_t)io->rows*k*2,
      10240u*4*4,10240u*3*4,(size_t)io->rows*m*4,
      (size_t)io->rows*10240*4};
    const size_t alignment[]={16,16,16,4,4,4};
    for(size_t i=0;i<6;++i){
      if(bytes[i]<required[i]||!span(ptr[i],bytes[i],alignment[i]))return false;
      for(size_t j=0;j<i;++j)
        if(!disjoint(ptr[i],bytes[i],ptr[j],bytes[j]))return false;
    }
    return true;
}

bool lie_qwen_ssm_operand_io_valid(const lie_qwen_ssm_operand_io *io,
    const lie_qwen_ssm_operand_plan *p) {
    return lie_qwen_ssm_operand_plan_valid(p)&&
      io_valid(io,p->operand_bytes,p->m,p->k);
}
bool lie_qwen_ssm_planar_io_valid(const lie_qwen_ssm_operand_io *io,
    const lie_qwen_q8_planar_plan *p) {
    return lie_qwen_q8_planar_plan_valid(p)&&p->m==16384&&p->k==2560&&
      io_valid(io,p->mirror_bytes,p->m,p->k);
}

bool lie_qwen_ssm_panel_plan_make(size_t m,size_t k,size_t budget,
    lie_qwen_ssm_panel_plan *out) {
    if(!out||m!=16384||k!=2560||budget<44564480)return false;
    const lie_qwen_ssm_panel_plan p={.abi_version=1,.m=16384,.k=2560,
      .blocks=1310720,.pack_grid=5120,.panel_blocks=8,.panel_bytes=272,
      .source_bytes=44564480,.mirror_bytes=44564480};
    *out=p;return true;
}
bool lie_qwen_ssm_panel_plan_valid(const lie_qwen_ssm_panel_plan *p) {
    lie_qwen_ssm_panel_plan e;
    return p&&lie_qwen_ssm_panel_plan_make(p->m,p->k,SIZE_MAX,&e)&&
      p->abi_version==e.abi_version&&p->blocks==e.blocks&&
      p->pack_grid==e.pack_grid&&p->panel_blocks==e.panel_blocks&&
      p->panel_bytes==e.panel_bytes&&p->source_bytes==e.source_bytes&&
      p->mirror_bytes==e.mirror_bytes;
}
bool lie_qwen_ssm_panel_pack_valid(const void *source,size_t source_bytes,
    void *mirror,size_t mirror_bytes,const lie_qwen_ssm_panel_plan *p) {
    return lie_qwen_ssm_panel_plan_valid(p)&&source_bytes>=p->source_bytes&&
      mirror_bytes>=p->mirror_bytes&&span(source,source_bytes,2)&&
      span(mirror,mirror_bytes,16)&&
      disjoint(source,source_bytes,mirror,mirror_bytes);
}
bool lie_qwen_ssm_panel_io_valid(const lie_qwen_ssm_operand_io *io,
    const lie_qwen_ssm_panel_plan *p) {
    return lie_qwen_ssm_panel_plan_valid(p)&&
      io_valid(io,p->mirror_bytes,p->m,p->k);
}
