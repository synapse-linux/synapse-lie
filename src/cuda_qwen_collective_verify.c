/* SPDX-License-Identifier: MIT */
/* Original speculative accept and partial main-State commit binding.
 * Sampling production and stream grammar/emission remain separate owners. */
#include "cuda_qwen_collective_internal.h"
#include <stdio.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
static int loan(const void *v,size_t n,size_t alignment) {
    uintptr_t at=(uintptr_t)v;
    return !n || (v && !(at%alignment) && n<=UINTPTR_MAX-at);
}
static int overlap(const void *a,size_t na,const void *b,size_t nb) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    return na && nb && (x<=y?y-x<na:x-y<nb);
}
static int private_alias(lie_cuda_qwen_collective *p,const void *v,size_t n) {
    size_t width=(size_t)p->options.depth+1;
    return overlap(v,n,p,sizeof(*p)) || overlap(v,n,p->verify_workspace,p->verify_workspace_bytes) ||
        overlap(v,n,p->verify_parents,width*4) || overlap(v,n,p->verify_path,width*4) ||
        overlap(v,n,p->verify_tokens,(size_t)p->options.slots*width*4) ||
        overlap(v,n,p->verify_rows,(size_t)p->options.slots*width*8) || overlap(v,n,p->verify_positions,(size_t)p->options.slots*width*8);
}
lie_status lie_qcol_verify_plan(lie_cuda_qwen_collective *p,const lie_cuda_qwen_collective_verification *requests,uint32_t count,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));lie_qcol_batch *b=p->batch;
    if((p->phase!=LIE_QCOL_READY && p->phase!=LIE_QCOL_SAMPLED) || !count || count!=b->count || !loan(requests,(size_t)count*sizeof(*requests),_Alignof(lie_cuda_qwen_collective_verification)) ||
       private_alias(p,requests,(size_t)count*sizeof(*requests)))return fail(e,"Invalid collective verification cohort");
    /* Validate every caller loan before any private result is overwritten. */
    for(uint32_t i=0;i<count;++i) {
        lie_qcol_segment s=b->segments[i];const lie_cuda_qwen_collective_verification *v=requests+i;
        if(v->slot!=s.slot || v->rows!=s.rows || !s.logits || !v->remaining_outputs || v->remaining_outputs>p->output_limits[s.slot] ||
           (uint64_t)v->eos_count*4>SIZE_MAX || !loan(v->sampled,(size_t)v->rows*4,_Alignof(int32_t)) ||
           !loan(v->eos,(size_t)v->eos_count*4,_Alignof(int32_t)) || private_alias(p,v->sampled,(size_t)v->rows*4) ||
           private_alias(p,v->eos,(size_t)v->eos_count*4))return fail(e,"Invalid collective verification stream");
        for(uint32_t row=0;row<v->rows;++row)if(v->sampled[row]<0 || (uint32_t)v->sampled[row]>=p->c->vocab)return fail(e,"Verification sample is outside vocabulary");
        for(uint32_t row=0;row<v->eos_count;++row)if(v->eos[row]<0 || (uint32_t)v->eos[row]>=p->c->vocab)return fail(e,"Verification EOS is outside vocabulary");
    }
    int32_t counts[LIE_QCOL_SLOTS];
    for(uint32_t i=0;i<count;++i) {
        lie_qcol_segment s=b->segments[i];const lie_cuda_qwen_collective_verification *v=requests+i;
        const int32_t *tokens=(const int32_t *)b->b.tensors[LIE_QWB_IDS_HOST].data+s.at;
        /* A chain cannot contain more rows than its window; clipping room to
         * rows preserves original accept while bounding the owned path loan. */
        lie_draft_accept_args a={.abi_version=LIE_DRAFT_ACCEPT_ABI,.struct_bytes=sizeof(a),.rows=s.rows,
            .room=v->remaining_outputs<s.rows?v->remaining_outputs:s.rows,.eos_count=v->eos_count,
            .tokens=tokens,.parents=p->verify_parents,.sampled=v->sampled,.eos=v->eos,
            .workspace=p->verify_workspace,.workspace_bytes=p->verify_workspace_bytes,
            .path=p->verify_path,.path_capacity=p->options.depth+1};
        lie_draft_accept_result result;TRY(lie_draft_accept(&a,&result,e));
        int32_t *out=p->verify_tokens+(size_t)s.slot*(p->options.depth+1);
        int64_t *accepted=p->verify_rows+(size_t)s.slot*(p->options.depth+1);
        uint64_t *positions=p->verify_positions+(size_t)s.slot*(p->options.depth+1);
        for(uint32_t j=0;j<result.kept;++j) {
            uint32_t row=s.at+p->verify_path[j];accepted[j]=row;
            positions[j]=p->phase==LIE_QCOL_SAMPLED?p->sampling_positions[row]:(uint64_t)p->positions[s.slot]+p->verify_path[j]+1;
        }
        for(uint32_t j=1;j<result.kept;++j)out[j-1]=tokens[p->verify_path[j]];
        out[result.kept-1]=result.terminal;counts[i]=(int32_t)result.kept;
        p->verified[i]=(lie_cuda_qwen_collective_verified){s.slot,s.rows,result.kept,result.kept-1,out};
    }
    for(uint32_t i=0;i<count;++i)p->kept[b->segments[i].slot]=counts[i];
    p->verify_pending=1;p->verify_valid=0;p->verify_count=count;
    return LIE_OK;
}
lie_status lie_cuda_qwen_collective_verify(lie_cuda_qwen_collective *p,const lie_cuda_qwen_collective_verification *requests,uint32_t count,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));if(lie_qcol_request_active(p))return fail(e,"Original requests retain verification and capture");
    TRY(lie_qcol_verify_plan(p,requests,count,e));
    return lie_qcol_accept_prefix(p,e);
}
lie_status lie_cuda_qwen_collective_verified_get(lie_cuda_qwen_collective *p,const lie_cuda_qwen_collective_verified **out,uint32_t *count,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(p->phase!=LIE_QCOL_IDLE || !p->verify_valid || !out || !count ||
       !loan(out,sizeof(*out),_Alignof(lie_cuda_qwen_collective_verified *)) || !loan(count,sizeof(*count),_Alignof(uint32_t)) ||
       overlap(out,sizeof(*out),count,sizeof(*count)) || private_alias(p,out,sizeof(*out)) || private_alias(p,count,sizeof(*count)))
        return fail(e,"Verified collective outputs are unavailable");
    *out=p->verified;*count=p->verify_count;return LIE_OK;
}
