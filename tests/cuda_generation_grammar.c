/* SPDX-License-Identifier: MIT */
/* Actual GPU mask/sampling/lifetime qualification on synthetic BF16 logits.
 * No model forward, performance or original-weight quality claim. */
#include "lie/cuda_grammar_mask.h"
#include "lie/cuda_sampling_streams.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <poll.h>
#include <stdio.h>
#include <string.h>
#define OK(x) do {lie_status s_=(x);if(s_!=LIE_OK){fprintf(stderr,"%s: %d %s\n",#x,s_,e.message);return 1;}} while(0)
#define GPU(x) do {cudaError_t s_=(x);if(s_!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(s_));return 1;}} while(0)
static void wait_for(lie_cuda_completion *c) {
    struct pollfd fds[2]={{lie_cuda_completion_fd(c,0),POLLIN,0},{lie_cuda_completion_fd(c,1),POLLIN,0}};
    assert(poll(fds,2,50)>=0);
}
int main(void) {
    enum {ROWS=3,VOCAB=129,WORDS=5};lie_error e={{0}};
    lie_cuda_memory_options mo={.abi_version=1,.struct_bytes=sizeof(mo),
        .pool={1,sizeof(lie_cache_pool_options),128,16,64u*1048576u},.metadata_budget_bytes=1048576};
    lie_cuda_memory *memory=NULL;OK(lie_cuda_memory_create(&mo,&memory,&e));
    void *stream=NULL;OK(lie_cuda_memory_pin(memory,&stream,&e));
    lie_wake_options wo={10,lie_cuda_completion_storage()};lie_cuda_completion *completion=NULL;
    OK(lie_cuda_completion_create(stream,&wo,&completion,&e));
    lie_draft_sampling profiles[ROWS]={0};
    lie_cuda_sampling_streams_options so={.abi_version=1,.struct_bytes=sizeof(so),
        .slots=ROWS,.max_stream_rows=1,.max_rows=ROWS,.vocabulary=VOCAB,.sampling=profiles,
        .device_budget_bytes=16u*1048576u,.pinned_budget_bytes=1048576,.metadata_budget_bytes=1048576};
    lie_cuda_sampling_streams *sampler=NULL;OK(lie_cuda_sampling_streams_create(memory,completion,&so,&sampler,&e));
    lie_cuda_span logits={.bytes=ROWS*VOCAB*2},guard={.bytes=4};
    OK(lie_cuda_memory_allocate(memory,logits.bytes,&logits.data,&e));
    OK(lie_cuda_memory_allocate(memory,guard.bytes,&guard.data,&e));
    uint32_t zero=0;GPU(cudaMemcpy(guard.data,&zero,4,cudaMemcpyHostToDevice));
    uint16_t source[ROWS*VOCAB],actual[ROWS*VOCAB];
    for(unsigned i=0;i<ROWS*VOCAB;++i)source[i]=0x3f80; /* exactly1.0 BF16 */
    for(unsigned row=0;row<ROWS;++row)source[row*VOCAB+'#']=0x447a; /* exactly1000 */
    int32_t bits[ROWS*WORDS];uint32_t indices[ROWS];
    for(unsigned variant=0;variant<3;++variant) {
        const unsigned constrained=variant==0?2:variant==1?3:0;
        memset(bits,0,sizeof(bits));indices[0]=0;indices[1]=variant==0?2:1;indices[2]=2;
        const unsigned selected[ROWS]={'"',variant==0?'t':' ','t'};
        for(unsigned i=0;i<constrained;++i)((uint32_t *)bits)[i*WORDS+selected[i]/32u]|=UINT32_C(1)<<(selected[i]%32u);
        GPU(cudaMemcpy(logits.data,source,sizeof(source),cudaMemcpyHostToDevice));
        lie_cuda_grammar_mask_options go={1,sizeof(go),VOCAB,ROWS,VOCAB,16u*1048576u,1048576,1048576};
        lie_cuda_grammar_mask *mask=NULL;OK(lie_cuda_grammar_mask_create(memory,completion,&go,&mask,&e));
        lie_grammar_constraint_window w={.rows=ROWS,.constrained_rows=constrained,.words=WORDS,.indices=indices,.bits=bits};
        OK(lie_cuda_grammar_mask_begin(mask,logits,VOCAB,0,&w,guard,&e));
        uint32_t submitted=0;
        for(unsigned tries=0;!submitted&&tries<1200;++tries) {
            OK(lie_cuda_grammar_mask_observe(mask,&submitted,&e));if(!submitted)wait_for(completion);
        }
        assert(submitted);
        int32_t starts[]={0,1,2,3};uint32_t slots[]={0,1,2};uint64_t positions[]={1,1,1};
        lie_cuda_sampling_streams_args args={1,sizeof(args),ROWS,ROWS,0,logits,guard,starts,slots,positions};
        lie_cuda_sampling_streams_ticket ticket={0};OK(lie_cuda_sampling_streams_begin(sampler,&args,&ticket,&e));
        uint32_t ready=0;
        for(unsigned tries=0;!ready&&tries<1200;++tries) {
            OK(lie_cuda_sampling_streams_observe(sampler,ticket,&ready,&e));if(!ready)wait_for(completion);
        }
        assert(ready);int32_t picked[ROWS];OK(lie_cuda_sampling_streams_take(sampler,ticket,picked,ROWS,&e));
        OK(lie_cuda_grammar_mask_take(mask,&e));GPU(cudaMemcpy(actual,logits.data,sizeof(actual),cudaMemcpyDeviceToHost));
        for(unsigned row=0;row<ROWS;++row) {
            int which=-1;for(unsigned i=0;i<constrained;++i)if(indices[i]==row)which=(int)i;
            assert(picked[row]==(which<0?'#':(int)selected[which]));
            for(unsigned col=0;col<VOCAB;++col) {
                bool allowed=which<0||col==selected[which];
                uint16_t expected=allowed?source[row*VOCAB+col]:0xff80; /* -Inf */
                assert(actual[row*VOCAB+col]==expected);
                assert((uint16_t)(actual[row*VOCAB+col]^1u)!=expected);
            }
        }
        lie_cuda_grammar_mask_status status;OK(lie_cuda_grammar_mask_snapshot(mask,&status,&e));
        /* No-mask is a recorded skip, not a completed GPU mask. */
        assert(status.calls==1&&status.completed_masks==(constrained>0)&&status.skipped==!constrained);
        assert((status.kernel_submissions>0)==(constrained>0));
        printf("{\"case\":%u,\"constrained_rows\":%u,\"full_BF16_values\":387,\"exact\":true,\"GPU_picks\":[%d,%d,%d],\"mask_kernels\":%llu,\"BF16_bits\":[",
            variant,constrained,picked[0],picked[1],picked[2],(unsigned long long)status.kernel_submissions);
        /* Retain every GPU output for an independent CPU oracle, including
         * unchanged rows and padding-vocabulary boundary columns. */
        for(unsigned i=0;i<ROWS*VOCAB;++i)printf("%s%u",i?",":"",(unsigned)actual[i]);
        puts("]}");
        OK(lie_cuda_grammar_mask_close(&mask,&e));
    }
    /* Abort a pending upload on its own queue without a sampling handoff. */
    lie_cuda_grammar_mask_options go={1,sizeof(go),VOCAB,ROWS,VOCAB,16u*1048576u,1048576,1048576};
    lie_cuda_grammar_mask *mask=NULL;OK(lie_cuda_grammar_mask_create(memory,completion,&go,&mask,&e));
    indices[0]=0;memset(bits,0,sizeof(bits));bits[0]=1;
    lie_grammar_constraint_window w={.rows=ROWS,.constrained_rows=1,.words=WORDS,.indices=indices,.bits=bits};
    OK(lie_cuda_grammar_mask_begin(mask,logits,VOCAB,0,&w,guard,&e));
    OK(lie_cuda_grammar_mask_abort(mask,&e));OK(lie_cuda_grammar_mask_close(&mask,&e));
    OK(lie_cuda_sampling_streams_close(&sampler,&e));OK(lie_cuda_completion_close(&completion,&e));
    OK(lie_cuda_memory_retire(memory,(lie_cache_buffer){logits.data,logits.bytes},&e));
    OK(lie_cuda_memory_retire(memory,(lie_cache_buffer){guard.data,guard.bytes},&e));
    OK(lie_cuda_memory_unpin(memory,&e));OK(lie_cuda_memory_close(&memory,&e));return 0;
}
