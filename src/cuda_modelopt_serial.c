/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* TensorFold qwen4_exp/cuda/decode.py::serial_decode at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788; LICENSE/NOTICE retained.
 * LIE C17 owns client-demand scheduling on the shared inference queue. */
#include "lie/cuda_modelopt_serial.h"
#include "cuda_modelopt_sampling_internal.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

struct lie_cuda_modelopt_serial {
    pthread_t owner;int device;
    const lie_qwen_mlx_config *cfg;
    lie_cuda_modelopt_resources *resources;
    lie_cuda_modelopt_prefill *prefill;
    lie_cuda_modelopt_decode *decode;
    lie_draft_sampling default_sampling;
    lie_cuda_modelopt_reply reply;
    uint32_t reply_holds;
    lie_cuda_modelopt_serial_phase phase;
    uint32_t capacity,depth,max_tokens,emitted,stop_eos,decode_active,selected,failed;
    int32_t pending;
};
static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static lie_status check(lie_cuda_modelopt_serial *r,uint32_t allow_failed,lie_error *e) {
    if(!r)return fail(e,LIE_INVALID,"Missing ModelOpt serial request owner");
    if(!pthread_equal(r->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"ModelOpt serial request belongs to another thread");
    int device;
    if(cudaGetDevice(&device)!=cudaSuccess) {
        r->failed=1;r->phase=LIE_MODELOPT_SERIAL_FAILED;
        return fail(e,LIE_BACKEND_FAILED,"Cannot inspect ModelOpt serial CUDA device");
    }
    if(device!=r->device)
        return fail(e,LIE_WRONG_OWNER,"ModelOpt serial request belongs to another CUDA device");
    if(!allow_failed && r->failed)
        return fail(e,LIE_BACKEND_FAILED,"ModelOpt serial request is poisoned");
    return LIE_OK;
}
static lie_status poison(lie_cuda_modelopt_serial *r,lie_status s) {
    r->failed=1;r->phase=LIE_MODELOPT_SERIAL_FAILED;return s;
}
static int eos(const lie_cuda_modelopt_serial *r,int32_t token) {
    for(uint32_t i=0;i<r->cfg->eos_count;++i)
        if(token>=0 && (uint32_t)token==r->cfg->eos[i])return 1;
    return 0;
}
static lie_status release_reply(lie_cuda_modelopt_serial *r,lie_error *e) {
    lie_status s;
    if(r->reply_holds&8) {
        s=lie_cuda_logprob_capture_release(r->reply.capture,e);
        if(s!=LIE_OK)return s;
        r->reply_holds&=~8u;
    }
    if(r->reply_holds&4) {
        s=lie_probabilities_release(r->reply.probabilities,e);
        if(s!=LIE_OK)return s;
        r->reply_holds&=~4u;
    }
    if(r->reply_holds&2) {
        s=lie_cuda_grammar_mask_release(r->reply.mask,e);
        if(s!=LIE_OK)return s;
        r->reply_holds&=~2u;
    }
    if(r->reply_holds&1) {
        s=lie_grammar_constraint_release(r->reply.grammar,e);
        if(s!=LIE_OK)return s;
        r->reply_holds&=~1u;
    }
    r->reply=(lie_cuda_modelopt_reply){0};return LIE_OK;
}
static lie_status hold_reply(lie_cuda_modelopt_serial *r,
    const lie_cuda_modelopt_reply *reply,lie_error *e) {
    if(!reply)return LIE_OK;
    r->reply=*reply;
    lie_status s=LIE_OK;
    if(reply->grammar) {
        s=lie_grammar_constraint_hold(reply->grammar,e);
        if(s!=LIE_OK)goto failed;
        r->reply_holds|=1;
        s=lie_cuda_grammar_mask_hold(reply->mask,e);
        if(s!=LIE_OK)goto failed;
        r->reply_holds|=2;
    }
    if(reply->probabilities) {
        s=lie_probabilities_hold(reply->probabilities,e);
        if(s!=LIE_OK)goto failed;
        r->reply_holds|=4;
        s=lie_cuda_logprob_capture_hold(reply->capture,e);
        if(s!=LIE_OK)goto failed;
        r->reply_holds|=8;
    }
    return LIE_OK;
failed:
    {lie_error ignored={0};
     lie_status cleanup=release_reply(r,&ignored);
     return cleanup==LIE_OK?s:cleanup;}
}
static lie_status validate_reply(lie_cuda_modelopt_serial *r,
    const lie_cuda_modelopt_reply *reply,lie_error *e) {
    if(!reply)return LIE_OK;
    if((!!reply->grammar)!=(!!reply->mask) ||
       (!!reply->probabilities)!=(!!reply->capture) ||
       (reply->grammar && reply->probabilities))
        return fail(e,LIE_INVALID,"Invalid ModelOpt serial reply controls");
    if(reply->grammar) {
        lie_grammar_constraint_status grammar;
        lie_status s=lie_grammar_constraint_snapshot(reply->grammar,&grammar,e);
        if(s!=LIE_OK)return s;
        lie_cuda_grammar_mask_status mask;
        s=lie_cuda_grammar_mask_snapshot(reply->mask,&mask,e);
        if(s!=LIE_OK)return s;
        lie_cuda_grammar_mask_sizes mask_sizes;
        s=lie_cuda_grammar_mask_sizes_get(reply->mask,&mask_sizes,e);
        if(s!=LIE_OK)return s;
        if(grammar.failed || grammar.vocabulary!=r->cfg->vocab ||
           grammar.maximum_rows<1 || grammar.windows ||
           grammar.advanced_tokens || grammar.holds ||
           mask.phase!=LIE_GMASK_IDLE || mask.holds ||
           mask_sizes.vocabulary!=r->cfg->vocab ||
           mask_sizes.maximum_columns<r->cfg->vocab ||
           mask_sizes.maximum_rows<1)
            return fail(e,LIE_INVALID,"ModelOpt grammar must be a fresh idle reply");
    }
    if(reply->probabilities) {
        uint32_t vocab=0;
        lie_status s=lie_probabilities_vocabulary(reply->probabilities,&vocab,e);
        if(s!=LIE_OK)return s;
        lie_cuda_logprob_capture_status capture;
        s=lie_cuda_logprob_capture_snapshot(reply->capture,&capture,e);
        if(s!=LIE_OK)return s;
        lie_probabilities_status probabilities;
        s=lie_probabilities_snapshot(reply->probabilities,&probabilities,e);
        if(s!=LIE_OK)return s;
        lie_cuda_logprob_capture_sizes capture_sizes;
        s=lie_cuda_logprob_capture_sizes_get(reply->capture,&capture_sizes,e);
        if(s!=LIE_OK)return s;
        if(vocab!=r->cfg->vocab ||
           capture.holds || capture.collector_retained ||
           capture_sizes.columns!=r->cfg->vocab ||
           capture_sizes.top!=probabilities.top ||
           capture_sizes.top_count!=probabilities.top_capacity ||
           capture_sizes.maximum_tokens<1 ||
           capture_sizes.maximum_source_rows<1 ||
           capture.phase!=LIE_LCAP_IDLE)
            return fail(e,LIE_INVALID,"ModelOpt probability capture is not ready");
    }
    return LIE_OK;
}
lie_status lie_cuda_modelopt_serial_create(lie_cuda_modelopt_resources *resources,
    lie_cuda_modelopt_prefill *prefill,lie_cuda_modelopt_decode *decode,
    const lie_draft_sampling *default_sampling,
    lie_cuda_modelopt_serial **out,lie_error *e) {
    if(!resources || !prefill || !decode || !out || *out ||
       !lie_modelopt_sampling_valid(default_sampling))
        return fail(e,LIE_INVALID,"Invalid ModelOpt serial request dependencies");
    int device;
    if(cudaGetDevice(&device)!=cudaSuccess)
        return fail(e,LIE_BACKEND_FAILED,"Cannot inspect ModelOpt serial CUDA device");
    lie_cuda_modelopt_resource_view view;
    lie_cuda_modelopt_resource_ticket ticket;
    lie_status s=lie_cuda_modelopt_resources_borrow(resources,&view,&ticket,e);
    if(s!=LIE_OK)return s;
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(view.catalogue);
    uint32_t capacity=view.layout?view.layout->options.capacity:0;
    uint32_t depth=view.layout?view.layout->options.depth:0;
    s=lie_cuda_modelopt_resources_retire(resources,ticket,e);
    if(s!=LIE_OK)return s;
    if(!cfg || cfg->quant_kind!=LIE_QWEN_QUANT_MODELOPT ||
       !cfg->vocab || !capacity || depth>=capacity)
        return fail(e,LIE_INVALID,"ModelOpt serial request lacks a text model");
    lie_cuda_modelopt_serial *r=calloc(1,sizeof(*r));
    if(!r)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate ModelOpt serial request owner");
    r->owner=pthread_self();r->device=device;r->cfg=cfg;
    r->capacity=capacity;r->depth=depth;
    r->default_sampling=*default_sampling;
    r->resources=resources;r->prefill=prefill;r->decode=decode;
    r->phase=LIE_MODELOPT_SERIAL_IDLE;
    *out=r;return LIE_OK;
}
lie_status lie_cuda_modelopt_serial_begin(lie_cuda_modelopt_serial *r,
    const lie_cuda_modelopt_serial_request *a,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(!a || r->phase!=LIE_MODELOPT_SERIAL_IDLE ||
       a->abi_version!=LIE_CUDA_MODELOPT_SERIAL_ABI ||
       a->struct_bytes!=sizeof(*a) || a->stop_eos>1 ||
       a->sampling_override>1 ||
       (a->sampling_override && !lie_modelopt_sampling_valid(&a->sampling)) ||
       !a->prompt || !a->prompt_count)
        return fail(e,LIE_INVALID,"Invalid ModelOpt serial request");
    uint32_t reserved=r->depth+1;
    if(r->capacity<=reserved ||
       a->prompt_count>=r->capacity-reserved)
        return fail(e,LIE_INVALID,"ModelOpt prompt leaves no reply context room");
    uint32_t room=r->capacity-reserved-a->prompt_count;
    for(uint32_t i=0;i<a->prompt_count;++i)
        if(a->prompt[i]<0 || (uint32_t)a->prompt[i]>=r->cfg->vocab)
            return fail(e,LIE_INVALID,"ModelOpt prompt token is outside vocabulary");
    s=validate_reply(r,a->reply,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_resources_select_serial(r->resources,e);
    if(s!=LIE_OK)return s;
    r->selected=1;
    s=hold_reply(r,a->reply,e);
    if(s!=LIE_OK) {
        lie_status release=lie_cuda_modelopt_resources_select_primary(r->resources,e);
        if(release!=LIE_OK)return poison(r,release);
        r->selected=0;return s;
    }
    const lie_draft_sampling *sampling=a->sampling_override?
        &a->sampling:&r->default_sampling;
    s=lie_cuda_modelopt_prefill_set_sampling(r->prefill,sampling,e);
    if(s!=LIE_OK)return poison(r,s);
    s=lie_cuda_modelopt_decode_set_sampling(r->decode,sampling,e);
    if(s!=LIE_OK)return poison(r,s);
    if(r->reply.grammar || r->reply.probabilities)
        s=lie_cuda_modelopt_prefill_begin_reply(r->prefill,a->prompt,
            a->prompt_count,&r->reply,e);
    else s=lie_cuda_modelopt_prefill_begin(r->prefill,a->prompt,a->prompt_count,e);
    if(s!=LIE_OK)return poison(r,s);
    r->max_tokens=a->max_tokens<room?a->max_tokens:room;
    if(!r->max_tokens)r->max_tokens=1;
    r->emitted=0;r->stop_eos=a->stop_eos;
    r->phase=LIE_MODELOPT_SERIAL_PREFILL;return LIE_OK;
}
lie_status lie_cuda_modelopt_serial_advance(lie_cuda_modelopt_serial *r,
    uint32_t *ready,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(!ready || r->phase==LIE_MODELOPT_SERIAL_IDLE ||
       r->phase==LIE_MODELOPT_SERIAL_DONE)
        return fail(e,LIE_INVALID,"ModelOpt serial request has no active frontier");
    *ready=0;
    if(r->phase==LIE_MODELOPT_SERIAL_PREFILL) {
        uint32_t done=0;
        s=lie_cuda_modelopt_prefill_advance(r->prefill,&done,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!done)return LIE_OK;
        s=lie_cuda_modelopt_prefill_first(r->prefill,&r->pending,e);
        if(s!=LIE_OK)return poison(r,s);
        s=lie_cuda_modelopt_prefill_release(r->prefill,e);
        if(s!=LIE_OK)return poison(r,s);
        r->phase=LIE_MODELOPT_SERIAL_EMIT;*ready=1;return LIE_OK;
    }
    if(r->phase==LIE_MODELOPT_SERIAL_DECODE) {
        if(!r->decode_active) {
            lie_cuda_modelopt_decode_window w={
                .abi_version=LIE_CUDA_MODELOPT_DECODE_ABI,
                .struct_bytes=sizeof(w),.rows=1,
                .remaining=r->max_tokens-r->emitted,
                .stop_eos=r->stop_eos,.tokens=&r->pending,
                .disable_graphs=1,
                .reply=(r->reply.grammar || r->reply.probabilities)?
                    &r->reply:NULL};
            uint32_t accepted=0;
            s=lie_cuda_modelopt_decode_begin(r->decode,&w,&accepted,e);
            if(s!=LIE_OK)return poison(r,s);
            if(!accepted)return LIE_OK;
            r->decode_active=1;
        }
        uint32_t done=0;
        s=lie_cuda_modelopt_decode_advance(r->decode,&done,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!done)return LIE_OK;
        lie_cuda_modelopt_decode_result result;
        s=lie_cuda_modelopt_decode_result_get(r->decode,&result,e);
        if(s!=LIE_OK)return poison(r,s);
        uint32_t valid=result.rows==1 && result.kept==1 &&
            result.emitted==1 && result.picks!=NULL;
        if(valid)r->pending=result.picks[0];
        s=lie_cuda_modelopt_decode_release(r->decode,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!valid)return poison(r,fail(e,LIE_BACKEND_FAILED,
            "ModelOpt serial decode result has wrong width"));
        r->decode_active=0;r->phase=LIE_MODELOPT_SERIAL_EMIT;
        *ready=1;return LIE_OK;
    }
    if(r->phase==LIE_MODELOPT_SERIAL_EMIT) {*ready=1;return LIE_OK;}
    return fail(e,LIE_INVALID,"ModelOpt serial request has an invalid phase");
}
lie_status lie_cuda_modelopt_serial_take(lie_cuda_modelopt_serial *r,
    int32_t *token,uint32_t *done,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(!token || !done || r->phase!=LIE_MODELOPT_SERIAL_EMIT)
        return fail(e,LIE_INVALID,"ModelOpt serial token is not ready");
    *token=r->pending;++r->emitted;
    *done=r->emitted>=r->max_tokens || (r->stop_eos && eos(r,r->pending));
    r->phase=*done?LIE_MODELOPT_SERIAL_DONE:LIE_MODELOPT_SERIAL_DECODE;
    return LIE_OK;
}
lie_status lie_cuda_modelopt_serial_stop(lie_cuda_modelopt_serial *r,
    lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(r->phase==LIE_MODELOPT_SERIAL_DONE)return LIE_OK;
    if(r->phase!=LIE_MODELOPT_SERIAL_DECODE || r->decode_active ||
       !r->emitted || r->emitted>=r->max_tokens)
        return fail(e,LIE_INVALID,"ModelOpt serial stop requires a delivered token");
    r->phase=LIE_MODELOPT_SERIAL_DONE;return LIE_OK;
}
lie_status lie_cuda_modelopt_serial_release(lie_cuda_modelopt_serial *r,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_MODELOPT_SERIAL_DONE)
        return fail(e,LIE_INVALID,"ModelOpt serial request is not complete");
    s=release_reply(r,e);if(s!=LIE_OK)return poison(r,s);
    s=lie_cuda_modelopt_resources_select_primary(r->resources,e);
    if(s!=LIE_OK)return poison(r,s);
    r->selected=0;
    r->max_tokens=0;r->emitted=0;r->stop_eos=0;
    r->phase=LIE_MODELOPT_SERIAL_IDLE;return LIE_OK;
}
lie_status lie_cuda_modelopt_serial_snapshot(lie_cuda_modelopt_serial *r,
    lie_cuda_modelopt_serial_state *out,lie_error *e) {
    lie_status s=check(r,1,e);if(s!=LIE_OK)return s;
    if(!out)return fail(e,LIE_INVALID,"Missing ModelOpt serial snapshot destination");
    *out=(lie_cuda_modelopt_serial_state){r->phase,r->emitted,
        r->max_tokens,r->stop_eos,r->failed};return LIE_OK;
}
lie_status lie_cuda_modelopt_serial_close(lie_cuda_modelopt_serial **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing ModelOpt serial close destination");
    lie_cuda_modelopt_serial *r=*out;if(!r)return LIE_OK;
    lie_status s=check(r,1,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_MODELOPT_SERIAL_IDLE &&
       r->phase!=LIE_MODELOPT_SERIAL_DONE &&
       r->phase!=LIE_MODELOPT_SERIAL_FAILED)
        return fail(e,LIE_INVALID,"ModelOpt serial request is still active");
    if(r->failed && r->reply.mask) {
        lie_cuda_grammar_mask_status state;
        s=lie_cuda_grammar_mask_snapshot(r->reply.mask,&state,e);
        if(s!=LIE_OK)return s;
        if(state.phase!=LIE_GMASK_IDLE || state.needs_drain) {
            s=lie_cuda_grammar_mask_abort(r->reply.mask,e);
            if(s!=LIE_OK)return s;
        }
    }
    if(r->failed && r->reply.capture) {
        lie_cuda_logprob_capture_status state;
        s=lie_cuda_logprob_capture_snapshot(r->reply.capture,&state,e);
        if(s!=LIE_OK)return s;
        if(state.phase!=LIE_LCAP_IDLE || state.collector_retained) {
            s=lie_cuda_logprob_capture_abort(r->reply.capture,e);
            if(s!=LIE_OK)return s;
        }
    }
    s=release_reply(r,e);if(s!=LIE_OK)return s;
    if(r->selected && !r->failed) {
        s=lie_cuda_modelopt_resources_select_primary(r->resources,e);
        if(s!=LIE_OK)return s;
        r->selected=0;
    }
    free(r);*out=NULL;return LIE_OK;
}
