/* SPDX-License-Identifier: MIT */
/* Additive auxiliary-cache/round observer derived from frozen diagnostics. Frozen path observers stay unchanged;
 * these readbacks/diagnostic waits are excluded from performance measurements. */
#include "cuda_qwen_dynamic_model_capture.c"

lie_status __real_lie_cuda_qsa_pool_storage_guarded_enqueue(const lie_cuda_qsa_score_args *,uint32_t,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_qsa_pool_storage_guarded_enqueue(const lie_cuda_qsa_score_args *a,uint32_t capacity,lie_cuda_span guard,lie_error *e) {
    check(capacity==139264 && a->capacity==262151 && prompt_pool_calls<768 && !qsa_decode_calls);
    check(!a->queries.data && !a->scores.data && !a->row_status.data);
    prompt_trace(1,prompt_pool_calls++,a->position,a->rows,a->context,a->stream);
    return __real_lie_cuda_qsa_pool_storage_guarded_enqueue(a,capacity,guard,e);
}
lie_status __real_lie_cuda_qsa_rows_storage_guarded_enqueue(const lie_cuda_qsa_score_args *,uint32_t,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_qsa_rows_storage_guarded_enqueue(const lie_cuda_qsa_score_args *a,uint32_t capacity,lie_cuda_span guard,lie_error *e) {
    check(capacity==139264 && a->capacity==262151);
    if(a->rows==1) {
        check(active_multi && qsa_decode_calls==multi_model_calls && a->context==131073u+multi_model_calls/12u);
        return __real_lie_cuda_qsa_rows_storage_guarded_enqueue(a,capacity,guard,e);
    }
    check(prompt_rows_calls<6144);
    check(prompt_rows_calls==qsa_prompt_calls && !qsa_decode_calls);
    prompt_trace(2,prompt_rows_calls++,a->position,a->rows,a->context,a->stream);
    return __real_lie_cuda_qsa_rows_storage_guarded_enqueue(a,capacity,guard,e);
}
lie_status __real_lie_cuda_attention_storage_enqueue(const lie_cuda_attention_args *,uint32_t,lie_error *);
lie_status __wrap_lie_cuda_attention_storage_enqueue(const lie_cuda_attention_args *a,uint32_t capacity,lie_error *e) {
    check(capacity==139264 && a->capacity==262151 && a->rows==256);
    check(prompt_attention_calls<6144 && qsa_prompt_calls==prompt_attention_calls+1 && !qsa_decode_calls);
    prompt_trace(4,prompt_attention_calls++,a->position,a->rows,a->context,a->stream);
    return __real_lie_cuda_attention_storage_enqueue(a,capacity,e);
}


static unsigned dynamic_ensures, auxiliary_captures;
static lie_cuda_qwen_state *auxiliary_state;
static FILE *auxiliary_file;

static int auxiliary_disjoint(lie_cuda_span a,lie_cuda_span b) {
    uintptr_t left=(uintptr_t)a.data,right=(uintptr_t)b.data;
    return left<=right?right-left>=a.bytes:left-right>=b.bytes;
}
static void capture_auxiliary(lie_cuda_qwen_state *state,const char *kind) {
    lie_error e={0};lie_cuda_qwen_layer_state head;lie_cuda_qwen_state_view view;
    lie_cuda_qwen_state_status status;lie_cuda_qwen_cache_status cache;
    check(lie_cuda_qwen_state_snapshot(state,&status,&e)==LIE_OK &&
          status.phase==LIE_QWEN_STATE_IDLE && !status.holds);
    check(lie_cuda_qwen_state_cache_snapshot(state,&cache,&e)==LIE_OK &&
          cache.capacity==139264 && cache.limit==262151 && cache.version==1 &&
          cache.accounted_bytes==UINT64_C(13)*139264*1408);
    check(lie_cuda_qwen_state_auxiliary_cache_borrow(state,0,&head,&e)==LIE_OK &&
          lie_cuda_qwen_state_borrow(state,&view,&e)==LIE_OK);
    check(auxiliary_captures<2 && status.position==(auxiliary_captures?LAST:0));
    const char *names[]={"k","v","ks","vs","ikc","pooled"};
    lie_cuda_span planes[]={head.k,head.v,head.k_scales,head.v_scales,head.index_keys,head.pooled};
    const size_t sizes[]={71303168,71303168,4456448,4456448,35651584,8912896};
    const char *root=getenv("LIE_STATE_LOGITS_CAPTURE_DIR");char path[1024];
    check(root!=NULL);
    if(!auxiliary_file) {
        int n=snprintf(path,sizeof(path),"%s/auxiliary-cache.json",root);
        check(n>0 && (size_t)n<sizeof(path));auxiliary_file=fopen(path,"wx");
        check(auxiliary_file && fputc('[',auxiliary_file)!=EOF);
    }
    check(fprintf(auxiliary_file,"%s{\"phase\":\"%s\",\"position\":%u,\"capacity\":%u,\"version\":%"PRIu64",\"accepted_frontier\":0,\"fields\":[",
          auxiliary_captures?",":"",kind,status.position,cache.capacity,cache.version)>0);
    for(unsigned i=0;i<6;++i) {
        check(planes[i].data && planes[i].bytes==sizes[i]);
        for(unsigned j=0;j<i;++j)check(auxiliary_disjoint(planes[i],planes[j]));
        for(unsigned layer=3;layer<48;layer+=4) {
            const lie_cuda_qwen_layer_state *base=&view.layers[layer];
            lie_cuda_span other[]={base->k,base->v,base->k_scales,base->v_scales,base->index_keys,base->pooled};
            for(unsigned j=0;j<6;++j)check(other[j].data && auxiliary_disjoint(planes[i],other[j]));
        }
        unsigned char *host=malloc(sizes[i]);check(host!=NULL);
        check(cudaMemcpyAsync(host,planes[i].data,sizes[i],cudaMemcpyDeviceToHost,(cudaStream_t)view.stream)==cudaSuccess);
        check(cudaStreamSynchronize((cudaStream_t)view.stream)==cudaSuccess);
        for(size_t j=0;j<sizes[i];++j)check(host[j]==0);
        int n=snprintf(path,sizeof(path),"%s/auxiliary-%s-%s.bin",root,kind,names[i]);
        check(n>0 && (size_t)n<sizeof(path));FILE *f=fopen(path,"wbx");check(f!=NULL);
        check(fwrite(host,1,sizes[i],f)==sizes[i] && !fclose(f));free(host);
        check(fprintf(auxiliary_file,"%s{\"name\":\"%s\",\"bytes\":%zu,\"zero\":true}",i?",":"",names[i],sizes[i])>0);
    }
    check(fputs("]}",auxiliary_file)!=EOF);++auxiliary_captures;
}
lie_status __real_lie_cuda_qwen_state_close(lie_cuda_qwen_state **,lie_error *);
lie_status __wrap_lie_cuda_qwen_state_close(lie_cuda_qwen_state **handle,lie_error *e) {
    if(handle && *handle==auxiliary_state && auxiliary_state) {
        check(dynamic_ensures==255 && sampling_calls==OUTPUTS && auxiliary_captures==1);
        capture_auxiliary(*handle,"final");
        lie_status r=__real_lie_cuda_qwen_state_close(handle,e);
        if(r==LIE_OK)auxiliary_state=NULL;
        return r;
    }
    return __real_lie_cuda_qwen_state_close(handle,e);
}
static FILE *dynamic_cache_file;
lie_status __real_lie_cuda_qwen_state_cache_ensure(lie_cuda_qwen_state *,uint32_t,lie_error *);
lie_status __wrap_lie_cuda_qwen_state_cache_ensure(lie_cuda_qwen_state *state,uint32_t needed,lie_error *e) {
    lie_cuda_qwen_state_status before,after;lie_cuda_qwen_cache_status cache,previous;
    check(lie_cuda_qwen_state_snapshot(state,&before,e)==LIE_OK);
    check(lie_cuda_qwen_state_cache_snapshot(state,&previous,e)==LIE_OK);
    check(dynamic_ensures<255 && before.phase==LIE_QWEN_STATE_IDLE && !before.holds);
    check(before.position==(dynamic_ensures?PROMPT+dynamic_ensures:0));
    check(needed==PROMPT+(dynamic_ensures?dynamic_ensures:0)+8);
    check(previous.capacity==(dynamic_ensures?139264:256) && previous.version==(dynamic_ensures?1:0));
    lie_status r=__real_lie_cuda_qwen_state_cache_ensure(state,needed,e);if(r!=LIE_OK)return r;
    check(lie_cuda_qwen_state_snapshot(state,&after,e)==LIE_OK);
    check(before.position==after.position && before.rows==after.rows && before.current==after.current &&
          before.holds==after.holds && before.generation==after.generation && before.phase==after.phase);
    check(lie_cuda_qwen_state_cache_snapshot(state,&cache,e)==LIE_OK);
    check(cache.capacity==139264 && cache.limit==262151 && cache.version==1 &&
          cache.accounted_bytes==UINT64_C(13)*139264*1408 && cache.payload_bytes==cache.accounted_bytes &&
          cache.allocated_bytes>=cache.payload_bytes && cache.reserved_bytes>=cache.allocated_bytes);
    if(!dynamic_cache_file) {
        const char *root=getenv("LIE_STATE_LOGITS_CAPTURE_DIR");char path[1024];
        int n=snprintf(path,sizeof(path),"%s/cache-admission.json",root);
        check(root && n>0 && (size_t)n<sizeof(path));dynamic_cache_file=fopen(path,"wx");
        check(dynamic_cache_file && fputc('[',dynamic_cache_file)!=EOF);
    }
    check(fprintf(dynamic_cache_file,"%s{\"needed\":%u,\"position\":%u,\"before_capacity\":%u,\"capacity\":%u,\"before_version\":%"PRIu64",\"version\":%"PRIu64",\"accounted_bytes\":%"PRIu64",\"payload_bytes\":%"PRIu64",\"allocated_bytes\":%"PRIu64",\"reserved_bytes\":%"PRIu64"}",
          dynamic_ensures?",":"",needed,before.position,previous.capacity,cache.capacity,previous.version,cache.version,
          cache.accounted_bytes,cache.payload_bytes,cache.allocated_bytes,cache.reserved_bytes)>0);
    if(!dynamic_ensures) {
        check(!auxiliary_state);auxiliary_state=state;capture_auxiliary(state,"initial");
    } else check(state==auxiliary_state);
    ++dynamic_ensures;return r;
}
__attribute__((destructor)) static void finish_dynamic_cache(void) {
    if(!getenv("LIE_STATE_LOGITS_CAPTURE_DIR"))return;
    check(dynamic_ensures==255 && dynamic_cache_file && auxiliary_captures==2 && !auxiliary_state);
    check(fputs("]\n",dynamic_cache_file)!=EOF && !fclose(dynamic_cache_file));dynamic_cache_file=NULL;
    check(auxiliary_file && fputs("]\n",auxiliary_file)!=EOF && !fclose(auxiliary_file));auxiliary_file=NULL;
}
