/* SPDX-License-Identifier: MIT */
/* Synthetic metadata callbacks: no GPU, model file, or neural forward. */
#define LIE_QUAL_PREFIX_SUPPORT 1
#define main unused_qualification_main
#include "mtp-frontier-capture.c"
#undef main
#include <assert.h>

struct lie_model { unsigned mode; };
lie_status lie_model_token_is_stop(lie_model *model,int32_t token,uint32_t *out,lie_error *e) {
    (void)e;
    *out=token==1 || token==2 || (model->mode==3 && token==3);
    return LIE_OK;
}
lie_status lie_model_tokenize(lie_model *model,const char *s,size_t bytes,
    int32_t *out,size_t capacity,size_t *needed,lie_error *e) {
    (void)e;
    assert(bytes==sizeof("<|im_end|>")-1 && !memcmp(s,"<|im_end|>",bytes));
    assert(capacity==1);
    *needed=model->mode==1?2:1;
    *out=model->mode==2?3:1;
    return model->mode==1?LIE_BUFFER_SMALL:LIE_OK;
}
lie_status lie_model_token_text(lie_model *model,int32_t token,char *out,size_t cap,
    size_t *needed,lie_error *e) {
    (void)e;
    if(model->mode==4)return LIE_BUFFER_SMALL;
    const char *pieces[]={"x","<|im_end|>","<|endoftext|>","\"","a",":"};
    assert(token>=0 && token<6);
    *needed=strlen(pieces[token]);assert(cap>=*needed);memcpy(out,pieces[token],*needed);
    return LIE_OK;
}
lie_status lie_model_tokenize_literal(lie_model *model,const char *s,size_t bytes,
    int32_t *out,size_t capacity,size_t *needed,lie_error *e) {
    (void)model;(void)s;(void)bytes;(void)out;(void)capacity;(void)e;
    *needed=0;return LIE_OK;
}
int main(void) {
    int32_t prompt[]={0};lie_generation_options generation={
        .temperature=1,.top_k=20,.top_p=.95,
        .penalties={.set=LIE_PENALTY_DRY_MULTIPLIER|LIE_PENALTY_DRY_BASE|
            LIE_PENALTY_DRY_ALLOWED|LIE_PENALTY_DRY_LAST_N,
            .dry={.multiplier=1,.base=1.75f,.allowed_length=2,.penalty_last_n=64}}};
    for(unsigned mode=0;mode<5;++mode) {
        lie_model model={mode};lie_qual_prefix_support s={0};
        bool ok=support_init(&s,&model,6,&generation,prompt,1,1);
        assert(ok==(mode==0));
        if(ok)assert(s.stop==1 && prefix_support_stop_count==2 && prefix_support_breaker_count==2);
        lie_qual_prefix_support_destroy(&s);
    }
    lie_model model={0};lie_qual_prefix_support s={0};generation.temperature=.7;
    assert(!support_init(&s,&model,6,&generation,prompt,1,1));
    lie_qual_prefix_support_destroy(&s);
    puts("Synthetic prefix-support client checks passed; NOT-INFERENCE.");return 0;
}
