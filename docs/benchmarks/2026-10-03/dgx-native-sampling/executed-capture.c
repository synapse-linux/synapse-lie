/* SPDX-License-Identifier: MIT */
/* C1 diagnostic wrapper only. Original full-vocabulary host logits, no forward. */
#include "lie/sampling.h"
#include <stdio.h>
#include <stdlib.h>
lie_status __real_lie_sampler_bf16(lie_sampler *,const uint16_t *,size_t,uint64_t,int32_t *,lie_error *);
lie_status __wrap_lie_sampler_bf16(lie_sampler *s,const uint16_t *p,size_t n,uint64_t position,int32_t *token,lie_error *e) {
    if(position==84) {
        const char *path=getenv("LIE_CAPTURE_FILE");if(!path)return LIE_INVALID;
        FILE *f=fopen(path,"wb");if(!f)return LIE_BACKEND_FAILED;
        size_t written=fwrite(p,sizeof(*p),n,f);int code=fclose(f);if(written!=n || code)return LIE_BACKEND_FAILED;
    }
    return __real_lie_sampler_bf16(s,p,n,position,token,e);
}
