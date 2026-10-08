/* SPDX-License-Identifier: MIT */
#include "kda_chunk_internal.h"
#include <stdio.h>
lie_status lie_glm53_kda_chunk_make(uint32_t heads,uint32_t tokens,
    lie_glm53_kda_chunk_plan *out,lie_error *e) {
    if(!out || !heads || heads>64 || !tokens || tokens>2048) {
        if(e)snprintf(e->message,sizeof(e->message),"Invalid Flash chunk KDA geometry");
        return LIE_INVALID;
    }
    lie_glm53_kda_chunk_plan p={0};p.heads=heads;p.tokens=tokens;
    size_t cursor=0,a=(size_t)heads*128*tokens;
#define REGION(field,bytes) do {p.field=cursor;cursor=((cursor+(bytes)+255)/256)*256;} while(0)
    REGION(q,a*2);REGION(k,a*2);REGION(v,a*2);REGION(gate,a*4);
    REGION(beta,(size_t)heads*tokens*2);
    REGION(akk,(size_t)heads*tokens*64*2);REGION(aqk,(size_t)heads*tokens*64*2);
    /* Before recurrence, OUTPUT holds the F32 strictly-lower Akk matrix.
     * Its footprint exactly equals the later BF16 [T,H,128] output. */
    REGION(output,a*2);REGION(state,(size_t)heads*128*128*4);
#undef REGION
    p.workspace_bytes=cursor;*out=p;return LIE_OK;
}
