/* SPDX-License-Identifier: MIT */
#include "cuda_cat_internal.h"
lie_status lie_cuda_cat_enqueue(const lie_cuda_cat_args *a,lie_error *e) {
    lie_cuda_cat_sizes z;lie_status status=lie_cuda_cat_validate(a,&z,e);if(status!=LIE_OK)return status;
    lie_cuda_cat_cursor cursor;lie_cuda_cat_cursor_init(a,&z,&cursor);lie_cuda_cat_batch batch;
    while(lie_cuda_cat_next_batch(a,&z,&cursor,&batch)) {
        if(!batch.max_elements)continue; /* Original leading-empty batch skip. */
        status=lie_cuda_cat_launch(a,&z,&batch,e);if(status!=LIE_OK)return status;
    }
    return LIE_OK;
}
