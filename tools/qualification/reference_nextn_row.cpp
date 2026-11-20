// SPDX-License-Identifier: MIT
// C bridge to the pinned reference library's C++ staging API.
#include "llama-ext.h"

extern "C" bool lie_qual_reference_nextn_enable(llama_context *ctx) {
    const llama_model *model = llama_get_model(ctx);
    if (llama_model_n_embd(model) != 2560 || llama_model_n_embd_out(model) != 10240)
        return false;
    llama_set_embeddings_nextn(ctx, true, true);
    return true;
}

extern "C" const float *lie_qual_reference_nextn_row(llama_context *ctx) {
    return llama_get_embeddings_nextn_ith(ctx, 0);
}
