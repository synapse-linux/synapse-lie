// SPDX-License-Identifier: MIT
#include "llama-ext.h"
#include <cassert>

struct llama_model { int width, out; };
struct llama_context { llama_model model; int calls; bool masked; bool enabled; float row[2]; };

const llama_model *llama_get_model(const llama_context *ctx) { return &ctx->model; }
int32_t llama_model_n_embd(const llama_model *m) { return m->width; }
int32_t llama_model_n_embd_out(const llama_model *m) { return m->out; }
void llama_set_embeddings_nextn(llama_context *c,bool enabled,bool masked) {
    c->masked=masked;c->enabled=enabled;++c->calls;
}
float *llama_get_embeddings_nextn_ith(llama_context *c,int32_t i) {
    return i==0 && c->enabled && c->masked ? c->row : nullptr;
}
extern "C" bool lie_qual_reference_nextn_enable(llama_context *);
extern "C" const float *lie_qual_reference_nextn_row(llama_context *);
int main() {
    llama_context ctx{};
    ctx.model={2560,10240};
    assert(lie_qual_reference_nextn_row(&ctx)==nullptr);
    assert(lie_qual_reference_nextn_enable(&ctx) && ctx.calls==1 && ctx.masked);
    assert(lie_qual_reference_nextn_row(&ctx)==ctx.row);
    ctx.model={2560,2560};
    assert(!lie_qual_reference_nextn_enable(&ctx) && ctx.calls==1);
    ctx.model={4096,10240};
    assert(!lie_qual_reference_nextn_enable(&ctx) && ctx.calls==1);
}
