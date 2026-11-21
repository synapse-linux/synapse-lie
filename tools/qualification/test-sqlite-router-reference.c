/* SPDX-License-Identifier: MIT */
#include "sqlite_router_reference.c"
#undef NDEBUG
#include <assert.h>

struct sqlite_route_row route_row;
static char device;
static size_t bound;
static unsigned reads;
bool ggml_backend_buffer_is_host(ggml_backend_buffer_t b) { return b!=(void *)&device; }
enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t b) {
    assert(b==(void *)&device); return GGML_BACKEND_BUFFER_USAGE_COMPUTE;
}
size_t ggml_nbytes(const struct ggml_tensor *t) { (void)t; return bound; }
void ggml_backend_tensor_get(const struct ggml_tensor *t,void *out,size_t offset,size_t n) {
    assert(offset==(ROUTE_BATCH-1)*t->nb[1] && n==4u*(size_t)t->ne[0] && offset+n<=bound);
    ++reads;
    for(size_t i=0;i<n/4;++i) ((int32_t *)out)[i]=(int32_t)(i+17);
}
bool __real_lie_qual_reference_trace_callback(struct ggml_tensor *t,bool ask,void *data) {
    (void)t; (void)data; return !ask;
}

int main(void) {
    lie_qual_activation_trace sink={.geometry.position=ROUTE_POSITION};
    lie_qual_reference_trace trace={.sink=&sink,.batch_rows=ROUTE_BATCH,.active=true};
    struct ggml_tensor storage={.buffer=(void *)&device};
    struct ggml_tensor ids={.ne={10,ROUTE_BATCH,1,1},.nb={4,2048},.type=GGML_TYPE_I32,.data=&device,.view_src=&storage};
    struct ggml_tensor weights={.name="ffn_moe_weights-17",.op=GGML_OP_GET_ROWS,.src={NULL,&ids}};
    bound=(ROUTE_BATCH-1)*ids.nb[1]+40;
    assert(__wrap_lie_qual_reference_trace_callback(&weights,true,&trace) && reads==0);
    assert(__wrap_lie_qual_reference_trace_callback(&weights,false,&trace) && reads==1);
    assert(route_row.selected && route_row.ids[0]==17 && route_row.ids[9]==26);
    assert(!__wrap_lie_qual_reference_trace_callback(&weights,false,&trace) && route_row.failed);
    route_row=(struct sqlite_route_row){0};
    --bound;
    assert(!__wrap_lie_qual_reference_trace_callback(&weights,false,&trace) && route_row.failed && reads==1);
    ++bound;
    storage.buffer=(void *)&weights;
    assert(!tail(&ids,GGML_TYPE_I32,10,route_row.ids));
    storage.buffer=(void *)&device;
    ids.nb[1]=SIZE_MAX;
    assert(!tail(&ids,GGML_TYPE_I32,10,route_row.ids));
    trace.active=false;
    assert(!__wrap_lie_qual_reference_trace_callback(&weights,true,&trace));
    return 0;
}
