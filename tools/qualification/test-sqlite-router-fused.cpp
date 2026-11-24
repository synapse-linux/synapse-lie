// SPDX-License-Identifier: MIT
#include "sqlite_router_fused.cpp"
#undef NDEBUG
#include <cassert>

struct ggml_backend_cuda_context {};
struct ggml_cuda_topk_moe_args {};
sqlite_route_row route_row{};
static unsigned forwards, copies;
static char device;
static int sync_status;

static void forward(ggml_backend_cuda_context &, const ggml_tensor *, ggml_tensor *, ggml_tensor *,
                    const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
                    const ggml_cuda_topk_moe_args &) { ++forwards; }

static int synchronize() { return sync_status; }
extern "C" void *__wrap_dlopen(const char *name, int flags) {
    assert((flags & RTLD_NOLOAD) && (!strcmp(name,"libamdhip64.so.7") || !strcmp(name,"libggml-hip.so.0")));
    return &device;
}
extern "C" void *__wrap_dlsym(void *h, const char *name) {
    assert(h == &device);
    if (!strcmp(name, backend_symbol)) return reinterpret_cast<void *>(&forward);
    assert(!strcmp(name, "hipDeviceSynchronize"));
    return reinterpret_cast<void *>(&synchronize);
}
bool ggml_backend_buffer_is_host(ggml_backend_buffer_t) { return false; }
ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t) {
    return GGML_BACKEND_BUFFER_USAGE_COMPUTE;
}
size_t ggml_nbytes(const ggml_tensor *t) {
    return t->ne[2] == ROUTE_BATCH ? t->nb[2]*ROUTE_BATCH : t->nb[1]*ROUTE_BATCH;
}
void ggml_backend_tensor_get(const ggml_tensor *t, void *dst, size_t offset, size_t bytes) {
    size_t stride = t->ne[2] == ROUTE_BATCH ? t->nb[2] : t->nb[1];
    assert(offset == stride*(ROUTE_BATCH-1) && bytes <= stride);
    ++copies;
    memset(dst, 0, bytes);
}

int main() {
    auto tensor = [](int width, size_t stride, ggml_type type) {
        ggml_tensor t{};
        t.type=type; t.data=&device;
        t.ne[0]=width; t.ne[1]=ROUTE_BATCH; t.ne[2]=1; t.ne[3]=1;
        t.nb[0]=4; t.nb[1]=stride;
        t.buffer=reinterpret_cast<ggml_backend_buffer_t>(&device);
        return t;
    };
    auto input=tensor(ROUTE_WIDTH,ROUTE_WIDTH*4,GGML_TYPE_F32);
    auto logits=tensor(ROUTE_EXPERTS,ROUTE_EXPERTS*4,GGML_TYPE_F32);
    logits.op=GGML_OP_MUL_MAT; logits.src[1]=&input;
    auto ids=tensor(ROUTE_USED,ROUTE_EXPERTS*4,GGML_TYPE_I32);
    auto weights=tensor(1,4,GGML_TYPE_F32);
    weights.ne[1]=ROUTE_USED; weights.ne[2]=ROUTE_BATCH; weights.nb[2]=ROUTE_USED*4;
    ggml_backend_cuda_context ctx;
    const ggml_cuda_topk_moe_args args;
    auto call=[&] { ggml_cuda_op_topk_moe(ctx,&logits,&weights,&ids,nullptr,nullptr,nullptr,args); };
    call();
    assert(forwards==1 && copies==0);
    strcpy(logits.name,"ffn_moe_logits-17");
    call();
    assert(forwards==2 && copies==4 && route_row.projected && route_row.selected && route_row.weighted);
    call();
    assert(forwards==3 && copies==4 && route_row.failed);
    route_row={}; ids.nb[1]=ROUTE_USED*4;
    call();
    assert(forwards==4 && copies==7 && !route_row.selected && route_row.weighted);
    route_row={}; sync_status=1;
    call();
    assert(forwards==5 && copies==7 && route_row.failed);
}
