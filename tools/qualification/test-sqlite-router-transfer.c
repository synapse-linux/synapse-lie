/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "sqlite_router_transfer.c"
#undef NDEBUG
#include <assert.h>

struct sqlite_route_row route_row;
static int32_t values[ROUTE_USED] = {499,372,422,61,305,72,431,365,488,471};
static unsigned writes;
static bool drop_write;

void __real_ggml_backend_tensor_get(const struct ggml_tensor *t,void *dest,size_t offset,size_t n) {
    (void)t; assert(offset==(ROUTE_BATCH-1)*ROUTE_EXPERTS*4u && n==sizeof values);
    memcpy(dest,values,n);
}
void ggml_backend_tensor_set(struct ggml_tensor *t,const void *src,size_t off,size_t n) {
    (void)t; assert(off==(ROUTE_BATCH-1)*ROUTE_EXPERTS*4u+(ROUTE_USED-1)*4u && n==4);
    ++writes;
    if (!drop_write) memcpy(&values[ROUTE_USED-1],src,n);
}
int main(void) {
    struct ggml_tensor t={.type=GGML_TYPE_I32,.ne={ROUTE_USED,ROUTE_BATCH,1,1},.nb={4,ROUTE_EXPERTS*4}};
    size_t offset=(ROUTE_BATCH-1)*t.nb[1];
    int32_t other[ROUTE_USED];
    route_row.projected=true;
    assert(setenv("LIE_QUAL_SQLITE_LAST_EXPERT","self",1)==0);
    __wrap_ggml_backend_tensor_get(&t,other,offset,sizeof other);
    assert(!writes && other[9]==471);
    __wrap_ggml_backend_tensor_get(&t,route_row.ids,offset,sizeof values);
    assert(writes==1 && !route_row.failed && route_row.ids[9]==471);
    assert(setenv("LIE_QUAL_SQLITE_LAST_EXPERT","native",1)==0);
    __wrap_ggml_backend_tensor_get(&t,route_row.ids,offset,sizeof values);
    assert(writes==2 && !route_row.failed && route_row.ids[9]==386);
    __wrap_ggml_backend_tensor_get(&t,route_row.ids,offset,sizeof values);
    assert(writes==2 && route_row.failed);
    values[9]=471; route_row.failed=false; drop_write=true;
    __wrap_ggml_backend_tensor_get(&t,route_row.ids,offset,sizeof values);
    assert(writes==3 && route_row.failed);
    route_row.failed=false;
    assert(unsetenv("LIE_QUAL_SQLITE_LAST_EXPERT")==0);
    __wrap_ggml_backend_tensor_get(&t,route_row.ids,offset,sizeof values);
    assert(writes==3 && route_row.failed);
}
