/* SPDX-License-Identifier: MIT */
/* Linked only into the SQLite route-transfer diagnostic. The existing fused
 * observer has finished the operation and validated the tensor before it
 * reads IDs. Change the last ID in its compute buffer at that exact point. */
#include "ggml-backend.h"
#include "sqlite_router_row.h"
#include <stdlib.h>
#include <string.h>

void __real_ggml_backend_tensor_get(const struct ggml_tensor *, void *, size_t, size_t);

void __wrap_ggml_backend_tensor_get(const struct ggml_tensor *t, void *out, size_t offset, size_t bytes) {
    __real_ggml_backend_tensor_get(t, out, offset, bytes);
    if (out != route_row.ids) return;

    static const int32_t expected[ROUTE_USED] = {499,372,422,61,305,72,431,365,488,471};
    const char *mode = getenv("LIE_QUAL_SQLITE_LAST_EXPERT");
    if (!mode || (strcmp(mode,"self") && strcmp(mode,"native")) ||
        !route_row.projected || route_row.selected || route_row.weighted || route_row.failed ||
        t->type != GGML_TYPE_I32 || t->ne[0] != ROUTE_USED || t->ne[1] != ROUTE_BATCH ||
        t->ne[2] != 1 || t->ne[3] != 1 || t->nb[0] != sizeof(int32_t) ||
        t->nb[1] != ROUTE_EXPERTS*sizeof(int32_t) || offset != (ROUTE_BATCH-1)*t->nb[1] ||
        bytes != sizeof expected || memcmp(out,expected,sizeof expected)) {
        route_row.failed = true;
        return;
    }
    const int32_t replacement = strcmp(mode,"self") == 0 ? expected[ROUTE_USED-1] : 386;
    ggml_backend_tensor_set((struct ggml_tensor *)t, &replacement,
                            offset + (ROUTE_USED-1)*sizeof replacement, sizeof replacement);
    __real_ggml_backend_tensor_get(t, out, offset, bytes);
    if (memcmp(out,expected,(ROUTE_USED-1)*sizeof replacement) || route_row.ids[ROUTE_USED-1] != replacement)
        route_row.failed = true;
}
