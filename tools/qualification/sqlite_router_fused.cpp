// SPDX-License-Identifier: MIT
// Qualification executable only. Forward the pinned backend's existing fused
// operation exactly once. No ggml graph node is requested by this observer.
#include "ggml-backend.h"
extern "C" {
#include "sqlite_router_row.h"
}
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

struct ggml_backend_cuda_context;
struct ggml_cuda_topk_moe_args;
namespace {
constexpr char backend_symbol[] =
    "_Z21ggml_cuda_op_topk_moeR25ggml_backend_cuda_contextPK11ggml_tensorPS1_S4_S3_S3_S3_RK23ggml_cuda_topk_moe_args";

void *loaded_symbol(const char *library, const char *name) {
    void *handle = dlopen(library, RTLD_NOW | RTLD_NOLOAD);
    void *symbol = handle ? dlsym(handle, name) : nullptr;
    if (!symbol) {
        std::fprintf(stderr, "Missing diagnostic runtime symbol %s in %s.\n", name, library);
        std::abort();
    }
    // Keep the host plugin loaded while the cached function pointer is used.
    return symbol;
}

bool sync_device() {
    static auto sync = reinterpret_cast<int (*)()>(loaded_symbol("libamdhip64.so.7", "hipDeviceSynchronize"));
    return sync() == 0;
}

bool read_tail(const ggml_tensor *tensor, ggml_type type, int width, int batch_axis,
               size_t row_stride, void *output) {
    if (!tensor || !tensor->data || tensor->type != type || tensor->nb[0] != 4 ||
        tensor->ne[batch_axis] != ROUTE_BATCH || tensor->ne[3] != 1 ||
        tensor->nb[batch_axis] != row_stride) return false;
    if (batch_axis == 2) {
        if (tensor->ne[0] != 1 || tensor->ne[1] != width || tensor->nb[1] != 4) return false;
    } else if (tensor->ne[2] != 1 || tensor->ne[0] < width) return false;

    const auto *root = tensor;
    while (!root->buffer && root->view_src) root = root->view_src;
    if (!root->buffer || ggml_backend_buffer_is_host(root->buffer) ||
        ggml_backend_buffer_get_usage(root->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return false;
    const size_t offset = (ROUTE_BATCH - 1) * row_stride;
    const size_t bytes = static_cast<size_t>(width) * 4;
    if (offset + bytes > ggml_nbytes(tensor)) return false;
    ggml_backend_tensor_get(tensor, output, offset, bytes);
    return true;
}
}

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &ctx, const ggml_tensor *logits,
                           ggml_tensor *weights, ggml_tensor *ids, const ggml_tensor *clamp,
                           const ggml_tensor *scale, const ggml_tensor *bias,
                           const ggml_cuda_topk_moe_args &args) {
    static auto original = reinterpret_cast<decltype(&ggml_cuda_op_topk_moe)>(
        loaded_symbol("libggml-hip.so.0", backend_symbol));
    if (original == &ggml_cuda_op_topk_moe) std::abort();
    const bool target = logits && logits->ne[1] == ROUTE_BATCH &&
                        std::strcmp(logits->name, "ffn_moe_logits-17") == 0;
    if (target) {
        if (route_row.projected || logits->op != GGML_OP_MUL_MAT || !sync_device() ||
            !read_tail(logits->src[1], GGML_TYPE_F32, ROUTE_WIDTH, 1, ROUTE_WIDTH * 4, route_row.input) ||
            !read_tail(logits, GGML_TYPE_F32, ROUTE_EXPERTS, 1, ROUTE_EXPERTS * 4, route_row.logits)) {
            route_row.failed = true;
        } else {
            route_row.projected = true;
        }
    }
    original(ctx, logits, weights, ids, clamp, scale, bias, args);
    if (target && !route_row.failed && sync_device()) {
        route_row.selected = read_tail(ids, GGML_TYPE_I32, ROUTE_USED, 1, ROUTE_EXPERTS * 4, route_row.ids);
        route_row.weighted = read_tail(weights, GGML_TYPE_F32, ROUTE_USED, 2, ROUTE_USED * 4, route_row.weights);
    }
}
