/* SPDX-License-Identifier: MIT */
#include "reference_gdn_boundary.h"
#include <stdlib.h>
#include <string.h>

static bool named(const struct ggml_tensor *t, const char *name) {
    return t && !strncmp(t->name, name, sizeof(t->name));
}

static bool single_row(const struct ggml_tensor *t, size_t values) {
    return t && t->type == GGML_TYPE_F32 && t->ne[0] == (int64_t)values &&
           t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1 &&
           t->nb[0] == sizeof(float) && t->nb[1] == values * sizeof(float);
}

bool lie_qual_observe_gdn_boundary(lie_qual_gdn_boundary *b, struct ggml_tensor *t,
                                   bool ask, bool *selected) {
    if (!selected) return false;
    *selected = false;
    if (!b || !t) return false;
    if (t->op != GGML_OP_CPY || !t->src[1]) return true;
    const struct ggml_tensor *dst = t->src[1], *root = dst->view_src, *src = t->src[0];
    const bool state = named(root, "cache_s_l46");
    if (!state && !named(root, "cache_r_l46")) return true;
    /* build_rs also emits a zero-row copy of unused sequences. */
    if (src && src->op == GGML_OP_GET_ROWS && src->ne[1] == 0 &&
        dst->ne[1] == 0 && t->ne[1] == 0) return true;

    const size_t n = state ? GDN46_STATE_VALUES : GDN46_CONV_VALUES;
    float **out = state ? &b->state : &b->conv;
    if (*out || !src || root->view_src || dst->op != GGML_OP_VIEW ||
        t->view_src != root || t->view_offs || dst->view_offs ||
        !single_row(t, n) || !single_row(dst, n) || !single_row(root, n) ||
        src->type != GGML_TYPE_F32 || src->ne[3] != 1 ||
        src->ne[0] != (state ? 128 : 3) || src->ne[1] != (state ? 128 : 10240) ||
        src->ne[2] != (state ? 48 : 1) ||
        (state ? !named(src, "new_state-46") : src->op != GGML_OP_CONT)) return false;
    *selected = true;
    if (ask) return true;
    if (!root->buffer || !root->data || root->data != dst->data || dst->data != t->data ||
        ggml_backend_buffer_is_host(root->buffer) ||
        ggml_backend_buffer_get_usage(root->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS)
        return false;
    *out = malloc(n * sizeof(float));
    if (!*out) return false;
    ggml_backend_tensor_get(root, *out, 0, n * sizeof(float));
    return true;
}
