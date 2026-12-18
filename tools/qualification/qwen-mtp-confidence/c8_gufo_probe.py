# SPDX-License-Identifier: MIT
"""Emit the untimed C wrapper for the C8 sparse prompt and Q8 MTP target check."""
import c8_serial_probe

print(c8_serial_probe.source(), end='')
for suffix in ('head_triple', 'head_triple_bitmap_dpp'):
    name = 'lie_hip_qwen_attention_' + suffix
    args = '(const lie_qwen_attention_plan *p, const float *q, const void *k, const void *v, const uint32_t *mask, uint32_t words, float *out, const uint32_t *pos, void *stream)'
    print(f"""
extern bool __real_{name}{args};
bool __wrap_{name}{args} {{
    bool ok = __real_{name}(p,q,k,v,mask,words,out,pos,stream);
    if (ok && active)
        fprintf(stderr, "G01_ATTN {suffix} %u %u\\n", (unsigned)p->heads_per_block, (unsigned)p->sparse);
    return ok;
}}
""")
print(r"""
#include "lie/hip_qwen_vector.h"
extern int __real_lie_hip_qwen_q8_target_output_biased(const void *, const void *, float *, const lie_qwen_dense_request *, void *);
int __wrap_lie_hip_qwen_q8_target_output_biased(const void *w, const void *x, float *o, const lie_qwen_dense_request *r, void *s) {
    int rc = __real_lie_hip_qwen_q8_target_output_biased(w, x, o, r, s);
    fprintf(stderr, "G01_Q8 %u %u %u %u %d %d\n", r->storage_type,r->k,r->m,r->rows,r->prefill,rc);
    return rc;
}
""")
