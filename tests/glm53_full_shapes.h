/* SPDX-License-Identifier: MIT */
/* Synthetic test catalog only. Actual Flash projection suffixes and geometry;
 * no tensor payload, production algorithm or benchmark contract is owned here. */
#ifndef LIE_TEST_GLM53_FULL_SHAPES_H
#define LIE_TEST_GLM53_FULL_SHAPES_H
#include <stddef.h>
#include <string.h>
typedef struct lie_test_glm53_full_shape {
    const char *role,*paired;
    unsigned type,columns,rows,banks;
} lie_test_glm53_full_shape;
static const lie_test_glm53_full_shape lie_test_glm53_full_shapes[]={
    {"kda_q.weight","kda_k.weight",12,4096,8192,1},
    {"kda_v.weight",NULL,8,4096,8192,1},
    {"kda_f_a.weight",NULL,8,4096,128,1},
    {"kda_beta.weight",NULL,8,4096,64,1},
    {"kda_output.weight",NULL,8,8192,4096,1},
    {"attn_q_a.weight",NULL,8,4096,1536,1},
    {"attn_q_b.weight",NULL,8,1536,16384,1},
    {"attn_kv_a_mqa.weight",NULL,8,4096,512,1},
    {"attn_output.weight",NULL,8,16384,4096,1},
    {"ffn_gate.weight","ffn_up.weight",8,4096,12288,1},
    {"ffn_down.weight",NULL,8,12288,4096,1},
    {"ffn_gate_shexp.weight","ffn_up_shexp.weight",8,4096,2048,1},
    {"ffn_down_shexp.weight",NULL,8,2048,4096,1},
    {"ffn_gate_exps.weight","ffn_up_exps.weight",16,4096,2048,288}
};
static inline size_t lie_test_glm53_full_shape_count(void) {
    return sizeof(lie_test_glm53_full_shapes)/sizeof(lie_test_glm53_full_shapes[0]);
}
static inline int lie_test_glm53_full_shape_find(const char *role) {
    if(!role)return -1;
    for(size_t i=0;i<lie_test_glm53_full_shape_count();++i)
        if(!strcmp(role,lie_test_glm53_full_shapes[i].role))return (int)i;
    return -1;
}
#endif
