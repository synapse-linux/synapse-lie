/* SPDX-License-Identifier: MIT */
/* Intercept the actual shared C17 submit owner; opaque device addresses only. */
#include "lie/hip_qwen_ssm_group8_model.h"
#include "lie/kernel_plan.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
static unsigned native_calls, candidate_calls, resident_calls;
static bool resident_ok = true, submit_ok = true;
static uintptr_t seen[13];
#define SSM_ARGUMENTS bool tile, const void *w, const void *x, const float *cw, \
    const float *h, float *q, float *c, uint32_t n, uint32_t m, uint32_t k, \
    uint32_t channels, uint32_t taps, void *stream
#define SSM_VALUES tile,w,x,cw,h,q,c,n,m,k,channels,taps,stream
static bool record(SSM_ARGUMENTS) {
    const uintptr_t values[13] = {tile,(uintptr_t)w,(uintptr_t)x,(uintptr_t)cw,
        (uintptr_t)h,(uintptr_t)q,(uintptr_t)c,n,m,k,channels,taps,(uintptr_t)stream};
    for (unsigned i = 0; i < 13; ++i) seen[i] = values[i];
    return submit_ok;
}
bool lie_hip_qwen_f16_ssm_variant_retained(SSM_ARGUMENTS) {
    ++native_calls;
    return record(SSM_VALUES);
}
bool lie_qualify_ssm_grid8(const void *w, const void *x, const float *cw,
    const float *h, float *q, float *c, uint32_t n, uint32_t m, uint32_t k,
    uint32_t channels, uint32_t taps, void *stream) {
    ++candidate_calls;
    return record(false,w,x,cw,h,q,c,n,m,k,channels,taps,stream);
}
bool lie_hip_qwen_ssm_group8_resident(void) {
    ++resident_calls;
    return resident_ok;
}
static void call(const uintptr_t v[13], bool eligible, bool enabled) {
    native_calls = candidate_calls = resident_calls = 0;
    const bool result = lie_hip_qwen_f16_ssm_variant(v[0] != 0,
        (const void *)v[1],(const void *)v[2],(const float *)v[3],
        (const float *)v[4],(float *)v[5],(float *)v[6],
        (uint32_t)v[7],(uint32_t)v[8],(uint32_t)v[9],
        (uint32_t)v[10],(uint32_t)v[11],(void *)v[12]);
    assert(resident_calls == (unsigned)eligible);
    if (eligible && !resident_ok) {
        assert(!result && !native_calls && !candidate_calls);
        return;
    }
    assert(result == submit_ok);
    assert(candidate_calls == (unsigned)(eligible && enabled));
    assert(native_calls == (unsigned)!(eligible && enabled));
    for (unsigned i = 0; i < 13; ++i) assert(seen[i] == v[i]);
}
int main(void) {
    const bool enabled = lie_kernel_variant_enabled(false, getenv("LIE_DIAG_SSM_GROUP8"));
    const uintptr_t base[13] = {false,0x100000000ULL,0x200000000ULL,0x300000000ULL,
        0x400000000ULL,0x500000000ULL,0x600000000ULL,2048,16384,2560,10240,4,0};
    const uint32_t rows[] = {1,2,8,32,1024,1025,2047,2048,2049,8192,UINT32_MAX};
    unsigned checks = 0;
    for (unsigned stream = 0; stream < 2; ++stream)
        for (unsigned row = 0; row < sizeof(rows)/sizeof(rows[0]); ++row)
            for (unsigned phase = 0; phase < 16; ++phase) {
                uintptr_t v[13];
                for (unsigned j = 0; j < 13; ++j) v[j] = base[j];
                v[1] += phase; v[7] = rows[row]; v[12] = stream ? 0x700000000ULL : 0;
                call(v, rows[row] == 2048 && phase % 2 == 0, enabled); ++checks;
            }
    for (unsigned field = 1; field < 12; ++field)
        for (unsigned bad = 0; bad < 3; ++bad) {
            uintptr_t v[13];
            for (unsigned j = 0; j < 13; ++j) v[j] = base[j];
            v[field] = bad == 0 ? 0 : bad == 1 ? 3 : UINT32_MAX;
            call(v, false, enabled); ++checks;
        }
    for (unsigned a = 1; a < 7; ++a)
        for (unsigned b = 1; b < 7; ++b) if (a != b) {
            uintptr_t v[13];
            for (unsigned j = 0; j < 13; ++j) v[j] = base[j];
            v[a] = v[b]; call(v, false, enabled); ++checks;
        }
    for (unsigned pointer = 1; pointer < 7; ++pointer) {
        uintptr_t v[13];
        for (unsigned j = 0; j < 13; ++j) v[j] = base[j];
        v[pointer] = UINTPTR_MAX - 15;
        call(v, false, enabled); ++checks;
    }
    uintptr_t tile[13];
    for (unsigned j = 0; j < 13; ++j) tile[j] = base[j];
    tile[0] = true; call(tile, false, enabled); ++checks;
    submit_ok = false; call(base, true, enabled); ++checks;
    resident_ok = false; call(base, true, enabled); ++checks;
    submit_ok = resident_ok = true; call(base, true, enabled); ++checks;
    printf("{\"passed\":true,\"GPU_used\":false,\"actual_C17_submit_checks\":%u,"
        "\"candidate_enabled\":%s,\"no_retry\":true,\"equal_eligible_residency\":true}\n",
        checks, enabled ? "true" : "false");
}
