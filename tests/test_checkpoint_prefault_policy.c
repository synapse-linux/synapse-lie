/* SPDX-License-Identifier: MIT */
#include "cuda_checkpoint_prefault_policy.h"
#include <assert.h>
#include <stdio.h>
#define LOW (UINT64_C(128)*1024u*1024u)
#define HIGH (UINT64_C(5)*1024u*1024u*1024u)
int main(void) {
    assert(lie_checkpoint_prefault_shape(8,0,262144,2048,2048,LOW));
    assert(lie_checkpoint_prefault_shape(8,0,262144,2048,262144,HIGH));
    assert(!lie_checkpoint_prefault_shape(8,0,262144,2048,2048,LOW-1));
    assert(!lie_checkpoint_prefault_shape(8,0,262144,2048,2048,HIGH+1));
    assert(!lie_checkpoint_prefault_shape(8,0,262144,2048,2048,UINT64_MAX));
    assert(!lie_checkpoint_prefault_shape(4,0,262144,2048,2048,LOW));
    assert(!lie_checkpoint_prefault_shape(0,0,262144,2048,2048,LOW));
    assert(!lie_checkpoint_prefault_shape(8,3,262144,2048,2048,LOW));
    assert(!lie_checkpoint_prefault_shape(8,0,1048576,2048,2048,LOW));
    assert(!lie_checkpoint_prefault_shape(8,0,262144,2049,2048,LOW));
    assert(!lie_checkpoint_prefault_shape(8,0,262144,0,2048,LOW));
    assert(!lie_checkpoint_prefault_shape(8,0,0,2048,2048,LOW));
    assert(!lie_checkpoint_prefault_shape(8,0,262144,2048,0,LOW));
    assert(!lie_checkpoint_prefault_shape(8,0,262144,2048,262145,LOW));
    const uint64_t automatic_limit = UINT64_C(1024)*1024u*1024u;
    assert(lie_checkpoint_prefault_default_shape(2048,8192,LOW));
    assert(lie_checkpoint_prefault_default_shape(2048,32768,automatic_limit));
    assert(!lie_checkpoint_prefault_default_shape(2047,8192,LOW));
    assert(!lie_checkpoint_prefault_default_shape(2048,8191,LOW));
    assert(!lie_checkpoint_prefault_default_shape(2048,32769,LOW));
    assert(!lie_checkpoint_prefault_default_shape(2048,32768,automatic_limit+1));
    puts("Internal copy envelope boundaries: PASS (HOST ONLY)");return 0;
}
