/* SPDX-License-Identifier: MIT */
#include "lie/cuda_sampling.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
int main(void) {
    lie_error e={0};lie_cuda_sampling_sizes z={0};uint32_t selected=9;
    assert(lie_cuda_sampling_plan(0,&z,&e)==LIE_INVALID);
    assert(lie_cuda_sampling_plan(248320,&z,&e)==LIE_OK && z.tiles==243 && z.output_bytes==8 && z.scratch_bytes==125392);
    lie_sampling o={1234,1,.95,20};assert(lie_cuda_sampling_supported(248320,&o,&selected,&e)==LIE_OK && selected);
    o.top_k=65;assert(lie_cuda_sampling_supported(248320,&o,&selected,&e)==LIE_OK && !selected);
    o.temperature=0;assert(lie_cuda_sampling_supported(248320,&o,&selected,&e)==LIE_OK && selected);
    o.temperature=1;o.top_k=0;assert(lie_cuda_sampling_supported(64,&o,&selected,&e)==LIE_OK && selected);
    o.top_p=NAN;selected=9;assert(lie_cuda_sampling_supported(64,&o,&selected,&e)==LIE_INVALID && selected==9);
    o=(lie_sampling){1234,1,.95,20};
    lie_cuda_sampling_args a={.abi_version=1,.struct_bytes=sizeof(a),.vocab=248320,.sampling=o,.stream=(void*)1,
        .logits={(void*)0x100000,248320*2},.scratch={(void*)0x200000,z.scratch_bytes},.output={(void*)0x300000,8}};
    assert(lie_cuda_sampling_validate(&a,&z,&e)==LIE_OK);
    /* Actual model vocabulary has 243 tiles. Contiguous C2..C16 workspaces
     * must keep every scratch aligned; the former 125396-byte stride failed
     * at the second request even though its first request was valid. */
    lie_cuda_sampling_args packed=a;uint64_t stride=z.scratch_bytes+z.output_bytes;
    assert(stride==125400);
    for(uint32_t i=0;i<16;++i) {
        packed.scratch.data=(void *)(uintptr_t)(UINT64_C(0x200000)+stride*i);
        packed.output.data=(void *)((uintptr_t)packed.scratch.data+z.scratch_bytes);
        assert(lie_cuda_sampling_validate(&packed,&z,&e)==LIE_OK);
    }
    --a.scratch.bytes;assert(lie_cuda_sampling_validate(&a,&z,&e)==LIE_INVALID);++a.scratch.bytes;
    a.output.data=a.scratch.data;assert(lie_cuda_sampling_validate(&a,&z,&e)==LIE_INVALID);
    a.output.data=(void*)0x300001;assert(lie_cuda_sampling_validate(&a,&z,&e)==LIE_INVALID);
    a.output.data=(void*)0x300000;a.sampling.top_k=65;assert(lie_cuda_sampling_validate(&a,&z,&e)==LIE_INVALID);
    a.sampling=o;a.abi_version=0;assert(lie_cuda_sampling_validate(&a,&z,&e)==LIE_INVALID);
    puts("CUDA sampling metadata: support/fallback, fixed budgets, ABI and span refusals PASS (CPU ONLY, NO CUDA)");return 0;
}
