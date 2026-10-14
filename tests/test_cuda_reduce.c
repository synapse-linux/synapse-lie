/* SPDX-License-Identifier: MIT */
/* Original typed reduction control over inert endpoints. HOST ONLY;
 * no GPU arithmetic, payload processing or neural CPU forward. */
#include "cuda_reduce_internal.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>
static lie_cuda_reduce_args expected;
static lie_cuda_reduce_sizes expected_sizes;
static uint32_t clears,launches,fail_clear,fail_launch;
static const lie_cuda_row_reduce_device devices[]={{48,2048},{132,2048},{1,1024},{65535,1024}};
cudaError_t cudaMemsetAsync(void *p,int value,size_t bytes,cudaStream_t stream) {
    ++clears;assert(clears==1 && !launches && value==0 && stream==expected.stream);
    assert(p==(unsigned char *)expected.scratch.data+expected_sizes.semaphore_offset && bytes==expected_sizes.semaphore_bytes);
    return fail_clear?cudaErrorUnknown:cudaSuccess;
}
const char *cudaGetErrorString(cudaError_t status) {(void)status;return "Inert reduction failure";}
lie_status lie_cuda_reduce_launch(const lie_cuda_reduce_args *a,const lie_cuda_reduce_sizes *z,lie_error *e) {
    (void)e;++launches;assert(launches==1 && clears==(z->semaphore_bytes?1u:0u));
    assert(!memcmp(a,&expected,sizeof(*a)) && !memcmp(z,&expected_sizes,sizeof(*z)));
    return fail_launch?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_cuda_reduce_args args(uint32_t op,uint32_t rows,uint32_t columns) {
    lie_cuda_reduce_args a={.abi_version=1,.struct_bytes=sizeof(a),.op=op,.rows=rows,.columns=columns,
        .device=devices[0],.stream=(void *)(uintptr_t)1};
    lie_cuda_reduce_sizes z;lie_error e={0};
    assert(lie_cuda_reduce_plan(op,rows,columns,&a.device,&z,&e)==LIE_OK);
    a.input=(lie_cuda_span){(void *)(uintptr_t)UINT64_C(0x10000000000),z.input_bytes};
    if(z.values_bytes)a.values=(lie_cuda_span){(void *)(uintptr_t)UINT64_C(0x20000000000),z.values_bytes};
    if(z.indices_bytes)a.indices=(lie_cuda_span){(void *)(uintptr_t)UINT64_C(0x30000000000),z.indices_bytes};
    if(z.scratch_bytes)a.scratch=(lie_cuda_span){(void *)(uintptr_t)UINT64_C(0x40000000000),z.scratch_bytes};
    a.guard=(lie_cuda_span){(void *)(uintptr_t)UINT64_C(0x50000000000),4};
    return a;
}
static void execute(lie_cuda_reduce_args a) {
    expected=a;lie_error e={0};
    assert(lie_cuda_reduce_validate(&a,&expected_sizes,&e)==LIE_OK);
    clears=launches=fail_clear=fail_launch=0;
    assert(lie_cuda_reduce_enqueue(&a,&e)==LIE_OK && launches==1);
    assert(clears==(expected_sizes.semaphore_bytes?1u:0u));
    clears=launches=0;fail_launch=1;
    assert(lie_cuda_reduce_enqueue(&a,&e)==LIE_BACKEND_FAILED && launches==1);
    fail_launch=0;
    if(expected_sizes.semaphore_bytes) {
        clears=launches=0;fail_clear=1;
        assert(lie_cuda_reduce_enqueue(&a,&e)==LIE_BACKEND_FAILED && clears==1 && !launches);
        fail_clear=0;
    }
}
static void sliced_inputs(void) {
    for(uint32_t op=0;op<3;++op)for(uint32_t width=3;width<=1030;width+=1027) {
        lie_cuda_reduce_args a=args(op,3,width);lie_cuda_reduce_sizes z;lie_error e={0};
        assert(lie_cuda_reduce_validate(&a,&z,&e)==LIE_OK && z.config.output_vec_size==1);
        a.input.data=(void *)((uintptr_t)a.input.data+z.scalar_bytes);
        execute(a); /* Includes the original vectorized head for columns1030. */
    }
    lie_cuda_reduce_args a=args(LIE_CUDA_REDUCE_MAX_F64,4,1);lie_cuda_reduce_sizes z;lie_error e={0};
    a.input.data=(void *)((uintptr_t)a.input.data+8);
    assert(lie_cuda_reduce_validate(&a,&z,&e)==LIE_INVALID); /* output-vector base */
}
static void refuse(void) {
    lie_error e={0};lie_cuda_reduce_sizes marker;memset(&marker,0xa5,sizeof(marker));
    lie_cuda_reduce_sizes z=marker;
    for(uint32_t op=0;op<3;++op) {
        assert(lie_cuda_reduce_plan(op,0,2,devices,&z,&e)==LIE_INVALID);
        assert(lie_cuda_reduce_plan(op,LIE_CUDA_REDUCE_MAX_ROWS+1,2,devices,&z,&e)==LIE_INVALID);
        assert(lie_cuda_reduce_plan(op,35,0,devices,&z,&e)==LIE_INVALID);
        assert(lie_cuda_reduce_plan(op,35,UINT32_MAX,devices,&z,&e)==LIE_INVALID);
        lie_cuda_row_reduce_device bad={0};
        assert(lie_cuda_reduce_plan(op,35,248320,&bad,&z,&e)==LIE_INVALID);
        bad=(lie_cuda_row_reduce_device){UINT32_MAX,UINT32_MAX};
        assert(lie_cuda_reduce_plan(op,35,248320,&bad,&z,&e)==LIE_INVALID);
        lie_cuda_reduce_args a=args(op,35,248320);
        a.abi_version=0;assert(lie_cuda_reduce_validate(&a,&z,&e)==LIE_INVALID);a.abi_version=1;
        a.struct_bytes--;assert(lie_cuda_reduce_validate(&a,&z,&e)==LIE_INVALID);a.struct_bytes++;
        a.stream=NULL;assert(lie_cuda_reduce_validate(&a,&z,&e)==LIE_INVALID);a.stream=(void *)(uintptr_t)1;
        uint64_t sizes[]={a.input.bytes,a.values.bytes,a.indices.bytes,a.scratch.bytes,4};
        for(uint32_t i=0;i<5;++i) {
            lie_cuda_reduce_args invalid=a;
            lie_cuda_span *spans[]={&invalid.input,&invalid.values,&invalid.indices,&invalid.scratch,&invalid.guard};
            if(!sizes[i]) {spans[i]->data=invalid.input.data;spans[i]->bytes=0;}
            else {--spans[i]->bytes;}
            assert(lie_cuda_reduce_validate(&invalid,&z,&e)==LIE_INVALID);
            if(sizes[i]) {
                ++spans[i]->bytes;spans[i]->data=(void *)((uintptr_t)spans[i]->data+1);
                assert(lie_cuda_reduce_validate(&invalid,&z,&e)==LIE_INVALID);
            }
        }
        for(uint32_t i=0;i<5;++i)for(uint32_t j=i+1;j<5;++j)if(sizes[i] && sizes[j]) {
            lie_cuda_reduce_args invalid=a;
            lie_cuda_span *spans[]={&invalid.input,&invalid.values,&invalid.indices,&invalid.scratch,&invalid.guard};
            spans[j]->data=spans[i]->data;
            assert(lie_cuda_reduce_validate(&invalid,&z,&e)==LIE_INVALID);
        }
        clears=launches=0;a.values=a.input;
        assert(lie_cuda_reduce_enqueue(&a,&e)==LIE_INVALID && !clears && !launches);
        a=args(op,35,248320);a.input.data=(void *)(UINTPTR_MAX-31);a.input.bytes=UINT64_MAX;
        assert(lie_cuda_reduce_validate(&a,&z,&e)==LIE_INVALID);
    }
    assert(lie_cuda_reduce_plan(3,35,248320,devices,&z,&e)==LIE_INVALID);
    assert(lie_cuda_reduce_plan(0,35,1,devices,&z,&e)==LIE_INVALID);
    assert(!memcmp(&z,&marker,sizeof(z)));
}
static void plans(void) {
    static const uint32_t cohorts[]={1,2,3,4,7,16,21,35,80,199,800,4001,65535};
    static const uint32_t columns[]={1,2,31,32,33,127,128,129,1023,1024,1025,79591,248320,1048576};
    lie_error e={0};lie_cuda_reduce_sizes z;
    for(uint32_t op=0;op<3;++op)
    for(uint32_t d=0;d<sizeof(devices)/sizeof(devices[0]);++d)
    for(uint32_t n=0;n<sizeof(cohorts)/sizeof(cohorts[0]);++n)
    for(uint32_t v=0;v<sizeof(columns)/sizeof(columns[0]);++v) {
        uint32_t count=cohorts[n],width=columns[v],scalar=op?8:2;
        if((op==0 && width==1) || (uint64_t)count*width*scalar>(uint64_t)INT32_MAX+scalar-1u)continue;
        assert(lie_cuda_reduce_plan(op,count,width,devices+d,&z,&e)==LIE_OK);
        const lie_cuda_row_reduce_config *c=&z.config;
        printf("[%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%llu,%llu,%u,%llu,%llu,%llu,%llu,%llu,%u,%u,%llu,%llu,%llu]\n",
            op,count,width,devices[d].multiprocessors,devices[d].max_threads_per_multiprocessor,
            c->block_width,c->block_height,c->num_threads,c->step_input,c->step_output,c->ctas_per_output,c->grid_x,
            c->input_mult[0],c->input_mult[1],c->input_mult[2],c->output_mult[0],c->output_mult[1],
            c->vectorize_input,c->output_vec_size,z.accumulator_bytes,
            (unsigned long long)z.global_bytes,(unsigned long long)z.semaphore_bytes,z.shared_bytes,
            (unsigned long long)z.input_bytes,(unsigned long long)z.values_bytes,(unsigned long long)z.indices_bytes,
            (unsigned long long)z.semaphore_offset,(unsigned long long)z.scratch_bytes,z.input_dims,z.output_dims,
            (unsigned long long)z.input_stride_bytes,(unsigned long long)z.output_stride_bytes,(unsigned long long)z.input_row_stride_bytes);
    }
}
int main(int argc,char **argv) {
    if(argc==2 && !strcmp(argv[1],"--plan-json")) {plans();return 0;}
    assert(argc==1);refuse();sliced_inputs();
    for(uint32_t op=0;op<3;++op) {
        execute(args(op,1,2));execute(args(op,3,31));execute(args(op,35,127));
        execute(args(op,35,128));execute(args(op,35,1025));execute(args(op,1,79591));
        execute(args(op,35,248320));execute(args(op,65535,400));
        if(op)for(uint32_t n=1;n<=8;++n)execute(args(op,n,1));
    }
    puts("Original BF16/F64/I64 C17 geometry/loans, semaphore/reduction order and failures PASS (HOST ONLY; NO GPU ARITHMETIC)");return 0;
}
