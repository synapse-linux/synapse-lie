/* SPDX-License-Identifier: MIT */
/* Original top-k planning/C17 submission over inert endpoints. HOST ONLY;
 * no numerical selection, CUDA arithmetic, neural CPU forward or GPU evidence. */
#include "cuda_topk_internal.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>
static const lie_cuda_topk_device devices[]={{48,65536,32},{132,65536,32},{1,65536,16},{65535,65536,32}};
static const uint32_t columns[]={1,2,31,32,33,127,128,1023,1024,1025,19999,20000,20001,79591,248320,1048576,33554431};
static lie_cuda_topk_args expected;
static lie_cuda_topk_sizes expected_sizes;
static uint32_t launches,clears,checks,fail_launch,fail_clear,fail_check;
static uint32_t expected_width,expected_sorted;
static lie_cuda_topk_sort_sizes expected_sort;
static lie_cuda_topk_step observed[30];
cudaError_t cudaMemsetAsync(void *pointer,int value,size_t bytes,cudaStream_t stream) {
    ++clears;assert(clears<=2 && stream==expected.stream && value==0);
    uint64_t at=clears==1?expected_sizes.cumsum_offset:expected_sizes.within_offset;
    uint64_t n=clears==1?(uint64_t)expected_sizes.rows*256*4:(uint64_t)expected_sizes.num_blocks*4;
    assert(pointer==(unsigned char *)expected.scratch.data+at && bytes==n);
    return clears==fail_clear?cudaErrorUnknown:cudaSuccess;
}
const char *cudaGetErrorString(cudaError_t status) {(void)status;return "Inert top-k failure";}
lie_status lie_cuda_topk_scan_check(const lie_cuda_topk_scan_plan *plan,lie_error *e) {
    (void)e;++checks;assert(!memcmp(plan,&expected.scan,sizeof(*plan)));
    return fail_check?LIE_INVALID:LIE_OK;
}
lie_status lie_cuda_topk_launch(const lie_cuda_topk_args *a,const lie_cuda_topk_sizes *z,
    const lie_cuda_topk_step *step,lie_error *e) {
    (void)e;assert(launches<30 && step->scalar_bytes==expected_width);
    assert(!memcmp(&step->sort,&expected_sort,sizeof(expected_sort)));
    assert(!memcmp(a,&expected,sizeof(*a)) && !memcmp(z,&expected_sizes,sizeof(*z)));
    observed[launches++]=*step;
    assert(checks==(z->multiblock?1u:0u));
    assert(clears==(!z->multiblock || launches==1?0u:2u));
    return launches==fail_launch?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_cuda_topk_args typed_args(uint32_t n,uint32_t v,uint32_t k,uint32_t largest,uint32_t width) {
    lie_cuda_topk_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=n,.columns=v,.k=k,
        .largest=largest,.device=devices[0],.stream=(void *)(uintptr_t)1};
    lie_cuda_topk_sizes z;lie_error e={0};
    assert((width==4?lie_cuda_topk_plan(n,v,k,largest,&a.device,&z,&e):
        lie_cuda_topk_f64_plan(n,v,k,largest,&a.device,&z,&e))==LIE_OK);
    a.input=(lie_cuda_span){(void *)(uintptr_t)UINT64_C(0x10000000000),z.input_bytes};
    a.values=(lie_cuda_span){(void *)(uintptr_t)UINT64_C(0x20000000000),z.values_bytes};
    a.indices=(lie_cuda_span){(void *)(uintptr_t)UINT64_C(0x30000000000),z.indices_bytes};
    a.guard=(lie_cuda_span){(void *)(uintptr_t)UINT64_C(0x60000000000),4};
    if(z.multiblock) {
        a.scratch=(lie_cuda_span){(void *)(uintptr_t)UINT64_C(0x40000000000),z.scratch_bytes};
        a.scan_scratch=(lie_cuda_span){(void *)(uintptr_t)UINT64_C(0x50000000000),4096};
        a.scan=(lie_cuda_topk_scan_plan){1,sizeof(a.scan),300400,z.num_blocks,z.blocks_per_slice,4096};
    }
    return a;
}
static lie_cuda_topk_args args(uint32_t n,uint32_t v,uint32_t k,uint32_t largest) {
    return typed_args(n,v,k,largest,4);
}
static lie_status enqueue(const lie_cuda_topk_args *a,lie_error *e) {
    if(expected_sorted)
        return expected_width==4?lie_cuda_topk_sorted_enqueue(a,e):lie_cuda_topk_f64_sorted_enqueue(a,e);
    return expected_width==4?lie_cuda_topk_enqueue(a,e):lie_cuda_topk_f64_enqueue(a,e);
}
static void sorted_execute(lie_cuda_topk_args a,uint32_t width,uint32_t sorted) {
    lie_error e={0};expected=a;expected_width=width;expected_sorted=sorted;
    memset(&expected_sort,0,sizeof(expected_sort));
    if(sorted)assert(lie_cuda_topk_sort_plan(a.rows,a.k,&expected_sort,&e)==LIE_OK);
    assert((width==4?lie_cuda_topk_validate(&a,&expected_sizes,&e):
        lie_cuda_topk_f64_validate(&a,&expected_sizes,&e))==LIE_OK);
    launches=clears=checks=fail_launch=fail_clear=fail_check=0;
    assert(enqueue(&a,&e)==LIE_OK);
    if(!expected_sizes.multiblock)assert(launches==1+sorted && observed[0].op==LIE_TOPK_SINGLE);
    else {
        assert(launches==1+3*width+4+sorted && clears==2 && observed[0].op==LIE_TOPK_FILL);
        uint32_t index=1,ping=0;uint64_t mask=0;
        for(int bit=(int)width*8-8;bit>=0;bit-=8) {
            for(uint32_t op=LIE_TOPK_DIGIT_COUNTS;op<=LIE_TOPK_WITHIN;++op) {
                assert(observed[index].op==op && observed[index].current_bit==bit);
                assert(observed[index].desired_mask==mask && observed[index].ping==ping);++index;
            }
            mask|=UINT64_C(255)<<bit;ping^=1;
        }
        for(uint32_t op=LIE_TOPK_KTH_COUNTS;op<=LIE_TOPK_GATHER;++op) {
            assert(observed[index].op==op && observed[index].ping==0 && observed[index].desired_mask==(width==4?UINT32_MAX:UINT64_MAX));
            ++index;
        }
        assert(index==1+3*width+4);
    }
    if(sorted)assert(observed[launches-1].op==LIE_TOPK_SORT);
    uint32_t count=launches;
    for(uint32_t i=1;i<=count;++i) {
        launches=clears=checks=0;fail_launch=i;
        assert(enqueue(&a,&e)==LIE_BACKEND_FAILED && launches==i);
    }
    fail_launch=0;
    if(expected_sizes.multiblock) {
        for(uint32_t i=1;i<=2;++i) {
            launches=clears=checks=0;fail_clear=i;
            assert(enqueue(&a,&e)==LIE_BACKEND_FAILED && launches==1 && clears==i);
        }
        fail_clear=0;launches=clears=checks=0;fail_check=1;
        assert(enqueue(&a,&e)==LIE_INVALID && checks==1 && !launches && !clears);
        fail_check=0;
    }
}
static void typed_execute(lie_cuda_topk_args a,uint32_t width) {sorted_execute(a,width,0);}
static void execute(lie_cuda_topk_args a) {typed_execute(a,4);}
static void refusal(void) {
    lie_error e={0};lie_cuda_topk_sizes marker;memset(&marker,0xa5,sizeof(marker));
    lie_cuda_topk_sizes z=marker;
    assert(lie_cuda_topk_plan(0,2,1,1,devices,&z,&e)==LIE_INVALID);
    assert(lie_cuda_topk_plan(LIE_CUDA_TOPK_MAX_ROWS+1,2,1,1,devices,&z,&e)==LIE_INVALID);
    assert(lie_cuda_topk_plan(1,0,1,1,devices,&z,&e)==LIE_INVALID);
    assert(lie_cuda_topk_plan(1,2,0,1,devices,&z,&e)==LIE_INVALID);
    assert(lie_cuda_topk_plan(1,2,3,1,devices,&z,&e)==LIE_INVALID);
    assert(lie_cuda_topk_plan(1,2,1,2,devices,&z,&e)==LIE_INVALID);
    assert(lie_cuda_topk_plan(16,INT32_MAX,1,1,devices,&z,&e)==LIE_INVALID);
    lie_cuda_topk_device bad={0};
    assert(lie_cuda_topk_plan(1,79591,1,1,&bad,&z,&e)==LIE_INVALID);
    bad=(lie_cuda_topk_device){UINT32_MAX,UINT32_MAX,UINT32_MAX};
    assert(lie_cuda_topk_plan(1,79591,1,1,&bad,&z,&e)==LIE_INVALID);
    assert(!memcmp(&z,&marker,sizeof(z)));
    lie_cuda_topk_args a=args(16,79591,28,1);
    a.abi_version=0;assert(lie_cuda_topk_validate(&a,&z,&e)==LIE_INVALID);a.abi_version=1;
    a.stream=NULL;assert(lie_cuda_topk_validate(&a,&z,&e)==LIE_INVALID);a.stream=(void *)(uintptr_t)1;
    a.scan.num_blocks++;assert(lie_cuda_topk_validate(&a,&z,&e)==LIE_INVALID);a.scan.num_blocks--;
    a.scan.blocks_per_slice++;assert(lie_cuda_topk_validate(&a,&z,&e)==LIE_INVALID);a.scan.blocks_per_slice--;
    a.scan.cub_version=0;assert(lie_cuda_topk_validate(&a,&z,&e)==LIE_INVALID);a.scan.cub_version=300400;
    for(uint32_t i=0;i<6;++i) {
        lie_cuda_topk_args invalid=a;
        lie_cuda_span *spans[]={&invalid.input,&invalid.values,&invalid.indices,&invalid.scratch,&invalid.scan_scratch,&invalid.guard};
        --spans[i]->bytes;assert(lie_cuda_topk_validate(&invalid,&z,&e)==LIE_INVALID);
        ++spans[i]->bytes;spans[i]->data=(void *)((uintptr_t)spans[i]->data+1);
        assert(lie_cuda_topk_validate(&invalid,&z,&e)==LIE_INVALID);
    }
    for(uint32_t i=0;i<6;++i)for(uint32_t j=i+1;j<6;++j) {
        lie_cuda_topk_args invalid=a;
        lie_cuda_span *spans[]={&invalid.input,&invalid.values,&invalid.indices,&invalid.scratch,&invalid.scan_scratch,&invalid.guard};
        spans[j]->data=spans[i]->data;
        assert(lie_cuda_topk_validate(&invalid,&z,&e)==LIE_INVALID);
    }
    assert(!memcmp(&z,&marker,sizeof(z)));
    launches=clears=checks=0;a.values.data=a.input.data;
    assert(lie_cuda_topk_enqueue(&a,&e)==LIE_INVALID && !launches && !clears && !checks);
}
static void f64_refusal(void) {
    lie_error e={0};lie_cuda_topk_sizes marker;memset(&marker,0xa5,sizeof(marker));
    lie_cuda_topk_sizes z=marker;
    assert(lie_cuda_topk_f64_plan(0,2,1,1,devices,&z,&e)==LIE_INVALID);
    assert(lie_cuda_topk_f64_plan(LIE_CUDA_TOPK_MAX_ROWS+1,2,1,1,devices,&z,&e)==LIE_INVALID);
    assert(lie_cuda_topk_f64_plan(1,UINT32_MAX,1,1,devices,&z,&e)==LIE_INVALID);
    assert(lie_cuda_topk_f64_plan(35,248320,248321,1,devices,&z,&e)==LIE_INVALID);
    lie_cuda_topk_device bad={0};
    assert(lie_cuda_topk_f64_plan(35,248320,1024,1,&bad,&z,&e)==LIE_INVALID);
    assert(!memcmp(&z,&marker,sizeof(z)));
    lie_cuda_topk_args a=typed_args(35,248320,1024,1,8);
    for(uint32_t i=0;i<6;++i) {
        lie_cuda_topk_args invalid=a;
        lie_cuda_span *spans[]={&invalid.input,&invalid.values,&invalid.indices,&invalid.scratch,&invalid.scan_scratch,&invalid.guard};
        --spans[i]->bytes;assert(lie_cuda_topk_f64_validate(&invalid,&z,&e)==LIE_INVALID);
        ++spans[i]->bytes;spans[i]->data=(void *)((uintptr_t)spans[i]->data+1);
        assert(lie_cuda_topk_f64_validate(&invalid,&z,&e)==LIE_INVALID);
    }
    for(uint32_t i=0;i<6;++i)for(uint32_t j=i+1;j<6;++j) {
        lie_cuda_topk_args invalid=a;
        lie_cuda_span *spans[]={&invalid.input,&invalid.values,&invalid.indices,&invalid.scratch,&invalid.scan_scratch,&invalid.guard};
        spans[j]->data=spans[i]->data;
        assert(lie_cuda_topk_f64_validate(&invalid,&z,&e)==LIE_INVALID);
    }
    assert(!memcmp(&z,&marker,sizeof(z)));
    lie_cuda_topk_args f32=args(35,248320,1024,1);
    assert(lie_cuda_topk_f64_validate(&f32,&z,&e)==LIE_INVALID);
    launches=clears=checks=0;a.values.data=a.input.data;
    assert(lie_cuda_topk_f64_enqueue(&a,&e)==LIE_INVALID && !launches && !clears && !checks);
}
static void sort_refusal(void) {
    lie_error e={0};lie_cuda_topk_sort_sizes marker;memset(&marker,0xa5,sizeof(marker));
    lie_cuda_topk_sort_sizes z=marker;
    assert(lie_cuda_topk_sort_plan(0,1024,&z,&e)==LIE_INVALID);
    assert(lie_cuda_topk_sort_plan(LIE_CUDA_TOPK_MAX_ROWS+1,1024,&z,&e)==LIE_INVALID);
    assert(lie_cuda_topk_sort_plan(35,128,&z,&e)==LIE_INVALID);
    assert(lie_cuda_topk_sort_plan(35,4097,&z,&e)==LIE_INVALID);
    assert(!memcmp(&z,&marker,sizeof(z)));
    for(uint32_t width=4;width<=8;width+=4)for(uint32_t k=128;k<=4097;k+=3969) {
        lie_cuda_topk_args a=typed_args(35,248320,k,1,width);
        launches=clears=checks=0;
        assert((width==4?lie_cuda_topk_sorted_enqueue(&a,&e):lie_cuda_topk_f64_sorted_enqueue(&a,&e))==LIE_INVALID);
        assert(!launches && !clears && !checks);
    }
}
static void plans(void) {
    lie_error e={0};lie_cuda_topk_sizes z;
    for(uint32_t d=0;d<sizeof(devices)/sizeof(devices[0]);++d)
    for(uint32_t n=1;n<=16;++n)
    for(uint32_t v=0;v<sizeof(columns)/sizeof(columns[0]);++v) {
        uint32_t k=columns[v]<28?columns[v]:28;
        assert(lie_cuda_topk_plan(n,columns[v],k,1,devices+d,&z,&e)==LIE_OK);
        printf("[%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u]\n",n,columns[v],k,
            devices[d].multiprocessors,devices[d].registers_per_multiprocessor,devices[d].max_blocks_per_multiprocessor,
            z.multiblock,z.block_threads,z.items_per_thread,z.blocks_per_slice,z.num_blocks,
            z.grid_x,z.grid_y,z.tensor_dims);
    }
}
static void typed_plans(void) {
    static const uint32_t cohorts[]={1,16,20,21,35,40,41,80,81,199,200,799,800,4000,4001,65535};
    static const uint32_t widths[]={1,399,400,799,800,2999,3000,4999,5000,7999,8000,9999,10000,19999,20000,79591,248320};
    lie_error e={0};lie_cuda_topk_sizes z;
    for(uint32_t width=4;width<=8;width+=4)
    for(uint32_t d=0;d<sizeof(devices)/sizeof(devices[0]);++d)
    for(uint32_t n=0;n<sizeof(cohorts)/sizeof(cohorts[0]);++n)
    for(uint32_t v=0;v<sizeof(widths)/sizeof(widths[0]);++v) {
        uint32_t count=cohorts[n],columns_=widths[v],k=columns_<1024?columns_:1024;
        if((uint64_t)count*columns_*width>(uint64_t)INT32_MAX+width-1u)continue;
        assert((width==4?lie_cuda_topk_plan(count,columns_,k,1,devices+d,&z,&e):
            lie_cuda_topk_f64_plan(count,columns_,k,1,devices+d,&z,&e))==LIE_OK);
        printf("[%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu]\n",
            width,count,columns_,k,devices[d].multiprocessors,devices[d].registers_per_multiprocessor,
            devices[d].max_blocks_per_multiprocessor,z.multiblock,z.block_threads,z.items_per_thread,z.blocks_per_slice,
            z.num_blocks,z.grid_x,z.grid_y,z.grid_z,z.tensor_dims,
            (unsigned long long)z.input_bytes,(unsigned long long)z.values_bytes,(unsigned long long)z.indices_bytes,
            (unsigned long long)z.kth_offset,(unsigned long long)z.ks_offset,(unsigned long long)z.desired_offset,
            (unsigned long long)z.counts_offset,(unsigned long long)z.cumsum_offset,(unsigned long long)z.within_offset,
            (unsigned long long)z.kth_counts_offset,(unsigned long long)z.scratch_bytes);
    }
}
static void sort_plans(void) {
    static const uint32_t cohorts[]={1,16,20,21,35,40,41,80,81,199,200,799,800,4000,4001,65535};
    static const uint32_t counts[]={129,255,256,511,512,1023,1024,1025,2047,2048,2049,4095,4096};
    lie_error e={0};lie_cuda_topk_sort_sizes z;
    for(uint32_t n=0;n<sizeof(cohorts)/sizeof(cohorts[0]);++n)
    for(uint32_t k=0;k<sizeof(counts)/sizeof(counts[0]);++k) {
        assert(lie_cuda_topk_sort_plan(cohorts[n],counts[k],&z,&e)==LIE_OK);
        printf("[%u,%u,%u,%u,%u,%u,%u,%u,%d,%d]\n",z.rows,z.k,z.sort_size,z.block_threads,z.items_per_thread,
            z.grid_x,z.grid_y,z.grid_z,z.key_dims,z.value_dims);
    }
}
int main(int argc,char **argv) {
    if(argc==2 && !strcmp(argv[1],"--plan-json")) {plans();return 0;}
    if(argc==2 && !strcmp(argv[1],"--typed-plan-json")) {typed_plans();return 0;}
    if(argc==2 && !strcmp(argv[1],"--sort-plan-json")) {sort_plans();return 0;}
    assert(argc==1);refusal();f64_refusal();sort_refusal();
    execute(args(1,1,1,1));execute(args(7,1025,28,0));execute(args(16,19999,20,1));
    execute(args(1,79591,28,1));execute(args(16,248320,20,0));
    lie_cuda_topk_args zero=args(1,79591,28,1);zero.scan.bytes=0;zero.scan_scratch.bytes=1;
    execute(zero);
    execute(args(35,9999,1024,1));execute(args(35,10000,1024,1));
    execute(args(35,248320,28,1));execute(args(800,800,28,1));execute(args(4001,400,20,1));
    for(uint32_t width=4;width<=8;width+=4) {
        typed_execute(typed_args(35,248320,1024,1,width),width);
        typed_execute(typed_args(35,248320,248320,1,width),width);
    }
    typed_execute(typed_args(1,1,1,1,8),8);typed_execute(typed_args(35,9999,1024,0,8),8);
    typed_execute(typed_args(65535,400,20,0,8),8);
    zero=typed_args(35,248320,1024,1,8);zero.scan.bytes=0;zero.scan_scratch.bytes=1;
    typed_execute(zero,8);
    static const uint32_t counts[]={129,1024,1025,2048,2049,4096};
    for(uint32_t width=4;width<=8;width+=4)
    for(uint32_t k=0;k<sizeof(counts)/sizeof(counts[0]);++k) {
        sorted_execute(typed_args(1,19999,counts[k],0,width),width,1);
        sorted_execute(typed_args(35,248320,counts[k],1,width),width,1);
    }
    puts("Original F32/F64 top-k C17 cohort/loan planning, four/eight radix passes, original medium sort/failures PASS (HOST ONLY; NO CUDA ARITHMETIC)");return 0;
}

/* Inert signed-I64 link endpoint only; no DEVICE payload or math. */
lie_status lie_cuda_topk_i64_launch(const lie_cuda_topk_args *a,const lie_cuda_topk_sizes *z,
    const lie_cuda_topk_step *s,lie_error *e) {return lie_cuda_topk_launch(a,z,s,e);}
