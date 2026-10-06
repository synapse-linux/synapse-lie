/* SPDX-License-Identifier: MIT */
/* Actual C17 MTP bindings and submitted descriptors; no device arithmetic. */
#include "lie/cuda_mtp_input.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static char store_key,host_key;
static lie_qwen_mlx_config cfg;
static lie_cuda_qwen_global_weights global;
static lie_cuda_qwen_mtp_weights mtp;
static void *allocated[40];static unsigned allocations,pinned=1,call,fail_at;
static unsigned events[6];
static void require(lie_status s,lie_error *e) {if(s!=LIE_OK)fprintf(stderr,"%s\n",e->message);assert(s==LIE_OK);}
static lie_cuda_span loan(uint64_t bytes) {
    assert(allocations<40);void *p=NULL;assert(!posix_memalign(&p,16,(size_t)bytes));allocated[allocations++]=p;return (lie_cuda_span){p,bytes};
}
static lie_status step(unsigned event) {assert(call<6);events[call++]=event;return call==fail_at?LIE_BACKEND_FAILED:LIE_OK;}
const lie_qwen_model_weights *lie_cuda_qwen_weights_catalogue(const lie_cuda_qwen_weights *w) {assert(w==(void *)&store_key);return (void *)&host_key;}
const lie_qwen_mlx_config *lie_qwen_model_weights_config(const lie_qwen_model_weights *h) {assert(h==(void *)&host_key);return &cfg;}
const lie_cuda_qwen_global_weights *lie_cuda_qwen_weights_global(const lie_cuda_qwen_weights *w) {assert(w==(void *)&store_key);return pinned?&global:NULL;}
const lie_cuda_qwen_mtp_weights *lie_cuda_qwen_weights_mtp(const lie_cuda_qwen_weights *w) {assert(w==(void *)&store_key);return pinned?&mtp:NULL;}
lie_status lie_cuda_embedding_enqueue(const lie_cuda_embedding_args *a,lie_error *e) {
    lie_cuda_embedding_sizes z;require(lie_cuda_embedding_validate(a,&z,e),e);assert(a->copies==1 && a->dims==2560);return step(1);
}
lie_status lie_cuda_rmsnorm_enqueue(const lie_cuda_rmsnorm_args *a,lie_error *e) {
    lie_cuda_rmsnorm_sizes z;require(lie_cuda_rmsnorm_validate(a,&z,e),e);
    assert(z.group==a->dims && (z.group==2560 || z.group==10240));
    assert(z.block==(z.group==2560?4096u:16384u) && z.warps==(z.group==2560?4u:8u));return step(z.group==2560?2:4);
}
lie_status lie_cuda_qmm_guarded_enqueue_summed(const lie_cuda_qmm_args *a,lie_cuda_span guard,lie_error *e) {
    require(lie_cuda_qmm_guard_validate(a,guard,e),e);assert(a->k==2560 && a->n==2560 && a->input_stride==2560);
    assert(a->m==(call==2?2u:8u));return step(call==2?3:5);
}
lie_status lie_cuda_stream_add_enqueue(const lie_cuda_stream_add_args *a,lie_error *e) {
    lie_cuda_stream_add_sizes z;require(lie_cuda_stream_add_validate(a,&z,e),e);assert(a->dims==2560 && a->streams==4 && a->rows==2);return step(6);
}
static lie_cuda_qwen_matrix matrix(uint32_t rows,uint32_t cols,int packed) {
    uint32_t padded=packed?(rows+127)/128*128:rows;uint64_t n=(uint64_t)padded*cols;
    return (lie_cuda_qwen_matrix){.layout={.rows=rows,.columns=cols},.words=loan(n/2),.scales=loan(n/16),.biases=loan(n/16)};
}
int main(void) {
    lie_error e={0};cfg=(lie_qwen_mlx_config){.hidden=2560,.hc_streams=4,.vocab=256,.rms_epsilon=1.e-6};
    global.embedding=matrix(256,2560,0);for(unsigned i=0;i<2;++i)mtp.fc[i]=matrix(2560,2560,1);
    mtp.norms[0]=loan(2560*4);mtp.norms[1]=loan(10240*4);
    lie_cuda_qwen_buffers_layout layout={.hidden=2560,.streams=4,.options={.rows=2}};
    lie_cuda_qwen_buffers_view view={.layout=&layout,.stream=(void *)&view};
    const unsigned ids[]={LIE_QWB_IDS,LIE_QWB_MTP_E,LIE_QWB_MTP_IN,LIE_QWB_MIXED,LIE_QWB_XS_MIXED,LIE_QWB_MTP_EO,LIE_QWB_MTP_HN,LIE_QWB_MTP_XH,LIE_QWB_MTP_HS,LIE_QWB_H};
    const uint64_t bytes[]={8,10240,40960,10240,640,10240,40960,2560,40960,40960};
    for(unsigned i=0;i<10;++i)view.tensors[ids[i]]=loan(bytes[i]);
    lie_cuda_span flags=loan(16),upstream=loan(4);lie_cuda_mtp_input_args a;
    for(unsigned mode=0;mode<=1;++mode) {
        layout.options.prefill=mode;require(lie_cuda_qwen_mtp_input_bind((void *)&store_key,&view,2,flags,upstream,&a,&e),&e);
        assert(a.norm[0].output.data==view.tensors[LIE_QWB_MIXED].data && a.norm[0].sums.data==view.tensors[LIE_QWB_XS_MIXED].data);
        assert(a.norm[1].dims==10240 && a.fc[1].m==8 && a.fc[1].mode==mode);
        assert(a.add.status.data==(char *)flags.data+12);call=0;fail_at=0;
        require(lie_cuda_mtp_input_enqueue(&a,&e),&e);assert(call==6);for(unsigned i=0;i<6;++i)assert(events[i]==i+1);
        for(unsigned fail=1;fail<=6;++fail) {call=0;fail_at=fail;assert(lie_cuda_mtp_input_enqueue(&a,&e)==LIE_BACKEND_FAILED && call==fail);}
        fail_at=0;
        lie_cuda_mtp_input_args bad=a;bad.norm[1].group=2560;call=0;
        assert(lie_cuda_mtp_input_enqueue(&bad,&e)==LIE_INVALID && !call); /* whole-wide, not four independent RMS */
        bad=a;bad.fc[1].m=2;assert(lie_cuda_mtp_input_enqueue(&bad,&e)==LIE_INVALID && !call);
        bad=a;bad.fc[0].output=a.norm[1].input;bad.add.embedding=bad.fc[0].output;
        assert(lie_cuda_mtp_input_enqueue(&bad,&e)==LIE_INVALID && !call);
        bad=a;bad.fc[0].words=bad.fc[1].words;assert(lie_cuda_mtp_input_enqueue(&bad,&e)==LIE_INVALID && !call);
        bad=a;bad.norm[1].upstream_status=bad.embedding.status;assert(lie_cuda_mtp_input_enqueue(&bad,&e)==LIE_INVALID && !call);
        bad=a;bad.norm[0].epsilon=NAN;assert(lie_cuda_mtp_input_enqueue(&bad,&e)==LIE_INVALID && !call);
        bad=a;bad.add.status=bad.embedding.status;assert(lie_cuda_mtp_input_enqueue(&bad,&e)==LIE_INVALID && !call);
        pinned=0;lie_cuda_mtp_input_args before=a;
        assert(lie_cuda_qwen_mtp_input_bind((void *)&store_key,&view,2,flags,upstream,&a,&e)==LIE_INVALID && !memcmp(&a,&before,sizeof(a)));pinned=1;
        assert(lie_cuda_qwen_mtp_input_bind((void *)&store_key,&view,3,flags,upstream,&a,&e)==LIE_INVALID && !memcmp(&a,&before,sizeof(a)));
        lie_cuda_span short_flags=flags;short_flags.bytes=15;
        assert(lie_cuda_qwen_mtp_input_bind((void *)&store_key,&view,2,short_flags,upstream,&a,&e)==LIE_INVALID && !memcmp(&a,&before,sizeof(a)));
    }
    lie_cuda_rmsnorm_sizes z;lie_cuda_rmsnorm_args n=a.norm[1];
    require(lie_cuda_rmsnorm_layout(&n,&z,&e),&e);assert(z.input==40960 && z.output==40960 && z.sums==2560);
    n.group=2560;require(lie_cuda_rmsnorm_layout(&n,&z,&e),&e);assert(z.group==2560 && z.warps==4);
    n.group=1000;assert(lie_cuda_rmsnorm_layout(&n,&z,&e)==LIE_INVALID);
    n=a.norm[1];n.input_stride=10272;n.input.bytes+=64;require(lie_cuda_rmsnorm_layout(&n,&z,&e),&e);assert(z.input==41024);
    n=a.norm[1];n.input.bytes--;assert(lie_cuda_rmsnorm_validate(&n,&z,&e)==LIE_INVALID);
    n=a.norm[1];n.sums=n.scale;assert(lie_cuda_rmsnorm_validate(&n,&z,&e)==LIE_INVALID);
    n=a.norm[1];n.upstream_status=(lie_cuda_span){NULL,4};assert(lie_cuda_rmsnorm_validate(&n,&z,&e)==LIE_INVALID);
    n=a.norm[1];n.output=(lie_cuda_span){(void *)(UINTPTR_MAX-31),40960};assert(lie_cuda_rmsnorm_validate(&n,&z,&e)==LIE_INVALID);
    for(unsigned i=0;i<allocations;++i)free(allocated[i]);
    puts("Original MTP input bindings/order, wide norm/reshape, guard wiring and six partial-submission failures PASS (HOST DESCRIPTORS ONLY)");return 0;
}
