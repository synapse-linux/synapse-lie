/* SPDX-License-Identifier: MIT */
/* CPU contract fixture: simulated completion/IDs, never numerical inference. */
#define main tokenizer_fixture_main
#include "test_qwen_gguf_tokenizer.c"
#undef main
#include <poll.h>
#include <time.h>
int executor_test_poll(struct pollfd *,nfds_t,int);
int executor_test_nanosleep(const struct timespec *,struct timespec *);
#define poll executor_test_poll
#define nanosleep executor_test_nanosleep
#include "../src/cuda_qwen4exp_executor.c"
#undef poll
#undef nanosleep
static unsigned wait_pending,wait_polls,wait_sleeps;
static lie_cuda_qwen4exp_runtime_phase wait_phase;
int executor_test_poll(struct pollfd *fds,nfds_t n,int timeout) {
    assert(fds&&n==2&&timeout==50);
    assert(fds[0].events==POLLIN&&fds[1].events==POLLIN);
    ++wait_polls;return 1;
}
int executor_test_nanosleep(const struct timespec *delay,struct timespec *remaining) {
    (void)remaining;assert(delay&&delay->tv_sec==0&&delay->tv_nsec==200000);
    ++wait_sleeps;return 0;
}
static int calls,closed,discarded,fail_forward,cancel_forward,fail_profile;
static uint32_t mask_calls,mask_rows,mask_selected,mask_index;
static int32_t mask_first_word;
static uint32_t variants[7];
static char identity_policy[512];
uint32_t lie_cuda_qwen4exp_ds4_dense_prefill_enabled(void){return variants[0];}
uint32_t lie_cuda_gdn_ds4_prefill_enabled(void){return variants[1];}
uint32_t lie_cuda_gdn_ds4_decode_enabled(void){return variants[2];}
uint32_t lie_cuda_qwen4exp_hc_writeback_variant(void){return variants[3];}
uint32_t lie_cuda_qwen4exp_shared_q8_vector_enabled(void){return variants[4];}
uint32_t lie_cuda_qwen4exp_hc_q8_variant(void){return variants[5];}
uint32_t lie_cuda_q8_0_paired_stage_enabled(void){return variants[6];}
cudaError_t cudaGetDevice(int *d){*d=0;return cudaSuccess;}
cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp *p,int d){
    assert(d==0);memset(p,0,sizeof(*p));p->major=12;p->minor=1;
    p->multiProcessorCount=48;return cudaSuccess;
}
cudaError_t cudaRuntimeGetVersion(int *v){*v=13030;return cudaSuccess;}
cudaError_t cudaDriverGetVersion(int *v){*v=13030;return cudaSuccess;}
lie_status lie_state_identity_files(const int *fds,size_t n,const char *policy,
    lie_state_identity *id,lie_error *e) {
    (void)e;assert(fds&&n==1&&fds[0]>=0&&id);
    assert(strlen(policy)<sizeof(identity_policy));strcpy(identity_policy,policy);
    memset(id,0,sizeof(*id));return LIE_OK;
}
static void check_variant_identity(lie_model *m) {
    lie_state_identity id;uint64_t domain;lie_error e={0};
    assert(lie_model_state_identity(m,&id,&domain,&e)==LIE_OK);
    char baseline[512];strcpy(baseline,identity_policy);
    const char *changed[]={"ds4-blas=1/","gdn-pp=1/","gdn-tg=1/","hc-write=1/","shared-vector=1","hc-q8=1","q8-paired-stage=1"};
    for(unsigned i=0;i<7;++i) {
        variants[i]=1;
        assert(lie_model_state_identity(m,&id,&domain,&e)==LIE_OK);
        assert(strcmp(baseline,identity_policy)&&strstr(identity_policy,changed[i]));
        variants[i]=0;
    }
    assert(lie_model_state_identity(m,&id,&domain,&e)==LIE_OK);
    assert(!strcmp(baseline,identity_policy));
}

static uint32_t active_slot,joined_count,joined_slots[8],joined_calls,recycled;
static lie_status cohort_start_status=LIE_OK;
static int32_t pick=260;
static lie_sequence *running;
static lie_qwen4exp_config config={.vocabulary=263};
#if LIE_SPARK_QSA_MULTISLOT_PREFILL
static void check_multislot_identity(lie_model *m) {
    lie_state_identity id;uint64_t domain;lie_error e={0};
    const lie_cuda_qwen4exp_admission saved=m->plan;
    const lie_qwen4exp_config original=config;
    const unsigned original_width=m->width;
    config.down_physical_width=768;config.expert_width=config.down_logical_width=640;
    assert(unsetenv("LIE_DIAG_SPARK_Q4_DOWN_MMA")==0);
    assert(unsetenv("LIE_DIAG_SPARK_Q4_GROUPED_PREFILL")==0);
    assert(unsetenv("LIE_DIAG_SPARK_Q4_GROUPED_TAIL_PREFILL")==0);
    assert(unsetenv("LIE_DIAG_SPARK_Q4_SHARED_Q8_PREFILL")==0);
    m->plan.resolved.context=262144;m->plan.resolved.chunk=2048;
    m->plan.runtime.qsa_tile_rows=256;m->plan.resolved.kv_bits=8;
    for(unsigned slots=1;slots<=8;slots++) {
        m->width=m->plan.resolved.sessions=slots;
        assert(lie_model_state_identity(m,&id,&domain,&e)==LIE_OK);
        assert(strstr(identity_policy,"/qsa-refine-deep=1"));
        assert(strstr(identity_policy,"/qsa-fullwarp=1"));
        assert(strstr(identity_policy,"/qsa-register-select=1"));
        assert(!!strstr(identity_policy,"/qsa-multislot=1")==(slots>1));
        char suffix[40];snprintf(suffix,sizeof(suffix),"/slot-checkpoint=1/width=%u",slots);
        assert(!!strstr(identity_policy,suffix)==(slots>1));
    }
    m->plan.resolved.context=65536;
    assert(lie_model_state_identity(m,&id,&domain,&e)==LIE_OK);
    assert(strstr(identity_policy,"/qsa-fullwarp=1/qsa-multislot=1"));
    assert(!strstr(identity_policy,"/qsa-refine-deep="));
    m->plan.resolved.context=262144;
    config.down_logical_width=config.down_physical_width=config.expert_width; /* Q4 */
    assert(lie_model_state_identity(m,&id,&domain,&e)==LIE_OK);
    assert(!strstr(identity_policy,"/qsa-"));
    assert(strstr(identity_policy,"/slot-checkpoint=1/width=8/q4-pp=111/tail-min=512"));
    assert(setenv("LIE_DIAG_SPARK_Q4_GROUPED_TAIL_PREFILL","0",1)==0);
    assert(lie_model_state_identity(m,&id,&domain,&e)==LIE_OK);
    assert(strstr(identity_policy,"/q4-pp=101/tail-min=0"));
    assert(unsetenv("LIE_DIAG_SPARK_Q4_GROUPED_TAIL_PREFILL")==0);
    assert(setenv("LIE_DIAG_SPARK_Q4_SHARED_Q8_PREFILL","0",1)==0);
    assert(lie_model_state_identity(m,&id,&domain,&e)==LIE_OK);
    assert(strstr(identity_policy,"/q4-pp=110/tail-min=512"));
    assert(unsetenv("LIE_DIAG_SPARK_Q4_SHARED_Q8_PREFILL")==0);
    assert(setenv("LIE_DIAG_SPARK_Q4_GROUPED_PREFILL","0",1)==0);
    assert(lie_model_state_identity(m,&id,&domain,&e)==LIE_OK);
    assert(strstr(identity_policy,"/q4-pp=000/tail-min=0"));
    assert(unsetenv("LIE_DIAG_SPARK_Q4_GROUPED_PREFILL")==0);
    m->width=m->plan.resolved.sessions=1;
    assert(lie_model_state_identity(m,&id,&domain,&e)==LIE_OK);
    assert(!strstr(identity_policy,"/slot-checkpoint=")&&!strstr(identity_policy,"/q4-pp="));
    config=original;m->plan=saved;m->width=original_width;
}
#endif
const lie_qwen4exp_config *lie_qwen4exp_gguf_config(const lie_qwen4exp_gguf *m){assert(m);return &config;}
lie_status lie_cuda_qwen4exp_runtime_create(const lie_qwen4exp_gguf *m,lie_cuda_qwen4exp_weights *w,
    lie_qwen4exp_ple_table *p,lie_io *i,lie_cuda_memory *a,const lie_cuda_qwen4exp_runtime_options *o,
    lie_cuda_qwen4exp_runtime **r,lie_error *e) {
    (void)m;(void)w;(void)p;(void)i;(void)a;(void)o;(void)e;*r=(void *)&calls;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_runtime_begin_slot_window(lie_cuda_qwen4exp_runtime *r,uint32_t slot,
    const int32_t *t,uint32_t n,uint32_t mode,uint32_t logits,lie_error *e) {
    (void)e;assert(r&&slot<8&&t&&n&&logits&&(mode==LIE_CUDA_QMM_PREFILL||mode==LIE_CUDA_QMM_DECODE));
    active_slot=slot;
    ++calls;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_runtime_advance(lie_cuda_qwen4exp_runtime *r,uint32_t *ready,lie_error *e) {
    (void)e;assert(r);if(cancel_forward)lie_sequence_cancel(running);
    if(wait_pending){--wait_pending;*ready=0;return LIE_OK;}
    *ready=1;return fail_forward?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_qwen4exp_runtime_io_drain(lie_cuda_qwen4exp_runtime *r,lie_error *e){(void)e;assert(r);return LIE_OK;}
int lie_cuda_qwen4exp_runtime_io_fd(const lie_cuda_qwen4exp_runtime *r,unsigned k){(void)r;(void)k;return -1;}
lie_status lie_cuda_qwen4exp_runtime_snapshot(lie_cuda_qwen4exp_runtime *r,lie_cuda_qwen4exp_runtime_status *s,lie_error *e) {
    (void)e;assert(r);*s=(lie_cuda_qwen4exp_runtime_status){.phase=wait_phase?wait_phase:LIE_QWEN4EXP_RUNTIME_READY,.graphs={.captures={2,2},.replays={13,13}}};return LIE_OK;
}
lie_status lie_cuda_qwen4exp_runtime_logits_discard(lie_cuda_qwen4exp_runtime *r,lie_error *e){(void)e;assert(r);++discarded;return LIE_OK;}
lie_status lie_cuda_qwen4exp_runtime_argmax(lie_cuda_qwen4exp_runtime *r,int32_t *t,lie_error *e){(void)e;assert(r);*t=pick+(int32_t)active_slot;return LIE_OK;}
lie_status lie_cuda_qwen4exp_runtime_close(lie_cuda_qwen4exp_runtime **r,lie_error *e){(void)e;assert(*r);*r=NULL;++closed;return LIE_OK;}
lie_status lie_cuda_qwen4exp_runtime_sampling_configure(lie_cuda_qwen4exp_runtime *r,const lie_cuda_qwen4exp_sampling_options *o,lie_error *e){(void)r;(void)o;(void)e;return LIE_OK;}
lie_status lie_cuda_qwen4exp_runtime_sampling_mask(lie_cuda_qwen4exp_runtime *r,
    const lie_grammar_constraint_window *w,lie_error *e) {
    (void)e;assert(r&&w&&w->words==9&&w->rows&&w->constrained_rows&&w->bits&&w->indices);
    ++mask_calls;mask_rows=w->rows;mask_selected=w->constrained_rows;mask_index=w->indices[0];mask_first_word=w->bits[0];return LIE_OK;
}
lie_status lie_cuda_qwen4exp_runtime_sampling_begin(lie_cuda_qwen4exp_runtime *r,lie_error *e){(void)r;(void)e;return LIE_OK;}
lie_status lie_cuda_qwen4exp_runtime_sampling_advance(lie_cuda_qwen4exp_runtime *r,uint32_t *ready,int32_t *t,lie_error *e){(void)r;(void)e;*ready=1;*t=pick;return LIE_OK;}
int lie_cuda_qwen4exp_runtime_sampling_fd(const lie_cuda_qwen4exp_runtime *r,unsigned k){(void)r;(void)k;return -1;}
lie_status lie_cuda_qwen4exp_runtime_checkpoint_logits_read(lie_cuda_qwen4exp_runtime *r,float *x,size_t n,lie_error *e) {
    (void)e;assert(r&&n==config.vocabulary);for(size_t i=0;i<n;++i)x[i]=(float)(i%128+active_slot);return LIE_OK;
}
lie_status lie_cuda_qwen4exp_runtime_sampling_configure_slots(lie_cuda_qwen4exp_runtime *r,
    const lie_cuda_qwen4exp_sampling_slots_options *o,lie_error *e) {
    (void)e;assert(r&&o->profile_count==4u);return LIE_OK;
}
lie_status lie_cuda_qwen4exp_runtime_slot_recycle(lie_cuda_qwen4exp_runtime *r,uint32_t slot,lie_error *e) {
    (void)e;assert(r&&slot<4u);recycled|=1u<<slot;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_runtime_begin_decode_cohort(lie_cuda_qwen4exp_runtime *r,
    const lie_cuda_qwen4exp_runtime_cohort_item *items,uint32_t n,lie_error *e) {
    assert(r&&n>=2u&&n<=4u);joined_count=n;++joined_calls;
    if(cohort_start_status!=LIE_OK)
        return fail(e,cohort_start_status,"Synthetic cohort start failure");
    for(uint32_t i=0;i<n;++i)joined_slots[i]=items[i].slot;
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_runtime_cohort_sampling_begin(lie_cuda_qwen4exp_runtime *r,lie_error *e) {
    (void)e;assert(r&&joined_count>1);return LIE_OK;
}
lie_status lie_cuda_qwen4exp_runtime_cohort_sampling_advance(lie_cuda_qwen4exp_runtime *r,
    uint32_t *ready,uint32_t *slots,uint32_t capacity,int32_t *tokens,uint32_t token_capacity,
    uint32_t *count,lie_error *e) {
    (void)e;assert(r&&capacity>=joined_count&&token_capacity>=joined_count);
    for(uint32_t i=0;i<joined_count;++i){slots[i]=joined_slots[i];tokens[i]=pick+(int32_t)slots[i];}
    *count=joined_count;*ready=1;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_weights_profile_snapshot(const lie_cuda_qwen4exp_weights *w,
    lie_qwen4exp_dispatch_profile *p,lie_error *e) {
    (void)e;assert(w);if(fail_profile)return LIE_BACKEND_FAILED;
    *p=(lie_qwen4exp_dispatch_profile){.fp8_hits=31};return LIE_OK;
}
lie_status lie_cuda_qwen4exp_weights_snapshot(const lie_cuda_qwen4exp_weights *w,
    lie_cuda_qwen4exp_weights_state *p,lie_error *e) {
    (void)e;assert(w);*p=(lie_cuda_qwen4exp_weights_state){.resident_bytes=4096};return LIE_OK;
}
static void profile_check(lie_model *m,uint32_t live) {
    lie_error e={0};lie_cuda_qwen4exp_execution_profile p;
    const int before_calls=calls,before_discarded=discarded;
    assert(lie_cuda_qwen4exp_model_profile_snapshot(m,&p,&e)==LIE_OK);
    assert(p.dispatch.fp8_hits==31&&p.weights.resident_bytes==4096&&p.live_runtime==live);
    assert(p.graphs.replays[0]==(live?13u:0u)&&p.graphs.captures[1]==(live?2u:0u));
    assert(calls==before_calls&&discarded==before_discarded);
    lie_cuda_qwen4exp_execution_profile saved=p;fail_profile=1;
    assert(lie_cuda_qwen4exp_model_profile_snapshot(m,&p,&e)==LIE_BACKEND_FAILED);
    assert(!memcmp(&p,&saved,sizeof(p)));fail_profile=0;
    assert(lie_cuda_qwen4exp_model_profile_snapshot(m,NULL,&e)==LIE_INVALID);
}
static void *wrong_thread(void *q) {
    lie_decode_result out;lie_error e={0};assert(lie_sequence_decode(q,&out,&e)==LIE_WRONG_OWNER);
    lie_cuda_qwen4exp_execution_profile p={0},saved=p;
    assert(lie_cuda_qwen4exp_model_profile_snapshot(((lie_sequence *)q)->model,&p,&e)==LIE_WRONG_OWNER);
    assert(!memcmp(&p,&saved,sizeof(p)));return NULL;
}
#if LIE_SPARK_QSA_MULTISLOT_PREFILL
/* The runtime and transfer are separate fixtures. Use different head values
 * for each slot to catch captures that consult the last device head. */
static int slot_cookie[4];
static unsigned writes;
lie_status lie_qwen4exp_state_config(const lie_qwen4exp_gguf *m,lie_qwen_mlx_config *o,lie_error *e) {
    (void)e;assert(m);o->vocab=config.vocabulary;o->layers=1;return LIE_OK;
}
lie_status lie_cuda_qwen_checkpoint_extend(lie_state_layout *l,const lie_qwen_mlx_config *c,
                                            uint32_t bits,lie_error *e) {
    (void)e;assert(l&&c&&bits==8);return LIE_OK;
}
lie_status lie_cuda_qwen4exp_runtime_checkpoint_slot(lie_cuda_qwen4exp_runtime *r,uint32_t slot,
    uint32_t position,lie_cuda_qwen_state **state,lie_error *e) {
    (void)e;assert(r&&((slot==1&&position==2)||(slot==3&&!position)));
    *state=(void *)&slot_cookie[slot];return LIE_OK;
}
lie_status lie_cuda_qwen_checkpoint_read(lie_cuda_qwen_state *s,const lie_state_layout *l,
                                        void *payload,size_t bytes,lie_error *e) {
    (void)e;assert(s==(void *)&slot_cookie[1]&&l&&payload&&bytes);return LIE_OK;
}
lie_status lie_cuda_qwen_state_cache_ensure(lie_cuda_qwen_state *s,uint32_t n,lie_error *e) {
    (void)e;assert(s==(void *)&slot_cookie[3]&&n==2);return LIE_OK;
}
lie_status lie_cuda_qwen_checkpoint_write(lie_cuda_qwen_state *s,const lie_state_layout *l,
                                         const void *payload,size_t bytes,lie_error *e) {
    (void)e;assert(s==(void *)&slot_cookie[3]&&l&&payload&&bytes);++writes;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_runtime_checkpoint_slot_logits_write(lie_cuda_qwen4exp_runtime *r,
    uint32_t slot,uint32_t position,const float *head,size_t n,lie_error *e) {
    (void)e;assert(r&&slot==3&&position==2&&n==config.vocabulary&&writes==1);
    for(size_t i=0;i<n;++i)assert(head[i]==(float)(i%128+1));
    active_slot=1; /* Simulate restoring the slot-one values into slot three. */
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_runtime_checkpoint_state(lie_cuda_qwen4exp_runtime *r,
    lie_cuda_qwen_state **s,lie_error *e){(void)r;(void)s;(void)e;abort();}
lie_status lie_cuda_qwen4exp_runtime_checkpoint_logits_write(lie_cuda_qwen4exp_runtime *r,
    const float *x,size_t n,lie_error *e){(void)r;(void)x;(void)n;(void)e;abort();}
lie_status lie_cuda_qwen_checkpoint_read_q2_c1(lie_cuda_qwen_state *s,const lie_state_layout *l,
    void *p,size_t n,lie_error *e){(void)s;(void)l;(void)p;(void)n;(void)e;abort();}
const lie_qwen4exp_layer *lie_qwen4exp_gguf_layer(const lie_qwen4exp_gguf *m,uint32_t layer) {
    (void)m;(void)layer;abort();
}

static void check_checkpoint(lie_model *m,lie_sequence **peers,unsigned physical_width) {
    lie_sequence *dst=NULL;lie_state_layout l={0};lie_error e={0};
    const lie_qwen4exp_config original=config;
    assert(lie_sequence_create(m,&dst,&e)==LIE_OK&&dst->slot==3);
    m->state_domain=27;m->plan.resolved.kv_bits=8;
    writes=0;
    config.expert_width=config.down_logical_width=640;
    config.down_physical_width=641;
    assert(lie_sequence_state_describe(peers[1],NULL,&l,&e)==LIE_UNSUPPORTED);
    config.down_physical_width=physical_width;
    m->plan.resolved.kv_bits=16;
    assert(lie_sequence_state_describe(peers[1],NULL,&l,&e)==LIE_UNSUPPORTED);
    m->plan.resolved.kv_bits=8;m->plan.runtime.output_f32=1;
    assert(lie_sequence_state_describe(peers[1],NULL,&l,&e)==LIE_UNSUPPORTED);
    m->plan.runtime.output_f32=0;
    if(physical_width==640) {
        m->plan.resolved.fp8_prefill_budget=1;
        assert(lie_sequence_state_describe(peers[1],NULL,&l,&e)==LIE_UNSUPPORTED);
        m->plan.resolved.fp8_prefill_budget=0;
        config.down_logical_width=639;
        assert(lie_sequence_state_describe(peers[1],NULL,&l,&e)==LIE_UNSUPPORTED);
        config.down_logical_width=640;
        assert(setenv("LIE_DIAG_SPARK_Q4_DOWN_MMA","1",1)==0);
        assert(lie_sequence_state_describe(peers[1],NULL,&l,&e)==LIE_UNSUPPORTED);
        assert(unsetenv("LIE_DIAG_SPARK_Q4_DOWN_MMA")==0);
    }
    assert(active_slot==2&&lie_sequence_state_describe(peers[1],NULL,&l,&e)==LIE_OK);
    uint64_t n=0;assert(l.model_data[2]==4&&lie_state_validate(&l,&n));
    char *payload=calloc(1,n);assert(payload);
    assert(lie_sequence_state_read(peers[1],&l,payload,n,&e)==LIE_OK&&active_slot==2);
    l.model_data[2]=8;
    assert(lie_sequence_state_write(dst,&l,payload,n,&e)==LIE_INVALID);
    l.model_data[2]=4;
    dst->cache_scope[0]=1;
    assert(lie_sequence_state_write(dst,&l,payload,n,&e)==LIE_INVALID);
    dst->cache_scope[0]=0;
    float *head=(float *)(void *)(payload+state_part(&l,LIE_STATE_LOGITS)->offset);
    assert(head[0]==1.0f);
    head[0]=0.1f;
    assert(lie_sequence_state_write(dst,&l,payload,n,&e)==LIE_INVALID);
    head[0]=INFINITY;
    assert(lie_sequence_state_write(dst,&l,payload,n,&e)==LIE_INVALID);
    assert(!dst->started&&!writes&&!m->failed&&active_slot==2);
    head[0]=1.0f;
    assert(lie_sequence_state_write(dst,&l,payload,n,&e)==LIE_OK);
    assert(dst->ready&&writes==1&&dst->count==2&&dst->cached_token==251);
    assert(!memcmp(dst->prefix,peers[1]->prefix,2*sizeof(int32_t)));
    assert(!memcmp(dst->cached_logits,peers[1]->cached_logits,config.vocabulary*sizeof(float)));
    assert(lie_sequence_state_write(dst,&l,payload,n,&e)==LIE_INVALID);
    assert(lie_sequence_close(&dst,&e)==LIE_OK);
    free(payload);config=original;
}
#endif

int main(void) {
    char path[]="/tmp/lie-executor-fixture-XXXXXX";int fd=mkstemp(path);assert(fd>=0);close(fd);fixture(path);
    lie_model m={.owner=pthread_self(),.model=(void *)&config,.width=1};lie_error e={0};
    lie_sequence waiting={.model=&m,.runtime=(void *)&calls};
    const lie_cuda_qwen4exp_runtime_phase io_phases[]={
        LIE_QWEN4EXP_RUNTIME_PLE_ADMISSION,LIE_QWEN4EXP_RUNTIME_PLE_IO,
        LIE_QWEN4EXP_RUNTIME_COHORT_PLE_ADMISSION,LIE_QWEN4EXP_RUNTIME_COHORT_PLE_IO};
    for(unsigned i=0;i<4;++i){
        wait_phase=io_phases[i];wait_pending=1;waiting.ready=0;
        assert(drive(&waiting,&e)==LIE_OK&&waiting.ready);
        assert(wait_polls==i+1&&wait_sleeps==0);
    }
    wait_phase=LIE_QWEN4EXP_RUNTIME_COHORT_FORWARD;wait_pending=1;
    assert(drive(&waiting,&e)==LIE_OK&&wait_polls==4&&wait_sleeps==1);
    wait_phase=0;
    m.view.weights=(void *)&calls;profile_check(&m,0);
    m.plan.resolved.context=32;m.plan.resolved.chunk=4;
    assert(lie_gguf_open(path,&m.file,&e)==LIE_OK);
    check_variant_identity(&m);
#if LIE_SPARK_QSA_MULTISLOT_PREFILL
    check_multislot_identity(&m);
#endif
    assert(lie_qwen_gguf_tokenizer_create(m.file,1048576,&m.tokenizer,&e)==LIE_OK);
    lie_sequence *q=NULL;assert(lie_sequence_create(&m,&q,&e)==LIE_OK);running=q;
    lie_generation_options generation=q->generation;
    lie_penalty_options_init(&generation.penalties);
    generation.penalties.set=LIE_PENALTY_FIELDS;
    assert(lie_sequence_configure(q,&generation,&e)==LIE_OK);
    generation.penalties.repeat_penalty=1.1f;
    assert(lie_sequence_configure(q,&generation,&e)==LIE_UNSUPPORTED);
    generation.penalties.repeat_penalty=1.0f;
    assert(lie_sequence_configure(q,&generation,&e)==LIE_OK);
    int32_t ids[]={97,98,99,100,101};
    assert(lie_sequence_prefill(q,ids,5,&e)==LIE_INVALID&&calls==0);
    assert(lie_sequence_prefill(q,ids,2,&e)==LIE_OK&&calls==1);
    profile_check(&m,1);
    int32_t wrong[]={97,99,99};
    assert(lie_sequence_prefill(q,wrong,3,&e)==LIE_INVALID&&calls==1);
    assert(lie_sequence_prefill(q,ids,3,&e)==LIE_OK&&calls==2&&discarded==1);
    pthread_t thread;assert(!pthread_create(&thread,NULL,wrong_thread,q));assert(!pthread_join(thread,NULL));
    lie_decode_result out={0};assert(lie_sequence_decode(q,&out,&e)==LIE_OK&&out.emitted&&out.token==260&&out.position==4&&calls==2);
    assert(lie_sequence_force_next_token(q,97,&e)==LIE_OK);
    assert(lie_sequence_decode(q,&out,&e)==LIE_OK&&out.token==97&&out.position==5&&calls==3);
    pick=256;assert(lie_sequence_decode(q,&out,&e)==LIE_OK&&out.stop&&!out.emitted&&out.position==5);
    int32_t terminal=-1;assert(lie_sequence_terminal_token(q,&terminal,&e)==LIE_OK&&terminal==256);
    assert(lie_sequence_close(&q,&e)==LIE_OK&&!q&&!m.sequences[0]&&closed==1);
    assert(lie_sequence_create(&m,&q,&e)==LIE_OK);running=q;
    assert(lie_sequence_set_eos_policy(q,LIE_EOS_IGNORE,&e)==LIE_OK);
    assert(lie_sequence_prefill(q,ids,2,&e)==LIE_OK);
    assert(lie_sequence_decode(q,&out,&e)==LIE_OK&&out.emitted&&!out.stop&&out.token==256);
    assert(lie_sequence_close(&q,&e)==LIE_OK);
    assert(lie_sequence_create(&m,&q,&e)==LIE_OK);running=q;cancel_forward=1;
    assert(lie_sequence_prefill(q,ids,2,&e)==LIE_CANCELLED);
    out.token=-77;assert(lie_sequence_decode(q,&out,&e)==LIE_CANCELLED&&out.token==-77);
    assert(lie_sequence_close(&q,&e)==LIE_OK);cancel_forward=0;
    assert(lie_sequence_create(&m,&q,&e)==LIE_OK);running=q;fail_forward=1;
    assert(lie_sequence_prefill(q,ids,2,&e)==LIE_BACKEND_FAILED&&m.failed);
    assert(lie_sequence_decode(q,&out,&e)==LIE_BACKEND_FAILED);
    assert(lie_sequence_close(&q,&e)==LIE_OK);
    /* One shared runtime, reordered and unequal ready rows, independent
     * cancellation, transactional validation, then reuse of a retired slot. */
    m.failed=0;m.width=4;fail_forward=0;pick=250;const int before_closed=closed;
    lie_sequence *seq[3]={0};
    for(unsigned i=0;i<3;++i) {
        assert(lie_sequence_create(&m,&seq[i],&e)==LIE_OK&&seq[i]->slot==i);
        assert(lie_sequence_prefill(seq[i],ids,2,&e)==LIE_OK);
    }
    assert(seq[0]->runtime==seq[1]->runtime&&seq[1]->runtime==seq[2]->runtime);
#if LIE_SPARK_QSA_MULTISLOT_PREFILL
    check_checkpoint(&m,seq,768); /* Q2 */
    active_slot=2; /* Reset the simulated device head to the unrelated peer. */
    check_checkpoint(&m,seq,640); /* Q4 */
#endif
    profile_check(&m,1);
    lie_sequence *order[]={seq[2],seq[0],seq[1]};lie_decode_outcome results[3];
    const int before_calls=calls;
    assert(lie_sequences_decode(order,3,results,&e)==LIE_OK&&calls==before_calls&&!joined_calls);
    assert(results[0].result.token==252&&results[1].result.token==250&&results[2].result.token==251);
    assert(lie_sequences_decode(order,3,results,&e)==LIE_OK&&joined_calls==1&&joined_count==3);
    assert(joined_slots[0]==2&&joined_slots[1]==0&&joined_slots[2]==1);
    assert(results[0].result.position==4&&results[1].result.position==4);
    lie_sequence_cancel(seq[0]);
    assert(lie_sequences_decode(order,3,results,&e)==LIE_OK&&joined_calls==2&&joined_count==2);
    assert(results[1].status==LIE_CANCELLED&&!results[1].result.emitted&&seq[0]->count==4);
    assert(results[0].result.position==5&&results[2].result.position==5);
    float logits[263];size_t required=0;
    assert(lie_sequence_logits(seq[2],logits,263,&required,&e)==LIE_OK&&required==263&&logits[0]==2);
    assert(seq[2]->ready&&!seq[1]->ready);
    lie_sequence *mixed[]={seq[2],seq[1]};const int before_mixed=calls;
    assert(lie_sequences_decode(mixed,2,results,&e)==LIE_OK&&joined_calls==2&&calls==before_mixed+1);
    assert(results[0].result.position==6&&results[1].result.position==6);
    lie_sequence *duplicate[]={seq[1],seq[1]};results[0].result.token=-91;
    assert(lie_sequences_decode(duplicate,2,results,&e)==LIE_INVALID&&results[0].result.token==-91);
    assert(lie_sequence_close(&seq[0],&e)==LIE_OK&&(recycled&1u)&&closed==before_closed);
    assert(lie_sequence_create(&m,&seq[0],&e)==LIE_OK&&seq[0]->slot==0&&seq[0]->count==0);
    assert(lie_sequence_prefill(seq[0],ids,2,&e)==LIE_OK);
    for(unsigned i=0;i<3;++i)assert(lie_sequence_close(&seq[i],&e)==LIE_OK);
    assert(closed==before_closed+1&&!m.shared_runtime&&!m.sequences[0]&&!m.sequences[1]&&!m.sequences[2]);
    for(unsigned i=0;i<2;++i) {
        assert(lie_sequence_create(&m,&seq[i],&e)==LIE_OK);
        assert(lie_sequence_prefill(seq[i],ids,2,&e)==LIE_OK);
    }
    assert(lie_sequences_decode(seq,2,results,&e)==LIE_OK);
    cohort_start_status=LIE_INVALID;
    assert(lie_sequences_decode(seq,2,results,&e)==LIE_INVALID&&!m.failed);
    wait_phase=LIE_QWEN4EXP_RUNTIME_FAILED;
    assert(lie_sequences_decode(seq,2,results,&e)==LIE_BACKEND_FAILED&&m.failed);
    assert(!strcmp(e.message,"Synthetic cohort start failure"));
    const uint32_t recycled_before_failure=recycled;
    assert(lie_sequence_close(&seq[0],&e)==LIE_OK&&recycled==recycled_before_failure);
    assert(lie_sequence_close(&seq[1],&e)==LIE_OK&&!m.shared_runtime);
    cohort_start_status=LIE_OK;wait_phase=0;m.failed=0;
    /* Bind the real shared C grammar to simulated completed logits. No CPU
     * model forward or claim of GPU masking: verify calls, state and ownership. */
    m.width=1;m.grammar_host.limit=128u*MIB;pick='{';
    lie_generation_constraints constraint={.format=LIE_FORMAT_JSON_OBJECT};
    assert(lie_sequence_create(&m,&q,&e)==LIE_OK);
    assert(lie_sequence_constrain(q,&constraint,&e)==LIE_OK&&q->grammar&&m.grammar_vocabulary);
    assert(lie_sequence_constrain(q,&constraint,&e)==LIE_INVALID);
    assert(lie_sequence_set_eos_policy(q,LIE_EOS_IGNORE,&e)==LIE_INVALID);
    assert(lie_sequence_prefill(q,ids,2,&e)==LIE_OK);
    unsigned masks_before=mask_calls;
    assert(lie_sequence_decode(q,&out,&e)==LIE_OK&&out.token=='{'&&mask_calls==masks_before+1);
    assert(mask_rows==1&&mask_selected==1&&mask_index==0&&!(mask_first_word&1));
    assert(lie_sequence_force_next_token(q,'#',&e)==LIE_INVALID&&q->forced<0);
    pick='}';assert(lie_sequence_decode(q,&out,&e)==LIE_OK&&out.token=='}');
    pick=256;assert(lie_sequence_decode(q,&out,&e)==LIE_OK&&out.stop);
    assert(lie_sequence_close(&q,&e)==LIE_OK);
    m.width=4;lie_sequence *concurrent[2]={0};pick='{';
    for(unsigned i=0;i<2;++i) {
        assert(lie_sequence_create(&m,concurrent+i,&e)==LIE_OK);
        if(!i)assert(lie_sequence_constrain(concurrent[i],&constraint,&e)==LIE_OK);
        assert(lie_sequence_prefill(concurrent[i],ids,2,&e)==LIE_OK);
    }
    assert(lie_sequences_decode(concurrent,2,results,&e)==LIE_OK&&results[0].result.token=='{');
    pick='}';assert(lie_sequences_decode(concurrent,2,results,&e)==LIE_OK&&results[0].result.token=='}');
    assert(mask_rows==2&&mask_selected==1&&mask_index==0);
    for(unsigned i=0;i<2;++i)assert(lie_sequence_close(concurrent+i,&e)==LIE_OK);
    lie_vocabulary_release(m.grammar_vocabulary);grammar_release(&m.grammar_host,m.grammar_bits);
    assert(!m.grammar_host.used);
    lie_qwen_gguf_tokenizer_close(&m.tokenizer);lie_gguf_close(&m.file);assert(!unlink(path));
    return 0;
}
