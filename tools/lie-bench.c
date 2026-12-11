/* SPDX-License-Identifier: MIT */
/* Direct corpus walk and explicit diagnostics over completed executor calls. */
#include "lie/executor.h"
#ifdef LIE_BENCH_QWEN4EXP_CUDA
#include "lie/cuda_qwen4exp_executor.h"
#include "lie/cuda_qwen4exp_linear.h"
#include "lie/cuda_q8_0_mm.h"
#include "qwen4exp-profile.inc"
#endif
#include "lie/prefill.h"
#include "native/bench_native.h"
#include "lie/inference.h"
#include "lie/state.h"
#include "lie/text.h"
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <json-c/json.h>
#include <math.h>
#include <limits.h>
#include <openssl/evp.h>
#include <signal.h>
#include <spawn.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/wait.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAX_POINTS 512u
#define MAX_LEGACY_POINTS 32u
#define MAX_USERS 8u
#define MAX_CONTEXT 262144u
#define MAX_OUTPUT 4096u
#define PAD_BYTES (2u*1024u*1024u)
static volatile sig_atomic_t interrupted;
static void stop(int sig) {(void)sig;interrupted=1;}
static uint64_t clock_ns(clockid_t clock) {struct timespec t;if(clock_gettime(clock,&t))return 0;return (uint64_t)t.tv_sec*1000000000u+(uint64_t)t.tv_nsec;}
static uint64_t ns(void) {return clock_ns(CLOCK_MONOTONIC);}
static void num(json_object *j,const char *k,int64_t v) {json_object_object_add(j,k,json_object_new_int64(v));}
static void str(json_object *j,const char *k,const char *v) {json_object_object_add(j,k,json_object_new_string(v));}
static json_object *event(const char *kind) {json_object *j=json_object_new_object();str(j,"event",kind);return j;}
static bool emit(FILE *f,json_object *j) {bool ok=fputs(json_object_to_json_string_ext(j,JSON_C_TO_STRING_PLAIN),f)>=0&&fputc('\n',f)!=EOF&&fflush(f)==0;json_object_put(j);return ok;}
static bool hash(const void *p,size_t n,char out[65]) {unsigned char digest[32];unsigned count=0;if(!EVP_Digest(p,n,digest,&count,EVP_sha256(),NULL)||count!=32)return false;for(unsigned i=0;i<32;++i)snprintf(out+2*i,3,"%02x",digest[i]);return true;}
static json_object *ids_json(const int32_t *ids,size_t n) {json_object *a=json_object_new_array();for(size_t i=0;i<n;++i)json_object_array_add(a,json_object_new_int(ids[i]));return a;}
static bool integer(const char *s,unsigned maximum,unsigned *out) {char *end;errno=0;unsigned long n=strtoul(s,&end,10);if(errno||!*s||*end||*s=='-'||n>maximum)return false;*out=(unsigned)n;return true;}
static bool factor(const char *s,double *out) {
    double value=0.0,scale=1.0;bool digit=false,dot=false;
    for(const unsigned char *p=(const unsigned char *)s;*p;++p){
        if(*p=='.'&&!dot){dot=true;continue;}
        if(*p<'0'||*p>'9')return false;
        digit=true;unsigned d=*p-'0';
        if(dot){scale*=0.1;value+=(double)d*scale;}
        else value=value*10.0+(double)d;
        if(!isfinite(value)||value>(double)LIE_CONTEXT_LIMIT)return false;
    }
    if(!digit||value<1.0)return false;
    *out=value;return true;
}
static bool list(const char *s,unsigned maximum,unsigned *values,unsigned *count) {
    char *copy=strdup(s);if(!copy)return false;char *save=NULL;*count=0;bool ok=true;
    if(!*s||s[strlen(s)-1]==','||strstr(s,",,"))ok=false;
    for(char *part=ok?strtok_r(copy,",",&save):NULL;part;part=strtok_r(NULL,",",&save)){
        if(*count==MAX_POINTS||!integer(part,maximum,&values[*count])){ok=false;break;}
        for(unsigned i=0;i<*count;++i)if(values[i]==values[*count])ok=false;
        ++*count;
    }
    free(copy);return ok&&*count>0;
}
struct config {const char *model,*output,*csv,*suite,*graphs,*compare,*execution,*corpus,*restore;unsigned chunk,pp,tg,repetitions,warmups,depths[MAX_POINTS],depth_count,users[MAX_POINTS],user_count,sizes[MAX_POINTS],size_count,context,walk_context,ctx_start,ctx_max,step_incr,concurrency;double step_mul;lie_rope_profile rope;bool corpus_ids,sizes_given,walk_options,users_given,depths_given,warmups_given,geometry_given,context_given,old_geometry_given;};
static json_object *identity(const struct config *c) {
    json_object *j=event("identity");str(j,"schema","synapse-lie.bench.v1");str(j,"program","synapse-lie-bench");str(j,"build_id",LIE_BUILD_ID);
    str(j,"engine",lie_backend_name());str(j,"source_pin",lie_backend_source_pin());str(j,"ownership",lie_backend_ownership());
    str(j,"dense_sampling",lie_backend_dense_sampling());
    json_object_object_add(j,"synthetic",json_object_new_boolean(lie_backend_is_synthetic()));
    str(j,"suite",c->suite);str(j,"mode","ar");num(j,"pp_target",!strcmp(c->suite,"corpus-walk")?(c->step_mul==1.0?c->step_incr:0):c->pp);num(j,"output_limit",c->tg);num(j,"repetitions",c->repetitions);num(j,"warmups",c->warmups);
    str(j,"measurement_contract",!strcmp(c->suite,"corpus-walk")?"corpus-walk-v2":!strcmp(c->suite,"ds4-walk")?"ds4-walk-v1":!strcmp(c->suite,"fresh")?"full-prefill-v1":"legacy-incremental-v1");
    if(!strcmp(c->suite,"corpus-walk"))str(j,"eos_policy","ignore");
    str(j,"scope",!strcmp(c->suite,"fresh")?"full prompt from empty sequence; completed chunked prefill; no prefix cache":"simplified direct executor; physical-prefix reuse, not HTTP conversation/cache restore or independent kernels");
    num(j,"prefill_chunk",c->chunk);
    num(j,"prefill_capacity",c->chunk);
    str(j,"timing_clock","CLOCK_MONOTONIC");
    str(j,"wall_clock_scope","CLOCK_REALTIME for telemetry correlation only; durations use monotonic phase bounds");
    str(j,"unsupported","cold-file loading, allocation-exact HIP peak, MTP quality/FP64 oracle");
#ifdef LIE_BENCH_REFERENCE
    str(j,"execution","upstream-native-batch");
#else
    str(j,"execution",!strcmp(c->execution,"reactive")?"LIE-reactive-ready-batch":"LIE-serial-interleaved");
#endif
    return j;
}
#ifdef LIE_BENCH_REFERENCE
extern void lie_bench_reference_width(unsigned width);
#endif
static bool open_model(const struct config *c,unsigned context,unsigned users,lie_model **m,lie_model_info *info,FILE *f,lie_error *e) {
#ifdef LIE_BENCH_REFERENCE
    lie_bench_reference_width(users);
#else
    (void)users;
#endif
    lie_model_options o={LIE_EXECUTOR_ABI,sizeof(o),context,c->chunk,c->rope};uint64_t begin=ns();
#ifdef LIE_BENCH_REFERENCE
    if(lie_backend_open(c->model,&o,m,e)!=LIE_OK)return false;
#else
    lie_status opened=!strcmp(c->execution,"reactive")?lie_backend_open_batch(c->model,&o,users,m,e):lie_backend_open(c->model,&o,m,e);
    if(opened!=LIE_OK)return false;
#endif
    uint64_t elapsed=ns()-begin;
    if(lie_model_get_info(*m,info,e)!=LIE_OK||info->context_tokens!=context||!info->vocab_tokens||info->vocab_tokens>1048576)return false;
#ifdef LIE_BENCH_QWEN4EXP_CUDA
    lie_cuda_qwen4exp_admission_options policy;
    lie_cuda_qwen4exp_weights_sizes weight_sizes;
    if(lie_cuda_qwen4exp_model_policy_snapshot(*m,&policy,&weight_sizes,e)!=LIE_OK)return false;
#endif
    json_object *j=event("model_loaded");num(j,"context_capacity",context);num(j,"users",users);num(j,"model_load_ns",(int64_t)elapsed);
    num(j,"resident_bytes_estimate",(int64_t)info->weights_bytes);num(j,"session_bytes_estimate",(int64_t)info->session_bytes);
#ifdef LIE_BENCH_QWEN4EXP_CUDA
    json_object *p=json_object_new_object();
    str(p,"owner","shared-c17-model-admission");
    num(p,"kv_bits",policy.kv_bits);num(p,"prefill_chunk",policy.chunk);
    num(p,"expert_decode_grouped",policy.expert_decode_grouped);
    num(p,"shared_expert_fusion",policy.shared_expert_fusion);
    num(p,"gdn_projection_fusion",policy.gdn_projection_fusion);
    num(p,"qsa_projection_fusion",policy.qsa_projection_fusion);
    num(p,"packed_gate_up_prefill",policy.packed_gate_up_prefill);
    num(p,"packed_down_prefill",policy.packed_down_prefill);
    num(p,"packed_expert_decode",policy.packed_expert_decode);
    num(p,"packed_dense_decode",policy.packed_dense_decode);
    num(p,"packed_joint_decode",policy.packed_joint_decode);
    num(p,"shared_q8_vector_decode",lie_cuda_qwen4exp_shared_q8_vector_enabled());
    num(p,"hc_writeback_variant",lie_cuda_qwen4exp_hc_writeback_variant());
    num(p,"hc_q8_phase_mask",weight_sizes.hc_q8_phase_mask);
    num(p,"hc_q8_bytes",(int64_t)weight_sizes.hc_q8_bytes);
    num(p,"ds4_cublas_prefill",lie_cuda_qwen4exp_ds4_dense_prefill_enabled());
    num(p,"ds4_gdn_prefill",lie_cuda_gdn_ds4_prefill_enabled());
    num(p,"ds4_gdn_decode",lie_cuda_gdn_ds4_decode_enabled());
    num(p,"q8_paired_stage",lie_cuda_q8_0_paired_stage_enabled());
    num(p,"packed_joint_decode_bytes",(int64_t)weight_sizes.packed_joint_decode_bytes);
    num(p,"fp8_prefill_budget_bytes",(int64_t)policy.fp8_prefill_budget);
    num(p,"ple_read_ahead",policy.ple_read_ahead);num(p,"io_workers",policy.io_workers);
    json_object_object_add(j,"admitted_execution_policy",p);
#endif
    str(j,"loading_scope","model load in existing OS cache conditions; excludes HTTP readiness, not cold-file loading");return emit(f,j);
}
struct prompt {int32_t *ids;size_t n;};
static bool make_prompt(lie_model *m,unsigned target,unsigned capacity,struct prompt *p,lie_error *e) {
    static const char lead[]="The following independent project notes are reference material.\n";
    static const char tail[]="\nWrite a detailed analysis of the project notes, then a long fictional account of the teams solving their problems. Continue with substantial prose for at least 2000 words; do not give a short answer.";
    char *padding=malloc(PAD_BYTES+512),*content=malloc(PAD_BYTES+sizeof(lead)+sizeof(tail));if(!padding||!content){free(padding);free(content);return false;}
    size_t at=0;unsigned i=0;
    while(at<PAD_BYTES){int n=snprintf(padding+at,512,"In district %u, team %u reviews water, transit and energy plans. Their survey records %u observations, compares practical alternatives and schedules a public review. The report preserves budgets, reasons and unresolved questions.\n",i,1+i%17,13+i%97);if(n<0||n>=512){free(padding);free(content);return false;}at+=(size_t)n;++i;}
    p->ids=malloc((size_t)capacity*sizeof(*p->ids));if(!p->ids){free(padding);free(content);return false;}
    /* Small sessions render within upstream's 1-MiB minimum bound. Leave
     * framing space in calibration probes, not just in the accepted prompt. */
    unsigned lo=0,hi=capacity<=8192?PAD_BYTES/2:PAD_BYTES;lie_status status=LIE_OK;
    while(lo<hi){unsigned mid=lo+(hi-lo+1)/2;memcpy(content,lead,sizeof(lead)-1);memcpy(content+sizeof(lead)-1,padding,mid);memcpy(content+sizeof(lead)-1+mid,tail,sizeof(tail)-1);
        lie_chat_message msg={LIE_CHAT_USER,content,sizeof(lead)-1+mid+sizeof(tail)-1};status=lie_model_chat_tokens(m,&msg,1,p->ids,capacity,&p->n,e);
        if(status!=LIE_OK&&status!=LIE_BUFFER_SMALL)break;
        if(p->n>target)hi=mid-1;else lo=mid;
    }
    memcpy(content,lead,sizeof(lead)-1);memcpy(content+sizeof(lead)-1,padding,lo);memcpy(content+sizeof(lead)-1+lo,tail,sizeof(tail)-1);
    lie_chat_message msg={LIE_CHAT_USER,content,sizeof(lead)-1+lo+sizeof(tail)-1};
    if(status==LIE_OK||status==LIE_BUFFER_SMALL)status=lie_model_chat_tokens(m,&msg,1,p->ids,capacity,&p->n,e);
    free(padding);free(content);return status==LIE_OK&&p->n<=target&&target-p->n<=32;
}
static bool prefill(lie_sequence *s,const struct prompt *p,size_t from,size_t end,unsigned chunk,lie_error *e) {
    while(from<end){from=end-from>chunk?from+chunk:end;if(interrupted||lie_sequence_prefill(s,p->ids,from,e)!=LIE_OK)return false;}return true;
}
static bool frontier(lie_sequence *s,float *out,unsigned vocab,char digest[65],lie_error *e) {
    size_t n=0;if(lie_sequence_logits(s,out,vocab,&n,e)!=LIE_OK||n!=vocab)return false;
    for(size_t i=0;i<n;++i)if(!isfinite(out[i])){snprintf(e->message,sizeof(e->message),"nonfinite frontier");return false;}
    return hash(out,n*sizeof(*out),digest);
}
#ifndef LIE_BENCH_REFERENCE
struct dispatch_counts {unsigned single,batches,rows;};
static bool reactive_step(lie_sequence **seq,lie_flow **flows,unsigned users,unsigned vocab,unsigned context,
                          size_t prompt,const unsigned *counts,const unsigned *stopped,
                          lie_decode_result *results,struct dispatch_counts *stats,lie_error *e) {
    lie_inference_row rows[MAX_USERS]={0};unsigned map[MAX_USERS],n=0;
    for(unsigned i=0;i<users;++i)if(!stopped[i]){map[n]=i;rows[n++]=(lie_inference_row){.sequence=seq[i],.flow=flows[i],.position=(uint32_t)prompt+counts[i],.context=context,.vocab=vocab};}
    if(!n)return true;
    lie_inference_batch batch={0};lie_status rc=lie_inference_prepare(rows,n,users,&batch,e);
    if(rc==LIE_OK){if(batch.selected!=n)rc=LIE_INVALID;
        else {rc=lie_inference_run(&batch,e);if(n>1){++stats->batches;stats->rows+=n;}else ++stats->single;}}
    for(unsigned k=0;k<n;++k){lie_inference_row *row=&rows[k];unsigned i=map[k];
        if(!row->reserved)continue;
        if(rc!=LIE_OK||row->outcome.status!=LIE_OK){(void)lie_flow_abort(flows[i],row->reservation.ticket,1);rc=LIE_BACKEND_FAILED;continue;}
        results[i]=row->outcome.result;
        lie_flow_status f=lie_flow_commit(flows[i],row->reservation.ticket,0,results[i].emitted,results[i].stop);
        if(f!=LIE_FLOW_OK){(void)lie_flow_abort(flows[i],row->reservation.ticket,1);rc=LIE_BACKEND_FAILED;continue;}
        lie_flow_event event;
        if(lie_flow_next(flows[i],&event)!=LIE_FLOW_OK){rc=LIE_BACKEND_FAILED;continue;}
        if(event.end==LIE_FLOW_ACTIVE){
            if(lie_flow_release(flows[i],event.ticket)!=LIE_FLOW_OK)rc=LIE_BACKEND_FAILED;
            if(!results[i].stop&&lie_flow_request(flows[i],1)!=LIE_FLOW_OK)rc=LIE_BACKEND_FAILED;
        }
    }
    return rc==LIE_OK;
}
#endif
struct witness {char pp[65],tg[65];int32_t *ids;unsigned count,stop;bool set;};
/* Captured before TG; restored outside both timed intervals. C>1 keeps
 * independent pristine sequences and may share one immutable checkpoint. */
struct walk_checkpoint {lie_sequence *sequence[MAX_USERS];lie_state *state;bool capture;};
static bool sample(lie_model *m,const struct prompt *p,unsigned depth,unsigned users,unsigned point,unsigned rep,bool warmup,const struct config *c,unsigned vocab,struct witness *w,struct walk_checkpoint *walk,FILE *f,lie_error *e) {
    e->message[0]=0;
    const char *phase="setup";
    lie_sequence *seq[MAX_USERS]={0};unsigned handles=users;
#ifndef LIE_BENCH_REFERENCE
    lie_flow *flows[MAX_USERS]={0};struct dispatch_counts stats={0};
    bool reactive=!strcmp(c->execution,"reactive");
#endif
#ifdef LIE_BENCH_REFERENCE
    handles=1;
#endif
    int32_t *output=calloc((size_t)users*c->tg,sizeof(*output));float *logits=malloc((size_t)vocab*sizeof(*logits));
    unsigned counts[MAX_USERS]={0},stopped[MAX_USERS]={0};char pp_hash[65],tg_hash[65];bool ok=false;
    if(!output||!logits)goto done;
    uint64_t sample_begin=ns(),wall_begin=clock_ns(CLOCK_REALTIME);
    if(!sample_begin||!wall_begin){snprintf(e->message,sizeof(e->message),"benchmark clock unavailable");goto done;}
    json_object *begin=event("sample_begin");num(begin,"point",point);num(begin,"rep",rep);num(begin,"depth",depth);num(begin,"users",users);num(begin,"warmup",warmup);
    num(begin,"monotonic_ns",(int64_t)sample_begin);num(begin,"wall_time_ns",(int64_t)wall_begin);if(!emit(f,begin))goto done;
    if(walk){for(unsigned i=0;i<handles;++i){seq[i]=walk->sequence[i];walk->sequence[i]=NULL;if(!seq[i])goto done;}}
    else for(unsigned i=0;i<handles;++i)if(lie_sequence_create(m,&seq[i],e)!=LIE_OK||!prefill(seq[i],p,0,depth,c->chunk,e))goto done;
    phase="prefill";
    uint64_t pp_begin=ns();
    for(unsigned i=0;i<handles;++i)if(!prefill(seq[i],p,depth,p->n,c->chunk,e))goto done;
    uint64_t pp_end=ns();
    if(!pp_begin||pp_end<=pp_begin){snprintf(e->message,sizeof(e->message),"invalid prefill clock interval");goto done;}
    uint64_t pp_ns=pp_end-pp_begin;
    phase="prefill frontier";
    if(!frontier(seq[0],logits,vocab,pp_hash,e))goto done;
    for(unsigned i=1;i<handles;++i){char peer[65];
        if(!frontier(seq[i],logits,vocab,peer,e)||strcmp(peer,pp_hash)){
            snprintf(e->message,sizeof(e->message),"prefill peer frontier differs");goto done;}}
    uint64_t capture_begin=0,capture_end=0,capture_bytes=0;
    const char *capture_method="none";
    if(walk&&walk->capture){
        capture_method="replay";
#ifndef LIE_BENCH_REFERENCE
        if(strcmp(c->restore,"replay")&&lie_backend_prefix_state_supported()){
            lie_state_layout layout;uint64_t retained=0;
            capture_begin=ns();
            lie_status status=lie_state_plan(seq[0],&layout,&retained,e);
            if(status==LIE_OK&&retained<=UINT64_C(1073741824))
                status=lie_state_capture(seq[0],&layout,UINT64_C(1073741824),&walk->state,e);
            if(status!=LIE_OK&&status!=LIE_UNSUPPORTED&&status!=LIE_RESOURCE_LIMIT)goto done;
            if(walk->state){capture_bytes=lie_state_bytes(walk->state);capture_method="snapshot";}
            capture_end=ns();if(!capture_begin||capture_end<=capture_begin)goto done;
        }
#endif
    }
#ifndef LIE_BENCH_REFERENCE
    if(reactive)for(unsigned i=0;i<users;++i){lie_flow_options o={1,1,4096};if(lie_flow_create(&o,&flows[i])!=LIE_FLOW_OK||lie_flow_request(flows[i],1)!=LIE_FLOW_OK)goto done;}
#endif
    phase="decode";
    uint64_t tg_begin=ns();
    for(unsigned step=0;step<c->tg;++step){bool active=false;
        lie_decode_result decoded[MAX_USERS]={0};
#ifndef LIE_BENCH_REFERENCE
        if(reactive&&(interrupted||!reactive_step(seq,flows,users,vocab,c->context,p->n,counts,stopped,decoded,&stats,e)))goto done;
#endif
        for(unsigned i=0;i<handles;++i){if(stopped[i])continue;active=true;lie_decode_result d={0};
            lie_status rc=LIE_OK;
#ifndef LIE_BENCH_REFERENCE
            if(reactive)d=decoded[i];else
#else
            (void)decoded;
#endif
            rc=lie_sequence_decode(seq[i],&d,e);
            if(interrupted||rc!=LIE_OK||d.emitted>1||d.stop>1||(!d.emitted&&!d.stop)||d.position!=p->n+counts[i]+d.emitted||(d.emitted&&(d.token<0||(unsigned)d.token>=vocab)))goto done;
            if(d.emitted)output[(size_t)i*c->tg+counts[i]++]=d.token;
            stopped[i]=d.stop;
        }if(!active)break;
    }
    uint64_t tg_end=ns();
    if(!tg_begin||tg_end<=tg_begin){snprintf(e->message,sizeof(e->message),"invalid decode clock interval");goto done;}
    uint64_t tg_ns=tg_end-tg_begin;
#ifdef LIE_BENCH_QWEN4EXP_CUDA
    /* Take counters before the untimed final-frontier forward. */
    lie_cuda_qwen4exp_execution_profile execution_profile;
    if(lie_cuda_qwen4exp_model_profile_snapshot(m,&execution_profile,e)!=LIE_OK)goto done;
#endif
    if(!strcmp(c->suite,"corpus-walk"))for(unsigned i=0;i<users;++i){
        if(counts[i]!=c->tg||stopped[i]){
            snprintf(e->message,sizeof(e->message),"corpus-walk-v2 requires the full decode budget without an EOS stop");
            goto done;
        }
    }
    phase="decode frontier";
    if(!frontier(seq[0],logits,vocab,tg_hash,e))goto done;
    for(unsigned i=1;i<handles;++i){char other[65];if(counts[i]!=counts[0]||stopped[i]!=stopped[0]||memcmp(output+(size_t)i*c->tg,output,counts[0]*sizeof(*output))||!frontier(seq[i],logits,vocab,other,e)||strcmp(other,tg_hash)){snprintf(e->message,sizeof(e->message),"identical-input peer mismatch");goto done;}}
    if(w->set){if(strcmp(w->pp,pp_hash)||strcmp(w->tg,tg_hash)||w->count!=counts[0]||w->stop!=stopped[0]||memcmp(w->ids,output,counts[0]*sizeof(*output))){snprintf(e->message,sizeof(e->message),"repeatability mismatch");goto done;}}
    else {strcpy(w->pp,pp_hash);strcpy(w->tg,tg_hash);w->count=counts[0];w->stop=stopped[0];memcpy(w->ids,output,counts[0]*sizeof(*output));w->set=true;}
    json_object *j=event("sample");num(j,"point",point);num(j,"rep",rep);num(j,"warmup",warmup);num(j,"depth",depth);num(j,"users",users);
    num(j,"prompt_tokens",(int64_t)p->n);num(j,"cache_tokens",depth);num(j,"prefill_tokens_per_user",(int64_t)p->n-depth);num(j,"output_tokens_per_user",counts[0]);num(j,"output_tokens",counts[0]*users);
    num(j,"prefill_ns",(int64_t)pp_ns);num(j,"decode_ns",(int64_t)tg_ns);num(j,"stop",stopped[0]);num(j,"finite_frontiers",1);num(j,"identical_input_peers_verified",1);
    num(j,"sample_begin_monotonic_ns",(int64_t)sample_begin);num(j,"sample_begin_wall_time_ns",(int64_t)wall_begin);
    num(j,"prefill_begin_monotonic_ns",(int64_t)pp_begin);num(j,"prefill_end_monotonic_ns",(int64_t)pp_end);
    num(j,"decode_begin_monotonic_ns",(int64_t)tg_begin);num(j,"decode_end_monotonic_ns",(int64_t)tg_end);
    str(j,"prefill_logits_sha256",pp_hash);str(j,"decode_logits_sha256",tg_hash);json_object_object_add(j,"output_ids",ids_json(output,counts[0]));
    json_object_object_add(j,"prefill_tps",json_object_new_double((double)(p->n-depth)*users*1e9/(double)pp_ns));json_object_object_add(j,"decode_tps",json_object_new_double((double)counts[0]*users*1e9/(double)tg_ns));
#ifndef LIE_BENCH_REFERENCE
    if(reactive){num(j,"decode_single_calls",stats.single);num(j,"decode_batches",stats.batches);num(j,"decode_batch_rows",stats.rows);}
#endif
    if(walk){str(j,"checkpoint_method",capture_method);num(j,"checkpoint_begin_monotonic_ns",capture_begin);num(j,"checkpoint_end_monotonic_ns",capture_end);num(j,"checkpoint_ns",capture_end-capture_begin);num(j,"checkpoint_bytes",capture_bytes);}
    num(j,"full_output_budget",counts[0]==c->tg);ok=emit(f,j);
#ifdef LIE_BENCH_QWEN4EXP_CUDA
    if(ok) {
        fprintf(f,"{\"event\":\"execution_profile\",\"point\":%u,\"rep\":%u,"
            "\"warmup\":%u,\"live_runtime\":%u,"
            "\"dispatch_scope\":\"model-lifetime-through-decode-end\","
            "\"graph_scope\":\"live-runtime-through-decode-end\"",
            point,rep,(unsigned)warmup,execution_profile.live_runtime);
        ok=qwen4exp_profile_write(f,&execution_profile.dispatch,
            &execution_profile.weights,&execution_profile.graphs)==LIE_OK;
        if(fputs("}\n",f)==EOF||fflush(f))ok=false;
    }
#endif
    fprintf(stderr,"point=%u depth=%u users=%u warmup=%u output=%u completed\n",point,depth,users,warmup,counts[0]);
done:
    if(!ok && !e->message[0])snprintf(e->message,sizeof(e->message),"%s failed",phase);
#ifndef LIE_BENCH_REFERENCE
    for(unsigned i=0;i<users;++i)if(flows[i]){(void)lie_flow_cancel(flows[i]);if(lie_flow_destroy(&flows[i])!=LIE_FLOW_OK)ok=false;}
#endif
    for(unsigned i=0;i<handles;++i)if(seq[i]){
        lie_error close_error={{0}};
        if(lie_sequence_close(&seq[i],&close_error)!=LIE_OK){
            if(ok || !e->message[0])*e=close_error;
            ok=false;
        }
    }
    free(output);free(logits);return ok;
}
static json_object *terminal_event(int code,const lie_error *error){
    json_object *end=event(code?"failed":"complete");
    num(end,"exit_code",code);
    if(code&&interrupted) {
        str(end,"error","Benchmark interrupted");
        if(error->message[0])str(end,"last_error",error->message);
    } else if(code) {
        str(end,"error",error->message);
    }
    return end;
}
#include "walk-bench.inc"
#ifndef LIE_BENCH_REFERENCE
#include "score-bench.inc"
#endif
int main(int argc,char **argv) {
#ifndef LIE_BENCH_REFERENCE
    for(int i=1;i+1<argc;++i)if(!strcmp(argv[i],"--suite")&&!strcmp(argv[i+1],"score"))return score_main(argc,argv);
    extern int lie_core_bench_main(int,char **);
    extern int lie_state_bench_main(int,char **);
    for(int i=1;i+1<argc;++i)if(!strcmp(argv[i],"--suite")&&
        (!strcmp(argv[i+1],"core")||!strcmp(argv[i+1],"corpus-walk-core")))
        return lie_core_bench_main(argc,argv);
    for(int i=1;i+1<argc;++i)if(!strcmp(argv[i],"--suite")&&!strcmp(argv[i+1],"state"))return lie_state_bench_main(argc,argv);
#endif
    for(int i=1;i+1<argc;++i)if(!strcmp(argv[i],"--suite")){
        if(!strcmp(argv[i+1],"http"))return nb_http_main(argc,argv);
        if(!strcmp(argv[i+1],"http-multi")){fputs("warning: http-multi is a legacy diagnostic\n",stderr);return nb_http_multi_main(argc,argv);}
        if(!strcmp(argv[i+1],"http-curve")){fputs("warning: http-curve is a legacy diagnostic\n",stderr);return nb_http_curve_main(argc,argv);}
        if(!strcmp(argv[i+1],"http-ssd")||!strcmp(argv[i+1],"http-kv-disk"))return nb_ssd_main(argc,argv);
        if(!strcmp(argv[i+1],"report"))return nb_report_main(argc,argv);
    }
    _Static_assert(sizeof(float)==4&&FLT_RADIX==2&&FLT_MANT_DIG==24,"float32 required");
    struct config c={.chunk=LIE_PREFILL_DEFAULT_CHUNK,.suite="corpus-walk",.execution="reactive",.pp=2048,.tg=128,.repetitions=1,.warmups=1,.ctx_start=2048,.ctx_max=131072,.step_incr=2048,.step_mul=1.0,.concurrency=1,.depths={0,4096,8192,12288,16384,32768,65536,131072},.depth_count=8,.users={1,2,4,6,8},.user_count=5,.sizes={1500,8000,8192,32768,131072,258794},.size_count=6};
#ifdef LIE_BENCH_REFERENCE
    c.suite="ds4-walk";
#endif
    char derived_output[4096];
    c.restore="auto";c.walk_context=MAX_CONTEXT;
    for(int i=1;i<argc;++i){
        if(!strcmp(argv[i],"--help")||!strcmp(argv[i],"-h")) {
#ifdef LIE_BENCH_REFERENCE
            puts("Usage: synapse-lie-bench-gufo-reference -m FIRST-SHARD --prompt-file UTF8-FILE\n"
                 "  --output NEW-JSONL [--pp 2048] [--sizes PP,2PP,...] [--tg 128]\n"
                 "  [--ctx-alloc 262144] [--prefill-chunk 2048] [--restore auto|replay]\n"
                 "  [--warmups 0] [--repetitions 1] [--graphs DIRECTORY]\n"
                 "Default ds4-walk-v1: C1, natural EOS, raw UTF-8 without chat framing.\n"
                 "corpus-walk-v2 is not implemented in this Gufo reference.\n"
                 "Its v1 evidence cannot be used as a matched v2 comparison.\n"
                 "Legacy diagnostics remain explicit --suite choices.\n"
                 "--build-info opens no model. GPU runs require coordinated leases; fixtures are NOT-INFERENCE.");
#else
            puts("Usage: synapse-lie-bench -m FIRST-SHARD --prompt-file UTF8-FILE\n"
                 "  [--csv NEW-CSV] [--output NEW-JSONL] (at least one required)\n"
                 "  [--ctx-start 2048] [--ctx-max 131072] [--step-incr 2048] [--step-mul F]\n"
                 "  [--gen-tokens 128] [--concurrency 1..8] [--ctx-alloc TOKENS]\n"
                 "  [--prefill-chunk 2048] [--warmups 0] [--repetitions 1]\n"
                 "  [--graphs DIRECTORY] [--compare REFERENCE-JSONL]\n"
                 "Default corpus-walk: serial prefill, reactive batched decode. Raw UTF-8, no chat template.\n"
                 "Diagnostic --prompt-ids FILE accepts whitespace-separated original token IDs.\n"
                 "Without --output, --csv NEW-CSV preserves raw evidence as NEW-CSV.jsonl.\n"
                 "Advanced: --restore auto|replay, --rope-scaling native|yarn2|yarn4.\n"
                 "Legacy ds4-walk (C1, natural EOS) and other diagnostics remain explicit --suite choices.\n"
                 "Use --suite core|state|score|http|report --help for their separate controls.\n"
                 "--build-info opens no model. GPU runs require coordinated leases; fixtures are NOT-INFERENCE.");
#endif
            return 0;
        }
        if(!strcmp(argv[i],"--build-info"))return emit(stdout,identity(&c))?0:1;
        if(i+1==argc)goto usage;
        const char *key=argv[i],*value=argv[++i];
        if(!strcmp(key,"--model")||!strcmp(key,"-m"))c.model=value;else if(!strcmp(key,"--output"))c.output=value;else if(!strcmp(key,"--suite"))c.suite=value;
        else if(!strcmp(key,"--corpus")||!strcmp(key,"--prompt-file")||!strcmp(key,"--prompt-ids")){if(c.corpus)goto usage;c.corpus=value;c.corpus_ids=!strcmp(key,"--prompt-ids");c.walk_options=true;}
        else if(!strcmp(key,"--ctx-start")){if(!integer(value,LIE_CONTEXT_LIMIT,&c.ctx_start)||!c.ctx_start)goto usage;c.geometry_given=true;}
        else if(!strcmp(key,"--ctx-max")){if(!integer(value,LIE_CONTEXT_LIMIT,&c.ctx_max)||!c.ctx_max)goto usage;c.geometry_given=true;}
        else if(!strcmp(key,"--step-incr")){if(!integer(value,LIE_CONTEXT_LIMIT,&c.step_incr))goto usage;c.geometry_given=true;}
        else if(!strcmp(key,"--step-mul")){if(!factor(value,&c.step_mul))goto usage;c.geometry_given=true;}
        else if(!strcmp(key,"--gen-tokens")){if(!integer(value,MAX_OUTPUT,&c.tg)||!c.tg)goto usage;c.geometry_given=true;}
        else if(!strcmp(key,"--concurrency")){if(!integer(value,MAX_USERS,&c.concurrency)||!c.concurrency)goto usage;c.geometry_given=true;}
        else if(!strcmp(key,"--restore")){c.restore=value;c.walk_options=true;}
        else if(!strcmp(key,"--context")||!strcmp(key,"--ctx-alloc")){if(!integer(value,LIE_CONTEXT_LIMIT,&c.walk_context)||c.walk_context<128)goto usage;c.walk_options=true;c.context_given=true;}
        else if(!strcmp(key,"--rope-scaling")){if(!lie_rope_profile_parse(value,&c.rope))goto usage;c.walk_options=true;}
        else if(!strcmp(key,"--graphs"))c.graphs=value;else if(!strcmp(key,"--csv"))c.csv=value;else if(!strcmp(key,"--compare"))c.compare=value;
        else if(!strcmp(key,"--execution")){
#ifdef LIE_BENCH_REFERENCE
            goto usage;
#else
            c.execution=value;
#endif
        }
        else if(!strcmp(key,"--depths")){if(!list(value,131072,c.depths,&c.depth_count))goto usage;c.depths_given=true;}
        else if(!strcmp(key,"--sizes")){if(!list(value,LIE_CONTEXT_LIMIT,c.sizes,&c.size_count))goto usage;for(unsigned k=0;k<c.size_count;++k)if(c.sizes[k]<128)goto usage;c.sizes_given=true;c.old_geometry_given=true;}
        else if(!strcmp(key,"--users")){if(!list(value,MAX_USERS,c.users,&c.user_count))goto usage;for(unsigned k=0;k<c.user_count;++k)if(!c.users[k])goto usage;c.users_given=true;}
        else if(!strcmp(key,"--prefill-chunk")||!strcmp(key,"--chunk")){if(!integer(value,LIE_PREFILL_MAX_CHUNK,&c.chunk)||!c.chunk)goto usage;}
        else if(!strcmp(key,"--pp")){if(!integer(value,8192,&c.pp)||!c.pp)goto usage;c.old_geometry_given=true;}
        else if(!strcmp(key,"--tg")){if(!integer(value,MAX_OUTPUT,&c.tg)||!c.tg)goto usage;c.old_geometry_given=true;}
        else if(!strcmp(key,"--warmups")){if(!integer(value,10,&c.warmups))goto usage;c.warmups_given=true;}
        else if(!strcmp(key,"--repetitions")){if(!integer(value,100,&c.repetitions)||!c.repetitions)goto usage;}
        else goto usage;
    }
    bool iswalk=!strcmp(c.suite,"ds4-walk")||!strcmp(c.suite,"corpus-walk");
    if(!c.output&&c.csv&&!strcmp(c.suite,"corpus-walk")){
        if(snprintf(derived_output,sizeof(derived_output),"%s.jsonl",c.csv)>=(int)sizeof(derived_output))goto usage;
        c.output=derived_output;
    }
    if((strcmp(c.execution,"reactive")&&strcmp(c.execution,"serial"))||!c.model||!*c.model||!c.output||!*c.output||(c.csv&&(!*c.csv||strcmp(c.suite,"corpus-walk")||!strcmp(c.csv,c.output)))||(c.compare&&!c.graphs&&!c.csv)||(strcmp(c.suite,"single")&&strcmp(c.suite,"multi")&&strcmp(c.suite,"loading")&&strcmp(c.suite,"memory")&&strcmp(c.suite,"fresh")&&!iswalk)||(!iswalk&&(c.walk_options||c.geometry_given))||(!strcmp(c.suite,"ds4-walk")&&c.geometry_given)||(!strcmp(c.suite,"corpus-walk")&&(strcmp(c.execution,"reactive")||c.old_geometry_given)))goto usage;
    if(!iswalk&&(c.size_count>MAX_LEGACY_POINTS||c.depth_count>MAX_LEGACY_POINTS||c.user_count>MAX_LEGACY_POINTS))goto usage;
    if(!strcmp(c.suite,"fresh"))for(unsigned k=0;k<c.size_count;++k)if((uint64_t)c.sizes[k]+c.tg>MAX_CONTEXT)goto usage;
    struct sigaction sa={0};sa.sa_handler=stop;sigemptyset(&sa.sa_mask);if(sigaction(SIGINT,&sa,NULL)||sigaction(SIGTERM,&sa,NULL))return 1;
    if(iswalk){
#ifndef LIE_BENCH_REFERENCE
        if(!strcmp(c.suite,"ds4-walk"))fputs("warning: ds4-walk is deprecated; use the default corpus-walk\n",stderr);
#endif
        return walk_main(&c);
    }
    if(!strcmp(c.suite,"fresh"))fputs("warning: fresh is a legacy diagnostic\n",stderr);
    int fd=open(c.output,O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600);if(fd<0){perror("exclusive output");return 1;}FILE *f=fdopen(fd,"w");if(!f){close(fd);return 1;}
    lie_model *m=NULL;lie_model_info info={0};lie_error e={{0}};int code=1;
    if(!emit(f,identity(&c)))goto done;
    unsigned points=!strcmp(c.suite,"fresh")?c.size_count:!strcmp(c.suite,"multi")?c.user_count:!strcmp(c.suite,"memory")?2:!strcmp(c.suite,"loading")?1:c.depth_count;
    for(unsigned point=0;point<points;++point){unsigned depth=!strcmp(c.suite,"single")?c.depths[point]:!strcmp(c.suite,"memory")&&point?16384:0;
        unsigned pp=!strcmp(c.suite,"fresh")?c.sizes[point]:!strcmp(c.suite,"memory")&&point?4096:c.pp;unsigned users=!strcmp(c.suite,"multi")?c.users[point]:1;
        unsigned context=!strcmp(c.suite,"fresh")?MAX_CONTEXT:!strcmp(c.suite,"multi")?4096:!strcmp(c.suite,"loading")?262144:!strcmp(c.suite,"memory")?133121:133760;
        c.context=context;
        if((uint64_t)depth+pp+c.tg>context){snprintf(e.message,sizeof(e.message),"workload exceeds context capacity");goto done;}
        if(!m&&!open_model(&c,context,users,&m,&info,f,&e))goto done;
        if(strcmp(c.suite,"loading")){
            struct prompt p={0};struct witness w={.ids=calloc(c.tg,sizeof(int32_t))};bool ok=w.ids&&make_prompt(m,depth+pp,context,&p,&e)&&p.n>depth;
            if(ok){char digest[65];ok=hash(p.ids,p.n*sizeof(*p.ids),digest);json_object *j=event("input");num(j,"point",point);num(j,"depth",depth);num(j,"users",users);num(j,"target_prompt_tokens",depth+pp);num(j,"context_capacity",context);num(j,"prompt_tokens",(int64_t)p.n);str(j,"physical_ids_sha256",digest);json_object_object_add(j,"physical_ids",ids_json(p.ids,p.n));ok=ok&&emit(f,j);}
            for(unsigned rep=0;ok&&rep<c.warmups+c.repetitions;++rep)ok=sample(m,&p,depth,users,point,rep,rep<c.warmups,&c,info.vocab_tokens,&w,NULL,f,&e);
            free(p.ids);free(w.ids);if(!ok)goto done;
        }
        if(strcmp(c.suite,"single")&&strcmp(c.suite,"fresh")&&lie_model_close(&m,&e)!=LIE_OK)goto done;
        if(interrupted)goto done;
    }
    code=0;
done:
    if(m&&lie_model_close(&m,&e)!=LIE_OK)code=1;
    json_object *end=terminal_event(code,&e);
    bool written=emit(f,end);if(fclose(f)||!written)code=1;
    if(!code&&c.graphs)code=lie_bench_graphs(c.output,c.graphs,c.compare);
    return code;
usage:
    fputs("Invalid arguments; use --help\n",stderr);return 2;
}
