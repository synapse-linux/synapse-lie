/* SPDX-License-Identifier: MIT */
/* Direct client of the production C core. Reports client and executor scopes. */
#include "lie/core.h"
#include "lie/core_checkpoint.h"
#include "lie/core_sampling_observer.h"
#include "lie/chat.h"
#include "lie/choices.h"
#include "lie/cli_options.h"
#include "lie/reasoning.h"
#include "lie/events.h"
#include "lie/model_config.h"
#include "lie/worker.h"
#include "bench_native.h"
#include "lie/text.h"
#include "../src/output_json.h"
#include "../src/scheduler_policy.h"
#include "../src/kernel_plan_json.h"
#include "../src/expert_stream_json.h"
#include <errno.h>
#include <fcntl.h>
#include <json-c/json.h>
#include <limits.h>
#include <math.h>
#include <openssl/evp.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
int lie_bench_graphs(const char *,const char *,const char *);
static volatile sig_atomic_t interrupted;
static void stop_signal(int signo) { (void)signo;interrupted=1; }
static uint64_t now(void) {
    struct timespec t;if(clock_gettime(CLOCK_MONOTONIC,&t)||t.tv_sec<0)return 0;
    return (uint64_t)t.tv_sec*1000000000u+(uint64_t)t.tv_nsec;
}
static void number(json_object *o,const char *key,uint64_t n) { json_object_object_add(o,key,json_object_new_uint64(n)); }
static void text(json_object *o,const char *key,const char *s) { json_object_object_add(o,key,json_object_new_string(s)); }
static json_object *event(const char *name) { json_object *o=json_object_new_object();text(o,"event",name);return o; }
static json_object *dispatch_totals(const lie_attention_dispatch_totals *t) {
    json_object *o=json_object_new_object();
    number(o,"matrix_dense",t->matrix_dense);number(o,"matrix_sparse",t->matrix_sparse);
    number(o,"scalar_dense",t->scalar_dense);number(o,"scalar_sparse",t->scalar_sparse);
    number(o,"geometry_refusals",t->geometry_refusals);number(o,"mask_pitch_refusals",t->mask_pitch_refusals);
    number(o,"attention_rows",t->attention_rows);return o;
}
static json_object *dispatch_view(const lie_attention_dispatch_info *v,bool exact,const char *scope) {
    json_object *o=json_object_new_object();text(o,"scope",scope);
    json_object_object_add(o,"supported",json_object_new_boolean(v->supported));
    json_object_object_add(o,"exact",json_object_new_boolean(exact));
    json_object_object_add(o,"pending",json_object_new_boolean(v->pending));
    json_object_object_add(o,"overflowed",json_object_new_boolean(v->overflowed));
    json_object_object_add(o,"model_domain",v->supported?json_object_new_uint64(v->domain):NULL);
    json_object_object_add(o,"confirmed_batches",exact?json_object_new_uint64(v->confirmed_batches):NULL);
    json_object_object_add(o,"unconfirmed_batches",exact?json_object_new_uint64(v->unconfirmed_batches):NULL);
    json_object_object_add(o,"confirmed",exact?dispatch_totals(&v->confirmed):NULL);
    json_object_object_add(o,"unconfirmed",exact?dispatch_totals(&v->unconfirmed):NULL);
    json_object_object_add(o,"lifetime_max_rows",v->supported?json_object_new_uint64(v->max_observed_rows):NULL);
    json_object_object_add(o,"lifetime_max_mask_words",v->supported?json_object_new_uint64(v->max_observed_mask_words):NULL);
    if(!exact)text(o,"reason",v->supported?"non-exact-observation-window":"provider-unsupported");
    return o;
}
static bool emit(FILE *f,json_object *o) {
    bool ok=fputs(json_object_to_json_string_ext(o,JSON_C_TO_STRING_PLAIN),f)>=0 && fputc('\n',f)!=EOF && !fflush(f);
    json_object_put(o);return ok;
}
static bool walk_pause(FILE *f, unsigned point, unsigned tokens, unsigned milliseconds) {
    uint64_t start = now();
    if (!start) return false;
    uint64_t deadline = start + (uint64_t)milliseconds * 1000000u;
    uint64_t end = start;
    while (!interrupted && end < deadline) {
        uint64_t remaining_ms = (deadline - end + 999999u) / 1000000u;
        if (poll(NULL, 0, remaining_ms > 1000u ? 1000 : (int)remaining_ms) < 0 && errno != EINTR)
            return false;
        end = now();
        if (end < start) return false;
    }
    json_object *row = event("walk_pause");
    number(row, "after_point", point);
    number(row, "prompt_tokens", tokens);
    number(row, "requested_ms", milliseconds);
    number(row, "begin_monotonic_ns", start);
    number(row, "end_monotonic_ns", end);
    number(row, "elapsed_ns", end - start);
    json_object_object_add(row, "interrupted", json_object_new_boolean(interrupted != 0));
    return emit(f, row) && !interrupted;
}
#include "core-frontier-details.inc"
static bool real(const char *s,double lo,double hi,double *out) {
    if(!*s||strspn(s,"-+0123456789.eE")!=strlen(s))return false;
    char *end;errno=0;double value=strtod(s,&end);
    if(errno||*end||!isfinite(value)||value<lo||value>hi)return false;
    *out=value;return true;
}
static bool seed_value(const char *s,int64_t *out) {
    if(!*s||strspn(s,"+0123456789")!=strlen(s))return false;
    char *end;errno=0;long long value=strtoll(s,&end,10);
    if(errno||*end||value<0||value>INT64_MAX)return false;
    *out=(int64_t)value;return true;
}
static json_object *ids_json(const int32_t *p,size_t n) {
    json_object *a=json_object_new_array();for(size_t i=0;i<n;++i)json_object_array_add(a,json_object_new_int(p[i]));return a;
}
static bool ids_hash(const int32_t *p,size_t n,char hex[65]) {
    EVP_MD_CTX *ctx=EVP_MD_CTX_new();if(!ctx)return false;
    bool ok=EVP_DigestInit_ex(ctx,EVP_sha256(),NULL)==1;
    for(size_t i=0;ok&&i<n;++i){uint32_t v=(uint32_t)p[i];unsigned char b[]={v,v>>8,v>>16,v>>24};ok=EVP_DigestUpdate(ctx,b,4)==1;}
    unsigned char bytes[32];unsigned count=0;
    ok=ok&&EVP_DigestFinal_ex(ctx,bytes,&count)==1&&count==32;EVP_MD_CTX_free(ctx);
    if(ok)for(unsigned i=0;i<32;++i)snprintf(hex+2*i,3,"%02x",bytes[i]);
    return ok;
}
static char *read_input(const char *path,size_t *bytes) {
    FILE *f=fopen(path,"rb");if(!f)return NULL;
    char *p=malloc(LIE_CHAT_BODY_BYTES+1u);if(!p){fclose(f);return NULL;}
    *bytes=fread(p,1,LIE_CHAT_BODY_BYTES+1u,f);
    bool valid=*bytes && *bytes<=LIE_CHAT_BODY_BYTES && !ferror(f);fclose(f);
    if(!valid){free(p);return NULL;}p[*bytes]=0;return p;
}
static bool read_schedule(const char *path,lie_steering_step steps[LIE_STEERING_SCHEDULE_MAX],lie_steering_schedule *plan){
    size_t bytes=0;char *data=read_input(path,&bytes);if(!data)return false;
    oj_node *unique=oj_parse(data,bytes);nb_error error={0};json_object *array=unique?nb_parse(data,bytes,&error):NULL;oj_free(unique);free(data);
    bool valid=json_object_is_type(array,json_type_array);
    size_t count=valid?json_object_array_length(array):0;
    valid=valid&&count&&count<=LIE_STEERING_SCHEDULE_MAX;
    for(size_t i=0;valid&&i<count;++i){
        json_object *row=json_object_array_get_idx(array,i);int64_t position=0;
        valid=json_object_is_type(row,json_type_object)&&json_object_object_length(row)==3&&
              nb_count(row,"position",0,LIE_CORE_MAX_CONTEXT-1,&position)&&(!i||(uint64_t)position>steps[i-1].position);
        const char *keys[]={"ffn","attention"};float *values[]={&steps[i].settings.ffn,&steps[i].settings.attention};
        lie_steering_settings_init(&steps[i].settings,true);steps[i].position=(uint64_t)position;
        for(unsigned k=0;valid&&k<2;++k){json_object *v=nb_get(row,keys[k]);double x=json_object_get_double(v);
            valid=(json_object_is_type(v,json_type_int)||json_object_is_type(v,json_type_double))&&isfinite(x)&&fabs(x)<=100;
            if(valid)*values[k]=(float)(x==0?0:x);
        }
    }
    json_object_put(array);
    if(valid)*plan=(lie_steering_schedule){LIE_STEERING_SCHEDULE_ABI,sizeof(*plan),count,steps};
    return valid;
}
static json_object *schedule_json(const lie_steering_schedule *plan){
    json_object *array=json_object_new_array();
    for(size_t i=0;plan&&i<plan->count;++i){json_object *step=json_object_new_object();
        number(step,"position",plan->steps[i].position);nb_real(step,"ffn",plan->steps[i].settings.ffn);
        nb_real(step,"attention",plan->steps[i].settings.attention);json_object_array_add(array,step);
    }
    return array;
}
static json_object *schedule_result(lie_job *job,bool *complete){
    lie_steering_schedule_info plan={.abi_version=LIE_STEERING_SCHEDULE_ABI,.struct_bytes=sizeof(plan)};
    lie_job_steering_info policy={.abi_version=LIE_JOB_STEERING_ABI,.struct_bytes=sizeof(policy)};
    if(lie_job_steering_schedule_snapshot(job,&plan,NULL)!=LIE_OK||lie_job_steering_snapshot(job,&policy,NULL)!=LIE_OK)return NULL;
    *complete=plan.terminal&&plan.completed==plan.count&&plan.applied==plan.count;
    json_object *out=json_object_new_object(),*results=json_object_new_array();
    number(out,"completed",plan.completed);number(out,"applied",plan.applied);
    json_object_object_add(out,"terminal",json_object_new_boolean(plan.terminal));
    json_object_object_add(out,"steps",results);
    for(size_t i=0;i<plan.count;++i){json_object *step=json_object_new_object();
        number(step,"position",plan.steps[i].position);number(step,"actual_position",plan.results[i].actual_position);
        nb_real(step,"ffn",plan.steps[i].settings.ffn);nb_real(step,"attention",plan.steps[i].settings.attention);
        json_object_object_add(step,"attempted",json_object_new_boolean(plan.results[i].attempted));
        json_object_object_add(step,"applied",json_object_new_boolean(plan.results[i].applied));
        nb_num(step,"status",plan.results[i].status);json_object_array_add(results,step);
        *complete=*complete&&plan.results[i].applied&&plan.results[i].actual_position==plan.steps[i].position;
    }
    nb_real(out,"final_ffn",policy.policy.settings.ffn);nb_real(out,"final_attention",policy.policy.settings.attention);
    number(out,"history_epochs",policy.policy.history_epochs);number(out,"completed_positions",policy.policy.completed_positions);
    char scope[65];for(unsigned k=0;k<32;++k)snprintf(scope+2*k,3,"%02x",policy.combined_scope[k]);text(out,"combined_scope_sha256",scope);
    return out;
}
static bool wait_core(lie_core *c,lie_core_state wanted,uint64_t deadline) {
    for(;;){lie_core_info info;lie_core_snapshot(c,&info);if(info.state==wanted)return true;
        if(wanted==LIE_STOPPED && info.state==LIE_FAILED){
            lie_core_retirement_info retirement;lie_core_retirement_info_init(&retirement);
            if(lie_core_retirement_snapshot(c,&retirement,NULL)==LIE_OK && retirement.blocked)
                return false;
        }
        if(wanted!=LIE_STOPPED && (interrupted||info.state==LIE_FAILED||!now()||now()>=deadline))return false;
        struct pollfd fd={lie_core_fd(c),POLLIN,0};
        int rc=poll(&fd,1,100);if(rc<0&&errno!=EINTR)return false;
        if(rc>0)lie_core_drain(c);
    }
}
typedef struct {
    lie_job *job;uint64_t start,first,end,tokens,bytes;bool terminal,scheduled;
} consumer;
typedef struct {
    int32_t *prompt;size_t count;bool initialized;int32_t *output;size_t output_count;
    unsigned rep,user;bool warmup;
} witness;
static bool output_drift(FILE *f,lie_core *core,const lie_core_info *before,
                         const witness *w,const int32_t *output,size_t n,
                         unsigned rep,bool warmup,unsigned user) {
    size_t first=0;
    while(first<n && first<w->output_count && output[first]==w->output[first])++first;
    json_object *line=event("output_drift");
    number(line,"rep",rep);number(line,"warmup",warmup);number(line,"user",user);
    number(line,"reference_rep",w->rep);number(line,"reference_warmup",w->warmup);number(line,"reference_user",w->user);
    number(line,"first_difference_index",first);
    number(line,"expected_count",w->output_count);number(line,"actual_count",n);
    json_object_object_add(line,"expected_token",first<w->output_count?json_object_new_int(w->output[first]):NULL);
    json_object_object_add(line,"actual_token",first<n?json_object_new_int(output[first]):NULL);
    json_object_object_add(line,"expected_ids",ids_json(w->output,w->output_count));
    json_object_object_add(line,"actual_ids",ids_json(output,n));
    lie_core_info after;lie_core_snapshot(core,&after);
    number(line,"decode_batches",after.decode_batches-before->decode_batches);
    number(line,"decode_batch_rows",after.decode_batch_rows-before->decode_batch_rows);
    number(line,"decode_single_calls",after.decode_single_calls-before->decode_single_calls);
    return emit(f,line);
}
/* Metadata snapshots only. Sampling does not consume output loans or invoke
 * the numerical provider. Core and job snapshots have separate lock scopes. */
static bool progress(lie_core *core,const consumer *rows,unsigned users,
                     unsigned rep,bool warmup,uint64_t begin,bool final) {
    uint64_t observed=now();if(!observed||observed<begin)return false;
    lie_core_info info;lie_core_snapshot(core,&info);
    lie_attention_dispatch_info dispatch;lie_attention_dispatch_info_init(&dispatch);
    bool seen=lie_core_attention_dispatch_snapshot(core,&dispatch,NULL)==LIE_OK;
    json_object *line=event("core_progress"),*jobs=json_object_new_array();
    json_object_object_add(line,"prefill_attention_dispatch",dispatch_view(&dispatch,
        seen&&dispatch.supported&&!dispatch.pending&&!dispatch.overflowed,"model-cumulative"));
    text(line,"schema","synapse-lie.core-progress.v1");
    number(line,"rep",rep);number(line,"warmup",warmup);
    number(line,"snapshot_monotonic_ns",observed);number(line,"elapsed_ns",observed-begin);
    json_object_object_add(line,"final_snapshot",json_object_new_boolean(final));
    json_object_object_add(line,"synthetic",json_object_new_boolean(lie_backend_is_synthetic()));
    const char *phases[]={"idle","prefill","decode","capture","restore"};
    text(line,"executor_phase",(unsigned)info.executor_phase<sizeof(phases)/sizeof(*phases)?phases[info.executor_phase]:"unknown");
    number(line,"queued",info.queued);number(line,"active",info.active);number(line,"output_blocked",info.output_blocked);
    number(line,"prefill_started",info.prefill_started);number(line,"prefill_returned",info.prefill_returned);
    json_object_object_add(line,"jobs",jobs);
    for(unsigned i=0;i<users;++i)if(rows[i].job){
        lie_job_info job;lie_job_snapshot(rows[i].job,&job);
        json_object *row=json_object_new_object();number(row,"user",i);
        json_object_object_add(row,"prepared",json_object_new_boolean(job.prepared));
        json_object_object_add(row,"retired",json_object_new_boolean(job.retired));
        json_object_object_add(row,"terminal_observed",json_object_new_boolean(rows[i].terminal));
        number(row,"prompt_tokens",job.prompt_tokens);number(row,"cached_tokens",job.cached_tokens);
        number(row,"prefill_tokens",job.prefill_tokens);number(row,"prefill_calls",job.prefill_calls);
        number(row,"output_tokens",job.output_tokens);number(row,"consumer_tokens",rows[i].tokens);
        number(row,"decode_calls",job.decode_calls);number(row,"prefill_ns",job.prefill_ns);number(row,"decode_ns",job.decode_ns);
        text(row,"prefill_scope",job.prefill_timing_scope==LIE_TIMING_PREPARED_PHASES?"prepared_phase_elapsed":"completed_executor_calls");
        if(job.error[0])text(row,"error",job.error);
        if(rows[i].scheduled){bool complete=false;json_object_object_add(row,"steering_schedule",schedule_result(rows[i].job,&complete));}
        json_object_array_add(jobs,row);
    }
    return emit(stderr,line);
}
typedef struct {
    lie_core_checkpoint *resume, *next;
    uint64_t limit;
    bool capture;
} checkpoint_sample;
static bool sample_impl(lie_core *c,const lie_core_request *r,unsigned users,bool chat_choices,unsigned rep,bool warmup,
                   unsigned timeout,unsigned progress_ms,const lie_steering_schedule *plan,witness *w,
                   lie_job_info *completed,FILE *f,char error[256],checkpoint_sample *checkpoint,bool report_output_drift,
                   size_t cohort_stride) {
    consumer rows[LIE_CORE_JOBS]={0};lie_choices *choices=NULL;bool ok=false;unsigned finished=0;
    int32_t *output=NULL;
    lie_throughput_info service_before;
    lie_throughput_info_init(&service_before);
    bool service_valid = lie_core_throughput_snapshot(c, &service_before, NULL) == LIE_OK;
    uint64_t begin=now(),last=0,deadline=begin+(uint64_t)timeout*1000000u,next_progress=begin;
    if(!begin){snprintf(error,256,"clock failure");return false;}
    if(!r->max_tokens||r->max_tokens>LIE_CORE_MAX_OUTPUT||
       !(output=malloc((size_t)r->max_tokens*sizeof(*output)))){
        snprintf(error,256,"output witness allocation failed");return false;}
    lie_core_info before;lie_core_snapshot(c,&before);
    lie_attention_dispatch_info dispatch_before;lie_attention_dispatch_info_init(&dispatch_before);
    bool dispatch_start=lie_core_attention_dispatch_snapshot(c,&dispatch_before,NULL)==LIE_OK;
    if(chat_choices){
        uint64_t admitted=now();
        if(!admitted||lie_core_submit_choices_steering(c,r,users,plan,&choices)){
            snprintf(error,256,"core choices admission refused");goto done;}
        for(unsigned i=0;i<users;++i){rows[i].start=admitted;rows[i].scheduled=plan!=NULL;
            rows[i].job=lie_choices_job(choices,i);}
    }else for(unsigned i=0;i<users;++i){rows[i].start=now();rows[i].scheduled=plan!=NULL;
        lie_core_checkpoint_options o={.resume=checkpoint?checkpoint->resume:NULL,
            .capture_prompt=checkpoint&&checkpoint->capture,
            .max_payload_bytes=checkpoint?checkpoint->limit:0};
        lie_core_request slice;
        const lie_core_request *request=r;
        if(cohort_stride){
            slice=*r;
            slice.tokens+=i*cohort_stride;
            request=&slice;
        }
        int rc=checkpoint?lie_core_submit_checkpoint(c,request,&o,&rows[i].job):
            lie_core_submit_steering(c,request,plan,&rows[i].job);
        if(!rows[i].start||rc){snprintf(error,256,"core admission refused");goto done;}
        if(checkpoint)lie_core_checkpoint_release(&checkpoint->resume);}
    while(finished<users){
        if(interrupted||!now()||now()>=deadline){snprintf(error,256,"interrupted or core deadline exceeded");goto done;}
        uint64_t observed=progress_ms?now():0;
        if(progress_ms&&observed>=next_progress){
            if(!progress(c,rows,users,rep,warmup,begin,false)){snprintf(error,256,"core progress output failed");goto done;}
            next_progress=observed+(uint64_t)progress_ms*1000000u;
        }
        struct pollfd fds[LIE_CORE_JOBS];nfds_t count=0;
        for(unsigned i=0;i<users;++i)if(!rows[i].terminal){
            if(lie_job_event_drain(rows[i].job)!=LIE_FLOW_OK)goto done;
            for(;;){lie_event e;lie_flow_status rc=lie_job_event_next(rows[i].job,&e);
                if(rc==LIE_FLOW_WOULD_BLOCK)break;
                if(rc!=LIE_FLOW_OK){snprintf(error,256,"core output contract failure");goto done;}
                uint64_t seen=now();
                if(!seen||seen<rows[i].start){
                    if(e.kind!=LIE_EVENT_TURN_END)(void)lie_job_event_release(rows[i].job,e.ticket);
                    snprintf(error,256,"clock failure");goto done;
                }
                if(e.kind==LIE_EVENT_TURN_END){
                    rows[i].terminal=true;rows[i].end=seen;last=seen;++finished;
                    if(e.end!=LIE_FLOW_COMPLETE){lie_job_info info;lie_job_snapshot(rows[i].job,&info);
                        snprintf(error,256,"core job failed: %.220s",info.error);goto done;}
                    break;
                }
                if(!rows[i].first && e.tokens)rows[i].first=seen;
                bool ordered=e.token_offset==rows[i].tokens;
                rows[i].tokens+=e.tokens;rows[i].bytes+=e.bytes;
                if(lie_job_event_ack(rows[i].job,&e,ordered)!=LIE_FLOW_OK||!ordered){snprintf(error,256,"core token order failure");goto done;}
            }
            if(!rows[i].terminal)fds[count++]=(struct pollfd){lie_job_event_fd(rows[i].job),POLLIN,0};
        }
        if(count && poll(fds,count,100)<0 && errno!=EINTR){snprintf(error,256,"core event wait failed");goto done;}
    }
    if(last<=begin){snprintf(error,256,"invalid core elapsed time");goto done;}
    /* Model retirement can follow the observable terminal by a few instructions. */
    for(unsigned i=0;i<users;++i)for(;;){lie_job_info info;lie_job_snapshot(rows[i].job,&info);if(info.retired)break;
        if(interrupted||now()>=deadline){snprintf(error,256,"core retirement deadline");goto done;}
        struct pollfd fd={lie_core_fd(c),POLLIN,0};if(poll(&fd,1,100)>0)lie_core_drain(c);
    }
    for(unsigned i=0;i<users;++i){
        lie_job_info info;lie_job_snapshot(rows[i].job,&info);size_t n=0;
        witness *prompt=cohort_stride?&w[i]:w;
        witness *reference=chat_choices?&w[i]:prompt;
        if(completed)completed[i]=info;
        if(checkpoint&&checkpoint->capture&&
           lie_job_prompt_checkpoint(rows[i].job,&checkpoint->next,NULL)!=LIE_OK){
            snprintf(error,256,"core prompt checkpoint unavailable");goto done;}
        if(plan){bool complete=false;json_object *result=schedule_result(rows[i].job,&complete);
            if(!result||!complete){json_object *failure=event("steering_failure");number(failure,"rep",rep);number(failure,"user",i);
                json_object_object_add(failure,"steering_schedule",result);(void)emit(f,failure);
                snprintf(error,256,"steering schedule was not completely applied at its declared boundaries");goto done;}
            json_object_put(result);
        }
        if(r->eos_policy==LIE_EOS_IGNORE &&
           (info.finish!=LIE_FINISH_LENGTH || info.output_tokens!=r->max_tokens)){
            snprintf(error,256,"incomplete fixed-budget core decode");goto done;}
        int32_t *input=malloc((size_t)info.prompt_tokens*sizeof(*input));
        if(!input||!info.timing_valid||info.output_tokens!=rows[i].tokens||
           lie_job_prompt_tokens(rows[i].job,input,info.prompt_tokens,&n)!=LIE_OK||n!=info.prompt_tokens){
            free(input);snprintf(error,256,"core prompt/timing witness failed");goto done;}
        if(cohort_stride && (n!=r->token_count || memcmp(input,r->tokens+i*cohort_stride,n*sizeof(*input)))){
            free(input);snprintf(error,256,"physical cohort slice mismatch");goto done;}
        if(!prompt->prompt){
            prompt->prompt=input;prompt->count=n;input=NULL;
            char digest[65];if(!ids_hash(prompt->prompt,n,digest)){snprintf(error,256,"input digest failure");goto done;}
            json_object *in=event("input");number(in,"prompt_tokens",n);text(in,"physical_ids_sha256",digest);
            if(cohort_stride)number(in,"user",i);
            json_object_object_add(in,"physical_ids",ids_json(prompt->prompt,n));if(!emit(f,in))goto done;
        }else if(n!=prompt->count||memcmp(input,prompt->prompt,n*sizeof(*input))){free(input);snprintf(error,256,"physical prompt drift");goto done;}
        free(input);
        if(lie_job_output_tokens(rows[i].job,output,r->max_tokens,&n)!=LIE_OK||n!=info.output_tokens){snprintf(error,256,"output witness failure");goto done;}
        if(reference->initialized && (n!=reference->output_count||memcmp(output,reference->output,n*sizeof(*output)))){
            bool saved=output_drift(f,c,&before,reference,output,n,rep,warmup,i);
            if(!saved||!report_output_drift){
                snprintf(error,256,"reproducible output drift%s",saved?"":"; diagnostic write failed");
                goto done;
            }
        }
        if(!reference->initialized){
            reference->output=malloc((n?n:1)*sizeof(*reference->output));
            if(!reference->output){snprintf(error,256,"reference output allocation failed");goto done;}
            reference->output_count=n;memcpy(reference->output,output,n*sizeof(*output));reference->initialized=true;
            reference->rep=rep;reference->warmup=warmup;reference->user=i;}
        json_object *job=event("job");number(job,"rep",rep);number(job,"warmup",warmup);number(job,"user",i);
        lie_prefill_info prefill;lie_prefill_info_init(&prefill);
        if(lie_job_prefill_snapshot(rows[i].job,&prefill,NULL)!=LIE_OK){json_object_put(job);snprintf(error,256,"job prefill snapshot failed");goto done;}
        number(job,"prefill_chunk",prefill.chunk_tokens);number(job,"prefill_capacity",prefill.capacity_tokens);number(job,"prefill_revision",prefill.revision);
        number(job,"prompt_tokens",info.prompt_tokens);number(job,"output_tokens",info.output_tokens);number(job,"output_bytes",rows[i].bytes);
        number(job,"prefill_tokens",info.prefill_tokens);number(job,"prefill_ns",info.prefill_ns);number(job,"decode_ns",info.decode_ns);
        json_object_object_add(job,"queue_timing_valid",json_object_new_boolean(info.queue_timing_valid));
        json_object_object_add(job,"queue_ns",info.queue_timing_valid?json_object_new_uint64(info.queue_ns):NULL);
        json_object_object_add(job,"prefill_scope",json_object_new_string(info.prefill_timing_scope==LIE_TIMING_PREPARED_PHASES?"prepared_phase_elapsed":"completed_executor_calls"));
        number(job,"cached_tokens",info.cached_tokens);number(job,"cache_capture_ns",info.cache_capture_ns);number(job,"cache_restore_ns",info.cache_restore_ns);
        number(job,"live_cached_tokens",info.live_cached_tokens);number(job,"ssd_cached_tokens",info.ssd_cached_tokens);number(job,"ssd_read_ns",info.ssd_read_ns);
        number(job,"checkpoint_replayed_tokens",info.checkpoint_replayed_tokens);
        number(job,"checkpoint_replay_calls",info.checkpoint_replay_calls);
        number(job,"checkpoint_replay_ns",info.checkpoint_replay_ns);
        number(job,"checkpoint_capture_ns",info.checkpoint_capture_ns);
        number(job,"checkpoint_restore_ns",info.checkpoint_restore_ns);
        number(job,"checkpoint_payload_bytes",info.checkpoint_payload_bytes);
        number(job,"checkpoint_prefill_ns",info.checkpoint_prefill_ns);
        number(job,"checkpoint_decode_ns",info.checkpoint_decode_ns);
        number(job,"max_decode_output_tokens",info.max_decode_output_tokens);
        number(job,"mtp_drafted_tokens",info.mtp_drafted);number(job,"mtp_accepted_tokens",info.mtp_accepted);
        number(job,"prefill_calls",info.prefill_calls);number(job,"decode_calls",info.decode_calls);
        number(job,"total_ns",rows[i].end-rows[i].start);
        json_object_object_add(job,"first_token_ns",rows[i].first?json_object_new_uint64(rows[i].first-rows[i].start):NULL);
        text(job,"finish",info.finish==LIE_FINISH_STOP?"stop":"length");json_object_object_add(job,"output_ids",ids_json(output,n));
        if(plan){bool complete=false;json_object_object_add(job,"steering_schedule",schedule_result(rows[i].job,&complete));}
        if(!emit(f,job))goto done;
    }
    lie_core_info after;lie_core_snapshot(c,&after);
    lie_attention_dispatch_info dispatch_after,dispatch_delta;
    lie_attention_dispatch_info_init(&dispatch_after);lie_attention_dispatch_info_init(&dispatch_delta);
    bool dispatch_end=lie_core_attention_dispatch_snapshot(c,&dispatch_after,NULL)==LIE_OK;
    bool dispatch_exact=dispatch_start&&dispatch_end&&
        lie_attention_dispatch_delta(&dispatch_before,&dispatch_after,&dispatch_delta)==LIE_DISPATCH_OK;
    json_object *point=event("sample");
    json_object_object_add(point,"prefill_attention_dispatch",dispatch_view(
        dispatch_exact?&dispatch_delta:&dispatch_after,dispatch_exact,"model-cohort-delta"));
    number(point,"rep",rep);number(point,"warmup",warmup);number(point,"users",users);
    uint64_t tokens=0;for(unsigned i=0;i<users;++i)tokens+=rows[i].tokens;
    number(point,"output_tokens",tokens);number(point,"wall_ns",last-begin);
    json_object_object_add(point,"output_per_total_wall_tps",json_object_new_double(tokens*1e9/(last-begin)));
    number(point,"decode_batches",after.decode_batches-before.decode_batches);number(point,"decode_batch_rows",after.decode_batch_rows-before.decode_batch_rows);
    number(point,"decode_single_calls",after.decode_single_calls-before.decode_single_calls);
    lie_throughput_info service_after;
    lie_throughput_info_init(&service_after);
    json_object *decode_service = NULL;
    const lie_phase_throughput *start = &service_before.decode;
    const lie_phase_throughput *end = &service_after.decode;
    if (service_valid && lie_core_throughput_snapshot(c, &service_after, NULL) == LIE_OK &&
        start->valid && end->valid && !start->active && !end->active &&
        start->scope == LIE_TIMING_EXECUTOR_CALLS && end->scope == start->scope &&
        end->calls >= start->calls && end->duration_ns >= start->duration_ns &&
        end->tokens >= start->tokens) {
        lie_phase_throughput delta = {
            .valid = true,
            .calls = end->calls - start->calls,
            .tokens = end->tokens - start->tokens,
            .duration_ns = end->duration_ns - start->duration_ns,
        };
        double rate;
        uint64_t batches = after.decode_batches - before.decode_batches;
        uint64_t singles = after.decode_single_calls - before.decode_single_calls;
        if (delta.tokens == tokens && delta.duration_ns <= last - begin &&
            delta.calls >= batches && delta.calls - batches == singles &&
            lie_throughput_rate(&delta, false, &rate)) {
            decode_service = json_object_new_object();
            text(decode_service, "scope", "completed_executor_calls");
            number(decode_service, "calls", delta.calls);
            number(decode_service, "tokens", delta.tokens);
            number(decode_service, "duration_ns", delta.duration_ns);
            json_object_object_add(decode_service, "tokens_per_second", json_object_new_double(rate));
        }
    }
    json_object_object_add(point, "decode_service", decode_service);
    number(point,"cache_hits",after.cache.hits-before.cache.hits);number(point,"cache_misses",after.cache.misses-before.cache.misses);
    number(point,"cache_captures",after.cache.captures-before.cache.captures);number(point,"cache_evictions",after.cache.evictions-before.cache.evictions);
    number(point,"cache_skipped",after.cache.skipped-before.cache.skipped);
    number(point,"cache_retained_bytes",after.cache.retained_bytes);number(point,"cache_budget_bytes",after.cache.budget_bytes);
    text(point,"cache_budget_status",lie_cache_ram_status_name(after.cache.budget_status));
    number(point,"cache_desired_bytes",after.cache.desired_bytes);
    number(point,"cache_largest_state_bytes",after.cache.largest_state_bytes);
    number(point,"cache_observed_tokens",after.cache.observed_tokens);
    number(point,"cache_context_tokens",after.cache.context_tokens);
    number(point,"cache_expanded_bytes",after.cache.expanded_bytes);
    number(point,"cache_compressed_captures",after.cache.compressed_captures-before.cache.compressed_captures);
    number(point,"ssd_hits",after.ssd.hits-before.ssd.hits);number(point,"ssd_misses",after.ssd.misses-before.ssd.misses);
    number(point,"ssd_writes",after.ssd.writes-before.ssd.writes);number(point,"ssd_read_ns",after.ssd.read_ns-before.ssd.read_ns);
    number(point,"ssd_evictions",after.ssd.evictions-before.ssd.evictions);number(point,"ssd_skipped",after.ssd.skipped-before.ssd.skipped);
    number(point,"ssd_errors",after.ssd.errors-before.ssd.errors);
    number(point,"ssd_write_ns",after.ssd.write_ns-before.ssd.write_ns);number(point,"ssd_disk_bytes",after.ssd.disk_bytes);
    lie_diagnostics_info diagnostics;lie_diagnostics_info_init(&diagnostics);
    if(lie_core_diagnostics_snapshot(c,&diagnostics,NULL)==LIE_OK&&diagnostics.enabled){
        json_object *d=json_object_new_object();
        text(d,"scope","cumulative enabled intervals including warmups; per-job gaps/blocking overlap");
        json_object_object_add(d,"valid",json_object_new_boolean(diagnostics.valid));
        json_object_object_add(d,"host_cpu_valid",json_object_new_boolean(diagnostics.host_cpu_valid));
#define DIAG_FIELD(name) number(d,#name,diagnostics.name)
        DIAG_FIELD(owner_turns);DIAG_FIELD(owner_ns);DIAG_FIELD(owner_other_ns);
        DIAG_FIELD(owner_cpu_turns);DIAG_FIELD(owner_cpu_ns);
        DIAG_FIELD(owner_snapshot_cpu_ns);DIAG_FIELD(owner_prepare_cpu_ns);
        DIAG_FIELD(owner_steering_cpu_ns);DIAG_FIELD(owner_slot_scan_cpu_ns);
        DIAG_FIELD(owner_store_cpu_ns);
        DIAG_FIELD(poll_active_ns);DIAG_FIELD(poll_idle_ns);DIAG_FIELD(decode_gaps);
        DIAG_FIELD(decode_gap_ns);DIAG_FIELD(gap_other_service_ns);DIAG_FIELD(blocked_ns);
#undef DIAG_FIELD
        number(d,"prefill_ns",diagnostics.prefill.duration_ns);number(d,"decode_ns",diagnostics.decode.duration_ns);
        number(d,"restore_ns",diagnostics.restore.duration_ns);number(d,"capture_ns",diagnostics.capture.duration_ns);
        json_object *sizes=json_object_new_array();
        for(unsigned i=0;i<4;++i){json_object *b=json_object_new_object();
            const unsigned upper[]={32,128,512,LIE_PREFILL_MAX_CHUNK};
            number(b,"max_new_tokens",upper[i]);number(b,"calls",diagnostics.prefill_sizes[i].calls);
            number(b,"tokens",diagnostics.prefill_sizes[i].tokens);number(b,"duration_ns",diagnostics.prefill_sizes[i].duration_ns);
            json_object_array_add(sizes,b);}
        json_object_object_add(d,"prefill_sizes",sizes);json_object_object_add(point,"diagnostics",d);
    }
    lie_preparation_info preparation;lie_preparation_info_init(&preparation);
    if(lie_core_preparation_snapshot(c,&preparation,NULL)==LIE_OK){
        json_object *p=json_object_new_object();
        text(p,"scope","core lifetime including warmups; observed read wait overlaps compute; reader output borrows stage");
        json_object_object_add(p,"available",json_object_new_boolean(preparation.available));
        json_object_object_add(p,"timing_valid",json_object_new_boolean(preparation.available&&preparation.timing_valid));
#define PREP_FIELD(name) number(p,#name,preparation.name)
        PREP_FIELD(tickets);PREP_FIELD(io_outstanding);PREP_FIELD(owned_bytes);PREP_FIELD(peak_owned_bytes);
        PREP_FIELD(staged_bytes);PREP_FIELD(peak_staged_bytes);PREP_FIELD(reader_owned_bytes);PREP_FIELD(reader_output_bytes);
        PREP_FIELD(submitted);PREP_FIELD(bound);PREP_FIELD(consumed);PREP_FIELD(discarded);PREP_FIELD(io_failures);
        PREP_FIELD(prepared_bytes);PREP_FIELD(consumed_bytes);PREP_FIELD(discarded_bytes);PREP_FIELD(observed_wait_ns);
        PREP_FIELD(read_calls);PREP_FIELD(read_bytes);PREP_FIELD(cache_hits);
        /* Opt-in observations already owned by the C17 row-stage ledger.
         * Reader activity and owner resume can overlap device compute; neither
         * is subtracted from the unchanged prepared-phase benchmark timer. */
        if(diagnostics.enabled){
            PREP_FIELD(reader_active_ns);PREP_FIELD(owner_resume_ns);PREP_FIELD(timed_reads);
        }
#undef PREP_FIELD
        json_object_object_add(point,"preparation",p);
    }
    ok=emit(f,point);
done:
    if(progress_ms&&!progress(c,rows,users,rep,warmup,begin,true)){
        snprintf(error,256,"core progress output failed");ok=false;
    }
    if(choices){if(!ok)lie_choices_cancel(choices);lie_choices_release(choices);}
    else for(unsigned i=0;i<users;++i)if(rows[i].job)lie_job_release(rows[i].job);
    free(output);
    return ok;
}
static bool sample(lie_core *c,const lie_core_request *r,unsigned users,bool chat_choices,unsigned rep,bool warmup,
                   unsigned timeout,unsigned progress_ms,const lie_steering_schedule *plan,witness *w,
                   lie_job_info *completed,FILE *f,char error[256]) {
    return sample_impl(c,r,users,chat_choices,rep,warmup,timeout,progress_ms,plan,w,completed,f,error,NULL,false,0);
}
static json_object *prefill_choice(const lie_prefill_info *info) {
    json_object *row=json_object_new_object();
    number(row,"chunk_tokens",info->chunk_tokens);number(row,"capacity_tokens",info->capacity_tokens);
    number(row,"revision",info->revision);return row;
}
static bool same_prefill(const lie_prefill_info *a,const lie_prefill_info *b) {
    return a->chunk_tokens==b->chunk_tokens&&a->capacity_tokens==b->capacity_tokens&&a->revision==b->revision;
}
/* Observe a real in-flight owner call. No synthetic barrier, sleep, provider
 * call or extra thread is introduced by this production client. */
static bool prefill_live_admission(lie_core *core,const lie_core_request *request,
                                  lie_job *held,lie_job **peer,uint64_t deadline,
                                  lie_prefill_info choices[2],FILE *f,char error[256]) {
    lie_prefill_info initial,current;lie_prefill_info_init(&initial);lie_prefill_info_init(&current);
    if(lie_core_prefill_snapshot(core,&initial,NULL)!=LIE_OK||initial.chunk_tokens>=initial.capacity_tokens){
        snprintf(error,256,"live prefill probe requires a larger reserved capacity");return false;
    }
    lie_core_info before,after;
    for(;;){
        lie_core_snapshot(core,&before);lie_job_info job;lie_job_snapshot(held,&job);
        if(before.executor_phase==LIE_EXECUTOR_PREFILL&&before.prefill_started>before.prefill_returned)break;
        if(interrupted||now()>=deadline||job.retired||job.output_tokens){
            snprintf(error,256,"live prefill owner window not observed");return false;
        }
        struct pollfd fd={lie_core_fd(core),POLLIN,0};
        int rc=poll(&fd,1,1);if(rc<0&&errno!=EINTR){snprintf(error,256,"live prefill owner poll failed");return false;}
        if(rc>0)lie_core_drain(core);
    }
    uint64_t begin=now();
    if(lie_core_set_prefill_chunk(core,initial.capacity_tokens,NULL)!=LIE_OK||
       lie_core_submit(core,request,peer)!=LIE_OK||
       lie_core_set_prefill_chunk(core,initial.chunk_tokens,NULL)!=LIE_OK){
        snprintf(error,256,"live prefill configuration/admission refused");return false;
    }
    lie_core_snapshot(core,&after);
    bool snapshots=lie_core_prefill_snapshot(core,&current,NULL)==LIE_OK;
    for(unsigned i=0;i<2;++i){lie_prefill_info_init(&choices[i]);
        snapshots=snapshots&&lie_job_prefill_snapshot(i?*peer:held,&choices[i],NULL)==LIE_OK;}
    bool window=before.prefill_started==after.prefill_started&&before.prefill_returned==after.prefill_returned&&
        after.executor_phase==LIE_EXECUTOR_PREFILL&&after.queued>=1;
    bool immutable=snapshots&&same_prefill(&initial,&choices[0])&&
        choices[1].chunk_tokens==initial.capacity_tokens&&choices[1].capacity_tokens==initial.capacity_tokens&&
        choices[1].revision==initial.revision+1&&current.chunk_tokens==initial.chunk_tokens&&
        current.capacity_tokens==initial.capacity_tokens&&current.revision==initial.revision+2;
    json_object *row=event("prefill_transition");text(row,"scope","direct-c-core-inflight-owner-queued-admission");
    number(row,"elapsed_ns",now()-begin);number(row,"queued_after_changes",after.queued);
    number(row,"prefill_started_before",before.prefill_started);number(row,"prefill_started_after",after.prefill_started);
    number(row,"prefill_returned_before",before.prefill_returned);number(row,"prefill_returned_after",after.prefill_returned);
    json_object_object_add(row,"same_owner_call_observed",json_object_new_boolean(window));
    json_object_object_add(row,"immutable_admissions",json_object_new_boolean(immutable));
    json_object_object_add(row,"initial_core",prefill_choice(&initial));
    json_object_object_add(row,"current_core",prefill_choice(&current));
    json_object_object_add(row,"active_job",prefill_choice(&choices[0]));
    json_object_object_add(row,"queued_job",prefill_choice(&choices[1]));
    if(!emit(f,row)||!window||!immutable){snprintf(error,256,"live prefill same-call/immutable admission witness failed");return false;}
    return true;
}
/* A direct C-core consumer holds one borrowed output while a peer finishes.
 * This is a functional credit/cancellation gate, not a throughput benchmark. */
static bool reactive_probe(lie_core *core,const lie_core_request *request,unsigned limit,
                           unsigned timeout,bool mtp,const witness *expected,FILE *f,char error[256]) {
    lie_job *held=NULL,*peer=NULL;lie_event loan={0};bool borrowed=false,passed=false;
    lie_prefill_info choices[2];
    uint64_t deadline=now()+(uint64_t)timeout*1000000u;
    uint64_t held_tokens=0,peer_tokens=0;unsigned char *held_copy=NULL;
    lie_core_info before,blocked,after;lie_core_snapshot(core,&before);
    if(lie_core_submit(core,request,&held)){
        snprintf(error,256,"reactive admission failed");goto done;
    }
    if(expected){if(!prefill_live_admission(core,request,held,&peer,deadline,choices,f,error))goto done;}
    else if(lie_core_submit(core,request,&peer)){snprintf(error,256,"reactive peer admission failed");goto done;}
    for(;;){
        if(interrupted||now()>=deadline){snprintf(error,256,"reactive held-output deadline");goto done;}
        lie_flow_status status=lie_job_event_next(held,&loan);
        if(status==LIE_FLOW_WOULD_BLOCK){
            struct pollfd fd={lie_job_event_fd(held),POLLIN,0};
            if(poll(&fd,1,100)<0&&errno!=EINTR){snprintf(error,256,"reactive held-output poll failed");goto done;}
            if(lie_job_event_drain(held)!=LIE_FLOW_OK){snprintf(error,256,"reactive held-output drain failed");goto done;}
            continue;
        }
        if(status!=LIE_FLOW_OK||loan.kind==LIE_EVENT_TURN_END){snprintf(error,256,"reactive held-output missing");goto done;}
        borrowed=true;held_tokens+=loan.tokens;
        if(loan.kind==LIE_EVENT_TEXT&&loan.bytes&&loan.text){
            held_copy=malloc(loan.bytes);
            if(!held_copy){snprintf(error,256,"reactive loan snapshot allocation failed");goto done;}
            memcpy(held_copy,loan.text,loan.bytes);break;
        }
        if(lie_job_event_release(held,loan.ticket)!=LIE_FLOW_OK){snprintf(error,256,"reactive early loan release failed");goto done;}
        borrowed=false;if(loan.tokens){
            lie_flow_status credit=lie_job_event_request(held,loan.tokens);
            if(credit!=LIE_FLOW_OK&&credit!=LIE_FLOW_CLOSED){snprintf(error,256,"reactive early credit failed");goto done;}
        }
    }
    for(;;){
        if(interrupted||now()>=deadline){snprintf(error,256,"reactive peer deadline");goto done;}
        lie_event current;lie_flow_status status=lie_job_event_next(peer,&current);
        if(status==LIE_FLOW_WOULD_BLOCK){
            struct pollfd fd={lie_job_event_fd(peer),POLLIN,0};
            if(poll(&fd,1,100)<0&&errno!=EINTR){snprintf(error,256,"reactive peer poll failed");goto done;}
            if(lie_job_event_drain(peer)!=LIE_FLOW_OK){snprintf(error,256,"reactive peer drain failed");goto done;}
            continue;
        }
        if(status!=LIE_FLOW_OK){snprintf(error,256,"reactive peer event failed");goto done;}
        if(current.kind==LIE_EVENT_TURN_END){
            if(current.end!=LIE_FLOW_COMPLETE||!current.info.retired||peer_tokens!=limit){
                snprintf(error,256,"reactive peer did not complete full budget");goto done;
            }
            break;
        }
        if(current.token_offset!=peer_tokens){snprintf(error,256,"reactive peer token order failed");goto done;}
        peer_tokens+=current.tokens;
        if(lie_job_event_release(peer,current.ticket)!=LIE_FLOW_OK){snprintf(error,256,"reactive peer release failed");goto done;}
        if(current.tokens){
            lie_flow_status credit=lie_job_event_request(peer,current.tokens);
            if(credit!=LIE_FLOW_OK&&credit!=LIE_FLOW_CLOSED){snprintf(error,256,"reactive peer credit failed");goto done;}
        }
    }
    /* The peer terminal can precede the core-wide completion counter. Keep
     * the other loan held while waiting for the owner notice to settle. */
    lie_job_info held_info;
    uint64_t peer_deadline=now()+2000000000u;
    for(;;){
        lie_core_snapshot(core,&blocked);
        lie_job_snapshot(held,&held_info);
        if(blocked.completed_requests>=before.completed_requests+1&&
           blocked.active==1&&blocked.output_blocked==1)break;
        if(interrupted||now()>=deadline||now()>=peer_deadline)break;
        struct pollfd fd={lie_core_fd(core),POLLIN,0};
        int rc=poll(&fd,1,100);
        if(rc<0&&errno!=EINTR){snprintf(error,256,"reactive peer counter poll failed");goto done;}
        if(rc>0)lie_core_drain(core);
    }
    if(blocked.active!=1||blocked.output_blocked!=1||held_info.output_tokens>=limit||
       held_info.retired||peer_tokens!=limit||blocked.completed_requests!=before.completed_requests+1){
        snprintf(error,256,"peer did not progress during held credit stall: active=%llu blocked=%llu completed=%llu held=%llu",
                 (unsigned long long)blocked.active,(unsigned long long)blocked.output_blocked,
                 (unsigned long long)(blocked.completed_requests-before.completed_requests),
                 (unsigned long long)held_info.output_tokens);goto done;
    }
    lie_job_cancel(held);
    if(memcmp(loan.text,held_copy,loan.bytes)||lie_job_event_release(held,loan.ticket)!=LIE_FLOW_OK){
        snprintf(error,256,"borrowed output changed during cancellation");goto done;
    }
    borrowed=false;
    for(;;){
        if(interrupted||now()>=deadline){snprintf(error,256,"reactive cancellation deadline");goto done;}
        lie_event current;lie_flow_status status=lie_job_event_next(held,&current);
        if(status==LIE_FLOW_WOULD_BLOCK){
            struct pollfd fd={lie_job_event_fd(held),POLLIN,0};
            if(poll(&fd,1,100)<0&&errno!=EINTR){snprintf(error,256,"reactive cancellation poll failed");goto done;}
            if(lie_job_event_drain(held)!=LIE_FLOW_OK){snprintf(error,256,"reactive cancellation drain failed");goto done;}
            continue;
        }
        if(status!=LIE_FLOW_OK){snprintf(error,256,"reactive cancellation event failed");goto done;}
        if(current.kind==LIE_EVENT_TURN_END){
            if(current.reason!=LIE_TURN_CANCELLED||!current.info.retired){
                snprintf(error,256,"reactive cancellation terminal invalid");goto done;
            }
            break;
        }
        if(lie_job_event_release(held,current.ticket)!=LIE_FLOW_OK){
            snprintf(error,256,"reactive cancellation loan release failed");goto done;
        }
    }
    /* The terminal can become visible just before worker-wide counters are
     * published. Wait for the core notice, with a short independent bound. */
    uint64_t counter_deadline=now()+2000000000u;
    for(;;){
        lie_core_snapshot(core,&after);
        if(after.completed_requests>=before.completed_requests+1&&
           after.cancelled_requests>=before.cancelled_requests+1)break;
        if(interrupted||now()>=deadline||now()>=counter_deadline)break;
        struct pollfd fd={lie_core_fd(core),POLLIN,0};
        int rc=poll(&fd,1,100);
        if(rc<0&&errno!=EINTR){snprintf(error,256,"reactive counter poll failed");goto done;}
        if(rc>0)lie_core_drain(core);
    }
    if(after.active||after.output_blocked||
       after.cancelled_requests!=before.cancelled_requests+1||
       after.completed_requests!=before.completed_requests+1||
       (mtp&&after.mtp_accepted<=before.mtp_accepted)){
        snprintf(error,256,"reactive retirement counters invalid: active=%llu blocked=%llu completed=%llu cancelled=%llu mtp_accepted=%llu",
                 (unsigned long long)after.active,(unsigned long long)after.output_blocked,
                 (unsigned long long)(after.completed_requests-before.completed_requests),
                 (unsigned long long)(after.cancelled_requests-before.cancelled_requests),
                 (unsigned long long)(after.mtp_accepted-before.mtp_accepted));goto done;
    }
    if(expected){
        lie_prefill_info retired[2];lie_job_info jobs[2];
        for(unsigned i=0;i<2;++i){lie_prefill_info_init(&retired[i]);lie_job *job=i?peer:held;
            lie_job_snapshot(job,&jobs[i]);
            if(lie_job_prefill_snapshot(job,&retired[i],NULL)!=LIE_OK||!same_prefill(&choices[i],&retired[i])||
               jobs[i].prompt_tokens!=request->token_count||jobs[i].prefill_tokens!=request->token_count||
               jobs[i].prefill_calls!=(request->token_count+choices[i].chunk_tokens-1)/choices[i].chunk_tokens||
               jobs[i].cached_tokens||jobs[i].ssd_cached_tokens){
                snprintf(error,256,"live prefill retired job configuration/calls drift");goto done;
            }
        }
        int32_t *output=malloc((size_t)limit*sizeof(*output));size_t count=0;
        if(!output){snprintf(error,256,"peer witness allocation failed");goto done;}
        if(!expected->initialized||expected->output_count!=limit||
           lie_job_output_tokens(peer,output,limit,&count)!=LIE_OK||
           count!=expected->output_count||memcmp(output,expected->output,count*sizeof(*output))){
            free(output);snprintf(error,256,"live prefill peer greedy output differs from baseline");goto done;
        }
        json_object *proof=event("prefill_live_result");
        json_object_object_add(proof,"active_job",prefill_choice(&retired[0]));
        json_object_object_add(proof,"peer_job",prefill_choice(&retired[1]));
        number(proof,"active_prefill_calls",jobs[0].prefill_calls);number(proof,"peer_prefill_calls",jobs[1].prefill_calls);
        number(proof,"peer_prompt_tokens",jobs[1].prompt_tokens);number(proof,"peer_output_tokens",count);
        json_object_object_add(proof,"peer_output_ids",ids_json(output,count));
        free(output);
        json_object_object_add(proof,"complete_peer_output_equal",json_object_new_boolean(true));
        if(!emit(f,proof))goto done;
    }
    json_object *row=event("reactive");text(row,"scope","direct-c-core-held-loan-peer-cancel");
    json_object_object_add(row,"synthetic",json_object_new_boolean(lie_backend_is_synthetic()));
    number(row,"peer_output_tokens",peer_tokens);number(row,"held_output_tokens",held_info.output_tokens);
    number(row,"held_borrowed_tokens",held_tokens);number(row,"held_output_blocked",blocked.output_blocked);
    number(row,"completed_delta",after.completed_requests-before.completed_requests);
    number(row,"cancelled_delta",after.cancelled_requests-before.cancelled_requests);
    number(row,"decode_batches_delta",after.decode_batches-before.decode_batches);
    number(row,"mtp_drafted_delta",after.mtp_drafted-before.mtp_drafted);
    number(row,"mtp_accepted_delta",after.mtp_accepted-before.mtp_accepted);
    passed=emit(f,row);
done:
    if(borrowed)(void)lie_job_event_release(held,loan.ticket);
    free(held_copy);
    if(held){if(!passed)lie_job_cancel(held);lie_job_release(held);}
    if(peer){if(!passed)lie_job_cancel(peer);lie_job_release(peer);}
    return passed;
}
static bool prefill_cancel_probe(lie_core *core,const lie_core_request *request,
                                 unsigned timeout,FILE *f,char error[256]) {
    lie_job *job=NULL;bool passed=false;uint64_t deadline=now()+(uint64_t)timeout*1000000u;
    lie_core_info initial,busy,latched,after;lie_core_snapshot(core,&initial);
    if(lie_core_submit(core,request,&job)!=LIE_OK){snprintf(error,256,"prefill cancellation admission refused");return false;}
    for(;;){
        lie_core_snapshot(core,&busy);lie_job_info info;lie_job_snapshot(job,&info);
        if(busy.executor_phase==LIE_EXECUTOR_PREFILL&&busy.prefill_started>busy.prefill_returned)break;
        if(interrupted||now()>=deadline||info.retired||info.output_tokens){snprintf(error,256,"prefill cancellation owner window missing");goto done;}
        struct pollfd fd={lie_core_fd(core),POLLIN,0};int rc=poll(&fd,1,1);
        if(rc<0&&errno!=EINTR){snprintf(error,256,"prefill cancellation owner poll failed");goto done;}
        if(rc>0)lie_core_drain(core);
    }
    lie_job_cancel(job);lie_core_snapshot(core,&latched);
    bool same_call=latched.executor_phase==LIE_EXECUTOR_PREFILL&&latched.prefill_started==busy.prefill_started&&
        latched.prefill_returned==busy.prefill_returned;
    bool terminal=false;
    while(!terminal){
        if(interrupted||now()>=deadline){snprintf(error,256,"prefill cancellation retirement deadline");goto done;}
        lie_event e;lie_flow_status status=lie_job_event_next(job,&e);
        if(status==LIE_FLOW_WOULD_BLOCK){struct pollfd fd={lie_job_event_fd(job),POLLIN,0};
            if(poll(&fd,1,100)<0&&errno!=EINTR){snprintf(error,256,"prefill cancellation output poll failed");goto done;}
            if(lie_job_event_drain(job)!=LIE_FLOW_OK){snprintf(error,256,"prefill cancellation drain failed");goto done;}
            continue;
        }
        if(status!=LIE_FLOW_OK){snprintf(error,256,"prefill cancellation output contract failed");goto done;}
        if(e.kind!=LIE_EVENT_TURN_END){(void)lie_job_event_release(job,e.ticket);
            snprintf(error,256,"prefill cancellation unexpectedly generated output");goto done;}
        if(e.reason!=LIE_TURN_CANCELLED||!e.info.retired){snprintf(error,256,"prefill cancellation terminal invalid");goto done;}
        terminal=true;
    }
    for(;;){
        lie_core_snapshot(core,&after);
        if(after.cancelled_requests==initial.cancelled_requests+1)break;
        if(interrupted||now()>=deadline){snprintf(error,256,"prefill cancellation counter deadline");goto done;}
        struct pollfd fd={lie_core_fd(core),POLLIN,0};if(poll(&fd,1,10)>0)lie_core_drain(core);
    }
    lie_job_info info;lie_job_snapshot(job,&info);
    json_object *row=event("prefill_cancel");
    json_object_object_add(row,"same_owner_call_observed",json_object_new_boolean(same_call));
    number(row,"cancel_during_prefill_delta",after.cancel_during_prefill-initial.cancel_during_prefill);
    number(row,"cancelled_delta",after.cancelled_requests-initial.cancelled_requests);
    number(row,"failed_delta",after.failed_requests-initial.failed_requests);
    number(row,"output_tokens",info.output_tokens);number(row,"completed_prefill_calls",info.prefill_calls);
    number(row,"completed_prefill_tokens",info.prefill_tokens);
    json_object_object_add(row,"retired",json_object_new_boolean(info.retired));
    bool valid=same_call&&after.cancel_during_prefill==initial.cancel_during_prefill+1&&
        after.failed_requests==initial.failed_requests&&info.finish==LIE_FINISH_CANCEL&&info.retired&&!info.output_tokens;
    if(!emit(f,row)||!valid){snprintf(error,256,"prefill cancellation witness invalid");goto done;}
    passed=true;
done:
    if(!passed)lie_job_cancel(job);
    lie_job_release(job);return passed;
}
/* Five exact-output trials distinguish a chunk's semantic scope from the
 * monotonically increasing configuration revision. SSD has no RAM fallback. */
static bool prefill_cache_probe(lie_core *core,const lie_core_request *request,const char *mode,
                               unsigned timeout,witness *w,FILE *f,char error[256]) {
    lie_prefill_info initial;lie_prefill_info_init(&initial);
    if(lie_core_prefill_snapshot(core,&initial,NULL)!=LIE_OK){snprintf(error,256,"prefill cache initial snapshot failed");return false;}
    bool disk=!strcmp(mode,"ssd");
    const char *stages[]={"initial-cold","initial-hot","changed-cold","changed-hot","initial-restored-hot"};
    for(unsigned step=0;step<5;++step){
        if((step==2||step==4)&&lie_core_set_prefill_chunk(core,step==2?initial.capacity_tokens:initial.chunk_tokens,NULL)!=LIE_OK){
            snprintf(error,256,"prefill cache namespace change refused");return false;
        }
        lie_job_info info;
        if(!sample(core,request,1,false,step,false,timeout,0,NULL,w,&info,f,error))return false;
        uint64_t deadline=now()+(uint64_t)timeout*1000000u;
        lie_core_info state;
        do{
            lie_core_snapshot(core,&state);
            if(!state.ssd.pending)break;
            if(interrupted||now()>=deadline){snprintf(error,256,"prefill cache SSD drain deadline");return false;}
            struct pollfd fd={lie_core_fd(core),POLLIN,0};int rc=poll(&fd,1,10);
            if(rc<0&&errno!=EINTR){snprintf(error,256,"prefill cache SSD drain poll failed");return false;}
            if(rc>0)lie_core_drain(core);
        }while(true);
        bool hot=step==1||step==3||step==4;
        unsigned chunk=step==2||step==3?initial.capacity_tokens:initial.chunk_tokens;
        bool valid=info.output_tokens==request->max_tokens&&info.prompt_tokens==request->token_count&&
            info.prefill_tokens+info.cached_tokens==request->token_count&&!state.ssd.errors;
        if(hot)valid=valid&&info.cached_tokens==request->token_count&&!info.prefill_tokens&&!info.prefill_calls&&
            (disk?info.ssd_cached_tokens==request->token_count:!info.ssd_cached_tokens);
        else valid=valid&&!info.cached_tokens&&!info.ssd_cached_tokens&&
            info.prefill_calls==(request->token_count+chunk-1)/chunk;
        if(disk)valid=valid&&state.ssd.writes>0;
        lie_prefill_info current;lie_prefill_info_init(&current);
        valid=valid&&lie_core_prefill_snapshot(core,&current,NULL)==LIE_OK&&current.chunk_tokens==chunk&&
            current.capacity_tokens==initial.capacity_tokens&&current.revision==initial.revision+(step>=4?2:step>=2?1:0);
        json_object *row=event("prefill_cache_step");text(row,"stage",stages[step]);text(row,"storage",mode);
        number(row,"step",step);number(row,"cached_tokens",info.cached_tokens);number(row,"ssd_cached_tokens",info.ssd_cached_tokens);
        number(row,"prefill_calls",info.prefill_calls);number(row,"ssd_writes",state.ssd.writes);
        number(row,"ssd_errors",state.ssd.errors);number(row,"ssd_pending",state.ssd.pending);
        json_object_object_add(row,"selection",prefill_choice(&current));
        json_object_object_add(row,"verified",json_object_new_boolean(valid));
        if(!emit(f,row)||!valid){snprintf(error,256,"prefill cache cold/hot namespace witness failed at step %u",step);return false;}
    }
    return true;
}
int lie_core_bench_main(int argc,char **argv) {
    lie_core_request request;lie_core_request_init(&request);
    lie_chat_request chat={0};bool chat_owned=false;nb_prompt catalog={0};
    const char *mtp=NULL;unsigned mtp_drafts=0;
    const char *model=NULL,*output=NULL,*prompt_path=NULL,*tokens_path=NULL,*chat_path=NULL,*graphs=NULL;
    const char *prompt_type=NULL,*prompt_catalog=NULL;
    const char *model_id=lie_backend_is_synthetic()?"cpu-test-fixture":"qwen3.8-flash-next";
    const char *encoder=NULL,*image_path=NULL,*plan_path=NULL,*prefill_probe=NULL;
    lie_steering_step steps[LIE_STEERING_SCHEDULE_MAX]={0};lie_steering_schedule plan={0};
    lie_store_options ssd={0};lie_cache_policy policy;lie_cache_policy_init(&policy);policy.enabled=LIE_DS4_CACHE_POLICY!=0;
    unsigned context=4096,chunk=LIE_PREFILL_DEFAULT_CHUNK,users=1,tg=128,repetitions=3,warmups=0,timeout=600000,progress_ms=0;
    unsigned walk_start=2048,walk_max=131072,walk_step=2048,walk_points=0,walk_pause_ms=0;
    unsigned cohort_length=0,cohort_stride=0;
    lie_schedule_mode schedule=LIE_MULTIUSER_SCHEDULE_DEFAULT;
    bool explicit_schedule=false;
    bool walk=false,walk_auto=false,frontier_details=false;
    const char *walk_restore="auto";
    checkpoint_sample walk_checkpoint={.limit=LIE_CORE_CHECKPOINT_DEFAULT_LIMIT};
    lie_prefill_options prefill;lie_prefill_options_init(&prefill);
    uint64_t cache_bytes=LIE_PREFIX_CACHE_DEFAULT_BYTES;
    bool build_info=false,probe=false,diagnostics=false,config_check=false,embedded_mtp=false;
    bool live_session_cache=true,report_output_drift=false;uint64_t seen=0;
    lie_steering_model_options steering;lie_steering_model_options_init(&steering);
    bool steering_supplied=false;
    lie_rope_profile rope_profile=LIE_ROPE_NATIVE;
    lie_model_config *model_config=NULL;
    lie_core_options configured;lie_core_options_init(&configured);
    lie_generation_policy generation_policy;lie_generation_policy_init(&generation_policy);
    lie_loop_options loop_options;lie_loop_options_init(&loop_options);
    char config_error[256];
    if(lie_model_config_cli_open(argc,argv,&model_config,config_error,sizeof(config_error))<0){
        fprintf(stderr,"Model configuration: %s\n",config_error);return 2;}
    if(model_config){
        lie_model_config_apply(model_config,&configured,&prefill,&generation_policy,&model_id);
        model=configured.model_path;mtp=configured.mtp_model_path;encoder=configured.vision_model_path;
        context=configured.context;chunk=configured.chunk;users=configured.max_active;
        rope_profile=configured.rope_profile;cache_bytes=configured.prefix_cache_bytes;
        live_session_cache=configured.live_session_cache;
        policy=configured.cache_policy;mtp_drafts=configured.mtp_draft_tokens;
        if(model_config->profile.max_output_tokens_set)tg=generation_policy.max_output_tokens;
    }
    for(int i=1;i<argc;++i){
        lie_error stream_error = {0};
        int stream_arg = lie_expert_stream_cli(&configured.expert_stream, argc, argv, &i, &stream_error);
        if (stream_arg < 0) {
            fprintf(stderr, "%s\n", stream_error.message);
            return 2;
        }
        if (stream_arg)
            continue;
        if(!strcmp(argv[i],"--help")){puts(lie_expert_stream_help());puts(lie_penalty_cli_help());puts("Usage: synapse-lie-bench --suite core --model FIRST-SHARD --output NEW-JSONL\n  [--config-dir DIR --profile NAME] [--config-check] [--reasoning-answer-reserve N] [--require-reasoning-answer] [--require-reasoning-object] [--close-repeated-reasoning-object] [--recover-reasoning-draft-eos] [--recover-reasoning-eos] [--thinking on|off] [--reasoning-effort none|minimal|low|medium|high|xhigh] [--reasoning-budget TOKENS]\n  (--prompt-file UTF8 | --tokens-file JSON-INT-ARRAY | --chat-file OPENAI-CHAT-JSON | --prompt-type KEY) [--prompt-catalog YAML] [--model-id ID] [--context 128..1048576] [--rope-scaling native|yarn2|yarn4]\n  [--mtp] [--model-vision PROJECTOR.gguf --image-file PNG-OR-JPEG] [--prefill-chunk 1..32768] [--prefill-capacity 1..32768] [--users 1..8] [--tg 128] [--warmups 0] [--repetitions 3]\n  [--loop-detection off|report|stop|close-reasoning] [--loop-max-period 1..2048] [--loop-min-repeats 2..65536] [--loop-min-tokens 2..1048576]\n  [--temperature 0..2 --seed 0..9223372036854775807] [--top-p 0<p<=1] [--top-k 0..2147483647] [--min-p 0..1]\n  [--frequency-penalty -2..2] [--presence-penalty -2..2] [--ignore-eos]\n  [--dir-steering-file LAYER-MAJOR.f32 --dir-steering-ffn -100..100 --dir-steering-attn -100..100] [--dir-steering-plan JSON-FILE]\n  [--timeout-ms 600000] [--progress-ms 0|100..60000] [--diagnostics] [--report-output-drift] [--graphs DIRECTORY] [--kv-live-session-cache on|off] [--kv-cache-ram-mb auto|N] [--kv-cache-policy ds4|legacy]\n  [--kv-cache-min-tokens 512] [--kv-cache-cold-max-tokens 30000] [--kv-cache-continued-interval-tokens 10000]\n  [--kv-cache-boundary-trim-tokens 32] [--kv-cache-boundary-align-tokens 2048] [--kv-cache-text-prefix on|off] [--kv-cache-capture-finish on|off]\n  [--kv-disk-dir ABSOLUTE-DIRECTORY --kv-disk-space-mb N --kv-disk-staging-mb N]\n  [--reactive-probe] requires physical tokens, C2, one repetition, no warmup/cache/vision, TG>=16; holds a borrowed output loan while a peer completes, then cancels the held job. Functional gate, not a throughput benchmark.\n  [--prefill-probe live|ram|ssd] functional qualification only: physical tokens longer than the initial chunk, larger explicit capacity, greedy --ignore-eos, TG>=32, one repetition, no warmup/graphs/progress/vision/steering. live uses C2/cache off; ram uses C1/RAM only; ssd uses C1/SSD only. Live changes preserve active/queued choices, borrowed output and peer progress; cancellation during prefill must recover. Cache probes require full-prefix cold/hot reuse across chunk changes; capacity never changes.\nDirect shared reactive core; raw text has no chat template. EOS ends generation by default; --ignore-eos continues to the fixed token budget and records the EOS token without masking it. Only raw-text/token samples allow this flag; vision and reactive probes retain natural EOS. Greedy AR by default; nonzero temperature requires an explicit reproducible seed. Idle live-KV retention is on by default and bounded by --users; --kv-live-session-cache off disables it. RAM snapshot budgets adapt to complete observed state and host memory by default; --kv-cache-ram-mb 0 explicitly disables snapshots, or N fixes a diagnostic MiB limit; KV disk persistence is opt-in; --mtp enables an admitted predictor and rejects models without one; a separate predictor path can be set in the model profile; KV reuse requires complete admitted predictor state; vision accepts a prompt file and an image; MTP and vision can be combined.");puts("Reports core-client total/first-token latency and separate per-job executor calls. Progress is optional JSONL on stderr; 0 disables it. Snapshots report completed prefill tokens, cache reuse and confirmed output, with a final observation before job release. Progress applies to regular samples, not --reactive-probe. --diagnostics adds cumulative shared-core pipeline counters, including warmups, to regular samples; disabled by default. Per-job gaps and credit waits overlap. --report-output-drift records differing outputs and retains cohort timings for --suite core with physical IDs and two or more users. The default fails on a differing output witness. Disable graph export for this diagnostic. Reports reject comparing enabled and disabled observation modes as matched settings.\nSteering uses fixed initial model-wide scales (defaults FFN 1, attention 0), a bounded 16 MiB vector bank and shared RAM/SSD semantic identity. --dir-steering-plan reads 1..64 changes [{\"position\":0,\"ffn\":1,\"attention\":0}, ...] at strictly increasing retained physical frontiers, splitting prefill/MTP work and recording applied results. Unreached changes fail the sample. Plans require a bank and are excluded from --reactive-probe. Numerical GPU qualification remains pending.\nShared GPU requires coordinated admission. Synthetic builds are NOT-INFERENCE.");puts("--prompt-type KEY selects literal raw text from the bundled bench-data/prompts.yaml; --prompt-catalog YAML overrides it. No padding, Chat framing or generated extension is added. The catalog records mixed third-party licenses. This option applies to --suite core; the physical-ID corpus-walk-core reference is unchanged.");puts("--chat-file uses the server Chat parser and request conversion for non-streaming text/tool Chat and data-URL images with an admitted vision model. JSON n=2..8 uses the server core multi-choice admission with per-choice output witnesses; sampled choices require an explicit seed. --users, if supplied, must equal n. JSON max_tokens supplies --tg when omitted and must fit the configured generation ceiling; Chat sampling belongs in JSON. --model-id must match the Chat model field.");puts("--suite corpus-walk-core uses physical --tokens-file IDs, additive --ctx-start/--ctx-max/--step-incr, --ctx-alloc, --prefill-chunk and --gen-tokens through the production core. Defaults: C1, 2048..131072 step2048, TG128 ignoring EOS, one repetition, context=ctx-max+TG+1. --restore auto uses one temporary prompt checkpoint with a 1 GiB payload limit; oversized or unsupported state replays the old prefix. Capture and restore/replay are outside whole-owner PP/TG intervals and recorded separately (core-corpus-walk-v2). This is independent of --kv-cache-ram-mb and persistent cache policy. --restore replay forces replay. LIE_BENCH_SNAPSHOT_MAX_BYTES, LIE_BENCH_FORCE_SNAPSHOT and LIE_BENCH_DISABLE_SNAPSHOT control the temporary checkpoint only. --restore cold is the explicit full-prefix diagnostic; --restore cache retains the previous RAM-cache-dependent v1 route. --mtp uses the same checkpoint/replay path with complete predictor state. Historical direct corpus-walk-v2 receipts are unchanged.");
            puts("--output - writes JSONL to standard output. It cannot be combined with --graphs.");
            puts("--cohort-length N --cohort-stride S selects N physical IDs at offset user*S "
                 "from --tokens-file for each of 2..8 independent core users.");
            puts("--scheduler cold-exclusive|fair|sweep selects the --suite core policy. "
                 "Multiple users default to cold-exclusive. C1 retains fair.");
            puts("--ar-frontier-details captures dense F32 row hashes and sampler IDs on the existing core. "
                 "Requires a one-point AR corpus walk with 1..128 output tokens and KV reuse off. "
                 "Functional diagnostic only. Captured timings do not qualify throughput.");
            return 0;
        }
        if (!strcmp(argv[i], "--recover-reasoning-eos")) {
            generation_policy.recover_reasoning_eos = true;
            continue;
        }
        if (!strcmp(argv[i], "--recover-reasoning-draft-eos")) {
            generation_policy.recover_reasoning_draft_eos = true;
            continue;
        }
        if (!strcmp(argv[i], "--close-repeated-reasoning-object")) {
            generation_policy.close_repeated_reasoning_object = true;
            continue;
        }
        if (!strcmp(argv[i], "--require-reasoning-object")) {
            generation_policy.require_reasoning_object = true;
            continue;
        }
        if(!strcmp(argv[i],"--require-reasoning-answer")){generation_policy.require_reasoning_answer=true;continue;}
        if(!strcmp(argv[i],"--build-info")){build_info=true;continue;}
        if(!strcmp(argv[i],"--config-check")){config_check=true;continue;}
        if(!strcmp(argv[i],"--config-dir")||!strcmp(argv[i],"--profile")){if(++i==argc)goto usage;continue;}
        if(!strcmp(argv[i],"--diagnostics")){if(diagnostics)goto usage;diagnostics=true;continue;}
        if(!strcmp(argv[i],"--report-output-drift")){if(report_output_drift)goto usage;report_output_drift=true;continue;}
        if(!strcmp(argv[i],"--ar-frontier-details")){if(frontier_details)goto usage;frontier_details=true;continue;}
        if(!strcmp(argv[i],"--mtp")){if(embedded_mtp)goto usage;embedded_mtp=true;continue;}
        if(!strcmp(argv[i],"--ignore-eos")){if(request.eos_policy==LIE_EOS_IGNORE)goto usage;request.eos_policy=LIE_EOS_IGNORE;continue;}
        if(!strcmp(argv[i],"--reactive-probe")){if(probe)goto usage;probe=true;continue;}
        if(i+1==argc)goto usage;
        const char *key=lie_cache_option_name(argv[i]),*value=argv[++i];uint64_t bit=0;
        int penalty_arg=lie_penalty_cli(&request.generation.penalties,
            &request.generation.frequency_penalty,&request.generation.presence_penalty,key,value);
        if(penalty_arg<0)goto usage;
        if(penalty_arg)continue;
        if(!strcmp(key,"--suite")){bit=1u;
            if(strcmp(value,"core")&&strcmp(value,"corpus-walk-core"))goto usage;
            walk=!strcmp(value,"corpus-walk-core");}
        else if(!strcmp(key,"--model")){bit=2u;model=value;}
        else if(!strcmp(key,"--scheduler")){
            if(explicit_schedule||!lie_schedule_parse(value,&schedule))goto usage;
            explicit_schedule=true;
        }
        else if(!strcmp(key,"--model-vision")){bit=524288u;encoder=value;}
        else if(!strcmp(key,"--image-file")){bit=1048576u;image_path=value;}
        else if(!strcmp(key,"--dir-steering-plan")){bit=UINT64_C(1)<<33;plan_path=value;}
        else if(!strncmp(key,"--dir-steering-",15)){
            bit=!strcmp(key,"--dir-steering-file")?UINT64_C(1)<<30:
                !strcmp(key,"--dir-steering-ffn")?UINT64_C(1)<<31:UINT64_C(1)<<32;
            if(lie_steering_model_option(&steering,key,value)!=1)goto usage;
            steering_supplied=true;
        }
        else if(!strcmp(key,"--output")){bit=4u;output=value;}
        else if(!strcmp(key,"--prompt-file")){bit=8u;prompt_path=value;}
        else if(!strcmp(key,"--tokens-file")){bit=16u;tokens_path=value;}
        else if(!strcmp(key,"--cohort-length")){bit=UINT64_C(1)<<61;if(!lie_cli_uint(value,1,LIE_CORE_MAX_CONTEXT,&cohort_length))goto usage;}
        else if(!strcmp(key,"--cohort-stride")){bit=UINT64_C(1)<<62;if(!lie_cli_uint(value,1,LIE_CORE_MAX_CONTEXT,&cohort_stride))goto usage;}
        else if(!strcmp(key,"--chat-file")){bit=UINT64_C(1)<<46;chat_path=value;}
        else if(!strcmp(key,"--reasoning-effort")){
            bit=UINT64_C(1)<<55;
            if(lie_reasoning_set_effort(&generation_policy.reasoning,value)!=LIE_OK)goto usage;
        }
        else if(!strcmp(key,"--reasoning-answer-reserve")){
            bit=UINT64_C(1)<<60;
            if(!lie_cli_uint(value,0,LIE_CORE_MAX_OUTPUT,&generation_policy.reasoning_answer_reserve))goto usage;
        }
        else if(!strcmp(key,"--reasoning-budget")){
            bit=UINT64_C(1)<<56;
            if(!lie_cli_set_reasoning_budget(&generation_policy.reasoning,value))goto usage;
        }
        else if(!strcmp(key,"--thinking")){
            bit=UINT64_C(1)<<57;
            if(!lie_cli_set_thinking(&generation_policy.reasoning,value))goto usage;
        }
        else if(!strcmp(key,"--prompt-type")){bit=UINT64_C(1)<<51;if(!nb_prompt_key_valid(value))goto usage;prompt_type=value;}
        else if(!strcmp(key,"--prompt-catalog")){bit=UINT64_C(1)<<52;if(!*value)goto usage;prompt_catalog=value;}
        else if(!strcmp(key,"--model-id")){bit=UINT64_C(1)<<47;model_id=value;}
        else if(!strcmp(key,"--context")||!strcmp(key,"--ctx-alloc")){bit=32u;if(!lie_cli_uint(value,128,LIE_CORE_MAX_CONTEXT,&context))goto usage;}
        else if(!strcmp(key,"--ctx-start")){bit=UINT64_C(1)<<48;if(!lie_cli_uint(value,1,LIE_CORE_MAX_CONTEXT,&walk_start))goto usage;}
        else if(!strcmp(key,"--ctx-max")){bit=UINT64_C(1)<<49;if(!lie_cli_uint(value,1,LIE_CORE_MAX_CONTEXT,&walk_max))goto usage;}
        else if(!strcmp(key,"--step-incr")){bit=UINT64_C(1)<<50;if(!lie_cli_uint(value,1,LIE_CORE_MAX_CONTEXT,&walk_step))goto usage;}
        else if(!strcmp(key,"--rope-scaling")){bit=67108864u;if(!lie_rope_profile_parse(value,&rope_profile))goto usage;}
        else if(!strcmp(key,"--chunk")||!strcmp(key,"--prefill-chunk")){bit=64u;if(!lie_cli_uint(value,1,LIE_PREFILL_MAX_CHUNK,&chunk))goto usage;}
        else if(!strcmp(key,"--prefill-capacity")){bit=UINT64_C(1)<<40;if(!lie_cli_uint(value,1,LIE_PREFILL_MAX_CHUNK,&prefill.capacity_tokens))goto usage;}
        else if(!strcmp(key,"--prefill-probe")){bit=UINT64_C(1)<<41;if(strcmp(value,"live")&&strcmp(value,"ram")&&strcmp(value,"ssd"))goto usage;prefill_probe=value;}
        else if(!strcmp(key,"--users")){bit=128u;if(!lie_cli_uint(value,1,LIE_CORE_JOBS,&users))goto usage;}
        else if(!strcmp(key,"--tg")||!strcmp(key,"--gen-tokens")){bit=256u;if(!lie_cli_uint(value,1,LIE_CORE_MAX_OUTPUT,&tg))goto usage;}
        else if(!strncmp(key,"--loop-",7)){
            bit=!strcmp(key,"--loop-detection")?UINT64_C(1)<<42:
                !strcmp(key,"--loop-max-period")?UINT64_C(1)<<43:
                !strcmp(key,"--loop-min-repeats")?UINT64_C(1)<<44:
                !strcmp(key,"--loop-min-tokens")?UINT64_C(1)<<45:0;
            if(!bit||lie_loop_option_set(&loop_options,key,value)!=1)goto usage;
        }
        else if(!strcmp(key,"--repetitions")){bit=512u;if(!lie_cli_uint(value,1,100,&repetitions))goto usage;}
        else if(!strcmp(key,"--warmups")){bit=1024u;if(!lie_cli_uint(value,0,10,&warmups))goto usage;}
        else if(!strcmp(key,"--temperature")){bit=2097152u;if(!real(value,0,2,&request.generation.temperature))goto usage;}
        else if(!strcmp(key,"--top-p")){bit=4194304u;if(!real(value,0,1,&request.generation.top_p)||request.generation.top_p==0)goto usage;}
        else if(!strcmp(key,"--top-k")){unsigned k;bit=268435456u;if(!lie_cli_uint(value,0,INT32_MAX,&k))goto usage;request.generation.top_k=(int32_t)k;}
        else if(!strcmp(key,"--min-p")){bit=536870912u;if(!real(value,0,1,&request.generation.min_p))goto usage;}
        else if(!strcmp(key,"--frequency-penalty")){bit=8388608u;if(!real(value,-2,2,&request.generation.frequency_penalty))goto usage;}
        else if(!strcmp(key,"--presence-penalty")){bit=16777216u;if(!real(value,-2,2,&request.generation.presence_penalty))goto usage;}
        else if(!strcmp(key,"--seed")){bit=33554432u;if(!seed_value(value,&request.generation.seed))goto usage;}
        else if(!strcmp(key,"--timeout-ms")){bit=2048u;if(!lie_cli_uint(value,1,86400000,&timeout))goto usage;}
        else if(!strcmp(key,"--progress-ms")){bit=134217728u;if(!lie_cli_uint(value,0,60000,&progress_ms)||(progress_ms&&progress_ms<100))goto usage;}
        else if(!strcmp(key,"--graphs")){bit=4096u;graphs=value;}
        else if(!strcmp(key,"--kv-cache-ram-mb")){bit=8192u;if(!lie_cache_ram_parse_mb(value,&cache_bytes))goto usage;}
        else if(!strcmp(key,"--restore")){bit=UINT64_C(1)<<54;
            if(strcmp(value,"auto")&&strcmp(value,"replay")&&strcmp(value,"cold")&&strcmp(value,"cache"))goto usage;
            walk_restore=value;}
        else if(!strcmp(key,"--kv-live-session-cache")){bit=UINT64_C(1)<<53;
            if(strcmp(value,"on")&&strcmp(value,"off"))goto usage;
            live_session_cache=!strcmp(value,"on");}
        else if(!strcmp(key,"--kv-disk-dir")){bit=16384u;ssd.directory=value;}
        else if(!strcmp(key,"--kv-disk-space-mb")){unsigned mib;bit=32768u;if(!lie_cli_uint(value,1,1048576,&mib))goto usage;ssd.quota_bytes=(uint64_t)mib*1024u*1024u;}
        else if(!strcmp(key,"--kv-disk-staging-mb")){unsigned mib;bit=65536u;if(!lie_cli_uint(value,1,1048576,&mib))goto usage;ssd.staging_bytes=(uint64_t)mib*1024u*1024u;}
        else if(lie_cache_policy_option(&policy,key,value)!=1)goto usage;
        if(seen&bit)goto usage;
        seen|=bit;
    }
    if(walk&&explicit_schedule)goto usage;
    if(prefill.capacity_tokens&&chunk>prefill.capacity_tokens)goto usage;
    const char *pause=getenv("LIE_BENCH_WALK_PAUSE_MS");
    if(pause&&(!walk||!lie_cli_uint(pause,0,300000,&walk_pause_ms)))goto usage;
    /* Isolated no-cache functional/cold probes keep their declared contract;
     * an explicit CLI/profile cache request is still validated and may refuse. */
    if(cache_bytes==LIE_CACHE_RAM_AUTO&&!(seen&8192u)&&
       !(model_config&&model_config->profile.kv_cache_ram_set)&&
       (probe||(prefill_probe&&strcmp(prefill_probe,"ram"))||
        (walk&&!strcmp(walk_restore,"cold"))))cache_bytes=0;
    if(report_output_drift&&(walk||users<2||!tokens_path||graphs||probe||prefill_probe))goto usage;
    if((cohort_length||cohort_stride)&&(!cohort_length||!cohort_stride||users<2||
       !tokens_path||walk||probe||prefill_probe||chat_path||image_path||
       (uint64_t)cohort_length+tg>context))goto usage;
    if(walk){
        walk_auto=strcmp(walk_restore,"cold")&&strcmp(walk_restore,"cache");
        if(walk_auto){
            if(!(seen&512u))repetitions=1;
            if(!(seen&32u)) {
                if((uint64_t)walk_max+tg+1>LIE_CORE_MAX_CONTEXT)goto usage;
                context=walk_max+tg+1;
                if(context<128)context=128;
            }
            request.eos_policy=LIE_EOS_IGNORE;
            const char *limit=getenv("LIE_BENCH_SNAPSHOT_MAX_BYTES");
            if(limit&&*limit){
                if(!strcmp(limit,"unlimited")||!strcmp(limit,"UNLIMITED")||!strcmp(limit,"inf")||!strcmp(limit,"INF"))
                    walk_checkpoint.limit=UINT64_MAX;
                else {
                    char *end=NULL;errno=0;unsigned long long n=strtoull(limit,&end,10);
                    if(errno||limit[0]=='-'||!end||*end){
                        fputs("Invalid LIE_BENCH_SNAPSHOT_MAX_BYTES; using default 1073741824\n",stderr);
                    }else walk_checkpoint.limit=(uint64_t)n;
                }
            }
            if(getenv("LIE_BENCH_FORCE_SNAPSHOT"))walk_checkpoint.limit=UINT64_MAX;
            if(!strcmp(walk_restore,"replay")||getenv("LIE_BENCH_DISABLE_SNAPSHOT"))walk_checkpoint.limit=0;
        }
        if(!strcmp(walk_restore,"cold")&&(cache_bytes||ssd.directory))goto usage;
        if(!strcmp(walk_restore,"cache")&&!cache_bytes)goto usage;
        if(tg>=context||walk_start>walk_max||walk_max>context-tg||users!=1||
           warmups||repetitions!=1||!tokens_path||prompt_path||chat_path||prompt_type||prompt_catalog||
           probe||prefill_probe||encoder||image_path||plan_path||steering_supplied||
           ssd.directory||(!walk_auto&&cache_bytes&&!policy.enabled)||progress_ms||
           request.generation.temperature!=0||request.eos_policy!=LIE_EOS_IGNORE)
            goto usage;
        for(unsigned frontier=walk_start;;){
            if(++walk_points>512)goto usage;
            if(frontier==walk_max)break;
            frontier+=walk_max-frontier<walk_step?walk_max-frontier:walk_step;
        }
    }else if(seen&((UINT64_C(1)<<48)|(UINT64_C(1)<<49)|(UINT64_C(1)<<50)|(UINT64_C(1)<<54)))goto usage;
    if(steering_supplied&&!steering.file)goto usage;
    if(plan_path&&(!steering.file||probe||!read_schedule(plan_path,steps,&plan)))goto usage;
    if(request.generation.temperature>0&&request.generation.seed<0)goto usage;
    if((prompt_path!=NULL)+(tokens_path!=NULL)+(chat_path!=NULL)+(prompt_type!=NULL)>1)goto usage;
    if(prompt_catalog&&!prompt_type)goto usage;
    if(output&&!strcmp(output,"-")&&graphs)goto usage;
    if(request.eos_policy==LIE_EOS_IGNORE&&(encoder||image_path||probe||chat_path))goto usage;
    if(probe&&(users!=2||warmups||repetitions!=1||cache_bytes||ssd.directory||encoder||image_path||!tokens_path||tg<16||progress_ms))goto usage;
    if(prefill_probe){
        bool live=!strcmp(prefill_probe,"live"),disk=!strcmp(prefill_probe,"ssd");
        if(probe||warmups||repetitions!=1||encoder||image_path||!tokens_path||plan_path||steering_supplied||graphs||progress_ms||
           !prefill.capacity_tokens||prefill.capacity_tokens<=chunk||tg<32||request.generation.temperature!=0||
           request.generation.penalties.set!=0||request.generation.frequency_penalty!=0||request.generation.presence_penalty!=0||request.eos_policy!=LIE_EOS_IGNORE||
           users!=(live?2u:1u)||(live&&(cache_bytes||ssd.directory))||
           (!live&&(disk?(cache_bytes||!ssd.directory):(!cache_bytes||ssd.directory))))goto usage;
    }
    if(image_path&&(!encoder||!*image_path||(!prompt_path&&!prompt_type)))goto usage;
    if(encoder&&!image_path&&!chat_path)goto usage;
    lie_core_options options;lie_core_options_init(&options);
    options.model_path=model;options.context=context;options.vision_model_path=encoder;
    options.mtp_model_path=mtp;options.mtp_draft_tokens=mtp_drafts;
    options.chunk=chunk;options.max_active=users;options.rope_profile=rope_profile;
    options.live_session_cache=live_session_cache;
    options.prefix_cache_bytes=cache_bytes;
    options.ssd=ssd;options.cache_policy=policy;
    options.expert_stream=configured.expert_stream;
    lie_error stream_error={0};
    if(lie_expert_stream_options_validate(&options.expert_stream,&stream_error)!=LIE_OK){
        fprintf(stderr,"%s\n",stream_error.message);return 2;
    }
    if(model_config){
        if(lie_model_config_resolve(model_config,&options,config_error,sizeof(config_error))){
            fprintf(stderr,"Model configuration: %s\n",config_error);return 2;}
        model=options.model_path;mtp=options.mtp_model_path;encoder=options.vision_model_path;
        mtp_drafts=options.mtp_draft_tokens;
    }
    if(embedded_mtp&&!options.mtp_model_path){options.mtp_model_path=options.model_path;mtp=options.model_path;}
    if(!mtp&&mtp_drafts)mtp=model;
    if(frontier_details && (!walk || walk_points!=1 || mtp || cache_bytes ||
        live_session_cache || tg>AR_FRONTIER_MAX || graphs))goto usage;
    /* A request budget does not replace the shared generation policy.
     * Only an explicit --tg overrides it, for either input kind. */
    if(seen&256u)generation_policy.max_output_tokens=tg;
    if(!lie_loop_options_valid(&loop_options))goto usage;
    if(config_check){
        if(!model_config){fputs("--config-check requires --config-dir\n",stderr);return 2;}
        return lie_model_config_print_resolved(stdout,model_config,&options,&prefill,&generation_policy)?1:0;
    }
    if(!build_info){
        unsigned sources=(prompt_path!=NULL)+(tokens_path!=NULL)+(chat_path!=NULL)+(prompt_type!=NULL);
        if(lie_core_options_check(&options,&prefill,false)!=LIE_CORE_OPTIONS_OK||
           !model||!*model||!output||!*output||sources!=1||
           (tg>=context&&(!chat_path||(seen&256u))))goto usage;
    }
    if(chat_path&&!build_info){
        const uint64_t generation_flags=2097152u|4194304u|268435456u|536870912u|
            8388608u|16777216u|33554432u;
        if((seen&generation_flags)||request.eos_policy==LIE_EOS_IGNORE||
           image_path||probe||prefill_probe)goto usage;
        if(!model_id||!*model_id||strlen(model_id)>128||
           !lie_utf8_valid(model_id,strlen(model_id),false))goto usage;
        size_t chat_bytes=0;char *body=read_input(chat_path,&chat_bytes);
        if(!body)goto usage;
        char chat_error[256];bool valid=lie_chat_parse(body,chat_bytes,model_id,&chat,chat_error);
        free(body);
        if(!valid){fprintf(stderr,"Invalid Chat request: %s\n",chat_error);goto usage;}
        chat_owned=true;
        if(chat.max_tokens>generation_policy.max_output_tokens)goto usage;
        if(chat.max_tokens&&!(seen&256u))tg=chat.max_tokens;
        json_object *steering_field=NULL;
        if(!chat.choices||chat.choices>LIE_CORE_JOBS||
           ((seen&128u)&&users!=chat.choices)||chat.stream||chat.background||chat.store||
           (chat.max_tokens&&chat.max_tokens!=tg)||tg>=context||
           json_object_object_get_ex(chat.json_owner,"dir_steering_plan",&steering_field)||
           (chat.generation.temperature>0&&chat.generation.seed<0)||
           (chat.image_count&&!encoder))goto usage;
        users=chat.choices;
        if(!model_config)options.max_active=users;
        lie_chat_core_request(&chat,&request);
        request.max_tokens=tg;
    }
    nb_error catalog_error={{0}};
    if(prompt_type&&!nb_prompt_load(prompt_catalog,prompt_type,&catalog,&catalog_error)){
        fprintf(stderr,"Prompt catalog: %s\n",catalog_error.message);goto usage;}
    /* Chat n and the selected profile can both change the final cohort. */
    if(!explicit_schedule)schedule=lie_schedule_default(users);
    json_object *identity=event("identity");text(identity,"schema","synapse-lie.core-bench.v1");
    if(!walk)text(identity,"scheduler_policy",lie_schedule_name(schedule));
    text(identity,"suite",walk?"corpus-walk-core":"core");
    if(walk){text(identity,"measurement_contract",frontier_details?"core-ar-frontier-v1":
        walk_auto?"core-corpus-walk-v2":cache_bytes?"core-corpus-walk-v1":"core-cold-corpus-walk-v1");
        if(walk_auto){
            text(identity,"temporary_checkpoint_policy",walk_checkpoint.limit?"snapshot-auto":"replay");
            number(identity,"temporary_checkpoint_max_payload_bytes",walk_checkpoint.limit);
            text(identity,"checkpoint_timing","capture and restore/replay excluded from new-suffix PP and TG; retained in job total and separate counters");
        }
        text(identity,"prefill_measurement",walk_auto?
            "new physical tokens after temporary core checkpoint restore or untimed prefix replay":cache_bytes?
            "new physical tokens after exact core cache restore; per-point timing scope is explicit":
            "complete physical prefix from a fresh sequence at every point; no cross-request KV reuse");
        number(identity,"ctx_start",walk_start);number(identity,"ctx_max",walk_max);
        number(identity,"step_incr",walk_step);number(identity,"frontier_count",walk_points);}
    if(walk_pause_ms)number(identity,"between_frontiers_pause_ms",walk_pause_ms);
    text(identity,"execution","shared-reactive-core");
    text(identity,"cohort_kind",cohort_stride?"physical-token-cohort":
         chat_owned&&chat.choices>1?"chat-choices":"independent-users");
    text(identity,"mode",mtp?(encoder?"mtp+vision":"mtp"):(encoder?"vision":"ar"));text(identity,"vision_model",encoder?encoder:"");text(identity,"mtp_model",mtp?mtp:"");number(identity,"mtp_draft_tokens_requested",mtp_drafts);text(identity,"provider",lie_backend_name());text(identity,"build_id",LIE_BUILD_ID);
    if(cohort_stride){
        number(identity,"cohort_prompt_tokens",cohort_length);
        number(identity,"cohort_stride_tokens",cohort_stride);
    }
    if(report_output_drift)text(identity,"output_drift_policy","report");
    text(identity,"ownership",lie_backend_ownership());text(identity,"source_pin",lie_backend_source_pin());
    if(model_config&&model_config->profile.id)text(identity,"model_profile",model_config->profile.id);
    text(identity,"dense_sampling",lie_backend_dense_sampling());
    text(identity,"loop_detection",lie_loop_mode_name(loop_options.mode));
    number(identity,"loop_max_period",loop_options.max_period);number(identity,"loop_min_repeats",loop_options.min_repetitions);
    number(identity,"loop_min_tokens",loop_options.min_tokens);
    lie_reasoning_options reasoning = chat_owned
        ? lie_core_resolve_reasoning(&request, &generation_policy, NULL)
        : generation_policy.reasoning;
    text(identity,"reasoning_mode",reasoning.mode==LIE_THINKING_ON?"on":"off");
    number(identity,"reasoning_effort",reasoning.effort);
    json_object_object_add(identity, "recover_reasoning_eos",
                           json_object_new_boolean(generation_policy.recover_reasoning_eos));
    json_object_object_add(identity,"recover_reasoning_draft_eos",
                           json_object_new_boolean(generation_policy.recover_reasoning_draft_eos));
    json_object_object_add(identity,"close_repeated_reasoning_object",
                           json_object_new_boolean(generation_policy.close_repeated_reasoning_object));
    json_object_object_add(identity,"require_reasoning_object",
                           json_object_new_boolean(generation_policy.require_reasoning_object));
    json_object_object_add(identity,"require_reasoning_answer",
                           json_object_new_boolean(generation_policy.require_reasoning_answer));
    number(identity,"reasoning_budget_tokens",reasoning.budget_tokens);
    number(identity,"reasoning_answer_reserve",generation_policy.reasoning_answer_reserve);
    json_object_object_add(identity,"reasoning_discard_history",json_object_new_boolean(reasoning.discard_history));
    text(identity,"eos_policy",request.eos_policy==LIE_EOS_IGNORE?"ignore":"stop");
    json_object *generation=json_object_new_object();
    nb_real(generation,"temperature",request.generation.temperature);nb_real(generation,"top_p",request.generation.top_p);
    nb_num(generation,"top_k",request.generation.top_k);nb_real(generation,"min_p",request.generation.min_p);
    nb_real(generation,"frequency_penalty",request.generation.frequency_penalty);nb_real(generation,"presence_penalty",request.generation.presence_penalty);
    lie_penalty_options penalties;
    if(!lie_penalty_options_resolve(NULL,&request.generation.penalties,&penalties))goto usage;
    nb_real(generation,"repeat_penalty",penalties.repeat_penalty);nb_num(generation,"repeat_last_n",penalties.repeat_last_n);
    nb_real(generation,"dry_multiplier",penalties.dry.multiplier);nb_real(generation,"dry_base",penalties.dry.base);
    nb_num(generation,"dry_allowed_length",penalties.dry.allowed_length);nb_num(generation,"dry_penalty_last_n",penalties.dry.penalty_last_n);
    json_object *breakers=json_object_new_array();
    for(size_t i=0;i<penalties.breaker_count;++i)json_object_array_add(breakers,json_object_new_string(penalties.breakers[i]));
    json_object_object_add(generation,"dry_sequence_breakers",breakers);
    nb_num(generation,"seed",request.generation.seed);json_object_object_add(identity,"generation",generation);
    json_object *directions=json_object_new_object();
    json_object_object_add(directions,"requested",json_object_new_boolean(steering.file!=NULL));
    nb_real(directions,"ffn",steering.file?steering.defaults.ffn:0);
    nb_real(directions,"attention",steering.file?steering.defaults.attention:0);
    number(directions,"vector_budget_bytes",steering.vector_budget_bytes);
    json_object_object_add(directions,"schedule",schedule_json(plan_path?&plan:NULL));
    json_object_object_add(identity,"steering",directions);
    json_object_object_add(identity,"synthetic",json_object_new_boolean(lie_backend_is_synthetic()));
    text(identity,"scope","core client submit through confirmed output; per-job executor durations overlap in batches; cache transfer timing is separate; no HTTP");
    text(identity,"cache_policy",ssd.directory?(cache_bytes?"ram+ssd":"ssd"):(cache_bytes?"ram":"off"));
    text(identity,"cache_budget_mode",cache_bytes==LIE_CACHE_RAM_AUTO?"auto":cache_bytes?"explicit":"off");
    if(cache_bytes==LIE_CACHE_RAM_AUTO)json_object_object_add(identity,"prefix_cache_bytes",NULL);
    else number(identity,"prefix_cache_bytes",cache_bytes);
    json_object_object_add(identity,"live_session_cache",json_object_new_boolean(live_session_cache));
    text(identity,"cache_retention_policy",LIE_CACHE_UTILITY?"ds4-time-token-byte-utility-v1":"lru");
    json_object_object_add(identity,"checkpoint_compression",json_object_new_boolean(lie_state_compression_enabled()));
    text(identity,"checkpoint_codec",lie_state_compression_codec());
    text(identity,"state_format",lie_backend_state_format());
    text(identity,"checkpoint_policy",policy.enabled?"ds4":"legacy");
    number(identity,"cache_min_tokens",policy.min_tokens);number(identity,"cache_cold_max_tokens",policy.cold_max_tokens);
    number(identity,"cache_continued_tokens",policy.continued_interval_tokens);number(identity,"cache_trim_tokens",policy.boundary_trim_tokens);
    number(identity,"cache_align_tokens",policy.boundary_align_tokens);
    json_object_object_add(identity,"cache_text_prefix",json_object_new_boolean(policy.text_prefix));
    json_object_object_add(identity,"cache_capture_finish",json_object_new_boolean(policy.capture_finish));
    number(identity,"ssd_quota_bytes",ssd.quota_bytes);number(identity,"ssd_staging_bytes",ssd.staging_bytes);
    number(identity,"context_capacity",context);number(identity,"prefill_chunk",chunk);number(identity,"prefill_capacity",prefill.capacity_tokens?prefill.capacity_tokens:chunk);number(identity,"users",users);
    text(identity,"rope_scaling",lie_rope_profile_name(rope_profile));
    number(identity,"output_limit",tg);number(identity,"warmups",warmups);number(identity,"repetitions",repetitions);
    number(identity,"progress_interval_ms",progress_ms);
    json_object_object_add(identity,"diagnostics_enabled",json_object_new_boolean(diagnostics));
    if(prompt_type)nb_prompt_identity(identity,prompt_type,&catalog);
    if(build_info){int rc=emit(stdout,identity)?0:1;nb_prompt_free(&catalog);return rc;}
    request.max_tokens=tg;
    size_t bytes=prompt_type?catalog.bytes:0;int32_t *ids=NULL;
    char *data=prompt_type?catalog.text:chat_owned?NULL:read_input(prompt_path?prompt_path:tokens_path,&bytes);
    if(prompt_type)catalog.text=NULL; /* The existing input lifetime owns it. */
    if(!chat_owned&&!data){json_object_put(identity);goto usage;}
    if(prompt_path||prompt_type){request.kind=LIE_INPUT_TEXT;request.text=data;request.text_bytes=bytes;
        if(!lie_utf8_valid(data,bytes,false)){free(data);json_object_put(identity);goto usage;}}
    else if(tokens_path){
        json_tokener *t=json_tokener_new_ex(4);if(!t){free(data);json_object_put(identity);return 1;}
        json_tokener_set_flags(t,JSON_TOKENER_STRICT);json_object *array=json_tokener_parse_ex(t,data,(int)bytes+1);
        size_t end=json_tokener_get_parse_end(t);while(end<bytes&&(data[end]==' '||data[end]=='\n'||data[end]=='\r'||data[end]=='\t'))++end;
        bool valid=json_tokener_get_error(t)==json_tokener_success&&(end==bytes||end==bytes+1)&&json_object_is_type(array,json_type_array);
        size_t n=valid?json_object_array_length(array):0;
        /* Bound a cohort by its last slice. The source corpus can exceed one context. */
        valid=valid&&n>0&&(cohort_stride ?
             (uint64_t)(users-1)*cohort_stride+cohort_length<=n : n<=context-tg);
        if(valid){ids=malloc(n*sizeof(*ids));valid=ids!=NULL;}
        for(size_t i=0;valid&&i<n;++i){json_object *v=json_object_array_get_idx(array,i);int64_t value=json_object_get_int64(v);
            valid=json_object_is_type(v,json_type_int)&&value>=0&&value<=INT32_MAX;if(valid)ids[i]=(int32_t)value;}
        json_object_put(array);json_tokener_free(t);
        if(!valid||(walk&&n<walk_max)){free(ids);free(data);json_object_put(identity);goto usage;}
        request.kind=LIE_INPUT_TOKENS;request.tokens=ids;request.token_count=cohort_stride?cohort_length:n;
        if(prefill_probe&&n<=chunk){free(ids);free(data);json_object_put(identity);goto usage;}
    }
    text(identity,"input_kind",chat_owned?(chat.image_count?"chat-messages-with-image":"chat-messages"):
        image_path?"messages-with-image":(prompt_path||prompt_type)?"raw-text":
        cohort_stride?"physical-token-cohort":"physical-tokens");
    if(chat_owned)text(identity,"model_id",model_id);
    if(chat_owned&&chat.image_count){
        json_object *images=json_object_new_array();
        if(!images){json_object_put(identity);goto usage;}
        for(size_t i=0;i<chat.image_count;++i){
            char digest[65];
            if(!nb_hash(chat.images[i].data,chat.images[i].bytes,digest)){
                json_object_put(images);json_object_put(identity);goto usage;
            }
            json_object *item=json_object_new_object();
            text(item,"sha256",digest);number(item,"bytes",chat.images[i].bytes);
            number(item,"format",chat.images[i].format);
            number(item,"message_index",chat.images[i].message_index);
            number(item,"text_offset",chat.images[i].text_offset);
            json_object_array_add(images,item);
        }
        json_object_object_add(identity,"image_inputs",images);
    }
    json_object_object_add(identity,"reactive_probe",json_object_new_boolean(probe));
    if(prefill_probe){text(identity,"prefill_probe",prefill_probe);text(identity,"scope","functional prefill qualification; timings are observations only, not a performance benchmark");}
    struct sigaction sa={0};sa.sa_handler=stop_signal;sigemptyset(&sa.sa_mask);
    if(sigaction(SIGINT,&sa,NULL)||sigaction(SIGTERM,&sa,NULL)){free(ids);free(data);json_object_put(identity);if(chat_owned)lie_chat_free(&chat);return 1;}
    if(progress_ms){struct sigaction pipe_action={0};pipe_action.sa_handler=SIG_IGN;sigemptyset(&pipe_action.sa_mask);
        if(sigaction(SIGPIPE,&pipe_action,NULL)){free(ids);free(data);json_object_put(identity);if(chat_owned)lie_chat_free(&chat);return 1;}}
    int fd=!strcmp(output,"-") ? fcntl(STDOUT_FILENO,F_DUPFD_CLOEXEC,0)
                              : open(output,O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
    if(fd<0){perror("exclusive core benchmark output");free(ids);free(data);json_object_put(identity);if(chat_owned)lie_chat_free(&chat);return 1;}
    FILE *f=fdopen(fd,"w");if(!f){close(fd);free(ids);free(data);json_object_put(identity);if(chat_owned)lie_chat_free(&chat);return 1;}
    int code=1;lie_core *core=NULL;char error[256]="core benchmark failed";witness w[LIE_CORE_JOBS]={0};
    ar_frontier_details *frontiers=NULL;
    witness *walk_w=NULL;
    char *encoded=NULL;lie_image_input image={0};lie_chat_message message={0};
    if(image_path){
        size_t image_bytes=0;encoded=read_input(image_path,&image_bytes);
        image=(lie_image_input){.data=(const unsigned char *)encoded,.bytes=image_bytes,.format=LIE_IMAGE_PNG};
        lie_image_dimensions dimensions;
        if(lie_image_inspect(&image,&dimensions,NULL)!=LIE_OK){image.format=LIE_IMAGE_JPEG;
            if(lie_image_inspect(&image,&dimensions,NULL)!=LIE_OK){snprintf(error,256,"invalid PNG/JPEG image header or budget");emit(f,identity);goto done;}}
        char image_hash[65];if(!nb_hash(encoded,image_bytes,image_hash)){emit(f,identity);goto done;}
        text(identity,"image_sha256",image_hash);number(identity,"image_bytes",image_bytes);
        message=(lie_chat_message){LIE_CHAT_USER,data,bytes};image.text_offset=bytes;
        request.kind=LIE_INPUT_MESSAGES;request.text=NULL;request.text_bytes=0;
        request.chat.messages=&message;request.chat.count=1;request.images=&image;request.image_count=1;
        request.chat.reasoning.mode=LIE_THINKING_OFF;
    }
    if(!emit(f,identity))goto done;
    uint64_t started=now();
    core=lie_core_create_prefill(&options,&prefill,steering.file?&steering:NULL);
    if(core&&!walk&&lie_core_set_schedule_mode(core,schedule,NULL)!=LIE_OK){
        snprintf(error,256,"core scheduler policy unavailable");goto done;}
    if(core&&lie_core_set_loop_policy(core,&loop_options,NULL)!=LIE_OK){
        snprintf(error,256,"core loop policy unavailable");goto done;}
    if(core&&lie_core_set_generation_policy(core,&generation_policy,NULL)!=LIE_OK){
        snprintf(error,256,"core generation policy unavailable");goto done;}
    if(core&&diagnostics&&lie_core_diagnostics_enable(core,true,NULL)!=LIE_OK){snprintf(error,256,"core diagnostics unavailable");goto done;}
    if(!started||!core||!wait_core(core,LIE_READY,started+(uint64_t)timeout*1000000u)){
        snprintf(error,256,"core readiness failed");
        if(core){lie_core_info info;lie_core_snapshot(core,&info);
            if(info.error[0])snprintf(error,256,"core readiness failed: %.220s",info.error);}
        goto done;
    }
    if(frontier_details){
        frontiers=calloc(1,sizeof(*frontiers));
        const lie_core_sampling_observer observer={LIE_CORE_SAMPLING_OBSERVER_ABI,
            sizeof(observer),4u*tg,capture_ar_frontier,frontiers};
        if(!frontiers){snprintf(error,256,"AR frontier allocation failed");goto done;}
        frontiers->limit=tg;
        if(lie_core_sampling_observer_configure(core,&observer,NULL)!=LIE_OK){
            snprintf(error,256,"AR frontier observation unavailable");goto done;
        }
    }
    json_object *ready=event("core_ready");number(ready,"load_to_ready_ns",now()-started);
    if(!walk){
        lie_schedule_info observed;
        lie_schedule_info_init(&observed);
        if(lie_core_schedule_snapshot(core,&observed,NULL)!=LIE_OK||observed.mode!=schedule){
            json_object_put(ready);snprintf(error,256,"core scheduler policy mismatch");goto done;}
        text(ready,"scheduler_policy",lie_schedule_name(observed.mode));
    }
    lie_kernel_plan_info kernel_plan;lie_kernel_plan_info_init(&kernel_plan);
    json_object *kernel_view=NULL;
    if(lie_core_kernel_plan_snapshot(core,&kernel_plan,NULL)==LIE_OK)
        kernel_view=lie_kernel_plan_json(&kernel_plan);
    if(!kernel_view){json_object_put(ready);snprintf(error,256,"kernel plan snapshot unavailable");goto done;}
    json_object_object_add(ready,"kernel_plan",kernel_view);
    lie_core_expert_stream_info expert;
    lie_core_expert_stream_info_init(&expert);
    json_object *expert_view = lie_core_expert_stream_snapshot(core,&expert,NULL)==LIE_OK
        ? lie_expert_stream_json(&expert) : NULL;
    if(!expert_view){json_object_put(ready);snprintf(error,256,"expert streaming snapshot unavailable");goto done;}
    json_object_object_add(ready,"expert_stream",expert_view);
    lie_steering_model_info admitted={.abi_version=LIE_STEERING_MODEL_ABI,.struct_bytes=sizeof(admitted)};
    if(lie_core_steering_snapshot(core,&admitted,NULL)!=LIE_OK){json_object_put(ready);snprintf(error,256,"steering admission snapshot failed");goto done;}
    json_object *bank=json_object_new_object();char file_hash[65]={0},scope_hash[65]={0};
    if(admitted.admitted)for(unsigned k=0;k<32;++k){snprintf(file_hash+2*k,3,"%02x",admitted.bank.file_sha256[k]);snprintf(scope_hash+2*k,3,"%02x",admitted.bank.scope_sha256[k]);}
    json_object_object_add(bank,"admitted",json_object_new_boolean(admitted.admitted));
    nb_real(bank,"ffn",admitted.defaults.ffn);nb_real(bank,"attention",admitted.defaults.attention);
    number(bank,"host_vector_bytes",admitted.bank.bytes);number(bank,"device_vector_bytes",admitted.device_vector_bytes);
    text(bank,"bank_file_sha256",file_hash);text(bank,"bank_scope_sha256",scope_hash);
    text(bank,"scope","model_admission_vector_data_excludes_allocator_overhead_and_workspaces");
    json_object_object_add(ready,"steering",bank);if(!emit(f,ready))goto done;
    if(prefill_probe){
        if(!strcmp(prefill_probe,"live")){
            if(!sample(core,&request,1,false,0,false,timeout,0,NULL,w,NULL,f,error)||
               !reactive_probe(core,&request,tg,timeout,mtp!=NULL,w,f,error)||
               !prefill_cancel_probe(core,&request,timeout,f,error)||
               !sample(core,&request,1,false,1,false,timeout,0,NULL,w,NULL,f,error))goto done;
        }else if(!prefill_cache_probe(core,&request,prefill_probe,timeout,w,f,error))goto done;
        json_object *proof=event("prefill_probe_complete");text(proof,"mode",prefill_probe);
        json_object_object_add(proof,"synthetic",json_object_new_boolean(lie_backend_is_synthetic()));
        number(proof,"prompt_tokens",w[0].count);number(proof,"output_tokens",w[0].output_count);
        json_object_object_add(proof,"baseline_output_ids",ids_json(w[0].output,w[0].output_count));
        if(!emit(f,proof))goto done;
    }else if(probe){if(!reactive_probe(core,&request,tg,timeout,mtp!=NULL,NULL,f,error))goto done;}
    else if(walk){
        walk_w=calloc(walk_points,sizeof(*walk_w));
        if(!walk_w){snprintf(error,sizeof(error),"walk witness allocation failed");goto done;}
        unsigned frontier=walk_start,depth=0;
        for(unsigned point=0;point<walk_points;++point){
            lie_core_request prefix=request;prefix.token_count=frontier;
            lie_job_info result={0};
            walk_checkpoint.capture=point+1<walk_points;
            if(!sample_impl(core,&prefix,1,false,point,false,timeout,0,NULL,&walk_w[point],&result,f,error,
                            walk_auto?&walk_checkpoint:NULL,false,0))goto done;
            unsigned expected_prefix=(walk_auto||cache_bytes)?depth:0;
            uint64_t pp_ns=walk_auto?result.checkpoint_prefill_ns:result.prefill_ns;
            uint64_t tg_ns=walk_auto?result.checkpoint_decode_ns:result.decode_ns;
            if(!result.timing_valid||result.cached_tokens+result.checkpoint_replayed_tokens!=expected_prefix||
               result.prefill_tokens!=frontier-expected_prefix||!pp_ns||!tg_ns||
               result.output_tokens!=tg){
                snprintf(error,sizeof(error),"core corpus frontier/cache witness failed at %u",frontier);goto done;
            }
            json_object *row=event("walk_point");number(row,"point",point);
            number(row,"prompt_tokens",frontier);number(row,"cached_tokens",result.cached_tokens);
            number(row,"prefill_tokens",result.prefill_tokens);number(row,"output_tokens",result.output_tokens);
            number(row,"prefill_ns",pp_ns);number(row,"decode_ns",tg_ns);
            if(walk_auto){
                text(row,"restore_method",!depth?"none":result.cached_tokens?"snapshot":"replay");
                number(row,"replayed_tokens",result.checkpoint_replayed_tokens);
                number(row,"replay_ns",result.checkpoint_replay_ns);
                number(row,"snapshot_payload_bytes",result.checkpoint_payload_bytes);
                number(row,"checkpoint_capture_ns",result.checkpoint_capture_ns);
                number(row,"checkpoint_restore_ns",result.checkpoint_restore_ns);
                walk_checkpoint.resume=walk_checkpoint.next;walk_checkpoint.next=NULL;
            }
            text(row,"prefill_scope",walk_auto?"core_sync_elapsed":result.prefill_timing_scope==LIE_TIMING_PREPARED_PHASES?"prepared_phase_elapsed":"completed_executor_calls");
            json_object_object_add(row,"prefill_tps",json_object_new_double((double)result.prefill_tokens*1e9/pp_ns));
            json_object_object_add(row,"decode_tps",json_object_new_double((double)result.output_tokens*1e9/tg_ns));
            if(!emit(f,row)){snprintf(error,sizeof(error),"core corpus report write failed");goto done;}
            /* The completed job has retired. The checkpoint remains owned by the walk. */
            if(walk_pause_ms&&point+1<walk_points&&!walk_pause(f,point,frontier,walk_pause_ms)){
                snprintf(error,sizeof(error),"core corpus pause interrupted or failed");goto done;
            }
            depth=frontier;
            frontier+=walk_max-frontier<walk_step?walk_max-frontier:walk_step;
        }
    }else for(unsigned rep=0;rep<warmups+repetitions;++rep)
        if(!sample_impl(core,&request,users,chat_owned&&chat.choices>1,rep,rep<warmups,timeout,
                        progress_ms,plan_path?&plan:NULL,w,NULL,f,error,NULL,report_output_drift,cohort_stride))goto done;
    if(options.expert_stream.enabled) {
        if(lie_core_expert_stream_snapshot(core,&expert,NULL)!=LIE_OK) {
            snprintf(error,256,"final expert streaming snapshot unavailable");goto done;
        }
        json_object *view=lie_expert_stream_json(&expert),*row=event("expert_stream_summary");
        if(!view || !row) {json_object_put(view);json_object_put(row);snprintf(error,256,"expert streaming summary unavailable");goto done;}
        json_object_object_add(row,"expert_stream",view);
        if(!emit(f,row)) {snprintf(error,256,"expert streaming summary write failed");goto done;}
    }
    if(kernel_plan.supported) {
        lie_kernel_plan_info final_plan;lie_kernel_plan_info_init(&final_plan);
        if(lie_core_kernel_plan_snapshot(core,&final_plan,NULL)!=LIE_OK) {
            snprintf(error,256,"final kernel dispatch snapshot unavailable");goto done;
        }
        json_object *dispatch=event("kernel_dispatch");
        json_object *view=lie_kernel_plan_json(&final_plan);
        if(!dispatch || !view) {
            if(dispatch)json_object_put(dispatch);
            if(view)json_object_put(view);
            snprintf(error,256,"final kernel dispatch projection unavailable");goto done;
        }
        json_object_object_add(dispatch,"kernel_plan",view);
        if(!emit(f,dispatch)){snprintf(error,256,"final kernel dispatch write failed");goto done;}
    }
    code=0;
done:
    if(core){lie_core_stop(core);if(!wait_core(core,LIE_STOPPED,0)){
        lie_core_info info;lie_core_snapshot(core,&info);
        if(!code)snprintf(error,sizeof(error),"core shutdown retained resources: %.210s",info.error);
        code=1; /* Failed owner remains alive until this process exits. */
    }else {
        lie_core_info info;lie_core_snapshot(core,&info);
        if(info.error[0]){
            if(!code)snprintf(error,sizeof(error),"core shutdown failed: %.230s",info.error);
            code=1;
        }
        if(ssd.directory){json_object *store=event("ssd_drained");
            number(store,"writes",info.ssd.writes);number(store,"errors",info.ssd.errors);number(store,"disk_bytes",info.ssd.disk_bytes);
            number(store,"evictions",info.ssd.evictions);number(store,"skipped",info.ssd.skipped);
            number(store,"allocated_bytes",info.ssd.allocated_bytes);number(store,"entries",info.ssd.entries);
            number(store,"write_ns",info.ssd.write_ns);number(store,"pending",info.ssd.pending);if(!emit(f,store))code=1;}
        if(frontiers){
            lie_core_sampling_info observed={.abi_version=LIE_CORE_SAMPLING_OBSERVER_ABI,
                .struct_bytes=sizeof(observed)};
            if(lie_core_sampling_observer_snapshot(core,&observed,NULL)!=LIE_OK ||
                !emit_ar_frontiers(f,frontiers,&observed,walk_w?walk_w[0].output:NULL,
                    walk_w?walk_w[0].output_count:0,walk_start)){
                if(!code)snprintf(error,256,"AR frontier capture or output identity incomplete");
                code=1;
            }
        }
        lie_core_destroy(core);
        free(frontiers);
    }}
    json_object *end=event(code?"failed":"complete");number(end,"exit_code",code);if(code)text(end,"error",error);
    bool written=emit(f,end);if(fclose(f)||!written)code=1;
    free(encoded);
    for(unsigned i=0;i<LIE_CORE_JOBS;++i){free(w[i].prompt);free(w[i].output);}
    for(unsigned i=0;i<walk_points&&walk_w;++i){free(walk_w[i].prompt);free(walk_w[i].output);}
    lie_core_checkpoint_release(&walk_checkpoint.resume);
    lie_core_checkpoint_release(&walk_checkpoint.next);
    free(walk_w);free(ids);free(data);
    if(chat_owned)lie_chat_free(&chat);
    if(!code&&graphs)code=lie_bench_graphs(output,graphs,NULL);
    return code;
usage:
    nb_prompt_free(&catalog);
    if(chat_owned)lie_chat_free(&chat);
    fputs("Invalid core benchmark arguments; use --suite core --help\n",stderr);return 2;
}
