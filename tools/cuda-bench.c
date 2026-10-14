/* SPDX-License-Identifier: MIT */
/* Physical-token CUDA benchmark client over the shared C17 generator. */
#include "lie/cuda_qwen_execution.h"
#include "lie/cuda_memory_live.h"
#include "lie/cache_extent.h"
#include "lie/qwen_draft_weights.h"
#include "lie/row_read.h"
#include "lie/token_ids.h"
#include "lie/original_artifacts.h"
#include "lie/cuda_qwen_weight_loading.h"
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
#include "lie/qwen_capacity.h"
#endif
#ifdef LIE_CUDA_COLLECTIVE
#include "lie/cuda_qwen_collective.h"
#include "lie/cuda_qwen_requests.h"
#include "lie/cuda_qwen_warm.h"
#include "lie/grammar_request.h"
#include "lie/grammar_constraint.h"
#include "lie/cuda_qwen_serial_engine.h"
#endif
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#ifndef LIE_SESSION_STUB
#include <cuda_runtime_api.h>
#endif
#define BENCH_USERS 8u
#define BENCH_CONTEXT 1048576u
#define BENCH_OUTPUT 4096u
#define BENCH_TRIALS 128u
#define MIB UINT64_C(1048576)
#ifdef LIE_MODELOPT_BENCH
int lie_modelopt_bench_main(int argc,char **argv);
#endif
#ifdef LIE_ANTIREZ_Q2_BENCH
int lie_antirez_q2_bench_main(int argc,char **argv);
#endif
static volatile sig_atomic_t interrupted;
static void stop(int sig) { (void)sig; interrupted=1; }
static uint64_t now_ns(void) {
    struct timespec t;
    if(clock_gettime(CLOCK_MONOTONIC,&t))return 0;
    return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}
struct weight_loading {uint64_t started_ns;uint32_t timeout;};
static lie_status weight_loading_before(void *context,lie_cuda_qwen_weight_load_phase phase,uint32_t ordinal,lie_error *e) {
    (void)phase;(void)ordinal;const struct weight_loading *w=context;uint64_t now=now_ns();
    if(!now) {if(e)snprintf(e->message,sizeof(e->message),"Cannot observe the weight-loading clock");return LIE_BACKEND_FAILED;}
    if(interrupted || now-w->started_ns>(uint64_t)w->timeout*1000000000) {
        if(e)snprintf(e->message,sizeof(e->message),"Weight loading was cancelled or exceeded its deadline");
        return LIE_CANCELLED;
    }
    return LIE_OK;
}
struct bench_options {
    const char *model,*tokens,*output,*grammar_tokenizer_info,*grammar_spec_file,*grammar_fields_file;
    const char *draft_ids_file;
    const char *marker_openers_file,*marker_assistant_file;
    const char *original_artifacts_directory;
    lie_original_artifacts_view artifacts;
    int32_t *marker_openers_ids,*marker_assistant_ids;
    uint32_t marker_opener_count,marker_assistant_count;
    uint32_t context,chunk,outputs,users,kv_bits,timeout,plan_only,ignore_eos,keep_prefill_logits,io_workers,io_workers_explicit;
    uint32_t resident,warmups,repetitions,host_sampling,original_gdn,draft,mtp_copy,logprobs,logprob_top;
    uint32_t stagger_after_first_output;
    uint64_t budget;
    double decode_share,confidence;
    lie_sampling sampling;
    uint32_t grammar_enabled,grammar_kind,grammar_typed;
    uint32_t mtp_depth,draft_prefix;
    uint32_t graphs,prefix_reuse,chunk_explicit,ple_on_ssd,ple_future;
    lie_qwen_draft_selection_kind draft_selection;
    int32_t grammar_think_end;
};
/* Benchmark arrival control, shared by both collective clients. A request
 * held until the first output is not yet in Scheduler.waiting and must not
 * make MultiDecoder._fill yield before it arrives. */
#ifdef LIE_CUDA_COLLECTIVE
static int bench_user_arrived(const struct bench_options *o,uint32_t user,uint32_t first_outputs,uint32_t first_done) {
    /* A failed or terminal first request cannot emit another token. Release
     * the remaining queued requests so the bounded trial can retire. */
    return !o->stagger_after_first_output || user==0 || first_outputs!=0 || first_done!=0;
}
#endif
#ifdef LIE_CUDA_COLLECTIVE
static lie_status serial_client_storage(const struct bench_options *,const lie_qwen_mlx_config *,uint64_t *,lie_error *);
#endif
static int integer(const char *s,uint64_t maximum,uint64_t *out) {
    if(!s || !*s)return 0;
    uint64_t n=0;
    for(;*s;++s) {
        if(*s<'0' || *s>'9' || n>maximum/10 || (n==maximum/10 && (unsigned)(*s-'0')>maximum%10))return 0;
        n=n*10+(unsigned)(*s-'0');
    }
    *out=n;return 1;
}
static int real(const char *s,double *out) {
    if(!s || !*s || strspn(s,"0123456789+-.eE")!=strlen(s))return 0;
    char *end;errno=0;double n=strtod(s,&end);
    if(errno || *end || !isfinite(n))return 0;
    *out=n;return 1;
}
static int options(int argc,char **argv,struct bench_options *out) {
    struct bench_options o={.output="-",.context=8192,.chunk=256,.outputs=32,.users=1,.kv_bits=8,.timeout=600,.io_workers=16,.repetitions=1,.confidence=.7,.sampling={1234,1,.95,20},.grammar_think_end=-1,.mtp_depth=6,.graphs=1
#ifdef LIE_CUDA_COLLECTIVE
        ,.original_gdn=2 /* The patched MLX recipe selects MultiDecoder at C1. */
#endif
    };
    const char *copy_environment=getenv("TENSORFOLD_MTP_COPY");o.mtp_copy=copy_environment && !strcmp(copy_environment,"1");
    uint32_t share_requested=0,grammar_think_requested=0,draft_vocab_requested=0,serial_requested=0,ple_storage_explicit=0;
    for(int i=1;i<argc;++i) {
        const char *key=argv[i];
        if(!strcmp(key,"--prefill-heads")) { o.keep_prefill_logits=1;continue; }
        if(!strcmp(key,"--plan-only")) { o.plan_only=1;continue; }
        if(!strcmp(key,"--ignore-eos")) { o.ignore_eos=1;continue; }
        if(!strcmp(key,"--stagger-after-first-output")) { o.stagger_after_first_output=1;continue; }
        if(!strcmp(key,"--ple-on-ssd")) { if(ple_storage_explicit && !o.ple_on_ssd)return 0;o.ple_on_ssd=1;ple_storage_explicit=1;continue; }
        if(!strcmp(key,"--ple-on-ram")) { if(ple_storage_explicit && o.ple_on_ssd)return 0;o.ple_on_ssd=0;ple_storage_explicit=1;continue; }
        if(++i==argc)return 0;
        const char *v=argv[i];uint64_t n;
        if(!strcmp(key,"--model"))o.model=v;
        else if(!strcmp(key,"--tokens"))o.tokens=v;
        else if(!strcmp(key,"--output"))o.output=v;
        else if(!strcmp(key,"--original-artifacts"))o.original_artifacts_directory=v;
        else if(!strcmp(key,"--grammar-tokenizer-info"))o.grammar_tokenizer_info=v;
        else if(!strcmp(key,"--grammar-spec"))o.grammar_spec_file=v;
        else if(!strcmp(key,"--grammar-fields")){o.grammar_fields_file=v;o.grammar_enabled=1;}
        else if(!strcmp(key,"--marker-openers")){o.marker_openers_file=v;serial_requested=1;}
        else if(!strcmp(key,"--marker-assistant")){o.marker_assistant_file=v;serial_requested=1;}
        else if(!strcmp(key,"--prefix-cache")){if(!strcmp(v,"reuse"))o.prefix_reuse=1;else if(!strcmp(v,"fresh"))o.prefix_reuse=0;else return 0;serial_requested=1;}
        else if(!strcmp(key,"--grammar-kind")) {
            static const char *const names[]={"json","json_schema","regex","choice","grammar"};uint32_t k=0;
            while(k<5 && strcmp(v,names[k]))++k;
            if(k==5)return 0;
            o.grammar_kind=k;
            o.grammar_enabled=1;
            o.grammar_typed=1;
        }
        else if(!strcmp(key,"--grammar-think-end")) {
            if(!strcmp(v,"-1"))o.grammar_think_end=-1;
            else {if(!integer(v,INT32_MAX,&n))return 0;o.grammar_think_end=(int32_t)n;}
            grammar_think_requested=1;
        }
        else if(!strcmp(key,"--temperature")) { if(!real(v,&o.sampling.temperature))return 0; }
        else if(!strcmp(key,"--decode-share")) { if(!real(v,&o.decode_share) || o.decode_share<0)return 0;share_requested=1; }
        else if(!strcmp(key,"--mode")) {if(!strcmp(v,"mtp"))o.draft=1;else if(!strcmp(v,"ar"))o.draft=0;else return 0;}
        else if(!strcmp(key,"--mtp-depth")){if(!integer(v,15,&n))return 0;o.mtp_depth=(uint32_t)n;}
        else if(!strcmp(key,"--draft-vocab")) {
            if(draft_vocab_requested)return 0;
            draft_vocab_requested=1;
            if(!strcmp(v,"default"))o.draft_selection=LIE_QWEN_DRAFT_DEFAULT;
            else if(!strcmp(v,"all"))o.draft_selection=LIE_QWEN_DRAFT_ALL;
            else {if(!integer(v,UINT32_MAX,&n))return 0;o.draft_selection=LIE_QWEN_DRAFT_PREFIX;o.draft_prefix=(uint32_t)n;}
        }
        else if(!strcmp(key,"--draft-vocab-file")) {
            if(draft_vocab_requested || !*v)return 0;
            draft_vocab_requested=1;o.draft_selection=LIE_QWEN_DRAFT_IDS;o.draft_ids_file=v;
        }
        else if(!strcmp(key,"--mtp-confidence")) {if(!real(v,&o.confidence) || o.confidence<0 || o.confidence>1)return 0;}
        else if(!strcmp(key,"--top-p")) { if(!real(v,&o.sampling.top_p) || o.sampling.top_p<0 || o.sampling.top_p>1)return 0; }
        else if(!strcmp(key,"--seed")) { if(!integer(v,UINT64_MAX,&o.sampling.seed))return 0; }
        else if(!strcmp(key,"--sampling")) { if(!strcmp(v,"host"))o.host_sampling=1;else if(!strcmp(v,"device"))o.host_sampling=0;else return 0; }
        else if(!strcmp(key,"--gdn-flow")) {if(!strcmp(v,"original"))o.original_gdn=1;else if(!strcmp(v,"eager"))o.original_gdn=0;
#ifdef LIE_CUDA_COLLECTIVE
            else if(!strcmp(v,"collective"))o.original_gdn=2;
            else if(!strcmp(v,"serial"))o.original_gdn=3;
#endif
            else return 0;}
        else {
            if(!integer(v,UINT32_MAX,&n))return 0;
            if(!strcmp(key,"--context"))o.context=(uint32_t)n;
            else if(!strcmp(key,"--chunk")){o.chunk=(uint32_t)n;o.chunk_explicit=1;}
            else if(!strcmp(key,"--output-tokens"))o.outputs=(uint32_t)n;
            else if(!strcmp(key,"--concurrency"))o.users=(uint32_t)n;
            else if(!strcmp(key,"--kv-bits"))o.kv_bits=(uint32_t)n;
            else if(!strcmp(key,"--io-workers")){o.io_workers=(uint32_t)n;o.io_workers_explicit=1;}
            else if(!strcmp(key,"--warmups")) { o.warmups=(uint32_t)n;o.resident=1; }
            else if(!strcmp(key,"--repetitions")) { o.repetitions=(uint32_t)n;o.resident=1; }
            else if(!strcmp(key,"--timeout"))o.timeout=(uint32_t)n;
            else if(!strcmp(key,"--top-k"))o.sampling.top_k=(uint32_t)n;
            else if(!strcmp(key,"--mtp-copy")) {if(n>1)return 0;o.mtp_copy=(uint32_t)n;}
            else if(!strcmp(key,"--logprobs")) {o.logprobs=1;o.logprob_top=(uint32_t)n;}
            else if(!strcmp(key,"--graphs")) {if(n>1)return 0;o.graphs=(uint32_t)n;serial_requested=1;}
            else if(!strcmp(key,"--memory-budget-mib"))o.budget=n*MIB;
            else return 0;
        }
    }
    /* Match the patched MLX recipe for every original-flow PLE table. */
    if(!ple_storage_explicit && o.original_gdn)o.ple_on_ssd=1;
    /* TensorFold's selected native SSDTable reader uses NATIVE_WORKERS=64. */
    if(o.ple_on_ssd && !o.io_workers_explicit)o.io_workers=64;
    uint32_t chunk_limit=o.context;
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
    if(o.original_gdn==2 || o.original_gdn==3) {
        chunk_limit=65535;
        if(!o.chunk_explicit) {
            lie_error error={0};
            if(lie_qwen_capacity_prefill_rows_parse(getenv("TENSORFOLD_PREFILL_ROWS"),&o.chunk,&o.chunk_explicit,&error)!=LIE_OK) {
                fprintf(stderr,"%s\n",error.message);return 0;
            }
        }
    }
#endif
    if(!o.model || !*o.model || !o.tokens || !*o.tokens || !o.output || !*o.output ||
       !o.repetitions || o.repetitions>BENCH_TRIALS || o.warmups>BENCH_TRIALS-o.repetitions ||
       !o.io_workers || o.io_workers>64 || !o.context || o.context>BENCH_CONTEXT || !o.chunk || o.chunk>chunk_limit ||
       (o.ple_on_ssd && (!o.original_gdn ||
          (o.io_workers!=LIE_ROW_READ_WORKERS && o.io_workers!=LIE_ROW_READ_FALLBACK_WORKERS))) ||
       !o.outputs || o.outputs>BENCH_OUTPUT || o.outputs>=o.context || !o.users || o.users>BENCH_USERS ||
       (o.kv_bits!=4 && o.kv_bits!=8 && o.kv_bits!=16) || !o.timeout || o.timeout>7200 || (!o.plan_only && !o.budget) ||
       (share_requested && o.original_gdn!=2) ||
       (o.stagger_after_first_output && (o.original_gdn!=2 || o.users<2 || o.outputs<2)) ||
       ((o.draft || o.logprobs || o.grammar_enabled) && ((o.original_gdn!=2 && o.original_gdn!=3) || o.host_sampling)) ||
       (o.mtp_copy && (o.original_gdn!=2 || o.host_sampling)) || (serial_requested && o.original_gdn!=3) ||
       (o.grammar_enabled && o.logprobs) ||
       (o.original_gdn==3 && (o.users!=1 || o.host_sampling || o.keep_prefill_logits)) ||
       (o.marker_openers_file && !*o.marker_openers_file) || (o.marker_assistant_file && !*o.marker_assistant_file) ||
       (o.original_artifacts_directory && (!*o.original_artifacts_directory || (o.original_gdn!=2 && o.original_gdn!=3) ||
        o.marker_openers_file || o.marker_assistant_file || o.grammar_tokenizer_info || (o.original_gdn==2 && !o.grammar_enabled && !o.logprobs))) ||
       (o.grammar_enabled && ((o.grammar_fields_file && (!*o.grammar_fields_file || o.grammar_typed || o.grammar_spec_file)) ||
        (o.grammar_typed && ((!o.original_artifacts_directory && (!o.grammar_tokenizer_info || !*o.grammar_tokenizer_info)) ||
         (o.grammar_kind && (!o.grammar_spec_file || !*o.grammar_spec_file)) || (!o.grammar_kind && o.grammar_spec_file))))) ||
       (!o.grammar_enabled && (o.grammar_tokenizer_info || o.grammar_spec_file || grammar_think_requested)))return 0;
#ifndef LIE_CUDA_COLLECTIVE
    if(o.logprobs || o.grammar_enabled)return 0;
#endif
    *out=o;return 1;
}
#ifdef LIE_CUDA_COLLECTIVE
static const lie_cuda_logprob_lse_bundle *original_lse(const struct bench_options *o) {
    if(!o->logprobs)return NULL;
    if(o->artifacts.lse)return o->artifacts.lse;
#ifdef LIE_CUDA_LOGPROB_LSE_BUNDLE_AVAILABLE
    return lie_cuda_logprob_lse_generated();
#else
    return NULL;
#endif
}
#endif
static int whitespace(int c) { return c==' ' || c=='\n' || c=='\r' || c=='\t' || c=='\v' || c=='\f'; }
/* Regular, bounded ASCII input only. No implicit tokenizer or chat template. */
static int read_tokens(const char *path,uint32_t limit,uint32_t vocab,int32_t **out,uint32_t *count) {
    int fd=open(path,O_RDONLY|O_NONBLOCK);if(fd<0)return 0;
    struct stat st;
    if(fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size<1 || (uint64_t)st.st_size>16*MIB) { close(fd);return 0; }
    FILE *f=fdopen(fd,"rb");if(!f) { close(fd);return 0; }
    int32_t *ids=malloc((size_t)limit*sizeof(*ids));if(!ids) { fclose(f);return 0; }
    uint32_t n=0;uint64_t value=0,bytes=0;unsigned digits=0;int c,valid=1;
    while((c=fgetc(f))!=EOF) {
        if(++bytes>16*MIB) { valid=0;break; }
        if(c>='0' && c<='9') {
            if(++digits>10 || value>(UINT32_MAX-(unsigned)(c-'0'))/10) { valid=0;break; }
            value=value*10+(unsigned)(c-'0');
        } else if(whitespace(c)) {
            if(digits) { if(n==limit || value>=vocab) { valid=0;break; }ids[n++]=(int32_t)value;value=0;digits=0; }
        } else { valid=0;break; }
    }
    if(valid && digits) { if(n==limit || value>=vocab)valid=0;else ids[n++]=(int32_t)value; }
    if(ferror(f) || !n)valid=0;
    if(fclose(f))valid=0;
    if(!valid) { free(ids);return 0; }
    *out=ids;*count=n;return 1;
}
struct bench_plan {
    lie_cuda_qwen_session_options session;
    lie_cuda_qwen_session_sizes sizes;
    lie_cuda_qwen_weight_options weights;
    lie_generator_options generator;
    lie_io_options io;
    lie_flow_options flow;
    lie_qwen_ple_pipeline_options pipeline;
    lie_qwen_ple_pipeline_sizes pipeline_sizes;
    lie_qwen_ple_startup_sizes table_startup;
    lie_cuda_qwen_weight_reader_sizes weight_reader;
    lie_cuda_qwen_weight_loading_sizes weight_loading;
    lie_cuda_memory_options memory;uint64_t memory_metadata;
    uint64_t resident,accounted,draft_metadata;
    uint32_t draft_rows;
    uint32_t cache_reserve,cache_capacity,qsa_blocks;
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
    lie_capacity_weights capacity_weights;
    lie_qwen_capacity_geometry capacity_geometry;
    lie_capacity_plan capacity_plan;
    lie_capacity_receipt capacity_receipt;
    uint64_t conservative_resource_bound,prompt_workspace_bytes;
    uint32_t prompt_workspace_expanded;
#endif
#ifdef LIE_CUDA_COLLECTIVE
    lie_cuda_qwen_collective_options collective;
    lie_cuda_qwen_collective_sizes collective_sizes;
    lie_cuda_qwen_serial_engine_options serial;
    lie_cuda_qwen_serial_engine_sizes serial_sizes;
    uint64_t serial_client_bytes;
#endif
};
static int add(uint64_t *a,uint64_t b) { if(*a>UINT64_MAX-b)return 0;*a+=b;return 1; }
/* The patched recipe's streams=5 executor is collective even for C1 AR.
 * Both selected C owners must use the same native GPU cold-load path. */
static int native_cold_path(const struct bench_options *o) {
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
    return o->original_gdn==2 || o->original_gdn==3;
#else
    return o->original_gdn==3;
#endif
}
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
static lie_status capacity_decide(const struct bench_options *o,uint32_t native,uint64_t budget,uint32_t has_room,uint64_t room,struct bench_plan *p,lie_error *e) {
    lie_capacity_options options={.abi_version=1,.struct_bytes=sizeof(options),.native_window=native,.explicit_context=1,
        .has_page_room=has_room,.requested_context=o->context,.budget_bytes=budget,.page_room_bytes=room,.weights=p->capacity_weights,
        .geometry={p->capacity_geometry.reserve,0,&p->capacity_geometry,lie_qwen_capacity_bytes_at}};
    lie_capacity_plan plan;lie_status r=lie_capacity_make_plan(&options,&plan,e);if(r!=LIE_OK)return r;
    uint32_t window,largest;r=lie_capacity_choose(&plan,NULL,0,&window,&largest,e);if(r!=LIE_OK)return r;
    lie_capacity_receipt receipt;r=lie_capacity_get_receipt(&plan,window,largest,&receipt,e);if(r!=LIE_OK)return r;
    p->capacity_plan=plan;p->capacity_receipt=receipt;p->accounted=receipt.total_bytes_estimate;return LIE_OK;
}
static void capacity_report(FILE *out,const struct bench_options *o,const struct bench_plan *p,uint32_t observed) {
    const lie_capacity_receipt *r=&p->capacity_receipt;
    fprintf(out,"{\"event\":\"capacity\",\"scope\":\"original-indexed-world1\",\"memory_observed\":%s,\"native_window\":%u,\"requested_context\":%"PRId64",\"explicit_context\":true,\"context_window\":%u,\"cache_slots\":%u,\"budget_bytes\":%"PRIu64",\"weight_bytes_estimate\":%"PRIu64",\"loading_bytes_estimate\":%"PRIu64",\"mapped_table_bytes\":%"PRIu64",\"cache_workspace_bytes_estimate\":%"PRIu64",\"startup_peak_bytes_estimate\":%"PRIu64",\"serving_peak_bytes_estimate\":%"PRIu64",\"total_bytes_estimate\":%"PRIu64",\"full_mapped_working_set_bytes_estimate\":%"PRIu64",\"mapped_pages_reclaimable\":true,\"mapped_tables_resident\":%s,\"largest_window\":%u,\"resident_window\":%u,\"conservative_resource_bound_bytes\":%"PRIu64,
        observed?"true":"false",r->native_window,r->requested_context,r->context_window,r->cache_slots,r->budget_bytes,
        r->weight_bytes_estimate,r->loading_bytes_estimate,r->mapped_table_bytes,r->cache_workspace_bytes_estimate,
        r->startup_peak_bytes_estimate,r->serving_peak_bytes_estimate,r->total_bytes_estimate,r->full_mapped_working_set_bytes_estimate,
        r->mapped_tables_resident<0?"null":r->mapped_tables_resident?"true":"false",r->largest_window,r->resident_window,p->conservative_resource_bound);
    fprintf(out,",\"prefill_rows\":%u,\"prompt_workspace_bytes_estimate\":%"PRIu64",\"idle_workspace_expanded\":%s}\n",
        o->original_gdn==3?p->serial.serial.resources.prefill_rows:p->collective.prefill_rows,
        p->prompt_workspace_bytes,p->prompt_workspace_expanded?"true":"false");
}
#endif
static lie_status plan(const struct bench_options *o,const lie_qwen_model_weights *host,uint32_t n,struct bench_plan *p,lie_error *e) {
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(host);
    if(!c || o->context>c->context || n>o->context-o->outputs)return LIE_INVALID;
    *p=(struct bench_plan){0};
    const lie_qwen_draft_weights *draft=lie_qwen_model_weights_draft(host);
    if(draft) {
        lie_qwen_draft_weight_view d;lie_status s=lie_qwen_draft_weights_view(draft,&d,e);if(s!=LIE_OK)return s;
        p->draft_metadata=d.metadata_bytes;p->draft_rows=d.raw.rows;
    }
    else if(c->mtp_layers)p->draft_rows=c->vocab;
    p->session=(lie_cuda_qwen_session_options){o->context,n<o->chunk?n:o->chunk,o->kv_bits==16?0:o->kv_bits,10,0,0,0};
    p->cache_reserve=o->original_gdn?o->mtp_depth+1:0;
    lie_cache_extent extent;lie_status r=lie_cache_extent_plan(o->context,p->cache_reserve,0,4,&extent,e);if(r!=LIE_OK)return r;
    p->cache_capacity=extent.physical_positions;p->qsa_blocks=extent.blocks;
    if(o->original_gdn!=3) {
        r=o->original_gdn?lie_cuda_qwen_session_ahead_dynamic_plan_reserved(host,&p->session,p->cache_reserve,&p->sizes,e):lie_cuda_qwen_session_plan(host,&p->session,&p->sizes,e);if(r!=LIE_OK)return r;
    }
    if(o->original_gdn) {
        uint32_t slots=o->original_gdn==2 && o->users<5?5:o->users;
        p->pipeline=(lie_qwen_ple_pipeline_options){p->session.max_rows,2+2*slots,o->io_workers,UINT64_MAX};
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
        r=native_cold_path(o)?lie_qwen_ple_pipeline_plan_storage(host,&p->pipeline,o->ple_on_ssd?LIE_QWEN_PLE_SSD:LIE_QWEN_PLE_MAPPED,1,&p->pipeline_sizes,e):
            lie_qwen_ple_pipeline_plan_storage(host,&p->pipeline,o->ple_on_ssd?LIE_QWEN_PLE_SSD:LIE_QWEN_PLE_MAPPED,0,&p->pipeline_sizes,e);if(r!=LIE_OK)return r;
#else
        r=lie_qwen_ple_pipeline_plan_storage(host,&p->pipeline,o->ple_on_ssd?LIE_QWEN_PLE_SSD:LIE_QWEN_PLE_MAPPED,0,&p->pipeline_sizes,e);if(r!=LIE_OK)return r;
#endif
        p->pipeline.host_budget_bytes=p->pipeline_sizes.total_bytes;
    }
    p->session.device_budget_bytes=p->sizes.device_bytes;p->session.pinned_budget_bytes=p->sizes.pinned_bytes;p->session.host_budget_bytes=p->sizes.host_bytes;
#ifdef LIE_CUDA_COLLECTIVE
    if(o->original_gdn==3) {
#ifndef LIE_CUDA_NATIVE_WEIGHT_LOADING
        if((uint64_t)n+o->outputs+o->mtp_depth+1>o->context)return LIE_RESOURCE_LIMIT;
        p->cache_capacity=o->context;
        p->qsa_blocks=(o->context+c->index_ratio-1)/c->index_ratio;
#endif
        p->serial=(lie_cuda_qwen_serial_engine_options){.abi_version=1,.struct_bytes=sizeof(p->serial),.graphs=o->graphs,
            .serial={.abi_version=1,.struct_bytes=sizeof(lie_cuda_qwen_serial_options),.prefetch=1,
                .resources={1,sizeof(lie_cuda_qwen_serial_resource_options),p->cache_capacity,o->mtp_depth,o->chunk,o->kv_bits==16?0:o->kv_bits,UINT64_MAX,UINT64_MAX,UINT64_MAX}},
            .request={1,sizeof(lie_cuda_qwen_serial_request_options),o->outputs,0,o->confidence}};
        lie_cuda_qwen_serial_cache_markers markers={1,sizeof(markers),o->marker_opener_count,o->marker_assistant_count,o->marker_openers_ids,o->marker_assistant_ids};
        r=lie_cuda_qwen_serial_engine_plan(host,&p->serial,&markers,!o->draft,&p->serial_sizes,e);if(r!=LIE_OK)return r;
        r=serial_client_storage(o,c,&p->serial_client_bytes,e);if(r!=LIE_OK)return r;
        p->sizes.device_bytes=p->serial_sizes.known_device_envelope_bytes;p->sizes.pinned_bytes=p->serial_sizes.known_pinned_envelope_bytes;
        p->sizes.host_bytes=p->serial_sizes.known_metadata_envelope_bytes;p->session.max_rows=o->chunk;
        p->pipeline.max_rows=p->serial_sizes.model.max_rows;p->pipeline.host_budget_bytes=UINT64_MAX;
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
        r=lie_qwen_ple_pipeline_plan_storage(host,&p->pipeline,o->ple_on_ssd?LIE_QWEN_PLE_SSD:LIE_QWEN_PLE_MAPPED,1,&p->pipeline_sizes,e);if(r!=LIE_OK)return r;p->pipeline.host_budget_bytes=p->pipeline_sizes.total_bytes;
#else
        r=lie_qwen_ple_pipeline_plan_storage(host,&p->pipeline,o->ple_on_ssd?LIE_QWEN_PLE_SSD:LIE_QWEN_PLE_MAPPED,0,&p->pipeline_sizes,e);if(r!=LIE_OK)return r;p->pipeline.host_budget_bytes=p->pipeline_sizes.total_bytes;
#endif
    }
    if(o->original_gdn==2) {
        if(o->keep_prefill_logits)return LIE_INVALID;
        p->collective=(lie_cuda_qwen_collective_options){LIE_CUDA_QWEN_COLLECTIVE_ABI,sizeof(p->collective),o->users<5?5:o->users,o->mtp_depth,o->chunk,p->cache_capacity,o->kv_bits==16?0:o->kv_bits,UINT64_MAX,UINT64_MAX,UINT64_MAX};
        r=lie_cuda_qwen_collective_plan(host,&p->collective,&p->collective_sizes,e);if(r!=LIE_OK)return r;
        p->collective.device_budget_bytes=p->collective_sizes.device_bytes;p->collective.pinned_budget_bytes=p->collective_sizes.pinned_bytes;p->collective.metadata_budget_bytes=p->collective_sizes.metadata_bytes;
        p->sizes.device_bytes=p->collective_sizes.device_bytes;p->sizes.pinned_bytes=p->collective_sizes.pinned_bytes;p->sizes.host_bytes=p->collective_sizes.metadata_bytes;
        p->session.max_rows=o->chunk;
        p->pipeline.max_rows=p->collective_sizes.slots.buffers.roles[LIE_QWB_PREFILL].options.rows;
        p->pipeline.host_budget_bytes=UINT64_MAX;r=lie_qwen_ple_pipeline_plan_storage(host,&p->pipeline,o->ple_on_ssd?LIE_QWEN_PLE_SSD:LIE_QWEN_PLE_MAPPED,native_cold_path(o)?1:0,&p->pipeline_sizes,e);if(r!=LIE_OK)return r;p->pipeline.host_budget_bytes=p->pipeline_sizes.total_bytes;
    }
#endif
    uint64_t maximum_temporary=0;
    for(uint32_t i=0;i<lie_qwen_model_weights_groups(host);++i) {
        lie_qwen_model_weight_group g;r=lie_qwen_model_weights_group(host,i,&g,e);if(r!=LIE_OK)return r;
        if(!add(&p->resident,g.packed_bytes) || g.temporary_device_bytes>UINT64_MAX-p->resident)return LIE_RESOURCE_LIMIT;
        uint64_t peak=p->resident+g.temporary_device_bytes;
        if(peak>p->weights.device_budget_bytes)p->weights.device_budget_bytes=peak;
        if(g.staging_bytes>p->weights.staging_budget_bytes)p->weights.staging_budget_bytes=g.staging_bytes;
        if(g.temporary_device_bytes>maximum_temporary)maximum_temporary=g.temporary_device_bytes;
    }
    if(native_cold_path(o)) {
        if(maximum_temporary>UINT64_MAX-p->resident)return LIE_RESOURCE_LIMIT;
        p->weights.device_budget_bytes=p->resident+maximum_temporary;
        r=lie_qwen_ple_pipeline_startup_plan_storage(host,o->ple_on_ssd?LIE_QWEN_PLE_SSD:LIE_QWEN_PLE_MAPPED,&p->table_startup,e);if(r!=LIE_OK)return r;
        r=lie_cuda_qwen_weights_reader_plan(host,&p->weight_reader,e);if(r!=LIE_OK)return r;
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
        r=lie_cuda_qwen_weight_loading_plan(host,&p->weight_loading,e);if(r!=LIE_OK)return r;
        p->weight_reader=p->weight_loading.reader;
        p->weights.device_budget_bytes=p->weight_loading.device_bytes;
        /* Complete native HOST admission; no CPU weight packing/staging. */
        p->weights.staging_budget_bytes=p->weight_loading.host_bytes;
#endif
    }
    size_t sampler;r=lie_sampler_plan(c->vocab,&o->sampling,&sampler,e);if(r!=LIE_OK)return r;
    /* Explicit 64 KiB/request allowance for controller and client metadata;
     * includes output IDs/timestamps separately below. Not a runtime RSS cap. */
    uint64_t allowance=65536+(uint64_t)n*4;
    if(!add(&allowance,sampler) || allowance>SIZE_MAX)return LIE_RESOURCE_LIMIT;
    p->generator=(lie_generator_options){.sampling=o->sampling,.max_tokens=o->outputs,.keep_prefill_logits=o->keep_prefill_logits,.memory_budget_bytes=(size_t)allowance};
    if(!o->ignore_eos)for(uint32_t i=0;i<c->eos_count;++i)p->generator.stop_ids[p->generator.stop_count++]=(int32_t)c->eos[i];
    uint32_t io_slots=o->original_gdn==2 && o->users<5?5:o->users;
    p->io=(lie_io_options){c->ple_count?c->ple_count*io_slots:1,sizeof(lie_qwen_ple_read),SIZE_MAX,o->original_gdn?1:o->io_workers};
    p->flow=(lie_flow_options){1,sizeof(lie_generator_token),SIZE_MAX};
    size_t io,flow;
    if(lie_io_storage(&p->io,&io)!=LIE_IO_OK || lie_flow_storage(&p->flow,&flow)!=LIE_FLOW_OK)return LIE_INVALID;
    p->io.memory_budget_bytes=io;p->flow.memory_budget_bytes=flow;
    uint64_t per=p->sizes.device_bytes;
    if(!add(&per,p->sizes.pinned_bytes) || !add(&per,p->sizes.host_bytes) || !add(&per,allowance) ||
       !add(&per,flow) || !add(&per,lie_cuda_qwen_execution_storage()) || !add(&per,(uint64_t)o->outputs*16) || per>UINT64_MAX/o->users)return LIE_RESOURCE_LIMIT;
    p->accounted=per*o->users;
#ifdef LIE_CUDA_COLLECTIVE
    if(o->original_gdn==3) {
        p->accounted=p->sizes.device_bytes;
        if(!add(&p->accounted,p->sizes.pinned_bytes) || !add(&p->accounted,p->sizes.host_bytes) ||
           !add(&p->accounted,p->serial_client_bytes))return LIE_RESOURCE_LIMIT;
    }
    if(o->original_gdn==2) {
        lie_cuda_sampling_sizes ss;r=lie_cuda_sampling_plan(c->vocab,&ss,e);if(r!=LIE_OK)return r;
        p->accounted=p->collective_sizes.device_bytes+p->collective_sizes.pinned_bytes+p->collective_sizes.metadata_bytes+
            o->users*(allowance+(uint64_t)o->outputs*16+ss.scratch_bytes+ss.output_bytes+(uint64_t)c->vocab*2);
        if(!o->host_sampling) {
            lie_stream_options stream={.abi_version=1,.struct_bytes=sizeof(stream),.prompt_rows=n,.count=o->outputs,
                .depth=p->collective.depth,.vocabulary=c->vocab,.draft=o->draft,.stop_eos=!o->ignore_eos,.metadata_budget_bytes=SIZE_MAX};
            size_t bytes;r=o->mtp_copy && o->draft?lie_stream_copy_plan(&stream,8,&bytes,e):lie_stream_plan(&stream,&bytes,e);if(r!=LIE_OK)return r;
            if(bytes>UINT64_MAX/o->users || !add(&p->accounted,(uint64_t)bytes*o->users))return LIE_RESOURCE_LIMIT;
        }
    }
#endif
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
    uint64_t native_serving=0;
    if(native_cold_path(o)) {native_serving=p->accounted;p->accounted=0;}
#endif
    if(o->original_gdn) {
        uint32_t layers=c->mtp_layers!=0;
        for(uint32_t i=0;i<c->layers;++i)layers+=c->layer_types[i]==LIE_QWEN_ATTENTION;
        uint32_t blocks=o->users*(18u*layers+32u)+4u*lie_qwen_model_weights_groups(host)+64u;
#ifdef LIE_CUDA_COLLECTIVE
        if(o->original_gdn==2 || o->original_gdn==3)blocks=8192;
#endif
        p->memory=(lie_cuda_memory_options){1,sizeof(p->memory),{1,sizeof(lie_cache_pool_options),blocks,blocks,o->budget},UINT64_MAX};
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
        if(native_cold_path(o))r=lie_cuda_memory_plan_queued(&p->memory,p->weight_loading.max_events,&p->memory_metadata,e);
        else
#endif
        r=lie_cuda_memory_plan(&p->memory,&p->memory_metadata,e);
        if(r!=LIE_OK)return r;
        p->memory.metadata_budget_bytes=p->memory_metadata;
        if(!add(&p->accounted,p->memory_metadata))return LIE_RESOURCE_LIMIT;
    }
    if(o->original_gdn && (!add(&p->accounted,p->pipeline_sizes.total_bytes) || !add(&p->accounted,lie_wake_storage())))return LIE_RESOURCE_LIMIT;
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
    if(native_cold_path(o)) {
        /* Reader/ReadAhead/packing/page scratch retire before State. Resident
         * weights, sparse pipeline, notice and pool metadata span both phases.
         * Retain the conservative owner bound for diagnostics. Original model
         * capacity admission below uses its own resident/staging/geometry. */
        uint64_t cold=p->weight_loading.device_bytes-p->resident;
        if(!add(&cold,p->weight_loading.host_bytes) ||
           !add(&cold,p->table_startup.total_bytes-p->table_startup.own_bytes) ||
           !add(&p->accounted,cold>native_serving?cold:native_serving) ||
           !add(&p->accounted,p->resident) || !add(&p->accounted,p->draft_metadata) ||
           !add(&p->accounted,io) || !add(&p->accounted,(uint64_t)p->io.workers*LIE_IO_WORKER_STACK_BYTES) ||
           !add(&p->accounted,(uint64_t)(o->context-o->outputs)*4) || !add(&p->accounted,p->table_startup.own_bytes))return LIE_RESOURCE_LIMIT;
        p->conservative_resource_bound=p->accounted;
        r=lie_qwen_capacity_weight_plan_storage(host,o->mtp_depth!=0,!o->ple_on_ssd,&p->capacity_weights,e);if(r!=LIE_OK)return r;
        uint32_t slots=o->original_gdn==2?p->collective.slots:o->users;
        lie_qwen_capacity_options capacity={slots,o->mtp_depth,o->chunk,o->kv_bits};
        r=lie_qwen_capacity_geometry_plan(c,&capacity,&p->capacity_geometry,e);if(r!=LIE_OK)return r;
        return capacity_decide(o,c->context,o->budget?o->budget:UINT64_MAX,0,0,p,e);
    }
#endif
    if(!add(&p->accounted,p->weights.device_budget_bytes) || !add(&p->accounted,p->weights.staging_budget_bytes) ||
       !add(&p->accounted,p->draft_metadata) || !add(&p->accounted,io) || !add(&p->accounted,(uint64_t)p->io.workers*LIE_IO_WORKER_STACK_BYTES) || !add(&p->accounted,(uint64_t)(o->context-o->outputs)*4) ||
       !add(&p->accounted,p->table_startup.total_bytes))return LIE_RESOURCE_LIMIT;
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
    /* Native host bound already includes its original Reader. */
    if(!native_cold_path(o) && !add(&p->accounted,p->weight_reader.total_bytes))return LIE_RESOURCE_LIMIT;
#else
    if(!add(&p->accounted,p->weight_reader.total_bytes))return LIE_RESOURCE_LIMIT;
#endif
    return LIE_OK;
}
struct bench_request {
    lie_cuda_qwen_execution *owner;lie_execution execution;lie_generator *generator;lie_flow *flow;
    lie_generator_state state;
    lie_execution_prompt_window window;
    lie_execution_admission admission;
    int32_t *ids;uint64_t *times;uint32_t count;
    uint64_t prefill_ns,first_ns,last_ns,end_ns;
};
static void diagnostic(const char *stage,lie_status s,const lie_error *e) { fprintf(stderr,"CUDA benchmark %s failed (%u): %s\n",stage,(unsigned)s,e->message); }
static int wait_for(struct pollfd *fds,nfds_t count,int timeout) {
    int r=poll(fds,count,timeout);
    return r<0 && errno!=EINTR?-1:0;
}
static int run_trial(const struct bench_options *o,const struct bench_plan *p,
                     lie_cuda_qwen_weights *weights,lie_io *io,lie_qwen_ple_pipeline *pipeline,lie_wake *notice,const int32_t *ids,
                     uint32_t n,FILE *out,uint64_t load_ns,uint64_t setup_start,lie_cuda_qwen_execution **slots,lie_cuda_memory *memory,const lie_memory_live_options *live_options) {
    struct bench_request q[BENCH_USERS]={0};lie_error error={0};lie_status r;
    int status=0,retained=0;uint64_t setup_end=0,start=0,end=0;
#define CHECK(call,label) do { r=(call);if(r!=LIE_OK) { diagnostic(label,r,&error);status=3;goto cleanup; } } while(0)
    for(uint32_t i=0;i<o->users;++i) {
        q[i].ids=calloc(o->outputs,sizeof(*q[i].ids));q[i].times=calloc(o->outputs,sizeof(*q[i].times));
        if(!q[i].ids || !q[i].times || lie_flow_create(&p->flow,&q[i].flow)!=LIE_FLOW_OK) { status=3;goto cleanup; }
        if(slots) {
            q[i].owner=slots[i];
            r=q[i].owner?lie_cuda_qwen_execution_rebind(q[i].owner,&q[i].execution,&q[i].window,&q[i].admission,&error):
                memory?lie_cuda_qwen_execution_ahead_reusable_create_shared_reserved(weights,io,pipeline,&p->session,p->cache_reserve,memory,&q[i].owner,&q[i].execution,&q[i].window,&q[i].admission,&error):
                lie_cuda_qwen_execution_ahead_reusable_create_reserved(weights,io,pipeline,&p->session,p->cache_reserve,&q[i].owner,&q[i].execution,&q[i].window,&q[i].admission,&error);
            slots[i]=q[i].owner;CHECK(r,"reusable slot binding");
        } else {
            CHECK(memory?lie_cuda_qwen_execution_ahead_reusable_create_shared_reserved(weights,io,pipeline,&p->session,p->cache_reserve,memory,&q[i].owner,&q[i].execution,&q[i].window,&q[i].admission,&error):
                o->original_gdn?lie_cuda_qwen_execution_ahead_dynamic_create_reserved(weights,io,pipeline,&p->session,p->cache_reserve,&q[i].owner,&q[i].execution,&q[i].window,&q[i].admission,&error):lie_cuda_qwen_execution_create(weights,io,&p->session,&q[i].owner,&q[i].execution,&error),"session creation");
        }
        if(o->host_sampling)q[i].execution.sampling=NULL;
        CHECK(o->original_gdn?lie_generator_create_admitted(&q[i].execution,&q[i].window,&q[i].admission,ids,n,&p->generator,q[i].flow,&q[i].generator,&error):lie_generator_create(&q[i].execution,ids,n,&p->generator,q[i].flow,&q[i].generator,&error),"generator creation");
    }
    if(memory) {
        lie_memory_live_result live;CHECK(lie_cuda_memory_live_snapshot(memory,live_options,&live,&error),"shared live memory observation");
        fprintf(out,"{\"event\":\"native_memory_live\",\"scope\":\"current-owned-arenas\",\"available_bytes\":%"PRIu64",\"live_bytes\":%"PRIu64",\"device_reserve_bytes\":%"PRIu64",\"selected_reserve_bytes\":%"PRIu64",\"uses_host_memavailable\":%s}\n",live.available_bytes,live.live_bytes,live.device_reserve_bytes,live.selected_reserve_bytes,live.uses_host?"true":"false");
        if(fflush(out)) { status=3;goto cleanup; }
    }
    setup_end=now_ns();start=setup_end;
    for(uint32_t i=0;i<o->users;++i)if(lie_flow_request(q[i].flow,o->outputs)!=LIE_FLOW_OK) { status=3;goto cleanup; }
    for(;;) {
        uint32_t done=0,runnable=0;
        if(interrupted || now_ns()-start>(uint64_t)o->timeout*1000000000) { status=interrupted?130:124;break; }
        if(lie_io_drain(io)!=LIE_IO_OK) { status=3;break; }
        if(notice) { lie_wake_events events;CHECK(lie_wake_drain(notice,&events,&error),"shared read notice"); }
        for(uint32_t i=0;i<o->users;++i) {
            struct bench_request *b=&q[i];
            if(b->state.phase==LIE_GENERATOR_DONE && b->end_ns) { ++done;continue; }
            CHECK(lie_generator_advance(b->generator,&error),"generation");
            CHECK(lie_generator_snapshot(b->generator,&b->state,&error),"snapshot");
            uint64_t at=now_ns();if(!b->prefill_ns && b->state.prefilled==n)b->prefill_ns=at-start;
            if(lie_flow_drain(b->flow,LIE_FLOW_OUTPUT_READY)!=LIE_FLOW_OK) { status=3;goto cleanup; }
            for(;;) {
                lie_flow_event event;lie_flow_status f=lie_flow_next(b->flow,&event);
                if(f==LIE_FLOW_WOULD_BLOCK)break;
                if(f!=LIE_FLOW_OK) { status=3;goto cleanup; }
                if(event.end!=LIE_FLOW_ACTIVE)break;
                if(event.bytes!=sizeof(lie_generator_token) || event.tokens!=1 || b->count==o->outputs) { status=3;lie_flow_release(b->flow,event.ticket);goto cleanup; }
                lie_generator_token token;memcpy(&token,event.data,sizeof(token));
                if(token.ordinal!=b->count || token.position!=n+b->count) { status=3;lie_flow_release(b->flow,event.ticket);goto cleanup; }
                b->ids[b->count]=token.token;b->times[b->count++]=at-start;
                if(b->count==1)b->first_ns=at-start;
                b->last_ns=at-start;
                if(lie_flow_release(b->flow,event.ticket)!=LIE_FLOW_OK) { status=3;goto cleanup; }
            }
            if(b->state.phase==LIE_GENERATOR_DONE) {
                if(!b->end_ns)b->end_ns=at-start;
                if(b->state.outcome!=LIE_OK) { status=3;goto cleanup; }
                ++done;
            } else if(b->state.phase==LIE_GENERATOR_RUNNABLE || b->state.phase==LIE_GENERATOR_WAIT_CREDIT)runnable=1;
        }
        if(done==o->users)break;
        if(runnable)continue;
        struct pollfd fds[4*BENCH_USERS];nfds_t nfds=0;
        for(uint32_t i=0;i<o->users;++i)if(q[i].state.phase!=LIE_GENERATOR_DONE)for(unsigned k=0;k<4;++k) {
            int fd=lie_generator_fd(q[i].generator,k);if(fd>=0)fds[nfds++]=(struct pollfd){fd,POLLIN,0};
        }
        if(!nfds || wait_for(fds,nfds,100)) { status=3;break; }
    }
    end=now_ns();
cleanup:
    if(start && !end)end=now_ns();
    /* Cancel/drain all owned generators before freeing any execution or queue.
     * Persistent retirement failure keeps borrowed parents alive to process exit. */
    for(uint32_t i=0;i<o->users;++i)if(q[i].flow)lie_flow_cancel(q[i].flow);
    uint64_t deadline=now_ns()+UINT64_C(30000000000);
    for(;;) {
        unsigned pending=0;
        if(io && lie_io_drain(io)!=LIE_IO_OK) { retained=1;break; }
        if(notice) { lie_wake_events events;if(lie_wake_drain(notice,&events,&error)!=LIE_OK) { retained=1;break; } }
        for(uint32_t i=0;i<o->users;++i)if(q[i].generator) {
            r=lie_generator_snapshot(q[i].generator,&q[i].state,&error);
            if(r==LIE_OK && q[i].state.phase!=LIE_GENERATOR_DONE)r=lie_generator_advance(q[i].generator,&error);
            if(r!=LIE_OK) { diagnostic("retirement",r,&error);retained=1;break; }
            r=lie_generator_snapshot(q[i].generator,&q[i].state,&error);
            if(r!=LIE_OK) { retained=1;break; }
            pending+=q[i].state.phase!=LIE_GENERATOR_DONE;
        }
        if(retained || !pending)break;
        if(now_ns()>=deadline) { retained=1;break; }
        struct pollfd fd={notice?lie_wake_fd(notice,LIE_WAKE_NOTICE):io?lie_io_fd(io):-1,POLLIN,0};if(wait_for(&fd,1,1)) { retained=1;break; }
    }
    if(retained) { fputs("Retirement failed; borrowed resources retained until process exit\n",stderr);return 4; }
    for(uint32_t i=0;i<o->users;++i) {
        if(q[i].generator && lie_generator_close(&q[i].generator,&error)!=LIE_OK)return 4;
        if(slots && q[i].execution.retire) {
            uint32_t done=0;lie_execution_phase wait;
            if(q[i].execution.retire(q[i].execution.context,&done,&wait,&error)!=LIE_OK || !done)return 4;
        }
        if(q[i].flow) {
            lie_flow_event event;
            while(lie_flow_next(q[i].flow,&event)==LIE_FLOW_OK && event.end==LIE_FLOW_ACTIVE)if(lie_flow_release(q[i].flow,event.ticket)!=LIE_FLOW_OK)return 4;
            if(lie_flow_destroy(&q[i].flow)!=LIE_FLOW_OK)return 4;
        }
        if(!slots && q[i].owner && lie_cuda_qwen_execution_close(&q[i].owner,&error)!=LIE_OK)return 4;
    }
    uint64_t retired=now_ns();
    if(!o->resident) { fprintf(out,"{\"event\":\"input\",\"ids\":[");for(uint32_t i=0;i<n;++i)fprintf(out,"%s%d",i?",":"",ids[i]);fputs("]}\n",out); }
    uint32_t device_sampling=0;(void)lie_cuda_sampling_supported(lie_qwen_model_weights_config(lie_cuda_qwen_weights_catalogue(weights))->vocab,&o->sampling,&device_sampling,NULL);
    fprintf(out,"{\"event\":\"run\",\"status\":%d,\"mode\":\"ar\",\"gdn_flow\":\"%s\",\"sampling_backend\":\"%s\",\"prefill_logits\":\"%s\",\"seed\":%"PRIu64",\"temperature\":%.17g,\"top_k\":%u,\"top_p\":%.17g,\"ignore_eos\":%s",status,o->original_gdn?"original-pending":"eager",!o->host_sampling && device_sampling?"device":"host",o->keep_prefill_logits?"each":"last",o->sampling.seed,o->sampling.temperature,o->sampling.top_k,o->sampling.top_p,o->ignore_eos?"true":"false");
    if(!o->resident)fprintf(out,",\"load_ns\":%"PRIu64,load_ns);
    fprintf(out,",\"setup_ns\":%"PRIu64",\"generation_ns\":%"PRIu64,setup_end?setup_end-setup_start:0,start?end-start:0);
    if(o->resident)fprintf(out,",\"retirement_ns\":%"PRIu64,end?retired-end:0);
    fputs("}\n",out);
    for(uint32_t i=0;i<o->users;++i) {
        struct bench_request *b=&q[i];
        fprintf(out,"{\"event\":\"request\",\"request\":%u,\"prompt_tokens\":%u,\"outputs\":%u,\"position\":%u,\"finish\":%u,\"outcome\":%u,\"decode_windows\":%u,\"prefill_to_sample_ns\":%"PRIu64",\"ttft_ns\":%"PRIu64",\"last_output_ns\":%"PRIu64",\"end_ns\":%"PRIu64",\"ids\":[",i,n,b->count,b->state.position,(unsigned)b->state.finish,(unsigned)b->state.outcome,b->state.decode_windows,b->prefill_ns,b->first_ns,b->last_ns,b->end_ns);
        for(uint32_t j=0;j<b->count;++j)fprintf(out,"%s%d",j?",":"",b->ids[j]);
        fputs("],\"token_ns\":[",out);for(uint32_t j=0;j<b->count;++j)fprintf(out,"%s%"PRIu64,j?",":"",b->times[j]);fputs("]}\n",out);
        free(b->ids);free(b->times);
    }
    if(fflush(out))status=3;
    return status;
#undef CHECK
}
#ifdef LIE_CUDA_COLLECTIVE
#include "cuda-bench-collective.h"
#include "cuda-bench-original.h"
#include "cuda-bench-serial.h"
#endif
/* Loading-owner ID-table admission. No model payload, CUDA or Python. */
static lie_status draft_ids_load(const char *path,int64_t **out,size_t *count,lie_error *e) {
    int fd=open(path,O_RDONLY|O_NONBLOCK|O_CLOEXEC|O_NOFOLLOW);struct stat st;
    char *text=NULL;int64_t *ids=NULL;lie_status r=LIE_INVALID;size_t required=0;
    if(fd<0 || fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size<=0 || (uint64_t)st.st_size>16*MIB)goto done;
    size_t n=(size_t)st.st_size;text=malloc(n);if(!text){r=LIE_RESOURCE_LIMIT;goto done;}
    size_t at=0;
    while(at<n) {
        ssize_t got=read(fd,text+at,n-at);if(got<0 && errno==EINTR)continue;
        if(got<=0)goto done;
        at+=(size_t)got;
    }
    char extra;if(read(fd,&extra,1)!=0)goto done;
    r=lie_token_ids_text(text,n,NULL,0,&required,e);
    if(r!=LIE_BUFFER_SMALL)goto done;
    if(!required || required>1048576){r=LIE_RESOURCE_LIMIT;goto done;}
    ids=malloc(required*sizeof(*ids));if(!ids){r=LIE_RESOURCE_LIMIT;goto done;}
    r=lie_token_ids_text(text,n,ids,required,&required,e);
done:
    if(fd>=0 && close(fd) && r==LIE_OK)r=LIE_BACKEND_FAILED;
    free(text);
    if(r==LIE_OK && ids){*out=ids;*count=required;return LIE_OK;}
    free(ids);
    if(r==LIE_BUFFER_SMALL || r==LIE_OK)r=LIE_INVALID;
    if(e && !e->message[0])snprintf(e->message,sizeof(e->message),"Draft ID input must be a bounded nonempty regular ASCII integer table with at most 1048576 IDs");
    return r;
}
static int close_shared(lie_io **io,lie_cuda_qwen_weights **weights,lie_qwen_ple_pipeline **pipeline,lie_wake **notice,lie_error *error) {
    while(*pipeline) {
        lie_wake_events events;if(lie_wake_drain(*notice,&events,error)!=LIE_OK)return 4;
        lie_status r=lie_qwen_ple_pipeline_close(pipeline,error);if(r==LIE_OK)break;if(r!=LIE_INVALID)return 4;
        /* Original failed load waits for every started table read. Timeout or
         * cancellation cannot free a mapping under nonpreemptible I/O. */
        struct pollfd fd={lie_wake_fd(*notice,LIE_WAKE_NOTICE),POLLIN,0};if(wait_for(&fd,1,-1))return 4;
    }
    uint64_t deadline=now_ns()+UINT64_C(30000000000);
    if(*io) {
        if(lie_io_stop(*io)!=LIE_IO_OK)return 4;
        for(;;) {
            lie_io_state state;if(lie_io_drain(*io)!=LIE_IO_OK || lie_io_snapshot(*io,&state)!=LIE_IO_OK)return 4;
            if(state.worker_done)break;
            if(now_ns()>=deadline)return 4;
            struct pollfd fd={lie_io_fd(*io),POLLIN,0};if(wait_for(&fd,1,100))return 4;
        }
        if(lie_io_close(io)!=LIE_IO_OK)return 4;
    }
    if(*weights && lie_cuda_qwen_weights_close(weights,error)!=LIE_OK)return 4;
    /* Failed native loading can retain ReadAhead workers borrowing notice.
     * Their checked weight-store close must precede notice destruction. */
    if(*notice && lie_wake_close(notice,error)!=LIE_OK)return 4;
    return 0;
}
static int execute(const struct bench_options *o,lie_qwen_model_weights *host,const int32_t *ids,uint32_t n,FILE *out) {
    struct bench_options resolved=*o;o=&resolved;
    uint32_t ssd_tables=0,bf16_tables=0,fp8_tables=0,nvfp4_tables=0,table_count=lie_qwen_model_weights_config(host)->ple_count;
    for(uint32_t i=0;i<table_count;++i) {
        const lie_qwen_ple_weights *table=lie_qwen_model_weights_ple(host,i);
        lie_qwen_ple_table_kind kind=lie_qwen_ple_weights_table_kind(table);
        bf16_tables+=kind==LIE_QWEN_PLE_BF16;fp8_tables+=kind==LIE_QWEN_PLE_FP8;nvfp4_tables+=kind==LIE_QWEN_PLE_NVFP4;
        ssd_tables+=o->ple_on_ssd && kind==LIE_QWEN_PLE_AFFINE4;
    }
    resolved.ple_future=o->original_gdn && ssd_tables!=0;
    const char *ple_storage=!o->original_gdn?"legacy":!ssd_tables?"mapped-ram":ssd_tables==table_count?"ssd":"mixed";
    lie_error error={0};struct bench_plan p;lie_status r=plan(o,host,n,&p,&error);
    if(r!=LIE_OK) { diagnostic("plan",r,&error);return 2; }
    fprintf(out,"{\"event\":\"plan\",\"schema\":\"%s\",\"engine\":\"lie-owned-cuda\",\"prompt_tokens\":%u,\"output_limit\":%u,\"context\":%u,\"chunk\":%u,\"concurrency\":%u,\"kv_bits\":%u,\"weights_bytes\":%"PRIu64",\"loading_peak_device_bytes\":%"PRIu64",\"loading_staging_bytes\":%"PRIu64",\"session_device_bytes\":%"PRIu64",\"session_pinned_bytes\":%"PRIu64",\"session_host_bytes\":%"PRIu64",\"accounted_bytes\":%"PRIu64",\"memory_budget_bytes\":%"PRIu64",\"io_workers\":%u,\"io_worker_stack_bytes\":%"PRIu64",\"metadata_only\":%s",o->resident?"synapse-lie.cuda-bench.v2":"synapse-lie.cuda-bench.v1",n,o->outputs,o->context,p.session.max_rows,o->users,o->kv_bits,p.resident,p.weights.device_budget_bytes,p.weights.staging_budget_bytes,p.sizes.device_bytes,p.sizes.pinned_bytes,p.sizes.host_bytes,p.accounted,o->budget,p.io.workers,(uint64_t)p.io.workers*LIE_IO_WORKER_STACK_BYTES,o->plan_only?"true":"false");
    fprintf(out,",\"weight_groups\":%u,\"mtp_weight_groups\":%u",lie_qwen_model_weights_groups(host),lie_qwen_model_weights_mtp(host)?1u:0u);
    fprintf(out,",\"arrival_schedule\":\"%s\"",o->stagger_after_first_output?"after-first-output":"all-at-start");
    fprintf(out,",\"ple_storage\":\"%s\",\"future_lookups_enabled\":%s",ple_storage,o->ple_future?"true":"false");
    fprintf(out,",\"ple_on_ssd_requested\":%s,\"ple_bf16_tables\":%u,\"ple_ssd_tables\":%u",o->ple_on_ssd?"true":"false",bf16_tables,o->original_gdn?ssd_tables:0);
    fprintf(out,",\"ple_fp8_tables\":%u,\"ple_nvfp4_tables\":%u",fp8_tables,nvfp4_tables);
    fprintf(out,",\"original_artifacts\":%s,\"artifact_owned_host_bytes\":%"PRIu64,o->original_artifacts_directory?"true":"false",o->artifacts.owned_host_bytes);
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
    if(native_cold_path(o))fprintf(out,",\"accounted_scope\":\"original-model-capacity-estimate\",\"owner_bounds_are_capacity_admission\":false,\"prefill_rows_explicit\":%s,\"idle_workspace_decision_pending\":%s",o->chunk_explicit?"true":"false",o->chunk_explicit?"false":"true");
    if(native_cold_path(o))fprintf(out,",\"weight_loading\":\"native-gpu\",\"weight_admission\":\"original-indexed-capacity\",\"cold_read_workers\":%u,\"cold_layer_window\":2,\"cold_max_events\":%u,\"cold_host_bound_bytes\":%"PRIu64",\"cold_preparation_device_bound_bytes\":%"PRIu64",\"cold_read_host_bound_bytes\":%"PRIu64",\"cold_read_device_bound_bytes\":%"PRIu64",\"cpu_weight_staging_bytes\":0",
        LIE_WEIGHT_AHEAD_WORKERS,p.weight_loading.max_events,p.weight_loading.host_bytes,p.weight_loading.preparation_device_bound,p.weight_loading.read_host_bound,p.weight_loading.read_device_bound);
#endif
    fprintf(out,",\"draft_head_rows\":%u,\"draft_metadata_bytes\":%"PRIu64,p.draft_rows,p.draft_metadata);
    fprintf(out,",\"mtp_depth\":%u,\"draft_selection\":%u,\"draft_prefix\":%u,\"draft_mapped\":%s",o->mtp_depth,(unsigned)o->draft_selection,o->draft_prefix,lie_qwen_model_weights_draft(host)?"true":"false");
    fprintf(out,",\"logprobs\":%s,\"logprob_top\":%u,\"logprob_resource_scope\":\"startup-admitted-in-run\"",o->logprobs?"true":"false",o->logprob_top);
    fprintf(out,",\"gdn_flow\":\"%s\",\"cache_reserve_positions\":%u,\"cache_physical_positions\":%u,\"qsa_block_stride\":%u",o->original_gdn==3?"serial":o->original_gdn==2?"collective":o->original_gdn?"original-pending":"eager",p.cache_reserve,p.cache_capacity,p.qsa_blocks);
#ifdef LIE_CUDA_COLLECTIVE
    if(o->original_gdn==2)fprintf(out,",\"collective_slots\":%u,\"collective_device_bytes\":%"PRIu64",\"collective_pinned_bytes\":%"PRIu64",\"collective_metadata_bytes\":%"PRIu64,p.collective.slots,p.collective_sizes.device_bytes,p.collective_sizes.pinned_bytes,p.collective_sizes.metadata_bytes);
    if(o->original_gdn==2)fprintf(out,",\"prefill_schedule\":\"original-priority\",\"decode_share\":%.17g",o->decode_share);
    if(o->original_gdn==2)fputs(",\"sampling_position\":\"absolute-state-position\"",out);
    if(o->original_gdn==2)fprintf(out,",\"prefetch_schedule\":\"%s\"",o->ple_future?"original-selected-prompt":"none");
    if(o->original_gdn==3)fprintf(out,",\"serial_engine\":true,\"physical_vocabulary\":%u,\"serial_client_metadata_bytes\":%"PRIu64",\"graphs\":%s,\"prefix_cache\":\"%s\",\"context_window\":%u,\"runtime_sdk_bytes_unknown\":true,\"prefill_schedule\":\"original-serial\",\"sampling_position\":\"absolute-state-position\",\"prefetch_schedule\":\"%s\"",lie_qwen_model_weights_config(host)->vocab,p.serial_client_bytes,o->graphs?"true":"false",o->prefix_reuse?"reuse":"fresh",p.cache_capacity-o->mtp_depth-1,o->ple_future?"original-selected-prompt":"none");
#endif
    fprintf(out,",\"cache_policy\":\"%s\",\"cache_initial_positions\":%u,\"cache_growth_positions\":%u,\"cache_admission_extra_positions\":%u",o->original_gdn==3?"original-full-state":o->original_gdn?"native-dynamic":"fixed",o->original_gdn==3?p.cache_capacity:o->original_gdn && p.cache_capacity>256?256:p.cache_capacity,o->original_gdn && o->original_gdn!=3?8192:0,o->original_gdn && o->original_gdn!=3?8:0);
    fprintf(out,",\"memory_policy\":\"%s\",\"compute_queue\":\"%s\",\"memory_metadata_bytes\":%"PRIu64,o->original_gdn?"shared-native-pool":"private-arenas",o->original_gdn?"shared-ordered":"private-per-session",p.memory_metadata);
    uint32_t gather_workers=o->io_workers;
    uint32_t gather_helpers=p.pipeline_sizes.background_workers-p.pipeline_sizes.tables;
    fprintf(out,",\"ple_flow\":\"%s\",\"future_io_queues\":%u,\"future_io_workers\":%u,\"future_io_worker_stack_bytes\":%"PRIu64",\"gather_pool_workers\":%u,\"gather_pool_helper_threads\":%u,\"gather_pool_worker_stack_bytes\":%"PRIu64",\"direct_io_workers\":%u,\"future_host_bytes\":%"PRIu64",\"future_queue_bytes\":%"PRIu64,
            o->original_gdn?(o->ple_future?"original-read-ahead":"asynchronous-current-window"):"current-window",p.pipeline_sizes.tables,p.pipeline_sizes.tables,(uint64_t)p.pipeline_sizes.tables*LIE_IO_WORKER_STACK_BYTES,
            gather_workers,gather_helpers,(uint64_t)gather_helpers*LIE_IO_WORKER_STACK_BYTES,p.io.workers,p.pipeline_sizes.own_host_bytes,p.pipeline_sizes.queue_bytes);
    if(o->resident)fprintf(out,",\"warmups\":%u,\"repetitions\":%u,\"state_policy\":\"%s\"",o->warmups,o->repetitions,o->original_gdn==3?"original-serial-engine":o->original_gdn==2?"shared-original-slots":o->original_gdn?"reusable-slot-per-user":"fresh-session-per-trial");
    fputs("}\n",out);
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
    if(native_cold_path(o))capacity_report(out,o,&p,0);
#endif
    if(fflush(out))return 3;
    if(o->plan_only)return 0;
#ifndef LIE_XGRAMMAR_AVAILABLE
    if(o->grammar_enabled){fputs("Structured output requires the original XGrammar build backend\n",stderr);return 2;}
#endif
#ifdef LIE_CUDA_COLLECTIVE
    if(o->logprobs) {
        const lie_cuda_logprob_lse_bundle *bundle=original_lse(o);lie_cuda_logprob_lse_sizes sizes;
        if(!bundle || bundle->columns!=lie_qwen_model_weights_config(host)->vocab) {
            fputs("Original LSE build bundle differs from the model vocabulary\n",stderr);return 2;
        }
        r=lie_cuda_logprob_lse_plan(bundle,1,&sizes,&error);if(r!=LIE_OK){diagnostic("original LSE bundle admission",r,&error);return 2;}
    }
#endif
    if(p.accounted>o->budget || o->artifacts.owned_host_bytes>o->budget-p.accounted) { fputs("Declared memory budget is smaller than the accounted plan and retained artifacts\n",stderr);return 2; }
    lie_memory_live_options live_options;
    if(o->original_gdn) {
        r=lie_memory_live_options_parse(getenv("TENSORFOLD_MEMORY_RESERVE_GIB"),&live_options,&error);
        if(r!=LIE_OK) { diagnostic("memory reserve",r,&error);return 2; }
    }
#ifndef LIE_SESSION_STUB
    if(o->original_gdn) {
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
        if(native_cold_path(o)) {
            lie_memory_live_observation observation;lie_memory_live_result available;
            r=lie_cuda_memory_available_observation(&live_options,&observation,&available,&error);
            if(r!=LIE_OK) {diagnostic("original capacity observation",r,&error);return 2;}
            if(observation.host_known && !observation.integrated) {
                uint64_t staging;r=lie_memory_live_host_staging(&live_options,observation.host_total_bytes,observation.host_available_bytes,&staging,&error);
                if(r!=LIE_OK || p.capacity_weights.staging>staging) {fputs("Original capacity host staging exceeds available host memory\n",stderr);return 2;}
            }
            uint64_t budget=available.available_bytes<o->budget?available.available_bytes:o->budget;
            r=capacity_decide(o,lie_qwen_model_weights_checkpoint_config(host)->context,budget,
                observation.host_known && observation.integrated,observation.host_available_bytes,&p,&error);
            if(r!=LIE_OK) {diagnostic("original observed capacity",r,&error);return 2;}
            if(!o->chunk_explicit) {
                int device,major,minor;cudaError_t code=cudaGetDevice(&device);
                if(code==cudaSuccess)code=cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device);
                if(code==cudaSuccess)code=cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,device);
                if(code!=cudaSuccess) {fprintf(stderr,"Original prompt capability observation: %s\n",cudaGetErrorString(code));return 2;}
                lie_qwen_capacity_prompt_options prompt={(uint32_t)major,(uint32_t)minor,1,0,0,1};
                lie_qwen_capacity_prompt_choice choice;
                r=lie_qwen_capacity_prompt_choose(lie_qwen_model_weights_config(host),&p.capacity_geometry,&prompt,&p.capacity_receipt,&choice,&error);
                if(r!=LIE_OK) {diagnostic("original idle prompt plan",r,&error);return 2;}
                if(choice.expanded) {
                    /* Replan concrete scratch/pipeline owners only. Preserve
                     * original baseline window, restart and table-page choices. */
                    lie_capacity_plan baseline=p.capacity_plan;lie_qwen_capacity_geometry geometry=p.capacity_geometry;
                    resolved.chunk=choice.prefill_rows;r=plan(o,host,n,&p,&error);
                    if(r!=LIE_OK) {diagnostic("expanded original prompt resources",r,&error);return 2;}
                    p.capacity_geometry=geometry;p.capacity_plan=baseline;p.capacity_plan.options.geometry.context=&p.capacity_geometry;
                    p.capacity_receipt=choice.receipt;p.accounted=choice.receipt.total_bytes_estimate;
                    p.prompt_workspace_bytes=choice.workspace_bytes;p.prompt_workspace_expanded=1;
                }
            }
            if(p.accounted>o->budget || o->artifacts.owned_host_bytes>o->budget-p.accounted) {
                fputs("Observed original plan and retained artifacts exceed declared memory budget\n",stderr);return 2;
            }
            p.memory.pool.budget_bytes=p.capacity_receipt.budget_bytes;
            capacity_report(out,o,&p,1);if(fflush(out))return 3;
        } else
#endif
        {
            lie_memory_live_result available;
            if(lie_cuda_memory_available(&live_options,&available,&error)!=LIE_OK || p.accounted>available.available_bytes) { fputs("Original memory observation refused the accounted plan\n",stderr);return 2; }
        }
    } else {
        size_t available,device_total;cudaError_t ce=cudaMemGetInfo(&available,&device_total);
        if(ce!=cudaSuccess || p.accounted>available) { fputs("CUDA memory observation refused the accounted plan\n",stderr);return 2; }
    }
#endif
    lie_cuda_qwen_weights *weights=NULL;lie_io *io=NULL;lie_qwen_ple_pipeline *pipeline=NULL;lie_wake *notice=NULL;
    lie_cuda_memory *memory=NULL;
#ifdef LIE_CUDA_COLLECTIVE
    lie_cuda_qwen_collective *collective=NULL;
    lie_serial_bench *serial=NULL;
#endif
    lie_cuda_qwen_execution *slots[BENCH_USERS]={0};
    int status=0;uint32_t trials=0;uint64_t begin=now_ns(),load_end=0,io_end=0,shared_setup_ns=0;
    if(!begin)return 3;
    if(o->resident) {
        fputs("{\"event\":\"input\",\"ids\":[",out);
        for(uint32_t i=0;i<n;++i)fprintf(out,"%s%d",i?",":"",ids[i]);
        fputs("]}\n",out);
        if(fflush(out))return 3;
    }
    uint64_t load_start=now_ns();
#define CHECK(call,label) do { r=(call);if(r!=LIE_OK) { diagnostic(label,r,&error);status=3;goto cleanup; } } while(0)
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
    if(!native_cold_path(o))
#endif
    CHECK(lie_qwen_model_weights_verify(host,&error),"calibration");
    if(native_cold_path(o)) {
        uint64_t setup=now_ns();lie_wake_options wake={10,lie_wake_storage()};
        CHECK(lie_wake_create(&wake,&notice,&error),"shared read wake");
        if(lie_io_create_notified(&p.io,notice,&io)!=LIE_IO_OK) {status=3;goto cleanup;}
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
        CHECK(lie_qwen_ple_pipeline_create_storage(host,io,notice,&p.pipeline,o->ple_on_ssd?LIE_QWEN_PLE_SSD:LIE_QWEN_PLE_MAPPED,1,&pipeline,&error),"deferred shared PLE pipeline");
#else
        CHECK(lie_qwen_ple_pipeline_create_storage(host,io,notice,&p.pipeline,o->ple_on_ssd?LIE_QWEN_PLE_SSD:LIE_QWEN_PLE_MAPPED,0,&pipeline,&error),"shared PLE pipeline");
#endif
        CHECK(lie_qwen_ple_pipeline_startup_enable(pipeline,p.table_startup.total_bytes,&error),"original table startup admission");
        shared_setup_ns=now_ns()-setup;
        fprintf(out,"{\"event\":\"table_startup_plan\",\"scope\":\"cold-temporary-readers\",\"tables\":%u,\"readers\":%u,\"source_bytes\":%"PRIu64",\"metadata_bytes\":%"PRIu64",\"scratch_bytes\":%"PRIu64",\"worker_stack_bytes\":%"PRIu64"}\n",
            p.table_startup.tables,p.table_startup.readers,p.table_startup.source_bytes,p.table_startup.own_bytes+p.table_startup.reader_metadata_bytes,p.table_startup.scratch_bytes,p.table_startup.worker_stack_bytes);
    }
    if(o->original_gdn) {
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
        if(native_cold_path(o))CHECK(lie_cuda_memory_create_queued(&p.memory,p.weight_loading.max_events,&memory,&error),"shared queued CUDA memory creation");
        else
#endif
        CHECK(lie_cuda_memory_create(&p.memory,&memory,&error),"shared CUDA memory creation");
    }
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
    if(native_cold_path(o))CHECK(lie_cuda_qwen_weights_create_native(host,&p.weights,memory,&weights,&error),"native weight creation");
    else
#endif
    CHECK(memory?lie_cuda_qwen_weights_create_shared(host,&p.weights,memory,&weights,&error):lie_cuda_qwen_weights_create(host,&p.weights,&weights,&error),"weight creation");
    if(native_cold_path(o)) {
        struct weight_loading loading={load_start,o->timeout};
        fprintf(out,"{\"event\":\"weight_reader_plan\",\"scope\":\"%s\",\"piece_bytes\":%u,\"slots\":2,\"metadata_bytes\":%"PRIu64",\"pinned_bytes\":%"PRIu64",\"fallback_bytes\":%"PRIu64"}\n",
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
            "cold-text-original-reader",
#else
            "cold-embedding-original-reader",
#endif
            LIE_DIRECT_READ_PIECE,p.weight_reader.reader.metadata_bytes,p.weight_reader.reader.pinned_bytes,p.weight_reader.fallback_bytes);
        lie_cuda_qwen_weight_load_control control={1,sizeof(control),&loading,weight_loading_before};
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
        r=lie_cuda_qwen_weights_load_native_tables(weights,pipeline,&control,&error);
#else
        r=lie_cuda_qwen_weights_load_text_tables(weights,pipeline,&control,&error);
#endif
        if(r!=LIE_OK) {diagnostic("original text weight loading",r,&error);status=interrupted?130:r==LIE_CANCELLED?124:3;goto cleanup;}
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
        lie_cuda_qwen_weight_loading_state cold;CHECK(lie_cuda_qwen_weights_loading_snapshot(weights,&cold,&error),"native weight-loading retirement");
        fprintf(out,"{\"event\":\"weight_loading_retired\",\"scope\":\"native-cold-load\",\"calibration_ns\":%"PRIu64",\"original_load_ns\":%"PRIu64",\"read_workers_started\":%u,\"read_workers_retired\":%u,\"submitted_runs\":%"PRIu64",\"ahead_tensors\":%"PRIu64",\"direct_tensors\":%"PRIu64",\"get_source_bytes\":%"PRIu64",\"oldest_layer_waits\":%"PRIu64",\"page_release_calls\":%"PRIu64",\"page_release_advised\":%"PRIu64",\"cache_releases\":%"PRIu64",\"retired\":%s}\n",
            cold.calibration_ns,cold.load_ns,cold.ahead.workers_started,cold.ahead.workers_retired,cold.ahead.submitted_runs,
            cold.source.ahead_tensors,cold.source.direct_tensors,cold.source.source_bytes,cold.window.oldest_waits,
            cold.page_release_calls,cold.page_release_advised,cold.cache_releases,cold.retired?"true":"false");
#endif
        for(;;) {
            lie_wake_events events;CHECK(lie_wake_drain(notice,&events,&error),"table startup notice");
            uint32_t ready;CHECK(lie_qwen_ple_pipeline_startup_poll(pipeline,&ready,&error),"table startup retirement");
            if(ready)break;
            if(interrupted || now_ns()-load_start>(uint64_t)o->timeout*1000000000) {status=interrupted?130:124;goto cleanup;}
            struct pollfd fd={lie_wake_fd(notice,LIE_WAKE_NOTICE),POLLIN,0};if(wait_for(&fd,1,-1)) {status=3;goto cleanup;}
        }
        CHECK(lie_qwen_ple_pipeline_startup_ready(pipeline,&error),"original table reads before State");
        lie_qwen_ple_startup_state tables;CHECK(lie_qwen_ple_pipeline_startup_snapshot(pipeline,&tables,&error),"retired table startup");
        fprintf(out,"{\"event\":\"table_startup_retired\",\"started\":%u,\"complete\":%u,\"pending\":%u,\"live_scratch_bytes\":%"PRIu64",\"status\":%u}\n",tables.started,tables.complete,tables.pending,tables.live_scratch_bytes,(unsigned)tables.status);
    } else for(uint32_t i=0;i<lie_qwen_model_weights_groups(host);++i) {
        if(interrupted || now_ns()-load_start>(uint64_t)o->timeout*1000000000) { status=interrupted?130:124;goto cleanup; }
        CHECK(lie_cuda_qwen_weights_load(weights,i,&error),"weight loading");
    }
    load_end=now_ns();
    if(o->original_gdn && !native_cold_path(o)) {
        lie_wake_options wake={10,lie_wake_storage()};CHECK(lie_wake_create(&wake,&notice,&error),"shared read wake");
        if(lie_io_create_notified(&p.io,notice,&io)!=LIE_IO_OK) { status=3;goto cleanup; }
        CHECK(lie_qwen_ple_pipeline_create_storage(host,io,notice,&p.pipeline,o->ple_on_ssd?LIE_QWEN_PLE_SSD:LIE_QWEN_PLE_MAPPED,0,&pipeline,&error),"shared PLE pipeline");
    } else if(!o->original_gdn && lie_io_create(&p.io,&io)!=LIE_IO_OK) { status=3;goto cleanup; }
    io_end=now_ns();
    if(!native_cold_path(o))shared_setup_ns=io_end-load_end;
    if(o->resident) {
        fprintf(out,"{\"event\":\"loaded\",\"status\":0,\"load_ns\":%"PRIu64",\"shared_setup_ns\":%"PRIu64"}\n",load_end-load_start,shared_setup_ns);
        if(fflush(out)) { status=3;goto cleanup; }
    }
    uint32_t total=o->resident?o->warmups+o->repetitions:1;
    for(uint32_t trial=0;trial<total;++trial) {
        if(interrupted) { status=130;break; }
        if(o->resident) {
            fprintf(out,"{\"event\":\"trial\",\"trial\":%u,\"warmup\":%s}\n",trial,trial<o->warmups?"true":"false");
            if(fflush(out)) { status=3;break; }
        }
#ifdef LIE_CUDA_COLLECTIVE
        if(o->original_gdn==3)status=run_serial_trial(o,&p,weights,io,pipeline,notice,ids,n,out,load_end-load_start,memory,&serial);
        else
        if(o->original_gdn==2)status=run_collective_trial(o,&p,weights,io,pipeline,notice,ids,n,out,load_end-load_start,memory,&live_options,&collective);
        else
#endif
        status=run_trial(o,&p,weights,io,pipeline,notice,ids,n,out,load_end-load_start,o->resident?now_ns():load_end,o->resident && o->original_gdn?slots:NULL,memory,o->original_gdn?&live_options:NULL);
        if(status==4)return 4; /* Preserve the shared owners while a session may hold a loan. */
        ++trials;
        if(o->resident)fprintf(out,"{\"event\":\"trial_complete\",\"trial\":%u,\"exit_code\":%d}\n",trial,status);
        if(fflush(out))status=3;
        if(status)break;
    }
cleanup:
#ifdef LIE_CUDA_COLLECTIVE
    if(serial && close_serial_bench(&serial,notice,status!=0,&error))return 4;
    if(collective) {
        if(status && lie_cuda_qwen_collective_cancel(collective,&error)!=LIE_OK)return 4;
        for(;;) {r=lie_cuda_qwen_collective_close(&collective,&error);if(r==LIE_OK)break;
            if(r!=LIE_INVALID) {diagnostic("collective retirement",r,&error);return 4;}
            struct pollfd fd={lie_wake_fd(notice,LIE_WAKE_NOTICE),POLLIN,0};(void)wait_for(&fd,1,10);lie_wake_events events;(void)lie_wake_drain(notice,&events,&error);
        }
    }
#endif
    for(uint32_t i=0;i<o->users;++i)if(slots[i] && lie_cuda_qwen_execution_close(&slots[i],&error)!=LIE_OK)return 4;
    if(pipeline) {
        lie_qwen_ple_pipeline_state ps;r=lie_qwen_ple_pipeline_snapshot(pipeline,&ps,&error);
        if(r!=LIE_OK) { diagnostic("PLE pipeline snapshot",r,&error);return 4; }
        uint32_t threads=0,ssd_pool_counted=0;
        for(uint32_t i=0;i<p.pipeline_sizes.tables;++i) {
            lie_io_pool_state pool;r=lie_qwen_ple_pipeline_gather_snapshot(pipeline,i,&pool,&error);if(r!=LIE_OK)return 4;
            if(lie_qwen_ple_pipeline_table_storage(pipeline,i)==LIE_QWEN_PLE_SSD) {
                if(!ssd_pool_counted)threads+=pool.threads_started;
                ssd_pool_counted=1;
            } else threads+=pool.threads_started;
        }
        fprintf(out,"{\"event\":\"ple_gather_workers\",\"started\":%u,\"maximum\":%u,\"participants_per_pool\":%u,\"direct_workers\":%u,\"future_workers\":%u}\n",threads,gather_helpers,gather_workers,p.io.workers,p.pipeline_sizes.tables);
        fprintf(out,"{\"event\":\"ple_read_ahead\",\"submitted\":%"PRIu64",\"hits\":%"PRIu64",\"misses\":%"PRIu64",\"duplicates\":%"PRIu64",\"evicted\":%"PRIu64",\"source_bytes\":%"PRIu64",\"staged_bytes\":%"PRIu64"}\n",ps.submitted,ps.hits,ps.misses,ps.duplicates,ps.evicted,ps.source_bytes,ps.staged_bytes);
        uint64_t virtual_bytes;r=lie_qwen_ple_pipeline_mapping_snapshot(pipeline,&virtual_bytes,&error);if(r!=LIE_OK)return 4;
        fprintf(out,"{\"event\":\"%s\",\"mapped_virtual_bytes\":%"PRIu64",\"algorithm\":\"%s\",\"source_byte_scope\":\"%s\"}\n",
            ssd_tables && ssd_tables!=table_count?"ple_mixed_gather":ssd_tables?"ple_ssd_gather":"ple_mapped_gather",virtual_bytes,
            ssd_tables && ssd_tables!=table_count?"original-per-table":ssd_tables?"original-unique-component-runs-inverse":
                bf16_tables+fp8_tables+nvfp4_tables==table_count?"original-per-shard-balanced":bf16_tables+fp8_tables+nvfp4_tables?"original-per-table":"original-per-file-balanced",
            ssd_tables && ssd_tables!=table_count?"per-table-format":ssd_tables?"unique-rows-per-gather":"copied-rows-including-duplicates");
    }
    if(close_shared(&io,&weights,&pipeline,&notice,&error))return 4;
    if(memory) {
        lie_cuda_memory_status ms;if(lie_cuda_memory_snapshot(memory,&ms,&error)!=LIE_OK)return 4;
        fprintf(out,"{\"event\":\"native_memory\",\"allocated_bytes\":%"PRIu64",\"reserved_bytes\":%"PRIu64",\"peak_reserved_bytes\":%"PRIu64",\"queue_pins\":%u,\"failed\":%u}\n",ms.pool.allocated_bytes,ms.pool.reserved_bytes,ms.pool.peak_reserved_bytes,ms.pins,ms.failed);
        if(lie_cuda_memory_close(&memory,&error)!=LIE_OK)return 4;
    }
    if(o->resident)fprintf(out,"{\"event\":\"complete\",\"exit_code\":%d,\"trials\":%u,\"campaign_ns\":%"PRIu64"}\n",status,trials,now_ns()-begin);
    else fprintf(out,"{\"event\":\"complete\",\"exit_code\":%d}\n",status);
    if(fflush(out))status=3;
    return status;
#undef CHECK
}
static void usage(void) {
    fputs("Usage: synapse-lie-bench --model DIR --tokens FILE [--plan-only]\n"
#ifdef LIE_MODELOPT_BENCH
          "  --backend modelopt    C17 ModelOpt text serial path; use with --help for its options\n"
#endif
          "  --memory-budget-mib N  Declared resource ceiling, required for execution\n"
          "  --output FILE         Exclusive JSONL file, or - for stdout\n"
          "  --context N --chunk N --output-tokens N --concurrency N --kv-bits 4|8|16\n"
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
          "                        Native serial context is the logical prompt/reply window; cache adds depth+1 slots\n"
          "                        Admission uses the original model estimate; conservative owner bounds are reported separately\n"
          "                        Native serial rows use original automatic 2048/4096; --chunk overrides\n"
          "                        TENSORFOLD_PREFILL_ROWS=256..16384 fixes rows when --chunk is omitted\n"
#endif
          "  --seed N --temperature N --top-k N --top-p N --ignore-eos --timeout SECONDS\n"
          "  --io-workers N        PLE gather participants, 1..64 (caller included)\n"
          "  --ple-on-ssd          SSD n-gram tables (default in original/collective/serial flows)\n"
          "  --ple-on-ram          Select mapped RAM n-gram tables instead\n"
          "                        SSD accepts native 64 or fallback 16 PLE workers; KV storage is independent\n"
          "  --sampling device|host  Device default; host is an explicit comparison control\n"
          "  --mtp-depth N         Original chain depth 0..15 (default 6); 0 omits MTP weights\n"
          "  --draft-vocab default|all|N  Original subset or existing main-head vocabulary\n"
          "  --draft-vocab-file FILE     Original sorted/unique integer-table IDs (bounded ASCII)\n"
          "  --gdn-flow eager       Legacy eager comparison flow\n"
          "  --gdn-flow original    Retained-pending comparison flow\n"
#ifdef LIE_CUDA_COLLECTIVE
          "  --gdn-flow collective  Patched MLX MultiDecoder path (default; five slots at C1)\n"
          "  --gdn-flow serial      Original complete serial C17 engine startup/request path (qualification opt-in, C1/device)\n"
          "  --graphs 0|1          Original serial graphs (default 1)\n"
          "  --prefix-cache fresh|reuse  Serial kept-prefix policy (default fresh; attention KV remains enabled)\n"
          "  --marker-openers FILE --marker-assistant FILE  Exact original template marker IDs, bounded ASCII\n"
          "  --decode-share N      Original live decode/pass time share (default 0; collective only)\n"
          "  --stagger-after-first-output  Queue requests 2..N only after request 1 emits its first token (collective only)\n"
          "  --mode ar|mtp         Shared original Stream requests (default ar; collective/device only)\n"
          "  --mtp-confidence N    Original initial/grouped MTP threshold, 0..1 (default 0.7)\n"
          "  --mtp-copy 0|1        Original indexed copy drafts (default 0; TENSORFOLD_MTP_COPY=1 enables)\n"
          "  --logprobs N          Raw target logprobs and N alternatives (0 = chosen only; collective/device)\n"
          "                        Requires a built original LSE bundle; no approximate fallback\n"
          "  --original-artifacts DIR  Original marker/TokenizerInfo/LSE package, bound to model metadata\n"
          "  --grammar-kind json|json_schema|regex|choice|grammar  Original structured reply constraint\n"
          "  --grammar-tokenizer-info FILE  Exact original HF/XGrammar tokenizer (or artifact package)\n"
          "  --grammar-spec FILE    Counted original specification; required except kind json\n"
          "  --grammar-fields FILE  Original JSON request fields, precedence and required-tool refusal\n"
          "  --grammar-think-end N  Activate after this physical token; -1 immediately (default)\n"
#endif
          "  --warmups N --repetitions N  Resident trials, one weight load (total <=128); original flow reuses slots\n"
          "  --prefill-heads  Compute unused intermediate prompt logits for comparison\n"
          "Input: whitespace-separated physical token IDs. CUDA text AR or collective MTP; no tokenizer or vision.\n",stdout);
}
int main(int argc,char **argv) {
#ifdef LIE_ANTIREZ_Q2_BENCH
    for(int i=1;i+1<argc;++i)if(!strcmp(argv[i],"--backend") &&
        !strcmp(argv[i+1],"antirez-q2"))
        return lie_antirez_q2_bench_main(argc,argv);
#endif
#ifdef LIE_MODELOPT_BENCH
    for(int i=1;i+1<argc;++i)if(!strcmp(argv[i],"--backend") &&
        !strcmp(argv[i+1],"modelopt"))
        return lie_modelopt_bench_main(argc,argv);
#endif
    if(argc==2 && !strcmp(argv[1],"--help")) { usage();return 0; }
    struct bench_options o;if(!options(argc,argv,&o)) { usage();return 2; }
    struct sigaction action={0};action.sa_handler=stop;sigemptyset(&action.sa_mask);
    if(sigaction(SIGINT,&action,NULL) || sigaction(SIGTERM,&action,NULL))return 3;
    signal(SIGPIPE,SIG_IGN);
    lie_weight_index *index=NULL;lie_qwen_model_weights *host=NULL;lie_qwen_mlx_config config;lie_error error={0};
    lie_status r=lie_weight_index_open(o.model,&index,&error);
    if(r==LIE_OK)r=lie_qwen_mlx_config_load(index,&config,&error);
    int64_t *draft_ids=NULL;size_t draft_count=0;
    /* Loading is selected in the shared core without rewriting checkpoint
     * capability. Depth0 also skips an unused draft-vocabulary artifact. */
    if(r==LIE_OK && o.mtp_depth && config.mtp_layers && o.draft_ids_file)r=draft_ids_load(o.draft_ids_file,&draft_ids,&draft_count,&error);
    lie_qwen_draft_selection selection={1,sizeof(selection),o.draft_selection,o.draft_prefix,draft_ids,draft_count,
        o.budget && o.budget<SIZE_MAX?(size_t)o.budget:SIZE_MAX};
    if(r==LIE_OK)r=lie_qwen_model_weights_bind_load(index,&config,o.mtp_depth!=0,&selection,&host,&error);
    free(draft_ids);draft_ids=NULL;
    if(r!=LIE_OK) { diagnostic("metadata",r,&error);lie_weight_index_close(&index);return 2; }
    int32_t *ids=NULL;uint32_t n=0;int status=2,markers_valid=1;lie_original_artifacts *artifacts=NULL;
    if(o.original_artifacts_directory) {
        int32_t stops[sizeof(config.eos)/sizeof(config.eos[0])];
        if(config.eos_count>sizeof(stops)/sizeof(stops[0])) {
            fputs("Original artifact stop IDs exceed checkpoint storage\n",stderr);lie_qwen_model_weights_close(&host);lie_weight_index_close(&index);return 2;
        }
        for(uint32_t i=0;i<config.eos_count;++i)stops[i]=(int32_t)config.eos[i];
        uint32_t features=(o.original_gdn==3?LIE_ORIGINAL_MARKERS:0)|(o.grammar_enabled?LIE_ORIGINAL_GRAMMAR:0)|(o.logprobs?LIE_ORIGINAL_LSE:0);
        lie_original_artifacts_options artifact_options={1,sizeof(artifact_options),config.vocab,features,config.eos_count,stops,
            o.budget?o.budget:UINT64_C(128)*MIB};
        r=lie_original_artifacts_open(o.original_artifacts_directory,o.model,&artifact_options,&artifacts,&error);
        if(r==LIE_OK)r=lie_original_artifacts_get(artifacts,&o.artifacts,&error);
        if(r!=LIE_OK) {diagnostic("original artifacts",r,&error);markers_valid=0;}
        else {o.marker_openers_ids=(int32_t *)o.artifacts.openers;o.marker_opener_count=o.artifacts.opener_count;
            o.marker_assistant_ids=(int32_t *)o.artifacts.assistant;o.marker_assistant_count=o.artifacts.assistant_count;}
    }
    if(o.marker_openers_file && !read_tokens(o.marker_openers_file,config.vocab,config.vocab,&o.marker_openers_ids,&o.marker_opener_count))markers_valid=0;
    if(markers_valid && o.marker_assistant_file && !read_tokens(o.marker_assistant_file,2048,config.vocab,&o.marker_assistant_ids,&o.marker_assistant_count))markers_valid=0;
    if(!markers_valid)fputs("Invalid original template marker ID artifact\n",stderr);
    else if(!read_tokens(o.tokens,o.context-o.outputs,config.vocab,&ids,&n))fputs("Invalid or oversized physical-token file\n",stderr);
    else {
        FILE *out=!strcmp(o.output,"-")?stdout:fopen(o.output,"wx");
        if(!out)fputs("Cannot create exclusive benchmark output\n",stderr);
        else { status=execute(&o,host,ids,n,out);if(out!=stdout && fclose(out))status=status?status:3; }
    }
    if(status==4)return 4; /* Failed retirement: do not invalidate borrowed metadata. */
    if(!o.original_artifacts_directory) {free(o.marker_openers_ids);free(o.marker_assistant_ids);}
    lie_original_artifacts_close(&artifacts,&error);free(ids);lie_qwen_model_weights_close(&host);lie_weight_index_close(&index);return status;
}
