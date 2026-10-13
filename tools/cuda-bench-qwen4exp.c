/* SPDX-License-Identifier: MIT */
/* Physical-token Antirez Qwen4Exp Q2 benchmark over the shared C17 runtime. */
#define _GNU_SOURCE
#include "lie/cuda_q8_0_mm.h"
#include "lie/cuda_direct_reader.h"
#include "lie/cuda_gdn.h"
#include "lie/cuda_memory_live.h"
#include "lie/cuda_reduce.h"
#include "lie/cuda_qwen4exp_runtime.h"
#include "lie/cuda_qwen4exp_linear.h"
#include "lie/cuda_qwen4exp_weights.h"
#include "lie/gguf.h"
#include "lie/qwen4exp_gguf.h"
#include "lie/qwen4exp_memory_admission.h"
#include "lie/qwen4exp_ple_table.h"
#include <cuda_runtime_api.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define MIB UINT64_C(1048576)
#define MAX_TOKEN_FILE (16u*1024u*1024u)
#define MAX_CONTEXT 262144u
#define MAX_ROWS (65535u/11u)
#define GREEDY_SAMPLER_DEVICE_BUDGET (UINT64_C(16)*MIB)
#define GREEDY_SAMPLER_PINNED_BUDGET (UINT64_C(16)*MIB)
#define GREEDY_SAMPLER_METADATA_BUDGET (UINT64_C(2)*MIB)

typedef struct {
    const char *model,*tokens,*output;
    uint32_t context,chunk,outputs,warmups,repetitions,kv_bits,timeout,io_workers,sessions;
    uint32_t top_k;
    double temperature,top_p,min_p;
    uint64_t seed;
    uint64_t sampler_device_budget,sampler_pinned_budget,sampler_metadata_budget;
    uint64_t memory_budget,host_budget,workspace_budget,fp8_prefill_budget;
    uint32_t plan_only,expert_decode_grouped,shared_expert_fusion,gdn_projection_fusion,qsa_projection_fusion,ple_read_ahead;
    uint32_t packed_gate_up_prefill,packed_down_prefill,packed_expert_decode,packed_dense_decode;
    uint32_t packed_joint_decode;
} options;

int lie_antirez_q2_bench_main(int argc,char **argv);

static void usage(FILE *out) {
    fputs("Usage: synapse-lie-bench --backend antirez-q2 --model FILE.gguf --tokens FILE [options]\n"
          "  --context N             Context capacity (default 262144)\n"
          "  --chunk N               Physical prefill rows per forward (default 2048)\n"
          "  --output-tokens N       Fixed output token count (default 256)\n"
          "  --sessions N            Use N States and collective decode; prefill stays serial (1..16)\n"
          "  --temperature N         Sampling temperature (default 0/greedy)\n"
          "  --top-k N               Sampling top-k (default 0/unrestricted)\n"
          "  --top-p N               Sampling top-p in [0,1] (default 1)\n"
          "  --min-p N               Sampling min-p (default 0)\n"
          "  --seed N                Sampling seed (default 0)\n"
          "  --kv-bits 0|4|8         BF16, packed U4 or I8 KV (default 0/BF16)\n"
          "  --expert-decode direct|grouped  Expert decode path (default direct)\n"
          "  --shared-experts separate|prefill|decode|both  Q8 fusion (default separate)\n"
          "  --packed-gate-up-prefill on|off  SP03 IQ2 tile candidate (default off)\n"
          "  --packed-down-prefill on|off  SP04 Q2 down tile candidate (default off)\n"
          "  --packed-expert-decode off|gate-up|down|both  SP06 tile decode (default off)\n"
          "  --packed-dense-decode on|off  Diagnostic Q8 K32 packed override (default on)\n"
          "  --packed-joint-decode on|off  Packed joint Q8 for selected decode fusion (default on)\n"
          "  --gdn-projection separate|prefill|decode|both  Typed Q8/F32 input projection (default separate)\n"
          "  --qsa-projection separate|prefill|decode|both  Joint Q8 input projection (default separate)\n"
          "  --io-workers N          Fixed SSD PLE read participants, 1..64 (default 4; native 64)\n"
          "  --ple-read-ahead on|off  Next-chunk SSD futures (default on; one extra dispatch worker)\n"
          "  --memory-budget-mib N   Upper bound for this run (default: observed free GPU memory)\n"
          "  --host-budget-mib N     Host metadata/staging bound (default: observed available host memory)\n"
          "  --fp8-prefill-budget-mib N  Opt in to TensorFold W8A8 Q8 prefill sidecars (default 0/off)\n"
          "  --warmups N --repetitions N  Resident-weight trials (default 1 and 3)\n"
          "  --timeout N             Per-trial deadline in seconds (default 3600)\n"
          "  --plan-only             Print validated memory plan without loading weights\n"
          "  --output FILE           Exclusive JSONL output (default stdout)\n"
          "Input is whitespace-separated physical token IDs; no tokenizer or MTP.\n",out);
}
static int number(const char *s,uint64_t *out) {
    if(!s||!*s)return 0;
    uint64_t n=0;
    for(;*s;++s) {if(*s<'0'||*s>'9')return 0;unsigned d=(unsigned)(*s-'0');if(n>(UINT64_MAX-d)/10u)return 0;n=n*10u+d;}
    *out=n;return 1;
}
static int decimal(const char *s,double *out) {
    if(!s||!*s||!out)return 0;
    uint64_t whole=0,fraction=0,scale=1;uint32_t digits=0,fractional=0;
    int point=0;
    for(;*s;++s) {
        if(*s=='.'&&!point){point=1;continue;}
        if(*s<'0'||*s>'9')return 0;
        const uint32_t d=(uint32_t)(*s-'0');++digits;
        if(point) {
            if(++fractional>9u)return 0;
            fraction=fraction*10u+d;scale*=10u;
        } else {
            if(whole>(UINT64_MAX-d)/10u)return 0;
            whole=whole*10u+d;
        }
    }
    if(!digits)return 0;
    *out=(double)whole+(double)fraction/(double)scale;
    return isfinite(*out);
}
static int account_bytes(uint64_t *total,uint64_t add) {
    if(!total||add>UINT64_MAX-*total)return 0;
    *total+=add;return 1;
}
static int options_parse(int argc,char **argv,options *out) {
    options o={.context=MAX_CONTEXT,.chunk=2048,.outputs=256,.sessions=1u,
        .top_p=1.0,.warmups=1,
        .repetitions=3,.timeout=3600,.io_workers=4u,.ple_read_ahead=1u,
        .packed_dense_decode=1u};
    uint32_t packed_joint_explicit=0u;
    for(int i=1;i<argc;++i) {
        const char *key=argv[i];if(!strcmp(key,"--backend")) {if(++i>=argc||strcmp(argv[i],"antirez-q2"))return 0;continue;}
        if(!strcmp(key,"--help"))return 0;
        if(!strcmp(key,"--plan-only")){o.plan_only=1;continue;}
        if(i+1>=argc)return 0;
        const char *v=argv[++i];uint64_t n=0;
        if(!strcmp(key,"--model"))o.model=v;
        else if(!strcmp(key,"--tokens"))o.tokens=v;
        else if(!strcmp(key,"--output"))o.output=v;
        else if(!strcmp(key,"--expert-decode")) {
            if(!strcmp(v,"direct"))o.expert_decode_grouped=0u;
            else if(!strcmp(v,"grouped"))o.expert_decode_grouped=1u;
            else return 0;
        }
        else if(!strcmp(key,"--shared-experts")) {
            if(!strcmp(v,"separate"))o.shared_expert_fusion=0u;
            else if(!strcmp(v,"prefill"))o.shared_expert_fusion=1u;
            else if(!strcmp(v,"decode"))o.shared_expert_fusion=2u;
            else if(!strcmp(v,"both"))o.shared_expert_fusion=3u;
            else return 0;
        }
        else if(!strcmp(key,"--packed-gate-up-prefill")) {
            if(!strcmp(v,"on"))o.packed_gate_up_prefill=1u;
            else if(!strcmp(v,"off"))o.packed_gate_up_prefill=0u;
            else return 0;
        }
        else if(!strcmp(key,"--packed-down-prefill")) {
            if(!strcmp(v,"on"))o.packed_down_prefill=1u;
            else if(!strcmp(v,"off"))o.packed_down_prefill=0u;
            else return 0;
        }
        else if(!strcmp(key,"--packed-expert-decode")) {
            if(!strcmp(v,"off"))o.packed_expert_decode=0u;
            else if(!strcmp(v,"gate-up"))o.packed_expert_decode=1u;
            else if(!strcmp(v,"down"))o.packed_expert_decode=2u;
            else if(!strcmp(v,"both"))o.packed_expert_decode=3u;
            else return 0;
        }
        else if(!strcmp(key,"--packed-dense-decode")) {
            if(!strcmp(v,"on"))o.packed_dense_decode=1u;
            else if(!strcmp(v,"off"))o.packed_dense_decode=0u;
            else return 0;
        }
        else if(!strcmp(key,"--packed-joint-decode")) {
            if(!strcmp(v,"on"))o.packed_joint_decode=1u;
            else if(!strcmp(v,"off"))o.packed_joint_decode=0u;
            else return 0;
            packed_joint_explicit=1u;
        }
        else if(!strcmp(key,"--gdn-projection")) {
            if(!strcmp(v,"separate"))o.gdn_projection_fusion=0u;
            else if(!strcmp(v,"prefill"))o.gdn_projection_fusion=1u;
            else if(!strcmp(v,"decode"))o.gdn_projection_fusion=2u;
            else if(!strcmp(v,"both"))o.gdn_projection_fusion=3u;
            else return 0;
        }
        else if(!strcmp(key,"--qsa-projection")) {
            if(!strcmp(v,"separate"))o.qsa_projection_fusion=0u;
            else if(!strcmp(v,"prefill"))o.qsa_projection_fusion=1u;
            else if(!strcmp(v,"decode"))o.qsa_projection_fusion=2u;
            else if(!strcmp(v,"both"))o.qsa_projection_fusion=3u;
            else return 0;
        }
        else if(!strcmp(key,"--ple-read-ahead")) {
            if(!strcmp(v,"on"))o.ple_read_ahead=1u;
            else if(!strcmp(v,"off"))o.ple_read_ahead=0u;
            else return 0;
        }
        else if(!strcmp(key,"--temperature")) {
            if(!decimal(v,&o.temperature)||o.temperature>1000.0)return 0;
        }
        else if(!strcmp(key,"--top-p")) {
            if(!decimal(v,&o.top_p)||o.top_p>1.0)return 0;
        }
        else if(!strcmp(key,"--min-p")) {
            if(!decimal(v,&o.min_p)||o.min_p>1.0)return 0;
        }
        else if(!number(v,&n))return 0;
        else if(!strcmp(key,"--context")&&n<=MAX_CONTEXT)o.context=(uint32_t)n;
        else if(!strcmp(key,"--chunk")&&n<=MAX_ROWS)o.chunk=(uint32_t)n;
        else if(!strcmp(key,"--output-tokens")&&n<=4096)o.outputs=(uint32_t)n;
        else if(!strcmp(key,"--sessions")&&n>=1u&&n<=16u)o.sessions=(uint32_t)n;
        else if(!strcmp(key,"--top-k")&&n<=INT32_MAX)o.top_k=(uint32_t)n;
        else if(!strcmp(key,"--seed"))o.seed=n;
        else if(!strcmp(key,"--kv-bits")&&(n==0||n==4||n==8))o.kv_bits=(uint32_t)n;
        else if(!strcmp(key,"--io-workers")&&n>=1&&n<=LIE_ROW_READ_WORKERS)o.io_workers=(uint32_t)n;
        else if(!strcmp(key,"--memory-budget-mib")&&n<=UINT64_MAX/MIB)o.memory_budget=n*MIB;
        else if(!strcmp(key,"--host-budget-mib")&&n<=UINT64_MAX/MIB)o.host_budget=n*MIB;
        else if(!strcmp(key,"--fp8-prefill-budget-mib")&&n<=UINT64_MAX/MIB)o.fp8_prefill_budget=n*MIB;
        else if(!strcmp(key,"--warmups")&&n<=64)o.warmups=(uint32_t)n;
        else if(!strcmp(key,"--repetitions")&&n>=1&&n<=64)o.repetitions=(uint32_t)n;
        else if(!strcmp(key,"--timeout")&&n>=1&&n<=86400)o.timeout=(uint32_t)n;
        else return 0;
    }
    if(!packed_joint_explicit)
        o.packed_joint_decode=o.packed_dense_decode&&
            !!((o.gdn_projection_fusion|o.qsa_projection_fusion)&2u);
    if(!o.model||!o.tokens||!o.context||!o.chunk||!o.outputs||
       o.chunk>o.context||o.outputs>=o.context||o.warmups+o.repetitions>128||
       (o.packed_joint_decode&&(!o.packed_dense_decode||
        !((o.gdn_projection_fusion|o.qsa_projection_fusion)&2u))))return 0;
    *out=o;return 1;
}
static int read_tokens(const char *path,uint32_t vocabulary,uint32_t limit,
    int32_t **tokens,uint32_t *count) {
    *tokens=NULL;*count=0;FILE *f=fopen(path,"rb");if(!f)return 0;
    char *buf=malloc(MAX_TOKEN_FILE+1u);int32_t *ids=malloc((size_t)limit*sizeof(*ids));
    if(!buf||!ids){free(buf);free(ids);fclose(f);return 0;}
    size_t n=fread(buf,1,MAX_TOKEN_FILE+1u,f);
    int bad=ferror(f)||n>MAX_TOKEN_FILE;
    if(fclose(f)!=0)bad=1;
    size_t at=0;uint32_t used=0;
    while(!bad&&at<n) {
        while(at<n&&(buf[at]==' '||buf[at]=='\t'||buf[at]=='\r'||buf[at]=='\n'||buf[at]=='\v'||buf[at]=='\f'))++at;
        if(at==n)break;
        uint64_t value=0;size_t first=at;
        while(at<n&&buf[at]>='0'&&buf[at]<='9') {unsigned d=(unsigned)(buf[at++]-'0');if(value>(UINT32_MAX-d)/10u){bad=1;break;}value=value*10u+d;}
        if(bad||at==first||value>=vocabulary||used==limit) {bad=1;break;}
        if(at<n&&buf[at]!=' '&&buf[at]!='\t'&&buf[at]!='\r'&&buf[at]!='\n'&&buf[at]!='\v'&&buf[at]!='\f'){bad=1;break;}
        ids[used++]=(int32_t)value;
    }
    free(buf);if(bad||!used){free(ids);return 0;}*tokens=ids;*count=used;return 1;
}
static uint64_t now_ns(void) {
    struct timespec t;if(clock_gettime(CLOCK_MONOTONIC,&t))return 0;
    return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}
static void diagnostic(const char *what,lie_status s,const lie_error *e) {
    fprintf(stderr,"Antirez Q2 benchmark %s failed (%u): %s\n",what,(unsigned)s,
        e&&e->message[0]?e->message:"no diagnostic");
}
static int drive(lie_cuda_qwen4exp_runtime *runtime,uint64_t deadline,lie_error *e) {
    for(;;) {
        lie_status drained=lie_cuda_qwen4exp_runtime_io_drain(runtime,e);
        if(drained!=LIE_OK)return (int)drained;
        uint32_t ready=0;lie_status s=lie_cuda_qwen4exp_runtime_advance(runtime,&ready,e);
        if(s!=LIE_OK)return (int)s;
        if(ready)return 0;
        if(now_ns()>=deadline){snprintf(e->message,sizeof(e->message),"benchmark trial deadline expired");return (int)LIE_BACKEND_FAILED;}
        lie_cuda_qwen4exp_runtime_status rs;
        s=lie_cuda_qwen4exp_runtime_snapshot(runtime,&rs,e);if(s!=LIE_OK)return (int)s;
        if(rs.phase==LIE_QWEN4EXP_RUNTIME_PLE_ADMISSION||rs.phase==LIE_QWEN4EXP_RUNTIME_PLE_IO) {
            struct pollfd fds[2]={{lie_cuda_qwen4exp_runtime_io_fd(runtime,0),POLLIN,0},
                {lie_cuda_qwen4exp_runtime_io_fd(runtime,1),POLLIN,0}};
            if(poll(fds,2,50)<0&&errno!=EINTR) {
                snprintf(e->message,sizeof(e->message),"benchmark I/O notification wait failed");return (int)LIE_BACKEND_FAILED;
            }
        } else {struct timespec pause={0,200000};nanosleep(&pause,NULL);}
    }
}
static lie_status runtime_retire(lie_cuda_qwen4exp_runtime **r,uint64_t deadline,lie_error *e) {
    for(;;) {
        lie_status s=lie_cuda_qwen4exp_runtime_io_drain(*r,e);if(s!=LIE_OK)return s;
        s=lie_cuda_qwen4exp_runtime_close(r,e);
        if(s!=LIE_INVALID)return s;
        if(now_ns()>=deadline)return s;
        struct pollfd fds[2]={{lie_cuda_qwen4exp_runtime_io_fd(*r,0),POLLIN,0},
            {lie_cuda_qwen4exp_runtime_io_fd(*r,1),POLLIN,0}};
        if(poll(fds,2,50)<0&&errno!=EINTR)return LIE_BACKEND_FAILED;
    }
}
static int runtime_create(const lie_qwen4exp_gguf *model,
    lie_cuda_qwen4exp_weights *weights,lie_qwen4exp_ple_table *table,
    lie_io *io,lie_cuda_memory *memory,const options *o,int device,int sms,
    const lie_cuda_gdn_launch *launch,
    lie_cuda_qwen4exp_runtime **runtime,lie_error *e) {
    lie_cuda_qwen4exp_runtime_options ro={
        .abi_version=LIE_CUDA_QWEN4EXP_RUNTIME_ABI,.struct_bytes=sizeof(ro),
        .context_capacity=o->context,.max_rows=o->chunk,.kv_bits=o->kv_bits,
        .qsa_tile_rows=o->chunk<256u?o->chunk:256u,
        .state_device_budget_bytes=o->memory_budget,.state_pinned_budget_bytes=o->host_budget,
        .graph_device_budget_bytes=o->memory_budget,.graph_pinned_budget_bytes=o->host_budget,
        .workspace_device_budget_bytes=o->workspace_budget,.host_scratch_budget_bytes=o->host_budget,
        .metadata_budget_bytes=o->host_budget,.gdn_launch=*launch,
        .state_slots=o->sessions,
        .expert_decode_grouped=o->expert_decode_grouped,.shared_expert_fusion=o->shared_expert_fusion,
        .gdn_projection_fusion=o->gdn_projection_fusion,
        .qsa_projection_fusion=o->qsa_projection_fusion,
        .ple_read_ahead=o->ple_read_ahead,.ple_workers=o->io_workers,
        .packed_gate_up_prefill=o->packed_gate_up_prefill,
        .packed_down_prefill=o->packed_down_prefill,
        .packed_expert_decode=o->packed_expert_decode};
    if(ro.gdn_launch.device!=device||ro.gdn_launch.sms!=(uint32_t)sms) {
        snprintf(e->message,sizeof(e->message),"GDN launch does not match the selected CUDA device");
        return (int)LIE_INVALID;
    }
    return (int)lie_cuda_qwen4exp_runtime_create(model,weights,table,io,memory,&ro,runtime,e);
}

static int wait_sampling_fds(lie_cuda_qwen4exp_runtime *runtime,uint64_t deadline,
    lie_error *e) {
    if(now_ns()>=deadline) {
        snprintf(e->message,sizeof(e->message),"benchmark sampling deadline expired");
        return (int)LIE_BACKEND_FAILED;
    }
    struct pollfd fds[2]={{lie_cuda_qwen4exp_runtime_sampling_fd(runtime,0),POLLIN,0},
        {lie_cuda_qwen4exp_runtime_sampling_fd(runtime,1),POLLIN,0}};
    int n=poll(fds,2,50);
    if(n<0&&errno!=EINTR) {
        snprintf(e->message,sizeof(e->message),"benchmark sampling notification wait failed");
        return (int)LIE_BACKEND_FAILED;
    }
    return 0;
}

static int sample_one(lie_cuda_qwen4exp_runtime *runtime,uint64_t deadline,
    int32_t *token,lie_error *e) {
    lie_status s=lie_cuda_qwen4exp_runtime_sampling_begin(runtime,e);
    if(s!=LIE_OK)return (int)s;
    for(;;) {
        uint32_t ready=0;s=lie_cuda_qwen4exp_runtime_sampling_advance(runtime,
            &ready,token,e);
        if(s!=LIE_OK)return (int)s;
        if(ready)return 0;
        int waited=wait_sampling_fds(runtime,deadline,e);if(waited)return waited;
    }
}

static int sample_cohort(lie_cuda_qwen4exp_runtime *runtime,uint32_t sessions,
    uint64_t deadline,uint32_t *slots,int32_t *tokens,lie_error *e) {
    lie_status s=lie_cuda_qwen4exp_runtime_cohort_sampling_begin(runtime,e);
    if(s!=LIE_OK)return (int)s;
    for(;;) {
        uint32_t ready=0,count=0;
        s=lie_cuda_qwen4exp_runtime_cohort_sampling_advance(runtime,&ready,
            slots,sessions,tokens,sessions,&count,e);
        if(s!=LIE_OK)return (int)s;
        if(ready) {
            if(count==sessions)return 0;
            snprintf(e->message,sizeof(e->message),"GPU cohort sampler returned an incomplete slot set");
            return (int)LIE_BACKEND_FAILED;
        }
        int waited=wait_sampling_fds(runtime,deadline,e);if(waited)return waited;
    }
}

static int prefill_session(lie_cuda_qwen4exp_runtime *runtime,uint32_t slot,
    const int32_t *prompt,uint32_t prompt_count,
    uint32_t chunk,uint64_t deadline,uint32_t *windows,lie_error *e) {
    uint32_t cursor=0;
    while(cursor<prompt_count) {
        uint32_t rows=prompt_count-cursor;if(rows>chunk)rows=chunk;
        uint32_t remaining=prompt_count-cursor-rows;
        uint32_t next_rows=remaining>chunk?chunk:remaining;
        lie_status s=lie_cuda_qwen4exp_runtime_begin_slot_prefetched(runtime,slot,
            prompt+cursor,rows,!remaining,next_rows?prompt+cursor+rows:NULL,
            next_rows,e);
        if(s!=LIE_OK)return (int)s;
        int status=drive(runtime,deadline,e);if(status)return status;
        ++*windows;cursor+=rows;
        if(cursor<prompt_count) {
            s=lie_cuda_qwen4exp_runtime_logits_discard(runtime,e);
            if(s!=LIE_OK)return (int)s;
        }
    }
    return 0;
}

static lie_draft_sampling sampling_profile(const options *o) {
    lie_draft_sampling profile={0};
    profile.present=o->temperature>0.0?1u:0u;
    profile.options.seed=o->seed;
    profile.options.temperature=o->temperature;
    profile.options.top_p=o->top_p;
    profile.options.top_k=o->top_k;
    profile.min_p=o->min_p;
    return profile;
}

static int sampling_budget(options *o,uint32_t vocabulary) {
    if(!o||!vocabulary)return 0;
    if(o->sessions==1u&&o->temperature==0.0) {
        o->sampler_device_budget=o->sampler_pinned_budget=
            o->sampler_metadata_budget=0u;
        return 1;
    }
    if(o->temperature==0.0) {
        o->sampler_device_budget=GREEDY_SAMPLER_DEVICE_BUDGET;
        o->sampler_pinned_budget=GREEDY_SAMPLER_PINNED_BUDGET;
        o->sampler_metadata_budget=GREEDY_SAMPLER_METADATA_BUDGET;
        return 1;
    }
    const uint64_t rows=o->sessions,cells=rows*(uint64_t)vocabulary;
    /* Bound the original sampler's temporary planes before reserving model
     * workspace. Full nucleus needs more simultaneous vocabulary planes than
     * a bounded top-k group; the fixed margins cover row plans and SDK state. */
    const uint64_t device_per_cell=o->top_k?64u:192u;
    if(cells>(UINT64_MAX-UINT64_C(32)*MIB)/device_per_cell||
       cells>(UINT64_MAX-UINT64_C(8)*MIB)/48u||
       cells>(UINT64_MAX-UINT64_C(8)*MIB)/16u)
        return 0;
    o->sampler_device_budget=UINT64_C(32)*MIB+cells*device_per_cell;
    o->sampler_pinned_budget=UINT64_C(8)*MIB+cells*48u;
    o->sampler_metadata_budget=UINT64_C(8)*MIB+cells*16u;
    return 1;
}

static int configure_sampler(lie_cuda_qwen4exp_runtime *runtime,
    const options *o,lie_error *e) {
    lie_cuda_qwen4exp_sampling_options sampling={0};
    sampling.sampling=sampling_profile(o);
    sampling.device_budget_bytes=o->sampler_device_budget;
    sampling.pinned_budget_bytes=o->sampler_pinned_budget;
    sampling.metadata_budget_bytes=o->sampler_metadata_budget;
    return (int)lie_cuda_qwen4exp_runtime_sampling_configure(runtime,&sampling,e);
}

/* Emitted after the trial clock stops. Host enqueue counts exclude replays;
 * captured calls describe graph construction, not additional GPU work. */
static lie_status execution_profile(FILE *out,lie_cuda_qwen4exp_weights *weights,
    lie_cuda_qwen4exp_runtime *runtime,lie_error *e) {
    lie_qwen4exp_dispatch_profile p;
    lie_cuda_qwen4exp_weights_state ws;
    lie_cuda_qwen4exp_runtime_status rs;
    lie_status s=lie_cuda_qwen4exp_weights_profile_snapshot(weights,&p,e);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_weights_snapshot(weights,&ws,e);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_runtime_snapshot(runtime,&rs,e);
    if(s!=LIE_OK)return s;
    fprintf(out,",\"q8_packed_code_layout\":\"%s\"",
        lie_cuda_q8_0_pack_layout()==LIE_CUDA_Q8_PACK_SOURCE_TILE?
            "source_tile_n64_k32":"group_major_k32_n64");
#ifdef LIE_Q8_NATIVE_PAIR_CANDIDATE
    fputs(",\"q8_native_pair_decode\":true",out);
#else
    fputs(",\"q8_native_pair_decode\":false",out);
#endif
    fprintf(out,",\"iq2_packed_kind\":%u",lie_cuda_qwen4exp_weights_gate_up_kind(weights));
    const char *paths[]={"q8_mma_k32","q8_mma_k64","q8_prefill",
        "bf16_mm","f16_mm","f32_mm","fp8_prefill","q8_scalar","q8_packed_k32",
        "q8_ds4_raw","q8_ds4_raw_split8","f16_ds4_native","f32_ds4_native","f16_ds4_tf32_prefill","f32_ds4_tf32_prefill","q8_ds4_packed","q8_ds4_packed_split8"};
    const char *reasons[]={"selected","non_q8","decode","disabled","guarded",
        "source_or_geometry","scratch","budget","unsupported"};
    fprintf(out,",\"execution_profile\":{\"schema\":\"synapse-lie.qwen4exp-dispatch.v1\","
        "\"compiled_q8_decode_k\":%u,\"overflow_calls\":%"PRIu64","
        "\"fp8\":{\"budget_bytes\":%"PRIu64",\"resident_bytes\":%"PRIu64","
        "\"stages\":%"PRIu64",\"cache_hits\":%"PRIu64",\"budget_denials\":%"PRIu64","
        "\"stage_failures\":%"PRIu64"},\"packed_expert_bytes\":%"PRIu64","
        "\"packed_dense_decode_bytes\":%"PRIu64","
        "\"packed_joint_decode_bytes\":%"PRIu64","
        "\"packed_resident_mask\":%u,\"weight_resident_bytes\":%"PRIu64","
        "\"packed_gate_up_prefill\":{\"direct_enqueues\":%"PRIu64","
        "\"capture_enqueues\":%"PRIu64"},"
        "\"packed_down_prefill\":{\"direct_enqueues\":%"PRIu64","
        "\"capture_enqueues\":%"PRIu64"},"
        "\"packed_gate_up_decode\":{\"direct_enqueues\":%"PRIu64","
        "\"capture_enqueues\":%"PRIu64"},"
        "\"packed_down_decode\":{\"direct_enqueues\":%"PRIu64","
        "\"capture_enqueues\":%"PRIu64"},\"graphs\":{"
        "\"prefix\":{\"attempts\":%"PRIu64",\"captures\":%"PRIu64",\"replays\":%"PRIu64"},"
        "\"suffix\":{\"attempts\":%"PRIu64",\"captures\":%"PRIu64",\"replays\":%"PRIu64"},"
        "\"disabled\":%"PRIu64",\"ple_pointer_invalidations\":%"PRIu64","
        "\"window_invalidations\":%"PRIu64"},\"dense\":[",
        lie_cuda_qwen4exp_dense_q8_decode_profile(),p.overflow_calls,
        ws.fp8_prefill_budget_bytes,ws.fp8_prefill_bytes,p.fp8_stages,p.fp8_hits,
        p.fp8_budget_denials,p.fp8_stage_failures,ws.packed_expert_bytes,
        ws.packed_dense_decode_bytes,ws.packed_joint_decode_bytes,
        ws.packed_resident,ws.resident_bytes,
        p.packed_gate_up_prefill.direct,p.packed_gate_up_prefill.captured,
        p.packed_down_prefill.direct,p.packed_down_prefill.captured,
        p.packed_gate_up_decode.direct,p.packed_gate_up_decode.captured,
        p.packed_down_decode.direct,p.packed_down_decode.captured,
        rs.graphs.capture_attempts[0],rs.graphs.captures[0],rs.graphs.replays[0],
        rs.graphs.capture_attempts[1],rs.graphs.captures[1],rs.graphs.replays[1],
        rs.graphs.disabled,rs.graphs.ple_pointer_invalidations,rs.graphs.window_invalidations);
    for(uint32_t i=0;i<p.count;++i) {
        const lie_qwen4exp_dispatch_bin *b=&p.bins[i];const uint32_t *k=b->key;
        fprintf(out,"%s{\"phase\":\"%s\",\"gguf_type\":%u,\"m\":%u,\"n\":%u,\"k\":%u,"
            "\"path\":\"%s\",\"fp8_reason\":\"%s\",\"rows_per_cta\":%u,\"split_k\":%u,"
            "\"output_f32\":%u,\"direct_enqueues\":%"PRIu64",\"capture_enqueues\":%"PRIu64"}",
            i?",":"",k[0]==LIE_CUDA_QMM_PREFILL?"prefill":"decode",k[1],k[2],k[3],k[4],
            paths[k[5]],reasons[k[6]],k[7],k[8],k[9],b->direct,b->captured);
    }
    fputs("],\"moe\":[",out);unsigned comma=0;
    for(unsigned mode=0;mode<2;++mode)for(unsigned grouped=0;grouped<2;++grouped)
        for(unsigned fused=0;fused<2;++fused) {
            const lie_qwen4exp_profile_count *n=&p.moe[mode][grouped][fused];
            if(!n->direct&&!n->captured)continue;
            fprintf(out,"%s{\"phase\":\"%s\",\"grouped\":%s,\"shared_fused\":%s,"
                "\"direct_enqueues\":%"PRIu64",\"capture_enqueues\":%"PRIu64"}",
                comma++?",":"",mode==LIE_CUDA_QMM_PREFILL?"prefill":"decode",
                grouped?"true":"false",fused?"true":"false",n->direct,n->captured);
        }
    fputs("]}",out);
    return ferror(out)?LIE_BACKEND_FAILED:LIE_OK;
}

static int run_trial(const options *o,const lie_qwen4exp_gguf *model,
    lie_cuda_qwen4exp_weights *weights,lie_qwen4exp_ple_table *table,
    lie_io *io,lie_cuda_memory *memory,int device,int sms,
    const lie_cuda_gdn_launch *launch,const int32_t *prompt,
    uint32_t prompt_count,uint32_t trial,FILE *out,
    lie_error *e) {
    lie_status reset=lie_cuda_qwen4exp_weights_profile_reset(weights,e);
    if(reset!=LIE_OK){diagnostic("profile reset",reset,e);return 3;}
    lie_cuda_qwen4exp_runtime *runtime=NULL;int status=runtime_create(model,weights,
        table,io,memory,o,device,sms,launch,&runtime,e);
    uint64_t retire_deadline=now_ns()+(uint64_t)o->timeout*UINT64_C(1000000000);
    if(status!=LIE_OK){diagnostic("runtime startup",(lie_status)status,e);if(runtime&&runtime_retire(&runtime,retire_deadline,e)!=LIE_OK)return 4;return 3;}
    if((size_t)o->sessions>SIZE_MAX/(size_t)o->outputs/sizeof(int32_t))
        return runtime_retire(&runtime,retire_deadline,e)==LIE_OK?2:4;
    const size_t reply_count=(size_t)o->sessions*o->outputs;
    int32_t *reply=malloc(reply_count*sizeof(*reply));
    if(!reply)return runtime_retire(&runtime,retire_deadline,e)==LIE_OK?3:4;
    uint64_t start=now_ns(),deadline=start+(uint64_t)o->timeout*UINT64_C(1000000000);
    uint32_t prefill_windows=0;lie_status s=LIE_OK;
    uint64_t prefill_ns=0,first=0,decode_start=0;
    const int use_sampler=o->sessions>1u||o->temperature>0.0;
    if(use_sampler)s=(lie_status)configure_sampler(runtime,o,e);
    if(o->sessions==1u) {
        uint32_t cursor=0;
        while(cursor<prompt_count) {
            uint32_t rows=prompt_count-cursor;if(rows>o->chunk)rows=o->chunk;
            uint32_t remaining=prompt_count-cursor-rows;
            uint32_t next_rows=remaining>o->chunk?o->chunk:remaining;
            s=lie_cuda_qwen4exp_runtime_begin_prefetched(runtime,prompt+cursor,rows,
                !remaining,next_rows?prompt+cursor+rows:NULL,next_rows,e);
            if(s!=LIE_OK)break;
            status=drive(runtime,deadline,e);if(status){s=(lie_status)status;break;}
            ++prefill_windows;cursor+=rows;
            if(cursor<prompt_count)s=lie_cuda_qwen4exp_runtime_logits_discard(runtime,e);
            if(s!=LIE_OK)break;
        }
        prefill_ns=now_ns()-start;
        if(s==LIE_OK) {
            if(o->temperature>0.0)status=sample_one(runtime,deadline,&reply[0],e);
            else status=(int)lie_cuda_qwen4exp_runtime_argmax(runtime,&reply[0],e);
            if(status)s=(lie_status)status;
        }
        if(s==LIE_OK)first=now_ns();
        decode_start=first;
        for(uint32_t emitted=1;s==LIE_OK&&emitted<o->outputs;++emitted) {
            int32_t token=reply[emitted-1];
            s=lie_cuda_qwen4exp_runtime_begin_window(runtime,&token,1,
                LIE_CUDA_QMM_DECODE,1u,e);if(s!=LIE_OK)break;
            status=drive(runtime,deadline,e);if(status){s=(lie_status)status;break;}
            if(o->temperature>0.0) {
                status=sample_one(runtime,deadline,&reply[emitted],e);
                s=(lie_status)status;
            } else s=lie_cuda_qwen4exp_runtime_argmax(runtime,&reply[emitted],e);
        }
    } else {
        for(uint32_t slot=0;s==LIE_OK&&slot<o->sessions;++slot) {
            uint64_t prefill_start=now_ns();
            status=prefill_session(runtime,slot,prompt,prompt_count,
                o->chunk,deadline,&prefill_windows,e);
            prefill_ns+=now_ns()-prefill_start;
            if(status){s=(lie_status)status;break;}
            int32_t *first_token=&reply[(size_t)slot*o->outputs];
            status=sample_one(runtime,deadline,first_token,e);
            if(status){s=(lie_status)status;break;}
            if(slot==0u)first=now_ns();
        }
        decode_start=now_ns();
        for(uint32_t step=1;s==LIE_OK&&step<o->outputs;++step) {
            lie_cuda_qwen4exp_runtime_cohort_item items[16];
            uint32_t slots[16],sampled_slots[16];int32_t sampled_tokens[16];
            for(uint32_t slot=0;slot<o->sessions;++slot) {
                items[slot].slot=slot;
                items[slot].physical_token_id=reply[(size_t)slot*o->outputs+step-1u];
            }
            s=lie_cuda_qwen4exp_runtime_begin_decode_cohort(runtime,items,o->sessions,e);
            if(s!=LIE_OK)break;
            status=drive(runtime,deadline,e);if(status){s=(lie_status)status;break;}
            status=sample_cohort(runtime,o->sessions,deadline,sampled_slots,
                sampled_tokens,e);
            if(status){s=(lie_status)status;break;}
            for(uint32_t i=0;i<o->sessions;++i)slots[i]=i;
            for(uint32_t i=0;i<o->sessions;++i) {
                uint32_t slot=sampled_slots[i];if(slot>=o->sessions){
                    snprintf(e->message,sizeof(e->message),"GPU cohort sampler returned an unknown State slot");
                    s=LIE_BACKEND_FAILED;break;
                }
                reply[(size_t)slot*o->outputs+step]=sampled_tokens[i];
                slots[slot]=UINT32_MAX;
            }
            if(s!=LIE_OK)break;
            for(uint32_t i=0;i<o->sessions;++i)if(slots[i]!=UINT32_MAX){
                snprintf(e->message,sizeof(e->message),"GPU cohort sampler omitted a State slot");
                s=LIE_BACKEND_FAILED;break;
            }
        }
    }
    uint64_t finish=now_ns();
    if(s!=LIE_OK)diagnostic("forward",s,e);
    if(s==LIE_OK&&trial>=o->warmups) {
        uint32_t total_outputs=o->sessions*o->outputs;
        uint64_t total_prompt=(uint64_t)prompt_count*o->sessions;
        double pp=(double)prefill_ns/1e9,decode=(double)(finish-decode_start)/1e9;
        fprintf(out,"{\"event\":\"trial\",\"schema\":\"synapse-lie.antirez-q2-bench.v1\",\"index\":%u,\"sessions\":%u,\"prompt_tokens\":%"PRIu64",\"prompt_tokens_per_session\":%u,\"output_tokens\":%u,\"context\":%u,\"chunk\":%u,\"kv_bits\":%u,\"prefill_windows\":%u,\"prefill_logit_windows\":%u,\"prefill_no_logits_windows\":%u,\"prefill_s\":%.9f,\"ttft_s\":%.9f,\"decode_s\":%.9f,\"decode_tps\":%.6f,\"tokens\":[",trial-o->warmups,o->sessions,total_prompt,prompt_count,total_outputs,o->context,o->chunk,o->kv_bits,prefill_windows,o->sessions,prefill_windows-o->sessions,pp,(double)(first-start)/1e9,decode,total_outputs>o->sessions&&decode>0?(double)(total_outputs-o->sessions)/decode:0.0);
        for(uint32_t i=0;i<total_outputs;++i)fprintf(out,"%s%d",i?",":"",reply[i]);
        const char *shared[]={"separate","prefill","decode","both"};
        uint32_t io_threads=o->io_workers+o->ple_read_ahead;
        fprintf(out,"],\"expert_decode\":\"%s\",\"shared_experts\":\"%s\",\"gdn_projection\":\"%s\",\"qsa_projection\":\"%s\",\"io_workers\":%u,\"io_threads_max\":%u,\"io_worker_stack_bytes\":%"PRIu64",\"host_submission_threads\":1,\"ple_read_ahead\":%s",o->expert_decode_grouped?"grouped":"direct",shared[o->shared_expert_fusion],shared[o->gdn_projection_fusion],shared[o->qsa_projection_fusion],o->io_workers,io_threads,(uint64_t)io_threads*LIE_IO_WORKER_STACK_BYTES,o->ple_read_ahead?"true":"false");
        fprintf(out,",\"sampling_profile\":{\"temperature\":%.9g,\"top_k\":%u,\"top_p\":%.9g,\"min_p\":%.9g,\"seed\":%"PRIu64"}",o->temperature,o->top_k,o->top_p,o->min_p,o->seed);
        /* C>1 uses the sum of each session's prefill+first-sample, not the
         * first session TTFT as the denominator for all prompt tokens. */
        double pp_first=(double)(decode_start-start)/1e9;
        fprintf(out,",\"prefill_tps\":%.6f,\"prefill_to_first_sample_s\":%.9f,"
            "\"prefill_to_first_sample_tps\":%.6f",
            pp>0?(double)total_prompt/pp:0.0,pp_first,
            pp_first>0?(double)total_prompt/pp_first:0.0);
        s=execution_profile(out,weights,runtime,e);
        lie_read_ahead_state ps={0};
        if(s==LIE_OK&&o->ple_read_ahead) {
            s=lie_cuda_qwen4exp_runtime_ple_snapshot(runtime,&ps,e);
            if(s==LIE_OK)fprintf(out,",\"ple_future_hits\":%"PRIu64",\"ple_current_misses\":%"PRIu64",\"ple_future_duplicates\":%"PRIu64",\"ple_reads_submitted\":%"PRIu64,ps.hits,ps.misses,ps.duplicates,ps.submitted);
        }
        fputs("}\n",out);if(fflush(out))s=LIE_BACKEND_FAILED;
    }
    free(reply);
    if(s==LIE_OK) {lie_status close=runtime_retire(&runtime,deadline,e);if(close!=LIE_OK){diagnostic("runtime retirement",close,e);return 4;}}
    else {
        /* Keep borrowed model/queue owners alive when a failed window has not
         * reached a terminal runtime phase. The caller stops without tearing
         * down their parents; process exit reclaims this owned failed run. */
        lie_cuda_qwen4exp_runtime_status rs;
        if(lie_cuda_qwen4exp_runtime_snapshot(runtime,&rs,e)==LIE_OK&&
           (rs.phase==LIE_QWEN4EXP_RUNTIME_IDLE||rs.phase==LIE_QWEN4EXP_RUNTIME_READY||rs.phase==LIE_QWEN4EXP_RUNTIME_FAILED))
            {if(runtime_retire(&runtime,deadline,e)!=LIE_OK)return 4;}
        else return 4;
        return 3;
    }
    return 0;
}
int lie_antirez_q2_bench_main(int argc,char **argv) {
    for(int i=1;i<argc;++i)if(!strcmp(argv[i],"--help")){usage(stdout);return 0;}
    options o;if(!options_parse(argc,argv,&o)){usage(stderr);return 2;}
    FILE *out=stdout;if(o.output){out=fopen(o.output,"wx");if(!out){perror("cannot create exclusive benchmark output");return 2;}}
    lie_error e={0};lie_gguf_file *file=NULL;lie_qwen4exp_gguf *model=NULL;
    lie_cuda_memory *memory=NULL;lie_cuda_direct_reader *reader=NULL;
    lie_cuda_qwen4exp_weights *weights=NULL;lie_qwen4exp_ple_table *table=NULL;lie_io *io=NULL;
    int result=3;int32_t *prompt=NULL;uint32_t prompt_count=0;
    lie_status s=lie_gguf_open(o.model,&file,&e);if(s==LIE_OK)s=lie_qwen4exp_gguf_q2_open(file,&model,&e);
    if(s!=LIE_OK){diagnostic("model metadata",s,&e);result=2;goto done;}
    lie_gguf_stats gguf_stats={0};s=lie_gguf_file_stats(file,&gguf_stats,&e);
    if(s!=LIE_OK){diagnostic("GGUF accounting",s,&e);result=2;goto done;}
    const lie_qwen4exp_config *cfg=lie_qwen4exp_gguf_config(model);
    if(!cfg||o.context>cfg->context_length||!read_tokens(o.tokens,cfg->vocabulary,o.context-o.outputs,&prompt,&prompt_count)||prompt_count+o.outputs>o.context) {
        fputs("Invalid physical-token prompt or context/output extent\n",stderr);result=2;goto done;
    }
    lie_memory_live_options live;s=lie_memory_live_options_parse(getenv("TENSORFOLD_MEMORY_RESERVE_GIB"),&live,&e);
    lie_memory_live_observation observation;lie_memory_live_result available;
    if(s==LIE_OK)s=lie_cuda_memory_available_observation(&live,&observation,&available,&e);
    if(s!=LIE_OK){diagnostic("memory observation",s,&e);goto done;}
    uint64_t budget=o.memory_budget?o.memory_budget:available.available_bytes;
    uint64_t host_limit=budget;
    if(observation.host_known&&!observation.integrated) {
        s=lie_memory_live_host_staging(&live,observation.host_total_bytes,
            observation.host_available_bytes,&host_limit,&e);
        if(s!=LIE_OK){diagnostic("host staging observation",s,&e);result=2;goto done;}
    } else if(observation.host_known&&observation.host_available_bytes<host_limit) {
        host_limit=observation.host_available_bytes;
    }
    uint64_t host_budget=o.host_budget?o.host_budget:host_limit;
    if(!budget||budget>available.available_bytes||!host_budget||host_budget>host_limit) {
        fputs("Requested benchmark budget exceeds currently observed memory\n",stderr);result=2;goto done;
    }
    if(!sampling_budget(&o,cfg->vocabulary)) {
        fputs("Sampling memory estimate overflows\n",stderr);result=2;goto done;
    }
    const uint64_t sampler_device=o.sampler_device_budget;
    const uint64_t sampler_pinned=o.sampler_pinned_budget;
    const uint64_t sampler_metadata=o.sampler_metadata_budget;
    if(budget<=sampler_device||host_budget<=sampler_pinned+sampler_metadata) {
        fputs("Insufficient observed memory for the requested session sampler\n",stderr);result=2;goto done;
    }
    const uint64_t total_budget=budget,total_host_budget=host_budget;
    budget-=sampler_device;host_budget-=sampler_pinned+sampler_metadata;
    /* Carry the resolved observed defaults into runtime creation too; the
     * runtime validates nonzero budgets independently of this plan. */
    o.memory_budget=budget;o.host_budget=host_budget;
    lie_cuda_qwen4exp_weights_options wo={.abi_version=LIE_CUDA_QWEN4EXP_WEIGHTS_ABI,
        .struct_bytes=sizeof(wo),.resident_budget_bytes=budget,
        .metadata_budget_bytes=host_budget,.fp8_prefill_budget_bytes=o.fp8_prefill_budget};
    wo.packed_resident=(o.packed_gate_up_prefill?(o.packed_expert_decode&1u):0u)|
        (o.packed_down_prefill?(o.packed_expert_decode&2u):0u);
#ifdef LIE_DS4_IQ2_EXPANDED_CANDIDATE
    wo.packed_gate_up_kind=LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED;
#endif
    wo.packed_dense_decode=o.packed_dense_decode;
    wo.packed_joint_decode=o.packed_dense_decode&&o.packed_joint_decode?
        ((o.gdn_projection_fusion&2u)?1u:0u)|
        ((o.qsa_projection_fusion&2u)?2u:0u):0u;
    lie_cuda_qwen4exp_weights_sizes wz;s=lie_cuda_qwen4exp_weights_plan(model,&wo,&wz,&e);
    if(s!=LIE_OK){diagnostic("weight plan",s,&e);result=2;goto done;}
    uint64_t per_state_device=budget/o.sessions,per_state_host=host_budget/o.sessions;
    lie_cuda_qwen_state_options so={.capacity=o.context,.max_rows=o.chunk,
        .kv_bits=o.kv_bits,.device_budget_bytes=per_state_device,.pinned_budget_bytes=per_state_host};
    lie_cuda_qwen_state_sizes sz;s=lie_cuda_qwen4exp_state_plan(model,&so,0,&sz,&e);
    if(s!=LIE_OK){diagnostic("state/cache plan",s,&e);result=2;goto done;}
    lie_direct_reader_sizes dr;s=lie_direct_reader_plan(&dr,&e);
    if(s!=LIE_OK||wz.max_tensor_bytes>UINT64_MAX-dr.total_bytes-LIE_DIRECT_READ_ALIGN) {
        diagnostic("direct Reader plan",s==LIE_OK?LIE_RESOURCE_LIMIT:s,&e);result=2;goto done;
    }
    uint64_t reader_budget=dr.total_bytes+wz.max_tensor_bytes+LIE_DIRECT_READ_ALIGN;
    uint32_t graph_rows=o.chunk>o.sessions?o.chunk:o.sessions;
    uint64_t ple_rows=(uint64_t)graph_rows*cfg->ple_heads;
    if(ple_rows>UINT32_MAX){fputs("PLE row admission exceeds U32\n",stderr);result=2;goto done;}
    lie_qwen4exp_ple_table_options po={LIE_QWEN4EXP_PLE_TABLE_ABI,sizeof(po),(uint32_t)ple_rows,host_budget};
    lie_qwen4exp_ple_table_sizes pz;s=lie_qwen4exp_ple_table_plan(model,&po,&pz,&e);
    if(s!=LIE_OK){diagnostic("SSD PLE plan",s,&e);result=2;goto done;}
    /* Match the Spark native SSD reader with one persistent pool. The FIFO
     * I/O worker participates in row dispatch; the remaining workers are
     * precreated helpers. Numerical submission stays on this owner thread. */
    size_t io_argument=sizeof(lie_qwen4exp_ple_table_gather_request);
    if(o.ple_read_ahead&&lie_read_ahead_argument_bytes()>io_argument)io_argument=lie_read_ahead_argument_bytes();
    lie_io_options io_options={.slots=2,.argument_bytes=io_argument,
        .workers=o.ple_read_ahead?1u:o.io_workers,.memory_budget_bytes=SIZE_MAX};
    size_t io_bytes=0;if(lie_io_storage(&io_options,&io_bytes)!=LIE_IO_OK){fputs("Cannot size bounded PLE I/O queue\n",stderr);result=2;goto done;}io_options.memory_budget_bytes=io_bytes;
    lie_cuda_memory_options mo={LIE_CUDA_MEMORY_ABI,sizeof(mo),{LIE_CACHE_POOL_ABI,sizeof(lie_cache_pool_options),8192,8192,budget},UINT64_MAX};
    /* Decode graph ownership uses the shared queued allocator, including its
     * bounded event/private-pool metadata. Plan and create the same profile. */
    const uint32_t memory_events=128u;
    uint64_t mem_metadata=0;s=lie_cuda_memory_plan_queued(&mo,memory_events,&mem_metadata,&e);if(s!=LIE_OK){diagnostic("CUDA allocator plan",s,&e);result=2;goto done;}mo.metadata_budget_bytes=mem_metadata;
    int device=-1,sms=0,threads=0;cudaError_t ce=cudaGetDevice(&device);if(ce==cudaSuccess)ce=cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
    if(ce==cudaSuccess)ce=cudaDeviceGetAttribute(&threads,cudaDevAttrMaxThreadsPerMultiProcessor,device);
    if(ce!=cudaSuccess){fprintf(stderr,"CUDA device query failed: %s\n",cudaGetErrorString(ce));goto done;}
    lie_cuda_gdn_launch launch={0};s=lie_cuda_gdn_prepare(&launch,&e);if(s!=LIE_OK){diagnostic("GDN launch preparation",s,&e);goto done;}
    if(launch.device!=device||launch.sms!=(uint32_t)sms){fputs("GDN launch belongs to a different CUDA device\n",stderr);goto done;}
    lie_cuda_row_reduce_device reduce_device={(uint32_t)sms,(uint32_t)threads};
    lie_cuda_reduce_sizes reduce_sizes={0};
    if(cfg->vocabulary>1u) {
        s=lie_cuda_reduce_plan(LIE_CUDA_REDUCE_ARGMAX_BF16,1,cfg->vocabulary,
            &reduce_device,&reduce_sizes,&e);
        if(s!=LIE_OK){diagnostic("GPU argmax plan",s,&e);result=2;goto done;}
    }
    lie_cuda_qwen4exp_graph_storage_options go={
        .abi_version=LIE_CUDA_QWEN4EXP_GRAPH_STORAGE_ABI,.struct_bytes=sizeof(go),
        .graph={.abi_version=LIE_CUDA_QWEN4EXP_GRAPH_INIT_ABI,
            .struct_bytes=sizeof(lie_cuda_qwen4exp_graph_init_options),
            .rows=graph_rows,.head_rows=o.sessions,.kv_bits=o.kv_bits,
            .qsa_tile_rows=o.chunk<256u?o.chunk:256u,.output_f32=0,
            .gdn_launch=launch},
        .device_budget_bytes=budget,.pinned_budget_bytes=host_budget};
    lie_cuda_qwen4exp_graph_storage_sizes gz;
    s=lie_cuda_qwen4exp_graph_storage_plan(model,&go,&gz,&e);
    if(s!=LIE_OK){diagnostic("graph storage plan",s,&e);result=2;goto done;}
    lie_expert_pack_layout gate_up_layout={0};
    uint64_t packed_gate_up_bytes=0;
    if(o.packed_gate_up_prefill || (o.packed_expert_decode&1u)) {
        s=lie_expert_pack_plan(wo.packed_gate_up_kind?wo.packed_gate_up_kind:LIE_EXPERT_PACK_IQ2_PAIR,cfg->expert_width,
            cfg->hidden,cfg->hidden,&gate_up_layout,&e);
        if(s!=LIE_OK || !cfg->experts ||
           gate_up_layout.packed_bytes>UINT64_MAX/cfg->experts/cfg->trunk_layers) {
            diagnostic("packed gate/up plan",s==LIE_OK?LIE_RESOURCE_LIMIT:s,&e);
            result=2;goto done;
        }
        packed_gate_up_bytes=gate_up_layout.packed_bytes*cfg->experts*cfg->trunk_layers;
    }
    lie_expert_pack_layout down_layout={0};
    uint64_t packed_down_bytes=0;
    if(o.packed_down_prefill || (o.packed_expert_decode&2u)) {
        s=lie_expert_pack_plan(LIE_EXPERT_PACK_Q2_DOWN,cfg->hidden,
            cfg->down_physical_width,cfg->down_logical_width,&down_layout,&e);
        if(s!=LIE_OK || !cfg->experts ||
           down_layout.packed_bytes>UINT64_MAX/cfg->experts/cfg->trunk_layers) {
            diagnostic("packed down plan",s==LIE_OK?LIE_RESOURCE_LIMIT:s,&e);
            result=2;goto done;
        }
        packed_down_bytes=down_layout.packed_bytes*cfg->experts*cfg->trunk_layers;
    }
    uint64_t device_accounted=wz.resident_bytes,host_accounted=gguf_stats.header_bytes;
    if(!account_bytes(&device_accounted,wz.fp8_prefill_budget_bytes)) {
        fputs("FP8 prefill sidecar admission overflows the device memory estimate\n",stderr);
        result=2;goto done;
    }
    if(!account_bytes(&device_accounted,packed_gate_up_bytes)) {
        fputs("Packed gate/up sidecars overflow the device memory estimate\n",stderr);
        result=2;goto done;
    }
    if(!account_bytes(&device_accounted,packed_down_bytes)) {
        fputs("Packed down sidecars overflow the device memory estimate\n",stderr);
        result=2;goto done;
    }
    /* Packed storage replaces the original device tensors when both phases
     * use it. Mixed raw/packed phases retain the explicitly charged sidecar. */
    if(wz.packed_resident_storage_bytes>device_accounted) {result=2;goto done;}
    device_accounted-=wz.packed_resident_storage_bytes;
    uint64_t runtime_rows=(uint64_t)graph_rows*cfg->ple_heads;
    uint64_t runtime_ids=runtime_rows*sizeof(uint32_t);
    lie_qwen4exp_ple_pipeline_sizes pipeline_sizes={0};
    if(o.ple_read_ahead) {
        lie_qwen4exp_ple_pipeline_options pp={(uint32_t)ple_rows,o.io_workers,host_budget};
        s=lie_qwen4exp_ple_pipeline_plan_table_sizes(&pz,&pp,&pipeline_sizes,&e);
        if(s!=LIE_OK){diagnostic("PLE read-ahead admission",s,&e);result=2;goto done;}
    }
    const uint64_t host_parts[]={wz.metadata_bytes,wz.cscale_bytes,wz.max_tensor_bytes,
        dr.pinned_bytes,pz.metadata_bytes,o.ple_read_ahead?0u:pz.scratch_bytes,runtime_ids,
        pipeline_sizes.own_host_bytes,pipeline_sizes.worker_stack_bytes,
        o.ple_read_ahead?(uint64_t)pz.output_bytes*(LIE_QWEN4EXP_PLE_PIPELINE_SLOTS-1u):0u,
        gz.storage.pinned_bytes,gz.metadata_bytes,
        mem_metadata,(uint64_t)io_bytes,(uint64_t)io_options.workers*LIE_IO_WORKER_STACK_BYTES,
        (uint64_t)prompt_count*sizeof(int32_t),sizeof(int64_t),
        (uint64_t)o.outputs*o.sessions*sizeof(int32_t),UINT64_C(2)*MIB,
        sampler_pinned,sampler_metadata};
    int accounted=1;
    for(uint32_t slot=0;slot<o.sessions;++slot) {
        accounted=accounted&&account_bytes(&device_accounted,sz.device_bytes);
        accounted=accounted&&account_bytes(&host_accounted,sz.pinned_bytes)&&
            account_bytes(&host_accounted,sz.metadata_bytes);
    }
    accounted=accounted&&
        account_bytes(&device_accounted,gz.storage.device_bytes)&&
        account_bytes(&device_accounted,sampler_device)&&
        account_bytes(&device_accounted,reduce_sizes.indices_bytes)&&
        account_bytes(&device_accounted,reduce_sizes.scratch_bytes);
    for(size_t i=0;i<sizeof(host_parts)/sizeof(host_parts[0]);++i)
        accounted=accounted&&account_bytes(&host_accounted,host_parts[i]);
    uint64_t combined_accounted=0;
    lie_qwen4exp_memory_admission admission={
        .device_bytes=device_accounted,.host_bytes=host_accounted,
        .device_budget_bytes=total_budget,.host_budget_bytes=total_host_budget,
        .integrated=observation.integrated};
    s=accounted?lie_qwen4exp_memory_admission_check(&admission,
        &combined_accounted,&e):LIE_RESOURCE_LIMIT;
    if(s!=LIE_OK) {
        if(!accounted)fputs("Complete known model memory estimate overflows\n",stderr);
        else diagnostic("complete shared-memory admission",s,&e);
        result=2;goto done;
    }
    uint64_t runtime_device_accounted=device_accounted-sampler_device;
    uint64_t workspace_headroom=observation.integrated?
        total_budget-combined_accounted:budget-runtime_device_accounted;
    o.workspace_budget=workspace_headroom;
    const char *phase_names[]={"separate","prefill","decode","both"};
    fprintf(out,
        "{\"event\":\"plan\",\"schema\":\"synapse-lie.antirez-q2-bench.v1\","
        "\"engine\":\"lie-owned-c17-cuda\",\"sampling\":\"bf16-gpu-sampling\","
        "\"sampling_profile\":{\"temperature\":%.9g,\"top_k\":%u,"
        "\"top_p\":%.9g,\"min_p\":%.9g,\"seed\":%"PRIu64"},"
        "\"sampler_budgets\":{\"device_bytes\":%"PRIu64","
        "\"pinned_bytes\":%"PRIu64",\"metadata_bytes\":%"PRIu64"},"
        "\"sessions\":%u,\"context\":%u,\"prompt_tokens\":%u,"
        "\"output_limit\":%u,\"chunk\":%u,\"kv_bits\":%u,"
        "\"weight_bytes\":%"PRIu64",\"fp8_prefill_budget_bytes\":%"PRIu64","
        "\"packed_gate_up_prefill\":%s,\"packed_gate_up_bytes\":%"PRIu64","
        "\"packed_down_prefill\":%s,\"packed_down_bytes\":%"PRIu64","
        "\"packed_expert_decode\":\"%s\","
        "\"packed_dense_decode\":%s,\"packed_dense_decode_bytes\":%"PRIu64","
        "\"packed_joint_decode_mask\":%u,\"packed_joint_decode_bytes\":%"PRIu64","
        "\"packed_resident_mask\":%u,\"replaced_raw_expert_bytes\":%"PRIu64","
        "\"iq2_packed_kind\":%u,\"packed_resident_storage_bytes\":%"PRIu64","
        "\"state_device_bytes_per_session\":%"PRIu64","
        "\"state_device_bytes\":%"PRIu64",\"graph_device_bytes\":%"PRIu64","
        "\"known_device_bytes\":%"PRIu64",\"workspace_headroom_bytes\":%"PRIu64","
        "\"known_host_bytes\":%"PRIu64",\"known_shared_bytes\":%"PRIu64","
        "\"memory_integrated\":%s,\"ple_file_bytes\":%"PRIu64","
        "\"device_budget_bytes\":%"PRIu64",\"host_budget_bytes\":%"PRIu64","
        "\"io_workers\":%u,\"io_threads_max\":%u,"
        "\"io_worker_stack_bytes\":%"PRIu64",\"io_queue_bytes\":%zu,"
        "\"gdn_projection\":\"%s\",\"qsa_projection\":\"%s\","
        "\"ple_read_ahead\":%s,\"ple_future_host_bytes\":%"PRIu64","
        "\"host_submission_threads\":1,\"mtp\":false,\"plan_only\":%s}\n",
        o.temperature,o.top_k,o.top_p,o.min_p,o.seed,o.sampler_device_budget,
        o.sampler_pinned_budget,o.sampler_metadata_budget,o.sessions,o.context,
        prompt_count,o.outputs,o.chunk,o.kv_bits,wz.resident_bytes,
        wz.fp8_prefill_budget_bytes,o.packed_gate_up_prefill?"true":"false",
        packed_gate_up_bytes,o.packed_down_prefill?"true":"false",
        packed_down_bytes,(const char *[]) {"off","gate-up","down","both"}[o.packed_expert_decode],
        o.packed_dense_decode?"true":"false",wz.packed_dense_decode_bytes,
        wo.packed_joint_decode,wz.packed_joint_decode_bytes,
        wo.packed_resident,wz.packed_resident_bytes,
        wo.packed_gate_up_kind?wo.packed_gate_up_kind:LIE_EXPERT_PACK_IQ2_PAIR,
        wz.packed_resident_storage_bytes,sz.device_bytes,
        sz.device_bytes*o.sessions,gz.storage.device_bytes,device_accounted,
        workspace_headroom,host_accounted,
        observation.integrated?combined_accounted:UINT64_C(0),
        observation.integrated?"true":"false",pz.table_file_bytes,total_budget,
        total_host_budget,o.io_workers,o.io_workers+o.ple_read_ahead,
        (uint64_t)(o.io_workers+o.ple_read_ahead)*LIE_IO_WORKER_STACK_BYTES,
        io_bytes,phase_names[o.gdn_projection_fusion],
        phase_names[o.qsa_projection_fusion],o.ple_read_ahead?"true":"false",
        pipeline_sizes.own_host_bytes,o.plan_only?"true":"false");
    if(fflush(out)){goto done;}
    if(o.plan_only){result=0;goto done;}
    if(!o.workspace_budget) {
        fputs("Known model allocations leave no CUDA workspace headroom\n",stderr);
        result=2;goto done;
    }
    s=lie_cuda_memory_create_queued(&mo,memory_events,&memory,&e);if(s==LIE_OK)s=lie_cuda_direct_reader_create(memory,reader_budget,&reader,&e);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_weights_create(model,lie_cuda_direct_reader_reader(reader),memory,&wo,&weights,&e);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_weights_load(weights,&e);
    if(s==LIE_OK)s=lie_cuda_direct_reader_synchronize(reader,&e);
    if(s==LIE_OK)s=lie_qwen4exp_ple_table_create(model,&po,&table,&e);
    if(s==LIE_OK&&lie_io_create(&io_options,&io)!=LIE_IO_OK)s=LIE_BACKEND_FAILED;
    if(s!=LIE_OK){diagnostic("resident model startup",s,&e);goto done;}
    for(uint32_t trial=0;trial<o.warmups+o.repetitions;++trial) {
        int rc=run_trial(&o,model,weights,table,io,memory,device,sms,&launch,prompt,prompt_count,trial,out,&e);
        if(rc){result=rc;goto done;}
    }
    result=0;
done:
    free(prompt);
    if(result==4)goto retained;
    if(io) {
        lie_io_status is=lie_io_stop(io);
        if(is!=LIE_IO_OK){fprintf(stderr,"Cannot stop benchmark I/O queue (%u)\n",(unsigned)is);result=4;goto retained;}
        uint64_t end=now_ns()+(uint64_t)o.timeout*UINT64_C(1000000000);
        for(;;) {
            lie_io_state state={0};is=lie_io_snapshot(io,&state);
            if(is!=LIE_IO_OK){fprintf(stderr,"Cannot inspect benchmark I/O queue (%u)\n",(unsigned)is);result=4;goto retained;}
            if(state.worker_done)break;
            (void)lie_io_drain(io);
            if(now_ns()>=end){fputs("Benchmark I/O worker did not retire before deadline\n",stderr);result=4;goto retained;}
            struct timespec pause={0,200000};nanosleep(&pause,NULL);
        }
        is=lie_io_close(&io);if(is!=LIE_IO_OK){fprintf(stderr,"Benchmark I/O queue close failed (%u)\n",(unsigned)is);result=4;goto retained;}
    }
    if(table) {s=lie_qwen4exp_ple_table_close(&table,&e);if(s!=LIE_OK){diagnostic("PLE table retirement",s,&e);result=4;goto retained;}}
    if(weights) {s=lie_cuda_qwen4exp_weights_close(&weights,&e);if(s!=LIE_OK){diagnostic("weight retirement",s,&e);result=4;goto retained;}}
    if(reader) {s=lie_cuda_direct_reader_close(&reader,&e);if(s!=LIE_OK){diagnostic("Reader retirement",s,&e);result=4;goto retained;}}
    if(memory) {s=lie_cuda_memory_empty(memory,&e);if(s==LIE_OK)s=lie_cuda_memory_close(&memory,&e);if(s!=LIE_OK){diagnostic("CUDA allocator retirement",s,&e);result=4;goto retained;}}
    lie_qwen4exp_gguf_close(&model);lie_gguf_close(&file);
retained:
    if(out!=stdout&&fclose(out))result=result?result:3;
    return result;
}
