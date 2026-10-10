/* SPDX-License-Identifier: MIT */
/* Physical-token ModelOpt bench client over the shared C17 inference runtime. */
#define _POSIX_C_SOURCE 200809L
#include "lie/cuda_modelopt_runtime.h"
#include "lie/cuda_memory_live.h"
#include "lie/cuda_direct_reader.h"
#include "lie/cuda_weight_ahead.h"
#include "lie/cuda_weight_source.h"
#include "lie/qwen_capacity.h"
#include "lie/qwen_weight_ahead.h"
#include <cuda_runtime_api.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MIB UINT64_C(1048576)
#define TOKEN_FILE_LIMIT (16u*1024u*1024u)
typedef struct {
    const char *model,*tokens,*output;
    uint32_t context,chunk,output_tokens,depth,graphs,ignore_eos,kv_bits,prefill_fp8,ple_on_ssd;
    uint32_t warmups,repetitions,timeout,chunk_explicit,context_explicit;
    uint64_t budget_bytes;
} options;
static int integer(const char *s,uint64_t maximum,uint64_t *out) {
    if(!s || !*s)return 0;
    uint64_t n=0;
    for(;*s;++s) {
        if(*s<'0' || *s>'9' || n>maximum/10 ||
           (n==maximum/10 && (unsigned)(*s-'0')>maximum%10))return 0;
        n=n*10+(unsigned)(*s-'0');
    }
    *out=n;return 1;
}
static void usage(FILE *out) {
    fputs("Usage: synapse-lie-bench --backend modelopt --model DIR --tokens FILE "
          "[--context N] [--chunk 256..16384] [--output-tokens N] [--depth 0] "
          "[--graphs 0|1] [--kv-bits 4|8|16] [--prefill-fp8] [--ple-on-ssd] [--warmups N] [--repetitions N] "
          "[--memory-budget-mib N] [--timeout N] [--ignore-eos] [--output FILE]\n"
          "Physical token IDs only; ModelOpt TP1 text serial, greedy, no MTP/vision. "
          "Original-weight GPU work requires the coordinated lease.\n",out);
}
static int parse(int argc,char **argv,options *out) {
    options o={.output="-",.chunk=2048,.output_tokens=128,.graphs=1,
        .kv_bits=16,
        .warmups=1,.repetitions=1,.timeout=600};
    for(int i=1;i<argc;++i) {
        const char *key=argv[i];
        if(!strcmp(key,"--backend")) {
            if(++i==argc || strcmp(argv[i],"modelopt"))return 0;
            continue;
        }
        if(!strcmp(key,"--ignore-eos")) {o.ignore_eos=1;continue;}
        if(!strcmp(key,"--prefill-fp8")) {o.prefill_fp8=1;continue;}
        if(!strcmp(key,"--ple-on-ssd")) {o.ple_on_ssd=1;continue;}
        if(++i==argc)return 0;
        const char *value=argv[i];uint64_t n;
        if(!strcmp(key,"--model"))o.model=value;
        else if(!strcmp(key,"--tokens"))o.tokens=value;
        else if(!strcmp(key,"--output"))o.output=value;
        else if(!integer(value,UINT32_MAX,&n))return 0;
        else if(!strcmp(key,"--context")) {o.context=(uint32_t)n;o.context_explicit=1;}
        else if(!strcmp(key,"--chunk")) {o.chunk=(uint32_t)n;o.chunk_explicit=1;}
        else if(!strcmp(key,"--output-tokens"))o.output_tokens=(uint32_t)n;
        else if(!strcmp(key,"--depth"))o.depth=(uint32_t)n;
        else if(!strcmp(key,"--graphs"))o.graphs=(uint32_t)n;
        else if(!strcmp(key,"--kv-bits"))o.kv_bits=(uint32_t)n;
        else if(!strcmp(key,"--warmups"))o.warmups=(uint32_t)n;
        else if(!strcmp(key,"--repetitions"))o.repetitions=(uint32_t)n;
        else if(!strcmp(key,"--timeout"))o.timeout=(uint32_t)n;
        else if(!strcmp(key,"--memory-budget-mib")) {
            if(n>UINT64_MAX/MIB)return 0;
            o.budget_bytes=n*MIB;
        } else return 0;
    }
    if(!o.model || !o.tokens || !*o.model || !*o.tokens ||
       !o.output_tokens || o.output_tokens>4096 || o.depth ||
       o.graphs>1 || (o.kv_bits!=4 && o.kv_bits!=8 && o.kv_bits!=16) ||
       o.chunk<256 || o.chunk>16384 ||
       !o.repetitions || o.repetitions>128 || o.warmups>128 ||
       o.warmups>128-o.repetitions || !o.timeout || o.timeout>86400 ||
       (o.context_explicit && !o.context))return 0;
    *out=o;return 1;
}
static uint64_t now_ns(void) {
    struct timespec t;
    if(clock_gettime(CLOCK_MONOTONIC,&t))return 0;
    return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}
static int whitespace(int c) {
    return c==' ' || c=='\t' || c=='\r' || c=='\n' || c=='\f' || c=='\v';
}
static int read_tokens(const char *path,uint32_t limit,uint32_t vocab,
    int32_t **out,uint32_t *count) {
    int fd=open(path,O_RDONLY|O_NONBLOCK);if(fd<0)return 0;
    struct stat st;
    if(fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size<1 ||
       (uint64_t)st.st_size>TOKEN_FILE_LIMIT) {close(fd);return 0;}
    FILE *f=fdopen(fd,"rb");if(!f) {close(fd);return 0;}
    int32_t *ids=malloc((size_t)limit*sizeof(*ids));
    if(!ids) {fclose(f);return 0;}
    uint32_t n=0;uint64_t value=0;unsigned digits=0;int c,valid=1;
    while((c=fgetc(f))!=EOF) {
        if(c>='0' && c<='9') {
            if(++digits>10 || value>(UINT32_MAX-(unsigned)(c-'0'))/10) {valid=0;break;}
            value=value*10+(unsigned)(c-'0');
        } else if(whitespace(c)) {
            if(digits) {
                if(n==limit || value>=vocab) {valid=0;break;}
                ids[n++]=(int32_t)value;value=0;digits=0;
            }
        } else {valid=0;break;}
    }
    if(valid && digits) {
        if(n==limit || value>=vocab)valid=0;
        else ids[n++]=(int32_t)value;
    }
    if(ferror(f) || !n)valid=0;
    if(fclose(f))valid=0;
    if(!valid) {free(ids);return 0;}
    *out=ids;*count=n;return 1;
}
static void diagnostic(const char *stage,lie_status s,const lie_error *e) {
    fprintf(stderr,"ModelOpt bench %s failed (%u): %s\n",stage,(unsigned)s,
        e?e->message:"");
}
static lie_status table_plan(const lie_qwen_modelopt_text_weights *host,
    const lie_qwen_ple_pipeline_options *o,lie_qwen_ple_storage storage,
    lie_qwen_ple_pipeline_sizes *pipeline,
    lie_qwen_ple_startup_sizes *startup,lie_error *e) {
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(host);
    if(!cfg)return LIE_INVALID;
    lie_qwen_ple_weights *binding[LIE_QWEN_MLX_PLE_LAYERS]={0};
    lie_status s=LIE_OK;
    const lie_weight_index *index=lie_qwen_modelopt_text_weights_index(host);
    for(uint32_t i=0;i<cfg->ple_count && s==LIE_OK;++i)
        s=lie_qwen_ple_weights_open_modelopt(index,
            lie_qwen_modelopt_text_weights_ple(host,i),&binding[i],e);
    if(s==LIE_OK && cfg->ple_count) {
        s=lie_qwen_ple_pipeline_plan_modelopt_storage(host,
            (const lie_qwen_ple_weights *const *)binding,o,storage,pipeline,e);
        if(s==LIE_OK)s=lie_qwen_ple_pipeline_startup_plan_modelopt_storage(host,
            (const lie_qwen_ple_weights *const *)binding,storage,startup,e);
    }
    for(uint32_t i=cfg->ple_count;i--;)lie_qwen_ple_weights_close(&binding[i]);
    return s;
}
static lie_status cold_plan(const lie_qwen_modelopt_text_weights *host,
    uint64_t device_budget,uint64_t host_budget,
    lie_cuda_modelopt_cold_options *out,lie_error *e) {
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(host);
    if(!cfg || !out)return LIE_INVALID;
    uint32_t scratch=0;
    for(uint32_t i=0;i<cfg->layers;++i) {
        uint32_t now=0,next=0;
        lie_status s=lie_qwen_modelopt_weight_ahead_layer(host,i,NULL,0,&now,e);
        if(s!=LIE_OK)return s;
        if(i+1<cfg->layers) {
            s=lie_qwen_modelopt_weight_ahead_layer(host,i+1,NULL,0,&next,e);
            if(s!=LIE_OK)return s;
        }
        if(now>UINT32_MAX-next)return LIE_RESOURCE_LIMIT;
        if(now+next>scratch)scratch=now+next;
    }
    if(!scratch || scratch>4096)return LIE_RESOURCE_LIMIT;
    lie_weight_ahead_options ahead={scratch,UINT64_MAX};
    lie_weight_ahead_sizes ahead_sizes;
    lie_status s=lie_weight_ahead_plan(&ahead,&ahead_sizes,e);if(s!=LIE_OK)return s;
    lie_direct_reader_sizes reader;
    s=lie_direct_reader_plan(&reader,e);if(s!=LIE_OK)return s;
    lie_cuda_weight_source_options source={scratch,UINT64_MAX};uint64_t source_bytes=0;
    s=lie_cuda_weight_source_plan(&source,&source_bytes,e);if(s!=LIE_OK)return s;
    lie_weight_index_stats stats=lie_weight_index_get_stats(lie_qwen_modelopt_text_weights_index(host));
    if(!stats.tensors || stats.tensors>UINT32_MAX/8)return LIE_RESOURCE_LIMIT;
    uint64_t largest=0;
    const lie_weight_index *index=lie_qwen_modelopt_text_weights_index(host);
    for(uint32_t i=0;i<stats.tensors;++i) {
        const lie_weight_info *info=lie_weight_index_at(index,i);
        if(!info)return LIE_INVALID;
        if(info->bytes>largest)largest=info->bytes;
    }
    if(largest>UINT64_MAX-reader.total_bytes-LIE_DIRECT_READ_ALIGN)
        return LIE_RESOURCE_LIMIT;
    *out=(lie_cuda_modelopt_cold_options){
        .abi_version=LIE_CUDA_MODELOPT_COLD_ABI,.struct_bytes=sizeof(*out),
        .resident_arrays=stats.tensors*8,.resident_bytes=device_budget,
        .host_metadata_bytes=host_budget,
        .reader_bytes=reader.total_bytes+largest+LIE_DIRECT_READ_ALIGN,
        .ahead_bytes=ahead_sizes.total_bytes,
        .backend_bytes=lie_cuda_weight_ahead_storage(),
        .source_bytes=source_bytes};
    return LIE_OK;
}
static lie_status runtime_options(const lie_qwen_modelopt_text_weights *host,
    const options *cli,const lie_capacity_receipt *receipt,
    uint64_t budget,uint64_t host_budget,uint32_t compute_major,
    lie_cuda_modelopt_runtime_options *out,lie_error *e) {
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(host);
    if(!cfg || !out || !host_budget)return LIE_INVALID;
    lie_cuda_modelopt_runtime_options o={
        .abi_version=LIE_CUDA_MODELOPT_RUNTIME_ABI,.struct_bytes=sizeof(o),
        .memory_events=8192,
        .io_wake={10,lie_wake_storage()}};
    uint32_t rows=cli->chunk>cli->depth+1?cli->chunk:cli->depth+1;
    if(rows<8)rows=8;
    o.model=(lie_cuda_modelopt_model_options){
        .abi_version=LIE_CUDA_MODELOPT_MODEL_ABI,
        .struct_bytes=sizeof(o.model),
        .tables={rows,8,cli->ple_on_ssd?16u:8u,host_budget},
        .table_storage=cli->ple_on_ssd?LIE_QWEN_PLE_SSD:LIE_QWEN_PLE_MAPPED,
        .resources={LIE_CUDA_MODELOPT_RESOURCES_ABI,
            sizeof(o.model.resources),cli->depth,cli->chunk,
            receipt->cache_slots,cli->kv_bits==16?0:cli->kv_bits,
            compute_major,16,budget,host_budget,cli->prefill_fp8},
        .decode={.abi_version=LIE_CUDA_MODELOPT_DECODE_ABI,
            .struct_bytes=sizeof(o.model.decode),.device_budget_bytes=budget,
            .pinned_budget_bytes=host_budget,.metadata_budget_bytes=host_budget,
            .disable_graphs=!cli->graphs},
        .prefill={.abi_version=LIE_CUDA_MODELOPT_PREFILL_ABI,
            .struct_bytes=sizeof(o.model.prefill),.device_budget_bytes=budget,
            .pinned_budget_bytes=host_budget,.metadata_budget_bytes=host_budget,
            .kept_device_budget_bytes=budget},
        .completion_wake={10,lie_cuda_completion_storage()},
        .metadata_budget_bytes=host_budget,
        .lock_tables=cfg->ple_count && !cli->ple_on_ssd &&
            budget>=receipt->total_bytes_estimate,
        .lock_budget_bytes=budget,
        .total_estimate_bytes=receipt->total_bytes_estimate};
    lie_status s=cold_plan(host,budget,host_budget,&o.model.cold,e);
    if(s!=LIE_OK)return s;
    o.model.cold.prefill_fp8=cli->prefill_fp8;
    lie_qwen_ple_pipeline_sizes tables={0};lie_qwen_ple_startup_sizes startup={0};
    s=table_plan(host,&o.model.tables,o.model.table_storage,&tables,&startup,e);
    if(s!=LIE_OK)return s;
    if(cfg->ple_count) {
        o.model.tables.host_budget_bytes=tables.total_bytes;
        o.model.table_startup_budget_bytes=startup.total_bytes;
    }
    o.io=(lie_io_options){.slots=cfg->ple_count>8?cfg->ple_count:8,
        .argument_bytes=lie_read_ahead_argument_bytes(),.memory_budget_bytes=SIZE_MAX,
        .workers=8};
    size_t io_bytes=0;
    if(lie_io_storage(&o.io,&io_bytes)!=LIE_IO_OK)
        return LIE_RESOURCE_LIMIT;
    o.io.memory_budget_bytes=io_bytes;
    o.memory=(lie_cuda_memory_options){
        .abi_version=LIE_CUDA_MEMORY_ABI,.struct_bytes=sizeof(o.memory),
        .pool={LIE_CACHE_POOL_ABI,sizeof(lie_cache_pool_options),8192,8192,budget},
        .metadata_budget_bytes=UINT64_MAX};
    uint64_t memory_bytes=0;
    s=lie_cuda_memory_plan_queued(&o.memory,o.memory_events,&memory_bytes,e);
    if(s!=LIE_OK)return s;
    o.memory.metadata_budget_bytes=memory_bytes;
    *out=o;return LIE_OK;
}
static lie_status until_ready(lie_cuda_modelopt_runtime *runtime,
    lie_cuda_modelopt_serial *serial,uint64_t deadline,lie_error *e) {
    for(;;) {
        uint32_t ready=0;
        lie_status s=serial?lie_cuda_modelopt_serial_advance(serial,&ready,e):
            lie_cuda_modelopt_runtime_advance(runtime,&ready,e);
        if(s!=LIE_OK)return s;
        if(ready)return LIE_OK;
        uint64_t now=now_ns();
        if(!now || now>=deadline) {
            if(e)snprintf(e->message,sizeof(e->message),
                "ModelOpt benchmark deadline expired");
            return LIE_CANCELLED;
        }
        uint64_t left=(deadline-now)/UINT64_C(1000000);
        uint32_t timeout=left>1000?1000:(uint32_t)(left?left:1);
        uint32_t woken=0;
        s=lie_cuda_modelopt_runtime_wait(runtime,timeout,&woken,e);
        if(s!=LIE_OK)return s;
    }
}
static int execute(const options *cli,const lie_qwen_modelopt_text_weights *host,
    FILE *out) {
    lie_error error={0};lie_status s;
    options selected=*cli;
    if(!selected.chunk_explicit) {
        s=lie_qwen_capacity_prefill_rows_parse(getenv("TENSORFOLD_PREFILL_ROWS"),
            &selected.chunk,&selected.chunk_explicit,&error);
        if(s!=LIE_OK) {diagnostic("prefill rows",s,&error);return 2;}
    }
    cli=&selected;
    lie_memory_live_options live;
    s=lie_memory_live_options_parse(getenv("TENSORFOLD_MEMORY_RESERVE_GIB"),&live,&error);
    if(s!=LIE_OK) {diagnostic("memory reserve",s,&error);return 2;}
    lie_memory_live_observation observation;lie_memory_live_result available;
    s=lie_cuda_memory_available_observation(&live,&observation,&available,&error);
    if(s!=LIE_OK) {diagnostic("memory observation",s,&error);return 2;}
    uint64_t budget=cli->budget_bytes && cli->budget_bytes<available.available_bytes?
        cli->budget_bytes:available.available_bytes;
    uint64_t host_budget=observation.host_known && !observation.integrated?
        observation.host_available_bytes:budget;
    if(!budget || !host_budget) {fputs("ModelOpt bench has no admitted memory budget\n",stderr);return 2;}
    lie_capacity_weights weights;
    s=lie_qwen_capacity_modelopt_weight_plan_storage(host,!cli->ple_on_ssd,
        &weights,&error);
    if(s!=LIE_OK) {diagnostic("weight capacity",s,&error);return 2;}
    if(observation.host_known && !observation.integrated) {
        uint64_t staging=0;
        s=lie_memory_live_host_staging(&live,observation.host_total_bytes,
            observation.host_available_bytes,&staging,&error);
        if(s!=LIE_OK || weights.staging>staging) {
            fputs("ModelOpt bench weight staging exceeds available host memory\n",stderr);
            return 2;
        }
    }
    int device=0,major=0,minor=0;
    cudaError_t ce=cudaGetDevice(&device);
    if(ce==cudaSuccess)ce=cudaDeviceGetAttribute(&major,
        cudaDevAttrComputeCapabilityMajor,device);
    if(ce==cudaSuccess)ce=cudaDeviceGetAttribute(&minor,
        cudaDevAttrComputeCapabilityMinor,device);
    if(ce!=cudaSuccess) {
        fprintf(stderr,"ModelOpt bench CUDA capability failed: %s\n",cudaGetErrorString(ce));
        return 2;
    }
    lie_qwen_capacity_options geometry_options={1,cli->depth,cli->chunk,cli->kv_bits};
    lie_qwen_capacity_geometry geometry;
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(host);
    s=lie_qwen_capacity_geometry_plan(cfg,&geometry_options,&geometry,&error);
    if(s!=LIE_OK) {diagnostic("context geometry",s,&error);return 2;}
    if(cli->prefill_fp8) {
        uint64_t resident_extra=0,scratch_extra=0;
        s=lie_qwen_capacity_modelopt_fp8_extra(host,
            cli->chunk_explicit?cli->chunk:16384u,
            cli->depth+1<8?8:cli->depth+1,
            &resident_extra,&scratch_extra,&error);
        if(s!=LIE_OK || resident_extra>UINT64_MAX-weights.resident ||
           scratch_extra>UINT64_MAX-geometry.fixed_bytes) {
            diagnostic("FP8 prompt capacity",s==LIE_OK?LIE_RESOURCE_LIMIT:s,&error);
            return 2;
        }
        weights.resident+=resident_extra;
        geometry.fixed_bytes+=scratch_extra;
    }
    lie_capacity_options admission={
        .abi_version=LIE_CAPACITY_ABI,.struct_bytes=sizeof(admission),
        .native_window=cfg->context,.explicit_context=cli->context_explicit,
        .has_page_room=observation.host_known && observation.integrated,
        .requested_context=cli->context_explicit?(int64_t)cli->context:-1,
        .budget_bytes=budget,.page_room_bytes=observation.host_available_bytes,
        .weights=weights,
        .geometry={cli->depth+1,0,&geometry,lie_qwen_capacity_bytes_at}};
    lie_capacity_plan capacity;
    s=lie_capacity_make_plan(&admission,&capacity,&error);
    if(s!=LIE_OK) {diagnostic("context admission",s,&error);return 2;}
    uint32_t window=0,largest=0;
    s=lie_capacity_choose(&capacity,NULL,0,&window,&largest,&error);
    if(s!=LIE_OK) {diagnostic("context choice",s,&error);return 2;}
    lie_capacity_receipt receipt;
    s=lie_capacity_get_receipt(&capacity,window,largest,&receipt,&error);
    if(s!=LIE_OK) {diagnostic("context receipt",s,&error);return 2;}
    if(!cli->chunk_explicit) {
        lie_qwen_capacity_prompt_options prompt_options={
            .capability_major=(uint32_t)major,.capability_minor=(uint32_t)minor,
            .world=1,.fp8=cli->prefill_fp8,
            .affine=cfg->quant_kind==LIE_QWEN_QUANT_MLX};
        lie_qwen_capacity_prompt_choice choice;
        s=lie_qwen_capacity_prompt_choose(cfg,&geometry,&prompt_options,
            &receipt,&choice,&error);
        if(s!=LIE_OK) {diagnostic("idle prompt workspace",s,&error);return 2;}
        selected.chunk=choice.prefill_rows;receipt=choice.receipt;
    }
    int32_t *prompt=NULL;uint32_t count=0;
    if(!read_tokens(cli->tokens,window,cfg->vocab,&prompt,&count) ||
       count>=window) {
        fputs("ModelOpt bench needs a nonempty physical-token prompt with reply room\n",stderr);
        free(prompt);return 2;
    }
    lie_cuda_modelopt_runtime_options runtime_options_value;
    s=runtime_options(host,cli,&receipt,budget,host_budget,(uint32_t)major,
        &runtime_options_value,&error);
    if(s!=LIE_OK) {diagnostic("runtime admission",s,&error);free(prompt);return 2;}
    fprintf(out,"{\"event\":\"plan\",\"schema\":\"synapse-lie.modelopt-bench.v1\","
        "\"engine\":\"modelopt-c17\","
        "\"context_window\":%u,\"cache_slots\":%u,\"prompt_tokens\":%u,"
        "\"output_limit\":%u,\"chunk\":%u,\"depth\":%u,\"kv_bits\":%u,\"prefill_fp8\":%u,"
        "\"ple_storage\":\"%s\","
        "\"weight_bytes_estimate\":%"PRIu64",\"loading_bytes_estimate\":%"PRIu64","
        "\"cache_workspace_bytes_estimate\":%"PRIu64","
        "\"total_bytes_estimate\":%"PRIu64",\"budget_bytes\":%"PRIu64"}\n",
        receipt.context_window,receipt.cache_slots,count,cli->output_tokens,
        cli->chunk,cli->depth,cli->kv_bits,cli->prefill_fp8,
        cli->ple_on_ssd?"ssd":"mapped",receipt.weight_bytes_estimate,
        receipt.loading_bytes_estimate,receipt.cache_workspace_bytes_estimate,
        receipt.total_bytes_estimate,budget);
    if(fflush(out)) {free(prompt);return 3;}
    lie_cuda_modelopt_runtime *runtime=NULL;lie_cuda_modelopt_serial *serial=NULL;
    int status=0;
    s=lie_cuda_modelopt_runtime_create(host,&runtime_options_value,&runtime,&error);
    if(s!=LIE_OK) {diagnostic("model startup",s,&error);status=3;goto cleanup;}
    uint64_t deadline=now_ns()+(uint64_t)cli->timeout*UINT64_C(1000000000);
    s=until_ready(runtime,NULL,deadline,&error);
    if(s!=LIE_OK) {diagnostic("model ready",s,&error);status=3;goto cleanup;}
    s=lie_cuda_modelopt_runtime_serial(runtime,&serial,&error);
    if(s!=LIE_OK) {diagnostic("serial loan",s,&error);status=3;goto cleanup;}
    int32_t *reply=malloc((size_t)cli->output_tokens*sizeof(*reply));
    if(!reply) {status=3;goto cleanup;}
    for(uint32_t trial=0;trial<cli->warmups+cli->repetitions;++trial) {
        lie_cuda_modelopt_serial_request request={
            .abi_version=LIE_CUDA_MODELOPT_SERIAL_ABI,
            .struct_bytes=sizeof(request),.max_tokens=cli->output_tokens,
            .stop_eos=!cli->ignore_eos,.prompt=prompt,.prompt_count=count};
        uint64_t start=now_ns(),first=0,finish=0;
        deadline=start+(uint64_t)cli->timeout*UINT64_C(1000000000);
        s=lie_cuda_modelopt_serial_begin(serial,&request,&error);
        if(s!=LIE_OK) {diagnostic("serial begin",s,&error);status=3;break;}
        uint32_t emitted=0,done=0;
        while(!done) {
            s=until_ready(runtime,serial,deadline,&error);
            if(s!=LIE_OK) {diagnostic("serial advance",s,&error);status=3;break;}
            if(emitted>=cli->output_tokens) {status=3;break;}
            s=lie_cuda_modelopt_serial_take(serial,&reply[emitted],&done,&error);
            if(s!=LIE_OK) {diagnostic("serial take",s,&error);status=3;break;}
            if(!emitted)first=now_ns();
            ++emitted;
        }
        if(status)break;
        finish=now_ns();
        s=lie_cuda_modelopt_serial_release(serial,&error);
        if(s!=LIE_OK) {diagnostic("serial release",s,&error);status=3;break;}
        if(trial>=cli->warmups) {
            fprintf(out,"{\"event\":\"trial\",\"engine\":\"modelopt-c17\","
                "\"index\":%u,\"prompt_tokens\":%u,\"output_tokens\":%u,"
                "\"prefill_s\":%.9f,\"decode_s\":%.9f,\"decode_tps\":%.9f,"
                "\"tokens\":[",trial-cli->warmups,count,emitted,
                (double)(first-start)/1e9,(double)(finish-first)/1e9,
                emitted>1 && finish>first?(double)(emitted-1)*1e9/(double)(finish-first):0.0);
            for(uint32_t i=0;i<emitted;++i)fprintf(out,"%s%d",i?",":"",reply[i]);
            fputs("]}\n",out);
            if(fflush(out)) {status=3;break;}
        }
    }
    free(reply);
cleanup:
    if(serial) {
        s=lie_cuda_modelopt_runtime_serial_release(runtime,&error);
        if(s!=LIE_OK) {diagnostic("serial loan retirement",s,&error);status=4;}
    }
    if(runtime) {
        s=lie_cuda_modelopt_runtime_close(&runtime,&error);
        if(s!=LIE_OK) {diagnostic("runtime retirement",s,&error);status=4;}
    }
    /* An unretired runtime still borrows the catalogue and prompt. Preserve
     * those loans until process exit instead of freeing live CUDA inputs. */
    if(!runtime)free(prompt);
    return status;
}
int lie_modelopt_bench_main(int argc,char **argv) {
    for(int i=1;i<argc;++i)if(!strcmp(argv[i],"--help")) {
        usage(stdout);return 0;
    }
    options cli;if(!parse(argc,argv,&cli)) {usage(stderr);return 2;}
    lie_weight_index *index=NULL;lie_qwen_modelopt_text_weights *host=NULL;
    lie_qwen_mlx_config config;lie_error error={0};
    lie_status s=lie_weight_index_open(cli.model,&index,&error);
    if(s==LIE_OK)s=lie_qwen_mlx_config_load(index,&config,&error);
    if(s==LIE_OK)s=lie_qwen_modelopt_text_weights_open(index,&config,&host,&error);
    if(s!=LIE_OK) {
        diagnostic("checkpoint metadata",s,&error);
        lie_qwen_modelopt_text_weights_close(&host);
        lie_weight_index_close(&index);return 2;
    }
    FILE *out=!strcmp(cli.output,"-")?stdout:fopen(cli.output,"wx");
    if(!out) {
        fputs("Cannot create exclusive ModelOpt benchmark output\n",stderr);
        lie_qwen_modelopt_text_weights_close(&host);
        lie_weight_index_close(&index);return 2;
    }
    int status=execute(&cli,host,out);
    if(out!=stdout && fclose(out))status=status?status:3;
    if(status!=4) {
        lie_qwen_modelopt_text_weights_close(&host);
        lie_weight_index_close(&index);
    }
    return status;
}
