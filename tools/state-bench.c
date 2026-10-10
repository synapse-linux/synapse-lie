/* SPDX-License-Identifier: MIT */
/* Completed C-owned component-state qualification, no HTTP or opaque payload. */
#include "lie/state.h"
#include "lie/store.h"
#include <errno.h>
#include <fcntl.h>
#include <json-c/json.h>
#include <math.h>
#include <openssl/evp.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#define STEPS 16u
static volatile sig_atomic_t interrupted;
static void stop(int sig){(void)sig;interrupted=1;}
static uint64_t ns(void){struct timespec t;if(clock_gettime(CLOCK_MONOTONIC,&t))return 0;return (uint64_t)t.tv_sec*1000000000u+t.tv_nsec;}
static void num(json_object *j,const char *k,uint64_t v){json_object_object_add(j,k,json_object_new_uint64(v));}
static void str(json_object *j,const char *k,const char *v){json_object_object_add(j,k,json_object_new_string(v));}
static json_object *event(const char *s){json_object *j=json_object_new_object();str(j,"event",s);return j;}
static bool emit(FILE *f,json_object *j){bool ok=fputs(json_object_to_json_string_ext(j,JSON_C_TO_STRING_PLAIN),f)>=0&&fputc('\n',f)!=EOF&&fflush(f)==0;json_object_put(j);return ok;}
static bool hash(const void *p,size_t n,char out[65]){unsigned char b[32];unsigned count=0;if(!EVP_Digest(p,n,b,&count,EVP_sha256(),NULL)||count!=32)return false;for(unsigned i=0;i<32;++i)snprintf(out+i*2,3,"%02x",b[i]);return true;}
static json_object *identity(void){
    json_object *j=event("identity");str(j,"schema","synapse-lie.state-bench.v1");str(j,"suite","state");str(j,"build_id",LIE_BUILD_ID);
    str(j,"engine",lie_backend_name());str(j,"ownership",lie_backend_ownership());str(j,"source_pin",lie_backend_source_pin());
    str(j,"dense_sampling",lie_backend_dense_sampling());
    json_object_object_add(j,"synthetic",json_object_new_boolean(lie_backend_is_synthetic()));
    json_object_object_add(j,"checkpoint_compression",json_object_new_boolean(lie_state_compression_enabled()));
    str(j,"checkpoint_codec",lie_state_compression_codec());
    str(j,"state_format",lie_backend_state_format());
    num(j,"state_abi",LIE_STATE_ABI);str(j,"scope","C17 typed state; RAM pairs or explicit SSD write/read across processes; exact full logits each AR step; fresh sampler; no MTP/vision");return j;
}
static bool integer(const char *s,unsigned *v){char *end=NULL;unsigned long n=strtoul(s,&end,10);if(!*s||*end||*s=='-'||!n||n>1048576)return false;*v=(unsigned)n;return true;}
static bool prefill(lie_sequence *s,const int32_t *tokens,unsigned from,unsigned to,unsigned chunk,lie_error *e){
    while(from<to){from+=to-from>chunk?chunk:to-from;if(interrupted||lie_sequence_prefill(s,tokens,from,e)!=LIE_OK)return false;}return true;
}
static bool frontier(lie_sequence *s,float *out,unsigned vocab,lie_error *e){
    size_t n=0;if(lie_sequence_logits(s,out,vocab,&n,e)!=LIE_OK||n!=vocab)return false;
    for(unsigned i=0;i<vocab;++i)if(!isfinite(out[i]))return false;
    return true;
}
/* A stopped pair can be numerically equal while producing no answer. Retain
 * the actual first frontier and observed terminal ID instead of inferring EOS
 * from an empty output array. This diagnostic never modifies the logits. */
static const char *arm_name(unsigned arm){return arm==0?"fresh":arm==1?"restore":"capture_only";}
static bool first_frontier(FILE *f,lie_model *m,const float *row,unsigned vocab,
                           unsigned pair,unsigned arm){
    unsigned top[8],count=0;
    for(unsigned i=0;i<vocab;++i){
        unsigned at=0;while(at<count&&row[top[at]]>=row[i])++at;
        if(at==8)continue;
        if(count<8)++count;
        for(unsigned k=count-1;k>at;--k)top[k]=top[k-1];
        top[at]=i;
    }
    char digest[65];if(!hash(row,(size_t)vocab*sizeof(*row),digest))return false;
    json_object *j=event("first_frontier");num(j,"pair",pair);str(j,"arm",arm_name(arm));
    num(j,"vocab",vocab);str(j,"full_logits_sha256",digest);
    json_object *values=json_object_new_array();
    for(unsigned k=0;k<count;++k){
        json_object *v=json_object_new_object();num(v,"token",top[k]);
        json_object_object_add(v,"logit",json_object_new_double(row[top[k]]));
        uint32_t stop=0;lie_status rc=lie_model_token_is_stop(m,(int32_t)top[k],&stop,NULL);
        json_object_object_add(v,"is_stop",rc==LIE_OK&&stop<=1?json_object_new_boolean(stop):NULL);
        json_object_array_add(values,v);
    }
    json_object_object_add(j,"top_logits",values);return emit(f,j);
}
static bool stopped(FILE *f,unsigned pair,unsigned arm,unsigned step,
                    const lie_decode_result *d,int32_t terminal){
    json_object *j=event("decode_stop");num(j,"pair",pair);str(j,"arm",arm_name(arm));
    num(j,"step",step);num(j,"position",d->position);num(j,"emitted",d->emitted);
    json_object_object_add(j,"result_token",json_object_new_int(d->token));
    json_object_object_add(j,"terminal_token",terminal>=0?json_object_new_int(terminal):NULL);
    return emit(f,j);
}
static bool compare_frontier(FILE *f,const float *reference,const float *observed,
                             unsigned vocab,unsigned pair,unsigned arm,unsigned step){
    if(!memcmp(reference,observed,(size_t)vocab*sizeof(float)))return true;
    unsigned first=vocab,different=0,ref_top=0,got_top=0;double max_delta=0;
    for(unsigned i=0;i<vocab;++i){
        if(memcmp(reference+i,observed+i,sizeof(float))){if(first==vocab)first=i;++different;}
        double delta=fabs((double)reference[i]-observed[i]);if(delta>max_delta)max_delta=delta;
        if(reference[i]>reference[ref_top])ref_top=i;
        if(observed[i]>observed[got_top])got_top=i;
    }
    json_object *j=event("logits_mismatch");num(j,"pair",pair);num(j,"step",step);
    str(j,"arm",arm==1?"restore":"capture_only");num(j,"different_logits",different);
    num(j,"first_different_token",first);num(j,"reference_argmax",ref_top);num(j,"observed_argmax",got_top);
    json_object_object_add(j,"max_absolute_delta",json_object_new_double(max_delta));
    json_object_object_add(j,"first_reference_logit",json_object_new_double(reference[first]));
    json_object_object_add(j,"first_observed_logit",json_object_new_double(observed[first]));
    (void)emit(f,j);return false;
}
static bool store_wait(lie_store *store,lie_store_result *result){
    uint64_t start=ns();
    while(!interrupted&&ns()-start<UINT64_C(300)*1000000000){
        if(lie_store_take(store,result))return true;
        struct pollfd fd={lie_store_fd(store),POLLIN,0};
        if(poll(&fd,1,100)<0&&errno!=EINTR)return false;
    }
    return false;
}
static bool store_checkpoint(lie_model *model,lie_store *store,lie_state *state,lie_error *e){
    if(lie_state_description(state)->format!=LIE_STATE_KVC)return lie_store_write(store,state);
    const int32_t *tokens=lie_state_tokens(state);uint32_t count=lie_state_description(state)->token_count;
    char *text=NULL;size_t size=0,capacity=0;bool ok=true;
    for(uint32_t i=0;ok&&i<count;++i){char piece[256];size_t n=0;
        ok=!interrupted&&lie_model_token_text(model,tokens[i],piece,sizeof(piece),&n,e)==LIE_OK&&n<=sizeof(piece)&&n<=LIE_CACHE_TEXT_MAX-size;
        if(!ok)break;
        if(size+n+1>capacity){size_t cap=capacity?capacity*2:4096;if(cap<size+n+1)cap=size+n+1;
            if(cap>LIE_CACHE_TEXT_MAX+1)cap=LIE_CACHE_TEXT_MAX+1;
            char *p=realloc(text,cap);if(!p){ok=false;break;}text=p;capacity=cap;}
        memcpy(text+size,piece,n);size+=n;text[size]=0;
    }
    lie_cache_metadata meta={.text=text,.text_bytes=size,.reason=LIE_CACHE_COLD};
    ok=ok&&lie_store_write_ex(store,state,&meta);free(text);return ok;
}
int lie_state_bench_main(int argc,char **argv){
    const char *model=NULL,*output=NULL,*input=NULL;unsigned context=262144,chunk=2048,checkpoint=0,capture_decode=0;bool info=false,capture_control=false;unsigned seen=0;
    const char *ssd_mode=NULL;lie_store_options ssd={0};
    for(int i=1;i<argc;++i){
        if(!strcmp(argv[i],"--build-info")){info=true;continue;}
        if(!strcmp(argv[i],"--verify-capture")){if(capture_control)goto usage;capture_control=true;continue;}
        if(!strcmp(argv[i],"--help")){puts("Usage: synapse-lie-bench --suite state --model FIRST-SHARD --output NEW-JSONL --tokens-file JSON-IDS --pp CHECKPOINT [--context 262144] [--chunk 2048]\nThree fresh/restored pairs: greedy, seeded sampling, independent greedy clone; full logits at every step.\nOptional KV disk persistence: --kv-disk-mode write|read --kv-disk-dir PRIVATE-PATH --kv-disk-space-mb N --kv-disk-staging-mb N.\nWrite requires an empty store and durably saves one checkpoint; read requires an exact checkpoint from an earlier process and runs the three pairs.\nFresh and restored arms use identical prefill frontiers, including non-aligned checkpoints. RAM-only --verify-capture adds an in-place capture control and reports the first full-logit divergence. Optional RAM-only --capture-decode 1..256 captures after generated tokens; requires --pp equal to the input length and runs three greedy replay/restore pairs. Replay time is separate from prefill. RAM capture budget: 4 GiB. MTP/vision unsupported. Shared GPU requires leased supervisor.");return 0;}
        if(i+1==argc)goto usage;
        const char *k=lie_cache_option_name(argv[i]),*v=argv[++i];unsigned bit=0;
        if(!strcmp(k,"--suite")){bit=1;if(strcmp(v,"state"))goto usage;}
        else if(!strcmp(k,"--model")){bit=2;model=v;}
        else if(!strcmp(k,"--output")){bit=4;output=v;}
        else if(!strcmp(k,"--tokens-file")){bit=8;input=v;}
        else if(!strcmp(k,"--context")){bit=16;if(!integer(v,&context))goto usage;}
        else if(!strcmp(k,"--chunk")){bit=32;if(!integer(v,&chunk)||chunk>2048)goto usage;}
        else if(!strcmp(k,"--pp")){bit=64;if(!integer(v,&checkpoint))goto usage;}
        else if(!strcmp(k,"--capture-decode")){bit=2048;if(!integer(v,&capture_decode)||capture_decode>256)goto usage;}
        else if(!strcmp(k,"--kv-disk-mode")){bit=128;ssd_mode=v;if(strcmp(v,"write")&&strcmp(v,"read"))goto usage;}
        else if(!strcmp(k,"--kv-disk-dir")){bit=256;ssd.directory=v;if(*v!='/')goto usage;}
        else if(!strcmp(k,"--kv-disk-space-mb")){unsigned value;bit=512;if(!integer(v,&value))goto usage;ssd.quota_bytes=(uint64_t)value*1024*1024;}
        else if(!strcmp(k,"--kv-disk-staging-mb")){unsigned value;bit=1024;if(!integer(v,&value))goto usage;ssd.staging_bytes=(uint64_t)value*1024*1024;}
        else goto usage;
        if(seen&bit)goto usage;
        seen|=bit;
    }
    if((seen&1920)&&((seen&1920)!=1920))goto usage;
    if(info)return emit(stdout,identity())?0:1;
    if(!model||!output||!input||!checkpoint||context<=STEPS+capture_decode||!lie_backend_prefix_state_supported()||((capture_decode||capture_control)&&ssd_mode))goto usage;
    int fd=open(input,O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);struct stat sb;
    if(fd<0)return 2;
    if(fstat(fd,&sb)||!S_ISREG(sb.st_mode)||sb.st_size<=0||sb.st_size>8*1024*1024){close(fd);return 2;}
    char *raw=malloc((size_t)sb.st_size+1);if(!raw){close(fd);return 1;}
    size_t at=0;while(at<(size_t)sb.st_size){ssize_t n=read(fd,raw+at,(size_t)sb.st_size-at);if(n<=0)break;at+=(size_t)n;}close(fd);
    raw[at]=0;json_tokener *parser=json_tokener_new();json_tokener_set_flags(parser,JSON_TOKENER_STRICT);
    json_object *array=json_tokener_parse_ex(parser,raw,(int)at+1);
    bool valid=at==(size_t)sb.st_size&&json_tokener_get_error(parser)==json_tokener_success&&json_object_is_type(array,json_type_array);
    size_t end=json_tokener_get_parse_end(parser);while(end<at&&strchr(" \t\r\n",raw[end]))++end;
    valid=valid&&(end==at||end==at+1);unsigned n=valid?(unsigned)json_object_array_length(array):0;
    valid=valid&&n&&n<=context-STEPS-capture_decode&&checkpoint<=n&&(!capture_decode||checkpoint==n);
    int32_t *tokens=valid?malloc((size_t)n*sizeof(*tokens)):NULL;valid=valid&&tokens;
    for(unsigned i=0;valid&&i<n;++i){json_object *v=json_object_array_get_idx(array,i);int64_t x=json_object_get_int64(v);valid=json_object_is_type(v,json_type_int)&&x>=0&&x<=INT32_MAX;if(valid)tokens[i]=(int32_t)x;}
    json_object_put(array);json_tokener_free(parser);free(raw);if(!valid){free(tokens);goto usage;}
    fd=open(output,O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600);if(fd<0){free(tokens);return 1;}
    FILE *f=fdopen(fd,"w");if(!f){close(fd);free(tokens);return 1;}
    struct sigaction sa={0};sa.sa_handler=stop;sigemptyset(&sa.sa_mask);sigaction(SIGINT,&sa,NULL);sigaction(SIGTERM,&sa,NULL);
    lie_model *m=NULL;lie_sequence *s=NULL;lie_state *state=NULL;lie_error e={0};float *witness=NULL,*row=NULL;int code=1;
    lie_store *store=NULL;lie_store_result disk={0};bool read_ssd=ssd_mode&&!strcmp(ssd_mode,"read");
    lie_model_options o={LIE_EXECUTOR_ABI,sizeof(o),context,chunk,LIE_ROPE_NATIVE};lie_model_info mi={0};
    uint64_t load_start=ns();
    if(!emit(f,identity())||lie_backend_open(model,&o,&m,&e)!=LIE_OK||lie_model_get_info(m,&mi,&e)!=LIE_OK||!mi.vocab_tokens||mi.vocab_tokens>1048576)goto done;
    uint64_t load_ns=ns()-load_start;
    for(unsigned i=0;i<n;++i)if((uint32_t)tokens[i]>=mi.vocab_tokens)goto done;
    unsigned original_prompt=n;
    if(capture_decode){
        int32_t *grown=realloc(tokens,(size_t)(n+capture_decode)*sizeof(*tokens));if(!grown)goto done;tokens=grown;
        lie_generation_options greedy={.abi_version=LIE_GENERATION_ABI,.struct_bytes=sizeof(greedy),.temperature=0,.top_p=.9,.seed=123};
        if(lie_sequence_create(m,&s,&e)!=LIE_OK||lie_sequence_configure(s,&greedy,&e)!=LIE_OK||!prefill(s,tokens,0,n,chunk,&e))goto done;
        for(unsigned k=0;k<capture_decode;++k){lie_decode_result d={0};
            if(lie_sequence_decode(s,&d,&e)!=LIE_OK||d.stop||d.emitted!=1||d.position!=n+1){snprintf(e.message,sizeof(e.message),"capture decode did not complete required live frontier");goto done;}
            tokens[n++]=d.token;
        }
        checkpoint=n;
    }
    witness=malloc((STEPS+1)*(size_t)mi.vocab_tokens*sizeof(float));row=malloc((size_t)mi.vocab_tokens*sizeof(float));if(!witness||!row)goto done;
    char input_hash[65];if(!hash(tokens,(size_t)n*sizeof(*tokens),input_hash))goto done;
    json_object *j=event("input");str(j,"physical_ids_sha256",input_hash);num(j,"prompt_tokens",n);num(j,"checkpoint_tokens",checkpoint);num(j,"context",context);num(j,"chunk",chunk);num(j,"vocab",mi.vocab_tokens);num(j,"capture_decode_tokens",capture_decode);if(!emit(f,j))goto done;
    lie_state_layout layout;uint64_t bytes=0,start=ns();
    if(ssd_mode){
        lie_state_identity id;uint64_t domain=0;char hex[65];
        if(lie_model_state_identity(m,&id,&domain,&e)!=LIE_OK)goto done;
        uint64_t identity_ns=ns()-start;
        for(unsigned i=0;i<32;++i)snprintf(hex+i*2,3,"%02x",id.bytes[i]);
        j=event("ssd_identity");str(j,"mode",ssd_mode);str(j,"stable_identity_sha256",hex);
        num(j,"model_load_ns",load_ns);num(j,"identity_ns",identity_ns);num(j,"quota_bytes",ssd.quota_bytes);num(j,"staging_bytes",ssd.staging_bytes);
        if(!emit(f,j)||lie_store_open(&ssd,&id,domain,&store,&e)!=LIE_OK)goto done;
    }
    if(read_ssd){
        uint64_t ticket=lie_store_read(store,tokens,checkpoint,chunk);
        if(!ticket||!store_wait(store,&disk)||!disk.read||disk.ticket!=ticket||!disk.state){snprintf(e.message,sizeof(e.message),"required SSD checkpoint unavailable");goto done;}
        state=disk.state;const lie_state_layout *stored=lie_state_description(state);
        if(stored->token_count!=checkpoint||memcmp(tokens,lie_state_tokens(state),(size_t)checkpoint*sizeof(*tokens))){snprintf(e.message,sizeof(e.message),"SSD checkpoint frontier mismatch");goto done;}
        lie_store_info si;lie_store_snapshot(store,&si);
        if(si.errors||si.hits!=1||si.lookups!=1)goto done;
        j=event("ssd_read");num(j,"retained_bytes",lie_state_bytes(state));num(j,"expanded_bytes",lie_state_expanded_bytes(state));
        str(j,"state_format",stored->format==LIE_STATE_KVC?"ds4-kvc-payload":"lie-aligned-components");
        num(j,"representation_version",stored->representation_version);
        json_object_object_add(j,"compressed",json_object_new_boolean(lie_state_is_compressed(state)));num(j,"sections",stored->section_count);
        num(j,"read_ns",disk.read_ns);num(j,"read_bytes",si.read_bytes);num(j,"peak_staging_bytes",si.peak_staging_bytes);
        if(!emit(f,j))goto done;
    }else{
        if(store){lie_store_info si;lie_store_snapshot(store,&si);if(si.entries){snprintf(e.message,sizeof(e.message),"SSD write requires an empty store");goto done;}}
        if(!s&&(lie_sequence_create(m,&s,&e)!=LIE_OK||!prefill(s,tokens,0,checkpoint,chunk,&e)))goto done;
        start=ns();
        if(lie_state_plan(s,&layout,&bytes,&e)!=LIE_OK||lie_state_capture(s,&layout,ssd_mode?ssd.staging_bytes:UINT64_C(4)*1024*1024*1024,&state,&e)!=LIE_OK)goto done;
        (void)lie_state_compress(&state,ssd_mode?ssd.staging_bytes:UINT64_C(4)*1024*1024*1024);
        j=event("capture");num(j,"retained_bytes",lie_state_bytes(state));num(j,"expanded_bytes",lie_state_expanded_bytes(state));
        json_object_object_add(j,"compressed",json_object_new_boolean(lie_state_is_compressed(state)));
        str(j,"state_format",layout.format==LIE_STATE_KVC?"ds4-kvc-payload":"lie-aligned-components");
        num(j,"representation_version",layout.representation_version);
        num(j,"sections",layout.section_count);num(j,"capture_ns",ns()-start);if(!emit(f,j)||lie_sequence_close(&s,&e)!=LIE_OK)goto done;
        if(store){
            uint64_t render_start=ns();bool accepted=store_checkpoint(m,store,state,&e);
            j=event("ssd_prepare");num(j,"render_and_admission_ns",ns()-render_start);
            if(!emit(f,j)||!accepted||!store_wait(store,&disk))goto done;
            lie_store_result_release(store,&disk);disk=(lie_store_result){0};lie_store_info si;lie_store_snapshot(store,&si);
            if(si.writes!=1||si.errors||si.pending){snprintf(e.message,sizeof(e.message),"SSD durable write failed");goto done;}
            j=event("ssd_write");num(j,"writes",si.writes);num(j,"write_ns",si.write_ns);num(j,"written_bytes",si.written_bytes);
            num(j,"disk_bytes",si.disk_bytes);num(j,"allocated_bytes",si.allocated_bytes);num(j,"peak_staging_bytes",si.peak_staging_bytes);
            if(!emit(f,j))goto done;
            code=0;goto done;
        }
    }
    for(unsigned pair=0;pair<3;++pair){
        bool sampled=pair==1&&!capture_decode;
        lie_generation_options gen={.abi_version=LIE_GENERATION_ABI,.struct_bytes=sizeof(gen),.temperature=sampled?.7:0,.top_p=.9,.seed=123,.frequency_penalty=sampled?.1:0,.presence_penalty=sampled?.1:0};
        lie_decode_result expected[STEPS]={0};int32_t expected_terminal[STEPS];
        for(unsigned k=0;k<STEPS;++k)expected_terminal[k]=-1;
        unsigned count=0;uint64_t pp_ns=0,restore_ns=0,tail_ns=0,replay_ns=0,control_capture_ns=0;char hashes[3][65];
        for(unsigned arm=0;arm<(capture_control?3u:2u);++arm){
            bool restored=arm==1;
            if(lie_sequence_create(m,&s,&e)!=LIE_OK||lie_sequence_configure(s,&gen,&e)!=LIE_OK)goto done;
            start=ns();if(restored&&lie_state_restore(s,state,&e)!=LIE_OK)goto done;
            if(restored)restore_ns=ns()-start;
            /* Fresh and captured arms visit exactly the same frontier as the
             * restored checkpoint, including non-aligned chat boundaries. */
            start=ns();if(!restored&&!prefill(s,tokens,0,capture_decode?original_prompt:checkpoint,chunk,&e))goto done;
            if(!arm)pp_ns=ns()-start;
            if(!restored&&capture_decode){start=ns();
                for(unsigned k=original_prompt;k<n;++k){lie_decode_result d={0};
                    if(lie_sequence_decode(s,&d,&e)!=LIE_OK||d.stop||d.emitted!=1||d.position!=k+1||d.token!=tokens[k]){
                        snprintf(e.message,sizeof(e.message),"generated checkpoint replay drift");goto done;}
                }
                if(!arm)replay_ns=ns()-start;
            }
            if(arm==2){
                lie_state *temporary=NULL;lie_state_layout control_layout;uint64_t control_bytes=0;
                start=ns();lie_status captured=lie_state_plan(s,&control_layout,&control_bytes,&e);
                if(captured==LIE_OK)captured=lie_state_capture(s,&control_layout,UINT64_C(4)*1024*1024*1024,&temporary,&e);
                control_capture_ns=ns()-start;lie_state_destroy(&temporary);
                if(captured!=LIE_OK)goto done;
            }
            start=ns();if(!prefill(s,tokens,checkpoint,n,chunk,&e))goto done;
            if(restored)tail_ns=ns()-start;else if(!arm)pp_ns+=ns()-start;
            for(unsigned step=0;step<=STEPS;++step){
                if(interrupted||!frontier(s,row,mi.vocab_tokens,&e))goto done;
                if(!step&&!first_frontier(f,m,row,mi.vocab_tokens,pair,arm))goto done;
                float *reference=witness+(size_t)step*mi.vocab_tokens;
                if(!arm)memcpy(reference,row,(size_t)mi.vocab_tokens*sizeof(float));
                else if(!compare_frontier(f,reference,row,mi.vocab_tokens,pair,arm,step)){snprintf(e.message,sizeof(e.message),"state logits mismatch pair=%u arm=%u step=%u",pair,arm,step);goto done;}
                if(step==STEPS||(step&&expected[step-1].stop)){if(!hash(witness,(size_t)(step+1)*mi.vocab_tokens*sizeof(float),hashes[arm]))goto done;break;}
                lie_decode_result d={0};if(lie_sequence_decode(s,&d,&e)!=LIE_OK||d.emitted>1||d.stop>1||(!d.emitted&&!d.stop))goto done;
                if(d.stop){
                    int32_t terminal=-1;
                    if(lie_sequence_terminal_token(s,&terminal,NULL)!=LIE_OK)terminal=-1;
                    if(!stopped(f,pair,arm,step,&d,terminal))goto done;
                    if(!arm)expected_terminal[step]=terminal;
                    else if(terminal!=expected_terminal[step]){snprintf(e.message,sizeof(e.message),"state terminal token mismatch");goto done;}
                }
                if(!arm){expected[step]=d;count=step+1;}
                else if(d.token!=expected[step].token||d.position!=expected[step].position||d.emitted!=expected[step].emitted||d.stop!=expected[step].stop){snprintf(e.message,sizeof(e.message),"state decode mismatch");goto done;}
            }
            if(lie_sequence_close(&s,&e)!=LIE_OK)goto done;
        }
        j=event("pair");num(j,"pair",pair);num(j,"decode_calls",count);num(j,"fresh_prefill_ns",pp_ns);num(j,"restore_ns",restore_ns);num(j,"tail_prefill_ns",tail_ns);num(j,"reused_tokens",checkpoint);num(j,"new_tokens",n-checkpoint);
        num(j,"fresh_decode_replay_ns",replay_ns);str(j,"generation",sampled?"seeded-sampling":"greedy");str(j,"full_logits_sha256",hashes[0]);num(j,"exact_logits_and_tokens",1);
        json_object_object_add(j,"capture_only_checked",json_object_new_boolean(capture_control));
        if(capture_control){num(j,"capture_only_ns",control_capture_ns);str(j,"capture_only_logits_sha256",hashes[2]);}
        json_object *ids=json_object_new_array();for(unsigned i=0;i<count;++i)if(expected[i].emitted)json_object_array_add(ids,json_object_new_int(expected[i].token));json_object_object_add(j,"output_ids",ids);
        if(!emit(f,j))goto done;
    }
    code=0;
done:
    if(s&&lie_sequence_close(&s,&e)!=LIE_OK)code=1;
    if(disk.ticket){if(read_ssd)state=NULL;lie_store_result_release(store,&disk);}
    lie_store_close(&store);
    lie_state_destroy(&state);if(m&&lie_model_close(&m,&e)!=LIE_OK)code=1;
    free(tokens);free(witness);free(row);json_object *last=event(code?"failed":"complete");num(last,"exit_code",code);if(code)str(last,"error",e.message[0]?e.message:"state qualification bounds, interrupted, allocation or I/O failure");
    bool written=emit(f,last);if(fclose(f)||!written)code=1;return code;
usage:fputs("Invalid state benchmark arguments; use --suite state --help\n",stderr);return 2;
}
