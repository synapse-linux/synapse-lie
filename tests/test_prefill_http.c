/* SPDX-License-Identifier: MIT */
/* Native management configuration fixture. Private ports; NOT-INFERENCE. */
#include "bench_native.h"
#include "lie/prometheus.h"
#include <curl/curl.h>
#include <arpa/inet.h>
#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static pid_t owned=-1;
static FILE *output;
static void pause_short(void) {
    struct timespec t={0,10000000};
    while(nanosleep(&t,&t)&&errno==EINTR){}
}
static void cleanup(void) {
    if(owned<=0)return;
    kill(owned,SIGTERM);
    int status;
    for(unsigned n=0;n<100;++n) {
        pid_t r=waitpid(owned,&status,WNOHANG);
        if(r==owned||(r<0&&errno==ECHILD)){owned=-1;return;}
        pause_short();
    }
    kill(owned,SIGKILL);
    while(waitpid(owned,&status,0)<0&&errno==EINTR){}
    owned=-1;
}
static void require(bool ok,const char *why) {
    if(!ok){fprintf(stderr,"Prefill HTTP: %s\n",why);exit(1);}
}
static unsigned reserve(int *fd) {
    *fd=socket(AF_INET,SOCK_STREAM,0);require(*fd>=0,"socket");
    struct sockaddr_in a={.sin_family=AF_INET,.sin_addr.s_addr=htonl(INADDR_LOOPBACK)};
    require(!bind(*fd,(struct sockaddr *)&a,sizeof(a)),"bind");
    socklen_t size=sizeof(a);require(!getsockname(*fd,(struct sockaddr *)&a,&size),"port");
    return ntohs(a.sin_port);
}
typedef struct {char data[65536];size_t bytes;} buffer;
static size_t collect(char *data,size_t size,size_t count,void *arg) {
    buffer *b=arg;
    if(size&&count>SIZE_MAX/size)return 0;
    size_t n=size*count;
    if(n>=sizeof(b->data)-b->bytes)return 0;
    memcpy(b->data+b->bytes,data,n);b->bytes+=n;b->data[b->bytes]=0;return n;
}
static void transfer(unsigned port,const char *path,const char *method,
                     const char *raw,long expected,buffer *b) {
    char url[256];snprintf(url,sizeof(url),"http://127.0.0.1:%u%s",port,path);
    CURL *curl=curl_easy_init();require(curl!=NULL,"curl init");
    struct curl_slist *headers=curl_slist_append(NULL,"Content-Type: application/json");
    require(headers!=NULL,"headers");long code=0;
    curl_easy_setopt(curl,CURLOPT_URL,url);
    curl_easy_setopt(curl,CURLOPT_HTTPHEADER,headers);
    if(raw)curl_easy_setopt(curl,CURLOPT_POSTFIELDS,raw);
    curl_easy_setopt(curl,CURLOPT_CUSTOMREQUEST,method);
    curl_easy_setopt(curl,CURLOPT_TIMEOUT_MS,3000L);
    curl_easy_setopt(curl,CURLOPT_WRITEFUNCTION,collect);
    curl_easy_setopt(curl,CURLOPT_WRITEDATA,b);
    require(curl_easy_perform(curl)==CURLE_OK,"HTTP transfer");
    curl_easy_getinfo(curl,CURLINFO_RESPONSE_CODE,&code);
    curl_slist_free_all(headers);curl_easy_cleanup(curl);
    if(code!=expected)fprintf(stderr,"%s %s: expected %ld, received %ld: %s\n",method,path,expected,code,b->data);
    require(code==expected,"HTTP status");
}
static json_object *exchange(unsigned port,const char *path,const char *method,
                             const char *raw,long expected) {
    buffer b={0};transfer(port,path,method,raw,expected,&b);
    nb_error e={0};json_object *j=nb_parse(b.data,b.bytes,&e);
    require(j!=NULL,e.message);return j;
}
static void prometheus(unsigned port,bool measured,double rate[2][2],unsigned requests){
    buffer b={0};transfer(port,"/actuator/prometheus","GET",NULL,200,&b);
    lie_scrape scrape;char error[256];
    int checked=lie_prometheus_check(b.data,&scrape,error,sizeof(error));
    if(checked)fprintf(stderr,"Rejected synthetic scrape:\n%.*s\n",(int)b.bytes,b.data);
    require(!checked,error);
    require(strstr(b.data,"llm_prefill_prepared_scope 0\n")&&
            strstr(b.data,"llm_prefill_active 0\n"),
            "synchronous or absent core exports finite preparation metadata");
    require(strstr(b.data,"llm_preparation_available 0\n")&&
            strstr(b.data,"llm_preparation_io_pending 0\n"),"unavailable preparation counters are explicit");
    const char *phase[]={"prefill","decode"};
    for(unsigned k=0;k<2;++k){
        for(unsigned n=0;n<2;++n){
            char expected[256];
            if(measured)snprintf(expected,sizeof(expected),"llm_%s_throughput%s %.17g\n",phase[k],n?"_instant":"",rate[k][n]);
            else snprintf(expected,sizeof(expected),"llm_%s_throughput%s NaN\n",phase[k],n?"_instant":"");
            require(strstr(b.data,expected)!=NULL,"Prometheus rate equals the same idle core/API snapshot");
        }
        char expected[128];snprintf(expected,sizeof(expected),"llm_%s_tokens_total %u\n",phase[k],requests*(k?2:4));
        require(strstr(b.data,expected)!=NULL,"Prometheus confirmed token counter");
    }
}
static void monitor(const char *exe,unsigned port){
    char url[128];snprintf(url,sizeof(url),"http://127.0.0.1:%u",port);
    pid_t child=fork();require(child>=0,"monitor fork");
    if(!child){setenv("PATH","/nonexistent-native-monitor-test",1);execl(exe,exe,"check","--url",url,(char *)NULL);_exit(127);}
    int status=0;while(waitpid(child,&status,0)<0)require(errno==EINTR,"monitor wait");
    require(WIFEXITED(status)&&!WEXITSTATUS(status),"native monitor verifies live JSON/Prometheus, including unavailable gauges");
}
static void discard(unsigned p,const char *path,const char *method,const char *body,long status) {
    json_object_put(exchange(p,path,method,body,status));
}
static void config(unsigned p,unsigned chunk,unsigned capacity,unsigned revision) {
    json_object *j=exchange(p,"/actuator/llm/prefill","GET",NULL,200);
    require(nb_number(j,"prefill_chunk")==chunk&&nb_number(j,"prefill_capacity")==capacity&&
            nb_number(j,"revision")==revision&&!strcmp(nb_string(j,"applies_to"),"new_requests"),"configuration snapshot");
    json_object_put(j);
}
static void start(const char *exe,bool model,bool debug,unsigned *ap,unsigned *mp) {
    output=tmpfile();require(output!=NULL,"private stdout capture");
    int a,b;*ap=reserve(&a);*mp=reserve(&b);
    char api[16],mgmt[16];snprintf(api,sizeof(api),"%u",*ap);snprintf(mgmt,sizeof(mgmt),"%u",*mp);
    close(a);close(b);owned=fork();require(owned>=0,"fork");
    if(!owned) {
        if(dup2(fileno(output),STDOUT_FILENO)<0)_exit(126);
        setenv("PATH","/nonexistent-native-prefill-test",1);setenv("LC_ALL","C",1);
        if(model)execl(exe,exe,"--model",":fixture:","--model-id","cpu-test-fixture",
            "--host","127.0.0.1","--port",api,"--management-port",mgmt,
            "--context","128","--prefill-chunk","4","--prefill-capacity","16",
            "--kv-cache-ram-mb","0",debug?"--debug-pipeline":NULL,(char *)NULL);
        else execl(exe,exe,"--host","127.0.0.1","--port",api,"--management-port",mgmt,(char *)NULL);
        _exit(127);
    }
    char health[128];snprintf(health,sizeof(health),"http://127.0.0.1:%u/actuator/health/liveness",*mp);
    bool ready=false;
    for(unsigned n=0;n<500;++n) {
        int status;pid_t r=waitpid(owned,&status,WNOHANG);
        if(r==owned)owned=-1;
        require(!r,"server exited before liveness");
        nb_error e={0};json_object *j=nb_http_get(health,.25,&e);
        if(j){json_object_put(j);ready=true;break;}pause_short();
    }
    require(ready,"liveness deadline");
    if(model) {
        snprintf(health,sizeof(health),"http://127.0.0.1:%u/actuator/health/readiness",*mp);
        ready=false;
        for(unsigned n=0;n<500;++n) {
            nb_error e={0};json_object *j=nb_http_get(health,.25,&e);
            if(j){json_object_put(j);ready=true;break;}pause_short();
        }
        require(ready,"readiness deadline");
    }
}
static void stop(void) {
    require(owned>0&&!kill(owned,SIGTERM),"graceful stop");
    int status=0;while(waitpid(owned,&status,0)<0)require(errno==EINTR,"wait");owned=-1;
    require(WIFEXITED(status)&&!WEXITSTATUS(status),"server/sanitizer exit");
}
static void inference(unsigned p,unsigned calls) {
    json_object *j=exchange(p,"/v1/chat/completions","POST",
        "{\"model\":\"cpu-test-fixture\",\"messages\":[{\"role\":\"user\",\"content\":\"normal\"}],\"max_tokens\":2}",200);
    require(nb_number(nb_get(j,"usage"),"prompt_tokens")==4&&
            nb_number(nb_get(j,"lie_timings"),"prefill_calls")==calls,"chosen chunk reached the shared core");
    require(!strcmp(nb_string(nb_get(j,"lie_timings"),"prefill_scope"),"completed_executor_calls"),
            "job timing declares synchronous scope");
    json_object_put(j);
}
static void unavailable(unsigned p,bool model){
    json_object *j=exchange(p,"/actuator/llm","GET",NULL,200),*t=nb_get(j,"throughput");
    if(model){
        require(t!=NULL,"idle throughput object");
        const char *phase[]={"prefill","decode"};
        for(unsigned k=0;k<2;++k){
            json_object *v,*stats=nb_get(t,phase[k]);
            require(stats&&nb_number(stats,"tokens")==0,"no synthetic tokens before inference");
            require(json_object_object_get_ex(stats,"mean_tokens_per_second",&v)&&json_object_is_type(v,json_type_null),"idle mean is unavailable");
            require(json_object_object_get_ex(stats,"instant_tokens_per_second",&v)&&json_object_is_type(v,json_type_null),"idle chunk is unavailable");
        }
    }else require(json_object_is_type(t,json_type_null),"no model throughput is null");
    json_object *preparation=nb_get(j,"preparation");
    if(model)require(preparation&&!json_object_get_boolean(nb_get(preparation,"available")),
                     "provider without preparation accounting is explicitly unavailable");
    json_object_put(j);
    const char *metric[]={"llm.prefill.throughput","llm.decode.throughput","llm.prefill.throughput.instant","llm.decode.throughput.instant"};
    for(unsigned k=0;k<4;++k){
        char path[128];snprintf(path,sizeof(path),"/actuator/metrics/%s",metric[k]);
        j=exchange(p,path,"GET",NULL,200);json_object *v;
        require(json_object_object_get_ex(json_object_array_get_idx(nb_get(j,"measurements"),0),"value",&v)&&
            json_object_is_type(v,json_type_null),"metric rate unavailable before inference");json_object_put(j);
    }
}
static void rates(unsigned p,unsigned completed,unsigned prefill_calls,double rate[2][2]){
    json_object *j=NULL;bool settled=false;
    for(unsigned k=0;k<500;++k){
        j=exchange(p,"/actuator/llm","GET",NULL,200);
        if(nb_number(nb_get(j,"scheduler"),"completed")==completed){settled=true;break;}
        json_object_put(j);j=NULL;pause_short();
    }
    require(settled,"completed core accounting deadline");
    json_object *t=nb_get(j,"throughput");require(t!=NULL,"throughput snapshot");
    require(!strcmp(nb_string(t,"scope"),"completed_executor_calls")&&
        !strcmp(nb_string(t,"mean_scope"),"core_lifetime")&&nb_number(t,"cached_tokens")==0,"timing scope and cache exclusion");
    const char *phase[]={"prefill","decode"};
    for(unsigned k=0;k<2;++k){
        json_object *v=nb_get(t,phase[k]);
        require(v&&!strcmp(nb_string(v,"scope"),"completed_executor_calls")&&nb_number(v,"active")==0,
                "API phase scope and active count match Prometheus metadata");
        require(v&&nb_number(v,"tokens")==completed*(k?2:4)&&
            nb_number(v,"calls")== (k?completed*2:prefill_calls),"core confirmed phase counts");
        require(nb_number(v,"duration_ns")>0&&json_object_get_boolean(nb_get(v,"valid")),"phase timing available");
        rate[k][0]=json_object_get_double(nb_get(v,"mean_tokens_per_second"));
        rate[k][1]=json_object_get_double(nb_get(v,"instant_tokens_per_second"));
        double expected=nb_number(v,"tokens")*1e9/nb_number(v,"duration_ns");
        require(fabs(rate[k][0]-expected)<=expected*1e-12,"weighted mean from raw core counts");
        for(unsigned n=0;n<2;++n){
            char path[128];snprintf(path,sizeof(path),"/actuator/metrics/llm.%s.throughput%s",phase[k],n?".instant":"");
            json_object *metric=exchange(p,path,"GET",NULL,200);
            double exported=json_object_get_double(nb_get(json_object_array_get_idx(nb_get(metric,"measurements"),0),"value"));
            require(exported==rate[k][n],"actuator and metric rate source parity");json_object_put(metric);
        }
    }
    json_object_put(j);
}
static void stdout_rates(bool debug,double rate[2][2]){
    require(!fseek(output,0,SEEK_SET),"stdout seek");char log[16384];
    size_t size=fread(log,1,sizeof(log)-1,output);log[size]=0;
    require(!ferror(output)&&size<sizeof(log)-1,"bounded stdout capture");
    if(debug){
        const char *phase[]={"prefill","decode"};
        for(unsigned k=0;k<2;++k){
            char expected[256];snprintf(expected,sizeof(expected),"LIE %s: chunk %.2f t/s | avg %.2f t/s",phase[k],rate[k][1],rate[k][0]);
            require(strstr(log,expected)!=NULL,"human stdout matches the idle API snapshot to display precision");
        }
        require(strstr(log,"executor time; avg since core creation")!=NULL,"human timing scope");
        require(strstr(log,"LIE pipeline:")&&strstr(log,"LIE prefill detail:")&&strstr(log,"gaps/blocking overlap"),"readable optional pipeline diagnostics");
        require(strstr(log,"{\"prefill") == NULL,"timing output is human text");
    }else require(!strstr(log,"LIE prefill:")&&!strstr(log,"LIE decode:"),"debug output is opt-in");
    fclose(output);output=NULL;
}
static void diagnostics(unsigned p,bool enabled){
    json_object *j=exchange(p,"/actuator/llm","GET",NULL,200);
    json_object *d=nb_get(j,"diagnostics"),*t=nb_get(j,"throughput");
    require(d&&json_object_get_boolean(nb_get(d,"enabled"))==enabled,"optional diagnostic mode");
    require(json_object_get_boolean(nb_get(d,"valid")),"diagnostic clocks remain valid");
    require(json_object_get_boolean(nb_get(d,"host_cpu_valid")),"owner CPU clock remains valid");
    const char *phases[]={"prefill","decode"};
    for(unsigned i=0;i<2;++i){
        json_object *a=nb_get(d,phases[i]),*b=nb_get(t,phases[i]);
        require(nb_number(a,"tokens")== (enabled?nb_number(b,"tokens"):0),"diagnostics use canonical accepted tokens");
        require(nb_number(a,"duration_ns")== (enabled?nb_number(b,"duration_ns"):0),"diagnostics use canonical executor clocks");
    }
    if(enabled){
        require(nb_number(d,"owner_cpu_turns")>0&&nb_number(d,"owner_cpu_ns")>0,
                "owner CPU diagnostic reaches Actuator");
        json_object *bucket=nb_get(nb_get(d,"prefill_sizes"),"1-32");
        require(nb_number(bucket,"tokens")==nb_number(nb_get(t,"prefill"),"tokens"),"small prefill attribution");
        buffer b={0};transfer(p,"/actuator/prometheus","GET",NULL,200,&b);
        char expected[256];
        snprintf(expected,sizeof(expected),"llm_diagnostic_prefill_tokens_total{input_tokens=\"1-32\"} %.17g\n",(double)nb_number(bucket,"tokens"));
        require(strstr(b.data,expected)!=NULL,"diagnostic Prometheus/API token parity");
        require(strstr(b.data,"llm_diagnostic_host_cpu_time_seconds_total{phase=\"turn\"}")!=NULL,
                "owner CPU diagnostic reaches Prometheus");
        const char *label="llm_diagnostic_prefill_duration_seconds_total{input_tokens=\"1-32\"} ";
        const char *value=strstr(b.data,label);char *end=NULL;
        require(value!=NULL,"diagnostic Prometheus duration present");
        double seconds=strtod(value+strlen(label),&end),canonical=nb_number(bucket,"duration_ns")/1e9;
        /* Exported counters sum converted completed-call deltas. Their source
         * clocks are identical; floating additions can differ by one ulp. */
        require(end&&*end=='\n'&&isfinite(seconds)&&fabs(seconds-canonical)<=canonical*1e-12,
                "diagnostic Prometheus/API time parity");
    }
    json_object_put(j);
}
static void autonomous_diagnostics(unsigned p){
    /* No management JSON read may be needed to publish stdout or Prometheus. */
    bool logged=false;
    for(unsigned n=0;n<200;++n){
        char log[8192]={0};
        ssize_t bytes=pread(fileno(output),log,sizeof(log)-1,0);
        require(bytes>=0,"read private stdout");
        if(strstr(log,"LIE pipeline:")&&strstr(log,"LIE prefill detail:")){
            logged=true;break;
        }
        pause_short();
    }
    require(logged,"pipeline stdout publishes without management reads");
    buffer b={0};transfer(p,"/actuator/prometheus","GET",NULL,200,&b);
    require(strstr(b.data,"llm_diagnostic_prefill_tokens_total{input_tokens=\"1-32\"} 4\n"),
            "standalone Prometheus publishes diagnostics without prior JSON read");
}
int main(int argc,char **argv) {
    require(argc==3,"server and monitor arguments");atexit(cleanup);
    require(curl_global_init(CURL_GLOBAL_DEFAULT)==CURLE_OK,"curl global init");
    unsigned ap,mp;double rate[2][2]={{0}};start(argv[1],true,true,&ap,&mp);unavailable(mp,true);
    prometheus(mp,false,rate,0);monitor(argv[2],mp);
    config(mp,4,16,1);inference(ap,1);
    json_object *kernel=exchange(mp,"/actuator/llm/kernel-plan","GET",NULL,200);
    require(!json_object_get_boolean(nb_get(kernel,"supported"))&&
            !json_object_get_boolean(nb_get(kernel,"launch_verified"))&&
            json_object_array_length(nb_get(kernel,"entries"))==0,
            "synthetic provider reports unavailable kernel plan");
    json_object_put(kernel);
    discard(mp,"/actuator/llm/kernel-plan?x=1","GET",NULL,400);
    discard(ap,"/actuator/llm/kernel-plan","GET",NULL,404);
    autonomous_diagnostics(mp);
    discard(mp,"/actuator/llm/prefill","POST","{\"prefill_chunk\":2}",200);
    config(mp,2,16,2);inference(ap,2);
    discard(mp,"/actuator/llm/prefill","POST","{\"prefill_chunk\":2}",200);config(mp,2,16,2);
    const char *invalid[]={"{}","[]","{\"prefill_chunk\":0}","{\"prefill_chunk\":-1}",
        "{\"prefill_chunk\":2.0}","{\"prefill_chunk\":2e0}","{\"prefill_chunk\":\"2\"}",
        "{\"prefill_chunk\":null}","{\"prefill_chunk\":true}","{\"prefill_chunk\":32769}",
        "{\"prefill_chunk\":2,\"prefill_chunk\":4}","{\"prefill_chunk\":4,\"other\":1}",
        "{\"prefill_chunk\":4}junk"};
    for(size_t n=0;n<sizeof(invalid)/sizeof(*invalid);++n)
        discard(mp,"/actuator/llm/prefill","POST",invalid[n],400);
    discard(mp,"/actuator/llm/prefill","POST","{\"prefill_chunk\":17}",409);
    discard(mp,"/actuator/llm/prefill?x=1","GET",NULL,400);
    discard(mp,"/actuator/llm/prefill","PUT","{\"prefill_chunk\":4}",405);
    discard(ap,"/actuator/llm/prefill","POST","{\"prefill_chunk\":4}",404);
    config(mp,2,16,2);
    char large[1100];memset(large,' ',sizeof(large)-1);large[sizeof(large)-1]=0;
    discard(mp,"/actuator/llm/prefill","POST",large,400);config(mp,2,16,2);
    discard(mp,"/actuator/llm/prefill","POST","{\"prefill_chunk\":16}",200);
    config(mp,16,16,3);inference(ap,1);rates(mp,3,4,rate);prometheus(mp,true,rate,3);monitor(argv[2],mp);
    diagnostics(mp,true);stop();stdout_rates(true,rate);
    start(argv[1],true,false,&ap,&mp);inference(ap,1);rates(mp,1,1,rate);diagnostics(mp,false);stop();stdout_rates(false,rate);
    start(argv[1],false,false,&ap,&mp);unavailable(mp,false);prometheus(mp,false,rate,0);monitor(argv[2],mp);
    discard(mp,"/actuator/llm/prefill","GET",NULL,503);
    discard(mp,"/actuator/llm/kernel-plan","GET",NULL,503);
    discard(mp,"/actuator/llm/prefill","POST","{\"prefill_chunk\":4}",503);stop();stdout_rates(false,rate);
    curl_global_cleanup();
    puts("Live prefill management, refusal and shared core/API/human stdout timing: PASS (NOT-INFERENCE)");
    return 0;
}
