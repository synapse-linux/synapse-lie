/* SPDX-License-Identifier: MIT */
#include "telemetry.h"
#include "telemetry_state.h"
#include <stdio.h>

const char *const lie_http_pipeline_phase_names[]={"owner.other", "poll.active", "poll.idle",
    "decode.gap", "gap.other_service", "output.blocked", "cache.restore", "cache.capture"};
const char *const lie_http_host_cpu_phase_names[]={"turn","snapshot","prepare","steering","slot_scan","store"};
const char *const lie_http_diagnostic_buckets[]={"1-32", "33-128", "129-512", "513+"};
const char *const lie_http_diagnostic_shapes[]={"full_chunk","remainder"};
const char *const lie_http_completion_kinds[]={"empty_open","empty_closed","empty_no_reasoning","stop_token_known","stop_token_unknown","whitespace_only"};

bool lie_http_init_metrics_view(lie_http_telemetry_view *s) {
    lie_metric_spec spec = {"runtime.uptime", "Runtime uptime", "seconds", LIE_GAUGE, NULL, 0};
    if (lie_metrics_register(s->metrics, &spec, NULL, 0, &s->telemetry->uptime)) return false;
    spec = (lie_metric_spec){"runtime.ready", "Model and executor ready", NULL, LIE_GAUGE, NULL, 0};
    if (lie_metrics_register(s->metrics, &spec, NULL, 0, &s->telemetry->ready)) return false;
    spec = (lie_metric_spec){"http.connections.active", "Open HTTP connections", NULL, LIE_GAUGE, NULL, 0};
    if (lie_metrics_register(s->metrics, &spec, NULL, 0, &s->telemetry->connections_meter)) return false;
    spec = (lie_metric_spec){"llm.requests.rejected", "Requests refused before inference", NULL, LIE_COUNTER, NULL, 0};
    lie_tag tag = {"reason", "backend_unavailable"};
    if (lie_metrics_register(s->metrics, &spec, &tag, 1, &s->telemetry->rejected)) return false;
    tag.value="queue_full";
    if (lie_metrics_register(s->metrics,&spec,&tag,1,&s->telemetry->rejected_capacity)) return false;
    tag.value="invalid_request";
    if (lie_metrics_register(s->metrics,&spec,&tag,1,&s->telemetry->rejected_invalid)) return false;
    spec = (lie_metric_spec){"llm.responses.tool_errors", "Completed model outputs rejected by tool protocol validation", NULL, LIE_COUNTER, NULL, 0};
    if (lie_metrics_register(s->metrics,&spec,NULL,0,&s->telemetry->tool_errors)) return false;
    spec = (lie_metric_spec){"llm.tokens.generated", "Confirmed generated tokens", "tokens", LIE_COUNTER, NULL, 0};
    if (lie_metrics_register(s->metrics, &spec, NULL, 0, &s->telemetry->tokens)) return false;
    spec = (lie_metric_spec){
        "llm.tokens.reasoning",
        "Confirmed generated tokens selected in reasoning frames",
        "tokens",
        LIE_COUNTER,
        NULL,
        0};
    if (lie_metrics_register(s->metrics, &spec, NULL, 0, &s->telemetry->reasoning_tokens))
      return false;
    const char *diagnostic_names[] = {"llm.responses.reasoning_only", "llm.responses.length_reasoning",
        "llm.responses.length_answer", "llm.tokens.reasoning_forced"};
    const char *diagnostic_help[] = {"Natural stops with reasoning but no answer bytes",
        "Output limits reached during reasoning", "Output limits reached during answer",
        "Confirmed forced reasoning-close tokens, included in generated tokens"};
    for (unsigned i = 0; i < 4; ++i) {
      spec = (lie_metric_spec){diagnostic_names[i], diagnostic_help[i], NULL, LIE_COUNTER, NULL, 0};
      if (lie_metrics_register(s->metrics, &spec, NULL, 0, &s->telemetry->reasoning_diagnostics[i])) return false;
    }
    const char *loop_names[]={"llm.loop.tokens","llm.loop.jobs","llm.loop.episodes","llm.loop.stopped","llm.loop.reasoning","llm.loop.answer"};
    const char *loop_help[]={"Accepted output IDs observed for exact repetition","Jobs with a suspected token loop","Distinct consecutive repetition episodes","Jobs cancelled by explicit loop stop policy","Episodes detected during reasoning","Episodes detected during answer"};
    for(unsigned i=0;i<6;++i){
      spec=(lie_metric_spec){loop_names[i],loop_help[i],NULL,LIE_COUNTER,NULL,0};
      if(lie_metrics_register(s->metrics,&spec,NULL,0,&s->telemetry->loop_counters[i]))return false;
    }
    const char *loop_gauges[]={"llm.loop.last.period","llm.loop.last.repetitions","llm.loop.last.tokens"};
    for(unsigned i=0;i<3;++i){
      spec=(lie_metric_spec){loop_gauges[i],"Latest detected exact repetition; absent before first hit",NULL,LIE_GAUGE,NULL,0};
      if(lie_metrics_register(s->metrics,&spec,NULL,0,&s->telemetry->loop_last[i])||
         lie_gauge_unset(s->metrics,s->telemetry->loop_last[i]))return false;
    }
    spec=(lie_metric_spec){"llm.prefill.prepared_scope","1 selects preparation/prefill interval union; 0 completed executor calls",NULL,LIE_GAUGE,NULL,0};
    if(lie_metrics_register(s->metrics,&spec,NULL,0,&s->telemetry->preparation_scope)||
       lie_gauge_set(s->metrics,s->telemetry->preparation_scope,0))return false;
    spec=(lie_metric_spec){"llm.prefill.active","Accepted prefill phases still preparing or executing; rates unavailable until cohort retirement",NULL,LIE_GAUGE,NULL,0};
    if(lie_metrics_register(s->metrics,&spec,NULL,0,&s->telemetry->preparation_active)||
       lie_gauge_set(s->metrics,s->telemetry->preparation_active,0))return false;
    const char *prep_gauges[]={"llm.preparation.available","llm.preparation.valid","llm.preparation.io_pending","llm.preparation.tickets"};
    lie_meter *prep_meters[]={&s->telemetry->preparation_available,&s->telemetry->preparation_valid,&s->telemetry->preparation_io,&s->telemetry->preparation_tickets};
    for(unsigned k=0;k<4;++k){
        spec=(lie_metric_spec){prep_gauges[k],"Owner-published preparation state; unavailable providers expose available=0",NULL,LIE_GAUGE,NULL,0};
        if(lie_metrics_register(s->metrics,&spec,NULL,0,prep_meters[k])||lie_gauge_set(s->metrics,*prep_meters[k],0))return false;
    }
    const char *prep_kinds[]={"prepared","consumed","discarded","read"};
    const char *prep_memory[]={"plan","stage","reader","reader_output_borrow"};
    for(unsigned k=0;k<4;++k){
        lie_tag tag={"kind",prep_kinds[k]};
        spec=(lie_metric_spec){"llm.preparation.volume","Prepared/consumed/discarded F32 row bytes and encoded physical read bytes","bytes",LIE_COUNTER,NULL,0};
        if(lie_metrics_register(s->metrics,&spec,&tag,1,&s->telemetry->preparation_bytes[k]))return false;
        tag.value=prep_memory[k];
        spec=(lie_metric_spec){"llm.preparation.memory","Owned plan/stage/reader allocations; reader output borrows stage, do not add it again","bytes",LIE_GAUGE,NULL,0};
        if(lie_metrics_register(s->metrics,&spec,&tag,1,&s->telemetry->preparation_memory[k])||lie_gauge_set(s->metrics,s->telemetry->preparation_memory[k],0))return false;
    }
    spec=(lie_metric_spec){"llm.preparation.wait","Sum submit-to-completion-observed; includes owner delay and may overlap compute","seconds",LIE_COUNTER,NULL,0};
    if(lie_metrics_register(s->metrics,&spec,NULL,0,&s->telemetry->preparation_wait))return false;
    for(unsigned n=0;n<2;++n){
        const char *phase=n?"decode":"prefill";
        const char *suffix[]={"tokens","duration","throughput","throughput.instant"};
        const char *description[]={"Confirmed executor tokens; prefill excludes restored prefixes",
            "Completed executor call time; shared batch duration counted once",
            "Total confirmed tokens / total executor time since core creation",
            "Confirmed tokens / executor time in the current service chunk"};
        lie_meter *meter[]={&s->telemetry->phase_tokens[n],&s->telemetry->phase_duration[n],&s->telemetry->phase_mean[n],&s->telemetry->phase_chunk[n]};
        const char *unit[]={"tokens","seconds","tokens_per_second","tokens_per_second"};
        for(unsigned k=0;k<4;++k){
            char name[64];snprintf(name,sizeof(name),"llm.%s.%s",phase,suffix[k]);
            spec=(lie_metric_spec){name,description[k],unit[k],k<2?LIE_COUNTER:LIE_GAUGE,NULL,0};
            if(lie_metrics_register(s->metrics,&spec,NULL,0,meter[k]))return false;
            if(k>=2&&lie_gauge_unset(s->metrics,*meter[k]))return false;
        }
    }
    spec=(lie_metric_spec){"llm.diagnostic.enabled","Optional shared core diagnostics enabled","",LIE_GAUGE,NULL,0};
    if(lie_metrics_register(s->metrics,&spec,NULL,0,&s->telemetry->diagnostic_enabled))return false;
    spec=(lie_metric_spec){"llm.diagnostic.valid","Shared diagnostic clocks and counters remain exact","",LIE_GAUGE,NULL,0};
    if(lie_metrics_register(s->metrics,&spec,NULL,0,&s->telemetry->diagnostic_valid))return false;
    spec=(lie_metric_spec){"llm.diagnostic.host_cpu.valid","Owner thread CPU diagnostic clock remains exact","",LIE_GAUGE,NULL,0};
    if(lie_metrics_register(s->metrics,&spec,NULL,0,&s->telemetry->diagnostic_host_cpu_valid))return false;
    for(unsigned i=0;i<8;++i){
        spec=(lie_metric_spec){"llm.diagnostic.time","Completed enabled intervals; per-job gaps and blocking overlap","seconds",LIE_COUNTER,NULL,0};
        lie_tag phase={"phase",lie_http_pipeline_phase_names[i]};
        if(lie_metrics_register(s->metrics,&spec,&phase,1,&s->telemetry->diagnostic_time[i]))return false;}
    for(unsigned i=0;i<6;++i){
        spec=(lie_metric_spec){"llm.diagnostic.host_cpu.time",
            "Owner thread CPU time in enabled intervals; phase observations are non-additive",
            "seconds",LIE_COUNTER,NULL,0};
        lie_tag phase={"phase",lie_http_host_cpu_phase_names[i]};
        if(lie_metrics_register(s->metrics,&spec,&phase,1,&s->telemetry->diagnostic_host_cpu[i]))return false;}
    for(unsigned i=0;i<4;++i)for(unsigned k=0;k<3;++k){
        const char *names[]={"llm.diagnostic.prefill.calls","llm.diagnostic.prefill.tokens","llm.diagnostic.prefill.duration"};
        spec=(lie_metric_spec){names[k],"Prefill grouped by new input size per executor call",k==2?"seconds":k==1?"tokens":"calls",LIE_COUNTER,NULL,0};
        lie_tag tag={"input_tokens",lie_http_diagnostic_buckets[i]};
        if(lie_metrics_register(s->metrics,&spec,&tag,1,&s->telemetry->diagnostic_bucket[i][k]))return false;
    }
    for(unsigned i=0;i<6;++i){
        spec=(lie_metric_spec){"llm.completion.observations","Natural-stop observations from the shared core","responses",LIE_COUNTER,NULL,0};
        lie_tag tag={"kind",lie_http_completion_kinds[i]};
        if(lie_metrics_register(s->metrics,&spec,&tag,1,&s->telemetry->completion_counters[i]))return false;
    }
    for(unsigned i=0;i<2;++i)for(unsigned k=0;k<3;++k){
        const char *names[]={"llm.diagnostic.prefill_shape.calls","llm.diagnostic.prefill_shape.tokens","llm.diagnostic.prefill_shape.duration"};
        spec=(lie_metric_spec){names[k],"Prefill grouped by configured full chunk versus remainder",k==2?"seconds":k==1?"tokens":"calls",LIE_COUNTER,NULL,0};
        lie_tag tag={"shape",lie_http_diagnostic_shapes[i]};
        if(lie_metrics_register(s->metrics,&spec,&tag,1,&s->telemetry->diagnostic_shape[i][k]))return false;
    }
    double buckets[] = {.001, .01, .1, 1, 5};
    spec = (lie_metric_spec){"http.server.requests", "Connection acceptance to response enqueue; not write completion", "seconds", LIE_TIMER, buckets, 5};
    const char *methods[] = {"GET", "POST", "OTHER"}, *statuses[] = {"2xx", "4xx", "5xx"};
    for (size_t m = 0; m < 3; ++m) for (size_t st = 0; st < 3; ++st) {
        lie_tag tags[] = {{"method", methods[m]}, {"status", statuses[st]}};
        if (lie_metrics_register(s->metrics, &spec, tags, 2, &s->telemetry->http[m][st])) return false;
    }
    return true;
}
