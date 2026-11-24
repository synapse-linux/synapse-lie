/* SPDX-License-Identifier: MIT */
#include "actuator_api.h"
#include <llhttp.h>
#include "lie/tools.h"
#include "../kernel_plan_json.h"
#include "../expert_stream_json.h"
#include "../output_json.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool query_tags(char *query, lie_tag *filters, size_t *count) {
    *count = 0;
    if (!query) return true;
    if (!*query) return false;
    char *p = query;
    while (p) {
        char *end = strchr(p, '&'); if (end) *end++ = 0;
        if (strncmp(p, "tag=", 4) || *count == LIE_MAX_TAGS || !lie_http_decode_component(p + 4)) return false;
        char *colon = strchr(p + 4, ':'); if (!colon || colon == p + 4) return false;
        *colon = 0; filters[*count] = (lie_tag){p + 4, colon + 1}; ++*count;
        p = end;
    }
    return true;
}
static char *discovery(void) {
    static const struct { const char *name, *path; bool templated; } routes[] = {
        {"self", "/actuator", false},
        {"health", "/actuator/health", false},
        {"liveness", "/actuator/health/liveness", false},
        {"readiness", "/actuator/health/readiness", false},
        {"info", "/actuator/info", false},
        {"metrics", "/actuator/metrics", false},
        {"metrics-requiredMetricName", "/actuator/metrics/{requiredMetricName}", true},
        {"prometheus", "/actuator/prometheus", false},
        {"llm", "/actuator/llm", false},
        {"llm-prefill", "/actuator/llm/prefill", false},
        {"llm-expert-stream", "/actuator/llm/expert-stream", false},
        {"llm-kernel-plan", "/actuator/llm/kernel-plan", false},
        {"monitor", "/monitor", false},
    };
    json_object *j = json_object_new_object(), *links = json_object_new_object();
    for (size_t i = 0; i < sizeof(routes) / sizeof(*routes); ++i) {
        json_object *link = json_object_new_object();
        json_object_object_add(link, "href", json_object_new_string(routes[i].path));
        json_object_object_add(link, "templated", json_object_new_boolean(routes[i].templated));
        json_object_object_add(links, routes[i].name, link);
    }
    json_object_object_add(j, "_links", links); return lie_http_json_text(j);
}
static const char PAGE[] =
    "<!doctype html><html lang=en-US><meta charset=utf-8><title>Synapse "
    "LIE</title>"
    "<style>body{font:16px "
    "monospace;background:#171b24;color:#d8e6ef;margin:2em}pre{white-space:pre-"
    "wrap}</style>"
    "<h1>Synapse LIE: development diagnostics</h1><p id=status>No inference "
    "backend connected. Unknown is not zero.</p>"
    "<pre id=view>Connecting...</pre><script>const history=[];async function "
    "poll(){try{"
    "const r=await fetch('/actuator/llm');if(!r.ok)throw Error('HTTP "
    "'+r.status);const s=await r.json();"
    "document.getElementById('status').textContent=s.ready?'Model loaded. See "
    "engine ownership and capability limits below.':'No inference backend "
    "connected. Unknown is not zero.';"
    "history.push({at:new "
    "Date().toISOString(),state:s});if(history.length>30)history.shift();"
    "document.getElementById('view').textContent=JSON.stringify(history["
    "history.length-1],null,2);"
    "}catch(e){document.getElementById('view').textContent='Unavailable: "
    "'+e.message;}setTimeout(poll,2000);}poll();</script></html>";
static void prefill_control(connection *c) {
  lie_actuator_view view = lie_http_actuator_view(c);
  if(view.method!=HTTP_GET&&view.method!=HTTP_POST){
    lie_http_error_response(c,405,"method_not_allowed");return;
  }
  if(!view.worker){lie_http_error_response(c,503,"core_unavailable");return;}
  if(view.method==HTTP_POST){
    bool valid=false;
    oj_node *unique=view.body_size<=1024?oj_parse(view.body,view.body_size):NULL;
    json_object *root=unique?lie_json_parse(view.body,view.body_size,&valid):NULL;
    oj_free(unique);json_object *value=NULL;
    valid=valid&&json_object_is_type(root,json_type_object)&&
      json_object_object_length(root)==1&&json_object_object_get_ex(root,"prefill_chunk",&value)&&
      json_object_is_type(value,json_type_int);
    uint64_t tokens=valid?json_object_get_uint64(value):0;
    valid=valid&&tokens>0&&tokens<=LIE_PREFILL_MAX_CHUNK;
    json_object_put(root);
    if(!valid){lie_http_error_response(c,400,"invalid_prefill_chunk");return;}
    lie_error error={0};
    lie_status rc=lie_core_set_prefill_chunk(view.worker,(uint32_t)tokens,&error);
    if(rc!=LIE_OK){
      lie_http_error_detail(c,rc==LIE_RESOURCE_LIMIT?409:rc==LIE_INVALID?400:503,
        rc==LIE_RESOURCE_LIMIT?"prefill_capacity_exceeded":"prefill_change_refused",error.message);
      return;
    }
  }
  lie_prefill_info info;lie_prefill_info_init(&info);
  if(lie_core_prefill_snapshot(view.worker,&info,NULL)!=LIE_OK){
    lie_http_error_response(c,503,"prefill_unavailable");return;
  }
  json_object *body=json_object_new_object();
  json_object_object_add(body,"prefill_chunk",json_object_new_uint64(info.chunk_tokens));
  json_object_object_add(body,"prefill_capacity",json_object_new_uint64(info.capacity_tokens));
  json_object_object_add(body,"revision",json_object_new_uint64(info.revision));
  json_object_object_add(body,"applies_to",json_object_new_string("new_requests"));
  char *text=lie_http_json_text(body);lie_http_respond(c,200,JSON_TYPE,text);free(text);
}
void lie_http_route_actuator(connection *c, char *query) {
  lie_actuator_view view = lie_http_actuator_view(c);
  server *s = view.owner;
  if (!strcmp(view.url,"/actuator/llm/prefill")) {
    if(query){lie_http_error_response(c,400,"unexpected_query");return;}
    prefill_control(c);return;
  }
  if (view.method != HTTP_GET) {
    lie_http_error_response(c, 405, "method_not_allowed");
    return;
  }
  char *body = NULL;
  if (!strncmp(view.url, "/actuator/metrics/", 18)) {
    lie_http_update_throughput(s,false);
    lie_tag filters[LIE_MAX_TAGS];
    size_t count;
    if (!lie_http_decode_component(view.url + 18) || !query_tags(query, filters, &count)) {
      lie_http_error_response(c, 400, "invalid_filter");
      return;
    }
    lie_metric_status st =
        lie_metrics_detail(view.metrics, view.url + 18, filters, count, &body);
    if (st != LIE_METRIC_OK) {
      lie_http_error_response(c,
                     st == LIE_METRIC_NOT_FOUND ? 404
                     : st == LIE_METRIC_INVALID ? 400
                                                : 500,
                     "metric_unavailable");
      return;
    }
  } else {
    if (query) {
      lie_http_error_response(c, 400, "unexpected_query");
      return;
    }
    if (!strcmp(view.url, "/actuator"))
      body = discovery();
    else if (!strcmp(view.url, "/actuator/metrics"))
      body = lie_metrics_names(view.metrics);
    else if (!strcmp(view.url, "/actuator/prometheus")) {
      lie_http_update_throughput(s,false);
      body = lie_metrics_prometheus(view.metrics);
      lie_http_respond(c, 200, PROM_TYPE, body);
      free(body);
      return;
    } else if (!strcmp(view.url, "/monitor")) {
      lie_http_respond(c, 200, "text/html; charset=utf-8", PAGE);
      return;
    } else if (!strcmp(view.url, "/actuator/health/liveness")) {
      lie_http_respond(c, 200, JSON_TYPE, "{\"status\":\"UP\"}");
      return;
    } else if (!strcmp(view.url, "/actuator/health") ||
               !strcmp(view.url, "/actuator/health/readiness")) {
      bool ready = lie_http_backend_ready(s);
      lie_http_respond(c, ready ? 200 : 503, JSON_TYPE,
              ready ? "{\"status\":\"UP\"}"
                    : "{\"status\":\"OUT_OF_SERVICE\"}");
      return;
    } else if (!strcmp(view.url, "/actuator/info")) {
      json_object *j = json_object_new_object();
      json_object_object_add(j, "application",
                             json_object_new_string("synapse-lie"));
      json_object_object_add(j, "version", json_object_new_string("0.1.0-dev"));
      json_object_object_add(j, "build_id",
                             json_object_new_string(LIE_BUILD_ID));
      json_object_object_add(j, "instance",
                             json_object_new_string(view.instance));
      json_object_object_add(j, "backend", lie_http_backend_json(s));
      json_object_object_add(j, "inference_verified",
                             json_object_new_boolean(false));
      body = lie_http_json_text(j);
    } else if (!strcmp(view.url, "/actuator/llm")) {
      body = lie_http_llm_json(s);
    } else if (!strcmp(view.url, "/actuator/llm/expert-stream")) {
      lie_core_expert_stream_info info;
      lie_core_expert_stream_info_init(&info);
      if (!view.worker || lie_core_expert_stream_snapshot(view.worker, &info, NULL) != LIE_OK) {
        lie_http_error_response(c, 503, "expert_stream_unavailable");
        return;
      }
      json_object *projected = lie_expert_stream_json(&info);
      if (!projected) {
        lie_http_error_response(c, 500, "expert_stream_invalid");
        return;
      }
      body = lie_http_json_text(projected);
    } else if (!strcmp(view.url, "/actuator/llm/kernel-plan")) {
      if(!view.worker){lie_http_error_response(c,503,"core_unavailable");return;}
      lie_kernel_plan_info plan;lie_kernel_plan_info_init(&plan);
      if(lie_core_kernel_plan_snapshot(view.worker,&plan,NULL)!=LIE_OK){
        lie_http_error_response(c,503,"kernel_plan_unavailable");return;
      }
      json_object *projected=lie_kernel_plan_json(&plan);
      if(!projected){lie_http_error_response(c,500,"kernel_plan_invalid");return;}
      body=lie_http_json_text(projected);
    } else {
      lie_http_error_response(c, 404, "not_found");
      return;
    }
  }
  lie_http_respond(c, 200, JSON_TYPE, body);
  free(body);
}
