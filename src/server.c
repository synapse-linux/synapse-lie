/* SPDX-License-Identifier: MIT */
#include "lie/choices.h"
#include "lie/metrics.h"
#include "lie/model_config.h"
#include "lie/records.h"
#include "lie/responses.h"
#include "lie/state.h"
#include "lie/sampling_trace.h"
#include "lie/sampling_initial_anchors.h"
#include "lie/tools.h"
#include "lie/wire.h"
#include "lie/worker.h"
#include "http/server_internal.h"
#include "http/connection_transport.h"
#include "http/stored_transport.h"
#include "http/event_delivery.h"
#include "http/debug_witness.h"
#include "http/http_transport.h"
#include "http/openai_wire.h"
#include "http/openai_route_api.h"
#include "http/request_transport.h"
#include "http/response.h"
#include "http/server_options.h"
#include "http/stored_lifecycle.h"
#include "http/actuator_api.h"
#include "http/telemetry.h"
#include "mdns_publisher.h"
#include <json-c/json.h>
#include <fcntl.h>
#include <llhttp.h>
#include <poll.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <uv.h>

lie_http_telemetry_view lie_http_server_telemetry_view(server *s) {
  return (lie_http_telemetry_view){.metrics=s->metrics, .telemetry=&s->telemetry,
                                   .worker=s->worker, .model_id=s->model_id,
                                   .started=s->started, .max_active=s->max_active,
                                   .stopping=s->stopping};
}
static void tick(uv_timer_t *timer) {
  server *s = timer->data;
  uint64_t now_ns = lie_monotonic_ns();
  lie_http_telemetry_tick(s, now_ns);
  lie_http_transport_expire(s, now_ns);
  for (connection *c = s->connections; c; c = c->next)
    if (c->request.replay)
      lie_http_pump_replay(c);
  lie_http_stored_tick(s, now_ns);
}
static bool retirement_blocked(server *s) {
  lie_core_retirement_info info;lie_core_retirement_info_init(&info);
  return lie_core_retirement_snapshot(s->worker,&info,NULL)==LIE_OK && info.blocked;
}
static void worker_event(uv_poll_t *poll, int status, int events) {
  (void)events;
  server *s = poll->data;
  if (status < 0)
    abort();
  lie_worker_drain(s->worker);
  for (connection *c = s->connections; c; c = c->next)
    if (c->request.job || c->request.await_cancel || c->request.replay)
      lie_http_pump_job(c);
  lie_worker_info info;
  lie_worker_snapshot(s->worker, &info);
  lie_http_telemetry_worker_event(s, &info);
  if (s->stopping && (info.state == LIE_STOPPED ||
      (info.state == LIE_FAILED && retirement_blocked(s))) &&
      !uv_is_closing((uv_handle_t *)poll)) {
    uv_poll_stop(poll);
    uv_close((uv_handle_t *)poll, NULL);
  }
}
static void close_handle(uv_handle_t *handle, void *data) {
  server *s = data;
  if (s && s->worker_poll_initialized &&
      handle == (uv_handle_t *)&s->worker_poll)
    return;
  if (s && lie_http_stored_owns_handle(s, handle))
    return;
  if (!uv_is_closing(handle))
    uv_close(handle, NULL);
}
static bool default_mdns_instance(char *out, size_t capacity) {
  char hostname[256] = {0};
  if (capacity < 64 || gethostname(hostname, sizeof(hostname) - 1) ||
      !hostname[0])
    return false;
  static const char prefix[] = "LIE-API-";
  size_t used = sizeof(prefix) - 1;
  memcpy(out, prefix, used);
  for (const unsigned char *p = (const unsigned char *)hostname;
       *p && used < 63; ++p) {
    bool valid = (*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z') ||
                 (*p >= '0' && *p <= '9') || *p == '-';
    out[used++] = valid ? (char)*p : '-';
  }
  out[used] = 0;
  return true;
}
static void shutdown_server(uv_signal_t *signal, int number) {
  (void)number;
  server *s = signal->data;
  if (s->stopping)
    return;
  s->stopping = true;
  lie_mdns_publisher_stop(&s->mdns);
  if (s->worker)
    lie_worker_stop(s->worker);
  for (connection *c = s->connections; c; c = c->next)
    lie_http_close_connection(c);
  lie_http_stored_shutdown(s);
  uv_walk(&s->loop, close_handle, s);
}
/* Capture context outlives every callback. Retained owner failures keep both
 * owner and writer alive until process exit; no false terminal trace is made. */
static int retire_worker(server *s,lie_sampling_trace **trace,
                         lie_sampling_initial_anchors **anchors,bool selected) {
  int failed=0;
  lie_core_sampling_info sampling={.abi_version=LIE_CORE_SAMPLING_OBSERVER_ABI,
                                 .struct_bytes=sizeof(sampling)};
  if(s->worker) {
    lie_worker_info info;lie_worker_snapshot(s->worker,&info);
    if(info.error[0]){fprintf(stderr,"Worker failed: %s\n",info.error);failed=1;}
    if(info.state!=LIE_STOPPED)return 1;
    if((*trace||*anchors) && lie_core_sampling_observer_snapshot(s->worker,&sampling,NULL)!=LIE_OK) {
      sampling.capture_failed=1;failed=1;
    }
    lie_worker_destroy(s->worker);s->worker=NULL;
  }
  /* The wrapper forwards into trace: join the owner, close the wrapper first,
   * then release its downstream context. Never manufacture source success. */
  if(*anchors) {
    lie_sampling_initial_anchor_info out;lie_sampling_initial_anchor_info_init(&out);
    lie_status rc=lie_sampling_initial_anchors_close(anchors,&sampling,&out,NULL);
    fprintf(stderr,"Initial sampling anchors: anchors=%llu jobs=%llu source_complete=%s final_io=%s status=%d\n",
        (unsigned long long)out.anchors,(unsigned long long)out.jobs,
        out.source_coverage?"yes":"no",rc==LIE_OK?"ok":"failed",(int)rc);
    if(rc!=LIE_OK || !out.source_coverage)failed=1;
  }
  if(*trace) {
    lie_sampling_trace_info out;lie_sampling_trace_info_init(&out);
    bool selection_complete=false;
    lie_status rc=selected?
        lie_sampling_trace_close_selected(trace,&sampling,&out,&selection_complete,NULL):
        lie_sampling_trace_close(trace,&sampling,&out,NULL);
    fprintf(stderr,"Sampling trace: events=%llu decisions=%llu complete=%s final_io=%s\n",
        (unsigned long long)out.events_written,(unsigned long long)out.decisions_written,
        out.complete?"yes":"no",rc==LIE_OK?"ok":"failed");
    if(selected)fprintf(stderr,
        "Sampling selection: complete=%s full_inference_coverage=no\n",
        selection_complete?"yes":"no");
    if(rc!=LIE_OK || (selected?!selection_complete:!out.complete))failed=1;
  }
  return failed;
}
int main(int argc, char **argv) {
  lie_http_server_options parsed;
  int cli_result = lie_http_server_options_parse(argc, argv, &parsed);
  if (cli_result >= 0)
    return cli_result;
  if (parsed.advertise_api) {
    lie_mdns_support support = lie_mdns_publisher_check();
    if (support != LIE_MDNS_AVAILABLE) {
      fputs(support == LIE_MDNS_DISABLED ?
            "API mDNS publication is not configured in this build\n" :
            "libsynapse-mdns API major mismatch; refusing publication\n", stderr);
      return 2;
    }
  }
  const char *host = parsed.host, *management_host = parsed.management_host;
  const char *model_id = parsed.model_id;
  int port = parsed.port, management_port = parsed.management_port;
  int timeout_ms = parsed.timeout_ms;
  bool debug_timings = parsed.debug_timings;
  bool diagnostics = parsed.diagnostics;
  bool debug_pipeline = parsed.debug_pipeline;
  bool debug_loops = parsed.debug_loops;
  bool debug_completions = parsed.debug_completions;
  lie_loop_options loop_options = parsed.loop_options;
  lie_worker_options options = parsed.options;
  lie_generation_policy generation_policy = parsed.generation_policy;
  lie_prefill_options prefill = parsed.prefill;
  lie_steering_model_options steering = parsed.steering;
  lie_records_options record_options = parsed.record_options;
  server s = {0};
  lie_sampling_trace *sampling_trace=NULL;
  lie_sampling_initial_anchors *sampling_anchors=NULL;
  s.debug_request_fd = -1;
  s.records = lie_records_create(&record_options);
  if (!s.records)
    return 1;
  if (parsed.debug_request_dir) {
    s.debug_request_fd = open(parsed.debug_request_dir,
        O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    struct stat st;
    if (s.debug_request_fd < 0 || fstat(s.debug_request_fd, &st) ||
        !S_ISDIR(st.st_mode) || st.st_uid != geteuid() || (st.st_mode & 077)) {
      fputs("Debug request directory must exist, be owner-only, and belong to the server user\n",
            stderr);
      if (s.debug_request_fd >= 0)
        close(s.debug_request_fd);
      lie_records_destroy(s.records);
      return 2;
    }
  }
  s.started = lie_monotonic_ns();
  s.model_id = model_id;
  s.max_active = options.max_active;
  lie_http_telemetry_configure(&s, debug_timings, debug_pipeline,
                               debug_loops, debug_completions, diagnostics);
  s.inference_timeout_ns = (uint64_t)timeout_ms * 1000000;
  snprintf(s.instance, sizeof(s.instance), "%ld-%llu", (long)getpid(),
           (unsigned long long)s.started);
  s.metrics = lie_metrics_create(NULL, NULL);
  if (!s.metrics || !lie_http_init_metrics(&s) || uv_loop_init(&s.loop)) {
    lie_records_destroy(s.records);
    lie_metrics_destroy(s.metrics);
    if (s.debug_request_fd >= 0)
      close(s.debug_request_fd);
    return 1;
  }
  lie_http_transport_init(&s);
  int rc = lie_http_transport_listen(&s, host, port, false);
  if (!rc)
    rc = lie_http_transport_listen(&s, management_host, management_port,
                        true);
  bool mdns_start_failed = false;
  if (!rc && parsed.advertise_api) {
    char default_instance[64];
    const char *instance = parsed.service_instance;
    if (!instance) {
      if (!default_mdns_instance(default_instance, sizeof(default_instance)))
        mdns_start_failed = true;
      else
        instance = default_instance;
    }
    if (!mdns_start_failed &&
        lie_mdns_publisher_start(&s.mdns, &s.loop, (uint16_t)port, instance))
      mdns_start_failed = true;
    if (mdns_start_failed) rc = UV_EINVAL;
  }
  if (rc) {
    if (mdns_start_failed)
      fputs("API mDNS publisher startup failed; no fallback was selected\n", stderr);
    else
      fprintf(stderr, "Listener startup failed: %s\n", uv_strerror(rc));
    lie_mdns_publisher_stop(&s.mdns);
    uv_walk(&s.loop, close_handle, NULL);
    uv_run(&s.loop, UV_RUN_DEFAULT);
    uv_loop_close(&s.loop);
    lie_records_destroy(s.records);
    lie_metrics_destroy(s.metrics);
    if (s.debug_request_fd >= 0)
      close(s.debug_request_fd);
    return 1;
  }
  uv_timer_init(&s.loop, &s.timer);
  s.timer.data = &s;
  uv_timer_start(&s.timer, tick, 0, 250);
  uv_signal_init(&s.loop, &s.interrupt);
  s.interrupt.data = &s;
  uv_signal_start(&s.interrupt, shutdown_server, SIGINT);
  uv_signal_init(&s.loop, &s.terminate);
  s.terminate.data = &s;
  uv_signal_start(&s.terminate, shutdown_server, SIGTERM);
  if (options.model_path) {
    lie_status sampling_status=LIE_OK;
    lie_core_sampling_observer capture={0};
    if(parsed.debug_sampling_dir) {
      int dir=open(parsed.debug_sampling_dir,O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);
      if (parsed.sampling_anchors != LIE_SAMPLING_ANCHORS_ONLY) {
        sampling_status=parsed.sampling_token_count?
            lie_sampling_trace_open_selectedat(dir,&parsed.sampling_trace,
                parsed.sampling_tokens,parsed.sampling_token_count,&sampling_trace,NULL):
            lie_sampling_trace_openat(dir,&parsed.sampling_trace,&sampling_trace,NULL);
        if(sampling_status==LIE_OK)
          sampling_status=lie_sampling_trace_observer(sampling_trace,&capture,NULL);
      }
      if(sampling_status==LIE_OK && parsed.sampling_anchors != LIE_SAMPLING_ANCHORS_OFF) {
        lie_sampling_initial_anchor_options anchor_options;
        lie_sampling_initial_anchor_options_init(&anchor_options);
        sampling_status=lie_sampling_initial_anchors_openat(dir,&anchor_options,
            sampling_trace ? &capture : NULL,&sampling_anchors,NULL);
        if(sampling_status==LIE_OK)
          sampling_status=lie_sampling_initial_anchors_observer(sampling_anchors,&capture,NULL);
      }
      if(dir>=0 && close(dir))sampling_status=LIE_BACKEND_FAILED;
      if(sampling_status!=LIE_OK)fputs("Sampling trace startup failed\n",stderr);
    }
    s.steering_enabled=steering.file!=NULL;
    if(sampling_status==LIE_OK)
      s.worker = lie_core_create_prefill(&options,&prefill,steering.file?&steering:NULL);
    if (s.worker && lie_core_set_schedule_mode(s.worker, parsed.schedule_mode, NULL) != LIE_OK)
      lie_worker_stop(s.worker);
    if(s.worker && capture.observe) {
      sampling_status = parsed.sampling_anchors == LIE_SAMPLING_ANCHORS_ONLY
          ? lie_core_sampling_observer_configure_initial(s.worker,&capture,NULL)
          : lie_core_sampling_observer_configure(s.worker,&capture,NULL);
      if(sampling_status!=LIE_OK)lie_worker_stop(s.worker);
    }
    if(s.worker&&lie_core_set_loop_policy(s.worker,&loop_options,NULL)!=LIE_OK)lie_worker_stop(s.worker);
    if(s.worker&&diagnostics&&lie_core_diagnostics_enable(s.worker,true,NULL)!=LIE_OK)
      lie_worker_stop(s.worker);
    if (s.worker && lie_core_set_generation_policy(s.worker, &generation_policy,
                                                   NULL) != LIE_OK) {
      lie_worker_stop(s.worker);
    }
    rc = sampling_status!=LIE_OK ? UV_EINVAL : s.worker
             ? uv_poll_init(&s.loop, &s.worker_poll, lie_worker_fd(s.worker))
             : UV_ENOMEM;
    if (!rc) {
      s.worker_poll_initialized = true;
      s.worker_poll.data = &s;
      rc = uv_poll_start(&s.worker_poll, UV_READABLE, worker_event);
    }
    if (rc) {
      fprintf(stderr, "Worker startup failed: %s\n", uv_strerror(rc));
      lie_mdns_publisher_stop(&s.mdns);
      if (s.worker)
        lie_worker_stop(s.worker);
      uv_walk(&s.loop, close_handle, NULL);
      uv_run(&s.loop, UV_RUN_DEFAULT);
      if (s.worker) {
        for (;;) {
          lie_worker_info info;
          lie_worker_snapshot(s.worker, &info);
          if (info.state == LIE_STOPPED ||
              (info.state == LIE_FAILED && retirement_blocked(&s)))
            break;
          struct pollfd fd = {lie_worker_fd(s.worker), POLLIN, 0};
          (void)poll(&fd, 1, -1);
          lie_worker_drain(s.worker);
        }
      }
      (void)retire_worker(&s,&sampling_trace,&sampling_anchors,parsed.sampling_token_count!=0);
      uv_loop_close(&s.loop);
      lie_records_destroy(s.records);
      lie_metrics_destroy(s.metrics);
      if (s.debug_request_fd >= 0)
        close(s.debug_request_fd);
      return 1;
    }
  }
  printf("API http://%s%s%s:%d management http://%s%s%s:%d backend=%s\n",
         strchr(host, ':') ? "[" : "", host, strchr(host, ':') ? "]" : "", port,
         strchr(management_host, ':') ? "[" : "", management_host,
         strchr(management_host, ':') ? "]" : "", management_port,
         s.worker ? lie_backend_name() : "unavailable");
  fflush(stdout);
  uv_run(&s.loop, UV_RUN_DEFAULT);
  lie_mdns_publisher_stop(&s.mdns);
  uv_run(&s.loop, UV_RUN_DEFAULT);
  rc = uv_loop_close(&s.loop);
  lie_records_destroy(s.records);
  if(retire_worker(&s,&sampling_trace,&sampling_anchors,parsed.sampling_token_count!=0))rc=-1;
  lie_metrics_destroy(s.metrics);
  if(s.debug_request_fd>=0)close(s.debug_request_fd);
  return rc ? 1 : 0;
}
