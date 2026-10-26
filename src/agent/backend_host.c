/* SPDX-License-Identifier: MIT */
#include "backend_host.h"
#include "http_backend.h"
#include "control.h"
#include "context.h"
#include "discovery.h"
#include "lie/rope.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#if LIE_AGENT_NATIVE
#include "native_backend.h"
#include "lie/prefill.h"
#endif

struct la_backend_host {
  lie_agent_backend_ops ops;
  uint64_t operation_counter;
  int lease;
  bool stopping, synthetic;
  char error[LA_ERROR_BYTES];
#if LIE_AGENT_NATIVE
  lie_core *core;
#endif
};

const char *la_backend_build(void) {
  return LIE_AGENT_NATIVE ? "native" : "http";
}

bool la_backend_is_native(const la_run_options *o) {
  (void)o;
  return LIE_AGENT_NATIVE != 0;
}

int la_backend_match(const char *backend, la_error *e) {
  if (!backend || strcmp(backend, la_backend_build())) {
    la_fail(e, "Session backend does not match this build; use the matching NATIVE or REMOTE binary");
    return -1;
  }
  return 0;
}

int la_backend_validate(const la_run_options *o, la_error *e) {
  if (o && o->backend_type && la_backend_match(o->backend_type, e)) return -1;
  if (!o ||
      !o->model || !*o->model || strlen(o->model) > 256 || !o->max_turns || o->max_turns > 128 ||
      !o->max_tokens || o->max_tokens > 65536 || la_context_limit(o) < 128 ||
      la_context_limit(o) > LIE_CONTEXT_LIMIT || o->max_tokens > la_context_limit(o) ||
      la_context_run_budget(o) > UINT64_C(16777216)) {
    la_fail(e, "Invalid backend, model or generation limits"); return -1;
  }
#if !LIE_AGENT_NATIVE
  if (o->model_path) { la_fail(e, "--model-path requires a NATIVE build"); return -1; }
  if (o->discovery && la_discovery_choice_match(o->discovery, o->endpoint, o->model, o->api_key_env, e)) return -1;
  lie_agent_backend_ops check;
  if (la_http_backend(&check, o->endpoint, NULL, e)) return -1;
  return check.close(check.context);
#else
  if (o->endpoint || o->discovery) { la_fail(e, "HTTP inference requires a REMOTE build"); return -1; }
  if (!strcmp(lie_backend_name(), "unavailable")) {
    la_fail(e, "Native inference is unavailable: this binary has no linked model provider"); return -1;
  }
  bool synthetic = lie_backend_is_synthetic() != 0;
  struct stat st;
  if (!o->model_path || !*o->model_path || strlen(o->model_path) >= LA_PATH_LIMIT ||
      (!synthetic && (o->model_path[0] != '/' || stat(o->model_path, &st) || !S_ISREG(st.st_mode)))) {
    la_fail(e, "Native inference requires an absolute regular --model-path"); return -1;
  }
  lie_core_options options; lie_core_options_init(&options);
  options.model_path = o->model_path; options.context = o->context_tokens;
  options.chunk = o->prefill_chunk; options.max_active = 1;
  if (lie_core_options_check(&options, NULL, false) != LIE_CORE_OPTIONS_OK ||
      o->max_tokens > o->context_tokens) {
    la_fail(e, "Invalid native context, chunk or output budget"); return -1;
  }
  return 0;
#endif
}

int la_host_open(la_backend_host **out, const char *root, la_run_options *o, la_error *e) {
  if (!out) { la_fail(e, "Missing native host output"); return -1; }
  *out = NULL;
  if (!la_backend_is_native(o) || la_backend_validate(o, e)) return -1;
#if LIE_AGENT_NATIVE
  la_backend_host *h = calloc(1, sizeof(*h));
  if (!h) { la_fail(e, "Cannot allocate native host"); return -1; }
  h->lease = -1; h->synthetic = lie_backend_is_synthetic() != 0;
  char path[108];
  if (la_control_path(root, "00000000000000000000000000000000", path, e)) { free(h); return -1; }
  char *slash = strrchr(path, '/'), *suffix = strrchr(path, '-');
  if (h->synthetic) strcpy(suffix, "-native-fixture.lock");
  else strcpy(slash+1, "native-device.lock");
  h->lease = la_private_file(path, e);
  if (h->lease < 0) { free(h); return -1; }
  if (flock(h->lease, LOCK_EX | LOCK_NB)) {
    close(h->lease); free(h);
    la_fail(e, "Native device is already owned by another lie-agent session"); return -1;
  }
  lie_core_options options; lie_core_options_init(&options);
  options.model_path = o->model_path; options.context = o->context_tokens;
  options.chunk = o->prefill_chunk; options.max_active = 1;
  h->core = lie_core_create(&options);
  if (!h->core) { close(h->lease); free(h); la_fail(e, "Cannot start native owner"); return -1; }
  *out = h;
  if (la_native_backend(&h->ops, h->core, o->model, e)) {
    snprintf(h->error, sizeof(h->error), "%s", e->text); return -1;
  }
  o->backend = &h->ops; o->operation_counter = &h->operation_counter;
  o->backend_name = h->synthetic ? "native-fixture" : "native";
  o->native_inference = !h->synthetic;
  return 0;
#else
  (void)root;
  return -1;
#endif
}

json_object *la_host_status(la_backend_host *h) {
  if (!h) return NULL;
  json_object *o = json_object_new_object();
  if (!o) return NULL;
  json_object_object_add(o, "synthetic", json_object_new_boolean(h->synthetic));
  json_object_object_add(o, "lease_held", json_object_new_boolean(h->lease >= 0));
  json_object_object_add(o, "operations", json_object_new_uint64(h->operation_counter));
#if LIE_AGENT_NATIVE
  lie_core_info info = {.state = LIE_STOPPED};
  lie_core_retirement_info retirement; lie_core_retirement_info_init(&retirement);
  if (h->core) {
    lie_core_snapshot(h->core, &info);
    lie_error ignored = {0}; (void)lie_core_retirement_snapshot(h->core, &retirement, &ignored);
  }
  static const char *states[] = {"loading", "ready", "failed", "stopping", "stopped"};
  json_object_object_add(o, "state", json_object_new_string(states[info.state]));
  json_object_object_add(o, "retirement_blocked", json_object_new_boolean(retirement.blocked));
  json_object_object_add(o, "retained_sequences", json_object_new_int64(retirement.retained_sequences));
  json_object_object_add(o, "model_retained", json_object_new_boolean(retirement.model_retained));
  json_object_object_add(o, "model_retired", json_object_new_boolean(!h->core));
  if (h->error[0] || info.error[0]) json_object_object_add(o, "error", json_object_new_string(h->error[0] ? h->error : info.error));
#endif
  return o;
}

int la_host_shutdown(la_backend_host *h, bool retry, la_error *e) {
  if (!h) return 0;
#if LIE_AGENT_NATIVE
  if (h->ops.context) {
    if (h->ops.close(h->ops.context)) {
      la_fail(e, "Native adapter still owns an operation or borrowed event"); return 1;
    }
    h->ops = (lie_agent_backend_ops){0};
  }
  if (h->core) {
    if (!h->stopping) { lie_core_stop(h->core); h->stopping = true; }
    lie_core_retirement_info retirement; lie_core_retirement_info_init(&retirement);
    lie_error error = {0};
    if (lie_core_retirement_snapshot(h->core, &retirement, &error) != LIE_OK) {
      la_fail(e, "Cannot inspect native retirement"); return 1;
    }
    if (retirement.blocked) {
      lie_core_info info; lie_core_snapshot(h->core, &info);
      snprintf(h->error, sizeof(h->error), "%s", info.error);
      la_fail(e, "Native retirement blocked: %s; repeat stop to retry explicitly", h->error);
      if (!retry) return 2;
      if (lie_core_retirement_retry(h->core, &error) != LIE_OK) return 2;
      return 1;
    }
    lie_core_info info; lie_core_snapshot(h->core, &info);
    if (info.state != LIE_STOPPED) return 1;
    if (info.error[0]) snprintf(h->error, sizeof(h->error), "%s", info.error);
    lie_core_destroy(h->core); h->core = NULL;
  }
#else
  (void)retry;
#endif
  if (h->lease >= 0) { close(h->lease); h->lease = -1; }
  if (h->error[0]) { la_fail(e, "%s", h->error); return -1; }
  return 0;
}

int la_host_destroy(la_backend_host *h) {
  if (!h) return 0;
#if LIE_AGENT_NATIVE
  if (h->core) return 1;
#endif
  if (h->ops.context || h->lease >= 0) return 1;
  free(h); return 0;
}
