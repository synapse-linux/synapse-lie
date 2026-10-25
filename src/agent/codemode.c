/* SPDX-License-Identifier: MIT */
#include "codemode.h"
#include "schema.h"
#include <errno.h>
#include <fcntl.h>
#include <openssl/evp.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

struct la_codemode {
  la_runner *runner;
  bool ready, root_only;
  unsigned timeout;
  char profile[LA_PATH_LIMIT], host[LA_PATH_LIMIT], pins[LA_PATH_LIMIT], manifest[LA_PATH_LIMIT];
  char hashes[4][65], generation[65];
};
static json_object *get(json_object *o, const char *key) { json_object *v = NULL; json_object_object_get_ex(o, key, &v); return v; }
static bool exact(json_object *o, const char *const *keys, size_t n) {
  if (!json_object_is_type(o, json_type_object) || json_object_object_length(o) != (int)n) return false;
  for (size_t i = 0; i < n; ++i) { json_object *v = NULL; if (!json_object_object_get_ex(o, keys[i], &v)) return false; }
  return true;
}
static bool sha(const void *data, size_t n, char out[65], la_error *e) {
  unsigned char bytes[32]; unsigned count;
  if (!EVP_Digest(data, n, bytes, &count, EVP_sha256(), NULL) || count != 32) { la_fail(e, "Cannot hash codemode contract"); return false; }
  for (unsigned i = 0; i < 32; ++i) snprintf(out+2*i, 3, "%02x", bytes[i]);
  return true;
}
static json_object *file(const char *path, size_t limit, char hash[65], bool json, la_error *e) {
  char canonical[LA_PATH_LIMIT];
  if (!path || path[0] != '/' || strlen(path) >= LA_PATH_LIMIT || !realpath(path, canonical) || strcmp(path, canonical)) {
    la_fail(e, "Use a canonical absolute codemode file path"); return NULL;
  }
  int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK); struct stat st;
  if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 0 || (uint64_t)st.st_size > limit) {
    if (fd >= 0) close(fd);
    la_fail(e, "Codemode file must be bounded and regular"); return NULL;
  }
  char *bytes = malloc(limit+1); size_t used = 0; bool valid = bytes != NULL;
  while (valid && used <= limit) {
    ssize_t n = read(fd, bytes+used, limit+1-used);
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) { valid = false; break; }
    if (!n) break;
    used += (size_t)n;
  }
  close(fd);
  json_object *value = NULL;
  if (valid && used <= limit && sha(bytes, used, hash, e)) value = json ? la_json(bytes, used, e) : json_object_new_boolean(true);
  free(bytes);
  if (!value && !*e->text) la_fail(e, "Cannot read codemode contract");
  return value;
}
static bool current(la_codemode *c, la_error *e) {
  if (!c || !c->ready) { la_fail(e, "Codemode owner is unavailable; start another invocation explicitly"); return false; }
  const char *paths[] = {c->profile,c->host,c->pins,c->manifest};
  for (unsigned i = 0; i < 4; ++i) {
    char hash[65]; json_object *value = file(paths[i], i == 1 ? 1048576 : 65536, hash, false, e);
    bool valid = value && !strcmp(hash, c->hashes[i]); json_object_put(value);
    if (!valid) { c->ready = false; la_fail(e, "Codemode contract changed; reopen explicitly before proposing more work"); return false; }
  }
  return true;
}
bool la_codemode_ready(const la_codemode *c) { return !c || c->ready; }
bool la_codemode_root_only(const la_codemode *c) { return c && c->root_only; }
unsigned la_codemode_timeout(const la_codemode *c) { return c ? c->timeout : 65000; }
int la_codemode_open(la_codemode **out, const char *path, const char *workspace,
                       int guard_fd, la_tick tick, void *context, la_error *e) {
  if (!out || *out || !workspace || workspace[0] != '/') { la_fail(e, "Invalid codemode owner admission"); return -1; }
  if (!path) return 0;
  la_codemode *c = calloc(1,sizeof(*c)); if (!c) { la_fail(e, "Cannot allocate codemode owner"); return -1; }
  *out = c;
  json_object *profile = file(path,65536,c->hashes[0],true,e);
  if (!json_object_is_type(profile,json_type_object)) goto bad;
  const char *const keys[] = {"schema","node","host","runtime_manifest","timeout_ms","root_tools"};
  json_object *root_tools = NULL;
  bool selected_roots = json_object_is_type(profile,json_type_object) &&
                        json_object_object_get_ex(profile,"root_tools",&root_tools);
  const char *roots = la_string(profile,"root_tools");
  const char *node = la_string(profile,"node"), *host = la_string(profile,"host"), *manifest = la_string(profile,"runtime_manifest");
  if (!exact(profile,keys,selected_roots ? 6 : 5) ||
      (selected_roots && (!roots || json_object_get_string_len(root_tools) != (int)strlen(roots) ||
                         (strcmp(roots,"all") && strcmp(roots,"codemode")))) ||
      !json_object_is_type(get(profile,"schema"),json_type_int) || json_object_get_int64(get(profile,"schema")) != 1 ||
      !node || node[0] != '/' || strlen(node) >= LA_PATH_LIMIT || !host || strlen(host) >= LA_PATH_LIMIT || !manifest || strlen(manifest) >= LA_PATH_LIMIT ||
      !json_object_is_type(get(profile,"timeout_ms"),json_type_int) || json_object_get_int64(get(profile,"timeout_ms")) < 1000 ||
      json_object_get_int64(get(profile,"timeout_ms")) > 65000) goto bad;
  strcpy(c->profile,path); strcpy(c->host,host); strcpy(c->manifest,manifest);
  c->root_only = roots && !strcmp(roots,"codemode");
  strcpy(c->pins,host); char *slash = strrchr(c->pins,'/');
  if (!slash) goto bad;
  *slash = 0; char directory[LA_PATH_LIMIT]; strcpy(directory,c->pins);
  if (la_join(c->pins,directory,"runtime.json",e)) goto bad;
  c->timeout = (unsigned)json_object_get_int(get(profile,"timeout_ms"));
  json_object *host_file = file(host,1048576,c->hashes[1],false,e), *pins = file(c->pins,65536,c->hashes[2],true,e),
    *runtime = file(manifest,65536,c->hashes[3],true,e);
  bool valid = host_file && pins && runtime && la_string(pins,"node") && !strcmp(la_string(pins,"node"),"22.23.0");
  json_object_put(host_file); json_object_put(pins); json_object_put(runtime);
  if (!valid || !sha(c->hashes,sizeof(c->hashes),c->generation,e)) goto bad;
  const char *argv[] = {node,host,path,NULL};
  if (la_runner_spawn_guarded(&c->runner,argv,workspace,guard_fd,e)) goto bad;
  json_object *empty = json_object_new_object();
  json_object *hello = la_runner_call(c->runner,"hello",empty,c->timeout,tick,context,NULL,NULL,e); json_object_put(empty);
  valid = hello && json_object_is_type(get(hello,"schema"),json_type_int) && json_object_get_int64(get(hello,"schema")) == 1 &&
    la_string(hello,"engine") && !strcmp(la_string(hello,"engine"),"pi-codemode") &&
    la_string(hello,"version") && !strcmp(la_string(hello,"version"),"1.4.0") && la_string(hello,"quickjs") && !strcmp(la_string(hello,"quickjs"),"3.6.2") &&
    la_string(hello,"node") && !strcmp(la_string(hello,"node"),"22.23.0");
  const char *fields[] = {"profile_sha256","host_sha256","runtime_pins_sha256","runtime_manifest_sha256"};
  for (unsigned i = 0; valid && i < 4; ++i) valid = la_string(hello,fields[i]) && !strcmp(la_string(hello,fields[i]),c->hashes[i]);
  const char *limits[] = {"heap_bytes","timeout_ms","calls","output_bytes","code_bytes","tools"};
  const int64_t expected[] = {33554432,60000,64,65536,32768,1024};
  for (unsigned i = 0; valid && i < 6; ++i) {
    json_object *limit = get(get(hello,"limits"),limits[i]);
    valid = json_object_is_type(limit,json_type_int) && json_object_get_int64(limit) == expected[i];
  }
  json_object_put(hello);
  if (!valid) goto bad;
  c->ready = true; json_object_put(profile); return 0;
bad:
  json_object_put(profile);
  if (!*e->text) la_fail(e,"Invalid codemode profile or runtime handshake");
  return -1;
}
json_object *la_codemode_identity(la_codemode *c, la_error *e) {
  if (!current(c,e)) return NULL;
  json_object *o = json_object_new_object();
  json_object_object_add(o,"origin",json_object_new_string("codemode"));
  json_object_object_add(o,"name",json_object_new_string("codemode"));
  json_object_object_add(o,"runtime",json_object_new_string("pi-codemode@1.4.0/quickjs-wasi@3.6.2"));
  json_object_object_add(o,"contract_sha256",json_object_new_string(c->generation));
  return o;
}
int la_codemode_validate(la_codemode *c, json_object *args, la_error *e) {
  const char *const keys[] = {"code"}; const char *code = la_string(args,"code");
  if (!current(c,e)) return -1;
  if (la_runner_busy(c->runner)) { la_fail(e,"Codemode already owns the session worker slot"); return -1; }
  if (!exact(args,keys,1) || !code || strlen(code) > 32768) { la_fail(e,"Codemode requires code of at most 32 KiB"); return -1; }
  return 0;
}
json_object *la_codemode_catalog(la_codemode *c, la_error *e) {
  json_object *a = json_object_new_array(); if (!c) return a;
  if (!current(c,e)) { json_object_put(a); return NULL; }
  json_object *item = json_object_new_object(), *fn = json_object_new_object();
  static const char schema_json[] = "{\"type\":\"object\",\"properties\":{\"code\":{\"type\":\"string\",\"maxLength\":32768}},\"required\":[\"code\"],\"additionalProperties\":false}";
  json_object *schema = la_json(schema_json,sizeof(schema_json)-1,e);
  if (!schema) { json_object_put(fn); json_object_put(item); json_object_put(a); return NULL; }
  json_object_object_add(fn,"name",json_object_new_string("codemode"));
  json_object_object_add(fn,"description",json_object_new_string(
    "Run bounded JavaScript in QuickJS. Use await tools.NAME({arguments}), ALL_TOOLS, text(value), and return. "
    "Nested reads return only when the program executes: never guess file contents when writing the program. "
    "For a content-dependent edit, return the read result first or derive the edit from its actual content in JavaScript. "
    "Before apply_patch, check that old_text occurs exactly once in that content; otherwise return the read result without patching. "
    "Every nested call requires the same C authorization. No Node APIs. Do not retry uncertain effects."));
  json_object_object_add(fn,"parameters",schema); json_object_object_add(item,"type",json_object_new_string("function"));
  json_object_object_add(item,"function",fn); json_object_array_add(a,item); return a;
}
static json_object *failure(const char *message, bool unknown) {
  json_object *o = json_object_new_object();
  json_object_object_add(o,"source",json_object_new_string("codemode"));
  json_object_object_add(o,"error",json_object_new_string(message));
  json_object_object_add(o,"outcome_unknown",json_object_new_boolean(unknown));
  json_object_object_add(o,"execution_replayed",json_object_new_boolean(false)); return o;
}
static int retirement_event(la_store *store, const la_runner_retirement *r, la_error *e) {
  if (!store) return 0;
  json_object *o = json_object_new_object();
  json_object_object_add(o,"pid",json_object_new_int(r->pid));
  json_object_object_add(o,"exit_code",json_object_new_int(r->exit_code));
  json_object_object_add(o,"exited",json_object_new_boolean(r->exited));
  json_object_object_add(o,"cleanup_completed",json_object_new_boolean(r->cleanup_completed));
  json_object_object_add(o,"term_sent",json_object_new_boolean(r->term_sent));
  json_object_object_add(o,"kill_sent",json_object_new_boolean(r->kill_sent));
  int rc = la_store_event(store,"codemode.retirement",NULL,o,e); json_object_put(o); return rc;
}
json_object *la_codemode_execute(la_codemode *c, const la_tool_context *context, json_object *args,
                                  json_object *catalog, la_error *e) {
  if (la_codemode_validate(c,args,e) || !context->sdk_dispatch) return failure(*e->text ? e->text : "Codemode needs a managed C scope",false);
  int64_t remaining = context->deadline_ms ? context->deadline_ms-la_monotonic_ms() : c->timeout;
  if (remaining < 600) return failure("Codemode deadline leaves no worker-retirement budget",false);
  unsigned timeout = remaining < c->timeout ? (unsigned)remaining : c->timeout;
  json_object *tools = json_object_new_array();
  for (size_t i = 0; i < json_object_array_length(catalog); ++i) {
    json_object *fn = get(json_object_array_get_idx(catalog,i),"function");
    const char *name = la_string(fn,"name"); if (name && !strcmp(name,"codemode")) continue;
    if (!name || json_object_array_length(tools) >= 1024) { json_object_put(tools); return failure("Codemode tool projection exceeds its bound",false); }
    json_object *tool = json_object_new_object();
    json_object_object_add(tool,"name",json_object_new_string(name));
    const char *description = la_string(fn,"description"); size_t n = description ? strlen(description) : 0;
    if (n > 64) { n = 64; while (n && ((unsigned char)description[n] & 0xc0) == 0x80) --n; }
    json_object_object_add(tool,"description",json_object_new_string_len(description ? description : "",(int)n));
    json_object_array_add(tools,tool);
  }
  size_t bytes = 0; (void)json_object_to_json_string_length(tools,JSON_C_TO_STRING_PLAIN,&bytes);
  if (bytes > 131072) {
    for (size_t i = 0; i < json_object_array_length(tools); ++i)
      json_object_object_add(json_object_array_get_idx(tools,i),"description",json_object_new_string(""));
    (void)json_object_to_json_string_length(tools,JSON_C_TO_STRING_PLAIN,&bytes);
    if (bytes > 131072) { json_object_put(tools); return failure("Codemode tool names exceed their projection budget",false); }
  }
  json_object *params = json_object_new_object();
  json_object_object_add(params,"code",json_object_get(get(args,"code")));
  json_object_object_add(params,"tools",tools);
  json_object_object_add(params,"timeout_ms",json_object_new_int((int)(timeout-500 < 60000 ? timeout-500 : 60000)));
  json_object *value = la_runner_call(c->runner,"execute",params,timeout,context->tick,context->tick_context,
    context->sdk_dispatch,context->sdk_context,e); json_object_put(params);
  la_runner_phase phase = la_runner_last_phase(c->runner);
  bool valid = value && json_object_is_type(get(value,"ok"),json_type_boolean) &&
    json_object_is_type(get(value,"worker_retired"),json_type_boolean) && json_object_get_boolean(get(value,"worker_retired")) &&
    json_object_is_type(get(value,"sdk_calls_retired"),json_type_boolean) && json_object_get_boolean(get(value,"sdk_calls_retired")) &&
    json_object_is_type(get(value,"execution_replayed"),json_type_boolean) && !json_object_get_boolean(get(value,"execution_replayed"));
  valid = valid && json_object_is_type(get(value,"workers_started"),json_type_int) &&
    json_object_is_type(get(value,"workers_exited"),json_type_int) && json_object_get_int64(get(value,"workers_started")) > 0 &&
    json_object_get_int64(get(value,"workers_started")) == json_object_get_int64(get(value,"workers_exited"));
  json_object *result;
  if (valid) {
    result = json_object_new_object(); json_object_object_add(result,"source",json_object_new_string("codemode"));
    json_object_object_add(result,"value",value);
    json_object_object_add(result,"outcome_unknown",json_object_new_boolean(false));
  } else {
    json_object_put(value); c->ready = false;
    result = failure(*e->text ? e->text : "Codemode retirement/result contract is invalid",phase != LA_RUNNER_CALL_NOT_SENT);
    la_runner_retirement receipt = {0}; la_error ignored = {{0}};
    while (c->runner) {
      int rc = la_runner_close(&c->runner,context->tick,context->tick_context,&receipt,&ignored);
      if (rc >= 0) break;
      struct pollfd unused = {-1,0,0}; (void)poll(&unused,0,20);
    }
    if (retirement_event(context->store,&receipt,&ignored)) json_object_object_add(result,"retirement_audit_failed",json_object_new_boolean(true));
    json_object_object_add(result,"runner_retired",json_object_new_boolean(receipt.exited));
    json_object_object_add(result,"runner_exit_code",json_object_new_int(receipt.exit_code));
  }
  json_object_object_add(result,"dispatch_sent",json_object_new_boolean(phase != LA_RUNNER_CALL_NOT_SENT));
  json_object_object_add(result,"terminal_result_observed",json_object_new_boolean(phase == LA_RUNNER_CALL_TERMINAL));
  json_object_object_add(result,"execution_replayed",json_object_new_boolean(false));
  return result;
}
int la_codemode_close(la_codemode **handle, la_store *store, la_tick tick, void *context, la_error *e) {
  if (!handle || !*handle) return 0;
  la_codemode *c = *handle;
  if (c->runner && la_runner_busy(c->runner)) { la_fail(e,"Codemode scope still owns work"); return 1; }
  c->ready = false; int result = 0;
  if (c->runner) {
    la_runner_retirement receipt = {0};
    int rc = la_runner_close(&c->runner,tick,context,&receipt,e);
    if (rc < 0) return 1;
    if (rc > 0) result = -1;
    if (retirement_event(store,&receipt,e)) result = -1;
  }
  free(c); *handle = NULL; return result;
}
