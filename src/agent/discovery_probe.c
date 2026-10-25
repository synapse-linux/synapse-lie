/* SPDX-License-Identifier: MIT */
#include "discovery.h"
#include "lie/text.h"
#include <curl/curl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

typedef struct { char bytes[65537]; size_t used, headers; bool limit; } reply_buffer;
static json_object *get(json_object *o, const char *key) { json_object *v=NULL; json_object_object_get_ex(o,key,&v); return v; }
static size_t body(char *bytes, size_t size, size_t count, void *context) {
  reply_buffer *b=context; size_t n=size*count;
  if (n>65536-b->used) { b->limit=true; return 0; }
  memcpy(b->bytes+b->used,bytes,n); b->used+=n; return n;
}
static size_t header(char *bytes, size_t size, size_t count, void *context) {
  (void)bytes; reply_buffer *b=context; size_t n=size*count;
  if (n>16384-b->headers) { b->limit=true; return 0; }
  b->headers+=n; return n;
}
static json_object *request(const char *base, const char *path, int64_t deadline, json_object **document) {
  *document=NULL; json_object *o=json_object_new_object();
  int64_t left=deadline-la_monotonic_ms();
  CURL *curl=left>0 ? curl_easy_init() : NULL;
  reply_buffer *b=curl ? calloc(1,sizeof(*b)) : NULL;
  CURLcode code=CURLE_FAILED_INIT; long status=0; bool valid=false;
  const char *reason=left<=0 ? "deadline_elapsed" : "transport_unavailable";
  char url[256]; int n=snprintf(url,sizeof(url),"%s%s",base,path);
  if (!curl || !b || n<0 || (size_t)n>=sizeof(url)) goto done;
#define SET(option,value) do { if (curl_easy_setopt(curl,option,value)!=CURLE_OK) goto done; } while (0)
  SET(CURLOPT_URL,url); SET(CURLOPT_PROTOCOLS_STR,"http");
  SET(CURLOPT_FOLLOWLOCATION,0L); SET(CURLOPT_PROXY,""); SET(CURLOPT_NOPROXY,"*");
  SET(CURLOPT_NOSIGNAL,1L); SET(CURLOPT_TIMEOUT_MS,(long)left);
  SET(CURLOPT_CONNECTTIMEOUT_MS,(long)(left<1000 ? left : 1000));
  SET(CURLOPT_FRESH_CONNECT,1L); SET(CURLOPT_FORBID_REUSE,1L);
  SET(CURLOPT_WRITEFUNCTION,body); SET(CURLOPT_WRITEDATA,b);
  SET(CURLOPT_HEADERFUNCTION,header); SET(CURLOPT_HEADERDATA,b);
  code=curl_easy_perform(curl);
  (void)curl_easy_getinfo(curl,CURLINFO_RESPONSE_CODE,&status);
  char *mime=NULL; (void)curl_easy_getinfo(curl,CURLINFO_CONTENT_TYPE,&mime);
  if (b->limit) reason="response_limit";
  else if (code==CURLE_OPERATION_TIMEDOUT) reason="deadline_elapsed";
  else if (code!=CURLE_OK) reason="transport_unavailable";
  else if (status!=200 && status!=503) reason="http_status";
  else if (!mime || strncasecmp(mime,"application/json",16) || (mime[16] && mime[16]!=';' && mime[16]!=' ')) reason="invalid_content_type";
  else {
    la_error ignored={{0}}; *document=la_json(b->bytes,b->used,&ignored);
    valid=json_object_is_type(*document,json_type_object);
    reason=valid ? "observed" : "invalid_json";
  }
#undef SET
done:
  json_object_object_add(o,"http_status",json_object_new_int64(status));
  json_object_object_add(o,"reachable",json_object_new_boolean(status!=0));
  json_object_object_add(o,"complete",json_object_new_boolean(code==CURLE_OK && b && !b->limit));
  json_object_object_add(o,"valid_json",json_object_new_boolean(valid));
  json_object_object_add(o,"reason",json_object_new_string(reason));
  if (curl) curl_easy_cleanup(curl);
  free(b); return o;
}
json_object *la_discovery_probe(const la_discovery *d, const char *prefix, unsigned timeout, la_error *e) {
  size_t n=prefix ? strlen(prefix) : 0;
  if (!d || n<12 || n>64 || strspn(prefix,"0123456789abcdef")!=n || !timeout || timeout>10000) {
    la_fail(e,"Probe requires a 12..64 digit peer ID and timeout 1..10000 ms"); return NULL;
  }
  json_object *snapshot=la_discovery_snapshot(d), *selected=NULL;
  json_object *peers=get(snapshot,"peers");
  for (size_t i=0; i<json_object_array_length(peers); ++i) {
    json_object *p=json_object_array_get_idx(peers,i);
    if (!strncmp(la_string(p,"id"),prefix,n)) {
      if (selected) { la_fail(e,"Discovery peer prefix is ambiguous"); goto failed; }
      selected=p;
    }
  }
  if (!selected) { la_fail(e,"Discovery peer was not found"); goto failed; }
  if (curl_global_init(CURL_GLOBAL_DEFAULT)!=CURLE_OK) { la_fail(e,"Cannot initialize metadata probe"); goto failed; }
  const char *base=la_string(selected,"base_url"); int64_t deadline=la_monotonic_ms()+timeout;
  json_object *health=NULL,*catalog=NULL;
  json_object *readiness=request(base,"/health/ready",deadline,&health);
  json_object *models_reply=request(base,"/v1/models",deadline,&catalog);
  json_object *models=json_object_new_array();
  const char *state=la_string(health,"status");
  int64_t health_status=json_object_get_int64(get(readiness,"http_status"));
  bool ready_valid=state && ((health_status==200 && !strcmp(state,"UP")) || (health_status==503 && !strcmp(state,"OUT_OF_SERVICE")));
  json_object *data=get(catalog,"data");
  bool catalog_valid=json_object_get_int64(get(models_reply,"http_status"))==200 &&
    json_object_is_type(data,json_type_array) && json_object_array_length(data)<=128;
  for (size_t i=0; catalog_valid && i<json_object_array_length(data); ++i) {
    const char *id=la_string(json_object_array_get_idx(data,i),"id"); size_t bytes=id ? strlen(id) : 0;
    if (!bytes || bytes>256 || !lie_utf8_valid(id,bytes,false)) { catalog_valid=false; break; }
    for (size_t j=0; j<bytes; ++j) if ((unsigned char)id[j]<32 || (unsigned char)id[j]==127) catalog_valid=false;
    if (catalog_valid) json_object_array_add(models,json_object_new_string(id));
  }
  if (!catalog_valid) { json_object_put(models); models=json_object_new_array(); }
  json_object *o=json_object_new_object(); char endpoint[256]; snprintf(endpoint,sizeof(endpoint),"%s/v1/chat/completions",base);
  json_object_object_add(o,"schema",json_object_new_int(1));
  json_object_object_add(o,"peer_id",json_object_get(get(selected,"id")));
  json_object_object_add(o,"base_url",json_object_new_string(base));
  json_object_object_add(o,"chat_endpoint",json_object_new_string(endpoint));
  json_object_object_add(o,"reachable",json_object_new_boolean(json_object_get_boolean(get(readiness,"reachable")) || json_object_get_boolean(get(models_reply,"reachable"))));
  json_object_object_add(o,"ready",ready_valid ? json_object_new_boolean(health_status==200) : NULL);
  json_object_object_add(o,"model_catalog_valid",json_object_new_boolean(catalog_valid));
  json_object_object_add(o,"models",models);
  json_object_object_add(o,"identity_verified",json_object_new_boolean(false));
  json_object_object_add(o,"inference_qualified",json_object_new_boolean(false));
  json_object_object_add(o,"credentials_sent",json_object_new_boolean(false));
  json_object_object_add(o,"readiness_observation",readiness);
  json_object_object_add(o,"catalog_observation",models_reply);
  json_object_put(health); json_object_put(catalog); json_object_put(snapshot); return o;
failed:
  json_object_put(snapshot); return NULL;
}
