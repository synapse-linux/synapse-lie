/* SPDX-License-Identifier: MIT */
#include "discovery.h"
#include "lie/text.h"
#include <arpa/inet.h>
#include <limits.h>
#include <openssl/evp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  char id[65], instance[256], domain[256], host[256], address[48], url[128];
  uint16_t port;
  int interface_index;
  unsigned family;
  int64_t first_seen, last_seen;
  bool seen;
} peer;
struct la_discovery {
  const la_discovery_provider *provider;
  peer peers[LA_DISCOVERY_PEERS];
  size_t count, observations, rejected, duplicates, evicted;
  unsigned window, api;
  uint64_t generation;
  int64_t started, finished;
  bool available, partial, consumer_limit, resolver_count_saturated;
  size_t resolver_failures;
  char reason[64];
};
static bool text_valid(la_discovery_text value, size_t maximum) {
  if (!value.data || !value.size || value.size > maximum || !lie_utf8_valid(value.data,value.size,false)) return false;
  for (size_t i=0; i<value.size; ++i) if ((unsigned char)value.data[i]<32 || (unsigned char)value.data[i]==127) return false;
  return true;
}
static void copy(char *to, la_discovery_text from) { memcpy(to,from.data,from.size); to[from.size]=0; }
static unsigned char lower(unsigned char c) { return c>='A' && c<='Z' ? (unsigned char)(c+('a'-'A')) : c; }
static bool equal(const unsigned char *value, size_t n, const char *expected) {
  if (n!=strlen(expected)) return false;
  for (size_t i=0; i<n; ++i) if (lower(value[i])!=(unsigned char)expected[i]) return false;
  return true;
}
static bool contract(const la_discovery_observation *o) {
  if (!o->txt || o->txt_truncated || o->txt_bytes>LA_DISCOVERY_TXT_BYTES || o->txt_count>LA_DISCOVERY_TXT_ENTRIES) return false;
  bool api=false, protocol=false; size_t offset=0, count=0;
  while (offset<o->txt_bytes) {
    size_t n=o->txt[offset++];
    if (n>o->txt_bytes-offset) return false;
    const unsigned char *entry=o->txt+offset, *separator=memchr(entry,'=',n);
    size_t key=separator ? (size_t)(separator-entry) : n;
    if (equal(entry,key,"api")) {
      if (api || !separator || n-key-1!=1 || separator[1]!='1') return false;
      api=true;
    } else if (equal(entry,key,"protocol")) {
      if (protocol || !separator || n-key-1!=4 || memcmp(separator+1,"http",4)) return false;
      protocol=true;
    }
    ++count; offset+=n;
  }
  return count==o->txt_count && api && protocol;
}
static bool hash(peer *p, la_error *e) {
  json_object *key=json_object_new_array();
  const char *values[]={p->instance,p->domain,p->address};
  for (unsigned i=0; i<3; ++i) {
    char value[256]; size_t n=strlen(values[i]);
    for (size_t j=0; j<=n; ++j) value[j]=(char)lower((unsigned char)values[i][j]);
    json_object_array_add(key,json_object_new_string(value));
  }
  json_object_array_add(key,json_object_new_int(p->interface_index));
  json_object_array_add(key,json_object_new_int((int)p->family));
  json_object_array_add(key,json_object_new_int(p->port));
  size_t n; const char *bytes=json_object_to_json_string_length(key,JSON_C_TO_STRING_PLAIN,&n);
  unsigned char digest[32]; unsigned length;
  bool valid=bytes && EVP_Digest(bytes,n,digest,&length,EVP_sha256(),NULL) && length==32;
  if (valid) for (unsigned i=0; i<32; ++i) snprintf(p->id+2*i,3,"%02x",digest[i]);
  else la_fail(e,"Cannot hash discovery identity");
  json_object_put(key); return valid;
}
static bool observed(void *context, const la_discovery_observation *o) {
  la_discovery *d=context;
  if (d->observations==LA_DISCOVERY_OBSERVATIONS) { d->consumer_limit=true; return false; }
  ++d->observations;
  if (!o || !text_valid(o->instance,255) || !text_valid(o->type,255) || !text_valid(o->domain,255) ||
      !text_valid(o->host,255) || !text_valid(o->address,47) || !o->port || o->interface_index<=0 ||
      !equal((const unsigned char *)o->type.data,o->type.size,"_synapse-lie._tcp") || !contract(o)) {
    ++d->rejected; return true;
  }
  peer p={0}; copy(p.instance,o->instance); copy(p.domain,o->domain); copy(p.host,o->host);
  char address[48]; copy(address,o->address);
  p.port=o->port; p.family=o->family; p.interface_index=o->interface_index;
  struct in_addr v4; struct in6_addr v6;
  if (o->family==4 && inet_pton(AF_INET,address,&v4)==1) {
    uint32_t host=ntohl(v4.s_addr);
    if (!host || host==UINT32_MAX || (host&UINT32_C(0xf0000000))==UINT32_C(0xe0000000)) goto invalid;
    if (!inet_ntop(AF_INET,&v4,p.address,sizeof(p.address))) goto invalid;
    snprintf(p.url,sizeof(p.url),"http://%s:%u",p.address,(unsigned)p.port);
  } else if (o->family==6 && inet_pton(AF_INET6,address,&v6)==1) {
    if (IN6_IS_ADDR_UNSPECIFIED(&v6) || IN6_IS_ADDR_MULTICAST(&v6) || !inet_ntop(AF_INET6,&v6,p.address,sizeof(p.address))) goto invalid;
    if (IN6_IS_ADDR_LINKLOCAL(&v6)) snprintf(p.url,sizeof(p.url),"http://[%s%%25%u]:%u",p.address,(unsigned)p.interface_index,(unsigned)p.port);
    else snprintf(p.url,sizeof(p.url),"http://[%s]:%u",p.address,(unsigned)p.port);
  } else goto invalid;
  la_error error={{0}}; if (!hash(&p,&error)) { d->consumer_limit=true; return false; }
  size_t slot=d->count;
  for (size_t i=0; i<d->count; ++i) if (!strcmp(p.id,d->peers[i].id)) { slot=i; ++d->duplicates; break; }
  if (slot==LA_DISCOVERY_PEERS) {
    size_t oldest=LA_DISCOVERY_PEERS;
    for (size_t i=0; i<d->count; ++i)
      if (!d->peers[i].seen && (oldest==LA_DISCOVERY_PEERS || d->peers[i].last_seen<d->peers[oldest].last_seen)) oldest=i;
    if (oldest==LA_DISCOVERY_PEERS) { d->consumer_limit=true; return false; }
    slot=oldest; ++d->evicted;
  }
  p.first_seen=slot<d->count && !strcmp(p.id,d->peers[slot].id) ? d->peers[slot].first_seen : la_now_ms();
  p.last_seen=la_now_ms(); p.seen=true;
  d->peers[slot]=p; if (slot==d->count) ++d->count;
  return true;
invalid:
  ++d->rejected; return true;
}
la_discovery *la_discovery_open(const la_discovery_provider *provider, la_error *e) {
  if (!provider) provider=la_discovery_system();
  if (!provider || (provider->configured && (!provider->api_major || !provider->browse))) { la_fail(e,"Invalid discovery provider"); return NULL; }
  la_discovery *d=calloc(1,sizeof(*d));
  if (!d) { la_fail(e,"Cannot allocate bounded discovery directory"); return NULL; }
  d->provider=provider; strcpy(d->reason,"not_scanned"); return d;
}
int la_discovery_scan(la_discovery *d, unsigned window, la_error *e) {
  if (!d || !window || window>60000 || d->generation>=UINT64_C(9007199254740991)) { la_fail(e,"Discovery window must be 1..60000 ms"); return -1; }
  ++d->generation; d->window=window; d->started=la_now_ms();
  d->observations=d->rejected=d->duplicates=d->evicted=d->resolver_failures=0;
  d->partial=d->consumer_limit=d->available=d->resolver_count_saturated=false;
  for (size_t i=0; i<d->count; ++i) d->peers[i].seen=false;
  int rc=-1; la_discovery_report report={0};
  if (!d->provider->configured) strcpy(d->reason,"not_configured");
  else if ((d->api=d->provider->api_major())!=1) strcpy(d->reason,"incompatible_sdk");
  else {
    rc=d->provider->browse(window,observed,d,&report);
    d->available=report.available;
    d->resolver_count_saturated=report.resolver_failures>LA_DISCOVERY_OBSERVATIONS;
    d->resolver_failures=report.resolver_failures>LA_DISCOVERY_OBSERVATIONS ? LA_DISCOVERY_OBSERVATIONS : report.resolver_failures;
    d->partial=report.limited || d->consumer_limit || report.resolver_failures || rc;
    strcpy(d->reason,rc || !report.available ? "backend_unavailable" : d->consumer_limit ? "consumer_limit" : d->partial ? "partial" : "completed");
    if (!report.available) rc=-1;
  }
  d->finished=la_now_ms();
  if (rc) { d->partial=true; la_fail(e,"mDNS discovery unavailable: %s",d->reason); }
  return rc;
}
static int by_id(const void *a, const void *b) { return strcmp((*(const peer *const *)a)->id,(*(const peer *const *)b)->id); }
json_object *la_discovery_snapshot(const la_discovery *d) {
  if (!d) return NULL;
  json_object *o=json_object_new_object(), *rows=json_object_new_array();
  json_object_object_add(o,"schema",json_object_new_int(1));
  json_object_object_add(o,"source",json_object_new_string("mdns"));
  json_object_object_add(o,"generation",json_object_new_uint64(d->generation));
  json_object_object_add(o,"available",json_object_new_boolean(d->available));
  json_object_object_add(o,"partial",json_object_new_boolean(d->partial));
  json_object_object_add(o,"reason",json_object_new_string(d->reason));
  json_object_object_add(o,"sdk_api_major",json_object_new_uint64(d->api));
  json_object_object_add(o,"poll_window_ms",json_object_new_int((int)d->window));
  json_object_object_add(o,"started_ms",json_object_new_int64(d->started));
  json_object_object_add(o,"finished_ms",json_object_new_int64(d->finished));
  json_object_object_add(o,"observations",json_object_new_uint64(d->observations));
  json_object_object_add(o,"rejected",json_object_new_uint64(d->rejected));
  json_object_object_add(o,"duplicates",json_object_new_uint64(d->duplicates));
  json_object_object_add(o,"evicted_stale_records",json_object_new_uint64(d->evicted));
  json_object_object_add(o,"resolver_failures",json_object_new_uint64(d->resolver_failures));
  json_object_object_add(o,"resolver_failures_saturated",json_object_new_boolean(d->resolver_count_saturated));
  const peer *sorted[LA_DISCOVERY_PEERS];
  for (size_t i=0; i<d->count; ++i) sorted[i]=&d->peers[i];
  qsort(sorted,d->count,sizeof(*sorted),by_id);
  for (size_t i=0; i<d->count; ++i) {
    const peer *p=sorted[i]; json_object *row=json_object_new_object();
    const char *keys[]={"id","instance","domain","host","address","base_url"};
    const char *values[]={p->id,p->instance,p->domain,p->host,p->address,p->url};
    for (unsigned j=0; j<6; ++j) json_object_object_add(row,keys[j],json_object_new_string(values[j]));
    json_object_object_add(row,"port",json_object_new_int(p->port));
    json_object_object_add(row,"family",json_object_new_int((int)p->family));
    json_object_object_add(row,"interface_index",json_object_new_int(p->interface_index));
    json_object_object_add(row,"first_seen_ms",json_object_new_int64(p->first_seen));
    json_object_object_add(row,"last_seen_ms",json_object_new_int64(p->last_seen));
    json_object_object_add(row,"state",json_object_new_string(p->seen ? "seen" : "stale"));
    json_object_object_add(row,"observed_in_last_scan",json_object_new_boolean(p->seen));
    json_object_object_add(row,"service_type",json_object_new_string("_synapse-lie._tcp"));
    json_object_object_add(row,"api",json_object_new_int(1));
    json_object_object_add(row,"protocol",json_object_new_string("http"));
    json_object_object_add(row,"identity_verified",json_object_new_boolean(false));
    json_object_object_add(row,"connected",NULL);
    json_object_object_add(row,"ready",NULL); json_object_array_add(rows,row);
  }
  json_object_object_add(o,"peers",rows); return o;
}
void la_discovery_close(la_discovery **handle) { if (handle) { free(*handle); *handle=NULL; } }
