/* SPDX-License-Identifier: MIT */
#include "discovery.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned major=1, mode, calls;
static const unsigned char txt[]="\005api=1\015protocol=http";
static la_discovery_text t(const char *s) { return (la_discovery_text){s,strlen(s)}; }
static unsigned api(void) { return major; }
static json_object *get(json_object *o, const char *key) { json_object *v=NULL; json_object_object_get_ex(o,key,&v); return v; }
static int browse(unsigned window, la_discovery_sink sink, void *context, la_discovery_report *report) {
  assert(window>=1 && window<=60000); ++calls;
  *report=(la_discovery_report){.available=true};
  strcpy(report->reason,"DO_NOT_PROPAGATE_PEER_DIAGNOSTICS");
  char name[64]="fixture";
  la_discovery_observation o={.instance=t(name),.type=t("_synapse-lie._tcp"),.domain=t("local"),.host=t("fixture.local"),
    .address=t("127.0.0.1"),.family=4,.port=8123,.interface_index=2,.txt=txt,.txt_bytes=sizeof(txt)-1,.txt_count=2};
  if (mode==1) return 0;
  if (mode==2) { report->limited=true; report->resolver_failures=1; }
  if (mode==3 || mode==4) {
    for (unsigned i=0; i<1000; ++i) {
      if (mode==3) { snprintf(name,sizeof(name),"peer-%u",i); o.instance=t(name); }
      if (!sink(context,&o)) break;
    }
    return 0;
  }
  if (mode==5) { o.instance=t("replacement"); assert(sink(context,&o)); return 0; }
  if (mode==6) { assert(sink(context,&o)); report->available=false; return -1; }
  if (mode==7) { report->resolver_failures=SIZE_MAX; return 0; }
  if (mode>=10) {
    static const unsigned char duplicate[]="\005api=1\015protocol=http\005API=1";
    static const unsigned char malformed[]={255,'x'};
    switch (mode) {
      case 10:o.txt=duplicate; o.txt_bytes=sizeof(duplicate)-1; o.txt_count=3; break;
      case 11:o.txt=malformed; o.txt_bytes=sizeof(malformed); break;
      case 12:o.txt_truncated=true; break;
      case 13:o.address=t("http://127.0.0.1"); break;
      case 14:o.instance=t("unsafe\033[31m"); break;
      case 15:o.address=t("224.0.0.251"); break;
      case 16:o.family=6; o.address=t("ff02::fb"); break;
      case 17:o.txt_count=3; break;
      case 18:o.type=t("_different._tcp"); break;
      case 19:o.port=0; break;
      case 20:o.interface_index=-1; break;
      case 21:o.txt_bytes=LA_DISCOVERY_TXT_BYTES+1; break;
      case 22:o.txt_count=LA_DISCOVERY_TXT_ENTRIES+1; break;
      case 23:o.instance=(la_discovery_text){"bad\0tail",8}; break;
      case 24:o.family=6; o.address=t("::"); break;
      case 25:o.family=7; break;
      case 26:o.instance=(la_discovery_text){"\xc0\xaf",2}; break;
      default:assert(false);
    }
    assert(sink(context,&o)); return 0;
  }
  assert(sink(context,&o)); assert(sink(context,&o));
  memset(name,'X',7); /* The directory must not retain this borrowed storage. */
  o.instance=t("fixture"); o.type=t("_SYNAPSE-LIE._TCP"); o.domain=t("LOCAL");
  assert(sink(context,&o));
  o.family=6; o.address=t("0:0:0:0:0:0:0:1"); assert(sink(context,&o));
  o.address=t("fe80::1"); o.interface_index=7; assert(sink(context,&o));
  return 0;
}
static json_object *scan(la_discovery *d) {
  la_error e={{0}}; assert(!la_discovery_scan(d,10,&e));
  json_object *o=la_discovery_snapshot(d); assert(o);
  const char *raw=json_object_to_json_string_ext(o,JSON_C_TO_STRING_PLAIN);
  assert(!strstr(raw,"DO_NOT_PROPAGATE")); return o;
}
int main(int argc, char **argv) {
  if (argc==2 && !strcmp(argv[1],"--sdk-abi")) {
    const la_discovery_provider *sdk=la_discovery_system();
    assert(sdk->configured && sdk->api_major()==1);
    puts("Actual linked libsynapse-mdns ABI 1; no Avahi client or LAN activity."); return 0;
  }
  la_error e={{0}}; la_discovery_provider provider={true,api,browse};
  la_discovery *d=la_discovery_open(&provider,&e); assert(d);
  assert(la_discovery_scan(d,0,&e) && la_discovery_scan(d,60001,&e) && !calls);
  json_object *o=scan(d),*peers=get(o,"peers");
  assert(json_object_array_length(peers)==3 && json_object_get_int(get(o,"duplicates"))==2);
  bool scoped=false,loopback6=false;
  char id[65]; strcpy(id,la_string(json_object_array_get_idx(peers,0),"id"));
  for (size_t i=0; i<json_object_array_length(peers); ++i) {
    json_object *row=json_object_array_get_idx(peers,i);
    assert(!strcmp(la_string(row,"instance"),"fixture") && !strcmp(la_string(row,"state"),"seen"));
    assert(!get(row,"ready") && !get(row,"connected") && !json_object_get_boolean(get(row,"identity_verified")));
    scoped|=!strcmp(la_string(row,"base_url"),"http://[fe80::1%257]:8123");
    loopback6|=!strcmp(la_string(row,"base_url"),"http://[::1]:8123");
  }
  assert(scoped && loopback6); json_object_put(o);
  mode=1; o=scan(d); peers=get(o,"peers");
  assert(json_object_array_length(peers)==3 && !strcmp(id,la_string(json_object_array_get_idx(peers,0),"id")));
  for (size_t i=0; i<3; ++i) assert(!strcmp(la_string(json_object_array_get_idx(peers,i),"state"),"stale"));
  json_object_put(o); mode=2; o=scan(d); assert(json_object_get_boolean(get(o,"partial"))); json_object_put(o);
  mode=6; assert(la_discovery_scan(d,10,&e)); o=la_discovery_snapshot(d);
  assert(!json_object_get_boolean(get(o,"available")) && json_object_get_boolean(get(o,"partial")));
  json_object_put(o); la_discovery_close(&d); assert(!d); la_discovery_close(&d);
  for (mode=10; mode<=26; ++mode) {
    d=la_discovery_open(&provider,&e); assert(d); o=scan(d);
    assert(!json_object_array_length(get(o,"peers")) && json_object_get_int(get(o,"rejected"))==1);
    json_object_put(o); la_discovery_close(&d);
  }
  mode=3; d=la_discovery_open(&provider,&e); o=scan(d);
  assert(json_object_array_length(get(o,"peers"))==LA_DISCOVERY_PEERS && json_object_get_boolean(get(o,"partial")));
  json_object_put(o); mode=5; o=scan(d);
  assert(json_object_array_length(get(o,"peers"))==LA_DISCOVERY_PEERS && json_object_get_int(get(o,"evicted_stale_records"))==1);
  json_object_put(o); la_discovery_close(&d);
  mode=7; d=la_discovery_open(&provider,&e); o=scan(d);
  assert(json_object_get_uint64(get(o,"resolver_failures"))==LA_DISCOVERY_OBSERVATIONS && json_object_get_boolean(get(o,"resolver_failures_saturated")));
  json_object_put(o); la_discovery_close(&d);
  mode=4; d=la_discovery_open(&provider,&e); o=scan(d);
  assert(json_object_get_int(get(o,"observations"))==LA_DISCOVERY_OBSERVATIONS && json_object_get_boolean(get(o,"partial")));
  json_object_put(o); la_discovery_close(&d);
  unsigned before=calls; major=UINT_MAX; d=la_discovery_open(&provider,&e); assert(la_discovery_scan(d,10,&e));
  o=la_discovery_snapshot(d); assert(!strcmp(la_string(o,"reason"),"incompatible_sdk") && calls==before);
  assert(json_object_get_uint64(get(o,"sdk_api_major"))==UINT_MAX);
  json_object_put(o); la_discovery_close(&d); provider.configured=false;
  d=la_discovery_open(&provider,&e); assert(la_discovery_scan(d,10,&e));
  o=la_discovery_snapshot(d); assert(!strcmp(la_string(o,"reason"),"not_configured") && calls==before);
  json_object_put(o); la_discovery_close(&d);
  puts("Discovery directory: borrowed copies, DNS-SD policy, IPv4/IPv6/scopes, duplicates, stale records, partial/failure, bounds and unavailable/ABI refusal passed; no Avahi or LAN.");
  return 0;
}
