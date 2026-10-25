/* SPDX-License-Identifier: MIT */
#include <synapse/mdns.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
uint32_t __wrap_synapse_mdns_api_major(void) {
  const char *mode=getenv("LIE_DISCOVERY_FIXTURE_MODE");
  return mode && !strcmp(mode,"wrong-major") ? 2 : 1;
}
int __wrap_synapse_mdns_browse(const char *type, const char *domain, unsigned window,
                              synapse_mdns_observer observer, void *context, synapse_mdns_browse_report *report) {
  const char *mode=getenv("LIE_DISCOVERY_FIXTURE_MODE"); if (!mode) mode="normal";
  assert(strcmp(mode,"wrong-major") && !strcmp(type,"_synapse-lie._tcp") && !domain && window>=1 && window<=60000);
  const char *marker = getenv("LIE_DISCOVERY_FIXTURE_MARKER");
  if (marker) {
    FILE *file = fopen(marker, "a");
    assert(file); fputs("browse\n", file); assert(!fclose(file));
  }
  *report=(synapse_mdns_browse_report){.available=true};
  if (!strcmp(mode,"unavailable")) { report->available=false; return -1; }
  if (!strcmp(mode,"empty")) return 0;
  if (!strcmp(mode,"null-record")) { (void)observer(NULL,context); return 0; }
  if (!strcmp(mode,"partial")) { report->limited=true; report->resolver_failures=1; }
  synapse_mdns_record *r=calloc(1,sizeof(*r)); assert(r);
  snprintf(r->instance,sizeof(r->instance),"Owned fixture $(touch forbidden)");
  snprintf(r->type,sizeof(r->type),"_synapse-lie._tcp"); snprintf(r->domain,sizeof(r->domain),"local");
  snprintf(r->host,sizeof(r->host),"owned-fixture.local"); snprintf(r->address,sizeof(r->address),"127.0.0.1");
  const char *port=getenv("LIE_DISCOVERY_FIXTURE_PORT");
  r->port=port ? (uint16_t)strtoul(port,NULL,10) : 8123;
  r->family=SYNAPSE_MDNS_IPV4; r->interface_index=1;
  if (getenv("LIE_DISCOVERY_FIXTURE_IPV6")) {
    snprintf(r->address,sizeof(r->address),"::1");
    r->family=SYNAPSE_MDNS_IPV6;
  }
  static const unsigned char txt[]="\005api=1\015protocol=http\022secret=DO_NOT_KEEP";
  r->txt_count=3; r->txt_bytes=sizeof(txt)-1; memcpy(r->txt,txt,r->txt_bytes);
  if (!strcmp(mode,"invalid")) r->txt_truncated=true;
  if (!strcmp(mode,"unterminated")) memset(r->instance,'x',sizeof(r->instance));
  (void)observer(r,context);
  memset(r,0,sizeof(*r)); free(r); return 0;
}
