/* SPDX-License-Identifier: MIT */
#include "discovery.h"
#if LIE_AGENT_HAS_MDNS
#include <synapse/mdns.h>
_Static_assert(SYNAPSE_MDNS_API_MAJOR == 1, "LIE discovery requires SDK headers for ABI 1");
#include <string.h>
typedef struct { la_discovery_sink sink; void *context; } bridge;
static la_discovery_text text(const char *p, size_t cap) { return (la_discovery_text){p,strnlen(p,cap)}; }
static bool observe(const synapse_mdns_record *r, void *context) {
  bridge *b=context;
  if (!r) return b->sink(b->context,NULL);
  la_discovery_observation o={.instance=text(r->instance,sizeof(r->instance)),.type=text(r->type,sizeof(r->type)),
    .domain=text(r->domain,sizeof(r->domain)),.host=text(r->host,sizeof(r->host)),.address=text(r->address,sizeof(r->address)),
    .port=r->port,.interface_index=r->interface_index,.family=(unsigned)r->family,
    .txt=r->txt,.txt_bytes=r->txt_bytes,.txt_count=r->txt_count,.txt_truncated=r->txt_truncated};
  return b->sink(b->context,&o);
}
static unsigned api_major(void) { return synapse_mdns_api_major(); }
static int browse(unsigned window, la_discovery_sink sink, void *context, la_discovery_report *report) {
  bridge b={sink,context}; synapse_mdns_browse_report raw={0};
  int rc=synapse_mdns_browse("_synapse-lie._tcp",NULL,window,observe,&b,&raw);
  report->available=raw.available; report->limited=raw.limited; report->resolver_failures=raw.resolver_failures;
  return rc;
}
const la_discovery_provider *la_discovery_system(void) {
  static const la_discovery_provider provider={true,api_major,browse}; return &provider;
}
#else
const la_discovery_provider *la_discovery_system(void) {
  static const la_discovery_provider provider={false,NULL,NULL}; return &provider;
}
#endif
