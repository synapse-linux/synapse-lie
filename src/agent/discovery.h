/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_DISCOVERY_H
#define LIE_AGENT_DISCOVERY_H
#include "agent.h"
#define LA_DISCOVERY_PEERS 128u
#define LA_DISCOVERY_OBSERVATIONS 512u
#define LA_DISCOVERY_TXT_BYTES 16384u
#define LA_DISCOVERY_TXT_ENTRIES 256u
typedef struct { const char *data; size_t size; } la_discovery_text;
typedef struct {
  la_discovery_text instance, type, domain, host, address;
  uint16_t port;
  int interface_index;
  unsigned family;
  const unsigned char *txt;
  size_t txt_bytes, txt_count;
  bool txt_truncated;
} la_discovery_observation;
typedef bool (*la_discovery_sink)(void *, const la_discovery_observation *);
typedef struct {
  bool available, limited;
  size_t resolver_failures;
  char reason[64];
} la_discovery_report;
typedef struct {
  bool configured;
  unsigned (*api_major)(void);
  int (*browse)(unsigned window_ms, la_discovery_sink, void *, la_discovery_report *);
} la_discovery_provider;
typedef struct la_discovery la_discovery;
typedef struct la_discovery_choice {
  char peer_id[65], endpoint[256], model[257];
  int64_t observed_ms, probed_ms;
  bool partial, credential_authorized;
} la_discovery_choice;
/* Observations and TXT spans are borrowed for the duration of the callback.
 * The directory owns only bounded validated copies, never an SDK record. */
const la_discovery_provider *la_discovery_system(void);
la_discovery *la_discovery_open(const la_discovery_provider *, la_error *);
int la_discovery_scan(la_discovery *, unsigned window_ms, la_error *);
json_object *la_discovery_snapshot(const la_discovery *);
/* Explicit selection only. No credential, redirect, proxy or model request.
 * Readiness and catalog observations do not establish identity or inference. */
json_object *la_discovery_probe(const la_discovery *, const char *id_prefix,
                               unsigned timeout_ms, la_error *);
void la_discovery_close(la_discovery **);
/* New connections only: fresh scan, explicit ID, readiness and exact model
 * catalog match. The copied choice is metadata, never an identity proof. */
int la_discovery_choose(const char *prefix, unsigned window_ms, unsigned timeout_ms,
                         const char *model, bool credential_authorized,
                         la_discovery_choice *, la_error *);
json_object *la_discovery_choice_json(const la_discovery_choice *);
int la_discovery_choice_load(json_object *, la_discovery_choice *, la_error *);
int la_discovery_choice_match(const la_discovery_choice *, const char *endpoint,
                               const char *model, const char *api_key_env, la_error *);
#endif
