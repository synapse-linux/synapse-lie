/* SPDX-License-Identifier: MIT */
#include "discovery.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static json_object *copy(json_object *o) {
  la_error e = {{0}};
  const char *s = json_object_to_json_string_ext(o, JSON_C_TO_STRING_PLAIN);
  json_object *result = la_json(s, strlen(s), &e);
  assert(result); return result;
}
int main(void) {
  la_error e = {{0}};
  la_discovery_choice choice = {.observed_ms = 1234000, .probed_ms = 1234001};
  memset(choice.peer_id, 'a', 64);
  strcpy(choice.model, "fixture-model");
  const char *good[] = {"http://127.0.0.1:8123/v1/chat/completions",
    "http://[::1]:8123/v1/chat/completions", "http://[fe80::1%257]:8123/v1/chat/completions"};
  for (unsigned i = 0; i < sizeof(good) / sizeof(*good); ++i) {
    strcpy(choice.endpoint, good[i]);
    json_object *o = la_discovery_choice_json(&choice);
    assert(o);
    la_discovery_choice decoded = {0};
    assert(!la_discovery_choice_load(o, &decoded, &e));
    assert(!strcmp(decoded.endpoint, good[i]) && !strcmp(decoded.model, choice.model));
    assert(!la_discovery_choice_match(&decoded, good[i], choice.model, "", &e));
    assert(la_discovery_choice_match(&decoded, good[i], choice.model, "LIE_API_KEY", &e));
    json_object_put(o);
  }
  strcpy(choice.endpoint, good[0]);
  choice.credential_authorized = true;
  json_object *base = la_discovery_choice_json(&choice);
  assert(base);
  assert(!la_discovery_choice_match(&choice, good[0], choice.model, "NAMED_KEY", &e));
  assert(la_discovery_choice_match(&choice, good[0], choice.model, "", &e));
  assert(la_discovery_choice_match(&choice, good[0], choice.model, "bad\nkey", &e));
  assert(la_discovery_choice_match(&choice, good[0], "other", "NAMED_KEY", &e));
  const char *bad[] = {"https://127.0.0.1:8123/v1/chat/completions",
    "http://server.local:8123/v1/chat/completions", "http://name@127.0.0.1:8123/v1/chat/completions",
    "http://127.0.0.1:0/v1/chat/completions", "http://127.0.0.1:65536/v1/chat/completions",
    "http://127.0.0.1:08123/v1/chat/completions", "http://127.0.0.1:8123/v1/chat/completions?x=1",
    "http://[::1%257]:8123/v1/chat/completions", "http://[fe80::1]:8123/v1/chat/completions",
    "http://[fe80::1%250]:8123/v1/chat/completions", "http://[fe80::1%252147483648]:8123/v1/chat/completions",
    "http://[::]:8123/v1/chat/completions", "http://224.0.0.251:8123/v1/chat/completions",
    "http://127.0.0.1:8123/other", "http://127.0.0.1:8123/v1/chat/completions#fragment"};
  for (unsigned i = 0; i < sizeof(bad) / sizeof(*bad); ++i) {
    json_object *o = copy(base);
    json_object_object_add(o, "endpoint", json_object_new_string(bad[i]));
    la_discovery_choice decoded;
    assert(la_discovery_choice_load(o, &decoded, &e));
    json_object_put(o);
  }
  for (unsigned i = 0; i < 8; ++i) {
    json_object *o = copy(base); la_discovery_choice decoded;
    switch (i) {
      case 0: json_object_object_add(o, "schema", json_object_new_boolean(true)); break;
      case 1: json_object_object_add(o, "identity_verified", json_object_new_boolean(true)); break;
      case 2: json_object_object_add(o, "probed_ms", json_object_new_int64(1)); break;
      case 3: json_object_object_add(o, "credential_mode", json_object_new_string("implicit")); break;
      case 4: json_object_object_add(o, "scan_partial", json_object_new_int(0)); break;
      case 5: json_object_object_add(o, "extra", json_object_new_boolean(true)); break;
      case 6: json_object_object_add(o, "model", json_object_new_string_len("bad\0tail", 8)); break;
      case 7: json_object_object_del(o, "endpoint"); break;
    }
    assert(la_discovery_choice_load(o, &decoded, &e)); json_object_put(o);
  }
  json_object_put(base);
  puts("Saved discovery choice: canonical numeric endpoints, credential binding, closed schema and corruption refusals pass.");
  return 0;
}
