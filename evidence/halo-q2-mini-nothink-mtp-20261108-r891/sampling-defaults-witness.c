/* SPDX-License-Identifier: MIT */
/* CPU-only observation of the unmodified parser and core-request conversion.
 * No model, server, network, tokenization or generation is invoked. */
#include "lie/chat.h"
#include "lie/responses.h"
#include "lie/worker.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
  static const struct {
    const char *name, *fields;
    int accepted;
  } cases[] = {
      {"omitted", "", 1},
      {"null", ",\"temperature\":null,\"top_p\":null,\"presence_penalty\":null", 1},
      {"explicit_zero", ",\"temperature\":0", 1},
      {"explicit_sampled", ",\"temperature\":0.7", 1},
      {"explicit_presence_zero", ",\"presence_penalty\":0", 1},
      {"explicit_profile", ",\"temperature\":0.7,\"top_k\":20,\"top_p\":0.8,\"presence_penalty\":1.5", 1},
      {"explicit_greedy", ",\"temperature\":0,\"top_k\":0,\"top_p\":1,\"presence_penalty\":0", 1},
      {"thinking_off_omitted", ",\"chat_template_kwargs\":{\"enable_thinking\":false}", 1},
      {"thinking_on_omitted", ",\"chat_template_kwargs\":{\"enable_thinking\":true}", 1},
      {"negative_temperature", ",\"temperature\":-0.1", 0},
      {"invalid_top_p", ",\"top_p\":1.1", 0},
      {"invalid_presence", ",\"presence_penalty\":3", 0}};
  lie_chat_request *parsed = malloc(sizeof(*parsed));
  lie_core_request *core = malloc(sizeof(*core));
  assert(parsed && core);
  for (unsigned api = 0; api < 2; ++api) {
    for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
      char body[2048], error[256];
      snprintf(body, sizeof(body), "{\"model\":\"fixture\",%s%s}",
               api ? "\"input\":\"CPU fixture\""
                   : "\"messages\":[{\"role\":\"user\",\"content\":\"CPU fixture\"}]",
               cases[i].fields);
      int accepted = api ? lie_responses_parse(body, strlen(body), "fixture", parsed, error)
                         : lie_chat_parse(body, strlen(body), "fixture", parsed, error);
      assert(accepted == cases[i].accepted);
      if (!accepted) {
        assert(!parsed->json_owner && !parsed->count);
        assert(!strcmp(error, "invalid_sampling"));
        printf("{\"api\":\"%s\",\"case\":\"%s\",\"accepted\":false,\"error\":\"%s\"}\n",
               api ? "responses" : "chat", cases[i].name, error);
        continue;
      }
      lie_chat_core_request(parsed, core);
      const lie_generation_options *g = &core->generation;
      assert(g->abi_version == LIE_GENERATION_ABI && g->struct_bytes == sizeof(*g));
      assert(g->temperature == parsed->generation.temperature &&
             g->top_p == parsed->generation.top_p &&
             g->top_k == parsed->generation.top_k &&
             g->presence_penalty == parsed->generation.presence_penalty);
      assert(core->chat.reasoning.mode == parsed->reasoning.mode);
      printf("{\"api\":\"%s\",\"case\":\"%s\",\"accepted\":true,"
             "\"temperature\":%.17g,\"top_p\":%.17g,\"top_k\":%d,"
             "\"min_p\":%.17g,\"presence_penalty\":%.17g,\"seed\":%lld,"
             "\"presence_explicit\":%s,\"thinking_mode\":%d,\"core_copy_exact\":true}\n",
             api ? "responses" : "chat", cases[i].name, g->temperature, g->top_p,
             g->top_k, g->min_p, g->presence_penalty, (long long)g->seed,
             g->penalties.set & LIE_PENALTY_PRESENCE ? "true" : "false",
             core->chat.reasoning.mode);
      lie_chat_free(parsed);
      assert(!parsed->json_owner && !parsed->count);
    }
  }
  free(core);
  free(parsed);
  return 0;
}
