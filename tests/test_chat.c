/* SPDX-License-Identifier: MIT */
#include "../src/core_input.h"
#include "lie/chat.h"
#include "lie/chat_history.h"
#include "lie/responses.h"
#include "lie/wire.h"
#include "lie/worker.h"
#include <assert.h>
#include <json-c/json.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void rejects(const char *body) {
    lie_chat_request r; char error[256];
    assert(!lie_chat_parse(body,strlen(body),"m",&r,error));
    assert(error[0] && !r.count);
}
static void late_system_tools(void) {
  const char *chat="{\"model\":\"m\",\"messages\":["
    "{\"role\":\"user\",\"content\":\"query\"},"
    "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":["
    "{\"id\":\"a\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"{}\"}},"
    "{\"id\":\"b\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"{}\"}}]},"
    "{\"role\":\"system\",\"content\":\"first\"},"
    "{\"role\":\"tool\",\"tool_call_id\":\"b\",\"content\":\"B\"},"
    "{\"role\":\"developer\",\"content\":\"second\"},"
    "{\"role\":\"tool\",\"tool_call_id\":\"a\",\"content\":\"A\"}]}";
  const char *responses="{\"model\":\"m\",\"input\":["
    "{\"role\":\"user\",\"content\":\"query\"},"
    "{\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"plan\"}]},"
    "{\"role\":\"system\",\"content\":\"first\"},"
    "{\"type\":\"function_call\",\"call_id\":\"a\",\"name\":\"read\",\"arguments\":\"{}\"},"
    "{\"role\":\"developer\",\"content\":\"second\"},"
    "{\"type\":\"function_call\",\"call_id\":\"b\",\"name\":\"read\",\"arguments\":\"{}\"},"
    "{\"type\":\"function_call_output\",\"call_id\":\"b\",\"output\":\"B\"},"
    "{\"role\":\"system\",\"content\":\"third\"},"
    "{\"type\":\"function_call_output\",\"call_id\":\"a\",\"output\":\"A\"}]}";
  const size_t orders[2][7]={{2,4,0,1,5,3},{1,3,5,0,2,6,4}};
  for(unsigned api=0;api<2;++api){
    const char *body=api?responses:chat;lie_chat_request *r=malloc(sizeof(*r));assert(r);char error[256];
    assert(api?lie_responses_parse(body,strlen(body),"m",r,error):lie_chat_parse(body,strlen(body),"m",r,error));
    assert(r->count==6+api);
    size_t assistant=api?2:1;assert(r->details[assistant].call_count==2);
    assert(!strcmp(r->details[assistant].calls[0].id,"a")&&!strcmp(r->details[assistant].calls[1].id,"b"));
    if(api)assert(!strcmp(r->details[assistant].reasoning_content,"plan"));
    lie_chat_template input={.messages=r->messages,.details=r->details,.count=r->count};size_t order[7];
    assert(lie_chat_render_order(&input,LIE_CHAT_ORDER_LEADING_SYSTEM,order,7));
    assert(!memcmp(order,orders[api],r->count*sizeof(*order)));
    assert(!strcmp(r->messages[order[r->count-2]].content,"A")&&!strcmp(r->messages[order[r->count-1]].content,"B"));
    lie_chat_free(r);free(r);
  }
  rejects("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"},"
    "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"a\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"{}\"}}]},"
    "{\"role\":\"system\",\"content\":\"late\"}]}");
}
static void rejected_parameter(void) {
    lie_chat_request *r = malloc(sizeof(*r));
    assert(r);
    char long_name[2049]; memset(long_name, 'x', sizeof(long_name)-1);
    long_name[sizeof(long_name)-1] = 0;
    const char *names[] = {"lie_recovery", "a\"b\\c\n", "", long_name};
    for (unsigned api=0; api<2; ++api) {
        for (size_t i=0; i<sizeof(names)/sizeof(*names); ++i) {
            json_object *body=json_object_new_object();
            json_object_object_add(body, "model", json_object_new_string("m"));
            json_object_object_add(body, names[i], json_object_new_string("private-value"));
            const char *text=json_object_to_json_string_ext(body,JSON_C_TO_STRING_PLAIN);
            char error[256], *parameter=NULL;
            bool ok=api ? lie_responses_parse_history_detailed(text,strlen(text),"m",NULL,r,error,&parameter)
                        : lie_chat_parse_detailed(text,strlen(text),"m",r,error,&parameter);
            assert(!ok && !r->count && !r->json_owner);
            assert(!strcmp(error,"unsupported_request_field"));
            json_object_put(body); /* Diagnostic outlives parser and input JSON. */
            assert(parameter && !strcmp(parameter,names[i]));
            free(parameter);
        }
        char error[256], *parameter=NULL;
        assert(!(api ? lie_responses_parse_history_detailed("{",1,"m",NULL,r,error,&parameter)
                     : lie_chat_parse_detailed("{",1,"m",r,error,&parameter)));
        assert(!parameter && !r->json_owner);
        const char *valid=api ? "{\"model\":\"m\",\"input\":\"x\"}"
            : "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}";
        assert(api ? lie_responses_parse_history_detailed(valid,strlen(valid),"m",NULL,r,error,&parameter)
                   : lie_chat_parse_detailed(valid,strlen(valid),"m",r,error,&parameter));
        assert(!parameter && !error[0]); lie_chat_free(r);
    }
    free(r);
}
static void penalty_controls(void) {
    const char *base[]={"{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}",
                        "{\"model\":\"m\",\"input\":\"x\"}"};
    const char *bad[]={"\"repeat_penalty\":0","\"repeat_penalty\":1e99","\"repeat_last_n\":-1",
      "\"repeat_last_n\":1.0","\"repeat_last_n\":1048577","\"dry_multiplier\":-1",
      "\"dry_multiplier\":null","\"dry_base\":0.5","\"dry_allowed_length\":-1",
      "\"dry_penalty_last_n\":true","\"dry_sequence_breakers\":\"none\"",
      "\"dry_sequence_breakers\":[\"\"]"};
    lie_chat_request *r=malloc(sizeof(*r));assert(r);
    for(unsigned api=0;api<2;++api) {
      char body[4096],error[256];char *param=NULL;
      snprintf(body,sizeof(body),"%.*s,\"repeat_penalty\":1.2,\"repeat_last_n\":128,"
        "\"dry_multiplier\":0.8,\"dry_base\":1.75,\"dry_allowed_length\":128,"
        "\"dry_penalty_last_n\":4096,\"dry_sequence_breakers\":[\"\\n\",\"END\"],\"frequency_penalty\":0}",
        (int)strlen(base[api])-1,base[api]);
      assert(api?lie_responses_parse(body,strlen(body),"m",r,error):lie_chat_parse(body,strlen(body),"m",r,error));
      lie_core_request original,copy;lie_chat_core_request(r,&original);void *storage=NULL;
      assert(lie_core_input_copy(&original,&copy,&storage));
      lie_chat_free(r);memset(body,0,sizeof(body));
      lie_penalty_options effective;
      assert(lie_penalty_options_resolve(NULL,&copy.generation.penalties,&effective));
      assert(effective.repeat_penalty==1.2f && effective.repeat_last_n==128 &&
        effective.dry.multiplier==.8f && effective.dry.allowed_length==128 &&
        effective.dry.penalty_last_n==4096 && effective.breaker_count==2 &&
        !strcmp(effective.breakers[1],"END") && (effective.set&LIE_PENALTY_FREQUENCY));
      free(storage);
      for(size_t i=0;i<sizeof(bad)/sizeof(*bad);++i) {
        snprintf(body,sizeof(body),"%.*s,%s}",(int)strlen(base[api])-1,base[api],bad[i]);
        bool ok=api?lie_responses_parse_history_detailed(body,strlen(body),"m",NULL,r,error,&param):
                    lie_chat_parse_detailed(body,strlen(body),"m",r,error,&param);
        if(ok || strcmp(error,"invalid_sampling") || !param) fprintf(stderr,"penalty refusal api=%u field=%s accepted=%d error=%s param=%s\n",api,bad[i],ok,error,param?param:"(null)");
        assert(!ok && !strcmp(error,"invalid_sampling") && param);
        size_t key_bytes=strcspn(bad[i]+1,"\"");
        assert(strlen(param)==key_bytes && !memcmp(param,bad[i]+1,key_bytes));
        assert(!r->json_owner);free(param);param=NULL;
      }
      /* The shared JSON parser rejects embedded NUL before field dispatch. */
      snprintf(body,sizeof(body),"%.*s,\"dry_sequence_breakers\":[\"a\\u0000b\"]}",
               (int)strlen(base[api])-1,base[api]);
      assert(!(api?lie_responses_parse_history_detailed(body,strlen(body),"m",NULL,r,error,&param):
                   lie_chat_parse_detailed(body,strlen(body),"m",r,error,&param)));
      assert(!strcmp(error,api?"invalid_responses_request":"invalid_json") &&
             !param && !r->json_owner);
      snprintf(body,sizeof(body),"%.*s,\"dry_sequence_breakers\":[]}",(int)strlen(base[api])-1,base[api]);
      assert(api?lie_responses_parse(body,strlen(body),"m",r,error):lie_chat_parse(body,strlen(body),"m",r,error));
      assert((r->generation.penalties.set&LIE_PENALTY_DRY_BREAKERS) && !r->generation.penalties.breaker_count);
      lie_chat_free(r);
    }
    free(r);
}
static void sampling_presence(void) {
    const char *prefixes[]={"{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]",
                            "{\"model\":\"m\",\"input\":\"x\""};
    const char *fields[]={"",",\"temperature\":null,\"top_p\":null",
                          ",\"temperature\":0",",\"top_k\":0,\"top_p\":0",
                          ",\"temperature\":1,\"top_k\":20,\"top_p\":0.95"};
    const uint32_t masks[]={LIE_SAMPLING_INHERIT_ALL,LIE_SAMPLING_INHERIT_ALL,
                           LIE_SAMPLING_INHERIT_TOP_K|LIE_SAMPLING_INHERIT_TOP_P,
                           LIE_SAMPLING_INHERIT_TEMPERATURE,0};
    for(unsigned api=0;api<2;++api)for(unsigned i=0;i<5;++i) {
      char body[512],error[256];lie_chat_request parsed;
      snprintf(body,sizeof(body),"%s%s}",prefixes[api],fields[i]);
      assert((api?lie_responses_parse:lie_chat_parse)(body,strlen(body),"m",&parsed,error));
      assert(parsed.sampling_inherit==masks[i]);
      lie_core_request input,owned;lie_chat_core_request(&parsed,&input);
      assert(input.sampling_inherit==masks[i]);
      void *storage=NULL;assert(lie_core_input_copy(&input,&owned,&storage));
      assert(owned.sampling_inherit==masks[i]);
      lie_chat_free(&parsed);free(storage);
    }
}
static void sampling_filters(void) {
    const char *prefixes[] = {
        "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}",
        "{\"model\":\"m\",\"input\":\"x\"}"
    };
    const char *invalid[] = {
        ",\"top_k\":-1", ",\"top_k\":2147483648", ",\"top_k\":18446744073709551615",
        ",\"top_k\":1.0", ",\"top_k\":true", ",\"top_k\":null", ",\"top_k\":\"5\"",
        ",\"min_p\":-0.01", ",\"min_p\":1.01", ",\"min_p\":1e999",
        ",\"min_p\":NaN", ",\"min_p\":true", ",\"min_p\":null", ",\"min_p\":\"0.05\"",
        ",\"top_p\":-1e-50", ",\"top_p\":1.0000000001", ",\"min_p\":1.0000000001",
        ",\"temperature\":2.0000000001", ",\"temperature\":-1e-50",
        ",\"top_p\":true", ",\"top_p\":1e999", ",\"temperature\":true"
    };
    const char *valid[] = {"", ",\"top_k\":5,\"min_p\":0.05",
                           ",\"top_k\":2147483647,\"min_p\":1", ",\"top_p\":0",
                           ",\"top_p\":1e-50", ",\"temperature\":null,\"top_p\":null"};
    const int32_t expected_k[] = {0, 5, INT32_MAX, 0, 0, 0};
    const double expected_p[] = {0, .05, 1, 0, 0, 0};
    const double expected_top_p[] = {1, 1, 1, 0, 1e-50, 1};
    for (size_t api = 0; api < 2; ++api) {
        bool (*parse)(const char *,size_t,const char *,lie_chat_request *,char *) =
            api ? lie_responses_parse : lie_chat_parse;
        for (size_t i = 0; i < sizeof(valid)/sizeof(*valid); ++i) {
            char body[512], error[256]; lie_chat_request r;
            snprintf(body,sizeof(body),"%.*s%s}",(int)strlen(prefixes[api])-1,prefixes[api],valid[i]);
            assert(parse(body,strlen(body),"m",&r,error));
            assert(r.generation.top_k==expected_k[i] && r.generation.min_p==expected_p[i]);
            assert(r.generation.top_p==expected_top_p[i]);
            assert(r.generation.temperature==0);
            assert(r.generation.abi_version==LIE_GENERATION_ABI);
            lie_core_request request,owned;lie_core_request_init(&request);
            request.generation=r.generation;request.kind=LIE_INPUT_TEXT;request.text="x";request.text_bytes=1;
            void *storage=NULL;
            assert(lie_core_input_copy(&request,&owned,&storage));
            assert(owned.generation.top_p==expected_top_p[i]);
            free(storage);
            lie_chat_free(&r);
        }
        for (size_t i = 0; i < sizeof(invalid)/sizeof(*invalid); ++i) {
            char body[512], error[256]; lie_chat_request r;
            snprintf(body,sizeof(body),"%.*s%s}",(int)strlen(prefixes[api])-1,prefixes[api],invalid[i]);
            bool accepted=parse(body,strlen(body),"m",&r,error);
            if(accepted)fprintf(stderr,"Unexpected sampling admission (API %zu): %s\n",api,invalid[i]);
            assert(!accepted);
            assert(error[0] && !r.count);
            // Both transports preserve the named field for finite range and
            // type errors. Invalid JSON itself intentionally has no parameter.
            if(!strstr(invalid[i],"NaN")&&!strstr(invalid[i],"1e999")){
                char *parameter=NULL;
                assert(!(api?lie_responses_parse_history_detailed(body,strlen(body),"m",NULL,&r,error,&parameter):
                             lie_chat_parse_detailed(body,strlen(body),"m",&r,error,&parameter)));
                assert(parameter);
                const char *start=invalid[i]+2,*end=strchr(start,'"');
                assert(end&&strlen(parameter)==(size_t)(end-start)&&!memcmp(parameter,start,(size_t)(end-start)));
                free(parameter);
            }
        }
    }
}
static void seeded_generation_controls(void) {
    const char *prefixes[] = {
        "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]",
        "{\"model\":\"m\",\"input\":\"x\"",
        "{\"model\":\"m\",\"input\":[{\"role\":\"user\",\"content\":\"x\"}]"
    };
    const char *valid[] = {
        "", ",\"seed\":0,\"frequency_penalty\":-2,\"presence_penalty\":2",
        ",\"seed\":123,\"frequency_penalty\":-1,\"presence_penalty\":1.5",
        ",\"seed\":9223372036854775807,\"frequency_penalty\":0.25,\"presence_penalty\":-0.5",
        ",\"seed\":null,\"frequency_penalty\":null,\"presence_penalty\":null"
    };
    const int64_t seeds[] = {-1, 0, 123, INT64_MAX, -1};
    const double frequency[] = {0, -2, -1, .25, 0}, presence[] = {0, 2, 1.5, -.5, 0};
    const char *invalid[] = {
        ",\"seed\":-1", ",\"seed\":1.0", ",\"seed\":true",
        ",\"seed\":\"123\"", ",\"seed\":9223372036854775808",
        ",\"seed\":18446744073709551615", ",\"seed\":1e999",
        ",\"frequency_penalty\":true",
        ",\"frequency_penalty\":\"1\"", ",\"frequency_penalty\":-2.01",
        ",\"frequency_penalty\":2.01", ",\"frequency_penalty\":1e999",
        ",\"presence_penalty\":false",
        ",\"presence_penalty\":\"1\"", ",\"presence_penalty\":-2.01",
        ",\"presence_penalty\":2.01", ",\"presence_penalty\":1e999"
    };
    for (size_t api=0;api<sizeof(prefixes)/sizeof(*prefixes);++api) {
        bool (*parse)(const char *,size_t,const char *,lie_chat_request *,char *) =
            api ? lie_responses_parse : lie_chat_parse;
        for (size_t i=0;i<sizeof(valid)/sizeof(*valid);++i) {
            char body[512], error[256]; lie_chat_request r;
            int n=snprintf(body,sizeof(body),"%s%s}",prefixes[api],valid[i]);
            assert(n>0 && (size_t)n<sizeof(body));
            assert(parse(body,(size_t)n,"m",&r,error));
            assert(!error[0] && r.count==1 && !strcmp(r.messages[0].content,"x"));
            assert(r.generation.seed==seeds[i]);
            assert(r.generation.frequency_penalty==frequency[i]);
            assert(r.generation.presence_penalty==presence[i]);
            assert(r.generation.penalties.set ==
                   ((i>0 && i<4) ? (LIE_PENALTY_FREQUENCY|LIE_PENALTY_PRESENCE) : 0));
            if (api && i>0 && i<4) {
                json_object *original=NULL, *value=NULL;
                assert(json_object_object_get_ex(r.json_owner,"lie_response",&original));
                assert(json_object_object_get_ex(original,"seed",&value));
                assert(json_object_is_type(value,json_type_int));
                assert(json_object_get_int64(value)==seeds[i]);
                assert(json_object_object_get_ex(original,"frequency_penalty",&value));
                assert(json_object_get_double(value)==frequency[i]);
                assert(json_object_object_get_ex(original,"presence_penalty",&value));
                assert(json_object_get_double(value)==presence[i]);
            }
            if (api && i==4) {
                json_object *original=NULL, *value=NULL;
                assert(json_object_object_get_ex(r.json_owner,"lie_response",&original));
                assert(json_object_object_get_ex(original,"seed",&value) && !value);
                assert(json_object_object_get_ex(original,"frequency_penalty",&value) && !value);
                assert(json_object_object_get_ex(original,"presence_penalty",&value) && !value);
            }
            lie_chat_free(&r);
        }
        for (size_t i=0;i<sizeof(invalid)/sizeof(*invalid);++i) {
            char body[512], error[256]; lie_chat_request r;
            int n=snprintf(body,sizeof(body),"%s%s}",prefixes[api],invalid[i]);
            assert(n>0 && (size_t)n<sizeof(body));
            assert(!parse(body,(size_t)n,"m",&r,error));
            assert(error[0] && !r.count && !r.json_owner);
            lie_chat_free(&r);
        }
    }
}
static void automatic_output_limits(void) {
    const char *prefixes[] = {
        "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]",
        "{\"model\":\"m\",\"input\":\"x\""
    };
    const char *keys[] = {"max_tokens", "max_output_tokens"};
    const char *values[] = {NULL, "null", "1",       "4096", "16384", "1048576",
                            "0",  "-1",   "1048577", "true", "1.5"};
    const unsigned limits[] = {0, 0, 1, 4096, 16384, 1048576};
    for (unsigned api=0;api<2;++api) {
        bool (*parse)(const char *,size_t,const char *,lie_chat_request *,char *) =
            api ? lie_responses_parse : lie_chat_parse;
        for (unsigned k=0;k<sizeof(values)/sizeof(*values);++k) {
            char body[512],error[256];lie_chat_request r;
            if(values[k])snprintf(body,sizeof(body),"%s,\"%s\":%s}",prefixes[api],keys[api],values[k]);
            else snprintf(body,sizeof(body),"%s}",prefixes[api]);
            bool ok=parse(body,strlen(body),"m",&r,error);
            assert(ok==(k<sizeof(limits)/sizeof(*limits)));
            if(ok){assert(r.max_tokens==limits[k]);lie_chat_free(&r);}
        }
    }
    const char *alias="{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_completion_tokens\":null}";
    lie_chat_request r;char error[256];
    assert(lie_chat_parse(alias,strlen(alias),"m",&r,error)&&r.max_tokens==0);
    lie_chat_free(&r);
    rejects("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":null,\"max_completion_tokens\":null}");
}
static void reasoning_requests(void) {
  const char *const levels[] = {
      "none", "minimal", "low", "medium", "high", "xhigh"};
  for (unsigned api = 0; api < 2; ++api) {
    for (unsigned i = 0; i < sizeof(levels) / sizeof(levels[0]); ++i) {
      char request[256], error[256];
      lie_chat_request r;
      snprintf(request, sizeof(request), api
          ? "{\"model\":\"m\",\"input\":\"query\",\"reasoning\":{\"effort\":\"%s\"}}"
          : "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"query\"}],\"reasoning_effort\":\"%s\"}",
          levels[i]);
      assert(api ? lie_responses_parse(request, strlen(request), "m", &r, error)
                 : lie_chat_parse(request, strlen(request), "m", &r, error));
      assert(r.reasoning.effort == (lie_reasoning_effort)i);
      assert(r.reasoning.mode == (i ? LIE_THINKING_ON : LIE_THINKING_OFF));
      assert(r.reasoning.budget_tokens == 0 && !r.reasoning_history_set);
      lie_chat_free(&r);
    }
  }
  const char *const invalid_levels[] = {
      "\"LOW\"", "\"low \"", "1", "true", "[]", "{}",
      "\"low\\u0000x\""};
  for (unsigned i = 0; i < sizeof(invalid_levels) / sizeof(invalid_levels[0]); ++i) {
    char request[256];
    snprintf(request, sizeof(request),
        "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"query\"}],\"reasoning_effort\":%s}",
        invalid_levels[i]);
    rejects(request);
  }
  const char *body = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\","
                     "\"content\":\"query\"},{\"role\":\"assistant\","
                     "\"content\":\"answer\",\"reasoning_content\":\"check "
                     "🙂\"},{\"role\":\"user\",\"content\":\"continue\"}],"
                     "\"reasoning_effort\":\"xhigh\",\"chat_template_kwargs\":{"
                     "\"preserve_thinking\":true}}";
  lie_chat_request r;
  char error[256];
  assert(lie_chat_parse(body, strlen(body), "m", &r, error));
  assert(r.reasoning.mode == LIE_THINKING_ON &&
         r.reasoning.effort == LIE_REASONING_XHIGH &&
         r.reasoning_history_set && !r.reasoning.discard_history);
  assert(r.generation.temperature == 0 && r.generation.top_p == 1);
  lie_core_request input, owned;
  void *storage = NULL;
  lie_chat_core_request(&r, &input);
  assert(lie_core_input_copy(&input, &owned, &storage));
  lie_chat_free(&r);
  assert(owned.reasoning_history_set && !owned.chat.reasoning.discard_history);
  assert(!strcmp(owned.chat.details[1].reasoning_content, "check 🙂"));
  free(storage);
  const char *responses =
      "{\"model\":\"m\",\"reasoning\":{\"effort\":\"high\",\"preserve_"
      "thinking\":false},\"input\":[{\"role\":\"user\",\"content\":\"query\"},{"
      "\"type\":\"reasoning\",\"id\":\"rs_one\",\"summary\":[],\"content\":[{"
      "\"type\":\"reasoning_text\",\"text\":\"Check.\"}]},{\"type\":"
      "\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_"
      "text\",\"text\":\"Answer.\"}]},{\"role\":\"user\",\"content\":"
      "\"continue\"}]}";
  assert(lie_responses_parse(responses, strlen(responses), "m", &r, error));
  assert(r.reasoning.mode == LIE_THINKING_ON && r.reasoning_history_set &&
         r.reasoning.discard_history && r.count == 3 &&
         !strcmp(r.details[1].reasoning_content, "Check."));
  lie_chat_free(&r);
  const char *null_history =
      "{\"model\":\"m\",\"input\":\"continue\",\"reasoning\":{\"preserve_thinking\":null}}";
  assert(!lie_responses_parse(null_history, strlen(null_history), "m", &r, error));
  rejects("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\","
          "\"reasoning_content\":\"bad role\"}]}");
  rejects("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}"
          "],\"reasoning_effort\":\"none\",\"chat_template_kwargs\":{\"enable_"
          "thinking\":true}}");
  rejects("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}"
          "],\"chat_template_kwargs\":{\"enable_thinking\":1}}");
}
int main(void) {
  sampling_presence();
  late_system_tools();
    rejected_parameter();
  reasoning_requests();
  sampling_filters();
  seeded_generation_controls();
  penalty_controls();
  automatic_output_limits();
  lie_chat_request r;
  char error[256];
  const char *sampling =
      "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],"
      "\"temperature\":0.7,\"top_p\":0.8,\"frequency_penalty\":-1,\"presence_"
      "penalty\":1.5,\"seed\":42}";
  lie_chat_request controls;
  char controls_error[256];
  assert(lie_chat_parse(sampling, strlen(sampling), "m", &controls,
                        controls_error));
  assert(controls.generation.temperature == 0.7 &&
         controls.generation.top_p == 0.8 && controls.generation.seed == 42);
  assert(controls.generation.frequency_penalty == -1 &&
         controls.generation.presence_penalty == 1.5);
  lie_chat_free(&controls);
  const char *valid =
      "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hello "
      "€\"}],\"temperature\":0,\"seed\":3,\"stream\":true,\"stream_options\":{"
      "\"include_usage\":true},\"chat_template_kwargs\":{\"enable_thinking\":"
      "false}}";
  assert(lie_chat_parse(valid, strlen(valid), "m", &r, error));
  assert(r.count == 1 && r.max_tokens == 0 && r.stream && r.include_usage);
  assert(r.messages[0].bytes == strlen("hello €") &&
         !strcmp(r.messages[0].content, "hello €"));
  lie_chat_free(&r);
  rejects("{}");
  rejects("{\"model\":\"m\",\"messages\":[]}");
  rejects("[]");
  rejects("null");
  rejects(
      "{\"model\":\"m\",\"messages\":[{\"role\":\"tool\",\"content\":\"x\"}]}");
  rejects("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":"
          "\"\\u0000\"}]}");
  rejects(
      "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":[]}]}");
  const char *empty_tools = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\","
                            "\"content\":\"x\"}],\"tools\":[]}";
  assert(lie_chat_parse(empty_tools, strlen(empty_tools), "m", &r, error));
  lie_chat_free(&r);
  rejects("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}"
          "],\"temperature\":2.1}");
  rejects("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}"
          "],\"stream\":1}");
  rejects("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}"
          "],\"max_tokens\":1048577}");
  rejects("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}"
          "],\"max_tokens\":0}");
  rejects("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}"
          "]}{} ");
  rejects("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":"
          "\"\xff\"}]}");
  assert(!lie_utf8_valid("\xc0\x80", 2, true));
  assert(!lie_utf8_valid("\xed\xa0\x80", 3, true));
  assert(!lie_utf8_valid("\xf4\x90\x80\x80", 4, true));
  assert(!lie_utf8_valid("x\0y", 3, false));
  assert(lie_utf8_valid("x\0y", 3, true));
  assert(lie_utf8_valid("€🙂", 7, true));
  const char raw[] = "A\xf0\x9f\x99\x82\xffZ\xe2";
  const char expected[] = "A🙂�Z�";
  for (size_t split = 0; split < sizeof(raw); ++split) {
    lie_utf8_decoder d = {0};
    char out[128];
    size_t a = 0, b = 0;
    assert(lie_utf8_feed(&d, raw, split, false, out, sizeof(out), &a));
    assert(lie_utf8_feed(&d, raw + split, sizeof(raw) - 1 - split, true,
                         out + a, sizeof(out) - a, &b));
    assert(a + b == strlen(expected) && !memcmp(out, expected, a + b));
  }
    lie_job_info info={.prompt_tokens=9,.output_tokens=8,.finish=LIE_FINISH_STOP,
        .timing_valid=true,.prefill_tokens=9,.prefill_calls=2,.decode_calls=9,
        .prefill_ns=2000000,.decode_ns=4000000};
    char *wire=lie_wire_completion("id","m",12,"\"\n€",5,&info);
    assert(wire); json_object *j=json_tokener_parse(wire), *v, *u;
    assert(j && json_object_object_get_ex(j,"usage",&u));
    assert(json_object_object_get_ex(u,"total_tokens",&v) && json_object_get_int(v)==17);
    assert(json_object_object_get_ex(j,"lie_timings",&u));
    assert(json_object_object_get_ex(u,"prefill_ms",&v) && json_object_get_double(v)==2.0);
    assert(json_object_object_get_ex(u,"decode_ms",&v) && json_object_get_double(v)==4.0);
    assert(json_object_object_get_ex(u,"prefill_tokens_per_second",&v) && json_object_get_double(v)==4500.0);
    assert(json_object_object_get_ex(u,"decode_tokens_per_second",&v) && json_object_get_double(v)==2000.0);
    json_object_put(j); free(wire);
    for (unsigned with_usage=0;with_usage<2;++with_usage) {
        wire=lie_wire_end("id","m",12,&info,with_usage); assert(wire);
        assert((strstr(wire,"\"choices\":[]")!=NULL)==(with_usage!=0));
        const char *timing=strstr(wire,"\"lie_timings\"");
        assert(timing && !strstr(timing+1,"\"lie_timings\"") && strstr(wire,"data: [DONE]\n\n")); free(wire);
    }
    wire=lie_wire_chunk("id","m",12,"x",1,false); assert(wire && !strstr(wire,"lie_timings")); free(wire);
    info.finish=LIE_FINISH_NONE;
    assert(!lie_wire_completion("id","m",12,"",0,&info));
    wire=lie_wire_end("id","m",12,&info,true);
    assert(wire && strstr(wire,"\"error\"") && !strstr(wire,"finish_reason") && !strstr(wire,"\"usage\"") && !strstr(wire,"lie_timings")); free(wire);
    info.finish=LIE_FINISH_BACKEND; strcpy(info.error,"test failure");
    wire=lie_wire_end("id","m",12,&info,false);
    assert(wire && strstr(wire,"test failure") && !strstr(wire,"finish_reason") && !strstr(wire,"lie_timings")); free(wire);
    info.finish=LIE_FINISH_CANCEL;
    assert(!lie_wire_completion("id","m",12,"",0,&info));
    wire=lie_wire_end("id","m",12,&info,true);
    assert(wire && strstr(wire,"cancelled") && !strstr(wire,"lie_timings") && !strstr(wire,"\"usage\"")); free(wire);
    puts("chat parser, UTF-8 boundaries and wire fixtures: PASS (not inference)"); return 0;
}
