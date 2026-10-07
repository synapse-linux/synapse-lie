/* SPDX-License-Identifier: MIT */
/* CPU admission/lifetime controls ONLY; no real tokenizer, model or GPU. */
#include "lie/grammar_request.h"
#include <assert.h>
#include <fenv.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
static lie_grammar_request_options options(void) {
    return (lie_grammar_request_options){1,sizeof(lie_grammar_request_options),256,32,4096,8192,4300,1u<<20,1u<<16};
}
static lie_grammar_request *admit(const char *body,lie_status expected) {
    lie_grammar_request_options o=options();lie_grammar_request *p=NULL;lie_error e={0};
    lie_status r=lie_grammar_request_parse(&o,body,strlen(body),&p,&e);
    if(r!=expected)fprintf(stderr,"Unexpected grammar request status %u: %s\n",(unsigned)r,e.message);
    assert(r==expected);assert((p!=NULL)==(expected==LIE_OK));return p;
}
static void spec(const char *body,lie_grammar_kind kind,const char *expected,const char *field) {
    lie_grammar_request *p=admit(body,LIE_OK);const lie_grammar_spec *s=NULL;const char *f=NULL;lie_error e={0};
    assert(lie_grammar_request_get(p,&s,&f,&e)==LIE_OK);
    assert(s && s->kind==kind && s->text_bytes==strlen(expected) && !memcmp(s->text,expected,s->text_bytes));
    assert(!strcmp(f,field));assert(lie_grammar_request_close(&p,&e)==LIE_OK && !p);
}
static void plain(const char *body) {
    lie_grammar_request *p=admit(body,LIE_OK);const lie_grammar_spec *s=NULL;const char *f=NULL;lie_error e={0};
    assert(lie_grammar_request_get(p,&s,&f,&e)==LIE_OK && !s && !f);
    assert(lie_grammar_request_close(&p,&e)==LIE_OK);
}
static void *wrong_owner(void *context) {
    lie_grammar_request *p=context;lie_grammar_request_status status={0};lie_error e={0};
    assert(lie_grammar_request_snapshot(p,&status,&e)==LIE_WRONG_OWNER);
    assert(lie_grammar_request_hold(p,&e)==LIE_WRONG_OWNER);
    assert(lie_grammar_request_close(&p,&e)==LIE_WRONG_OWNER && p==context);return NULL;
}
int main(void) {
    plain("{}");plain("{\"response_format\":{\"type\":\"text\"}}");
    plain("{\"structured_outputs\":{\"regex\":false,\"unknown\":null,\"json_object\":0.0}}");
    spec("{\"response_format\":{\"type\":\"json_object\"},\"guided_regex\":42}",LIE_GRAMMAR_JSON,"","response_format");
    spec("{\"response_format\":{\"type\":\"text\"},\"guided_regex\":\"a+\"}",LIE_GRAMMAR_REGEX,"a+","guided_regex");
    spec("{\"guided_json\":true,\"guided_choice\":[]}",LIE_GRAMMAR_JSON_SCHEMA,"{}","guided_json");
    spec("{\"structured_outputs\":{\"json\":true,\"choice\":[\"A\",\"B\"],\"regex\":false}}",LIE_GRAMMAR_CHOICE,"[\"A\", \"B\"]","structured_outputs");
    spec("{\"structured_outputs\":{\"grammar\":\"root ::= \\\"x\\\"\",\"choice\":false}}",LIE_GRAMMAR_EBNF,"root ::= \"x\"","structured_outputs");
    plain("{\"structured_outputs\":{\"json_object\":[]}}");
    spec("{\"structured_outputs\":{\"json_object\":[1]}}",LIE_GRAMMAR_JSON,"","structured_outputs");
    spec("{\"guided_json\":{\"a\":1,\"b\":2,\"a\":3}}",LIE_GRAMMAR_JSON_SCHEMA,"{\"a\": 3, \"b\": 2}","guided_json");
    spec("{\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"schema\":\"{\\\"a\\\": 1.0}\"}}}",LIE_GRAMMAR_JSON_SCHEMA,"{\"a\": 1.0}","response_format");
    spec("{\"guided_json\":{\"integer\":18446744073709551629,\"neg\":-7,\"zero\":-0}}",LIE_GRAMMAR_JSON_SCHEMA,"{\"integer\": 18446744073709551629, \"neg\": -7, \"zero\": 0}","guided_json");
    spec("{\"guided_json\":{\"a\":0.0001,\"b\":0.00001,\"c\":1e15,\"d\":1e16}}",LIE_GRAMMAR_JSON_SCHEMA,"{\"a\": 0.0001, \"b\": 1e-05, \"c\": 1000000000000000.0, \"d\": 1e+16}","guided_json");
    spec("{\"guided_json\":{\"a\":1.234567890123456789,\"b\":1e999,\"c\":-1e-9999,\"d\":NaN}}",LIE_GRAMMAR_JSON_SCHEMA,"{\"a\": 1.2345678901234567, \"b\": Infinity, \"c\": -0.0, \"d\": NaN}","guided_json");
    spec("{\"guided_choice\":[\"caffè\",\"\\u0000\\n\\uD83D\\uDE42\"]}",LIE_GRAMMAR_CHOICE,"[\"caffè\", \"\\u0000\\n🙂\"]","guided_choice");
    plain("{\"structured_outputs\":{\"json_object\":-1e-9999}}");
    const char *invalid[]={
        "{\"response_format\":false}","{\"guided_json\":false}","{\"guided_json\":\"[]\"}",
        "{\"guided_regex\":\"\"}","{\"guided_choice\":[\"A\",2]}",
        "{\"structured_outputs\":{\"choice\":0,\"json_object\":true}}",
        "{\"structured_outputs\":{\"choice\":[\"A\"],\"unknown\":{}}}",
        "{\"guided_json\":{},\"tools\":[{}],\"tool_choice\":\"\\u00a0REQUIRED\\u3000\"}",
        "{\"guided_json\":{},\"tools\":true,\"tool_choice\":{\"type\":\"\",\"mode\":\"FUNCTION\",\"function\":{}}}",
        "{\"guided_json\":{}} trailing","{\"guided_json\":{\"a\":01}}","{\"guided_json\":\"{\"}"
    };
    for(size_t i=0;i<sizeof(invalid)/sizeof(*invalid);++i)assert(!admit(invalid[i],LIE_INVALID));
    assert(!admit("{\"guided_regex\":\"\\ud800\"}",LIE_UNSUPPORTED));
    lie_grammar_request *p=admit("{\"guided_regex\":\"a\\u0000b\"}",LIE_OK);
    const lie_grammar_spec *s=NULL;const char *field=NULL;lie_error e={0};
    assert(lie_grammar_request_get(p,&s,&field,&e)==LIE_OK && s->text_bytes==3 && !memcmp(s->text,"a\0b",3));
    pthread_t t;assert(!pthread_create(&t,NULL,wrong_owner,p));assert(!pthread_join(t,NULL));
    assert(lie_grammar_request_hold(p,&e)==LIE_OK);
    assert(lie_grammar_request_close(&p,&e)==LIE_INVALID && p);
    assert(lie_grammar_request_release(p,&e)==LIE_OK);
    assert(lie_grammar_request_release(p,&e)==LIE_INVALID);
    lie_grammar_request_status status={0};assert(lie_grammar_request_snapshot(p,&status,&e)==LIE_OK && status.present);
    assert(lie_grammar_request_close(&p,&e)==LIE_OK && !p);
    lie_grammar_request_options o=options();const char *body="{\"guided_regex\":\"12345678\"}";
    o.maximum_spec_bytes=7;assert(lie_grammar_request_parse(&o,body,strlen(body),&p,&e)==LIE_RESOURCE_LIMIT && !p);
    o=options();o.maximum_nodes=1;assert(lie_grammar_request_parse(&o,body,strlen(body),&p,&e)==LIE_RESOURCE_LIMIT && !p);
    o=options();o.metadata_budget_bytes=1;size_t bytes=0;assert(lie_grammar_request_plan(&o,&bytes,&e)==LIE_RESOURCE_LIMIT);
    int rounding=fegetround();assert(rounding!=-1 && !fesetround(FE_DOWNWARD));
    assert(!admit("{\"guided_json\":{\"x\":1.5}}",LIE_UNSUPPORTED));assert(!fesetround(rounding));
    puts("Original grammar request CPU admission controls passed; no model or GPU evidence");return 0;
}
