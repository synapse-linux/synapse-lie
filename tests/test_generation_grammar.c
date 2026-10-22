/* SPDX-License-Identifier: MIT */
/* HOST grammar/token-language/lifetime qualification, NOT-INFERENCE. */
#include "lie/generation_grammar.h"
#include "lie/qwen_chat.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static const char schema[]="{\"type\":\"object\",\"additionalProperties\":false,"
    "\"properties\":{\"edits\":{\"type\":\"array\",\"items\":{\"type\":\"object\","
    "\"properties\":{\"newText\":{\"type\":\"string\"}},\"required\":[\"newText\"],"
    "\"additionalProperties\":false}}},\"required\":[\"edits\"]}";
static lie_grammar_vocabulary *vocabulary(void) {
    uint8_t chars[128];lie_token_piece pieces[129];
    for(unsigned i=0;i<128;++i){chars[i]=(uint8_t)i;pieces[i]=(lie_token_piece){chars+i,1,false};}
    pieces[128]=(lie_token_piece){NULL,0,true};
    lie_vocabulary_description d;lie_vocabulary_description_init(&d);d.pieces=pieces;d.count=129;
    lie_grammar_vocabulary *v=NULL;assert(lie_vocabulary_create(&d,&v)==LIE_GRAMMAR_OK);return v;
}
static lie_generation_grammar *create(bool strict,bool required,bool thinking,
    const lie_tool_syntax *syntax) {
    lie_chat_tool tool={"edit","Edit",schema,strict?"{\"function\":{\"strict\":true}}":"{}"};
    lie_generation_constraints c={.format=LIE_FORMAT_TEXT,.tools=&tool,.tool_count=1,
        .required=required,.parallel=true,.thinking=thinking};
    lie_generation_grammar *g=NULL;lie_error e={{0}};
    lie_status rc=lie_generation_grammar_create(&c,syntax,"</think>",64u*1048576u,&g,&e);
    if(rc!=LIE_OK)fprintf(stderr,"create: %s\n",e.message);
    assert(rc==LIE_OK);return g;
}
static void text(lie_generation_grammar *g,const lie_grammar_vocabulary *v,const char *s) {
    const char *begin=s;
    for(;*s;++s) {
        const uint8_t *mask=NULL;size_t n=0;lie_error e={{0}};
        assert(lie_generation_grammar_mask(g,v,&mask,&n,&e)==LIE_OK && n==129);
        if(!mask[(unsigned char)*s])fprintf(stderr,"rejected byte 0x%02x at %zu in %.100s\n",(unsigned char)*s,(size_t)(s-begin),begin);
        assert(mask[(unsigned char)*s]);
        assert(lie_generation_grammar_accept(g,v,(unsigned char)*s,&e)==LIE_OK);
    }
}
static void syntax_only(const lie_grammar_vocabulary *v) {
    lie_generation_grammar *a=create(false,false,false,NULL),*b=create(false,false,false,NULL);
    text(a,v,"Explanation.\n<tool_call>{\"name\":\"edit\",\"arguments\":{\"edits\":[{\"newText\":");
    const uint8_t *mask=NULL;size_t n;assert(lie_generation_grammar_mask(a,v,&mask,&n,NULL)==LIE_OK);
    assert(!mask['#']&&!mask[128]&&mask['"']);
    assert(lie_generation_grammar_accept(a,v,'#',NULL)==LIE_INVALID);
    text(a,v,"\"# replacement\\n\\\"quoted\\\"\"}]}}</tool_call>");
    assert(lie_generation_grammar_mask(a,v,&mask,&n,NULL)==LIE_OK&&mask[128]);
    /* Non-strict schema errors remain representable for client feedback. */
    text(b,v,"<tool_call>{\"name\":\"edit\",\"arguments\":{\"other\":true}}</tool_call>");
    assert(lie_generation_grammar_mask(b,v,&mask,&n,NULL)==LIE_OK&&mask[128]);
    lie_generation_grammar_close(&a);lie_generation_grammar_close(&b);assert(!a&&!b);
}
static void strict_and_reasoning(const lie_grammar_vocabulary *v) {
    lie_generation_grammar *g=create(true,true,true,NULL);
    text(g,v,"Reasoning with # non-JSON is allowed. </think>\n<tool_call>{\"name\":\"edit\",\"arguments\":{\"edits\":[{\"newText\":");
    const uint8_t *mask=NULL;size_t n;assert(lie_generation_grammar_mask(g,v,&mask,&n,NULL)==LIE_OK);
    assert(mask['"']&&!mask['#']&&!mask[128]);text(g,v,"\"ok\"}]}}</tool_call>");
    assert(lie_generation_grammar_mask(g,v,&mask,&n,NULL)==LIE_OK&&mask[128]);
    lie_generation_grammar_close(&g);
    g=create(true,true,false,lie_qwen_tool_syntax());
    text(g,v,"<tool_call>\n<function=edit>\n<parameter=edits>\n[{\"newText\":");
    assert(lie_generation_grammar_mask(g,v,&mask,&n,NULL)==LIE_OK&&!mask['#']&&mask['"']);
    text(g,v,"\"ok\"}]\n</parameter>\n</function>\n</tool_call>");
    assert(lie_generation_grammar_mask(g,v,&mask,&n,NULL)==LIE_OK&&mask[128]);lie_generation_grammar_close(&g);
}
static void object_and_budget(const lie_grammar_vocabulary *v) {
    lie_generation_constraints c={.format=LIE_FORMAT_JSON_OBJECT};lie_generation_grammar *g=NULL;
    assert(lie_generation_grammar_create(&c,NULL,NULL,1,&g,NULL)==LIE_INVALID&&!g);
    assert(lie_generation_grammar_create(&c,NULL,NULL,64u*1048576u,&g,NULL)==LIE_OK);
    text(g,v,"{\"nested\":[true,false,null,{\"x\":1.5}]}");
    const uint8_t *mask=NULL;size_t n;assert(lie_generation_grammar_mask(g,v,&mask,&n,NULL)==LIE_OK&&mask[128]);
    assert(lie_generation_grammar_bytes(g)>0);lie_generation_grammar_close(&g);
}
int main(void) {
    lie_grammar_vocabulary *v=vocabulary();syntax_only(v);strict_and_reasoning(v);object_and_budget(v);
    lie_vocabulary_release(v);puts("Shared generation grammar: JSON/native tools, reasoning, invalid-value exclusion, independent requests; NOT-INFERENCE");
}
