/* SPDX-License-Identifier: MIT */
/* Shared native frontend -> immutable tool/reasoning composition -> request
 * grammar. GPU providers retain ownership of logits and numerical sampling. */
#include "lie/generation_grammar.h"
#include "lie/grammar_composition.h"
#include "lie/schema_frontend.h"
#include "lie/tool_format.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef union { max_align_t alignment; size_t bytes; } allocation;
typedef struct {
    lie_grammar_composition *owner;
    lie_composition_view view;
    lie_grammar_program *program;
} combined;
struct lie_generation_grammar {
    size_t budget,bytes;
    lie_grammar_allocator allocator;
    lie_schema_frontend_output schemas[LIE_CHAT_MAX_TOOLS+1];
    size_t schema_count;
    combined tools,reasoning;
    lie_grammar_program *program;
    lie_grammar_state *state;
    lie_grammar_mask_cache *cache;
    const lie_grammar_vocabulary *vocabulary;
    bool stop_only;
};
static lie_status fail(lie_error *e,lie_status s,const char *text) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",text);
    return s;
}
static void *allocate(void *context,size_t n) {
    lie_generation_grammar *g=context;
    if(n>SIZE_MAX-sizeof(allocation)||n+sizeof(allocation)>g->budget-g->bytes)return NULL;
    allocation *p=malloc(n+sizeof(*p));if(!p)return NULL;
    p->bytes=n+sizeof(*p);g->bytes+=p->bytes;return p+1;
}
static void release(void *context,void *ptr) {
    if(!ptr)return;
    lie_generation_grammar *g=context;allocation *p=(allocation *)ptr-1;
    g->bytes-=p->bytes;free(p);
}
static lie_grammar_predicates origin(const combined *c,uint32_t id,uint32_t *mapped) {
    lie_grammar_description d;
    if(id>=c->view.grammar.lexeme_count||
       lie_grammar_program_describe(c->view.lexemes[id].program,&d)!=LIE_GRAMMAR_OK)
        return (lie_grammar_predicates){0};
    *mapped=c->view.lexemes[id].index;return d.predicates;
}
static bool allows(const void *ctx,uint32_t id,uint8_t b) {
    uint32_t mapped=0;lie_grammar_predicates p=origin(ctx,id,&mapped);
    return p.allows&&p.allows(p.context,mapped,b);
}
static lie_grammar_status advance(const void *ctx,uint32_t id,const uint8_t *in,
    size_t bytes,uint8_t b,uint8_t *out,size_t capacity,size_t *length,bool *prefix,bool *complete) {
    uint32_t mapped=0;lie_grammar_predicates p=origin(ctx,id,&mapped);
    return p.advance?p.advance(p.context,mapped,in,bytes,b,out,capacity,length,prefix,complete):LIE_GRAMMAR_PREDICATE;
}
static lie_grammar_status canonical(const void *ctx,uint32_t id,uint8_t *out,
    size_t *length,size_t capacity,size_t work) {
    uint32_t mapped=0;lie_grammar_predicates p=origin(ctx,id,&mapped);
    return p.canonical?p.canonical(p.context,mapped,out,length,capacity,work):LIE_GRAMMAR_PREDICATE;
}
static lie_status finish(lie_generation_grammar *g,combined *c,lie_error *e) {
    if(lie_composition_describe(c->owner,&c->view)!=LIE_COMPOSITION_OK)
        return fail(e,LIE_INVALID,"Invalid combined generation grammar");
    lie_grammar_description d=c->view.grammar;d.allocator=g->allocator;
    if(d.lexeme_count)d.predicates=(lie_grammar_predicates){c,allows,advance,canonical};
    if(lie_grammar_program_create(&d,&c->program)!=LIE_GRAMMAR_OK)
        return fail(e,LIE_RESOURCE_LIMIT,"Generation grammar publication failed");
    g->program=c->program;g->stop_only=c->view.stop_only_when_complete;return LIE_OK;
}
static lie_status compile(lie_generation_grammar *g,const char *json,bool strict,
    bool object_only,const lie_tool_syntax *syntax,lie_grammar_program **out,lie_error *e) {
    lie_json_value *tree=NULL;
    if(!object_only&&(!json||lie_json_value_parse(json,strlen(json),NULL,NULL,&tree,NULL,NULL)!=LIE_JSON_VALUE_OK))
        return fail(e,LIE_INVALID,"Invalid generation schema JSON");
    lie_schema_frontend_description d;lie_schema_frontend_description_init(&d);d.allocator=g->allocator;
    lie_schema_frontend *f=NULL;lie_schema_frontend_error detail;
    lie_schema_frontend_status status=lie_schema_frontend_create(&d,&f,&detail);
    lie_schema_frontend_output *result=g->schemas+g->schema_count;
    if(status==LIE_FRONTEND_OK)status=syntax?
        lie_schema_frontend_compile_parameters(f,tree,strict,syntax,result,&detail):
        lie_schema_frontend_compile(f,tree,strict,object_only,result,&detail);
    lie_schema_frontend_release(f);lie_json_value_release(tree);
    if(status!=LIE_FRONTEND_OK)return fail(e,status==LIE_FRONTEND_RESOURCE?LIE_RESOURCE_LIMIT:LIE_UNSUPPORTED,
        "Generation schema is unsupported or exceeds its compilation budget");
    *out=result->compilation.program;g->schema_count++;return LIE_OK;
}
static void mask_release(void *ctx,void *p) {release(ctx,p);}
void lie_generation_grammar_close(lie_generation_grammar **ptr) {
    if(!ptr||!*ptr)return;
    lie_generation_grammar *g=*ptr;
    lie_mask_cache_release(g->cache);lie_grammar_state_release(g->state);
    lie_grammar_program_release(g->reasoning.program);lie_composition_release(g->reasoning.owner);
    lie_grammar_program_release(g->tools.program);lie_composition_release(g->tools.owner);
    for(size_t i=0;i<g->schema_count;++i)lie_schema_frontend_output_release(g->schemas+i);
    free(g);*ptr=NULL;
}
lie_status lie_generation_grammar_create(const lie_generation_constraints *o,
    const lie_tool_syntax *syntax,const char *close,size_t budget,
    lie_generation_grammar **out,lie_error *e) {
    if(!o||!out||*out||budget<sizeof(lie_generation_grammar)||o->tool_count>LIE_CHAT_MAX_TOOLS||
       (o->tool_count&&!o->tools)||o->required>1||o->parallel>1||o->thinking>1||
       (o->thinking&&(!close||!*close))||o->format>LIE_FORMAT_JSON_SCHEMA)
        return fail(e,LIE_INVALID,"Invalid generation grammar admission");
    lie_generation_grammar *g=calloc(1,sizeof(*g));if(!g)return LIE_RESOURCE_LIMIT;
    g->budget=budget;g->bytes=sizeof(*g);g->allocator=(lie_grammar_allocator){g,allocate,release};
    lie_status rc=LIE_OK;lie_tool_format_plan plan;lie_tool_format_plan_init(&plan);
    rc=lie_tool_format_select(o->tools,o->tool_count,o->required,syntax,LIE_TOOL_FORMAT_AUTO,&plan,e);
    if(rc!=LIE_OK)goto failed;
    bool plain=o->format==LIE_FORMAT_TEXT;
    rc=compile(g,o->schema_json,o->strict,plain||o->format==LIE_FORMAT_JSON_OBJECT,NULL,&g->program,e);
    if(rc!=LIE_OK)goto failed;
    g->stop_only=true;
    lie_composition_description d;lie_composition_description_init(&d);d.allocator=g->allocator;
    if(o->tool_count) {
        lie_grammar_program *base=g->program;lie_composition_tool tools[LIE_CHAT_MAX_TOOLS];
        lie_grammar_program *generic=plain?base:NULL;
        for(size_t i=0;i<o->tool_count;++i) {
            lie_grammar_program *arguments=NULL;
            if(lie_tool_format_strict(&plan,i))
                rc=compile(g,o->tools[i].parameters_json,true,false,
                    plan.format==LIE_TOOL_FORMAT_NATIVE?syntax:NULL,&arguments,e);
            else {
                if(!generic)rc=compile(g,NULL,false,true,NULL,&generic,e);
                arguments=generic;
            }
            if(rc!=LIE_OK)goto failed;
            tools[i]=(lie_composition_tool){(const uint8_t *)o->tools[i].name,strlen(o->tools[i].name),arguments};
        }
        lie_composition_status s=plan.format==LIE_TOOL_FORMAT_NATIVE?
            lie_composition_native_tools(&d,base,plain,tools,o->tool_count,o->required,o->parallel,syntax,&g->tools.owner):
            lie_composition_tools(&d,base,plain,tools,o->tool_count,o->required,o->parallel,&g->tools.owner);
        if(s!=LIE_COMPOSITION_OK){rc=fail(e,LIE_RESOURCE_LIMIT,"Tool grammar composition failed");goto failed;}
        rc=finish(g,&g->tools,e);if(rc!=LIE_OK)goto failed;
    } else if(plain) {rc=fail(e,LIE_INVALID,"A plain reply without tools needs no grammar");goto failed;}
    if(o->thinking) {
        if(lie_composition_reasoning_marker(&d,g->program,g->stop_only,close,strlen(close),&g->reasoning.owner)!=LIE_COMPOSITION_OK) {
            rc=fail(e,LIE_RESOURCE_LIMIT,"Reasoning grammar composition failed");goto failed;
        }
        rc=finish(g,&g->reasoning,e);if(rc!=LIE_OK)goto failed;
    }
    if(lie_grammar_start(g->program,&g->state)!=LIE_GRAMMAR_OK||
       lie_mask_cache_create(g->program,16,g->allocator,mask_release,g,&g->cache)!=LIE_GRAMMAR_OK) {
        rc=fail(e,LIE_RESOURCE_LIMIT,"Generation grammar state admission failed");goto failed;
    }
    *out=g;return LIE_OK;
failed:lie_generation_grammar_close(&g);return rc;
}
/* Conservative transition interning: a live predicate span is traversed
 * directly, preserving numeric/string semantics without assuming cacheability. */
static bool cacheable(const void *ctx,const lie_grammar_state *state) {
    (void)ctx;
    for(size_t i=0;i<lie_grammar_state_count(state);++i) {
        lie_grammar_frame f;if(lie_grammar_state_frame(state,i,&f)!=LIE_GRAMMAR_OK)return false;
        if(f.symbol_count&&(f.symbols[0]&LIE_GRAMMAR_LEXEME))return false;
    }
    return true;
}
lie_status lie_generation_grammar_mask(lie_generation_grammar *g,
    const lie_grammar_vocabulary *v,const uint8_t **out,size_t *count,lie_error *e) {
    if(!g||!v||!out||!count||(g->vocabulary&&g->vocabulary!=v))return LIE_INVALID;
    void *payload=NULL;lie_grammar_status s=lie_mask_cache_find(g->cache,g->state,&payload);
    size_t n=lie_vocabulary_size(v);
    if(s!=LIE_GRAMMAR_OK)return fail(e,LIE_RESOURCE_LIMIT,"Generation grammar cache lookup failed");
    if(!payload) {
        uint8_t *mask=allocate(g,n);if(!mask)return LIE_RESOURCE_LIMIT;
        lie_vocabulary_query query;lie_vocabulary_query_init(&query);query.cache_transitions=cacheable;
        s=lie_vocabulary_allowed(v,g->program,g->state,g->stop_only,&query,mask,n,NULL);
        if(s==LIE_GRAMMAR_OK)s=lie_mask_cache_publish(g->cache,g->state,mask,&payload);
        if(s!=LIE_GRAMMAR_OK){release(g,mask);return fail(e,LIE_RESOURCE_LIMIT,"Generation grammar token mask failed");}
    }
    g->vocabulary=v;*out=payload;*count=n;return LIE_OK;
}
lie_status lie_generation_grammar_accept(lie_generation_grammar *g,
    const lie_grammar_vocabulary *v,uint32_t token,lie_error *e) {
    if(!g||!v||(g->vocabulary&&g->vocabulary!=v))return LIE_INVALID;
    lie_grammar_state *next=NULL;lie_grammar_status s=lie_vocabulary_accept(v,g->program,g->state,token,&next);
    if(s!=LIE_GRAMMAR_OK)return fail(e,s==LIE_GRAMMAR_NO_TOKEN?LIE_INVALID:LIE_RESOURCE_LIMIT,
        "Selected token violates generation grammar");
    lie_grammar_state_release(g->state);g->state=next;g->vocabulary=v;return LIE_OK;
}
size_t lie_generation_grammar_bytes(const lie_generation_grammar *g) {return g?g->bytes:0;}
