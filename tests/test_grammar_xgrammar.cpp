/* SPDX-License-Identifier: MIT */
/* Real original XGrammar, synthetic CPU vocabulary/control only. No model
 * forward, original checkpoint tokenizer, CUDA, memory fit or performance. */
#include "lie/grammar_constraint.h"
#include <xgrammar/xgrammar.h>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <pthread.h>
#include <string>
#include <vector>
static void require(lie_status r,const lie_error &e) {if(r!=LIE_OK)std::fprintf(stderr,"%d %s\n",r,e.message);assert(r==LIE_OK);}
static lie_grammar_constraint *make(lie_grammar_constraint_compiler *c,int32_t think=-1) {
    const char *text="root ::= \"a\" \"b\"";
    lie_grammar_spec spec={LIE_GRAMMAR_EBNF,text,std::strlen(text)};
    lie_grammar_constraint_options o={1,sizeof(o),16,think,1u<<20};lie_grammar_constraint *g=nullptr;lie_error e={};
    require(lie_grammar_constraint_create(c,&spec,&o,&g,&e),e);return g;
}
static bool allowed(const lie_grammar_constraint_window &w,uint32_t row,uint32_t token) {
    return ((uint32_t)w.bits[(size_t)row*w.words+token/32]>>(token%32))&1;
}
static void *wrong_owner(void *context) {
    lie_grammar_constraint_status s={};lie_error e={};assert(lie_grammar_constraint_snapshot((lie_grammar_constraint *)context,&s,&e)==LIE_WRONG_OWNER);return nullptr;
}
int main() {
    xgrammar::TokenizerInfo info({"a","b","x","</think>"," ","\n","?","<eos>"},xgrammar::VocabType::RAW,8,std::vector<int32_t>{7});
    std::string serialized=info.SerializeJSON();lie_error e={};lie_grammar_constraint_compiler *compiler=nullptr;
    lie_grammar_constraint_compiler_options c={1,sizeof(c),8,serialized.data(),serialized.size(),1u<<20,2u<<20};
    require(lie_grammar_constraint_compiler_create(&c,&compiler,&e),e);
    const int32_t stop_ids[]={7},wrong_stop_ids[]={2};
    require(lie_grammar_constraint_compiler_stops(compiler,stop_ids,1,&e),e);
    assert(lie_grammar_constraint_compiler_stops(compiler,wrong_stop_ids,1,&e)==LIE_INVALID);
    auto g=make(compiler);lie_grammar_constraint_window w={};
    const int32_t tokens[]={0,0,0,1,7,2},parents[]={-1,0,0,1,3,2};
    require(lie_grammar_constraint_prepare(g,tokens,parents,6,&w,&e),e);
    require(lie_grammar_constraint_window_validate(g,&w,&e),e);lie_grammar_constraint_window stale=w;
    assert(w.rows==4 && w.constrained_rows==4 && w.words==1);
    for(uint32_t i=0;i<4;++i)assert(w.indices[i]==i);
    assert(w.parents[0]==-1 && w.parents[1]==0 && w.parents[2]==0 && w.parents[3]==1);
    assert(allowed(w,0,0) && allowed(w,1,1) && allowed(w,2,1) && allowed(w,3,7));
    /* DFS rollback restored the matcher to its initial state. */
    const int32_t one[]={0},root[]={-1};require(lie_grammar_constraint_prepare(g,one,root,1,&w,&e),e);
    assert(lie_grammar_constraint_window_validate(g,&stale,&e)==LIE_INVALID);require(lie_grammar_constraint_window_validate(g,&w,&e),e);
    lie_grammar_constraint_window changed=w;changed.rows+=1;assert(lie_grammar_constraint_window_validate(g,&changed,&e)==LIE_INVALID);
    assert(w.rows==1 && w.constrained_rows==1 && allowed(w,0,0) && !allowed(w,0,1));
    lie_grammar_constraint_window unchanged=w;const int32_t bad_parent[]={-1,1};const int32_t two[]={0,0};
    assert(lie_grammar_constraint_prepare(g,two,bad_parent,2,&w,&e)==LIE_INVALID);assert(!std::memcmp(&w,&unchanged,sizeof(w)));
    require(lie_grammar_constraint_hold(g,&e),e);assert(lie_grammar_constraint_close(&g,&e)==LIE_INVALID);require(lie_grammar_constraint_release(g,&e),e);
    assert(lie_grammar_constraint_compiler_close(&compiler,&e)==LIE_INVALID);
    pthread_t thread;assert(!pthread_create(&thread,nullptr,wrong_owner,g));assert(!pthread_join(thread,nullptr));
    const int32_t accepted[]={0,1,7,2};require(lie_grammar_constraint_advance(g,accepted,4,&e),e);
    lie_grammar_constraint_status status={};require(lie_grammar_constraint_snapshot(g,&status,&e),e);
    assert(status.finished && status.advanced_tokens==3 && !status.external_matcher_exact_bytes_known);
    require(lie_grammar_constraint_prepare(g,tokens,parents,6,&w,&e),e);assert(w.rows==6 && !w.constrained_rows && !w.bits);
    require(lie_grammar_constraint_close(&g,&e),e);
    g=make(compiler,3);
    const int32_t thinking[]={0,2,3,0,1,7},chain[]={-1,0,1,2,3,4};
    require(lie_grammar_constraint_prepare(g,thinking,chain,6,&w,&e),e);
    assert(w.rows==5 && w.constrained_rows==3 && w.indices[0]==2 && w.indices[1]==3 && w.indices[2]==4);
    assert(allowed(w,0,0) && allowed(w,1,1) && allowed(w,2,7));
    require(lie_grammar_constraint_snapshot(g,&status,&e),e);assert(!status.active);
    const int32_t ignored[]={2,2};require(lie_grammar_constraint_advance(g,ignored,2,&e),e);
    const int32_t enter[]={3,0};require(lie_grammar_constraint_advance(g,enter,2,&e),e);
    const int32_t rejected[]={2};assert(lie_grammar_constraint_advance(g,rejected,1,&e)==LIE_BACKEND_FAILED);
    require(lie_grammar_constraint_snapshot(g,&status,&e),e);assert(status.active && status.failed && status.advanced_tokens==4);
    assert(lie_grammar_constraint_prepare(g,one,root,1,&w,&e)==LIE_BACKEND_FAILED);require(lie_grammar_constraint_close(&g,&e),e);
    /* Concrete Stream integration prunes EOS draft before any forward. */
    g=make(compiler);const int32_t prompt[]={2};lie_stream *stream=nullptr;
    lie_stream_options so={1,sizeof(so),1,8,3,8,1,1,prompt,nullptr,nullptr,1u<<20};
    require(lie_stream_create(&so,&stream,&e),e);require(lie_stream_start(stream,1,&e),e);
    require(lie_stream_take(stream,one,1,nullptr,0,2,&e),e);
    const int32_t draft[]={0,1,7};require(lie_stream_propose(stream,draft,3,&e),e);
    uint32_t failed=99;require(lie_grammar_constraint_stream_prepare(g,stream,&w,&failed,&e),e);assert(!failed && w.rows==3);
    const int32_t *pending;uint32_t rows;require(lie_stream_window(stream,&pending,&rows,&e),e);assert(rows==3 && pending[1]==0 && pending[2]==1);
    assert(lie_grammar_constraint_advance(g,rejected,1,&e)==LIE_BACKEND_FAILED);
    require(lie_stream_close(&stream,&e),e);require(lie_grammar_constraint_close(&g,&e),e);
    /* Counted choice JSON: escapes normalize to original literal alternatives. */
    const char *choice="[\"a\", \"\\u0062\"]";lie_grammar_spec spec={LIE_GRAMMAR_CHOICE,choice,std::strlen(choice)};
    lie_grammar_constraint_options options={1,sizeof(options),16,-1,1u<<20};
    require(lie_grammar_constraint_create(compiler,&spec,&options,&g,&e),e);
    require(lie_grammar_constraint_prepare(g,one,root,1,&w,&e),e);assert(allowed(w,0,0) && allowed(w,0,1));require(lie_grammar_constraint_close(&g,&e),e);
    for(const char *invalid:{"[]","[\"\"]","[true]","[\"a\",]","[\"\\ud800\"]","[\"a\"]x"}) {
        spec={LIE_GRAMMAR_CHOICE,invalid,std::strlen(invalid)};assert(lie_grammar_constraint_create(compiler,&spec,&options,&g,&e)!=LIE_OK);assert(!g);
    }
    lie_grammar_constraint_compiler_status cs={};require(lie_grammar_constraint_compiler_snapshot(compiler,&cs,&e),e);
    assert(!cs.constraints && cs.max_threads==8 && cs.cache_limit_bytes==(256u<<20) && !cs.external_runtime_exact_bytes_known);
    require(lie_grammar_constraint_compiler_close(&compiler,&e),e);assert(!compiler);
}
