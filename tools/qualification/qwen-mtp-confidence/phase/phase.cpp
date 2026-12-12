// SPDX-License-Identifier: MIT
// Diagnostic link only. Timers cover host calls including waits already in the provider.
#include "executor.hpp"
#include "lie/hip_qwen_moe_vector.h"
#include "lie/qwen_session_control.h"
#include "lie/gguf.h"
#include "symbols.h"
#include <chrono>
#include <cstdio>
#include <atomic>
using namespace gufo::models::qwen38_flash_next::rocm;
using E=Executor;
using ns=unsigned long long;
static ns now() { return std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Work { ns calls,rows,wall,wide,width; };
struct Invocation {
    ns start,selected,complete,select,rolled,kept,restores,keeps,heads,head_rows;
    ns completed,offers,hits,replayed,unexpected,rounds,other,cache;
    Work target,catchup,body;
    Work *current;
    const lie_qwen_decode_finish_state *state;
    bool drafting;
};
static thread_local Invocation c;
static std::atomic_uint ordinal;
extern "C" void g01_start(size_t selected) {
    c={};
    c.selected=selected;
    c.start=now();
}
extern "C" void g01_end(int ok) {
    ns elapsed=now()-c.start;
    if(!ok||c.state||c.current||c.drafting) ++c.unexpected;
    std::fprintf(stderr,
        "G01_PHASE [%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,"
        "%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu]\n",
        ++ordinal,c.selected,elapsed,c.complete,c.select,c.rolled,c.kept,c.restores,c.keeps,c.heads,c.head_rows,
        c.completed,c.offers,c.hits,c.replayed,c.unexpected,c.rounds,c.other,c.cache,
        c.target.calls,c.target.rows,c.target.wall,c.target.wide,c.target.width,
        c.catchup.calls,c.catchup.rows,c.catchup.wall,c.catchup.wide,c.catchup.width,
        c.body.calls,c.body.rows,c.body.wall,c.body.wide,c.body.width);
    c={};
}
struct Scope {
    Work *prior;
    Work &w;
    ns start;
    template<class T> Scope(Work &phase,std::span<const T> items):prior(c.current),w(phase),start(now()) {
        ++w.calls;
        if(prior) ++c.unexpected;
        c.current=&w;
        for(auto &item:items) w.rows+=item.tokens.size();
    }
    ~Scope() { w.wall+=now()-start; c.current=prior; }
};
#define WRAP(NAME,SIGNATURE) extern "C" bool orig_##NAME SIGNATURE asm("__real_" NAME); \
    extern "C" bool wrap_##NAME SIGNATURE asm("__wrap_" NAME); extern "C" bool wrap_##NAME SIGNATURE
WRAP(TARGET,(const E *e,std::span<const E::BatchItem> items,std::string *msg,uint32_t *plain)) {
    Scope observe(c.target,items);
    return orig_TARGET(e,items,msg,plain);
}
WRAP(MTP,(const E *e,std::span<const E::MtpBatchItem> items,std::string *msg,bool kv)) {
    Scope observe(c.drafting?c.body:c.catchup,items);
    c.cache+=kv;
    return orig_MTP(e,items,msg,kv);
}
WRAP(HEADS,(const E *e,std::span<const E::MtpHeadItem> items,std::string *msg)) {
    ns t=now();
    bool ok=orig_HEADS(e,items,msg);
    c.heads+=now()-t;
    c.head_rows+=items.size();
    return ok;
}
WRAP(SELECT,(const E *e,uint32_t off,uint32_t rows,float *out,std::string *msg)) {
    ns t=now();
    bool ok=orig_SELECT(e,off,rows,out,msg);
    c.select+=now()-t;
    return ok;
}
WRAP(ROLL,(const E *e,Session &s,uint32_t keep,std::string *msg,float *out)) {
    ns t=now();
    bool ok=orig_ROLL(e,s,keep,msg,out);
    ns dt=now()-t;
    if(!c.state||keep!=c.state->keep||keep>c.state->chain_count) ++c.unexpected;
    else if(keep<c.state->chain_count) { c.rolled+=dt; ++c.restores; }
    else { c.kept+=dt; ++c.keeps; }
    return ok;
}
extern "C" {
bool __real_lie_hip_qwen_moe_vector(const lie_qwen_moe_vector_shape *,const void *,const void *,
                                    const void *,const int32_t *,int32_t *,float *,void *);
bool __wrap_lie_hip_qwen_moe_vector(const lie_qwen_moe_vector_shape *s,const void *gate,
    const void *up,const void *x,const int32_t *ids,int32_t *groups,float *out,void *opaque) {
    bool ok=__real_lie_hip_qwen_moe_vector(s,gate,up,x,ids,groups,out,opaque);
    if(c.start&&ok&&s->tokens>8&&s->gated&&s->storage_type==LIE_GGUF_Q4_K&&s->k==2560&&s->m==640&&s->used==10) {
        if(!c.current) ++c.other;
        else {
            auto &w=*c.current;
            if(w.width&&w.width!=s->tokens) ++c.unexpected;
            ++w.wide;
            w.width=s->tokens;
        }
    }
    return ok;
}
bool __real_lie_qwen_batch_complete(lie_qwen_batch_kind,const lie_qwen_batch_completion_row *,
    size_t,const lie_qwen_batch_completion_operations *,void *);
bool __wrap_lie_qwen_batch_complete(lie_qwen_batch_kind kind,const lie_qwen_batch_completion_row *rows,
    size_t count,const lie_qwen_batch_completion_operations *ops,void *ctx) {
    ns t=now();
    bool ok=__real_lie_qwen_batch_complete(kind,rows,count,ops,ctx);
    c.complete+=now()-t;
    return ok;
}
bool __real_lie_qwen_mtp_run_rounds(size_t,const lie_qwen_mtp_round_operations *,void *);
bool __wrap_lie_qwen_mtp_run_rounds(size_t count,const lie_qwen_mtp_round_operations *ops,void *ctx) {
    c.drafting=true;
    ns t=now();
    bool ok=__real_lie_qwen_mtp_run_rounds(count,ops,ctx);
    c.rounds+=now()-t;
    c.drafting=false;
    return ok;
}
lie_status __real_lie_qwen_decode_finish(lie_qwen_session_host *,lie_qwen_mtp_length *,
    lie_qwen_decode_finish_state *,lie_qwen_decode_verify_leaf,void *,lie_qwen_decode_finish_leaf,void *,
    lie_qwen_decode_commit_leaf,void *,lie_error *);
lie_status __wrap_lie_qwen_decode_finish(lie_qwen_session_host *host,lie_qwen_mtp_length *len,
    lie_qwen_decode_finish_state *s,lie_qwen_decode_verify_leaf v,void *vc,lie_qwen_decode_finish_leaf f,void *fc,
    lie_qwen_decode_commit_leaf p,void *pc,lie_error *err) {
    if(c.state) ++c.unexpected;
    c.state=s;
    auto status=__real_lie_qwen_decode_finish(host,len,s,v,vc,f,fc,p,pc,err);
    ++c.completed;
    if(s->speculative) { c.offers+=s->chain_count-1; c.hits+=s->keep-1; }
    c.replayed+=s->correction_replayed;
    c.state=nullptr;
    return status;
}
}
