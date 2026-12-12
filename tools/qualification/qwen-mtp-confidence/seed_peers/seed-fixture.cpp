// SPDX-License-Identifier: MIT
// Test-only adapter fixture. No device or model calls.
#include "lie/qwen_mtp_length.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdlib>
#include <cstdio>
#include <span>
#include <string>
struct Result { int row=-1; bool batched=false; };
struct Outcome { bool completed=false; std::string error; };
struct Session;
struct DecodeRequest {
    Session *session;
    size_t max_tokens;
    const int *sampler;
    Result *result;
    bool stop_at_eos;
    Outcome *outcome;
};
static bool enabled;
static bool lie_kernel_variant_enabled(bool,const char *) { return enabled; }
static int fail;
static size_t groups;
struct Session {
    int index;
    lie_qwen_mtp_length draft_length_{};
    bool DecodeStep(size_t length,const int &sampler,Result *result,std::string *error,bool stop,bool batch=false) {
        assert(stop && length==128 && sampler==index);
        assert(result->row==-1);
        result->row=index;
        result->batched=batch;
        if(index==fail) { *error="cancelled"; return false; }
        return true;
    }
    static bool DecodeBatchImpl(std::span<const DecodeRequest> requests,std::string *error_msg) {
        const bool seed_serial=std::ranges::any_of(requests,[](const auto& r){
            return !lie_qwen_mtp_length_batch_seeded(&r.session->draft_length_);
        });
        const bool trace_batch=false, auto_target=true, has_mtp=true, vector_mtp=true, ar_serial=false;
#include "adapter.inc"
        ++groups;
        assert(!seed_serial && requests.size()>=2);
        for(const auto& r:requests)
            r.outcome->completed = r.session->DecodeStep(r.max_tokens,*r.sampler,r.result,
                                                        &r.outcome->error,r.stop_at_eos,true);
        return true;
    }
};
static void check(size_t count,unsigned mask,int fault) {
    std::array<Session,8> sessions{};
    std::array<Result,8> results{};
    std::array<Outcome,8> outcomes{};
    std::array<DecodeRequest,8> req{};
    size_t prepared=0;
    for(size_t i=0;i<count;++i) {
        auto &s=sessions[i];
        s.index=int(i);
        lie_qwen_mtp_length_init(&s.draft_length_,2,count);
        if(mask&(1u<<i)) { ++prepared; lie_qwen_mtp_length_observe_ar_token(&s.draft_length_); }
        req[i]={&s,128,&s.index,&results[i],true,&outcomes[i]};
    }
    fail=fault;
    groups=0;
    std::string error;
    (void)Session::DecodeBatchImpl(std::span(req).first(count),&error);
    const bool vector=prepared>=2 && (enabled || prepared==count);
    assert(groups==(vector ? 1U : 0U));
    for(size_t i=0;i<count;++i) {
        assert(results[i].row==int(i));
        assert(results[i].batched==(vector && (mask&(1u<<i))));
        assert(outcomes[i].completed==(int(i)!=fault));
        assert(outcomes[i].error.empty()==outcomes[i].completed);
    }
}
int main(int argc, char **argv) {
    assert(argc==2);
    enabled=std::string(argv[1])=="on";
    assert(enabled || std::string(argv[1])=="off");
    unsigned cases=0;
    for(size_t n=1;n<=8;++n)
        for(unsigned mask=0;mask<(1u<<n);++mask)
            for(int f=-1;f<int(n);++f) {check(n,mask,f); ++cases;}
    printf("isolated adapter dispatch fixture: %u layouts and row failure cases\n",cases);
}
