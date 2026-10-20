// SPDX-License-Identifier: MIT
// Original donor differential, bounded ownership and adversarial state/spans.
#include "lie/qwen_prompt_lookup.h"
#include "qwen_prompt_lookup_fixture.hpp"
#include "third_party/gufo-mtp-a38917ab/prompt_lookup.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <vector>
using Reference=gufo::models::qwen38_flash_next::PromptLookup;
// Minimal test-only facts around the original upstream AppendLookup body.
// No model forward, logits, neural sampling or copied engine is linked here.
using PromptLookup=Reference;
namespace sampling {using TokenId=std::uint32_t;}
struct MtpProposal {
    sampling::TokenId ids[1]{},token{};
    float probabilities[1]{},probability{};
    std::size_t size{};
};
struct PendingDecode {
    std::vector<std::int32_t> chain;
    std::vector<MtpProposal> proposals;
    std::size_t lookup_cap{},lookup_start{},width{77};
    std::uint32_t lookup{};
    bool sampled{};
};
struct StopFacts {
    std::int32_t stop_token{-1};
    std::vector<std::int32_t> inspected;
    std::size_t fail_at{};
    bool IsStopToken(std::int32_t token){inspected.push_back(token);return token==stop_token;}
};
struct LookupDonorCopyFixture {
    Reference lookup_;
    std::vector<std::int32_t> tokens_;
    StopFacts facts_;
    StopFacts *model_{&facts_};
    bool AppendLookup(PendingDecode&,bool,std::size_t);
};
#include "third_party/gufo-mtp-a38917ab/append_lookup.inc"
static lie_status stop_fact(void *context,std::int32_t token,bool *out,lie_error*) {
    auto& f=*static_cast<StopFacts*>(context);
    const bool result=f.IsStopToken(token);
    if(f.fail_at&&f.inspected.size()==f.fail_at)return LIE_BACKEND_FAILED;
    *out=result;return LIE_OK;
}
static bool fail_allocation;
static std::size_t allocations;
extern "C" void *__real_calloc(std::size_t,std::size_t);
extern "C" void *__wrap_calloc(std::size_t n,std::size_t bytes){
    ++allocations;return fail_allocation?nullptr:__real_calloc(n,bytes);
}
static std::uint32_t random_step(std::uint32_t&r){return r=r*1664525u+1013904223u;}
static void states(const Reference&a,const LiePromptLookupFixture&b){
    const auto x=a.Save();const auto y=b.Save();
    assert(x.resume==y.resume&&x.request_start==y.request_start);
    assert(a.IndexedTokens()==b.IndexedTokens());
}
static std::size_t compare(const Reference&a,const LiePromptLookupFixture&b,
    const std::vector<std::int32_t>&history,const std::vector<std::int32_t>&tail){
    for(auto minimum:{3u,5u,12u,24u,64u,65u}){
        const auto x=a.Find(history,tail,minimum);const auto y=b.Find(history,tail,minimum);
        assert(x.start==y.start&&x.length==y.length);
    }
    return 6;
}
static std::size_t differential(){
    std::size_t decisions=0;
    for(unsigned pattern=0;pattern<5;++pattern)for(bool sampled:{false,true}){
        Reference a;LiePromptLookupFixture b;
        std::vector<std::int32_t> history,tail;
        std::uint32_t random=0x17b31233u+pattern;
        for(unsigned cycle=0;cycle<2500;++cycle){
            if(cycle%73==0){a.Clear();b.Clear();history.clear();}
            if(cycle%37==0){a.BeginRequest();b.BeginRequest();}
            if(cycle%9==0){assert(a.Step(history.size())==b.Step(history.size()));}
            auto n=4u+random_step(random)%25u;
            for(unsigned i=0;i<n;++i){
                auto x=random_step(random);
                std::int32_t token=static_cast<std::int32_t>(x&0x1fffffu);
                if(pattern==0)token=static_cast<std::int32_t>(x%17u);
                if(pattern==1)token=static_cast<std::int32_t>(history.size()%32u);
                if(pattern==2)token=static_cast<std::int32_t>(x%1024u);
                if(pattern==3)token=0;
                history.push_back(token);
            }
            if(cycle%3==0&&history.size()>80){
                auto at=random_step(random)%(history.size()-65u);
                auto keep=12u+random_step(random)%40u;
                std::vector<std::int32_t> copy(history.begin()+at,history.begin()+at+keep);
                history.insert(history.end(),copy.begin(),copy.end());
                tail.assign(history.begin()+at+keep,history.begin()+at+keep+7);
            }else{
                tail.clear();for(unsigned i=0;i<7;++i)tail.push_back(static_cast<std::int32_t>(random_step(random)%64u));
            }
            a.Extend(history,sampled);b.Extend(history,sampled);states(a,b);
            decisions+=compare(a,b,history,tail);
            const auto match=a.Find(history,tail);
            if(match.length){
                auto proposed=std::min<std::size_t>(7,a.IndexedTokens()-match.start);
                auto accepted=proposed?random_step(random)%(proposed+1):0;
                a.Observe(match.start,proposed,accepted);b.Observe(match.start,proposed,accepted);states(a,b);
            }
            if(cycle%17==0){
                Reference restored;LiePromptLookupFixture owned;
                const auto saved=a.Save();assert(Reference::Valid(saved,history.size()));
                restored.Restore(saved);owned.Restore({saved.resume,saved.request_start});
                restored.Extend(history,sampled);owned.Extend(history,sampled);states(restored,owned);
                decisions+=compare(restored,owned,history,tail);
            }
            if(cycle%29==0&&history.size()>20){
                history.resize(history.size()-13);history.back()^=123;
                a.Extend(history,sampled);b.Extend(history,sampled);states(a,b);
                decisions+=compare(a,b,history,tail);
            }
        }
    }
    return decisions;
}
static void capacities(){
    for(auto capacity:{512u,1024u,8192u,32768u,131072u,1048576u}){
        std::vector<std::int32_t> history(capacity-8u),tail(7);
        std::iota(history.begin(),history.end(),1);
        std::copy(history.begin()+32,history.begin()+39,tail.begin());
        Reference a;LiePromptLookupFixture b(capacity);
        a.Extend(history);b.Extend(history);states(a,b);compare(a,b,history,tail);
        auto before=allocations;b.Clear();b.Extend(history);compare(a,b,history,tail);
        assert(allocations==before); // Full-context index and clear allocate nothing.
    }
}
static void validation_and_lifetimes(){
    lie_qwen_prompt_lookup *p=nullptr;lie_error error{};std::size_t bytes=0;
    assert(!lie_qwen_prompt_lookup_plan(0,&bytes));
    assert(!lie_qwen_prompt_lookup_plan(LIE_QWEN_LOOKUP_MAX_TOKENS+1,&bytes));
    assert(lie_qwen_prompt_lookup_plan(32,&bytes));
    assert(lie_qwen_prompt_lookup_open(32,bytes-1,&p,&error)==LIE_RESOURCE_LIMIT&&!p&&error.message[0]);
    fail_allocation=true;
    assert(lie_qwen_prompt_lookup_open(32,bytes,&p,&error)==LIE_RESOURCE_LIMIT&&!p);
    fail_allocation=false;
    assert(lie_qwen_prompt_lookup_open(32,bytes,&p,&error)==LIE_OK&&p);
    assert(lie_qwen_prompt_lookup_owned_bytes(p)==bytes);
    auto *same=p;assert(lie_qwen_prompt_lookup_open(32,bytes,&p,&error)==LIE_INVALID&&p==same);
    std::int32_t tokens[32];std::iota(std::begin(tokens),std::end(tokens),0);
    auto before=allocations;fail_allocation=true;
    assert(lie_qwen_prompt_lookup_extend(p,tokens,16,false,&error)==LIE_OK);
    bool eligible=true;
    assert(lie_qwen_prompt_lookup_step(p,16,&eligible,&error)==LIE_OK&&!eligible);
    assert(lie_qwen_prompt_lookup_step(p,17,&eligible,&error)==LIE_OK&&eligible);
    lie_qwen_prompt_lookup_state state,after;
    assert(lie_qwen_prompt_lookup_save(p,&state,&error)==LIE_OK);
    assert(!lie_qwen_prompt_lookup_state_valid({UINT32_MAX,17},16));
    assert(lie_qwen_prompt_lookup_restore(p,{UINT32_MAX,17},16,&error)==LIE_INVALID);
    assert(lie_qwen_prompt_lookup_save(p,&after,&error)==LIE_OK);
    assert(state.resume==after.resume&&state.request_start==after.request_start&&lie_qwen_prompt_lookup_indexed(p)==16);
    tokens[16]=-1;
    assert(lie_qwen_prompt_lookup_extend(p,tokens,17,false,&error)==LIE_INVALID&&lie_qwen_prompt_lookup_indexed(p)==16);
    tokens[16]=2097152;
    assert(lie_qwen_prompt_lookup_extend(p,tokens,17,false,&error)==LIE_INVALID&&lie_qwen_prompt_lookup_indexed(p)==16);
    tokens[16]=16;
    lie_qwen_prompt_lookup_match match{0x12345678,0x98765432};
    std::int32_t bad_tail[3]={-1,1,2};
    assert(lie_qwen_prompt_lookup_find(p,tokens,16,bad_tail,3,12,&match,&error)==LIE_INVALID);
    assert(match.start==0x12345678&&match.length==0x98765432);
    assert(lie_qwen_prompt_lookup_find(p,tokens,15,nullptr,0,12,&match,&error)==LIE_INVALID);
    assert(lie_qwen_prompt_lookup_observe(p,31,2,0,&error)==LIE_INVALID);
    assert(lie_qwen_prompt_lookup_observe(p,0,1,2,&error)==LIE_INVALID);
    assert(lie_qwen_prompt_lookup_restore(p,state,32,&error)==LIE_OK);
    assert(lie_qwen_prompt_lookup_extend(p,tokens,32,true,&error)==LIE_OK&&lie_qwen_prompt_lookup_indexed(p)==16);
    assert(allocations==before);fail_allocation=false;
    lie_qwen_prompt_lookup_close(&p);assert(!p);lie_qwen_prompt_lookup_close(&p);
}
static std::size_t copy_plans(){
    std::size_t cases=0;
    for(bool sampled:{false,true})for(unsigned tail_count=1;tail_count<=3;++tail_count){
        LookupDonorCopyFixture donor;LiePromptLookupFixture owned;
        donor.tokens_.resize(100);std::iota(donor.tokens_.begin(),donor.tokens_.end(),5000);
        for(int i=0;i<11;++i)donor.tokens_.push_back(200+i);
        const auto boundary=donor.tokens_.size();
        donor.lookup_.BeginRequest();owned.BeginRequest();
        assert(donor.lookup_.Step(boundary)==owned.Step(boundary));
        for(int i=0;i<24;++i)donor.tokens_.push_back(5000+i);
        donor.lookup_.Extend(donor.tokens_,sampled);owned.Extend(donor.tokens_,sampled);
        std::vector<std::int32_t> tail;for(unsigned i=0;i<tail_count;++i)tail.push_back(5024+i);
        for(unsigned cap=0;cap<=8;++cap)for(unsigned minimum:{1u,3u,7u})
        for(bool stop_at_eos:{false,true})for(int stop_case=-1;stop_case<=7;++stop_case){
            auto stop_token=stop_case<0?-1:stop_case==0?tail.back():tail.back()+stop_case;
            donor.facts_={};donor.facts_.stop_token=stop_token;
            PendingDecode pending;pending.chain=tail;pending.lookup_cap=cap;pending.sampled=sampled;
            const auto copied=donor.AppendLookup(pending,stop_at_eos,minimum);
            StopFacts facts;facts.stop_token=stop_token;
            lie_qwen_prompt_copy_plan plan{0xdeadbeef,0x12345678,0x98765432,true};
            assert(lie_qwen_prompt_lookup_copy_plan(owned.native(),donor.tokens_.data(),donor.tokens_.size(),
                tail.data(),tail.size(),cap,minimum,sampled,stop_at_eos,stop_fact,&facts,&plan,nullptr)==LIE_OK);
            assert(copied==(plan.copied>0));assert(plan.copied==pending.lookup);
            assert(facts.inspected==donor.facts_.inspected);
            if(copied){
                assert(plan.width==pending.width&&plan.source_start==pending.lookup_start);
                assert(pending.chain.size()==tail.size()+plan.copied);
                for(unsigned i=0;i<plan.copied;++i)
                    assert(pending.chain[tail.size()+i]==donor.tokens_[plan.source_start+i]);
                assert(plan.includes_stop==(stop_at_eos&&pending.chain.back()==stop_token));
                assert(pending.proposals.size()==(sampled?plan.copied:0));
                for(const auto& q:pending.proposals)
                    assert(q.size==1&&q.probability==1&&q.probabilities[0]==1&&q.token==q.ids[0]);
            }else assert(plan.width==tail.size()&&!plan.includes_stop);
            ++cases;
        }
        // Borrowed stop-fact failure cannot publish a partial plan/index/state.
        StopFacts facts;facts.fail_at=2;
        lie_qwen_prompt_copy_plan plan{17,19,23,true};
        const auto before=owned.Save();
        assert(lie_qwen_prompt_lookup_copy_plan(owned.native(),donor.tokens_.data(),donor.tokens_.size(),
            tail.data(),tail.size(),8,1,sampled,true,stop_fact,&facts,&plan,nullptr)==LIE_BACKEND_FAILED);
        assert(plan.source_start==17&&plan.copied==19&&plan.width==23&&plan.includes_stop);
        assert(owned.Save().resume==before.resume&&owned.Save().request_start==before.request_start);
        assert(lie_qwen_prompt_lookup_copy_plan(owned.native(),donor.tokens_.data(),donor.tokens_.size(),
            tail.data(),tail.size(),9,1,sampled,false,nullptr,nullptr,&plan,nullptr)==LIE_INVALID);
    }
    return cases;
}
static std::size_t observations(){
    std::size_t cases=0;
    for(unsigned chain=1;chain<=8;++chain)for(unsigned keep=1;keep<=chain;++keep)
    for(unsigned copied=0;copied<chain;++copied)for(bool stopped:{false,true}){
        lie_qwen_prompt_copy_observation got;
        assert(lie_qwen_prompt_lookup_observation(chain,keep,copied,stopped,&got,nullptr)==LIE_OK);
        // Original engine.cpp FinishDecode count formulas, before Observe().
        const unsigned neural=chain-1-copied;
        const unsigned accepted=std::min(keep-1,neural);
        const bool all=accepted==neural;
        const unsigned observed=all?keep-1:accepted;
        assert(got.neural_drafted==neural&&got.neural_accepted==accepted);
        assert(got.copied_accepted==keep-1-accepted);
        assert(got.policy_accepted==observed&&got.policy_proposed==(stopped||all?observed:neural));
        if(!copied){
            assert(got.policy_accepted==keep-1);
            assert(got.policy_proposed==(stopped?keep-1:chain-1));
        }
        ++cases;
    }
    lie_qwen_prompt_copy_observation sentinel{1,2,3,4,5};
    for(auto bad:std::array<std::array<unsigned,3>,4>{{{{0,0,0}},{{2,3,0}},{{2,1,2}},{{2,0,0}}}}){
        assert(lie_qwen_prompt_lookup_observation(bad[0],bad[1],bad[2],false,&sentinel,nullptr)==LIE_INVALID);
        assert(sentinel.neural_drafted==1&&sentinel.neural_accepted==2&&sentinel.copied_accepted==3&&sentinel.policy_accepted==4&&sentinel.policy_proposed==5);
    }
    return cases;
}
int main(){
    const auto comparisons=differential();capacities();validation_and_lifetimes();
    const auto plans=copy_plans();
    const auto feedback=observations();
    std::printf("C17 lookup: %zu donor decisions, %zu original copy plans, %zu commit-count cases; contexts through1M, request/sample/resume/state/budget/lifetimes passed. CPU only.\n",comparisons,plans,feedback);
}
