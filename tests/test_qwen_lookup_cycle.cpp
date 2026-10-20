// SPDX-License-Identifier: MIT
// Original Gufo PrepareDecode/AppendLookup control with recording numerical
// leaves versus the production C17 owner. No neural math, GPU or model serving.
#include "lie/qwen_session_control.h"
#include "lie/session_storage.hpp"
#include "third_party/gufo-mtp-a38917ab/prompt_lookup.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <vector>
using PromptLookup=gufo::models::qwen38_flash_next::PromptLookup;
namespace sampling {
using TokenId=std::uint32_t;
static std::uint64_t NextRandom(std::uint64_t *s){return *s+=0x9e3779b97f4a7c15ULL;}
}
static void AssignError(std::string *e,const char *s){if(e)*e=s;}
struct Config {
    bool sampled{};float temperature{};void *constraint{};
    bool uses_random_sampling()const{return sampled;}
    bool penalties_enabled()const{return false;}
};
struct Sampler {
    Config options;std::int32_t anchor{};std::uint64_t *rng{};
    std::vector<std::string> *events{};
    const Config& config()const{return options;}
    std::int32_t Sample(std::span<const float>){events->push_back("anchor");++*rng;return anchor;}
    std::uint64_t *mutable_rng_state(){return rng;}
    Sampler WithoutConstraint()const{events->push_back("without");return *this;}
    void Accept(sampling::TokenId t){events->push_back("accept:"+std::to_string(t));}
};
struct MtpCandidateLogits {std::int32_t token{};};
struct MtpProposal {
    sampling::TokenId ids[1]{},token{};float probabilities[1]{},probability{};std::size_t size{};
    bool operator==(const MtpProposal&)const=default;
};
struct PendingDecode {
    std::vector<std::int32_t> chain;std::vector<MtpProposal> proposals;
    std::optional<Sampler> draft_sampler;MtpCandidateLogits candidates;
    std::uint64_t draft_rng{};std::int32_t draft{};
    std::size_t width{},lookup_cap{},lookup_start{};
    std::uint32_t base{},lookup{};
    bool speculative{},sampled{},gpu_greedy{},gpu_verification{},draft_subset{};
};
struct Result {bool stop{};};
struct DecodeRequest {std::size_t max_tokens{};Sampler *sampler{};Result *result{};bool stop_at_eos{};};
struct Common;
struct FixtureExecutor {
    Common *root;
    struct Outputs {std::int32_t *token{};MtpCandidateLogits *candidates{};bool draft_subset{};};
    std::uint32_t max_speculative()const{return 8;}
    bool MtpForward(int&,std::span<const std::int32_t>,int,Outputs,std::string*);
};
namespace rocm {using Executor=FixtureExecutor;}
struct Model {
    Common *root;FixtureExecutor *executor_;bool draft_subset_{};
    std::uint32_t DecodeConcurrency()const{return 1;}
    bool IsStopToken(std::int32_t);
    bool InDraftSubset(std::int32_t)const{return false;}
    std::uint32_t VocabSize()const{return 3;}
};
struct WidthPolicy {std::uint32_t Choose(std::uint32_t n,std::uint32_t){return n;}};
struct DraftVocab {template<class F>bool Fits(std::int32_t,F)const{return false;}};
struct Common {
    std::vector<std::int32_t> tokens_;std::vector<float> logits_{1,2,3},verify_logits_;
    std::vector<std::string> events;std::int32_t draft_token_{-5},stop_token{-1};
    std::uint64_t rng{12345};bool mtp{true};int native{};int *session_{&native};
    FixtureExecutor executor{this};Model model{this,&executor};Model *model_{&model};
    WidthPolicy draft_length_;DraftVocab draft_vocab_;
    bool MtpEnabled()const{return mtp;}
    std::uint32_t ContextSize()const{return 256;}
    bool SyncDraftVocab(std::string*){events.push_back("vocab");return true;}
    bool DraftCatchUp(std::int32_t t,bool propose,std::string*,MtpCandidateLogits *c=nullptr,bool=false){
        events.push_back("catch:"+std::to_string(t)+":"+std::to_string(propose));
        if(propose)draft_token_=t+1;
        if(c)c->token=draft_token_;
        return true;
    }
    void Neural(PendingDecode& p){
        if(p.sampled&&p.candidates.token)p.draft=p.candidates.token;
        events.push_back("neural:"+std::to_string(p.draft));
        if(p.sampled){
            MtpProposal q{};q.ids[0]=q.token=static_cast<sampling::TokenId>(p.draft);
            q.size=1;q.probability=q.probabilities[0]=0.75F;p.proposals.push_back(q);
            p.draft_sampler->Accept(q.token);
        }
    }
};
bool Model::IsStopToken(std::int32_t t){root->events.push_back("stop:"+std::to_string(t));return t==root->stop_token;}
bool FixtureExecutor::MtpForward(int&,std::span<const std::int32_t> t,int,Outputs out,std::string*){
    root->events.push_back("forward:"+std::to_string(t[0]));
    if(out.token)*out.token=t[0]+1;
    if(out.candidates)out.candidates->token=t[0]+1;
    return true;
}
struct LookupDonorCopyFixture:Common {
    PromptLookup lookup_;
    void AppendDraft(PendingDecode& p){Neural(p);p.chain.push_back(p.draft);}
    bool AppendLookup(PendingDecode&,bool,std::size_t minimum=1);
    bool PrepareDecode(const DecodeRequest&,PendingDecode*,std::string*,bool,std::optional<std::uint32_t>);
};
#include "third_party/gufo-mtp-a38917ab/append_lookup.inc"
#include "third_party/gufo-mtp-a38917ab/prepare_lookup.inc"
struct Owned:Common {
    lie_qwen_prompt_lookup *lookup{};lie::session_storage::Buffer<std::int32_t> chain;
    lie_qwen_mtp_length policy{};PendingDecode pending;DecodeRequest request;
    lie_qwen_decode_lookup binding{};unsigned fail_action{},invalid_append{};
    std::size_t rows{8};
    Owned(){assert(lie_qwen_prompt_lookup_open(256,SIZE_MAX,&lookup,nullptr)==LIE_OK);lie_qwen_mtp_length_init(&policy,7,1);}
    ~Owned(){lie_qwen_prompt_lookup_close(&lookup);}
    static lie_status Stop(void *raw,std::int32_t t,bool *stop,lie_error*){
        *stop=static_cast<Owned*>(raw)->model_->IsStopToken(t);return LIE_OK;
    }
    static lie_status Leaf(void *raw,lie_qwen_decode_prepare_action action,
        lie_qwen_decode_prepare_state *s,lie_error*) {
        auto& o=*static_cast<Owned*>(raw);auto& p=o.pending;auto& sampler=*o.request.sampler;
        if(o.fail_action==static_cast<unsigned>(action))return LIE_BACKEND_FAILED;
        switch(action){
        case LIE_QWEN_PREPARE_RESET_RESULT:*o.request.result={};break;
        case LIE_QWEN_PREPARE_FACTS:s->context_tokens=o.ContextSize();s->max_speculative=o.rows;s->mtp_enabled=o.mtp;break;
        case LIE_QWEN_PREPARE_MARK_STOP:o.request.result->stop=true;break;
        case LIE_QWEN_PREPARE_DRAW_ANCHOR:s->anchor=sampler.Sample(o.logits_);break;
        case LIE_QWEN_PREPARE_CHECK_STOP:s->stop=o.model_->IsStopToken(s->anchor);break;
        case LIE_QWEN_PREPARE_LOOKUP_MODE:s->sampled=sampler.config().sampled;s->gpu_greedy=!s->sampled;break;
        case LIE_QWEN_PREPARE_SAMPLE_MODE:
            s->sampled=sampler.config().sampled;s->gpu_greedy=!s->sampled;o.SyncDraftVocab(nullptr);break;
        case LIE_QWEN_PREPARE_INIT_PENDING:
            if(s->mtp_enabled&&s->width>=2){
                p.draft_rng=s->sampled?sampling::NextRandom(sampler.mutable_rng_state()):0;
                p.draft_sampler=sampler.WithoutConstraint();p.draft_sampler->Accept(static_cast<sampling::TokenId>(s->anchor));
                p.draft=o.draft_token_;p.width=s->width;p.speculative=true;p.sampled=s->sampled;
                p.gpu_greedy=s->gpu_greedy;p.gpu_verification=s->gpu_greedy;
            }
            p.base=s->base;
            assert(lie_qwen_pending_chain_begin(o.chain.native(),s->anchor,nullptr)==LIE_OK);break;
        case LIE_QWEN_PREPARE_CATCH_UP:o.DraftCatchUp(s->anchor,s->width>=2,nullptr,s->sampled?&p.candidates:nullptr);break;
        case LIE_QWEN_PREPARE_CATCH_UP_NO_HEAD:o.DraftCatchUp(s->anchor,false,nullptr);break;
        case LIE_QWEN_PREPARE_REFRESH_DRAFT:p.draft=o.draft_token_;break;
        case LIE_QWEN_PREPARE_APPEND_DRAFT:
            o.Neural(p);assert(lie_qwen_pending_chain_append(o.chain.native(),p.draft,nullptr)==LIE_OK);break;
        case LIE_QWEN_PREPARE_MTP_FORWARD:
            o.executor.MtpForward(o.native,{&p.draft,1},-1,{.token=p.sampled?nullptr:&p.draft,.candidates=p.sampled?&p.candidates:nullptr},nullptr);
            break;
        case LIE_QWEN_PREPARE_COPY_APPEND:
            if(o.invalid_append)break;
            assert(lie_qwen_pending_chain_append(o.chain.native(),s->copy_token,nullptr)==LIE_OK);
            if(p.sampled){MtpProposal q{};q.ids[0]=q.token=static_cast<sampling::TokenId>(s->copy_token);q.size=1;q.probability=q.probabilities[0]=1;p.proposals.push_back(q);}
            break;
        case LIE_QWEN_PREPARE_LOOKUP_READY:p.width=s->width;break;
        }
        return LIE_OK;
    }
    lie_status Prepare(bool defer,unsigned width){
        lie_qwen_decode_prepare_state s{};s.max_tokens=request.max_tokens;s.history_tokens=tokens_.size();
        s.has_result=request.result!=nullptr;s.stop_at_eos=request.stop_at_eos;s.defer_head=defer;
        s.has_batch_drafts=true;s.batch_drafts=width-1;
        binding={lookup,tokens_.data(),tokens_.size(),chain.native(),Stop,this,0,0,0};
        auto status=lie_qwen_decode_prepare_lookup(&policy,&s,&binding,Leaf,this,nullptr);
        pending.lookup_cap=binding.cap;pending.lookup_start=binding.source_start;pending.lookup=binding.copied;
        if(!chain.empty())pending.chain.assign(chain.begin(),chain.end());
        return status;
    }
};
static void initialize(Common& c,unsigned prefix,std::int32_t stop){
    for(unsigned i=0;i<80;++i)c.tokens_.push_back(1000+static_cast<std::int32_t>(i));
    for(unsigned i=0;i<16;++i)c.tokens_.push_back(2000+static_cast<std::int32_t>(i));
    for(unsigned i=0;i<prefix;++i)c.tokens_.push_back(1000+static_cast<std::int32_t>(i));
    c.stop_token=stop;
}
static void compare(const PendingDecode& a,const PendingDecode& b){
    assert(a.chain==b.chain&&a.proposals==b.proposals&&a.base==b.base&&a.width==b.width);
    assert(a.speculative==b.speculative&&a.sampled==b.sampled&&a.gpu_greedy==b.gpu_greedy&&a.gpu_verification==b.gpu_verification);
    assert(a.lookup_cap==b.lookup_cap&&a.lookup_start==b.lookup_start&&a.lookup==b.lookup&&a.draft_rng==b.draft_rng);
}
static std::size_t differential(){
    std::size_t cases=0;
    for(unsigned prefix:{0u,3u,4u,10u,11u,12u,22u,23u,24u,30u,63u})
    for(bool sampled:{false,true})for(bool defer:{false,true})for(bool first:{false,true})for(bool resume:{false,true})
    for(unsigned width=1;width<=8;++width)for(int stop_case=-1;stop_case<=3;++stop_case){
        LookupDonorCopyFixture donor;Owned owned;const auto anchor=1000+static_cast<std::int32_t>(prefix);
        const auto stop=stop_case<0?-1:anchor+stop_case;
        initialize(donor,prefix,stop);initialize(owned,prefix,stop);
        if(!first){bool eligible;assert(!donor.lookup_.Step(96));assert(lie_qwen_prompt_lookup_step(owned.lookup,96,&eligible,nullptr)==LIE_OK&&!eligible);}
        if(resume){donor.lookup_.Observe(prefix,7,4);assert(lie_qwen_prompt_lookup_observe(owned.lookup,prefix,7,4,nullptr)==LIE_OK);}
        Sampler a{{sampled,sampled?0.7F:0,nullptr},anchor,&donor.rng,&donor.events};
        Sampler b{{sampled,sampled?0.7F:0,nullptr},anchor,&owned.rng,&owned.events};
        Result ar,br;DecodeRequest request{8,&a,&ar,stop_case>=0};owned.request={8,&b,&br,stop_case>=0};
        PendingDecode expected;
        assert(donor.PrepareDecode(request,&expected,nullptr,defer,width-1));
        assert(owned.Prepare(defer,width)==LIE_OK);
        compare(expected,owned.pending);assert(ar.stop==br.stop&&donor.events==owned.events&&donor.rng==owned.rng);
        const auto ds=donor.lookup_.Save();lie_qwen_prompt_lookup_state os;
        assert(lie_qwen_prompt_lookup_save(owned.lookup,&os,nullptr)==LIE_OK);
        assert(ds.resume==os.resume&&ds.request_start==os.request_start);
        assert(donor.lookup_.IndexedTokens()==lie_qwen_prompt_lookup_indexed(owned.lookup));
        ++cases;
    }
    return cases;
}
static void failures(){
    for(unsigned action:{LIE_QWEN_PREPARE_LOOKUP_MODE,LIE_QWEN_PREPARE_INIT_PENDING,
        LIE_QWEN_PREPARE_COPY_APPEND,LIE_QWEN_PREPARE_CATCH_UP_NO_HEAD,LIE_QWEN_PREPARE_LOOKUP_READY}){
        Owned o;initialize(o,30,-1);bool eligible;
        assert(lie_qwen_prompt_lookup_step(o.lookup,96,&eligible,nullptr)==LIE_OK);
        Sampler sampler{{false,0,nullptr},1030,&o.rng,&o.events};Result result;o.request={8,&sampler,&result,false};
        o.fail_action=action;assert(o.Prepare(false,3)==LIE_BACKEND_FAILED);
    }
    Owned o;initialize(o,30,-1);bool eligible;
    assert(lie_qwen_prompt_lookup_step(o.lookup,96,&eligible,nullptr)==LIE_OK);
    Sampler sampler{{false,0,nullptr},1030,&o.rng,&o.events};Result result;o.request={8,&sampler,&result,false};
    o.invalid_append=1;assert(o.Prepare(false,3)==LIE_INVALID);
    Owned excessive;initialize(excessive,30,-1);excessive.rows=16;
    Sampler large{{false,0,nullptr},1030,&excessive.rng,&excessive.events};Result too_large;
    excessive.request={16,&large,&too_large,false};
    assert(excessive.Prepare(false,3)==LIE_INVALID&&excessive.rng==12345&&excessive.events.empty());
}
struct CommitFacts {
    std::vector<lie_qwen_decode_commit_action> events;
    std::vector<std::int32_t> output;
    std::int32_t deferred{-1};bool refuse_result{};
};
static lie_status commit_leaf(void *raw,lie_qwen_decode_commit_action action,
    const std::int32_t *tokens,std::size_t count,lie_error*){
    auto& f=*static_cast<CommitFacts*>(raw);f.events.push_back(action);
    if(action==LIE_QWEN_DECODE_RESULT){
        if(f.refuse_result)return LIE_BACKEND_FAILED;
        f.output.assign(tokens,tokens+count);
    }
    if(action==LIE_QWEN_DECODE_RESULT_APPEND)f.output.insert(f.output.end(),tokens,tokens+count);
    if(action==LIE_QWEN_DECODE_DEFER){assert(count==1);f.deferred=*tokens;}
    return LIE_OK;
}
static std::size_t commits(){
    std::size_t cases=0;
    for(unsigned chain=2;chain<=8;++chain)for(unsigned copied=1;copied<chain;++copied)
    for(unsigned keep=1;keep<=chain;++keep)for(bool stop:{false,true})for(unsigned correction=0;correction<3;++correction){
        if(stop&&correction==2)continue;
        lie::session_storage::QwenHost host;std::array<std::int32_t,128> history;
        for(unsigned i=0;i<history.size();++i)history[i]=static_cast<std::int32_t>(i);
        assert(lie_session_buffer_assign(&host.tokens,history.data(),history.size())==LIE_OK);
        assert(lie_qwen_prompt_lookup_open(256,SIZE_MAX,&host.prompt_lookup,nullptr)==LIE_OK);
        assert(lie_qwen_prompt_lookup_extend(host.prompt_lookup,history.data(),history.size(),false,nullptr)==LIE_OK);
        host.statistics={11,12,13,14,15};host.valid=false;
        std::vector<std::int32_t> tokens(chain,9000);
        for(unsigned i=0;i<copied;++i)tokens[chain-copied+i]=history[10+i];
        lie_qwen_mtp_length policy{};lie_qwen_mtp_length_init(&policy,7,1);auto expected=policy;
        // Original FinishDecode feedback formula, independent of C17 commit.
        const unsigned neural=chain-1-copied;
        const unsigned accepted=std::min(keep-1,neural);
        const unsigned copied_accepted=keep-1-accepted;
        const unsigned observed=accepted==neural?keep-1:accepted;
        lie_qwen_mtp_length_observe(&expected,observed,stop||accepted==neural?observed:neural,128);
        lie_qwen_decode_commit_plan plan{};
        plan.chain=tokens.data();plan.chain_count=chain;plan.keep=keep;plan.base=128;
        plan.speculative=true;plan.stop=stop;plan.lookup_start=10;plan.copied=copied;
        plan.has_correction=correction!=0;plan.correction_replayed=correction==2;plan.correction=8123;
        CommitFacts f;
        assert(lie_qwen_decode_commit(&host,&policy,&plan,commit_leaf,&f,nullptr)==LIE_OK);
        assert(host.tokens.count==128+keep+(correction==2));
        assert(std::equal(tokens.begin(),tokens.begin()+keep,static_cast<std::int32_t*>(host.tokens.data)+128));
        assert(host.statistics.cycles==12&&host.statistics.drafted==12+chain-1&&host.statistics.accepted==13+keep-1);
        assert(host.statistics.copied==14+copied&&host.statistics.copied_accepted==15+copied_accepted);
        lie_qwen_prompt_lookup_state saved;assert(lie_qwen_prompt_lookup_save(host.prompt_lookup,&saved,nullptr)==LIE_OK);
        assert(saved.resume==(2*copied_accepted<copied?UINT32_MAX:10+copied_accepted));
        assert(std::memcmp(&policy,&expected,sizeof(policy))==0);
        std::vector<lie_qwen_decode_commit_action> events={LIE_QWEN_DECODE_RESULT};
        if(correction==2){events.push_back(LIE_QWEN_DECODE_ACCEPT);events.push_back(LIE_QWEN_DECODE_RESULT_APPEND);}
        events.push_back(LIE_QWEN_DECODE_REWIND);
        if(correction==1)events.push_back(LIE_QWEN_DECODE_DEFER);
        assert(f.events==events&&f.output.size()==keep+(correction==2));
        assert(f.deferred==(correction==1?8123:-1));
        ++cases;
    }
    // A forged copy cannot mutate committed history, policy, counters or output.
    lie::session_storage::QwenHost host;const std::int32_t history[]={1,2,3,4,5,6};
    assert(lie_session_buffer_assign(&host.tokens,history,6)==LIE_OK);
    assert(lie_qwen_prompt_lookup_open(32,SIZE_MAX,&host.prompt_lookup,nullptr)==LIE_OK);
    assert(lie_qwen_prompt_lookup_extend(host.prompt_lookup,history,6,false,nullptr)==LIE_OK);
    const std::int32_t forged[]={1000,9999};
    lie_qwen_decode_commit_plan plan{};plan.chain=forged;plan.chain_count=2;plan.keep=2;
    plan.base=6;plan.speculative=true;plan.lookup_start=3;plan.copied=1;
    lie_qwen_mtp_length policy{};lie_qwen_mtp_length_init(&policy,7,1);auto expected=policy;
    CommitFacts facts;
    assert(lie_qwen_decode_commit(&host,&policy,&plan,commit_leaf,&facts,nullptr)==LIE_INVALID);
    assert(host.tokens.count==6&&facts.events.empty()&&host.statistics.cycles==0&&std::memcmp(&policy,&expected,sizeof(policy))==0);
    // Publication failure preserves the old partial-history contract and does
    // not publish copy statistics, resume or policy feedback.
    const std::int32_t valid[]={1000,4};plan.chain=valid;facts.refuse_result=true;
    assert(lie_qwen_decode_commit(&host,&policy,&plan,commit_leaf,&facts,nullptr)==LIE_BACKEND_FAILED);
    assert(host.tokens.count==8&&host.statistics.cycles==0&&host.statistics.copied==0);
    lie_qwen_prompt_lookup_state saved;assert(lie_qwen_prompt_lookup_save(host.prompt_lookup,&saved,nullptr)==LIE_OK&&saved.resume==UINT32_MAX);
    assert(std::memcmp(&policy,&expected,sizeof(policy))==0);
    return cases;
}
static lie_status verify_copy(void*,lie_qwen_decode_verify_action action,
    lie_qwen_decode_verify_state *s,lie_error*){
    if(action==LIE_QWEN_VERIFY_SAMPLED_ITEM){
        s->accepted=s->keep<3;s->token=s->accepted?s->chain[s->keep]:9999;
    }
    if(action==LIE_QWEN_VERIFY_CHECK_STOP)s->stop=false;
    return LIE_OK;
}
static lie_status finish_copy(void *raw,lie_qwen_decode_finish_action action,
    const lie_qwen_decode_finish_state *s,lie_error*){
    auto& events=*static_cast<std::vector<lie_qwen_decode_finish_action>*>(raw);
    events.push_back(action);
    if(action==LIE_QWEN_FINISH_ROLLBACK)assert(s->keep==3&&s->copied==2&&s->lookup_start==3);
    if(action==LIE_QWEN_FINISH_REPLAY_CORRECTION)assert(s->correction==9999);
    return LIE_OK;
}
static void finished_copy(){
    lie::session_storage::QwenHost host;const std::int32_t history[]={1,2,3,4,5,6};
    assert(lie_session_buffer_assign(&host.tokens,history,6)==LIE_OK);
    assert(lie_qwen_prompt_lookup_open(32,SIZE_MAX,&host.prompt_lookup,nullptr)==LIE_OK);
    assert(lie_qwen_prompt_lookup_extend(host.prompt_lookup,history,6,false,nullptr)==LIE_OK);
    const std::int32_t chain[]={9000,9001,4,5};
    lie_qwen_decode_finish_state state{};state.chain=chain;state.chain_count=4;state.base=6;
    state.speculative=true;state.sampled=true;state.eager_correction=true;state.lookup_start=3;state.copied=2;
    lie_qwen_mtp_length policy{};lie_qwen_mtp_length_init(&policy,7,1);auto expected=policy;
    lie_qwen_mtp_length_observe(&expected,2,2,6);
    CommitFacts result;std::vector<lie_qwen_decode_finish_action> events;
    assert(lie_qwen_decode_finish(&host,&policy,&state,verify_copy,nullptr,
        finish_copy,&events,commit_leaf,&result,nullptr)==LIE_OK);
    assert(state.keep==3&&state.has_correction&&state.correction_replayed&&state.commit_attempted);
    assert(host.tokens.count==10&&host.statistics.copied==2&&host.statistics.copied_accepted==1);
    assert((result.output==std::vector<std::int32_t>{9000,9001,4,9999}));
    assert((events==std::vector<lie_qwen_decode_finish_action>{LIE_QWEN_FINISH_SET_STOP,
        LIE_QWEN_FINISH_ROLLBACK,LIE_QWEN_FINISH_COPY_LOGITS,LIE_QWEN_FINISH_REPLAY_CORRECTION}));
    assert(std::memcmp(&policy,&expected,sizeof(policy))==0);
    lie_qwen_prompt_lookup_state saved;
    assert(lie_qwen_prompt_lookup_save(host.prompt_lookup,&saved,nullptr)==LIE_OK&&saved.resume==4);
}
int main(){
    const auto cases=differential();failures();const auto publications=commits();finished_copy();
    std::printf("C17 lookup prepare: %zu original Gufo control cases; %zu verified-copy commits; copied IDs/proposals, head bypass, request state, stop order and RNG witnesses match. CPU only.\n",cases,publications);
}
