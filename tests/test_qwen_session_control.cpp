// SPDX-License-Identifier: MIT
// Exact retained/private control bodies with recording leaves only. The
// fake Forward writes sentinels; no weights, CPU model arithmetic or GPU.
#include "lie/session_storage.hpp"
#include "lie/qwen_session_control.h"
#include "lie/qwen_pending_values.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <vector>
static bool allocation_fault;
extern "C" void *__real_malloc(std::size_t);
extern "C" void *__wrap_malloc(std::size_t bytes) {
    return allocation_fault?nullptr:__real_malloc(bytes);
}
static void AssignError(std::string *detail,std::string_view message) {
    if(detail)*detail=message;
}
struct FixtureException:std::runtime_error {using std::runtime_error::runtime_error;};
struct Common;
namespace rocm {
struct Session {Common *root;std::uint32_t position{};void Reset();};
struct Executor {
    Common *root;
    enum class ForwardMode {kPrefill,kDecode};
    std::uint32_t max_batch() const noexcept;
    std::uint32_t max_speculative() const noexcept;
    void MtpRewind(Session&,std::uint32_t);
    bool Forward(Session&,std::span<const std::int32_t>,unsigned,float*,ForwardMode,std::string*);
};
}
enum class Fault {none,refuse,exception,unknown,allocation};
struct Policy {Common *root;void Reset();};
struct Model {rocm::Executor *executor_;};
struct Common {
    lie::session_storage::QwenHost lie_host_;
    lie::session_storage::View<std::int32_t> tokens_{&lie_host_.tokens};
    lie::session_storage::View<float> logits_{&lie_host_.logits};
    lie::session_storage::View<float> verify_logits_{&lie_host_.verify_logits};
    std::uint32_t context=16,chunk=3,kept=2;
    bool mtp=false;
    rocm::Executor executor{this};Model model{&executor};Model *model_=&model;
    std::unique_ptr<rocm::Session> session_=std::make_unique<rocm::Session>(this,0);
    Policy draft_length_{this};
    std::vector<std::string> events;
    std::uint32_t policy=7,catchups=0;
    Fault fault=Fault::none;std::size_t fault_at=0;
    Common(){logits_.resize(4);verify_logits_.resize(8);}
    std::uint32_t ContextSize() const noexcept {return context;}
    bool MtpEnabled() const noexcept {return mtp;}
    bool Leaf(std::string event,std::string *detail,bool void_leaf=false) {
        events.push_back(std::move(event));
        if(events.size()!=fault_at||fault==Fault::none)return true;
        const std::string message="recording-leaf-"+std::string(400,'x');
        if(fault==Fault::unknown)throw 42;
        if(fault==Fault::exception||(void_leaf&&fault==Fault::refuse))throw FixtureException(message);
        if(fault==Fault::allocation) {
            if(events.back().starts_with("forward"))allocation_fault=true;
            return true;
        }
        AssignError(detail,message);return false;
    }
    bool DraftCatchUp(std::int32_t token,bool propose,std::string *detail) {
        assert(!propose);++catchups;
        return Leaf("catchup:"+std::to_string(token),detail);
    }
};
void rocm::Session::Reset(){position=0;(void)root->Leaf("reset",nullptr,true);}
void Policy::Reset(){root->policy=0;(void)root->Leaf("policy",nullptr,true);}
std::uint32_t rocm::Executor::max_batch() const noexcept {return root->chunk;}
std::uint32_t rocm::Executor::max_speculative() const noexcept {return root->kept;}
void rocm::Executor::MtpRewind(Session&,std::uint32_t position) {
    assert(!position);(void)root->Leaf("rewind",nullptr,true);
}
bool rocm::Executor::Forward(Session& session,std::span<const std::int32_t> tokens,
    unsigned rows,float *logits,ForwardMode mode,std::string *detail) {
    assert(rows==1&&logits==root->logits_.data()&&!root->lie_host_.valid);
    session.position+=tokens.size();
    logits[0]=std::bit_cast<float>(std::uint32_t(0x3f000000u+session.position));
    std::string event=mode==ForwardMode::kPrefill?"forward-prefill":"forward-decode";
    for(auto token:tokens)event+=':'+std::to_string(token);
    return root->Leaf(event,detail);
}
struct Reference:Common {
    void Reset();
    bool Feed(std::span<const std::int32_t>,std::string*,bool prefill=false);
    bool Sync(std::span<const std::int32_t>,std::string*);
    bool Evaluate(std::int32_t,std::string*);
};
struct Session:Common {
    struct LieControl;
    void Reset();
    bool Sync(std::span<const std::int32_t>,std::string*);
    bool Evaluate(std::int32_t,std::string*);
};
#include "qwen_control_reference.inc"
#include "qwen_control_candidate.inc"
struct Result {
    bool returned{},valid{};
    std::string exception,detail="untouched";
    std::vector<std::string> events;
    std::vector<std::int32_t> tokens;
    std::vector<std::uint32_t> logits,verify;
    std::array<std::uint64_t,8> state{};
    bool operator==(const Result&) const=default;
};
template<class T> static Result run(unsigned operation,std::uint32_t context,
    std::uint32_t chunk,std::uint32_t kept,bool mtp,bool valid,std::size_t history,
    const std::vector<std::int32_t>& prompt,Fault fault,std::size_t at,bool recover=false) {
    T s;s.context=context;s.chunk=chunk;s.kept=kept;s.mtp=mtp;
    s.tokens_.resize(history);
    for(std::size_t i=0;i<history;++i)s.tokens_[i]=static_cast<std::int32_t>(i+1);
    s.lie_host_.valid=valid;s.lie_host_.hidden_base=3;s.lie_host_.draft_token=-9;
    s.lie_host_.statistics={11,12,13};s.session_->position=history;
    s.fault=fault;s.fault_at=at;
    Result r;
    try {
        if(operation==0)r.returned=s.Sync(prompt,&r.detail);
        else if(operation==1)r.returned=s.Evaluate(99,&r.detail);
        else {s.Reset();r.returned=true;}
    } catch(const FixtureException& e){r.exception="fixture:"+std::string(e.what());}
      catch(const std::bad_alloc&){r.exception="bad_alloc";}
      catch(const std::exception& e){r.exception="other:"+std::string(e.what());}
      catch(int value){r.exception="unknown:"+std::to_string(value);}
    allocation_fault=false;
    if(recover) {
        s.fault=Fault::none;
        const std::vector<std::int32_t> recovery{77};
        assert(s.Sync(recovery,&r.detail));
    }
    r.valid=s.lie_host_.valid;r.events=s.events;
    if(!s.tokens_.empty())r.tokens.assign(s.tokens_.begin(),s.tokens_.end());
    for(float v:s.logits_)r.logits.push_back(std::bit_cast<std::uint32_t>(v));
    for(float v:s.verify_logits_)r.verify.push_back(std::bit_cast<std::uint32_t>(v));
    r.state={s.lie_host_.hidden_base,static_cast<std::uint64_t>(s.lie_host_.draft_token),
        s.lie_host_.statistics.cycles,s.lie_host_.statistics.drafted,s.lie_host_.statistics.accepted,
        s.session_->position,s.policy,s.catchups};
    return r;
}
static unsigned comparisons;
template<class... Args> static Result compare(Args&&... args) {
    auto old=run<Reference>(args...);auto native=run<Session>(args...);
    if(!(old==native)) {
        std::cerr<<"Control mismatch "<<comparisons<<" returned="<<old.returned<<'/'<<native.returned
                 <<" valid="<<old.valid<<'/'<<native.valid<<" detail="<<old.detail<<'/'<<native.detail<<'\n';
        std::abort();
    }
    ++comparisons;return old;
}
int main() {
    struct ProposalRecord {
        std::array<std::uint32_t,64> ids{};
        std::array<float,64> probabilities{};
        std::size_t count{};
        std::uint32_t token{};
        float probability{};
    };
    lie::qwen::PendingValues<ProposalRecord> proposals;
    ProposalRecord first{};
    first.ids[0]=17;first.probabilities[0]=1;first.count=1;
    first.token=17;first.probability=1;
    proposals.push_back(first);
    proposals.push_back(first);
    allocation_fault=true;
    bool refused=false;
    try { proposals.push_back(first); }
    catch (const std::bad_alloc&) { refused=true; }
    allocation_fault=false;
    assert(refused&&proposals.size()==2&&proposals[0].token==17);
    proposals.push_back(first);
    auto moved=std::move(proposals);
    assert(!proposals.size()&&moved.size()==3&&moved.back().token==17);
    proposals=std::move(moved);
    assert(proposals.size()==3&&!moved.size()&&proposals[0].ids[0]==17);
    proposals={};
    assert(!proposals.size());
    for(std::uint32_t context:{1u,7u,16u})for(std::uint32_t chunk:{1u,3u,8u})
    for(std::uint32_t kept:{0u,1u,4u})for(bool mtp:{false,true})for(bool valid:{false,true})
    for(std::size_t history:{std::size_t(0),std::size_t(context/2),std::size_t(context)}) {
        std::vector<std::vector<std::int32_t>> prompts(6);
        for(std::size_t i=0;i<history;++i)prompts[1].push_back(static_cast<std::int32_t>(i+1));
        prompts[2]=prompts[1];if(history<context)prompts[2].push_back(42);
        prompts[3]=prompts[1];if(prompts[3].empty())prompts[3].push_back(-5);else prompts[3][0]=-5;
        prompts[4]=prompts[1];prompts[4].resize(history/2);
        prompts[5].resize(context+1,8);
        for(unsigned operation=0;operation<3;++operation)for(const auto& prompt:prompts) {
            const auto baseline=compare(operation,context,chunk,kept,mtp,valid,history,prompt,Fault::none,0);
            for(std::size_t at=1;at<=baseline.events.size();++at) {
                for(auto fault:{Fault::refuse,Fault::exception,Fault::unknown})
                    compare(operation,context,chunk,kept,mtp,valid,history,prompt,fault,at);
                if(baseline.events[at-1].starts_with("forward")) {
                    compare(operation,context,chunk,kept,mtp,valid,history,prompt,Fault::allocation,at);
                    compare(operation,context,chunk,kept,mtp,valid,history,prompt,Fault::exception,at,true);
                }
            }
        }
    }
    lie::session_storage::QwenHost host;
    lie_error error{};lie_qwen_session_execution malformed{};
    assert(lie_qwen_session_sync(&host,&malformed,nullptr,0,&error)==LIE_INVALID);
    assert(std::string(error.message)=="prompt is empty"&&host.valid);
    assert(lie_qwen_session_evaluate(&host,&malformed,1,&error)==LIE_INVALID&&host.valid);
    {
        host.logits.type=LIE_SESSION_STORAGE_F32;
        assert(lie_session_buffer_resize(&host.logits,1)==LIE_OK);
        host.hidden_base=7;
        const lie_qwen_session_control_operations operations{
            +[](void*,lie_error*)->lie_status{return LIE_OK;},
            +[](void*,lie_error*)->lie_status{return LIE_OK;},
            +[](void*,lie_error*)->lie_status{return LIE_OK;},nullptr,
            +[](void*,const std::int32_t*,std::size_t,bool,float *logits,lie_error*)->lie_status {
                *logits=std::bit_cast<float>(std::uint32_t(0x3f800000));
                allocation_fault=true;return LIE_OK;
            }};
        lie_qwen_session_control_result result{};
        const lie_qwen_session_execution execution{&operations,nullptr,16,4,1,false,&result,false};
        assert(lie_qwen_session_evaluate(&host,&execution,99,&error)==LIE_BACKEND_FAILED);
        allocation_fault=false;
        assert(!host.valid&&!host.tokens.count&&!host.hidden_base);
        assert(result.host_storage_status==LIE_RESOURCE_LIMIT);
        assert(std::string(error.message)=="Cannot append Qwen session host history after forward");
        assert(std::bit_cast<std::uint32_t>(*static_cast<float*>(host.logits.data))==0x3f800000u);
    }
    for(bool mtp : {false,true}) {
        // A lazy predictor must not replay every prompt chunk. The first
        // decode still catches up from the retained target frontier.
        struct Counts { unsigned catchups=0, prefills=0, decodes=0; std::vector<std::size_t> rows; } counts;
        lie::session_storage::QwenHost lazy_host;
        lie::session_storage::View<float> lazy_logits{&lazy_host.logits};
        lazy_logits.resize(1);
        const lie_qwen_session_control_operations operations{
            +[](void*,lie_error*)->lie_status{return LIE_OK;},
            +[](void*,lie_error*)->lie_status{return LIE_OK;},
            +[](void*,lie_error*)->lie_status{return LIE_OK;},
            +[](void* raw,std::int32_t,lie_error*)->lie_status {
                ++static_cast<Counts*>(raw)->catchups;return LIE_OK;
            },
            +[](void* raw,const std::int32_t*,std::size_t rows,bool prefill,
                float*,lie_error*)->lie_status {
                auto& c=*static_cast<Counts*>(raw);
                if(prefill){++c.prefills;c.rows.push_back(rows);}else ++c.decodes;
                return LIE_OK;
            }};
        const lie_qwen_session_execution execution{
            &operations,&counts,16,4,mtp?2u:1u,mtp,nullptr,false};
        const std::int32_t prompt[]{1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
        assert(lie_qwen_session_sync(&lazy_host,&execution,prompt,6,&error)==LIE_OK);
        assert(counts.prefills==2&&counts.catchups==0);
        // Exact hit, continuation, then a prefix mismatch. Only target
        // forwards may run, including the final one-row prompt tail.
        assert(lie_qwen_session_sync(&lazy_host,&execution,prompt,6,&error)==LIE_OK);
        assert(lie_qwen_session_sync(&lazy_host,&execution,prompt,15,&error)==LIE_OK);
        assert(lie_qwen_session_sync(&lazy_host,&execution,prompt+1,9,&error)==LIE_OK);
        assert((counts.rows==std::vector<std::size_t>{4,2,4,4,1,4,4,1}));
        assert(counts.decodes==0&&counts.catchups==0);
        assert(lie_qwen_session_evaluate(&lazy_host,&execution,11,&error)==LIE_OK);
        assert(counts.decodes==1&&counts.catchups==unsigned(mtp));
    }
    {
        // Recording state machine, not model arithmetic. Reject advancing the
        // target past a predictor frontier, and exercise the real C17 replay
        // builder with the token/hidden state a prefix restore publishes.
        lie::session_storage::QwenHost cached_host;
        lie::session_storage::View<float> cached_logits{&cached_host.logits};
        cached_logits.resize(1);
        struct Device {
            lie_qwen_session_host *host;
            unsigned target=0, predictor=0, catches=0, forwards=0;
            bool fail_catch=false;
            std::vector<int32_t> successors;
        } device{&cached_host,0,0,0,0,false,{}};
        const lie_qwen_session_control_operations operations{
            +[](void* raw,lie_error*)->lie_status {
                auto& d=*static_cast<Device*>(raw);d.target=0;return LIE_OK;
            },
            +[](void*,lie_error*)->lie_status{return LIE_OK;},
            +[](void* raw,lie_error*)->lie_status {
                static_cast<Device*>(raw)->predictor=0;return LIE_OK;
            },
            +[](void* raw,int32_t next,lie_error* error)->lie_status {
                auto& d=*static_cast<Device*>(raw);
                ++d.catches;
                if(d.fail_catch)return LIE_BACKEND_FAILED;
                lie::session_storage::Buffer<int32_t> replay;
                int32_t row=-1;
                auto status=lie_qwen_draft_replay(d.host,d.predictor,next,
                    replay.native(),&row,error);
                if(status!=LIE_OK)return status;
                assert(d.target==d.host->tokens.count);
                assert(replay.size()==d.target-d.predictor);
                if(!replay.empty()) {
                    assert(row==static_cast<int32_t>(d.predictor-d.host->hidden_base));
                    assert(replay[replay.size()-1]==next);
                    d.successors.push_back(next);
                    d.predictor+=replay.size();
                }
                return LIE_OK;
            },
            +[](void* raw,const int32_t*,size_t count,bool prefill,
                float*,lie_error*)->lie_status {
                auto& d=*static_cast<Device*>(raw);
                if(prefill&&d.predictor!=d.target)return LIE_BACKEND_FAILED;
                ++d.forwards;
                d.target+=count;
                if(prefill)d.predictor=d.target-1;
                return LIE_OK;
            }};
        const lie_qwen_session_execution execution{
            &operations,&device,32,4,2,true,nullptr,true};
        const int32_t prompt[]{1,2,3,4,5,6,7,8,9,10,11,12};
        assert(lie_qwen_session_sync(&cached_host,&execution,prompt,8,&error)==LIE_OK);
        assert(device.target==8&&device.predictor==7&&device.catches==1);
        assert(device.successors==std::vector<int32_t>({5}));
        assert(lie_qwen_session_sync(&cached_host,&execution,prompt,12,&error)==LIE_OK);
        assert(device.target==12&&device.predictor==11&&device.catches==2);
        assert(device.successors==std::vector<int32_t>({5,9}));
        auto forwards=device.forwards;
        assert(lie_qwen_session_sync(&cached_host,&execution,prompt,12,&error)==LIE_OK);
        assert(device.forwards==forwards&&device.catches==2);
        assert(lie_qwen_session_evaluate(&cached_host,&execution,13,&error)==LIE_OK);
        assert(device.target==13&&device.predictor==12&&device.catches==3);
        // Equivalent imported-prefix host/device state. Real snapshot I/O is
        // qualified separately with the original model through the core.
        assert(lie_session_buffer_assign(&cached_host.tokens,prompt,4)==LIE_OK);
        cached_host.hidden_base=2;device.target=4;device.predictor=3;
        assert(lie_qwen_session_sync(&cached_host,&execution,prompt,12,&error)==LIE_OK);
        assert(device.target==12&&device.predictor==11&&device.catches==5);
        assert(device.successors==std::vector<int32_t>({5,9,13,5,9}));
        // A refused catch-up must precede all target/history publication.
        forwards=device.forwards;device.fail_catch=true;
        const int32_t continuation[]{1,2,3,4,5,6,7,8,9,10,11,12,13};
        assert(lie_qwen_session_sync(&cached_host,&execution,continuation,13,&error)==LIE_BACKEND_FAILED);
        assert(!cached_host.valid&&cached_host.tokens.count==12);
        assert(device.target==12&&device.predictor==11&&device.forwards==forwards);
        device.fail_catch=false;
        assert(lie_qwen_session_sync(&cached_host,&execution,prompt,8,&error)==LIE_OK);
        assert(cached_host.valid&&device.target==8&&device.predictor==7);
    }
    std::cout<<"CPU Qwen session control oracle: "<<comparisons
             <<" prefix/chunk/MTP/reset/error/exception/allocation/recovery comparisons; no GPU/model forward\n";
}
