// SPDX-License-Identifier: MIT
// Actual selected engine/adapter host release bindings with recording children.
#include "lie/executor.h"
#include "lie/checked_release.hpp"
#include "lie/session_storage.hpp"
#include "lie/model_root.h"
#include "lie/gguf_reader.h"
#include "lie/resource_slot.h"
#include "lie/qwen_mtp_length.h"
#include <cassert>
#include <cstdio>
#include <memory>
#include <thread>
#include <string>
#include <vector>
#include <iostream>
static std::string fault;
static std::vector<std::string> events;
struct Resource {
    std::string name;bool live=true;
    explicit Resource(const char *label):name(label){}
    bool LieClose(std::string *error) {
        if(!live)return true;
        events.push_back(name);
        if(fault==name){if(error)*error="fault-"+name;return false;}
        live=false;return true;
    }
    bool LieCloseResources(std::string *e){return LieClose(e);}
    ~Resource(){assert(!live);}
};
struct lie_gguf_reader:Resource {
    lie_gguf_reader():Resource("reader-map"){}
};
extern "C" lie_status lie_gguf_reader_close(lie_gguf_reader** out,lie_error* e) {
    if(!out||!*out)return LIE_OK;
    std::string detail;
    if(!(*out)->LieClose(&detail)) {
        if(e)std::snprintf(e->message,sizeof(e->message),"%s",detail.c_str());
        return LIE_BACKEND_FAILED;
    }
    delete *out;*out=nullptr;return LIE_OK;
}
namespace qfn {
static void AssignError(std::string *error,const std::string& message){if(error)*error=message;}
namespace qwen::vision {using Encoder=::Resource;}
using NgramTable=Resource;
struct ModelWeights {~ModelWeights(){events.push_back("trunk-wrapper");}};
struct MtpWeights {~MtpWeights(){events.push_back("mtp-wrapper");}};
namespace rocm {using Session=Resource;using DeviceModel=Resource;using Executor=Resource;}
struct BorrowedDeviceModel {
    rocm::DeviceModel *value{};
    explicit operator bool()const noexcept{return value!=nullptr;}
    rocm::DeviceModel *get()const noexcept{return value;}
    rocm::DeviceModel *operator->()const noexcept{return value;}
    rocm::DeviceModel &operator*()const noexcept{return *value;}
    void reset()noexcept{value=nullptr;}
};
struct BorrowedExecutor {
    rocm::Executor *value{};
    explicit operator bool()const noexcept{return value!=nullptr;}
    rocm::Executor *get()const noexcept{return value;}
    rocm::Executor *operator->()const noexcept{return value;}
    rocm::Executor &operator*()const noexcept{return *value;}
    void reset()noexcept{value=nullptr;}
};
class Model:public std::enable_shared_from_this<Model> {
public:
    lie_release_plan lie_release_{};
    lie_resource_slot vision_owner_{};
    std::shared_ptr<qwen::vision::Encoder>* vision_{};
    lie_gguf_reader* reader_owned_{};lie_gguf_reader* mtp_reader_owned_{};
    std::unique_ptr<Resource> reader_,mtp_reader_;
    lie_resource_slot ngram_owner_{};NgramTable* ngram_{};
    lie_resource_slot weights_owner_{};ModelWeights* weights_{};
    lie_resource_slot mtp_weights_owner_{};MtpWeights* mtp_weights_{};
    lie_resource_slot executor_owner_{};BorrowedExecutor executor_{};
    lie_resource_slot device_owner_{};BorrowedDeviceModel device_{};
    struct {unsigned max_draft_tokens=7;} options_;
    unsigned DecodeConcurrency()const{return 1;}
    unsigned VocabSize()const{return 1;}
    Model();~Model();bool LieClose(std::string*);
    bool LieAdoptDevice(std::unique_ptr<rocm::DeviceModel>,std::string*);
    bool LieAdoptExecutor(std::unique_ptr<rocm::Executor>,std::string*);
    bool LieAdoptNgram(std::unique_ptr<NgramTable>,std::string*);
    bool LieAdoptWeights(std::unique_ptr<ModelWeights>,std::string*);
    bool LieAdoptMtpWeights(std::unique_ptr<MtpWeights>,std::string*);
    bool LiePrepareVisionSlot(std::string*);
};
struct BorrowedDeviceSession {
    qfn::rocm::Session *value{};
    explicit operator bool()const noexcept{return value!=nullptr;}
    qfn::rocm::Session *get()const noexcept{return value;}
    qfn::rocm::Session *operator->()const noexcept{return value;}
    qfn::rocm::Session &operator*()const noexcept{return *value;}
    void reset()noexcept{value=nullptr;}
};
class Session {
public:
    lie_release_plan lie_release_{};
    Model* model_{};std::shared_ptr<Model> standalone_pin_;
    lie_resource_slot native_session_owner_{};
    BorrowedDeviceSession session_{};
    lie_qwen_mtp_length draft_length_{};
    lie::session_storage::QwenHost lie_host_;
    lie::session_storage::View<float> logits_{&lie_host_.logits};
    Session(Model*,std::shared_ptr<Model>,std::unique_ptr<rocm::Session>);
    ~Session();bool LieAdoptNative(std::unique_ptr<rocm::Session>,std::string*);
    bool LieClose(std::string*);
};
#include "qwen_engine_release.inc"
}
static lie_status close_runtime_model(void *,lie_error *) noexcept;
struct lie_qwen_preparation {};
static void lie_qwen_preparation_destroy(lie_qwen_preparation *p) {
    if(p)events.push_back("preparation");
    delete p;
}
static lie_status close_selected_model(void *,void *,lie_error *) noexcept;
static void destroy_selected_model(void *,void *) noexcept;
static lie_status close_selected_session(void *,void *,lie_error *) noexcept;
static void destroy_selected_session(void *,void *) noexcept;
struct Runtime {
    lie_model_root root{};
    lie_qwen_preparation *preparation{};
    lie_resource_slot model_owner{};
    std::shared_ptr<qfn::Model> *model_holder{};
    qfn::Model *model{};
    std::thread::id owner=std::this_thread::get_id();
    Runtime(){
        assert(lie_resource_slot_init(&model_owner,close_selected_model,
            destroy_selected_model,nullptr,nullptr)==LIE_OK);
        assert(lie_model_root_init(&root,close_runtime_model,this,nullptr)==LIE_OK);
    }
    lie_status PrepareModelHolder(lie_error *e) {
        if(model_holder)return LIE_OK;
        auto holder=std::make_unique<std::shared_ptr<qfn::Model>>();
        const auto status=lie_resource_slot_adopt(&model_owner,holder.get(),e);
        if(status==LIE_OK)model_holder=holder.release();
        return status;
    }
};
struct lie_model {std::shared_ptr<Runtime> runtime;};
struct lie_sequence {
    std::shared_ptr<Runtime> runtime;
    lie_resource_slot session_owner{};
    std::unique_ptr<qfn::Session> *session_holder{};
    qfn::Session *session{};
    lie_sequence(){assert(lie_resource_slot_init(&session_owner,close_selected_session,
        destroy_selected_session,nullptr,nullptr)==LIE_OK);}
    lie_status PrepareSessionHolder(lie_error *e){
        if(session_holder)return LIE_OK;
        auto holder=std::make_unique<std::unique_ptr<qfn::Session>>();
        const auto status=lie_resource_slot_adopt(&session_owner,holder.get(),e);
        if(status==LIE_OK)session_holder=holder.release();
        return status;
    }
    ~lie_sequence(){assert(lie_resource_slot_release(&session_owner,nullptr)==LIE_OK);}
};
struct lie_vision_prompt {std::shared_ptr<Runtime> runtime;};
static lie_status error(lie_error *e,lie_status s,const char *text) {
    if(e)std::snprintf(e->message,sizeof(e->message),"%s",text);
    return s;
}
static lie_status owner(const std::shared_ptr<Runtime>&r,lie_error *e,bool closing=false) {
    if(r->owner!=std::this_thread::get_id())return error(e,LIE_WRONG_OWNER,"Wrong test owner");
    return lie_model_root_failed(&r->root)&&!closing?error(e,LIE_BACKEND_FAILED,"Poisoned test runtime"):LIE_OK;
}
static bool preparation_fault=false;
static lie_status close_preparation(lie_sequence*,lie_error *e) {
    return preparation_fault?error(e,LIE_BACKEND_FAILED,"Preparation close fault"):LIE_OK;
}
#define LIE_GUFO_CHECKED_ROOTS 1
#define LIE_GUFO_CONSTRUCTION_OWNERS 1
#define LIE_QWEN_Q2_OPTIMIZED 1
#include "qwen_adapter_release.inc"
static lie_model* create() {
    auto *m=new lie_model;
    m->runtime=std::make_shared<Runtime>();
    assert(m->runtime->PrepareModelHolder(nullptr)==LIE_OK);
    *m->runtime->model_holder=std::make_shared<qfn::Model>();
    m->runtime->model=m->runtime->model_holder->get();
    m->runtime->preparation=new lie_qwen_preparation;
    auto &model=*m->runtime->model;
    assert(model.LiePrepareVisionSlot(nullptr));
    *model.vision_=std::make_shared<Resource>("vision");
    assert(model.LieAdoptExecutor(std::make_unique<Resource>("executor"),nullptr));
    assert(model.LieAdoptDevice(std::make_unique<Resource>("weights"),nullptr));
    assert(model.LieAdoptNgram(std::make_unique<Resource>("reader"),nullptr));
    assert(model.LieAdoptWeights(std::make_unique<qfn::ModelWeights>(),nullptr));
    assert(model.LieAdoptMtpWeights(std::make_unique<qfn::MtpWeights>(),nullptr));
    model.reader_owned_=new lie_gguf_reader();
    assert(lie_model_root_acquire(&m->runtime->root,nullptr)==LIE_OK);return m;
}
int main() {
    lie_error e{};
    for(const char* failure:{"sequence","vision","executor","weights","reader","reader-map"}) {
        auto *m=create();auto *s=new lie_sequence;
        s->runtime=m->runtime;
        assert(s->PrepareSessionHolder(nullptr)==LIE_OK);
        *s->session_holder=std::make_unique<qfn::Session>(m->runtime->model,
            std::shared_ptr<qfn::Model>{},std::make_unique<Resource>("sequence"));
        s->session=s->session_holder->get();
        assert(lie_model_root_acquire(&s->runtime->root,nullptr)==LIE_OK);
        const std::weak_ptr<Runtime> weak=m->runtime;
        const std::weak_ptr<qfn::Model> model_weak=*m->runtime->model_holder;
        auto *before=s;events.clear();fault=failure;
        assert(lie_model_close(&m,&e)==LIE_OK&&!m&&events.empty()&&!weak.expired());
        assert(lie_sequence_close(&s,&e)==LIE_BACKEND_FAILED&&s==before&&lie_model_root_failed(&s->runtime->root));
        assert(!weak.expired()&&!model_weak.expired()&&events.back()==failure);
        fault.clear();assert(lie_sequence_close(&s,&e)==LIE_OK&&!s&&weak.expired()&&model_weak.expired());
        std::vector<std::string> expected={"sequence","preparation","vision","executor","weights","reader",
            "mtp-wrapper","trunk-wrapper","reader-map"};
        std::vector<std::string> collapsed;
        for(const auto& event:events)if(collapsed.empty()||collapsed.back()!=event)collapsed.push_back(event);
        assert(collapsed==expected);
    }
    auto *m=create();auto *prompt=new lie_vision_prompt{m->runtime};
    assert(lie_model_root_acquire(&prompt->runtime->root,nullptr)==LIE_OK);
    const std::weak_ptr<Runtime> weak=m->runtime;events.clear();fault="vision";
    assert(lie_model_close(&m,&e)==LIE_OK&&!m&&events.empty());
    assert(lie_vision_prompt_close(&prompt,&e)==LIE_BACKEND_FAILED&&prompt&&!weak.expired());
    fault.clear();assert(lie_vision_prompt_close(&prompt,&e)==LIE_OK&&!prompt&&weak.expired());
    m=create();events.clear();auto *saved=m;
    std::thread wrong([&]{assert(lie_model_close(&m,&e)==LIE_WRONG_OWNER&&m==saved);});wrong.join();
    assert(events.empty());assert(lie_model_close(&m,&e)==LIE_OK&&!m);
    m=create();auto *s=new lie_sequence;s->runtime=m->runtime;
    assert(s->PrepareSessionHolder(nullptr)==LIE_OK);
    *s->session_holder=std::make_unique<qfn::Session>(m->runtime->model,
        std::shared_ptr<qfn::Model>{},std::make_unique<Resource>("sequence"));
    s->session=s->session_holder->get();
    assert(lie_model_root_acquire(&s->runtime->root,nullptr)==LIE_OK);
    preparation_fault=true;events.clear();
    assert(lie_sequence_close(&s,&e)==LIE_BACKEND_FAILED&&s&&events.empty());
    preparation_fault=false;assert(lie_sequence_close(&s,&e)==LIE_OK&&!s);
    assert(lie_model_close(&m,&e)==LIE_OK&&!m);
    std::cout<<"CPU actual Qwen published-root retirement: faults/shared lifetime/owner/preparation pass; no GPU\n";
}
