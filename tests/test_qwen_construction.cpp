// SPDX-License-Identifier: MIT
// Actual selected host factories and C API handoff, recording children only.
// No original weights, GPU operations or numerical model forward.
#include "lie/executor.h"
#include "lie/checked_release.hpp"
#include "lie/session_storage.hpp"
#include "lie/model_root.h"
#include "lie/gguf_reader.h"
#include "lie/resource_slot.h"
#include "lie/qwen_mtp_length.h"
#include "lie/qwen_model_construction.h"
#include "lie/steering.h"
#include "lie/qwen_matrix.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <thread>
#include <vector>
#include <iostream>
static std::string fault,close_fault;
static bool host_allocation_fault;
extern "C" void *__real_malloc(std::size_t);
extern "C" void *__wrap_malloc(std::size_t bytes) {
    return host_allocation_fault?nullptr:__real_malloc(bytes);
}
static unsigned live_resources=0,scope_depth=0;
struct Resource {
    std::string name;bool live=true;
    explicit Resource(const char *n):name(n){++live_resources;}
    bool LieClose(std::string *e) {
        if(!live)return true;
        if(close_fault==name){if(e)*e="close-"+name;return false;}
        live=false;--live_resources;return true;
    }
    bool LieCloseResources(std::string *e){return LieClose(e);}
    ~Resource(){assert(!live);}
};
struct lie_gguf_reader:Resource {
    lie_gguf_reader():Resource("mapped-reader"){}
};
extern "C" lie_status lie_gguf_reader_open(const char*,lie_gguf_reader** out,lie_error* e) {
    assert(out&&!*out);*out=new lie_gguf_reader();
    if(fault=="reader") {if(e)std::snprintf(e->message,sizeof(e->message),"reader");return LIE_BACKEND_FAILED;}
    return LIE_OK;
}
extern "C" lie_status lie_gguf_reader_close(lie_gguf_reader** out,lie_error* e) {
    if(!out||!*out)return LIE_OK;
    std::string detail;
    if(!(*out)->LieClose(&detail)) {
        if(e)std::snprintf(e->message,sizeof(e->message),"%s",detail.c_str());
        return LIE_BACKEND_FAILED;
    }
    delete *out;*out=nullptr;return LIE_OK;
}
namespace gufo::core {
enum class SessionMode {kAutoregressive,kSpeculative};
struct Region {int file_descriptor=4;};
struct GgufReader {
    lie_gguf_reader* source{};
    static std::unique_ptr<GgufReader> LieBorrow(lie_gguf_reader* source) {
        auto view=std::make_unique<GgufReader>();view->source=source;return view;
    }
    std::vector<Region> regions{{}};
    const auto& GetMappedRegions()const{return regions;}
};
}
namespace qfn {
namespace core = gufo::core;
constexpr unsigned kMaxMtpDraftTokens=7;
using gufo::core::GgufReader;
struct Config {unsigned num_layers=1,hidden_size=4,context_length=128,ple_head_dim=4;int ple_layer=-1;};
struct ModelOptions {
    unsigned decode_concurrency=1,max_draft_tokens=1,max_context=16,lie_context_limit=0;
    float lie_rope_attention=1;
    std::vector<float> lie_rope_inv_frequency;
    std::span<const float> lie_steering_values{};
    std::string mtp_model_path,vision_model_path;
};
struct ModelWeights {
    Config config;
    void LieGrowContext(unsigned requested){config.context_length=std::max(config.context_length,requested);}
    struct {unsigned shard=0,file_offset=0,rows=1,type=0;} ple_table;
    static std::optional<ModelWeights> Bind(const GgufReader&,std::string *e) {
        if(fault=="bind"){if(e)*e=fault;return {};}
        ModelWeights result;
        if(fault=="ngram"||fault=="ngram_throw")result.config.ple_layer=0;
        return result;
    }
};
struct MtpWeights {
    static std::optional<MtpWeights> Bind(const GgufReader&,const Config&,std::string*){return MtpWeights{};}
};
struct NgramTable:Resource {
    NgramTable():Resource("ngram"){}
    static bool LieOpen(int,unsigned,unsigned,unsigned,unsigned,std::unique_ptr<NgramTable>* out,std::string* e){
        *out=std::make_unique<NgramTable>();
        if(fault=="ngram_throw")throw std::runtime_error(fault);
        if(fault=="ngram"){if(e)*e=fault;return false;}
        return true;
    }
    static std::unique_ptr<NgramTable> Open(int,unsigned,unsigned,unsigned,unsigned,std::string*){return std::make_unique<NgramTable>();}
};
namespace tokenization {
struct QwenTokenizer {
    static std::unique_ptr<QwenTokenizer> CreateFromGguf(const GgufReader&,std::string *e) {
        if(fault=="tokenizer"){if(e)*e=fault;return nullptr;}
        return std::make_unique<QwenTokenizer>();
    }
};
}
namespace qwen::vision {
struct Encoder:Resource {
    Encoder():Resource("vision"){}
    static std::shared_ptr<Encoder> Open(const std::string&,const std::string&,unsigned) {
        if(fault=="vision")throw std::runtime_error(fault);
        return std::make_shared<Encoder>();
    }
    static bool LieOpen(const std::string&,const std::string&,unsigned,
                        std::shared_ptr<Encoder>* out,std::string* e) {
        if(fault=="vision_absent")return true;
        *out=std::make_shared<Encoder>();
        if(fault=="vision_throw")throw std::runtime_error(fault);
        if(fault=="vision") {if(e)*e=fault;return false;}
        return true;
    }
};
}
static void AssignError(std::string *e,const std::string& message){if(e)*e=message;}
namespace rocm {
struct Session:Resource {Session():Resource("native"){};};
struct DeviceModel:Resource {
    DeviceModel():Resource("device"){}
    static bool LieUpload(const ModelWeights&,const GgufReader&,const MtpWeights*,const GgufReader*,
        std::unique_ptr<DeviceModel> *out,std::string *e) {
        *out=std::make_unique<DeviceModel>();
        if(fault=="device_throw")throw std::runtime_error(fault);
        if(fault=="device"){if(e)*e=fault;return false;}
        return true;
    }
};
struct Executor:Resource {
    struct Options {
        unsigned max_batch=0,max_logit_rows=0,max_speculative=0;
        float lie_rope_attention=1;std::vector<float> lie_rope_inv_frequency;
        std::span<const float> lie_steering_values;
    };
    Executor():Resource("executor"){}
    static bool LieCreate(const DeviceModel&,NgramTable*,Options,std::unique_ptr<Executor>* out,std::string *e) {
        *out=std::make_unique<Executor>();
        if(fault=="executor_throw")throw std::runtime_error(fault);
        if(fault=="executor"){if(e)*e=fault;return false;}
        return true;
    }
    bool LieCreateSession(gufo::core::SessionMode,unsigned,std::unique_ptr<Session> *out,std::string *e) {
        *out=std::make_unique<Session>();
        if(fault=="native_throw")throw std::runtime_error(fault);
        if(fault=="native"){if(e)*e=fault;return false;}
        return true;
    }
};
}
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
class Session;
class Model:public std::enable_shared_from_this<Model> {
public:
    lie_release_plan lie_release_{};ModelOptions options_;
    lie_gguf_reader* reader_owned_{};lie_gguf_reader* mtp_reader_owned_{};
    std::unique_ptr<GgufReader> reader_,mtp_reader_;
    lie_resource_slot weights_owner_{};ModelWeights* weights_{};
    lie_resource_slot mtp_weights_owner_{};MtpWeights* mtp_weights_{};
    std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
    lie_resource_slot ngram_owner_{};NgramTable* ngram_{};
    lie_resource_slot vision_owner_{};
    std::shared_ptr<qwen::vision::Encoder>* vision_{};
    lie_resource_slot executor_owner_{};BorrowedExecutor executor_{};
    lie_resource_slot device_owner_{};BorrowedDeviceModel device_{};
    Model();~Model();bool LieClose(std::string*);
    bool LieAdoptDevice(std::unique_ptr<rocm::DeviceModel>,std::string*);
    bool LieAdoptExecutor(std::unique_ptr<rocm::Executor>,std::string*);
    bool LieAdoptNgram(std::unique_ptr<NgramTable>,std::string*);
    bool LieAdoptWeights(std::unique_ptr<ModelWeights>,std::string*);
    bool LieAdoptMtpWeights(std::unique_ptr<MtpWeights>,std::string*);
    bool LiePrepareVisionSlot(std::string*);
    static bool LieLoad(const std::string&,const ModelOptions&,std::shared_ptr<Model>*,std::string*);
    bool LieCreateSession(gufo::core::SessionMode,unsigned,std::unique_ptr<Session>*,std::string*,bool=false);
    unsigned PrefillCapacity()const{return 4;}
    unsigned DecodeConcurrency()const{return options_.decode_concurrency;}
    unsigned VocabSize()const{return 8;}
    unsigned MaxContext()const{return options_.max_context;}
    bool HasMtp()const{return bool(mtp_weights_);}
};
struct BorrowedDeviceSession {
    rocm::Session *value{};
    explicit operator bool()const noexcept{return value!=nullptr;}
    rocm::Session *get()const noexcept{return value;}
    rocm::Session *operator->()const noexcept{return value;}
    rocm::Session &operator*()const noexcept{return *value;}
    void reset()noexcept{value=nullptr;}
};
class Session {
public:
    lie_release_plan lie_release_{};Model* model_{};std::shared_ptr<Model> standalone_pin_;
    lie_resource_slot native_session_owner_{};BorrowedDeviceSession session_{};
    lie_qwen_mtp_length draft_length_{};lie::session_storage::QwenHost lie_host_;lie::session_storage::View<float> logits_{&lie_host_.logits};
    Session(Model*,std::shared_ptr<Model>,std::unique_ptr<rocm::Session>);
    ~Session();bool LieAdoptNative(std::unique_ptr<rocm::Session>,std::string*);
    bool LieClose(std::string*);
    bool LieConfigureSteering(float,float,std::string*){return true;}
};
#include "qwen_construction_engine.inc"
}
static lie_status close_runtime_model(void *,lie_error *) noexcept;
struct lie_qwen_preparation {};
static void lie_qwen_preparation_destroy(lie_qwen_preparation *) {}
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
    lie_steering_bank *steering_bank=nullptr;lie_steering_settings steering_defaults{};
    lie_qwen_matrix_observer matrix_observer{};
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
    lie_steering_policy *steering=nullptr;
    lie_sequence(){assert(lie_resource_slot_init(&session_owner,close_selected_session,
        destroy_selected_session,nullptr,nullptr)==LIE_OK);}
    lie_status PrepareSessionHolder(lie_error *e){
        if(session_holder)return LIE_OK;
        auto holder=std::make_unique<std::unique_ptr<qfn::Session>>();
        const auto status=lie_resource_slot_adopt(&session_owner,holder.get(),e);
        if(status==LIE_OK)session_holder=holder.release();
        return status;
    }
    ~lie_sequence(){
        assert(lie_resource_slot_release(&session_owner,nullptr)==LIE_OK);
        if(steering)lie_steering_policy_release(&steering);
    }
};
namespace lie_gufo {
struct MatrixObservationScope {
    explicit MatrixObservationScope(lie_qwen_matrix_observer*){++scope_depth;}
    ~MatrixObservationScope(){--scope_depth;}
};
}
static lie_status error(lie_error *e,lie_status s,const char *message) {
    if(e)std::snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static lie_status owner(const std::shared_ptr<Runtime>& r,lie_error *e,bool closing=false) {
    if(r->owner!=std::this_thread::get_id())return error(e,LIE_WRONG_OWNER,"wrong fixture owner");
    return lie_model_root_failed(&r->root)&&!closing?error(e,LIE_BACKEND_FAILED,"failed fixture runtime"):LIE_OK;
}
static lie_status close_preparation(lie_sequence*,lie_error*){return LIE_OK;}
#define LIE_GUFO_CONSTRUCTION_OWNERS 1
#define LIE_GUFO_CHECKED_ROOTS 1
#define LIE_GUFO_STATE_ACCESS 1
#define LIE_QWEN_Q2_OPTIMIZED 1
#include "qwen_construction_adapter.inc"
static lie_status open(lie_model **out,lie_error *e) {
    try {
        auto r=std::make_shared<Runtime>();qfn::ModelOptions options;const std::string path="fixture";
        std::string message;
        struct LoadGuard {
            lie_model_root *root{};
            ~LoadGuard() { if(root)assert(lie_model_root_abort_load(root,nullptr)==LIE_OK); }
        } load_guard;
#include "qwen_model_publication.inc"
        assert(lie_model_root_complete_load(&r->root,e)==LIE_OK);
        load_guard.root=nullptr;
        set_root_failed(r.get(),false);return LIE_OK;
    } catch(const std::exception& ex){return error(e,LIE_BACKEND_FAILED,ex.what());}
}
int main() {
    lie_error e{};
    for(const char *stage:{"reader","bind","vision","vision_throw","tokenizer","ngram","ngram_throw","device","device_throw","executor","executor_throw"}) {
        fault=stage;lie_model *m=nullptr;
        assert(open(&m,&e)==LIE_BACKEND_FAILED&&m&&lie_model_root_failed(&m->runtime->root));
        if(fault=="executor") {
            close_fault="device";assert(lie_model_close(&m,&e)==LIE_BACKEND_FAILED&&m);
            close_fault.clear();
        }
        if(fault=="ngram") {
            close_fault="ngram";assert(lie_model_close(&m,&e)==LIE_BACKEND_FAILED&&m);
            close_fault.clear();
        }
        if(fault=="reader") {
            close_fault="mapped-reader";assert(lie_model_close(&m,&e)==LIE_BACKEND_FAILED&&m);
            close_fault.clear();
        }
        if(fault=="vision") {
            close_fault="vision";assert(lie_model_close(&m,&e)==LIE_BACKEND_FAILED&&m);
            close_fault.clear();
        }
        assert(lie_model_close(&m,&e)==LIE_OK&&!m&&!live_resources&&!scope_depth);
        assert(lie_model_close(&m,&e)==LIE_INVALID&&!m);
    }
    {
        fault="vision_absent";lie_model *m=nullptr;
        assert(open(&m,&e)==LIE_OK&&m);
        assert(m->runtime->model->vision_ && !*m->runtime->model->vision_);
        assert(lie_model_close(&m,&e)==LIE_OK&&!m&&!live_resources&&!scope_depth);
    }
    {
        fault.clear();qfn::ModelOptions options;options.mtp_model_path="fixture-mtp";
        std::shared_ptr<qfn::Model> model;std::string detail;
        assert(qfn::Model::LieLoad("fixture",options,&model,&detail));
        assert(model&&model->reader_owned_&&model->mtp_reader_owned_);
        assert(model->reader_&&model->mtp_reader_);
        close_fault="mapped-reader";
        assert(!model->LieClose(&detail)&&model->reader_owned_);
        close_fault.clear();assert(model->LieClose(&detail));model.reset();
        assert(!live_resources&&!scope_depth);
    }
    for(const char *stage:{"native","native_throw"}) {
        fault.clear();lie_model *m=nullptr;assert(open(&m,&e)==LIE_OK&&m);
        fault=stage;lie_sequence *s=nullptr;
        assert(lie_sequence_create(m,&s,&e)==LIE_BACKEND_FAILED&&s&&s->session&&lie_model_root_failed(&m->runtime->root)&&!scope_depth);
        assert(s->session->model_==m->runtime->model&&!s->session->standalone_pin_);
        assert(lie_model_close(&m,&e)==LIE_OK&&!m&&live_resources);
        close_fault="native";assert(lie_sequence_close(&s,&e)==LIE_BACKEND_FAILED&&s);
        close_fault.clear();assert(lie_sequence_close(&s,&e)==LIE_OK&&!s&&!live_resources);
    }
    {
        fault.clear();lie_model *m=nullptr;assert(open(&m,&e)==LIE_OK&&m);
        std::unique_ptr<qfn::Session> standalone;std::string detail;
        assert(m->runtime->model->LieCreateSession(gufo::core::SessionMode::kAutoregressive,
            m->runtime->model->MaxContext(),&standalone,&detail));
        assert(standalone->standalone_pin_==*m->runtime->model_holder);
        assert(standalone->LieClose(&detail));standalone.reset();
        assert(lie_model_close(&m,&e)==LIE_OK&&!m&&!live_resources);
    }
    auto *empty=new lie_model{std::make_shared<Runtime>()};
    assert(lie_model_root_acquire(&empty->runtime->root,nullptr)==LIE_OK);
    assert(lie_model_close(&empty,&e)==LIE_OK&&!empty);
    {
        fault.clear();lie_model *m=nullptr;assert(open(&m,&e)==LIE_OK&&m);
        const auto before=live_resources;
        host_allocation_fault=true;lie_sequence *s=nullptr;
        assert(lie_sequence_create(m,&s,&e)==LIE_BACKEND_FAILED&&s&&!s->session);
        host_allocation_fault=false;
        assert(std::string(e.message)=="std::bad_alloc"&&lie_model_root_failed(&m->runtime->root));
        assert(live_resources==before&&!scope_depth);
        assert(lie_model_close(&m,&e)==LIE_OK&&!m&&live_resources);
        assert(lie_sequence_close(&s,&e)==LIE_OK&&!s&&!live_resources);
    }
    std::puts("CPU actual Qwen construction handoff: partial model/native session, throws and retained cleanup pass; no GPU/model forward");
}
