// SPDX-License-Identifier: MIT
// Opt-in transitional adapter; NOT the autonomous LIE backend.
// Whole-model delegation is permitted for bootstrap, then refactored by contract.
// First-party boundary over the pinned upstream API and the verified state/
// sampler source variant. Numerical forward remains delegated; no kernels copied.
#ifndef LIE_GUFO_ADAPTER_OPT_IN
#error "Gufo adapter requires explicit opt-in; see docs/BACKEND.md"
#endif
#include "lie/executor.h"
#include "lie/live_session.h"
#include "lie/model_root.h"
#include "lie/model_open.h"
#include "lie/resource_slot.h"
#include "lie/model_files.h"
#include "lie/qwen_matrix.h"
#include "gufo_matrix_observer.hpp"
#include "lie/preparation.h"
#include "lie/qwen_preparation.h"
#if defined(LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC) && LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
#include "lie/qwen_row_retention.h"
#endif
#include "lie/sequence_policy.h"
#include "lie/prefill.h"
#include "lie/qwen_chat.h"
#include "lie/qwen_vision_prepare.h"
#if LIE_C17_QWEN_TOKENIZER
#include "lie/qwen_tokenizer.h"
#include "gufo_vision_tokenizer.hpp"
#endif
#include "lie/mtp.h"
#include "lie/kernel_plan.h"
#include "lie/qwen_hc_moe_next.h"
#include "lie/sampling_observer.h"
#include "lie/activation_observer.h"
#include "gufo_terminal_observer.hpp"
#include "lie/vision.h"
#include "lie/state.h"
#include "lie/store.h"
#include "lie/steering.h"
#include "lie/steering_state.h"
#include "gufo_chat.hpp"
#include "gufo_tool_constraints.hpp"
#include "gufo_prompt.hpp"
#include "src/models/qwen38_flash_next/engine.hpp"
#include "gufo_selected_request_sampler.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/core/gguf_reader.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <array>
#include <memory>
#include <optional>
#include <cmath>
#include <stdexcept>
#include <vector>
#ifdef LIE_GUFO_STATE_ACCESS
#include "gufo-state/access.hpp"
#include "gufo_matrix_plan.hpp"
#include "gufo_sampling_observer.hpp"
#include "gufo_activation_observer.hpp"
#endif

extern "C" void lie_gufo_quiesce_or_exit(void) noexcept;
extern "C" int lie_gufo_device_identity(char *,size_t) noexcept;
extern "C" lie_status lie_gufo_device_validate(lie_error *) noexcept;
namespace qfn = gufo::models::qwen38_flash_next;
static std::atomic<uint64_t> next_state_domain{1};
static lie_status close_runtime_model(void *,lie_error *) noexcept;
#if LIE_QWEN_Q2_OPTIMIZED && defined(LIE_GUFO_CONSTRUCTION_OWNERS)
static lie_status close_selected_model(void *object,void *,lie_error *e) noexcept {
    auto *holder=static_cast<std::shared_ptr<qfn::Model> *>(object);
    if(!*holder)return LIE_OK;
    try {
        std::string detail;
        if((*holder)->LieClose(&detail))return LIE_OK;
        if(e)std::snprintf(e->message,sizeof(e->message),"%s",detail.c_str());
    } catch(const std::exception& ex) {
        if(e)std::snprintf(e->message,sizeof(e->message),"%s",ex.what());
    } catch(...) {
        if(e)std::snprintf(e->message,sizeof(e->message),"Unknown model close exception");
    }
    return LIE_BACKEND_FAILED;
}
static void destroy_selected_model(void *object,void *) noexcept {
    delete static_cast<std::shared_ptr<qfn::Model> *>(object);
}
#endif
#if LIE_C17_QWEN_TOKENIZER
static bool qwen_is_stop_token(const void *context,int32_t token) noexcept {
    return lie_qwen_token_is_stop(
        static_cast<const lie_qwen_tokenizer *>(context),token);
}
#ifdef LIE_GUFO_MTP_VOCAB_TOKENIZER
static bool qwen_is_special_token(const void *context,int32_t token) noexcept {
    return lie_qwen_token_is_control(
        static_cast<const lie_qwen_tokenizer *>(context),token);
}
#endif
#endif
struct Runtime {
    lie_model_root root{};
    lie_attention_dispatch_counter attention_dispatch{};
    lie_qwen_matrix_observer matrix_observer{};
    lie_qwen_output_binding output_binding{};
#if LIE_QWEN_Q2_OPTIMIZED && defined(LIE_GUFO_CONSTRUCTION_OWNERS)
    lie_resource_slot model_owner{};
    std::shared_ptr<qfn::Model> *model_holder{};
    qfn::Model *model{};
#else
    std::shared_ptr<qfn::Model> model;
#endif
    lie_qwen_preparation *preparation{};
#if LIE_C17_QWEN_TOKENIZER
    lie_qwen_tokenizer *tokenizer{};
#endif
    std::uint32_t chunk{}, width{1}, drafts{};
    uint8_t state_quant{};
    bool vision_admitted{false};
    uint64_t state_domain{next_state_domain.fetch_add(1)};
    lie_rope_plan rope{};
    lie_steering_bank *steering_bank{};
    lie_steering_info steering_bank_info{};
    lie_steering_settings steering_defaults{};
    lie_model_files *state_files{};
    std::shared_ptr<const gufo::sampling::ConstraintVocabulary> vocabulary;
#if !LIE_C17_QWEN_TOKENIZER
    std::unique_ptr<lie_gufo::PromptVocabulary> prompt_vocabulary;
#endif
#if defined(LIE_GUFO_STATE_ACCESS) && LIE_C17_SAMPLING
    lie_penalty_options dry_breaker_key{};
    std::shared_ptr<const std::vector<lie_dry_breaker>> dry_breakers;
#endif
    Runtime(){
        lie_error root_error{};
#if LIE_QWEN_Q2_OPTIMIZED && defined(LIE_GUFO_CONSTRUCTION_OWNERS)
        if(lie_resource_slot_init(&model_owner,close_selected_model,
                destroy_selected_model,nullptr,&root_error)!=LIE_OK)
            throw std::logic_error(root_error.message);
#endif
        if(lie_model_root_init(&root,close_runtime_model,this,&root_error)!=LIE_OK)
            throw std::logic_error(root_error.message);
        if(lie_model_files_open(&state_files,&root_error)!=LIE_OK)
            throw std::bad_alloc();
        lie_attention_dispatch_init(&attention_dispatch,
#if defined(LIE_GUFO_STATE_ACCESS) && LIE_ATTENTION_DISPATCH_STATS
                                    true,
#else
                                    false,
#endif
                                    state_domain);
    }
    ~Runtime(){
#if LIE_QWEN_Q2_OPTIMIZED && defined(LIE_GUFO_CONSTRUCTION_OWNERS)
        lie_qwen_preparation_destroy(preparation);
        preparation=nullptr;
        lie_error model_error{};
        if(lie_resource_slot_release(&model_owner,&model_error)!=LIE_OK){
            std::fprintf(stderr,"%s\n",model_error.message);std::abort();
        }
#endif
#if LIE_C17_QWEN_TOKENIZER
        lie_qwen_tokenizer_close(&tokenizer);
#endif
        lie_qwen_preparation_destroy(preparation);
        lie_error close_error{};
        if(lie_model_files_close(&state_files,&close_error)!=LIE_OK){
            std::fprintf(stderr,"%s\n",close_error.message);std::abort();
        }
        if(steering_bank)lie_steering_bank_release(&steering_bank);
    }
#if LIE_QWEN_Q2_OPTIMIZED && defined(LIE_GUFO_CONSTRUCTION_OWNERS)
    lie_status PrepareModelHolder(lie_error *e) {
        if(model_holder)return LIE_OK;
        auto holder=std::make_unique<std::shared_ptr<qfn::Model>>();
        const auto status=lie_resource_slot_adopt(&model_owner,holder.get(),e);
        if(status!=LIE_OK)return status;
        model_holder=holder.release();
        return LIE_OK;
    }
#endif
};
static void set_root_failed(Runtime *runtime, bool failed) noexcept {
    lie_error root_error{};
    if(lie_model_root_set_failed(&runtime->root,failed,&root_error)!=LIE_OK)
        std::abort(); // Creator-thread/root invariant; never resume inference.
}
static lie_status close_runtime_model(void *context,lie_error *e) noexcept {
    auto *runtime=static_cast<Runtime *>(context);
#ifdef LIE_GUFO_CHECKED_ROOTS
#if LIE_QWEN_Q2_OPTIMIZED && defined(LIE_GUFO_CONSTRUCTION_OWNERS)
    // Preparation borrows the admitted row reader and stage. Retire it before
    // the slot closes the model that owns those numerical leaves.
    lie_qwen_preparation_destroy(runtime->preparation);
    runtime->preparation=nullptr;
    const auto status=lie_resource_slot_release(&runtime->model_owner,e);
    if(status!=LIE_OK)set_root_failed(runtime,true);
    else {runtime->model_holder=nullptr;runtime->model=nullptr;}
    return status;
#else
    if(!runtime->model)return LIE_OK;
    try {
        std::string detail;
        if(!runtime->model->LieClose(&detail)) {
            set_root_failed(runtime,true);
            if(e)std::snprintf(e->message,sizeof(e->message),"%s",detail.c_str());
            return LIE_BACKEND_FAILED;
        }
        return LIE_OK;
    } catch(const std::exception& ex) {
        set_root_failed(runtime,true);
        if(e)std::snprintf(e->message,sizeof(e->message),"%s",ex.what());
        return LIE_BACKEND_FAILED;
    } catch(...) {
        set_root_failed(runtime,true);
        if(e)std::snprintf(e->message,sizeof(e->message),"Unknown model close exception");
        return LIE_BACKEND_FAILED;
    }
#endif
#else
    (void)runtime;(void)e;return LIE_OK;
#endif
}
struct lie_model { std::shared_ptr<Runtime> runtime; };
static uint32_t vocab_size(const Runtime& runtime) noexcept {
#if LIE_C17_QWEN_TOKENIZER
    return lie_qwen_tokenizer_vocab_size(runtime.tokenizer);
#else
    return runtime.model->VocabSize();
#endif
}
#if LIE_C17_QWEN_TOKENIZER
static lie_status qwen_ids(const Runtime& runtime,std::string_view text,int special,
                           std::vector<int32_t>& ids,lie_error *e) {
    size_t required=0;
    auto rc=lie_qwen_tokenize(runtime.tokenizer,text.data(),text.size(),special,
                             nullptr,0,&required,e);
    if(rc!=LIE_BUFFER_SMALL && rc!=LIE_OK)return rc;
    ids.resize(required);
    return lie_qwen_tokenize(runtime.tokenizer,text.data(),text.size(),special,
                             ids.data(),ids.size(),&required,e);
}
static std::string qwen_piece(const lie_qwen_tokenizer *tokenizer,int32_t token) {
    lie_error e{};size_t bytes=0;
    auto rc=lie_qwen_token_text(tokenizer,token,nullptr,0,&bytes,&e);
    if(rc!=LIE_BUFFER_SMALL && rc!=LIE_OK)throw std::runtime_error(e.message);
    std::string piece(bytes,'\0');
    if(lie_qwen_token_text(tokenizer,token,piece.data(),piece.size(),&bytes,&e)!=LIE_OK)
        throw std::runtime_error(e.message);
    return piece;
}
#if LIE_QWEN_Q2_OPTIMIZED
static lie_status qwen_vision_encode_alloc(void *context,const char *text,
                                           size_t bytes,uint32_t **out,
                                           size_t *count,lie_error *e) noexcept {
    if(!out||*out||!count){
        if(e)std::snprintf(e->message,sizeof(e->message),"invalid vision token output");
        return LIE_INVALID;
    }
    int32_t *ids=nullptr;
    const auto rc=lie_qwen_tokenize_alloc(
        static_cast<const lie_qwen_tokenizer *>(context),text,bytes,1,
        &ids,count,e);
    *out=reinterpret_cast<uint32_t *>(ids);
    return rc;
}
static void qwen_vision_release_ids(void *,uint32_t **ids) noexcept {
    if(!ids)return;
    auto *owned=reinterpret_cast<int32_t *>(*ids);
    lie_qwen_token_ids_free(&owned);
    *ids=nullptr;
}
#endif
static std::vector<int32_t> qwen_model_tokenize(const void *context,
                                                 std::string_view text) {
    const auto *tokenizer=static_cast<const lie_qwen_tokenizer *>(context);
    lie_error e{};int32_t *data=nullptr;size_t count=0;
    if(lie_qwen_tokenize_alloc(tokenizer,text.data(),text.size(),1,
                              &data,&count,&e)!=LIE_OK)
        throw std::runtime_error(e.message);
    std::vector<int32_t> result;
    try { if(count)result.assign(data,data+count); }
    catch(...) { lie_qwen_token_ids_free(&data);throw; }
    lie_qwen_token_ids_free(&data);
    return result;
}
static std::string qwen_model_token_text(const void *context,int32_t token) {
    const auto *tokenizer=static_cast<const lie_qwen_tokenizer *>(context);
    if(token<0 || static_cast<uint32_t>(token)>=lie_qwen_tokenizer_vocab_size(tokenizer))
        return {};
    return qwen_piece(tokenizer,token);
}
static int32_t qwen_model_eos_token(const void *context) noexcept {
    return lie_qwen_tokenizer_eos_id(
        static_cast<const lie_qwen_tokenizer *>(context));
}
#endif
struct lie_vision_prompt { std::shared_ptr<Runtime> runtime;std::shared_ptr<const gufo::models::qwen::vision::Prompt> prompt; };
#if LIE_QWEN_Q2_OPTIMIZED && defined(LIE_GUFO_CONSTRUCTION_OWNERS)
static lie_status close_selected_session(void *object,void *,lie_error *e) noexcept {
    auto *holder=static_cast<std::unique_ptr<qfn::Session> *>(object);
    if(!*holder)return LIE_OK;
    try {
        std::string detail;
        if((*holder)->LieClose(&detail))return LIE_OK;
        if(e)std::snprintf(e->message,sizeof(e->message),"%s",detail.c_str());
    } catch(const std::exception& ex) {
        if(e)std::snprintf(e->message,sizeof(e->message),"%s",ex.what());
    } catch(...) {
        if(e)std::snprintf(e->message,sizeof(e->message),"Unknown sequence close exception");
    }
    return LIE_BACKEND_FAILED;
}
static void destroy_selected_session(void *object,void *) noexcept {
    delete static_cast<std::unique_ptr<qfn::Session> *>(object);
}
#endif
struct lie_sequence {
    std::shared_ptr<Runtime> runtime;
#if LIE_QWEN_Q2_OPTIMIZED && defined(LIE_GUFO_CONSTRUCTION_OWNERS)
    lie_resource_slot session_owner{};
    std::unique_ptr<qfn::Session> *session_holder{};
    qfn::Session *session{};
#else
    std::unique_ptr<qfn::Session> session;
#endif
    qfn::RequestSampler sampler;
    std::atomic<bool> cancelled{false};
    lie_sequence_control control{};
    lie_steering_policy *steering{};
    lie_qwen_preparation_sequence preparation{};
    lie_sequence(){
        lie_sequence_control_init(&control);
#if LIE_QWEN_Q2_OPTIMIZED && defined(LIE_GUFO_CONSTRUCTION_OWNERS)
        lie_error slot_error{};
        if(lie_resource_slot_init(&session_owner,close_selected_session,
                destroy_selected_session,nullptr,&slot_error)!=LIE_OK)
            throw std::logic_error(slot_error.message);
#endif
    }
    ~lie_sequence(){
#if LIE_QWEN_Q2_OPTIMIZED && defined(LIE_GUFO_CONSTRUCTION_OWNERS)
        lie_error slot_error{};
        if(lie_resource_slot_release(&session_owner,&slot_error)!=LIE_OK){
            std::fprintf(stderr,"%s\n",slot_error.message);std::abort();
        }
#endif
        if(steering)lie_steering_policy_release(&steering);
    }
#if LIE_QWEN_Q2_OPTIMIZED && defined(LIE_GUFO_CONSTRUCTION_OWNERS)
    lie_status PrepareSessionHolder(lie_error *e) {
        if(session_holder)return LIE_OK;
        auto holder=std::make_unique<std::unique_ptr<qfn::Session>>();
        const auto status=lie_resource_slot_adopt(&session_owner,holder.get(),e);
        if(status!=LIE_OK)return status;
        session_holder=holder.release();
        return LIE_OK;
    }
#endif
};
namespace {
class SequenceTerminalScope {
    std::array<lie_gufo::TerminalSlot,LIE_DECODE_MAX_ROWS> slots_{};
    static const lie_gufo::TerminalSlot *prepare(decltype(slots_)& slots,
        lie_sequence *const *rows,size_t n) noexcept {
#if LIE_QWEN_Q2_OPTIMIZED && defined(LIE_GUFO_CONSTRUCTION_OWNERS)
        for(size_t i=0;i<n;++i)slots[i]={rows[i]->session,&rows[i]->control.terminal_token};
#else
        for(size_t i=0;i<n;++i)slots[i]={rows[i]->session.get(),&rows[i]->control.terminal_token};
#endif
        return slots.data();
    }
    lie_gufo::TerminalScope scope_;
public:
    SequenceTerminalScope(lie_sequence *const *rows,size_t n) noexcept
      :scope_(prepare(slots_,rows,n),n){}
};
lie_status error(lie_error *e, lie_status s, const char *message) noexcept {
    if (e) std::snprintf(e->message, sizeof(e->message), "%s", message);
    return s;
}
lie_status owner(const std::shared_ptr<Runtime> &r, lie_error *e, bool closing = false) noexcept {
#ifdef LIE_GUFO_STATE_ACCESS
    if(lie_gufo::sampling_observer_callback||lie_gufo::activation_observer_callback)
        return error(e,LIE_INVALID,"executor reentry from diagnostic observer");
#endif
    if (!lie_model_root_on_owner_thread(&r->root)) return error(e, LIE_WRONG_OWNER, "device worker ownership violation");
    if (lie_model_root_failed(&r->root) && !closing) return error(e, LIE_BACKEND_FAILED, "model is poisoned; no retry permitted");
    return LIE_OK;
}
template<class F> lie_status guarded(const std::shared_ptr<Runtime> &r, lie_error *e, F f) noexcept {
    auto status = owner(r, e); if (status != LIE_OK) return status;
    if (e) e->message[0] = 0;
    try { lie_gufo::MatrixObservationScope matrices(&r->matrix_observer);return f(); }
    catch (const std::exception &ex) { set_root_failed(r.get(),true); lie_gufo_quiesce_or_exit(); return error(e, LIE_BACKEND_FAILED, ex.what()); }
    catch (...) { set_root_failed(r.get(),true); lie_gufo_quiesce_or_exit(); return error(e, LIE_BACKEND_FAILED, "unknown backend exception"); }
}
lie_status failed(const std::shared_ptr<Runtime> &r, lie_error *e, const std::string &message) noexcept {
    set_root_failed(r.get(),true); lie_gufo_quiesce_or_exit(); return error(e, LIE_BACKEND_FAILED, message.c_str());
}
/* C17 owns frontier admission and confirmation. These borrowed snapshots do
 * not transfer Gufo Session storage or numerical forward ownership. */
static lie_sequence_frontier frontier(lie_sequence *s) noexcept {
    return {s,s->runtime.get(),static_cast<uint32_t>(s->session->Position()),
        static_cast<uint32_t>(s->session->ContextSize()),vocab_size(*s->runtime),
        s->session->IsValid(),s->control.stopped,s->cancelled.load(),s->control.forced_token};
}
static lie_sequence_setup_state setup_state(lie_sequence *s) noexcept {
    return {s->session->Position(),s->control.live_configuring,s->control.sampling_started,
        s->control.stopped,false,s->control.prefill_chunk};
}
static lie_status plan_decode(lie_sequence *const *rows,const uint32_t *limits,
    size_t n,uint32_t capacity,uint32_t burst,lie_sequence_decode_plan *plan,lie_error *e) {
    std::array<lie_sequence_frontier,LIE_DECODE_MAX_ROWS> views{};
    for(size_t i=0;i<n;++i) {
        if(!rows[i]||rows[i]->runtime!=rows[0]->runtime)
            return error(e,LIE_INVALID,"batch model mismatch");
        views[i]=frontier(rows[i]);
    }
    return lie_sequence_plan_decode(views.data(),limits,n,capacity,burst,plan,e);
}
/* Only lifetime glue stays C++. C17 owns admission, reservations, history and
 * actual-frontier confirmation. Rejected target rows/predictor work are excluded. */
struct SteeringStep {
    lie_steering_update *update{};
    SteeringStep() = default;
    SteeringStep(const SteeringStep&) = delete;
    SteeringStep& operator=(const SteeringStep&) = delete;
    ~SteeringStep(){if(update)lie_steering_update_discard(&update);}
    lie_status prepare(lie_sequence *s,uint64_t maximum,lie_error *e) {
        if(!s->steering)return LIE_OK;
        auto rc=lie_steering_forward_prepare(s->steering,s->session->Position(),maximum,&update,e);
        if(rc==LIE_BACKEND_FAILED)return failed(s->runtime,e,e?e->message:"model steering frontier divergence");
        return rc;
    }
    lie_status complete(lie_sequence *s,lie_error *e) {
        if(!s->steering)return LIE_OK;
        auto rc=lie_steering_forward_complete(s->steering,&update,s->session->Position(),e);
        if(rc!=LIE_OK)return failed(s->runtime,e,e?e->message:"unconfirmed model steering frontier");
        return LIE_OK;
    }
};
/* C17 owns staging/confirmation. No observations from decode/captured graphs;
 * destruction keeps exceptions and incomplete calls explicitly unconfirmed. */
struct AttentionDispatchStep {
    lie_attention_dispatch_counter *counter;
    bool active;
    explicit AttentionDispatchStep(lie_attention_dispatch_counter *c,bool changed)
        :counter(c),active(changed&&lie_attention_dispatch_begin(c)==LIE_DISPATCH_OK){}
    ~AttentionDispatchStep(){if(active)(void)lie_attention_dispatch_finish(counter,false);}
    void complete(){if(active){(void)lie_attention_dispatch_finish(counter,true);active=false;}}
};
}
#include "gufo_preparation.hpp"
extern "C" const char *lie_backend_name(void) { return "gufo-embedded-f783fedb"; }
extern "C" int lie_backend_is_synthetic(void) { return 0; }
extern "C" const char *lie_backend_state_format(void) {
#ifdef LIE_DS4_RUNTIME_CACHE
    return "ds4-kvc-payload";
#elif defined(LIE_GUFO_STATE_ACCESS)
    return "lie-aligned-components";
#else
    return "none";
#endif
}
extern "C" int lie_backend_prefix_state_supported(void) {
#ifdef LIE_GUFO_STATE_ACCESS
    return 1;
#else
    return 0;
#endif
}
static lie_status open_model(const char *path, const lie_model_options *o, uint32_t width, const char *mtp_path, uint32_t drafts, const char *vision, lie_model **out, lie_error *e,
                             const lie_steering_model_options *steering=nullptr) {
    if (!width || width>LIE_DECODE_MAX_ROWS || !path || !*path || !o || !out || *out || o->abi_version != LIE_EXECUTOR_ABI ||
        o->struct_bytes != sizeof(*o) || !o->context_tokens || o->context_tokens > INT32_MAX ||
        !o->prefill_chunk_tokens || o->prefill_chunk_tokens > LIE_PREFILL_MAX_CHUNK ||
        !lie_rope_profile_name(o->rope_profile))
        return error(e, LIE_INVALID, "invalid model options/output handle");
#ifndef LIE_GUFO_STATE_ACCESS
    if(o->prefill_chunk_tokens>LIE_PREFILL_DEFAULT_CHUNK)
        return error(e,LIE_UNSUPPORTED,"larger prefill requires the verified capacity provider");
#endif
#if !LIE_DIRECTIONAL_STEERING || !defined(LIE_GUFO_STATE_ACCESS) || !defined(LIE_DS4_RUNTIME_CACHE)
    if(steering)return error(e,LIE_UNSUPPORTED,"steering requires the enabled verified DS4 state provider");
#endif
#ifdef LIE_GUFO_CONSTRUCTION_OWNERS
    struct LoadGuard {
        lie_model_root *root{};
        ~LoadGuard() {
            if(!root)return;
            lie_error cleanup{};
            if(lie_model_root_abort_load(root,&cleanup)!=LIE_OK)std::abort();
        }
    } load_guard;
#endif
    std::string template_error, message;
    std::unique_ptr<gufo::core::GgufReader> metadata;
    std::shared_ptr<Runtime> r;
    std::optional<qfn::Config> config;
    lie_rope_plan rope{};
    std::optional<qfn::ModelOptions> options;
#ifdef LIE_DS4_RUNTIME_CACHE
    gufo::core::GgmlType precheck_quant{};
#endif
    auto pin_files=[&](const gufo::core::GgufReader& reader){
        for(const auto& region:reader.GetMappedRegions()){
            const auto rc=lie_model_files_pin(r->state_files,
                region.file_descriptor,e);
            if(rc!=LIE_OK)return rc;
        }
        return LIE_OK;
    };
    // The C17 coordinator owns the reached outer order. Every C++ exception
    // is translated here; none may unwind through its C callback boundary.
    auto stage=[&](lie_model_open_stage phase)->lie_status {
      try {
      if(phase==LIE_MODEL_OPEN_METADATA) {
        metadata = gufo::core::GgufReader::OpenFile(path, &template_error);
        if (!metadata || !gufo::tokenization::QwenChatTemplate::ValidateGgufTemplate(*metadata, &template_error))
            return error(e, LIE_INVALID, template_error.c_str());
        r = std::make_shared<Runtime>(); r->chunk = o->prefill_chunk_tokens; r->width=width;r->drafts=mtp_path?drafts:0;r->vision_admitted=vision!=nullptr;
        config=qfn::Config::FromGguf(*metadata,true,&template_error);
        if(!config || !lie_rope_plan_build(o->rope_profile,config->context_length,
                config->rotary_dim,config->rope_theta,&rope) ||
           o->context_tokens>rope.context_limit)
            return error(e,LIE_INVALID,"context exceeds the selected model RoPE profile");
#ifndef LIE_GUFO_STATE_ACCESS
        if(o->rope_profile!=LIE_ROPE_NATIVE)
            return error(e,LIE_UNSUPPORTED,"static YaRN requires the verified LIE context provider variant");
#endif
        r->rope=rope;
        if(steering){
            auto rc=lie_steering_model_bank_load(steering,config->num_layers,config->hidden_size,&r->steering_bank,e);
            if(rc!=LIE_OK)return rc; // Complete host admission before device validation/upload.
            r->steering_bank_info.abi_version=LIE_STEERING_ABI;
            r->steering_bank_info.struct_bytes=sizeof(lie_steering_info);
            rc=lie_steering_bank_info(r->steering_bank,&r->steering_bank_info,e);
            if(rc!=LIE_OK)return rc;
            r->steering_defaults=steering->defaults;
            if(r->steering_defaults.ffn==0)r->steering_defaults.ffn=0;
            if(r->steering_defaults.attention==0)r->steering_defaults.attention=0;
        }
#ifdef LIE_DS4_RUNTIME_CACHE
        const auto expert=metadata->FindTensor("blk.0.ffn_gate_exps.weight");
        if(!expert)return error(e,LIE_UNSUPPORTED,"KVC requires an identified routed-expert quantization");
        precheck_quant=expert->type;
        using Q=gufo::core::GgmlType;
        switch(expert->type){
          case Q::kQ2_K:case Q::kIQ2_XXS:r->state_quant=2;break;
          case Q::kQ4_0:case Q::kQ4_1:case Q::kQ4_K:case Q::kIQ4_NL:case Q::kIQ4_XS:r->state_quant=4;break;
          case Q::kQ5_0:case Q::kQ5_1:case Q::kQ5_K:r->state_quant=5;break;
          case Q::kQ6_K:r->state_quant=6;break;
          case Q::kQ8_0:case Q::kQ8_1:case Q::kQ8_K:r->state_quant=8;break;
          default:return error(e,LIE_UNSUPPORTED,"routed-expert quantization has no supported KVC tag");
        }
#endif
        return LIE_OK;
      }
      if(phase==LIE_MODEL_OPEN_FILE_WITNESS) {
        // Retain only descriptors/stat witnesses, not a second mapped payload.
        // No weight hashing unless the shared core explicitly admits SSD.
#ifdef LIE_DS4_RUNTIME_CACHE
        auto witness_files=[&](const gufo::core::GgufReader& reader){
            for(const auto& region:reader.GetMappedRegions()){
                const auto rc=lie_model_files_witness(r->state_files,
                    region.file_descriptor,e);
                if(rc!=LIE_OK)return rc;
            }
            return LIE_OK;
        };
        auto witnessed=witness_files(*metadata);if(witnessed!=LIE_OK)return witnessed;
        for(const char *sidecar:{mtp_path,vision})if(sidecar){
            auto predictor=gufo::core::GgufReader::OpenFile(sidecar,&template_error);
            if(!predictor)return error(e,LIE_INVALID,template_error.c_str());
            witnessed=witness_files(*predictor);if(witnessed!=LIE_OK)return witnessed;
        }
#endif
#ifndef LIE_DS4_RUNTIME_CACHE
        auto pinned=pin_files(*metadata);if(pinned!=LIE_OK)return pinned;
#endif
        return LIE_OK;
      }
      if(phase==LIE_MODEL_OPEN_CATALOG) {
        lie_gguf_catalog *native_catalog=nullptr;
        auto native_status=lie_gguf_catalog_open(path,&native_catalog,e);
        if(native_status!=LIE_OK)return native_status;
        // The metadata-only first shard is not the complete tensor directory.
        // Project the admitted multi-shard reader's descriptors into C; the
        // shared C binder retains all output type/shape and tied-weight checks.
        const auto descriptor=[](const gufo::core::GgufTensorInfo *tensor,
                                  lie_gguf_tensor &out)->const lie_gguf_tensor * {
            if(!tensor)return nullptr;
            out={};out.type=static_cast<std::uint32_t>(tensor->type);
            out.rank=tensor->dimensions.size()<=4?
                static_cast<std::uint32_t>(tensor->dimensions.size()):5u;
            for(std::size_t i=0;i<tensor->dimensions.size()&&i<4;++i)
                out.ne[i]=tensor->dimensions[i];
            return &out;
        };
        lie_gguf_tensor embedding_descriptor{},output_descriptor{};
        const auto embedding_info=metadata->FindTensor("token_embd.weight");
        const auto output_info=metadata->FindTensor("output.weight");
        native_status=lie_qwen_bind_output_tensors(
            descriptor(embedding_info?&*embedding_info:nullptr,embedding_descriptor),
            descriptor(output_info?&*output_info:nullptr,output_descriptor),
            &r->output_binding,e);
#if LIE_C17_QWEN_TOKENIZER
        if(native_status==LIE_OK)native_status=lie_qwen_tokenizer_open(native_catalog,&r->tokenizer,e);
#endif
        lie_gguf_catalog_close(&native_catalog);
        if(native_status!=LIE_OK)return native_status;
        metadata.reset(); // Validation before GPU admission; no model forward on CPU.
        return LIE_OK;
      }
      if(phase==LIE_MODEL_OPEN_DEVICE) {
        const auto device_status = lie_gufo_device_validate(e);
        if (device_status != LIE_OK) return device_status;
        options.emplace();
#if LIE_C17_QWEN_TOKENIZER
        options->lie_tokenizer_context=r->tokenizer;
        options->lie_tokenize=qwen_model_tokenize;
        options->lie_token_text=qwen_model_token_text;
        options->lie_eos_token=qwen_model_eos_token;
        options->lie_is_stop_token=qwen_is_stop_token;
#ifdef LIE_GUFO_MTP_VOCAB_TOKENIZER
        options->lie_is_special_token=qwen_is_special_token;
#endif
#endif
#ifdef LIE_GUFO_STATE_ACCESS
        if(r->steering_bank)options->lie_steering_values={lie_steering_bank_values(r->steering_bank),
                static_cast<size_t>(r->steering_bank_info.bytes/sizeof(float))};
#endif
        if(vision)options->vision_model_path=vision;
        options->max_context = o->context_tokens;
#ifdef LIE_GUFO_STATE_ACCESS
        options->lie_prefill_capacity = o->prefill_chunk_tokens;
#endif
#ifdef LIE_GUFO_STATE_ACCESS
        if(o->rope_profile!=LIE_ROPE_NATIVE) {
            options->lie_context_limit=rope.context_limit;
            options->lie_rope_inv_frequency.assign(rope.inv_frequency,
                                                  rope.inv_frequency+rope.rotary_dim/2);
            options->lie_rope_attention=rope.attention_factor;
        }
#endif
        options->decode_concurrency = width;
        options->max_draft_tokens = mtp_path?drafts:1;
        if(mtp_path)options->mtp_model_path=mtp_path;
        return LIE_OK;
      }
      if(phase==LIE_MODEL_OPEN_PUBLISH) {
#ifdef LIE_GUFO_CONSTRUCTION_OWNERS
        // Publish a closing parent before GPU construction. Every early return
        // or exception now leaves an opaque owner for the C17 admission cleanup.
        auto result=std::make_unique<lie_model>();result->runtime=r;
        auto root_status=lie_model_root_begin_load(&r->root,e);
        if(root_status!=LIE_OK)return root_status;
        load_guard.root=&r->root;
        *out=result.release();
#endif
        return LIE_OK;
      }
      if(phase==LIE_MODEL_OPEN_CONSTRUCT) {
#ifdef LIE_GUFO_CONSTRUCTION_OWNERS
#if LIE_QWEN_Q2_OPTIMIZED
        const auto model_holder_status=r->PrepareModelHolder(e);
        if(model_holder_status!=LIE_OK)return model_holder_status;
        const bool loaded=qfn::Model::LieLoad(path,*options,r->model_holder,&message);
        r->model=r->model_holder->get();
        if(!loaded)
#else
        if(!qfn::Model::LieLoad(path,*options,&r->model,&message))
#endif
            return error(e,LIE_BACKEND_FAILED,message.c_str());
#else
        r->model=qfn::Model::Load(path,*options,&message);
        if(!r->model)return error(e,LIE_BACKEND_FAILED,message.c_str());
#endif
        return LIE_OK;
      }
      if(phase==LIE_MODEL_OPEN_BIND) {
#ifdef LIE_GUFO_QWEN_MATRIX_PLAN
        const auto matrix_status=lie_gufo::bind_model_matrices(*r->model,r->output_binding,r->matrix_observer,e);
        if(matrix_status!=LIE_OK)return matrix_status;
#else
        lie_qwen_matrix_observer_init(&r->matrix_observer,0);
#endif
#if defined(LIE_GUFO_STATE_ACCESS) && LIE_ATTENTION_DISPATCH_STATS
        r->model->LieBindAttentionDispatch(&r->attention_dispatch);
#endif
#ifdef LIE_DS4_RUNTIME_CACHE
        const auto readers=qfn::LieStateAccess::ModelReaders(*r->model);
        if(!readers[0]||bool(readers[1])!=bool(mtp_path)||bool(readers[2])!=bool(vision))return error(e,LIE_INVALID,"admitted model readers incomplete");
        if(r->steering_bank){
            const auto admitted=qfn::Config::FromGguf(*readers[0],true,&message);
            if(!admitted||admitted->num_layers!=r->steering_bank_info.layers||
               admitted->hidden_size!=r->steering_bank_info.width||
               r->model->LieSteeringBytes()!=r->steering_bank_info.bytes)
                return error(e,LIE_INVALID,"admitted model steering geometry/allocation changed during load");
        }
        // The metadata precheck may have observed an earlier pathname target.
        const auto admitted_expert=readers[0]->FindTensor("blk.0.ffn_gate_exps.weight");
        if(!admitted_expert||admitted_expert->type!=precheck_quant)
            return error(e,LIE_INVALID,"model quantization changed during load");
        for(const auto* reader:readers)if(reader){auto pinned=pin_files(*reader);if(pinned!=LIE_OK)return pinned;}
#endif
        return LIE_OK;
      }
      if(phase==LIE_MODEL_OPEN_SEAL) {
        auto sealed=lie_model_files_seal(r->state_files,e);
        if(sealed!=LIE_OK)return sealed;
#ifdef LIE_GUFO_CONSTRUCTION_OWNERS
        auto ready_status=lie_model_root_complete_load(&r->root,e);
        if(ready_status!=LIE_OK)return ready_status;
        load_guard.root=nullptr;
#else
        auto result=std::make_unique<lie_model>();result->runtime=std::move(r);
        auto root_status=lie_model_root_acquire(&result->runtime->root,e);
        if(root_status!=LIE_OK)return root_status;
        *out=result.release();
#endif
        if(e)e->message[0]=0;
        return LIE_OK;
      }
      return error(e,LIE_BACKEND_FAILED,"invalid model load stage");
      } catch (const std::exception &ex) { return error(e, LIE_BACKEND_FAILED, ex.what()); }
        catch (...) { return error(e, LIE_BACKEND_FAILED, "unknown model load exception"); }
    };
    auto bridge=[](void *context,lie_model_open_stage phase)->lie_status {
        return (*static_cast<decltype(stage)*>(context))(phase);
    };
    return lie_model_open_run(bridge,&stage,nullptr);
}
extern "C" lie_status lie_gufo_open_batch(const char *p,const lie_model_options *o,uint32_t width,lie_model **m,lie_error *e) {
    return open_model(p,o,width,nullptr,0,nullptr,m,e);
}
extern "C" lie_status lie_backend_open_mtp(const char *p,const lie_model_options *o,uint32_t width,const char *predictor,uint32_t drafts,lie_model **m,lie_error *e) {
    if(!LIE_MTP)return error(e,LIE_UNSUPPORTED,"MTP was disabled at build time");
    if(!drafts)drafts=qfn::kMaxMtpDraftTokens;
    if(!predictor||!*predictor||drafts>qfn::kMaxMtpDraftTokens||drafts>=LIE_MTP_MAX_OUTPUT)return error(e,LIE_INVALID,"invalid explicit MTP predictor/options");
    return open_model(p,o,width,predictor,drafts,nullptr,m,e);
}
extern "C" lie_status lie_backend_open_vision(const char *p,const lie_model_options *o,uint32_t w,const char *v,lie_model **m,lie_error *e){
    if(!LIE_VISION)return error(e,LIE_UNSUPPORTED,"vision was disabled at build time");
    if(!v||!*v)return error(e,LIE_INVALID,"explicit vision projector required");
    return open_model(p,o,w,nullptr,0,v,m,e);
}
extern "C" lie_status lie_backend_open_mtp_vision(const char *p,const lie_model_options *o,uint32_t w,const char *d,uint32_t n,const char *v,lie_model **m,lie_error *e){
    if(!LIE_MTP||!LIE_VISION)return error(e,LIE_UNSUPPORTED,"joint features were disabled at build time");
    if(!n)n=qfn::kMaxMtpDraftTokens;
    if(!d||!*d||!v||!*v||n>qfn::kMaxMtpDraftTokens||n>=LIE_MTP_MAX_OUTPUT)return error(e,LIE_INVALID,"invalid explicit predictor/projector options");
    return open_model(p,o,w,d,n,v,m,e);
}
extern "C" lie_status lie_gufo_open(const char *path,const lie_model_options *o,lie_model **out,lie_error *e) {
    return lie_gufo_open_batch(path,o,1,out,e);
}
extern "C" lie_status lie_backend_open_steered(const char *p,const lie_model_options *o,uint32_t width,
    const char *predictor,uint32_t drafts,const char *projector,const lie_steering_model_options *steering,
    lie_model **m,lie_error *e) {
    if(!steering || (predictor&&!*predictor) || (projector&&!*projector) || (!predictor&&drafts))
        return error(e,LIE_INVALID,"invalid explicit steering/predictor/projector admission");
    if((predictor&&!LIE_MTP)||(projector&&!LIE_VISION))return error(e,LIE_UNSUPPORTED,"requested feature was disabled at build time");
    if(predictor){if(!drafts)drafts=qfn::kMaxMtpDraftTokens;
        if(drafts>qfn::kMaxMtpDraftTokens||drafts>=LIE_MTP_MAX_OUTPUT)return error(e,LIE_INVALID,"invalid explicit MTP draft capacity");}
    return open_model(p,o,width,predictor,drafts,projector,m,e,steering);
}
extern "C" lie_status lie_model_steering_info(lie_model *m,lie_steering_model_info *out,lie_error *e) {
    if(!m||!out||out->abi_version!=LIE_STEERING_MODEL_ABI||out->struct_bytes!=sizeof(*out))
        return error(e,LIE_INVALID,"invalid model steering info output");
    return guarded(m->runtime,e,[&]{
        lie_steering_model_info value{};value.abi_version=LIE_STEERING_MODEL_ABI;value.struct_bytes=sizeof(value);
        value.admitted=m->runtime->steering_bank!=nullptr;
        value.bank.abi_version=LIE_STEERING_ABI;value.bank.struct_bytes=sizeof(value.bank);
        lie_steering_settings_init(&value.defaults,false);
        if(value.admitted){value.bank=m->runtime->steering_bank_info;value.defaults=m->runtime->steering_defaults;}
#ifdef LIE_GUFO_STATE_ACCESS
        value.device_vector_bytes=m->runtime->model->LieSteeringBytes();
#endif
        value.prefix_state_supported=lie_backend_prefix_state_supported()!=0;
        *out=value;return LIE_OK;
    });
}
extern "C" lie_status lie_model_state_identity(lie_model *m,lie_state_identity *id,uint64_t *domain,lie_error *e){
    if(!m||!id||!domain)return error(e,LIE_INVALID,"invalid SSD identity output");
    return guarded(m->runtime,e,[&]{
        if(!lie_backend_prefix_state_supported())return error(e,LIE_UNSUPPORTED,"component state access required for SSD");
#ifndef LIE_DS4_RUNTIME_CACHE
        if(m->runtime->drafts)return error(e,LIE_UNSUPPORTED,"complete predictor state required for MTP SSD identity");
#endif
        std::vector<int> fds;
        if(lie_model_files_validate(m->runtime->state_files,e)!=LIE_OK)
            return error(e,LIE_INVALID,"model files changed after load; SSD identity refused");
        const auto file_count=lie_model_files_count(m->runtime->state_files);
        fds.reserve(file_count);
        for(size_t i=0;i<file_count;++i)
            fds.push_back(lie_model_files_descriptor(m->runtime->state_files,i));
        char device[1024],policy[2048],mtp_policy[192]={};if(!lie_gufo_device_identity(device,sizeof(device)))return error(e,LIE_INVALID,"SSD device identity unavailable");
#ifdef LIE_DS4_RUNTIME_CACHE
        const char *format="ds4-qwen-payload-v2/full-index/eager-pool";
#else
        const char *format="qwen-ar-v1";
#endif
        // Target then predictor descriptors are hashed in that order. Draft
        // bounds/concurrency affect the adaptive controller, never alias AR.
        if(m->runtime->drafts){
            const bool grouped_target=lie_kernel_variant_enabled(
                true,std::getenv("LIE_DIAG_QWEN_MTP_C1_Q4_ROUTED"));
            // The provider checks the actual call length. A larger allocation
            // can still serve an aligned 2K tail or a smaller per-request chunk.
            const bool full_prompt=LIE_QWEN_Q2_OPTIMIZED && m->runtime->chunk>=2048;
            // Both settings get a distinct suffix. Old keys did not distinguish
            // the two policies, so neither can safely import an unmarked entry.
            const bool share_target=lie_kernel_variant_enabled(true,std::getenv("LIE_DIAG_QWEN_MTP_TARGET_PREFILL"));
            const char *target_policy=!full_prompt?"":share_target?"/target-2k-on-v1":"/target-2k-off-v1";
            const bool q2_prompt=full_prompt && m->runtime->state_quant==2 &&
                std::strcmp(LIE_HIP_ARCHITECTURE,"gfx1151")==0;
            const bool c1_q2_prompt=q2_prompt && m->runtime->width==1;
            const bool panel16=c1_q2_prompt &&
                lie_kernel_variant_enabled(true,std::getenv("LIE_DIAG_QWEN_Q2_MTP_GDN_PANEL16"));
            const bool resumed_hc=c1_q2_prompt &&
                lie_kernel_variant_enabled(true,std::getenv("LIE_DIAG_QWEN_Q2_MTP_PREFILL_HC"));
            const bool short_hc=resumed_hc && share_target &&
                lie_kernel_variant_enabled(true,std::getenv("LIE_DIAG_QWEN_Q2_MTP_SHORT_HC"));
            const bool late_panel=panel16 &&
                lie_kernel_variant_enabled(true,std::getenv("LIE_DIAG_QWEN_Q2_MTP_LATE_PANEL16"));
            const bool late_hc=resumed_hc &&
                lie_kernel_variant_enabled(true,std::getenv("LIE_DIAG_QWEN_Q2_MTP_LATE_HC"));
            // Match the provider's automatic text profile. An explicit
            // override keeps its own identity even on a shorter request.
            const bool extend_default=lie_qwen_q2_mtp_12k_default(
                m->runtime->width,m->runtime->model->MaxContext(),m->runtime->chunk,m->runtime->vision_admitted);
            const bool release_first=lie_qwen_q2_mtp_first_enabled(
                extend_default,short_hc,std::getenv(LIE_QWEN_Q2_FIRST_ENV));
            const uint32_t panel_limit=share_target && late_panel ? lie_qwen_q2_mtp_limit(extend_default,
                std::getenv(LIE_QWEN_Q2_PANEL_12K_ENV),std::getenv(LIE_QWEN_Q2_32K_ENV)) : 0;
            const uint32_t hc_limit=share_target && late_hc ? lie_qwen_q2_mtp_limit(extend_default,
                std::getenv(LIE_QWEN_Q2_HC_12K_ENV),std::getenv(LIE_QWEN_Q2_32K_ENV)) : 0;
            const bool c8_q2_prompt=q2_prompt && m->runtime->width==8;
            const bool c8_default=c8_q2_prompt && share_target && lie_qwen_q2_mtp_c8_default(
                m->runtime->width,m->runtime->model->MaxContext(),m->runtime->chunk,m->runtime->vision_admitted);
            const bool c8_resume=LIE_QWEN_Q2_OPTIMIZED && m->runtime->width==8 &&
                m->runtime->state_quant==2 && std::strcmp(LIE_HIP_ARCHITECTURE,"gfx1151")==0 &&
                lie_kernel_variant_enabled(false,std::getenv("LIE_DIAG_QWEN_Q2_C8_RESUME"));
            const bool c8_panel=c8_q2_prompt &&
                lie_kernel_variant_enabled(c8_default,std::getenv("LIE_DIAG_QWEN_Q2_MTP_C8_PANEL16"));
            const bool c8_hc=c8_q2_prompt &&
                lie_kernel_variant_enabled(c8_default,std::getenv("LIE_DIAG_QWEN_Q2_MTP_C8_HC"));
            const bool serial_q2_gate=LIE_QWEN_Q2_OPTIMIZED &&
                std::strcmp(LIE_HIP_ARCHITECTURE,"gfx1151")==0 &&
                m->runtime->state_quant==2 && m->runtime->width==1 &&
                !lie_kernel_variant_enabled(true,std::getenv("LIE_DIAG_QWEN_Q2_MTP_GROUPED_GATE"));
            const char *hc_pair_selector=std::getenv("LIE_QWEN_MTP_HC_PAIR");
            const bool hc_pair_forced=lie_kernel_variant_enabled(false,hc_pair_selector);
            const bool serial_q2_hc=hc_pair_selector && !hc_pair_forced && LIE_QWEN_Q2_OPTIMIZED &&
                std::strcmp(LIE_HIP_ARCHITECTURE,"gfx1151")==0 &&
                m->runtime->state_quant==2 && m->runtime->width==1;
            const char *hc_policy=hc_pair_forced?"/hc-pair-forced-v1":serial_q2_hc?"/q2-serial-hc-v1":"";
            const int length=std::snprintf(mtp_policy,sizeof(mtp_policy),"/mode=mtp/drafts=%u/predictor-history-v1%s%s%s%s%s%s%s%s",
                m->runtime->drafts,target_policy,grouped_target?"":"/q4-routed-control-v1",
                serial_q2_gate?"/q2-serial-gate-v1":"",
                c8_panel?"/q2-c8-panel16-v1":
                panel_limit==32768?"/q2-prompt-panel16-v5":
                panel_limit?"/q2-prompt-panel16-v4":
                late_panel?"/q2-prompt-panel16-v3":panel16?"/q2-prompt-panel16-v2":"",
                c8_hc?"/q2-c8-hc-v1":
                hc_limit==32768?"/q2-prompt-hc-v4":
                hc_limit?"/q2-prompt-hc-v3":
                late_hc?"/q2-prompt-hc-v2":resumed_hc?"/q2-prompt-hc-v1":"",hc_policy,
                c8_resume?"/q2-c8-resume-v1":"",
                release_first?"/q2-first-hc-v2":short_hc?"/q2-first-hc-v1":"");
            if(length<0||static_cast<size_t>(length)>=sizeof(mtp_policy))
                return error(e,LIE_INVALID,"SSD MTP policy identity overflow");
        }
        // Changing numerical kernels must never restore an SSD prefix produced
        // by the format-only executor, even with identical original weights.
#ifndef LIE_PROVIDER_NUMERICAL_ID
#define LIE_PROVIDER_NUMERICAL_ID "q2-format-only-v1"
#endif
        int n = std::snprintf(
            policy, sizeof(policy),
            "gufo-f783fedb/state-access-v1/%s/reasoning-rendered-prefix-v1/"
            "context-growth-v1/numerical=" LIE_PROVIDER_NUMERICAL_ID "/chunk=%u/width=%u%s/%s",
            format, m->runtime->chunk, m->runtime->width, mtp_policy, device);
        if(n<0||static_cast<size_t>(n)>=sizeof(policy))return error(e,LIE_INVALID,"SSD policy identity overflow");
        if(m->runtime->rope.profile!=LIE_ROPE_NATIVE) {
            const auto at=static_cast<size_t>(n);
            n=std::snprintf(policy+at,sizeof(policy)-at,"/rope=%s/rope-plan-v1=%016llx",
                lie_rope_profile_name(m->runtime->rope.profile),
                static_cast<unsigned long long>(lie_rope_plan_domain(&m->runtime->rope)));
            if(n<0||static_cast<size_t>(n)>=sizeof(policy)-at)return error(e,LIE_INVALID,"RoPE policy identity overflow");
            n+=static_cast<int>(at);
        }
        if(m->runtime->vision_admitted){
            const auto at=static_cast<size_t>(n);
            n=std::snprintf(policy+at,sizeof(policy)-at,"/vision-full-prompt-scope-v1");
            if(n<0||static_cast<size_t>(n)>=sizeof(policy)-at)return error(e,LIE_INVALID,"vision policy identity overflow");
        }
        auto rc=lie_state_identity_files(fds.data(),fds.size(),policy,id,e);if(rc==LIE_OK)*domain=m->runtime->state_domain;return rc;
    });
}
extern "C" uint32_t lie_model_tool_syntax_supported(lie_model *m) { return m != nullptr; }
extern "C" lie_status lie_model_get_info(lie_model *m, lie_model_info *info, lie_error *e) {
    if (!m || !info) return error(e, LIE_INVALID, "invalid model/info");
    return guarded(m->runtime, e, [&] {
        const auto &model = m->runtime->model;
        *info = {LIE_EXECUTOR_ABI, model->MaxContext(), vocab_size(*m->runtime), model->PrefillCapacity(), m->runtime->width, model->HasMtp()?1u:0u,
                 model->ResidentBytes(), model->SessionBytes(model->HasMtp()?gufo::core::SessionMode::kSpeculative:gufo::core::SessionMode::kAutoregressive, model->MaxContext()),
                 model->DeferredScratchBytes()};
        return LIE_OK;
    });
}
extern "C" lie_status lie_model_close(lie_model **m, lie_error *e) {
    if (!m || !*m) return error(e, LIE_INVALID, "invalid model handle");
    auto status = owner((*m)->runtime, e, true); if (status != LIE_OK) return status;
    status=lie_model_root_release(&(*m)->runtime->root,e);if(status!=LIE_OK)return status;
    delete *m; *m = nullptr; return LIE_OK; // Sequences pin Runtime independently.
}
extern "C" lie_status lie_model_tokenize(lie_model *m, const char *text, size_t bytes,
    int32_t *out, size_t capacity, size_t *required, lie_error *e) {
    if (!m || !text || !required || (!out && capacity) || bytes > LIE_CHAT_BODY_BYTES)
        return error(e, LIE_INVALID, "invalid/bounded tokenizer input");
    return guarded(m->runtime, e, [&] {
#if LIE_C17_QWEN_TOKENIZER
        return lie_qwen_tokenize(m->runtime->tokenizer,text,bytes,1,out,capacity,required,e);
#else
        auto tokens = m->runtime->model->Tokenize(std::string_view(text, bytes));
        *required = tokens.size();
        if (tokens.size() > capacity) return error(e, LIE_BUFFER_SMALL, "token buffer too small");
        if (!tokens.empty()) std::copy(tokens.begin(), tokens.end(), out);
        return LIE_OK;
#endif
    });
}
extern "C" lie_status lie_model_chat_anchor(lie_model *m,const int32_t *tokens,size_t n,size_t *out,lie_error *e){
    if(!m||!tokens||!out)return error(e,LIE_INVALID,"invalid chat anchor input");
    return guarded(m->runtime,e,[&]{
#if LIE_C17_QWEN_TOKENIZER
        std::vector<int32_t> user,assistant;
        auto rc=qwen_ids(*m->runtime,"<|im_start|>user\n",1,user,e);
        if(rc!=LIE_OK)return rc;
        rc=qwen_ids(*m->runtime,"<|im_start|>assistant\n",1,assistant,e);
        if(rc!=LIE_OK)return rc;
#else
        auto user=m->runtime->model->Tokenize("<|im_start|>user\n");
        auto assistant=m->runtime->model->Tokenize("<|im_start|>assistant\n");
#endif
        *out=0;
        for(size_t i=0;i<n;++i){
            if(!assistant.empty()&&assistant.size()<=n-i&&std::equal(assistant.begin(),assistant.end(),tokens+i))break;
            if(!user.empty()&&user.size()<=n-i&&std::equal(user.begin(),user.end(),tokens+i))*out=i;
        }
        return LIE_OK;
    });
}
extern "C" lie_status lie_model_tokenize_literal(lie_model *m,const char *text,size_t bytes,
    int32_t *out,size_t capacity,size_t *required,lie_error *e) {
    if(!m||!text||!required||(!out&&capacity)||bytes>LIE_CHAT_BODY_BYTES)
        return error(e,LIE_INVALID,"invalid/bounded literal tokenizer input");
    return guarded(m->runtime,e,[&]{
#if LIE_C17_QWEN_TOKENIZER
        return lie_qwen_tokenize(m->runtime->tokenizer,text,bytes,0,out,capacity,required,e);
#else
        gufo::tokenization::TokenizerOptions options{false,false,false};
        auto tokens=m->runtime->model->tokenizer().Encode(std::string_view(text,bytes),options);
        *required=tokens.size();
        if(tokens.size()>capacity)return error(e,LIE_BUFFER_SMALL,"literal token buffer too small");
        if(!tokens.empty())std::copy(tokens.begin(),tokens.end(),out);
        return LIE_OK;
#endif
    });
}
extern "C" lie_status lie_model_token_is_control(lie_model *m,int32_t token,uint32_t *out,lie_error *e){
    if(!m||!out||token<0)return error(e,LIE_INVALID,"invalid token/control destination");
    return guarded(m->runtime,e,[&]{
        if(static_cast<uint32_t>(token)>=vocab_size(*m->runtime))
            return error(e,LIE_INVALID,"token out of vocabulary");
#if LIE_C17_QWEN_TOKENIZER
        *out=lie_qwen_token_is_control(m->runtime->tokenizer,token)?1u:0u;
#else
        *out=m->runtime->model->tokenizer().IsSpecialToken(static_cast<uint32_t>(token))?1u:0u;
#endif
        return LIE_OK;
    });
}
extern "C" lie_status lie_model_token_text(lie_model *m, int32_t token, char *out, size_t capacity,
    size_t *required, lie_error *e) {
    if (!m || !required || (!out && capacity) || token < 0)
        return error(e, LIE_INVALID, "invalid token/output");
    return guarded(m->runtime, e, [&] {
        if (static_cast<uint32_t>(token) >= vocab_size(*m->runtime)) return error(e, LIE_INVALID, "token out of vocabulary");
#if LIE_C17_QWEN_TOKENIZER
        return lie_qwen_token_text(m->runtime->tokenizer,token,out,capacity,required,e);
#else
        auto text = m->runtime->model->TokenText(token); *required = text.size();
        if (text.size() > capacity) return error(e, LIE_BUFFER_SMALL, "text buffer too small");
        if (!text.empty()) std::memcpy(out, text.data(), text.size());
        return LIE_OK; // Raw token bytes, no NUL terminator or assumed UTF-8 boundary.
#endif
    });
}
extern "C" lie_status lie_model_chat_tokens(lie_model *m, const lie_chat_message *messages, size_t count,
    int32_t *out, size_t capacity, size_t *required, lie_error *e) {
  const lie_chat_template input{
      messages,
      nullptr,
      count,
      nullptr,
      0,
      0,
      {LIE_THINKING_DEFAULT, LIE_REASONING_DEFAULT, 0, 0, 0}};
  return lie_model_chat_tokens_ex(m, &input, out, capacity, required, e);
}
extern "C" lie_status lie_model_token_is_stop(lie_model *m, int32_t token,
    uint32_t *out, lie_error *e) {
    if (!m || !out || token < 0)
        return error(e, LIE_INVALID, "invalid token/stop destination");
    return guarded(m->runtime, e, [&] {
        if (static_cast<uint32_t>(token) >= vocab_size(*m->runtime))
            return error(e, LIE_INVALID, "token out of vocabulary");
#if LIE_C17_QWEN_TOKENIZER
        *out = lie_qwen_token_is_stop(m->runtime->tokenizer,token) ? 1u : 0u;
#else
        *out = m->runtime->model->IsStopToken(token) ? 1u : 0u;
#endif
        return LIE_OK;
    });
}
extern "C" lie_status lie_model_chat_tokens_ex(lie_model *m, const lie_chat_template *input,
    int32_t *out, size_t capacity, size_t *required, lie_error *e) {
    if (!m || !input || !required || (!out && capacity))
        return error(e,LIE_INVALID,"invalid chat template/output");
    return guarded(m->runtime,e,[&] {
#if LIE_C17_CHAT_TEMPLATE
        lie_qwen_chat_options native;lie_qwen_chat_options_init(&native);
#if !LIE_C17_SAMPLING
        native.tool_format=LIE_TOOL_FORMAT_JSON;
#endif
        native.context_tokens=m->runtime->model->MaxContext();
        size_t bytes=0,span_count=0;
        auto rc=lie_qwen_chat_render_spans(input,&native,nullptr,0,&bytes,
            nullptr,0,&span_count,e);
        if(rc!=LIE_BUFFER_SMALL)return rc;
        std::string rendered(bytes,char{});
        std::vector<lie_prompt_span> spans(span_count);
        rc=lie_qwen_chat_render_spans(input,&native,rendered.data(),rendered.size()+1,&bytes,
            spans.data(),spans.size(),&span_count,e);
        if(rc!=LIE_OK)return rc;
#if LIE_C17_QWEN_TOKENIZER
        return lie_qwen_tokenize_prompt(m->runtime->tokenizer,rendered.data(),bytes,
            spans.data(),span_count,0,bytes,out,capacity,required,e);
#else
        if(!m->runtime->prompt_vocabulary)
            m->runtime->prompt_vocabulary=std::make_unique<lie_gufo::PromptVocabulary>(
                m->runtime->model->tokenizer());
        auto tokens=std::make_optional(lie_gufo::encode_prompt(m->runtime->model->tokenizer(),
            *m->runtime->prompt_vocabulary,rendered,spans,0,rendered.size()));
        std::string message;
#endif
#else
        auto chat=lie_gufo::translate_chat(*input);
        if (!chat) return error(e,LIE_INVALID,"invalid/bounded chat template");
        if (!lie_gufo::order_tool_results(*chat,*input))
            return error(e,LIE_INVALID,"invalid tool-result correlation");
        lie_tool_format_plan format; lie_tool_format_plan_init(&format);
        auto format_status=lie_gufo::select_tool_format(input->tools,input->tool_count,
            input->require_tool_call,lie_qwen_tool_syntax(),&format,e);
        if(format_status!=LIE_OK)return format_status;
        if (!lie_gufo::guide_constrained_tools(*chat, input->require_tool_call != 0,
                                              format.format == LIE_TOOL_FORMAT_NATIVE))
            return error(e,LIE_INVALID,"invalid constrained tool definition");
        gufo::tokenization::ChatTemplateOptions options;
        lie_gufo::reasoning_options(options, *input);
        options.require_tool_call = input->require_tool_call!=0;
        options.max_output_bytes = gufo::tokenization::RenderedPromptBoundBytes(m->runtime->model->MaxContext());
        std::string message;
        auto tokens = gufo::tokenization::QwenChatTemplate::RenderAndTokenize(
            m->runtime->model->tokenizer(), chat->messages, chat->tools, options, &message);
#endif
#if !LIE_C17_QWEN_TOKENIZER
        if (!tokens) return error(e, LIE_INVALID, message.c_str());
        *required = tokens->size();
        if (tokens->size() > capacity) return error(e, LIE_BUFFER_SMALL, "chat token buffer too small");
        if (!tokens->empty()) std::copy(tokens->begin(), tokens->end(), out);
        return LIE_OK;
#endif
    });
}
extern "C" lie_status lie_sequence_create(lie_model *m, lie_sequence **out, lie_error *e) {
    if (!m || !out || *out) return error(e, LIE_INVALID, "invalid sequence output");
#ifdef LIE_GUFO_CONSTRUCTION_OWNERS
    auto status=owner(m->runtime,e);if(status!=LIE_OK)return status;
    if(e)e->message[0]=0;
    try {
        lie_gufo::MatrixObservationScope matrices(&m->runtime->matrix_observer);
#else
    return guarded(m->runtime,e,[&] {
#endif
        auto result=std::make_unique<lie_sequence>();result->runtime=m->runtime;
        if(m->runtime->steering_bank){
            lie_steering_policy_options options{LIE_STEERING_POLICY_ABI,sizeof(options),m->runtime->model->MaxContext(),
                m->runtime->steering_bank,m->runtime->steering_defaults};
            auto rc=lie_steering_policy_create(&options,&result->steering,e);
            if(rc!=LIE_OK)return rc;
        }
        std::string message;
#ifdef LIE_GUFO_CONSTRUCTION_OWNERS
        auto root_status=lie_model_root_acquire(&m->runtime->root,e);
        if(root_status!=LIE_OK)return root_status;
        auto* retained=result.release();*out=retained;
#if LIE_QWEN_Q2_OPTIMIZED
        const auto session_holder_status=retained->PrepareSessionHolder(e);
        if(session_holder_status!=LIE_OK){
            set_root_failed(m->runtime.get(),true);return session_holder_status;
        }
#endif
        if(!m->runtime->model->LieCreateSession(
            m->runtime->model->HasMtp()?gufo::core::SessionMode::kSpeculative:gufo::core::SessionMode::kAutoregressive,
            m->runtime->model->MaxContext(),
#if LIE_QWEN_Q2_OPTIMIZED
            retained->session_holder,&message
#else
            &retained->session,&message
#endif
#if LIE_QWEN_Q2_OPTIMIZED
            ,true // This sequence already holds the C17 model-root loan.
#endif
            )) {
#if LIE_QWEN_Q2_OPTIMIZED
            retained->session=retained->session_holder->get();
#endif
            set_root_failed(m->runtime.get(),true);return error(e,LIE_BACKEND_FAILED,message.c_str());
        }
#if LIE_QWEN_Q2_OPTIMIZED
        retained->session=retained->session_holder->get();
#endif
#else
        result->session=m->runtime->model->CreateSession(m->runtime->model->HasMtp()?gufo::core::SessionMode::kSpeculative:gufo::core::SessionMode::kAutoregressive,
            m->runtime->model->MaxContext(),&message);
        if(!result->session)return failed(m->runtime,e,message);
#endif
#ifdef LIE_GUFO_STATE_ACCESS
#ifdef LIE_GUFO_CONSTRUCTION_OWNERS
        if(retained->steering&&!retained->session->LieConfigureSteering(m->runtime->steering_defaults.ffn,
                m->runtime->steering_defaults.attention,&message)) {
            set_root_failed(m->runtime.get(),true);return error(e,LIE_BACKEND_FAILED,message.c_str());
        }
#else
        if(result->steering&&!result->session->LieConfigureSteering(m->runtime->steering_defaults.ffn,
                m->runtime->steering_defaults.attention,&message))return failed(m->runtime,e,message);
#endif
#endif
#ifdef LIE_GUFO_CONSTRUCTION_OWNERS
        return LIE_OK;
    } catch(const std::exception& ex) {
#if LIE_QWEN_Q2_OPTIMIZED
        if(*out&&(*out)->session_holder)
            (*out)->session=(*out)->session_holder->get();
#endif
        set_root_failed(m->runtime.get(),true);return error(e,LIE_BACKEND_FAILED,ex.what());
    } catch(...) {
#if LIE_QWEN_Q2_OPTIMIZED
        if(*out&&(*out)->session_holder)
            (*out)->session=(*out)->session_holder->get();
#endif
        set_root_failed(m->runtime.get(),true);return error(e,LIE_BACKEND_FAILED,"unknown session creation exception");
    }
#else
        auto root_status=lie_model_root_acquire(&m->runtime->root,e);
        if(root_status!=LIE_OK)return root_status;
        *out=result.release();return LIE_OK;
    });
#endif
}
extern "C" lie_status lie_sequence_configure_steering(lie_sequence *s,const lie_steering_settings *settings,lie_error *e) {
    if(!s||!settings)return error(e,LIE_INVALID,"invalid sequence steering controls");
    return guarded(s->runtime,e,[&]{
        if(!s->steering)return error(e,LIE_UNSUPPORTED,"direction bank is not admitted");
        if(s->session->Position()||s->control.sampling_started||s->control.stopped)
            return error(e,LIE_INVALID,"steering configuration requires an unstarted sequence");
        SteeringStep plan;
        auto rc=lie_steering_policy_prepare_change(s->steering,settings,&plan.update,e);
        if(rc!=LIE_OK)return rc;
        rc=invalidate_preparation(s,false,e);if(rc!=LIE_OK)return rc;
#ifdef LIE_GUFO_STATE_ACCESS
        const auto *next=lie_steering_update_settings(plan.update);
        std::string message;
        if(!s->session->LieConfigureSteering(next->ffn,next->attention,&message))
            return failed(s->runtime,e,message);
#endif
        rc=lie_steering_update_commit(&plan.update,0,e);
        if(rc!=LIE_OK)return failed(s->runtime,e,e?e->message:"steering initial policy commit failed");
        return LIE_OK;
    });
}
extern "C" lie_status lie_sequence_change_steering(lie_sequence *s,const lie_steering_settings *settings,lie_error *e) {
    if(!s||!settings)return error(e,LIE_INVALID,"invalid live steering controls");
    return guarded(s->runtime,e,[&]{
        if(!s->steering)return error(e,LIE_UNSUPPORTED,"direction bank is not admitted");
        if(s->control.stopped||s->cancelled.load())return error(e,LIE_CANCELLED,"sequence steering is stopped");
        lie_steering_policy_info current{};
        current.abi_version=LIE_STEERING_POLICY_ABI;
        current.struct_bytes=sizeof(current);
        auto rc=lie_steering_policy_snapshot(s->steering,&current,e);if(rc!=LIE_OK)return rc;
        if(current.completed_positions!=s->session->Position())
            return failed(s->runtime,e,"live steering retained frontier divergence");
        if(current.outstanding_updates)return error(e,LIE_RESOURCE_LIMIT,"live steering requires an idle boundary");
        SteeringStep plan;rc=lie_steering_policy_prepare_change(s->steering,settings,&plan.update,e);
        if(rc!=LIE_OK)return rc;
        const auto *next=lie_steering_update_settings(plan.update);
        if(next->ffn==current.settings.ffn&&next->attention==current.settings.attention)return LIE_OK;
        rc=invalidate_preparation(s,false,e);if(rc!=LIE_OK)return rc;
#ifdef LIE_GUFO_STATE_ACCESS
        std::string message;
        if(!s->session->LieChangeSteering(next->ffn,next->attention,&message))
            return failed(s->runtime,e,message);
#else
        return error(e,LIE_UNSUPPORTED,"live steering requires owned state access");
#endif
        /* Do not discard sampler.DeferSample: it is an actual residual draw
         * for the retained boundary logits, which this operation preserves.
         * Future verifier/proposal state is rebuilt under the new policy. */
        rc=lie_steering_update_commit(&plan.update,current.completed_positions,e);
        if(rc!=LIE_OK)return failed(s->runtime,e,e?e->message:"live steering commit failed");
        return LIE_OK;
    });
}
extern "C" lie_status lie_sequence_steering_info(lie_sequence *s,lie_steering_policy_info *out,lie_error *e) {
    if(!s||!out)return error(e,LIE_INVALID,"invalid sequence steering info");
    return guarded(s->runtime,e,[&]{
        if(!s->steering)return error(e,LIE_UNSUPPORTED,"direction bank is not admitted");
        return lie_steering_policy_snapshot(s->steering,out,e);
    });
}
extern "C" lie_status lie_sequence_steering_cache_scope(lie_sequence *s,const unsigned char semantic[32],unsigned char out[32],lie_error *e) {
    if(!s||!semantic||!out)return error(e,LIE_INVALID,"invalid sequence steering scope");
    return guarded(s->runtime,e,[&]{
        if(s->steering)return lie_steering_policy_cache_scope(s->steering,semantic,out,e);
        std::memmove(out,semantic,32);return LIE_OK;
    });
}
extern "C" lie_status lie_sequence_live_check(lie_sequence *s,
    const int32_t *tokens,size_t count,lie_error *e) {
    if(!s||(!tokens&&count))return error(e,LIE_INVALID,"invalid live history");
    return guarded(s->runtime,e,[&] {
        const auto admission=lie_sequence_check_live_admission(
            !(s->runtime->drafts || s->steering),s->cancelled.load(),e);
        if(admission!=LIE_OK)return admission;
        const auto ids=s->session->Tokens();
        const auto status=lie_sequence_check_live(s->session->IsValid(),
            s->session->Position(),ids.data(),ids.size(),
            tokens,count,e);
        return status==LIE_BACKEND_FAILED ?
            failed(s->runtime,e,"resident physical frontier mismatch") : status;
    });
}
extern "C" lie_status lie_sequence_live_begin(lie_sequence *s,
    const int32_t *tokens,size_t count,lie_error *e) {
    auto rc=lie_sequence_live_check(s,tokens,count,e);if(rc!=LIE_OK)return rc;
    return guarded(s->runtime,e,[&] {
        auto status=invalidate_preparation(s,false,e);if(status!=LIE_OK)return status;
        s->sampler=qfn::RequestSampler(gufo::sampling::SamplingConfig{});
        s->session->ResetDraftPolicy();
        lie_sequence_control_begin_live(&s->control);
        return LIE_OK;
    });
}
extern "C" lie_status lie_sequence_set_eos_policy(lie_sequence *s,lie_eos_policy p,lie_error *e) {
    if (!s) return error(e,LIE_INVALID,"invalid sequence");
    auto rc=owner(s->runtime,e); if (rc!=LIE_OK) return rc;
    auto state=setup_state(s);
    state.constrained=static_cast<bool>(s->sampler.config().constraint);
    rc=lie_sequence_check_eos_setup(p,&state,e);if(rc!=LIE_OK)return rc;
    rc=invalidate_preparation(s,false,e);if(rc!=LIE_OK)return rc;
    lie_sequence_control_set_eos(&s->control,p);
    return LIE_OK;
}
#if defined(LIE_GUFO_STATE_ACCESS) && LIE_C17_SAMPLING
namespace {
struct DryTokenizerContext {
  Runtime *runtime;
  std::string piece;
  std::exception_ptr error;
};
int dry_piece(void *raw, uint32_t id, const char **bytes, size_t *size) {
  auto &c=*static_cast<DryTokenizerContext *>(raw);
  try {
#if LIE_C17_QWEN_TOKENIZER
    c.piece=qwen_piece(c.runtime->tokenizer,static_cast<int32_t>(id));
#else
    c.piece=c.runtime->model->TokenText(static_cast<int32_t>(id));
#endif
    *bytes=c.piece.data();*size=c.piece.size();return 0;
  }
  catch (...) {c.error=std::current_exception();return 1;}
}
int dry_tail(void *raw, const char *bytes, size_t size, uint32_t *ids, size_t cap, size_t *used) {
  auto &c=*static_cast<DryTokenizerContext *>(raw);
  try {
#if LIE_C17_QWEN_TOKENIZER
    std::vector<int32_t> tokens;lie_error e{};
    if(qwen_ids(*c.runtime,std::string_view(bytes,size),0,tokens,&e)!=LIE_OK)
      throw std::runtime_error(e.message);
#else
    gufo::tokenization::TokenizerOptions o;
    o.add_bos=false;o.add_eos=false;o.parse_special_tokens=false;
    auto tokens=c.runtime->model->tokenizer().Encode(std::string_view(bytes,size),o);
#endif
    *used=std::min(cap,tokens.size());
    for(size_t i=0;i<*used;++i)ids[i]=static_cast<uint32_t>(tokens[i]);
    return 0;
  } catch (...) {c.error=std::current_exception();return 1;}
}
std::shared_ptr<const lie_gufo::DryConfig> dry_config(Runtime &r,const lie_penalty_options &p) {
  if(!lie_dry_enabled(&p.dry))return {};
  if(!r.dry_breakers || r.dry_breaker_key.breaker_count!=p.breaker_count ||
     std::memcmp(r.dry_breaker_key.breakers,p.breakers,p.breaker_count*sizeof(p.breakers[0]))) {
    const char *strings[LIE_DRY_BREAKERS_MAX];
    for(size_t i=0;i<p.breaker_count;++i)strings[i]=p.breakers[i];
    DryTokenizerContext context{&r,{}, {}};
    lie_dry_breaker *records=nullptr;size_t count=0;
    auto rc=lie_dry_compile_breakers(vocab_size(r),strings,p.breaker_count,
        dry_piece,dry_tail,&context,8u*1024u*1024u,&records,&count);
    std::unique_ptr<lie_dry_breaker,decltype(&lie_dry_breakers_free)> owned(records,lie_dry_breakers_free);
    if(context.error)std::rethrow_exception(context.error);
    lie_gufo::dry_check(rc);
    auto compiled=std::make_shared<std::vector<lie_dry_breaker>>();
    if(count)compiled->assign(records,records+count);
    r.dry_breakers=std::move(compiled);r.dry_breaker_key=p;
  }
  auto c=std::make_shared<lie_gufo::DryConfig>();
  c->options=p.dry;c->vocabulary=vocab_size(r);c->breakers=r.dry_breakers;
  return c;
}
}
#endif
extern "C" lie_status lie_sequence_configure(lie_sequence *s,const lie_generation_options *o,lie_error *e) {
    if (!s || !o) return error(e,LIE_INVALID,"invalid generation controls");
    auto rc=owner(s->runtime,e); if (rc!=LIE_OK) return rc;
    if(o->abi_version!=LIE_GENERATION_ABI || o->struct_bytes!=sizeof(*o))
        return error(e,LIE_INVALID,"generation ABI mismatch");
    lie_penalty_options penalties;
    if(!lie_penalty_options_resolve(nullptr,&o->penalties,&penalties))
        return error(e,LIE_INVALID,"invalid repetition or DRY controls");
    const auto state=setup_state(s);
    rc=lie_sequence_check_generation_setup(&state,o,e);if(rc!=LIE_OK)return rc;
    try {
        gufo::sampling::SamplingConfig c;
        c.temperature=static_cast<float>(o->temperature); c.top_p=static_cast<float>(o->top_p);
        c.top_k=o->top_k; c.min_p=static_cast<float>(o->min_p);
        c.frequency_penalty=static_cast<float>(o->frequency_penalty); c.presence_penalty=static_cast<float>(o->presence_penalty);
        c.seed = o->seed;
        c.repeat_penalty=penalties.repeat_penalty;c.repeat_last_n=penalties.repeat_last_n;
#if defined(LIE_GUFO_STATE_ACCESS) && LIE_C17_SAMPLING
        c.dry=dry_config(*s->runtime,penalties);
#else
        if(lie_dry_enabled(&penalties.dry))return error(e,LIE_UNSUPPORTED,"DRY requires the C17 sampler variant");
#endif
#ifdef LIE_GUFO_STATE_ACCESS
        if (o->logit_bias_count) {
          if (!o->logit_bias || o->logit_bias_count > LIE_LOGIT_BIAS_MAX)
            return error(e, LIE_INVALID, "invalid logit bias");
          c.logit_bias.resize(vocab_size(*s->runtime));
          for (size_t i = 0; i < o->logit_bias_count; ++i) {
            const auto b = o->logit_bias[i];
            if (b.token < 0 ||
                static_cast<uint32_t>(b.token) >= c.logit_bias.size() ||
                !std::isfinite(b.bias) || std::abs(b.bias) > 100)
              return error(e, LIE_INVALID, "invalid logit bias token/value");
            c.logit_bias[b.token] = static_cast<float>(b.bias);
          }
        }
#else
    if(o->logprobs)return error(e,LIE_UNSUPPORTED,"logprobs require verified sampling variant");
    if (o->logit_bias_count)
          return error(e, LIE_UNSUPPORTED,
                       "logit bias requires verified sampling variant");
#endif
        rc=invalidate_preparation(s,false,e);if(rc!=LIE_OK)return rc;
#if LIE_C17_SAMPLING && LIE_QWEN_Q2_OPTIMIZED
        s->sampler = qfn::RequestSampler(std::move(c), {}, o->logprobs != 0);
#else
        s->sampler = qfn::RequestSampler(std::move(c));
#endif
        return LIE_OK;
    } catch (const std::exception &ex) { return error(e,LIE_INVALID,ex.what()); }
}
extern "C" lie_status
lie_sequence_constrain(lie_sequence *s, const lie_generation_constraints *o,
                       lie_error *e) {
  if (!s || !o)
    return error(e, LIE_INVALID, "invalid generation constraint");
  auto rc = owner(s->runtime, e);
  if (rc != LIE_OK)
    return rc;
  const auto state=setup_state(s);
  rc=lie_sequence_check_constraint_setup(&state,s->control.stop_at_eos,e);
  if(rc!=LIE_OK)return rc;
#if !LIE_C17_SAMPLING
  if (o->required_answer_close)
    return error(e, LIE_UNSUPPORTED, "plain thinking answer constraint requires the C17 sampler");
#endif
  try {
    auto grammar = lie_gufo::generation_grammar(*o, lie_qwen_tool_syntax());
    if (!grammar) return LIE_OK;
    if (!s->runtime->vocabulary) {
#if LIE_C17_QWEN_TOKENIZER
      auto tokenizer = s->runtime->tokenizer;
#else
      auto model = s->runtime->model;
#endif
      s->runtime->vocabulary =
          std::make_shared<gufo::sampling::ConstraintVocabulary>(
              vocab_size(*s->runtime), [
#if LIE_C17_QWEN_TOKENIZER
                                  tokenizer
#else
                                  model
#endif
                                  ](uint32_t t) {
                return gufo::sampling::ConstraintVocabulary::Piece{
#if LIE_C17_QWEN_TOKENIZER
                    qwen_piece(tokenizer,static_cast<int32_t>(t)),
                    lie_qwen_token_is_stop(tokenizer,static_cast<int32_t>(t))};
#else
                    model->TokenText(static_cast<int32_t>(t)),
                    model->IsStopToken(static_cast<int32_t>(t))};
#endif
              });
    }
    auto constraint = std::make_shared<gufo::sampling::TokenConstraint>();
    constraint->grammar = std::move(grammar);
    constraint->vocabulary = s->runtime->vocabulary;
    auto config = s->sampler.config();
    config.constraint = std::move(constraint);
    rc=invalidate_preparation(s,false,e);if(rc!=LIE_OK)return rc;
#if LIE_C17_SAMPLING && LIE_QWEN_Q2_OPTIMIZED
    s->sampler = qfn::RequestSampler(std::move(config), {},
                                     s->sampler.RequiresDenseFrontier());
#else
    s->sampler = qfn::RequestSampler(std::move(config));
#endif
    return LIE_OK;
  } catch (const std::exception &ex) {
    return error(e, LIE_INVALID, ex.what());
  }
}
extern "C" lie_status lie_sequence_sampling_logits(lie_sequence *s, float *out,
                                                   size_t capacity,
                                                   size_t *required,
                                                   lie_error *e) {
  if (!s || !required || (!out && capacity))
    return error(e, LIE_INVALID, "invalid reporting destination");
#ifdef LIE_GUFO_STATE_ACCESS
  return guarded(s->runtime, e, [&] {
    if (!s->control.sampling_started) {
      const auto tokens=s->session->Tokens();
      std::vector<gufo::sampling::TokenId> history(tokens.begin(),tokens.end());
      s->sampler.ResetHistory(history);
      lie_sequence_control_begin_sampling(&s->control);
    }
    if (s->control.forced_token >= 0) {
      *required = vocab_size(*s->runtime);
      if (*required > capacity)
        return error(e, LIE_BUFFER_SMALL, "reporting destination too small");
      std::fill_n(out, *required, -std::numeric_limits<float>::infinity());
      out[s->control.forced_token] = 0;
      return LIE_OK;
    }
    const auto row = s->sampler.ReportingLogits(s->session->Logits());
    *required = row.size();
    if (row.size() > capacity)
      return error(e, LIE_BUFFER_SMALL, "reporting destination too small");
    std::copy(row.begin(), row.end(), out);
    return LIE_OK;
  });
#else
  (void)capacity;
  return error(e, LIE_UNSUPPORTED,
               "logprobs require verified sampling variant");
#endif
}
extern "C" lie_status lie_model_get_reasoning_format(lie_model *m,
    lie_reasoning_format *out, lie_error *e) {
  if (!m || !out || out->abi_version != LIE_REASONING_FORMAT_ABI ||
      out->struct_bytes != sizeof(*out))
    return error(e, LIE_INVALID, "invalid reasoning format destination");
  return guarded(m->runtime, e, [&] {
    *out = *lie_qwen_reasoning_format();
    return LIE_OK;
  });
}
extern "C" lie_status lie_model_reasoning_close_tokens(lie_model *m,
    int32_t *out, size_t capacity, size_t *required, lie_error *e) {
  if (!m || !required || (!out && capacity))
    return error(e, LIE_INVALID, "invalid reasoning close destination");
  return guarded(m->runtime, e, [&] {
    const char *close = lie_qwen_reasoning_close_text();
#if LIE_C17_QWEN_TOKENIZER
    std::vector<int32_t> tokens;
    auto rc=qwen_ids(*m->runtime,close,1,tokens,e);
    if(rc!=LIE_OK)return rc;
#else
    auto tokens = m->runtime->model->Tokenize(close);
#endif
    std::string text;
    for (auto token : tokens) {
#if LIE_C17_QWEN_TOKENIZER
      if (lie_qwen_token_is_stop(m->runtime->tokenizer,token))
#else
      if (m->runtime->model->IsStopToken(token))
#endif
        return error(e, LIE_UNSUPPORTED, "reasoning close is a stop token");
#if LIE_C17_QWEN_TOKENIZER
      text += qwen_piece(m->runtime->tokenizer,token);
#else
      text += m->runtime->model->TokenText(token);
#endif
    }
    if (text != close || tokens.empty() || tokens.size() > LIE_REASONING_CLOSE_MAX)
      return error(e, LIE_UNSUPPORTED, "model has no supported reasoning close sequence");
    *required = tokens.size();
    if (capacity < tokens.size()) return error(e, LIE_BUFFER_SMALL, "reasoning close destination too small");
    std::copy(tokens.begin(), tokens.end(), out);
    return LIE_OK;
  });
}
extern "C" lie_status lie_sequence_force_next_token(lie_sequence *s,
    int32_t token, lie_error *e) {
  if (!s || token < 0) return error(e, LIE_INVALID, "invalid forced token");
  return guarded(s->runtime, e, [&] {
    auto rc=lie_sequence_check_forced_token_range(
        token,vocab_size(*s->runtime),e);
    if(rc!=LIE_OK)return rc;
#if LIE_C17_QWEN_TOKENIZER
    const bool stop_token=lie_qwen_token_is_stop(s->runtime->tokenizer,token);
#else
    const bool stop_token=s->runtime->model->IsStopToken(token);
#endif
    const auto view=frontier(s);
    rc=lie_sequence_check_forced_token_frontier(&view,stop_token,e);
    if(rc!=LIE_OK)return rc;
    auto prepared=invalidate_preparation(s,false,e);if(prepared!=LIE_OK)return prepared;
    // Cancellation is consumed by decode; queueing this owner-only control
    // performs no numerical work and must not poison a cancelled row's peers.
    if (!s->control.sampling_started) {
      const auto ids = s->session->Tokens();
      std::vector<gufo::sampling::TokenId> history(ids.begin(), ids.end());
      s->sampler.ResetHistory(history);
      lie_sequence_control_begin_sampling(&s->control);
    }
    // Replace a speculative residual draw, preserving RNG and committed history.
    // Sample checks the active grammar; DecodeStep performs the real forward.
    auto draw = s->sampler.SaveDrawState();
    draw.pending = static_cast<gufo::sampling::TokenId>(token);
    s->sampler.RestoreDrawState(draw);
    lie_sequence_control_force_token(&s->control,token);
    return LIE_OK;
  });
}
extern "C" lie_status lie_sequence_close(lie_sequence **s, lie_error *e) {
    if (!s || !*s) return error(e, LIE_INVALID, "invalid sequence handle");
    auto status = owner((*s)->runtime, e, true); if (status != LIE_OK) return status;
    status=close_preparation(*s,e);
    if(status!=LIE_OK){set_root_failed((*s)->runtime.get(),true);return status;}
#ifdef LIE_GUFO_CHECKED_ROOTS
#if LIE_QWEN_Q2_OPTIMIZED && defined(LIE_GUFO_CONSTRUCTION_OWNERS)
    status=lie_resource_slot_release(&(*s)->session_owner,e);
    if(status!=LIE_OK){set_root_failed((*s)->runtime.get(),true);return status;}
    (*s)->session_holder=nullptr;(*s)->session=nullptr;
#else
    try {
        std::string detail;
        if((*s)->session&&!(*s)->session->LieClose(&detail)) {
            set_root_failed((*s)->runtime.get(),true);return error(e,LIE_BACKEND_FAILED,detail.c_str());
        }
        (*s)->session.reset();
    } catch(const std::exception& ex) {
        set_root_failed((*s)->runtime.get(),true);return error(e,LIE_BACKEND_FAILED,ex.what());
    } catch(...) {
        set_root_failed((*s)->runtime.get(),true);return error(e,LIE_BACKEND_FAILED,"Unknown sequence close exception");
    }
#endif
#endif
    status=lie_model_root_release(&(*s)->runtime->root,e);if(status!=LIE_OK)return status;
    delete *s; *s = nullptr; return LIE_OK;
}
extern "C" lie_status lie_sequence_configure_prefill(lie_sequence *s,uint32_t chunk,
    const unsigned char scope[32],lie_error *e) {
    if(!s)return error(e,LIE_INVALID,"invalid sequence prefill configuration");
    auto rc=lie_sequence_check_prefill_options(chunk,s->runtime->chunk,scope,e);
    if(rc!=LIE_OK)return rc;
    return guarded(s->runtime,e,[&] {
        const auto state=setup_state(s);
        auto result=lie_sequence_check_prefill_setup(&state,e);
        if(result!=LIE_OK)return result;
        result=invalidate_preparation(s,false,e);if(result!=LIE_OK)return result;
        lie_sequence_control_configure_prefill(&s->control,chunk,scope);
        return LIE_OK;
    });
}
#if defined(LIE_GUFO_STATE_ACCESS) && defined(LIE_GUFO_ISOLATED_PREFILL)
extern "C" void lie_sequence_isolated_prefill(lie_sequence *s, bool active) noexcept {
    if (s && s->session) qfn::LieStateAccess::IsolatedPrefill(*s->session, active);
}
#endif

extern "C" lie_status lie_sequence_prefill(lie_sequence *s, const int32_t *prefix, size_t n, lie_error *e) {
    if (!s || !prefix || !n) return error(e, LIE_INVALID, "empty/invalid prefill");
    return guarded(s->runtime, e, [&] {
        lie_gufo::MatrixPrefillScope matrix_phase;
        lie_sequence_control_begin_prefill(&s->control);
        const auto prior = s->session->Tokens();
        const auto view = frontier(s);
        auto admission=lie_sequence_check_prefill(&view,prior.data(),prior.size(),prefix,n,
            lie_sequence_control_chunk(&s->control,s->runtime->chunk),e);
        if(admission!=LIE_OK)return admission;
        auto prepared=match_preparation(s,prefix,n,e);if(prepared!=LIE_OK)return prepared;
        std::string message;
        SteeringStep steering;auto rc=steering.prepare(s,n,e);if(rc!=LIE_OK)return rc;
        AttentionDispatchStep dispatch(&s->runtime->attention_dispatch,n>prior.size());
        if (!s->session->Sync({prefix, n}, &message)) return failed(s->runtime, e, message);
        const auto completed=frontier(s);
        auto confirmed=lie_sequence_check_prefill_complete(&view,&completed,n,s->session->Tokens().size(),e);
        if(confirmed!=LIE_OK && confirmed!=LIE_CANCELLED)
            return failed(s->runtime,e,"invalid_prefill_frontier");
        prepared=confirm_preparation(s,e);if(prepared!=LIE_OK)return prepared;
        dispatch.complete(); /* Numerical completion precedes policy/output publication. */
        rc=steering.complete(s,e);if(rc!=LIE_OK)return rc;
        return confirmed==LIE_CANCELLED || s->cancelled.load() ? error(e, LIE_CANCELLED, "cancelled after completed step") : LIE_OK;
    });
}
extern "C" lie_status lie_model_activation_geometry(lie_model *m,lie_activation_geometry *out,lie_error *e) {
#ifdef LIE_GUFO_STATE_ACCESS
    if(!m||!out||out->abi_version!=LIE_ACTIVATION_OBSERVER_ABI||out->struct_bytes!=sizeof(*out))
        return error(e,LIE_INVALID,"invalid activation geometry destination");
    auto status=owner(m->runtime,e);if(status!=LIE_OK)return status;
    const auto& c=m->runtime->model->config();
    *out={LIE_ACTIVATION_OBSERVER_ABI,sizeof(*out),c.num_layers,c.hidden_size,c.hc_count,
          LIE_ACTIVATION_ATTENTION|LIE_ACTIVATION_FFN};
    if(e)e->message[0]=0;
    return LIE_OK;
#else
    (void)m;(void)out;
    return error(e,LIE_UNSUPPORTED,"activation observation requires the verified provider");
#endif
}
extern "C" lie_status lie_sequence_prefill_observed(lie_sequence *s,const int32_t *prefix,size_t n,
    const lie_activation_observer *observer,lie_error *e) {
#ifdef LIE_GUFO_STATE_ACCESS
    if(!s||!prefix||!n||!observer||observer->abi_version!=LIE_ACTIVATION_OBSERVER_ABI||
       observer->struct_bytes!=sizeof(*observer)||!observer->observe||!observer->components||
       (observer->components&~(LIE_ACTIVATION_ATTENTION|LIE_ACTIVATION_FFN)))
        return error(e,LIE_INVALID,"invalid activation observer");
    if(lie_gufo::activation_observer||lie_gufo::activation_observer_callback||
       lie_gufo::sampling_observation_active()||lie_gufo::sampling_observer_callback)
        return error(e,LIE_INVALID,"nested diagnostic observation");
    auto status=owner(s->runtime,e);if(status!=LIE_OK)return status;
    if(n<=s->session->Tokens().size()||n>s->session->ContextSize())
        return error(e,LIE_INVALID,"activation capture requires new prompt tokens");
    const auto& c=s->runtime->model->config();
    const lie_activation_geometry geometry={LIE_ACTIVATION_OBSERVER_ABI,sizeof(geometry),
        c.num_layers,c.hidden_size,c.hc_count,LIE_ACTIVATION_ATTENTION|LIE_ACTIVATION_FFN};
    const uint64_t values=static_cast<uint64_t>(c.hidden_size)*
        ((observer->components&LIE_ACTIVATION_FFN)?c.hc_count:1u);
    if(values>SIZE_MAX/sizeof(float)||values>observer->max_row_bytes/sizeof(float))
        return error(e,LIE_RESOURCE_LIMIT,"activation observation exceeds host row budget");
    try {
        lie_gufo::ActivationObservationScope scope(*observer,geometry,n-1);
        return lie_sequence_prefill(s,prefix,n,e);
    } catch(const std::exception&) {
        return error(e,LIE_RESOURCE_LIMIT,"cannot reserve activation observation row");
    }
#else
    (void)s;(void)prefix;(void)n;(void)observer;
    return error(e,LIE_UNSUPPORTED,"activation observation requires the verified provider");
#endif
}
extern "C" lie_status lie_model_attention_dispatch_snapshot(lie_model *m,
    lie_attention_dispatch_info *out,lie_error *e) {
    if(!m||!out||out->abi_version!=LIE_ATTENTION_DISPATCH_ABI||out->struct_bytes!=sizeof(*out))
        return error(e,LIE_INVALID,"invalid attention dispatch snapshot");
    auto rc=owner(m->runtime,e,true);if(rc!=LIE_OK)return rc;
    return lie_attention_dispatch_snapshot(&m->runtime->attention_dispatch,out)==LIE_DISPATCH_OK?
        LIE_OK:error(e,LIE_INVALID,"invalid attention dispatch observer");
}
extern "C" lie_status lie_model_kernel_plan_snapshot(lie_model *m,
    lie_kernel_plan_info *out,lie_error *e) {
    if(!m||!out||out->abi_version!=LIE_KERNEL_PLAN_ABI||out->struct_bytes!=sizeof(*out))
        return error(e,LIE_INVALID,"invalid kernel plan snapshot");
    auto rc=owner(m->runtime,e,true);if(rc!=LIE_OK)return rc;
    return lie_qwen_matrix_observer_snapshot(&m->runtime->matrix_observer,out,e);
}
extern "C" lie_status lie_sequence_terminal_token(lie_sequence *s,int32_t *out,lie_error *e) {
    if(!s||!out)return error(e,LIE_INVALID,"invalid terminal token destination");
    auto rc=owner(s->runtime,e);if(rc!=LIE_OK)return rc;
#ifdef LIE_GUFO_STATE_ACCESS
    *out=lie_sequence_control_terminal(&s->control);return LIE_OK;
#else
    return error(e,LIE_UNSUPPORTED,"terminal observation requires verified source variant");
#endif
}
extern "C" lie_status lie_sequence_resume_after_terminal(lie_sequence *s, uint32_t position, lie_error *e) {
    if (!s) return error(e, LIE_INVALID, "invalid terminal frontier");
#ifdef LIE_GUFO_STATE_ACCESS
    return guarded(s->runtime, e, [&] {
        const auto view = frontier(s);
        if (view.cancelled) return LIE_CANCELLED;
        if (!view.stopped || !view.valid || !position || position != view.position ||
            position >= view.context || view.forced_token >= 0 || !s->control.stop_at_eos ||
            lie_sequence_control_terminal(&s->control) < 0)
            return error(e, LIE_INVALID, "no sampled terminal at the requested frontier");
        /* The provider excludes the stop ID from Session::Tokens(). A verified
         * burst has already committed/rewound the cache to its emitted prefix. */
        if (s->session->Tokens().size() != position)
            return error(e, LIE_BACKEND_FAILED, "terminal token history differs from frontier");
        s->control.stopped = false;
        s->control.terminal_token = -1;
        return LIE_OK;
    });
#else
    (void)position;
    return error(e, LIE_UNSUPPORTED, "terminal recovery requires observed stop tokens");
#endif
}
extern "C" lie_status lie_sequence_decode(lie_sequence *s, lie_decode_result *out, lie_error *e) {
    if (!s || !out) return error(e, LIE_INVALID, "invalid decode output");
    *out = {};
    return guarded(s->runtime, e, [&] {
        if (s->cancelled.load()) return error(e, LIE_CANCELLED, "cancelled before submission");
        const auto view=frontier(s);const uint32_t limit=1;
        lie_sequence_decode_plan plan{};
        auto admission=lie_sequence_plan_decode(&view,&limit,1,1,1,&plan,e);
        if(admission!=LIE_OK)return admission;
        auto prepared=invalidate_preparation(s,false,e);if(prepared!=LIE_OK)return prepared;
        if (!s->control.sampling_started) { const auto tokens=s->session->Tokens();
            std::vector<gufo::sampling::TokenId> history(tokens.begin(),tokens.end());
            s->sampler.ResetHistory(history); lie_sequence_control_begin_sampling(&s->control); }
        SteeringStep steering;auto rc=steering.prepare(s,static_cast<uint64_t>(s->session->Position())+1,e);if(rc!=LIE_OK)return rc;
        SequenceTerminalScope terminal(&s,1);
        qfn::Session::DecodeResult result; std::string message;
        if (!s->session->DecodeStep(1, s->sampler, &result, &message, s->control.stop_at_eos)) return failed(s->runtime, e, message);
        rc=steering.complete(s,e);if(rc!=LIE_OK)return rc;
        if (s->cancelled.load()) return error(e, LIE_CANCELLED, "cancelled after completed decode; output suppressed");
        if(lie_sequence_check_decode(&view,1,result.tokens.data(),result.tokens.size(),
            result.stop?1u:0u,s->session->Position(),e)!=LIE_OK)
            return failed(s->runtime,e,"invalid_decode_frontier");
        lie_sequence_control_complete_decode(&s->control,result.stop);
        *out = {result.tokens.empty() ? -1 : result.tokens.front(), static_cast<uint32_t>(result.tokens.size()),
                result.stop ? 1u : 0u, s->session->Position()};
        return LIE_OK;
    });
}
extern "C" lie_status lie_sequences_decode(lie_sequence *const *rows,size_t n,lie_decode_outcome *out,lie_error *e) {
    if(!rows||!out||!n||n>LIE_DECODE_MAX_ROWS||!rows[0])return error(e,LIE_INVALID,"invalid batch");
    for(size_t i=0;i<n;++i)out[i]={LIE_INVALID,{}};
    auto r=rows[0]->runtime;
    auto status=owner(r,e);if(status!=LIE_OK)return status;
    std::array<uint32_t,LIE_DECODE_MAX_ROWS> limits{};limits.fill(1);
    lie_sequence_decode_plan plan{};
    status=plan_decode(rows,limits.data(),n,r->width,1,&plan,e);
    if(status!=LIE_OK)return status;
    status=guarded(r,e,[&]{
        SequenceTerminalScope terminal(rows,n);
        std::array<qfn::Session::DecodeResult,LIE_DECODE_MAX_ROWS> results;
        std::array<qfn::Session::BatchOutcome,LIE_DECODE_MAX_ROWS> outcomes;
        std::array<qfn::Session::DecodeRequest,LIE_DECODE_MAX_ROWS> requests;
        std::array<SteeringStep,LIE_DECODE_MAX_ROWS> steering;
        std::array<size_t,LIE_DECODE_MAX_ROWS> map{};size_t active=0;
        for(size_t i=0;i<n;++i)out[i]={LIE_CANCELLED,{}};
        for(size_t a=0;a<plan.active;++a){
            size_t i=plan.indices[a];auto s=rows[i];
            if(s->cancelled.load())continue;
            auto prepared=invalidate_preparation(s,false,e);if(prepared!=LIE_OK)return prepared;
            auto rc=steering[active].prepare(s,static_cast<uint64_t>(s->session->Position())+1,e);if(rc!=LIE_OK)return rc;
            if(!s->control.sampling_started){auto ids=s->session->Tokens();
                std::vector<gufo::sampling::TokenId> history(ids.begin(),ids.end());
                s->sampler.ResetHistory(history);lie_sequence_control_begin_sampling(&s->control);}
#if LIE_QWEN_Q2_OPTIMIZED && defined(LIE_GUFO_CONSTRUCTION_OWNERS)
            map[active]=i;requests[active]={s->session,1,&s->sampler,&results[active],s->control.stop_at_eos,&outcomes[active]};++active;
#else
            map[active]=i;requests[active]={s->session.get(),1,&s->sampler,&results[active],s->control.stop_at_eos,&outcomes[active]};++active;
#endif
        }
        std::string message;
        if(active==1){auto &q=requests[0];
            if(!q.session->DecodeStep(1,*q.sampler,q.result,&message,q.stop_at_eos))return failed(r,e,message);
            outcomes[0].completed=true;
        }else if(active>1&&!qfn::Session::DecodeBatch({requests.data(),active},&message))return failed(r,e,message);
        for(size_t k=0;k<active;++k){auto i=map[k];auto s=rows[i];auto &d=results[k];
            if(!outcomes[k].completed ||
               lie_sequence_check_decode(&plan.rows[i],plan.limits[i],d.tokens.data(),
                 d.tokens.size(),d.stop?1u:0u,s->session->Position(),e)!=LIE_OK)
                return failed(r,e,"unconfirmed batch outcome");
            auto rc=steering[k].complete(s,e);if(rc!=LIE_OK)return rc;
            lie_sequence_control_complete_decode(&s->control,d.stop);
            if(s->cancelled.load())continue;
            out[i]={LIE_OK,{d.tokens.empty()?-1:d.tokens.front(),static_cast<uint32_t>(d.tokens.size()),d.stop?1u:0u,s->session->Position()}};
        }
        return LIE_OK;
    });
    if(status!=LIE_OK)for(size_t i=0;i<n;++i)out[i]={status,{}};
    return status;
}
extern "C" lie_status lie_sequences_decode_mtp(lie_sequence *const *rows,const uint32_t *limits,size_t n,lie_mtp_outcome *out,lie_error *e) {
    if(!rows||!limits||!out||!n||n>LIE_DECODE_MAX_ROWS||!rows[0])return error(e,LIE_INVALID,"invalid batch");
    for(size_t i=0;i<n;++i){out[i]={};out[i].status=LIE_INVALID;}
    auto r=rows[0]->runtime;
    auto status=owner(r,e);if(status!=LIE_OK)return status;
    for(size_t i=0;i<n;++i)if(limits[i]>LIE_MTP_MAX_OUTPUT)
        return error(e,LIE_INVALID,"invalid verified-output reservation");
    if(!r->model->HasMtp())return error(e,LIE_UNSUPPORTED,"predictor not admitted");
    lie_sequence_decode_plan plan{};
    status=plan_decode(rows,limits,n,r->width,r->drafts+1,&plan,e);
    if(status!=LIE_OK)return status;
    status=guarded(r,e,[&]{
        SequenceTerminalScope terminal(rows,n);
        std::array<qfn::Session::DecodeResult,LIE_DECODE_MAX_ROWS> results;
        std::array<qfn::Session::BatchOutcome,LIE_DECODE_MAX_ROWS> outcomes;
        std::array<qfn::Session::DecodeRequest,LIE_DECODE_MAX_ROWS> requests;
        std::array<qfn::Session::SpeculativeStats,LIE_DECODE_MAX_ROWS> before{};
        std::array<SteeringStep,LIE_DECODE_MAX_ROWS> steering;
        std::array<size_t,LIE_DECODE_MAX_ROWS> map{};size_t active=0;
        for(size_t i=0;i<n;++i){out[i]={};out[i].status=LIE_CANCELLED;}
        for(size_t a=0;a<plan.active;++a){
            size_t i=plan.indices[a];auto s=rows[i];
            if(s->cancelled.load())continue;
            auto prepared=invalidate_preparation(s,false,e);if(prepared!=LIE_OK)return prepared;
            const uint64_t maximum=plan.maximum[i];
            auto rc=steering[active].prepare(s,maximum,e);if(rc!=LIE_OK)return rc;
            if(!s->control.sampling_started){auto ids=s->session->Tokens();
                std::vector<gufo::sampling::TokenId> history(ids.begin(),ids.end());
                s->sampler.ResetHistory(history);lie_sequence_control_begin_sampling(&s->control);}
            before[active]=s->session->Statistics();
#if LIE_QWEN_Q2_OPTIMIZED && defined(LIE_GUFO_CONSTRUCTION_OWNERS)
            map[active]=i;requests[active]={s->session,limits[i],&s->sampler,&results[active],s->control.stop_at_eos,&outcomes[active]};++active;
#else
            map[active]=i;requests[active]={s->session.get(),limits[i],&s->sampler,&results[active],s->control.stop_at_eos,&outcomes[active]};++active;
#endif
        }
        std::string message;
        if(active==1){auto &q=requests[0];
            if(!q.session->DecodeStep(q.max_tokens,*q.sampler,q.result,&message,q.stop_at_eos))return failed(r,e,message);
            outcomes[0].completed=true;
        }else if(active>1&&!qfn::Session::DecodeBatch({requests.data(),active},&message))return failed(r,e,message);
        for(size_t k=0;k<active;++k){auto i=map[k];auto s=rows[i];auto &d=results[k];
            if(!outcomes[k].completed ||
               lie_sequence_check_decode(&plan.rows[i],plan.limits[i],d.tokens.data(),
                 d.tokens.size(),d.stop?1u:0u,s->session->Position(),e)!=LIE_OK)
                return failed(r,e,"unconfirmed batch outcome");
            auto rc=steering[k].complete(s,e);if(rc!=LIE_OK)return rc;
            lie_sequence_control_complete_decode(&s->control,d.stop);
            if(s->cancelled.load())continue;
            auto after=s->session->Statistics();
            uint64_t drafted=0,accepted=0;
            if(lie_sequence_mtp_counter_delta(before[k].drafted,before[k].accepted,
                   after.drafted,after.accepted,&drafted,&accepted,e)!=LIE_OK)
                return failed(r,e,"MTP counters went backwards");
            out[i]={};out[i].status=LIE_OK;out[i].emitted=static_cast<uint32_t>(d.tokens.size());
            out[i].stop=d.stop?1u:0u;out[i].position=s->session->Position();
            out[i].drafted=drafted;out[i].accepted=accepted;
            std::copy(d.tokens.begin(),d.tokens.end(),out[i].tokens);
        }
        return LIE_OK;
    });
    if(status!=LIE_OK)for(size_t i=0;i<n;++i){out[i]={};out[i].status=status;}
    return status;
}
extern "C" lie_status lie_sequence_decode_mtp_observed(lie_sequence *s,uint32_t limit,
    const lie_sampling_observer *observer,lie_mtp_outcome *out,lie_error *e) {
#ifdef LIE_GUFO_STATE_ACCESS
    if(!s||!out||!observer||observer->abi_version!=LIE_SAMPLING_OBSERVER_ABI||
       observer->struct_bytes!=sizeof(*observer)||!observer->observe)
        return error(e,LIE_INVALID,"invalid sampling observer");
    if(lie_gufo::sampling_observation_active()||lie_gufo::sampling_observer_callback||
       lie_gufo::activation_observer||lie_gufo::activation_observer_callback)
        return error(e,LIE_INVALID,"nested diagnostic observation");
    auto status=owner(s->runtime,e);if(status!=LIE_OK)return status;
    lie_gufo::SamplingObservationScope scope(observer);
    lie_sequence *rows[]={s};return lie_sequences_decode_mtp(rows,&limit,1,out,e);
#else
    (void)s;(void)limit;(void)observer;(void)out;
    return error(e,LIE_UNSUPPORTED,"sampling observation requires the verified provider");
#endif
}
extern "C" lie_status lie_sequences_sampling_observed(lie_sequence *const *rows,size_t n,
    const lie_sampling_scope_observer *observer,lie_sampling_observed_operation operation,
    void *operation_context,lie_sampling_scope_info *out,lie_error *e) {
#ifdef LIE_GUFO_STATE_ACCESS
    if(!rows||!n||n>LIE_DECODE_MAX_ROWS||!observer||!operation||!out||
       observer->abi_version!=LIE_SAMPLING_SCOPE_ABI||observer->struct_bytes!=sizeof(*observer)||
       !observer->observe||!observer->missed||out->abi_version!=LIE_SAMPLING_SCOPE_ABI||
       out->struct_bytes!=sizeof(*out))
        return error(e,LIE_INVALID,"invalid sampling observation scope");
    if(lie_gufo::sampling_observation_active()||lie_gufo::sampling_observer_callback||
       lie_gufo::activation_observer||lie_gufo::activation_observer_callback)
        return error(e,LIE_INVALID,"nested diagnostic observation");
    if(!rows[0])return error(e,LIE_INVALID,"missing sampling scope sequence");
    auto runtime=rows[0]->runtime;
    auto status=owner(runtime,e);if(status!=LIE_OK)return status;
    std::array<qfn::RequestSampler *,LIE_DECODE_MAX_ROWS> roots{};
    for(size_t i=0;i<n;++i) {
        if(!rows[i]||rows[i]->runtime!=runtime)
            return error(e,LIE_INVALID,"sampling scope requires one model owner");
        for(size_t j=0;j<i;++j)if(rows[j]==rows[i])
            return error(e,LIE_INVALID,"duplicate sampling scope sequence");
        roots[i]=&rows[i]->sampler;
    }
    lie_gufo::ScopedSamplingObservation scope(*observer,
        std::span<qfn::RequestSampler *>(roots.data(),n));
    if(scope.status()!=LIE_OK)
        return error(e,scope.status(),"sampling scope requires C17 request samplers");
    /* The C17 caller retains normal dispatch and output/error publication.
     * This adapter lends only the passive correlation scope, once. */
    status=guarded(runtime,e,[&]{return operation(operation_context,e);});
    *out=scope.info();
    return status;
#else
    (void)rows;(void)n;(void)observer;(void)operation;(void)operation_context;(void)out;
    return error(e,LIE_UNSUPPORTED,"sampling scope requires the verified provider");
#endif
}
extern "C" lie_status lie_sequence_logits(lie_sequence *s, float *out, size_t capacity, size_t *required, lie_error *e) {
    if (!s || !required || (!out && capacity)) return error(e, LIE_INVALID, "invalid logit destination");
    return guarded(s->runtime, e, [&] {
        const auto row = s->session->Logits(); *required = row.size();
        if (row.empty()) return error(e, LIE_INVALID, "no completed frontier logits");
        if (row.size() > capacity) return error(e, LIE_BUFFER_SMALL, "logit buffer too small");
        std::copy(row.begin(), row.end(), out); return LIE_OK;
    });
}
extern "C" void lie_sequence_cancel(lie_sequence *s) { if (s) s->cancelled.store(true); }

extern "C" lie_status lie_sequence_state_describe(lie_sequence *s,const lie_state_layout *source,
                                                  lie_state_layout *out,lie_error *e) {
    if(!s||!out)return error(e,LIE_INVALID,"invalid state description");
    return guarded(s->runtime,e,[&]{
        if(s->cancelled.load())return error(e,LIE_CANCELLED,"cancelled before state description");
#ifdef LIE_GUFO_STATE_ACCESS
        /* Captures own only the completed token frontier, never sampler/RNG
         * state. Restoring still requires a fresh unstarted destination. */
        lie_sequence_setup_state state{};
        state.stopped=s->control.stopped;
        state.sampling_started=s->control.sampling_started;
        auto admission=lie_sequence_check_source_state(&state,source!=nullptr,e);
        if(admission!=LIE_OK)return admission;
        if(s->steering){
            lie_steering_state_view view{};view.abi_version=LIE_STEERING_STATE_BINDING_ABI;view.struct_bytes=sizeof(view);
            lie_status rc=LIE_OK;
            if(source){rc=lie_steering_state_inspect(source,qfn::LieStateAccess::StateFormat(*s->session,s->control.prefill_chunk!=0),&view,e);
                if(rc!=LIE_OK)return rc;}
            lie_state_layout model{},expected{};
            if(!qfn::LieStateAccess::Describe(*s->session,s->runtime->state_domain,lie_sequence_control_chunk(&s->control,s->runtime->chunk),
                    source?&view.model:nullptr,model,s->runtime->state_quant,s->runtime->drafts,true,s->control.prefill_chunk!=0))
                return error(e,LIE_INVALID,"unsupported, foreign or non-prefix model state");
            if(source){
                if(view.policy_offset!=LIE_STEERING_STATE_NO_OFFSET)rc=lie_steering_state_extend(&model,&expected,e);
                else expected=model;
                if(rc!=LIE_OK)return rc;
                if(!lie_state_layout_equal(source,&expected))return error(e,LIE_INVALID,"steering state layout mismatch");
            }else{
                rc=lie_steering_state_plan(s->steering,&model,&expected,e);
                if(rc==LIE_BACKEND_FAILED)return failed(s->runtime,e,e?e->message:"steering capture frontier divergence");
                if(rc!=LIE_OK)return rc;
            }
            *out=expected;return LIE_OK;
        }
        if(!qfn::LieStateAccess::Describe(*s->session,s->runtime->state_domain,lie_sequence_control_chunk(&s->control,s->runtime->chunk),source,*out,s->runtime->state_quant,s->runtime->drafts,false,s->control.prefill_chunk!=0))
            return error(e,LIE_INVALID,"unsupported, foreign or non-prefix state");
        return LIE_OK;
#else
        (void)source;return error(e,LIE_UNSUPPORTED,"provider built without component state access");
#endif
    });
}
static lie_status state_copy(lie_sequence *s,const lie_state_layout *layout,void *data,size_t bytes,
                              bool restore,lie_error *e) {
    uint64_t required=0;
    if(!s||!data||!lie_state_validate(layout,&required)||bytes!=required)return error(e,LIE_INVALID,"invalid state transfer");
    lie_state_layout expected{};lie_status rc=lie_sequence_state_describe(s,restore?layout:nullptr,&expected,e);
    if(rc!=LIE_OK)return rc;
    if(!lie_state_layout_equal(layout,&expected))return error(e,LIE_INVALID,"state transfer layout mismatch");
    return guarded(s->runtime,e,[&]{
#ifdef LIE_GUFO_STATE_ACCESS
        if(restore){auto prepared=invalidate_preparation(s,true,e);if(prepared!=LIE_OK)return prepared;}
        std::string message;
        SteeringStep policy;
        lie_steering_state_view view;view.abi_version=LIE_STEERING_STATE_BINDING_ABI;view.struct_bytes=sizeof(view);
        std::array<unsigned char,32> semantic{},scope{};
        const lie_state_layout *model=layout;
        if(s->control.prefill_chunk){std::copy_n(s->control.prefill_scope,semantic.size(),semantic.begin());scope=semantic;}
        if(s->steering){
            auto admitted=lie_steering_state_inspect(layout,qfn::LieStateAccess::StateFormat(*s->session,s->control.prefill_chunk!=0),&view,e);
            if(admitted!=LIE_OK)return admitted;
            if(!s->control.prefill_chunk&&!qfn::LieStateAccess::SemanticScope(*s->session,semantic))return error(e,LIE_INVALID,"missing model semantic scope");
            admitted=restore?lie_steering_state_prepare_restore(s->steering,layout,view.model.format,
                semantic.data(),data,bytes,&policy.update,scope.data(),e):
                lie_steering_policy_cache_scope(s->steering,semantic.data(),scope.data(),e);
            if(admitted!=LIE_OK)return admitted;
            model=&view.model;
        }
        if(restore){auto prepared=invalidate_preparation(s,true,e);if(prepared!=LIE_OK)return prepared;}
        lie_status copied=qfn::LieStateAccess::Copy(*s->session,*model,data,restore,s->cancelled,message,
            (s->steering||s->control.prefill_chunk)?scope.data():nullptr,s->control.prefill_chunk!=0);
        if(copied!=LIE_OK){
            // Cancelled transfers have completed every submitted copy. Their
            // private sequence is retired; no incomplete state is published.
            if(copied==LIE_CANCELLED)return error(e,LIE_CANCELLED,message.c_str());
            if(copied==LIE_INVALID||copied==LIE_UNSUPPORTED||copied==LIE_RESOURCE_LIMIT)
                return error(e,copied,message.c_str()); // Payload admission precedes every device mutation.
            return failed(s->runtime,e,message);
        }
        if(s->steering){
            auto confirmed=restore?lie_steering_update_commit(&policy.update,s->session->Position(),e):
                lie_steering_state_capture(s->steering,layout,view.model.format,semantic.data(),data,bytes,e);
            if(confirmed!=LIE_OK){
                if(restore||confirmed==LIE_BACKEND_FAILED)return failed(s->runtime,e,e?e->message:"steering model-state confirmation failed");
                return confirmed;
            }
        }
        if(s->cancelled.load())return error(e,LIE_CANCELLED,"cancelled after completed state transfer");
        return LIE_OK;
#else
        return error(e,LIE_UNSUPPORTED,"provider built without component state access");
#endif
    });
}
extern "C" lie_status lie_sequence_state_read(lie_sequence *s,const lie_state_layout *l,void *out,size_t bytes,lie_error *e) {
    return state_copy(s,l,out,bytes,false,e);
}
extern "C" lie_status lie_sequence_state_write(lie_sequence *s,const lie_state_layout *l,const void *in,size_t bytes,lie_error *e) {
    return state_copy(s,l,const_cast<void*>(in),bytes,true,e);
}

extern "C" lie_status lie_model_mtp_info(lie_model *m,lie_mtp_info *out,lie_error *e) {
    if(!m||!out||out->abi_version!=LIE_MTP_ABI||out->struct_bytes!=sizeof(*out))return error(e,LIE_INVALID,"invalid MTP capability output");
    return guarded(m->runtime,e,[&]{
        if(!m->runtime->model->HasMtp())return error(e,LIE_UNSUPPORTED,"predictor not admitted");
        *out={LIE_MTP_ABI,sizeof(*out),m->runtime->drafts,m->runtime->drafts+1,
#ifdef LIE_DS4_RUNTIME_CACHE
            1
#else
            0
#endif
        };return LIE_OK;
    });
}

extern "C" lie_status lie_model_vision_info(lie_model *m,lie_vision_info *out,lie_error *e){
    if(!m||!out||out->abi_version!=LIE_VISION_ABI||out->struct_bytes!=sizeof(*out))return error(e,LIE_INVALID,"invalid vision capability output");
    return guarded(m->runtime,e,[&]{
        if(!m->runtime->vision_admitted||!m->runtime->model->VisionEncoder())return error(e,LIE_UNSUPPORTED,"vision encoder not admitted");
        *out={LIE_VISION_ABI,sizeof(*out),LIE_VISION_MAX_IMAGES,LIE_VISION_MAX_PIXELS,LIE_VISION_MAX_BYTES,(1u<<LIE_IMAGE_PNG)|(1u<<LIE_IMAGE_JPEG),
#ifdef LIE_DS4_RUNTIME_CACHE
        1
#else
        0
#endif
        };return LIE_OK;
    });
}
extern "C" lie_status lie_model_prepare_vision(lie_model *m,const lie_chat_template *input,const lie_image_input *images,size_t n,
    int32_t *tokens,size_t capacity,size_t *required,lie_vision_prompt **out,lie_error *e){
    if(!m||!input||!images||!n||n>LIE_VISION_MAX_IMAGES||!required||!out||*out||(!tokens&&capacity))return error(e,LIE_INVALID,"invalid vision prompt input");
    return guarded(m->runtime,e,[&]{
        auto encoder=m->runtime->model->VisionEncoder();
        if(!m->runtime->vision_admitted||!encoder)return error(e,LIE_UNSUPPORTED,"vision encoder not admitted");
        if(lie_model_files_validate(m->runtime->state_files,e)!=LIE_OK)
            return error(e,LIE_INVALID,"loaded model/projector files changed before image preparation");
        try{
            auto chat=lie_gufo::translate_chat(*input);if(!chat)return error(e,LIE_INVALID,"invalid vision chat template");
            auto validation=lie_vision_batch_validate(input,images,n,e);
            if(validation!=LIE_OK)return validation;
#if !(LIE_QWEN_Q2_OPTIMIZED && LIE_C17_QWEN_TOKENIZER)
            for(size_t i=0;i<n;++i){const auto &v=images[i];
                auto owned=std::make_shared<const std::vector<uint8_t>>(v.data,v.data+v.bytes);
                chat->messages[v.message_index].images.push_back({v.text_offset,std::move(owned)});
            }
#endif
            if (!lie_gufo::order_tool_results(*chat,*input))
                return error(e,LIE_INVALID,"invalid tool-result correlation");
            lie_tool_format_plan format; lie_tool_format_plan_init(&format);
            auto format_status=lie_gufo::select_tool_format(input->tools,input->tool_count,
                input->require_tool_call,lie_qwen_tool_syntax(),&format,e);
            if(format_status!=LIE_OK)return format_status;
            if (!lie_gufo::guide_constrained_tools(*chat, input->require_tool_call != 0,
                                                  format.format == LIE_TOOL_FORMAT_NATIVE))
                return error(e,LIE_INVALID,"invalid constrained tool definition");
            gufo::tokenization::ChatTemplateOptions opts;
            lie_gufo::reasoning_options(opts, *input);
            opts.require_tool_call = input->require_tool_call != 0;
            opts.max_output_bytes=gufo::tokenization::RenderedPromptBoundBytes(m->runtime->model->MaxContext());
#if LIE_C17_QWEN_TOKENIZER
            lie_qwen_chat_options native;lie_qwen_chat_options_init(&native);
            native.context_tokens=m->runtime->model->MaxContext();
            native.tool_format=format.format;
            size_t rendered_bytes=0,offset_count=0,stable_prefix_bytes=0;
            auto render_status=lie_qwen_chat_render_vision(input,&native,images,n,
                opts.add_vision_id,nullptr,0,&rendered_bytes,nullptr,0,&offset_count,
                &stable_prefix_bytes,e);
            if(render_status!=LIE_BUFFER_SMALL)return render_status;
            if(offset_count!=n)return error(e,LIE_INVALID,"vision image count changed during rendering");
            std::string rendered(rendered_bytes,char{});
            std::vector<size_t> offsets(offset_count);
            render_status=lie_qwen_chat_render_vision(input,&native,images,n,
                opts.add_vision_id,rendered.data(),rendered.size()+1,&rendered_bytes,
                offsets.data(),offsets.size(),&offset_count,&stable_prefix_bytes,e);
            if(render_status!=LIE_OK)return render_status;
#if LIE_QWEN_Q2_OPTIMIZED
            const auto& encoder_identity=encoder->identity();
            lie_qwen_vision_prepare_request request{
                rendered.data(),rendered_bytes,offsets.data(),images,n,
                stable_prefix_bytes,encoder_identity.data(),encoder_identity.size(),
                m->runtime->model->MaxContext()};
            lie_qwen_vision_token_callbacks callbacks{
                m->runtime->tokenizer,qwen_vision_encode_alloc,
                qwen_vision_release_ids};
            lie_qwen_vision_prepared prepared{};
            auto prepared_status=lie_qwen_vision_prepare_rendered(
                &request,&callbacks,&prepared,e);
            if(prepared_status!=LIE_OK)return prepared_status;
            std::unique_ptr<lie_qwen_vision_prompt_scope,
                gufo::models::qwen::vision::PromptScopeCloser> scope(prepared.scope);
            auto prompt=std::make_shared<gufo::models::qwen::vision::Prompt>();
            prompt->scope=std::move(scope);
            prompt->tokens={prepared.tokens,prepared.token_count};
            prompt->rope.images={prepared.grids,prepared.grid_count};
            prompt->stable_prefix_tokens=prepared.stable_prefix_tokens;
#else
            auto prompt=std::make_shared<gufo::models::qwen::vision::Prompt>(gufo::models::qwen::vision::PrepareRenderedEncoded(
                lie_gufo::encode_vision_tokens,m->runtime->tokenizer,chat->messages,
                std::string_view(rendered.data(),rendered_bytes),offsets,stable_prefix_bytes,
                encoder->identity(),m->runtime->model->MaxContext()));
#endif
#else
            auto prompt=std::make_shared<gufo::models::qwen::vision::Prompt>(gufo::models::qwen::vision::Prepare(
                m->runtime->model->tokenizer(),chat->messages,chat->tools,opts,encoder->identity(),m->runtime->model->MaxContext()));
#endif
            if(lie_model_files_validate(m->runtime->state_files,e)!=LIE_OK)
                return error(e,LIE_INVALID,"loaded model/projector files changed during image preparation");
            *required=prompt->tokens.size();if(*required>capacity)return error(e,LIE_BUFFER_SMALL,"vision physical token budget exceeded");
            auto result=std::make_unique<lie_vision_prompt>();result->runtime=m->runtime;result->prompt=std::move(prompt);
            auto root_status=lie_model_root_acquire(&m->runtime->root,e);
            if(root_status!=LIE_OK)return root_status;
            std::copy(result->prompt->tokens.begin(),result->prompt->tokens.end(),tokens);*out=result.release();return LIE_OK;
        }catch(const std::bad_alloc&){return error(e,LIE_RESOURCE_LIMIT,"vision preparation allocation failed");}
        catch(const std::exception& ex){return error(e,LIE_INVALID,ex.what());}
    });
}
extern "C" lie_status lie_sequence_attach_vision(lie_sequence *s,const lie_vision_prompt *p,lie_error *e){
    if(!s||!p||s->runtime!=p->runtime)return error(e,LIE_INVALID,"foreign vision prompt");
    return guarded(s->runtime,e,[&]{
        if(s->session->Position()||s->control.sampling_started||s->control.stopped)return error(e,LIE_INVALID,"vision attachment must precede prefill");
        if(s->cancelled.load())return error(e,LIE_CANCELLED,"cancelled before vision attachment");
        auto rc=invalidate_preparation(s,false,e);if(rc!=LIE_OK)return rc;
        s->session->ConfigureVision(p->prompt);return LIE_OK;
    });
}
extern "C" lie_status lie_vision_prompt_close(lie_vision_prompt **p,lie_error *e){
    if(!p||!*p)return error(e,LIE_INVALID,"invalid vision prompt handle");
    /* Prompt holds host pixels/tokens only. A diagnostic observer may release
     * its prompt on the model owner thread; refusing that cleanup would orphan
     * the opaque handle after the core has retired the request. Keep the ABI's
     * owner-thread rule, but do not treat destruction as executor reentry. */
    if(!lie_model_root_on_owner_thread(&(*p)->runtime->root))
        return error(e,LIE_WRONG_OWNER,"device worker ownership violation");
    auto status=lie_model_root_release(&(*p)->runtime->root,e);if(status!=LIE_OK)return status;
    delete *p;*p=nullptr;return LIE_OK;
}

extern "C" lie_status lie_vision_prompt_cache_scope(const lie_vision_prompt *p,unsigned char out[32],lie_error *e){
    if(!p||!out)return error(e,LIE_INVALID,"invalid vision scope output");
    return guarded(p->runtime,e,[&]{
        const auto identity=lie_gufo::VisionCacheIdentity(*p->prompt);
        if(identity.size()!=32)return error(e,LIE_INVALID,"incomplete prepared vision scope");
        std::copy(identity.begin(),identity.end(),out);return LIE_OK;
    });
}
