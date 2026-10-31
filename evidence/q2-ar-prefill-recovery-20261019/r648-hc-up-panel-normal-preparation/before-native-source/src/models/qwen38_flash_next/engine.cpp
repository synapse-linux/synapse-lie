#include "lie/checked_release.hpp"
#include "lie/qwen_session_control.h"
#include "lie/qwen_pending_values.hpp"
#include "lie/qwen_snapshot_host.h"
#include "lie/qwen_model_construction.h"
#include <exception>
#include "src/models/qwen38_flash_next/engine.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <type_traits>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/device_model.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/executor.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/mtp_sampling.hpp"
#include "gufo_sampling_observer.hpp"
#include "gufo_terminal_observer.hpp"
#include "src/models/qwen38_flash_next/ngram.hpp"
#include "src/models/qwen38_flash_next/weights.hpp"

namespace gufo::models::qwen38_flash_next {
namespace {

// --mtp selects the causal two/three-row verifier for the embedded
// predictor. Sampled verification retains full target logits and RNG policy.
bool Ds4MtpVector() { return true; }

// Internal source candidate, OFF until original-model/state qualification.
// Admission freezes this choice in the C17 child; there is no per-step getenv.
bool MtpPromptLookupCandidate() {
  const char* value = std::getenv("LIE_QWEN_MTP_PROMPT_LOOKUP");
  return value != nullptr && std::strcmp(value, "1") == 0;
}

// Qualification control only: the normal sampled path uses the same causal
// short-vector target verifier as greedy, with one complete logits download.
bool Ds4MtpSampledVector() {
  const char* value = std::getenv("LIE_QWEN_MTP_DS4_SERIAL_VERIFY");
  return value == nullptr || std::strcmp(value, "1") != 0;
}

bool Ds4MtpHostCheck() {
  const char* value = std::getenv("LIE_QWEN_MTP_DS4_HOST_CHECK");
  return value != nullptr && std::strcmp(value, "1") == 0;
}

bool Ds4MtpSerialCycle() {
  const char* value = std::getenv("LIE_QWEN_MTP_DS4_SERIAL_CYCLE");
  return value != nullptr && std::strcmp(value, "1") == 0;
}

// DS4's diagnostic fixed-depth control. Production remains auto.
std::uint8_t Ds4MtpDepth() {
  const char* value = std::getenv("LIE_QWEN_MTP_DS4_DEPTH");
  if (value != nullptr && value[0] == '2' && value[1] == '\0') return 2;
  if (value != nullptr && value[0] == '3' && value[1] == '\0') return 3;
  return 0;
}

// gfx1151 pp4096 at depths 0/4096: the 512/1024/2048/4096 sweep favored
// 2048; larger chunks used more scratch without improving throughput.

void AssignError(std::string* error_msg, std::string_view message) {
  if (error_msg != nullptr) {
    *error_msg = message;
  }
}

constexpr std::array<char, 8> kSessionSnapshotMagic{'Q', 'F', 'N', 'S',
                                                    'E', 'S', 'S', '1'};

static_assert(sizeof(MtpLengthState) == LIE_QWEN_DRAFT_POLICY_BYTES);

std::uint64_t SessionSnapshotHostBytes(std::uint32_t token_count,
                                       std::uint32_t vocab_size,
                                       std::size_t image_bytes, bool lookup) {
  std::size_t bytes = 0;
  lie_error error{};
  const auto size = lookup ? lie_qwen_snapshot_lookup_size : lie_qwen_snapshot_host_size;
  return size(token_count, vocab_size, image_bytes, &bytes, &error) == LIE_OK ? bytes : 0;
}

}  // namespace

static lie_status CloseDeviceModel(void* object,void*,lie_error* error) {
  return lie::release::Step([&](std::string* detail) {
    return static_cast<rocm::DeviceModel*>(object)->LieCloseResources(detail);
  },error);
}
static void DestroyDeviceModel(void* object,void*) {
  delete static_cast<rocm::DeviceModel*>(object);
}

static lie_status CloseExecutor(void* object,void*,lie_error* error) {
  return lie::release::Step([&](std::string* detail) {
    return static_cast<rocm::Executor*>(object)->LieCloseResources(detail);
  },error);
}
static void DestroyExecutor(void* object,void*) {
  delete static_cast<rocm::Executor*>(object);
}

static lie_status CloseNgram(void* object,void*,lie_error* error) {
#if LIE_C17_ROW_READER
  return lie::release::Step([&](std::string* detail) {
    return static_cast<NgramTable*>(object)->LieClose(detail);
  },error);
#else
  (void)object;(void)error;return LIE_OK;
#endif
}
static void DestroyNgram(void* object,void*) {
  delete static_cast<NgramTable*>(object);
}

static lie_status CloseWeights(void* object,void*,lie_error* error) {
  (void)object;(void)error;return LIE_OK;
}
static void DestroyWeights(void* object,void*) {
  delete static_cast<ModelWeights*>(object);
}
static void DestroyMtpWeights(void* object,void*) {
  delete static_cast<MtpWeights*>(object);
}

static lie_status CloseVision(void* object,void*,lie_error* error) {
  auto* retained=static_cast<std::shared_ptr<qwen::vision::Encoder>*>(object);
  if(!*retained)return LIE_OK;
  return lie::release::Step([&](std::string* detail) {
    return (*retained)->LieClose(detail);
  },error);
}
static void DestroyVision(void* object,void*) {
  delete static_cast<std::shared_ptr<qwen::vision::Encoder>*>(object);
}

Model::Model() {
  static const lie_release_step steps[]={
    +[](void* object,lie_error* error)->lie_status {
      auto* m=static_cast<Model*>(object);
      return lie::release::Step([&](std::string* detail) {
        lie_error native_error{};
        const auto status=lie_resource_slot_release(&m->vision_owner_,&native_error);
        if(status!=LIE_OK) {if(detail)*detail=native_error.message;return false;}
        m->vision_=nullptr;return true;
      },error);
    },
    +[](void* object,lie_error* error)->lie_status {
      auto* m=static_cast<Model*>(object);
      const auto status=lie_resource_slot_release(&m->executor_owner_,error);
      if(status==LIE_OK)m->executor_.reset();
      return status;
    },
    +[](void* object,lie_error* error)->lie_status {
      auto* m=static_cast<Model*>(object);
      const auto status=lie_resource_slot_release(&m->device_owner_,error);
      if(status==LIE_OK)m->device_.reset();
      return status;
    },
    +[](void* object,lie_error* error)->lie_status {
      auto* m=static_cast<Model*>(object);
      const auto status=lie_resource_slot_release(&m->ngram_owner_,error);
      if(status==LIE_OK)m->ngram_=nullptr;
      return status;
    },
    +[](void* object,lie_error* error)->lie_status {
      auto* m=static_cast<Model*>(object);
      const auto status=lie_resource_slot_release(&m->mtp_weights_owner_,error);
      if(status==LIE_OK)m->mtp_weights_=nullptr;
      return status;
    },
    +[](void* object,lie_error* error)->lie_status {
      auto* m=static_cast<Model*>(object);
      const auto status=lie_resource_slot_release(&m->weights_owner_,error);
      if(status==LIE_OK)m->weights_=nullptr;
      return status;
    },
    +[](void* object,lie_error* error)->lie_status {
      auto* m=static_cast<Model*>(object);
      return lie::release::Step([&](std::string* detail) {
        lie_error native_error{};
        if(lie_gguf_reader_close(&m->mtp_reader_owned_,&native_error)!=LIE_OK) {
          if(detail)*detail=native_error.message;
          return false;
        }
        m->mtp_reader_.reset();
        if(lie_gguf_reader_close(&m->reader_owned_,&native_error)!=LIE_OK) {
          if(detail)*detail=native_error.message;
          return false;
        }
        m->reader_.reset();
        return true;
      },error);
    }
  };
  lie::release::Init(&lie_release_,steps,std::size(steps),this);
  lie_error resource_error{};
  if(lie_resource_slot_init(&vision_owner_,CloseVision,
          DestroyVision,nullptr,&resource_error)!=LIE_OK)
    throw std::logic_error(resource_error.message);
  if(lie_resource_slot_init(&device_owner_,CloseDeviceModel,
          DestroyDeviceModel,nullptr,&resource_error)!=LIE_OK)
    throw std::logic_error(resource_error.message);
  if(lie_resource_slot_init(&executor_owner_,CloseExecutor,
          DestroyExecutor,nullptr,&resource_error)!=LIE_OK)
    throw std::logic_error(resource_error.message);
  if(lie_resource_slot_init(&ngram_owner_,CloseNgram,
          DestroyNgram,nullptr,&resource_error)!=LIE_OK)
    throw std::logic_error(resource_error.message);
  if(lie_resource_slot_init(&weights_owner_,CloseWeights,
          DestroyWeights,nullptr,&resource_error)!=LIE_OK)
    throw std::logic_error(resource_error.message);
  if(lie_resource_slot_init(&mtp_weights_owner_,CloseWeights,
          DestroyMtpWeights,nullptr,&resource_error)!=LIE_OK)
    throw std::logic_error(resource_error.message);
}

bool Model::LieClose(std::string* error) {
  if(weak_from_this().use_count()>1) {
    if(error)*error="Model still has live session owners";
    return false;
  }
  return lie::release::Run(&lie_release_,error);
}

Model::~Model() {
  std::string error;
  if(!LieClose(&error))std::abort();
}

bool Model::LieAdoptDevice(std::unique_ptr<rocm::DeviceModel> native,
                           std::string* error_msg) {
  if(!native)return true;
  lie_error resource_error{};
  if(lie_resource_slot_adopt(&device_owner_,native.get(),&resource_error)!=LIE_OK) {
    AssignError(error_msg,resource_error.message);
    // Do not implicitly destroy a partially live GPU model on invariant failure.
    std::abort();
  }
  device_.value=native.release();
  return true;
}

bool Model::LieAdoptExecutor(std::unique_ptr<rocm::Executor> native,
                             std::string* error_msg) {
  if(!native)return true;
  lie_error resource_error{};
  if(lie_resource_slot_adopt(&executor_owner_,native.get(),&resource_error)!=LIE_OK) {
    AssignError(error_msg,resource_error.message);
    // Do not destruct partially live graph/stream resources on invariant failure.
    std::abort();
  }
  executor_.value=native.release();
  return true;
}

bool Model::LieAdoptNgram(std::unique_ptr<NgramTable> native,
                           std::string* error_msg) {
  if(!native)return true;
  lie_error resource_error{};
  if(lie_resource_slot_adopt(&ngram_owner_,native.get(),&resource_error)!=LIE_OK) {
    AssignError(error_msg,resource_error.message);
    std::abort();
  }
  ngram_=native.release();
  return true;
}

bool Model::LieAdoptWeights(std::unique_ptr<ModelWeights> native,
                            std::string* error_msg) {
  if(!native)return true;
  lie_error resource_error{};
  if(lie_resource_slot_adopt(&weights_owner_,native.get(),&resource_error)!=LIE_OK) {
    AssignError(error_msg,resource_error.message);
    std::abort();
  }
  weights_=native.release();
  return true;
}

bool Model::LieAdoptMtpWeights(std::unique_ptr<MtpWeights> native,
                               std::string* error_msg) {
  if(!native)return true;
  lie_error resource_error{};
  if(lie_resource_slot_adopt(&mtp_weights_owner_,native.get(),&resource_error)!=LIE_OK) {
    AssignError(error_msg,resource_error.message);
    std::abort();
  }
  mtp_weights_=native.release();
  return true;
}

void Model::LieBindAttentionDispatch(lie_attention_dispatch_counter* observer) noexcept {
  executor_->LieBindAttentionDispatch(observer);
}

std::shared_ptr<Model> Model::Load(const std::string& model_path,
    const ModelOptions& options,std::string* error_msg) {
  std::shared_ptr<Model> result;
  if(!LieLoad(model_path,options,&result,error_msg))return nullptr;
  return result;
}

bool Model::LiePrepareVisionSlot(std::string* error_msg) {
  if(vision_)return true;
  auto retained=std::make_unique<std::shared_ptr<qwen::vision::Encoder>>();
  lie_error resource_error{};
  if(lie_resource_slot_adopt(&vision_owner_,retained.get(),&resource_error)!=LIE_OK) {
    AssignError(error_msg,resource_error.message);
    std::abort();
  }
  vision_=retained.release();
  return true;
}

bool Model::LieLoad(const std::string& model_path,const ModelOptions& options,
    std::shared_ptr<Model>* retained,std::string* error_msg) {
  if(!retained||*retained){AssignError(error_msg,"invalid retained model output");return false;}
  *retained=std::shared_ptr<Model>(new Model());
  struct Construction {
    std::shared_ptr<Model>& model;
    const std::string& path;
    const ModelOptions& options;
    std::string* error;
    std::exception_ptr exception;
  } context{*retained,model_path,options,error_msg,{}};
  auto leaf=+[](void* raw,lie_qwen_build_stage stage)->lie_status {
    auto& ctx=*static_cast<Construction*>(raw);
    auto& m=ctx.model;
    const auto& options=ctx.options;
    auto* error_msg=ctx.error;
    try {
      switch(stage) {
      case LIE_QWEN_BUILD_OPTIONS:
        if (options.decode_concurrency == 0 || options.decode_concurrency > 8) {
          AssignError(error_msg, "decode concurrency must be between one and eight");
          return LIE_BACKEND_FAILED;
        }
        if (options.max_draft_tokens == 0) {
          AssignError(error_msg, "draft token limit must be positive");
          return LIE_BACKEND_FAILED;
        }
        if (!options.mtp_model_path.empty() &&
            options.max_draft_tokens > kMaxMtpDraftTokens) {
          AssignError(error_msg, "Flash-Next MTP supports at most seven draft tokens");
          return LIE_BACKEND_FAILED;
        }
        m->options_=options;
        return LIE_OK;
      case LIE_QWEN_BUILD_READER: {
        lie_error native_error{};
        const auto status=lie_gguf_reader_open(ctx.path.c_str(),
            &m->reader_owned_,&native_error);
        if(status!=LIE_OK){AssignError(error_msg,native_error.message);return LIE_BACKEND_FAILED;}
        m->reader_=core::GgufReader::LieBorrow(m->reader_owned_);
        return LIE_OK;
      }
      case LIE_QWEN_BUILD_WEIGHTS: {
        auto weights=ModelWeights::Bind(*m->reader_,error_msg);
        if(!weights)return LIE_BACKEND_FAILED;
        m->LieAdoptWeights(std::make_unique<ModelWeights>(std::move(*weights)),error_msg);
        return LIE_OK;
      }
      case LIE_QWEN_BUILD_GEOMETRY: {
        const Config& c=m->weights_->config;
        if(!options.lie_steering_values.empty()) {
#if LIE_DIRECTIONAL_STEERING
          if(options.lie_steering_values.size()>SIZE_MAX/sizeof(float) ||
             options.lie_steering_values.size()!=
                 std::uint64_t{c.num_layers}*c.hidden_size ||
             !std::ranges::all_of(options.lie_steering_values,
                                  [](float x){return std::isfinite(x);})) {
            AssignError(error_msg,"invalid steering direction geometry or values");
            return LIE_BACKEND_FAILED;
          }
#else
          AssignError(error_msg,"directional steering was disabled at compilation");
          return LIE_BACKEND_FAILED;
#endif
        }
        if(options.max_context==0 ||
           options.max_context>(options.lie_context_limit ?
                                options.lie_context_limit:c.context_length)) {
          AssignError(error_msg,"context exceeds the model's " +
                                std::to_string(c.context_length) + " tokens");
          return LIE_BACKEND_FAILED;
        }
        return LIE_OK;
      }
      case LIE_QWEN_BUILD_VISION:
        if(!m->LiePrepareVisionSlot(error_msg))return LIE_BACKEND_FAILED;
        return qwen::vision::Encoder::LieOpen(
            ctx.path,options.vision_model_path,m->weights_->config.hidden_size,
            m->vision_,error_msg) ? LIE_OK : LIE_BACKEND_FAILED;
      case LIE_QWEN_BUILD_TOKENIZER:
        if (options.lie_tokenizer_context || options.lie_tokenize ||
            options.lie_token_text || options.lie_eos_token ||
            options.lie_is_stop_token || options.lie_is_special_token) {
          if (!options.lie_tokenizer_context || !options.lie_tokenize ||
              !options.lie_token_text || !options.lie_eos_token ||
              !options.lie_is_stop_token || !options.lie_is_special_token) {
            AssignError(error_msg,"incomplete borrowed C17 tokenizer methods");
            return LIE_BACKEND_FAILED;
          }
          return LIE_OK;
        }
        m->tokenizer_=tokenization::QwenTokenizer::CreateFromGguf(
            *m->reader_,error_msg);
        return m->tokenizer_?LIE_OK:LIE_BACKEND_FAILED;
      case LIE_QWEN_BUILD_NGRAM: {
        const Config& c=m->weights_->config;
        if(c.ple_layer<0)return LIE_OK;
        const auto& t=m->weights_->ple_table;
        std::unique_ptr<NgramTable> native;
#if LIE_C17_ROW_READER
        bool opened=false;
        try {
          opened=NgramTable::LieOpen(
              m->reader_->GetMappedRegions()[t.shard].file_descriptor,
              t.file_offset,t.rows,c.ple_head_dim,t.type,&native,error_msg);
        } catch(...) {
          m->LieAdoptNgram(std::move(native),error_msg);
          throw;
        }
        m->LieAdoptNgram(std::move(native),error_msg);
        return opened?LIE_OK:LIE_BACKEND_FAILED;
#else
        native=NgramTable::Open(
            m->reader_->GetMappedRegions()[t.shard].file_descriptor,
            t.file_offset,t.rows,c.ple_head_dim,t.type,error_msg);
        const bool opened=static_cast<bool>(native);
        m->LieAdoptNgram(std::move(native),error_msg);
        return opened?LIE_OK:LIE_BACKEND_FAILED;
#endif
      }
      case LIE_QWEN_BUILD_PREDICTOR: {
        if(options.mtp_model_path.empty())return LIE_OK;
        lie_error native_error{};
        if(lie_gguf_reader_open(options.mtp_model_path.c_str(),
              &m->mtp_reader_owned_,&native_error)!=LIE_OK) {
          AssignError(error_msg,native_error.message);
          return LIE_BACKEND_FAILED;
        }
        m->mtp_reader_=core::GgufReader::LieBorrow(m->mtp_reader_owned_);
        auto mtp=MtpWeights::Bind(*m->mtp_reader_,m->weights_->config,error_msg);
        if(!mtp)return LIE_BACKEND_FAILED;
        m->LieAdoptMtpWeights(std::make_unique<MtpWeights>(std::move(*mtp)),error_msg);
        return LIE_OK;
      }
      case LIE_QWEN_BUILD_CONTEXT:
        // Predictor binds to the original trunk before this optional growth.
        if(!options.lie_rope_inv_frequency.empty())
          m->weights_->LieGrowContext(options.max_context);
        return LIE_OK;
      case LIE_QWEN_BUILD_DEVICE: {
        std::unique_ptr<rocm::DeviceModel> native;
        bool uploaded=false;
        try {
          uploaded=rocm::DeviceModel::LieUpload(*m->weights_,*m->reader_,
              m->mtp_weights_,m->mtp_reader_.get(),&native,error_msg);
        } catch(...) {
          // LieUpload can publish a partially live allocation before throwing.
          m->LieAdoptDevice(std::move(native),error_msg);
          throw;
        }
        m->LieAdoptDevice(std::move(native),error_msg);
        return uploaded ? LIE_OK:LIE_BACKEND_FAILED;
      }
      case LIE_QWEN_BUILD_EXECUTOR: {
        rocm::Executor::Options exec;
        exec.lie_rope_inv_frequency=options.lie_rope_inv_frequency;
        exec.lie_rope_attention=options.lie_rope_attention;
        exec.max_batch=m->PrefillCapacity();
        exec.max_logit_rows=m->mtp_weights_
            ? static_cast<std::uint32_t>(std::min<std::uint64_t>(
                exec.max_batch,std::uint64_t{options.max_draft_tokens}+1))
            : 1;
        exec.max_speculative=exec.max_logit_rows;
        exec.lie_steering_values=options.lie_steering_values;
        std::unique_ptr<rocm::Executor> native;
        bool created=false;
        try {
          created=rocm::Executor::LieCreate(*m->device_,m->ngram_,exec,
                                             &native,error_msg);
        } catch(...) {
          // LieCreate can publish an executor before a graph/stream fault.
          m->LieAdoptExecutor(std::move(native),error_msg);
          throw;
        }
        m->LieAdoptExecutor(std::move(native),error_msg);
        return created ? LIE_OK:LIE_BACKEND_FAILED;
      }
      case LIE_QWEN_BUILD_FINISH:
        m->options_.lie_steering_values={}; // Never retain a borrowed host span.
        return LIE_OK;
      case LIE_QWEN_BUILD_STAGE_COUNT:
        return LIE_INVALID;
      }
    } catch(...) {
      ctx.exception=std::current_exception();
      return LIE_BACKEND_FAILED;
    }
    return LIE_INVALID;
  };
  lie_qwen_build_stage failed_stage=LIE_QWEN_BUILD_STAGE_COUNT;
  const lie_status status=lie_qwen_model_construct(leaf,&context,&failed_stage);
  if(context.exception)std::rethrow_exception(context.exception);
  return status==LIE_OK;
}

std::size_t Model::LieSteeringBytes() const noexcept {
  return executor_ ? executor_->LieSteeringBytes() : 0;
}
bool Session::LieConfigureSteering(float ffn, float attention,
                                   std::string* error_msg) {
  if (!lie_host_.valid || !tokens_.empty()) {
    AssignError(error_msg, "steering configuration requires a pristine session");
    return false;
  }
  return model_->executor_->LieConfigureSteering(*session_, ffn, attention,
                                                error_msg);
}
bool Session::LieSteeringActive() const noexcept {
  return session_->LieSteeringActive();
}
bool Session::LieChangeSteering(float ffn, float attention,
                                std::string* error_msg) {
  if (!lie_host_.valid) {
    AssignError(error_msg, "live steering requires an idle valid session");
    return false;
  }
  if (!model_->executor_->LieChangeSteering(*session_, ffn, attention,
                                            error_msg)) return false;
  lie_qwen_mtp_length_reset(&draft_length_);
  lie_host_.draft_token = 0;
  verify_logits_.clear();
  // Retained target logits/hidden rows and predictor KV are past completed
  // work. Next catch-up regenerates proposals; an already sampled target
  // correction lives in LIE's sampler and must not be redrawn.
  return true;
}

std::unique_ptr<Session> Model::CreateSession(core::SessionMode mode,
    std::uint32_t max_context,std::string* error_msg) {
  std::unique_ptr<Session> result;
  if(!LieCreateSession(mode,max_context,&result,error_msg))return nullptr;
  return result;
}

bool Model::LieCreateSession(core::SessionMode mode,std::uint32_t max_context,
    std::unique_ptr<Session>* retained,std::string* error_msg,
    bool model_root_loan) {
  if(!retained||*retained){AssignError(error_msg,"invalid retained session output");return false;}
  if(max_context==0||max_context>options_.max_context) {
    AssignError(error_msg,"session context is outside the model limits");return false;
  }
  // Allocate the host wrapper/logits before any native GPU resource exists.
  // Thereafter its parent slot retains every partial native construction.
  retained->reset(new Session(this,model_root_loan ? std::shared_ptr<Model>{}
                                        : shared_from_this(),nullptr));
  std::unique_ptr<rocm::Session> native;
  bool created=false;
  try {
    created=executor_->LieCreateSession(mode,max_context,&native,error_msg);
  } catch(...) {
    // A throwing GPU constructor can still publish a partially live session.
    // Retain it in the parent before the caller handles the original error.
    if(!(*retained)->LieAdoptNative(std::move(native),error_msg))std::abort();
    (*retained)->lie_host_.valid=false;
    throw;
  }
  if(!(*retained)->LieAdoptNative(std::move(native),error_msg)) {
    (*retained)->lie_host_.valid=false;return false;
  }
  if(!created) {
    (*retained)->lie_host_.valid=false;return false;
  }
  return true;
}

std::vector<std::int32_t> Model::Tokenize(std::string_view text) const {
  if (options_.lie_tokenize)
    return options_.lie_tokenize(options_.lie_tokenizer_context, text);
  std::vector<std::int32_t> out;
  for (auto id : tokenizer_->Encode(text)) {
    out.push_back(static_cast<std::int32_t>(id));
  }
  return out;
}

std::string Model::Decode(std::span<const std::int32_t> tokens) const {
  if (options_.lie_token_text) {
    std::string result;
    for (auto token : tokens) result.append(TokenText(token));
    return result;
  }
  std::vector<tokenization::TokenId> ids(tokens.begin(), tokens.end());
  return tokenizer_->Decode(ids);
}

std::string Model::TokenText(std::int32_t token) const {
  if (options_.lie_token_text)
    return options_.lie_token_text(options_.lie_tokenizer_context, token);
  return tokenizer_->DecodeTokenCopy(static_cast<tokenization::TokenId>(token));
}

std::int32_t Model::EosToken() const noexcept {
  if (options_.lie_eos_token)
    return options_.lie_eos_token(options_.lie_tokenizer_context);
  return static_cast<std::int32_t>(tokenizer_->GetEosTokenId());
}

bool Model::LieIsSpecialToken(std::int32_t token) const noexcept {
  if (token < 0 || static_cast<std::uint32_t>(token) >= VocabSize()) return false;
  if (options_.lie_is_special_token)
    return options_.lie_is_special_token(options_.lie_tokenizer_context, token);
  return tokenizer_ && tokenizer_->IsSpecialToken(
      static_cast<tokenization::TokenId>(token));
}

bool Model::IsStopToken(std::int32_t token) const noexcept {
  if (options_.lie_is_stop_token)
    return options_.lie_is_stop_token(options_.lie_tokenizer_context, token);
  return tokenizer_->IsStopToken(static_cast<tokenization::TokenId>(token));
}

std::uint32_t Model::VocabSize() const noexcept {
  return weights_->config.vocab_size;
}

std::uint32_t Model::PrefillCapacity() const noexcept {
  // LIE C17 resource policy bounds scratch while retaining all admitted rows.
  const auto draft = mtp_weights_ ? options_.max_draft_tokens + 1 : 1;
  const auto rows = std::max({options_.lie_prefill_capacity,
                              options_.decode_concurrency, draft});
  return std::min(rows, options_.max_context);
}

bool Model::HasMtp() const noexcept {
  return device_->has_mtp();
}

std::string Model::ModelName() const {
  return std::string(reader_->GetMetadataString("general.name")
                         .value_or("Qwen3.8-Flash-Next"));
}

const Config& Model::config() const noexcept {
  return weights_->config;
}

std::size_t Model::ResidentBytes() const noexcept {
  return device_->resident_bytes() + (vision_ && *vision_ ? (*vision_)->ResidentBytes() : 0);
}

std::size_t Model::SessionBytes(core::SessionMode mode,
                                std::uint32_t context) const noexcept {
  const std::size_t vision =
      vision_ && *vision_ ? std::size_t{context} * (config().hidden_size * sizeof(float) +
                                        3 * sizeof(std::int32_t)) +
                    64
              : 0;
  const std::size_t device = executor_->SessionBytes(mode, context,
                                 mode == core::SessionMode::kSpeculative
                                     ? executor_->max_speculative() - 1
                                     : 0);
  std::size_t lookup = 0;
  if (mode == core::SessionMode::kSpeculative && MtpPromptLookupCandidate() &&
      !lie_qwen_prompt_lookup_plan(context, &lookup)) return SIZE_MAX;
  if (device > SIZE_MAX - vision || device + vision > SIZE_MAX - lookup)
    return SIZE_MAX;
  return device + vision + lookup;
}

std::size_t Model::DeferredScratchBytes() const {
  return executor_->DeferredScratchBytes();
}

std::size_t Session::AllocatedBytes() const noexcept {
  return session_->AllocatedBytes();
}

bool Session::MtpEnabled() const noexcept {
  return session_->mtp_enabled();
}

static lie_status CloseNativeSession(void* object,void*,lie_error* error) {
  return lie::release::Step([&](std::string* detail) {
    return static_cast<rocm::Session*>(object)->LieCloseResources(detail);
  },error);
}
static void DestroyNativeSession(void* object,void*) {
  delete static_cast<rocm::Session*>(object);
}

Session::Session(Model* model,std::shared_ptr<Model> standalone_pin,
                 std::unique_ptr<rocm::Session> session)
    : model_(model),standalone_pin_(std::move(standalone_pin)) {
  lie_qwen_mtp_length_init(&draft_length_,model_->options_.max_draft_tokens,
                           model_->DecodeConcurrency());
  static const lie_release_step steps[]={
    +[](void* object,lie_error* error)->lie_status {
      auto* s=static_cast<Session*>(object);
      s->lie_host_.valid=false;
      const auto status=lie_resource_slot_release(&s->native_session_owner_,error);
      if(status==LIE_OK)s->session_.reset();
      return status;
    }
  };
  lie::release::Init(&lie_release_,steps,std::size(steps),this);
  logits_.resize(model_->VocabSize());
  lie_error resource_error{};
  if(lie_resource_slot_init(&native_session_owner_,CloseNativeSession,
          DestroyNativeSession,nullptr,&resource_error)!=LIE_OK)
    throw std::logic_error(resource_error.message);
  if(!LieAdoptNative(std::move(session),nullptr))
    throw std::logic_error("native session ownership failed");
}

bool Session::LieAdoptNative(std::unique_ptr<rocm::Session> native,
                             std::string* error_msg) {
  if(!native)return true;
  lie_error resource_error{};
  if(lie_resource_slot_adopt(&native_session_owner_,native.get(),
          &resource_error)!=LIE_OK) {
    AssignError(error_msg,resource_error.message);
    // An invariant failure must not destruct a possibly live GPU object.
    std::abort();
  }
  session_.value=native.release();
  lie_qwen_mtp_length_set_exact_serial(&draft_length_,MtpEnabled());
  if (MtpEnabled() && MtpPromptLookupCandidate()) {
    std::size_t bytes = 0;
    if (!lie_qwen_prompt_lookup_plan(ContextSize(), &bytes) ||
        lie_qwen_prompt_lookup_open(ContextSize(), bytes,
            &lie_host_.prompt_lookup, &resource_error) != LIE_OK) {
      lie_host_.valid = false;
      AssignError(error_msg, resource_error.message[0] ? resource_error.message :
                  "invalid MTP prompt lookup reservation");
      return false;
    }
  }
  return true;
}

bool Session::LieClose(std::string* error) {
  return lie::release::Run(&lie_release_,error);
}

Session::~Session() {
  if(session_) {
    lie_error resource_error{};
    if(lie_resource_slot_release(&native_session_owner_,&resource_error)!=LIE_OK)
      std::abort();
    session_.reset();
  }
}

std::uint32_t Session::Position() const noexcept {
  return session_->position();
}
std::uint32_t Session::ContextSize() const noexcept {
  return session_->max_context();
}

struct Session::LieControl {
  Session* owner;
  std::string* detail;
  std::exception_ptr exception;
  lie_qwen_session_control_result result{};
  template<class F> lie_status Step(F&& leaf) noexcept {
    try {return leaf()?LIE_OK:LIE_BACKEND_FAILED;}
    catch(...) {exception=std::current_exception();return LIE_BACKEND_FAILED;}
  }
  static const lie_qwen_session_control_operations& Operations() {
    static const lie_qwen_session_control_operations operations{
      +[](void* p,lie_error*)->lie_status {
        auto& c=*static_cast<LieControl*>(p);
        return c.Step([&]{c.owner->session_->Reset();return true;});
      },
      +[](void* p,lie_error*)->lie_status {
        auto& c=*static_cast<LieControl*>(p);
        return c.Step([&]{lie_qwen_mtp_length_reset(&c.owner->draft_length_);return true;});
      },
      +[](void* p,lie_error*)->lie_status {
        auto& c=*static_cast<LieControl*>(p);
        return c.Step([&]{c.owner->model_->executor_->MtpRewind(*c.owner->session_,0);return true;});
      },
      +[](void* p,std::int32_t token,lie_error*)->lie_status {
        auto& c=*static_cast<LieControl*>(p);
        return c.Step([&]{return c.owner->DraftCatchUp(token,false,c.detail);});
      },
      +[](void* p,const std::int32_t* tokens,std::size_t count,bool prefill,
          float* logits,lie_error*)->lie_status {
        auto& c=*static_cast<LieControl*>(p);
        return c.Step([&]{return c.owner->model_->executor_->Forward(*c.owner->session_,
          std::span<const std::int32_t>(tokens,count),1,logits,
          prefill?rocm::Executor::ForwardMode::kPrefill:rocm::Executor::ForwardMode::kDecode,c.detail);});
      }
    };
    return operations;
  }
  lie_qwen_session_execution Execution() {
    return {&Operations(),this,owner->ContextSize(),owner->model_->executor_->max_batch(),
      owner->model_->executor_->max_speculative(),owner->MtpEnabled(),&result,true};
  }
  bool Finish(lie_status status,const lie_error& error) {
    if(exception)std::rethrow_exception(exception);
    lie::session_storage::Check(result.host_storage_status);
    if(status!=LIE_OK&&error.message[0])AssignError(detail,error.message);
    return status==LIE_OK;
  }
};

void Session::Reset() {
  LieControl control{this,nullptr,{},{}};
  lie_error error{};
  const auto status=lie_qwen_session_reset(&lie_host_,&LieControl::Operations(),&control,&error);
  if(!control.Finish(status,error))throw std::logic_error(error.message);
}

void Session::SetCancellationCheck(std::function<bool()> check) {
  session_->SetCancellationCheck(std::move(check));
}

void Session::ConfigureVision(
    std::shared_ptr<const qwen::vision::Prompt> prompt) {
  const auto incoming = prompt ? prompt->IdentityForPrefix(tokens_.size())
                               : std::span<const std::uint8_t>{};
  const auto current = ImageIdentity(tokens_.size());
  LieControl control{this,nullptr,{},{}};
  struct VisionBinding {
    LieControl* control;
    const std::shared_ptr<const qwen::vision::Prompt>* prompt;
  } binding{&control,&prompt};
  lie_error error{};
  const auto status = lie_qwen_session_configure_vision(
      &lie_host_,&LieControl::Operations(),&control,
      incoming.data(),incoming.size(),current.data(),current.size(),
      +[](void* context,lie_error*)->lie_status {
        auto& request=*static_cast<VisionBinding*>(context);
        return request.control->Step([&] {
          auto* owner=request.control->owner;
          owner->session_->ConfigureVision(*request.prompt,owner->model_->VisionEncoder(),
                                           owner->model_->executor_->stream());
          return true;
        });
      },&binding,&error);
  if(!control.Finish(status,error))throw std::logic_error(error.message);
  image_prompt_=std::move(prompt);
}

std::span<const std::uint8_t> Session::ImageIdentity(
    std::size_t token_count) const {
  return image_prompt_ ? image_prompt_->IdentityForPrefix(token_count)
                       : std::span<const std::uint8_t>{};
}

std::uint32_t Session::KeptHiddenRows() const noexcept {
  return MtpEnabled()
             ? static_cast<std::uint32_t>(tokens_.size() - lie_host_.hidden_base)
             : 0;
}

std::uint64_t Session::SnapshotBytes() const {
  if (!lie_host_.valid || LieSteeringActive())
    return 0;
  return SessionSnapshotHostBytes(static_cast<std::uint32_t>(tokens_.size()),
                                  model_->VocabSize(),
                                  ImageIdentity(tokens_.size()).size(),
                                  lie_host_.prompt_lookup != nullptr) +
         model_->executor_->SnapshotBytes(*session_, KeptHiddenRows());
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshot(
    std::string* error_msg) const {
  if (LieSteeringActive()) {
    AssignError(error_msg, "steered snapshot requires LIE steering-history state");
    return nullptr;
  }
  if (!lie_host_.valid || tokens_.empty() || tokens_.size() != session_->position() ||
      tokens_.size() > std::numeric_limits<std::uint32_t>::max()) {
    AssignError(error_msg, "snapshot needs a synced, non-empty context");
    return nullptr;
  }
  const auto token_count = static_cast<std::uint32_t>(tokens_.size());
  const auto identity = ImageIdentity(token_count);
  const std::uint32_t hidden_rows = KeptHiddenRows();
  const std::uint64_t executor_bytes =
      model_->executor_->SnapshotBytes(*session_, hidden_rows);
  const std::uint64_t host_bytes = SessionSnapshotHostBytes(
      token_count, model_->VocabSize(), identity.size(),
      lie_host_.prompt_lookup != nullptr);
  std::unique_ptr<SessionSnapshot> snapshot(
      new SessionSnapshot(host_bytes + executor_bytes));
  lie_qwen_snapshot_header header{};
  std::copy(kSessionSnapshotMagic.begin(), kSessionSnapshotMagic.end(),
            header.magic);
  header.version = lie_host_.prompt_lookup ? LIE_QWEN_SNAPSHOT_LOOKUP_VERSION
                                           : kSnapshotPayloadVersion;
  header.vocab_size = model_->VocabSize();
  header.token_count = token_count;
  header.hidden_rows = hidden_rows;
  header.executor_bytes = executor_bytes;
  const auto draft_state = draft_length_.state;
  std::memcpy(header.draft_policy, &draft_state, sizeof(draft_state));
  header.reserved=lie_qwen_mtp_length_export_ds4_state(&draft_length_);
  header.image_identity_bytes = static_cast<std::uint32_t>(identity.size());
  header.policy_concurrency = model_->DecodeConcurrency();
  lie_error host_error{};
  std::size_t executor_offset = 0;
  lie_status packed;
  if (lie_host_.prompt_lookup) {
    lie_qwen_prompt_lookup_state lookup;
    packed = lie_qwen_prompt_lookup_save(lie_host_.prompt_lookup, &lookup, &host_error);
    if (packed == LIE_OK)
      packed = lie_qwen_snapshot_lookup_pack(snapshot->blob_.data,
          static_cast<std::size_t>(host_bytes + executor_bytes), &header, &lookup,
          identity.data(), tokens_.data(), logits_.data(), &executor_offset, &host_error);
  } else {
    packed = lie_qwen_snapshot_host_pack(snapshot->blob_.data,
          static_cast<std::size_t>(host_bytes + executor_bytes), &header,
          identity.data(), tokens_.data(), logits_.data(), &executor_offset, &host_error);
  }
  if (packed != LIE_OK) {
    AssignError(error_msg, host_error.message);
    return nullptr;
  }
  std::uint8_t* out = snapshot->blob_.data + executor_offset;
  if (!model_->executor_->SaveSnapshot(
          *session_, hidden_rows,
          std::span<std::uint8_t>(out,
                                  static_cast<std::size_t>(executor_bytes)),
          error_msg)) {
    return nullptr;
  }
  return snapshot;
}

bool Session::RestoreSnapshot(const SessionSnapshot& snapshot,
                              std::string* error_msg) {
  return RestoreSnapshot(snapshot.bytes(), error_msg);
}

bool Session::RestoreSnapshot(std::span<const std::uint8_t> payload,
                              std::string* error_msg) {
  if (LieSteeringActive()) {
    AssignError(error_msg, "steered restore requires LIE steering-history state");
    return false;
  }
  lie_qwen_snapshot_host_view view{};
  lie_error host_error{};
  const auto parse = lie_host_.prompt_lookup ? lie_qwen_snapshot_lookup_parse
                                             : lie_qwen_snapshot_host_parse;
  if (parse(payload.data(), payload.size(),
          model_->VocabSize(), ContextSize(), model_->DecodeConcurrency(),
          &view, &host_error) != LIE_OK) {
    AssignError(error_msg, host_error.message);
    return false;
  }
  const auto& header = view.header;
  auto restored_policy = draft_length_;
  lie_qwen_mtp_length_set_ds4_cycle(&restored_policy,
                                    (Ds4MtpVector() || Ds4MtpSerialCycle()) &&
                                    MtpEnabled());
  lie_qwen_mtp_length_set_ds4_depth(&restored_policy,Ds4MtpDepth());
  MtpLengthState restored_state{};
  std::memcpy(&restored_state, header.draft_policy, sizeof(restored_state));
  if (!lie_qwen_mtp_length_restore(&restored_policy,&restored_state) ||
      !lie_qwen_mtp_length_import_ds4_state(&restored_policy,header.reserved)) {
    AssignError(error_msg, "session snapshot draft policy is invalid");
    return false;
  }
  std::vector<std::uint8_t> image_identity(
      view.image_identity, view.image_identity + header.image_identity_bytes);
  if (!image_identity.empty() &&
      !std::ranges::equal(image_identity, ImageIdentity(header.token_count))) {
    AssignError(error_msg,
                "image snapshot requires its matching prompt attachment");
    return false;
  }
  lie::session_storage::Buffer<std::int32_t> tokens(header.token_count);
  std::memcpy(tokens.data(), view.tokens, tokens.size() * sizeof(std::int32_t));
  lie::session_storage::Buffer<float> logits(header.vocab_size);
  std::memcpy(logits.data(), view.logits, logits.size() * sizeof(float));

  if (image_identity.empty())
    ConfigureVision(nullptr);
  lie_host_.valid = false;
  rocm::Executor::SnapshotInfo info;
  const auto remaining = ContextSize() - header.token_count;
  const auto next_drafts =
      MtpEnabled() ? lie_qwen_mtp_length_choose(&restored_policy,
                                            remaining ? remaining - 1 : 0,
                                            header.token_count)
                   : 0;
  if (!model_->executor_->RestoreSnapshot(
          *session_,
          std::span<const std::uint8_t>(
              view.executor, static_cast<std::size_t>(header.executor_bytes)),
          &info, error_msg, next_drafts)) {
    Reset();
    return false;
  }
  if (info.position != header.token_count ||
      info.hidden_rows != header.hidden_rows) {
    Reset();
    AssignError(error_msg, "session snapshot positions are inconsistent");
    return false;
  }
  const auto committed = lie_host_.prompt_lookup ?
      lie_qwen_snapshot_restore_lookup_commit(&lie_host_, &draft_length_,
          &restored_policy, tokens.native(), logits.native(), info.position,
          info.hidden_rows, &view.lookup, nullptr) :
      lie_qwen_snapshot_restore_commit(&lie_host_, &draft_length_,
          &restored_policy, tokens.native(), logits.native(), info.position,
          info.hidden_rows, nullptr);
  lie::session_storage::Check(committed);
  return true;
}

SessionSnapshot::SessionSnapshot(std::uint64_t size) {
  lie_error error{};
  if (lie_qwen_snapshot_blob_open(&blob_, size, &error) != LIE_OK)
    throw std::bad_alloc();
}

SessionSnapshot::~SessionSnapshot() {
  lie_qwen_snapshot_blob_close(&blob_);
}

bool SessionSnapshot::CopyTo(
    std::span<std::uint8_t> destination) const noexcept {
  return lie_qwen_snapshot_blob_copy(&blob_, destination.data(),
                                     destination.size());
}

bool Session::DraftReplay(std::int32_t next_token,
                          lie::session_storage::Buffer<std::int32_t>* replay,
                          std::int32_t* hidden_row,
                          std::string* error_msg) const {
  // C17 builds the replay from its physical history; the provider lends only
  // the current device MTP position. The numerical forward remains borrowed.
  const auto mp = model_->executor_->MtpPosition(*session_);
  lie_error error{};
  const auto status = lie_qwen_draft_replay(&lie_host_, mp, next_token,
                                            replay->native(), hidden_row, &error);
  if (status == LIE_RESOURCE_LIMIT) lie::session_storage::Check(status);
  if (status != LIE_OK && error.message[0])
    AssignError(error_msg, error.message);
  return status == LIE_OK;
}

bool Session::LieSyncDraftVocab(std::int32_t anchor, std::string* error) {
  lie_draft_subset_ = false;
  auto& exec = *model_->executor_;
  if (!MtpEnabled() || !exec.LieHasDraftVocab(*session_)) return true;
  lie_error detail{};
  if (!lie_host_.mtp_vocab) {
    const auto status = lie_qwen_mtp_vocab_open(model_->VocabSize(),
        LIE_QWEN_MTP_DRAFT_PREFIX, LIE_QWEN_MTP_DRAFT_TABLE,
        LIE_QWEN_MTP_DRAFT_WINDOW, SIZE_MAX,
        +[](void* context, std::int32_t id) -> bool {
          return static_cast<Model*>(context)->LieIsSpecialToken(id);
        }, model_, &lie_host_.mtp_vocab, &detail);
    if (status == LIE_UNSUPPORTED) return true;
    if (status != LIE_OK) { AssignError(error, detail.message); return false; }
  }
  std::uint32_t first = 0;
  const auto status = lie_qwen_mtp_vocab_catch_up(lie_host_.mtp_vocab,
      tokens_.data(), tokens_.size(), &first, &detail);
  if (status != LIE_OK) { AssignError(error, detail.message); return false; }
  if (!exec.LieUpdateDraftVocab(*session_,
      {lie_qwen_mtp_vocab_ids(lie_host_.mtp_vocab),
       lie_qwen_mtp_vocab_count(lie_host_.mtp_vocab)}, first,
      lie_qwen_mtp_vocab_epoch(lie_host_.mtp_vocab), error)) return false;
  lie_draft_subset_ = lie_qwen_mtp_vocab_fits(lie_host_.mtp_vocab, anchor);
  return true;
}

bool Session::DraftCatchUp(std::int32_t next_token, bool propose,
                           std::string* error_msg,
                           MtpCandidateLogits* candidates) {
  lie::session_storage::Buffer<std::int32_t> replay;
  std::int32_t hidden_row = 0;
  if (!DraftReplay(next_token, &replay, &hidden_row, error_msg))
    return false;
  if (replay.empty())
    return true;
  auto& exec = *model_->executor_;
  if (!exec.MtpForward(
          *session_, std::span<const std::int32_t>(replay.data(), replay.size()),
          hidden_row,
          {.draft_subset = lie_draft_subset_,
           .token = propose && candidates == nullptr ? &lie_host_.draft_token : nullptr,
           .candidates = candidates},
          error_msg)) {
    return false;
  }
  return true;
}

bool Session::DraftCatchUpBatch(std::span<const AdvanceRequest> requests,
                                std::string* error_msg) {
  if (requests.empty())
    return true;
  auto& exec = *requests.front().session->model_->executor_;
  std::vector<lie::session_storage::Buffer<std::int32_t>> replays(requests.size());
  std::vector<rocm::Executor::MtpBatchItem> items;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& session = *requests[i].session;
    if (!session.MtpEnabled())
      continue;
    std::int32_t hidden_row = 0;
    if (!session.DraftReplay(requests[i].token, &replays[i], &hidden_row,
                             error_msg))
      return false;
    if (replays[i].empty())
      continue;
    items.push_back({session.session_.get(),
        std::span<const std::int32_t>(replays[i].data(), replays[i].size()),
        hidden_row});
  }
  return items.empty() || exec.MtpForwardBatch(items, error_msg);
}



bool Session::Sync(std::span<const std::int32_t> prompt,
                   std::string* error_msg) {
  LieControl control{this,error_msg,{},{}};
  const auto execution=control.Execution();lie_error error{};
  const auto old_size=tokens_.size();
  const auto status=lie_qwen_session_sync(&lie_host_,&execution,prompt.data(),prompt.size(),&error);
  if(status==LIE_OK && tokens_.size()!=old_size)
    lie_qwen_mtp_length_invalidate_ds4_draft(&draft_length_);
  return control.Finish(status,error);
}

bool Session::Evaluate(std::int32_t token, std::string* error_msg) {
  LieControl control{this,error_msg,{},{}};
  const auto execution=control.Execution();lie_error error{};
  const auto status=lie_qwen_session_evaluate(&lie_host_,&execution,token,&error);
  if(status==LIE_OK)lie_qwen_mtp_length_invalidate_ds4_draft(&draft_length_);
  return control.Finish(status,error);
}

struct Session::PendingDecode {
  lie::session_storage::Buffer<std::int32_t> chain;
  lie_qwen_pending_decode_state state{};
  lie::qwen::PendingValues<MtpProposal> proposals;
  std::optional<RequestSampler> draft_sampler;
  MtpCandidateLogits candidates;
  bool point_mass{false};
  // Scalar C17 copy metadata only. No pointer to a movable pending buffer.
  std::uint32_t lookup_start{0}, copied{0};
};

void Session::AppendDraft(PendingDecode& pending) {
  if (pending.state.sampled) {
    if (pending.point_mass) {
      MtpProposal proposal{};
      proposal.size=1;
      proposal.ids[0]=static_cast<sampling::TokenId>(pending.state.draft);
      proposal.probabilities[0]=1.0F;
      proposal.token=proposal.ids[0];
      proposal.probability=1.0F;
      pending.proposals.push_back(proposal);
    } else {
      pending.proposals.push_back(lie_gufo::observed_mtp_proposal(
          pending.candidates, *pending.draft_sampler, &pending.state.draft_rng));
      lie_qwen_pending_set_draft(&pending.state,
          static_cast<std::int32_t>(pending.proposals.back().token));
    }
    pending.draft_sampler->Accept(pending.proposals.back().token);
  }
  lie::session_storage::Check(lie_qwen_pending_chain_append(
      pending.chain.native(), pending.state.draft, nullptr));
}

bool Session::PrepareDecode(const DecodeRequest& request,
                            PendingDecode* pending, std::string* error_msg,
                            bool defer_head,
                            std::optional<std::uint32_t> batch_drafts) {
  struct PrepareBinding {
    Session* owner;
    const DecodeRequest* request;
    PendingDecode* pending;
    std::string* detail;
    std::exception_ptr exception;
  } binding{this,&request,pending,error_msg,{}};
  static const lie_qwen_decode_prepare_leaf leaf =
      +[](void* context,lie_qwen_decode_prepare_action action,
          lie_qwen_decode_prepare_state* state,lie_error*)->lie_status {
    auto& b=*static_cast<PrepareBinding*>(context);
    auto& sampler=*b.request->sampler;
    auto& exec=*b.owner->model_->executor_;
    try {
      switch(action) {
        case LIE_QWEN_PREPARE_RESET_RESULT:
          *b.request->result={};
          break;
        case LIE_QWEN_PREPARE_FACTS:
          state->context_tokens=b.owner->ContextSize();
          // The exact target verifier currently supports one draft. Bound the
          // policy here so every caller, including the server, uses it.
          state->max_speculative=b.owner->lie_host_.prompt_lookup ?
              std::min(exec.max_speculative(),8u) :
              (b.owner->MtpEnabled() ?
                std::min(exec.max_speculative(),
                         (Ds4MtpVector() || Ds4MtpSerialCycle()) && !state->defer_head &&
                             !state->has_batch_drafts &&
                             !sampler.config().uses_random_sampling() ? 3u : 2u)
                : exec.max_speculative());
          state->mtp_enabled=b.owner->MtpEnabled();
          break;
        case LIE_QWEN_PREPARE_MARK_STOP:
          b.request->result->stop=true;
          break;
        case LIE_QWEN_PREPARE_DRAW_ANCHOR:
          state->anchor=static_cast<std::int32_t>(
              lie_gufo::observed_target_draw(sampler,b.owner->logits_));
          break;
        case LIE_QWEN_PREPARE_CHECK_STOP:
          state->stop=b.owner->model_->IsStopToken(state->anchor);
          if(state->stop)lie_gufo::observe_terminal(b.owner,state->anchor);
          break;
        case LIE_QWEN_PREPARE_SAMPLE_MODE:
          state->sampled=sampler.config().uses_random_sampling();
          if (state->width >= 2 &&
              !b.owner->LieSyncDraftVocab(state->anchor, b.detail))
            return LIE_BACKEND_FAILED;
          // Greedy DS4-style cycles verify device logits in a multi-row pass.
          // Sampled cycles keep the exact serial target route.
          state->gpu_greedy=Ds4MtpVector() && state->width >= 2 &&
              (state->width <= 3 || b.owner->lie_host_.prompt_lookup) &&
              !state->defer_head &&
              !state->has_batch_drafts && sampler.config().can_use_verification_argmax() &&
              !Ds4MtpHostCheck();
          break;
        case LIE_QWEN_PREPARE_LOOKUP_MODE:
          state->sampled=sampler.config().uses_random_sampling();
          state->gpu_greedy=Ds4MtpVector() && !state->defer_head &&
              !state->has_batch_drafts && sampler.config().can_use_verification_argmax() &&
              !Ds4MtpHostCheck();
          break;
        case LIE_QWEN_PREPARE_COPY_APPEND: {
          lie::session_storage::Check(lie_qwen_pending_chain_append(
              b.pending->chain.native(),state->copy_token,nullptr));
          if (state->sampled) {
            MtpProposal proposal{};
            proposal.size=1;
            proposal.ids[0]=proposal.token=static_cast<sampling::TokenId>(state->copy_token);
            proposal.probabilities[0]=proposal.probability=1.0F;
            b.pending->proposals.push_back(proposal);
          }
          break;
        }
        case LIE_QWEN_PREPARE_REFRESH_DRAFT:
          lie_qwen_pending_set_draft(&b.pending->state,b.owner->lie_host_.draft_token);
          break;
        case LIE_QWEN_PREPARE_LOOKUP_READY:
          b.pending->state.width=state->width;
          break;
        case LIE_QWEN_PREPARE_CATCH_UP_NO_HEAD: {
          const auto position=static_cast<std::uint32_t>(b.owner->tokens_.size());
          const auto predictor=exec.MtpPosition(*b.owner->session_);
          std::int32_t parent=-1;
          const bool pending=lie_qwen_mtp_length_get_ds4_pending(
              &b.owner->draft_length_,position,&parent);
          if(pending && predictor!=position) {
            AssignError(b.detail,"pending MTP parent position mismatch");
            return LIE_BACKEND_FAILED;
          }
          lie_qwen_mtp_length_clear_ds4_pending(&b.owner->draft_length_);
          lie_qwen_mtp_vocab_pending_head_clear(b.owner->lie_host_.mtp_vocab);
          if(pending && parent==state->anchor) break;
          if(predictor>=position && position>0)
            exec.MtpRewind(*b.owner->session_,position-1);
          if(!b.owner->DraftCatchUp(state->anchor,false,b.detail))return LIE_BACKEND_FAILED;
          break;
        }
        case LIE_QWEN_PREPARE_CATCH_UP: {
          if (b.owner->draft_length_.ds4_cycle_enabled && state->width>=2) {
            const auto position=static_cast<std::uint32_t>(
                b.owner->lie_host_.tokens.count);
            std::int32_t parent=-1;
            const bool pending=lie_qwen_mtp_length_get_ds4_pending(
                &b.owner->draft_length_,position,&parent);
            const auto predictor=exec.MtpPosition(*b.owner->session_);
            if(pending && predictor!=position) {
              AssignError(b.detail,"pending MTP parent position mismatch");
              return LIE_BACKEND_FAILED;
            }
            if(pending && parent==state->anchor) {
              lie_qwen_mtp_length_clear_ds4_pending(&b.owner->draft_length_);
              // The parent and predictor position match above. Reuse its completed
              // head only while the C17 row-map key and subset mode match.
              if (exec.LieHasDraftVocab(*b.owner->session_) &&
                  !lie_qwen_mtp_vocab_pending_head_matches(
                      b.owner->lie_host_.mtp_vocab, b.owner->lie_draft_subset_)) {
                const rocm::Executor::MtpHeadItem head{b.owner->session_.get(),
                    {.draft_subset = b.owner->lie_draft_subset_,
                     .token = &b.owner->lie_host_.draft_token}};
                if (!exec.MtpHeads({&head, 1}, b.detail)) return LIE_BACKEND_FAILED;
              }
              lie_qwen_mtp_vocab_pending_head_clear(b.owner->lie_host_.mtp_vocab);
              break;
            }
            if(predictor>=position && position>0)
              exec.MtpRewind(*b.owner->session_,position-1);
            lie_qwen_mtp_length_clear_ds4_pending(&b.owner->draft_length_);
          }
          if(!b.owner->DraftCatchUp(state->anchor,state->width>=2,b.detail,
              state->width>=2 && state->sampled && !Ds4MtpVector() ?
                  &b.pending->candidates : nullptr))return LIE_BACKEND_FAILED;
          break;
        }
        case LIE_QWEN_PREPARE_INIT_PENDING:
          if(!state->mtp_enabled || state->width<2) {
            lie::session_storage::Check(lie_qwen_pending_chain_begin(
                b.pending->chain.native(), state->anchor, nullptr));
            lie_qwen_pending_begin_plain(&b.pending->state, state->base);
            break;
          }
          b.pending->point_mass=(Ds4MtpVector() || Ds4MtpSerialCycle()) &&
              state->sampled && !state->defer_head;
          lie_qwen_pending_capture_rng(&b.pending->state,
              state->sampled && !b.pending->point_mass ?
                  sampling::NextRandom(sampler.mutable_rng_state()) : 0);
          b.pending->draft_sampler=sampler.WithoutConstraint();
          b.pending->draft_sampler->Accept(
              static_cast<sampling::TokenId>(state->anchor));
          lie::session_storage::Check(lie_qwen_pending_chain_begin(
              b.pending->chain.native(), state->anchor, nullptr));
          lie_qwen_pending_begin_speculative(&b.pending->state,
              state->base, state->width, b.owner->lie_host_.draft_token,
              state->sampled, state->gpu_greedy);
          if(!b.pending->state.gpu_verification && b.owner->verify_logits_.empty())
            b.owner->verify_logits_.resize(
                exec.max_speculative()*b.owner->model_->VocabSize());
          break;
        case LIE_QWEN_PREPARE_APPEND_DRAFT:
          b.owner->AppendDraft(*b.pending);
          break;
        case LIE_QWEN_PREPARE_MTP_FORWARD:
          if(!exec.MtpForward(
              *b.owner->session_,
              std::span<const std::int32_t>(&b.pending->state.draft,1),-1,
              {.draft_subset=b.owner->lie_draft_subset_,
               .token=b.pending->point_mass || !state->sampled ?
                          &b.pending->state.draft : nullptr,
               .candidates=state->sampled && !b.pending->point_mass ?
                           &b.pending->candidates : nullptr},
              b.detail))return LIE_BACKEND_FAILED;
          break;
      }
    } catch (...) {
      b.exception=std::current_exception();
      return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
  };
  lie_qwen_decode_prepare_state state{};
  state.max_tokens=request.max_tokens;
  state.history_tokens=tokens_.size();
  state.has_result=request.result!=nullptr;
  state.stop_at_eos=request.stop_at_eos;
  state.defer_head=defer_head;
  state.has_batch_drafts=batch_drafts.has_value();
  state.batch_drafts=batch_drafts.value_or(0);
  const bool ds4_cycle=(Ds4MtpVector() || Ds4MtpSerialCycle()) &&
      MtpEnabled() &&
      !defer_head && !batch_drafts.has_value();
  lie_qwen_mtp_length_set_ds4_cycle(&draft_length_,ds4_cycle);
  lie_qwen_mtp_length_set_ds4_depth(&draft_length_,Ds4MtpDepth());
  lie_qwen_mtp_length_set_exact_serial(&draft_length_,!ds4_cycle);
  lie_error error{};
  lie_status status;
  if(lie_host_.prompt_lookup) {
    lie_qwen_decode_lookup lookup{lie_host_.prompt_lookup,tokens_.data(),tokens_.size(),
        pending->chain.native(),
        +[](void* context,std::int32_t token,bool* stop,lie_error*)->lie_status {
          *stop=static_cast<Model*>(context)->IsStopToken(token);return LIE_OK;
        },model_,0,0,0};
    status=lie_qwen_decode_prepare_lookup(&draft_length_,&state,&lookup,leaf,&binding,&error);
    pending->lookup_start=lookup.source_start;
    pending->copied=lookup.copied;
  } else {
    status=lie_qwen_decode_prepare(&draft_length_,&state,leaf,&binding,&error);
  }
  if(binding.exception)std::rethrow_exception(binding.exception);
  if(status!=LIE_OK && error.message[0])AssignError(error_msg,error.message);
  return status==LIE_OK;
}

bool Session::FinishDecode(const DecodeRequest& request,
                           const PendingDecode& pending,
                           std::string* error_msg) {
  auto& sampler = *request.sampler;
  auto* result = request.result;
  auto& exec = *model_->executor_;
  const auto& chain = pending.chain;
  const auto base = pending.state.base;
  const bool sampled = pending.state.sampled;
  const bool gpu_greedy = pending.state.gpu_greedy;
  const bool gpu_verification = pending.state.gpu_verification;
  const auto vocab = model_->VocabSize();
  struct CommitBinding {
    RequestSampler* sampler;
    DecodeResult* result;
    rocm::Executor* exec;
    rocm::Session* device;
    std::uint32_t base;
    std::exception_ptr exception;
  } binding{&sampler,result,&exec,session_.get(),base,{}};
  static const lie_qwen_decode_commit_leaf commit_leaf =
      +[](void* context,lie_qwen_decode_commit_action action,
          const std::int32_t* values,std::size_t count,lie_error*)->lie_status {
    auto& b=*static_cast<CommitBinding*>(context);
    try {
      switch(action) {
        case LIE_QWEN_DECODE_ACCEPT:
          b.sampler->Accept(static_cast<sampling::TokenId>(*values));
          break;
        case LIE_QWEN_DECODE_RESULT:
          b.result->tokens.assign(values,values+count);
          break;
        case LIE_QWEN_DECODE_RESULT_APPEND:
          b.result->tokens.push_back(*values);
          break;
        case LIE_QWEN_DECODE_REWIND:
          b.exec->MtpRewind(*b.device,b.base);
          break;
        case LIE_QWEN_DECODE_DEFER:
          b.sampler->DeferSample(static_cast<sampling::TokenId>(*values));
          break;
      }
    } catch (...) {
      b.exception=std::current_exception();
      return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
  };
  struct VerifyBinding {
    Session* owner;
    const DecodeRequest* request;
    const PendingDecode* pending;
    std::string* detail;
    std::array<rocm::ArgmaxCandidate,kMaxMtpDraftTokens> greedy{};
    std::exception_ptr exception;
  } verify_binding{this,&request,&pending,error_msg,{},{}};
  static const lie_qwen_decode_verify_leaf verify_leaf =
      +[](void* context,lie_qwen_decode_verify_action action,
          lie_qwen_decode_verify_state* state,lie_error*)->lie_status {
    auto& b=*static_cast<VerifyBinding*>(context);
    auto& sampler=*b.request->sampler;
    auto& exec=*b.owner->model_->executor_;
    try {
      switch(action) {
        case LIE_QWEN_VERIFY_ACCEPT_ANCHOR:
        case LIE_QWEN_VERIFY_ACCEPT_TOKEN:
          sampler.Accept(static_cast<sampling::TokenId>(state->token));
          break;
        case LIE_QWEN_VERIFY_GREEDY_BATCH:
          if(!exec.GreedyMtpPredictions(
              std::span(b.greedy).first(state->chain_count-1),sampler,
              std::span(b.pending->chain.data()+1,b.pending->chain.size()-1),b.detail))
            return LIE_BACKEND_FAILED;
          break;
        case LIE_QWEN_VERIFY_GREEDY_ITEM: {
          const auto& prediction=b.greedy[state->keep-1];
          state->token=prediction.index;
          state->value=prediction.value;
          break;
        }
        case LIE_QWEN_VERIFY_SAMPLED_ITEM: {
          const auto vocab=b.owner->model_->VocabSize();
          const auto verified=lie_gufo::observed_mtp_verify(
              std::span<const float>(b.owner->verify_logits_)
                  .subspan((state->keep-1)*vocab,vocab),
              b.pending->proposals[state->keep-1],sampler);
          state->token=static_cast<std::int32_t>(verified.token);
          state->accepted=verified.accepted;
          break;
        }
        case LIE_QWEN_VERIFY_DETERMINISTIC_ITEM: {
          const auto is_stop=[&](std::int32_t token) {
            const bool stop=b.request->stop_at_eos &&
                b.owner->model_->IsStopToken(token);
            if(stop)lie_gufo::observe_terminal(b.owner,token);
            return stop;
          };
          const auto vocab=b.owner->model_->VocabSize();
          const auto decision=VerifyDraft(
              std::span<const float>(b.owner->verify_logits_)
                  .subspan((state->keep-1)*vocab,vocab),
              state->chain[state->keep],sampler,is_stop);
          state->decision=decision==DraftDecision::kAccept ?
              LIE_QWEN_VERIFY_ACCEPT : decision==DraftDecision::kStop ?
              LIE_QWEN_VERIFY_STOP : LIE_QWEN_VERIFY_REJECT;
          break;
        }
        case LIE_QWEN_VERIFY_CHECK_STOP:
          state->stop=b.request->stop_at_eos &&
              b.owner->model_->IsStopToken(state->token);
          if(state->stop)lie_gufo::observe_terminal(b.owner,state->token);
          break;
      }
    } catch (...) {
      b.exception=std::current_exception();
      return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
  };
  struct FinishBinding {
    Session* owner;
    DecodeResult* result;
    rocm::Executor* exec;
    rocm::Session* device;
    std::size_t vocab;
    bool gpu_verification;
    std::string* detail;
    std::exception_ptr exception;
  } finish_binding{this,result,&exec,session_.get(),vocab,gpu_verification,
                   error_msg,{}};
  static const lie_qwen_decode_finish_leaf finish_leaf =
      +[](void* context,lie_qwen_decode_finish_action action,
          const lie_qwen_decode_finish_state* state,lie_error*)->lie_status {
    auto& b=*static_cast<FinishBinding*>(context);
    try {
      switch(action) {
        case LIE_QWEN_FINISH_SET_STOP:
          b.result->stop=state->stop;
          break;
        case LIE_QWEN_FINISH_ROLLBACK:
          if(!b.exec->Rollback(*b.device,
                static_cast<std::uint32_t>(state->keep),b.detail,
                b.gpu_verification ? b.owner->logits_.data() : nullptr))
            return LIE_BACKEND_FAILED;
          break;
        case LIE_QWEN_FINISH_COPY_LOGITS:
          std::copy_n(b.owner->verify_logits_.data() +
                      (state->keep - 1) * b.vocab,b.vocab,
                      b.owner->logits_.begin());
          break;
        case LIE_QWEN_FINISH_REPLAY_CORRECTION:
          if(!b.exec->Forward(*b.device,
              std::span<const std::int32_t>(&state->correction,1),1,
              b.owner->logits_.data(),
              rocm::Executor::ForwardMode::kCorrection,b.detail))
            return LIE_BACKEND_FAILED;
          break;
      }
    } catch (...) {
      b.exception=std::current_exception();
      return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
  };
  lie_qwen_decode_finish_state state{};
  state.chain=chain.data();
  state.chain_count=chain.size();
  state.base=base;
  state.speculative=pending.state.speculative;
  state.sampled=sampled;
  state.gpu_greedy=gpu_greedy;
  state.gpu_verification=gpu_verification;
  state.eager_correction=pending.point_mass;
  state.lookup_start=pending.lookup_start;
  state.copied=pending.copied;
  lie_error error{};
  const auto status=lie_qwen_decode_finish(&lie_host_,&draft_length_,&state,
      verify_leaf,&verify_binding,finish_leaf,&finish_binding,
      commit_leaf,&binding,&error);
  if(verify_binding.exception)std::rethrow_exception(verify_binding.exception);
  if(finish_binding.exception)std::rethrow_exception(finish_binding.exception);
  if(binding.exception)std::rethrow_exception(binding.exception);
  if(status!=LIE_OK && error.message[0])AssignError(error_msg,error.message);
  if(state.commit_attempted)lie::session_storage::Check(status);
  if(status==LIE_OK && !state.speculative && draft_length_.ds4_cycle_enabled)
    exec.MtpRewind(*session_,base);
  if(status!=LIE_OK)return false;
  if(state.speculative && std::getenv("LIE_QWEN_MTP_TRACE_CYCLE") != nullptr) {
    std::fprintf(stderr,
                 "LIE_MTP_CYCLE base=%u width=%zu keep=%zu stop=%d chain=",
                 base, chain.size(), state.keep, state.stop ? 1 : 0);
    for(const auto token : chain) std::fprintf(stderr, "%d,", token);
    std::fprintf(stderr, " target=");
    if(!gpu_verification) {
      for(std::size_t row=0; row+1<chain.size(); ++row) {
        const auto begin=verify_logits_.begin()+row*vocab;
        const auto end=begin+vocab;
        const auto best=std::max_element(begin,end);
        std::fprintf(stderr, "%td,", best-begin);
      }
    }
    const auto best=std::max_element(logits_.begin(),logits_.end());
    std::fprintf(stderr, " next=%td position=%zu predictor=%u\n",
                 best-logits_.begin(),tokens_.size(),exec.MtpPosition(*session_));
  }
  // Lookup tests the greedy copy before paying for a neural head. Eager
  // frontier head projection would defeat that donor execution structure.
  if(!lie_host_.prompt_lookup && draft_length_.ds4_cycle_enabled && !result->stop &&
      result->tokens.size()<request.max_tokens &&
      tokens_.size()<ContextSize()) {
    std::int32_t parent=-1;
    float best=-std::numeric_limits<float>::infinity();
    for(std::size_t i=0;i<logits_.size();++i) {
      const float value=logits_[i];
      if(std::isfinite(value) && (parent<0 || value>best)) {
        best=value;
        parent=static_cast<std::int32_t>(i);
      }
    }
    if(parent<0) {
      AssignError(error_msg,"MTP frontier has no finite logit");
      return false;
    }
    if(!LieSyncDraftVocab(parent,error_msg))return false;
    const bool lie_head_was_projected = exec.MtpPosition(*session_) < tokens_.size();
    lie_qwen_mtp_vocab_pending_head_clear(lie_host_.mtp_vocab);
    if(!DraftCatchUp(parent,true,error_msg,nullptr))return false;
    const auto position=static_cast<std::uint32_t>(tokens_.size());
    if(exec.MtpPosition(*session_)!=position) {
      AssignError(error_msg,"pending MTP predictor position mismatch");
      return false;
    }
    lie_qwen_mtp_length_set_ds4_pending(&draft_length_,position,parent);
    if (lie_head_was_projected)
      lie_qwen_mtp_vocab_pending_head_mark(lie_host_.mtp_vocab, lie_draft_subset_);
  }
  return true;
}

bool Session::DecodeStep(std::size_t max_tokens,
                         RequestSampler& sampler, DecodeResult* result,
                         std::string* error_msg, bool stop_at_eos) {
  LieControl control{this,error_msg,{},{}};
  const DecodeRequest request{this,max_tokens,&sampler,result,stop_at_eos};
  PendingDecode pending;
  struct DecodeBinding {
    LieControl* control;
    const DecodeRequest* request;
    PendingDecode* pending;
  } binding{&control,&request,&pending};
  static const lie_qwen_session_decode_operations operations{
    +[](void* context,bool* has_work,lie_error*)->lie_status {
      auto& b=*static_cast<DecodeBinding*>(context);
      return b.control->Step([&] {
        if(!b.control->owner->PrepareDecode(*b.request,b.pending,
                                            b.control->detail))return false;
        *has_work=!b.pending->chain.empty();
        return true;
      });
    },
    +[](void* context,lie_error*)->lie_status {
      auto& b=*static_cast<DecodeBinding*>(context);
      return b.control->Step([&] {
        auto* owner=b.control->owner;
        float* logits=!b.pending->state.speculative ? owner->logits_.data()
            : b.pending->state.gpu_verification ? nullptr : owner->verify_logits_.data();
        const auto chain=std::span<const std::int32_t>(
            b.pending->chain.data(),b.pending->chain.size());
        if (b.pending->state.speculative) {
          if (Ds4MtpVector() && chain.size() >= 2 &&
              chain.size() <= (owner->lie_host_.prompt_lookup ? 8u : 3u) &&
              (!b.pending->state.sampled || Ds4MtpSampledVector()))
            return owner->model_->executor_->Forward(
                *owner->session_,chain,b.pending->chain.size(),logits,
                rocm::Executor::ForwardMode::kVerify,b.control->detail);
          return owner->model_->executor_->ForwardExactVerify(
              *owner->session_,chain,logits,b.control->detail);
        }
        return owner->model_->executor_->Forward(
            *owner->session_,chain,b.pending->chain.size(),logits,
            rocm::Executor::ForwardMode::kDecode,b.control->detail);
      });
    },
    +[](void* context,lie_error*)->lie_status {
      auto& b=*static_cast<DecodeBinding*>(context);
      return b.control->Step([&] {
        return b.control->owner->FinishDecode(*b.request,*b.pending,
                                                b.control->detail);
      });
    }
  };
  lie_error error{};
  const auto status=lie_qwen_session_decode(&lie_host_,&operations,&binding,&error);
  return control.Finish(status,error);
}

template<class Request>
bool Session::RunIsolatedBatch(std::span<const Request> requests,
                               std::string* error_msg) {
  if (requests.empty() || requests.size() > 8) {
    AssignError(error_msg, "batch must contain 1..8 sessions");
    return false;
  }
  std::array<BatchOutcome, 8> outcomes{};
  std::array<std::uint64_t, 8> epochs{};
  std::array<RequestSampler::DrawState, 8> draws{};
  std::array<lie_qwen_prompt_lookup_state, 8> lookup_states{};
  std::array<lie_qwen_batch_peer, 8> peers{};
  std::vector<Request> active;
  active.reserve(requests.size());
  for (std::size_t i = 0; i < requests.size(); ++i) {
    peers[i].session = requests[i].session;
    if constexpr (std::is_same_v<Request, DecodeRequest>) {
      peers[i].sampler = requests[i].sampler;
      peers[i].result = requests[i].result;
    }
  }
  struct CollectContext {
    std::span<const Request> requests;
    std::array<BatchOutcome, 8>& outcomes;
    std::array<std::uint64_t, 8>& epochs;
    std::array<RequestSampler::DrawState, 8>& draws;
    std::array<lie_qwen_prompt_lookup_state, 8>& lookup_states;
    std::vector<Request>& active;
    std::exception_ptr exception;
  } collect_context{requests, outcomes, epochs, draws, lookup_states, active, {}};
  const lie_qwen_batch_collect_operations collect_ops{
    +[](void* opaque, std::size_t i, lie_qwen_batch_peer* peer) -> bool {
      auto& c = *static_cast<CollectContext*>(opaque);
      try {
        const auto& r = c.requests[i];
        if (r.session) c.epochs[i] = r.session->session_->MutationEpoch();
        peer->model = r.session ? r.session->model_ : nullptr;
        peer->host_valid = r.session && r.session->lie_host_.valid;
        if constexpr (std::is_same_v<Request, DecodeRequest>) {
          peer->token_eligible = r.session && r.max_tokens > 0 &&
                                  !r.session->tokens_.empty();
        } else {
          peer->token_eligible = r.session && r.token >= 0 &&
              static_cast<std::uint32_t>(r.token) < r.session->model_->VocabSize() &&
              r.session->Position() < r.session->ContextSize();
        }
        return true;
      } catch (...) { c.exception = std::current_exception(); return false; }
    },
    +[](void* opaque, std::size_t i) -> bool {
      auto& c = *static_cast<CollectContext*>(opaque);
      try {
        c.outcomes[i].error = "invalid or non-independent batch request";
        return true;
      } catch (...) { c.exception = std::current_exception(); return false; }
    },
    +[](void* opaque, std::size_t i, bool* accepted) -> bool {
      auto& c = *static_cast<CollectContext*>(opaque);
      try {
        *accepted = c.requests[i].session->session_->CheckCancellation(
            &c.outcomes[i].error);
        return true;
      } catch (...) { c.exception = std::current_exception(); return false; }
    },
    +[](void* opaque, std::size_t i) -> bool {
      auto& c = *static_cast<CollectContext*>(opaque);
      try {
        const auto& r = c.requests[i];
        if constexpr (std::is_same_v<Request, DecodeRequest>) {
          c.draws[i] = r.sampler->SaveDrawState();
          if(r.session->lie_host_.prompt_lookup)
            lie::session_storage::Check(lie_qwen_prompt_lookup_save(
                r.session->lie_host_.prompt_lookup,&c.lookup_states[i],nullptr));
        }
        auto copy = r;
        copy.outcome = &c.outcomes[i];
        c.active.push_back(copy);
        return true;
      } catch (...) { c.exception = std::current_exception(); return false; }
    }
  };
  constexpr auto kind = std::is_same_v<Request, DecodeRequest>
                            ? LIE_QWEN_BATCH_DECODE : LIE_QWEN_BATCH_EVALUATE;
  std::size_t selected = 0;
  if (!lie_qwen_batch_collect(peers.data(), requests.size(), kind,
                              &collect_ops, &collect_context, &selected)) {
    if (collect_context.exception) std::rethrow_exception(collect_context.exception);
    AssignError(error_msg, "invalid Qwen batch collection binding");
    return false;
  }
  std::string shared_error;
  try {
    if (!active.empty()) {
      if constexpr (std::is_same_v<Request, DecodeRequest>)
        (void)DecodeBatchImpl(active, &shared_error);
      else
        (void)EvaluateBatchImpl(active, &shared_error);
    }
  } catch (const std::exception& exception) {
    shared_error = exception.what();
  }
  struct FinalizeContext {
    std::span<const Request> requests;
    std::array<BatchOutcome, 8>& outcomes;
    std::array<std::uint64_t, 8>& epochs;
    std::array<RequestSampler::DrawState, 8>& draws;
    std::array<lie_qwen_prompt_lookup_state, 8>& lookup_states;
    std::string& shared_error;
    std::string* error_msg;
    bool first_failure = true;
    std::exception_ptr exception;
  } context{requests, outcomes, epochs, draws, lookup_states, shared_error, error_msg};
  const lie_qwen_batch_final_operations final_ops{
    +[](void* opaque, std::size_t i, lie_qwen_batch_state* state) -> bool {
      auto& c = *static_cast<FinalizeContext*>(opaque);
      try {
        const auto& request = c.requests[i];
        const auto& outcome = c.outcomes[i];
        state->host = request.session ? &request.session->lie_host_ : nullptr;
        state->completed = outcome.completed;
        state->has_error = !outcome.error.empty();
        state->cancelled = !state->completed && !state->has_error &&
                           request.session && request.session->session_->Cancelled();
        state->same_mutation_epoch = request.session &&
            request.session->session_->MutationEpoch() == c.epochs[i];
        return true;
      } catch (...) {
        c.exception = std::current_exception();
        return false;
      }
    },
    +[](void* opaque, std::size_t i) -> bool {
      auto& c = *static_cast<FinalizeContext*>(opaque);
      const auto& request = c.requests[i];
      auto& outcome = c.outcomes[i];
      try {
        if constexpr (std::is_same_v<Request, DecodeRequest>) {
          request.sampler->RestoreDrawState(c.draws[i]);
          if(request.session->lie_host_.prompt_lookup)
            lie::session_storage::Check(lie_qwen_prompt_lookup_restore(
                request.session->lie_host_.prompt_lookup,c.lookup_states[i],
                static_cast<std::uint32_t>(request.session->tokens_.size()),nullptr));
          outcome.completed = request.session->DecodeStep(
              request.max_tokens, *request.sampler, request.result,
              &outcome.error, request.stop_at_eos);
        } else {
          outcome.completed = request.session->Evaluate(request.token,
                                                        &outcome.error);
        }
        return true;
      } catch (const std::exception& exception) {
        outcome.error = exception.what();
        return true;
      } catch (...) {
        c.exception = std::current_exception();
        return false;
      }
    },
    +[](void* opaque, std::size_t i,
        lie_qwen_batch_error_kind kind) -> bool {
      auto& c = *static_cast<FinalizeContext*>(opaque);
      try {
        auto& error = c.outcomes[i].error;
        if (kind == LIE_QWEN_BATCH_ERROR_CANCELLED)
          error = "generation cancelled";
        else if (kind == LIE_QWEN_BATCH_ERROR_EXECUTION)
          error = c.shared_error.empty() ? "batch execution failed"
                                         : c.shared_error;
        else
          error = "batch request failed";
        return true;
      } catch (...) {
        c.exception = std::current_exception();
        return false;
      }
    },
    +[](void* opaque, std::size_t i, bool completed) -> bool {
      auto& c = *static_cast<FinalizeContext*>(opaque);
      try {
        auto& outcome = c.outcomes[i];
        if (!completed && c.first_failure) {
          AssignError(c.error_msg, outcome.error);
          c.first_failure = false;
        }
        if (c.requests[i].outcome)
          *c.requests[i].outcome = std::move(outcome);
        return true;
      } catch (...) {
        c.exception = std::current_exception();
        return false;
      }
    }
  };
  bool success = false;
  if (!lie_qwen_batch_finalize(requests.size(), &final_ops, &context, &success)) {
    if (context.exception) std::rethrow_exception(context.exception);
    AssignError(error_msg, "invalid Qwen batch finalization binding");
    return false;
  }
  return success;
}

bool Session::DecodeBatch(std::span<const DecodeRequest> requests,
                          std::string* error_msg) {
  return RunIsolatedBatch(requests, error_msg);
}

bool Session::EvaluateBatch(std::span<const AdvanceRequest> requests,
                            std::string* error_msg) {
  return RunIsolatedBatch(requests, error_msg);
}

template<class Request>
bool Session::CompleteBatchRows(std::span<const Request> requests,
    std::span<const PendingDecode> pending,
    std::span<const std::uint32_t> offsets, rocm::Executor& exec,
    std::string* error_msg) {
  constexpr bool decode = std::is_same_v<Request, DecodeRequest>;
  std::array<lie_qwen_batch_completion_row, 8> rows{};
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if constexpr (decode)
      rows[i] = {pending[i].chain.size(), offsets[i]};
    else
      rows[i] = {1, static_cast<std::uint32_t>(i)};
  }
  struct CompletionContext {
    std::span<const Request> requests;
    std::span<const PendingDecode> pending;
    rocm::Executor& exec;
    std::exception_ptr exception;
  } context{requests, pending, exec, {}};
  const lie_qwen_batch_completion_operations ops{
      +[](void* opaque, std::size_t i, bool* value) -> bool {
        auto& c = *static_cast<CompletionContext*>(opaque);
        *value = !c.requests[i].outcome->error.empty();
        return true;
      },
      +[](void* opaque, std::size_t i, bool* value) -> bool {
        auto& c = *static_cast<CompletionContext*>(opaque);
        *value = c.requests[i].session->session_->Cancelled();
        return true;
      },
      +[](void* opaque, std::size_t i) -> bool {
        auto& c = *static_cast<CompletionContext*>(opaque);
        try {
          c.requests[i].outcome->error = "generation cancelled";
          return true;
        } catch (...) {
          c.exception = std::current_exception();
          return false;
        }
      },
      +[](void* opaque, std::size_t i, std::uint32_t offset,
          bool* selected) -> bool {
        auto& c = *static_cast<CompletionContext*>(opaque);
        auto& request = c.requests[i];
        auto& session = *request.session;
        try {
          if constexpr (decode) {
            const auto& p = c.pending[i];
            float* logits = !p.state.speculative       ? session.logits_.data()
                            : p.state.gpu_verification ? nullptr
                                                 : session.verify_logits_.data();
            *selected = c.exec.SelectBatchLogits(offset, p.chain.size(), logits,
                                                  &request.outcome->error);
          } else {
            *selected = c.exec.SelectBatchLogits(offset, 1,
                session.logits_.data(), &request.outcome->error);
          }
          return true;
        } catch (const std::exception& exception) {
          try {
            request.outcome->error = exception.what();
            *selected = false;
            return true;
          } catch (...) {
            c.exception = std::current_exception();
            return false;
          }
        } catch (...) {
          c.exception = std::current_exception();
          return false;
        }
      },
      +[](void* opaque, std::size_t i, bool* finished) -> bool {
        auto& c = *static_cast<CompletionContext*>(opaque);
        auto& request = c.requests[i];
        auto& session = *request.session;
        try {
          if constexpr (decode) {
            *finished = session.FinishDecode(request, c.pending[i],
                                             &request.outcome->error);
          } else {
            lie::session_storage::Check(lie_qwen_batch_evaluate_publish(
                &session.lie_host_, request.token, nullptr));
            lie_qwen_mtp_length_invalidate_ds4_draft(&session.draft_length_);
            *finished = true;
          }
          return true;
        } catch (const std::exception& exception) {
          try {
            request.outcome->error = exception.what();
            *finished = false;
            return true;
          } catch (...) {
            c.exception = std::current_exception();
            return false;
          }
        } catch (...) {
          c.exception = std::current_exception();
          return false;
        }
      },
      +[](void* opaque, std::size_t i, bool completed) -> bool {
        auto& c = *static_cast<CompletionContext*>(opaque);
        c.requests[i].outcome->completed = completed;
        return true;
      }};
  const auto kind = decode ? LIE_QWEN_BATCH_DECODE : LIE_QWEN_BATCH_EVALUATE;
  if (!lie_qwen_batch_complete(kind, rows.data(), requests.size(),
                               &ops, &context)) {
    if (context.exception) std::rethrow_exception(context.exception);
    AssignError(error_msg, "invalid Qwen batch completion binding");
    return false;
  }
  return true;
}

bool Session::DecodeBatchImpl(std::span<const DecodeRequest> requests,
                              std::string* error_msg) {
  if (requests.size() == 1 || std::ranges::any_of(
          requests, [](const auto& r) { return r.session->MtpEnabled(); })) {
    bool all_completed = true;
    for (const auto& r : requests) {
      r.outcome->completed = r.session->DecodeStep(
          r.max_tokens, *r.sampler, r.result, &r.outcome->error, r.stop_at_eos);
      all_completed = r.outcome->completed && all_completed;
    }
    return all_completed;
  }
  // Keep each speculative session's target and predictor rollback independent.
  // The multi-session vector verifier has not passed the Q2 numerical gate;
  // the C owner still batches admission/publication and this path serializes
  // only provider numerical calls until that gate passes.
  if (std::ranges::any_of(requests, [](const auto& r) {
        return r.session->MtpEnabled();
      })) {
    bool success = true;
    for (const auto& r : requests) {
      auto& outcome = *r.outcome;
      try {
        outcome.completed = r.session->DecodeStep(
            r.max_tokens, *r.sampler, r.result, &outcome.error, r.stop_at_eos);
      } catch (const std::exception& exception) {
        outcome.error = exception.what();
        outcome.completed = false;
      }
      if (!outcome.completed) {
        success = false;
        if (error_msg && error_msg->empty())
          AssignError(error_msg, outcome.error.empty()
                                     ? "batch request failed" : outcome.error);
      }
    }
    return success;
  }
  auto& exec = *requests.front().session->model_->executor_;
  std::optional<std::uint32_t> batch_drafts;
  std::uint32_t batch_context = 0;
  auto& policy = requests.front().session->model_->batch_policy_;
  if (std::ranges::all_of(
          requests, [](const auto& r) { return r.session->MtpEnabled(); }) &&
      std::ranges::none_of(requests, [](const auto& request) {
        return request.sampler->config().uses_random_sampling();
      })) {
    std::array<lie_qwen_mtp_batch_row, 8> rows{};
    for (std::size_t i = 0; i < requests.size(); ++i) {
      const auto& r = requests[i];
      const auto cap = std::min<std::size_t>(
          r.max_tokens, r.session->ContextSize() - r.session->Position());
      rows[i] = {&r.session->draft_length_,
                 static_cast<std::uint32_t>(
                     std::min<std::size_t>(cap, exec.max_speculative())) -
                     (cap != 0),
                 r.session->draft_length_.state.probe_depth};
      batch_context = std::max(batch_context, r.session->Position());
    }
    batch_drafts = lie_qwen_mtp_batch_choose(
        &policy, rows.data(), requests.size(), batch_context,
        +[](const void* acceptance, std::uint32_t width) noexcept -> float {
          return lie_qwen_mtp_length_expected(
              static_cast<const lie_qwen_mtp_length*>(acceptance),width);
        });
  }
  const auto cycle_start = std::chrono::steady_clock::now();
  std::vector<PendingDecode> pending(requests.size());
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    try {
      if (!r.session->PrepareDecode(r, &pending[i], &r.outcome->error, true,
                                    batch_drafts))
        pending[i] = {};
    } catch (const std::exception& exception) {
      r.outcome->error = exception.what();
      pending[i] = {};
    }
  }
  std::vector<AdvanceRequest> catchup;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (!pending[i].chain.empty())
      catchup.push_back({requests[i].session, pending[i].chain[0]});
  }
  if (!DraftCatchUpBatch(catchup, error_msg))
    return false;
  // C17 owns the round order and rechecks cancellation after each head pass.
  // The provider supplies only proposal sampling and numerical HIP leaves.
  struct RoundContext {
    std::span<const DecodeRequest> requests;
    std::vector<PendingDecode>& pending;
    rocm::Executor& exec;
    std::string* error_msg;
    std::exception_ptr exception;
  } round{requests, pending, exec, error_msg, {}};
  const lie_qwen_mtp_round_operations round_ops{
      +[](void* opaque, std::size_t i, bool* ready) -> bool {
        auto& c = *static_cast<RoundContext*>(opaque);
        try {
          const auto& p = c.pending[i];
          *ready = !c.requests[i].session->session_->Cancelled() &&
                   lie_qwen_pending_more(&p.state, p.chain.size());
          return true;
        } catch (...) {
          c.exception = std::current_exception();
          return false;
        }
      },
      +[](void* opaque, const std::size_t* rows, std::size_t count) -> bool {
        auto& c = *static_cast<RoundContext*>(opaque);
        try {
          std::vector<rocm::Executor::MtpHeadItem> heads;
          heads.reserve(count);
          for (std::size_t j = 0; j < count; ++j) {
            const auto i = rows[j];
            auto& p = c.pending[i];
            heads.push_back({c.requests[i].session->session_.get(),
                             {.draft_subset = c.requests[i].session->lie_draft_subset_,
                              .token = p.state.sampled ? nullptr : &p.state.draft,
                              .candidates = p.state.sampled ? &p.candidates : nullptr}});
          }
          return c.exec.MtpHeads(heads, c.error_msg);
        } catch (...) {
          c.exception = std::current_exception();
          return false;
        }
      },
      +[](void* opaque, std::size_t i, bool* needs_body) -> bool {
        auto& c = *static_cast<RoundContext*>(opaque);
        try {
          auto& p = c.pending[i];
          AppendDraft(p);
          *needs_body = lie_qwen_pending_more(&p.state, p.chain.size());
          return true;
        } catch (...) {
          c.exception = std::current_exception();
          return false;
        }
      },
      +[](void* opaque, const std::size_t* rows, std::size_t count) -> bool {
        auto& c = *static_cast<RoundContext*>(opaque);
        try {
          std::vector<rocm::Executor::MtpBatchItem> bodies;
          bodies.reserve(count);
          for (std::size_t j = 0; j < count; ++j) {
            const auto i = rows[j];
            auto& p = c.pending[i];
            bodies.push_back({c.requests[i].session->session_.get(),
                              std::span<const std::int32_t>(&p.state.draft, 1), -1});
          }
          return c.exec.MtpForwardBatch(bodies, c.error_msg);
        } catch (...) {
          c.exception = std::current_exception();
          return false;
        }
      }};
  if (!lie_qwen_mtp_run_rounds(requests.size(), &round_ops, &round)) {
    if (round.exception) std::rethrow_exception(round.exception);
    return false;
  }
  std::array<lie_qwen_batch_forward_row, 8> rows{};
  std::array<lie_qwen_batch_forward_position, 8> positions{};
  for (std::size_t i = 0; i < requests.size(); ++i) {
    rows[i] = {!requests[i].session->session_->Cancelled(),
               pending[i].chain.size()};
  }
  std::uint32_t total_rows = 0;
  std::size_t included_count = 0;
  if (!lie_qwen_batch_forward_plan(rows.data(), requests.size(),
                                   positions.data(), &total_rows,
                                   &included_count)) {
    AssignError(error_msg, "invalid Qwen batch forward plan");
    return false;
  }
  std::vector<rocm::Executor::BatchItem> items;
  items.reserve(included_count);
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (positions[i].included) {
      items.push_back({requests[i].session->session_.get(),
          std::span<const std::int32_t>(pending[i].chain.data(),
                                        pending[i].chain.size()),
          pending[i].state.speculative});
    }
  }
  if (!items.empty() && !exec.ForwardBatch(items, error_msg))
    return false;
  std::array<std::uint32_t, 8> offsets{};
  for (std::size_t i = 0; i < requests.size(); ++i)
    offsets[i] = positions[i].offset;
  if (!CompleteBatchRows<DecodeRequest>(requests, pending, offsets, exec,
                                        error_msg)) return false;
  if (batch_drafts && items.size() == requests.size() &&
      std::ranges::all_of(requests,
                          [](const auto& r) { return r.outcome->completed; })) {
    const auto ms = std::chrono::duration<float, std::milli>(
                        std::chrono::steady_clock::now() - cycle_start)
                        .count();
    lie_qwen_mtp_batch_observe(&policy, requests.size(), batch_context,
                               *batch_drafts, ms);
  }
  return true;
}

bool Session::EvaluateBatchImpl(std::span<const AdvanceRequest> requests,
                                std::string* error_msg) {
  if (requests.size() == 1) {
    const auto& r = requests.front();
    r.outcome->completed = r.session->Evaluate(r.token, &r.outcome->error);
    return r.outcome->completed;
  }
  auto& exec = *requests.front().session->model_->executor_;
  if (!DraftCatchUpBatch(requests, error_msg))
    return false;
  std::vector<rocm::Executor::BatchItem> items;
  for (const auto& r : requests) {
    items.push_back({r.session->session_.get(), {&r.token, 1}, false});
  }
  if (!exec.ForwardBatch(items, error_msg)) {
    return false;
  }
  if (!CompleteBatchRows<AdvanceRequest>(requests, {}, {}, exec,
                                         error_msg)) return false;
  return true;
}

}  // namespace gufo::models::qwen38_flash_next
