#include "src/models/qwen38_flash_next/kernels/rocm/executor.hpp"
#include "lie/qwen_attention.h"
#include "lie/qwen_iq2_commit.h"
#include "lie/qwen_indexer_pair.h"
#include "lie/qwen_token_ops.h"
#include "lie/hip_gpu_selection.h"
#include "lie/hip_qwen_vector.h"
#include "lie/hip_qwen_attention_tagged_model.h"
#include "lie/hip_qwen_q8_planar.h"
#include "lie/qwen_mtp_vocab.h"
#include "lie/qwen_hc.h"
#include "lie/hip_qwen_hc_pair.h"
#include "lie/hip_qwen_hc.h"
#include "lie/hip_qwen_f16_projection.h"
#include "lie/qwen_moe_vector.h"
#include "lie/hip_gpu_resources.hpp"
#if LIE_QWEN_HC_UP_PANEL_MODEL_ENABLED
#include "qualification/hc-up-panel-probe.h"
#endif
#include "gufo_matrix_observer.hpp"
#include "gufo_activation_observer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

// Routing maps and limits are owned by the C17 executor contract.
#include "qfn_mmq.h"
#if LIE_DIRECTIONAL_STEERING
#include "hip/steering.hpp"
#endif
#include "src/core/hip/snapshot_transfer.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace gufo::models::qwen38_flash_next::rocm {
namespace {

using core::GgmlType;

// The embedded predictor starts at decode; prompt prefill updates the target.
// This helper is only called for a session whose --mtp admission succeeded.

// Automatic for qualified Q8 proposal heads; 0 is an internal diagnostic control.
bool LieDraftSubsetEnabled() {
  const char* value = std::getenv("LIE_QWEN_MTP_DRAFT_SUBSET");
  return !value || std::strcmp(value, "1") == 0;
}
lie_qwen_mtp_vocab_device LieDraftTablePlan(const DeviceTensor& head) {
  lie_qwen_mtp_vocab_device plan{};
  if (LieDraftSubsetEnabled() && head.rows > LIE_QWEN_MTP_DRAFT_PREFIX)
    (void)lie_qwen_mtp_vocab_device_plan(static_cast<std::uint32_t>(head.type),
        head.cols, LIE_QWEN_MTP_DRAFT_TABLE, &plan);
  return plan;
}

void AssignError(std::string* error_msg, const std::string& message) {
  if (error_msg != nullptr) {
    *error_msg = message;
  }
}

bool Check(hipError_t err, const char* what, std::string* error_msg) {
  if (err == hipSuccess) {
    return true;
  }
  AssignError(error_msg, std::string(what) + ": " + hipGetErrorString(err));
  return false;
}

using ::lie::hip_resources::Alloc;

WeightType SmallType(GgmlType type) {
  switch (type) {
    case GgmlType::kBF16:
      return WeightType::kBF16;
    case GgmlType::kF16:
      return WeightType::kF16;
    case GgmlType::kQ8_0:
      return WeightType::kQ8_0;
    case GgmlType::kF32:
      return WeightType::kF32;
    default:
      throw std::logic_error("unsupported Flash-Next matrix format");
  }
}

// The tier's tiled kernels compute whole column tiles; below this width the
// matrix-vector kernels read each weight once per row and win outright.
constexpr std::uint32_t kVecBatch = LIE_QWEN_VEC_BATCH;
// Keep prompt arithmetic independent of chunk width. A scoped, per-thread
// policy also lets the output head retain its existing logits-row arithmetic.
thread_local bool prefill_phase = false;
struct PrefillPhase {
  bool previous;
  explicit PrefillPhase(bool enabled) : previous(prefill_phase) {
    prefill_phase = enabled;
  }
  ~PrefillPhase() { prefill_phase = previous; }
};
bool IndexerFloatCarryEnabled() {
#if defined(LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC) && LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC
  static const bool enabled=[] {
    const char* value=std::getenv("LIE_DIAG_INDEXER_FLOAT_CARRY");
    return value && std::strcmp(value,"1")==0;
  }();
  return enabled;
#elif defined(LIE_QWEN_INDEXER_FLOAT_CARRY_ENABLED) && LIE_QWEN_INDEXER_FLOAT_CARRY_ENABLED
  return true;
#else
  return false;
#endif
}
bool Iq2DirectCommitEnabled() {
#if defined(LIE_QWEN_IQ2_COMMIT_ENABLED) && LIE_QWEN_IQ2_COMMIT_ENABLED
  constexpr bool qualified_default=true;
#else
  constexpr bool qualified_default=false;
#endif
#if (defined(LIE_QWEN_IQ2_COMMIT_ENABLED) && LIE_QWEN_IQ2_COMMIT_ENABLED) || (defined(LIE_QWEN_IQ2_COMMIT_DIAGNOSTIC) && LIE_QWEN_IQ2_COMMIT_DIAGNOSTIC)
  static const bool enabled=lie_qwen_iq2_commit_enabled(qualified_default,
      std::getenv("LIE_DIAG_IQ2_DIRECT_COMMIT"));
  return enabled;
#else
  return false;
#endif
}
bool Iq2DirectCommitContextAllowed(std::uint32_t prefix, std::uint32_t rows,
                                   std::uint32_t capacity) {
#if defined(LIE_QWEN_IQ2_COMMIT_CONTEXT_DIAGNOSTIC) && LIE_QWEN_IQ2_COMMIT_CONTEXT_DIAGNOSTIC
  // Private independent interval qualification, not an admitted default.
  constexpr lie_qwen_iq2_commit_context_scope scope{65536,262144};
  return lie_qwen_iq2_commit_context_allowed(&scope,prefix,rows,capacity);
#elif defined(LIE_QWEN_IQ2_COMMIT_ENABLED) && LIE_QWEN_IQ2_COMMIT_ENABLED
  // Complete measured envelope; no fitted early/long-context threshold.
  constexpr lie_qwen_iq2_commit_context_scope scope{2048,262144};
  return lie_qwen_iq2_commit_context_allowed(&scope,prefix,rows,capacity);
#else
  (void)prefix; (void)rows; (void)capacity;
  return true;
#endif
}
bool Iq2FeatureWideEnabled() {
#if defined(LIE_QWEN_IQ2_FEATURE_WIDE_ENABLED) && LIE_QWEN_IQ2_FEATURE_WIDE_ENABLED
  constexpr bool qualified_default=true;
#else
  constexpr bool qualified_default=false;
#endif
#if (defined(LIE_QWEN_IQ2_FEATURE_WIDE_ENABLED) && LIE_QWEN_IQ2_FEATURE_WIDE_ENABLED) || (defined(LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC) && LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC)
  static const bool enabled=lie_qwen_iq2_commit_enabled(qualified_default,
      std::getenv("LIE_DIAG_IQ2_FEATURE_WIDE"));
  return enabled;
#else
  return false;
#endif
}
bool Iq2FeatureWideScopeAllowed(const lie_qwen_iq2_prefill_scope* scope) {
#if defined(LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC) && LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC
  return lie_qwen_iq2_feature_wide_scope_allowed(scope,true);
#else
  return lie_qwen_iq2_feature_wide_normal_scope_allowed(scope);
#endif
}
bool MatrixRows(std::uint32_t rows) {
  return lie_qwen_matrix_rows(prefill_phase, rows);
}
bool ExpertMatrixRows(std::uint32_t rows) {
  return lie_qwen_expert_matrix_rows(prefill_phase, rows);
}

// Short greedy verification retains causal row snapshots and AR leaf arithmetic.
bool MtpVectorExactPair() { return true; }

// Diagnostic only: fingerprint the two target rows at an exact position.
// This emits no model weights or activation values and is inactive by default.
bool HcQ8NormViewEnabled() {
#if defined(LIE_QWEN_HC_Q8_NORM_VIEW_ENABLED)
  constexpr bool qualified_target=LIE_QWEN_HC_Q8_NORM_VIEW_ENABLED!=0;
#else
  constexpr bool qualified_target=false;
#endif
#if defined(LIE_QWEN_HC_Q8_NORM_VIEW_DIAGNOSTIC) && LIE_QWEN_HC_Q8_NORM_VIEW_DIAGNOSTIC
  static const bool enabled=lie_qwen_hqv_enabled(qualified_target,
      std::getenv("LIE_DIAG_HC_Q8_NORM_VIEW"));
  return enabled;
#else
  return lie_qwen_hqv_enabled(qualified_target,nullptr);
#endif
}

std::uint32_t MtpTracePosition() {
  const char* value = std::getenv("LIE_QWEN_MTP_TRACE_POS");
  if (value == nullptr || *value == '\0') return UINT32_MAX;
  char* end = nullptr;
  const unsigned long parsed = std::strtoul(value, &end, 10);
  return end != value && *end == '\0' && parsed < UINT32_MAX
      ? static_cast<std::uint32_t>(parsed) : UINT32_MAX;
}

bool TraceMtpStage(const Config& config, const float* values,
                   std::uint32_t tokens, std::uint32_t start,
                   std::uint32_t layer, bool ffn, hipStream_t stream,
                   std::string* error_msg, std::size_t row_override = 0) {
  const auto position = MtpTracePosition();
  if (position == UINT32_MAX || position < start || position >= start + tokens)
    return true;
  const std::size_t row = row_override != 0 ? row_override :
      static_cast<std::size_t>(config.hidden_size) *
      (ffn ? config.hc_count : 1U);
  std::vector<float> host(row);
  if (!Check(hipMemcpyAsync(host.data(), values +
            static_cast<std::size_t>(position - start) * row,
            row * sizeof(float), hipMemcpyDeviceToHost, stream),
            "MTP stage trace", error_msg) ||
      !Check(hipStreamSynchronize(stream), "MTP stage trace drain", error_msg))
    return false;
  std::uint64_t hash = 14695981039346656037ULL;
  for (const auto value : host) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    for (unsigned byte = 0; byte < 4; ++byte) {
      hash ^= (bits >> (8 * byte)) & 255U;
      hash *= 1099511628211ULL;
    }
  }
  std::fprintf(stderr, "LIE_MTP_STAGE pos=%u layer=%u phase=%s rows=%u hash=%016llx\n",
               position, layer, ffn ? "ffn" : "attention", tokens,
               static_cast<unsigned long long>(hash));
  return true;
}

bool LieObserveActivation(const Config& config, const float* values,
                          std::uint32_t tokens, std::uint32_t start,
                          std::uint32_t layer, bool ffn, hipStream_t stream,
                          std::string* error_msg) {
  auto* observer = lie_gufo::activation_observer;
  if (!prefill_phase || observer == nullptr)
    return true;
  const auto component = ffn ? LIE_ACTIVATION_FFN : LIE_ACTIVATION_ATTENTION;
  const auto branches = ffn ? config.hc_count : 1U;
  float* destination = observer->destination(start, tokens, layer, component,
                                             config.hidden_size, branches);
  if (destination == nullptr)
    return true;
  const std::size_t count = static_cast<std::size_t>(config.hidden_size) * branches;
  const std::size_t offset = static_cast<std::size_t>(tokens - 1) * count;
  if (!Check(hipMemcpyAsync(destination, values + offset, count * sizeof(float),
                            hipMemcpyDeviceToHost, stream),
             "activation observation row copy", error_msg) ||
      !Check(hipStreamSynchronize(stream), "activation observation completion", error_msg))
    return false;
  observer->emit(layer, component, branches);
  return true;
}

/// Key-tile splits per row of a narrow attention batch (decode at depth).
constexpr std::uint32_t kAttnSplits = 8;
/// Wide dense Q8_0 projections take the F16 WMMA GEMM (F16 activation
/// rows, weights dequantized as they are staged, no per-block scaling) when
/// its 256-row tiles fill the device and the K sweep is short enough that
/// the F16 rows stay cache-resident: measured per shape at 2048 tokens
/// (W8A8 -> F16 ms): 16384x2560 5.7 -> 4.6, 13312x2560 4.3 -> 3.9,
/// 10240x320 1.02 -> 0.79, 2560x2560 0.81 -> 0.74, 2560x640 0.24 -> 0.21;
/// against 2560x6144 1.8 -> 2.1+, 640x2560 0.19 -> 0.23 and 320x10240
/// 0.40 -> 1.3, which keep the int8 route.
// Dense row/shape policy is owned by lie_qwen_dense_route_make (C17).

/// Token rows per routed F16 expert GEMM tile: the narrow tile for batches
/// whose buckets pad to one or two 16-row tiles, the wide one when the
/// mean bucket fills most of it (the weight dequantization is per tile).
// Routed row selection is owned by lie_qwen_route_prepare (C17).



/// Upper bound on launched routed tiles: every 16-padded bucket contributes
/// at most one partial tile beyond its rows.
std::size_t RoutedTileCapacity(std::size_t slots, const Config& c) {
  return lie_qwen_route_capacity(slots, c.num_experts);
}

std::uint32_t IndexerCapacity(const Config& c, std::uint32_t batch,
                              std::uint32_t context) {
  // LIE DS4 payload capture retains every raw index row. SessionBytes uses
  // this same function, so admission includes the complete device allocation.
  (void)c; (void)batch;
  return static_cast<std::uint32_t>(std::bit_ceil(context));
}

lie_gpu_graph_info GraphInfo(lie_gpu_graphs *graphs) {
  lie_gpu_graph_info info{};lie_error error{};
  if(lie_gpu_graphs_inspect(graphs,&info,&error)!=LIE_OK || info.failed || info.closing)
    throw std::runtime_error(error.message[0]?error.message:"GPU graph owner is unavailable");
  return info;
}
bool GraphPristine(lie_gpu_graphs *graphs) {
  const auto info=GraphInfo(graphs);return !info.warmed && !info.executables;
}
bool GraphPresent(lie_gpu_graphs *graphs,std::uint64_t key) {
  bool present=false;lie_error error{};
  if(lie_gpu_graphs_contains(graphs,key,&present,&error)!=LIE_OK)
    throw std::runtime_error(error.message);
  return present;
}
bool InvalidateGraphs(lie_gpu_graphs *graphs,lie_gpu_graph_key_filter filter,
                      void *context,bool clear_warm,bool drain,std::string *error) {
  if(!graphs)return true;
  lie_error detail{};
  if(lie_gpu_graphs_invalidate(graphs,filter,context,clear_warm,drain,&detail)==LIE_OK)return true;
  AssignError(error,detail.message);return false;
}

}  // namespace

bool Session::LieCloseGraphs(std::string *error) {
  if(!graphs_)return true;
  lie_error detail{};
  if(lie_gpu_graphs_close(&graphs_,&detail)==LIE_OK)return true;
  AssignError(error,detail.message);return false;
}

bool Session::LieCloseResources(std::string* error) {
  if(!LieCloseGraphs(error))return false;
  if(!vision_input_.LieCloseStorage(error))return false;
  return lie::hip_resources::Close(&resources_,error);
}

Session::~Session() {
  std::string error;
  if(!LieCloseResources(&error)) {
    // Transitional destructor only; final C17 root will retain and retry.
    fprintf(stderr,"%s\n",error.c_str());abort();
  }
}

void Session::RestoreVisionLayout(
    std::span<const qwen::vision::ImageGrid> layout, hipStream_t stream) {
  qwen::vision::PromptRopeView{layout}.Validate(max_context_);
  const auto* previous = vision_input_.rope();
  vision_input_.RestoreLayout(layout, stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
  if (previous != vision_input_.rope()) {
    std::string error;
    // DeviceInput completed its original stream drain before publishing the
    // new descriptor. Retain failed handles and refuse the changed session.
    if(!InvalidateGraphs(graphs_,nullptr,nullptr,true,false,&error))
      throw std::runtime_error(error);
  }
}

void Session::ConfigureVision(
    std::shared_ptr<const qwen::vision::Prompt> prompt,
    std::shared_ptr<qwen::vision::Encoder> encoder, hipStream_t stream) {
  if (prompt)
    prompt->rope.Validate(max_context_);
  const auto* previous = vision_input_.rope();
  vision_input_.Configure(std::move(prompt), std::move(encoder), stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
  if (previous != vision_input_.rope()) {
    std::string error;
    // DeviceInput completed its original stream drain before publishing the
    // new descriptor. Retain failed handles and refuse the changed session.
    if(!InvalidateGraphs(graphs_,nullptr,nullptr,true,false,&error))
      throw std::runtime_error(error);
  }
}

void Session::SetCancellationCheck(std::function<bool()> check) {
  cancelled_ = false;
  is_cancelled_ = std::move(check);
  vision_input_.SetCancellationCheck(is_cancelled_);
}

bool Session::CheckCancellation(std::string* error) const {
  try {
    cancelled_ = cancelled_ || (is_cancelled_ && is_cancelled_());
  } catch (...) {
    cancelled_ = true;
  }
  if (cancelled_) {
    AssignError(error, "generation cancelled");
    return false;
  }
  return true;
}

std::size_t Session::AllocatedBytes() const noexcept {
  return allocated_bytes_ + rollback_bytes_ + vision_input_.Bytes();
}

bool Session::TrimRollback(std::uint32_t depth,std::string *error) {
  if (depth >= rollback_depth_)
    return true;
  // Retire only verifier graphs borrowing rows that will be released. The
  // original warm shape set remains; a later grow captures the new addresses.
  const auto discard=[](void *context,std::uint64_t key) {
    const auto depth=*static_cast<const std::uint32_t*>(context);
    return (key & (std::uint64_t{1} << 32)) != 0 &&
           (key & (std::uint64_t{1} << 40)) == 0 &&
           (key & 0xFFFFU) > depth + 1;
  };
  if(!InvalidateGraphs(graphs_,discard,&depth,false,true,error))return false;
  for (auto row = depth; row < rollback_depth_; ++row) {
    if(!lie::hip_resources::Release(resources_,rollback_allocations_.rows[row],error))
      return false;
    rollback_allocations_.rows[row]=nullptr;
    for (auto& layer : linear_) {
      layer.conv_snapshots.rows[row] = nullptr;
      layer.state_snapshots.rows[row] = nullptr;
    }
    ple_snapshots_.rows[row] = nullptr;
  }
  rollback_depth_ = depth;
  rollback_bytes_ =
      owner_->SessionBytes(core::SessionMode::kAutoregressive, max_context_,
                           depth) -
      owner_->SessionBytes(core::SessionMode::kAutoregressive, max_context_, 0);
  ngram_snapshots_.resize(depth);
  return true;
}

void Session::Reset() {
  std::string error;
  if(!TrimRollback(0,&error))throw std::runtime_error(error);
  position_ = 0;
  spec_tokens_ = 0;
  ngram_.Reset();
  mtp_.position = 0;
  mtp_.residual_valid = false;
  mtp_.blocks = 0;
  const Config& c = owner_->config();
  for (auto& l : linear_) {
    if (l.state != nullptr) {
      if(!lie::hip_resources::Zero(resources_,l.conv_state,static_cast<std::size_t>(c.ssm_conv_kernel - 1) *
                          c.SsmConvChannels() * sizeof(float),&error))
      throw std::runtime_error(error);
      if(!lie::hip_resources::Zero(resources_,l.state,static_cast<std::size_t>(c.ssm_num_v_heads) *
                          c.ssm_head_dim * c.ssm_head_dim * sizeof(float),&error))
      throw std::runtime_error(error);
    }
  }
  blocks_ = 0;
  if (ple_history_ != nullptr) {
    if(!lie::hip_resources::Zero(resources_,ple_history_,static_cast<std::size_t>(c.PleConvHistory()) * c.HcDim() *
                        sizeof(float),&error))
      throw std::runtime_error(error);
  }
}

#include "hip/qwen-hc-up-panel-executor.inc"

bool Executor::LieCloseResources(std::string* error) {
  // WaitRead always retires its jobs before reporting an I/O failure. Expose
  // that failure once, keeping pinned buffers for the caller's close retry.
  if(ple_pending_ && !WaitPle(error))return false;
  lie_error detail{};
  const auto rc=lie_gpu_execution_resources_close(&resources_,&matrix_,&mmq_scratch_,&detail);
  if(rc!=LIE_OK){AssignError(error,detail.message);return false;}
  stream_=nullptr;counts_ready_=nullptr;
#if LIE_QWEN_HC_UP_PANEL_MODEL_ENABLED
  if(!LieDropHcUpPanels(error))return false;
#endif
  return true;
}

Executor::~Executor() {
  std::string error;
  if(!LieCloseResources(&error)) {
    // Transitional destructor only; final C17 root will retain and retry.
    fprintf(stderr,"%s\n",error.c_str());abort();
  }
}

std::unique_ptr<Executor> Executor::Create(const DeviceModel& model,NgramTable* ngram,
    Options options,std::string* error_msg) {
  std::unique_ptr<Executor> result;
  if(!LieCreate(model,ngram,options,&result,error_msg))return nullptr;
  return result;
}

bool Executor::LieCreate(const DeviceModel& model,NgramTable* ngram,Options options,
    std::unique_ptr<Executor>* retained,std::string* error_msg) {
  if(!retained||*retained){AssignError(error_msg,"invalid retained executor output");return false;}
  retained->reset(new Executor());
  auto& e=*retained;
  e->model_ = &model;
  e->ngram_ = ngram;
  e->options_ = options;
  e->options_.max_batch = std::max<std::uint32_t>(1, options.max_batch);
  e->select_chunk_ = std::min(e->select_chunk_, e->options_.max_batch);
  e->options_.max_logit_rows = std::clamp<std::uint32_t>(
      options.max_logit_rows, 1, e->options_.max_batch);
  e->options_.max_speculative = std::clamp<std::uint32_t>(
      options.max_speculative, 1, e->options_.max_logit_rows);
  if (qfn_mmq_init(0) != 0) {
    AssignError(error_msg, "quantized GEMM tier initialization failed");
    return false;
  }
  if(!lie::hip_resources::Open(0,nullptr,&e->resources_,error_msg))return false;
  if (!lie::hip_resources::Take(e->resources_, LIE_GPU_STREAM, 0,
               500, &e->stream_, error_msg)) {
    return false;
  }
  lie_error stream_error{};
  if(lie_gpu_resources_bind_stream(e->resources_,e->stream_,&stream_error)!=LIE_OK) {
    AssignError(error_msg,stream_error.message);return false;
  }
  lie_error scratch_error{};
  if (lie_hip_gpu_scratch_open(0, e->stream_, &e->mmq_scratch_, &scratch_error) != LIE_OK) {
    AssignError(error_msg, scratch_error.message);
    return false;
  }
  if (!lie::hip_resources::Take(e->resources_, LIE_GPU_EVENT, 0,
               400, &e->counts_ready_, error_msg, LIE_GPU_RESOURCE_DISABLE_TIMING)) {
    return false;
  }
  const lie_matrix_runtime_options matrix_options{LIE_MATRIX_RUNTIME_ABI,sizeof(lie_matrix_runtime_options),0,{}};
  lie_error matrix_error{};
  if (lie_hip_qwen_matrix_open(e->stream_, &matrix_options, &e->matrix_, &matrix_error) != LIE_OK) {
    AssignError(error_msg, matrix_error.message);
    return false;
  }
  const Config& c = model.config();
  const std::size_t T = e->options_.max_batch;
  const std::size_t hc_dim = c.HcDim();
  const std::size_t hidden = c.hidden_size;
  const std::size_t slots = T * c.num_experts_used;
  auto* a = e->resources_;
  if (!options.lie_steering_values.empty()) {
#if LIE_DIRECTIONAL_STEERING
    if (options.lie_steering_values.size() > SIZE_MAX / sizeof(float) ||
        options.lie_steering_values.size() !=
            std::uint64_t{c.num_layers} * c.hidden_size ||
        !std::ranges::all_of(options.lie_steering_values,
                            [](float x) { return std::isfinite(x); })) {
      AssignError(error_msg, "invalid steering direction geometry or values");
      return false;
    }
    e->lie_directions_ = Alloc<float>(a, options.lie_steering_values.size(),
                                     error_msg);
    if (!e->lie_directions_ ||
        !Check(hipMemcpy(e->lie_directions_, options.lie_steering_values.data(),
                         options.lie_steering_values.size_bytes(),
                         hipMemcpyHostToDevice), "steering bank upload",
               error_msg))
      return false;
    e->lie_direction_bytes_ = options.lie_steering_values.size_bytes();
#else
    AssignError(error_msg, "directional steering was disabled at compilation");
    return false;
#endif
  }
  e->options_.lie_steering_values = {};
  Scratch& s = e->s_;
  if (!options.lie_rope_inv_frequency.empty()) {
    if (options.lie_rope_inv_frequency.size() != c.rotary_dim / 2 ||
        !std::isfinite(options.lie_rope_attention) || options.lie_rope_attention <= 0) {
      AssignError(error_msg, "invalid LIE static RoPE plan");
      return false;
    }
    e->lie_rope_frequencies_ = Alloc<float>(a, c.rotary_dim / 2, error_msg);
    if (!e->lie_rope_frequencies_ ||
        !Check(hipMemcpyAsync(e->lie_rope_frequencies_, e->options_.lie_rope_inv_frequency.data(),
               c.rotary_dim / 2 * sizeof(float), hipMemcpyHostToDevice, e->stream_),
               "LIE RoPE upload", error_msg) ||
        !Check(hipStreamSynchronize(e->stream_), "LIE RoPE completion", error_msg))
      return false;
  }
  auto f32 = [&](std::size_t n) { return Alloc<float>(a, n, error_msg); };
  s.tokens = Alloc<std::int32_t>(a, T, error_msg);
  s.x_half = Alloc<std::uint16_t>(a, T * model.max_half_cols(), error_msg);
  for (void*& slot : s.x_q8) {
    slot = Alloc<std::uint8_t>(
        a,
        qfn_mmq_q8_1_bytes(static_cast<int>(kVecBatch),
                           static_cast<int>(model.max_q8_cols())),
        error_msg);
  }
  // MTP hidden projection flattens [tokens, HC, hidden]. Original Q2
  // stores HC mixers in F16, so max_q8_cols need not cover HC * hidden.
  e->batch_q8_bytes_ = Q8TiledBytes(T, model.max_q8_cols());
  if (model.has_mtp()) {
    std::uint32_t replay_rows = 0;
    if (!lie_qwen_mtp_hidden_scratch_rows(e->options_.max_batch, c.hc_count,
                                         &replay_rows)) {
      AssignError(error_msg, "MTP hidden scratch geometry exceeds backend range");
      return false;
    }
    e->batch_q8_bytes_ = std::max(e->batch_q8_bytes_,
        qfn_mmq_q8_1_bytes(static_cast<int>(replay_rows),
                           static_cast<int>(c.hidden_size)));
  }
  s.x_q8t = Alloc<std::uint8_t>(a, e->batch_q8_bytes_, error_msg);
  s.res = f32(T * hc_dim);
  s.xn = f32(T * hc_dim);
  s.xn_half = Alloc<__half>(a, T * hc_dim, error_msg);
  s.xn_q8t = Alloc<std::uint8_t>(a, Q8TiledBytes(T, hc_dim), error_msg);
  s.lo = f32(T * c.hc_low_rank);
  s.hc_gate = f32(T * hc_dim);
  s.mixed = f32(T * hidden);
  s.inject = f32(T * c.hc_count * HcInjectParts(hidden));
  s.block_out = f32(T * hidden);
  // Stacked and separate SSM projections are mutually exclusive. MTP's
  // projected embedding is consumed before attention and reuses this space.
  s.qkvz = f32(T * std::max<std::size_t>({c.SsmConvChannels() + c.SsmValueDim(),
                                          c.ple_layer >= 0 ? hc_dim : 0}));
  s.qkv = s.qkvz;
  s.z = s.qkvz != nullptr ? s.qkvz + T * c.SsmConvChannels() : nullptr;
  s.alpha_beta = f32(T * 2 * c.ssm_num_v_heads);
  s.conv_scratch = f32((T + c.ssm_conv_kernel) * c.SsmConvChannels());
  s.qn = f32(T * c.SsmKeyDim());
  s.kn = f32(T * c.SsmKeyDim());
  s.gdn_raw = f32(T * c.SsmValueDim());
  s.gdn_out = f32(T * c.SsmValueDim());
  s.qg = f32(T * (2 * c.AttentionQDim() + 2 * c.AttentionKvDim()));
  s.q = f32(T * c.AttentionQDim());
  s.attn_gate = f32(T * c.AttentionQDim());
  s.k = f32(T * c.AttentionKvDim());
  s.v = f32(T * c.AttentionKvDim());
  s.iq = f32(T * c.indexer_heads * c.indexer_head_dim);
  s.ik = f32(T * c.indexer_head_dim);
  const std::uint32_t max_blocks =
      (c.context_length + c.compress_ratio - 1) / c.compress_ratio;
  e->mask_words_ = (max_blocks + 31) / 32;
  s.mask = Alloc<std::uint32_t>(a, T * e->mask_words_, error_msg);
  s.scores =
      f32(static_cast<std::size_t>(e->select_chunk_) * e->mask_words_ * 32);
  s.ctx = f32(T * c.AttentionQDim());
  s.attn_partials = f32(static_cast<std::size_t>(kVecBatch) * c.num_heads *
                        kAttnSplits * (c.head_dim + 2));
  if (c.ple_layer >= 0) {
    s.ple_emb = f32(T * c.PleEmbeddingDim());
    // PLE finishes before this layer's mixer/SSM. Its gate consumes key
    // and query before normalization/convolution reuse those two buffers.
    // The gated input stays separate until PleInject consumes both outputs.
    s.ple_key = s.hc_gate;
    s.ple_value = s.block_out;
    s.ple_query = s.xn;
    s.ple_gated = s.qkvz;
    s.ple_norm = s.hc_gate;
    s.ple_conv = s.xn;
    s.ple_history_scratch =
        f32(static_cast<std::size_t>(c.PleConvHistory()) * hc_dim);
    void* pinned = nullptr;
    if (!lie::hip_resources::Take(e->resources_, LIE_GPU_PINNED, T * c.PleEmbeddingDim() * sizeof(float),
               200, &pinned, error_msg)) {
      return false;
    }
    e->host_emb_ = static_cast<float*>(pinned);
    e->host_rows_.resize(T * c.ple_heads);
  }
  s.router = f32(T * (c.num_experts + 1));
  s.ids = Alloc<std::int32_t>(a, slots, error_msg);
  s.expert_counts = Alloc<std::uint32_t>(a, c.num_experts, error_msg);
  {
    const std::size_t compact = RoutedCompactRows(slots, c.num_experts);
    s.routed_bounds = Alloc<std::int32_t>(a, c.num_experts + 1, error_msg);
    s.routed_cursors = Alloc<std::int32_t>(a, c.num_experts, error_msg);
    s.rows_token = Alloc<std::int32_t>(a, compact, error_msg);
    s.rows_slot = Alloc<std::int32_t>(a, compact, error_msg);
    s.routed_tiles =
        Alloc<std::int32_t>(a, 3 * RoutedTileCapacity(slots, c), error_msg);
  }
  s.weights = f32(slots);
  s.gate_e = f32(slots * c.expert_ff);
  s.up_e = f32(slots * c.expert_ff);
  s.down_e = f32(slots * hidden);
  s.shexp_gate = f32(T * c.shared_expert_ff);
  s.shexp_up = f32(T * c.shared_expert_ff);
  s.shexp_out = f32(T * hidden);
  s.shexp_half = Alloc<__half>(a, T * c.shared_expert_ff, error_msg);
  s.logits =
      f32(static_cast<std::size_t>(e->options_.max_logit_rows) * c.vocab_size);
  {
    void* control = nullptr;
    void* tokens = nullptr;
    void* logits = nullptr;
    if (!lie::hip_resources::Take(e->resources_, LIE_GPU_PINNED, sizeof(Session::Control),
               201, &control, error_msg) ||
        !lie::hip_resources::Take(e->resources_, LIE_GPU_PINNED, T * sizeof(std::int32_t),
               202, &tokens, error_msg) ||
        !lie::hip_resources::Take(e->resources_, LIE_GPU_PINNED, static_cast<std::size_t>(
                                          e->options_.max_logit_rows) *
                                          c.vocab_size * sizeof(float),
               203, &logits, error_msg)) {
      return false;
    }
    void* counts = nullptr;
    if (!lie::hip_resources::Take(e->resources_, LIE_GPU_PINNED, c.num_experts * sizeof(std::uint32_t),
               205, &counts, error_msg)) {
      return false;
    }
    e->counts_host_ = static_cast<std::uint32_t*>(counts);
    void* tiles = nullptr;
    if (!lie::hip_resources::Take(e->resources_, LIE_GPU_PINNED, 3 * RoutedTileCapacity(slots, c) *
                                         sizeof(std::int32_t),
               207, &tiles, error_msg)) {
      return false;
    }
    e->tiles_host_ = static_cast<std::int32_t*>(tiles);
    e->control_host_ = static_cast<Session::Control*>(control);
    e->tokens_host_ = static_cast<std::int32_t*>(tokens);
    e->logits_host_ = static_cast<float*>(logits);
  }
  // The wide mixer route (F16 norm for the epilogue, tiled Q8 norm for the
  // W8A8 down projection) needs the four-stream geometry, 32-wide blocks and
  // a Q8_0 down projection.
  e->wide_mixer_ = c.hc_count == 4 && c.hidden_size % 32 == 0 &&
                   !model.layers().empty() &&
                   model.layers()[0].hc_ffn.down.type == GgmlType::kQ8_0;
  if (model.has_mtp()) {
    // The trunk's kept rows are session-owned. Its transient residual and
    // mixer buffers are free while MTP constructs its input. The split
    // projections consume h/embd before the first mixer rewrites xn/mixed.
    s.mtp_h = s.xn;
    s.mtp_embd = s.mixed;
    s.mtp_eproj = s.qkvz;
    s.mtp_res = s.res;
    s.mtp_argmax = Alloc<ArgmaxCandidate>(a, kArgmaxParts, error_msg);
    s.mtp_token = Alloc<std::int32_t>(a, 1, error_msg);
    const auto candidate_ids = MtpCandidateWorkspaceSize(c.vocab_size);
    s.mtp_ids = Alloc<std::uint32_t>(a, candidate_ids, error_msg);
    // Seven FP64 partial rows must also fit when a test vocabulary is small.
    constexpr auto penalty_words = 7 * kArgmaxParts *
        sizeof(lie_gpu_penalty_argmax_candidate) / sizeof(std::uint32_t);
    s.mtp_scratch_ids = Alloc<std::uint32_t>(a,
        std::max(std::size_t(candidate_ids),penalty_words),error_msg);
    // Final selection consumes intermediate IDs before writing its scores.
    // Pack those scores behind the 64 returned IDs for one host transfer.
    s.mtp_scores = reinterpret_cast<float*>(s.mtp_ids + kMtpCandidates);
    if (!lie::hip_resources::Take(e->resources_, LIE_GPU_PINNED, sizeof(std::int32_t),
               204, &e->mtp_token_host_, error_msg) ||
        !lie::hip_resources::Take(e->resources_, LIE_GPU_PINNED, sizeof(MtpCandidateLogits),
               206, &e->mtp_candidates_host_, error_msg)) {
      return false;
    }
    std::construct_at(e->mtp_candidates_host_);
    e->mtp_candidates_host_->size =
        std::min<std::size_t>(c.vocab_size, kMtpCandidates);
  }
  if(!lie::hip_resources::Good(a,error_msg))return false;
#if LIE_QWEN_HC_UP_PANEL_MODEL_ENABLED
  if(model.LieHcUpPanelOwner()&&!e->LieBindHcUpPanels(error_msg))return false;
#endif
  return true;
}

std::unique_ptr<Session> Executor::CreateSession(core::SessionMode mode,
    std::uint32_t max_context,std::string* error_msg) const {
  std::unique_ptr<Session> result;
  if(!LieCreateSession(mode,max_context,&result,error_msg))return nullptr;
  return result;
}

bool Executor::LieCreateSession(core::SessionMode mode,std::uint32_t max_context,
    std::unique_ptr<Session>* retained,std::string* error_msg) const {
  if(!retained||*retained){AssignError(error_msg,"invalid retained native-session output");return false;}
  retained->reset(new Session());
  auto& s=*retained;
  s->owner_ = this;
  s->mtp_enabled_ = mode == core::SessionMode::kSpeculative;
  if (s->mtp_enabled_ && !has_mtp()) {
    AssignError(error_msg, "MTP session requires a loaded predictor");
    return false;
  }
  const Config& c = config();
  if (max_context == 0 || max_context > c.context_length) {
    AssignError(error_msg, "session context exceeds the model context");
    return false;
  }
  s->max_context_ = max_context;
  lie_error graph_error{};
  if(lie_hip_gpu_graphs_open(0,stream_,&s->graphs_,&graph_error)!=LIE_OK) {
    AssignError(error_msg,graph_error.message);return false;
  }
  if(!lie::hip_resources::Open(0,stream_,&s->resources_,error_msg))return false;
  if (lie_rope_frequencies_) {
    try {
      s->vision_input_.SetRopeScaling(lie_rope_frequencies_, c.rotary_dim,
                                      options_.lie_rope_attention, stream_);
    } catch (const std::exception& ex) {
      AssignError(error_msg, ex.what()); return false;
    }
  }
  // Before sparse attention starts, pooling can lag by indexer_top_k
  // rows. Afterwards only an incomplete block precedes the current batch.
  // Completed block keys remain in block_k; their raw rows are dead.
  s->index_capacity_ = IndexerCapacity(c, options_.max_batch, max_context);
  s->linear_.resize(c.num_layers);
  s->attention_.resize(c.num_layers);
  auto* a = s->resources_;
  const std::size_t kv_row = c.AttentionKvDim();
  const std::size_t conv_elems =
      static_cast<std::size_t>(c.ssm_conv_kernel - 1) * c.SsmConvChannels();
  const std::size_t state_elems = static_cast<std::size_t>(c.ssm_num_v_heads) *
                                  c.ssm_head_dim * c.ssm_head_dim;
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    if (c.IsLinearLayer(il)) {
      auto& l = s->linear_[il];
      l.conv_state =
          Alloc<float>(a, conv_elems, error_msg, &s->allocated_bytes_);
      l.state = Alloc<float>(a, state_elems, error_msg, &s->allocated_bytes_);
    } else {
      auto& at = s->attention_[il];
      at.rope = s->vision_input_.rope();
      at.k_cache =
          Alloc<__half>(a, static_cast<std::size_t>(max_context) * kv_row,
                        error_msg, &s->allocated_bytes_);
      at.v_cache =
          Alloc<__half>(a, static_cast<std::size_t>(max_context) * kv_row,
                        error_msg, &s->allocated_bytes_);
      at.index_k = Alloc<float>(
          a, static_cast<std::size_t>(s->index_capacity_) * c.indexer_head_dim,
          error_msg, &s->allocated_bytes_);
      at.block_k = Alloc<__half>(
          a,
          static_cast<std::size_t>(max_context / c.compress_ratio + 1) *
              c.indexer_head_dim,
          error_msg, &s->allocated_bytes_);
    }
  }
  if (c.ple_layer >= 0) {
    const std::size_t hist =
        static_cast<std::size_t>(c.PleConvHistory()) * c.HcDim();
    s->ple_history_ = Alloc<float>(a, hist, error_msg, &s->allocated_bytes_);
  }
  s->control_ = Alloc<Session::Control>(a, 1, error_msg, &s->allocated_bytes_);
  if (s->mtp_enabled_) {
    s->mtp_.target_hidden = Alloc<float>(
        a, static_cast<std::size_t>(options_.max_speculative) * c.HcDim(),
        error_msg, &s->allocated_bytes_);
    s->mtp_.k_cache =
        Alloc<__half>(a, static_cast<std::size_t>(max_context) * kv_row,
                      error_msg, &s->allocated_bytes_);
    s->mtp_.v_cache =
        Alloc<__half>(a, static_cast<std::size_t>(max_context) * kv_row,
                      error_msg, &s->allocated_bytes_);
    s->mtp_.index_k =
        Alloc<float>(a, std::size_t{s->index_capacity_} * c.indexer_head_dim,
                     error_msg, &s->allocated_bytes_);
    s->mtp_.block_k = Alloc<__half>(
        a, std::size_t{max_context / c.compress_ratio + 1} * c.indexer_head_dim,
        error_msg, &s->allocated_bytes_);
    s->mtp_.h = Alloc<float>(a, c.HcDim(), error_msg, &s->allocated_bytes_);
    const auto draft = LieDraftTablePlan(model_->output());
    if (draft.allocation_bytes != 0) {
      s->mtp_.draft_rows = Alloc<std::uint8_t>(a,
          draft.row_bytes * LIE_QWEN_MTP_DRAFT_TABLE, error_msg, &s->allocated_bytes_);
      s->mtp_.draft_ids = Alloc<std::int32_t>(a,
          LIE_QWEN_MTP_DRAFT_TABLE, error_msg, &s->allocated_bytes_);
    }
  }
  if(!lie::hip_resources::Good(a,error_msg))return false;
  // The zero fills above run on the null stream; nothing may read the new
  // buffers until they have landed.
  if (!Check(hipDeviceSynchronize(), "session init", error_msg)) {
    return false;
  }
  return true;
}

bool Executor::EnsureRollback(Session& session, std::uint32_t depth,
                              std::string* error_msg) const {
  if (depth <= session.rollback_depth_)
    return true;
  if (depth >= options_.max_speculative ||
      depth > std::size(session.ple_snapshots_.rows) ||
      session.spec_tokens_ != 0) {
    AssignError(error_msg, "invalid rollback allocation depth");
    return false;
  }
  const auto& c = config();
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t linear =
      c.num_layers - c.num_layers / c.full_attention_interval;
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  session.ngram_snapshots_.resize(depth);
  for (auto row = session.rollback_depth_; row < depth; ++row) {
    const auto state = GdnRollbackAllocationFloats(row, c.ssm_num_k_heads,
                                                   c.ssm_num_v_heads, c.ssm_head_dim);
    const auto bytes = (linear * (conv + state) + ple) * sizeof(float);
    float* allocation = nullptr;
    if (!lie::hip_resources::Take(session.resources_, LIE_GPU_DEVICE, bytes,
               0, &allocation, error_msg))
      return false;
    session.rollback_allocations_.rows[row]=allocation;
    session.rollback_bytes_ += bytes;
    auto* next = allocation;
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      if (!c.IsLinearLayer(il))
        continue;
      session.linear_[il].conv_snapshots.rows[row] = next;
      next += conv;
      session.linear_[il].state_snapshots.rows[row] = next;
      next += state;
    }
    if (ple != 0) {
      session.ple_snapshots_.rows[row] = next;
    }
    session.rollback_depth_ = row + 1;
  }
  return true;
}

std::size_t Executor::SessionBytes(
    core::SessionMode mode, std::uint32_t max_context,
    std::uint32_t rollback_depth) const noexcept {
  const auto& c = config();
  const std::size_t attention = c.num_layers / c.full_attention_interval;
  const std::size_t linear = c.num_layers - attention;
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t state =
      std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  const std::size_t kv =
      2 * std::size_t{max_context} * c.AttentionKvDim() * sizeof(__half);
  const std::size_t index =
      std::size_t{IndexerCapacity(c, options_.max_batch, max_context)} *
          c.indexer_head_dim * sizeof(float) +
      std::size_t{max_context / c.compress_ratio + 1} * c.indexer_head_dim *
          sizeof(__half);
  const auto rollback_state =
      rollback_depth == 0 ? 0 :
      state + (rollback_depth > 1 ?
          GdnRollbackAllocationFloats(1, c.ssm_num_k_heads,
                                      c.ssm_num_v_heads, c.ssm_head_dim) : 0) +
      (rollback_depth > 2 ? (rollback_depth - 2) *
          GdnRollbackRowFloats(2, c.ssm_num_k_heads,
                               c.ssm_num_v_heads, c.ssm_head_dim) : 0);
  return ((linear * conv + ple) * (rollback_depth + 1) +
          linear * (state + rollback_state)) *
             sizeof(float) +
         attention * (kv + index) + sizeof(Session::Control) +
         (mode == core::SessionMode::kSpeculative
              ? LieDraftTablePlan(model_->output()).allocation_bytes + kv + index +
                    std::size_t{options_.max_speculative + 1} * c.HcDim() *
                        sizeof(float)
              : 0);
}

std::size_t Executor::DeferredScratchBytes() const {
  const auto& c = config();
  std::size_t bytes = batch_logits_ == nullptr
                          ? std::size_t{8} *
                                std::min(8U, options_.max_logit_rows) *
                                c.vocab_size * sizeof(float)
                          : 0;
  return bytes;
}

/// Column-tile width for the routed expert GEMMs: the tile at or above twice
/// the mean bucket, so most experts fit one tile with little padding.


bool Executor::Quantize(const float* x, std::uint32_t n_tokens, std::uint32_t k,
                        Q8Input* q, std::string* error_msg) const {
  q->x = x;
  q->data = nullptr;
  q->n = n_tokens;
  q->k = k;
  if (MatrixRows(n_tokens)) {
    return true;  // the tiled path quantizes per call
  }
  // Two slots alternate, so an input stays valid across one other
  // quantization; captured graphs replay the same alternation.
  void* slot = s_.x_q8[lie_qwen_stage_next_q8_slot(&stage_cache_)];
  if (qfn_mmq_quantize_q8_1(x, slot, static_cast<int>(n_tokens),
                            static_cast<int>(k), stream_) != 0) {
    AssignError(error_msg, "activation quantization failed");
    return false;
  }
  q->data = slot;
  return true;
}

bool Executor::Dense(const DeviceTensor& w, const Q8Input& q, float* out,
                     std::string* error_msg, bool ordinary_decode) const {
  if (w.type == GgmlType::kQ8_0 && q.data != nullptr) {
    if (w.cols != q.k) {
      AssignError(error_msg, "quantized input width mismatch");
      return false;
    }
    // Diagnostic geometry; semantic phase and exact eligibility stay in C17.
    static const std::uint32_t row_waves = [] {
      const char* p = std::getenv("LIE_QWEN_AR_Q8_ROW_WAVES");
      return p && (p[0] == '4' || p[0] == '8') && p[1] == '\0'
          ? static_cast<std::uint32_t>(p[0] - '0') : 0u;
    }();
    const lie_qwen_dense_request request{static_cast<std::uint32_t>(w.type),
        w.cols, w.rows, q.n, prefill_phase, model_->max_half_cols()};
    lie_qwen_vector_plan row_plan{};
    const bool grouped_rows = row_waves &&
        lie_qwen_vector_row_waves_plan_make(&request, row_waves, &row_plan);
    static const std::uint32_t lookahead_steps = [] {
      const char* p = std::getenv("LIE_QWEN_AR_Q8_LOOKAHEAD");
      if (!p) return LIE_QWEN_VECTOR_DEFAULT_LOOKAHEAD;
      if (p && std::strcmp(p, "2") == 0) return 2u;
      if (p && std::strcmp(p, "10") == 0) return 10u;
      return 0u;
    }();
    lie_qwen_vector_plan ahead_plan{};
    const bool lookahead = lookahead_steps &&
        lie_qwen_vector_lookahead_plan_make(&request, lookahead_steps, &ahead_plan);
    static const bool shared_input = [] {
      const char* p = std::getenv("LIE_QWEN_AR_Q8_SHARED_INPUT");
      return p && p[0] == '1' && p[1] == '\0';
    }();
    lie_qwen_vector_plan shared_plan{};
    const bool staged_input = shared_input &&
        lie_qwen_vector_shared_input_plan_make(&request, true, &shared_plan);
    static const std::uint32_t register_rows = [] {
      const char* p = std::getenv("LIE_QWEN_AR_Q8_REGISTER_ROWS");
      return p && (p[0] == '2' || p[0] == '4') && p[1] == '\0'
          ? static_cast<std::uint32_t>(p[0] - '0') : 0u;
    }();
    lie_qwen_vector_plan register_plan{};
    const bool register_blocked = register_rows != 0 &&
        lie_qwen_vector_register_rows_plan_make(&request, register_rows, &register_plan);
    const auto& planar=w.lie_planar_vocabulary;
    const bool planar_bound=lie_qwen_q8_planar_binding_matches(&planar,w.data,&request,ordinary_decode);
#if (defined(LIE_QWEN_Q8_K_COOPERATIVE_ENABLED) && LIE_QWEN_Q8_K_COOPERATIVE_ENABLED) || \
    (defined(LIE_QWEN_Q8_K_COOPERATIVE_DIAGNOSTIC) && LIE_QWEN_Q8_K_COOPERATIVE_DIAGNOSTIC)
    static const bool cooperative_enabled = [] {
      const char* p = std::getenv("LIE_DIAG_Q8_K_COOPERATIVE");
      return !p || std::strcmp(p, "1") == 0;
    }();
    const bool k_cooperative = cooperative_enabled &&
        lie_qwen_vector_k_cooperative_eligible(&request, ordinary_decode);
#else
    constexpr bool k_cooperative = false;
#endif
    const int vector_status = planar_bound
        ? lie_hip_qwen_q8_planar_vocabulary(planar.mirror,planar.plan.mirror_bytes,
            q.data,std::size_t(planar.plan.input_stride)*36,out,
            std::size_t(planar.plan.m)*sizeof(float),&request,&planar.plan,stream_)
#if (defined(LIE_QWEN_Q8_K_COOPERATIVE_ENABLED) && LIE_QWEN_Q8_K_COOPERATIVE_ENABLED) || \
    (defined(LIE_QWEN_Q8_K_COOPERATIVE_DIAGNOSTIC) && LIE_QWEN_Q8_K_COOPERATIVE_DIAGNOSTIC)
        : k_cooperative
        ? lie_hip_qwen_q8_vector_k_cooperative(w.data, q.data, out, &request, stream_)
#endif
        : register_blocked
        ? lie_hip_qwen_q8_vector_register_rows(w.data, q.data, out, &request, register_rows, stream_)
        : staged_input
        ? lie_hip_qwen_q8_vector_shared_input(w.data, q.data, out, &request, true, stream_)
        : lookahead
        ? lie_hip_qwen_q8_vector_lookahead(w.data, q.data, out, &request, lookahead_steps, stream_)
        : grouped_rows ? lie_hip_qwen_q8_vector_row_waves(w.data, q.data, out, &request, row_waves, stream_)
        : qfn_mmq_q8_0_dense_vec_preq(w.data, nullptr, q.data, out,
            static_cast<int>(w.rows), static_cast<int>(q.n),
            static_cast<int>(w.cols), stream_);
    if (vector_status != 0) {
      AssignError(error_msg, "Q8_0 GEMV failed");
      return false;
    }
    lie_gufo::observe_dense(w.lie_matrix_plan, static_cast<std::uint32_t>(w.type),
        w.cols, w.rows, q.n, prefill_phase, model_->max_half_cols(),
        planar_bound ? LIE_QWEN_DENSE_Q8_PLANAR :
        k_cooperative ? LIE_QWEN_DENSE_Q8_K_COOPERATIVE : LIE_QWEN_DENSE_Q8_VEC);
    return true;
  }
  return Dense(w, q.x, out, q.n, error_msg, ordinary_decode);
}

bool Executor::GatedDense(const DeviceTensor& up, const DeviceTensor& gate,
                          const float* x, float* out, std::uint32_t n_tokens,
                          const DeviceTensor* down,
                          std::string* error_msg) const {
  // Decode and verification use the same fused projections and activation.
  // A different SwiGLU rounding can change later activation quantization.
  const lie_qwen_gated_dense_request gated_request{
      {static_cast<std::uint32_t>(up.type), up.cols, up.rows},
      {static_cast<std::uint32_t>(gate.type), gate.cols, gate.rows},
      down != nullptr
          ? lie_qwen_gated_dense_binding{
                static_cast<std::uint32_t>(down->type), down->cols, down->rows}
          : lie_qwen_gated_dense_binding{},
      n_tokens, static_cast<std::uint32_t>(options_.max_batch),
      model_->max_half_cols(), prefill_phase, down != nullptr};
  const auto gated_pre = lie_qwen_gated_dense_pre_route(&gated_request);
  if (gated_pre == LIE_QWEN_GATED_VEC_PAIR) {
    Q8Input xq;
    if (!Quantize(x, n_tokens, up.cols, &xq, error_msg)) {
      return false;
    }
    if (qfn_mmq_q8_0_dense_vec_preq(up.data, gate.data, xq.data, out,
                                    static_cast<int>(up.rows),
                                    static_cast<int>(n_tokens),
                                    static_cast<int>(up.cols), stream_) != 0) {
      AssignError(error_msg, "gated Q8_0 GEMV failed");
      return false;
    }
    return true;
  }
  // Pair the wide shared projections and write only their actual down input.
  // Keep the existing tiled-Q8 identity and private F16 pending lifetime.
  if (gated_pre == LIE_QWEN_GATED_SHARED_HALF) {
    if (!(lie_qwen_stage_match(&stage_cache_, LIE_QWEN_STAGE_Q8_TILED, x, n_tokens, up.cols))) {
      QuantizeQ8Tiled(x, s_.x_q8t, n_tokens, up.cols, stream_);
      lie_qwen_stage_publish(&stage_cache_, LIE_QWEN_STAGE_Q8_TILED, x, n_tokens, up.cols);
    }
    if (!SharedQ8PairHalf(gate.data, up.data, s_.x_q8t, s_.shexp_half, n_tokens,
                          up.rows, up.cols, stream_)) {
      AssignError(error_msg, "paired shared Q8 prefill failed");
      return false;
    }
    hc_state_.shared_half_ready = true;
    return true;
  }
  // Swiglu is in place over its first operand.
  if (!Dense(gate, x, out, n_tokens, error_msg) ||
      !Dense(up, x, s_.shexp_gate, n_tokens, error_msg)) {
    return false;
  }
  // A wide batch writes the down projection's staged input directly (the
  // F32 rows are read by nothing else): F16 rows for the F16 route, else
  // the tiled Q8 layout; the cache lets Dense skip its activation pass.
  const auto gated_activation =
      lie_qwen_gated_dense_activation_route(&gated_request);
  if (gated_activation != LIE_QWEN_GATED_GENERIC) {
    if (gated_activation == LIE_QWEN_GATED_HALF_ACT) {
      // A private F16 buffer: s_.x_half keeps the narrowed token rows the
      // router left there, which the routed experts read next.
      SwigluHalf(out, s_.shexp_gate, s_.shexp_half,
                 static_cast<std::size_t>(n_tokens) * up.rows, stream_);
      hc_state_.shared_half_ready = true;
      return true;
    }
    if (gated_activation == LIE_QWEN_GATED_Q8_ACT &&
        SwigluQ8Tiled(out, s_.shexp_gate, s_.x_q8t, n_tokens, up.rows,
                      stream_)) {
      lie_qwen_stage_publish(&stage_cache_, LIE_QWEN_STAGE_Q8_TILED, out, n_tokens, up.rows);
      return true;
    }
  }
  Swiglu(out, s_.shexp_gate, static_cast<std::size_t>(n_tokens) * up.rows,
         stream_);
  return true;
}

void Executor::PrepareHalfInput(const float* x, std::uint32_t rows,
                                std::uint32_t cols) const {
  if (lie_qwen_stage_match(&stage_cache_, LIE_QWEN_STAGE_F16, x, rows, cols)) {
    return;
  }
  NarrowActivations(x, s_.x_half, false, static_cast<std::size_t>(rows) * cols,
                    stream_);
  lie_qwen_stage_publish(&stage_cache_, LIE_QWEN_STAGE_F16, x, rows, cols);
}

bool Executor::DenseF16Route(const DeviceTensor& w,
                             std::uint32_t n_tokens) const {
  const lie_qwen_dense_request request{static_cast<std::uint32_t>(w.type),
      w.cols, w.rows, n_tokens, prefill_phase, model_->max_half_cols()};
  lie_qwen_dense_route route{};
  return lie_qwen_dense_route_make(&request, &route, nullptr) == LIE_OK &&
         route == LIE_QWEN_DENSE_Q8_F16;
}

bool Executor::Dense(const DeviceTensor& w, const float* x, float* out,
                     std::uint32_t n_tokens, std::string* error_msg,
                     bool ordinary_decode) const {
  const lie_qwen_dense_request request{static_cast<std::uint32_t>(w.type),
      w.cols, w.rows, n_tokens, prefill_phase, model_->max_half_cols()};
  lie_qwen_dense_route route{};
  lie_error plan_error{};
  if (lie_qwen_dense_route_make(&request, &route, &plan_error) != LIE_OK) {
    AssignError(error_msg, plan_error.message);
    return false;
  }
  const auto observed = [&](lie_qwen_dense_route reached) {
    lie_gufo::observe_dense(w.lie_matrix_plan, request.storage_type, w.cols,
        w.rows, n_tokens, prefill_phase, request.max_half_cols, reached);
  };
  if (route == LIE_QWEN_DENSE_Q8_VEC || route == LIE_QWEN_DENSE_Q8_F16 ||
      route == LIE_QWEN_DENSE_Q8_I8) {
    if (route == LIE_QWEN_DENSE_Q8_VEC) {
      Q8Input q;
      return Quantize(x, n_tokens, w.cols, &q, error_msg) &&
             Dense(w, q, out, error_msg, ordinary_decode);
    }
    // Wide batches: the F16 route for the shapes it wins (F16 rows in
    // s_.x_half, often left there by a producer), else activations
    // quantized per 32-wide block into the tiled layout and the int8 WMMA
    // GEMM. Both staging buffers hold max_batch rows; a wider call (the
    // draft block folds its streams into rows) runs in pieces.
    const bool f16 = route == LIE_QWEN_DENSE_Q8_F16;
    const std::uint32_t piece = static_cast<std::uint32_t>(options_.max_batch);
    for (std::uint32_t r0 = 0; r0 < n_tokens; r0 += piece) {
      const std::uint32_t rows = std::min(piece, n_tokens - r0);
      // The staging buffer may already hold this input (a producer wrote
      // it, or the previous projection read the same rows).
      const float* src = x + static_cast<std::size_t>(r0) * w.cols;
      if (f16) {
        PrepareHalfInput(src, rows, w.cols);
        if (!DenseF16Gemm(w.data, static_cast<const __half*>(s_.x_half),
                          out + static_cast<std::size_t>(r0) * w.rows, rows,
                          w.rows, w.cols, stream_)) {
          AssignError(error_msg, "dense F16 GEMM failed");
          return false;
        }
        continue;
      }
      if (!(lie_qwen_stage_match(&stage_cache_, LIE_QWEN_STAGE_Q8_TILED, src, rows, w.cols))) {
        QuantizeQ8Tiled(src, s_.x_q8t, rows, w.cols, stream_);
        lie_qwen_stage_publish(&stage_cache_, LIE_QWEN_STAGE_Q8_TILED, src, rows, w.cols);
      }
      if (!W8A8Gemm(w.data, s_.x_q8t,
                    out + static_cast<std::size_t>(r0) * w.rows, rows, w.rows,
                    w.cols, stream_)) {
        AssignError(error_msg, "W8A8 GEMM failed");
        return false;
      }
    }
    observed(route);
    return true;
  }
  if (route == LIE_QWEN_DENSE_SMALL) {
    SmallGemm(w.data, SmallType(w.type), x, out, n_tokens, w.rows, w.cols,
              stream_);
    observed(route);
    return true;
  }
  // Wide batches of the unquantized projections (router, alpha/beta,
  // indexer): out[t][m] = sum_k w[m][k] x[t][k].
  const int m = static_cast<int>(w.rows);
  const int k = static_cast<int>(w.cols);
  const int n = static_cast<int>(n_tokens);
  if (route == LIE_QWEN_DENSE_F32_BLAS) {
    lie_matrix_plan plan{};lie_error detail{};
    if (lie_qwen_blas_plan_make(0,m,n,k,&plan,&detail)!=LIE_OK ||
        lie_matrix_runtime_execute(matrix_,&plan,w.data,x,out,&detail)!=LIE_OK) {
      AssignError(error_msg,detail.message);return false;
    }
    observed(route);return true;
  }
  const bool bf16 = route == LIE_QWEN_DENSE_BF16_BLASLT;

  if (!(lie_qwen_stage_match(&stage_cache_, (bf16 ? LIE_QWEN_STAGE_BF16 : LIE_QWEN_STAGE_F16), x, n_tokens, w.cols))) {
    NarrowActivations(x, s_.x_half, bf16, static_cast<std::size_t>(n) * k,
                      stream_);
    lie_qwen_stage_publish(&stage_cache_, (bf16 ? LIE_QWEN_STAGE_BF16 : LIE_QWEN_STAGE_F16), x, n_tokens, w.cols);
  }
  lie_matrix_plan plan{};lie_error detail{};
  const bool ok = lie_qwen_blas_plan_make(bf16?30u:1u,m,n,k,&plan,&detail)==LIE_OK &&
      lie_matrix_runtime_execute(matrix_,&plan,w.data,s_.x_half,out,&detail)==LIE_OK;
  if (!ok) AssignError(error_msg,detail.message);
  if (ok) observed(route);
  return ok;
}

lie_qwen_route_limits Executor::RoutedHints(const DeviceTensor& w,
                           std::uint32_t n_tokens) const {
  return lie_qwen_route_limits_make(&route_, n_tokens,
                                    config().num_experts_used, w.experts);
}

bool Executor::RouteHints(std::uint32_t n_tokens, std::string* error_msg,
                          bool mixed_iq2) const {
  const Config& c = config();
  lie_qwen_route_reset(&route_);
  if (!ExpertMatrixRows(n_tokens)) return true;
  // Retain the original count-readback fence and ordered map upload. The C17
  // owner observes host counts only after this event; it performs no HIP work.
  if (!Check(hipEventSynchronize(counts_ready_), "expert counts", error_msg))
    return false;
  const auto capacity = 3 * RoutedTileCapacity(
      static_cast<std::size_t>(n_tokens) * c.num_experts_used, c);
  std::size_t n_tiles = 0;
  if (!lie_qwen_route_prepare(counts_host_, c.num_experts, n_tokens,
                              c.num_experts_used, mixed_iq2, tiles_host_,
                              capacity, &route_, &n_tiles)) {
    AssignError(error_msg, "invalid IQ2 mixed expert map");
    return false;
  }
  return n_tiles == 0 || Check(hipMemcpyAsync(s_.routed_tiles, tiles_host_,
                                              n_tiles * sizeof(std::int32_t),
                                              hipMemcpyHostToDevice, stream_),
                               "routed tile map upload", error_msg);
}

bool Executor::Experts(const DeviceTensor& w, const float* x,
                       const std::int32_t* ids, float* out,
                       std::uint32_t n_rows, std::uint32_t n_used,
                       std::uint32_t n_tokens, std::string* error_msg) const {
  const int M = static_cast<int>(w.rows);
  const int K = static_cast<int>(w.cols);
  const int E = static_cast<int>(w.experts);
  const int T = static_cast<int>(n_rows);
  const int U = static_cast<int>(n_used);
  // The vector entries loop over column chunks, so the decode-time down
  // projection (top-k rows, one expert each) stays on them as well.
  // Verification keeps the same quantization and reduction as single-token
  // decoding even when top-k expansion produces more than 32 slot rows.
  const lie_qwen_experts_request expert_request{
      {static_cast<std::uint32_t>(w.type), w.cols, w.rows, w.experts},
      n_rows, n_used, n_tokens, config().expert_ff, prefill_phase};
  auto expert_route = lie_qwen_experts_route_select(&expert_request);
  const char* wide_down = std::getenv("LIE_QWEN_MTP_WIDE_EXACT_DOWN");
  if (wide_down && std::strcmp(wide_down, "1") == 0 &&
      lie_qwen_experts_wide_down_candidate(&expert_request))
    expert_route = LIE_QWEN_EXPERTS_FIXED_Q2_DOWN;
  const bool tiled = expert_route == LIE_QWEN_EXPERTS_TILED;
  lie_qwen_route_limits limits{};
  if (tiled) limits = RoutedHints(w, n_tokens);
  int rc = -1;
  if (expert_route == LIE_QWEN_EXPERTS_FIXED_Q2_DOWN) {
    rc = Q2DecodeDownRows4(mmq_scratch_, w.data, x, ids, out, stream_, n_tokens);
  } else if (expert_route == LIE_QWEN_EXPERTS_VECTOR) {
    rc = lie_qwen_mmq_moe_vec(mmq_scratch_, static_cast<int>(w.type), w.data, x, ids, out, M, K, T,
                         E, U, stream_, nullptr, nullptr,
                         w.type == GgmlType::kQ2_K ? config().expert_ff : K);
  } else {
    switch (w.type) {
      case GgmlType::kIQ2_XXS:
        rc = lie_qwen_mmq_iq2_xxs_moe_raw(mmq_scratch_, w.data, x, ids, out, M, K, T, E, U,
                                     stream_, nullptr, nullptr, limits);
        break;
      case GgmlType::kQ2_K:
        rc = lie_qwen_mmq_q2_K_moe_raw(mmq_scratch_, w.data, x, ids, out, M, K, T, E, U, stream_,
                                  config().expert_ff, limits);
        break;
      case GgmlType::kQ4_K:
        rc = lie_qwen_mmq_q4_K_moe_raw(mmq_scratch_, w.data, x, ids, out, M, K, T, E, U, stream_, limits);
        break;
      case GgmlType::kQ5_K:
        rc = lie_qwen_mmq_q5_K_moe_raw(mmq_scratch_, w.data, x, ids, out, M, K, T, E, U, stream_, limits);
        break;
      case GgmlType::kQ5_1:
        rc = lie_qwen_mmq_q5_1_moe_raw(mmq_scratch_, w.data, x, ids, out, M, K, T, E, U, stream_, limits);
        break;
      case GgmlType::kQ8_0:
        rc = lie_qwen_mmq_q8_0_moe_raw(mmq_scratch_, w.data, x, ids, out, M, K, T, E, U, stream_, limits);
        break;
      default:
        break;
    }
  }
  if (rc != 0) {
    AssignError(error_msg, "expert GEMM failed");
    return false;
  }
  return true;
}

bool Executor::GatedExperts(const DeviceTensor& a, const DeviceTensor& b,
                            const float* x, const std::int32_t* ids, float* out,
                            std::uint32_t n_tokens, std::uint32_t n_used,
                            std::string* error_msg) const {
  const lie_qwen_gated_experts_request gated_request{
      {static_cast<std::uint32_t>(a.type), a.cols, a.rows, a.experts},
      {static_cast<std::uint32_t>(b.type), b.cols, b.rows, b.experts},
      n_tokens, n_used, prefill_phase};
  const auto gated_route = lie_qwen_gated_experts_route_select(&gated_request);
  if (gated_route == LIE_QWEN_GATED_EXPERTS_DIRECT_VECTOR) {
    if (lie_qwen_mmq_moe_gated_vec(mmq_scratch_,
            static_cast<int>(a.type), a.data, b.data, x, ids, out,
            static_cast<int>(a.rows), static_cast<int>(a.cols),
            static_cast<int>(n_tokens), static_cast<int>(a.experts),
            static_cast<int>(n_used), stream_) != 0) {
      AssignError(error_msg, "gated expert vector projection failed");
      return false;
    }
    return true;
  }
  if (gated_route == LIE_QWEN_GATED_EXPERTS_VECTOR_PAIR) {
    if (lie_qwen_mmq_moe_vec(mmq_scratch_, static_cast<int>(a.type), a.data, x, ids, out,
                        static_cast<int>(a.rows), static_cast<int>(a.cols),
                        static_cast<int>(n_tokens), static_cast<int>(a.experts),
                        static_cast<int>(n_used), stream_, b.data,
                        s_.up_e) != 0) {
      AssignError(error_msg, "expert vector pair GEMM failed");
      return false;
    }
  } else if (gated_route == LIE_QWEN_GATED_EXPERTS_IQ2_PAIR) {
    const auto limits = RoutedHints(a, n_tokens);
    if (lie_qwen_mmq_iq2_xxs_moe_raw(mmq_scratch_,
            a.data, x, ids, out, static_cast<int>(a.rows),
            static_cast<int>(a.cols), static_cast<int>(n_tokens),
            static_cast<int>(a.experts), static_cast<int>(n_used), stream_,
            b.data, s_.up_e, limits) != 0) {
      AssignError(error_msg, "IQ2 expert pair GEMM failed");
      return false;
    }
  } else if (gated_route == LIE_QWEN_GATED_EXPERTS_Q4_PAIR) {
    // The wide Q4_K path shares its gather and tiled quantization as well.
    const auto limits = RoutedHints(a, n_tokens);
    if (lie_qwen_mmq_q4_K_moe_pair_unique(mmq_scratch_,
            a.data, b.data, x, ids, out, s_.up_e, static_cast<int>(a.rows),
            static_cast<int>(a.cols), static_cast<int>(n_tokens),
            static_cast<int>(a.experts), static_cast<int>(n_used),
            stream_, limits) != 0) {
      AssignError(error_msg, "expert pair GEMM failed");
      return false;
    }
  } else if (!Experts(a, x, ids, out, n_tokens, n_used, n_tokens, error_msg) ||
             !Experts(b, x, ids, s_.up_e, n_tokens, n_used, n_tokens,
                      error_msg)) {
    return false;
  }
  Swiglu(out, s_.up_e, static_cast<std::size_t>(n_tokens) * n_used * a.rows,
         stream_);
  return true;
}

bool Executor::LieConfigureSteering(Session& session, float ffn, float attention,
                                     std::string* error_msg) const {
  if (session.owner_ != this || session.position_ || session.mutation_epoch_ ||
      session.spec_tokens_ || !GraphPristine(session.graphs_) || !std::isfinite(ffn) ||
      !std::isfinite(attention) || ffn < -100.0f || ffn > 100.0f ||
      attention < -100.0f || attention > 100.0f ||
      ((ffn != 0.0f || attention != 0.0f) && !lie_directions_)) {
    AssignError(error_msg, "invalid steering scales or non-pristine session");
    return false;
  }
  session.lie_ffn_scale_ = ffn == 0.0f ? 0.0f : ffn;
  session.lie_attention_scale_ = attention == 0.0f ? 0.0f : attention;
  return true;
}
bool Executor::LieChangeSteering(Session& session, float ffn, float attention,
                                  std::string* error_msg) const {
  if (session.owner_ != this || session.spec_tokens_ ||
      !std::isfinite(ffn) || !std::isfinite(attention) ||
      ffn < -100.0f || ffn > 100.0f || attention < -100.0f || attention > 100.0f ||
      ((ffn != 0.0f || attention != 0.0f) && !lie_directions_)) {
    AssignError(error_msg, "invalid live steering scales or outstanding verification");
    return false;
  }
  if (session.lie_ffn_scale_ == ffn && session.lie_attention_scale_ == attention)
    return true;
  if(!InvalidateGraphs(session.graphs_,nullptr,nullptr,true,true,error_msg))
    return false;
  session.lie_ffn_scale_ = ffn == 0.0f ? 0.0f : ffn;
  session.lie_attention_scale_ = attention == 0.0f ? 0.0f : attention;
  return true;
}
bool Executor::LieSteer(const Session& session, float* values,
                        std::uint32_t tokens, std::uint32_t branches,
                        std::uint32_t layer, bool ffn,
                        std::string* error_msg) const {
  const float scale = ffn ? session.lie_ffn_scale_ : session.lie_attention_scale_;
  if (scale == 0.0f) return true;
#if LIE_DIRECTIONAL_STEERING
  const auto& c = config();
  if (!lie_directions_ || layer >= c.num_layers) {
    AssignError(error_msg, "steering direction is not admitted");
    return false;
  }
  lie_steering_activation plan{};
  plan.abi_version = LIE_STEERING_ACTIVATION_ABI;
  plan.struct_bytes = sizeof(plan);
  lie_error detail{};
  const auto bytes = std::uint64_t{tokens} * branches * c.hidden_size * sizeof(float);
  if (lie_steering_activation_prepare(c.hidden_size, tokens, branches, scale,
        bytes, std::uint64_t{c.hidden_size} * sizeof(float), &plan, &detail) != LIE_OK) {
    AssignError(error_msg, detail.message);
    return false;
  }
  return Check(lie_hip_direction_remove(values,
      lie_directions_ + std::size_t{layer} * c.hidden_size, plan, stream_),
      "directional steering", error_msg);
#else
  (void)values; (void)tokens; (void)branches; (void)layer;
  AssignError(error_msg, "directional steering was disabled at compilation");
  return false;
#endif
}

void Executor::Combine(float* res, const float* gamma,
                       std::uint32_t n_tokens) const {
  CombinePrepared(res, gamma, n_tokens, nullptr, nullptr);
}

void Executor::CombinePrepared(float* res, const float* gamma,
                       std::uint32_t n_tokens, const DeviceMixer* next,
                       lie_qwen_hc_inject_ticket* ticket,
                       lie_qwen_hc_deferred_inject_ticket* deferred_ticket,
                       lie_qwen_hqv_ticket* q8_view,
                       bool register_even_scope) const {
  lie_qwen_hqv_clear(q8_view);
  lie_qwen_hc_inject_clear(ticket);
  lie_qwen_hc_deferred_inject_clear(deferred_ticket);
  const Config& c = config();
  // C17 owns publication invalidation, wide normalization state and the
  // unchanged F32-plus-half eligibility. Buffers/stream remain borrowed.
  const bool produce_half=lie_qwen_hc_combine_begin(&hc_state_,wide_mixer_,
      MatrixRows(n_tokens),gamma!=nullptr,n_tokens,options_.max_batch,
      c.hidden_size,c.hc_count,model_->max_half_cols());
  auto* norm_half = produce_half ? static_cast<__half*>(s_.x_half) : nullptr;
  const auto publish_half = [&]() {
    lie_qwen_stage_publish(&stage_cache_, LIE_QWEN_STAGE_F16, s_.xn, n_tokens, c.HcDim());
  };
  if (produce_half) {
    // The producer overwrites x_half; invalidate its old identity first.
    lie_qwen_stage_invalidate(&stage_cache_, LIE_QWEN_STAGE_F16);
  }
  if (lie_qwen_hc_take_f32(&hc_state_)) {
    if (!hc_state_.xn_half) {
      if (produce_half && c.hc_low_rank == 320) {
        // Low-rank F16 input occupies the prefix. Four F32 scales per token
        // live beyond it; the fused up/inject consumers never overwrite them.
        float* scales = s_.hc_gate + std::size_t(n_tokens) * c.hc_low_rank;
        if (HcCombineMoeDeferredNorm(res, s_.down_e, s_.weights, s_.shexp_out,
                                     s_.router + c.num_experts,
                                     c.num_experts + 1, c.num_experts_used,
                                     s_.inject, hc_state_.inject_parts, gamma, scales,
                                     n_tokens, c.hidden_size, c.hc_count,
                                     c.rms_eps, stream_, norm_half)) {
          lie_qwen_hc_norm_publish(&hc_state_.deferred, res, gamma, scales,
                                       n_tokens);
          publish_half();
          return;
        }
      }
      const bool combined =
          produce_half
              ? HcCombineMoeF32Half(res, s_.down_e, s_.weights, s_.shexp_out,
                                    s_.router + c.num_experts,
                                    c.num_experts + 1, c.num_experts_used,
                                    s_.inject, hc_state_.inject_parts, gamma, s_.xn,
                                    n_tokens, c.hidden_size, c.hc_count,
                                    c.rms_eps, stream_, norm_half)
              : HcCombineMoeF32(res, s_.down_e, s_.weights, s_.shexp_out,
                                s_.router + c.num_experts, c.num_experts + 1,
                                c.num_experts_used, s_.inject, hc_state_.inject_parts,
                                gamma, s_.xn, n_tokens, c.hidden_size,
                                c.hc_count, c.rms_eps, stream_);
      if (combined) {
        if (produce_half)
          publish_half();
        return;
      }
    }
    MoeEpilogueVec4(s_.down_e, s_.weights, s_.shexp_out,
                    s_.router + c.num_experts, c.num_experts + 1, s_.block_out,
                    n_tokens, c.num_experts_used, c.hidden_size, stream_);
  }
  bool q2_half=false;
  if (lie_qwen_hc_take_moe(&hc_state_,&q2_half)) {
    // Pending epilogue flags are consumed before either fused or fallback use.
    const auto* down = reinterpret_cast<const __half*>(s_.down_e);
    if (q2_half && produce_half && c.hc_low_rank == 320) {
      float* scales = s_.hc_gate + std::size_t(n_tokens) * c.hc_low_rank;
      // Adjacent ordinary-prefill consumer only. The separate F32 deferred
      // norm ticket cannot be mistaken for the materialized/half input stage.
      if (deferred_ticket && next && n_tokens == 2048 &&
          hc_state_.inject_parts == 3 && gamma == next->norm.f32()) {
        static const bool enabled = [] {
          const char* p = std::getenv("LIE_DIAG_HC_MOE_NEXT");
#if defined(LIE_QWEN_HC_MOE_NEXT_ENABLED) && LIE_QWEN_HC_MOE_NEXT_ENABLED
          return !p || std::strcmp(p, "0") != 0;
#else
          (void)p;
          return false;
#endif
        }();
        const auto request = HcProjection(*next, s_.inject, n_tokens, false);
        lie_qwen_hc_projection_route route{};
        if (enabled && lie_qwen_hc_projection_route_make(&request, &route) &&
            route.fused_raw_projection && request.down.storage_type == 1 &&
            request.up.storage_type == 1 && request.inject.storage_type == 0) {
          const std::size_t rows = n_tokens, dim = c.HcDim(), hidden = c.hidden_size;
          const std::size_t used = c.num_experts_used, stride = c.num_experts + 1;
          lie_qwen_hc_moe_next_binding b{n_tokens,c.hidden_size,c.hc_count,
              c.num_experts_used,hc_state_.inject_parts,c.num_experts + 1,{}};
          b.buffer[LIE_QWEN_HMN_RES] = {res, rows * dim * sizeof(float)};
          b.buffer[LIE_QWEN_HMN_EXPERT] = {s_.down_e, rows * used * hidden * sizeof(__half)};
          b.buffer[LIE_QWEN_HMN_WEIGHTS] = {s_.weights, rows * used * sizeof(float)};
          b.buffer[LIE_QWEN_HMN_SHARED] = {s_.shexp_out, rows * hidden * sizeof(float)};
          b.buffer[LIE_QWEN_HMN_GATE] = {s_.router + c.num_experts,
              ((rows - 1) * stride + 1) * sizeof(float)};
          b.buffer[LIE_QWEN_HMN_INJECT] = {s_.inject, rows * 12 * sizeof(float)};
          b.buffer[LIE_QWEN_HMN_GAMMA] = {const_cast<float*>(gamma), dim * sizeof(float)};
          b.buffer[LIE_QWEN_HMN_SCALES] = {scales, rows * 4 * sizeof(float)};
          b.buffer[LIE_QWEN_HMN_HALF] = {norm_half, rows * dim * sizeof(__half)};
          b.buffer[LIE_QWEN_HMN_NEXT_W] = {const_cast<float*>(next->inject.f32()),
              4 * dim * sizeof(float)};
          b.buffer[LIE_QWEN_HMN_NEXT] = b.buffer[LIE_QWEN_HMN_INJECT];
#if (defined(LIE_QWEN_HC_REGISTER_EVEN_ENABLED) && LIE_QWEN_HC_REGISTER_EVEN_ENABLED) || (defined(LIE_QWEN_HC_REGISTER_EVEN_DIAGNOSTIC) && LIE_QWEN_HC_REGISTER_EVEN_DIAGNOSTIC)
          static const bool register_even_enabled = [] {
#if defined(LIE_QWEN_HC_REGISTER_EVEN_ENABLED) && LIE_QWEN_HC_REGISTER_EVEN_ENABLED
            constexpr bool qualified_default = true;
#else
            constexpr bool qualified_default = false;
#endif
            return lie_qwen_hc_moe_register_even_enabled(qualified_default,
                std::getenv("LIE_DIAG_HC_REGISTER_EVEN"));
          }();
          const bool register_even = register_even_scope && register_even_enabled &&
              lie_qwen_hc_moe_register_even_shape(&b);
          const bool enqueued = register_even
              ? lie_hip_qwen_hc_moe_register_even(&b,c.rms_eps,stream_)
              : lie_hip_qwen_hc_moe_next_inject(&b,c.rms_eps,stream_);
#else
          const bool enqueued = lie_hip_qwen_hc_moe_next_inject(&b,c.rms_eps,stream_);
#endif
          if (enqueued) {
            lie_qwen_hc_norm_publish(&hc_state_.deferred,res,gamma,scales,n_tokens);
            (void)lie_qwen_hc_deferred_inject_publish(deferred_ticket,
                &hc_state_.deferred,next->inject.f32(),s_.inject);
            publish_half();
            return;  // Enqueued producer: never fall back on the mutated row.
          }
        }
      }
      if (HcCombineMoeHalfDeferredNorm(
              res, down, s_.weights, s_.shexp_out, s_.router + c.num_experts,
              c.num_experts + 1, c.num_experts_used, s_.inject, hc_state_.inject_parts,
              gamma, scales, n_tokens, c.hidden_size, c.hc_count, c.rms_eps,
              stream_, norm_half)) {
        lie_qwen_hc_norm_publish(&hc_state_.deferred, res, gamma, scales,
                                     n_tokens);
        publish_half();
        return;
      }
    }
    if (hc_state_.xn_half &&
        HcCombineMoeF16(res, down, s_.weights, s_.shexp_out,
                        s_.router + c.num_experts, c.num_experts + 1,
                        c.num_experts_used, s_.inject, hc_state_.inject_parts, gamma,
                        s_.xn_half, s_.xn_q8t, n_tokens, c.hidden_size,
                        c.hc_count, c.rms_eps, stream_)) {
      return;
    }
    MoeEpilogueVec4F16(down, s_.weights, s_.shexp_out,
                       s_.router + c.num_experts, c.num_experts + 1,
                       s_.block_out, n_tokens, c.num_experts_used,
                       c.hidden_size, stream_);
  }
  if (hc_state_.xn_half) {
    HcCombineF16(res, s_.block_out, s_.inject, hc_state_.inject_parts, gamma, s_.xn_half,
                 s_.xn_q8t, n_tokens, c.hidden_size, c.hc_count, c.rms_eps,
                 stream_);
    return;
  }
  // Ordinary C1 prefill only: a stack-scoped C17 view owns both consumers.
  if (produce_half && q8_view && next && n_tokens==2048 &&
      hc_state_.inject_parts==3 && gamma==next->norm.f32()) {
    const auto request=HcProjection(*next,s_.inject,n_tokens,false);
    if (HcQ8NormViewEnabled() && lie_qwen_hqv_model_eligible(&request,true,false,false)) {
      const auto binding=HcNormViewBinding(*next,res,n_tokens);
      if (lie_qwen_hqv_valid(&binding)) {
#if (defined(LIE_QWEN_HC_Q8_REGISTER_EVEN_ENABLED) && LIE_QWEN_HC_Q8_REGISTER_EVEN_ENABLED) || (defined(LIE_QWEN_HC_Q8_REGISTER_EVEN_DIAGNOSTIC) && LIE_QWEN_HC_Q8_REGISTER_EVEN_DIAGNOSTIC)
        static const bool q8_register_even_enabled = [] {
#if defined(LIE_QWEN_HC_Q8_REGISTER_EVEN_ENABLED) && LIE_QWEN_HC_Q8_REGISTER_EVEN_ENABLED
          constexpr bool qualified_default = true;
#else
          constexpr bool qualified_default = false;
#endif
          return lie_qwen_hqv_register_even_enabled(qualified_default,
              std::getenv("LIE_DIAG_HC_Q8_REGISTER_EVEN"));
        }();
        const bool enqueued = register_even_scope && q8_register_even_enabled
            ? lie_hip_qwen_hc_q8_norm_view_register_even_produce(&binding,c.rms_eps,stream_)
            : lie_hip_qwen_hc_q8_norm_view_produce(&binding,c.rms_eps,stream_);
#else
        const bool enqueued = lie_hip_qwen_hc_q8_norm_view_produce(&binding,c.rms_eps,stream_);
#endif
        if (!enqueued || !lie_qwen_hqv_publish(q8_view,&binding)) {
          lie_qwen_hqv_fail(q8_view);
          return; // Accepted producer: never fall back on a mutated residual.
        }
        publish_half();
        return;
      }
    }
  }
  // One adjacent producer/consumer handoff, no retained cross-request state.
  // Deferred/MoE paths above keep their existing consumers unchanged.
  if (produce_half && ticket && next && n_tokens == 2048 &&
      c.hc_low_rank == 320 && hc_state_.inject_parts == 3 &&
      gamma == next->norm.f32()) {
    // The selector is never read by scalar decode, short verification, batch
    // or deferred MoE. Automatic only for the qualified gfx1151 build.
    static const bool next_inject_enabled = [] {
      const char* p = std::getenv("LIE_QWEN_HC_NEXT_INJECT");
#if defined(LIE_HC_NEXT_INJECT_GFX1151) && LIE_HC_NEXT_INJECT_GFX1151
      return !p || std::strcmp(p, "1") == 0;
#else
      return p && std::strcmp(p, "1") == 0;
#endif
    }();
    if (next_inject_enabled) {
      const auto request = HcProjection(*next, s_.inject, n_tokens, false);
      lie_qwen_hc_projection_route route{};
      if (lie_qwen_hc_projection_route_make(&request, &route) &&
          route.fused_raw_projection && request.inject.storage_type == 0 &&
          lie_hip_qwen_hc_combine_next_inject(res, s_.block_out, s_.inject,
            gamma, s_.xn, norm_half, next->inject.f32(), s_.inject, n_tokens,
            c.hidden_size, c.hc_count, hc_state_.inject_parts, c.rms_eps, stream_)) {
        (void)lie_qwen_hc_inject_publish(ticket, res, gamma, s_.xn,
            next->inject.f32(), s_.inject, n_tokens);
        publish_half();
        return;
      }
    }
  }
  if (produce_half &&
      HcCombineF32Half(res, s_.block_out, s_.inject, hc_state_.inject_parts, gamma,
                       s_.xn, norm_half, n_tokens, c.hidden_size, c.hc_count,
                       c.rms_eps, stream_)) {
    publish_half();
    return;
  }
  HcCombine(res, s_.block_out, s_.inject, hc_state_.inject_parts, gamma, s_.xn, n_tokens,
            c.hidden_size, c.hc_count, c.rms_eps, stream_);
}

lie_qwen_hqv_binding Executor::HcNormViewBinding(const DeviceMixer& m,
    const float* res,std::uint32_t rows) const {
  const auto& c=config(); const std::size_t n=rows,dim=c.HcDim(),h=c.hidden_size;
  lie_qwen_hqv_binding b{rows,{}};
  auto span=[&](unsigned role,const void* pointer,std::size_t bytes) {
    b.span[role]={const_cast<void*>(pointer),bytes};
  };
  span(LIE_QWEN_HQV_RES,res,n*dim*4);
  span(LIE_QWEN_HQV_BLOCK,s_.block_out,n*h*4);
  span(LIE_QWEN_HQV_INJECT,s_.inject,n*12*4);
  span(LIE_QWEN_HQV_GAMMA,m.norm.f32(),dim*4);
  span(LIE_QWEN_HQV_NEXT_W,m.inject.f32(),4*dim*4);
  span(LIE_QWEN_HQV_NORMAL,s_.xn,n*dim*4);
  span(LIE_QWEN_HQV_NORM_HALF,s_.x_half,n*dim*2);
  // The original low-rank half output uses only the arena's prefix.
  span(LIE_QWEN_HQV_SCALES,s_.hc_gate+n*c.hc_low_rank,n*4*4);
  span(LIE_QWEN_HQV_NEXT,s_.inject,n*12*4);
  span(LIE_QWEN_HQV_DOWN_W,m.down.data,std::size_t(m.down.rows)*m.down.cols*2);
  span(LIE_QWEN_HQV_UP_W,m.up.data,std::size_t(m.up.rows)*m.up.cols*2);
  span(LIE_QWEN_HQV_LOW,s_.lo,n*c.hc_low_rank*4);
  span(LIE_QWEN_HQV_LOW_HALF,s_.hc_gate,n*c.hc_low_rank*2);
  span(LIE_QWEN_HQV_MIX,s_.mixed,n*h*4);
  span(LIE_QWEN_HQV_MIX_HALF,s_.x_half,n*h*2);
  lie_qwen_q8_stage_plan q{};
  if (lie_qwen_q8_stage_plan_make(rows,h,&q))span(LIE_QWEN_HQV_Q8,s_.x_q8t,q.bytes);
  return b;
}

lie_qwen_hc_projection_request Executor::HcProjection(const DeviceMixer& m,
    float* inject, std::uint32_t n_tokens, bool exact_verify_pair) const {
  const Config& c = config();
  const bool has_inject = !m.inject.empty();
  const lie_qwen_hc_binding inject_binding = has_inject
      ? lie_qwen_hc_binding{static_cast<std::uint32_t>(m.inject.type),
                            m.inject.rows, m.inject.cols}
      : lie_qwen_hc_binding{};
  return lie_qwen_hc_projection_request{
      n_tokens, static_cast<std::uint32_t>(options_.max_batch),
      model_->max_half_cols(), c.hidden_size, c.hc_count, c.hc_low_rank,
      c.HcDim(),
      {static_cast<std::uint32_t>(m.down.type), m.down.rows, m.down.cols},
      {static_cast<std::uint32_t>(m.up.type), m.up.rows, m.up.cols},
      inject_binding,
      hc_state_.xn_half, MatrixRows(n_tokens), inject != nullptr,
      has_inject, exact_verify_pair};
}

bool Executor::HcMix(const DeviceMixer& m, const float* res, bool normed,
                     float* mixed, float* inject, std::uint32_t n_tokens,
                     std::string* error_msg, bool produce_q8,
                     bool exact_verify_pair) const {
  return HcMixPrepared(m, res, normed, mixed, inject, n_tokens, error_msg,
                      produce_q8, exact_verify_pair, nullptr);
}

bool Executor::HcMixPrepared(const DeviceMixer& m, const float* res, bool normed,
                     float* mixed, float* inject, std::uint32_t n_tokens,
                     std::string* error_msg, bool produce_q8,
                     bool exact_verify_pair, lie_qwen_hc_inject_ticket* ticket,
                     bool ordinary_prefill,
                     lie_qwen_hc_deferred_inject_ticket* deferred_ticket,
                     lie_qwen_hqv_ticket* q8_view) const {
  const Config& c = config();
  const bool use_q8_view=q8_view&&(q8_view->live||q8_view->failed);
  lie_qwen_hqv_binding view_binding;
  if (use_q8_view) {
    view_binding=q8_view->binding;
    const auto expected=HcNormViewBinding(m,res,n_tokens);
    const auto request=HcProjection(m,inject,n_tokens,exact_verify_pair);
    const bool eligible=normed&&produce_q8&&mixed==s_.mixed&&inject==s_.inject&&
      hc_state_.inject_parts==3&&lie_qwen_hqv_model_eligible(&request,
        ordinary_prefill,MtpTracePosition()!=UINT32_MAX,false);
    const bool half_ready=lie_qwen_stage_match(&stage_cache_,LIE_QWEN_STAGE_F16,
        s_.xn,n_tokens,c.HcDim());
    if (!lie_qwen_hqv_take(q8_view,&expected,eligible,half_ready)) {
      AssignError(error_msg,"HC normalized-view ownership changed");
      return false; // No stale F32 fallback after an omitted publication.
    }
  }
  // Without `normed` this mixer's grouped norm of res is computed here (F32);
  // otherwise the previous combine produced it, as F16 plus tiled Q8 on the
  // wide route or as F32 in s_.xn.
  if (!normed) {
    lie_qwen_hc_norm_clear(&hc_state_.deferred);
    hc_state_.xn_half = false;
    // Recomputing xn invalidates every previously published copy.
    lie_qwen_stage_invalidate(&stage_cache_, LIE_QWEN_STAGE_F16);
    lie_qwen_stage_invalidate(&stage_cache_, LIE_QWEN_STAGE_Q8_TILED);
    RmsNormRows(res, m.norm.f32(), s_.xn, n_tokens, c.HcDim(), c.hc_count,
                c.rms_eps, stream_);
  }
  const bool has_inject = !m.inject.empty();
  const auto projection_request = HcProjection(m, inject, n_tokens, exact_verify_pair);
  const auto inject_binding = projection_request.inject;
  lie_qwen_hc_projection_route projection_route{};
  (void)lie_qwen_hc_projection_route_make(&projection_request,
                                          &projection_route);
  // Internal same-arithmetic candidate, frozen per process for graph replay.
  static const bool pair_enabled = [] {
    const char* p = std::getenv("LIE_QWEN_MTP_HC_PAIR");
    return p && std::strcmp(p, "1") == 0;
  }();
  lie_qwen_hc_pair_plan pair_plan{};
  const bool pair_candidate = pair_enabled &&
      lie_qwen_hc_pair_plan_make(&projection_request, &pair_plan);
  const bool extras = projection_route.extras;
  const bool fused_projection = projection_route.fused_projection;
  const bool fused_raw_projection = projection_route.fused_raw_projection;
  const bool fused_scalar_projection = projection_route.fused_scalar_projection;
  const auto deferred = hc_state_.deferred;
  const lie_qwen_hc_epilogue_request epilogue_request{
      c.hidden_size, c.hc_count, inject_binding.storage_type,
      inject != nullptr, has_inject, hc_state_.xn_half,
      projection_request.matrix_rows, normed, produce_q8, deferred.rows != 0,
      fused_projection, fused_raw_projection, fused_scalar_projection, false};
  lie_qwen_hc_epilogue_route epilogue_route{};
  (void)lie_qwen_hc_epilogue_route_make(&epilogue_request, &epilogue_route);
  if (MtpTracePosition() != UINT32_MAX && control_host_ != nullptr &&
      control_host_->position <= MtpTracePosition() &&
      MtpTracePosition() < control_host_->position + n_tokens) {
    std::fprintf(stderr,
        "LIE_MTP_HC_ROUTE rows=%u normed=%u q8=%u half=%u down=%u up=%u scalar=%u kind=%u pair=%u\n",
        n_tokens, static_cast<unsigned>(normed), static_cast<unsigned>(produce_q8),
        static_cast<unsigned>(hc_state_.xn_half),
        static_cast<unsigned>(m.down.type), static_cast<unsigned>(m.up.type),
        static_cast<unsigned>(fused_scalar_projection),
        static_cast<unsigned>(epilogue_route.kind),
        static_cast<unsigned>(exact_verify_pair));
  }
  const bool consume_deferred = epilogue_route.consume_deferred;
  if (deferred.rows != 0) {
    if (!lie_qwen_hc_norm_matches(&deferred, res, m.norm.f32(), n_tokens)) {
      lie_qwen_hc_norm_clear(&hc_state_.deferred);
      AssignError(error_msg, "deferred HC norm identity changed");
      return false;
    }
    if (!consume_deferred &&
        !ReconstructHcNorm(res, deferred.scales, deferred.gamma, s_.xn,
                           n_tokens, stream_)) {
      lie_qwen_hc_norm_clear(&hc_state_.deferred);
      AssignError(error_msg, "deferred HC norm reconstruction failed");
      return false;
    }
    // The local snapshot stays live through both same-stream consumers.
    lie_qwen_hc_norm_clear(&hc_state_.deferred);
  }
  if (fused_projection) {
    // The up projection writes x_half; keep its input in the gate buffer.
    if (!HcDownF16Gemm(m.down.data, s_.xn_q8t,
                       reinterpret_cast<__half*>(s_.hc_gate), n_tokens,
                       stream_)) {
      AssignError(error_msg, "fused HC down projection failed");
      return false;
    }
  } else {
    bool down_chain = false;
#if (defined(LIE_QWEN_HC_DOWN_CHAIN_ENABLED) && LIE_QWEN_HC_DOWN_CHAIN_ENABLED) || (defined(LIE_QWEN_HC_DOWN_CHAIN_DIAGNOSTIC) && LIE_QWEN_HC_DOWN_CHAIN_DIAGNOSTIC)
    static const bool down_chain_enabled = [] {
      const char* p = std::getenv("LIE_DIAG_HC_DOWN_CHAIN");
#if defined(LIE_QWEN_HC_DOWN_CHAIN_ENABLED) && LIE_QWEN_HC_DOWN_CHAIN_ENABLED
      return !p || std::strcmp(p, "1") == 0;
#else
      return p && std::strcmp(p, "1") == 0;
#endif
    }();
    if (down_chain_enabled &&
        lie_qwen_hc_down_chain_eligible(&projection_request, ordinary_prefill)) {
      // Same input-stage identity/cache as Dense's original F16 route.
      PrepareHalfInput(s_.xn, n_tokens, c.HcDim());
      const lie_qwen_hc_down_chain_bindings binding{
          m.down.data, s_.x_half, s_.lo, s_.hc_gate,
          std::size_t(m.down.rows) * m.down.cols * 2,
          std::size_t(n_tokens) * c.HcDim() * 2,
          std::size_t(n_tokens) * c.hc_low_rank * 4,
          std::size_t(n_tokens) * c.hc_low_rank * 2,
          n_tokens, c.hc_low_rank, c.HcDim(), c.hc_count};
#if defined(LIE_QWEN_HC_DOWN_FIXED_SURFACE_ENABLED) && LIE_QWEN_HC_DOWN_FIXED_SURFACE_ENABLED
      const bool enqueued=lie_hip_qwen_hc_down_fixed_surface(&binding,stream_);
#elif defined(LIE_QWEN_HC_DOWN_FIXED_SURFACE_MODEL_DIAGNOSTIC) && LIE_QWEN_HC_DOWN_FIXED_SURFACE_MODEL_DIAGNOSTIC
      static const bool fixed_surface_enabled=lie_kernel_variant_enabled(false,
          std::getenv("LIE_DIAG_HC_DOWN_FIXED_SURFACE"));
      const bool enqueued=fixed_surface_enabled
          ? lie_hip_qwen_hc_down_fixed_surface(&binding,stream_)
          : lie_hip_qwen_hc_down_silu_half(&binding,stream_);
#else
      const bool enqueued=lie_hip_qwen_hc_down_silu_half(&binding,stream_);
#endif
      if (!enqueued) {
        AssignError(error_msg, "fused HC down activation failed");
        return false;  // No fallback after an accepted device enqueue.
      }
      lie_gufo::observe_dense(m.down.lie_matrix_plan,
          static_cast<std::uint32_t>(m.down.type), m.down.cols, m.down.rows,
          n_tokens, prefill_phase, model_->max_half_cols(),
          LIE_QWEN_DENSE_HC_DOWN_SILU_HALF);
      down_chain = true;
    }
#endif
    if (!down_chain) {
    if (hc_state_.xn_half) {
      if (!W8A8Gemm(m.down.data, s_.xn_q8t, s_.lo, n_tokens, m.down.rows,
                    m.down.cols, stream_)) {
        AssignError(error_msg, "W8A8 mixer down projection failed");
        return false;
      }
    } else if (pair_candidate && lie_hip_qwen_hc_pair_down(
                   m.down.data, s_.xn, s_.lo, pair_plan.rows, stream_)) {
      // Same sixteen-wave reduction for each row; weights are read once.
    } else if (exact_verify_pair && n_tokens >= 2 && n_tokens <= 8) {
      // The serial AR reference rounds each F16 down projection in the
      // single-row small kernel. Keep that numerical route for both verifier
      // rows before applying the shared elementwise SiLU.
      for (std::uint32_t row = 0; row < n_tokens; ++row) {
        if (!Dense(m.down, s_.xn + static_cast<std::size_t>(row) * c.HcDim(),
                   s_.lo + static_cast<std::size_t>(row) * c.hc_low_rank,
                   1, error_msg)) {
          return false;
        }
      }
    } else if (!Dense(m.down, s_.xn, s_.lo, n_tokens, error_msg)) {
      return false;
    }
    SiluScale(s_.lo, 1.0F / static_cast<float>(c.hc_count),
              static_cast<std::size_t>(n_tokens) * c.hc_low_rank, stream_);
    if (fused_raw_projection) {
      // The full gate tensor is dead on this route. Its prefix holds the
      // same narrowed low-rank rows that the separate up GEMM would read.
      NarrowActivations(s_.lo, s_.hc_gate, false,
                        static_cast<std::size_t>(n_tokens) * c.hc_low_rank,
                        stream_);
    } else if (!fused_scalar_projection &&
               !Dense(m.up, s_.lo, s_.hc_gate, n_tokens, error_msg)) {
      return false;
    }
    }
  }
  const bool reused_materialized = lie_qwen_hc_inject_take(ticket, res,
      m.norm.f32(), s_.xn, has_inject ? m.inject.f32() : nullptr, inject,
      n_tokens, normed && !consume_deferred && epilogue_route.fused_inject &&
        epilogue_route.inject_parts == 3 &&
        (epilogue_route.kind == LIE_QWEN_HC_EPILOGUE_RAW_Q8 ||
         epilogue_route.kind == LIE_QWEN_HC_EPILOGUE_RAW_F16));
  const bool reused_deferred = lie_qwen_hc_deferred_inject_take(
      deferred_ticket, &deferred, has_inject ? m.inject.f32() : nullptr,
      inject, ordinary_prefill && normed && consume_deferred &&
        epilogue_route.fused_inject && epilogue_route.inject_parts == 3 &&
        epilogue_route.kind == LIE_QWEN_HC_EPILOGUE_DEFERRED);
  const bool reused_inject = reused_materialized || reused_deferred || use_q8_view;
  const bool fused_inject = epilogue_route.fused_inject && !reused_inject;
  const float* xn = s_.xn;
  // `mixed` is being rewritten: whatever the input caches held of it is
  // stale. The wide F16 route also emits the F16 and tiled Q8 copies the
  // projections that follow read.
  lie_qwen_stage_invalidate(&stage_cache_, LIE_QWEN_STAGE_Q8_TILED);
  lie_qwen_stage_invalidate(&stage_cache_, LIE_QWEN_STAGE_F16);
  bool parallel_mix=false;
#if defined(LIE_QWEN_HC_MIX_PARALLEL_DIAGNOSTIC) && LIE_QWEN_HC_MIX_PARALLEL_DIAGNOSTIC
  static const bool parallel_enabled=[] {
    const char* p=std::getenv("LIE_DIAG_HC_MIX_PARALLEL");
    return p && std::strcmp(p,"1")==0;
  }();
  const bool parallel_deferred=epilogue_route.kind==LIE_QWEN_HC_EPILOGUE_DEFERRED;
  const bool parallel_q8=epilogue_route.kind==LIE_QWEN_HC_EPILOGUE_RAW_Q8;
  if (!use_q8_view && parallel_enabled && lie_qwen_hmp_eligible(&projection_request,
        ordinary_prefill,parallel_deferred,parallel_q8,
        reused_inject && !fused_inject && epilogue_route.inject_parts==3)) {
    const std::size_t rows=n_tokens,dim=c.HcDim(),hidden=c.hidden_size;
    lie_qwen_hmp_binding b{n_tokens,parallel_deferred,parallel_q8,{}};
    b.span[LIE_QWEN_HMP_UP]={const_cast<void*>(m.up.data),
        std::size_t(m.up.rows)*m.up.cols*sizeof(__half)};
    b.span[LIE_QWEN_HMP_LOW]={s_.hc_gate,rows*c.hc_low_rank*sizeof(__half)};
    b.span[LIE_QWEN_HMP_NORM]={parallel_deferred?const_cast<float*>(res):s_.xn,
        rows*dim*sizeof(float)};
    if (parallel_deferred) {
      b.span[LIE_QWEN_HMP_SCALES]={deferred.scales,rows*4*sizeof(float)};
      b.span[LIE_QWEN_HMP_GAMMA]={const_cast<float*>(deferred.gamma),dim*sizeof(float)};
    }
    b.span[LIE_QWEN_HMP_MIX]={mixed,rows*hidden*sizeof(float)};
    b.span[LIE_QWEN_HMP_HALF]={s_.x_half,rows*hidden*sizeof(__half)};
    if (parallel_q8)
      b.span[LIE_QWEN_HMP_Q8]={s_.x_q8t,((rows+15)/16)*(hidden/32)*576};
    if (!lie_hip_qwen_hc_mix_parallel(&b,stream_)) {
      AssignError(error_msg,"parallel HC mixing failed");
      return false;  // An accepted enqueue must never retry the native branch.
    }
    parallel_mix=true;
  }
#endif
  if (parallel_mix) {
    lie_qwen_stage_publish(&stage_cache_,LIE_QWEN_STAGE_F16,mixed,n_tokens,c.hidden_size);
    if (epilogue_route.kind==LIE_QWEN_HC_EPILOGUE_RAW_Q8)
      lie_qwen_stage_publish(&stage_cache_,LIE_QWEN_STAGE_Q8_TILED,mixed,n_tokens,c.hidden_size);
  } else if (epilogue_route.kind == LIE_QWEN_HC_EPILOGUE_SCALAR_UP) {
    if (!(pair_candidate && lie_hip_qwen_hc_pair_up_mix(
              m.up.data, s_.lo, xn, fused_inject ? m.inject.f32() : nullptr,
              mixed, inject, nullptr, pair_plan.rows, stream_))) {
      // Preserve the scalar F32 gate/mix and ten-slice injection arithmetic.
      // The gate plane is dead; downstream input-cache identities stay invalid.
      for (std::uint32_t row = 0; row < n_tokens; ++row) {
        HcScalarUpMix(static_cast<const __half*>(m.up.data),
                      s_.lo + static_cast<std::size_t>(row) * c.hc_low_rank,
                      xn + static_cast<std::size_t>(row) * c.HcDim(),
                      fused_inject ? m.inject.f32() : nullptr,
                      mixed + static_cast<std::size_t>(row) * c.hidden_size,
                      inject == nullptr ? nullptr :
                          inject + static_cast<std::size_t>(row) * c.hc_count *
                                       HcInjectParts(c.hidden_size),
                      stream_, nullptr);
      }
    }
  } else if (epilogue_route.kind == LIE_QWEN_HC_EPILOGUE_HALF_FUSED ||
             epilogue_route.kind == LIE_QWEN_HC_EPILOGUE_HALF) {
    if (epilogue_route.kind == LIE_QWEN_HC_EPILOGUE_HALF_FUSED) {
      if (!HcMixF16Gemm(m.up.data, reinterpret_cast<const __half*>(s_.hc_gate),
                        s_.xn_half, fused_inject ? m.inject.f32() : nullptr,
                        mixed, static_cast<__half*>(s_.x_half), s_.x_q8t,
                        inject, n_tokens, c.hidden_size, c.hc_low_rank,
                        stream_)) {
        AssignError(error_msg, "fused HC projection failed");
        return false;
      }
    } else {
      HcMixEpilogueVec4F16(s_.xn_half, s_.hc_gate,
                           fused_inject ? m.inject.f32() : nullptr, mixed,
                           extras ? static_cast<__half*>(s_.x_half) : nullptr,
                           extras ? s_.x_q8t : nullptr, inject, n_tokens,
                           c.hidden_size, stream_);
    }
    if (extras) {
      lie_qwen_stage_publish(&stage_cache_, LIE_QWEN_STAGE_F16, mixed, n_tokens, c.hidden_size);
      lie_qwen_stage_publish(&stage_cache_, LIE_QWEN_STAGE_Q8_TILED, mixed, n_tokens, c.hidden_size);
    }
  } else if (epilogue_route.kind == LIE_QWEN_HC_EPILOGUE_DEFERRED) {
    bool lie_panel_handled=false;
#if LIE_QWEN_HC_UP_PANEL_MODEL_ENABLED
    if(!LieHcUpPanelMix(m,nullptr,res,mixed,inject,n_tokens,ordinary_prefill,
        fused_inject,deferred.scales,deferred.gamma,&lie_panel_handled,error_msg))return false;
#endif
    if (!lie_panel_handled && !HcMixDeferredNorm(
            m.up.data, reinterpret_cast<const __half*>(s_.hc_gate), res,
            fused_inject ? m.inject.f32() : nullptr, mixed,
            static_cast<__half*>(s_.x_half), inject, n_tokens, c.hidden_size,
            c.hc_low_rank, stream_, deferred.scales, deferred.gamma)) {
      AssignError(error_msg, "deferred raw F16 HC projection failed");
      return false;
    }
    lie_qwen_stage_publish(&stage_cache_, LIE_QWEN_STAGE_F16, mixed, n_tokens, c.hidden_size);
  } else if (epilogue_route.kind == LIE_QWEN_HC_EPILOGUE_RAW_Q8) {
    // The FFN shared gate/up reads these exact mixed rows next. Reuse the
    // existing Q8 epilogue; publish its identity only after both launches pass.
    if (use_q8_view) {
      bool lie_panel_handled=false;
#if LIE_QWEN_HC_UP_PANEL_MODEL_ENABLED
      if(!LieHcUpPanelMix(m,&view_binding,res,mixed,inject,n_tokens,ordinary_prefill,
          false,nullptr,nullptr,&lie_panel_handled,error_msg))return false;
#endif
      if (!lie_panel_handled && !lie_hip_qwen_hc_q8_norm_view_mix(&view_binding,stream_)) {
        AssignError(error_msg,"HC normalized-view Q8 publication failed");
        return false;
      }
    } else if (!HcMixRawQ8F16Gemm(m.up.data,
                           reinterpret_cast<const __half*>(s_.hc_gate), xn,
                           fused_inject ? m.inject.f32() : nullptr, mixed,
                           static_cast<__half*>(s_.x_half), s_.x_q8t, inject,
                           n_tokens, c.hidden_size, c.hc_low_rank, stream_)) {
      AssignError(error_msg, "fused raw HC Q8 producer failed");
      return false;
    }
    lie_qwen_stage_publish(&stage_cache_, LIE_QWEN_STAGE_F16, mixed, n_tokens, c.hidden_size);
    lie_qwen_stage_publish(&stage_cache_, LIE_QWEN_STAGE_Q8_TILED, mixed, n_tokens, c.hidden_size);
  } else if (epilogue_route.kind == LIE_QWEN_HC_EPILOGUE_RAW_F16) {
    if (!HcMixRawF16Gemm(m.up.data, reinterpret_cast<const __half*>(s_.hc_gate),
                         xn, fused_inject ? m.inject.f32() : nullptr, mixed,
                         static_cast<__half*>(s_.x_half), inject, n_tokens,
                         c.hidden_size, c.hc_low_rank, stream_)) {
      AssignError(error_msg, "fused raw F16 HC projection failed");
      return false;
    }
    lie_qwen_stage_publish(&stage_cache_, LIE_QWEN_STAGE_F16, mixed, n_tokens, c.hidden_size);
  } else if (epilogue_route.kind == LIE_QWEN_HC_EPILOGUE_VEC4) {
    HcMixEpilogueVec4(xn, s_.hc_gate, fused_inject ? m.inject.f32() : nullptr,
                      mixed, inject, n_tokens, c.hidden_size, c.hc_count,
                      stream_);
  } else {
    HcMixEpilogue(xn, s_.hc_gate, fused_inject ? m.inject.f32() : nullptr,
                  mixed, inject, n_tokens, c.hidden_size, c.hc_count, stream_);
  }
  hc_state_.inject_parts = epilogue_route.inject_parts;
  if (epilogue_route.needs_inject_projection && !reused_inject) {
    // A quantized inject projection (the draft block's) reads an F32 norm;
    // on the wide route the combine only produced F16, so norm again.
    if (epilogue_route.refresh_f32_for_inject) {
      RmsNormRows(res, m.norm.f32(), s_.xn, n_tokens, c.HcDim(), c.hc_count,
                  c.rms_eps, stream_);
    }
    if (!Dense(m.inject, xn, inject, n_tokens, error_msg)) {
      return false;
    }
  }
  return true;
}

bool Executor::PleFetch(Session& session, std::span<const std::int32_t> tokens,
                        bool speculative, std::string* error_msg) const {
  if (ple_pending_ && !WaitPle(error_msg)) {
    return false;
  }
  const Config& c = config();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  // Only proper prefixes need snapshots; the full batch keeps its live state.
  if (speculative) {
    for (std::uint32_t i = 0; i < n; ++i) {
      HashNgramRows(c, session.ngram_, tokens.subspan(i, 1),
                    std::span<std::uint32_t>(
                        host_rows_.data() + i * c.ple_heads, c.ple_heads));
      if (i + 1 < n) {
        session.ngram_snapshots_[i] = session.ngram_;
      }
    }
  } else {
    HashNgramRows(c, session.ngram_, tokens,
                  std::span<std::uint32_t>(host_rows_.data(), n * c.ple_heads));
  }
  ple_pending_ = ngram_->StartRead(
      std::span<const std::uint32_t>(host_rows_.data(), n * c.ple_heads),
      std::span<float>(host_emb_,
                       static_cast<std::size_t>(n) * c.PleEmbeddingDim()));
  if (!ple_pending_) {
    AssignError(error_msg, "n-gram table read could not start");
  }
  return ple_pending_;
}

bool Executor::WaitPle(std::string* error_msg) const {
  const bool ok = ple_pending_ && ngram_->WaitRead();
  ple_pending_ = false;
  if (!ok) {
    AssignError(error_msg, "n-gram table read failed");
  }
  return ok;
}

bool Executor::Ple(const DeviceLayer& l, Session& session, std::uint32_t n,
                   float* res, bool speculative, std::string* error_msg,
                   bool embeddings_ready,
                   std::uint32_t snapshot_offset) const {
  const Config& c = config();
  const std::size_t emb_count =
      static_cast<std::size_t>(n) * c.PleEmbeddingDim();
  if (!embeddings_ready &&
      (!WaitPle(error_msg) ||
       !Check(hipMemcpyAsync(s_.ple_emb, host_emb_, emb_count * sizeof(float),
                             hipMemcpyHostToDevice, stream_),
              "n-gram upload", error_msg))) {
    return false;
  }
  const std::uint32_t hc_dim = c.HcDim();
  const std::uint32_t trace_pos = control_host_->position + snapshot_offset;
  if (!TraceMtpStage(c, s_.ple_emb, n, trace_pos, 7000, false,
                     stream_, error_msg, c.PleEmbeddingDim())) return false;
  Q8Input emb;
  if (!Quantize(s_.ple_emb, n, c.PleEmbeddingDim(), &emb, error_msg) ||
      !Dense(l.ple_key, emb, s_.ple_key, error_msg) ||
      !Dense(l.ple_value, emb, s_.ple_value, error_msg)) {
    return false;
  }
  RmsNormRows(s_.ple_key, l.ple_norm_key.f32(), s_.ple_key, n, hc_dim,
              c.hc_count, c.rms_eps, stream_);
  RmsNormRows(res, l.ple_norm_query.f32(), s_.ple_query, n, hc_dim, c.hc_count,
              c.rms_eps, stream_);
  if (!TraceMtpStage(c, s_.ple_key, n, trace_pos, 7001, false, stream_, error_msg, hc_dim) ||
      !TraceMtpStage(c, s_.ple_query, n, trace_pos, 7002, false, stream_, error_msg, hc_dim) ||
      !TraceMtpStage(c, s_.ple_value, n, trace_pos, 7003, false, stream_, error_msg, c.hidden_size)) return false;
  PleGate(s_.ple_key, s_.ple_query, s_.ple_value, s_.ple_gated, n,
          c.hidden_size, c.hc_count, stream_);
  RmsNormRows(s_.ple_gated, l.ple_norm_conv.f32(), s_.ple_norm, n, hc_dim,
              c.hc_count, c.rms_eps, stream_);
  if (!TraceMtpStage(c, s_.ple_norm, n, trace_pos, 7004, false, stream_, error_msg, hc_dim) ||
      !TraceMtpStage(c, session.ple_history_, 1, trace_pos, 7005, false,
                     stream_, error_msg, c.PleConvHistory() * hc_dim)) return false;
  RollbackRows ple_snapshots{};
  if (speculative) {
    for (std::size_t row = 0; row + snapshot_offset <
                              std::size(ple_snapshots.rows); ++row) {
      ple_snapshots.rows[row] =
          session.ple_snapshots_.rows[row + snapshot_offset];
    }
  }
  PleConv(s_.ple_norm, l.ple_conv1d.f32(), session.ple_history_,
          s_.ple_history_scratch, s_.ple_conv, ple_snapshots, n, hc_dim,
          c.ple_conv_kernel, c.ple_ngram_size, stream_);
  if (!TraceMtpStage(c, s_.ple_conv, n, trace_pos, 7006, false, stream_, error_msg, hc_dim)) return false;
  PleInject(res, s_.ple_gated, s_.ple_conv,
            static_cast<std::size_t>(n) * hc_dim, stream_);
  if (!TraceMtpStage(c, res, n, trace_pos, 7007, false, stream_, error_msg, hc_dim)) return false;
  return true;
}

bool Executor::LinearAttention(const DeviceLayer& l, Session::LinearState& s,
                               const float* x, float* out,
                               std::uint32_t n_tokens, bool speculative,
                               std::string* error_msg, bool projections_ready,
                               bool project_output, bool ordinary_input_decode) const {
  const Config& c = config();
  const std::uint32_t channels = c.SsmConvChannels();
  const float* qkv = s_.qkv;
  const float* z = s_.z;
  std::uint32_t qkv_stride = channels;
  std::uint32_t z_stride = c.SsmValueDim();
  const lie_qwen_gdn_host_request gdn_request{
      !l.ssm_in.empty(), projections_ready, speculative, MatrixRows(n_tokens),
      n_tokens, options_.max_batch,
      static_cast<std::uint32_t>(l.ssm_out.type), l.ssm_out.rows,
      l.ssm_out.cols, project_output};
  const auto gdn_route = lie_qwen_gdn_host_route_make(gdn_request);
  bool convolved = false;
  if (!l.ssm_in.empty()) {
    // Wide prefill convolves QKV in the projection's LDS tile. The raw
    // boundary rows remain available for the rolling history update.
    if (gdn_route.probe_convolved_f16 &&
        DenseF16Route(l.ssm_in, n_tokens)) {
      PrepareHalfInput(x, n_tokens, l.ssm_in.cols);
      convolved = DenseF16SsmGemm(
          l.ssm_in.data, static_cast<const __half*>(s_.x_half),
          l.ssm_conv1d.f32(), s.conv_state, s_.qkvz, s_.conv_scratch, n_tokens,
          l.ssm_in.rows, l.ssm_in.cols, channels, c.ssm_conv_kernel, stream_);
    }
    if (!projections_ready && !convolved &&
        !Dense(l.ssm_in, x, s_.qkvz, n_tokens, error_msg, ordinary_input_decode)) {
      return false;
    }
    qkv = s_.qkvz;
    z = s_.qkvz + channels;
    qkv_stride = z_stride = l.ssm_in.rows;
  } else if (!projections_ready) {
    Q8Input xq;
    if (!Quantize(x, n_tokens, c.hidden_size, &xq, error_msg) ||
        !Dense(l.ssm_qkv, xq, s_.qkv, error_msg) ||
        !Dense(l.ssm_gate, xq, s_.z, error_msg)) {
      return false;
    }
  }
  if (!projections_ready &&
      !Dense(l.ssm_alpha_beta, x, s_.alpha_beta, n_tokens, error_msg)) {
    return false;
  }
  // Keep the same activation precision across prefill chunk boundaries.
  // The F16 epilogue reuses the F32 output allocation. Switching this
  // projection to Q8 for a short tail changes every subsequent layer.
  const bool half_output = gdn_route.half_output;
  auto* out_half =
      half_output ? reinterpret_cast<__half*>(s_.gdn_out) : nullptr;
  GatedDeltaNet(qkv, qkv_stride, z, z_stride, s_.alpha_beta, l.ssm_conv1d.f32(),
                l.ssm_a.f32(), l.ssm_dt.f32(), l.ssm_norm.f32(), s.conv_state,
                s_.conv_scratch, s_.qn, s_.kn, s_.gdn_raw, s.state, s_.gdn_out,
                gdn_route.tiled && !half_output ? s_.x_q8t : nullptr,
                speculative ? s.state_snapshots : RollbackRows{},
                speculative ? s.conv_snapshots : RollbackRows{}, n_tokens,
                c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim,
                c.ssm_conv_kernel, gdn_route.row_split,
                convolved, c.rms_eps, stream_, out_half);
  if (gdn_route.output == LIE_QWEN_GDN_OUTPUT_SKIP) {
    return true;
  }
  if (gdn_route.output == LIE_QWEN_GDN_OUTPUT_HALF) {
    if (!DenseF16Gemm(l.ssm_out.data, out_half, out, n_tokens, l.ssm_out.rows,
                      l.ssm_out.cols, stream_)) {
      AssignError(error_msg, "SSM output F16 GEMM failed");
      return false;
    }
    return true;
  }
  if (gdn_route.output == LIE_QWEN_GDN_OUTPUT_Q8) {
    lie_qwen_stage_invalidate(&stage_cache_, LIE_QWEN_STAGE_Q8_TILED);
    if (!W8A8Gemm(l.ssm_out.data, s_.x_q8t, out, n_tokens, l.ssm_out.rows,
                  l.ssm_out.cols, stream_)) {
      AssignError(error_msg, "W8A8 GEMM failed");
      return false;
    }
    return true;
  }
  return Dense(l.ssm_out, s_.gdn_out, out, n_tokens, error_msg);
}

bool Executor::Attention(const DeviceLayer& l, Session::AttentionState& s,
                         const float* x, float* out, std::uint32_t n_tokens,
                         const std::uint32_t* pos,
                         const std::uint32_t* first_block,
                         std::uint32_t start_pos, std::uint32_t pool_grid,
                         std::uint32_t max_context, bool sparse,
                         std::string* error_msg, bool last_only,
                         bool projections_ready, bool project_output, bool indexer_ready,
                         bool ordinary_input_decode,
                         bool ordinary_indexer_prefill) const {
  const Config& c = config();
  const std::uint32_t kv_row = c.AttentionKvDim();
  const std::uint32_t index_capacity =
      IndexerCapacity(c, options_.max_batch, max_context);
  bool prepared = false;
  if (!l.attn_qkv.empty()) {
    const lie_qwen_fused_qkv_request fused_request{
        {static_cast<std::uint32_t>(l.attn_qkv.type), l.attn_qkv.cols,
         l.attn_qkv.rows, n_tokens, prefill_phase, model_->max_half_cols()},
        static_cast<std::uint32_t>(options_.max_batch),
        c.num_heads, c.num_kv_heads, c.head_dim, c.rotary_dim,
        projections_ready};
    const bool fused_projection =
        lie_qwen_attention_fused_qkv_select(&fused_request);
    if (fused_projection) {
      PrepareHalfInput(x, n_tokens, l.attn_qkv.cols);
#if (defined(LIE_QWEN_ATTENTION_FIXED_SURFACE_ENABLED) && LIE_QWEN_ATTENTION_FIXED_SURFACE_ENABLED) || \
    (defined(LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC) && LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC)
#if defined(LIE_QWEN_ATTENTION_FIXED_SURFACE_ENABLED) && LIE_QWEN_ATTENTION_FIXED_SURFACE_ENABLED
      constexpr bool attention_fixed_surface_enabled = true;
#else
      static const bool attention_fixed_surface_enabled = lie_kernel_variant_enabled(
          false, std::getenv("LIE_DIAG_ATTENTION_FIXED_SURFACE"));
#endif
      // This is the existing ordinary-session phase gate, independent of
      // whether an indexer optimization is enabled. No native retry on failure.
      if (attention_fixed_surface_enabled &&
          lie_qwen_attention_fixed_surface_select(&fused_request, ordinary_indexer_prefill)) {
        const lie_qwen_attention_projection_output output{
            l.attn_q_norm.f32(), l.attn_k_norm.f32(), s_.q, s_.attn_gate,
            s.k_cache, s.v_cache, pos, c.rope_theta, c.rms_eps, s.rope};
        prepared = lie_hip_qwen_f16_attention_fixed_surface(
            l.attn_qkv.data, s_.x_half, &output, n_tokens, stream_);
      } else
#endif
      {
      prepared = AttentionF16Gemm(
          l.attn_qkv.data, static_cast<const __half*>(s_.x_half),
          l.attn_q_norm.f32(), l.attn_k_norm.f32(), s_.q, s_.attn_gate,
          s.k_cache, s.v_cache, n_tokens, pos, c.rope_theta, c.rms_eps, stream_,
          s.rope);
      }
      if (!prepared) {
        AssignError(error_msg, "fused attention projection failed");
        return false;
      }
    } else {
      if (!projections_ready &&
          !Dense(l.attn_qkv, x, s_.qg, n_tokens, error_msg, ordinary_input_decode)) {
        return false;
      }
      prepared = PrepareAttention(
          s_.qg, l.attn_qkv.rows, l.attn_q_norm.f32(), l.attn_k_norm.f32(),
          s_.q, s_.attn_gate, s.k_cache, s.v_cache, n_tokens, c.num_heads,
          c.num_kv_heads, c.head_dim, c.rotary_dim, pos, c.rope_theta,
          c.rms_eps, stream_, s.rope, prefill_phase);
      if (!prepared) {
        UnpackQGate(s_.qg, l.attn_qkv.rows, s_.q, s_.attn_gate, s_.k, s_.v,
                    n_tokens, c.num_heads, c.head_dim, kv_row, stream_);
      }
    }
  } else {
    Q8Input xq;
    if (!projections_ready &&
        (!Quantize(x, n_tokens, c.hidden_size, &xq, error_msg) ||
         !Dense(l.attn_q, xq, s_.qg, error_msg) ||
         !Dense(l.attn_k, xq, s_.k, error_msg) ||
         !Dense(l.attn_v, xq, s_.v, error_msg))) {
      return false;
    }
    UnpackQGate(s_.qg, 2 * c.AttentionQDim(), s_.q, s_.attn_gate, nullptr,
                nullptr, n_tokens, c.num_heads, c.head_dim, 0, stream_);
  }
  if (!prepared) {
    RmsNormRows(s_.q, l.attn_q_norm.f32(), s_.q, n_tokens * c.num_heads,
                c.head_dim, 1, c.rms_eps, stream_);
    RmsNormRows(s_.k, l.attn_k_norm.f32(), s_.k, n_tokens * c.num_kv_heads,
                c.head_dim, 1, c.rms_eps, stream_);
    Rope(s_.q, n_tokens, c.num_heads, c.head_dim, c.rotary_dim, pos,
         c.rope_theta, stream_, s.rope);
    Rope(s_.k, n_tokens, c.num_kv_heads, c.head_dim, c.rotary_dim, pos,
         c.rope_theta, stream_, s.rope);
    StoreKv(s_.k, s.k_cache, n_tokens, kv_row, pos, stream_);
    StoreKv(s_.v, s.v_cache, n_tokens, kv_row, pos, stream_);
  }

  // Raw keys survive only until pooling. The ring holds the initial
  // pre-budget backlog and a batch, independently for trunk and predictor.
  if (s.index_k != nullptr) {
    if (!indexer_ready && !Dense(l.indexer_k, x, s_.ik, n_tokens, error_msg)) {
      return false;
    }
    StoreRows(s_.ik, s.index_k, n_tokens, c.indexer_head_dim, pos,
              index_capacity, stream_);
  }
  // Materialize complete DS4 block history even before sparse selection.
    PoolIndexerBlocks(s.index_k, l.indexer_k_norm.f32(), s.block_k, first_block,
                      pos, n_tokens, pool_grid, c.compress_ratio,
                      c.indexer_head_dim, c.rotary_dim, c.rope_theta, c.rms_eps,
                      index_capacity, stream_, s.rope);
  const auto attention_route = lie_qwen_attention_host_route_make(
      n_tokens, max_context, c.compress_ratio, prefill_phase, sparse,
      last_only);
  const std::uint32_t* mask = nullptr;
  if (sparse) {
    if (!Dense(l.indexer_q, x, s_.iq, n_tokens, error_msg)) {
      return false;
    }
    RmsNormRows(s_.iq, l.indexer_q_norm.f32(), s_.iq,
                n_tokens * c.indexer_heads, c.indexer_head_dim, 1, c.rms_eps,
                stream_);
    Rope(s_.iq, n_tokens, c.indexer_heads, c.indexer_head_dim, c.rotary_dim,
         pos, c.rope_theta, stream_, s.rope);
    // Align score rows to full cache lines. The selector still considers
    // only complete causal blocks, so padding cannot change the ranking.
    // Catch-up consumes only the final attention tile. Keep all its query
    // masks (sparse attention packs four queries; dense tiles hold sixteen)
    // but avoid scoring the unused prefix against the complete context.
    for (std::uint32_t t0 = attention_route.first_query;
         t0 < n_tokens; t0 += select_chunk_) {
      const std::uint32_t n = std::min(select_chunk_, n_tokens - t0);
#if (defined(LIE_QWEN_INDEXER_FLOAT_CARRY_ENABLED) && LIE_QWEN_INDEXER_FLOAT_CARRY_ENABLED) || (defined(LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC) && LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC)
      const lie_qwen_indexer_pair_request pair_request{
          n_tokens,start_pos,n,t0,c.indexer_heads,c.indexer_head_dim,
          c.compress_ratio,c.indexer_top_k/c.compress_ratio,
          mask_words_,attention_route.max_blocks,
          IndexerFloatCarryEnabled(),true,ordinary_indexer_prefill,!prefill_phase};
      if (lie_qwen_indexer_float_carry_select(&pair_request)) {
        const lie_qwen_indexer_pair_binding binding{
            s_.iq+static_cast<std::size_t>(t0)*c.indexer_heads*c.indexer_head_dim,
            s.block_k,s_.mask+static_cast<std::size_t>(t0)*mask_words_,s_.scores,pos,
            static_cast<std::size_t>(n)*c.indexer_heads*c.indexer_head_dim*4,
            static_cast<std::size_t>(attention_route.max_blocks)*c.indexer_head_dim*2,
            static_cast<std::size_t>(n)*mask_words_*4,
            static_cast<std::size_t>(n)*attention_route.max_blocks*4,
            n,t0,c.compress_ratio,c.indexer_top_k/c.compress_ratio,
            mask_words_,attention_route.max_blocks};
        if (!lie_hip_qwen_indexer_float_carry(&binding,stream_)) {
          AssignError(error_msg,"indexer float-carry binding refused");
          return false; // Accepted work must never retry another producer.
        }
      } else
#endif
      {
      SelectBlocks(s_.iq + static_cast<std::size_t>(t0) * c.indexer_heads *
                               c.indexer_head_dim,
                   s.block_k,
                   s_.mask + static_cast<std::size_t>(t0) * mask_words_,
                   s_.scores, n, pos, t0, c.indexer_heads, c.indexer_head_dim,
                   c.compress_ratio, c.indexer_top_k / c.compress_ratio,
                   mask_words_, attention_route.max_blocks, stream_);
      }
    }
    mask = s_.mask;
  }
  // Wide batches run the fused WMMA kernel (never inside a graph: the kv
  // extent is a host value), output gate included, skipping the key tiles
  // no query of a block selected; the per-token kernel covers the rest.
  if (last_only && !Check(hipMemsetAsync(s_.ctx, 0,
                                         static_cast<std::size_t>(n_tokens) *
                                             c.AttentionQDim() * sizeof(float),
                                         stream_),
                          "draft attention output initialization", error_msg)) {
    return false;
  }
  lie_attention_refusal refusal = LIE_ATTENTION_REFUSAL_NONE;
#if LIE_ATTENTION_DISPATCH_STATS
  auto* observer = prefill_phase ? lie_attention_dispatch_ : nullptr;
#else
  lie_attention_dispatch_counter* observer = nullptr;
#endif
  bool wmma_complete = false;
#if defined(LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC) && LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC
  const lie_qwen_attention_model_request tagged_request{
      n_tokens, start_pos, c.num_heads, c.num_kv_heads, c.head_dim,
      c.compress_ratio, mask_words_, options_.max_batch, max_context,
      mask != nullptr, last_only, ordinary_indexer_prefill};
  if (attention_route.prefer_wmma &&
      lie_qwen_attention_tagged_model_eligible(&tagged_request)) {
    static const bool tagged_enabled = [] {
      const char* value = std::getenv("LIE_DIAG_ATTENTION_QK_TAGGED");
      return value && std::strcmp(value, "1") == 0;
    }();
    // Active-prefix loans stay within the existing scratch/context owners.
    // The C17 request checks their row/capacity bounds before this construction.
    const std::size_t query_bytes =
        static_cast<std::size_t>(n_tokens) * c.AttentionQDim() * sizeof(float);
    const std::size_t kv_bytes =
        (static_cast<std::size_t>(start_pos) + n_tokens) * kv_row * sizeof(__half);
    const lie_qwen_attention_view view{
        s_.q, s_.attn_gate, s.k_cache, s.v_cache, mask, s_.ctx,
        query_bytes, query_bytes, kv_bytes, kv_bytes,
        static_cast<std::size_t>(n_tokens) * mask_words_ * sizeof(std::uint32_t),
        query_bytes, n_tokens, start_pos, mask_words_, last_only};
    if (!lie_qwen_attention_tagged_model_submit(&tagged_request, &view, tagged_enabled, stream_)) {
      AssignError(error_msg, "attention compact-tag binding or submission failed");
      return false; // Accepted work must not retry another producer.
    }
    wmma_complete = true;
  } else
#endif
  {
    wmma_complete = attention_route.prefer_wmma &&
        WmmaCausalAttention(s_.q, s_.attn_gate, s.k_cache, s.v_cache, mask,
                            mask_words_, s_.ctx, n_tokens, start_pos, c.num_heads,
                            c.num_kv_heads, c.head_dim, c.compress_ratio, stream_,
                            last_only, observer ? &refusal : nullptr);
  }
  if (wmma_complete) {
    if (observer) (void)lie_attention_dispatch_record(observer,
        mask ? LIE_ATTENTION_MATRIX_SPARSE : LIE_ATTENTION_MATRIX_DENSE,
        n_tokens, mask ? mask_words_ : 0, LIE_ATTENTION_REFUSAL_NONE);
    return !project_output ||
           Dense(l.attn_out, s_.ctx, out, n_tokens, error_msg);
  }
  if (observer) (void)lie_attention_dispatch_record(observer,
      mask ? LIE_ATTENTION_SCALAR_SPARSE : LIE_ATTENTION_SCALAR_DENSE,
      n_tokens, mask ? mask_words_ : 0, refusal);
  // Narrow batches split each row's key tiles over kAttnSplits blocks so a
  // decode step at depth fills the device.
  const bool split = attention_route.split_scalar;
  rocm::Attention(s_.q, s.k_cache, s.v_cache, mask, mask_words_, s_.ctx,
                  split ? s_.attn_partials : nullptr, kAttnSplits, n_tokens,
                  pos, c.num_heads, c.num_kv_heads, c.head_dim,
                  c.compress_ratio, stream_);
  SigmoidMul(s_.ctx, s_.attn_gate,
             static_cast<std::size_t>(n_tokens) * c.AttentionQDim(), stream_);
  return !project_output || Dense(l.attn_out, s_.ctx, out, n_tokens, error_msg);
}

bool Executor::MoePrepare(const DeviceLayer& l, const float* x,
                          std::uint32_t n_tokens, std::string* error_msg,
                          bool router_ready, bool shared_ready, bool topk_ready) const {
  const Config& c = config();
  const std::uint32_t used = c.num_experts_used;
  // Router logits and the shared-expert gate come out of one GEMM.
  if (!router_ready && !Dense(l.router, x, s_.router, n_tokens, error_msg)) {
    return false;
  }
  if (!topk_ready)
    RouterTopK(s_.router, c.num_experts + 1, s_.ids, s_.weights, n_tokens,
               c.num_experts, used, stream_);
  if (ExpertMatrixRows(n_tokens)) {
    ExpertCounts(s_.ids, s_.expert_counts, n_tokens, c.num_experts, used,
                 stream_);
    if (!Check(hipMemcpyAsync(counts_host_, s_.expert_counts,
                              c.num_experts * sizeof(std::uint32_t),
                              hipMemcpyDeviceToHost, stream_),
               "expert counts download", error_msg) ||
        !Check(hipEventRecord(counts_ready_, stream_), "expert counts event",
               error_msg)) {
      return false;
    }
  }
  return shared_ready || MoeShared(l, x, n_tokens, error_msg);
}

bool Executor::MoeShared(const DeviceLayer& l, const float* x,
                         std::uint32_t n_tokens, std::string* error_msg) const {
  // Independent of routing. Keep the original quantization, fused SiLU,
  // down projection and pending-half lifetime in one implementation.
  hc_state_.shared_half_ready = false;
  if (!GatedDense(l.shexp_up, l.shexp_gate, x, s_.shexp_up, n_tokens,
                  &l.shexp_down, error_msg)) {
    return false;
  }
  if (lie_qwen_hc_take_shared_half(&hc_state_)) {
    if (!DenseF16Gemm(l.shexp_down.data, s_.shexp_half, s_.shexp_out, n_tokens,
                      l.shexp_down.rows, l.shexp_down.cols, stream_)) {
      AssignError(error_msg, "shared expert F16 GEMM failed");
      return false;
    }
  } else if (!Dense(l.shexp_down, s_.shexp_up, s_.shexp_out, n_tokens,
                    error_msg)) {
    return false;
  }
  return true;
}

bool Executor::Moe(const DeviceLayer& l, const float* x, float* out,
                   std::uint32_t n_tokens, std::string* error_msg,
                   bool last_only, const lie_qwen_iq2_prefill_scope* iq2_scope) const {
  const Config& c = config();
  if (!MoePrepare(l, x, n_tokens, error_msg)) return false;
  if (last_only && l.ffn_gate_exps.type == GgmlType::kQ8_0 &&
      l.ffn_up_exps.type == GgmlType::kQ8_0 &&
      l.ffn_down_exps.type == GgmlType::kQ8_0) {
    // Catch-up retains only the final predictor residual. Keep the router
    // and shared-expert shapes, then run its routed experts with the same
    // tiled quantization and accumulation as the complete prompt batch.
    const auto base = s_;
    UseScratch(RowScratch(base, n_tokens - 1));
    PrefillPhase phase(true);
    try {
      const std::size_t offset =
          static_cast<std::size_t>(n_tokens - 1) * c.hidden_size;
      const bool ok = MoeExperts(l, x + offset, out + offset, 1, error_msg);
      UseScratch(base);
      return ok;
    } catch (...) {
      UseScratch(base);
      throw;
    }
  }
  return MoeExperts(l, x, out, n_tokens, error_msg, false, false,
                    iq2_scope);
}

// The exact verifier shares only the bit-qualified IQ2 gate/up stage.
// Router and shared reuse are separately qualified opt-ins. Fixed
// four-row Q2 down and epilogue retain their existing arithmetic. Scratch publication remains ordered
// on the executor stream; every return and exception restores its row view.
bool Executor::MoeExactGroupedGate(const DeviceLayer& l,
                                  std::uint32_t rows,
                                  std::string* error_msg) const {
  const auto base = s_;
  const char* router_option = std::getenv("LIE_QWEN_MTP_ROUTER_ROWS");
  const bool router_ready = router_option && std::strcmp(router_option, "1") == 0 &&
      lie_qwen_router_rows_candidate(static_cast<std::uint32_t>(l.router.type),
          l.router.cols, l.router.rows, rows, prefill_phase);
  // Reuse the original F16 weights across exact verifier rows. The existing
  // row scratch offsets preserve each router/shared-gate output for the
  // unchanged per-row top-k and shared expert on this same stream.
  if (router_ready && !Dense(l.router, base.mixed, base.router, rows, error_msg))
    return false;
  const lie_qwen_gated_dense_request shared_request{
      {static_cast<std::uint32_t>(l.shexp_up.type), l.shexp_up.cols, l.shexp_up.rows},
      {static_cast<std::uint32_t>(l.shexp_gate.type), l.shexp_gate.cols, l.shexp_gate.rows},
      {static_cast<std::uint32_t>(l.shexp_down.type), l.shexp_down.cols, l.shexp_down.rows},
      rows, static_cast<std::uint32_t>(options_.max_batch), model_->max_half_cols(),
      prefill_phase, true};
  const char* shared_option = std::getenv("LIE_QWEN_MTP_SHARED_ROWS");
  const bool shared_ready = shared_option && std::strcmp(shared_option, "1") == 0 &&
      lie_qwen_shared_rows_candidate(&shared_request);
  // Shared outputs have independent row slices. Quantization slots remain
  // single-consumer on stream_; all inputs are consumed before row views
  // and the later grouped routed-expert preparation reuse those slots.
  if (shared_ready && !MoeShared(l, base.mixed, rows, error_msg)) return false;
  const Config& c = config();
  lie_qwen_token_shape topk_shape{};
  topk_shape.rows = rows;
  topk_shape.experts = c.num_experts;
  topk_shape.used = c.num_experts_used;
  topk_shape.stride = c.num_experts + 1;
  const char* topk_option = std::getenv("LIE_QWEN_MTP_TOPK_ROWS");
  // All router rows must be ready before one original block per row is queued.
  // IDs/weights retain their row slices; counts and expert epilogues remain
  // in the original per-row order on the same stream.
  const bool topk_ready = router_ready && topk_option &&
      std::strcmp(topk_option, "1") == 0 &&
      lie_qwen_router_topk_rows_candidate(&topk_shape,
          static_cast<std::uint32_t>(options_.max_batch), prefill_phase);
  if (topk_ready)
    RouterTopK(base.router, topk_shape.stride, base.ids, base.weights, rows,
               c.num_experts, c.num_experts_used, stream_);
  try {
    for (std::uint32_t row = 0; row < rows; ++row) {
      UseScratch(RowScratch(base, row));
      if (!MoePrepare(l, s_.mixed, 1, error_msg, router_ready, shared_ready, topk_ready)) {
        UseScratch(base);
        return false;
      }
    }
    UseScratch(base);
    if (!GatedExperts(l.ffn_gate_exps, l.ffn_up_exps, s_.mixed, s_.ids,
                       s_.gate_e, rows, config().num_experts_used, error_msg))
      return false;
    const char* exact_down = std::getenv("LIE_QWEN_MTP_EXACT_DOWN");
    const bool down_ready = exact_down && std::strcmp(exact_down, "1") == 0;
    if (down_ready && Q2DecodeDownRows4(mmq_scratch_, l.ffn_down_exps.data,
                                       s_.gate_e, s_.ids, s_.down_e,
                                       stream_, rows) != 0) {
      AssignError(error_msg, "exact batched Q2 down failed");
      return false;
    }
    for (std::uint32_t row = 0; row < rows; ++row) {
      UseScratch(RowScratch(base, row));
      if (!MoeExperts(l, s_.mixed, s_.block_out, 1, error_msg, true, down_ready)) {
        UseScratch(base);
        return false;
      }
    }
    UseScratch(base);
    return true;
  } catch (...) {
    UseScratch(base);
    throw;
  }
}

bool Executor::MoeExperts(const DeviceLayer& l, const float* x, float* out,
                          std::uint32_t n_tokens,
                          std::string* error_msg, bool gated_ready,
                          bool down_ready, const lie_qwen_iq2_prefill_scope* iq2_scope) const {
  const Config& c = config();
  const std::uint32_t used = c.num_experts_used;
  const std::uint32_t slots = n_tokens * used;
  const lie_qwen_moe_host_request host_request{
      {static_cast<std::uint32_t>(l.ffn_gate_exps.type),
       l.ffn_gate_exps.cols, l.ffn_gate_exps.rows, l.ffn_gate_exps.experts},
      {static_cast<std::uint32_t>(l.ffn_up_exps.type),
       l.ffn_up_exps.cols, l.ffn_up_exps.rows, l.ffn_up_exps.experts},
      {static_cast<std::uint32_t>(l.ffn_down_exps.type),
       l.ffn_down_exps.cols, l.ffn_down_exps.rows, l.ffn_down_exps.experts},
      n_tokens, used, c.hidden_size, c.expert_ff, c.hc_count, c.hc_low_rank,
      prefill_phase, wide_mixer_, out == s_.block_out};
  // RouteHints needs the IQ2 admission before it builds and checks its map.
  const auto admission = lie_qwen_moe_host_admit(&host_request);
  if (!RouteHints(n_tokens, error_msg, admission.iq2_wmma)) {
    return false;
  }
  // Tiled batches take the WMMA route: assignments compacted by expert
  // into 16-row padded buckets, token rows narrowed to F16 once, then the
  // F16 matrix-core GEMM per (expert, row tile).
  const auto dispatch = lie_qwen_moe_host_dispatch_select(
      &host_request, admission, route_.tile_rows, route_.tiles64,
      route_.down_tiles);
  if (admission.iq2_wmma) {
    RoutedCompact(s_.ids, s_.expert_counts, s_.routed_bounds, s_.routed_cursors,
                  s_.rows_token, s_.rows_slot, n_tokens, used, c.num_experts,
                  stream_);
    if (!(lie_qwen_stage_match(&stage_cache_, LIE_QWEN_STAGE_F16, x, n_tokens, c.hidden_size))) {
      NarrowActivations(x, s_.x_half, false,
                        static_cast<std::size_t>(n_tokens) * c.hidden_size,
                        stream_);
      lie_qwen_stage_publish(&stage_cache_, LIE_QWEN_STAGE_F16, x, n_tokens, c.hidden_size);
    }
    // Original F32 SwiGLU feeds one scaled half plane. The unused up
    // allocation owns the compact plane and its per-slot inverse scales.
    auto* scaled = reinterpret_cast<__half*>(s_.up_e);
    auto* inverse = reinterpret_cast<float*>(
        scaled + static_cast<std::size_t>(n_tokens) * used * c.expert_ff);
    const auto gate_up = [&](std::uint32_t offset, std::uint32_t count,
                             std::uint32_t rows) {
#if (defined(LIE_QWEN_IQ2_COMMIT_ENABLED) && LIE_QWEN_IQ2_COMMIT_ENABLED) || (defined(LIE_QWEN_IQ2_COMMIT_DIAGNOSTIC) && LIE_QWEN_IQ2_COMMIT_DIAGNOSTIC)
      const lie_qwen_routed_request request{
          LIE_QWEN_ROUTED_IQ2_PAIR,16,rows,count,c.expert_ff,c.hidden_size,false};
      const lie_qwen_iq2_commit_request choice{
          request,n_tokens,c.num_experts,used,
          Iq2DirectCommitEnabled(),true,iq2_scope && iq2_scope->ordinary_prefill};
      lie_qwen_iq2_commit_request feature_choice=choice;
      feature_choice.enabled=Iq2FeatureWideEnabled();
      feature_choice.ordinary_prefill=feature_choice.ordinary_prefill &&
          Iq2FeatureWideScopeAllowed(iq2_scope);
      const bool feature=lie_qwen_iq2_feature_wide_select(&feature_choice,128);
      if (lie_qwen_iq2_commit_select(&choice) || feature) {
        const lie_qwen_routed_bindings binding{
            l.ffn_gate_exps.data,l.ffn_up_exps.data,s_.x_half,nullptr,nullptr,
            s_.routed_tiles+offset,s_.routed_bounds,s_.rows_token,s_.rows_slot,
            s_.gate_e,nullptr};
        // Accepted producer failure is sticky; never retry the native producer.
        return feature
          ? lie_hip_qwen_iq2_feature_wide128(&request,&binding,stream_)
          : lie_hip_qwen_routed_iq2_direct_commit(&request,&binding,stream_);
      }
#endif
      return RoutedGatedIQ2Gemm(l.ffn_gate_exps.data, l.ffn_up_exps.data,
                                static_cast<const __half*>(s_.x_half),
                                s_.routed_tiles + offset, count, rows,
                                s_.routed_bounds, s_.rows_token, s_.rows_slot,
                                s_.gate_e, c.expert_ff, c.hidden_size, stream_);
    };
    const bool gate_ok =
        route_.mixed
            ? ((!route_.pair_tiles ||
                gate_up(route_.pair_offset, route_.pair_tiles, 128)) &&
               (!route_.tail_tiles ||
                gate_up(route_.pair_offset + route_.pair_tiles,
                        route_.tail_tiles, 64)))
            : gate_up(dispatch.pair_map ? route_.pair_offset : 0,
                      dispatch.pair_map ? route_.pair_tiles : route_.down_tiles,
                      dispatch.pair_map ? route_.pair_rows : route_.tile_rows);
    if (!gate_ok ||
        !PackQ2ScaledRows(s_.gate_e, scaled, inverse, n_tokens * used,
                          c.expert_ff, stream_) ||
        !(admission.compact_down
              ? RoutedQ2ScaledHalfGemm(
                    l.ffn_down_exps.data, scaled, inverse, s_.routed_tiles,
                    route_.down_tiles, route_.tile_rows, s_.routed_bounds,
                    s_.rows_slot, reinterpret_cast<__half*>(s_.down_e),
                    c.hidden_size, c.expert_ff, stream_)
              : RoutedQ2ScaledGemm(l.ffn_down_exps.data, scaled, inverse,
                                   s_.routed_tiles, route_.down_tiles,
                                   route_.tile_rows, s_.routed_bounds,
                                   s_.rows_slot, s_.down_e, c.hidden_size,
                                   c.expert_ff, stream_))) {
      AssignError(error_msg, "routed IQ2 paired gate/up or Q2 down failed");
      return false;
    }
  } else if (dispatch.wmma_experts) {
    RoutedCompact(s_.ids, s_.expert_counts, s_.routed_bounds, s_.routed_cursors,
                  s_.rows_token, s_.rows_slot, n_tokens, used, c.num_experts,
                  stream_);
    // The GEMMs read F16 token rows: the router's F16 GEMM (or the mix)
    // usually left them in s_.x_half already.
    if (!(lie_qwen_stage_match(&stage_cache_, LIE_QWEN_STAGE_F16, x, n_tokens, c.hidden_size))) {
      NarrowActivations(x, s_.x_half, false,
                        static_cast<std::size_t>(n_tokens) * c.hidden_size,
                        stream_);
      lie_qwen_stage_publish(&stage_cache_, LIE_QWEN_STAGE_F16, x, n_tokens, c.hidden_size);
    }
    const auto* x_half = static_cast<const __half*>(s_.x_half);
    // Large batches pair the gate/up projections and apply SwiGLU without
    // materializing the gate. Smaller buckets favor separate projections.
    auto* up_half = reinterpret_cast<__half*>(s_.up_e);
    const WeightType gate_type = l.ffn_gate_exps.type == GgmlType::kQ5_K
                                     ? WeightType::kQ5_K
                                     : WeightType::kQ4_K;
    const bool gated_ok =
        dispatch.pair_map
            ? RoutedGatedF16Gemm(
                  l.ffn_gate_exps.data, l.ffn_up_exps.data, gate_type, x_half,
                  s_.routed_tiles + route_.pair_offset, route_.pair_tiles,
                  route_.pair_rows, s_.routed_bounds, s_.rows_token,
                  s_.rows_slot, up_half, c.expert_ff, c.hidden_size, stream_)
            : (RoutedF16Gemm(l.ffn_gate_exps.data, gate_type, x_half,
                             s_.routed_tiles, route_.down_tiles,
                             route_.tile_rows, s_.routed_bounds, s_.rows_token,
                             s_.rows_slot, nullptr, s_.gate_e, nullptr,
                             c.expert_ff, c.hidden_size, stream_) &&
               RoutedF16Gemm(l.ffn_up_exps.data, gate_type, x_half,
                             s_.routed_tiles, route_.down_tiles,
                             route_.tile_rows, s_.routed_bounds, s_.rows_token,
                             s_.rows_slot, s_.gate_e, nullptr, up_half,
                             c.expert_ff, c.hidden_size, stream_));
    if (!gated_ok) {
      AssignError(error_msg, "routed F16 gate/up GEMM failed");
      return false;
    }
    const WeightType down_type = l.ffn_down_exps.type == GgmlType::kQ8_0
                                     ? WeightType::kQ8_0
                                     : WeightType::kQ5_1;
    // Larger down tiles amortize weight decoding. Reuse the 64-token map
    // when it has no more padded rows than the 48-token map.
    // The down projection's rows are F16 too: the epilogue reads half the
    // bytes of the largest routed intermediate.
    if (!RoutedF16Gemm(l.ffn_down_exps.data, down_type, up_half,
                       s_.routed_tiles + (dispatch.wide_down ? route_.down_tiles : 0),
                       dispatch.wide_down ? route_.tiles64 : route_.down_tiles,
                       dispatch.wide_down ? 64 : route_.tile_rows, s_.routed_bounds,
                       s_.rows_slot, s_.rows_slot, nullptr, nullptr,
                       reinterpret_cast<__half*>(s_.down_e), c.hidden_size,
                       c.expert_ff, stream_)) {
      AssignError(error_msg, "routed F16 down GEMM failed");
      return false;
    }
  } else {
    if (!gated_ready &&
        !GatedExperts(l.ffn_gate_exps, l.ffn_up_exps, x, s_.ids, s_.gate_e,
                      n_tokens, used, error_msg)) {
      return false;
    }
    // Q2 down consumes the existing F32 slot buffer, splitting activations
    // into F16 plus residual only inside each matrix tile.
    // Its packed weights retain physical K=768 while the live input is 640.
    if (down_ready) {
      // The complete original Rows4 down was queued before the scalar
      // epilogues. Keep its per-row output; do not quantize or overwrite it.
    } else if (dispatch.generic_q2_down) {
      RoutedCompact(s_.ids, s_.expert_counts, s_.routed_bounds,
                    s_.routed_cursors, s_.rows_token, s_.rows_slot, n_tokens,
                    used, c.num_experts, stream_);
      if (!RoutedQ2Gemm(l.ffn_down_exps.data, s_.gate_e, s_.routed_tiles,
                        route_.down_tiles, route_.tile_rows, s_.routed_bounds,
                        s_.rows_slot, s_.down_e, c.hidden_size, c.expert_ff,
                        stream_)) {
        AssignError(error_msg, "routed Q2 F16 down GEMM failed");
        return false;
      }
    } else {
      // The down projection sees one (token, slot) row per expert id.
      if (!Experts(l.ffn_down_exps, s_.gate_e, s_.ids, s_.down_e, slots, 1,
                   n_tokens, error_msg)) {
        return false;
      }
    }
  }
  if (dispatch.epilogue == LIE_QWEN_MOE_EPILOGUE_F16) {
    // The combine that follows folds this epilogue into its own pass when
    // it takes the F16 route (Combine); otherwise it runs here.
    lie_qwen_hc_publish_moe(&hc_state_,out==s_.block_out,admission.compact_down);
    if (!hc_state_.moe_pending) {
      MoeEpilogueVec4F16(reinterpret_cast<const __half*>(s_.down_e), s_.weights,
                         s_.shexp_out, s_.router + c.num_experts,
                         c.num_experts + 1, out, n_tokens, used, c.hidden_size,
                         stream_);
    }
  } else if (dispatch.epilogue == LIE_QWEN_MOE_EPILOGUE_F32_PENDING) {
    // Consumed by Combine immediately, before any scratch can be reused.
    // Separate from the existing UD pending flag: down_e is F32 here.
    hc_state_.moe_f32_pending = true;
  } else if (dispatch.epilogue == LIE_QWEN_MOE_EPILOGUE_VEC4) {
    MoeEpilogueVec4(s_.down_e, s_.weights, s_.shexp_out,
                    s_.router + c.num_experts, c.num_experts + 1, out, n_tokens,
                    used, c.hidden_size, stream_);
  } else {
    MoeEpilogue(s_.down_e, s_.weights, s_.shexp_out, s_.router + c.num_experts,
                c.num_experts + 1, out, n_tokens, used, c.hidden_size, stream_);
  }
  return true;
}

bool Executor::CopyTrunkHidden(const Session& session, std::span<float> hidden,
                               std::string* error_msg) const {
  if (!session.mtp_enabled_ || session.owner_ != this ||
      session.position_ == 0 || hidden.empty() ||
      hidden.size() % config().HcDim() != 0 ||
      hidden.size() / config().HcDim() >
          std::min(session.position_, options_.max_speculative)) {
    AssignError(error_msg, "invalid trunk hidden diagnostic input");
    return false;
  }
  return Check(hipMemcpyAsync(hidden.data(), session.mtp_.target_hidden,
                              hidden.size_bytes(), hipMemcpyDeviceToHost,
                              stream_),
               "trunk hidden download", error_msg) &&
         Check(hipStreamSynchronize(stream_), "trunk hidden", error_msg);
}

bool Executor::LieHasDraftVocab(const Session& session) const noexcept {
  return session.owner_ == this && session.mtp_enabled_ &&
      session.mtp_.draft_rows && session.mtp_.draft_ids;
}
bool Executor::UseDraftSubset(const Session& session, bool requested) const noexcept {
  return requested && LieHasDraftVocab(session) && session.mtp_.draft_epoch != 0;
}
DeviceTensor Executor::DraftPrefix() const noexcept {
  DeviceTensor view = model_->output();
  view.rows = LIE_QWEN_MTP_DRAFT_PREFIX;
  view.lie_matrix_plan[0] = view.lie_matrix_plan[1] = UINT16_MAX;
  return view;
}
DeviceTensor Executor::DraftTable(const Session& session) const noexcept {
  DeviceTensor view = model_->output();
  view.data = session.mtp_.draft_rows;
  view.rows = LIE_QWEN_MTP_DRAFT_TABLE;
  view.lie_matrix_plan[0] = view.lie_matrix_plan[1] = UINT16_MAX;
  return view;
}
bool Executor::LieUpdateDraftVocab(Session& session,
    std::span<const std::int32_t> ids, std::uint32_t first,
    std::uint64_t epoch, std::string* error) const {
  const auto plan = LieDraftTablePlan(model_->output());
  if (!LieHasDraftVocab(session) || !epoch ||
      ids.size() > LIE_QWEN_MTP_DRAFT_TABLE || first > ids.size() ||
      !plan.row_bytes) {
    AssignError(error, "invalid MTP draft row update"); return false;
  }
  for (auto id : ids)
    if (id < static_cast<std::int32_t>(LIE_QWEN_MTP_DRAFT_PREFIX) ||
        static_cast<std::uint32_t>(id) >= model_->output().rows) {
      AssignError(error, "invalid MTP draft table token"); return false;
    }
  if (epoch != session.mtp_.draft_epoch) {
    first = 0;
    if (!Check(hipMemsetAsync(session.mtp_.draft_ids, 0xFF,
            LIE_QWEN_MTP_DRAFT_TABLE * sizeof(std::int32_t), stream_),
            "draft table reset", error)) return false;
  }
  if (first < ids.size() && !Check(hipMemcpyAsync(
          session.mtp_.draft_ids + first, ids.data() + first,
          (ids.size() - first) * sizeof(std::int32_t),
          hipMemcpyHostToDevice, stream_), "draft table IDs", error)) return false;
  for (std::size_t i = first; i < ids.size(); ++i) {
    const auto* source = static_cast<const std::uint8_t*>(model_->output().data) +
                         static_cast<std::size_t>(ids[i]) * plan.row_bytes;
    if (!Check(hipMemcpyAsync(session.mtp_.draft_rows + i * plan.row_bytes,
            source, plan.row_bytes, hipMemcpyDeviceToDevice, stream_),
            "draft table weight row", error)) return false;
  }
  session.mtp_.draft_epoch = epoch;
  return true;
}
bool Executor::DraftLogits(const Session& session, const float* x,
    float* logits, std::string* error) const {
  const auto prefix = DraftPrefix();
  const auto table = DraftTable(session);
  if (!Dense(prefix, x, logits, 1, error) ||
      !Dense(table, x, logits + prefix.rows, 1, error)) return false;
  MaskDraftLogits(logits + prefix.rows, session.mtp_.draft_ids,
      LIE_QWEN_MTP_DRAFT_TABLE, stream_);
  return true;
}

bool Executor::MtpHead(const DeviceMixer& head, const float* res, bool token,
                       bool candidates, const Session* draft,
                       std::string* error_msg) const {
  const std::uint32_t prefix = DraftPrefix().rows;
  const std::uint32_t rows =
      draft != nullptr ? prefix + LIE_QWEN_MTP_DRAFT_TABLE : model_->output().rows;
  if (!HcMix(head, res, false, s_.mixed, nullptr, 1, error_msg) ||
      !(draft != nullptr
            ? DraftLogits(*draft, s_.mixed, s_.logits, error_msg)
            : Dense(model_->output(), s_.mixed, s_.logits, 1, error_msg))) {
    return false;
  }
  const auto count = std::min<std::uint32_t>(rows, kMtpCandidates);
  if (candidates) {
    MtpTopCandidates(s_.logits, s_.mtp_ids, s_.mtp_scratch_ids, s_.mtp_scores,
                     rows, stream_);
    if (draft != nullptr)
      RemapDraftIds(s_.mtp_ids, count, prefix, draft->mtp_.draft_ids, stream_);
  }
  if (token) {
    Argmax(s_.logits, s_.mtp_argmax, s_.mtp_token, 1, rows, stream_);
    if (draft != nullptr)
      RemapDraftIds(reinterpret_cast<std::uint32_t*>(s_.mtp_token), 1, prefix,
                    draft->mtp_.draft_ids, stream_);
    if (!Check(
            hipMemcpyAsync(mtp_token_host_, s_.mtp_token, sizeof(std::int32_t),
                           hipMemcpyDeviceToHost, stream_),
            "draft token download", error_msg)) {
      return false;
    }
  }
  if (candidates) {
    static_assert(offsetof(MtpCandidateLogits, logits) ==
                  kMtpCandidates * sizeof(std::uint32_t));
    const auto bytes =
        offsetof(MtpCandidateLogits, logits) + count * sizeof(float);
    if (!Check(hipMemcpyAsync(mtp_candidates_host_, s_.mtp_ids, bytes,
                              hipMemcpyDeviceToHost, stream_),
               "draft candidates download", error_msg)) {
      return false;
    }
  }
  return true;
}

bool Executor::Run(Session& session, std::uint64_t key, bool graph,
                   const std::function<bool()>& body, std::string* error_msg,
                   bool synchronize) const {
  struct Body {const std::function<bool()> *call;std::string *error;};
  Body context{&body,error_msg};
  const auto enqueue=[](void *raw,lie_error *error)->lie_status {
    auto &body=*static_cast<Body*>(raw);
    try {
      if((*body.call)())return LIE_OK;
      if(error)snprintf(error->message,sizeof(error->message),"%s",
          body.error?body.error->c_str():"GPU forward body failed");
    } catch(const std::exception &ex) {
      if(error)snprintf(error->message,sizeof(error->message),"%s",ex.what());
    } catch(...) {
      if(error)snprintf(error->message,sizeof(error->message),"GPU forward body exception");
    }
    return LIE_BACKEND_FAILED;
  };
  lie_error error{};
  if(lie_gpu_graphs_run(session.graphs_,key,graph,enqueue,&context,synchronize,&error)==LIE_OK)
    return true;
  AssignError(error_msg,error.message);return false;
}

bool Executor::Forward(Session& session, std::span<const std::int32_t> tokens,
                       std::uint32_t n_logits, float* logits, ForwardMode mode,
                       std::string* error_msg) const {
  const bool speculative = mode == ForwardMode::kVerify;
  PrefillPhase phase(mode == ForwardMode::kPrefill);
  selected_logits_ = nullptr;
  const Config& c = config();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  if (mode == ForwardMode::kCorrection &&
      (n != 1 || !session.mtp_enabled_ || options_.max_speculative < 2)) {
    AssignError(error_msg, "residual replay needs two MTP hidden rows");
    return false;
  }
  if (n == 0 || n > options_.max_batch ||
      (speculative && n > options_.max_speculative)) {
    AssignError(error_msg, "token batch is empty or exceeds the batch limit");
    return false;
  }
  if (n_logits > n || n_logits > options_.max_logit_rows) {
    AssignError(error_msg, "requested logit rows exceed the batch or limit");
    return false;
  }
  if (session.owner_ != this || session.position_ + n > session.max_context_) {
    AssignError(error_msg, "session context is full");
    return false;
  }
  for (auto t : tokens) {
    if (t < 0 || static_cast<std::uint32_t>(t) >= c.vocab_size) {
      AssignError(error_msg, "token out of range");
      return false;
    }
  }
  const std::uint32_t start_pos = session.position_;
  if (!session.CheckCancellation(error_msg))
    return false;
  if (session.mtp_enabled_ && prefill_phase &&
      session.mtp_.position != start_pos) {
    AssignError(error_msg,
                "MTP must consume the preceding frontier before prefill");
    return false;
  }
  if (speculative && !EnsureRollback(session, n - 1, error_msg))
    return false;
  ++session.mutation_epoch_;
  session.spec_base_ = start_pos;
  session.spec_tokens_ = speculative ? n : 0;
  if (speculative) session.exact_serial_spec_ = false;
  // Everything the launched work reads from the host sits in pinned
  // buffers the graph nodes point at: tokens, the control block (positions
  // the kernels read on the device) and the n-gram rows.
  std::copy(tokens.begin(), tokens.end(), tokens_host_);
  control_host_->position = start_pos;
  control_host_->blocks = session.blocks_;
  control_host_->mtp_position = session.mtp_.position;
  control_host_->mtp_blocks = session.mtp_.blocks;
  control_host_->hidden_row = -1;
  if (c.ple_layer >= 0) {
    if (ngram_ == nullptr) {
      AssignError(error_msg, "n-gram table is not open");
      return false;
    }
    if (!PleFetch(session, tokens, speculative, error_msg)) {
      return false;
    }
  }
  // Sparse selection only changes the result once a query can see more
  // than the token budget; every layer of this model shares one ratio.
  const bool sparse = lie_qwen_attention_sparse_admit(
      start_pos + n, c.compress_ratio, c.indexer_top_k,
      LIE_QWEN_ATTENTION_TRUNK);
  const std::uint32_t complete =
      c.compress_ratio > 0 ? (start_pos + n) / c.compress_ratio : 0;
  const std::uint32_t pool_grid =
      complete > session.blocks_ ? complete - session.blocks_ : 0;
  // Decode-sized batches replay as graphs; a pooling backlog (the first
  // batch past the budget) needs the wider eager grid.
  const std::uint32_t graph_pool_grid = n / std::max(c.compress_ratio, 1u) + 1;
  const bool graph = MtpTracePosition() == UINT32_MAX && !prefill_phase && n <= kVecBatch &&
                     pool_grid <= graph_pool_grid &&
                     session.position_ >= session.VisionLayout().PrefixLength();
  const std::uint64_t key = static_cast<std::uint64_t>(n) |
                            (static_cast<std::uint64_t>(n_logits) << 16) |
                            (static_cast<std::uint64_t>(speculative) << 32) |
                            (static_cast<std::uint64_t>(sparse) << 33) |
                            (std::uint64_t{logits != nullptr} << 34) |
                            (std::uint64_t{mode == ForwardMode::kCorrection} << 36);
  // PLE first consumes the disk rows at its injection layer. Queue the
  // preceding layers before waiting, including on captured graph replay.
  // Both pieces use the same stream and arithmetic as the unsplit graph.
  const std::uint32_t first_layer =
      graph && c.ple_layer > 0 ? static_cast<std::uint32_t>(c.ple_layer) : 0;
  if (first_layer > 0) {
    const auto prefix = [&] {
      return ForwardBody(session, n, 0, false, speculative,
                         mode == ForwardMode::kCorrection, mode == ForwardMode::kDecode, sparse, start_pos,
                         graph_pool_grid, 0, first_layer, error_msg);
    };
    constexpr std::uint64_t kPrefixKey = std::uint64_t{1} << 35;
    if (!Run(session, key | kPrefixKey, graph, prefix, error_msg, false)) {
      return false;
    }
  }
  const auto body = [&] {
    return ForwardBody(session, n, n_logits, logits != nullptr, speculative,
                       mode == ForwardMode::kCorrection, mode == ForwardMode::kDecode, sparse, start_pos,
                       graph ? graph_pool_grid : pool_grid,
                       first_layer, c.num_layers, error_msg);
  };
  // Only the suffix waits for its pinned n-gram rows. During eager
  // execution and capture, Ple performs this wait at the same boundary.
  if (graph && GraphPresent(session.graphs_,key) && ple_pending_ &&
      !WaitPle(error_msg)) {
    return false;
  }
  if (!Run(session, key, graph, body, error_msg)) {
    return false;
  }
  if (n_logits > 0 && logits != nullptr) {
    std::copy_n(logits_host_, static_cast<std::size_t>(n_logits) * c.vocab_size,
                logits);
  }

  session.position_ += n;
  session.blocks_ = complete;
  if (session.mtp_enabled_ && prefill_phase && n > 1) {
    // Every successor except the last one is already known. Consume it while
    // the trunk residual is still in shared scratch. MtpBody reads that
    // residual into xn before reusing res for the predictor output.
    PrefillPhase draft_phase(false);
    if (!MtpForward(session, tokens.subspan(1), 0, {.kv_only = true}, error_msg, s_.res))
      return false;
  }
  return true;
}

bool Executor::ForwardExactVerify(Session& session,
                                  std::span<const std::int32_t> tokens,
                                  float* logits,
                                  std::string* error_msg) const {
  // Exact 2/3-row target fallback for sampled and deeper MTP cycles.
  // Execute the same singleton arithmetic as ordinary autoregressive decode
  // and preserve each prefix state for rejection rollback.
  if ((tokens.size() < 2 || tokens.size() > 3) || logits == nullptr || !session.mtp_enabled_ ||
      session.owner_ != this || session.spec_tokens_ != 0 ||
      session.position_ + tokens.size() > session.max_context_ ||
      !EnsureRollback(session, static_cast<std::uint32_t>(tokens.size() - 1),
                      error_msg)) {
    AssignError(error_msg, "invalid exact MTP verifier request");
    return false;
  }
  const auto base = session.position_;
  const auto& c = config();
  std::vector<float> hidden(tokens.size() * c.HcDim());
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    if (!Forward(session, tokens.subspan(i, 1), 1,
                 logits + i * c.vocab_size, ForwardMode::kDecode,
                 error_msg) ||
        !CopyTrunkHidden(session,
                         std::span<float>(hidden).subspan(i * c.HcDim(),
                                                          c.HcDim()),
                         error_msg)) {
      return false;
    }
    if (i + 1 < tokens.size()) {
      const std::size_t conv_elems =
          static_cast<std::size_t>(c.ssm_conv_kernel - 1) *
          c.SsmConvChannels();
      const std::size_t state_elems =
          static_cast<std::size_t>(c.ssm_num_v_heads) * c.ssm_head_dim *
          c.ssm_head_dim;
      for (auto& layer : session.linear_) {
        if (layer.state == nullptr) continue;
        if (!Check(hipMemcpyAsync(layer.state_snapshots.rows[i], layer.state,
                                  state_elems * sizeof(float),
                                  hipMemcpyDeviceToDevice, stream_),
                   "exact recurrent snapshot", error_msg) ||
            !Check(hipMemcpyAsync(layer.conv_snapshots.rows[i],
                                  layer.conv_state,
                                  conv_elems * sizeof(float),
                                  hipMemcpyDeviceToDevice, stream_),
                   "exact convolution snapshot", error_msg)) {
          return false;
        }
      }
      if (session.ple_history_ != nullptr) {
        const std::size_t ple_elems =
            static_cast<std::size_t>(c.PleConvHistory()) * c.HcDim();
        if (!Check(hipMemcpyAsync(session.ple_snapshots_.rows[i],
                                  session.ple_history_,
                                  ple_elems * sizeof(float),
                                  hipMemcpyDeviceToDevice, stream_),
                   "exact PLE snapshot", error_msg)) {
          return false;
        }
        session.ngram_snapshots_[i] = session.ngram_;
      }
    }
  }
  if (!Check(hipMemcpyAsync(session.mtp_.target_hidden, hidden.data(),
                            hidden.size() * sizeof(float),
                            hipMemcpyHostToDevice, stream_),
             "exact kept hidden rows", error_msg) ||
      !Check(hipStreamSynchronize(stream_), "exact verifier drain",
             error_msg)) {
    return false;
  }
  session.spec_base_ = base;
  session.spec_tokens_ = static_cast<std::uint32_t>(tokens.size());
  session.exact_serial_spec_ = true;
  return true;
}

bool Executor::ForwardBody(Session& session, std::uint32_t n,
                           std::uint32_t n_logits, bool download_logits,
                           bool speculative, bool correction_hidden, bool ordinary_decode,
                           bool sparse, std::uint32_t start_pos,
                           std::uint32_t pool_grid,
                           std::uint32_t first_layer, std::uint32_t end_layer,
                           std::string* error_msg) const {
  const Config& c = config();
  if (first_layer == 0) {
    if (!Check(hipMemcpyAsync(session.control_, control_host_,
                              sizeof(Session::Control), hipMemcpyHostToDevice,
                              stream_),
               "control upload", error_msg) ||
        !Check(hipMemcpyAsync(s_.tokens, tokens_host_, n * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               "token upload", error_msg)) {
      return false;
    }
    EmbedTokens(model_->token_embd().data, SmallType(model_->token_embd().type),
                s_.tokens, s_.res, n, c.hidden_size, c.hc_count, stream_);
    session.vision_input_.Inject(s_.res, start_pos, n, c.hidden_size,
                                 c.hc_count, stream_);
  }
  const auto& layers = model_->layers();
  bool normed = false;  ///< xn holds the next mixer's grouped norm of res
  lie_qwen_hc_deferred_inject_ticket deferred_inject{};
  for (std::uint32_t il = first_layer; il < end_layer; ++il) {
    if (!session.CheckCancellation(error_msg))
      return false;
    const DeviceLayer& l = layers[il];
    if (c.IsPleLayer(il)) {
      if (speculative && n >= 2 && n <= 8 && MtpVectorExactPair()) {
        // PLE's convolution and n-gram history are causal. The second
        // verifier row must see the first row's updated history, while each
        // rejected draft retains its own rollback image.
        if (!WaitPle(error_msg)) return false;
        const auto base = s_;
        for (std::uint32_t row = 0; row < n; ++row) {
          UseScratch(RowScratch(base, row));
          const std::size_t emb_count = c.PleEmbeddingDim();
          if (!Check(hipMemcpyAsync(
                         s_.ple_emb, host_emb_ + row * emb_count,
                         emb_count * sizeof(float), hipMemcpyHostToDevice,
                         stream_),
                     "n-gram row upload", error_msg) ||
              !Ple(l, session, 1, s_.res, true, error_msg, true, row)) {
            UseScratch(base);
            return false;
          }
          // The generic one-row PLE plan advances history but cannot emit a
          // prefix snapshot: its snapshot operation is for rows before the
          // last row of one call. Keep the verifier's first committed row
          // explicitly, on the same stream, before processing the next row.
          if (row + 1 < n) {
            const std::size_t history_bytes =
                static_cast<std::size_t>(c.PleConvHistory()) * c.HcDim() *
                sizeof(float);
            if (!Check(hipMemcpyAsync(session.ple_snapshots_.rows[row],
                                      session.ple_history_, history_bytes,
                                      hipMemcpyDeviceToDevice, stream_),
                       "serial PLE prefix snapshot", error_msg)) {
              UseScratch(base);
              return false;
            }
          }
        }
        UseScratch(base);
      } else if (!Ple(l, session, n, s_.res, speculative, error_msg)) {
        return false;
      }
    }
    if (!TraceMtpStage(c, s_.res, n, start_pos, 4300 + il, true,
                       stream_, error_msg)) return false;
    if (!HcMixPrepared(l.hc_attn, s_.res, normed, s_.mixed, s_.inject, n,
               error_msg, false,
               speculative && n >= 2 && n <= 8 && MtpVectorExactPair(), nullptr,
               prefill_phase && !session.mtp_enabled_ && !speculative, &deferred_inject)) {
      return false;
    }
    if (!TraceMtpStage(c, s_.xn, n, start_pos, 4500 + il, false,
                       stream_, error_msg, c.HcDim()) ||
        !TraceMtpStage(c, s_.lo, n, start_pos, 4600 + il, false,
                       stream_, error_msg, c.hc_low_rank) ||
        !TraceMtpStage(c, s_.mixed, n, start_pos, 5000 + il, false,
                       stream_, error_msg, c.hidden_size)) return false;
    if (l.linear) {
      if (!LinearAttention(l, session.linear_[il], s_.mixed, s_.block_out, n,
                           speculative, error_msg, false, true,
                           ordinary_decode && !session.mtp_enabled_ && !speculative && !prefill_phase)) {
        return false;
      }
    } else if (!Attention(l, session.attention_[il], s_.mixed, s_.block_out, n,
                          &session.control_->position,
                          &session.control_->blocks, start_pos, pool_grid,
                          session.max_context_, sparse, error_msg, false, false, true, false,
                          ordinary_decode && !session.mtp_enabled_ && !speculative && !prefill_phase,
                          prefill_phase && !session.mtp_enabled_ && !speculative &&
                          !session.LieSteeringActive() && MtpTracePosition()==UINT32_MAX &&
                          session.VisionLayout().PrefixLength()==0)) {
      return false;
    }

    // DS4 attention edits the projected hidden-width block, before HC combine.
    if (!LieSteer(session, s_.block_out, n, 1, il, false, error_msg))
      return false;
    if (!LieObserveActivation(c, s_.block_out, n, start_pos, il, false, stream_, error_msg) ||
        !TraceMtpStage(c, s_.block_out, n, start_pos, il, false, stream_, error_msg))
      return false;
    // Each combine also norms the residual for the mixer that follows it,
    // unless PLE rewrites the residual first.
    lie_qwen_hc_inject_ticket next_inject{};
    lie_qwen_hqv_ticket q8_norm_view;
    const bool allow_q8_view=prefill_phase&&!session.mtp_enabled_&&!speculative&&
        !session.LieSteeringActive()&&MtpTracePosition()==UINT32_MAX&&
        HcQ8NormViewEnabled();
    // MTP keeps its prior prefill route pending separate phase admission.
    CombinePrepared(s_.res, l.hc_ffn.norm.f32(), n, &l.hc_ffn,
                    session.mtp_enabled_ || speculative ? nullptr : &next_inject,
                    nullptr,allow_q8_view?&q8_norm_view:nullptr,
                    allow_q8_view && session.VisionLayout().PrefixLength()==0 &&
                    lie_qwen_hqv_register_even_context_allowed(start_pos,n,session.max_context_));
    if (!TraceMtpStage(c, s_.res, n, start_pos, 1000 + il, true, stream_, error_msg) ||
        !TraceMtpStage(c, s_.xn, n, start_pos, 1500 + il, true, stream_, error_msg))
      return false;
    if (!HcMixPrepared(l.hc_ffn, s_.res, true, s_.mixed, s_.inject, n, error_msg,
               true, speculative && n >= 2 && n <= 8 && MtpVectorExactPair(),
               &next_inject,
               prefill_phase && !session.mtp_enabled_ && !speculative,
               nullptr,allow_q8_view?&q8_norm_view:nullptr)) return false;
    if (!TraceMtpStage(c, s_.mixed, n, start_pos, 2000 + il, true, stream_,
                       error_msg, c.hidden_size) ||
        !TraceMtpStage(c, s_.lo, n, start_pos, 2500 + il, true, stream_,
                       error_msg, c.hc_low_rank))
      return false;
    const char* grouped_gate = std::getenv("LIE_QWEN_MTP_GROUPED_GATE");
    const bool exact_grouped_gate = speculative && n >= 2 && n <= 8 &&
        MtpVectorExactPair() && grouped_gate && std::strcmp(grouped_gate, "1") == 0 &&
        !prefill_phase && c.hidden_size == 2560 && c.expert_ff == 640 &&
        c.num_experts_used == 10 &&
        l.ffn_gate_exps.type == GgmlType::kIQ2_XXS &&
        l.ffn_up_exps.type == GgmlType::kIQ2_XXS &&
        l.ffn_down_exps.type == GgmlType::kQ2_K;
    if (exact_grouped_gate) {
      if (!MoeExactGroupedGate(l, n, error_msg)) return false;
    } else if (speculative && n >= 2 && n <= 8 && MtpVectorExactPair()) {
      // Keep the verifier's two output rows, but use the one-row expert
      // dispatch for each. RowScratch preserves per-row expert intermediates
      // while the stream orders reuse of shared temporary staging buffers.
      const auto base = s_;
      for (std::uint32_t row = 0; row < n; ++row) {
        UseScratch(RowScratch(base, row));
        if (!Moe(l, s_.mixed, s_.block_out, 1, error_msg)) {
          UseScratch(base);
          return false;
        }
      }
      UseScratch(base);
    } else {
      const lie_qwen_iq2_prefill_scope iq2_scope{
          start_pos,n,session.max_context_,
          prefill_phase && !session.mtp_enabled_ && !speculative &&
          !session.LieSteeringActive() && MtpTracePosition()==UINT32_MAX &&
          session.VisionLayout().PrefixLength()==0 &&
          Iq2DirectCommitContextAllowed(start_pos,n,session.max_context_)};
      if (!Moe(l, s_.mixed, s_.block_out, n, error_msg, false, &iq2_scope))
        return false;
    }
    if (!TraceMtpStage(c, s_.block_out, n, start_pos, 3000 + il, false, stream_, error_msg))
      return false;
    const float* next_norm =
        il + 1 < c.num_layers
            ? (c.IsPleLayer(il + 1) ? nullptr
                                    : layers[il + 1].hc_attn.norm.f32())
            : model_->hc_head().norm.f32();
    // FFN edits every completed HC branch. A fused norm before that edit is
    // stale: skip it, then let HcMix refresh F32 and half/Q8 input caches.
    const bool steering_ffn = session.lie_ffn_scale_ != 0.0f;
    const auto next_norm_route = lie_qwen_hc_next_norm_route_make(next_norm, steering_ffn);
    const bool adjacent = il + 1 < end_layer && !c.IsPleLayer(il + 1);
    const bool prepare_inject = lie_qwen_hc_moe_next_rows(n,
        prefill_phase && !session.mtp_enabled_ && !speculative,
        adjacent, steering_ffn);
    CombinePrepared(s_.res, next_norm_route.combine_gamma, n,
        prepare_inject ? &layers[il + 1].hc_attn : nullptr, nullptr,
        prepare_inject ? &deferred_inject : nullptr, nullptr,
        prefill_phase && !session.mtp_enabled_ && !speculative &&
        !session.LieSteeringActive() && MtpTracePosition()==UINT32_MAX &&
        session.VisionLayout().PrefixLength()==0 &&
        lie_qwen_hc_moe_register_even_context_allowed(start_pos,n,session.max_context_));
    if (!TraceMtpStage(c, s_.res, n, start_pos, 4000 + il, true, stream_, error_msg))
      return false;
    if (!LieSteer(session, s_.res, n, c.hc_count, il, true, error_msg))
      return false;
    if (!LieObserveActivation(c, s_.res, n, start_pos, il, true, stream_, error_msg) ||
        !TraceMtpStage(c, s_.res, n, start_pos, il, true, stream_, error_msg))
      return false;
    if (next_norm_route.invalidate_stages) { lie_qwen_stage_invalidate(&stage_cache_, LIE_QWEN_STAGE_F16); lie_qwen_stage_invalidate(&stage_cache_, LIE_QWEN_STAGE_Q8_TILED); hc_state_.xn_half = false; }
    normed = next_norm_route.normed;
  }
  if (end_layer < c.num_layers) {
    return true;
  }
  // Prefill catches up immediately from shared scratch. Only the short tail
  // needed across calls belongs to this session.
  const auto kept = std::min(n, options_.max_speculative);
  if (session.mtp_enabled_ &&
      !Check(hipMemcpyAsync(
                 session.mtp_.target_hidden +
                     (correction_hidden ? c.HcDim() : 0),
                 s_.res + static_cast<std::size_t>(n - kept) * c.HcDim(),
                 static_cast<std::size_t>(kept) * c.HcDim() * sizeof(float),
                 hipMemcpyDeviceToDevice, stream_),
             "hidden keep", error_msg)) {
    return false;
  }
  if (n_logits > 0) {
    PrefillPhase head_phase(false);
    // The head mixer norms its tail rows itself: the last combine's norm is
    // laid out for the whole batch (and tiled on the wide route), so a row
    // offset into it is not addressable.
    const std::size_t skip = static_cast<std::size_t>(n - n_logits);
    const DeviceMixer& head = model_->hc_head();
    if (!HcMix(head, s_.res + skip * c.HcDim(), false, s_.mixed, nullptr,
               n_logits, error_msg) ||
        !Dense(model_->output(), s_.mixed, s_.logits, n_logits, error_msg,
               ordinary_decode)) {
      return false;
    }
    if (download_logits &&
        !Check(hipMemcpyAsync(logits_host_, s_.logits,
                              static_cast<std::size_t>(n_logits) *
                                  c.vocab_size * sizeof(float),
                              hipMemcpyDeviceToHost, stream_),
               "logits download", error_msg)) {
      return false;
    }
  }
  return true;
}

bool Executor::Rollback(Session& session, std::uint32_t keep,
                        std::string* error_msg, float* logits) const {
  const Config& c = config();
  const std::uint32_t n = session.spec_tokens_;
  if (n == 0 || keep == 0 || keep > n) {
    AssignError(error_msg, "rollback outside the pending speculative batch");
    return false;
  }
  const bool exact_serial = session.exact_serial_spec_;
  session.spec_tokens_ = 0;
  session.exact_serial_spec_ = false;
  if (logits != nullptr &&
      !Check(hipMemcpyAsync(
                 logits_host_,
                 VerificationLogits() +
                     static_cast<std::size_t>(keep - 1) * c.vocab_size,
                 c.vocab_size * sizeof(float), hipMemcpyDeviceToHost, stream_),
             "frontier download", error_msg)) {
    return false;
  }
  if (keep == n && logits == nullptr) {
    return true;
  }
  if (keep < n) {
    const std::size_t conv_elems =
        static_cast<std::size_t>(c.ssm_conv_kernel - 1) * c.SsmConvChannels();
    const std::size_t slot = keep - 1;
    for (auto& l : session.linear_) {
      if (l.state == nullptr) {
        continue;
      }
      if (exact_serial && slot == 1) {
        const std::size_t state_elems =
            static_cast<std::size_t>(c.ssm_num_v_heads) *
            c.ssm_head_dim * c.ssm_head_dim;
        if (!Check(hipMemcpyAsync(l.state, l.state_snapshots.rows[slot],
                                  state_elems * sizeof(float),
                                  hipMemcpyDeviceToDevice, stream_),
                   "exact state rollback", error_msg)) return false;
      } else {
        RestoreGdnState(l.state, l.state_snapshots, keep, c.ssm_num_k_heads,
                        c.ssm_num_v_heads, stream_);
        if (!Check(hipGetLastError(), "state rollback", error_msg)) return false;
      }
      if (!Check(hipMemcpyAsync(l.conv_state, l.conv_snapshots.rows[slot],
                                conv_elems * sizeof(float),
                                hipMemcpyDeviceToDevice, stream_),
                 "conv rollback", error_msg)) return false;
    }
    if (session.ple_history_ != nullptr) {
      const std::size_t hist =
          static_cast<std::size_t>(c.PleConvHistory()) * c.HcDim();
      if (!Check(hipMemcpyAsync(
                     session.ple_history_, session.ple_snapshots_.rows[slot],
                     hist * sizeof(float), hipMemcpyDeviceToDevice, stream_),
                 "PLE rollback", error_msg)) {
        return false;
      }
      session.ngram_ = session.ngram_snapshots_[slot];
    }
    session.position_ = session.spec_base_ + keep;
    // Pooled block keys past the kept prefix are stale; they are rebuilt
    // from the raw keys when needed.
    session.blocks_ =
        c.compress_ratio == 0
            ? 0
            : std::min(session.blocks_, session.position_ / c.compress_ratio);
  }
  if (!Check(hipStreamSynchronize(stream_), "rollback", error_msg)) {
    return false;
  }
  if (logits != nullptr) {
    std::copy_n(logits_host_, c.vocab_size, logits);
  }
  return true;
}

constexpr std::array<char, 8> kSnapshotMagic{'Q', 'F', 'N', 'S',
                                             'N', 'A', 'P', '5'};

/// Fixed header ahead of the section bytes. It carries every geometry
/// value the section sizes derive from, so a payload of another artifact
/// or executor configuration is rejected before anything is copied.
struct SnapshotHeader {
  std::array<char, 8> magic;
  std::uint32_t num_layers;
  std::uint32_t full_attention_interval;
  std::uint32_t conv_elems;
  std::uint32_t state_elems;
  std::uint32_t kv_row;
  std::uint32_t indexer_head_dim;
  std::uint32_t compress_ratio;
  std::uint32_t hc_dim;
  std::uint32_t ple_elems;
  std::uint32_t has_mtp;
  std::uint32_t position;
  std::uint32_t blocks;
  std::uint32_t mtp_position;
  std::uint32_t mtp_blocks;
  std::uint32_t mtp_residual_valid;
  std::uint32_t hidden_rows;
  std::uint32_t image_count;
  std::array<std::int32_t, Config::kMaxPleNgram - 1> ngram_prev;
  std::uint64_t payload_bytes;
};
static_assert(std::is_trivially_copyable_v<SnapshotHeader>);

namespace {

SnapshotHeader MakeSnapshotHeader(const Config& c, bool has_mtp,
                                  const Session& session) {
  SnapshotHeader h{};
  h.magic = kSnapshotMagic;
  h.num_layers = c.num_layers;
  h.full_attention_interval = c.full_attention_interval;
  h.conv_elems = (c.ssm_conv_kernel - 1) * c.SsmConvChannels();
  h.state_elems = c.ssm_num_v_heads * c.ssm_head_dim * c.ssm_head_dim;
  h.kv_row = c.AttentionKvDim();
  h.indexer_head_dim = c.indexer_head_dim;
  h.compress_ratio = c.compress_ratio;
  h.hc_dim = c.HcDim();
  h.ple_elems = c.ple_layer >= 0 ? c.PleConvHistory() * c.HcDim() : 0;
  h.has_mtp = has_mtp ? 1 : 0;
  h.position = session.position();
  h.image_count = std::ranges::count_if(
      session.VisionLayout().images,
      [&](const auto& image) { return image.offset < h.position; });
  return h;
}

/// Whether `h` describes this executor's geometry (positions aside).
bool SameGeometry(const SnapshotHeader& h, const SnapshotHeader& mine) {
  return h.magic == mine.magic && h.num_layers == mine.num_layers &&
         h.full_attention_interval == mine.full_attention_interval &&
         h.conv_elems == mine.conv_elems && h.state_elems == mine.state_elems &&
         h.kv_row == mine.kv_row &&
         h.indexer_head_dim == mine.indexer_head_dim &&
         h.compress_ratio == mine.compress_ratio && h.hc_dim == mine.hc_dim &&
         h.ple_elems == mine.ple_elems && h.has_mtp == mine.has_mtp;
}

}  // namespace

template<typename Visit>
std::uint64_t Executor::WalkSnapshot(const SnapshotHeader& h,
                                     const Session* session, Visit&& visit) {
  std::uint64_t offset = sizeof(SnapshotHeader);
  const auto region = [&](void* device, std::uint64_t bytes, const char* what) {
    if (bytes != 0 && !visit(device, offset, bytes, what)) {
      return false;
    }
    offset += bytes;
    return true;
  };
  const auto linear = [&](std::uint32_t il) -> const Session::LinearState* {
    return session != nullptr ? &session->linear_[il] : nullptr;
  };
  const auto attention =
      [&](std::uint32_t il) -> const Session::AttentionState* {
    return session != nullptr ? &session->attention_[il] : nullptr;
  };
  for (std::uint32_t il = 0; il < h.num_layers; ++il) {
    if (((il + 1) % h.full_attention_interval) != 0) {
      const auto* l = linear(il);
      if (!region(l != nullptr ? l->conv_state : nullptr,
                  std::uint64_t{h.conv_elems} * sizeof(float), "conv state") ||
          !region(l != nullptr ? l->state : nullptr,
                  std::uint64_t{h.state_elems} * sizeof(float),
                  "recurrent state")) {
        return 0;
      }
    }
  }
  if (!region(session != nullptr ? session->ple_history_ : nullptr,
              std::uint64_t{h.ple_elems} * sizeof(float), "PLE history")) {
    return 0;
  }
  const std::uint64_t kv_bytes =
      std::uint64_t{h.position} * h.kv_row * sizeof(__half);
  const std::uint64_t index_row_bytes =
      std::uint64_t{h.indexer_head_dim} * sizeof(float);
  const std::uint32_t index_begin = h.blocks * h.compress_ratio;
  const std::uint32_t index_rows = h.position - index_begin;
  const std::uint64_t block_bytes =
      std::uint64_t{h.blocks} * h.indexer_head_dim * sizeof(__half);
  for (std::uint32_t il = 0; il < h.num_layers; ++il) {
    if (((il + 1) % h.full_attention_interval) == 0) {
      const auto* at = attention(il);
      if (!region(at != nullptr ? at->k_cache : nullptr, kv_bytes, "K cache") ||
          !region(at != nullptr ? at->v_cache : nullptr, kv_bytes, "V cache")) {
        return 0;
      }
      // Serialize only unpooled rows, in chronological order. The physical
      // ring may wrap, and a destination session may have another capacity.
      if (session == nullptr) {
        if (!region(nullptr, index_rows * index_row_bytes, "indexer keys"))
          return 0;
      } else {
        const auto first = index_begin & (session->index_capacity_ - 1);
        const auto tail =
            std::min(index_rows, session->index_capacity_ - first);
        if (!region(at->index_k + std::size_t{first} * h.indexer_head_dim,
                    tail * index_row_bytes, "indexer tail") ||
            !region(at->index_k, (index_rows - tail) * index_row_bytes,
                    "indexer wrap"))
          return 0;
      }
      if (!region(at != nullptr ? at->block_k : nullptr, block_bytes,
                  "pooled block keys"))
        return 0;
    }
  }
  if (h.has_mtp != 0) {
    const auto* mtp = session != nullptr ? &session->mtp_ : nullptr;
    const std::uint32_t begin = h.mtp_blocks * h.compress_ratio;
    const std::uint32_t rows = h.mtp_position - begin;
    if (session == nullptr) {
      if (!region(nullptr, rows * index_row_bytes, "draft indexer keys"))
        return 0;
    } else {
      const auto first = begin & (session->index_capacity_ - 1);
      const auto tail = std::min(rows, session->index_capacity_ - first);
      if (!region(mtp->index_k + std::size_t{first} * h.indexer_head_dim,
                  tail * index_row_bytes, "draft indexer tail") ||
          !region(mtp->index_k, (rows - tail) * index_row_bytes,
                  "draft indexer wrap"))
        return 0;
    }
    if (!region(
            mtp ? mtp->block_k : nullptr,
            std::uint64_t{h.mtp_blocks} * h.indexer_head_dim * sizeof(__half),
            "draft pooled keys"))
      return 0;
    const std::uint64_t mtp_kv_bytes =
        std::uint64_t{h.mtp_position} * h.kv_row * sizeof(__half);
    if (!region(mtp != nullptr ? mtp->k_cache : nullptr, mtp_kv_bytes,
                "draft K cache") ||
        !region(mtp != nullptr ? mtp->v_cache : nullptr, mtp_kv_bytes,
                "draft V cache") ||
        !region(mtp != nullptr ? mtp->h : nullptr,
                h.mtp_residual_valid ? std::uint64_t{h.hc_dim} * sizeof(float) : 0,
                "draft residual") ||
        !region(mtp != nullptr ? mtp->target_hidden : nullptr,
                std::uint64_t{h.hidden_rows} * h.hc_dim * sizeof(float),
                "kept trunk rows")) {
      return 0;
    }
  }
  return offset +
         std::uint64_t{h.image_count} * sizeof(qwen::vision::ImageGrid);
}

std::uint64_t Executor::SnapshotBytes(const Session& session,
                                      std::uint32_t hidden_rows) const {
  if (session.LieSteeringActive()) return 0;
  SnapshotHeader h =
      MakeSnapshotHeader(config(), session.mtp_enabled_, session);
  h.blocks = session.blocks_;
  h.mtp_blocks = session.mtp_.blocks;
  h.mtp_position = session.mtp_.position;
  h.mtp_residual_valid = session.mtp_.residual_valid;
  h.hidden_rows = hidden_rows;
  return WalkSnapshot(
      h, nullptr,
      [](void*, std::uint64_t, std::uint64_t, const char*) { return true; });
}

bool Executor::SaveSnapshot(const Session& session, std::uint32_t hidden_rows,
                            std::span<std::uint8_t> payload,
                            std::string* error_msg) const {
  if (session.LieSteeringActive()) {
    AssignError(error_msg, "steered snapshot requires LIE steering-history state");
    return false;
  }
  if (session.owner_ != this) {
    AssignError(error_msg, "session belongs to another executor");
    return false;
  }
  if (session.spec_tokens_ != 0) {
    AssignError(error_msg,
                "snapshot with a pending speculative batch; roll back first");
    return false;
  }
  if (hidden_rows > session.position_ ||
      hidden_rows > options_.max_speculative) {
    AssignError(error_msg, "kept trunk rows exceed the position or batch");
    return false;
  }
  SnapshotHeader h =
      MakeSnapshotHeader(config(), session.mtp_enabled_, session);
  h.blocks = session.blocks_;
  h.mtp_blocks = session.mtp_.blocks;
  h.mtp_position = session.mtp_.position;
  h.mtp_residual_valid = session.mtp_.residual_valid;
  h.hidden_rows = hidden_rows;
  h.ngram_prev = session.ngram_.prev;
  h.payload_bytes = SnapshotBytes(session, hidden_rows);
  if (payload.size() != h.payload_bytes) {
    AssignError(error_msg, "snapshot buffer size does not match the payload");
    return false;
  }
  gufo::hip::SnapshotTransfer transfer;
  std::memcpy(payload.data(), &h, sizeof(h));
  const auto grid_bytes =
      std::size_t{h.image_count} * sizeof(qwen::vision::ImageGrid);
  if (grid_bytes != 0) {
    std::memcpy(payload.data() + payload.size() - grid_bytes,
                session.VisionLayout().images.data(), grid_bytes);
  }
  return WalkSnapshot(h, &session,
                      [&](void* device, std::uint64_t offset,
                          std::uint64_t bytes, const char*) {
                        if (!session.CheckCancellation(error_msg))
                          return false;
                        transfer.Copy(payload.data() + offset, device, bytes);
                        return true;
                      }) != 0;
}

bool Executor::RestoreSnapshot(Session& session,
                               std::span<const std::uint8_t> payload,
                               SnapshotInfo* info, std::string* error_msg,
                               std::uint32_t next_drafts) const {
  if (session.LieSteeringActive()) {
    AssignError(error_msg, "steered restore requires LIE steering-history state");
    return false;
  }
  if (session.owner_ != this) {
    AssignError(error_msg, "session belongs to another executor");
    return false;
  }
  if (payload.size() < sizeof(SnapshotHeader)) {
    AssignError(error_msg, "snapshot payload is truncated");
    return false;
  }
  SnapshotHeader h{};
  std::memcpy(&h, payload.data(), sizeof(h));
  const SnapshotHeader mine =
      MakeSnapshotHeader(config(), session.mtp_enabled_, session);
  if (!SameGeometry(h, mine)) {
    AssignError(error_msg, "snapshot was taken with another model geometry");
    return false;
  }
  const std::uint32_t max_blocks =
      h.compress_ratio == 0 ? 0 : h.position / h.compress_ratio;
  if (h.image_count > 256 || h.position == 0 ||
      h.position > session.max_context_ || h.blocks > max_blocks ||
      !lie_qwen_mtp_residual_snapshot_valid(
          h.has_mtp != 0, h.mtp_position, h.mtp_residual_valid) ||
      h.mtp_position > h.position ||
      h.mtp_blocks > h.mtp_position / h.compress_ratio ||
      h.mtp_position - h.mtp_blocks * h.compress_ratio >
          session.index_capacity_ ||
      h.hidden_rows > h.position || h.hidden_rows > options_.max_speculative ||
      (h.has_mtp == 0 && (h.mtp_position != 0 || h.hidden_rows != 0))) {
    AssignError(error_msg, "snapshot positions do not fit this session");
    return false;
  }
  if (h.position - h.blocks * h.compress_ratio > session.index_capacity_) {
    AssignError(error_msg, "unpooled indexer rows exceed the ring capacity");
    return false;
  }
  if (h.payload_bytes != payload.size() ||
      WalkSnapshot(h, nullptr,
                   [](void*, std::uint64_t, std::uint64_t, const char*) {
                     return true;
                   }) != payload.size()) {
    AssignError(error_msg, "snapshot payload size does not match its header");
    return false;
  }
  std::array<qwen::vision::ImageGrid, LIE_QWEN_VISION_MAX_GRIDS> grid_storage{};
  const auto grid_bytes = std::size_t{h.image_count} * sizeof(qwen::vision::ImageGrid);
  lie_error grid_error{};
  if (lie_qwen_vision_layout_decode_native(
          payload.data() + payload.size() - grid_bytes, grid_bytes,
          h.image_count, session.max_context_, grid_storage.data(),
          grid_storage.size(), &grid_error) != LIE_OK) {
    AssignError(error_msg, grid_error.message);
    return false;
  }
  const std::span<const qwen::vision::ImageGrid> layout(
      grid_storage.data(), h.image_count);
  if (!layout.empty()) {
    const auto current = session.VisionLayout().images;
    std::size_t kept = 0, current_kept = 0;
    if (lie_qwen_vision_layout_kept(layout.data(), layout.size(), h.position,
                                    &kept, &grid_error) != LIE_OK ||
        lie_qwen_vision_layout_kept(current.data(), current.size(), h.position,
                                    &current_kept, &grid_error) != LIE_OK) {
      AssignError(error_msg, grid_error.message);
      return false;
    }
    if (kept != current_kept ||
        !std::equal(layout.begin(), layout.begin() + kept, current.begin())) {
      AssignError(error_msg,
                  "image snapshot layout does not match its prompt attachment");
      return false;
    }
  }
  if (layout.empty())
    session.ConfigureVision(nullptr, nullptr, stream_);
  // The session's queued work targets buffers the copies overwrite.
  if (!Check(hipStreamSynchronize(stream_), "restore drain", error_msg)) {
    return false;
  }
  // Every live state region is overwritten below. Retain only scratch that
  // the restored operation can use; this never allocates new rollback rows.
  // Explicit reset and failed restoration still release all scratch.
  const auto remaining = session.max_context_ - h.position;
  if(!session.TrimRollback(std::min({next_drafts, options_.max_speculative - 1,
                                 remaining ? remaining - 1 : 0}),error_msg))return false;
  session.mtp_.residual_valid = false;
  if (WalkSnapshot(h, &session,
                   [&](void* device, std::uint64_t offset, std::uint64_t bytes,
                       const char* what) {
                     return session.CheckCancellation(error_msg) &&
                            Check(hipMemcpy(device, payload.data() + offset,
                                            bytes, hipMemcpyHostToDevice),
                                  what, error_msg);
                   }) == 0) {
    session.Reset();
    return false;
  }
  session.RestoreVisionLayout(layout, stream_);
  session.position_ = h.position;
  session.blocks_ = h.blocks;
  session.mtp_.position = h.mtp_position;
  session.mtp_.residual_valid = h.mtp_residual_valid != 0;
  session.mtp_.blocks = h.mtp_blocks;
  session.spec_base_ = h.position;
  session.spec_tokens_ = 0;
  session.ngram_.prev = h.ngram_prev;
  if (info != nullptr) {
    info->position = h.position;
    info->hidden_rows = h.hidden_rows;
  }
  return true;
}

bool Executor::GreedyMtpPredictions(std::span<ArgmaxCandidate> predictions,
                                    const RequestSampler& sampler,
                                    std::span<const std::int32_t> drafts,
                                    std::string* error_msg) const {
  const auto rows = predictions.size();
  if (rows == 0 || rows > options_.max_logit_rows || rows > 7 ||
      drafts.size() != rows || s_.mtp_ids == nullptr ||
      !sampler.config().can_use_verification_argmax()) {
    AssignError(error_msg, "invalid greedy MTP verification request");
    return false;
  }
  const auto vocab = config().vocab_size;
  if (sampler.config().penalties_enabled()) {
    // Donor conditional-history algorithm. The copied sampler's history is
    // C17-owned; no committed state, grammar or RNG is changed here.
    auto tentative = sampler.WithoutConstraint();
    struct Binding {
      RequestSampler* tentative;
      const Executor* exec;
      std::span<ArgmaxCandidate> predictions;
      std::string* detail;
    } binding{&tentative,this,predictions,error_msg};
    static const lie_gpu_penalty_batch_operations ops{
      +[](void* opaque,const lie_sampling_penalty** out,std::size_t* count,
          lie_error*)->lie_status {
        const auto values=static_cast<Binding*>(opaque)->tentative->penalties();
        *out=values.data();*count=values.size();return LIE_OK;
      },
      +[](void* opaque,std::uint32_t token,lie_error* error)->lie_status {
        try {static_cast<Binding*>(opaque)->tentative->Accept(token);return LIE_OK;}
        catch(const std::exception& ex) {
          if(error)std::snprintf(error->message,sizeof(error->message),"%s",ex.what());
          return LIE_BACKEND_FAILED;
        } catch(...) {return LIE_BACKEND_FAILED;}
      },
      +[](void* opaque,const lie_sampling_penalty* host,std::size_t count,
          lie_gpu_greedy_penalty_rows batch,std::uint32_t n,
          lie_error* error)->lie_status {
        try {
        auto& b=*static_cast<Binding*>(opaque);const auto& exec=*b.exec;
        const auto& cfg=b.tentative->config();
        if(count && !Check(hipMemcpyAsync(
            const_cast<lie_sampling_penalty*>(batch.penalties),host,
            count*sizeof(*host),hipMemcpyHostToDevice,exec.stream_),
            "verification penalty upload",b.detail)) {
          if(error&&b.detail)std::snprintf(error->message,sizeof(error->message),"%s",b.detail->c_str());
          return LIE_BACKEND_FAILED;
        }
        if(!lie_hip_penalized_argmax(exec.VerificationLogits(),batch,
            cfg.repeat_penalty,cfg.frequency_penalty,cfg.presence_penalty,
            reinterpret_cast<lie_gpu_penalty_argmax_candidate*>(exec.s_.mtp_scratch_ids),
            exec.s_.mtp_argmax,n,exec.config().vocab_size,exec.stream_) ||
           !Check(hipGetLastError(),"penalized MTP verification launch",b.detail) ||
           !Check(hipMemcpyAsync(b.predictions.data(),exec.s_.mtp_argmax,
                b.predictions.size_bytes(),hipMemcpyDeviceToHost,exec.stream_),
                "greedy MTP predictions download",b.detail)) {
          if(error&&b.detail)std::snprintf(error->message,sizeof(error->message),"%s",b.detail->c_str());
          return LIE_BACKEND_FAILED;
        }
        return LIE_OK;
        } catch(const std::exception& ex) {
          if(error)std::snprintf(error->message,sizeof(error->message),"%s",ex.what());
          return LIE_BACKEND_FAILED;
        } catch(...) {return LIE_BACKEND_FAILED;}
      }
    };
    lie_error detail{};
    const auto rc=lie_gpu_penalty_batch_run(resources_,&verification_penalties_,
        static_cast<std::uint32_t>(rows),vocab,tentative.penalties().size(),
        reinterpret_cast<const std::uint32_t*>(drafts.data()),&ops,&binding,&detail);
    if(rc!=LIE_OK)AssignError(error_msg,detail.message);
    return rc==LIE_OK;
  }
  // Ordinary greedy route stays unchanged and performs no packet allocation.
  gufo::hip::LaunchBatchedGPUArgmax(
      VerificationLogits(), s_.mtp_ids, rows, vocab,
      {reinterpret_cast<float*>(s_.mtp_scratch_ids),MtpCandidateWorkspaceSize(vocab)},
      stream_);
  GatherArgmaxCandidates(VerificationLogits(), s_.mtp_ids, s_.mtp_argmax,
                         static_cast<std::uint32_t>(rows), vocab, stream_);
  const bool copied=Check(hipMemcpyAsync(predictions.data(),s_.mtp_argmax,
      predictions.size_bytes(),hipMemcpyDeviceToHost,stream_),
      "greedy MTP predictions download",error_msg);
  const bool completed=Check(hipStreamSynchronize(stream_),
      "greedy MTP verification",error_msg);
  return copied&&completed;
}

bool Executor::MtpForward(Session& session,
                          std::span<const std::int32_t> tokens,
                          std::int32_t hidden_row, MtpOutput output,
                          std::string* error_msg,
                          const float* hidden_source) const {
  const auto n = static_cast<std::uint32_t>(tokens.size());
  if (session.owner_ != this ||
      std::any_of(tokens.begin(), tokens.end(), [&](auto t) {
        return t < 0 || static_cast<std::uint32_t>(t) >= config().vocab_size;
      })) {
    AssignError(error_msg, "invalid MTP session or token");
    return false;
  }
  if (!session.CheckCancellation(error_msg))
    return false;
  if (!session.mtp_enabled_) {
    AssignError(error_msg, "no MTP block loaded");
    return false;
  }

  const lie_qwen_mtp_cache_request request{
      n, options_.max_batch,
      hidden_source ? options_.max_batch : options_.max_speculative,
      session.mtp_.position, session.max_context_, session.mtp_.blocks,
      config().compress_ratio, hidden_row, session.mtp_.residual_valid,
      output.kv_only, output.token != nullptr, output.candidates != nullptr,
      output.trace != nullptr};
  lie_qwen_mtp_cache_plan plan{};
  if (!lie_qwen_mtp_cache_plan_make(&request, &plan)) {
    AssignError(error_msg, "invalid MTP cache or residual state");
    return false;
  }
  if (output.trace != nullptr &&
      !output.trace->Valid(config().hidden_size, config().HcDim())) {
    AssignError(error_msg, "invalid MTP trace destinations");
    return false;
  }
  const std::uint32_t pos = session.mtp_.position;
  if (pos + n > session.max_context_) {
    AssignError(error_msg, "MTP context is full");
    return false;
  }
  ++session.mutation_epoch_;
  session.mtp_.residual_valid = false;
  std::copy(tokens.begin(), tokens.end(), tokens_host_);
  control_host_->position = session.position_;
  control_host_->blocks = session.blocks_;
  control_host_->mtp_position = pos;
  control_host_->hidden_row = hidden_row;
  control_host_->mtp_blocks = session.mtp_.blocks;
  const auto& c = config();
  const bool sparse = lie_qwen_attention_sparse_admit(
      pos + n, c.compress_ratio, c.indexer_top_k,
      LIE_QWEN_ATTENTION_DRAFT);
  const auto complete = (pos + n) / c.compress_ratio;
  const auto pool = complete - session.mtp_.blocks;
  const auto graph_pool = n / c.compress_ratio + 1;
  const bool graph = output.trace == nullptr && hidden_source == nullptr &&
                     n <= kVecBatch && pool <= graph_pool &&
                     pos + 1 >= session.VisionLayout().PrefixLength();
  const std::uint64_t key =
      static_cast<std::uint64_t>(n) |
      (static_cast<std::uint64_t>(hidden_row < 0) << 32) |
      (std::uint64_t{1} << 40) |
      (std::uint64_t{output.token != nullptr} << 41) |
      (std::uint64_t{output.candidates != nullptr} << 43) |
      (std::uint64_t{sparse} << 44) |
      (std::uint64_t{UseDraftSubset(session, output.draft_subset)} << 45) |
      (std::uint64_t{output.kv_only} << 46);
  const auto body = [&] {
    return MtpBody(session, n, pos, output.token != nullptr,
                   output.candidates != nullptr, UseDraftSubset(session, output.draft_subset), error_msg,
                   graph ? graph_pool : pool, hidden_source, output.trace, output.kv_only);
  };
  if (!Run(session, key, graph, body, error_msg)) {
    return false;
  }
  if (output.token != nullptr) {
    *output.token = *mtp_token_host_;
  }
  if (output.candidates != nullptr) {
    *output.candidates = *mtp_candidates_host_;
  }
  session.mtp_.position = plan.next_position;
  session.mtp_.blocks = plan.complete_blocks;
  session.mtp_.residual_valid = plan.residual_after_success;
  return true;
}

bool Executor::MtpBody(Session& session, std::uint32_t n, std::uint32_t pos,
                       bool token, bool candidates, bool draft_subset, std::string* error_msg,
                       std::uint32_t pool_grid, const float* hidden_source,
                       MtpTrace* trace, bool kv_only) const {
  const Config& c = config();
  const DeviceLayer& l = model_->mtp();
  const std::uint32_t hc_dim = c.HcDim();
  const std::size_t final_row = static_cast<std::size_t>(n - 1) * hc_dim;
  const auto copy_trace = [&](const float* source,
                              std::span<float> destination) {
    return destination.empty() ||
           Check(hipMemcpyAsync(destination.data(), source,
                                destination.size_bytes(), hipMemcpyDeviceToHost,
                                stream_),
                 "MTP trace download", error_msg);
  };
  if (!Check(hipMemcpyAsync(session.control_, control_host_,
                            sizeof(Session::Control), hipMemcpyHostToDevice,
                            stream_),
             "control upload", error_msg) ||
      !Check(hipMemcpyAsync(s_.tokens, tokens_host_, n * sizeof(std::int32_t),
                            hipMemcpyHostToDevice, stream_),
             "token upload", error_msg)) {
    return false;
  }
  EmbedTokens(model_->token_embd().data, SmallType(model_->token_embd().type),
              s_.tokens, s_.mtp_embd, n, c.hidden_size, 1, stream_);
  // MTP embeds shifted token IDs. Visual information arrives in the trunk
  // hidden stream; image embeddings belong only to the target input.
  RmsNormRows(s_.mtp_embd, l.nextn_enorm.f32(), s_.mtp_embd, n, c.hidden_size,
              1, c.rms_eps, stream_);
  // The hidden input: kept trunk rows from `hidden_row`, or the block's
  // own carried residual.
  const float* hidden = s_.mtp_h;
  if (hidden_source && control_host_->hidden_row >= 0) {
    // Eager catch-up can normalize the trunk rows directly. Graphs use the
    // device-selected source below because their hidden-row index can change
    // on replay. Neither path modifies the trunk residual.
    hidden = hidden_source +
             static_cast<std::size_t>(control_host_->hidden_row) * hc_dim;
  } else {
    MtpHidden(hidden_source ? hidden_source : session.mtp_.target_hidden,
              session.mtp_.h, &session.control_->hidden_row, s_.mtp_h, n,
              hc_dim, stream_);
  }
  // Unlike the HC mixers, this normalization spans the complete HC * H row.
  RmsNormRows(hidden, l.nextn_hnorm.f32(), s_.mtp_h, n, hc_dim, 1, c.rms_eps,
              stream_);
  if (trace && !copy_trace(s_.mtp_h + final_row, trace->normalized_hidden))
    return false;
  // These projections determine persistent draft KV. Use the same row-wise
  // activation quantization and reduction for prompt chunks and decode;
  // changing between F16 GEMM and Q8 GEMV changes sampled replay after reuse.
  if (!DenseBatch(l.nextn_fc_embedding, s_.mtp_embd, s_.mtp_eproj, n,
                  error_msg) ||
      !DenseBatch(l.nextn_fc_hidden, s_.mtp_h, s_.mtp_res, n * c.hc_count,
                  error_msg)) {
    return false;
  }
  MtpAddEmbedding(s_.mtp_eproj, s_.mtp_res, n, c.hidden_size, c.hc_count,
                  stream_);
  if (trace && !copy_trace(s_.mtp_res + final_row, trace->fused))
    return false;
  Session::AttentionState attn;
  attn.rope = session.vision_input_.rope();
  attn.k_cache = session.mtp_.k_cache;
  attn.v_cache = session.mtp_.v_cache;
  attn.index_k = session.mtp_.index_k;
  attn.block_k = session.mtp_.block_k;
  // The draft block's attention runs at its own position.
  // Catch-up exports KV for every row but only carries its final residual.
  // Preserve that row's original query tile; earlier attention results
  // never contribute to the carried state.
  const bool last_only =
      !token && !candidates && n > 32 && control_host_->hidden_row >= 0;
  // Keep the final 128-column tile (and its predecessor for short tails).
  // At least 96 rows retain the wide mixer/projection arithmetic. Attention
  // still writes every KV/indexer row before the scratch view is narrowed.
  // Short catch-up also carries only its final row. Keep two rows so the
  // router and projections retain their multi-row arithmetic; the single
  // row route has a different floating-point reduction.
  const auto skipped =
      control_host_->hidden_row >= 0 && n > 2 && n <= kVecBatch
          ? n - 2
          : (last_only && n >= 224 ? (n - 96) / 128 * 128 : 0U);
  const bool cache_only = kv_only && !l.attn_qkv.empty();
  if (!HcMixBatch(l.hc_attn, s_.mtp_res, false, s_.mixed,
                  cache_only ? nullptr : s_.inject, n, error_msg, true)) {
    return false;
  }
  if (cache_only) {
    // Known trunk rows replace the predictor residual on the next forward.
    // Only K/V and pooled indexer keys survive this catch-up. Slice the
    // packed Q/gate/K/V weight without copying or changing its arithmetic.
    auto kv = l.attn_qkv;
    const TensorRef layout{.type = kv.type, .cols = kv.cols};
    kv.data = static_cast<std::uint8_t*>(kv.data) +
              std::size_t{2} * c.AttentionQDim() * layout.RowBytes();
    kv.rows = 2 * c.AttentionKvDim();
    if (!DenseBatch(kv, s_.mixed, s_.qg, n, error_msg) ||
        !PrepareAttention(s_.qg, kv.rows, nullptr, l.attn_k_norm.f32(), nullptr,
                          nullptr, attn.k_cache, attn.v_cache, n, 0,
                          c.num_kv_heads, c.head_dim, c.rotary_dim,
                          &session.control_->mtp_position, c.rope_theta,
                          c.rms_eps, stream_, attn.rope)) {
      AssignError(error_msg, "MTP cache projection failed");
      return false;
    }
    const auto capacity =
        IndexerCapacity(c, options_.max_batch, session.max_context_);
    if (!DenseBatch(l.indexer_k, s_.mixed, s_.ik, n, error_msg))
      return false;
    StoreRows(s_.ik, attn.index_k, n, c.indexer_head_dim,
              &session.control_->mtp_position, capacity, stream_);
    {
      PoolIndexerBlocks(attn.index_k, l.indexer_k_norm.f32(), attn.block_k,
                        &session.control_->mtp_blocks,
                        &session.control_->mtp_position, n, pool_grid,
                        c.compress_ratio, c.indexer_head_dim, c.rotary_dim,
                        c.rope_theta, c.rms_eps, capacity, stream_, attn.rope);
    }
    return true;
  }
  if (!l.attn_qkv.empty()) {
    if (!DenseBatch(l.attn_qkv, s_.mixed, s_.qg, n, error_msg))
      return false;
  } else if (!DenseBatch(l.attn_q, s_.mixed, s_.qg, n, error_msg) ||
             !DenseBatch(l.attn_k, s_.mixed, s_.k, n, error_msg) ||
             !DenseBatch(l.attn_v, s_.mixed, s_.v, n, error_msg)) {
    return false;
  }
  if (!DenseBatch(l.indexer_k, s_.mixed, s_.ik, n, error_msg))
    return false;
  if (!Attention(l, attn, s_.mixed, s_.block_out, n,
                 &session.control_->mtp_position, &session.control_->mtp_blocks,
                 pos, pool_grid, session.max_context_,
                 lie_qwen_attention_sparse_admit(
                     pos + n, c.compress_ratio, c.indexer_top_k,
                     LIE_QWEN_ATTENTION_DRAFT), error_msg, last_only, true,
                 skipped == 0, true)) {
    return false;
  }
  struct RestoreScratch {
    const Executor* executor;
    Scratch scratch;
    bool changed;
    ~RestoreScratch() {
      if (changed)
        executor->UseScratch(scratch);
    }
  } restore{this, s_, skipped != 0};
  const auto tail_rows = n - skipped;
  const auto tail_last = static_cast<std::size_t>(tail_rows - 1) * hc_dim;
  if (skipped != 0) {
    auto tail = RowScratch(s_, skipped);
    // Keep the producer's inject stride: it may use vectorized partials or
    // a single quantized projection rather than RowScratch's scalar layout.
    tail.inject = s_.inject + static_cast<std::size_t>(skipped) * c.hc_count *
                                  hc_state_.inject_parts;
    UseScratch(tail);
    if (!Dense(l.attn_out, s_.ctx, s_.block_out, tail_rows, error_msg))
      return false;
  }
  Combine(s_.mtp_res, l.hc_ffn.norm.f32(), tail_rows);
  if (trace && !copy_trace(s_.mtp_res + tail_last, trace->attention))
    return false;
  if (!session.CheckCancellation(error_msg))
    return false;
  if (!HcMix(l.hc_ffn, s_.mtp_res, true, s_.mixed, s_.inject, tail_rows,
             error_msg) ||
      (trace && !copy_trace(s_.mixed + static_cast<std::size_t>(tail_rows - 1) *
                                           c.hidden_size,
                            trace->ffn_input))) {
    return false;
  }
  if (skipped != 0 && tail_rows == 2 &&
      !Check(hipMemcpyAsync(s_.mixed, s_.mixed + c.hidden_size,
                            c.hidden_size * sizeof(float),
                            hipMemcpyDeviceToDevice, stream_),
             "MTP tail padding", error_msg)) {
    return false;
  }
  // The discarded padding row shares the final row's routed experts, so
  // preserving multi-row arithmetic does not reread another expert set.
  if (!Moe(l, s_.mixed, s_.block_out, tail_rows, error_msg, last_only)) {
    return false;
  }
  Combine(s_.mtp_res, nullptr, tail_rows);
  if (trace &&
      !copy_trace(s_.block_out +
                      static_cast<std::size_t>(tail_rows - 1) * c.hidden_size,
                  trace->ffn_output))
    return false;
  if (trace && !copy_trace(s_.mtp_res + tail_last, trace->hidden))
    return false;
  if (trace && !trace->head.empty()) {
    if (!HcMix(l.nextn_head, s_.mtp_res + tail_last, false, s_.mixed, nullptr,
               1, error_msg) ||
        !copy_trace(s_.mixed, trace->head))
      return false;
  }
  const float* last = s_.mtp_res + tail_last;
  if (!Check(hipMemcpyAsync(session.mtp_.h, last, hc_dim * sizeof(float),
                            hipMemcpyDeviceToDevice, stream_),
             "MTP hidden carry", error_msg)) {
    return false;
  }
  return (!token && !candidates) ||
         MtpHead(l.nextn_head, last, token, candidates,
                 draft_subset ? &session : nullptr, error_msg);
}

}  // namespace gufo::models::qwen38_flash_next::rocm
