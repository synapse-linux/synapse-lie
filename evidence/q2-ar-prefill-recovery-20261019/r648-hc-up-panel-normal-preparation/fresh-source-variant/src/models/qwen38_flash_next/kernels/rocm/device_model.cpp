#include "src/models/qwen38_flash_next/kernels/rocm/device_model.hpp"

#include <hip/hip_runtime.h>
#include "lie/hip_gpu_resources.hpp"
#if LIE_QWEN_HC_UP_PANEL_MODEL_ENABLED
#include "qualification/hc-up-panel-probe.h"
#endif
#include "lie/hip_qwen_q8_planar.h"
#include <cstring>
#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <initializer_list>

#include "lie/hip_weight_upload.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"

namespace gufo::models::qwen38_flash_next::rocm {
namespace {

/// The quantized GEMM tier reads whole 256-element k-iterations, so a row
/// whose length is only a multiple of 32 over-reads into the next row and,
/// on the last row, past the tensor. Every upload carries this tail so the
/// over-read stays inside the allocation (the extra bytes meet zeroed
/// activation padding and contribute nothing).
constexpr std::size_t kTailMargin = 4096;

struct Conversion {
  void* source;
  void* destination;
  std::size_t count;
  bool widen{false};
};

struct Uploader {
  lie_weight_upload* stager;
  std::vector<Conversion>& conversions;
  lie_gpu_resources* resources;
  std::size_t& bytes;
  std::size_t& max_half_cols;
  std::size_t& max_q8_cols;
  std::string* error;
  bool ok{true};
  std::uint32_t shard_base{0};

  void Fail(const std::string& message) {
    if (ok && error != nullptr) {
      *error = message;
    }
    ok = false;
  }

  DeviceTensor Copy(const TensorRef& t) {
    DeviceTensor d;
    if (t.empty() || !ok) {
      return d;
    }
    const std::size_t size = t.SizeBytes();
    void* ptr = nullptr;
    if (!lie::hip_resources::Take(resources,LIE_GPU_DEVICE,size + kTailMargin,100,&ptr,error)) {
      Fail("hipMalloc failed for " + std::string(t.name) + " (" +
           std::to_string(size) + " bytes)");
      return d;
    }
    bytes += size + kTailMargin;
    if (!lie::weight_upload::Copy(stager,shard_base + t.shard, t.file_offset, size, ptr, error)) {
      Fail("upload failed for " + std::string(t.name) +
           (error != nullptr ? ": " + *error : std::string()));
      return d;
    }
    if(!lie::hip_resources::ZeroAsync(resources,static_cast<std::uint8_t*>(ptr) + size,kTailMargin,nullptr,error)) {
      ok=false;return d;
    }
    d.data = ptr;
    d.type = t.type;
    d.lie_source_type = t.type;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    if (t.type == core::GgmlType::kBF16 || t.type == core::GgmlType::kF16) {
      max_half_cols = std::max<std::size_t>(max_half_cols, t.cols);
    }
    if (t.type == core::GgmlType::kQ8_0 && t.experts == 1) {
      max_q8_cols = std::max<std::size_t>(max_q8_cols, t.cols);
    }
    return d;
  }

  // GGUF packs [fc_embedding | fc_hidden] across each row. Split on a
  // quantization-block boundary without dequantizing or changing any weight.
  void SplitMtpProjection(const TensorRef& t, DeviceTensor& embedding,
                          DeviceTensor& hidden) {
    if (t.empty() || !ok)
      return;
    const auto combined = Copy(t);
    if (!ok || !lie::weight_upload::Finish(stager,error)) {
      Fail("MTP projection upload failed");
      return;
    }
    const std::size_t row_bytes = t.SizeBytes() / t.rows / 2;
    const std::size_t part_bytes = row_bytes * t.rows;
    for (std::uint32_t part = 0; part < 2; ++part) {
      auto& dst = part == 0 ? embedding : hidden;
      dst = combined;
      dst.cols /= 2;
      if (!lie::hip_resources::Take(resources,LIE_GPU_DEVICE,part_bytes + kTailMargin,100,&dst.data,error)) {
        Fail("MTP split projection allocation failed");
        return;
      }
        bytes += part_bytes + kTailMargin;
      const auto* src =
          static_cast<const std::uint8_t*>(combined.data) + part * row_bytes;
      if (hipMemcpy2D(dst.data, row_bytes, src, 2 * row_bytes, row_bytes,
                      t.rows, hipMemcpyDeviceToDevice) != hipSuccess ||
          !lie::hip_resources::Zero(resources,static_cast<std::uint8_t*>(dst.data)+part_bytes,kTailMargin,error)) {
        Fail("MTP split projection copy failed");
        return;
      }
    }
    if(!lie::hip_resources::Release(resources,combined.data,error)){ok=false;return;}
    bytes -= t.SizeBytes() + kTailMargin;
  }

  /// Uploads matrices of one type stacked along rows; every input shares
  /// `cols`. An F32 stack (router logits, GDN alpha/beta: the only
  /// unquantized projections) is narrowed to F16, which the wide-batch GEMM
  /// tier runs at speed. A Q8_0 stack merges projections of one input into
  /// a single decode GEMV.
  DeviceTensor Stack(std::initializer_list<const TensorRef*> parts) {
    DeviceTensor d;
    if (!ok) {
      return d;
    }
    std::size_t rows = 0;
    std::size_t size = 0;
    const core::GgmlType type = (*parts.begin())->type;
    d.lie_source_type = type;
    for (const TensorRef* t : parts) {
      if (t->empty() || t->type != type || t->cols != (*parts.begin())->cols ||
          (type != core::GgmlType::kF32 && type != core::GgmlType::kQ8_0)) {
        Fail("stacked upload needs F32 or Q8_0 tensors of one shape");
        return d;
      }
      rows += t->rows;
      size += t->SizeBytes();
    }
    void* ptr = nullptr;
    if (!lie::hip_resources::Take(resources,LIE_GPU_DEVICE,size + kTailMargin,100,&ptr,error)) {
      Fail("hipMalloc failed for stacked tensor");
      return d;
    }
    bytes += size + kTailMargin;
    std::size_t offset = 0;
    for (const TensorRef* t : parts) {
      if (!lie::weight_upload::Copy(stager,shard_base + t->shard, t->file_offset, t->SizeBytes(),
                       static_cast<std::uint8_t*>(ptr) + offset, error)) {
        Fail("upload failed for " + std::string(t->name));
        return d;
      }
      offset += t->SizeBytes();
    }
    if (type == core::GgmlType::kQ8_0) {
      if(!lie::hip_resources::ZeroAsync(resources,static_cast<std::uint8_t*>(ptr) + size,kTailMargin,nullptr,error)) {
      ok=false;return d;
    }
      d.data = ptr;
      d.type = type;
      d.cols = static_cast<std::uint32_t>((*parts.begin())->cols);
      d.rows = static_cast<std::uint32_t>(rows);
      max_q8_cols = std::max<std::size_t>(max_q8_cols, d.cols);
      return d;
    }
    const std::size_t count = size / sizeof(float);
    void* half = nullptr;
    if (!lie::hip_resources::Take(resources,LIE_GPU_DEVICE,count * sizeof(std::uint16_t) + kTailMargin,100,&half,error)) {
      Fail("hipMalloc failed for stacked tensor");
      return d;
    }
    bytes += count * sizeof(std::uint16_t) + kTailMargin;
    // Keep the small F32 stacks until the disk pipeline drains. Converting
    // each router immediately would serialize every layer's uploads.
    conversions.push_back({ptr, half, count});
    if(!lie::hip_resources::ZeroAsync(resources,static_cast<std::uint8_t*>(half) + count * 2,kTailMargin,nullptr,error)) {
      ok=false;return d;
    }
    d.data = half;
    d.type = core::GgmlType::kF16;
    d.cols = static_cast<std::uint32_t>((*parts.begin())->cols);
    d.rows = static_cast<std::uint32_t>(rows);
    max_half_cols = std::max<std::size_t>(max_half_cols, d.cols);
    return d;
  }

  DeviceMixer Mixer(const HcMixer& m) {
    DeviceMixer d{Copy(m.norm), Copy(m.down), Copy(m.up), Copy(m.inject)};
    if (ok && !m.inject.empty() && m.inject.type == core::GgmlType::kF16) {
      // Exact widening once at load preserves the existing fused F32 inject.
      // Keep the uploaded F16 source alive until staging and conversion finish.
      const std::size_t count = m.inject.ElementCount();
      void* wide = nullptr;
      if (!lie::hip_resources::Take(resources,LIE_GPU_DEVICE,count * sizeof(float) + kTailMargin,100,&wide,error)) {
        Fail("hipMalloc failed for HC inject widening");
        return d;
      }
        bytes += count * sizeof(float) + kTailMargin;
      conversions.push_back({d.inject.data, wide, count, true});
      d.inject.data = wide;
      d.inject.type = core::GgmlType::kF32;
      if(!lie::hip_resources::ZeroAsync(resources,static_cast<std::uint8_t*>(wide) + count * sizeof(float),kTailMargin,nullptr,error)) {
      ok=false;return d;
    }
    }
    return d;
  }

  DeviceLayer Layer(const LayerWeights& l) {
    DeviceLayer d;
    d.linear = l.linear;
    d.hc_attn = Mixer(l.hc_attn);
    d.hc_ffn = Mixer(l.hc_ffn);
    // Projections of one input are stacked into one Q8_0 GEMV where the
    // quantization allows; otherwise they stay separate.
    const auto stackable = [](std::initializer_list<const TensorRef*> parts) {
      for (const TensorRef* t : parts) {
        if (t->empty() || t->type != core::GgmlType::kQ8_0 ||
            t->cols != (*parts.begin())->cols) {
          return false;
        }
      }
      return true;
    };
    if (l.linear && stackable({&l.ssm_qkv, &l.ssm_gate})) {
      d.ssm_in = Stack({&l.ssm_qkv, &l.ssm_gate});
    } else {
      d.ssm_qkv = Copy(l.ssm_qkv);
      d.ssm_gate = Copy(l.ssm_gate);
    }
    d.ssm_conv1d = Copy(l.ssm_conv1d);
    if (l.linear) {
      d.ssm_alpha_beta = Stack({&l.ssm_alpha, &l.ssm_beta});
    }
    d.ssm_dt = Copy(l.ssm_dt);
    d.ssm_a = Copy(l.ssm_a);
    d.ssm_norm = Copy(l.ssm_norm);
    d.ssm_out = Copy(l.ssm_out);
    if (!l.linear && stackable({&l.attn_q, &l.attn_k, &l.attn_v})) {
      d.attn_qkv = Stack({&l.attn_q, &l.attn_k, &l.attn_v});
    } else {
      d.attn_q = Copy(l.attn_q);
      d.attn_k = Copy(l.attn_k);
      d.attn_v = Copy(l.attn_v);
    }
    d.attn_out = Copy(l.attn_out);
    d.attn_q_norm = Copy(l.attn_q_norm);
    d.attn_k_norm = Copy(l.attn_k_norm);
    d.indexer_q = Copy(l.indexer_q);
    d.indexer_k = Copy(l.indexer_k);
    d.indexer_q_norm = Copy(l.indexer_q_norm);
    d.indexer_k_norm = Copy(l.indexer_k_norm);
    d.ple_key = Copy(l.ple_key);
    d.ple_value = Copy(l.ple_value);
    d.ple_norm_key = Copy(l.ple_norm_key);
    d.ple_norm_query = Copy(l.ple_norm_query);
    d.ple_norm_conv = Copy(l.ple_norm_conv);
    d.ple_conv1d = Copy(l.ple_conv1d);
    d.router = Stack({&l.router, &l.shexp_gate_inp});
    d.ffn_gate_exps = Copy(l.ffn_gate_exps);
    d.ffn_up_exps = Copy(l.ffn_up_exps);
    d.ffn_down_exps = Copy(l.ffn_down_exps);
    d.shexp_gate = Copy(l.shexp_gate);
    d.shexp_up = Copy(l.shexp_up);
    d.shexp_down = Copy(l.shexp_down);
    d.nextn_enorm = Copy(l.nextn_enorm);
    d.nextn_hnorm = Copy(l.nextn_hnorm);
    SplitMtpProjection(l.nextn_eh_proj, d.nextn_fc_embedding,
                       d.nextn_fc_hidden);
    d.nextn_head = Mixer(l.nextn_head);
    return d;
  }
};

}  // namespace

#include "hip/qwen-hc-up-panel-model.inc"

bool DeviceModel::LieCloseResources(std::string* error) {
#if LIE_QWEN_HC_UP_PANEL_MODEL_ENABLED
  if(!LieCloseHcUpPanels(error))return false;
#endif
  if(!lie::weight_upload::Close(&upload_,error))return false;
  return lie::hip_resources::Close(&resources_,error);
}

DeviceModel::~DeviceModel() {
  std::string error;
  if(!LieCloseResources(&error)) {
    // Final model root will expose retained close failures before destruction.
    std::fprintf(stderr,"%s\n",error.c_str());std::abort();
  }
}

std::unique_ptr<DeviceModel> DeviceModel::Upload(
    const ModelWeights& w,const core::GgufReader& reader,const MtpWeights* mtp,
    const core::GgufReader* mtp_reader,std::string* error_msg) {
  std::unique_ptr<DeviceModel> result;
  if(!LieUpload(w,reader,mtp,mtp_reader,&result,error_msg))return nullptr;
  return result;
}

bool DeviceModel::LieUpload(const ModelWeights& w,const core::GgufReader& reader,
    const MtpWeights* mtp,const core::GgufReader* mtp_reader,
    std::unique_ptr<DeviceModel>* retained,std::string* error_msg) {
  if(!retained||*retained) {
    if(error_msg)*error_msg="invalid retained device-model output";
    return false;
  }
  // The CPU reference also reads Q6_K, but the production embedding, dense
  // and routed kernels do not. Reject it before allocating device weights.
  const auto supported = [&](const TensorRef& t) {
    if (t.type != core::GgmlType::kQ6_K)
      return true;
    if (error_msg != nullptr)
      *error_msg = "unsupported HIP tensor format Q6_K: " + std::string(t.name);
    return false;
  };
  const auto layer_supported = [&](const LayerWeights& l) {
    return supported(l.ffn_gate_exps) && supported(l.ffn_up_exps) &&
           supported(l.ffn_down_exps);
  };
  if (!supported(w.token_embd) || !supported(w.output) ||
      !std::all_of(w.layers.begin(), w.layers.end(), layer_supported) ||
      (mtp != nullptr && !layer_supported(mtp->block))) {
    return false;
  }
  retained->reset(new DeviceModel());
  auto& m=*retained;
  if(!lie::hip_resources::Open(0,nullptr,&m->resources_,error_msg))return false;
  m->config_ = w.config;
  const auto regions = reader.GetMappedRegions();
  std::vector<core::GgufMappedRegion> shards(regions.begin(), regions.end());
  const auto shard_count = static_cast<std::uint32_t>(shards.size());
  if (mtp != nullptr) {
    if (mtp_reader == nullptr) {
      if (error_msg)
        *error_msg = "MTP weights require their bound reader";
      return false;
    }
    const auto extra = mtp_reader->GetMappedRegions();
    shards.insert(shards.end(), extra.begin(), extra.end());
  }
  std::vector<lie_weight_upload_region> upload_regions;
  upload_regions.reserve(shards.size());
  for(const auto& shard:shards)upload_regions.push_back({shard.file_descriptor,shard.size});
  lie_error upload_error{};
  if(lie_hip_weight_upload_open(upload_regions.data(),upload_regions.size(),&m->upload_,&upload_error)!=LIE_OK) {
    if(error_msg)*error_msg=upload_error.message;
    return false;
  }
  auto* stager=m->upload_;
  std::vector<Conversion> conversions;
  Uploader up{stager,           conversions,     m->resources_, m->bytes_,
              m->max_half_cols_, m->max_q8_cols_, error_msg};
  m->token_embd_ = up.Copy(w.token_embd);
  m->output_ =
      w.output.data == w.token_embd.data ? m->token_embd_ : up.Copy(w.output);
  m->hc_head_ = up.Mixer(w.hc_head);
  m->layers_.reserve(w.layers.size());
  for (const auto& l : w.layers) {
    m->layers_.push_back(up.Layer(l));
    if (!up.ok) {
      return false;
    }
  }
  if (mtp != nullptr) {
    // The sidecar has its own shard index; reuse the target's readers and
    // staging pool.
    up.shard_base = shard_count;
    m->mtp_ = up.Layer(mtp->block);
    m->has_mtp_ = true;
  }
  if (!up.ok || !lie::weight_upload::Finish(stager,error_msg)) {
    return false;
  }
  for (const auto& c : conversions) {
    if (c.widen) {
      WidenHalf(static_cast<const __half*>(c.source),
                static_cast<float*>(c.destination), c.count, nullptr);
    } else {
      NarrowActivations(static_cast<const float*>(c.source), c.destination,
                        false, c.count, nullptr);
    }
  }
  const auto status = hipDeviceSynchronize();
  if (status != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg =
          "weight conversion failed: " + std::string(hipGetErrorString(status));
    }
    return false;
  }
  for (const auto& c : conversions) {
    if(!lie::hip_resources::Release(m->resources_,c.source,error_msg))return false;
    m->bytes_ -= c.count * (c.widen ? sizeof(std::uint16_t) : sizeof(float)) +
                 kTailMargin;
  }
  // Qualified ordinary-decode preparation. No per-session/token repacking.
  // The existing C17 resource root owns both the original tensor and mirror.
  const char* planar_setting=std::getenv("LIE_QWEN_AR_Q8_PLANAR_VOCAB");
  if(mtp==nullptr && (!planar_setting || std::strcmp(planar_setting,"1")==0)) {
    hipDeviceProp_t prop{};
    if(hipGetDeviceProperties(&prop,0)!=hipSuccess) {
      if(error_msg)*error_msg="Cannot inspect planar vocabulary device";
      return false;
    }
    const bool qualified=std::strncmp(prop.gcnArchName,"gfx1151",7)==0 &&
      (prop.gcnArchName[7]=='\0'||prop.gcnArchName[7]==':') && prop.warpSize==32;
    const lie_qwen_dense_request request{static_cast<std::uint32_t>(m->output_.type),
      m->output_.cols,m->output_.rows,1,false,m->max_half_cols_};
    lie_qwen_q8_planar_plan plan{};
    if(qualified && lie_qwen_q8_planar_plan_make(request.m,request.k,675430400,&plan) &&
       lie_qwen_q8_planar_vocabulary_eligible(&request,&plan)) {
      lie_error detail{};
      const auto pack=+[](void*,const void* source,size_t source_bytes,void* mirror,
          size_t mirror_bytes,const lie_qwen_q8_planar_plan* p,void* stream,
          lie_error* error)->lie_status {
        if(lie_hip_qwen_q8_planar_pack(source,source_bytes,mirror,mirror_bytes,p,stream)==0)return LIE_OK;
        if(error)std::snprintf(error->message,sizeof error->message,"Planar vocabulary preparation failed");
        return LIE_BACKEND_FAILED;
      };
      const auto status=lie_qwen_q8_planar_prepare(m->resources_,&request,
        m->output_.data,plan.source_bytes,plan.mirror_bytes,pack,nullptr,
        &m->output_.lie_planar_vocabulary,&detail);
      if(status!=LIE_OK){if(error_msg)*error_msg=detail.message;return false;}
      m->bytes_+=plan.mirror_bytes;
    }
  }
  if(!lie::weight_upload::Close(&m->upload_,error_msg))return false;
  return true;
}

}  // namespace gufo::models::qwen38_flash_next::rocm
