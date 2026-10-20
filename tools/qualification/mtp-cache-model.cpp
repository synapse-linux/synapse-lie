// SPDX-License-Identifier: MIT
// GPU replay invariant adapted from Gufo a38917ab mtp_audit.cpp (MIT).
// Original weights, synthetic hidden rows; no CPU model forward or timing.
#include <chrono> // Parse the standard library before HIP's noinline macro.
#include "src/models/qwen38_flash_next/kernels/rocm/executor.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace q = gufo::models::qwen38_flash_next;
namespace {
void require(bool ok, const std::string& why) {
  if (!ok) throw std::runtime_error(why);
}
void hipcheck(hipError_t code) { require(code == hipSuccess, hipGetErrorString(code)); }
bool equal(const q::MtpCandidateLogits& a, const q::MtpCandidateLogits& b) {
  return a.size == b.size && a.ids == b.ids &&
      std::memcmp(a.logits.data(), b.logits.data(), sizeof(a.logits)) == 0;
}
struct Buffer {
  float* data{};
  explicit Buffer(size_t n) { hipcheck(hipMalloc(&data, n * sizeof(float))); }
  ~Buffer() { if (data) (void)hipFree(data); }
  void close() { hipcheck(hipFree(data)); data = nullptr; }
};
}

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--build-info") {
    puts("{\"fixture\":\"mtp-cache-model\",\"target\":\"gfx1151\",\"timing\":false,\"cpu_model_forward\":false}");
    return 0;
  }
  const bool diagnose = argc == 4 && std::string(argv[3]) == "--diagnose-stages";
  if ((argc != 3 && !diagnose) || std::string(argv[1]) != "--model") return 2;
  try {
    hipDeviceProp_t props{};
    hipcheck(hipGetDeviceProperties(&props, 0));
    require(std::string(props.gcnArchName).starts_with("gfx1151") && props.warpSize == 32,
            "expected gfx1151 wave32");
    std::string error;
    auto reader = gufo::core::GgufReader::OpenFile(argv[2], &error);
    require(bool(reader), error);
    auto weights = q::ModelWeights::Bind(*reader, &error);
    require(bool(weights), error);
    auto mtp = q::MtpWeights::Bind(*reader, weights->config, &error);
    require(bool(mtp), error);
    const auto& c = weights->config;
    std::unique_ptr<q::NgramTable> ngram;
    if (c.ple_layer >= 0) {
      const auto& t = weights->ple_table;
      ngram = q::NgramTable::Open(reader->GetMappedRegions()[t.shard].file_descriptor,
          t.file_offset, t.rows, c.ple_head_dim, t.type, &error);
      require(bool(ngram), error);
    }
    auto device = q::rocm::DeviceModel::Upload(*weights, *reader, &*mtp, reader.get(), &error);
    require(bool(device), error);
    q::rocm::Executor::Options options;
    options.max_batch = 2048; options.max_logit_rows = 8; options.max_speculative = 8;
    auto exec = q::rocm::Executor::Create(*device, ngram.get(), options, &error);
    require(bool(exec), error);
    constexpr unsigned rows = 33;
    std::array<int32_t, rows + 1> tokens;
    std::iota(tokens.begin(), tokens.end(), 42);
    std::vector<float> hidden((rows + 1) * c.HcDim());
    for (unsigned row = 0; row <= rows; ++row)
      for (size_t h = 0; h < c.HcDim(); ++h)
        hidden[row*c.HcDim()+h] = std::sin(float(h)*0.013f)*float(1u<<(h/c.hidden_size)) +
            0.01f*std::sin(float(h+row)*0.17f);
    Buffer input(hidden.size());
    hipcheck(hipMemcpy(input.data, hidden.data(), hidden.size()*sizeof(float), hipMemcpyHostToDevice));
    if (diagnose) {
      struct Trace {
        std::vector<float> norm, fused, attention, hidden, head, input, output;
        q::MtpTrace spans;
        explicit Trace(const q::Config& c) : norm(c.HcDim()), fused(c.HcDim()),
          attention(c.HcDim()), hidden(c.HcDim()), head(c.hidden_size),
          input(c.hidden_size), output(c.hidden_size),
          spans{norm,fused,attention,hidden,head,input,output} {}
      };
      unsigned reports=0;
      for (unsigned count : {8u,9u,32u,33u}) {
        Trace serial(c), chunk(c);
        for (unsigned arm=0;arm<2;++arm) {
          auto session=exec->CreateSession(gufo::core::SessionMode::kSpeculative,128,&error);
          require(bool(session),error);
          if (arm==0) {
            for(unsigned row=0;row<count;++row)
              require(exec->MtpForward(*session,std::span(tokens).subspan(row,1),0,
                {.trace=row+1==count?&serial.spans:nullptr},&error,input.data+row*c.HcDim()),error);
          } else {
            require(exec->MtpForward(*session,std::span(tokens).first(count),0,
                {.trace=&chunk.spans},&error,input.data),error);
          }
          require(session->LieCloseResources(&error),error);
        }
        const std::array<const char*,7> names={"norm","fused","attention","hidden","head","ffn-input","ffn-output"};
        const std::array<std::span<const float>,7> left={serial.norm,serial.fused,serial.attention,serial.hidden,serial.head,serial.input,serial.output};
        const std::array<std::span<const float>,7> right={chunk.norm,chunk.fused,chunk.attention,chunk.hidden,chunk.head,chunk.input,chunk.output};
        for(unsigned stage=0;stage<7;++stage) {
          size_t differences=0;double maximum=0;
          for(size_t i=0;i<left[stage].size();++i) {
            require(std::isfinite(left[stage][i])&&std::isfinite(right[stage][i]),"nonfinite stage");
            differences+=std::memcmp(&left[stage][i],&right[stage][i],sizeof(float))!=0;
            maximum=std::max(maximum,std::abs(double(left[stage][i])-right[stage][i]));
          }
          std::printf("{\"rows\":%u,\"stage\":\"%s\",\"different_elements\":%zu,\"max_abs\":%.9g}\n",count,names[stage],differences,maximum);++reports;
        }
      }
      input.close();require(exec->LieCloseResources(&error),error);
      require(device->LieCloseResources(&error),error);
      if(ngram)require(ngram->LieClose(&error),error);
      std::printf("{\"diagnostic_complete\":true,\"stage_reports\":%u,\"qualification\":false,\"timing\":false}\n",reports);
      return 0;
    }
    q::MtpCandidateLogits reference{};
    unsigned cases = 0, refusals = 0;
    bool replay_exact = true;
    for (bool kv_only : {false, true}) for (unsigned chunk : {1u,8u,9u,32u,33u}) {
      auto session = exec->CreateSession(gufo::core::SessionMode::kSpeculative, 128, &error);
      require(bool(session), error);
      for (unsigned offset = 0; offset < rows; offset += chunk) {
        const unsigned count = std::min(chunk, rows-offset);
        require(exec->MtpForward(*session, std::span(tokens).subspan(offset,count), 0,
            {.kv_only=kv_only}, &error, input.data+offset*c.HcDim()), error);
      }
      if (kv_only) {
        q::MtpCandidateLogits unused{};
        q::rocm::Executor::MtpHeadItem head{session.get(), {.candidates=&unused}};
        q::rocm::Executor::MtpBatchItem batch{session.get(), std::span(tokens).last(1), -1};
        require(!exec->MtpHeads(std::span(&head,1), &error), "invalid residual accepted by head");
        require(!exec->MtpForward(*session, std::span(tokens).last(1), -1, {}, &error), "invalid recursive residual accepted");
        require(!exec->MtpForwardBatch(std::span(&batch,1), &error), "invalid batched residual accepted");
        require(exec->MtpPosition(*session)==rows, "refusal mutated predictor position");
        refusals += 3;
      }
      q::MtpCandidateLogits actual{};
      require(exec->MtpForward(*session, std::span(tokens).last(1), 0,
          {.candidates=&actual}, &error, input.data+rows*c.HcDim()), error);
      require(actual.size > 0 && actual.size <= actual.ids.size(), "invalid predictor candidate count");
      if (!kv_only && chunk==1) reference=actual;
      const bool exact = equal(reference,actual);
      replay_exact = replay_exact && exact;
      unsigned differing_ids = 0, differing_logits = 0;
      double max_logit_abs = 0;
      for (size_t i = 0; i < actual.size; ++i) {
        require(std::isfinite(actual.logits[i]), "nonfinite predictor candidate");
        differing_ids += actual.ids[i] != reference.ids[i];
        differing_logits += std::memcmp(&actual.logits[i], &reference.logits[i], sizeof(float)) != 0;
        max_logit_abs = std::max(max_logit_abs,
            std::abs(double(actual.logits[i]) - reference.logits[i]));
      }
      ++cases;
      std::printf("{\"chunk\":%u,\"kv_only\":%s,\"candidate_bits_exact\":%s,"
          "\"differing_ids\":%u,\"differing_logits\":%u,\"max_logit_abs\":%.9g}\n",
          chunk,kv_only?"true":"false",exact?"true":"false",
          differing_ids,differing_logits,max_logit_abs);
      require(session->LieCloseResources(&error), error);
    }
    require(replay_exact, "predictor cache segmentation changed candidate bits");
    // Production PP2048 reaches a flattened 8192-row hidden projection on
    // HC4. A short replay alone cannot qualify its staging capacity.
    auto wide = exec->CreateSession(gufo::core::SessionMode::kSpeculative,4096,&error);
    require(bool(wide),error);
    std::vector<int32_t> wide_tokens(2048);
    std::iota(wide_tokens.begin(),wide_tokens.end(),42);
    require(exec->Forward(*wide,wide_tokens,0,nullptr,
        q::rocm::Executor::ForwardMode::kPrefill,&error),error);
    require(exec->MtpPosition(*wide)==2047,"wide prompt predictor frontier differs");
    q::MtpCandidateLogits wide_candidates{};
    q::rocm::Executor::MtpHeadItem wide_head{wide.get(),{.candidates=&wide_candidates}};
    require(!exec->MtpHeads(std::span(&wide_head,1),&error),"wide cache-only residual accepted");
    ++refusals;
    require(exec->MtpForward(*wide,std::span(wide_tokens).last(1),0,
        {.candidates=&wide_candidates},&error,input.data),error);
    require(exec->MtpPosition(*wide)==2048 && wide_candidates.size>0 &&
        wide_candidates.size<=wide_candidates.ids.size(),"wide catch-up result invalid");
    for(size_t i=0;i<wide_candidates.size;++i)
      require(std::isfinite(wide_candidates.logits[i]),"wide catch-up nonfinite candidate");
    require(wide->LieCloseResources(&error),error);
    puts("{\"prefill_capacity_tokens\":2048,\"flattened_hidden_rows\":8192,\"cache_frontier\":2048,\"passed\":true}");
    input.close();
    auto original = exec->CreateSession(gufo::core::SessionMode::kSpeculative, 128, &error);
    auto restored = exec->CreateSession(gufo::core::SessionMode::kSpeculative, 128, &error);
    require(bool(original) && bool(restored), error);
    require(exec->Forward(*original, std::span(tokens).first(2), 0, nullptr,
        q::rocm::Executor::ForwardMode::kPrefill, &error), error);
    require(exec->MtpPosition(*original)==1, "prompt predictor frontier differs");
    auto snapshot = [&](q::rocm::Session& s) {
      const auto bytes = exec->SnapshotBytes(s,1);
      require(bytes > 0 && bytes < (1ull<<30), "snapshot bound");
      std::vector<uint8_t> data(bytes);
      require(exec->SaveSnapshot(s,1,data,&error), error);
      return data;
    };
    q::rocm::Executor::SnapshotInfo info{};
    auto invalid = snapshot(*original);
    require(exec->RestoreSnapshot(*restored,invalid,&info,&error),error);
    q::MtpCandidateLogits before{}, after{};
    q::rocm::Executor::MtpHeadItem head{restored.get(), {.candidates=&after}};
    require(!exec->MtpHeads(std::span(&head,1), &error), "snapshot made omitted residual valid");
    ++refusals;
    require(exec->MtpForward(*original,std::span(tokens).subspan(1,1),0,{.candidates=&before},&error),error);
    auto valid = snapshot(*original);
    require(exec->RestoreSnapshot(*restored,valid,&info,&error),error);
    require(exec->MtpHeads(std::span(&head,1),&error),error);
    require(equal(before,after),"snapshot changed head bits");
    auto wrong_version=valid; wrong_version[7]='4';
    require(!exec->RestoreSnapshot(*restored,wrong_version,&info,&error),"old snapshot version accepted");
    ++refusals;
    require(exec->MtpHeads(std::span(&head,1),&error) && equal(before,after),"refused restore mutated residual");
    require(exec->MtpForward(*original,std::span(tokens).subspan(2,1),-1,{.candidates=&before},&error),error);
    require(exec->MtpForward(*restored,std::span(tokens).subspan(2,1),-1,{.candidates=&after},&error),error);
    require(equal(before,after),"restored recursive predictor differs");
    exec->MtpRewind(*restored,1);
    require(!exec->MtpHeads(std::span(&head,1),&error),"rewind retained stale residual"); ++refusals;
    restored->Reset();
    require(!exec->MtpHeads(std::span(&head,1),&error),"reset retained stale residual"); ++refusals;
    require(original->LieCloseResources(&error) && restored->LieCloseResources(&error),error);
    require(exec->LieCloseResources(&error),error);
    require(device->LieCloseResources(&error),error);
    if (ngram) require(ngram->LieClose(&error),error);
    std::printf("{\"complete\":true,\"replay_cases\":%u,\"refusals\":%u,\"snapshot_recursive_exact\":true,\"timing\":false}\n",cases,refusals);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr,"MTP model cache qualification failed: %s\n",e.what()); return 1;
  }
}
