// SPDX-License-Identifier: MIT
// Calls the independently fetched, unmodified pinned upstream policy on CPU.
// No upstream server, model constructor, forward or sampler is linked/run.
#include "src/core/text_sampling_defaults.hpp"
#include <cassert>
#include <cstdio>

int main() {
  namespace gs = gufo::sampling;
  const auto emit = [](const char *name, const gs::SamplingConfig &c) {
    std::printf("{\"case\":\"%s\",\"temperature\":%.9g,\"top_p\":%.9g,"
                "\"top_k\":%d,\"presence_penalty\":%.9g,\"seed\":%lld}\n",
                name, c.temperature, c.top_p, c.top_k, c.presence_penalty,
                static_cast<long long>(c.seed));
  };
  gufo::core::ModelConfig model;
  model.architecture = "qwen4exp";
  const auto preset = gs::TextPreset(model);
  assert(preset == gs::TextModelPreset::kQwen38);
  const gs::SamplingConfig greedy;
  emit("thinking_off_omitted", gs::ResolveTextSampling(preset, false, greedy, {}));
  emit("thinking_on_omitted", gs::ResolveTextSampling(preset, true, greedy, {}));
  emit("thinking_unspecified_omitted", gs::ResolveTextSampling(preset, std::nullopt, greedy, {}));
  gs::SamplingOverrides zero;
  zero.temperature = true;
  zero.presence_penalty = true;
  emit("explicit_zero", gs::ResolveTextSampling(preset, false, greedy, zero));
  emit("all_explicit_greedy", gs::ResolveTextSampling(preset, false, greedy, gs::SamplingOverrides::All()));
  emit("unknown_model", gs::ResolveTextSampling(gs::TextModelPreset::kUnspecified, false, greedy, {}));
}
