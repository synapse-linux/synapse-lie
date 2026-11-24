// SPDX-License-Identifier: MIT
// Uses the retained official Gufo f783fedb resolver and parser unchanged.
// CPU policy comparison, not inference, a benchmark change or a causal verdict.
#include "src/core/text_sampling_defaults.hpp"
#include "src/cli/serve/sampling_request.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <string>

extern "C" int lie_sampling_defaults_probe(const char *, float[4], int32_t *, int[3]);

int main() {
    struct Case {const char *name, *controls; bool thinking, equal;};
    const std::array cases{
        Case{"omitted_nothink", "", false, false},
        Case{"nullable_nothink", ",\"temperature\":null,\"top_p\":null,\"presence_penalty\":null", false, false},
        Case{"temperature_zero_only", ",\"temperature\":0", false, false},
        Case{"temperature_point7_only", ",\"temperature\":0.7", false, false},
        Case{"explicit_greedy_all", ",\"temperature\":0,\"top_p\":1,\"top_k\":0,\"presence_penalty\":0", false, true},
        Case{"explicit_nothink_all", ",\"temperature\":0.7,\"top_p\":0.8,\"top_k\":20,\"presence_penalty\":1.5", false, true},
        Case{"explicit_presence_zero_only", ",\"presence_penalty\":0", false, false},
        Case{"omitted_thinking", "", true, false},
    };
    for (const auto &c : cases) {
        const std::string wire = std::string("{\"model\":\"qwen3.8-flash-next\",\"messages\":[{\"role\":\"user\",\"content\":\"CPU policy probe\"}],\"chat_template_kwargs\":{\"enable_thinking\":") +
            (c.thinking ? "true" : "false") + "}" + c.controls + "}";
        float lie[4]; int32_t top_k; int flags[3];
        assert(lie_sampling_defaults_probe(wire.c_str(), lie, &top_k, flags) == 0);
        const auto body = gufo::json::parse(wire);
        const auto preset = gufo::sampling::ResolveTextSampling(
            gufo::sampling::TextModelPreset::kQwen38, c.thinking, {}, {});
        gufo::sampling::SamplingConfig reference;
        assert(!gufo::server::ParseSamplingConfig(body, preset, &reference));
        const bool equal = lie[0] == reference.temperature && lie[1] == reference.top_p &&
            lie[2] == reference.presence_penalty && lie[3] == reference.frequency_penalty &&
            top_k == reference.top_k;
        assert(equal == c.equal);
        if (lie[0] > 0 && top_k != 1) assert(flags[0] && !flags[1] && !flags[2]);
        if (lie[0] == 0) assert(!flags[0]);
        std::printf("{\"case\":\"%s\",\"thinking\":%s,\"LIE\":{\"temperature\":%.9g,\"top_p\":%.9g,\"top_k\":%d,\"presence_penalty\":%.9g,\"frequency_penalty\":%.9g},\"Gufo\":{\"temperature\":%.9g,\"top_p\":%.9g,\"top_k\":%d,\"presence_penalty\":%.9g,\"frequency_penalty\":%.9g},\"equal\":%s,\"LIE_source_policy\":{\"random\":%s,\"raw_argmax\":%s,\"verification_argmax\":%s},\"CPU_only\":true,\"model_run\":false}\n",
            c.name, c.thinking ? "true" : "false", lie[0], lie[1], top_k, lie[2], lie[3],
            reference.temperature, reference.top_p, reference.top_k, reference.presence_penalty,
            reference.frequency_penalty, equal ? "true" : "false", flags[0] ? "true" : "false",
            flags[1] ? "true" : "false", flags[2] ? "true" : "false");
    }
}
