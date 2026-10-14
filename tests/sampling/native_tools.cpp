// SPDX-License-Identifier: MIT
// HOST NOT-INFERENCE: private provider projection into C17 native grammars.
#include "src/core/json.hpp"
#include "src/core/json_constraint.hpp"
#include "src/core/sampling.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <thread>
using namespace gufo::sampling;
using Program = std::shared_ptr<const JsonConstraint>;
static const lie_tool_syntax qwen{LIE_TOOL_SYNTAX_ABI, sizeof(lie_tool_syntax),
  "<tool_call>", "</tool_call>", "\n<function=", ">\n", "</function>\n",
  "<parameter=", ">\n", "\n</parameter>\n", "</parameter>"};
static const char schema_text[] = R"({"type":"object","additionalProperties":false,"properties":{"s":{"type":"string","minLength":1,"maxLength":8},"n":{"type":"integer","minimum":1,"maximum":2}},"required":["s","n"]})";
static const std::string body = "<parameter=s>\na\"\\\r\n</parameter>\n<parameter=n>\n2\n</parameter>\n";
static const std::string call = "<tool_call>\n<function=exec>\n" + body + "</function>\n</tool_call>";
static bool accepts(const Program& p, const std::string& text) {
  auto state = p->Start();
  for (unsigned char c : text) state = p->Advance(state, c);
  return p->Complete(state);
}
template<class F> static void refused(F f) {
  bool rejected = false;
  try { f(); } catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
}
static size_t prefixes, draws;
static void masks_and_sampling(const Program& p, const std::string& text) {
  auto v = std::make_shared<ConstraintVocabulary>(260, [](uint32_t id) {
    return ConstraintVocabulary::Piece{id < 256 ? std::string(1, static_cast<char>(id))
      : id == 256 ? "" : id == 257 ? "</parameter>" : id == 258 ? "\n<function=" : "\"\\\r",
      id == 256};
  });
  auto c = std::make_shared<TokenConstraint>(); c->grammar = p; c->vocabulary = v;
  SamplingConfig config; config.constraint = c; config.seed = 77;
  SamplerState sampler(config); auto state = p->Start();
  for (size_t i = 0; i <= text.size(); ++i) {
    const auto mask = v->Allowed(*p, state);
    assert(mask[256] == p->Complete(state));
    assert(mask == *sampler.SamplingObservationAllowed());
    ++prefixes;
    if (i == text.size()) break;
    const uint32_t next = static_cast<unsigned char>(text[i]);
    assert(mask[next]);
    std::vector<float> logits(260, -1000); logits[next] = 10;
    // Every invalid continuation, including premature EOS, outranks the valid
    // one before masking. The real greedy sampler must still select next.
    for (size_t t = 0; t < mask.size(); ++t) if (!mask[t]) logits[t] = 100;
    auto rollback = sampler;
    assert(sampler.Sample(logits) == next && rollback.Sample(logits) == next);
    assert(sampler.rng_state() == rollback.rng_state());
    rollback.Accept(next);
    assert(*sampler.SamplingObservationAllowed() == mask);
    sampler.Accept(next); state = v->Accept(*p, state, next);
    assert(*sampler.SamplingObservationAllowed() == *rollback.SamplingObservationAllowed());
    ++draws;
  }
  assert(p->Complete(state));
  // Vocabulary pieces and byte-wise state must agree across their boundaries.
  state = p->Start();
  for (size_t i = 0; i < text.size();) {
    uint32_t token = static_cast<unsigned char>(text[i]); size_t bytes = 1;
    const char *pieces[] = {"</parameter>", "\n<function=", "\"\\\r"};
    for (size_t j = 0; j < 3; ++j) if (text.compare(i, std::char_traits<char>::length(pieces[j]), pieces[j]) == 0) {
      token = 257 + j; bytes = std::char_traits<char>::length(pieces[j]); break;
    }
    assert(v->Allowed(*p, state)[token]); state = v->Accept(*p, state, token); i += bytes;
  }
  assert(p->Complete(state));
}
static void keys(void) {
  std::array<uint8_t, LIE_TOOL_SYNTAX_KEY_BYTES> a{}, b{}; size_t an = 0, bn = 0;
  assert(lie_tool_syntax_key(&qwen, a.data(), &an));
  assert(a[0] == 0 && a[1] == 0 && a[2] == 0 && a[3] == LIE_TOOL_SYNTAX_ABI);
  lie_tool_syntax copy = qwen; assert(lie_tool_syntax_key(&copy, b.data(), &bn));
  assert(an == bn && a == b);
  copy.call_open = "ab"; copy.call_close = "c";
  assert(lie_tool_syntax_key(&copy, a.data(), &an));
  copy.call_open = "a"; copy.call_close = "bc";
  assert(lie_tool_syntax_key(&copy, b.data(), &bn)); assert(an == bn && a != b);
  copy.parameter_reserved = "absent"; b.fill(0x5a); bn = 999;
  assert(!lie_tool_syntax_key(&copy, b.data(), &bn));
  assert(bn == 999 && std::ranges::all_of(b, [](uint8_t c) { return c == 0x5a; }));
  std::string max(64, 'x');
  copy = {LIE_TOOL_SYNTAX_ABI, sizeof(copy), max.c_str(), max.c_str(), max.c_str(),
    max.c_str(), max.c_str(), max.c_str(), max.c_str(), max.c_str(), max.c_str()};
  assert(lie_tool_syntax_key(&copy, b.data(), &bn) && bn == b.size());
  copy.abi_version = 1;
  assert(!lie_tool_syntax_key(&copy, b.data(), &bn));
  copy.abi_version = LIE_TOOL_SYNTAX_ABI; const std::string over(65, 'x'); copy.call_open = over.c_str();
  assert(!lie_tool_syntax_key(&copy, b.data(), &bn));
}
int main() {
  keys(); const auto schema = gufo::json::parse(schema_text);
  const auto json = JsonConstraint::Compile(schema, true);
  auto params = JsonConstraint::ToolParameters(schema, true, qwen);
  assert(params != json && params->prompt() == json->prompt());
  assert(JsonConstraint::ToolParameters(schema, true, qwen) == params);
  assert(accepts(params, body) && !accepts(json, body));
  for (unsigned bits = 0; bits < 8; ++bits) {
    bool required = bits & 1, parallel = bits & 2, plain = bits & 4;
    Program answer = plain ? nullptr : json;
    const auto p = JsonConstraint::WithNativeTools(answer, {{"exec", params}}, required, parallel, qwen);
    assert(p == JsonConstraint::WithNativeTools(answer, {{"exec", params}}, required, parallel, qwen));
    assert(accepts(p, call) && accepts(p, " \n" + call));
    assert(accepts(p, call + call) == parallel);
    assert(accepts(p, "prose" + call) == (plain && !required));
    assert(!accepts(p, call + "tail"));
    assert(accepts(p, R"({"s":"a","n":1})") == !required);
    masks_and_sampling(p, call);
    const auto reasoning = JsonConstraint::WithReasoning(p);
    masks_and_sampling(reasoning, "thought</think>" + call);
  }
  const auto retained = JsonConstraint::WithNativeTools(nullptr, {{"exec", params}}, true, false, qwen);
  refused([&] { JsonConstraint::WithNativeTools(nullptr, {{"exec", json}}, true, false, qwen); });
  refused([&] { JsonConstraint::WithTools(nullptr, {{"exec", params}}, true, false); });
  refused([&] { JsonConstraint::WithNativeTools(params, {{"exec", params}}, true, false, qwen); });
  refused([&] { JsonConstraint::WithNativeTools(nullptr, {{"exec", nullptr}}, true, false, qwen); });
  refused([&] { JsonConstraint::WithNativeTools(nullptr, {{"bad>name", params}}, true, false, qwen); });
  // Each spelling participates in cache identity, even model fields not used
  // by the parameter grammar itself. Parameters cannot cross model formats.
  for (size_t i = 0; i < 9; ++i) {
    lie_tool_syntax s = qwen;
    const char **parts[] = {&s.call_open, &s.call_close, &s.function_open, &s.function_name_end,
      &s.function_close, &s.parameter_open, &s.parameter_name_end, &s.parameter_close, &s.parameter_reserved};
    std::string changed = i == 8 ? "parameter>" : std::string(*parts[i]) + "x";
    *parts[i] = changed.c_str();
    const auto distinct = JsonConstraint::ToolParameters(schema, true, s); assert(distinct != params);
    refused([&] { JsonConstraint::WithNativeTools(nullptr, {{"exec", distinct}}, true, false, qwen); });
  }
  // Concurrent cache gets use C17 ownership; local schema/syntax storage may
  // retire. Evicted grammar users and copied sampler states remain valid.
  std::vector<std::thread> threads;
  for (unsigned i = 0; i < 4; ++i) threads.emplace_back([&] {
    for (unsigned j = 0; j < 20; ++j) {
      auto p = JsonConstraint::ToolParameters(gufo::json::parse(schema_text), true, qwen);
      assert(accepts(JsonConstraint::WithNativeTools(nullptr, {{"exec", p}}, true, false, qwen), call));
    }
  });
  for (auto& t : threads) t.join();
  params.reset();
  for (unsigned i = 0; i < 20; ++i) {
    auto s = qwen; std::string changed = "<call" + std::to_string(i) + ">"; s.call_open = changed.c_str();
    auto p = JsonConstraint::ToolParameters(schema, true, s);
    (void)JsonConstraint::WithNativeTools(nullptr, {{"exec", p}}, true, false, s);
  }
  masks_and_sampling(retained, call);
  refused([&] { JsonConstraint::ToolParameters(gufo::json::parse(R"({"type":"object","properties":{"s":{"type":"string"}},"additionalProperties":false})"), true, qwen); });
  std::cout << "Native provider projection: " << prefixes << " token prefixes, " << draws
            << " real sampler draws; HOST NOT-INFERENCE; generation selection separate\n";
}
