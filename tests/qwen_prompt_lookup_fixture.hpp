// SPDX-License-Identifier: MIT
// Test-only interface shim. Production ownership and matching are C17.
#ifndef LIE_TEST_QWEN_PROMPT_LOOKUP_FIXTURE_HPP
#define LIE_TEST_QWEN_PROMPT_LOOKUP_FIXTURE_HPP
#include "lie/qwen_prompt_lookup.h"
#include <cstdint>
#include <span>
#include <stdexcept>
class LiePromptLookupFixture {
 public:
  static constexpr std::size_t kKeyTokens=3, kMinMatch=12, kSampledMinMatch=24;
  static constexpr std::size_t kMaxMatch=64, kMaxCandidates=16;
  static constexpr std::uint32_t kNoState=UINT32_MAX;
  struct State { std::uint32_t resume{kNoState}, request_start{kNoState}; };
  struct Match { std::size_t start{0},length{0}; };
  explicit LiePromptLookupFixture(std::uint32_t capacity=8192):capacity_(capacity) {
    Check(lie_qwen_prompt_lookup_open(capacity,SIZE_MAX,&p_,nullptr));
  }
  ~LiePromptLookupFixture(){lie_qwen_prompt_lookup_close(&p_);}
  LiePromptLookupFixture(const LiePromptLookupFixture&)=delete;
  LiePromptLookupFixture& operator=(const LiePromptLookupFixture&)=delete;
  void Clear(){lie_qwen_prompt_lookup_clear(p_);}
  void BeginRequest(){lie_qwen_prompt_lookup_begin_request(p_);}
  bool Step(std::size_t position){bool eligible=false;
    Check(lie_qwen_prompt_lookup_step(p_,static_cast<std::uint32_t>(position),&eligible,nullptr));return eligible;}
  State Save()const{lie_qwen_prompt_lookup_state s;
    Check(lie_qwen_prompt_lookup_save(p_,&s,nullptr));return {s.resume,s.request_start};}
  static bool Valid(const State&s,std::size_t count){
    return count<=UINT32_MAX&&lie_qwen_prompt_lookup_state_valid({s.resume,s.request_start},static_cast<std::uint32_t>(count));}
  void Restore(const State&s){Check(lie_qwen_prompt_lookup_restore(p_,{s.resume,s.request_start},capacity_,nullptr));}
  void Observe(std::size_t start,std::size_t proposed,std::size_t accepted){
    Check(lie_qwen_prompt_lookup_observe(p_,static_cast<std::uint32_t>(start),
      static_cast<std::uint32_t>(proposed),static_cast<std::uint32_t>(accepted),nullptr));}
  void Extend(std::span<const std::int32_t> committed,bool prompt_only=false){
    Check(lie_qwen_prompt_lookup_extend(p_,committed.data(),committed.size(),prompt_only,nullptr));}
  std::size_t IndexedTokens()const{return lie_qwen_prompt_lookup_indexed(p_);}
  lie_qwen_prompt_lookup *native()const{return p_;}
  Match Find(std::span<const std::int32_t> committed,std::span<const std::int32_t> tail,
    std::size_t minimum=kMinMatch)const{lie_qwen_prompt_lookup_match m;
    Check(lie_qwen_prompt_lookup_find(p_,committed.data(),committed.size(),tail.data(),tail.size(),
      static_cast<std::uint32_t>(minimum),&m,nullptr));return {m.start,m.length};}
 private:
  static void Check(lie_status s){if(s!=LIE_OK)throw std::runtime_error("C17 prompt lookup fixture refused valid reference operation");}
  lie_qwen_prompt_lookup *p_{};std::uint32_t capacity_;
};
#ifdef LIE_LOOKUP_REFERENCE_TEST_OWNED
namespace gufo::models::qwen38_flash_next { using PromptLookup=LiePromptLookupFixture; }
#endif
#endif
