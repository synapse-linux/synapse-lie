// SPDX-License-Identifier: MIT
// Provider-only vocabulary ownership and tokenizer calls. C17 owns the plan.
#ifndef LIE_GUFO_PROMPT_HPP
#define LIE_GUFO_PROMPT_HPP
#include "lie/prompt.h"
#include "src/models/qwen/tokenizer.hpp"
#include <stdexcept>
namespace lie_gufo {
class PromptVocabulary {
    std::vector<std::string> storage_;
    std::vector<lie_prompt_special> view_;
public:
    explicit PromptVocabulary(const gufo::tokenization::QwenTokenizer &tokenizer) {
        // Build once per model owner; no vocabulary scan on each chat request.
        for (size_t i=0;i<tokenizer.GetVocabSize();++i) {
            if (!tokenizer.IsSpecialToken(static_cast<uint32_t>(i))) continue;
            auto text=tokenizer.DecodeTokenCopy(static_cast<uint32_t>(i));
            if (text.empty() || text.size()>LIE_PROMPT_MAX_SPECIAL_BYTES ||
                storage_.size()==LIE_PROMPT_MAX_SPECIALS)
                throw std::invalid_argument("model special-token vocabulary exceeds prompt bounds");
            storage_.push_back(std::move(text));
        }
        view_.reserve(storage_.size());
        for (const auto &text:storage_) view_.push_back({text.data(),text.size()});
    }
    PromptVocabulary(const PromptVocabulary&)=delete;
    PromptVocabulary& operator=(const PromptVocabulary&)=delete;
    std::span<const lie_prompt_special> view() const noexcept { return view_; }
};
inline std::vector<gufo::tokenization::TokenId> encode_prompt(
    const gufo::tokenization::QwenTokenizer &tokenizer,const PromptVocabulary &vocabulary,
    std::string_view text,std::span<const lie_prompt_span> content,
    size_t begin,size_t end) {
    if (content.size()>LIE_PROMPT_MAX_SPANS)
        throw std::invalid_argument("chat content span limit exceeded");
    lie_prompt_description d;lie_prompt_description_init(&d);
    d.text=text.data();d.bytes=text.size();d.begin=begin;d.end=end;
    d.content=content.data();d.content_count=content.size();
    d.specials=vocabulary.view().data();d.special_count=vocabulary.view().size();
    std::vector<lie_prompt_segment> plan(content.size()*2+1);
    size_t count=0;
    if (lie_prompt_plan(&d,plan.data(),plan.size(),&count)!=LIE_PROMPT_OK)
        throw std::invalid_argument("invalid literal-content tokenization plan");
    std::vector<gufo::tokenization::TokenId> tokens;
    gufo::tokenization::TokenizerOptions options;
    options.add_bos=false;options.add_eos=false;
    for (size_t i=0;i<count;++i) {
        options.parse_special_tokens=plan[i].parse_special;
        auto part=tokenizer.Encode(text.substr(plan[i].offset,plan[i].bytes),options);
        if (count==1) return part; // Ordinary prompts keep the exact original call.
        tokens.insert(tokens.end(),part.begin(),part.end());
    }
    return tokens;
}
} // namespace lie_gufo
#endif
