/* SPDX-License-Identifier: MIT */
#ifndef LIE_GUFO_VISION_TOKENIZER_HPP
#define LIE_GUFO_VISION_TOKENIZER_HPP

#include "lie/qwen_tokenizer.h"
#include "src/models/qwen/tokenizer.hpp"
#include <new>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace lie_gufo {
/* Provider's vision prompt keeps one image/prefix algorithm. This leaf maps
 * the already-owned C17 tokenizer's single-pass output into its token view. */
inline std::vector<gufo::tokenization::TokenId> encode_vision_tokens(
    const void *context,std::string_view text) {
    int32_t *ids=nullptr;size_t count=0;lie_error detail{};
    const auto status=lie_qwen_tokenize_alloc(
        static_cast<const lie_qwen_tokenizer *>(context),text.data(),text.size(),
        1,&ids,&count,&detail);
    struct OwnedIds {
        int32_t *data;
        ~OwnedIds(){lie_qwen_token_ids_free(&data);}
    } owned{ids};
    if(status==LIE_RESOURCE_LIMIT)throw std::bad_alloc();
    if(status!=LIE_OK)throw std::invalid_argument(detail.message);
    std::vector<gufo::tokenization::TokenId> tokens;
    tokens.reserve(count);
    for(size_t i=0;i<count;++i)
        tokens.push_back(static_cast<gufo::tokenization::TokenId>(owned.data[i]));
    return tokens;
}
} // namespace lie_gufo
#endif
