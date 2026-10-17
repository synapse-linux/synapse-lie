/* SPDX-License-Identifier: MIT */
/* CPU parity of the selected C17 tokenizer and pinned vision prompt path. */
#include "lie/qwen_tokenizer.h"
#include "lie/qwen_chat.h"
#include "lie/qwen_vision_prepare.h"
#include "gufo_vision_tokenizer.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/vision/prompt.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
#ifdef LIE_VISION_PROMPT_C17_TOKENS
lie_status encode_owned(void* context, const char* text, std::size_t bytes,
                        std::uint32_t** out, std::size_t* count,
                        lie_error* error) {
  std::int32_t* ids = nullptr;
  const auto status = lie_qwen_tokenize_alloc(
      static_cast<const lie_qwen_tokenizer*>(context), text, bytes, 1,
      &ids, count, error);
  *out = reinterpret_cast<std::uint32_t*>(ids);
  return status;
}
void release_owned(void*, std::uint32_t** ids) {
  auto* signed_ids = reinterpret_cast<std::int32_t*>(*ids);
  lie_qwen_token_ids_free(&signed_ids);
  *ids = nullptr;
}
gufo::models::qwen::vision::Prompt prepare_owned(
    const lie_qwen_tokenizer* tokenizer,
    const std::vector<gufo::tokenization::ChatMessage>& messages,
    const gufo::tokenization::ChatTemplateOptions& options) {
  std::vector<std::size_t> offsets;
  std::size_t stable_bytes = 0;
  std::string render_error;
  const auto rendered = gufo::tokenization::QwenChatTemplate::Render(
      messages, {}, options, &render_error, &offsets, &stable_bytes);
  if (!rendered) throw std::runtime_error(render_error);
  std::vector<lie_image_input> images;
  for (std::size_t message = 0; message < messages.size(); ++message)
    for (const auto& image : messages[message].images)
      images.push_back({image.bytes->data(), image.bytes->size(),
                        LIE_IMAGE_PNG, static_cast<std::uint32_t>(message),
                        image.offset});
  constexpr std::string_view identity = "synthetic-mmproj";
  const lie_qwen_vision_prepare_request request{
      rendered->data(), rendered->size(), offsets.data(), images.data(),
      images.size(), stable_bytes, identity.data(), identity.size(), 4096};
  const lie_qwen_vision_token_callbacks callbacks{
      const_cast<lie_qwen_tokenizer*>(tokenizer), encode_owned, release_owned};
  lie_qwen_vision_prepared prepared{};
  lie_error error{};
  if (lie_qwen_vision_prepare_rendered(&request, &callbacks, &prepared,
                                      &error) != LIE_OK)
    throw std::runtime_error(error.message);
  gufo::models::qwen::vision::Prompt prompt;
  prompt.scope.reset(prepared.scope);
  prompt.tokens = {prepared.tokens, prepared.token_count};
  prompt.rope.images = {prepared.grids, prepared.grid_count};
  prompt.stable_prefix_tokens = prepared.stable_prefix_tokens;
  if (!images.empty()) {
    auto bad = request;
    std::size_t missing_marker = rendered->size();
    bad.image_offsets = &missing_marker;
    lie_qwen_vision_prepared unchanged{};
    if (lie_qwen_vision_prepare_rendered(&bad, &callbacks, &unchanged,
                                        &error) == LIE_OK || unchanged.scope)
      throw std::runtime_error("invalid marker published a Vision scope");
  }
  return prompt;
}
#endif
template<class Prompt>
std::span<const std::uint8_t> cache_identity(const Prompt& prompt) {
  if constexpr (requires { prompt.CacheIdentity(); })
    return prompt.CacheIdentity();
  else
    return prompt.cache_identity;
}
template<class Prompt>
std::size_t image_count(const Prompt& prompt) {
  if constexpr (requires { prompt.ImageCount(); })
    return prompt.ImageCount();
  else
    return prompt.images.size();
}
template<class Prompt>
auto image_pixels(const Prompt& prompt, std::size_t index) {
  if constexpr (requires { prompt.ImagePixels(index); })
    return prompt.ImagePixels(index);
  else
    return prompt.images[index].pixels;
}
template<class Prompt>
concept HasImageVector = requires(const Prompt& prompt) { prompt.images; };
void compare(const gufo::models::qwen::vision::Prompt& a,
             const gufo::models::qwen::vision::Prompt& b) {
  if (!std::ranges::equal(a.tokens, b.tokens) ||
      a.stable_prefix_tokens != b.stable_prefix_tokens ||
      cache_identity(a).size() != cache_identity(b).size() ||
      image_count(a) != image_count(b) ||
      a.rope.images.size() != b.rope.images.size())
    throw std::runtime_error("vision prompt token, rope or identity mismatch");
  if (!std::equal(cache_identity(a).begin(), cache_identity(a).end(),
                  cache_identity(b).begin()))
    throw std::runtime_error("vision cache identity mismatch");
  for (std::size_t i = 0; i < a.rope.images.size(); ++i) {
    const auto& x = a.rope.images[i];
    const auto& y = b.rope.images[i];
    if (x.offset != y.offset || x.height != y.height || x.width != y.width)
      throw std::runtime_error("vision RoPE grid mismatch");
  }
  for (std::size_t i = 0; i < image_count(a); ++i) {
    const auto a_prefix = a.IdentityForPrefix(a.rope.images[i].offset + 1);
    const auto b_prefix = b.IdentityForPrefix(b.rope.images[i].offset + 1);
    const auto a_pixels = image_pixels(a, i);
    const auto b_pixels = image_pixels(b, i);
    if (a_prefix.size() != b_prefix.size() ||
        !std::equal(a_prefix.begin(), a_prefix.end(), b_prefix.begin(),
                    b_prefix.end()) ||
        a_pixels.width != b_pixels.width ||
        a_pixels.height != b_pixels.height ||
        a_pixels.pixels.size() != b_pixels.pixels.size() ||
        !std::equal(a_pixels.pixels.begin(), a_pixels.pixels.end(),
                    b_pixels.pixels.begin()))
      throw std::runtime_error("vision image or prefix mismatch");
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  try {
    lie_error error{};
    lie_gguf_catalog* catalog = nullptr;
    lie_qwen_tokenizer* native = nullptr;
    if (lie_gguf_catalog_open(argv[1], &catalog, &error) != LIE_OK ||
        lie_qwen_tokenizer_open(catalog, &native, &error) != LIE_OK)
      throw std::runtime_error(error.message);
    lie_gguf_catalog_close(&catalog);
    std::string why;
    auto reader = gufo::core::GgufReader::OpenFile(argv[1], &why);
    if (!reader) throw std::runtime_error(why);
    auto oracle = gufo::tokenization::QwenTokenizer::CreateFromGguf(*reader, &why);
    if (!oracle) throw std::runtime_error(why);
    std::ifstream image_file(argv[2], std::ios::binary);
    if (!image_file) throw std::runtime_error("cannot read synthetic PNG fixture");
    auto image_bytes = std::make_shared<const std::vector<std::uint8_t>>(
        std::istreambuf_iterator<char>(image_file), std::istreambuf_iterator<char>());
    if (image_bytes->empty()) throw std::runtime_error("empty PNG fixture");
    using gufo::tokenization::ChatMessage;
    using gufo::tokenization::ChatRole;
    std::vector<ChatMessage> messages{{ChatRole::kSystem, "Inspect the input."},
                                      {ChatRole::kUser, "Describe this image."}};
    const gufo::tokenization::ChatTemplateOptions options{};
    const auto verify = [&](std::string_view label) {
      const auto expected = gufo::models::qwen::vision::Prepare(
          *oracle, messages, {}, options, "synthetic-mmproj", 4096);
      auto actual = gufo::models::qwen::vision::PrepareEncoded(
          lie_gufo::encode_vision_tokens, native, messages, {}, options,
          "synthetic-mmproj", 4096);
      compare(expected, actual);
#ifdef LIE_VISION_PROMPT_C17_TOKENS
      auto owned = prepare_owned(native, messages, options);
      compare(expected, owned);
#endif
      auto relocated = std::move(actual);
      compare(expected, relocated);
#ifdef LIE_VISION_PROMPT_C17_TOKENS
      static_assert(!HasImageVector<gufo::models::qwen::vision::Prompt>);
      if (relocated.scope) {
        const std::uint32_t* owned = nullptr;
        std::size_t count = 0;
        const lie_qwen_image_grid* owned_grids = nullptr;
        std::size_t grid_count = 0;
        if (lie_qwen_vision_prompt_scope_tokens(relocated.scope.get(),
                &owned, &count, &error) != LIE_OK ||
            owned != relocated.tokens.data() || count != relocated.tokens.size() ||
            lie_qwen_vision_prompt_scope_grids(relocated.scope.get(),
                &owned_grids, &grid_count, &error) != LIE_OK ||
            owned_grids != relocated.rope.images.data() ||
            grid_count != relocated.rope.images.size())
          throw std::runtime_error("vision token or grid view lost C17 owner after move");
        for (std::size_t i = 0; i < image_count(relocated); ++i) {
          const std::uint8_t* owned_rgb = nullptr;
          std::size_t owned_bytes = 0;
          std::uint32_t owned_width = 0, owned_height = 0;
          if (lie_qwen_vision_prompt_scope_rgb(relocated.scope.get(), i,
                  &owned_rgb, &owned_bytes, &owned_width, &owned_height,
                  &error) != LIE_OK)
            throw std::runtime_error("vision RGB8 lookup lost C17 owner after move");
          const auto pixels = relocated.ImagePixels(i);
          if (pixels.pixels.data() != owned_rgb ||
              pixels.pixels.size() != owned_bytes ||
              pixels.width != owned_width || pixels.height != owned_height)
            throw std::runtime_error("vision pixel view differs from C17 owner");
        }
      }
#endif
      if (relocated.tokens.empty()) throw std::runtime_error("empty vision prompt");
      if (relocated.rope.images.empty() &&
          !relocated.rope.Prefix(0).images.empty())
        throw std::runtime_error("empty vision layout gained a grid");
      if (label == "two-images") {
        if (image_count(relocated) != 2)
          throw std::runtime_error("two-image prompt lost an image");
        const auto first_layout = relocated.rope.Prefix(
            relocated.rope.images[0].offset + 1);
        const auto second_layout = relocated.rope.Prefix(
            relocated.rope.images[1].offset + 1);
        if (first_layout.images.size() != 1 ||
            second_layout.images.size() != 2 ||
            first_layout.images[0] != relocated.rope.images[0] ||
            second_layout.images[1] != relocated.rope.images[1])
          throw std::runtime_error("two-image RoPE prefix order mismatch");
        const auto first = relocated.IdentityForPrefix(relocated.rope.images[0].offset + 1);
        const auto second = relocated.IdentityForPrefix(relocated.rope.images[1].offset + 1);
        if (first.size() != 32 || second.size() != 32 ||
            cache_identity(relocated).size() != 32 ||
            std::equal(first.begin(), first.end(), second.begin()) ||
            !std::equal(second.begin(), second.end(),
                        cache_identity(relocated).begin()))
          throw std::runtime_error("two-image prefix identity order mismatch");
      }
      if (label == "image") {
        if (image_count(relocated) != 1)
          throw std::runtime_error("image was not prepared");
        lie_chat_message native_messages[] = {
            {LIE_CHAT_SYSTEM, "Inspect the input.", 18},
            {LIE_CHAT_USER, "Describe this image.", 20}};
        lie_chat_template native_chat{native_messages, nullptr, 2, nullptr, 0, 0, {}};
        native_chat.reasoning = {LIE_THINKING_ON, LIE_REASONING_XHIGH, 0, 0, 0};
        lie_image_input input{image_bytes->data(), image_bytes->size(),
                              LIE_IMAGE_PNG, 1, 9};
        lie_qwen_chat_options native_options;
        lie_qwen_chat_options_init(&native_options);
        std::size_t rendered_bytes = 0, offset_count = 0, stable_bytes = 0;
        if (lie_qwen_chat_render_vision(&native_chat, &native_options, &input, 1,
              false, nullptr, 0, &rendered_bytes, nullptr, 0, &offset_count,
              &stable_bytes, &error) != LIE_BUFFER_SMALL || offset_count != 1)
          throw std::runtime_error("cannot size C17 vision rendering");
        std::string rendered(rendered_bytes, char{});
        std::size_t offset = 0;
        if (lie_qwen_chat_render_vision(&native_chat, &native_options, &input, 1,
              false, rendered.data(), rendered.size() + 1, &rendered_bytes,
              &offset, 1, &offset_count, &stable_bytes, &error) != LIE_OK)
          throw std::runtime_error(error.message);
        const auto owned = gufo::models::qwen::vision::PrepareRenderedEncoded(
            lie_gufo::encode_vision_tokens, native, messages, rendered,
            std::span<const std::size_t>(&offset, 1), stable_bytes,
            "synthetic-mmproj", 4096);
        compare(expected, owned);
      }
    };
    verify("text");
    messages[1].images.push_back({9, image_bytes});
    verify("image");
    messages[1].images.push_back({20, image_bytes});
    verify("two-images");
    lie_qwen_tokenizer_close(&native);
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "vision tokenizer parity: %s\n", ex.what());
    return 1;
  }
  return 0;
}
