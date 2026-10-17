/* SPDX-License-Identifier: MIT */
/* CPU parity of the selected C17 tokenizer and pinned vision prompt path. */
#include "lie/qwen_tokenizer.h"
#include "lie/qwen_chat.h"
#include "gufo_vision_tokenizer.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/vision/prompt.hpp"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void compare(const gufo::models::qwen::vision::Prompt& a,
             const gufo::models::qwen::vision::Prompt& b) {
  if (a.tokens != b.tokens ||
      a.stable_prefix_tokens != b.stable_prefix_tokens ||
      a.cache_identity != b.cache_identity ||
      a.images.size() != b.images.size() ||
      a.rope.images.size() != b.rope.images.size())
    throw std::runtime_error("vision prompt token, rope or identity mismatch");
  for (std::size_t i = 0; i < a.rope.images.size(); ++i) {
    const auto& x = a.rope.images[i];
    const auto& y = b.rope.images[i];
    if (x.offset != y.offset || x.height != y.height || x.width != y.width)
      throw std::runtime_error("vision RoPE grid mismatch");
  }
  for (std::size_t i = 0; i < a.images.size(); ++i) {
    if (a.images[i].prefix_identity != b.images[i].prefix_identity ||
        a.images[i].pixels.width != b.images[i].pixels.width ||
        a.images[i].pixels.height != b.images[i].pixels.height ||
        a.images[i].pixels.pixels != b.images[i].pixels.pixels)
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
      const auto actual = gufo::models::qwen::vision::PrepareEncoded(
          lie_gufo::encode_vision_tokens, native, messages, {}, options,
          "synthetic-mmproj", 4096);
      compare(expected, actual);
      if (actual.tokens.empty()) throw std::runtime_error("empty vision prompt");
      if (label == "image") {
        if (actual.images.size() != 1)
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
    lie_qwen_tokenizer_close(&native);
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "vision tokenizer parity: %s\n", ex.what());
    return 1;
  }
  return 0;
}
