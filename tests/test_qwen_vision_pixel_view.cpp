/* SPDX-License-Identifier: MIT */
#include "lie/qwen_vision_prompt_scope.h"
#include "src/models/qwen/vision/prompt.hpp"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>

int main() {
  using gufo::models::qwen::vision::Prompt;
  lie_error error{};
  lie_qwen_vision_prompt_scope* scope = nullptr;
  assert(lie_qwen_vision_prompt_scope_open(&scope, &error) == LIE_OK);
  Prompt prompt;
  prompt.scope.reset(scope);
  const std::uint8_t identity[32] = {1};
  for (unsigned i = 0; i < 2; ++i) {
    lie_qwen_vision_rgb_staging staging{};
    auto* rgb = lie_qwen_vision_rgb_allocate(&staging, 0, 6);
    assert(rgb);
    std::memset(rgb, static_cast<int>('a' + i), 6);
    const lie_qwen_image_grid grid{10u + 10u * i, 1, 1};
    assert(lie_qwen_vision_prompt_scope_append_rgb(scope, grid, identity,
        &staging, 0, 2, 1, &error) == LIE_OK);
    lie_qwen_vision_rgb_staging_close(&staging);
  }
  assert(lie_qwen_vision_prompt_scope_complete(scope, identity, &error) == LIE_OK);
  const lie_qwen_image_grid* grids = nullptr;
  std::size_t count = 0;
  assert(lie_qwen_vision_prompt_scope_grids(scope, &grids, &count, &error) == LIE_OK);
  prompt.rope.images = {grids, count};
  auto moved = std::move(prompt);
  assert(moved.ImageCount() == 2);
  for (std::size_t i = 0; i < moved.ImageCount(); ++i) {
    const std::uint8_t* owned = nullptr;
    std::size_t bytes = 0;
    std::uint32_t width = 0, height = 0;
    assert(lie_qwen_vision_prompt_scope_rgb(moved.scope.get(), i, &owned,
        &bytes, &width, &height, &error) == LIE_OK);
    const auto view = moved.ImagePixels(i);
    assert(view.pixels.data() == owned && view.pixels.size() == bytes &&
           view.width == width && view.height == height &&
           view.pixels[0] == static_cast<std::uint8_t>('a' + i));
  }
  bool refused = false;
  try { (void)moved.ImagePixels(2); }
  catch (const std::logic_error&) { refused = true; }
  assert(refused);
  return 0;
}
