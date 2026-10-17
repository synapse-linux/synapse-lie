/* SPDX-License-Identifier: MIT */
#include "src/models/qwen/vision/device_input.hpp"
#include "lie/qwen_vision_prompt_scope.h"

#include <cassert>
#include <memory>
#include <stdexcept>

int main() {
  namespace vision = gufo::models::qwen::vision;
  vision::DeviceInput input;
  auto malformed = std::make_shared<vision::Prompt>();
  lie_qwen_vision_prompt_scope* scope = nullptr;
  lie_error error{};
  assert(lie_qwen_vision_prompt_scope_open(&scope, &error) == LIE_OK);
  malformed->scope.reset(scope);
  assert(lie_qwen_vision_prompt_scope_complete(scope, nullptr, &error) == LIE_OK);
  const vision::ImageGrid invalid_grid{0, 0, 1};
  malformed->rope.images = {&invalid_grid, 1};

  bool rejected = false;
  try {
    input.Configure(malformed, nullptr, nullptr);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
  // No request was committed: this host-only injection must return before
  // consulting the malformed grid or any HIP resource.
  input.Inject(nullptr, 0, 1, 1, 1, nullptr);
  return 0;
}
