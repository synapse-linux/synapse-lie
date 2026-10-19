// SPDX-License-Identifier: MIT
// Exact selected C17 bridge methods.
std::array<std::int32_t, 3> RopeLayout::Position(std::uint32_t physical) const {
  std::array<std::int32_t,3> out{};lie_error error{};
  if(lie_qwen_vision_layout_position(images.data(),images.size(),physical,out.data(),&error)!=LIE_OK)
    throw std::invalid_argument(error.message);
  return out;
}

std::int32_t RopeLayout::Delta() const {
  std::int32_t out=0;lie_error error{};
  if(lie_qwen_vision_layout_delta(images.data(),images.size(),&out,&error)!=LIE_OK)
    throw std::invalid_argument(error.message);
  return out;
}

std::uint32_t RopeLayout::PrefixLength() const {
  std::uint32_t out=0;lie_error error{};
  if(lie_qwen_vision_layout_prefix(images.data(),images.size(),&out,&error)!=LIE_OK)
    throw std::invalid_argument(error.message);
  return out;
}

RopeLayout RopeLayout::Prefix(std::uint32_t token_count) const {
  std::size_t count=0;lie_error error{};
  if(lie_qwen_vision_layout_kept(images.data(),images.size(),token_count,&count,&error)!=LIE_OK)
    throw std::invalid_argument(error.message);
  RopeLayout prefix;prefix.images.assign(images.begin(),images.begin()+count);return prefix;
}

void RopeLayout::Validate(std::uint32_t max_context) const {
  lie_error error{};
  if(lie_qwen_vision_layout_validate(images.data(),images.size(),max_context,&error)!=LIE_OK)
    throw std::invalid_argument(error.message);
}
