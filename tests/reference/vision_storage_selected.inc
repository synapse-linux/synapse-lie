// SPDX-License-Identifier: MIT
// Exact selected caller bodies; CPU fake backend only.
void DeviceInput::LieStorage(hipStream_t stream) {
  lie_error error{};
  if(!storage_ && lie_hip_qwen_vision_input_open(0,stream,&storage_,&error)!=LIE_OK)
    throw std::runtime_error(error.message);
  if(lie_qwen_vision_input_bind(storage_,stream,&error)!=LIE_OK)
    throw std::runtime_error(error.message);
}

bool DeviceInput::LieCloseStorage(std::string* error) {
  // Session graphs retire first. Embedding/encoder ownership is separate.
  if(!storage_)return true;
  lie_error detail{};
  if(lie_qwen_vision_input_retire(storage_,&detail)==LIE_OK)return true;
  if(error)*error=detail.message;
  return false;
}

void DeviceInput::Configure(std::shared_ptr<const Prompt> prompt,
                            std::shared_ptr<Encoder> encoder,
                            hipStream_t stream) {
  if (prompt && !prompt->images.empty() && !encoder) {
    throw std::invalid_argument("image input has no vision encoder");
  }
  const bool reuse = prompt_ && prompt && !prompt->cache_identity.empty() &&
                     encoder_ == encoder &&
                     prompt_->cache_identity == prompt->cache_identity;
  prompt_ = std::move(prompt);
  encoder_ = std::move(encoder);
  if (!reuse)
    embeddings_.clear();
  if (prompt_)
    embeddings_.resize(prompt_->images.size());
  RestoreLayout(prompt_ ? prompt_->rope : RopeLayout{}, stream);
}

void DeviceInput::SetRopeScaling(const float* frequencies, std::uint32_t rotary_dim,
                                 float attention, hipStream_t stream) {
  if (!frequencies || !rotary_dim || (rotary_dim & 1) || !(attention > 0))
    throw std::invalid_argument("invalid LIE RoPE descriptor");
  LieStorage(stream);lie_error error{};
  if(lie_qwen_vision_input_scale(storage_,frequencies,rotary_dim,attention,&error)!=LIE_OK)
    throw std::runtime_error(error.message);
}

void DeviceInput::RestoreLayout(const RopeLayout& layout, hipStream_t stream) {
  layout.Validate(std::numeric_limits<std::int32_t>::max());
  if (layout == layout_ && (rope() != nullptr || layout.images.empty()))
    return;
  LieStorage(stream);lie_error error{};
  if(lie_qwen_vision_input_restore(storage_,layout.images.data(),layout.images.size(),&error)!=LIE_OK)
    throw std::runtime_error(error.message);
  layout_=layout;
}

DeviceInput::~DeviceInput() {
  if(!storage_)return;
  lie_error error{};
  if(lie_qwen_vision_input_close(&storage_,&error)!=LIE_OK) {
    // Final checked session root must retain this owner before destruction.
    std::fprintf(stderr,"%s\n",error.message);std::abort();
  }
}
