// SPDX-License-Identifier: MIT
// Exact selected caller bodies; CPU fake backend only.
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
  lie_frequencies_ = frequencies;
  lie_attention_ = attention;
  lie_rotary_dim_ = rotary_dim;
  if (!descriptor_) Check(hipMalloc(&descriptor_, sizeof(DeviceRope)));
  const DeviceRope descriptor{positions_, layout_.PrefixLength(), layout_.Delta(),
                              lie_frequencies_, lie_attention_, lie_rotary_dim_};
  Check(hipMemcpyAsync(descriptor_, &descriptor, sizeof(descriptor),
                       hipMemcpyHostToDevice, stream));
  Check(hipStreamSynchronize(stream));
}

void DeviceInput::RestoreLayout(const RopeLayout& layout, hipStream_t stream) {
  layout.Validate(std::numeric_limits<std::int32_t>::max());
  if (layout == layout_ && (descriptor_ != nullptr || layout.images.empty()))
    return;
  const auto length = layout.PrefixLength();
  if (descriptor_ == nullptr)
    Check(hipMalloc(&descriptor_, sizeof(DeviceRope)));
  if (length > capacity_) {
    Check(hipStreamSynchronize(stream));
    if (positions_ != nullptr)
      Check(hipFree(positions_));
    positions_ = nullptr;
    capacity_ = 0;
    Check(
        hipMalloc(&positions_, std::size_t{length} * 3 * sizeof(std::int32_t)));
    capacity_ = length;
  }
  std::vector<std::array<std::int32_t, 3>> positions(length);
  for (std::uint32_t token = 0; token < length; ++token)
    positions[token] = layout.Position(token);
  if (length != 0) {
    Check(hipMemcpyAsync(positions_, positions.data(),
                         positions.size() * sizeof(positions[0]),
                         hipMemcpyHostToDevice, stream));
  }
  const DeviceRope descriptor{positions_, length, layout.Delta(),
                              lie_frequencies_, lie_attention_, lie_rotary_dim_};
  Check(hipMemcpyAsync(descriptor_, &descriptor, sizeof(descriptor),
                       hipMemcpyHostToDevice, stream));
  Check(hipStreamSynchronize(stream));
  layout_ = layout;
}

DeviceInput::~DeviceInput() {
  if (descriptor_ != nullptr)
    (void)hipFree(descriptor_);
  if (positions_ != nullptr)
    (void)hipFree(positions_);
}
