// SPDX-License-Identifier: MIT
// Original MIT Gufo f783fedb, selected r38.
std::array<std::int32_t, 3> RopeLayout::Position(std::uint32_t physical) const {
  std::int64_t delta = 0;
  for (const auto& image : images) {
    if (physical < image.offset)
      break;
    const std::uint64_t count = std::uint64_t{image.height} * image.width;
    if (physical - image.offset < count) {
      const auto start = static_cast<std::int32_t>(image.offset + delta);
      const auto index = physical - image.offset;
      return {start, start + static_cast<std::int32_t>(index / image.width),
              start + static_cast<std::int32_t>(index % image.width)};
    }
    delta += static_cast<std::int64_t>(std::max(image.height, image.width)) -
             static_cast<std::int64_t>(count);
  }
  const auto value = static_cast<std::int32_t>(physical + delta);
  return {value, value, value};
}

std::int32_t RopeLayout::Delta() const {
  const auto end = PrefixLength();
  return Position(end)[0] - static_cast<std::int32_t>(end);
}

std::uint32_t RopeLayout::PrefixLength() const {
  if (images.empty())
    return 0;
  const auto& last = images.back();
  return last.offset + last.height * last.width;
}

RopeLayout RopeLayout::Prefix(std::uint32_t token_count) const {
  RopeLayout prefix;
  for (const auto& image : images) {
    if (image.offset >= token_count)
      break;
    prefix.images.push_back(image);
  }
  return prefix;
}

void RopeLayout::Validate(std::uint32_t max_context) const {
  if (images.size() > 256)
    throw std::invalid_argument("too many image grids");
  std::uint64_t previous_end = 0;
  for (const auto& image : images) {
    const std::uint64_t count = std::uint64_t{image.height} * image.width;
    if (image.height == 0 || image.width == 0 || image.offset < previous_end ||
        std::uint64_t{image.offset} + count > max_context ||
        max_context > static_cast<std::uint32_t>(
                          std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("invalid image position layout");
    }
    previous_end = image.offset + count;
  }
}
