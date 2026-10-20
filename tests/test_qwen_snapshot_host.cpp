/* SPDX-License-Identifier: MIT */
#include "lie/qwen_snapshot_host.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

struct MtpLengthState {
  std::array<float, 7> successes, failures;
  std::uint32_t retry_tokens, probe_depth, explored_depth, probe_delay,
      failed_depths;
};
struct PreviousHeader {
  std::array<char, 8> magic;
  std::uint32_t version, vocab_size, token_count, hidden_rows;
  std::uint64_t executor_bytes;
  MtpLengthState draft_policy;
  std::uint32_t image_identity_bytes, policy_concurrency, reserved;
};
static_assert(sizeof(PreviousHeader) == sizeof(lie_qwen_snapshot_header));
static_assert(offsetof(PreviousHeader, executor_bytes) ==
              offsetof(lie_qwen_snapshot_header, executor_bytes));
static_assert(offsetof(PreviousHeader, draft_policy) ==
              offsetof(lie_qwen_snapshot_header, draft_policy));
static_assert(offsetof(PreviousHeader, image_identity_bytes) ==
              offsetof(lie_qwen_snapshot_header, image_identity_bytes));
static_assert(offsetof(PreviousHeader, policy_concurrency) ==
              offsetof(lie_qwen_snapshot_header, policy_concurrency));
static_assert(sizeof(MtpLengthState) == LIE_QWEN_DRAFT_POLICY_BYTES);

int main() {
  PreviousHeader previous{};
  previous.magic = {'Q', 'F', 'N', 'S', 'E', 'S', 'S', '1'};
  previous.version = 14;
  previous.vocab_size = 3;
  previous.token_count = 2;
  previous.hidden_rows = 1;
  previous.executor_bytes = 5;
  previous.draft_policy.successes[2] = 0.75f;
  previous.draft_policy.failures[2] = 0.25f;
  previous.draft_policy.retry_tokens = 4;
  previous.image_identity_bytes = 32;
  previous.policy_concurrency = 2;
  lie_qwen_snapshot_header header{};
  std::memcpy(&header, &previous, sizeof(header));
  std::array<std::uint8_t, 32> image{};
  for (unsigned i = 0; i < image.size(); ++i) image[i] = i;
  const std::array<std::int32_t, 2> tokens{17, 29};
  const std::array<float, 3> logits{1.5f, -0.25f, 2.0f};
  std::array<std::uint8_t, 5> executor{9, 8, 7, 6, 5};
  const std::size_t old_host = sizeof(previous) + image.size() +
      tokens.size() * sizeof(std::int32_t) + logits.size() * sizeof(float);
  std::vector<std::uint8_t> old_bytes(old_host + executor.size());
  auto* cursor = old_bytes.data();
  std::memcpy(cursor, &previous, sizeof(previous)); cursor += sizeof(previous);
  std::memcpy(cursor, image.data(), image.size()); cursor += image.size();
  std::memcpy(cursor, tokens.data(), sizeof(tokens)); cursor += sizeof(tokens);
  std::memcpy(cursor, logits.data(), sizeof(logits)); cursor += sizeof(logits);
  std::memcpy(cursor, executor.data(), executor.size());
  std::vector<std::uint8_t> new_bytes(old_bytes.size());
  lie_error error{};
  std::size_t host = 0, offset = 0;
  if (lie_qwen_snapshot_host_size(0, 3, 0, &host, &error) != LIE_OK ||
      host != sizeof(PreviousHeader) + 3 * sizeof(float))
    throw std::runtime_error("empty-session snapshot size changed");
  if (lie_qwen_snapshot_host_size(2, 3, 32, &host, &error) != LIE_OK ||
      host != old_host ||
      lie_qwen_snapshot_host_pack(new_bytes.data(), new_bytes.size(), &header,
          image.data(), tokens.data(), logits.data(), &offset, &error) != LIE_OK ||
      offset != old_host)
    throw std::runtime_error("C17 snapshot host pack failed");
  std::memcpy(new_bytes.data() + offset, executor.data(), executor.size());
  if (new_bytes != old_bytes)
    throw std::runtime_error("snapshot version 14 bytes changed");
  lie_qwen_snapshot_blob blob{};
  if (lie_qwen_snapshot_blob_open(&blob, new_bytes.size(), &error) != LIE_OK ||
      blob.bytes != new_bytes.size() || !blob.data)
    throw std::runtime_error("C17 snapshot payload allocation failed");
  if (lie_qwen_snapshot_blob_open(&blob, new_bytes.size(), &error) != LIE_INVALID)
    throw std::runtime_error("live snapshot payload was replaced");
  std::memcpy(blob.data, new_bytes.data(), new_bytes.size());
  std::vector<std::uint8_t> copy(new_bytes.size());
  if (!lie_qwen_snapshot_blob_copy(&blob, copy.data(), copy.size()) ||
      copy != old_bytes ||
      lie_qwen_snapshot_blob_copy(&blob, copy.data(), copy.size() - 1))
    throw std::runtime_error("C17 snapshot payload copy changed bytes");
  lie_qwen_snapshot_blob_close(&blob);
  lie_qwen_snapshot_blob_close(&blob);
  if (blob.data || blob.bytes ||
      lie_qwen_snapshot_blob_copy(&blob, copy.data(), copy.size()))
    throw std::runtime_error("C17 snapshot payload survived close");
  std::size_t refused_offset = 99;
  if (lie_qwen_snapshot_host_pack(new_bytes.data(), new_bytes.size() - 1,
          &header, image.data(), tokens.data(), logits.data(),
          &refused_offset, &error) != LIE_INVALID || refused_offset != 99)
    throw std::runtime_error("short snapshot pack was admitted");
  lie_qwen_snapshot_host_view view{};
  if (lie_qwen_snapshot_lookup_parse(new_bytes.data(), new_bytes.size(), 3, 16, 2,
          &view, &error) != LIE_INVALID)
    throw std::runtime_error("lookup snapshot parser admitted legacy state without a request boundary");
  if (lie_qwen_snapshot_host_parse(new_bytes.data(), new_bytes.size(), 3, 16, 2,
          &view, &error) != LIE_OK || view.host_bytes != old_host ||
      view.executor != new_bytes.data() + old_host ||
      std::memcmp(view.image_identity, image.data(), image.size()) ||
      std::memcmp(view.tokens, tokens.data(), sizeof(tokens)) ||
      std::memcmp(view.logits, logits.data(), sizeof(logits)))
    throw std::runtime_error("C17 snapshot host parse failed");
  auto invalid = new_bytes;
  for (std::size_t length = 0; length < invalid.size(); ++length)
    if (lie_qwen_snapshot_host_parse(invalid.data(), length, 3, 16, 2,
            &view, &error) != LIE_INVALID)
      throw std::runtime_error("truncated Qwen snapshot was admitted");
  invalid[0] = 'X';
  if (lie_qwen_snapshot_host_parse(invalid.data(), invalid.size(), 3, 16, 2,
          &view, &error) != LIE_INVALID ||
      lie_qwen_snapshot_host_parse(new_bytes.data(), new_bytes.size(), 3, 1, 2,
          &view, &error) != LIE_INVALID ||
      lie_qwen_snapshot_host_parse(new_bytes.data(), new_bytes.size(), 3, 16, 3,
          &view, &error) != LIE_INVALID)
    throw std::runtime_error("C17 snapshot host admitted invalid payload");
  return 0;
}
