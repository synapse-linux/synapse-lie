// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; CPU original-host oracle, not inference.
namespace original_vision {
constexpr unsigned kHidden = 1152;
constexpr unsigned kHeads = 16;
constexpr unsigned kHeadDim = 72;
constexpr unsigned kFfn = 4304;
constexpr unsigned kMergeHidden = kHidden * 4;
constexpr unsigned kPatchDim = 3 * 2 * 16 * 16;
constexpr unsigned kThreads = 256;


inline unsigned PatchGrid(unsigned count) { return (count * kPatchDim + kThreads - 1) / kThreads; }
inline unsigned HiddenGrid(unsigned count) { return (count * kHidden + kThreads - 1) / kThreads; }
inline unsigned SizeGrid(unsigned size) { return (size + kThreads - 1) / kThreads; }
inline unsigned Values(unsigned count) {
  if (count <= 1024) return 4;
  else if (count <= 2048) return 8;
  else if (count <= 4096) return 16;
  else if (count <= 8192) return 32;
  else return 0;
}
}
