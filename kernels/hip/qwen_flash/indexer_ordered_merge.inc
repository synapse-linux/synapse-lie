// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
__global__ void IndexerC1PartitionMergeOrdered(unsigned* mask, const unsigned* start_pos,
    const unsigned* candidate_keys, const unsigned* candidate_ids, unsigned mask_words,
    unsigned* blocks, unsigned* count) {
  __shared__ unsigned selected[q2SelectSlots / 32];
  __shared__ unsigned totals[kThreads / 32];
  const unsigned length = (*start_pos + 1) / 4;
  if (length > q2SelectParts * q2PartBlocks) return;
  const unsigned tid = threadIdx.x;
  for (unsigned w = tid; w < mask_words; w += blockDim.x)
    mask[w] = length <= q2SelectBudget ? ~0u : 0u;
  if (length <= q2SelectBudget) {
    for (unsigned i = tid; i < length; i += blockDim.x) blocks[i] = i;
    if (tid == 0) *count = length;
    return;
  }

  const unsigned slots = ((length + q2PartBlocks - 1) / q2PartBlocks) * q2SelectBudget;
  const unsigned words = slots / 32;
  Q2SelectLocal(selected, candidate_keys, slots, words, slots, q2SelectBudget);
  __syncthreads();

  // Partition slots contain increasing block IDs up to padding. A prefix over
  // selected slot words therefore publishes the original bitmap order.
  const unsigned first = tid * 2;
  const unsigned low = first < words ? selected[first] : 0;
  const unsigned high = first + 1 < words ? selected[first + 1] : 0;
  const unsigned hits = __popc(low) + __popc(high);
  const unsigned lane = tid & 31u;
  const unsigned wave = tid >> 5;
  unsigned inclusive = hits;
  for (unsigned offset = 1; offset < 32; offset <<= 1) {
    const unsigned prior = __shfl_up(inclusive, offset, 32);
    if (lane >= offset) inclusive += prior;
  }
  if (lane == 31) totals[wave] = inclusive;
  __syncthreads();

  unsigned rank = inclusive - hits;
  for (unsigned w = 0; w < wave; ++w) rank += totals[w];
  for (unsigned half = 0; half < 2; ++half) {
    unsigned bits = half == 0 ? low : high;
    while (bits) {
      const unsigned slot = (first + half) * 32 + __ffs(bits) - 1;
      const unsigned id = candidate_ids[slot];
      // A valid candidate has a nonzero key and wins any tie against padding.
      if (id < length) {
        blocks[rank] = id;
        atomicOr(mask + id / 32, 1u << (id % 32));
      }
      ++rank;
      bits &= bits - 1;
    }
  }
  if (tid == 0) *count = q2SelectBudget;
}

// Ordered publication for a singleton score row of at most 16,896 blocks.
__launch_bounds__(256) __global__ void IndexerC1MarkOrdered64k(
    unsigned* mask, float* scores, const unsigned* start_pos,
    unsigned mask_words, unsigned max_blocks) {
  constexpr unsigned Budget = 512, WordsPerThread = 3;
  const unsigned complete = (*start_pos + 1) / 4;
  const unsigned words = (complete + 31) / 32;
  auto* blocks = reinterpret_cast<unsigned*>(scores);
  auto* count = blocks + Budget;
  if (complete > max_blocks || words > mask_words ||
      words > WordsPerThread * blockDim.x) {
    if (threadIdx.x == 0) *count = ~0u;
    return;
  }

  Q2SelectLocal<true>(mask, blocks, complete, mask_words, max_blocks, Budget);
  // All scores have retired before the list reuses the start of the score row.
  __syncthreads();

  const unsigned lane = threadIdx.x & 31u, wave = threadIdx.x >> 5;
  const unsigned first = threadIdx.x * WordsPerThread;
  const unsigned tail = complete % 32;
  unsigned masks[WordsPerThread], hits = 0;
#pragma unroll
  for (unsigned j = 0; j < WordsPerThread; ++j) {
    const unsigned word = first + j;
    unsigned bits = word < words ? mask[word] : 0u;
    if (tail && word + 1 == words) bits &= (1u << tail) - 1;
    masks[j] = bits;
    hits += __popc(bits);
  }

  __shared__ unsigned totals[kThreads / 32];
  unsigned scan = hits;
#pragma unroll
  for (unsigned offset = 1; offset < 32; offset <<= 1) {
    const unsigned prior = __shfl_up(scan, offset, 32);
    if (lane >= offset) scan += prior;
  }
  if (lane == 31) totals[wave] = scan;
  __syncthreads();

  unsigned rank = scan - hits;
  for (unsigned earlier = 0; earlier < wave; ++earlier) rank += totals[earlier];
#pragma unroll
  for (unsigned j = 0; j < WordsPerThread; ++j) {
    unsigned bits = masks[j];
    while (bits && rank < Budget) {
      blocks[rank++] = (first + j) * 32 + __ffs(bits) - 1;
      bits &= bits - 1;
    }
  }
  if (threadIdx.x == 0) {
    unsigned total = 0;
    for (unsigned value : totals) total += value;
    *count = total;
  }
}
