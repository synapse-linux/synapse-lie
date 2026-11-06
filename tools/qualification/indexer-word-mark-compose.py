# SPDX-License-Identifier: MIT
"""One reversible private word-ownership change over the qualified mark body.

The parent is the MIT Gufo-derived LIE indexer at its retained source digest.
Only mask publication changes. Histograms, score bits, clipping fallback,
threshold refinement and all block barriers remain byte-identical. The normal
provider and model selector are deliberately not wired by this preparation.
"""
import hashlib
import json
from pathlib import Path

PARENT_SHA256 = '5531ed6b8f06da9b4f6cd7afbf545e93a0b3f5126ea21038aa7b30128e9e7a8e'
EDITS = (
    ('''  for (std::uint32_t w = threadIdx.x; w < mask_words; w += blockDim.x) {
    words[w] = complete <= budget ? 0xFFFFFFFFu : 0u;
  }
  if (complete <= budget) {
    return;
  }''',
     '''  if (complete <= budget) {
    for (std::uint32_t w = threadIdx.x; w < mask_words; w += blockDim.x)
      words[w] = 0xFFFFFFFFu;
    return;
  }
  // Complete words have one final wave owner, including the partial last word.
  // Only words beyond the live key extent need an independent zero store.
  const std::uint32_t first_tail_word = (complete + 31u) / 32u;
  for (std::uint32_t w = first_tail_word + threadIdx.x;
       w < mask_words; w += blockDim.x)
    words[w] = 0u;'''),
    ('''    if (b < complete && v > threshold) {
      atomicOr(&words[b / 32], 1u << (b % 32));
    }
    const std::uint64_t ballot = __ballot(tie);''',
     '''    // Both ballots execute in every lane before the word-owner branch.
    const auto above = static_cast<std::uint32_t>(__ballot(b < complete && v > threshold));
    const std::uint64_t ballot = __ballot(tie);'''),
    ('''    before += static_cast<std::uint32_t>(
        __popcll(ballot & ((std::uint64_t{1} << lane) - 1)));
    if (tie && before < remaining) {
      atomicOr(&words[b / 32], 1u << (b % 32));
    }''',
     '''    if (lane == 0 && b < complete) {
      const std::uint32_t keep = remaining > before ? remaining - before : 0u;
      words[b / 32] = lie_qwen_indexer_word_select(
          above, static_cast<std::uint32_t>(ballot), keep);
    }'''),
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def compose(raw):
    if sha(raw) != PARENT_SHA256:
        raise ValueError('Indexer mark parent source differs from qualified bytes')
    text = raw.decode()
    helper_start = text.index('template<std::uint32_t kBinsPerThread>')
    helper_end = text.index('/// Exact top-k over non-negative score bits.')
    mark_start = text.index('__global__ void SelectMarkKernel(')
    mark_end = text.rindex('\n\n\n}\n#endif')
    helper, original = text[helper_start:helper_end], text[mark_start:mark_end]
    body = original
    for before, after in EDITS:
        if body.count(before) != 1 or after in body:
            raise ValueError('Mask-publication anchor missing or ambiguous')
        body = body.replace(before, after)
    inverse = body
    for before, after in reversed(EDITS):
        if inverse.count(after) != 1:
            raise ValueError('Mask-publication inverse is ambiguous')
        inverse = inverse.replace(after, before)
    if inverse != original:
        raise ValueError('Private mark inverse is not exact')
    assert body.count('__syncthreads()') == original.count('__syncthreads()')
    assert 'atomicOr(' not in body and original.count('atomicOr(') == 2
    assert body.count('lie_qwen_indexer_word_select(') == 1
    body = body.replace('__global__ void SelectMarkKernel(', '__global__ void IndexerWordMarkKernel(', 1)
    prefix = '''// SPDX-License-Identifier: MIT
// Derived from the MIT Gufo/LIE qualified SelectMarkKernel;original notices in
// kernels/hip/qwen_flash/indexer.hpp and third_party/gufo/LICENSE are retained.
// Private qualifier only: no normal-model entry or default selection changes.
#include <hip/hip_runtime.h>
#include <cstdint>
#include "lie/qwen_indexer_pair.h"
#define LIE_QWEN_INDEXER_WORD_INLINE static __device__ __forceinline__
#include "lie/qwen_indexer_word.h"
#undef LIE_QWEN_INDEXER_WORD_INLINE
namespace lie::qwen_hip::indexer_word {
constexpr std::uint32_t kThreads = 256;
'''
    suffix = '''
}
extern "C" bool lie_hip_qwen_indexer_word_mark(
    const lie_qwen_indexer_pair_binding* binding, void* stream_handle) {
  lie_qwen_indexer_plan plan{};
  if (!lie_qwen_indexer_float_carry_plan_make(binding, &plan)) return false;
  hipLaunchKernelGGL(lie::qwen_hip::indexer_word::IndexerWordMarkKernel,
      dim3(plan.mark.x), dim3(256), 0, static_cast<hipStream_t>(stream_handle),
      binding->mask, binding->scores, binding->position, binding->first_token,
      binding->ratio, binding->budget, binding->mask_words, binding->max_blocks);
  return true;
}
'''
    generated = (prefix+helper+body+suffix).encode()
    proof = dict(passed=True, parent_sha256=sha(raw), generated_sha256=sha(generated),
        changes=len(EDITS), inverse_exact=True, histogram_and_score_arithmetic_changed=False,
        block_barriers_preserved=True, existing_C17_plan_validation_reused=True,
        numerical_control_rebuilt=False, provider_or_selector_changed=False,
        private_default_off=True, GPU_used=False, numerical_GPU_qualified=False,
        performance_assessed=False, future_grant=False)
    return generated, proof


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--parent', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--reuse-exact', action='store_true')
    args = ap.parse_args()
    generated, proof = compose(args.parent.read_bytes())
    expected = {'indexer-word-mark.hip': generated,
                'composition.json': (json.dumps(proof, indent=2)+'\n').encode()}
    if args.output.exists():
        if (not args.reuse_exact or args.output.is_symlink() or not args.output.is_dir() or
                {p.name for p in args.output.iterdir()} != set(expected) or
                any((args.output/name).is_symlink() or not (args.output/name).is_file() or
                    (args.output/name).read_bytes() != raw for name, raw in expected.items())):
            raise ValueError('Existing composition differs; use a fresh output directory')
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        for name, raw in expected.items():
            with (args.output/name).open('xb') as f:f.write(raw)
    print(json.dumps(proof))
