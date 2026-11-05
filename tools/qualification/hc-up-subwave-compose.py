# SPDX-License-Identifier: MIT
"""One reversible output-owner edit over the exact selected HC scalar source."""
import hashlib
import json
from pathlib import Path
import sys

PARENT_SHA256 = '232c4e2e421296d1e6b9b724ceb4dac0136d7cd0f7ec28eab6c81e42111a01f0'


def compose(source):
    assert hashlib.sha256(source).hexdigest() == PARENT_SHA256, 'Selected HC scalar source changed'
    text = source.decode()
    kernel = text[:text.index('\nvoid HcScalarUpMix(')]
    start = kernel.index('  const unsigned h = blockIdx.x * kWaves + wave;')
    end = kernel.index('  if (lane == 0) {', start)
    old = kernel[start:end]
    new = '''  lie_hcu_subwave_map map{};
  if (!lie_hcu_subwave_map_make(blockIdx.x, threadIdx.x, &map)) return;
  const unsigned h = map.hidden;
  float low[kStreams]{}, high[kStreams]{};
#pragma unroll
  for (unsigned step = 0; step < 3; ++step) {
    const unsigned i = step * 128 + map.low_lane * 4;
    const float4 xlo = *reinterpret_cast<const float4*>(lo + i);
    float4 xhi{};
    if (step < 2) xhi = *reinterpret_cast<const float4*>(lo + i + 64);
#pragma unroll
    for (unsigned s = 0; s < kStreams; ++s) {
      const __half* row = w + std::size_t(s * kHidden + h) * kRank;
      const uint2 packed = *reinterpret_cast<const uint2*>(row + i);
      const __half2 a = __builtin_bit_cast(__half2, packed.x);
      const __half2 b = __builtin_bit_cast(__half2, packed.y);
      low[s] = __fmaf_rn(__half2float(__low2half(a)), xlo.x, low[s]);
      low[s] = __fmaf_rn(__half2float(__high2half(a)), xlo.y, low[s]);
      low[s] = __fmaf_rn(__half2float(__low2half(b)), xlo.z, low[s]);
      low[s] = __fmaf_rn(__half2float(__high2half(b)), xlo.w, low[s]);
      if (step < 2) {
        const uint2 peer = *reinterpret_cast<const uint2*>(row + i + 64);
        const __half2 c = __builtin_bit_cast(__half2, peer.x);
        const __half2 d = __builtin_bit_cast(__half2, peer.y);
        high[s] = __fmaf_rn(__half2float(__low2half(c)), xhi.x, high[s]);
        high[s] = __fmaf_rn(__half2float(__high2half(c)), xhi.y, high[s]);
        high[s] = __fmaf_rn(__half2float(__low2half(d)), xhi.z, high[s]);
        high[s] = __fmaf_rn(__half2float(__high2half(d)), xhi.w, high[s]);
      }
    }
  }
  float acc[kStreams]{};
#pragma unroll
  for (unsigned s = 0; s < kStreams; ++s) {
    // Exactly the native lower lane's first XOR16 add, then XOR8..1.
    float value = __fadd_rn(low[s], high[s]);
#pragma unroll
    for (unsigned offset = 8; offset; offset >>= 1U)
      value = __fadd_rn(value, __shfl_xor(value, offset, 16));
    acc[s] = value;
  }
'''
    opening = 'float* mixed, float* inject, float* gates) {'
    # The fast-math build otherwise flattens low12/high8 into one20-term FMA
    # chain. Preserve the original per-lane rounding boundary in this kernel.
    ordered_opening = opening + '\n#pragma clang fp reassociate(off)'
    edits = [(old, new), (opening, ordered_opening),
             ('  if (lane == 0) {', '  if (map.store_owner) {'),
             ('HcScalarUpMixKernel', 'HcSubwaveUpMixKernel')]
    result = kernel
    for before, after in edits:
        assert result.count(before) == 1, before[:80]
        result = result.replace(before, after, 1)
    back = result
    for before, after in reversed(edits):
        assert back.count(after) == 1
        back = back.replace(after, before, 1)
    assert back == kernel
    suffix = '  // Ten designated blocks own exactly the original 256-hidden-element'
    assert result[result.index(suffix):] == kernel[kernel.index(suffix):]
    return result, edits


if __name__ == '__main__':
    parent, out = map(Path, sys.argv[1:])
    body, edits = compose(parent.read_bytes())
    out.mkdir(parents=True, exist_ok=True)
    (out / 'hc-up-scalar-parent.inc').write_bytes(parent.read_bytes())
    (out / 'hc-up-subwave-candidate.inc').write_text(body + '\n')
    (out / 'composition.json').write_text(json.dumps(dict(passed=True,
        parent_sha256=PARENT_SHA256, original_injection_suffix_unchanged=True,
        source_reversible=True, edits=[dict(before=a, after=b) for a, b in edits],
        GPU_used=False, numerical_or_performance_qualification=False), indent=2) + '\n')
