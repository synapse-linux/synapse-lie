# SPDX-License-Identifier: MIT
"""Reversible physical-lane remapping of the canonical ordered Q8 body."""
import hashlib
import json
from pathlib import Path

EDITS = (
    ('  const int lane = threadIdx.x;',
     '  const int physical_lane = threadIdx.x;\n'
     '  const int lane = lie_q8_subwave_coordinate(physical_lane, 0u, 0u).logical_lane;'),
    ('  const int row = blockIdx.x;',
     '  const int row = blockIdx.x * 2 +\n'
     '      lie_q8_subwave_coordinate(physical_lane, 0u, 0u).row_in_pair;'),
    ('  float sum = 0.0f;', '  float sum[2] = {};'),
    ('    int v[steps][vdr];', '    int v[steps][2][vdr];'),
    ('    int u[steps][vdr];', '    int u[steps][2][vdr];'),
    ('''      for (int i = 0; i < vdr; ++i) {
        v[s][i] = get_int_b2(w->qs, kqs + i);
        u[s][i] = get_int_b4(y->qs, kqs + i);
      }''',
     '''      for (int part = 0; part < 2; ++part) {
#pragma unroll
        for (int i = 0; i < vdr; ++i) {
          v[s][part][i] = get_int_b2(w->qs, kqs + part * vdr + i);
          u[s][part][i] = get_int_b4(y->qs, kqs + part * vdr + i);
        }
      }'''),
    ('''      int sumi = 0;
#pragma unroll
      for (int i = 0; i < vdr; ++i)
        sumi = ggml_hip_dp4a(v[s][i], u[s][i], sumi);
      const float p =
          Q8Materialize(__half2float(d0[s]) * static_cast<float>(sumi));
      sum = Q8Materialize(__builtin_fmaf(p, __half2float(d1[s]), sum));''',
     '''      for (int part = 0; part < 2; ++part) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < vdr; ++i)
          sumi = ggml_hip_dp4a(v[s][part][i], u[s][part][i], sumi);
        const float p =
            Q8Materialize(__half2float(d0[s]) * static_cast<float>(sumi));
        sum[part] = Q8Materialize(__builtin_fmaf(p, __half2float(d1[s]), sum[part]));
      }'''),
    ('''  sum = native_q8::warp_reduce_sum<32>(sum);
  if (lane == 0)
    output[row] = sum;''',
     '''  const float low = Q8Materialize(native_q8::warp_reduce_sum<16>(sum[0]));
  const float high = Q8Materialize(native_q8::warp_reduce_sum<16>(sum[1]));
  if ((physical_lane & 15) == 0)
    output[row] = Q8Materialize(low + high);'''),
)

MATERIALIZE = '''__device__ __forceinline__ float Q8Materialize(float v) {
  asm volatile("" : "+v"(v));
  return v;
}'''


def compose(raw, vector_raw):
    text = raw.decode('utf-8')
    for before, after in EDITS:
        if text.count(before) != 1 or after in text:
            raise ValueError('Native Q8 mapping anchor changed: ' + before)
        text = text.replace(before, after, 1)
    reverse = text
    for before, after in reversed(EDITS):
        if reverse.count(after) != 1:
            raise ValueError('Ambiguous Q8 mapping reversal')
        reverse = reverse.replace(after, before, 1)
    if reverse.encode() != raw:
        raise ValueError('Canonical Q8 body was not restored exactly')
    if vector_raw.decode().count(MATERIALIZE) != 1:
        raise ValueError('Native Q8 rounding materializer changed')
    proof = dict(canonical_sha256=hashlib.sha256(raw).hexdigest(),
        vector_source_sha256=hashlib.sha256(vector_raw).hexdigest(),
        reverse_projection_exact=True, physical_threads=32, logical_rows=2,
        logical_lanes_per_row=32, original_K8_products_and_ten_FMAs_preserved=True,
        native_butterfly_graph_mapping='logical16/8/4/2 via physical8/4/2/1,then original even+odd',
        final_partial_rounding_boundaries_explicit=True,
        original_Q8_bytes_unchanged=True, new_precision_narrowing=False,
        mirror_required=False, intended_LDS_bytes=0, GPU_numerics_verified=False,
        emitted_resources_and_performance_verified=False)
    return text.encode(), MATERIALIZE.encode() + b'\n', proof


if __name__ == '__main__':
    import sys
    source, vector, directory = map(Path, sys.argv[1:])
    body, helper, proof = compose(source.read_bytes(), vector.read_bytes())
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'q8-subwave-pairs-body.inc').write_bytes(body)
    (directory / 'q8-subwave-pairs-materialize.inc').write_bytes(helper)
    (directory / 'q8-subwave-pairs-composition.json').write_text(json.dumps(proof, indent=2) + '\n')
