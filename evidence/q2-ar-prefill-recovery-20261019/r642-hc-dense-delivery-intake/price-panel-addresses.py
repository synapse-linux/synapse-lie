# SPDX-License-Identifier: MIT
"""Price source-request locality, not physical transactions or performance."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
parent = H.parent / 'r641-attention-wave-model256k'
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
profile = read(parent / 'long-profile-costs.json')
assert profile['passed'] and not profile['full_scope_verification_pending']
kernels = profile['profiles'][0]['kernels']
targets = [x for x in kernels if x['kernel'] in
           ('HcMixDeferredNormKernel', 'HcQ8NormViewMix')]
assert len(targets) == 2
assert sorted(x['calls_per_chunk'] for x in targets) == [46, 48]

def native(row, k):
    return ((row % 4) * 2560 + row // 4) * 320 + k

def packed(row, k):
    return ((row // 256) * 10 + k // 32) * 8192 + (row % 256) * 32 + k % 32

alignment_rows = []
for alignment in range(0, 128, 16):
    sector_sums = [0, 0]
    page_sums = [0, 0]
    all_sectors = [set(), set()]
    for panel in range(40):
        for kblock in range(10):
            for wave in range(8):
                indices = [(panel * 256 + wave * 32 + lane, kblock * 32)
                           for lane in range(32)]
                for which, offset in enumerate((native, packed)):
                    sectors, pages = set(), set()
                    for row, col in indices:
                        start = alignment + 2 * offset(row, col)
                        end = start + 63
                        sectors.update(range(start // 128, end // 128 + 1))
                        pages.update(range(start // 4096, end // 4096 + 1))
                    sector_sums[which] += len(sectors)
                    page_sums[which] += len(pages)
                    all_sectors[which].update(sectors)
    alignment_rows.append(dict(base_mod_128=alignment, wave_stages=3200,
                               summed_wave_stage_128B_sectors=sector_sums,
                               summed_wave_stage_4KiB_pages=page_sums,
                               distinct_full_matrix_128B_sectors=[len(s) for s in all_sectors]))

assert alignment_rows[0]['summed_wave_stage_128B_sectors'] == [102400, 51200]
assert alignment_rows[0]['distinct_full_matrix_128B_sectors'] == [51200, 51200]
result = dict(passed=True, GPU_used=False, model_inference=False,
              performance_assessed=False, physical_bytes_or_transactions_measured=False,
              bandwidth_or_occupancy_measured=False, shape=dict(M=10240, K=320,
              tile_rows=256, tile_K=32, streams=4, row_count=2048),
              original_F16_bytes=6553600, mirror_bytes=6553600,
              projection_W_source_requested_bytes_per_call=6553600 * 16,
              projection_X_source_requested_bytes_per_call=2048 * 320 * 2 * 40,
              original_and_packed_payload_bytes_equal=True,
              possible_96_tensor_mirror_bytes=6553600 * 96,
              measured_source_names=[x['full_name'] for x in targets],
              native_profile_ms_per_2048_chunk=sum(x['ms_per_2048_chunk'] for x in targets),
              native_profile_share_percent=sum(x['share_percent'] for x in targets),
              alignments=alignment_rows,
              caveat='Aligned per-stage sector footprint halves; full-matrix unique sectors do not. Native neighboring K32 stages can reuse cache lines. This does not establish fewer DRAM bytes or a gain.',
              preparation_cost_unmeasured=True, model_mirror_owner_unimplemented=True,
              new_GPU_kernel_unimplemented=True, normal_default_changed=False,
              input_sha256=sha(parent / 'long-profile-costs.json'),
              source_sha256=sha(Path(__file__)))
(H / 'panel-address-budget.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k: result[k] for k in ['passed', 'native_profile_ms_per_2048_chunk',
                                      'native_profile_share_percent', 'GPU_used']}))
