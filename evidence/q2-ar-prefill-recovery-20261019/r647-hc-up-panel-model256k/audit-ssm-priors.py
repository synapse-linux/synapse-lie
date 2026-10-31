# SPDX-License-Identifier: MIT
"""Price the reached SSM operator and bind historical trials before another build."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import yaml

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
sys.path.insert(0, str(R / 'tools/qualification'))
from amdgpu_function_isa import function_extent

p = read(H / 'window-plan.json')
input_data = read(H / 'long-profile-costs-input.json')
assert input_data['passed'] and input_data['read_only'] and input_data['new_model_requests'] == 0
native = input_data['profiles'][0]
name = next(k for k in native['prefill_counts'] if 'DenseF16SsmLdsColourKernel<' in k)
assert native['prefill_counts'][name] == 36 * 128
isa = read(E / 'r643-hc-up-panel-implementation/isa-receipt.json')
preserved = next(x for x in isa['native_function_bytes_and_metadata_exact'] if 'DenseF16SsmLdsColourKernel' in x['symbol'])
prior_isa_path = R / 'docs/development/validation/qwen-ssm-lds-colour-preparation-2026-10-30.json'
prior_isa = read(prior_isa_path)['resources']['candidate']
assert preserved['function_sha256'] == prior_isa['code_sha256']
image = R / p['local_inputs']['expected-candidate.hsaco']
assert sha(image) == p['expected_image']['candidate']['sha256']
_, size, code = function_extent(image, preserved['symbol'])
assert size == preserved['bytes'] and hashlib.sha256(code).hexdigest() == preserved['function_sha256']
notes = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf', '--notes', str(image)], text=True)
metadata = yaml.safe_load(notes[notes.index('amdhsa.kernels:'):].split('\n...')[0])['amdhsa.kernels']
meta = next(x for x in metadata if x['.name'] == preserved['symbol'])
assert meta['.vgpr_count'] == 211 and meta['.group_segment_fixed_size'] == 49152
assert meta['.private_segment_fixed_size'] == meta['.vgpr_spill_count'] == meta['.sgpr_spill_count'] == 0
assert meta['.wavefront_size'] == 32 and meta['.max_flat_workgroup_size'] == 256
assert meta['.kernarg_segment_size'] == 160 and len(meta['.args']) == 12

old = E / 'r57-ssm-prepared-operand'
oldplan = read(old / 'window-plan.json')
oldroot = old / oldplan['label']
oldreview = read(oldroot / 'independent-review.json')
assert sha(oldroot / 'independent-review.json') == read(oldroot / 'strong-closure.json')['artifact_hashes']['independent-review.json']
assert oldreview['passed'] and oldreview['timing']['improving_pairs'] == 0
tile_path = R / 'docs/development/validation/qwen-ssm-q8-tile128-component-2026-10-30.json'
tile = read(tile_path)
assert tile['passed'] and tile['actual_GPU_test'] and tile['timing']['improving_pairs'] == 0
group_path = R / 'docs/development/validation/qwen-ssm-group4-2026-10-21.json'
group = read(group_path)
assert group['passed'] and group['production_promoted'] is False
weight_bytes = 16384 * (2560 // 32) * 34
assert weight_bytes == 44564480
record = dict(passed=True, CPU_only=True, GPU_work=False, new_model_requests=0,
    actual_reached_kernel=name, current_code_sha256=preserved['function_sha256'],
    current_image_sha256=sha(image), full_function_bytes=size,
    actual_calls_per_full_profile=4608, ms_per_chunk=native['prefill_durations_ns'][name] / 128e6,
    actual_current_metadata=meta, reserved_VGPR_historical_bound_descriptor=248,
    shape=dict(M=16384, K=2560, tokens=2048, BM=256, BN=128, BK32_blocks=2, WM=8, WN=1),
    original_storage='Q8_0', existing_operand_reconstruction='F16', accumulation='F32',
    logical_bytes=dict(one_Q8_matrix=weight_bytes, source_requests_per_operator=weight_bytes * 16,
        activation_footprint=2048 * 2560 * 2, activation_requests_per_operator=2048 * 2560 * 2 * 64,
        historical_F16_mirror_per_matrix=16384 * 2560 * 2,
        historical_36_F16_mirrors_added_while_originals_kept=36 * 16384 * 2560 * 2),
    measured_DRAM_bytes=False, bandwidth_ceiling_claimed=False,
    historical_expanded_operand=dict(timing=oldreview['timing'], retained_review_hash_bound=True,
        raw_payload_retirement_record=str((old / 'PAYLOAD-RETIRED-20261028.json').relative_to(R)),
        current_complete_raw_replay_performed=False, unchanged_retry_justified=False),
    historical_small_tile=dict(timing=tile['timing'], unchanged_retry_justified=False),
    historical_group4=dict(points=group['points'], production_promoted=False,
        current_buffer_LDS_colour_variant_qualified=False, current_mechanism_requires_new_static_and_numeric_gate=True),
    no_new_variant_implemented=True, no_new_GPU_scope=True, normal_default_changed=False,
    sources_sha256={str(f.relative_to(R)): sha(f) for f in [
        prior_isa_path, tile_path, group_path, oldroot / 'independent-review.json',
        oldroot / 'strong-closure.json', old / 'PAYLOAD-RETIRED-20261028.json',
        R / 'kernels/hip/qwen_flash/ssm_lds_layout_kernel.inc',
        R / 'kernels/hip/qwen_flash/ssm_q8_model_entry.inc',
        R / 'kernels/hip/qwen_flash/f16_projection_body.inc',
        R / 'include/lie/qwen_ssm_q8_address.h', R / 'src/models/qwen_ssm_component.c',
        R / 'src/models/qwen_f16_projection.c', H / 'long-profile-costs-input.json', Path(__file__),
        D / 'SSM-PLANAR.md', D / 'SSM-Q8-TILE128-COMPONENT-R608.md',
        D / 'SSM-Q8-TOKEN-BUFFER-COMPONENT-R616.md', D / 'SSM-GRID-ORDER.md',
        D / 'SSM-K16-FRAGMENT-R441.md', D / 'SSM-Q8-ADDRESS-R578.md',
        D / 'SSM-LDS-COLOUR-COMPONENT-R621.md']})
(H / 'SSM-prior-audit.json').write_text(json.dumps(record, indent=2) + '\n')
report = '''<!-- SPDX-License-Identifier: MIT -->
# R647 SSM intake: current caller, byte price and prior trials

CPU/static/source audit only. No new GPU request, kernel implementation,
runtime change or speed claim. The active HC-panel full-context comparison
remains the current workload; this audit is within existing P01/P05.

The actual R647 native profile reaches the original-Q8 SSM input projection
36times per2048chunk. It is M16384/K2560,not an original-F16 weight matrix.
Stored Q8 codes/scales reconstruct the existing F16 operands;accumulation and
four-tap convolution are F32. Current code/image bytes bind to the accepted
SSM LDS-colour instance:211usedVGPR,49152LDS,no scratch/spills,wave32,
block256,12arguments/160bytes. The248reserved descriptor count is bound
historical metadata,not a new occupancy or hardware-bandwidth measurement.

One matrix is44564480bytes;16token tiles request713031680weightbytes.
Activation footprint10485760bytes is requested across64feature tiles:
671088640logicalbytes. These are source requests,not physical DRAM traffic.
Prepared F16 would add3019898880bytes for36matrices while retaining originals.

| Existing trial | Actual retained result | Consequence for next work |
|---|---|---|
| R57 exact expanded-F16 operand | +18.219180% complete-operator latency,0/6 improving pairs | No unchanged expansion retry;raw payload was explicitly retired,so no present full-array replay is claimed |
| R106 planar Q8 | +2.455% latency,order interaction | Original codes/scales preserved;does not qualify a new current-buffer layout |
| R608 current-buffer128x128 | +80.208190% latency,0/6 improving pairs | Extra activation requests are charged;lower usedVGPR alone did not help |
| R616 current-buffer token256 | +7.569564% latency,0/6 improving pairs | Wider token reuse is already tested;not an unimplemented suggestion |
| R140 group4 grid traversal | Mixed model cells;positive4K/8K cells only2/4 positive pairs | Not reproducible on that older parent;no old timing promoted as current |
| R441 K16 source-lifetime change | Same allocation and WMMA register operands;extra scheduling packets | Compiler hypothesis did not materialize;no unchanged GPU retry |
| R578 buffer addressing/R621 LDS colour | Component positives with subsequent model/delivery qualification | Already integrated in current R627;do not count them as missing new work |

An eventual group-traversal re-audit would be a different current-parent
experiment,not promotion of R140. It must retain current Q8 buffer loads,
K32LDS colour,all original arithmetic and the complete operator. The old
group4shader's416byte kernarg differs from today's160byte caller. A fixed
2048-row private grid could avoid a runtime gridDim operand,but this is only
a source hypothesis:exact coverage/ABI/compiler/numerical/timing gates are
still missing. It is not implemented or scheduled by this record.

No F32-to-F16 narrowing,requantization,model mutation or new allocation is
authorized by a static resource estimate. Historical negatives constrain
their own parent/mechanism;they are not permanent algorithm vetoes. Select
a distinct mechanism only after the current benchmark decision and its
own compiled change is demonstrated. No future GPU grant.

[Current stage attribution](HC-UP-PANEL-MODEL256K-R647-STAGES.md).
[Historical group4 evidence](SSM-GRID-ORDER.md).
[Historical smaller tile](SSM-Q8-TILE128-COMPONENT-R608.md).
'''
(D / 'SSM-PRIOR-INTAKE-R647.md').write_text(report)
print(json.dumps(dict(passed=True, GPU_work=False, actual_current_SSM_code_bound=True,
    current_SSM_ms_per_chunk=record['ms_per_chunk'], original_storage='Q8_0',
    new_variant_implemented=False, new_model_requests=0)))
