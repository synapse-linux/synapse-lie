# SPDX-License-Identifier: MIT
"""Use the real native metadata; candidate metadata mutations are CPU fixtures only."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--native-record', type=Path, required=True)
a = p.parse_args()
H = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('hc_next_weights_audit', H / 'hc-next-weights-audit.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
native = json.loads(a.native_record.read_bytes())['metadata']
assert native['.name'] == m.NATIVE
candidate = copy.deepcopy(native)
candidate['.name'], candidate['.symbol'] = m.CANDIDATE, m.CANDIDATE + '.kd'
assert m.validate_pair(native, candidate)['same_complete_ABI']
rejected = 0


def reject(row):
    global rejected
    try: m.validate_pair(native, row)
    except (AssertionError, KeyError, TypeError): rejected += 1
    else: raise AssertionError('Corrupt candidate metadata accepted')


for k, v in {'.name':'wrong', '.symbol':'wrong.kd', '.kernarg_segment_align':4,
             '.kernarg_segment_size':120, '.wavefront_size':64, '.max_flat_workgroup_size':256,
             '.uniform_work_group_size':0, '.group_segment_fixed_size':0,
             '.workgroup_processor_mode':0, '.uses_dynamic_stack':True,
             '.vgpr_count':0, '.sgpr_count':-1, '.vgpr_spill_count':1,
             '.sgpr_spill_count':1, '.private_segment_fixed_size':4}.items():
    bad = copy.deepcopy(candidate); bad[k] = v; reject(bad)
for i in range(16):
    for k in ('.offset', '.size', '.value_kind'):
        bad = copy.deepcopy(candidate)
        bad['.args'][i][k] = 'wrong' if k == '.value_kind' else bad['.args'][i][k] + 1
        reject(bad)
bad = copy.deepcopy(candidate); bad['.args'].append(dict(candidate['.args'][-1])); reject(bad)
assert rejected == 64
print(json.dumps(dict(passed=True, native_metadata_is_real=True,
    candidate_metadata_is_synthetic_CPU_fixture=True, actual_candidate_HIP_metadata_tested=False,
    refused_mutations=rejected, GPU_used=False)))
