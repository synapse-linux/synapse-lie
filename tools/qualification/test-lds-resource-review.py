# SPDX-License-Identifier: MIT
"""Known-work bounds and deliberately bad-output/counter controls; CPU only."""
import array
import copy
import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

spec = importlib.util.spec_from_file_location('review', Path(__file__).with_name('review-lds-resource.py'))
r = importlib.util.module_from_spec(spec); spec.loader.exec_module(r)
rejected = []


def bad(label, fn):
    try:
        fn()
    except (ValueError, KeyError):
        rejected.append(label)
    else:
        raise AssertionError('Accepted negative control: ' + label)


def main():
    # Every reader is inside its wave's 1024-word region. Stride32 accesses
    # distinct words in one 32-bank mapping; stride0 is the same address.
    for stride in (0, 1, 32):
        for wave in range(8):
            for offset in range(32):
                words = [wave * 1024 + lane * stride + offset for lane in range(32)]
                assert all(wave * 1024 <= x < (wave + 1) * 1024 for x in words)
                assert len(set(words)) == (1 if stride == 0 else 32)
                assert len({x % 32 for x in words}) == (32 if stride == 1 else 1)
    want = r.expected('contiguous', 0)
    good = array.array('I', [r.SENTINEL] * r.GUARD + want + [r.SENTINEL] * r.GUARD)
    r.check_array(good, want)
    for index in (0, r.GUARD, len(good) - 1):
        words = array.array('I', good); words[index] ^= 1
        bad('full-array-word-' + str(index), lambda: r.check_array(words, want))
    bad('truncated-array', lambda: r.check_array(good[:-1], want))
    bad('stale-seed-output', lambda: r.check_array(good, r.expected('contiguous', 1)))
    for value in ('nan', 'inf', '-1'):
        bad('invalid-counter-' + value, lambda: r.scalar(value))
    profiles = {}
    for mode, conflicts in [('contiguous', 1), ('broadcast', 1), ('conflict', 80)]:
        profiles[mode] = {'values': {'SQ_WAVES_sum': [512.] * 10,
            'LDSBankConflict': [float(conflicts)] * 10,
            'SQC_LDS_IDX_ACTIVE': [100.] * 10, 'SQC_LDS_BANK_CONFLICT': [float(conflicts)] * 10}}
    assert r.verdict(profiles)['LDS_counter_control_qualified']
    for counter, replacement in [('SQ_WAVES_sum', 0), ('LDSBankConflict', 0),
                                  ('SQC_LDS_IDX_ACTIVE', 0), ('SQC_LDS_BANK_CONFLICT', 0)]:
        wrong = copy.deepcopy(profiles)
        wrong['conflict']['values'][counter] = [replacement] * 10
        assert not r.verdict(wrong)['LDS_counter_control_qualified']; rejected.append('invalid-' + counter)
    with tempfile.TemporaryDirectory(prefix='lie-counter-review-') as tmp:
        p = Path(tmp); counters = list(r.COUNTERS)
        data = {'agents': [{'name':'gfx1151','wave_front_size':32,'cu_count':40}],
            'counters':[{'id':{'handle':i},'name':c,
                'dimensions':[{'instance_size':1 if i<2 else 20}],
                'instances':[{} for _ in range(1 if i<2 else 20)]}
                for i,c in enumerate(counters)],
            'kernel_symbols':[{'kernel_id':1,'formatted_kernel_name':'lie_resource_lds_probe'}],
            'callback_records':{'counter_collection':[]}}
        rows = []
        for dispatch in range(1,11):
            records = []
            for i,c in enumerate(counters):
                value = profiles['conflict']['values'][c][dispatch-1]
                rows.append({'Dispatch_Id':dispatch,'Counter_Name':c,'Counter_Value':value,
                    'Kernel_Name':'lie_resource_lds_probe','Grid_Size':16384,'Workgroup_Size':256})
                count=1 if i<2 else 20
                records.extend({'counter_id':{'handle':i},'value':value/count} for _ in range(count))
            data['callback_records']['counter_collection'].append({'dispatch_data':{'dispatch_info':{
                'dispatch_id':dispatch,'kernel_id':1,'grid_size':{'x':16384,'y':1,'z':1},
                'workgroup_size':{'x':256,'y':1,'z':1}}},'records':records})
        def write(csv_rows, js):
            with (p/'probe_counter_collection.csv').open('w') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(csv_rows)
            (p/'probe_results.json').write_text(json.dumps({'rocprofiler-sdk-tool':[js]}))
        write(rows,data); assert r.counter_data(p)['csv_json_match']
        shapes=[{'kernel':'lie_resource_lds_probe','grid':[16384,1,1],'workgroup':[256,1,1],'count':10}]
        assert r.counter_data(p,shapes=shapes)['csv_json_match']
        wrong_shapes=copy.deepcopy(shapes); wrong_shapes[0]['workgroup'][0]=128
        bad('wrong-frozen-model-shape',lambda:r.counter_data(p,shapes=wrong_shapes))
        wrong_shapes=copy.deepcopy(shapes); wrong_shapes[0]['count']=9
        bad('wrong-frozen-model-count',lambda:r.counter_data(p,shapes=wrong_shapes))
        wrong=copy.deepcopy(data)
        wrong['callback_records']['counter_collection'][0]['records'].pop()
        write(rows,wrong); bad('missing-hardware-instance',lambda:r.counter_data(p))
        wrong=copy.deepcopy(data); wrong['counters'][2]['instances'].pop()
        write(rows,wrong); bad('missing-instance-descriptor',lambda:r.counter_data(p))
        for label,changes in [('missing-row', rows[:-1]),('duplicate-row', rows+[rows[0]]),
                             ('wrong-kernel',[{**x,'Kernel_Name':'other'} for x in rows]),
                             ('wrong-geometry',[{**x,'Grid_Size':1} for x in rows]),
                             ('bad-metric',[{**x,'Counter_Name':'other'} for x in rows]),
                             ('wrong-values',[{**x,'Counter_Value':0} for x in rows]),
                             ('nonfinite',[{**x,'Counter_Value':'nan'} for x in rows])]:
            write(changes,data); bad(label,lambda:r.counter_data(p))
        write(rows,data); (p/'probe_results.json').unlink()
        bad('missing-json',lambda:r.counter_data(p))
    out={'passed':True,'GPU_used':False,'full_array_and_counter_negative_controls':rejected,
         'three_address_patterns_bounds_checked':True,
         'static_32bank_pattern_is_not_runtime_counter_evidence':True}
    Path(sys.argv[1]).write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out))


if __name__ == '__main__':
    main()
