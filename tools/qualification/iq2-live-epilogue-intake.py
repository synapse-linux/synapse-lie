#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Saved exact R335 launches: capacity bounds, not measured GPU counters."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--r335', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    home = args.r335.resolve()
    plan = json.loads((home/'window-plan.json').read_text())
    verification = json.loads((home/'verification.json').read_text())
    assert verification['passed'] and verification['external_passed']
    run = home/plan['label']
    review = json.loads((run/'independent-review.json').read_text())
    assert review['passed']
    records, traces, summaries = [], [], []
    for profile in review['profiles']:
        trace = run/profile['path']
        assert sha(trace) == profile['sha256']
        phase, wide, tail = None, [], []
        for row in sorted(csv.DictReader(trace.open()),
                          key=lambda q: int(q['Start_Timestamp'])):
            name = row['Kernel_Name']
            if '::EmbedKernel(' in name:
                tokens = int(row['Grid_Size_X'])//256
                assert tokens in (1,2048)
                if tokens == 2048:
                    assert phase is None
                    phase = 'prefill'
                else:
                    assert phase is not None
                    phase = 'decode'
            if phase != 'prefill':
                continue
            if 'RoutedIq2DirectCommitKernel<' in name:
                assert '16, 128, 128, 2, true, false, false, false>' in name
                wide.append(row)
            elif 'RoutedIq2FixedBoundsKernel<' in name:
                assert '16, 128, 64, 2, true, false, false>' in name
                tail.append(row)
        assert len(wide) == len(tail) == 48
        current = []
        for occurrence,(a,b) in enumerate(zip(wide,tail)):
            assert int(a['End_Timestamp']) <= int(b['Start_Timestamp'])
            if occurrence+1 < 48:
                assert int(b['End_Timestamp']) <= int(wide[occurrence+1]['Start_Timestamp'])
            for row in (a,b):
                assert [int(row[k]) for k in ('Grid_Size_X','Grid_Size_Z',
                       'Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z')] == [2560,1,256,1,1]
            w,n = int(a['Grid_Size_Y']),int(b['Grid_Size_Y'])
            capacity = 128*w+64*n
            # 2048 actual rows x top10. Each of at most512 occupied experts
            # adds at most15 rows when padded to16. This is a bound; per-expert
            # counts and exact dynamic WMMA work are absent from the trace.
            raw, maximum_padded = 20480, min(capacity,20480+15*512)
            assert capacity >= raw and capacity % 16 == 0
            dead_min = (capacity-maximum_padded)//16
            record = dict(profile_case=profile['case'],layer_occurrence=occurrence,
                wide_descriptors=w,tail_descriptors=n,feature_ctas=10,
                actual_slot_rows=raw,nominal_capacity_rows=capacity,
                padded16_rows_maximum=maximum_padded,
                wholly_dead_16row_tiles_minimum=dead_min,
                dead_epilogue_CTA_barriers_minimum=dead_min*2*10,
                dead_epilogue_logical_LDS_store_bytes_minimum=dead_min*8192*10,
                wide_kernel_ns=int(a['End_Timestamp'])-int(a['Start_Timestamp']),
                tail_kernel_ns=int(b['End_Timestamp'])-int(b['Start_Timestamp']))
            current.append(record)
        records.extend(current)
        summaries.append(dict(profile_case=profile['case'],layer_occurrences=48,
            nominal_capacity_rows_min=min(q['nominal_capacity_rows'] for q in current),
            nominal_capacity_rows_max=max(q['nominal_capacity_rows'] for q in current),
            nominal_capacity_rows_mean=sum(q['nominal_capacity_rows'] for q in current)/48,
            wholly_dead_16row_tiles_minimum=sum(q['wholly_dead_16row_tiles_minimum'] for q in current),
            dead_epilogue_CTA_barriers_minimum=sum(q['dead_epilogue_CTA_barriers_minimum'] for q in current),
            dead_epilogue_logical_LDS_store_bytes_minimum=sum(q['dead_epilogue_logical_LDS_store_bytes_minimum'] for q in current),
            wide_kernel_ns=sum(q['wide_kernel_ns'] for q in current),
            tail_kernel_ns=sum(q['tail_kernel_ns'] for q in current)))
        traces.append(dict(path=str(trace.relative_to(root)),sha256=profile['sha256']))
    assert len(summaries)==2 and all(
        {k:v for k,v in a.items() if k not in ('profile_case','wide_kernel_ns','tail_kernel_ns')} ==
        {k:v for k,v in b.items() if k not in ('profile_case','wide_kernel_ns','tail_kernel_ns')}
        for a,b in zip(records[:48],records[48:]))
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/'launches.csv').open('x') as out:
        writer=csv.DictWriter(out,fieldnames=list(records[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(records)
    sources=['src/models/qwen_route.c','include/lie/qwen_route.h',
             'src/models/qwen_routed.c','kernels/hip/qwen_flash/routed.hpp',
             'kernels/hip/qwen_flash/iq2_direct_commit.hip']
    result=dict(passed=True,scope='CPU replay of saved R335 PP2048/TG1 diagnostic traces',
        actual_new_GPU_work=False,performance_measured=False,production_changed=False,
        parent_plan_sha256=sha(home/'window-plan.json'),
        trace_inputs=traces,summaries=summaries,
        source_sha256={name:sha(root/name) for name in sources},
        existing_work='IQ2 already skips dead16 activation LDS writes and WMMA token tiles; pair means gate/up for one expert, not two packed experts.',
        proposed_axis='Skip only CTA-uniform wholly dead16 epilogue tiles; preserve every live tile barrier and arithmetic operation.',
        limits='Exact live histogram/occupancy/DRAM bytes and speedup are unmeasured. Bounds count logical CTA barriers/LDS writes, not physical transactions or their latency. No R335 throughput gain follows.')
    (args.output/'intake.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,summaries=summaries)))


if __name__=='__main__':
    main()
