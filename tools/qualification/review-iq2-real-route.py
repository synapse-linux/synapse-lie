# SPDX-License-Identifier: MIT
"""Independent real-map/synthetic-operand mixed IQ2 component reviewer."""
import collections
import csv
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_oracle(path):
    spec=importlib.util.spec_from_file_location('original_iq2_array_oracle',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def route_metadata(logs, routes, source_sha, gather=0):
    route_rows=[row for row in logs if row.get('route') is True]
    require(len(route_rows)==48,'Missing real route records')
    for i,(row,real) in enumerate(zip(route_rows,routes)):
        state=real['state'];padded=sum((c+15)//16*16 for c in real['counts'])
        require(all(type(row[k]) is int for k in ['ordinal','wide_tiles','tail_tiles',
            'down_tiles','map_tiles','padded_rows','gather_mode']),'Route integer types')
        require(row==dict(route=True,ordinal=i+1,wide_tiles=state['pair_tiles'],
            tail_tiles=state['tail_tiles'],down_tiles=state['down_tiles'],
            map_tiles=real['map_tiles'],padded_rows=padded,gather_mode=gather),
            'Real route/bounds/order differs')
    workload=[row for row in logs if 'workload' in row]
    require(workload==[dict(workload='real48counts-synthetic-operands',
        data_sha256=source_sha,gather_mode=gather,distinct_weight_banks=48,
        wide_before_tail=True,model_inference=False)],'Synthetic bank/source scope')


def metadata(logs, routes, source_sha, symbols, gather=0):
    route_metadata(logs,routes,source_sha,gather)
    binding=[row for row in logs if 'binding' in row]
    expected=dict(binding='iq2-real-mixed-graph-v1',nodes=192,
        wide=symbols['carry'],native_tail=symbols['parent'],
        candidate_tail=symbols['candidate'],candidate_threads=128,
        all_pointers_scalars_and_dependencies_checked=True)
    require(binding==[expected],'Actual graph functions/bindings differ')
    require(binding[0]['all_pointers_scalars_and_dependencies_checked'] is True,'Unchecked graph arguments')
    cases=case_metadata(logs)
    require(len(logs)==494,'Unexpected diagnostic records')
    return cases


def case_metadata(logs):
    cases=[row for row in logs if 'case' in row]
    require(len(cases)==435,'Incomplete full-array/reference sequence')
    for i,row in enumerate(cases):
        ordinal=i+1 if i<48 else [1,24,48][i-48] if i<51 else (i-51)%48+1
        require(type(row['case']) is int and row['case']==i and
                type(row['ordinal']) is int and row['ordinal']==ordinal and
                row['exact_bits'] is True,'Case identity or exactness')
        if i>=51:
            require(row==dict(case=i,ordinal=ordinal,kind='timed_reference',
                reference=ordinal-1,exact_bits=True),'Timed reference differs')
        else:
            require(row['kind']==('numeric' if i<48 else 'changed_graph') and
                row['slots']==20480 and row['offset']==16 and
                row['values']==(20480+13)*640+34 and row['fp64_samples']==32 and
                row['guards'] is True and row['required_stores'] is True,
                'Full-pair extent or graph sample')
            require(all(type(row[key]) in (int,float) and math.isfinite(row[key]) and
                0<=row[key]<=.002 for key in ['fp64_relative_rms','fp64_relative_peak']),
                'Reported numerical bound')
    require(logs[-1]==dict(complete=True,cases=435,graph_replays=3,timings=8,
        closed=True,archive_closed=True,profiled=False,
        borrowed_synthetic_bytes_verified=True,model_inference=False),
        'Incomplete diagnostic retirement')
    return cases


def timings(logs):
    rows=[row for row in logs if row.get('timing') is True]
    require(len(rows)==8,'Timing pair count')
    for i,row in enumerate(rows):
        require(type(row['sample']) is int and row['sample']==i and row['warmup'] is (i<2) and
            row['order']==('BA' if i&1 else 'AB') and row['repeats']==3 and
            row['conditioning_passes']==2 and
            row['route']=='eager48wide-before-tail-distinct-banks' and
            row['reference_first_case']==51+i*48 and row['verified_ordinals']==48,
            'Timing route/order/reference differs')
        require(all(type(row[k]) in (int,float) and math.isfinite(row[k]) and row[k]>0
            for k in ['native_ms','candidate_ms']),'Invalid timing')
    a=sum(row['native_ms'] for row in rows[2:])/6
    b=sum(row['candidate_ms'] for row in rows[2:])/6
    return dict(scope='Complete48mixed operators/96kernels, eager stream-sync wall; synthetic operands and separate48weight/output banks',
        native_ms=a,candidate_ms=b,latency_delta_percent=100*(b/a-1),
        favorable_pairs=sum(row['candidate_ms']<row['native_ms'] for row in rows[2:]),
        measured_pairs=6,all_conditioning_and_warm_pairs_retained=True,samples=rows)


def arrays(archive,witness_path,cases,grid,oracle):
    witness=[json.loads(line) for line in Path(witness_path).read_text().splitlines()]
    require(len(witness)==51*32,'Encoded FP64 witness count')
    by_case={i:[] for i in range(51)};errors={i:[] for i in range(51)}
    for i,row in enumerate(witness):
        case,sample=i//32,i%32
        require((row['case'],row['slot'],row['row'],row['offset'])==
            (case,(sample*9973)%20480,(sample*67+13)%640,16),'Witness cell differs')
        by_case[case].append(row);errors[case].append(oracle.witness_check(row,grid))
    saved=[];unique_bytes=logical_bytes=0
    with gzip.open(archive,'rb') as stream:
        for i,row in enumerate(cases):
            header=stream.read(32);require(len(header)==32,'Truncated array header')
            trial,slots,start,count=struct.unpack('<4Q',header)
            require((trial,slots,start)==(i,20480,16),'Archive case/slot identity')
            if i>=51:
                require(count==0,'Expected explicit full-array reference')
                reference=stream.read(8);require(len(reference)==8,'Truncated reference')
                ref=struct.unpack('<Q',reference)[0]
                require(ref==row['reference'] and ref<48,'Wrong timed full-array reference')
                entry={**saved[ref], 'case':i,'ordinal':row['ordinal'],'archive_reference':ref}
            else:
                require(count==row['values'],'Full array size')
                ha=hashlib.sha256();hb=hashlib.sha256();cells={};peak_bits=0
                for offset in range(0,count*4,16384):
                    size=min(16384,count*4-offset);a=stream.read(size);b=stream.read(size)
                    peak_bits=max(peak_bits,oracle.chunk_check(a,b,offset,slots,count,start))
                    for w in by_case[i]:
                        at=(start+w['slot']*640+w['row'])*4-offset
                        if 0<=at<len(a):
                            bits=struct.unpack_from('<I',a,at)[0]
                            require(bits==w['output_bits'],'Encoded witness not bound to full output')
                            cells[(w['slot'],w['row'])]=bits
                    ha.update(a);hb.update(b)
                require(len(cells)==32,'Incomplete witness/full-array binding')
                peak=oracle.result32(peak_bits);err=math.fsum(e*e for e,_ in errors[i])
                norm=math.fsum(v*v for _,v in errors[i]);rms=math.sqrt(err/max(norm,1e-30))
                relative=max(abs(e) for e,_ in errors[i])/max(peak,1e-30)
                require(norm>1e-12 and rms<=.002 and relative<=.002,'Independent full-case FP64 bound')
                for actual,key in [(rms,'fp64_relative_rms'),(relative,'fp64_relative_peak')]:
                    require(math.isclose(actual,row[key],rel_tol=2e-8,abs_tol=1e-12),'Reported FP64 bound differs')
                entry=dict(case=i,ordinal=row['ordinal'],slots=slots,offset=start,values=count,
                    sha256=ha.hexdigest(),candidate_sha256=hb.hexdigest(),archive_reference=-1,
                    fp64_relative_rms=rms,fp64_relative_peak=relative)
                unique_bytes+=count*4
            logical_bytes+=entry['values']*4;saved.append(entry)
        require(stream.read(1)==b'','Trailing array archive bytes')
    return dict(full_pairs=435,unique_archived_full_pairs=51,explicit_exact_references=384,
        complete_compared_bytes_per_arm=logical_bytes,unique_archived_bytes_per_arm=unique_bytes,
        encoded_FP64_witnesses=1632,guards=True,all_required_stores=True,arrays=saved)


def profile(path,routes,kernel_names):
    raw=list(csv.DictReader(Path(path).open()))
    observed=sorted([row for row in raw if row['Kernel_Name'] in kernel_names.values()],
                    key=lambda row:int(row['Start_Timestamp']))
    require(len(observed)==192,'Incomplete mixed component profile')
    totals=[dict(wide=0,tail=0) for _ in range(2)];times=[]
    for i,row in enumerate(observed):
        arm=i//96;ordinal=(i%96)//2;wide=i%2==0
        role='carry' if wide else 'candidate' if arm else 'parent'
        require(row['Kernel_Name']==kernel_names[role],'Profile wide-before-tail order differs')
        threads=256 if wide or not arm else 128
        geometry=[int(row[k]) for k in ['Workgroup_Size_X','Workgroup_Size_Y',
            'Workgroup_Size_Z','Grid_Size_X','Grid_Size_Y','Grid_Size_Z']]
        n=routes[ordinal]['state']['pair_tiles' if wide else 'tail_tiles']
        require(geometry==[threads,1,1,threads*10,n,1],'Profile real descriptor geometry differs')
        start,end=int(row['Start_Timestamp']),int(row['End_Timestamp'])
        require(end>start and (not times or start>=times[-1][1]),'Overlapping/invalid mixed timestamp')
        duration=end-start;times.append((start,end));totals[arm]['wide' if wide else 'tail']+=duration
    for arm in range(2):
        total=sum(totals[arm].values());span=times[arm*96+95][1]-times[arm*96][0]
        totals[arm].update(total=total,span=span,gap=span-total)
    delta={key:totals[1][key]-totals[0][key] for key in totals[0]}
    require(delta['total']==delta['wide']+delta['tail'] and
            delta['span']==delta['total']+delta['gap'],'Kernel delta does not close')
    others=[row for row in raw if row['Kernel_Name'] not in kernel_names.values()]
    return dict(passed=True,source='Single profiled pass/arm; descriptive attribution, not unprofiled throughput',
        calls_per_arm=96,ordinals=48,all_real_grids_and_order_verified=True,
        parent_ns=totals[0],candidate_ns=totals[1],delta_ns=delta,
        nonoperator_dispatches=len(others),nonoperator_ns=sum(int(r['End_Timestamp'])-int(r['Start_Timestamp']) for r in others))
