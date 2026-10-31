# SPDX-License-Identifier: MIT
"""Independent parsing of opaque model loans; no assumed alignment outcome."""
import collections,json
from pathlib import Path
PREFIX='LIE_QWEN_OUTPUT_LOAN '
KEYS={'schema','sequence','rows','m','k','weights','input','output','stream',
      'weights_bytes','input_bytes','output_bytes','payload_mod256','enqueue_status',
      'model_values_read','performance_valid'}
def record(row,sequence):
    assert type(row)is dict and row.keys()==KEYS
    assert row['schema']=='synapse-lie.qwen-output-loan.v1'
    for key,want in [('sequence',sequence),('rows',2048),('m',2560),('k',6144)]:
        assert type(row[key])is int and row[key]==want,key
    sizes=[row['m']*(row['k']//32)*34,row['rows']*row['k']*2,row['rows']*row['m']*4]
    pointers=[];spans=[]
    for key,size in zip(['weights','input','output'],sizes,strict=True):
        value=row[key];assert type(value)is int and 0<value<2**64 and value+size<2**64
        assert type(row[key+'_bytes'])is int and row[key+'_bytes']==size
        assert all(value>=end or start>=value+size for start,end in spans),'Aliased loan extents'
        pointers.append(value);spans.append((value,value+size))
    assert type(row['stream'])is int and 0<=row['stream']<2**64
    assert type(row['payload_mod256'])is list and len(row['payload_mod256'])==3
    assert all(type(v)is int for v in row['payload_mod256'])
    assert row['payload_mod256']==[v%256 for v in pointers]
    assert row['enqueue_status']is True and row['model_values_read']is False and row['performance_valid']is False
    return row
def review_log(path,expected=36):
    path=Path(path);assert path.stat().st_size<=8*1024**2
    rows=[]
    for line in path.read_text().splitlines():
        if line.startswith('LIE_QWEN_OUTPUT_LOAN'):
            assert line.startswith(PREFIX),'Malformed observer marker'
            rows.append(record(json.loads(line[len(PREFIX):]),len(rows)+1))
    assert len(rows)==expected,'Missing/extra model loan records'
    counts=collections.Counter(tuple(row['payload_mod256'])for row in rows)
    return dict(records=rows,events=len(rows),origin_counts=[dict(payload_mod256=list(k),calls=v)for k,v in sorted(counts.items())],
        unique_weights=len({row['weights']for row in rows}),unique_inputs=len({row['input']for row in rows}),
        unique_outputs=len({row['output']for row in rows}),unique_streams=len({row['stream']for row in rows}),
        actual_C17_loans_observed=True,actual_allocation_base_queried=False,
        all_recorded_payloads_aligned256=all(v==[0,0,0]for v in[row['payload_mod256']for row in rows]),
        all_match_R683_guarded_origins=all(v==[32,32,64]for v in[row['payload_mod256']for row in rows]),
        GPU_values_read=False,hardware_transaction_cause_proven=False,performance_assessed=False)
