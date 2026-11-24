# SPDX-License-Identifier: MIT
"""Strict host-observer records; not inference or GPU-copy-completion evidence."""
import json
from pathlib import Path

def check(path,expected_roots=4):
    assert type(expected_roots)is int and 0<expected_roots<=4096
    waits={};uploads={}
    for line in Path(path).read_text().splitlines():
        assert not line.startswith('LIE_PLE_TIMING_ERROR '),'Observer overflow/state error'
        if line.startswith('LIE_PLE_WAIT '):
            x=json.loads(line[len('LIE_PLE_WAIT '):]);assert x['abi']==1 and x['id']not in waits
            assert x['source']in ['reader','stage']and x['rc']==x['completion_status']==0
            assert x['rows']>=2048 and x['elements']>=x['rows']and not x['overwritten_upload']
            assert 0<x['submitted_ns']<=x['ready_ns']<=x['end_ns'] and 0<x['begin_ns']<=x['end_ns']
            assert 0<x['cpu_begin_ns']<=x['cpu_end_ns']
            assert x['cpu_end_ns']-x['cpu_begin_ns']<=x['end_ns']-x['begin_ns']+1000000
            assert x['marker_push']>=0 and x['marker_pop']>=0
            waits[x['id']]=x
        elif line.startswith('LIE_PLE_UPLOAD '):
            x=json.loads(line[len('LIE_PLE_UPLOAD '):]);assert x['abi']==1 and x['read_id']not in uploads and x['rc']==0
            assert x['bytes']>0 and x['dst']and x['src']and x['stream']
            assert 0<x['begin_ns']<=x['end_ns']and 0<x['cpu_begin_ns']<=x['cpu_end_ns']
            assert x['marker_push']>=0 and x['marker_pop']>=0
            uploads[x['read_id']]=x
    roots={n:x for n,x in waits.items()if not x['parent']};assert len(roots)==expected_roots and set(roots)==set(uploads)
    for n,x in waits.items():
        if x['parent']:
            assert x['parent']in roots
            parent=roots[x['parent']];assert parent['source']=='stage'and x['source']=='reader'
            assert parent['begin_ns']<=x['begin_ns']<=x['end_ns']<=parent['end_ns']
            assert x['rows']==parent['rows']and x['elements']==parent['elements']
    result=[]
    for n,x in roots.items():
        upload=uploads[n];assert upload['bytes']==x['elements']*4 and upload['begin_ns']>=x['end_ns']
        result.append(dict(read_id=n,source=x['source'],rows=x['rows'],bytes=upload['bytes'],
            reader_active_ns=x['ready_ns']-x['submitted_ns'],owner_wait_wall_ns=x['end_ns']-x['begin_ns'],
            owner_thread_CPU_ns=x['cpu_end_ns']-x['cpu_begin_ns'],
            post_ready_owner_wall_ns=x['end_ns']-max(x['ready_ns'],x['begin_ns']),
            H2D_enqueue_wall_ns=upload['end_ns']-upload['begin_ns'],
            H2D_enqueue_thread_CPU_ns=upload['cpu_end_ns']-upload['cpu_begin_ns']))
    return dict(passed=True,root_requests=expected_roots,records=result,GPU_copy_completion_measured=False,
        scope='Host read/owner wall and CPU intervals plus H2D enqueue; memory-copy trace is required for actual GPU transfer completion.')
