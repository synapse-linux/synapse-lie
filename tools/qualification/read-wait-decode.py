# SPDX-License-Identifier: MIT
"""Join raw owned read/scheduler boundaries offline, preserving observer edges."""
import argparse
import bisect
import collections
import json
import struct
from pathlib import Path

WIRE = struct.Struct('<4I8QqiI')
STACK = struct.Struct('<64Q')
FIELDS = ('version', 'size', 'kind', 'tid', 'cookie', 'read_start_ns', 'start_ns', 'end_ns',
          'offset', 'bytes', 'value0', 'value1', 'result', 'stack_depth', 'tgid')
ERRORS = ('lost', 'map_errors', 'read_errors', 'clock_errors', 'nested_errors', 'switch_errors', 'stack_errors')


def union_ns(intervals):
    total = end = 0
    for a, b in sorted(intervals):
        total += max(0, b-max(a,end)); end=max(end,b)
    return total


def symbols(text):
    result=[]
    for line in text.splitlines():
        fields=line.split()
        if len(fields)>=3 and int(fields[0],16): result.append((int(fields[0],16),fields[2]))
    result.sort()
    if not result: raise ValueError('missing readable kernel symbols')
    return result


def decode(data, config, lifecycle, symbol_table=None, keep_records=False):
    if not data.startswith(b'LIERDW03'): raise ValueError('bad header')
    if not lifecycle or not lifecycle[0].get('ready'): raise ValueError('missing collector readiness')
    ready,final=lifecycle[0],lifecycle[-1]
    if (ready.get('attach_mode')!='LINK' or not ready.get('uid') or not ready.get('gid') or
            final.get('exit_code')!=0 or final.get('links_closed') is not True or final.get('frames_drained') is not True or
            final.get('reason') not in ('requested','duration')): raise ValueError('incomplete capture or privilege drop')
    if any(final.get(k)!=0 for k in ERRORS): raise ValueError('observer integrity error')
    if not config.get('tgid') or config['begin']>=config['end']: raise ValueError('invalid target')
    stacks={};stack_keys={}
    if len(lifecycle)!=2:raise ValueError('unexpected lifecycle records')
    reads={};scheduling=collections.defaultdict(list);kinds=collections.Counter()
    at=8
    while at<len(data):
        if len(data)-at<WIRE.size:raise ValueError('partial event header')
        e=dict(zip(FIELDS,WIRE.unpack_from(data,at)));kinds[e['kind']]+=1
        expected=WIRE.size+(STACK.size if e['kind']==2 else 0)
        if (e['version']!=3 or e['size']!=expected or e['kind'] not in (1,2,3,4) or not e['tid'] or
                e['tgid']!=config['tgid'] or e['cookie']!=config['cookie'] or not e['start_ns'] or
                e['end_ns']<e['start_ns'] or e['start_ns']<ready['start_ns'] or e['end_ns']>final['end_ns'] or e['value0']):
            raise ValueError('invalid event identity or clock')
        if len(data)-at<expected:raise ValueError('partial stack payload')
        if e['kind']==2:
            depth=e['stack_depth'];pcs=STACK.unpack_from(data,at+WIRE.size)
            if not 1<=depth<=64 or any(not pc for pc in pcs[:depth]) or any(pcs[depth:]):
                raise ValueError('invalid inline stack')
            key=tuple(pcs[:depth])
            stack_id=stack_keys.setdefault(key,len(stack_keys));stacks[stack_id]=key
            e['stack_id']=stack_id
        else:
            if e['stack_depth']!=-1:raise ValueError('unexpected stack depth')
            e['stack_id']=-1
        at+=expected
        if e['kind']==1:
            key=e['tid'],e['read_start_ns']
            if (key in reads or e['start_ns']!=e['read_start_ns'] or e['stack_id']!=-1 or e['value1'] or not e['bytes'] or
                    e['offset']<config['begin'] or e['offset']+e['bytes']>config['end'] or e['result']>e['bytes']):
                raise ValueError('invalid read bounds')
            reads[key]=e
        else:
            if (e['start_ns']!=e['end_ns'] or e['read_start_ns'] or e['offset'] or e['bytes'] or e['result'] or
                    (e['kind']==2 and e['stack_id'] not in stacks) or (e['kind']!=2 and (e['stack_id']!=-1 or e['value1']))):
                raise ValueError('invalid scheduler boundary')
            scheduling[e['tid']].append(e)
    if (not reads or final.get('samples')!=sum(kinds.values()) or final.get('bytes')!=len(data) or
            any(final.get(k)!=kinds[1] for k in ('selected','completed','read_events')) or
            any(final.get(k)!=kinds[2] for k in ('off_cpu_events','switch_out_events')) or
            final.get('switch_in_events')!=kinds[3] or final.get('wakes')!=kinds[4] or final.get('wakeup_events')!=kinds[4]):
        raise ValueError('incomplete records or inconsistent counters')
    by_tid=collections.defaultdict(list)
    for read in reads.values():by_tid[read['tid']].append(read)
    for rr in by_tid.values():
        rr.sort(key=lambda r:r['start_ns'])
        if any(a['end_ns']>b['start_ns'] for a,b in zip(rr,rr[1:])):raise ValueError('overlapping reads on one thread')
    if set(scheduling)-set(by_tid):raise ValueError('scheduler thread without target read')
    waits=collections.defaultdict(list);outside_pairs=clipped_pairs=raw_pairs=0
    for tid,edges in scheduling.items():
        edges.sort(key=lambda e:(e['start_ns'],e['kind']));pending=None;pairs=[];wakeups=[]
        for edge in edges:
            if edge['kind']==4:wakeups.append(edge['start_ns'])
            elif edge['kind']==2:
                if pending is not None:raise ValueError('duplicate switch-out')
                pending=edge
            else:
                if pending is None:raise ValueError('switch-in without switch-out')
                pairs.append((pending,edge['start_ns']));pending=None
        if pending is not None:raise ValueError('switch-out without switch-in')
        rr=by_tid[tid];starts=[r['start_ns'] for r in rr]
        for out,end in pairs:
            raw_pairs+=1;matched=0;k=max(0,bisect.bisect_right(starts,out['start_ns'])-1)
            while k<len(rr) and rr[k]['start_ns']<end:
                read=rr[k];a=max(out['start_ns'],read['start_ns']);b=min(end,read['end_ns']);k+=1
                if b<=a:continue
                pos=bisect.bisect_left(wakeups,a);wake=wakeups[pos] if pos<len(wakeups) and wakeups[pos]<=b else 0
                wait={**read,'kind':2,'start_ns':a,'end_ns':b,'value0':wake,'value1':out['value1'],
                      'stack_id':out['stack_id'],'result':0,'raw_switch_out_ns':out['start_ns'],'raw_switch_in_ns':end}
                waits[(tid,read['read_start_ns'])].append(wait);matched+=1
                clipped_pairs+=a!=out['start_ns'] or b!=end
            outside_pairs+=matched==0
    by_stack={};off_intervals=[]
    for key,read in reads.items():
        own=sorted(waits.get(key,[]),key=lambda w:w['start_ns']);last=read['start_ns'];off=0
        for wait in own:
            a,b,wake=wait['start_ns'],wait['end_ns'],wait['value0']
            if a<last or b>read['end_ns']:raise ValueError('overlapping wait intervals')
            last=b;off+=b-a;off_intervals.append((a,b))
            s=by_stack.setdefault(wait['stack_id'],dict(intervals=0,off_cpu_ns=0,before_observed_wakeup_ns=0,
                after_observed_wakeup_ns=0,unknown_wakeup_ns=0,raw_states={}))
            s['intervals']+=1;s['off_cpu_ns']+=b-a
            state=str(wait['value1']);s['raw_states'][state]=s['raw_states'].get(state,0)+b-a
            if wake:s['before_observed_wakeup_ns']+=wake-a;s['after_observed_wakeup_ns']+=b-wake
            else:s['unknown_wakeup_ns']+=b-a
        if off>read['end_ns']-read['start_ns']:raise ValueError('off-CPU exceeds read bounds')
        read['value0']=read['end_ns']-read['start_ns']-off;read['value1']=off
    resolved=[];addresses=[v[0] for v in symbol_table] if symbol_table else []
    for key,values in sorted(by_stack.items(),key=lambda kv:-kv[1]['off_cpu_ns']):
        frames=[]
        for pc in stacks[key]:
            index=bisect.bisect_right(addresses,pc)-1
            frames.append(dict(address=pc,symbol=symbol_table[index][1] if index>=0 else None,offset=pc-addresses[index] if index>=0 else None))
        resolved.append(dict(stack_id=key,frames=frames,**values))
    result=dict(schema='synapse-lie.read-wait-qualification.v3',valid=True,reads=len(reads),wait_events=sum(map(len,waits.values())),
        thread_count=len(by_tid),raw_switch_pairs=raw_pairs,outside_read_switch_pairs=outside_pairs,clipped_switch_pairs=clipped_pairs,
        raw_wakeup_events=kinds[4],read_wall_sum_ns=sum(e['end_ns']-e['start_ns'] for e in reads.values()),
        read_cpu_sum_ns=sum(e['value0'] for e in reads.values()),off_cpu_sum_ns=sum(e['value1'] for e in reads.values()),
        read_interval_union_ns=union_ns((e['start_ns'],e['end_ns']) for e in reads.values()),off_cpu_interval_union_ns=union_ns(off_intervals),
        logical_requested_bytes=sum(e['bytes'] for e in reads.values()),failed_or_short_reads=sum(e['result']!=e['bytes'] for e in reads.values()),
        stacks=resolved,physical_IO_bytes_measured=False,model_performance_assessed=False,
        note='Raw scheduler edges are joined offline and clipped to read bounds. Outside observer edges remain counted. Concurrent sums overlap; stacks do not identify every upstream completion dependency.')
    if keep_records:
        result['read_records']=list(reads.values());result['wait_records']=[w for group in waits.values() for w in group]
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('capture','config','lifecycle'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--symbols',type=Path);parser.add_argument('--records',action='store_true');args=parser.parse_args()
    lifecycle=[json.loads(line) for line in args.lifecycle.read_text().splitlines() if line.startswith('{')]
    print(json.dumps(decode(args.capture.read_bytes(),json.loads(args.config.read_text()),lifecycle,
        symbols(args.symbols.read_text()) if args.symbols else None,args.records),indent=2,sort_keys=True))

if __name__=='__main__':main()
