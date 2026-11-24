# SPDX-License-Identifier: MIT
"""Join raw owned read/scheduler boundaries offline, preserving observer edges."""
import argparse
import bisect
import collections
import json
import struct
from pathlib import Path

WIRE = struct.Struct('<4I8QqiI')
WIRE4 = struct.Struct('<4I8QqiIi3I')
STACK = struct.Struct('<64Q')
FIELDS = ('version', 'size', 'kind', 'tid', 'cookie', 'read_start_ns', 'start_ns', 'end_ns',
          'offset', 'bytes', 'value0', 'value1', 'result', 'stack_depth', 'tgid')
ERRORS = ('lost', 'map_errors', 'read_errors', 'clock_errors', 'nested_errors', 'switch_errors', 'stack_errors')
FIELDS4 = FIELDS + ('fd', 'enter_cpu', 'exit_cpu', 'reserved')
OUTCOMES = ('selected', 'rejected_stopping', 'rejected_fd', 'rejected_file',
            'rejected_inode', 'rejected_device', 'rejected_root', 'rejected_empty',
            'rejected_range', 'entry_errors')
PROGRAMS = ('read_switch', 'read_wakeup', 'read_leave', 'read_enter')


def unsigned(value):
    return type(value) is int and 0 <= value < 2**64


def v4_accounting(ready, final):
    if (not unsigned(final.get('entries')) or
            any(not unsigned(final.get(k)) for k in OUTCOMES) or
            final['entries'] != sum(final[k] for k in OUTCOMES) or final['entry_errors']):
        raise ValueError('incomplete entry selection accounting')
    before, after = ready.get('program_stats'), final.get('program_stats')
    ids = ready.get('program_ids')
    if (not isinstance(before, list) or not isinstance(after, list) or
            len(before) != 4 or len(after) != 4 or not isinstance(ids, list) or len(ids) != 4 or
            any(type(i) is not int or not 0 < i < 2**32 for i in ids) or len(set(ids)) != 4 or
            final.get('program_stats_complete') is not True):
        raise ValueError('missing program accounting')
    delta = 0
    for name, pid, a, b in zip(PROGRAMS, ids, before, after):
        if (not isinstance(a, dict) or not isinstance(b, dict) or
                any(s.get('name') != name or s.get('id') != pid or s.get('valid') is not True or
                    not unsigned(s.get('recursion_misses')) for s in (a, b)) or
                b['recursion_misses'] < a['recursion_misses']):
            raise ValueError('invalid program accounting')
        delta += b['recursion_misses'] - a['recursion_misses']
    if (not unsigned(final.get('program_recursion_misses')) or
            final['program_recursion_misses'] != delta or delta):
        raise ValueError('program observation incomplete: recursion misses')
    hook = ready.get('read_boundary', 'syscall-tracepoint')
    if hook not in ('syscall-tracepoint', 'x86_64-syscall-function') or final.get('read_boundary', 'syscall-tracepoint') != hook:
        raise ValueError('unknown or mismatched read boundary')
    wakeup = ready.get('wakeup_boundary', 'sched-wakeup-tracepoint')
    if (wakeup not in ('sched-wakeup-tracepoint', 'raw-sched-wakeup') or
            final.get('wakeup_boundary', 'sched-wakeup-tracepoint') != wakeup or
            (wakeup == 'raw-sched-wakeup' and hook != 'x86_64-syscall-function')):
        raise ValueError('unknown or mismatched wakeup boundary')
    if hook == 'x86_64-syscall-function':
        links = ready.get('link_ids')
        before_hook, after_hook = ready.get('hook_stats'), final.get('hook_stats')
        if (not isinstance(links, list) or len(links) != 4 or len(set(links)) != 4 or
                any(type(i) is not int or not 0 < i < 2**32 for i in links) or
                not isinstance(before_hook, list) or not isinstance(after_hook, list) or
                len(before_hook) != 2 or len(after_hook) != 2):
            raise ValueError('missing syscall hook accounting')
        for index, (a, b) in enumerate(zip(before_hook, after_hook), 2):
            if (not isinstance(a, dict) or not isinstance(b, dict) or
                    any(s.get('name') != PROGRAMS[index] or s.get('link_id') != links[index] or
                        s.get('program_id') != ids[index] or s.get('valid') is not True or
                        not unsigned(s.get('missed')) for s in (a, b)) or a['missed'] != b['missed']):
                raise ValueError('incomplete syscall hook accounting')
    elif 'hook_stats' in ready or 'hook_stats' in final:
        raise ValueError('unexpected syscall hook accounting')
    result = dict(entries=final['entries'], outcomes={k: final[k] for k in OUTCOMES},
                program_recursion_misses=delta,
                program_counter_scope='All invocations before target filters; not target-read attribution')
    if 'read_boundary' in ready:
        result['read_boundary'] = hook
    if 'wakeup_boundary' in ready:
        result['wakeup_boundary'] = wakeup
    if hook == 'x86_64-syscall-function':
        result['kernel_hook_misses'] = 0
        result['hook_counter_scope'] = 'Owned links from before acceptance through stopped, drained capture'
    return result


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


def associate_reads(result, wrappers):
    """Join every explicitly supplied wrapper and syscall; never omit failures.

    CPU identities are retained but need not agree: scheduling can occur between
    the userspace bracket and the kernel entry. Matching requires thread, FD,
    offset, byte count, return value and containment of the kernel interval.
    """
    if result.get('schema') not in ('synapse-lie.read-wait-qualification.v4',
                                   'synapse-lie.read-wait-qualification.v5') or result.get('valid') is not True:
        raise ValueError('association requires a complete v4/v5 decode')
    if 'read_records' not in result or not wrappers:
        raise ValueError('missing association records')
    by_key=collections.defaultdict(list)
    for index,read in enumerate(result['read_records']):
        by_key[(read['tid'],read['fd'],read['offset'],read['bytes'])].append((read['start_ns'],index,read))
    for group in by_key.values():group.sort(key=lambda v:v[0])
    starts={k:[item[0] for item in v] for k,v in by_key.items()}
    used=set();missing=[];matched=0
    for wrapper in wrappers:
        if (wrapper.get('kind') != 0 or any(k not in wrapper for k in
                ('tid','fd','offset','requested','returned','saved_errno','begin','end','enter_cpu','exit_cpu'))):
            raise ValueError('missing wrapper identity')
        key=(wrapper['tid'],wrapper['fd'],wrapper['offset'],wrapper['requested'])
        group=by_key.get(key,[]);times=starts.get(key,[])
        a=bisect.bisect_left(times,wrapper['begin']);b=bisect.bisect_right(times,wrapper['end'])
        expected=wrapper['returned'] if wrapper['returned']>=0 else -wrapper['saved_errno']
        candidates=[(i,r) for _,i,r in group[a:b] if r['end_ns']<=wrapper['end'] and r['result']==expected]
        if len(candidates)!=1 or candidates[0][0] in used:
            missing.append(wrapper)
        else:
            used.add(candidates[0][0]);matched+=1
    unmatched=[r for i,r in enumerate(result['read_records']) if i not in used]
    return dict(complete=not missing and not unmatched,matched=matched,
                missing_syscalls=missing,unmatched_syscalls=unmatched)


def decode(data, config, lifecycle, symbol_table=None, keep_records=False):
    version = {b'LIERDW03': 3, b'LIERDW04': 4, b'LIERDW05': 5}.get(data[:8])
    if not version: raise ValueError('bad header')
    wire, fields = (WIRE4, FIELDS4) if version >= 4 else (WIRE, FIELDS)
    if not lifecycle or not lifecycle[0].get('ready'): raise ValueError('missing collector readiness')
    ready,final=lifecycle[0],lifecycle[-1]
    if (ready.get('attach_mode')!='LINK' or not ready.get('uid') or not ready.get('gid') or
            final.get('exit_code')!=0 or final.get('links_closed') is not True or final.get('frames_drained') is not True or
            final.get('reason') not in ('requested','duration')): raise ValueError('incomplete capture or privilege drop')
    if any(final.get(k)!=0 for k in ERRORS): raise ValueError('observer integrity error')
    accounting = v4_accounting(ready, final) if version >= 4 else None
    if version == 5:
        if any(stage.get('wakeup_stacks') is not True or
               stage.get('read_boundary') != 'x86_64-syscall-function' or
               stage.get('wakeup_boundary') != 'raw-sched-wakeup' for stage in (ready, final)):
            raise ValueError('missing wakeup-stack capture identity')
        # Nearest-name lookup is retained only for historical v3/v4 API replay.
        # Resolve these PCs separately against the matching installed ELF's
        # explicit executable ranges and build/BTF/relocation witnesses.
        if symbol_table is not None:
            raise ValueError('v5 wakeup attribution requires bounded kernel symbol ranges')
    elif any('wakeup_stacks' in stage for stage in (ready, final)):
        raise ValueError('unexpected wakeup-stack capture identity')
    if not config.get('tgid') or config['begin']>=config['end']: raise ValueError('invalid target')
    stacks={};stack_keys={}
    if len(lifecycle)!=2:raise ValueError('unexpected lifecycle records')
    reads={};scheduling=collections.defaultdict(list);kinds=collections.Counter()
    at=8
    while at<len(data):
        if len(data)-at<wire.size:raise ValueError('partial event header')
        e=dict(zip(fields,wire.unpack_from(data,at)));kinds[e['kind']]+=1
        wake_stack = version == 5 and e['kind'] == 4
        with_stack = e['kind'] == 2 or wake_stack
        expected=wire.size+(STACK.size if with_stack else 0)
        if (e['version']!=version or e['size']!=expected or e['kind'] not in (1,2,3,4) or not e['tid'] or
                e['tgid']!=config['tgid'] or e['cookie']!=config['cookie'] or not e['start_ns'] or
                e['end_ns']<e['start_ns'] or e['start_ns']<ready['start_ns'] or e['end_ns']>final['end_ns'] or
                (e['value0'] and not wake_stack)):
            raise ValueError('invalid event identity or clock')
        if wake_stack and bool(e['value0'] & (2**32-1)) != bool(e['value0'] >> 32):
            raise ValueError('invalid wakeup current-task identity')
        if version >= 4 and (e['reserved'] or e['enter_cpu'] == 2**32-1 or e['exit_cpu'] == 2**32-1 or
                (e['kind'] == 1 and e['fd'] < 0) or
                (e['kind'] != 1 and (e['fd'] != -1 or e['enter_cpu'] != e['exit_cpu']))):
            raise ValueError('invalid file or CPU identity')
        if len(data)-at<expected:raise ValueError('partial stack payload')
        if with_stack:
            depth=e['stack_depth'];pcs=STACK.unpack_from(data,at+wire.size)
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
                    (with_stack and e['stack_id'] not in stacks) or
                    (e['kind'] != 2 and e['value1']) or (not with_stack and e['stack_id']!=-1)):
                raise ValueError('invalid scheduler boundary')
            scheduling[e['tid']].append(e)
    if (not reads or final.get('samples')!=sum(kinds.values()) or final.get('bytes')!=len(data) or
            any(final.get(k)!=kinds[1] for k in ('selected','completed','read_events')) or
            any(final.get(k)!=kinds[2] for k in ('off_cpu_events','switch_out_events')) or
            final.get('switch_in_events')!=kinds[3] or final.get('wakes')!=kinds[4] or final.get('wakeup_events')!=kinds[4]):
        raise ValueError('incomplete records or inconsistent counters')
    if version == 5:
        # Ring delivery order is not a stable identity for completion stacks.
        ordered=sorted(stacks.items(),key=lambda kv:kv[1])
        remap={old:new for new,(old,_) in enumerate(ordered)}
        stacks={new:pcs for new,(_,pcs) in enumerate(ordered)}
        for edges in scheduling.values():
            for e in edges:
                if e['stack_id']>=0:e['stack_id']=remap[e['stack_id']]
    by_tid=collections.defaultdict(list)
    for read in reads.values():by_tid[read['tid']].append(read)
    for rr in by_tid.values():
        rr.sort(key=lambda r:r['start_ns'])
        if any(a['end_ns']>b['start_ns'] for a,b in zip(rr,rr[1:])):raise ValueError('overlapping reads on one thread')
    if set(scheduling)-set(by_tid):raise ValueError('scheduler thread without target read')
    waits=collections.defaultdict(list);outside_pairs=clipped_pairs=raw_pairs=0
    wake_records=[];linked_wakes=set();multi_wake_waits=0
    for tid,edges in scheduling.items():
        edges.sort(key=lambda e:(e['start_ns'],e['kind']));pending=None;pairs=[];wakeups=[];wake_edges=[]
        for edge in edges:
            if edge['kind']==4:
                if version == 5 and wakeups and wakeups[-1] == edge['start_ns']:
                    raise ValueError('duplicate wakeup identity')
                wakeups.append(edge['start_ns']);wake_edges.append(edge)
            elif edge['kind']==2:
                if pending is not None:raise ValueError('duplicate switch-out')
                pending=edge
            else:
                if pending is None:raise ValueError('switch-in without switch-out')
                pairs.append((pending,edge['start_ns']));pending=None
        if pending is not None:raise ValueError('switch-out without switch-in')
        if version == 5:
            wake_records.extend(dict(target_tid=tid,at_ns=e['start_ns'],cpu=e['enter_cpu'],
                current_tid=e['value0'] & (2**32-1),current_tgid=e['value0'] >> 32,
                stack_id=e['stack_id']) for e in wake_edges)
        rr=by_tid[tid];starts=[r['start_ns'] for r in rr]
        for out,end in pairs:
            raw_pairs+=1;matched=0;k=max(0,bisect.bisect_right(starts,out['start_ns'])-1)
            while k<len(rr) and rr[k]['start_ns']<end:
                read=rr[k];a=max(out['start_ns'],read['start_ns']);b=min(end,read['end_ns']);k+=1
                if b<=a:continue
                pos=bisect.bisect_left(wakeups,a);wake=wakeups[pos] if pos<len(wakeups) and wakeups[pos]<=b else 0
                wait={**read,'kind':2,'start_ns':a,'end_ns':b,'value0':wake,'value1':out['value1'],
                      'stack_id':out['stack_id'],'result':0,'raw_switch_out_ns':out['start_ns'],'raw_switch_in_ns':end}
                if version == 5:
                    stop=bisect.bisect_right(wakeups,b)
                    # Preserve multiple wakes instead of assigning all delay
                    # to an arbitrarily selected completion stack.
                    observed=[dict(at_ns=e['start_ns'],stack_id=e['stack_id'],
                        current_tid=e['value0'] & (2**32-1),current_tgid=e['value0'] >> 32,
                        cpu=e['enter_cpu']) for e in wake_edges[pos:stop]]
                    wait['observed_wakeups']=observed
                    multi_wake_waits+=len(observed)>1
                    linked_wakes.update((tid,w['at_ns']) for w in observed)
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
    result=dict(schema=f'synapse-lie.read-wait-qualification.v{version}',valid=True,reads=len(reads),wait_events=sum(map(len,waits.values())),
        thread_count=len(by_tid),raw_switch_pairs=raw_pairs,outside_read_switch_pairs=outside_pairs,clipped_switch_pairs=clipped_pairs,
        raw_wakeup_events=kinds[4],read_wall_sum_ns=sum(e['end_ns']-e['start_ns'] for e in reads.values()),
        read_cpu_sum_ns=sum(e['value0'] for e in reads.values()),off_cpu_sum_ns=sum(e['value1'] for e in reads.values()),
        read_interval_union_ns=union_ns((e['start_ns'],e['end_ns']) for e in reads.values()),off_cpu_interval_union_ns=union_ns(off_intervals),
        logical_requested_bytes=sum(e['bytes'] for e in reads.values()),failed_or_short_reads=sum(e['result']!=e['bytes'] for e in reads.values()),
        stacks=resolved,physical_IO_bytes_measured=False,model_performance_assessed=False,
        note='Raw scheduler edges are joined offline and clipped to read bounds. Outside observer edges remain counted. Concurrent sums overlap; stacks do not identify every upstream completion dependency.')
    if accounting is not None: result['entry_accounting'] = accounting
    if version == 5:
        wake_groups=collections.defaultdict(list)
        for e in wake_records:wake_groups[e['stack_id']].append(e)
        result['wakeup_stacks']=[dict(stack_id=k,events=len(group),
            frames=[dict(address=pc,symbol=None) for pc in stacks[k]],
            current_tasks=[dict(tgid=tgid,tid=tid) for tgid,tid in
                           sorted({(e['current_tgid'],e['current_tid']) for e in group})])
            for k,group in sorted(wake_groups.items())]
        result['wakeup_association']=dict(raw_events=len(wake_records),
            linked_to_read_wait=len(linked_wakes),outside_read_wait=len(wake_records)-len(linked_wakes),
            waits_with_multiple_wakes=multi_wake_waits,
            interpretation='Kernel wakeup stacks identify the observed wake path. Current task may be interrupted; no device/codec duration or causal process attribution follows automatically.')
        result['upstream_completion_attributed']=False
    if keep_records:
        result['read_records']=list(reads.values());result['wait_records']=[w for group in waits.values() for w in group]
        if version == 5:result['wakeup_records']=wake_records
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('capture','config','lifecycle'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--symbols',type=Path);parser.add_argument('--records',action='store_true');args=parser.parse_args()
    lifecycle=[json.loads(line) for line in args.lifecycle.read_text().splitlines() if line.startswith('{')]
    print(json.dumps(decode(args.capture.read_bytes(),json.loads(args.config.read_text()),lifecycle,
        symbols(args.symbols.read_text()) if args.symbols else None,args.records),indent=2,sort_keys=True))

if __name__=='__main__':main()
