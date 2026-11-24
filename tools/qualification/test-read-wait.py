# SPDX-License-Identifier: MIT
"""CPU-only raw-boundary integrity and observer-preemption regression tests."""
import copy
import importlib.util
import json
import subprocess
import sys
import unittest
from pathlib import Path
spec=importlib.util.spec_from_file_location('read_wait',Path(__file__).with_name('read-wait-decode.py'))
rw=importlib.util.module_from_spec(spec);spec.loader.exec_module(rw)

class ReadWait(unittest.TestCase):
    def setUp(self):
        self.config=dict(begin=100,end=200,tgid=41,cookie=11)
        common=dict(version=3,size=96,tid=42,tgid=41,cookie=11,read_start_ns=0,offset=0,bytes=0,value0=0,value1=0,result=0,stack_depth=-1)
        self.events=[dict(common,kind=2,size=608,start_ns=12,end_ns=12,value1=2,stack_depth=2,addresses=[4096,4128]+[0]*62),
                     dict(common,kind=4,start_ns=20,end_ns=20),dict(common,kind=3,start_ns=24,end_ns=24),
                     dict(common,kind=1,read_start_ns=10,start_ns=10,end_ns=30,offset=100,bytes=40,result=40)]
        self.lifecycle=[dict(ready=True,uid=1000,gid=1000,start_ns=1,attach_mode='LINK'),
            dict(exit_code=0,reason='requested',links_closed=True,frames_drained=True,end_ns=40,**{k:0 for k in rw.ERRORS})]
        self.sync_counts()
    def sync_counts(self):
        c={k:sum(e['kind']==k for e in self.events) for k in (1,2,3,4)}
        self.lifecycle[-1].update(samples=len(self.events),bytes=len(self.data()),selected=c[1],completed=c[1],read_events=c[1],
            off_cpu_events=c[2],switch_out_events=c[2],switch_in_events=c[3],wakes=c[4],wakeup_events=c[4])
    def data(self):return b'LIERDW03'+b''.join(rw.WIRE.pack(*(e[k] for k in rw.FIELDS))+
        (rw.STACK.pack(*e['addresses']) if 'addresses' in e else b'') for e in self.events)
    def decode(self):return rw.decode(self.data(),self.config,self.lifecycle,[(4096,'wait_for_folio'),(4128,'file_read')])
    def test_accounting(self):
        r=self.decode();self.assertEqual((r['read_cpu_sum_ns'],r['off_cpu_sum_ns']),(8,12))
        self.assertEqual(r['stacks'][0]['before_observed_wakeup_ns'],8);self.assertEqual(r['stacks'][0]['after_observed_wakeup_ns'],4)
        self.assertEqual(r['stacks'][0]['frames'][1]['symbol'],'file_read')
    def test_missing_wake_is_unknown(self):
        self.events.pop(1);self.sync_counts();s=self.decode()['stacks'][0]
        self.assertEqual((s['unknown_wakeup_ns'],s['before_observed_wakeup_ns'],s['after_observed_wakeup_ns']),(12,0,0))
    def test_event_corruption(self):
        for i,k,v in [(0,'cookie',12),(0,'tgid',1),(0,'stack_depth',1),(0,'stack_depth',65),(0,'stack_depth',0),(0,'value0',20),(0,'end_ns',13),
                      (0,'offset',100),(3,'value0',8),(3,'value1',12),(3,'start_ns',11),(3,'result',41),(3,'bytes',101),
                      (3,'kind',5),(3,'size',95),(3,'version',1),(3,'stack_depth',0),(3,'end_ns',41),(3,'read_start_ns',9)]:
            with self.subTest(key=k,index=i):
                old=self.events[i][k];self.events[i][k]=v
                with self.assertRaises(ValueError):self.decode()
                self.events[i][k]=old
    def test_incomplete_lifecycle(self):
        for k,v in [(k,1) for k in rw.ERRORS]+[('selected',2),('samples',3),('switch_out_events',2),('switch_in_events',2),('wakes',2),
                      ('frames_drained',False),('links_closed',False),('exit_code',1),('reason','cancelled'),('bytes',199)]:
            with self.subTest(key=k):
                old=self.lifecycle[-1][k];self.lifecycle[-1][k]=v
                with self.assertRaises(ValueError):self.decode()
                self.lifecycle[-1][k]=old
    def test_missing_switch_out(self):
        self.events.pop(0);self.sync_counts()
        with self.assertRaisesRegex(ValueError,'without switch-out'):self.decode()
    def test_missing_switch_in(self):
        self.events.pop(2);self.sync_counts()
        with self.assertRaisesRegex(ValueError,'without switch-in'):self.decode()
    def test_overlapping_waits(self):
        self.events.insert(0,copy.deepcopy(self.events[0]));self.sync_counts()
        with self.assertRaisesRegex(ValueError,'duplicate switch-out'):self.decode()
    def test_parallel_sums_are_not_union(self):
        other=copy.deepcopy(self.events)
        for e in other:e['tid']=43
        self.events+=other;self.sync_counts();r=self.decode()
        self.assertEqual((r['read_wall_sum_ns'],r['read_interval_union_ns']),(40,20))
        self.assertEqual((r['off_cpu_sum_ns'],r['off_cpu_interval_union_ns']),(24,12))
    def test_observer_preemption_after_read_end(self):
        out=copy.deepcopy(self.events[0]);out.update(start_ns=32,end_ns=32)
        inn=copy.deepcopy(self.events[2]);inn.update(start_ns=36,end_ns=36)
        self.events.extend([out,inn]);self.sync_counts();r=self.decode()
        self.assertEqual((r['read_cpu_sum_ns'],r['off_cpu_sum_ns']),(8,12))
        self.assertEqual((r['raw_switch_pairs'],r['outside_read_switch_pairs']),(2,1))
    def test_clipped_boundary_retained(self):
        self.events[0].update(start_ns=8,end_ns=8);self.events[1].update(start_ns=12,end_ns=12);self.events[2].update(start_ns=14,end_ns=14)
        r=self.decode();self.assertEqual((r['read_cpu_sum_ns'],r['off_cpu_sum_ns'],r['clipped_switch_pairs']),(16,4,1))
    def test_record_delivery_order_does_not_change_time(self):
        a=self.decode();self.events.reverse();self.assertEqual(self.decode(),a)
    def test_inline_stacks_do_not_alias(self):
        other=copy.deepcopy(self.events)
        for e in other:e['tid']=43
        other[0]['addresses']=[8192,8224]+[0]*62
        self.events+=other;self.sync_counts();r=self.decode()
        self.assertEqual(len(r['stacks']),2)
        self.assertEqual({s['frames'][0]['address'] for s in r['stacks']},{4096,8192})
    def test_inline_stack_integrity(self):
        for addresses in ([0,4128]+[0]*62,[4096,4128,8192]+[0]*61):
            self.events[0]['addresses']=addresses
            with self.assertRaisesRegex(ValueError,'inline stack'):self.decode()
        self.events[0]['addresses']=[4096,4128]+[0]*62
        self.lifecycle.insert(1,dict(stack_id=0,addresses=[4096]))
        with self.assertRaisesRegex(ValueError,'lifecycle'):self.decode()
    def test_truncated_empty_and_symbols(self):
        for data in (self.data()[:-1],self.data()[:110],b'',b'LIERDW03',b'LIERDW02'+self.data()[8:]):
            with self.assertRaises(ValueError):rw.decode(data,self.config,self.lifecycle)
        with self.assertRaises(ValueError):rw.symbols('0000000000000000 T hidden')


class ReadWaitV4(ReadWait):
    """The old wire stays independently tested; v4 adds selection coverage."""
    def setUp(self):
        super().setUp()
        for e in self.events:
            e.update(version=4, size=e['size']+16, fd=7 if e['kind']==1 else -1,
                     enter_cpu=3, exit_cpu=3, reserved=0)
        self.lifecycle[0]['program_ids']=[71,72,73,74]
        stats=[dict(name=n,id=i,valid=True,recursion_misses=2) for n,i in zip(rw.PROGRAMS,[71,72,73,74])]
        self.lifecycle[0]['program_stats']=copy.deepcopy(stats)
        self.lifecycle[-1].update(program_stats=stats,program_stats_complete=True,program_recursion_misses=0)
        self.sync_counts()

    def sync_counts(self):
        super().sync_counts()
        self.lifecycle[-1].update({k:0 for k in rw.OUTCOMES if k!='selected'})
        self.lifecycle[-1]['entries']=self.lifecycle[-1]['selected']

    def data(self):
        if self.events and self.events[0]['version']==3:return super().data()
        return b'LIERDW04'+b''.join(rw.WIRE4.pack(*(e[k] for k in rw.FIELDS4))+
            (rw.STACK.pack(*e['addresses']) if 'addresses' in e else b'') for e in self.events)

    def test_metadata_and_migration(self):
        self.events[-1]['exit_cpu']=9
        r=rw.decode(self.data(),self.config,self.lifecycle,keep_records=True)
        self.assertEqual(r['schema'],f'synapse-lie.read-wait-qualification.v{self.events[0]["version"]}')
        self.assertEqual(tuple(r['read_records'][0][k] for k in ('fd','enter_cpu','exit_cpu')),(7,3,9))
        for index,key,value in [(3,'fd',-1),(0,'fd',0),(0,'exit_cpu',4),(3,'reserved',1),
                                (3,'enter_cpu',2**32-1),(3,'exit_cpu',2**32-1)]:
            old=self.events[index][key];self.events[index][key]=value
            with self.assertRaisesRegex(ValueError,'identity'):self.decode()
            self.events[index][key]=old

    def test_function_hook_misses_and_identity(self):
        self.lifecycle[0]['link_ids'] = [81,82,83,84]
        stats = [dict(name=rw.PROGRAMS[i], link_id=81+i, program_id=71+i,
                      valid=True, missed=3) for i in (2,3)]
        for stage in self.lifecycle:
            stage.update(read_boundary='x86_64-syscall-function', hook_stats=copy.deepcopy(stats),
                         wakeup_boundary='raw-sched-wakeup')
        self.decode()
        original = copy.deepcopy(self.lifecycle)
        variants = []
        for field, value in [('valid',False),('missed',4),('missed',2),('missed',True),
                             ('link_id',82),('program_id',71),('name','read_switch')]:
            bad=copy.deepcopy(original);bad[-1]['hook_stats'][0][field]=value;variants.append(bad)
        for field, value in [('hook_stats',[]),('hook_stats',None),('read_boundary','syscall-tracepoint'),
                             ('read_boundary','auto'),('wakeup_boundary','auto'),
                             ('wakeup_boundary','sched-wakeup-tracepoint')]:
            bad=copy.deepcopy(original);bad[-1][field]=value;variants.append(bad)
        bad=copy.deepcopy(original);del bad[0]['hook_stats'];variants.append(bad)
        bad=copy.deepcopy(original);del bad[0]['link_ids'];variants.append(bad)
        bad=copy.deepcopy(original);bad[0]['link_ids'][2]=81;variants.append(bad)
        for life in variants:
            self.lifecycle=life
            with self.assertRaises(ValueError):self.decode()
        self.lifecycle=original

    def test_tracepoint_rejects_function_counters(self):
        for stage in self.lifecycle:
            stage['read_boundary']='syscall-tracepoint'
        self.decode()
        self.lifecycle[-1]['hook_stats']=[]
        with self.assertRaisesRegex(ValueError,'unexpected syscall hook'):self.decode()
        del self.lifecycle[-1]['hook_stats']
        for stage in self.lifecycle:stage['wakeup_boundary']='raw-sched-wakeup'
        with self.assertRaisesRegex(ValueError,'wakeup boundary'):self.decode()

    def test_all_entry_rejections_are_accounted(self):
        f=self.lifecycle[-1]
        for key in rw.OUTCOMES[1:-1]:
            f[key]=2;f['entries']+=2
        self.assertEqual(self.decode()['entry_accounting']['entries'],17)
        for key in ('entries',)+rw.OUTCOMES:
            old=f[key]
            for value in (-1,True,None,2**64):
                f[key]=value
                with self.assertRaises(ValueError):self.decode()
            f[key]=old
        f['entries']+=1
        with self.assertRaisesRegex(ValueError,'selection accounting'):self.decode()

    def test_missing_or_skipped_program_observation_is_rejected(self):
        original=copy.deepcopy(self.lifecycle)
        variants=[]
        for k,v in [('program_stats_complete',False),('program_recursion_misses',1),('program_stats',[]),('program_stats',None)]:
            bad=copy.deepcopy(original);bad[-1][k]=v;variants.append(bad)
        for k,v in [('valid',False),('id',99),('name','wrong'),('recursion_misses',1),('recursion_misses',True)]:
            bad=copy.deepcopy(original);bad[-1]['program_stats'][3][k]=v;variants.append(bad)
        bad=copy.deepcopy(original);bad[-1]['program_stats'][3]['recursion_misses']=3
        bad[-1]['program_recursion_misses']=1;variants.append(bad)
        bad=copy.deepcopy(original);bad[0]['program_ids'][2]=71;variants.append(bad)
        for bad in variants:
            self.lifecycle=bad
            with self.assertRaises(ValueError):self.decode()
        self.lifecycle=original

    def test_exact_wrapper_association(self):
        result=rw.decode(self.data(),self.config,self.lifecycle,keep_records=True)
        wrapper=dict(kind=0,tid=42,fd=7,offset=100,requested=40,returned=40,saved_errno=0,
                     begin=8,end=32,enter_cpu=1,exit_cpu=9)
        self.assertTrue(rw.associate_reads(result,[wrapper])['complete'])
        for key,value in [('tid',43),('fd',8),('offset',101),('requested',39),('returned',39),
                          ('begin',11),('end',29)]:
            bad={**wrapper,key:value};found=rw.associate_reads(result,[bad])
            self.assertFalse(found['complete']);self.assertEqual(found['matched'],0)
            self.assertEqual(len(found['missing_syscalls']),1)
            self.assertEqual(len(found['unmatched_syscalls']),1)
        self.assertFalse(rw.associate_reads(result,[wrapper,wrapper])['complete'])
        result['read_records'].append(copy.deepcopy(result['read_records'][0]))
        self.assertFalse(rw.associate_reads(result,[wrapper])['complete'])
        result['schema']='synapse-lie.read-wait-qualification.v3'
        with self.assertRaises(ValueError):rw.associate_reads(result,[wrapper])


class ReadWaitV5(ReadWaitV4):
    """Upstream wake-path evidence stays distinct from blocked reader stacks."""
    def setUp(self):
        super().setUp()
        for e in self.events:e['version']=5
        wake=self.events[1]
        wake.update(size=rw.WIRE4.size+rw.STACK.size,stack_depth=2,
                    value0=(90<<32)|91,addresses=[8192,8224]+[0]*62)
        self.lifecycle[0]['link_ids']=[81,82,83,84]
        stats=[dict(name=rw.PROGRAMS[i],link_id=81+i,program_id=71+i,
                    valid=True,missed=3) for i in (2,3)]
        for stage in self.lifecycle:
            stage.update(read_boundary='x86_64-syscall-function',wakeup_boundary='raw-sched-wakeup',
                         hook_stats=copy.deepcopy(stats),wakeup_stacks=True)
        self.sync_counts()

    def data(self):
        if self.events and self.events[0]['version']!=5:return super().data()
        return b'LIERDW05'+b''.join(rw.WIRE4.pack(*(e[k] for k in rw.FIELDS4))+
            (rw.STACK.pack(*e['addresses']) if 'addresses' in e else b'') for e in self.events)

    def decode(self):
        if self.events and self.events[0]['version']!=5:return super().decode()
        return rw.decode(self.data(),self.config,self.lifecycle)

    def test_accounting(self):
        r=rw.decode(self.data(),self.config,self.lifecycle,keep_records=True)
        self.assertEqual((r['read_cpu_sum_ns'],r['off_cpu_sum_ns']),(8,12))
        self.assertEqual(r['stacks'][0]['before_observed_wakeup_ns'],8)
        self.assertEqual(r['stacks'][0]['after_observed_wakeup_ns'],4)
        self.assertEqual(r['stacks'][0]['frames'][0]['address'],4096)
        self.assertEqual(r['wakeup_stacks'][0]['frames'][0]['address'],8192)
        self.assertIsNone(r['wakeup_stacks'][0]['frames'][0]['symbol'])
        self.assertEqual(r['wakeup_records'][0]['target_tid'],42)
        self.assertEqual((r['wakeup_records'][0]['current_tgid'],r['wakeup_records'][0]['current_tid']),(90,91))
        self.assertEqual(len(r['wait_records'][0]['observed_wakeups']),1)
        self.assertFalse(r['upstream_completion_attributed'])

    def test_tracepoint_rejects_function_counters(self):
        for stage in self.lifecycle:stage['read_boundary']='syscall-tracepoint'
        with self.assertRaises(ValueError):self.decode()

    def test_wakeup_corruptions(self):
        original=copy.deepcopy(self.events[1])
        for key,value in [('value0',90<<32),('value0',91),('value1',1),('stack_depth',0),
                          ('stack_depth',65),('stack_depth',1),('size',rw.WIRE4.size),
                          ('tid',43),('tgid',90),('offset',1),('read_start_ns',10),
                          ('addresses',[8192,0]+[0]*62),('addresses',[8192,8224,1]+[0]*61)]:
            with self.subTest(key=key,value=value):
                self.events[1]={**original,key:value}
                with self.assertRaises(ValueError):self.decode()
        self.events[1]=original

    def test_idle_current_task_is_valid(self):
        self.events[1]['value0']=0
        r=rw.decode(self.data(),self.config,self.lifecycle,keep_records=True)
        self.assertEqual((r['wakeup_records'][0]['current_tgid'],r['wakeup_records'][0]['current_tid']),(0,0))

    def test_all_wakes_retained_and_outside_counted(self):
        more=copy.deepcopy(self.events[1]);more.update(start_ns=21,end_ns=21)
        outside=copy.deepcopy(more);outside.update(start_ns=26,end_ns=26)
        self.events.extend([more,outside]);self.sync_counts()
        r=rw.decode(self.data(),self.config,self.lifecycle,keep_records=True)
        association=r['wakeup_association']
        self.assertEqual((association['raw_events'],association['linked_to_read_wait'],
                          association['outside_read_wait'],association['waits_with_multiple_wakes']),(3,2,1,1))
        self.assertEqual([w['at_ns'] for w in r['wait_records'][0]['observed_wakeups']],[20,21])
        self.assertEqual(r['wakeup_stacks'][0]['events'],3)

    def test_duplicate_wakeup_rejected(self):
        self.events.append(copy.deepcopy(self.events[1]));self.sync_counts()
        with self.assertRaisesRegex(ValueError,'duplicate wakeup'):self.decode()

    def test_missing_lifecycle_mode_rejected(self):
        for index in (0,1):
            original=copy.deepcopy(self.lifecycle[index])
            for key in ('wakeup_stacks','read_boundary','wakeup_boundary'):
                self.lifecycle[index]=copy.deepcopy(original);del self.lifecycle[index][key]
                with self.assertRaises(ValueError):self.decode()
            self.lifecycle[index]=original

    def test_nearest_symbol_inference_rejected(self):
        with self.assertRaisesRegex(ValueError,'bounded kernel symbol ranges'):
            rw.decode(self.data(),self.config,self.lifecycle,[(4096,'unknown_extent')])


def cli(helper):
    good=["--object","/nonexistent-read-wait-object","--seconds","1","--max-events","10",
          "--inode","7","--device","34","--begin","0","--end","4096","--cookie","283",
          "--uid","1000","--gid","1000","--root-id","257","--tgid","1234"]
    cases=[[],["--tgid"],good+["--tgid","1"],good+["--unknown","1"]]
    for key,bad in (("--seconds","0"),("--seconds","1801"),("--max-events","8000001"),
            ("--inode","-1"),("--device","4294967296"),("--uid","0"),("--gid","0"),
            ("--end","0"),("--root-id","0"),("--tgid","0"),("--tgid","2147483648")):
        cmd=good.copy();cmd[cmd.index(key)+1]=bad;cases.append(cmd)
    for cmd in cases:
        r=subprocess.run([helper]+cmd,capture_output=True,text=True,timeout=10)
        assert r.returncode==2 and not r.stdout and "Usage:" in r.stderr and '"ready":true' not in r.stderr,r
    print(json.dumps(dict(actual_cli_refusals=len(cases),probe_attached=False,GPU_used=False)))


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--helper":cli(sys.argv[2])
    else:unittest.main()
