# SPDX-License-Identifier: MIT
"""Counterexamples for the offline Q4 attribution. No model or GPU required."""
import unittest

from replay import parse_arm, summarize, verify_routing, check_table, table, worker_reads, compare_workers
from timeline import check_preparation, merged_ns


def fixture():
    step = dict(prefill=dict(jobs=10,reads=8,primary=3,alternate=5,exposed=8),
                calls=[], outside=5)
    for i in range(128):
        ticket = dict(wait=20,exposed=18,physical=16,cold=11,cold_reads=1,jobs=14,
                      rows=16,copies=0,blocks=8,switches=2)
        step['calls'].append(dict(position=2048+i,emitted=1,reserved=1,reader=22,stream=10,
                                  event=0,launch=0,copy=0,sync=0,other=2,cpu=4,skipped=0,
                                  streams=int(i>0),timed=2 if i else 0,
                                  graph=19 if i else None,ticket=ticket))
    values = dict(calls=128,changed=0,drafted=0,accepted=0,outputs='test',pp_ns=30,tg_ns=4357)
    return step,values


class Attribution(unittest.TestCase):
    def test_offsets_include_the_source_base_and_split_pages(self):
        steps = [dict(calls=[dict(ticket=dict(g=2),position=2048)])]
        def one(offset, mask, ns):
            line = f'G01_READ [2,0,{offset+3840},0,{mask},3,0,0,{ns},0,1,16,0,0]'
            return worker_reads([line],[1,2,offset,6400],steps)
        profile = compare_workers(dict(gguf=one(4096,1,10000000),plain=one(0,3,2000),absent={}))
        row, = profile['long_row_matches']
        self.assertEqual((row['position'],row['row']),(2048,12))
        self.assertTrue(row['read']['gguf']['cold'])
        self.assertFalse(row['read']['plain']['cold'])
        self.assertIsNone(row['read']['absent'])

    def test_scoped_name(self):
        self.assertEqual(parse_arm('q4-ar-trial-a'),'trial')
        for s in ('q4-trial-a','q4-mtp-original-a','q2-ar-auto-a','q4-ar-alias-b'):
            with self.assertRaises(ValueError):
                parse_arm(s)

    def test_cache_hits_between_increments(self):
        step,_ = fixture()
        samples = []
        for i in range(4):
            reads = (i+1)*8+i*14*128
            samples.append(dict(available=True,timing_valid=True,io_failures=0,submitted=i+1,
                                bound=i+1,consumed=i+1,read_calls=reads,read_bytes=reads*320,
                                cache_hits=2*(i+1)+i*128*2))
        check_preparation([step]*4,samples)
        for key in ('read_calls','cache_hits','read_bytes','io_failures','submitted'):
            bad = [*samples[:3],dict(samples[-1], **{key:samples[-1][key]+1})]
            with self.assertRaisesRegex(ValueError,'core preparation balance'):
                check_preparation([step]*4,bad)

    def test_split_is_bound_to_physical_calls(self):
        step,_ = fixture()
        plan = dict(alternate=dict(offset=32,length=64,data_stat=[4,5]),
                    model_assets=dict(qwen_q4=dict(stat=dict(device=1,inode=2))))
        verify_routing('trial',[1,2,32,64],[step]*4,[12,20,7168],plan)
        for view,counts in (([4,5,0,64],[12,20,7168]),([1,2,32,64],[12,28,7168])):
            with self.assertRaises(ValueError):
                verify_routing('trial',view,[step]*4,counts,plan)

    def test_host_spans_and_missing_graph(self):
        step,point = fixture()
        result = summarize(step,point)
        self.assertEqual(result['graphs'],254)
        self.assertEqual(result['graph_span'],127*19)
        self.assertEqual(result['tg'],sum(result['host'].values())+5)
        step['calls'][1]['graph'] = None
        with self.assertRaisesRegex(ValueError,'graph coverage'):
            summarize(step,point)

    def test_id_and_timer_changes(self):
        step,point = fixture()
        for key in ('changed','tg_ns','drafted','accepted','calls'):
            with self.assertRaises(ValueError):
                summarize(step,dict(point,**{key:point[key]+1}))

    def test_cold_union_is_a_subset_of_wait(self):
        self.assertEqual(merged_ns([(40,39),(40,49),(43,55),(55,68)]),28)
        step,point = fixture()
        step['calls'][0]['ticket']['cold'] = 9999
        with self.assertRaisesRegex(ValueError,'read charges'):
            summarize(step,point)

    def test_table(self):
        data = dict(runs=[dict(name='q4-ar-auto-b',points=[summarize(*fixture())]*4)])
        row, = table(data)
        check_table(row,data)
        for content in ('',row+'\n'+row,row.replace('0.00','1.00')):
            with self.assertRaisesRegex(ValueError,'stale or duplicate row'):
                check_table(content,data)


if __name__ == '__main__':
    unittest.main()
