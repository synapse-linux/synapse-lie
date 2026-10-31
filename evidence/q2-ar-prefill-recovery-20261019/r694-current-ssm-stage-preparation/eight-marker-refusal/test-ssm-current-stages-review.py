# SPDX-License-Identifier: MIT
"""Private observation graph/timestamp rejection tests;all data are CPU fixtures."""
import ast,copy,hashlib,importlib.util,io,json,struct,subprocess,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
HERE=Path(__file__).resolve().parent

def module(name,file):
 s=importlib.util.spec_from_file_location(name,HERE/file)
 m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
review=module('buffer_stages_review','review-ssm-current-stages.py')
fixture=module('buffer_stages_fixture','test-ssm-q8-tap-cache-review.py')
clocks=module('buffer_stages_clock_fixture','test-ssm-stages.py')
arrays=review.original.arrays
STAMP=0x7e0000000000

def logs():
 rows,old=fixture.logs();symbols=dict(old,candidate='_ZDenseF16SsmCurrentStagesKernelILb1ELi256ELi128ELi2ELi8ELi1E')
 symbols['parent']=old['parent'].replace('DenseF16SsmQ8AddressKernelILi2E','DenseF16SsmGrid4FixedKernelI')
 for row in rows:
  for key in('native','name'):
   if row.get(key)==old['parent']:row[key]=symbols['parent']
  if 'tap_cache'in row:row['buffer_stages']=8;del row['tap_cache']
  for key in('native','candidate','boundary','name'):
   if row.get(key)==old['candidate']:row[key]=symbols['candidate']
  if 'complete'in row:row['refusals']=22;row['performance_assessed']=False
  if 'ssm_compact_node'in row or 'ssm_compact_timing_node'in row:
   identity=row.get('ssm_compact_node',row.get('ssm_compact_timing_node'))
   if identity%2==0 and row.get('arm',identity//2)==1:
    row['argument_hex'].append(struct.pack('<Q',STAMP).hex())
 rows[-1:-1]=[dict(ssm_buffer_stamp_binding=arm,pointer=STAMP,words=review.CAPACITY,marks=8)for arm in(-1,0,1)]
 return rows,symbols

def samples(rows=2048):
 values=[review.POISON]*(review.CAPACITY+2*review.GUARD)
 for wave in range(((rows+127)//128)*64*8):
  base=1000000+wave*10;at=review.GUARD+wave*8
  values[at:at+8]=[base,base,base+300,base+500,base+500,base+1600,base+2000,base+2500]
 return values

def sample_file():
 records=[(0,i,n)for i,n in enumerate(arrays.ROWS)]+[(1,i,2048)for i in range(8)]
 return b''.join(struct.pack('<4Q',kind,index,n,review.CAPACITY+2*review.GUARD)+
  struct.pack('<'+str(review.CAPACITY+2*review.GUARD)+'Q',*samples(n))for kind,index,n in records)

class BufferStages(unittest.TestCase):
 def test_actual_graph_full_ABI_and_refusals(self):
  rows,symbols=logs();before=copy.deepcopy(rows)
  proof=arrays.log_check(rows,False,buffer_stages=True,buffer_stage_marks=8,expected_symbols=symbols)
  self.assertEqual(rows,before);self.assertEqual(len(proof['pairs']),8)
  self.assertEqual(proof['captured_graph']['argument_values'],39)
  self.assertEqual(proof['captured_graph']['timing_argument_values'],117)
  for defect in('missing_stamp','different_stamp','alias_stamp','wrong_words','wrong_marks',
    'short_ABI','wrong_argument','wrong_grid','wrong_block','wrong_name','missing_condition','wrong_variant'):
   bad=copy.deepcopy(rows);node=next(x for x in bad if x.get('ssm_compact_node')==2)
   stamp=next(x for x in bad if x.get('ssm_buffer_stamp_binding')==-1)
   if defect=='missing_stamp':bad.remove(stamp)
   elif defect=='different_stamp':stamp['pointer']+=8
   elif defect=='alias_stamp':
    pointer=next(x for x in bad if 'ssm_compact_binding'in x)['arms'][0][0]
    for x in bad:
     if 'ssm_buffer_stamp_binding'in x:x['pointer']=pointer
     if 'argument_hex'in x and len(x['argument_hex'])==13:x['argument_hex'][12]=struct.pack('<Q',pointer).hex()
   elif defect=='wrong_words':stamp['words']-=1
   elif defect=='wrong_marks':stamp['marks']=4
   elif defect=='short_ABI':node['argument_hex'].pop()
   elif defect=='wrong_argument':node['argument_hex'][12]=struct.pack('<Q',STAMP+8).hex()
   elif defect=='wrong_grid':node['grid']=[16,128,1]
   elif defect=='wrong_block':node['block']=[512,1,1]
   elif defect=='wrong_name':node['name']=symbols['parent']
   elif defect=='missing_condition':bad.pop(next(i for i,x in enumerate(bad)if 'conditioning_round'in x))
   else:next(x for x in bad if 'buffer_stages'in x)['buffer_stages']=4
   with self.subTest(defect=defect),self.assertRaises((AssertionError,StopIteration)):
    arrays.log_check(bad,False,buffer_stages=True,buffer_stage_marks=8,expected_symbols=symbols)
  for value in(0,1,1.0,None):
   with self.assertRaises(AssertionError):arrays.log_check(rows,False,buffer_stages=value,expected_symbols=symbols)
  with self.assertRaises(AssertionError):arrays.log_check(rows,False,buffer_stages=True,token_buffer=True,expected_symbols=symbols)

 def test_sample_protocol_unresolved_ticks_and_failures(self):
  values=samples();p=review.sample_check(values,2048,1000,100)
  self.assertEqual(p['first_lookahead_issue_ms']['unresolved_zero_tick_intervals'],8192)
  self.assertEqual(p['remaining_loop_to_barrier_ms']['median'],2)
  self.assertEqual(p['convolution_transpose_store_issue_ms']['median'],.5)
  self.assertFalse(p['additive_latency']);self.assertFalse(p['pure_WMMA_or_reconstruction_latency'])
  for at,value in((0,0),(-1,0),(16,0),(16,review.POISON),(17,999999),(19,1000000),(16+8192*8,0)):
   bad=values.copy();bad[at]=value
   with self.subTest(at=at),self.assertRaises(AssertionError):review.sample_check(bad,2048,1000,100)
  for rate in(0,-1,True,1000.0):
   with self.assertRaises(AssertionError):review.sample_check(values,2048,rate,100)
  for event in(0,-1,float('nan'),float('inf'),1):
   with self.assertRaises(AssertionError):review.sample_check(values,2048,1000,event)
  raw=sample_file();timing=[dict(candidate_ms=100)for _ in range(8)]
  self.assertEqual(len(review.read_samples(io.BytesIO(raw),1000,timing)),19)
  for bad in(raw[:-1],raw+b'x',b'',bytes(32)+raw[32:]):
   with self.assertRaises((AssertionError,struct.error)):review.read_samples(io.BytesIO(bad),1000,timing)

 def test_schema_and_shared_calibration_full_array_dispatch(self):
  with tempfile.TemporaryDirectory()as directory:
   root=Path(directory);_,symbols=logs();plan=dict(schema=review.SCHEMA,function_symbols=symbols)
   raw=json.dumps(plan).encode();(root/'plan.json').write_bytes(raw);want=hashlib.sha256(raw).hexdigest()
   (root/'arrays.bin.gz.coefficients.bin').write_bytes(fixture.payload())
   meta=dict(schema='lie.ssm-current-stage-samples.v1',wall_clock_khz=1000,capacity_words=review.CAPACITY,guard_words=16,marks_per_wave=8,timer='wall_clock64',store_completion_sampled=False)
   (root/'arrays.bin.gz.stages.jsonl').write_text(json.dumps(meta)+'\n')
   (root/'arrays.bin.gz.stages.bin').write_bytes(sample_file())
   (root/'arrays.bin.gz.clock.jsonl').write_text('\n'.join(json.dumps(x)for x in clocks.clock_records())+'\n')
   pairs=[dict(timing_round=i,warmup=i<2,first=i%2,calls=3,native_ms=100,candidate_ms=100)for i in range(8)]
   with patch.object(review.original,'check',return_value=dict(passed=True,timing=dict(pairs=pairs,latency_delta_pct=0)))as call:
    result=review.check(root,want);self.assertTrue(result['stage_intervals_qualified'])
    self.assertFalse(result['performance_assessed']);call.assert_called_once_with(root,want,schema=review.SCHEMA)
   with self.assertRaises(AssertionError):review.identity_check([dict(meta,marks_per_wave=4)])
   with self.assertRaises(AssertionError):review.identity_check([dict(meta,wall_clock_khz=True)])

 def test_original_numerical_and_clock_oracles_literal(self):
  before=subprocess.check_output(['git','show','c8b751a93:tools/qualification/review-ssm-wave16.py'],cwd=HERE.parents[1],text=True)
  now=(HERE/'review-ssm-wave16.py').read_text()
  funcs=lambda s:{n.name:ast.dump(n,include_attributes=False)for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)}
  a,b=funcs(before),funcs(now)
  for name in set(a)-{'check','log_check'}:self.assertEqual(a[name],b[name],name)
  marker=" witness=[json.loads(x)for x in(root/'arrays.bin.gz.witness.jsonl').read_text().splitlines()]"
  self.assertEqual(before[before.index(marker):],now[now.index(marker):])
  old=subprocess.check_output(['git','show','c8b751a93:tools/qualification/review-ssm-stages.py'],cwd=HERE.parents[1],text=True)
  self.assertEqual(old,(HERE/'review-ssm-stages.py').read_text())

if __name__=='__main__':unittest.main()
