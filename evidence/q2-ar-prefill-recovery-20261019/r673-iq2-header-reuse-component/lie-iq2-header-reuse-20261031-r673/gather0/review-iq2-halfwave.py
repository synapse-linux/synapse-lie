#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independent complete-array/reference and original-IQ2 FP64 CPU reviewer."""
import array,gzip,hashlib,json,math,struct,sys
from pathlib import Path
M,K,G,POISON=640,2560,16,0x7fc1aa55
SLOTS=[1,48,96,192,384,197]+[20480]*9+[15476]*9+[67]*4+[96,46]
PATTERNS=list(range(6))+[6]*9+[7]*9+[8]*4+[9,10]
REFS={**{i:6 for i in range(7,15)},**{i:15 for i in range(16,24)}}
assert len(SLOTS)==len(PATTERNS)==30

def f32(x):return struct.unpack('<f',struct.pack('<f',x))[0]
def h16(x):return struct.unpack('<e',struct.pack('<H',x))[0]
def round16(x):return struct.unpack('<e',struct.pack('<e',x))[0]
def result32(bits):
 assert isinstance(bits,int) and 0<=bits<=0xffffffff and bits&0x7f800000!=0x7f800000,'Invalid F32 result'
 return struct.unpack('<f',struct.pack('<I',bits))[0]

def chunk_check(a,b,offset,slots,count,start,zero=False):
 assert len(a)==len(b)==min(16384,count*4-offset),'Short complete array'
 assert a==b,'Full output mismatch'
 guard=struct.pack('<I',POISON)
 for low,high in [(0,start*4),((start+slots*M)*4,count*4)]:
  lo=max(low,offset);hi=min(high,offset+len(a))
  if hi>lo:assert a[lo-offset:hi-offset]==guard*((hi-lo)//4),'Inactive or guard write'
 lo=max(start*4,offset)-offset;hi=min((start+slots*M)*4,offset+len(a))-offset
 if hi<=lo:return 0
 vals=array.array('I');vals.frombytes(a[lo:hi])
 if sys.byteorder!='little':vals.byteswap()
 assert all(x!=POISON and x&0x7f800000!=0x7f800000 for x in vals),'Unwritten/nonfinite active output'
 if zero:assert all(x&0x7fffffff==0 for x in vals),'Nonzero zero-input output'
 return max(x&0x7fffffff for x in vals)

def decode(weights,k,grid):
 block=k//256;local=k%256;group=local//32;slice_=(local%32)//8;j=local%8
 d=struct.unpack_from('<e',weights,block*66)[0]
 indices,packed=struct.unpack_from('<2I',weights,block*66+2+group*8)
 code=(indices>>(8*slice_))&255;seven=(packed>>(7*slice_))&127
 signs=seven|((seven.bit_count()&1)<<7)
 magnitude=(grid[code]>>(8*j))&255
 if signs&(1<<j):magnitude=-magnitude
 scale=round16(f32(f32(d*(2*(packed>>28)+1))*.125))
 v=round16(magnitude*scale)
 assert math.isfinite(v),'Invalid reconstructed weight'
 return v

def witness_check(w,grid):
 gw,uw=bytes(w['gate_weights']),bytes(w['up_weights']);inp=w['input_bits']
 assert len(gw)==len(uw)==660 and len(inp)==K
 assert all(isinstance(x,int)and 0<=x<=65535 and math.isfinite(h16(x))for x in inp)
 gt=[decode(gw,k,grid)*h16(x)for k,x in enumerate(inp)]
 ut=[decode(uw,k,grid)*h16(x)for k,x in enumerate(inp)]
 gd,ud=math.fsum(gt),math.fsum(ut);expected=(gd*ud)/(1+math.exp(-gd));actual=result32(w['output_bits'])
 bound=1e-5*(math.fsum(abs(x)for x in gt)*max(1,abs(ud))+math.fsum(abs(x)for x in ut)*max(1,abs(gd)))+1e-7
 assert abs(actual-expected)<=bound,'Independent encoded IQ2 FP64 witness'
 return actual-expected,expected

def timing_check(rows):
 assert len(rows)==16,'Timing count'
 result={}
 for pattern,first_case in [(6,7),(7,16)]:
  values=[x for x in rows if x['pattern']==pattern];assert len(values)==8
  for i,x in enumerate(values):
   assert x['sample']==i and x['warmup']==(i<2) and x['order']==('BA'if i&1 else'AB')
   assert x['case']==first_case+i and x['repeats']==64 and x['conditioning_calls']==2 and x['route']=='eager_stream_sync_wall_conditioned2'
   assert all(math.isfinite(x[k])and x[k]>0 for k in ['native_ms','candidate_ms'])
  a=sum(x['native_ms']for x in values[2:])/6;b=sum(x['candidate_ms']for x in values[2:])/6
  result[str(pattern)]={'native_ms':a,'candidate_ms':b,'latency_delta_pct':100*(b/a-1),'favorable_pairs':sum(x['candidate_ms']<x['native_ms']for x in values[2:]),'samples':values}
 return result

def width_distribution_records(logs,bn):
 assert bn in (64,128)
 distributions=[x for x in logs if 'distribution'in x]
 if bn==64:
  expected=[[40]*512,[[0,1,15,33,49,57,57][e%7]for e in range(512)]]
 else:
  expected=[[80]*256+[0]*256,[65]*64+[97]*64+[113]*41+[475]+[0]*342]
 assert distributions==[dict(distribution=6+i,tile_rows=bn,counts=c)for i,c in enumerate(expected)],'Wrong timed IQ2 counts'
 assert [sum(c)for c in expected]==[20480,15476]
 assert all(c<=64 if bn==64 else ((c+63)//64)%2==0 for counts in expected for c in counts)

def live_epilogue_records(logs,binding):
 assert set(binding)=={'tile_rows','native_symbol','candidate_symbol'}
 bn=binding['tile_rows'];assert bn in (64,128)
 assert all(isinstance(binding[k],str)and binding[k].startswith('_Z')for k in ('native_symbol','candidate_symbol'))
 assert binding['native_symbol']!=binding['candidate_symbol']
 records=[x for x in logs if x.get('binding')=='iq2-live-epilogue-graph-v1']
 assert records==[dict(binding='iq2-live-epilogue-graph-v1',tile_rows=bn,
  native=binding['native_symbol'],candidate=binding['candidate_symbol'],grid=[10,3,1],threads=256)],'Wrong IQ2 graph function/geometry'
 width_distribution_records(logs,bn)
 return dict(tile_rows=bn,graph_functions_and_grid_exact=True,timed_counts_and_mixed_width_domain_exact=True)

def paired_wave_records(logs, binding):
    assert set(binding) == {'tile_rows', 'native_symbol', 'candidate_symbol'}
    bn = binding['tile_rows']
    assert bn in (64, 128)
    assert all(isinstance(binding[key], str) and binding[key].startswith('_Z')
               for key in ('native_symbol', 'candidate_symbol'))
    assert binding['native_symbol'] != binding['candidate_symbol']
    records = [row for row in logs if row.get('binding') == 'iq2-paired-wave-graph-v1']
    expected = dict(binding='iq2-paired-wave-graph-v1', tile_rows=bn,
                    native=binding['native_symbol'], candidate=binding['candidate_symbol'],
                    grid=[10, 3, 1], native_threads=256, candidate_threads=128)
    assert records == [expected], 'Wrong IQ2 paired-wave function or workgroup'
    width_distribution_records(logs, bn)
    return dict(tile_rows=bn, graph_functions_and_grid_exact=True,
                native_threads=256, candidate_threads=128,
                timed_counts_and_mixed_width_domain_exact=True)

def check(root,expected_sha,*,schema="synapse-lie.iq2-halfwave.v1",live_epilogue=False,paired_wave=False):
 assert not(live_epilogue and paired_wave),'Ambiguous IQ2 hypothesis'
 raw=(root/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==expected_sha;p=json.loads(raw)
 assert p['schema']==schema and p['cases']==['fixture']
 assert p['array_encoding']=='iq2-f32-interleaved-ref-v1' and p['performance_assessed']
 grid_bytes=(root/'oracle-grid.json').read_bytes();assert hashlib.sha256(grid_bytes).hexdigest()==p['staged_sha256']['oracle-grid.json'];grid=json.loads(grid_bytes)
 assert len(grid)==256 and all(isinstance(x,int)and 0<=x<1<<64 and all((x>>(8*j))&255 in [8,25,43]for j in range(8))for x in grid)
 assert json.loads((root/'fixture-exit.json').read_text())['actual_exit_code']==0
 logs=[json.loads(x)for x in(root/'fixture.jsonl').read_text().splitlines()]
 assert len(logs)==(53 if live_epilogue or paired_wave else 50) and logs[-1]==dict(complete=True,cases=30,graph_replays=3,refusals=110,closed=True,archive_closed=True,performance_assessed=True)
 if live_epilogue:
  binding=live_epilogue_records(logs,p['iq2_live_epilogue'])
  assert schema=='synapse-lie.iq2-live-epilogue%d.v1'%binding['tile_rows']
 if paired_wave:
  binding=paired_wave_records(logs,p['iq2_paired_wave'])
  assert schema=='synapse-lie.iq2-paired-wave%d.v1'%binding['tile_rows']
 cases=[x for x in logs if 'case'in x and not x.get('timing')and not x.get('descriptor')];assert len(cases)==30
 for i,x in enumerate(cases):
  assert (x['case'],x['slots'],x['offset'],x['pattern'],x['values'])==(i,SLOTS[i],18 if i==28 else 16,PATTERNS[i],(SLOTS[i]+13)*M+2*G+2)
  assert x['archive_reference']==REFS.get(i,-1) and x['graph']==(25<=i<=27)
  assert x['exact_bits'] and x['required_stores'] and x['guards'] and x['fp64_samples']==32
  assert all(math.isfinite(x[k])and 0<=x[k]<=.002 for k in ['fp64_relative_rms','fp64_relative_peak'])
 descriptors=[x for x in logs if x.get('descriptor')]
 assert descriptors==[dict(descriptor=True,pattern=8,case=24,bounds=[0,1,18,67],tiles=[0,1,2]),dict(descriptor=True,pattern=9,case=28,bounds=[0,47,96],tiles=[0,1]),dict(descriptor=True,pattern=10,case=29,bounds=[0,15,46],tiles=[0,1])]
 witness=[json.loads(x)for x in(root/'arrays.bin.gz.witness.jsonl').read_text().splitlines()];assert len(witness)==960
 by_case={i:[]for i in range(30)};errors={i:[]for i in range(30)}
 for i,w in enumerate(witness):
  case,sample=i//32,i%32;assert (w['case'],w['slot'],w['row'],w['offset'])==(case,(sample*9973)%SLOTS[case],(sample*67+13)%M,18 if case==28 else 16)
  errors[case].append(witness_check(w,grid));by_case[case].append(w)
 arrays=[];full_bytes=logical_bytes=0
 with gzip.open(root/'arrays.bin.gz','rb')as f:
  for i,slots in enumerate(SLOTS):
   count=cases[i]['values'];start=cases[i]['offset'];header=f.read(32);assert len(header)==32
   trial,n,offset,values=struct.unpack('<4Q',header);assert (trial,n,offset)==(i,slots,start)
   if i in REFS:
    assert values==0;ref=f.read(8);assert len(ref)==8 and struct.unpack('<Q',ref)[0]==REFS[i]
    previous=arrays[REFS[i]];assert previous['slots']==slots and previous['offset']==start and previous['values']==count
    for w in by_case[i]:assert previous['witness_cells'][(w['slot'],w['row'])]==w['output_bits'],'Reference witness not bound to full retained array'
    entry={**previous,'case':i,'archive_reference':REFS[i]}
   else:
    assert values==count;ha=hashlib.sha256();hb=hashlib.sha256();peak_bits=0;cells={}
    for off in range(0,count*4,16384):
     size=min(16384,count*4-off);a=f.read(size);b=f.read(size);peak_bits=max(peak_bits,chunk_check(a,b,off,slots,count,start,zero=i==29))
     for w in by_case[i]:
      at=(start+w['slot']*M+w['row'])*4-off
      if 0<=at<len(a):
       bits=struct.unpack_from('<I',a,at)[0];assert bits==w['output_bits'],'Witness not bound to complete retained output';cells[(w['slot'],w['row'])]=bits
     ha.update(a);hb.update(b)
    full_bytes+=count*4;entry={'case':i,'slots':slots,'offset':start,'values':count,'sha256':ha.hexdigest(),'candidate_sha256':hb.hexdigest(),'peak':result32(peak_bits),'witness_cells':cells,'archive_reference':-1}
   err=math.fsum(x*x for x,_ in errors[i]);norm=math.fsum(x*x for _,x in errors[i]);rms=math.sqrt(err/max(norm,1e-30));rel=max(abs(x)for x,_ in errors[i])/max(entry['peak'],1e-30)
   assert rms<=.002 and rel<=.002,'Independent full-case FP64 error'
   assert math.isclose(rms,cases[i]['fp64_relative_rms'],rel_tol=2e-8,abs_tol=1e-12)and math.isclose(rel,cases[i]['fp64_relative_peak'],rel_tol=2e-8,abs_tol=1e-12),'Reported FP64 error differs'
   if i!=29:assert norm>1e-12,'Missing asymmetric nonzero witness'
   logical_bytes+=count*4;arrays.append(entry)
  assert f.read(1)==b'','Trailing archive bytes'
 # Timing is interpreted only after every complete numerical record passed.
 timing=timing_check([x for x in logs if x.get('timing')])
 for x in arrays:x.pop('witness_cells')
 result=dict(cases=30,full_array_pairs=30,unique_archived_full_pairs=14,explicit_exact_full_array_references=16,fp64_witnesses=960,graph_replays=3,refusals=110,complete_compared_bytes_per_arm=logical_bytes,unique_archived_bytes_per_arm=full_bytes,arrays=arrays,timing=timing,guards=True,required_stores=True,complete_zero_input_checked=True,model_inference=False,quality_assessed=False)
 if live_epilogue:result['live_epilogue_binding']=binding
 if paired_wave:result['paired_wave_binding']=binding
 return result

if __name__=='__main__':
 root=Path(sys.argv[1]);expected=sys.argv[2];out=dict(passed=False,plan_sha256=expected,model_inference=False,quality_assessed=False,performance_assessed=True)
 try:out.update(check(root,expected),passed=True)
 except Exception as e:out['error']=repr(e)
 (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out));raise SystemExit(0 if out['passed']else 1)
