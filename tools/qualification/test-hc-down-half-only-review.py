#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Rejecting CPU-only oracle tests, including a complete typed archive."""
import copy,gzip,hashlib,importlib.util,json,struct,tempfile
from pathlib import Path
spec=importlib.util.spec_from_file_location('hc_review',Path(__file__).with_name('review-hc-down-chain.py'))
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
ROWS=[96,97,127,128,1023,1024,2047,2048,2049,96,96,96,2048,2048,2048]


def logs_fixture():
 logs=[dict(case=i,rows=n,graph=i>=12,exact_bits=True,guards=True,inputs_unchanged=True) for i,n in enumerate(ROWS)]
 logs+=[dict(dispatch_graph=True,parent_kernels=1,candidate_kernels=1,distinct_projection_functions=2)]
 for label,size,mode in [('changed',2,None),('timing-0',3,0),('timing-1',3,1)]:
  for bank in range(size):
   base=0x100000000 if mode is None else 0x200000000+bank*0x100000000
   arm=bank if mode is None else mode
   b=dict(graph_bank=label,bank=bank,rows=2048,weights=base,input=base+0x10000000,
     activated=base+(0x40000000 if arm else 0x20000000),half=base+(0x50000000 if arm else 0x30000000),
     weight_bytes=r.M*r.K*2,input_bytes=2048*r.K*2,activated_bytes=2048*r.M*4,half_bytes=2048*r.M*2)
   logs.append(b)
   logs.append(dict(graph_node=label,bank=bank,arm=arm,symbol=r.HALF_NAMES[arm],grid=[5,64,1],block=[256,1,1],dynamic_lds=0,
     arguments=[b['weights'],b['input'],b['activated'],320,10240,2048,10240,10240,b['half'],1048576000]))
  logs += [dict(graph_edge=label,**{'from':i,'to':i+1}) for i in range(size-1)]
 logs += [dict(timing_round=i,warmup=i<2,first=i%2,calls=48,parent_ms=4.,fused_ms=3.9) for i in range(14)]
 logs += [dict(complete=True,cases=15,records=60,graph_replays=3,refusals=18,timed_complete_arrays=168,closed=True,archive_closed=True,performance_assessed=True)]
 return logs


def arrays(n,value=0.):
 a=r.CANARY*r.G+struct.pack("<f",value)*(n*r.M)+r.CANARY*(r.COUNT-r.G-n*r.M)
 h=b'\x55\x7e'*r.G+struct.pack("<e",value)*(n*r.M)+b'\x55\x7e'*(r.COUNT-r.G-n*r.M)
 return a,r.CANARY*r.COUNT,h,h


def run():
 rejected=[]
 def reject(label,fn):
  try:fn()
  except (AssertionError,KeyError,ValueError,TypeError,OSError,EOFError):rejected.append(label)
  else:raise AssertionError('Accepted defect: '+label)
 logs=logs_fixture();r.half_graph_check(logs)
 r.log_check([v for v in logs if not any(k in v for k in ('graph_bank','graph_node','graph_edge'))],1)
 for i,v in enumerate(logs):
  if 'graph_node' in v:
   for j in range(10):
    bad=copy.deepcopy(logs);bad[i]['arguments'][j]^=1
    reject(f'node{i}/arg{j}',lambda:r.half_graph_check(bad))
   for key,val in [('symbol','wrong'),('arm',2),('grid',[5,63,1]),('block',[128,1,1]),('dynamic_lds',4),('bank',9)]:
    bad=copy.deepcopy(logs);bad[i][key]=val
    reject(f'node{i}/{key}',lambda:r.half_graph_check(bad))
  if 'graph_edge' in v:
   bad=copy.deepcopy(logs);bad[i]['to']=bad[i]['from']
   reject(f'edge{i}',lambda:r.half_graph_check(bad))
  if 'graph_bank' in v:
   for key in ['rows','weight_bytes','input_bytes','activated_bytes','half_bytes','weights','input','activated','half']:
    bad=copy.deepcopy(logs);bad[i][key]+=1
    reject(f'bank{i}/{key}',lambda:r.half_graph_check(bad))
 for key in ['graph_node','graph_bank','graph_edge']:
  i=next(i for i,v in enumerate(logs) if key in v)
  reject('missing '+key,lambda:r.half_graph_check(logs[:i]+logs[i+1:]))
 a,b,h,hb=arrays(96);r.half_only_arrays(a,b,h,hb,96)
 for i in [0,r.G,r.G+96*r.M-1,r.COUNT-1]:
  bad=bytearray(b);bad[i*4]^=1
  reject(f'candidate F32 write {i}',lambda:r.half_only_arrays(a,bad,h,hb,96))
 badh=bytearray(h);badh[r.G*2]^=1
 reject('half candidate mismatch',lambda:r.half_only_arrays(a,b,h,badh,96))
 reject('matching wrong half rounding',lambda:r.half_only_arrays(a,b,badh,badh,96))
 reject('parent unwritten',lambda:r.half_only_arrays(b,b,h,hb,96))
 for value in [float('nan'),float('inf')]:
  bad=bytearray(a);struct.pack_into('<f',bad,r.G*4,value)
  reject('nonfinite parent '+str(value),lambda:r.half_only_arrays(bad,b,h,hb,96))
 w=b'\x00\x3c'*(r.M*r.K+2*r.G);x=b'\x00\x3c'*(96*r.K+2*r.G)
 reject('matching wrong output FP64',lambda:r.witness(w,x,a,96))
 # Complete zero-operand protocol, including all 60 records; this is a CPU
 # reader test and makes no GPU/numerical implementation or timing claim.
 with tempfile.TemporaryDirectory(prefix='lie-hc-half-reader-',dir=Path(__file__).resolve().parents[2]/'build') as tmp:
  root=Path(tmp);p=dict(schema='synapse-lie.hc-down-half-only-component.v1',cases=['fixture'],performance_assessed=True,array_encoding='hc-half-only-typed-v1')
  plan=json.dumps(p).encode();(root/'plan.json').write_bytes(plan)
  (root/'fixture-exit.json').write_text('{"actual_exit_code":0}')
  (root/'fixture.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in logs))
  with gzip.open(root/'arrays.bin.gz','wb',compresslevel=1) as f:
   f.write(b'LIEHCH01')
   for ident in range(60):
    kind=0 if ident<15 else (1 if ident<18 else 2)
    n=ROWS[ident] if kind==0 else 2048
    ref=0 if kind==0 else (ident-15 if kind==1 else 15+(ident-18)%3)
    nw=0 if kind==2 else r.M*r.K+2*r.G;nx=0 if kind==2 else n*r.K+2*r.G
    f.write(struct.pack('<8Q',ident,n,kind,ref,nw,nx,r.COUNT,2))
    value=0.
    if ident in (12,13,14):
     ww=1.;xx=2.**(ident-14);value=2560.*xx
    elif ident>=15:
     bank=ident-15 if kind==1 else (ident-18)%3
     ww=2.**bank;xx=1.;value=2560.*ww
    else:ww=xx=0.
    if kind!=2:f.write(struct.pack('<e',ww)*nw);f.write(struct.pack('<e',xx)*nx)
    for v in arrays(n,value):f.write(v)
  result=r.check_half_only(root,hashlib.sha256(plan).hexdigest())
  assert result['complete_records']==60 and result['fp64_witnesses']==216
  assert result['timed_complete_arrays']==168
  with open(root/'arrays.bin.gz','ab') as f:f.write(b'not-gzip')
  reject('trailing archive bytes',lambda:r.check_half_only(root,hashlib.sha256(plan).hexdigest()))
 return dict(passed=True,GPU_used=False,CPU_reader_only=True,complete_records=60,negative_controls=len(rejected),graph=r.half_graph_check(logs))


if __name__=='__main__':print(json.dumps(run()))
