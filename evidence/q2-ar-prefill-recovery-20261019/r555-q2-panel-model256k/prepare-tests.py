# SPDX-License-Identifier: MIT
"""Reuse the complete retained frontier/exit/archive method tests with panel oracles."""
import ast
from pathlib import Path
H=Path(__file__).resolve().parent;OLD=H.parent/'r520-indexer-reuse8-normal256k'
s=(OLD/'test-method.py').read_text().replace("OLD=E/'r518-indexer-reuse8-model256k'","OLD=E/'r520-indexer-reuse8-normal256k'")
s=s.replace("owned=set(a)-{'expected_specs','validate_scope'}","owned=set(a)-{'expected_specs','validate_scope','observe'}")
s=s.replace('assert len(owned)==24','assert len(owned)==23')
for line in ["assert functions(H/'profile-review.py')['totals']==functions(OLD/'profile-review.py')['totals']\n", "assert functions(H/'review.py')['storage_images']==functions(OLD/'review.py')['storage_images']\n"]:
 s=s.replace(line,'')
s=s.replace("p['staged_sha256']['qwen-control']!=p['staged_sha256']['qwen-candidate']","p['staged_sha256']['qwen-control']==p['staged_sha256']['qwen-candidate']")
s=s.replace("p['local_inputs']['qwen-control']!=p['local_inputs']['qwen-candidate']","p['local_inputs']['qwen-control']==p['local_inputs']['qwen-candidate']")
s=s.replace("p['same_binary']is False and p['same_executable_path']is False","p['same_binary']is True and p['same_executable_path']is True")
s=s.replace("assert p['normal_candidate_automatic'] and p['normal_indexer_override_absent']","assert p['selector']=='LIE_DIAG_Q2_WEIGHT_PANEL'")
s=s.replace("__setitem__('same_binary',True)","__setitem__('same_binary',False)")
node=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)and n.name=='trace_fixture')
lines=s.splitlines(keepends=True)
body='''def trace_fixture(depth,candidate):
 out=[]
 def add(name,shape):
  i=len(out)+1;out.append(dict(zip(fields,['1',str(i),name,str(i*10000),str(i*10000+1000),*[str(x)for x in shape]])))
 if candidate:
  for _ in range(48):add(p['kernel_names']['pack'],[256,1,1,2621440,1,1])
 for chunk in range(depth//2048):
  add('CPU::EmbedKernel(',[256,1,1,2048*256,1,1])
  add('CPU-only unchanged prefill',[256,1,1,256,1,1])
  for layer in range(48):add(p['kernel_names']['candidate'if candidate else'parent'],[256,1,1,5120,100+layer,1])
 add('CPU::EmbedKernel(',[256,1,1,256,1,1]);add('CPU-only ordinary AR',[256,1,1,256,1,1])
 return out
'''
lines[node.lineno-1:node.end_lineno]=[body];s=''.join(lines)
needle="  (r/(stem+'.log')).write_text('LIE_QWEN_ROW_STORAGE status=2 selected=0 reused=0 bytes=0 copy_ns=0 verify_ns=0 scratch_bytes=0 reader_status=0 close_status=0\\n')"
assert needle in s
s=s.replace(needle,"""  panel=dict(state='ready',slots=48,pack_calls=48,mirror_bytes=p['mirror_bytes'],preparation_time_valid=True,preparation_ns=1000000,future_session_bytes=1024,deferred_scratch_bytes=2048,reserve_bytes=4096,observed_available_bytes=p['mirror_bytes']+8192)if spec['candidate']else dict(state='native',reason='disabled')
  (r/(stem+'.log')).write_text('LIE_QWEN_ROW_STORAGE status=2 selected=0 reused=0 bytes=0 copy_ns=0 verify_ns=0 scratch_bytes=0 reader_status=0 close_status=0\\n'+'LIE_Q2_PANEL_MODEL '+json.dumps(panel)+'\\n')""")
start=s.index(' for index in [1]:\n');stop=s.index(" image=r/'3-candidate-warmup-images/loaded-candidate-storage.hsaco'",start)
block=''' for index in [1]:
  stem=str(index)+'-'+p['cases'][index];f=r/(stem+'-profile/CPU_fixture_kernel_trace.csv');raw=f.read_bytes();good=trace_fixture(262144,True)
  defects=[
   ('missing-one-pack',lambda q:q.pop(0)),
   ('pack-wrong-grid',lambda q:q[0].__setitem__('Grid_Size_X','256')),
   ('pack-wrong-block',lambda q:q[0].__setitem__('Workgroup_Size_X','128')),
   ('last-native-fallback',lambda q:next(x for x in reversed(q)if x['Kernel_Name']==p['kernel_names']['candidate']).__setitem__('Kernel_Name',p['kernel_names']['parent'])),
   ('wrong-consumer-grid',lambda q:next(x for x in q if x['Kernel_Name']==p['kernel_names']['candidate']).__setitem__('Grid_Size_X','256')),
   ('wrong-consumer-block',lambda q:next(x for x in q if x['Kernel_Name']==p['kernel_names']['candidate']).__setitem__('Workgroup_Size_X','128')),
   ('bad-span',lambda q:q[2].__setitem__('End_Timestamp',q[2]['Start_Timestamp'])),
   ('duplicate-dispatch',lambda q:q[2].__setitem__('Dispatch_Id',q[1]['Dispatch_Id'])),
   ('panel-in-decode',lambda q:q[-1].__setitem__('Kernel_Name',p['kernel_names']['candidate'])),
   ('repack-in-prefill',lambda q:next(x for x in reversed(q)if x['Kernel_Name']==p['kernel_names']['candidate']).__setitem__('Kernel_Name',p['kernel_names']['pack']))]
  for label,edit in defects:
   q=copy.deepcopy(good);edit(q)
   with f.open('w')as stream:wr=csv.DictWriter(stream,fieldnames=fields);wr.writeheader();wr.writerows(q)
   reject(stem+' '+label,lambda:m.profile_check(r,index,p))
  f.write_bytes(raw)
  log=r/(stem+'.log');original=log.read_bytes()
  for label,edit in [
    ('fallback-instead-of-ready',lambda q:q.__setitem__('state','native')),
    ('only47packs',lambda q:q.__setitem__('pack_calls',47)),
    ('missing-layer',lambda q:q.__setitem__('slots',47)),
    ('unbudgeted-byte',lambda q:q.__setitem__('mirror_bytes',p['mirror_bytes']-1)),
    ('invalid-preparation-time',lambda q:q.__setitem__('preparation_time_valid',False)),
    ('memory-overcommit',lambda q:q.__setitem__('observed_available_bytes',1))]:
   lines=original.decode().splitlines();rec=json.loads(lines[1].removeprefix('LIE_Q2_PANEL_MODEL '));edit(rec)
   log.write_text(lines[0]+'\\nLIE_Q2_PANEL_MODEL '+json.dumps(rec)+'\\n');reject(label,lambda:m.storage_images(r,index,p))
  log.write_bytes(original)
  log.write_bytes(original+original);reject('repeated-model-preparation',lambda:m.storage_images(r,index,p));log.write_bytes(original)
'''
s=s[:start]+block+s[stop:]
s=s.replace("f=dummy/'qwen-control'","f=dummy/'qwen-candidate'")
s=s.replace('unchanged_owner_helpers=24','unchanged_owner_helpers=23')
s=s.replace('wrong_final_chunk_dispatch_refused=True','wrong_final_chunk_dispatch_refused=True,one_time_pack_and_model_memory_oracles_exercised=True')
compile(s,str(H/'test-method.py'),'exec');(H/'test-method.py').write_text(s)
print('Prepared complete synthetic frontier/array/archive/child-exit and model/pack rejection tests')
