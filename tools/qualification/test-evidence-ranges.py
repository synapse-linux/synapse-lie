# SPDX-License-Identifier: MIT
import ast,hashlib,importlib.util,json,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[1]
s=importlib.util.spec_from_file_location('range_transport',H/'evidence_ranges.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
with tempfile.TemporaryDirectory()as tmp:
 h=Path(tmp);a=b'a'*m.CHUNK;b=b'b'*m.CHUNK;c=b'last123';identity={'case':'CPU-only'};size=len(a)+len(b)+len(c)
 sink=m.Sink(h/'bulk.part',h/'state.json',identity,size);sink.accept(0,hashlib.sha256(a).digest(),a,{0,1,2});bad=0
 for offset,digest,data,allowed in [(1,hashlib.sha256(a).digest(),a,{0}), (m.CHUNK,b'0'*32,b,{1}), (m.CHUNK,hashlib.sha256(b).digest(),b[:-1],{1}), (m.CHUNK,hashlib.sha256(b).digest(),b,{2}), (0,hashlib.sha256(a).digest(),a,{0})]:
  try:sink.accept(offset,digest,data,allowed)
  except ValueError:bad+=1
  else:raise AssertionError('Bad range accepted')
 sink.close();sink=m.Sink(h/'bulk.part',h/'state.json',identity,size);assert len(sink.done)==1;sink.close()
 with(h/'bulk.part').open('r+b')as stream:stream.write(b'x')
 sink=m.Sink(h/'bulk.part',h/'state.json',identity,size);assert not sink.done and sink.invalidated==[0]
 sink.accept(0,hashlib.sha256(a).digest(),a,{0});sink.accept(m.CHUNK,hashlib.sha256(b).digest(),b,{1});sink.accept(2*m.CHUNK,hashlib.sha256(c).digest(),c,{2});sink.close()
 assert m.sha(h/'bulk.part')==hashlib.sha256(a+b+c).hexdigest()
 try:m.Sink(h/'bulk.part',h/'state.json',{'case':'wrong'},size)
 except ValueError:bad+=1
 else:raise AssertionError('Stale source accepted')
 (h/'symlink').symlink_to(h/'bulk.part')
 try:m.Sink(h/'symlink',h/'state2.json',identity,size)
 except ValueError:bad+=1
 else:raise AssertionError('Symlink accepted')
 ast.parse(m.remote_source(Path('/private/closed-case'),{'source_stat':{},'strong_sha256':'a'*64,'bytes':size},[0,1,2],30))
proof=dict(passed=True,GPU_used=False,rejected_ranges_states_and_symlinks=bad,verified_resume=True,corrupt_checkpoint_chunk_invalidated=True,full_data_exact=True,remote_source_parsed=True)
print(json.dumps(proof))
