# SPDX-License-Identifier: MIT
# Retained executed evidence command; frozen destinations intentionally refuse overwrite.
import datetime,hashlib,importlib.util,io,json,os
from pathlib import Path
r=Path.cwd();d=r/'evidence/glm53-qwen-dense-model-155-r1-preparation'
p=json.loads((r/'config/glm53-qwen-dense-model-155-r1-plan.json').read_text())
name=next(iter(p['models']));expected=p['models'][name]
header=json.loads((r/'config/glm53-test-targets.json').read_text())['functional']['catalog']
st=os.stat(name);assert {k:getattr(st,k) for k in expected}==expected
fd=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NOATIME)
try:raw=os.pread(fd,header['bytes_read'],0)
finally:os.close(fd)
assert len(raw)==header['bytes_read'] and hashlib.sha256(raw).hexdigest()==header['sha256']
spec=importlib.util.spec_from_file_location('glm_header',r/'tools/glm53-inspect-header.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
reader=m.Reader(io.BytesIO(raw))
assert reader.take(4)==b'GGUF' and reader.scalar('I')==3
nt,nm=reader.scalar('Q'),reader.scalar('Q');vocab=types=None
for i in range(nm):
 key,kind=reader.string(),reader.scalar('I')
 if key in ('tokenizer.ggml.tokens','tokenizer.ggml.token_type'):
  assert kind==9
  element,count=reader.scalar('I'),reader.scalar('Q')
  assert count==154880
  value=[reader.value(element) for j in range(count)]
  if key.endswith('.tokens'):vocab=value
  else:types=value
 else:reader.value(kind,keep=False)
assert vocab is not None and types is not None
kept=list(range(33,127))+list(range(161,173))+list(range(174,256))
missing=[b for b in range(256) if b not in kept]
inverse=dict(zip([chr(b) for b in kept]+[chr(256+i) for i in range(len(missing))],kept+missing))
def decode(ids):
 return b''.join(vocab[i].encode() if types[i] in (3,4) else bytes(inverse[c] for c in vocab[i]) for i in ids)
def job(directory):
 return next(j for line in (r/directory/'bench.jsonl').read_text().splitlines() if (j:=json.loads(line)).get('event')=='job')
new=job('evidence/glm53-qwen-dense-model-155-r1')
old=job('evidence/glm53-qwen-routed-model-155-r1')
a,b=decode(new['output_ids']),decode(old['output_ids'])
assert len(a)==new['output_bytes'] and len(b)==old['output_bytes']
assert b==(r/'evidence/glm53-qwen-routed-model-155-r1-preparation/candidate-output.txt').read_bytes()
for fn,data in [('candidate-output.txt',a),('retained-compact-output.txt',b)]:
 with (d/fn).open('xb') as out:out.write(data)
st=os.stat(name);assert {k:getattr(st,k) for k in expected}==expected
result={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'actual_exit_code':0,
 'method':'Existing bounded GGUF header reader and byte-vocabulary inverse; saved control bytes cross-check',
 'model_metadata_bytes_read':len(raw),'model_metadata_sha256':header['sha256'],'model_payload_access':False,
 'model_stats_unchanged':True,'GPU_access':False,'old_model_rerun':False,
 'candidate_output_bytes':len(a),'retained_output_bytes':len(b),'both_utf8':True,
 'candidate_output_sha256':hashlib.sha256(a).hexdigest(),'retained_output_sha256':hashlib.sha256(b).hexdigest(),
 'independent_quality_qualified':False,'limitations':['One truncated continuation is not quality equivalence.','Candidate and compact control first differ at token18; text coherence is not quality acceptance.']}
a.decode();b.decode()
with (d/'output-comparison.json').open('x') as out:json.dump(result,out,indent=2);out.write('\n')
print(json.dumps(result));print(a.decode())
