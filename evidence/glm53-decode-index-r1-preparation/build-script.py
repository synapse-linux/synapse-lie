# SPDX-License-Identifier: MIT
import datetime,hashlib,json,os,subprocess,sys
from pathlib import Path
r=Path.cwd();d=r/'evidence/glm53-decode-index-r1-preparation';d.mkdir()
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
ref=r/'run/glm53-decode-index-r1/reference';ref.mkdir(parents=True)
bench=r/'.deps/glm53-mmq-candidate/synapse-lie-bench'
assert H(bench)=='7f72b1bf0cc8e400097df5ab795af3713167f65bb339f390b259b9b2a75f28da'
copy=subprocess.run(['cp','--reflink=auto','--preserve=mode,timestamps',str(bench),str(ref/'synapse-lie-bench')],capture_output=True)
assert copy.returncode==0 and H(ref/'synapse-lie-bench')==H(bench)
artifacts=['synapse-lie-bench','test_glm53_dsa_gpu','liblie_glm53_gpu.a','liblie_glm53_qwen_quant.a','liblie_glm53_qwen_mmq.a','test_glm53_numeric_gpu','test_glm53_kda_gpu','synapse-lie-glm53']
old={f:H(r/'.deps/glm53-mmq-candidate'/f) for f in artifacts}
(d/'artifacts-before.json').write_text(json.dumps(old,indent=2)+'\n')
(d/'discovery-failures.json').write_text(json.dumps([
{'actual_exit_code':2,'stage':'read-only lookup cmake/Glm53.cmake','error':'missing path; resolved to cmake/glm53/CMakeLists.txt with rg --files'},
{'actual_exit_code':2,'stage':'read-only lookup src/models/glm53/CMakeLists.txt','error':'missing path; resolved to cmake/glm53/CMakeLists.txt with rg --files'}],indent=2)+'\n')
commands=[]
jobs=[
('release-build',['cmake','--build','.deps/glm53-mmq-candidate','--parallel','2','--target','test_glm53_batch_graph','test_glm53_session_lifetime','test_glm53_dsa_gpu','synapse-lie-bench']),
('release-ctest',['ctest','--test-dir','.deps/glm53-mmq-candidate','--output-on-failure','-R','^glm53_(batch_graph|session_lifetime)$']),
('sanitized-build',['cmake','--build','.deps/glm53-mmq-host-sanitized','--parallel','2','--target','test_glm53_batch_graph','test_glm53_session_lifetime'])]
for tag,cmd in jobs:
 started=datetime.datetime.now(datetime.timezone.utc).isoformat()
 with (d/(tag+'.stdout')).open('xb') as out,(d/(tag+'.stderr')).open('xb') as err:
  p=subprocess.run(cmd,cwd=r,stdout=out,stderr=err)
 commands.append(dict(stage=tag,command=cmd,exit_code=p.returncode,started=started,finished=datetime.datetime.now(datetime.timezone.utc).isoformat()))
 (d/'build-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 print(tag,p.returncode,flush=True)
 if p.returncode:sys.exit(p.returncode)
after={f:H(r/'.deps/glm53-mmq-candidate'/f) for f in artifacts}
(d/'artifacts-after.json').write_text(json.dumps(after,indent=2)+'\n')
for f in ['liblie_glm53_qwen_quant.a','liblie_glm53_qwen_mmq.a','test_glm53_numeric_gpu','test_glm53_kda_gpu','synapse-lie-glm53']:assert old[f]==after[f],f
print(json.dumps({'candidate_bench_sha256':after['synapse-lie-bench'],'fixture_sha256':after['test_glm53_dsa_gpu'],'selected_quant_MMQ_archives_unchanged':True,'no_old_control_rebuilt_or_rerun':True}))

