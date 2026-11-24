# SPDX-License-Identifier: MIT
"""Execute unchanged postprocessing code in an empty CPU-only replica; never read live samples."""
import hashlib,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
assert all(os.environ.get(k)=='-1'for k in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
checks=[]
with tempfile.TemporaryDirectory(prefix='lie-publication-guards-')as directory:
 root=Path(directory);case=root/'evidence/campaign/case';case.mkdir(parents=True)
 helper=root/'tools/qualification';helper.mkdir(parents=True);shutil.copyfile(R/'tools/qualification/model_walk_rates.py',helper/'model_walk_rates.py')
 for name in ['window-plan.json','window-plan.sha256']:shutil.copyfile(H/name,case/name)
 programs={'collect-normal.py':'keeper has not terminated','replay-normal.py':'verification.json','analyze-result.py':'actual-window-driver-result.json','publish-result.py':'verification.json','per-call-attribution.py':'analysis.json'}
 for name in programs:shutil.copyfile(H/name,case/name)
 before={str(x.relative_to(root))for x in root.rglob('*')if x.is_file()}
 for name,want in programs.items():
  p=subprocess.run([sys.executable,'-B',str(case/name)],capture_output=True,text=True,timeout=10)
  assert p.returncode==1 and want in p.stderr,(name,p.returncode,p.stderr)
  checks.append(dict(program=name,actual_exit_code=p.returncode,expected_refusal=want))
 after={str(x.relative_to(root))for x in root.rglob('*')if x.is_file()};assert after==before,after-before
result=dict(passed=True,CPU_only=True,GPU_used=False,new_model_requests=0,active_model_outputs_read=False,actual_premature_publication_refusals=checks,no_partial_report_or_collection_written=True,source_sha256={name:hashlib.sha256((H/name).read_bytes()).hexdigest()for name in programs})
(H/'publication-guard-checks.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
