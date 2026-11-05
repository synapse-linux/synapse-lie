# SPDX-License-Identifier: MIT
"""Execute legacy and extended reader refusals with existing NumPy only."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];rows=[]
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
for stem,flags in [('legacy',[]),('tagged',['--wave-staging','--candidate-stem','WmmaQkTaggedAttentionKernel'])]:
 argv=[sys.executable,'-B',str(R/'tools/qualification/test-attention-query-group-review.py'),*flags]
 with(H/(stem+'-reader.stdout')).open('xb')as out,(H/(stem+'-reader.stderr')).open('xb')as err:
  child=subprocess.run(argv,stdout=out,stderr=err,timeout=120)
 rows.append(dict(argv=argv,actual_exit_code=child.returncode));(H/'reader-commands.json').write_text(json.dumps(rows,indent=2)+'\n')
 assert child.returncode==0,stem
 print((H/(stem+'-reader.stdout')).read_text(),end='')
result=dict(passed=True,GPU_used=False,legacy_and_tagged_checked=True,
 shared_reader_sha256=hashlib.sha256((R/'tools/qualification/review-attention-query-group.py').read_bytes()).hexdigest(),
 extended_log_controls_already_passed=True,performance_assessed=False)
(H/'reader-verification.json').write_text(json.dumps(result,indent=2)+'\n')
