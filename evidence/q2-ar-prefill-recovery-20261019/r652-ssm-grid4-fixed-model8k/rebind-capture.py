# SPDX-License-Identifier: MIT
"""Retain the exact normal two-role post-measurement wrapper for SSM."""
import hashlib,json,os,subprocess
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
assert all(os.environ.get(k)=='-1' for k in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
b=read(H/'build-receipt.json');(H/'build-receipt-before-capture-scope.json').write_bytes((H/'build-receipt.json').read_bytes())
a=b['link_commands']['captured']['argv']
source=str(R/'build/q2-indexer-carry-normal-r406/indexer-carry-normal-main.o')
a[1]=source
for label,argv in [('link-captured-two-role',a),('masked-captured-two-role',[str(R/b['binaries']['captured']['path']),'--suite','core','--build-info'])]:
    with (H/(label+'.log')).open('xb') as f:
        code=subprocess.run(argv,cwd=b['link_commands']['captured']['cwd'],stdout=f,stderr=subprocess.STDOUT,timeout=120).returncode
    b['commands'].append(dict(label=label,argv=argv,actual_exit_code=code));assert code==0
binary=R/b['binaries']['captured']['path']
with binary.open('rb') as f:assert hashlib.sha256(ELFFile(f).get_section_by_name('.hip_fatbin').data()).hexdigest()==b['shared_fatbin_sha256']
with binary.open('rb') as f:b['binaries']['captured']['sha256']=hashlib.file_digest(f,'sha256').hexdigest()
b['masked_preflight_identities']['captured']=(H/'masked-captured-two-role.log').read_text()
b['post_measurement_capture_scope']='native_and_candidate;both roles bind the one complete combined SSM/HC module'
(H/'build-receipt.json').write_text(json.dumps(b,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_work=False,captured=b['binaries']['captured'])))
