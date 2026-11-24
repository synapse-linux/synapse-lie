# SPDX-License-Identifier: MIT
"""Execute the actual preflight block; reject the real missing-third-file bug."""
import ast,hashlib,importlib.util,json,os,shutil,subprocess,tempfile,textwrap
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
assert all(os.environ.get(k)=='-1'for k in['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
p=json.loads((H/'method-draft.json').read_text())
spec=importlib.util.spec_from_file_location('actual_keeper',H/'window-runner.py')
keeper=importlib.util.module_from_spec(spec);spec.loader.exec_module(keeper)
def block(path):
 text=path.read_text();start=text.index('        masked = os.environ.copy()');end=text.index('        precheck(p, before)',start)
 code='def actual_block(root,p):\n'+textwrap.indent(textwrap.dedent(text[start:end]),'    ')+'    return preflights\n'
 namespace=dict(os=os,subprocess=subprocess,kfd=lambda:[],validate_preflight=keeper.validate_preflight,json=json)
 exec(compile(code,str(path),'exec'),namespace)
 return namespace['actual_block']
with tempfile.TemporaryDirectory(dir=H,prefix='CPU-preflight-')as tmp:
 root=Path(tmp)
 for name in sorted({s['binary']for s in p['component_specs']}):
  shutil.copy2(R/p['local_inputs'][name],root/name)
 actual=block(H/'window-runner.py')(root,p)
 assert actual==dict(fixture=0,fixture2=0)
 try:block(H.parent/'r687-output-origin-component/window-runner.py')(root,p)
 except FileNotFoundError as error:
  assert str(root/'fixture3')in str(error)
 else:raise AssertionError('Actual R687 preflight bug not reproduced')
out=dict(passed=True,CPU_only=True,GPU_used=False,actual_new_preflight_exits=actual,
 real_R687_missing_third_fixture_rejected=True,
 checker_sha256=hashlib.sha256((H/'window-runner.py').read_bytes()).hexdigest())
(H/'preflight-flow-checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
