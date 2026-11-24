# SPDX-License-Identifier: MIT
"""Exercise actual CPU child statuses; never starts SSH,HIP or a model."""
import hashlib,importlib.util,json,os,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parents[2]
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
s=importlib.util.spec_from_file_location('completion_under_test',H/'complete-window.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
results=[]
for statuses in [(7,0,0),(0,9,0),(0,0,11),(0,0,0)]:
    with tempfile.TemporaryDirectory(prefix='CPU-completion-',dir=H)as name:
        root=Path(name);m.H=root;m.ROOT=ROOT
        (root/'drive-window.py').write_bytes((H/'drive-window.py').read_bytes())
        p=dict(whole_seconds=1,local_driver_sha256=sha(root/'drive-window.py'))
        (root/'window-plan.json').write_text(json.dumps(p)+'\n')
        (root/'window-plan.sha256').write_text(sha(root/'window-plan.json')+'\n')
        for filename,code in zip(['launch-window.py','collect.py','publish-result.py'],statuses):
            (root/filename).write_text('from pathlib import Path\nPath(__file__).with_suffix(".called").write_text("CPU-only")\nraise SystemExit('+str(code)+')\n')
        code=m.main();expected=next((x for x in statuses if x),0)
        result=json.loads((root/'completion-result.json').read_text())
        assert code==result['actual_exit_code']==expected and result['passed']is (expected==0)
        count=next((i+1 for i,x in enumerate(statuses)if x),3)
        assert len(result['stages'])==count
        assert len(list(root.glob('*.called')))==count
        results.append(dict(statuses=statuses,actual_exit_code=code,actual_stages=count,passed=True))
out=dict(passed=True,CPU_only=True,GPU_used=False,actual_child_status_cases=results,
    no_retry_verified=True,early_failure_stops_later_stages=True,
    source_sha256={n:sha(H/n)for n in ['complete-window.py','publish-result.py','test-completion.py']})
(H/'completion-checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
