# SPDX-License-Identifier: MIT
"""Own one frozen launcher,then collect/replay the same retired window only."""
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import sys

H=Path(__file__).resolve().parent;ROOT=H.parents[2]
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=json.loads((H/'window-plan.json').read_bytes())
    assert sha(H/'window-plan.json')==(H/'window-plan.sha256').read_text().strip()
    assert sha(H/'drive-window.py')==p['local_driver_sha256']
    s=importlib.util.spec_from_file_location('qualified_local_driver',H/'drive-window.py')
    d=importlib.util.module_from_spec(s);s.loader.exec_module(d)
    for sig in [signal.SIGHUP,signal.SIGTERM,signal.SIGINT]:signal.signal(sig,d.interrupted)
    stages=[]
    thermal=[sys.executable,'-B',str(ROOT/'tools/thermal-run.py')]
    commands=[('actual-window',[sys.executable,'-B',str(H/'launch-window.py')],p['whole_seconds']+600),
        ('completion-collection',thermal+['--output',str(H/'completion-collection-thermal'),'--timeout','1150','--limit-c','98','--',sys.executable,'-B',str(H/'collect.py')],1200),
        ('completion-publication',thermal+['--output',str(H/'completion-publication-thermal'),'--timeout','240','--limit-c','98','--',sys.executable,'-B',str(H/'publish-result.py')],300)]
    code=0
    for stem,argv,seconds in commands:
        result=d.supervise(argv,stem,seconds);stages.append(dict(stage=stem,**result))
        code=124 if result['timeout']else 1 if result['error']else result['actual_child_exit_code']
        if code:break
    report=dict(passed=code==0,actual_exit_code=code,stages=stages,plan_sha256=sha(H/'window-plan.json'),
        source_sha256=sha(Path(__file__)),no_retry=True,future_grant=False)
    with(H/'completion-result.json').open('x')as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(report),flush=True);return code


if __name__=='__main__':raise SystemExit(main())
