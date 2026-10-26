# SPDX-License-Identifier: MIT
"""Real hook byte refusal and automatic compaction without retiring the runner."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

source=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('resource_driver',source/'tools/agent-resource-qualification.py')
driver=importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)

# A live nondumpable child denies fd inspection without retiring its identity.
# This reproduces the permission boundary observed while the owner was exiting.
child = subprocess.Popen([sys.executable, '-c', '''
import ctypes,json,os,sys
assert ctypes.CDLL(None).prctl(4,0,0,0,0)==0
values=open('/proc/self/stat').read().rsplit(')',1)[1].split()
print(json.dumps({'pid':os.getpid(),'start':int(values[19])}),flush=True)
sys.stdin.buffer.read()
'''], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
try:
    identity=json.loads(child.stdout.readline())
    assert not driver.gone(identity)
    assert driver.gone(dict(identity,start=identity['start']+1))
    child.stdin.close()
    assert child.wait(timeout=5)==0
    assert driver.gone(identity)
finally:
    if child.poll() is None:
        child.terminate()
        child.wait(timeout=5)
    child.stdout.close()
    if not child.stdin.closed:
        child.stdin.close()

binary,node,compiler,tmux=[str(Path(value).resolve()) for value in sys.argv[1:5]]
native=len(sys.argv)>5 and sys.argv[5]=='native'
environment=dict(os.environ,TERM='xterm-256color',GIT_CONFIG_GLOBAL='/dev/null',GIT_CONFIG_NOSYSTEM='1',LIE_AGENT_TMUX=tmux)
for key in ('TMUX','TMUX_PANE','NODE_OPTIONS','NODE_PATH','NODE_COMPILE_CACHE','LIE_AGENT_BACKEND','LIE_AGENT_MODEL_PATH',
            'LIE_AGENT_FIXTURE_PREFILL_GATE','LIE_AGENT_FIXTURE_RETAIN_MODEL_CLOSE'):
    environment.pop(key,None)
arguments=SimpleNamespace(build_dir=str(Path(binary).parents[2]),node=node,compiler=compiler,tmux=tmux,
                          warmup=2,codemode_manifest='',mcp_manifest='',auto_compact=False,padding_bytes=10000)
with tempfile.TemporaryDirectory(prefix='lie-agent-hook-context-') as directory:
    root=Path(directory)
    plugin=driver.compile_plugin(root,arguments,environment)
    manual=driver.Campaign(root/'manual','http','plugin',arguments,environment,plugin)
    # The selected HTTP test CLI can differ from the installed NATIVE product.
    manual.binary=binary
    try:
        manual.start()
        node_identity=None
        for number in range(24):
            if number==2:
                node_identity=next(value for value in driver.descendants(manual.identity['pid'])
                                   if (Path('/proc')/str(value['pid'])/'exe').resolve()==Path(node))
            try:
                manual.turn()
            except AssertionError:
                current=manual.ipc()
                assert current['state']=='waiting_context' and not current['needs_reconciliation'],current
                result=json.loads(manual.database("SELECT data FROM events WHERE kind='run.finished' ORDER BY seq DESC LIMIT 1")[0][0])
                assert result['exit_code']==3 and result['status']=='needs_context',result
                limits=[json.loads(value) for value, in manual.database("SELECT data FROM events WHERE kind='context.extension_limit'")]
                assert limits and limits[-1]['frame_bytes']>limits[-1]['limit_bytes'] and not limits[-1]['hook_dispatched']
                assert not manual.database("SELECT operation FROM effects WHERE state!='completed'")
                assert not manual.database("SELECT seq FROM events WHERE kind='extension.callback.failed'")
                assert node_identity and not driver.gone(node_identity)
                break
        else:
            raise AssertionError('Expected a real before_request byte-budget refusal')
        before=manual.model.requests
        runs=manual.run_count()
        os.write(manual.client[1],b'Another explicit attempt must stay bounded\n')
        driver.wait(lambda:not manual.ipc()['busy'] and manual.run_count()>runs)
        assert manual.ipc()['state']=='waiting_context' and manual.model.requests==before
        assert not driver.gone(node_identity)
        manual.stop()
    finally:
        manual.cleanup()

    for backend in (['http','native-fixture'] if native else ['http']):
        arguments.auto_compact=True
        case=driver.Campaign(root/('automatic-'+backend),backend,'plugin',arguments,environment,plugin)
        if backend=='http':
            case.binary=binary
        try:
            case.start()
            identities={}
            for number in range(24):
                case.turn()
                if number==2:
                    identities={value['pid']:value['start'] for value in driver.descendants(case.identity['pid'])}
            assert case.database("SELECT count(*) FROM events WHERE kind='context.compacted'")[0][0]>=1
            assert case.database("SELECT count(*) FROM events WHERE kind='context.extension_limit'")[0][0]>=1
            assert not case.database("SELECT seq FROM events WHERE kind='extension.callback.failed'")
            effects=[(state,json.loads(intent),json.loads(result)) for state,intent,result in
                     case.database('SELECT state,arguments,result FROM effects')]
            roots=[result for state,intent,result in effects if intent['name']==driver.PLUGIN]
            assert len(roots)==24 and all(value['value']['calls']==index for index,value in enumerate(roots,1))
            assert all(state=='completed' for state,_,_ in effects)
            now={value['pid']:value['start'] for value in driver.descendants(case.identity['pid'])}
            assert now==identities and not case.ipc()['needs_reconciliation']
            case.stop()
        finally:
            case.cleanup()
print('Hook context budget, live-runner refusal, batched source compaction and once-only tools passed; synthetic models only.')
