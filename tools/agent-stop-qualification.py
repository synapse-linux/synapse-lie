# SPDX-License-Identifier: MIT
"""Measure cancellation at held HTTP/native inference and excessive tool output."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import time
import traceback

spec=importlib.util.spec_from_file_location('agent_resources',Path(__file__).with_name('agent-resource-qualification.py'))
resources=importlib.util.module_from_spec(spec)
spec.loader.exec_module(resources)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for option in ('build-dir','node','compiler','tmux','codemode-manifest','mcp-manifest','output'):
        parser.add_argument('--'+option,required=True)
    args=parser.parse_args()
    for key,value in vars(args).items():
        setattr(args,key,str(Path(value).resolve()))
    env=dict(os.environ,TERM='xterm-256color',GIT_CONFIG_GLOBAL='/dev/null',GIT_CONFIG_NOSYSTEM='1',LIE_AGENT_TMUX=args.tmux)
    for key in ('TMUX','TMUX_PANE','NODE_OPTIONS','NODE_PATH','NODE_COMPILE_CACHE','LIE_AGENT_BACKEND','LIE_AGENT_MODEL_PATH',
                'LIE_AGENT_FIXTURE_PREFILL_GATE','LIE_AGENT_FIXTURE_RETAIN_MODEL_CLOSE'):
        env.pop(key,None)
    scratch=Path(resources.tempfile.mkdtemp(prefix='lie-agent-stop-phases-'))
    report={'schema':1,'scope':'Owned CPU fixtures, actual cancellation/retirement; no original-weight inference',
            'phases':[],'passed':False,'scratch':str(scratch),'policy_sha256':resources.sha(resources.POLICY_PATH)}
    resources.atomic_json(args.output,report)
    try:
        for phase,backend,route in [('http-response','http','read'),('native-prefill','native-fixture','read'),
                                    ('http-command-output','http','command'),('native-command-output','native-fixture','command')]:
            case=resources.Campaign(scratch/phase,backend,route,args,env,None)
            try:
                if phase=='native-prefill':
                    gate=case.root/'prefill-release'
                    case.env['LIE_AGENT_FIXTURE_PREFILL_GATE']=str(gate)
                case.start()
                before=case.run_count()
                if phase=='http-response':
                    case.model.hold=True
                    prompt='Hold synthetic model response'
                elif phase=='native-prefill':
                    prompt='AGENT-NATIVE-SCRIPT'
                else:
                    case.set_call('run_command',{'argv':['/bin/sh','-c','touch active.marker; while :; do printf resource-resource-resource-resource; done'],
                                                 'timeout_ms':30000})
                    prompt='AGENT-NATIVE-MCP' if backend=='native-fixture' else 'Hold excessive owned command output'
                os.write(case.client[1],prompt.encode()+b'\n')
                if phase=='http-response':
                    resources.wait(case.model.entered.is_set)
                elif phase=='native-prefill':
                    resources.wait(Path(str(gate)+'.entered').exists)
                else:
                    resources.wait(lambda:case.ipc()['state']=='waiting_approval')
                    before=case.run_count()
                    os.write(case.client[1],b'/approve command\n')
                    resources.wait((case.project/'active.marker').exists)
                    # Let the owned pipe exceed64KiB, without sleeping through
                    # an unbounded workload or changing any process limit.
                    resources.wait(lambda:case.database("SELECT count(*) FROM effects WHERE state='dispatched'")[0][0]>0)
                    start_busy=time.monotonic()
                    resources.wait(lambda:time.monotonic()-start_busy>=.1)
                case.sample()
                start=time.monotonic()
                case.ipc('cancel')
                acknowledgement=(time.monotonic()-start)*1000
                def settled():
                    case.drain()
                    value=case.ipc()
                    return not value['busy'] and case.run_count()==before+1 and value
                final=resources.wait(settled,resources.POLICY['cancel_timeout_ms']/1000)
                elapsed=(time.monotonic()-start)*1000
                assert elapsed<=resources.POLICY['cancel_timeout_ms']
                finished=json.loads(case.database("SELECT data FROM events WHERE kind='run.finished' ORDER BY seq DESC LIMIT 1")[0][0])
                assert finished['exit_code']==130,finished
                effects=[(state,json.loads(value) if value else None) for state,value in case.database('SELECT state,result FROM effects')]
                if route=='read':
                    assert not effects,effects
                else:
                    assert len(effects)==1 and effects[0][0]=='completed',effects
                    result=effects[0][1]
                    if result.get('external_result'):
                        assert result['artifact']['bytes']<=131072,result
                        blob=case.state/'sessions'/case.identifier/'artifacts'/result['artifact']['sha256']
                        assert resources.sha(blob)==result['artifact']['sha256']
                        raw=blob.read_bytes()
                        assert len(raw)==result['artifact']['bytes']
                        result=json.loads(raw)
                    assert result['truncated'] and result['cancelled'] and len(result.get('output','').encode())<=65536,result
                case.sample()
                item={'phase':phase,'ack_ms':acknowledgement,'quiescent_ms':elapsed,'final_state':final,
                      'finished':finished,'effect_results':effects,'samples':case.samples,'stop':case.stop()}
                with (case.state/'sessions'/case.identifier/'owner.lock').open('rb') as writer:
                    fcntl.flock(writer,fcntl.LOCK_EX|fcntl.LOCK_NB)
                item['writer_lease_reacquired']=True
                report['phases'].append(item)
                resources.atomic_json(args.output,report)
                print(json.dumps({'phase':phase,'cancel_ack_ms':acknowledgement,'cancel_quiescent_ms':elapsed,
                                  'stop_owner_exited_ms':item['stop']['owner_exited_ms']}),flush=True)
            finally:
                case.cleanup()
        report['passed']=True
    except BaseException:
        report['failure']=traceback.format_exc()
        resources.atomic_json(args.output,report)
        raise
    else:
        resources.atomic_json(args.output,report)
        resources.shutil.rmtree(scratch)


if __name__=='__main__':
    main()
