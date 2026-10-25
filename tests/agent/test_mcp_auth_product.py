# SPDX-License-Identifier: MIT
"""Real C product credential rejection, live-watch retirement and explicit recovery."""
import hashlib
import json
import os
from pathlib import Path
import pty
import select
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading

from mcp_live_fixture import Service as LiveService
from test_mcp_registry import Case, binary, environment, eventually

variant = sys.argv[2]
tmux = str(Path(sys.argv[3]).resolve()) if variant == 'tmux' else None
old_bearer = 'fixture-private-bearer'
new_bearer = 'fixture-auth-recovered-bearer'
private_body = 'TOP_SECRET_AUTH_REJECTION_BODY'
records = []


class Service(LiveService):
    def __init__(self, root, protocol, status, shape):
        super().__init__(root, protocol)
        self.status, self.shape, self.reject = status, shape, True
        self.lock = threading.Lock()
        self.opened, self.closed, self.active = 0, 0, 0

    def stream(self, handler):
        assert handler.headers['Authorization'] == 'Bearer '+environment['MCP_PRODUCT_BEARER']
        with self.lock:
            self.opened += 1
            self.active += 1
        try:
            super().stream(handler)
        finally:
            with self.lock:
                self.closed += 1
                self.active -= 1

    def http_reply_fault(self, request, response):
        if request['method'] != 'tools/call' or not self.reject:
            return None
        self.reject = False
        assert self.active == 1, 'The ordinary rejected call must overlap an admitted live watch'
        if self.shape == 'rpc-error':
            body = {'jsonrpc':'2.0','id':request['id'],
                    'error':{'code':-32001,'message':private_body+' '+old_bearer}}
            return self.status, json.dumps(body).encode(), 'application/json'
        if self.shape == 'success-on-denial':
            return self.status, json.dumps(response).encode(), 'application/json'
        return self.status, (private_body+' '+old_bearer).encode(), 'text/plain'


def wire(case, method):
    path = case.root/'wire.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines()
            if json.loads(line).get('method') == method] if path.exists() else []


def journal(case, identifier):
    with sqlite3.connect(case.state/'sessions'/identifier/'journal.sqlite') as db:
        effects = db.execute('SELECT operation,state,arguments,result FROM effects ORDER BY rowid').fetchall()
        events = [(kind,json.loads(data)) for kind,data in db.execute('SELECT kind,data FROM events ORDER BY seq')]
    return [(op,state,json.loads(args),json.loads(result) if result else None) for op,state,args,result in effects],events


def assert_private(case, *texts):
    for text in texts:
        assert all(value not in text for value in (old_bearer,new_bearer,private_body,'AddressSanitizer','runtime error:')),text
    for path in case.state.rglob('*'):
        if path.is_file():
            data = path.read_bytes()
            assert all(value.encode() not in data for value in (old_bearer,new_bearer,private_body)),path


def report(case, identifier, operation):
    assert (case.root/'effects.txt').read_text() == 'mark\n'
    path = case.root/'observed effect.json'
    path.write_text(json.dumps({'schema':1,'session':identifier,'operation':operation,'decision':'observed',
                                'note':'Inspected the owned oracle counter: exactly one mark was applied.',
                                'result':{'mutation':'mark','counter':1}}))
    return path


with tempfile.TemporaryDirectory(prefix='lie-agent-mcp-auth-') as directory:
    root = Path(directory)
    cases = [(protocol,status,'plain' if status == 401 else 'rpc-error')
             for protocol in ('2025-11-25','2026-07-28') for status in (401,403)]
    if variant == 'cli':
        cases.append(('2026-07-28',403,'success-on-denial'))
    for number,(protocol,status,shape) in enumerate(cases):
        environment['MCP_PRODUCT_BEARER'] = old_bearer
        case = Case(root/str(number),'http',protocol,mode='hold',action='mark',auth=True,
                    service_factory=lambda path,version:Service(path,version,status,shape))
        case.profile_value['servers'][0]['watch_resources'] = ['reference://fixture/à']
        case.save_profile()
        clients, identifier, process = [], None, None
        tag = hashlib.sha256(str(case.state.resolve()).encode()).hexdigest()[:16]
        managed = Path(f'/tmp/lie-agent-{os.getuid()}/{tag}-tmux.sock')
        call_file = case.root/'native-call.txt'
        previous_call = environment.get('LIE_AGENT_FIXTURE_MCP_CALL')
        environment['LIE_AGENT_FIXTURE_MCP_CALL'] = str(call_file)
        backend = ['--backend','native','--model-path',':fixture:','--chunk','2','--max-tokens','512'] if variant == 'native' else []
        prompt = 'AGENT-NATIVE-MCP' if variant == 'native' else 'Hold the mutation through credential rejection'

        def native_call(action, arguments):
            alias = 'm_'+hashlib.sha256(('one\n'+action).encode()).hexdigest()[:12]+'_'+action
            call_file.write_text('<tool_call>'+json.dumps({'name':alias,'arguments':arguments})+'</tool_call>')

        def status_view():
            return next(json.loads(line) for line in case.cli('sessions','--jsonl',profile=False).stdout.splitlines()
                        if json.loads(line)['id'] == identifier)

        def terminal():
            pid,fd = pty.fork()
            if not pid:
                os.chdir(case.project)
                os.execve(binary,[binary,'attach',identifier,'--state-dir',str(case.state)],environment)
            os.set_blocking(fd,False)
            client = [pid,fd]
            clients.append(client)
            eventually(lambda:status_view()['clients'] == 1)
            return client

        def close_client(client):
            os.close(client[1])
            eventually(lambda:os.waitpid(client[0],os.WNOHANG)[0] == client[0])
            clients.remove(client)
            eventually(lambda:status_view()['clients'] == 0)

        def send(client, value):
            while select.select([client[1]],[],[],0)[0]:
                os.read(client[1],65536)
            os.write(client[1],(value+'\n').encode())

        try:
            native_call('mark',{})
            if variant == 'tmux':
                created = case.cli('new','--detach','--jsonl','--endpoint',
                                   f'http://127.0.0.1:{case.server.server_port}/v1/chat/completions',
                                   '--model','fixture','--prompt',prompt,'--allow-write')
                identifier = json.loads(created.stdout)['id']
            else:
                argv = [binary,'run','--jsonl','--workspace',str(case.project),'--state-dir',str(case.state),
                        '--mcp',str(case.profile),'--endpoint',f'http://127.0.0.1:{case.server.server_port}/v1/chat/completions',
                        '--model','fixture','--prompt',prompt,'--allow-write',*backend]
                process = subprocess.Popen(argv,cwd=case.project,env=environment,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            # The oracle records the call before it opens/writes effects.txt.
            # Wait for the applied mutation, not just its dispatch, before
            # releasing the held response and checking credential rejection.
            eventually(lambda:len(case.calls()) == 1 and case.service.active == 1 and
                       (case.root/'effects.txt').exists() and
                       (case.root/'effects.txt').read_text() == 'mark\n')
            assert (case.root/'effects.txt').read_text() == 'mark\n'
            initial = status_view() if variant == 'tmux' else None
            if initial:
                assert initial['state'] == 'running' and initial['mcp']['ready'] and initial['mcp']['alive'],initial
                client = terminal()
                close_client(client)
            (case.root/'release').touch()
            if variant == 'tmux':
                failed = eventually(lambda:(value := status_view())['needs_reconciliation'] and value)
                assert failed['state'] == 'waiting_input' and not failed['mcp']['ready'] and not failed['mcp']['alive'],failed
                assert failed['pid'] == initial['pid'] and failed['nonce'] == initial['nonce']
            else:
                output,diagnostics = process.communicate(timeout=12)
                assert process.returncode == 3,(process.returncode,output,diagnostics)
                identifier = json.loads(output.splitlines()[0])['session']
                assert_private(case,output,diagnostics)
            # Credential rejection must retire the stale local watch before a
            # new request or credential replacement, even for a detached owner.
            eventually(lambda:case.service.active == 0 and case.service.closed == 1,timeout=2)
            rows,events = journal(case,identifier)
            assert len(rows) == 1 and rows[0][1] == 'outcome_unknown',rows
            operation,old_registration = rows[0][0],rows[0][2]['registration']
            assert old_registration['credential_epoch']
            assert len(case.calls()) == 1
            initial_models = len(case.requests)
            handshakes = len(wire(case,'server/discover' if protocol == '2026-07-28' else 'initialize'))
            assert handshakes == 1 and initial_models == (0 if variant == 'native' else 1)
            assert any(kind == 'tool.outcome_unknown' and data['dispatch_sent'] and data['outcome_unknown']
                       and data['execution_replayed'] is False for kind,data in events),events
            if variant == 'native':
                assert any(kind == 'run.started' and data['backend'] == 'native-fixture'
                           and not data['native_inference'] for kind,data in events)
            environment['MCP_PRODUCT_BEARER'] = new_bearer
            if variant == 'tmux':
                for _ in range(6):
                    assert not status_view()['mcp']['alive']
                assert case.service.opened == 1 and len(case.calls()) == 1
                client = terminal()  # Explicit credential handoff; no tool call.
                assert case.service.opened == 1 and len(case.calls()) == 1
                send(client,'/continue')
                reopened = eventually(lambda:(value := status_view())['mcp']['ready'] and value)
                assert reopened['needs_reconciliation'] and reopened['pid'] == initial['pid']
                assert case.service.opened == 2 and len(case.calls()) == 1 and len(case.requests) == initial_models
            else:
                case.run('--session',identifier,*backend,profile=False,expected=3)
                assert len(case.calls()) == 1 and len(case.requests) == initial_models
            assert journal(case,identifier)[0][0][0] == operation and journal(case,identifier)[0][0][1] == 'outcome_unknown'
            path = report(case,identifier,operation)
            case.cli('reconcile',identifier,'--report',str(path),'--jsonl',profile=False)
            assert len(case.calls()) == 1 and len(case.requests) == initial_models
            case.action,case.arguments = 'echo',{'text':'Fresh read after explicit credential recovery'}
            native_call('echo',case.arguments)
            if variant == 'tmux':
                send(client,'Read with the explicitly reopened peer')
                settled = eventually(lambda:(value := status_view())['state'] == 'idle' and len(case.calls()) == 2 and value)
                assert settled['pid'] == initial['pid'] and settled['nonce'] == initial['nonce']
                close_client(client)
                case.cli('stop',identifier,profile=False)
            else:
                case.run('--session',identifier,'--prompt',prompt,*backend,profile=False)
            rows,events = journal(case,identifier)
            assert len(rows) == 2 and all(row[1] == 'completed' for row in rows),rows
            assert rows[0][3]['source'] == 'operator_reconciliation'
            assert rows[1][2]['registration']['credential_epoch'] != old_registration['credential_epoch']
            assert [call['name'] for call in case.calls()] == ['mark','echo']
            assert (case.root/'effects.txt').read_text() == 'mark\n'
            assert len(case.requests) == (0 if variant == 'native' else 3)
            eventually(lambda:case.service.active == 0 and case.service.closed == case.service.opened)
            assert_private(case)
            records.append({'protocol':protocol,'http_status':status,'body':shape,'calls':['mark','echo'],
                            'watch_started':case.service.opened,'watch_closed':case.service.closed,
                            'uncertain_operation_resolved_explicitly':True,'credential_epoch_changed':True,
                            'original_weight_inference':False,'same_tmux_owner':variant == 'tmux'})
        finally:
            (case.root/'release').touch()
            if process and process.poll() is None:
                process.terminate()
                process.communicate(timeout=10)
            for pid,fd in clients:
                os.close(fd)
                try:
                    os.kill(pid,signal.SIGTERM)
                    os.waitpid(pid,0)
                except ProcessLookupError:
                    pass
            if variant == 'tmux' and identifier:
                case.cli('stop',identifier,profile=False)
            if tmux and managed.exists():
                subprocess.run([tmux,'-S',str(managed),'kill-server'],capture_output=True,timeout=5)
            case.close()
            environment['MCP_PRODUCT_BEARER'] = old_bearer
            if previous_call is None:
                environment.pop('LIE_AGENT_FIXTURE_MCP_CALL',None)
            else:
                environment['LIE_AGENT_FIXTURE_MCP_CALL'] = previous_call

print(json.dumps({'qualification':'MCP credential rejection product '+variant,'records':records,
                  'upstream_interoperability':False,'original_weight_inference':False},sort_keys=True))
