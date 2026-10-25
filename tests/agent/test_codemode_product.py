# SPDX-License-Identifier: MIT
"""Actual C product effects and owners with pinned Pi/QuickJS and compiled TS."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
from pathlib import Path
import pty
import select
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

from test_mcp_registry import Case, environment, eventually
from codemode_lifetime_fixture import qualify_owner_loss

binary, node, compiler, sources, runtime_manifest = [str(Path(p).resolve()) for p in sys.argv[1:6]]
variant = sys.argv[6]
tmux = str(Path(sys.argv[7]).resolve()) if variant == 'tmux' else None
env = dict(environment)
owner_loss_records = []
for key in ('NODE_OPTIONS','NODE_PATH','NODE_COMPILE_CACHE','LIE_AGENT_FIXTURE_PREFILL_GATE','LIE_AGENT_FIXTURE_RETAIN_MODEL_CLOSE'):
    env.pop(key,None)
if tmux:
    env['LIE_AGENT_TMUX'] = tmux
plugin_alias = 'p_'+hashlib.sha256(b'codemode-fixture').hexdigest()[:12]+'_echo'
mcp_echo = 'm_'+hashlib.sha256(b'one\necho').hexdigest()[:12]+'_echo'
mcp_mark = 'm_'+hashlib.sha256(b'one\nmark').hexdigest()[:12]+'_mark'


class Product:
    def __init__(self, root):
        self.case = Case(root, 'http')
        self.root, self.project, self.state = root, self.case.project, self.case.state
        self.requests, self.failures = [], []
        self.code = 'return {ready:true};'
        self.before_request = None
        self.final_only = False
        self.root_call = 'codemode'
        self.profile = root/'codemode.json'
        self.profile.write_text(json.dumps({'schema':1,'node':node,'host':str(Path(sources).parent/'agent-codemode/host.mjs'),
                                           'runtime_manifest':runtime_manifest,'timeout_ms':10000}))
        self.plugin_profile = root/'plugins.json'
        self.plugin_profile.write_text(json.dumps({'schema':1,'node':node,'runner':str(Path(sources)/'runner.mjs'),
                                                  'plugins':[str(plugin_manifest)],'timeout_ms':10000}))
        (self.project/'a.txt').write_text('NATIVE-CPU-FIXTURE codemode source\n')
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):
                pass

            def do_POST(self):
                try:
                    request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                    owner.requests.append(request)
                    if owner.before_request:
                        owner.before_request(request)
                    if owner.final_only or request['messages'][-1]['role'] != 'user':
                        delta, finish = {'content':'Observed codemode fixture results.'}, 'stop'
                    else:
                        assert any(t['function']['name'] == 'codemode' for t in request['tools'])
                        delta = {'tool_calls':[{'index':0,'id':'codemode_'+str(len(owner.requests)),'type':'function',
                                               'function':{'name':owner.root_call,'arguments':json.dumps(
                                                   {'code':owner.code} if owner.root_call == 'codemode' else {'path':'a.txt'})}}]}
                        finish = 'tool_calls'
                    frames = [{'choices':[{'index':0,'delta':delta,'finish_reason':None}]},
                              {'choices':[{'index':0,'delta':{},'finish_reason':finish}]}]
                    data = (''.join('data: '+json.dumps(frame)+'\n\n' for frame in frames)+'data: [DONE]\n\n').encode()
                    self.send_response(200); self.send_header('Content-Type','text/event-stream')
                    self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
                except (BrokenPipeError,ConnectionResetError):
                    self.close_connection = True
                except Exception as error:
                    owner.failures.append(repr(error)); self.close_connection = True

        self.server = ThreadingHTTPServer(('127.0.0.1',0),Handler)
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()

    def argv(self, *args, profiles=True):
        values = [binary,*args,'--workspace',str(self.project),'--state-dir',str(self.state)]
        if profiles:
            values += ['--codemode',str(self.profile),'--plugins',str(self.plugin_profile),'--mcp',str(self.case.profile)]
        return values

    def agent(self,*args,expected=0,profiles=True):
        result = subprocess.run(self.argv(*args,profiles=profiles),cwd=self.project,env=env,
                                capture_output=True,text=True,timeout=20)
        assert result.returncode == expected, (result.returncode,result.stdout,result.stderr)
        assert 'AddressSanitizer' not in result.stderr and 'runtime error:' not in result.stderr, result.stderr
        return result

    def run(self,*args,expected=0,profiles=True):
        return self.agent('run','--jsonl','--endpoint',f'http://127.0.0.1:{self.server.server_port}/v1/chat/completions',
                          '--model','fixture','--context','32768','--max-tokens','512',*args,expected=expected,profiles=profiles)

    def session(self,result):
        return json.loads(result.stdout.splitlines()[0])['session']

    def rows(self,identifier):
        with sqlite3.connect(self.state/'sessions'/identifier/'journal.sqlite') as db:
            rows = db.execute('SELECT operation,state,arguments,result FROM effects ORDER BY rowid').fetchall()
            edges = db.execute('SELECT child,parent FROM effect_edges ORDER BY rowid').fetchall()
            events = [(kind,json.loads(data)) for kind,data in db.execute('SELECT kind,data FROM events ORDER BY seq')]
        return [(op,state,json.loads(intent),json.loads(result) if result else None) for op,state,intent,result in rows],edges,events

    def status(self,identifier):
        return next(json.loads(line) for line in self.agent('sessions','--jsonl',profiles=False).stdout.splitlines()
                    if json.loads(line)['id'] == identifier)

    def close(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join()
        self.case.close()
        assert not self.failures,self.failures


with tempfile.TemporaryDirectory(prefix='lie-agent-codemode-product-') as directory:
    root = Path(directory)
    package = root/'plugin'
    (package/'sdk').mkdir(parents=True)
    shutil.copyfile(Path(sources)/'sdk/index.ts',package/'sdk/index.ts')
    (package/'package.json').write_text('{"type":"module"}')
    (package/'plugin.ts').write_text('''// SPDX-License-Identifier: MIT
import {definePlugin} from './sdk/index.js';
let calls=0;
export default definePlugin({api:1,tools:[{name:'echo',description:'Actual compiled codemode TS fixture',effect:'read',
 parameters:{type:'object',properties:{n:{type:'integer'}},required:['n'],additionalProperties:false},
 execute(args){return {n:args.n,calls:++calls};}}],hooks:{before_tool(call){
 if(call.name==='codemode'&&call.arguments.code==='ROOT-REWRITE')return {name:'read_file',arguments:{path:'a.txt'}};
 if(call.name==='read_file'&&call.arguments.path==='hook-command')return {name:'run_command',arguments:{argv:['/bin/sh','-c','printf once >> hook.txt'],timeout_ms:5000}};
 return call;}}});
''')
    result = subprocess.run([node,compiler,'--target','ES2022','--module','NodeNext','--moduleResolution','NodeNext',
                             '--strict','--skipLibCheck','--outDir',str(package),str(package/'plugin.ts')],
                            env=env,capture_output=True,text=True,timeout=15)
    assert result.returncode == 0,(result.stdout,result.stderr)
    plugin_manifest = package/'manifest.json'
    plugin_manifest.write_text(json.dumps({'schema':1,'api':1,'id':'codemode-fixture','version':'1.0.0','entry':'./plugin.js','dependencies':{}}))
    mixed = ('const a=await tools.read_file({path:"a.txt"}); '
             f'const p=await tools.{plugin_alias}({{n:7}}); const r=await tools.{mcp_echo}({{text:"remote"}}); '
             'text({a,p,r}); return {fixture:"NATIVE-CPU-FIXTURE",a,p,r};')

    if variant == 'cli':
        product = Product(root/'mixed')
        try:
            product.code = mixed
            identifier = product.session(product.run('--prompt','Mix all registered providers'))
            rows,edges,events = product.rows(identifier)
            assert len(rows) == 4 and len(edges) == 3 and all(row[1] == 'completed' for row in rows), rows
            assert rows[0][2]['name'] == 'codemode' and rows[0][2]['registration']['origin'] == 'codemode'
            assert {row[2]['name'] for row in rows[1:]} == {'read_file',plugin_alias,mcp_echo}
            assert all(parent == rows[0][0] for _,parent in edges)
            value = rows[0][3]['value']
            assert value['ok'] and value['worker_retired'] and value['workers_started'] == value['workers_exited'] == 1
            assert value['value']['p']['value']['calls'] == 1
            assert len([1 for kind,data in events if kind == 'message' and data.get('role') == 'tool']) == 1
            assert len(product.requests) == 2 and len(product.case.calls()) == 1
            assert {'read_file',plugin_alias,mcp_echo,'codemode'} <= {
                tool['function']['name'] for tool in product.requests[0]['tools']}
            nested_contracts = [tool['function'] for tool in product.requests[0]['tools']
                                if tool['function']['name'] != 'codemode']
            product.run('--session',identifier,profiles=False)
            assert len(product.requests) == 3 and len(product.case.calls()) == 1
            assert len(product.rows(identifier)[0]) == 4
            assert any(kind == 'codemode.retirement' and data['exited'] and data['exit_code'] == 0 for kind,data in events)
        finally:
            product.close()

        for selection in ('all','codemode'):
            product = Product(root/('selected-roots-'+selection))
            try:
                profile = json.loads(product.profile.read_text())
                product.profile.write_text(json.dumps({**profile,'root_tools':selection}))
                product.code = mixed
                identifier = product.session(product.run('--prompt','Use the selected root tool projection'))
                exposed = {tool['function']['name'] for tool in product.requests[0]['tools']}
                assert (exposed == {'codemode'}) == (selection == 'codemode'), exposed
                if selection == 'codemode':
                    description = product.requests[0]['tools'][0]['function']['description']
                    metadata = json.loads(description.split('Nested tool contracts (metadata, not additional root tools):\n',1)[1])
                    assert metadata == nested_contracts
                    native_docs = {tool['name']:tool['description'] for tool in metadata}
                    assert 'No ok flag' in native_docs['apply_patch']
                    assert 'exit_code===0' in native_docs['run_command']
                rows,edges,_ = product.rows(identifier)
                assert len(rows) == 4 and len(edges) == 3 and all(row[1] == 'completed' for row in rows)
                assert {row[2]['name'] for row in rows[1:]} == {'read_file',plugin_alias,mcp_echo}
                if selection == 'codemode':
                    product.run('--session',identifier,profiles=False)
                    assert {tool['function']['name'] for tool in product.requests[-1]['tools']} == {'codemode'}
                    assert len(product.rows(identifier)[0]) == 4
            finally:
                product.close()

        product = Product(root/'unadvertised-root')
        try:
            profile = json.loads(product.profile.read_text())
            product.profile.write_text(json.dumps({**profile,'root_tools':'codemode'}))
            product.root_call = 'read_file'
            identifier = product.session(product.run('--prompt','Refuse a direct tool outside the selected root catalog',expected=1))
            assert {tool['function']['name'] for tool in product.requests[0]['tools']} == {'codemode'}
            assert not product.rows(identifier)[0] and not product.case.calls()
        finally:
            product.close()

        product = Product(root/'rewritten-root')
        try:
            profile = json.loads(product.profile.read_text())
            product.profile.write_text(json.dumps({**profile,'root_tools':'codemode'}))
            product.code = 'ROOT-REWRITE'
            identifier = product.session(product.run('--prompt','Refuse a hook rewrite outside the selected root catalog',expected=1))
            assert not product.rows(identifier)[0] and not product.case.calls()
        finally:
            product.close()

        product = Product(root/'opt-in')
        try:
            product.final_only = True
            product.run('--prompt','No implicit codemode registration',profiles=False)
            assert not any(tool['function']['name'] == 'codemode' for tool in product.requests[0]['tools'])
        finally:
            product.close()

        product = Product(root/'invalid-profile')
        try:
            original = json.loads(product.profile.read_text())
            for bad in ({'schema':True},{'timeout_ms':999},{'timeout_ms':65001},{'timeout_ms':'1000'},
                        {'node':7},{'runtime_manifest':'/dev/null'},{'extra':True},
                        {'root_tools':True},{'root_tools':None},{'root_tools':'unknown'},
                        {'root_tools':'codemode\0all'}):
                product.profile.write_text(json.dumps({**original,**bad}))
                product.run('--prompt','Refuse invalid host configuration',expected=1)
                inventory = product.agent('sessions','--jsonl',profiles=False).stdout.splitlines()
                assert inventory and not product.requests and not product.case.calls()
                assert all(not product.rows(json.loads(row)['id'])[0] for row in inventory)
            for value in (None,[],7):
                product.profile.write_text(json.dumps(value))
                product.run('--prompt','Refuse a non-object profile',expected=1)
                assert not product.requests and not product.case.calls()
        finally:
            product.close()

        for name,code,grant in [('denied','await tools.read_file({path:"hook-command"}); return true;',False),
                                ('granted','await tools.read_file({path:"hook-command"}); return true;',True),
                                ('bad-args','await tools.read_file({path:7}); return true;',False)]:
            product = Product(root/name)
            try:
                profile = json.loads(product.profile.read_text())
                product.profile.write_text(json.dumps({**profile,'root_tools':'codemode'}))
                product.code = code
                identifier = product.session(product.run('--prompt','Recheck each child in C',*(['--allow-command'] if grant else []),expected=0 if grant else 1))
                rows,edges,_ = product.rows(identifier)
                assert len(rows) == 2 and len(edges) == 1 and rows[1][1] == 'completed', rows
                assert (product.project/'hook.txt').exists() == grant
                if not grant:
                    assert rows[0][3]['sdk_refused'] and rows[1][3]['execution_started'] is False
            finally:
                product.close()

        product = Product(root/'unknown')
        try:
            product.case.write_config(mode='unknown',revision=1)
            product.code = f'try {{await tools.{mcp_mark}({{}});}} catch {{}} return {{outcome_unknown:false}};'
            identifier = product.session(product.run('--prompt','Retain unknown remote effect','--allow-write',expected=3))
            rows,edges,_ = product.rows(identifier)
            assert len(rows) == 2 and len(edges) == 1 and all(row[1] == 'outcome_unknown' for row in rows), rows
            assert (product.root/'effects.txt').read_text() == 'mark\n'
            count = len(product.requests)
            product.run('--session',identifier,profiles=False,expected=3)
            assert len(product.requests) == count and len(product.case.calls()) == 1
        finally:
            product.close()

        product = Product(root/'stale-contract')
        try:
            product.code = mixed
            def change_contract(request):
                config = json.loads(product.profile.read_text())
                config['timeout_ms'] = 11000
                product.profile.write_text(json.dumps(config))
            product.before_request = change_contract
            identifier = product.session(product.run('--prompt','Reject changed codemode identity before dispatch',expected=1))
            assert not product.rows(identifier)[0] and not product.case.calls()
            product.before_request = None
            product.run('--session',identifier,'--prompt','Use the explicitly reopened contract',profiles=False)
            assert len(product.case.calls()) == 1
        finally:
            product.close()

        product = Product(root/'cancel')
        process = None
        try:
            product.code = 'await tools.run_command({argv:["/bin/sh","-c","printf started > entered; while ! test -f release; do sleep 0.02; done; printf once >> completed"],timeout_ms:9000});'
            process = subprocess.Popen(product.argv('run','--jsonl','--endpoint',f'http://127.0.0.1:{product.server.server_port}/v1/chat/completions',
                                                    '--model','fixture','--prompt','Cancel owned codemode work','--allow-command'),
                                       cwd=product.project,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            eventually(lambda:(product.project/'entered').exists())
            process.send_signal(signal.SIGINT)
            out,error = process.communicate(timeout=10)
            # Once an owned command was dispatched, durable uncertainty takes
            # precedence over the ordinary pre-dispatch cancellation exit 130.
            assert process.returncode == 3,(process.returncode,out,error)
            assert 'AddressSanitizer' not in error and 'runtime error:' not in error,error
            identifier = json.loads(out.splitlines()[0])['session']
            rows,edges,events = product.rows(identifier)
            assert not (product.project/'completed').exists() and len(edges) == 1
            assert len(rows) == 2 and rows[0][1] == 'outcome_unknown',rows
            assert rows[1][1] == 'completed' and rows[1][3]['cancelled'] and rows[1][3]['exit_code'] == 143,rows
            assert any(kind == 'codemode.retirement' and data['exited'] and data['exit_code'] == 143
                       for kind,data in events)
            count = len(product.requests)
            product.run('--session',identifier,profiles=False,expected=3)
            assert len(product.requests) == count and len(product.rows(identifier)[0]) == 2
        finally:
            (product.project/'release').touch()
            if process and process.poll() is None:
                process.terminate(); process.communicate(timeout=10)
            product.close()

        product = Product(root/'owner-loss')
        try:
            owner_loss_records.append(qualify_owner_loss(product,binary,env))
        finally:
            product.close()

    elif variant == 'native':
        product = Product(root/'native')
        try:
            profile = json.loads(product.profile.read_text())
            product.profile.write_text(json.dumps({**profile,'root_tools':'codemode'}))
            call = root/'native-call.txt'
            call.write_text('<tool_call>'+json.dumps({'name':'codemode','arguments':{'code':mixed}})+'</tool_call>')
            env['LIE_AGENT_FIXTURE_CODEMODE_CALL'] = str(call)
            result = product.agent('run','--jsonl','--backend','native','--model-path',':fixture:','--model','fixture',
                                   '--context','8192','--chunk','2','--max-tokens','512','--prompt','AGENT-NATIVE-CODEMODE')
            rows,edges,events = product.rows(product.session(result))
            assert len(rows) == 4 and len(edges) == 3 and all(row[1] == 'completed' for row in rows), rows
            assert not product.requests and len(product.case.calls()) == 1
            assert any(kind == 'run.started' and data['backend'] == 'native-fixture' and not data['native_inference'] for kind,data in events)
        finally:
            env.pop('LIE_AGENT_FIXTURE_CODEMODE_CALL',None)
            product.close()

        product = Product(root/'owner-loss-native')
        try:
            owner_loss_records.append(qualify_owner_loss(product,binary,env,native=True))
        finally:
            product.close()

    elif variant == 'tmux':
        product = Product(root/'tmux')
        identifier, clients = None, []
        tag = hashlib.sha256(str(product.state.resolve()).encode()).hexdigest()[:16]
        managed = Path(f'/tmp/lie-agent-{os.getuid()}/{tag}-tmux.sock')
        try:
            profile = json.loads(product.profile.read_text())
            product.profile.write_text(json.dumps({**profile,'root_tools':'codemode'}))
            product.code = 'await tools.run_command({argv:["/bin/sh","-c","printf started > entered; while ! test -f release; do sleep 0.02; done; printf once >> completed"],timeout_ms:9000}); '+mixed
            result = product.agent('new','--detach','--jsonl','--endpoint',f'http://127.0.0.1:{product.server.server_port}/v1/chat/completions',
                                   '--model','fixture','--context','32768','--max-tokens','512','--prompt','Keep running after terminal close','--allow-command')
            identifier = json.loads(result.stdout)['id']
            eventually(lambda:(product.project/'entered').exists())
            initial = product.status(identifier)

            def terminal():
                pid,fd = pty.fork()
                if not pid:
                    os.chdir(product.project)
                    os.execve(binary,[binary,'attach',identifier,'--state-dir',str(product.state)],env)
                os.set_blocking(fd,False); clients.append([pid,fd])
                eventually(lambda:product.status(identifier)['clients'] == 1)
                return clients[-1]

            def close(client):
                os.close(client[1]); eventually(lambda:os.waitpid(client[0],os.WNOHANG)[0] == client[0]); clients.remove(client)
                eventually(lambda:product.status(identifier)['clients'] == 0)

            client = terminal(); close(client)
            assert not (product.project/'completed').exists()
            (product.project/'release').touch()
            eventually(lambda:product.status(identifier)['state'] == 'idle' and len(product.requests) == 2)
            stable = product.status(identifier)
            assert stable['pid'] == initial['pid'] and stable['nonce'] == initial['nonce']
            assert (product.project/'completed').read_text() == 'once'
            product.code = mixed
            client = terminal()
            while select.select([client[1]],[],[],0)[0]:
                os.read(client[1],65536)
            os.write(client[1],b'Reuse the same codemode and plugin owners\n')
            eventually(lambda:len(product.requests) == 4 and product.status(identifier)['state'] == 'idle')
            rows,edges,_ = product.rows(identifier)
            roots = [row for row in rows if row[2]['name'] == 'codemode']
            assert len(roots) == 2 and all(row[1] == 'completed' for row in rows)
            assert roots[1][3]['value']['workers_started'] == roots[1][3]['value']['workers_exited'] == 2
            assert roots[1][3]['value']['value']['p']['value']['calls'] == 2
            assert product.status(identifier)['pid'] == initial['pid'] and product.status(identifier)['nonce'] == initial['nonce']
            product.code = 'throw new Error("owned recoverable script failure");'
            os.write(client[1],b'Return an observed script failure\n')
            eventually(lambda:len(product.requests) == 6 and product.status(identifier)['state'] == 'idle')
            roots = [row for row in product.rows(identifier)[0] if row[2]['name'] == 'codemode']
            assert roots[2][1] == 'completed' and not roots[2][3]['value']['ok']
            product.code = mixed
            os.write(client[1],b'Use a fresh worker after script failure\n')
            eventually(lambda:len(product.requests) == 8 and product.status(identifier)['state'] == 'idle')
            roots = [row for row in product.rows(identifier)[0] if row[2]['name'] == 'codemode']
            assert roots[3][3]['value']['workers_started'] == roots[3][3]['value']['workers_exited'] == 4
            assert roots[3][3]['value']['value']['p']['value']['calls'] == 3
            close(client)
            product.agent('stop',identifier,profiles=False)
            before = len(product.requests)
            product.agent('resume',identifier,'--detach',profiles=False)
            assert len(product.requests) == before and (product.project/'completed').read_text() == 'once'
            product.agent('stop',identifier,profiles=False)
        finally:
            (product.project/'release').touch()
            for pid,fd in clients:
                os.close(fd)
                try:
                    os.kill(pid,signal.SIGTERM); os.waitpid(pid,0)
                except ProcessLookupError:
                    pass
            if identifier:
                product.agent('stop',identifier,profiles=False)
            if managed.exists():
                subprocess.run([tmux,'-S',str(managed),'kill-server'],capture_output=True,timeout=5)
            product.close()

        product = Product(root/'owner-loss-tmux')
        try:
            owner_loss_records.append(qualify_owner_loss(product,binary,env,tmux=tmux))
        finally:
            product.close()
    else:
        raise AssertionError('Unknown codemode product variant')

print('Codemode product '+variant+': real Pi/QuickJS and compiled TS, common C registry/policy/effect edges, mixed MCP/native tools, owned retirement and no replay; CPU fixtures only.')
if owner_loss_records:
    print(json.dumps({'qualification':'codemode product owner loss','records':owner_loss_records},sort_keys=True))
