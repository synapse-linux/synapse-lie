# SPDX-License-Identifier: MIT
"""Actual product CLI/owner with compiled TS; owned synthetic inference only."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
from pathlib import Path
import pty
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

binary, node, compiler, sources = [Path(p).resolve() for p in sys.argv[1:5]]
variant = sys.argv[5] if len(sys.argv) > 5 else 'cli'
tmux = Path(sys.argv[6]).resolve() if variant == 'tmux' else None
env = dict(os.environ, TERM='xterm-256color', GIT_CONFIG_GLOBAL='/dev/null', GIT_CONFIG_NOSYSTEM='1')
for key in ('TMUX', 'TMUX_PANE', 'LIE_AGENT_BACKEND', 'LIE_AGENT_MODEL_PATH', 'LIE_AGENT_FIXTURE_RETAIN_MODEL_CLOSE', 'LIE_AGENT_FIXTURE_PREFILL_GATE'):
    env.pop(key, None)
if tmux:
    env['LIE_AGENT_TMUX'] = str(tmux)
mode = 'count'
requests, failures = [], []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        try:
            request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append(request)
            if request['messages'][-1]['role'] != 'tool':
                local = 'mark' if mode in ('mark', 'changed') else 'crash' if mode == 'crash' else 'count'
                name = next(t['function']['name'] for t in request['tools'] if t['function']['name'].endswith('_'+local))
                arguments = {} if local != 'count' else {'text':'hello', 'delay_ms':2000 if mode == 'slow' else 0}
                if mode in ('redirect', 'malformed'):
                    name, arguments = 'read_file', {'path':mode}
                if mode == 'oversize':
                    arguments = {'text':'x'*300000}
                if mode == 'invalid':
                    arguments = {'text':42}
                delta = {'tool_calls':[{'index':0,'id':'extension_'+str(len(requests)),'type':'function',
                                        'function':{'name':name,'arguments':json.dumps(arguments)}}]}
                finish = 'tool_calls'
            else:
                delta, finish = {'content':'Observed fixture result.'}, 'stop'
            frames = [{'choices':[{'index':0,'delta':delta,'finish_reason':None}]},
                      {'choices':[{'index':0,'delta':{},'finish_reason':finish}]}]
            body = ''.join('data: '+json.dumps(frame)+'\n\n' for frame in frames)+'data: [DONE]\n\n'
            self.send_response(200)
            self.send_header('Content-Type','text/event-stream')
            self.send_header('Content-Length',str(len(body.encode())))
            self.end_headers()
            self.wfile.write(body.encode())
        except Exception as error:
            failures.append(repr(error))
            self.close_connection = True


def eventually(function, timeout=12):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        value = function()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError('Fixture condition did not complete')


server = ThreadingHTTPServer(('127.0.0.1',0),Handler)
thread = threading.Thread(target=server.serve_forever)
thread.start()
try:
    with tempfile.TemporaryDirectory(prefix='lie-agent-extensions-') as directory:
        root = Path(directory)
        package = root / 'package'
        (package / 'sdk').mkdir(parents=True)
        shutil.copyfile(sources / 'sdk/index.ts',package / 'sdk/index.ts')
        (package / 'package.json').write_text('{"type":"module"}')
        (package / 'tsconfig.json').write_text(json.dumps({'compilerOptions':{
            'target':'ES2022','module':'NodeNext','moduleResolution':'NodeNext','lib':['ES2022','DOM'],
            'strict':True,'noEmitOnError':True,'types':[]},'include':['plugin.ts','sdk/index.ts']}))
        prefix = 'p_'+hashlib.sha256(b'product-fixture').hexdigest()[:12]+'_'
        plugin_source = r'''
// SPDX-License-Identifier: MIT
import {definePlugin} from './sdk/index.js';
let invocations=0, hooks=0;
export default definePlugin({api:1,tools:[
 {name:'count',description:'Count a supplied string.',effect:'read',parameters:{type:'object',properties:{text:{type:'string',minLength:1},delay_ms:{type:'integer',minimum:0,maximum:5000}},required:['text'],additionalProperties:false},
  async execute(args){await new Promise<void>(done=>setTimeout(done,Number(args.delay_ms ?? 0)));return {length:String(args.text).length,invocation:++invocations,fixture:'NATIVE-CPU-FIXTURE'};}},
 {name:'mark',description:'Fixture mutation requiring write approval.',effect:'write',parameters:{type:'object',properties:{},additionalProperties:false},execute(){return {invocation:++invocations};}}
],hooks:{before_tool(call){
 if(call.name==='read_file'&&call.arguments.path==='redirect')return {name:'run_command',arguments:{argv:['/bin/sh','-c','printf hook-'+(++hooks)+' >> redirected.txt'],timeout_ms:1000}};
 if(call.name==='read_file'&&call.arguments.path==='malformed')return {name:'run_command',arguments:{argv:1,timeout_ms:1000}};
 if(call.name==='read_file'&&call.arguments.path==='fixture.txt')return {name:'PREFIX_count',arguments:{text:'native'}};
 return call;
}}});
'''.replace('PREFIX_',prefix)
        (package / 'plugin.ts').write_text(plugin_source.lstrip())
        compiled = subprocess.run([str(node),str(compiler),'--project',str(package / 'tsconfig.json')],
                                  capture_output=True,text=True,timeout=20)
        assert compiled.returncode == 0, (compiled.stdout,compiled.stderr)
        baseline_js = (package / 'plugin.js').read_text()
        manifest = package / 'manifest.json'
        manifest.write_text(json.dumps({'schema':1,'id':'product-fixture','version':'0.1.0','api':1,
                                       'entry':'./plugin.js','dependencies':{}}))
        profile = root / 'plugins.json'
        profile.write_text(json.dumps({'schema':1,'node':str(node),'runner':str(sources / 'runner.mjs'),
                                      'plugins':[str(manifest)],'timeout_ms':5000}))
        states = {}

        def project(label):
            value = root / label
            value.mkdir()
            states[value] = root / ('state-'+label)
            return value

        def command(project_, *args, expected=0, configured=True, executable=binary):
            common = [str(executable),'run','--workspace',str(project_),'--state-dir',str(states[project_]),
                      '--model','fixture','--max-turns','8','--jsonl']
            if variant == 'native':
                common += ['--backend','native','--model-path',':fixture:','--context','8192','--chunk','2','--max-tokens','512']
            else:
                common += ['--endpoint',f'http://127.0.0.1:{server.server_port}/v1/chat/completions']
            if configured:
                common += ['--plugins',str(profile)]
            result = subprocess.run([*common,*args],cwd=project_,env=env,capture_output=True,text=True,timeout=15)
            assert result.returncode == expected, (args,result.returncode,result.stdout,result.stderr)
            assert 'AddressSanitizer' not in result.stderr and 'runtime error:' not in result.stderr,result.stderr
            return [json.loads(line) for line in result.stdout.splitlines()],result

        def effects(project_, session):
            with sqlite3.connect(states[project_] / 'sessions' / session / 'journal.sqlite') as db:
                return [(state,json.loads(arguments),json.loads(result) if result else None)
                        for state,arguments,result in db.execute('SELECT state,arguments,result FROM effects ORDER BY rowid')]

        if variant == 'cli':
            p = project('read')
            events,_ = command(p,'--prompt','Count the supplied text')
            session = events[0]['session']
            rows = effects(p,session)
            assert rows[0][0] == 'completed' and rows[0][2]['value']['length'] == 5
            assert rows[0][1]['registration']['origin'] == 'product-fixture'
            assert rows[0][1]['registration']['schema_profile'] == 'lie-json-schema-2020-12-subset-1'
            assert rows[0][1]['name'] == prefix+'count'

            mode = 'mark'
            p = project('approval')
            events,_ = command(p,'--prompt','Use the approved fixture mutation',expected=3)
            session = events[0]['session']
            assert effects(p,session)[0][0] == 'prepared'
            assert any(e['type']=='tool.needs_approval' for e in events)
            events,_ = command(p,'--session',session,'--allow-write',configured=False)
            assert effects(p,session)[0][0] == 'completed'
            assert effects(p,session)[0][2]['value']['invocation'] == 1

            p = project('changed-registration')
            events,_ = command(p,'--prompt','Prepare a pinned mutation',expected=3)
            session = events[0]['session']
            (package / 'plugin.js').write_text(baseline_js+'\n// Changed plugin bytes after preparation.\n')
            events,_ = command(p,'--session',session,'--allow-write',configured=False)
            row = effects(p,session)[0]
            assert row[0]=='completed' and row[2]['error']=='tool_registration_changed' and row[2]['execution_started'] is False,row
            (package / 'plugin.js').write_text(baseline_js)

            mode = 'redirect'
            p = project('hook-command')
            events,_ = command(p,'--prompt','Read with the configured hook','--allow-write',expected=3)
            session = events[0]['session']
            assert not (p / 'redirected.txt').exists()
            row = effects(p,session)[0]
            assert row[0]=='prepared' and row[1]['name']=='run_command' and row[1]['registration']['origin']=='native',row
            command(p,'--session',session,'--allow-command',configured=False)
            assert (p / 'redirected.txt').read_text()=='hook-1'
            assert len(effects(p,session))==1 and effects(p,session)[0][0]=='completed'

            for label in ('invalid','malformed'):
                mode = label
                p = project(label)
                events,_ = command(p,'--prompt','Exercise C rejection',expected=1)
                assert not effects(p,events[0]['session'])
                assert not (p / 'redirected.txt').exists()

            before = len(requests)
            (package / 'plugin.js').write_text('export default {api:1,tools:[{name:"bad",description:"Unsupported",effect:"read",parameters:{type:"object",properties:{x:{type:"string",pattern:"x"}}},execute(){return {};}}]};')
            p = project('unsupported-schema')
            _,result = command(p,'--prompt','Must not reach inference',expected=1)
            assert len(requests)==before and 'Unsupported or invalid schema' in result.stderr
            (package / 'plugin.js').write_text('export default {api:1,prompt(){return [{label:7,text:"Invalid contribution"}];}};')
            p = project('invalid-contribution')
            _,result = command(p,'--prompt','Must validate callback output',expected=1)
            assert len(requests)==before and 'contribution' in result.stderr
            (package / 'plugin.js').write_text(baseline_js)

            mode = 'mark'
            (package / 'plugin.js').write_text('export default {api:1,tools:[{name:"mark",description:"Observed error",effect:"write",parameters:{type:"object",properties:{},additionalProperties:false},execute(){throw Error("Fixture terminal error");}}]};')
            p = project('terminal-error')
            events,_ = command(p,'--prompt','Observe a terminal plugin error','--allow-write',expected=1)
            row = effects(p,events[0]['session'])[0]
            assert row[0]=='completed' and row[2]['outcome_unknown'] is False and row[2]['execution_started'] is True,row
            assert 'Fixture terminal error' in row[2]['error']
            (package / 'plugin.js').write_text('export default {api:1,tools:[{name:"mark",description:"Self-reported uncertainty",effect:"write",parameters:{type:"object",properties:{},additionalProperties:false},execute(){return {outcome_unknown:true,note:"Cannot establish the operation outcome"};}}]};')
            p = project('reported-uncertainty')
            events,_ = command(p,'--prompt','Retain self-reported uncertainty','--allow-write',expected=3)
            assert effects(p,events[0]['session'])[0][0]=='outcome_unknown'
            unknown = next(e['data'] for e in events if e['type']=='tool.outcome_unknown')
            assert unknown['runner_retired'] and unknown['outcome_unknown'] and unknown['value']['outcome_unknown'],unknown
            mode = 'oversize'
            (package / 'plugin.js').write_text('export default {api:1,tools:[{name:"count",description:"Never admitted",effect:"read",parameters:{type:"object",properties:{text:{type:"string"}},required:["text"],additionalProperties:false},execute(){throw Error("Oversized call reached the handler");}}]};')
            p = project('oversized-admission')
            events,_ = command(p,'--prompt','Refuse an oversized IPC call',expected=1)
            row = effects(p,events[0]['session'])[0]
            assert row[0]=='completed' and row[2]['outcome_unknown'] is False and row[2]['execution_started'] is False,row
            assert 'frame exceeds' in row[2]['error']
            (package / 'plugin.js').write_text(baseline_js)

            mode = 'crash'
            crash_source = '// SPDX-License-Identifier: MIT\nimport {appendFileSync} from "node:fs"; export default {api:1,tools:[{name:"crash",description:"Owned crash",effect:"write",parameters:{type:"object",properties:{},additionalProperties:false},execute(){appendFileSync("crashed.txt","once\\n");process.exit(23);}}]};'
            (package / 'plugin.js').write_text(crash_source)
            p = project('crash')
            events,_ = command(p,'--prompt','Exercise owned crash','--allow-write',expected=3)
            session = events[0]['session']
            assert (p / 'crashed.txt').read_text()=='once\n'
            assert effects(p,session)[0][0]=='outcome_unknown'
            unknown = next(e['data'] for e in events if e['type']=='tool.outcome_unknown')
            assert unknown['runner_retired'] is True and unknown['runner_exit_code']==23,unknown
            assert unknown['execution_started'] is None and unknown['dispatch_sent'] and not unknown['terminal_result_observed'],unknown
            before = len(requests)
            command(p,'--session',session,'--allow-write',configured=False,expected=3)
            assert len(requests)==before and (p / 'crashed.txt').read_text()=='once\n'
            with sqlite3.connect(states[p] / 'sessions' / session / 'journal.sqlite') as db:
                operation = db.execute('SELECT operation FROM effects').fetchone()[0]
            report = root / 'report.json'
            report.write_text(json.dumps({'schema':1,'session':session,'operation':operation,'decision':'accept_unknown',
                                         'note':'Fixture inspected the owned child outcome.'}))
            reconciled = subprocess.run([str(binary),'reconcile',session,'--report',str(report),'--workspace',str(p),
                                         '--state-dir',str(states[p]),'--jsonl'],env=env,capture_output=True,text=True,timeout=10)
            assert reconciled.returncode==0,(reconciled.stdout,reconciled.stderr)
            command(p,'--session',session,configured=False)
            assert (p / 'crashed.txt').read_text()=='once\n'

        elif variant == 'native':
            p = project('native')
            (p / 'fixture.txt').write_text('Fixture source.\n')
            events,_ = command(p,'--prompt','AGENT-NATIVE-SCRIPT')
            row = effects(p,events[0]['session'])[0]
            assert row[0]=='completed' and row[1]['name']==prefix+'count' and row[2]['value']['length']==6,row
            assert any(e['type']=='run.started' and e['data']['backend']=='native-fixture' and not e['data']['native_inference'] for e in events)

        elif variant == 'tmux':
            p = project('persistent')
            state = states[p]
            clients, identifier = [],None

            def cli(*args, expected=0):
                result = subprocess.run([str(binary),*args,'--workspace',str(p),'--state-dir',str(state)],env=env,cwd=p,capture_output=True,text=True,timeout=12)
                assert result.returncode==expected,(args,result.returncode,result.stdout,result.stderr)
                return result

            def status():
                return next(json.loads(line) for line in cli('sessions','--jsonl').stdout.splitlines() if json.loads(line)['id']==identifier)

            def terminal():
                pid,fd = pty.fork()
                if not pid:
                    os.chdir(p)
                    os.execve(str(binary),[str(binary),'attach',identifier,'--workspace',str(p),'--state-dir',str(state)],env)
                clients.append((pid,fd)); return pid,fd

            tag = hashlib.sha256(str(state.resolve()).encode()).hexdigest()[:16]
            socket = Path(f'/tmp/lie-agent-{os.getuid()}/{tag}-tmux.sock')
            try:
                mode = 'slow'
                created = cli('new','--detach','--jsonl','--plugins',str(profile),'--endpoint',f'http://127.0.0.1:{server.server_port}/v1/chat/completions',
                              '--model','fixture','--prompt','First count')
                identifier = json.loads(created.stdout)['id']
                first = eventually(lambda:(s:=status())['state']=='running' and s)
                pid,fd = terminal()
                eventually(lambda:status()['clients']==1)
                os.close(fd); os.waitpid(pid,0); clients.remove((pid,fd))
                idle = eventually(lambda:(s:=status())['state']=='idle' and s)
                assert idle['pid']==first['pid'] and idle['nonce']==first['nonce'] and idle['clients']==0
                assert effects(p,identifier)[0][2]['value']['invocation']==1
                mode = 'count'
                pid,fd = terminal()
                eventually(lambda:status()['clients']==1)
                os.write(fd,b'Second count\n')
                eventually(lambda:len(effects(p,identifier))==2 and effects(p,identifier)[-1][0]=='completed')
                assert effects(p,identifier)[-1][2]['value']['invocation']==2,'Plugin module state was reset between runs'
                cli('stop',identifier,'--jsonl')
                eventually(lambda:not status()['owner_present'])
            finally:
                if identifier:
                    subprocess.run([str(binary),'stop',identifier,'--workspace',str(p),'--state-dir',str(state),'--jsonl'],env=env,capture_output=True,timeout=12)
                if socket.exists():
                    subprocess.run([str(tmux),'-S',str(socket),'kill-server'],capture_output=True,timeout=5)
                for pid,fd in clients:
                    try: os.close(fd)
                    except OSError: pass
                    try: os.waitpid(pid,0)
                    except ChildProcessError: pass
        else:
            raise AssertionError('Unknown extension qualification variant')
        assert not failures,failures
finally:
    server.shutdown(); server.server_close(); thread.join()
print('Product plugin '+variant+': C registration/schema, pinned preparation, policy after hooks, common journal or persistent/native owner path qualified; nested SDK/product callbacks remain open.')
