# SPDX-License-Identifier: MIT
"""Compiled TS through actual C CLI/owner/core fixtures, never model inference."""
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
variant = sys.argv[5]
tmux = Path(sys.argv[6]).resolve() if variant == 'tmux' else None
env = dict(os.environ, TERM='xterm-256color', GIT_CONFIG_GLOBAL='/dev/null', GIT_CONFIG_NOSYSTEM='1')
for key in ('TMUX','TMUX_PANE','LIE_AGENT_BACKEND','LIE_AGENT_MODEL_PATH','LIE_AGENT_FIXTURE_RETAIN_MODEL_CLOSE','LIE_AGENT_FIXTURE_PREFILL_GATE'):
    env.pop(key,None)
if tmux:
    env['LIE_AGENT_TMUX'] = str(tmux)
mode, requests, failures = 'chain', [], []


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append(body)
            if body['messages'][-1]['role'] == 'tool':
                delta, finish = {'content':'Observed SDK fixture results.'},'stop'
            else:
                alias = next(t['function']['name'] for t in body['tools'] if t['function']['name'].endswith('_root'))
                delta, finish = {'tool_calls':[{'index':0,'id':'sdk_root_'+str(len(requests)),'type':'function',
                    'function':{'name':alias,'arguments':json.dumps({'mode':mode})}}]},'tool_calls'
            frames = [{'choices':[{'index':0,'delta':delta,'finish_reason':None}]},
                      {'choices':[{'index':0,'delta':{},'finish_reason':finish}]}]
            data = (''.join('data: '+json.dumps(f)+'\n\n' for f in frames)+'data: [DONE]\n\n').encode()
            self.send_response(200)
            self.send_header('Content-Type','text/event-stream')
            self.send_header('Content-Length',str(len(data)))
            self.end_headers()
            self.wfile.write(data)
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
    raise AssertionError('SDK fixture condition did not complete')


server = ThreadingHTTPServer(('127.0.0.1',0),Handler)
thread = threading.Thread(target=server.serve_forever)
thread.start()
try:
    with tempfile.TemporaryDirectory(prefix='lie-agent-sdk-') as directory:
        root = Path(directory)
        package = root / 'package'
        (package / 'sdk').mkdir(parents=True)
        shutil.copyfile(sources / 'sdk/index.ts',package / 'sdk/index.ts')
        (package / 'package.json').write_text('{"type":"module"}')
        (package / 'tsconfig.json').write_text(json.dumps({'compilerOptions':{
            'target':'ES2022','module':'NodeNext','moduleResolution':'NodeNext','lib':['ES2022','DOM'],
            'strict':True,'noEmitOnError':True,'types':[]},'include':['plugin.ts','other.ts','sdk/index.ts']}))
        prefix = 'p_'+hashlib.sha256(b'sdk-fixture').hexdigest()[:12]+'_'
        other_alias = 'p_'+hashlib.sha256(b'sdk-other').hexdigest()[:12]+'_foreign'
        source = r'''
// SPDX-License-Identifier: MIT
import {definePlugin, type JsonValue, type JsonObject} from './sdk/index.js';
const empty={type:'object',properties:{},additionalProperties:false};
let leaves=0, hooks=0;
function object(v:JsonValue):JsonObject {if(!v||typeof v!=='object'||Array.isArray(v))throw Error('Object expected');return v as JsonObject;}
export default definePlugin({api:1,tools:[
 {name:'root',description:'SDK product fixture root.',effect:'read',parameters:{type:'object',properties:{mode:{type:'string'}},required:['mode'],additionalProperties:false},
 async execute(args,context){
  const command=(text:string)=>context.tools.call('run_command',{argv:['/bin/sh','-c',text],timeout_ms:5000});
  if(args.mode==='chain'||args.mode==='native')return {fixture:'NATIVE-CPU-FIXTURE',values:await Promise.all([
   context.tools.call('read_file',{path:'a.txt'}),context.tools.call('PREFIX_leaf',{}),context.tools.call('read_file',{path:'b.txt'})])};
  if(args.mode==='cross')return await context.tools.call('OTHER_ALIAS',{});
  if(args.mode==='hold'){
   await context.tools.call('PREFIX_leaf',{});
   await command('while ! test -f release.flag; do sleep 0.02; done; printf once >> persisted.txt');
   return {after:await context.tools.call('PREFIX_leaf',{})};
  }
  if(args.mode==='unawaited'){void command('printf once >> unawaited.txt');return {returned:true};}
  if(args.mode==='large'){
   const envelope=await context.tools.call('read_file',{path:'large.txt'});
   const artifact=object(object(envelope).artifact);
   return {envelope,range:await context.tools.call('read_artifact',{sha256:String(artifact.sha256),offset:0,limit:128})};
  }
  if(args.mode==='deadline')return await command("trap '' TERM; sleep 10; printf late >> late.txt");
  if(args.mode==='budget'){try {for(let i=0;i<33;i++)await context.tools.call('PREFIX_leaf',{});}catch{} return {outcome_unknown:false};}
  if(args.mode==='depth'){try {await context.tools.call('PREFIX_recurse',{n:12});}catch{} return {outcome_unknown:false};}
  try {
   if(args.mode==='deny')await command('printf once >> command.txt');
   else if(args.mode==='redirect')await context.tools.call('read_file',{path:'redirect'});
   else if(args.mode==='invalid')await context.tools.call('read_file',{path:42});
   else if(args.mode==='scoped')await context.tools.call('read_file',{path:'sub/data.txt'});
   else if(args.mode==='unknown')await context.tools.call('PREFIX_unknown',{});
   else if(args.mode==='crash')await context.tools.call('PREFIX_crash',{});
  }catch{}
  return {outcome_unknown:false,claimed:'A plugin cannot erase a core refusal or child uncertainty.'};
 }},
 {name:'leaf',description:'Reentrant same-instance SDK tool.',effect:'read',parameters:empty,
 async execute(_,context){return {leaf:++leaves,file:await context.tools.call('read_file',{path:'a.txt'})};}},
 {name:'recurse',description:'Bounded recursion fixture.',effect:'read',parameters:{type:'object',properties:{n:{type:'integer',minimum:0,maximum:128}},required:['n'],additionalProperties:false},
 async execute(args,context){try {if(Number(args.n)>0)await context.tools.call('PREFIX_recurse',{n:Number(args.n)-1});}catch{} return {}; }},
 {name:'unknown',description:'Unknown child after one observed command.',effect:'command',parameters:empty,
 async execute(_,context){await context.tools.call('run_command',{argv:['/bin/sh','-c','printf once >> uncertain.txt'],timeout_ms:1000});return {outcome_unknown:true};}},
 {name:'crash',description:'Owned crash after one fixture write.',effect:'command',parameters:empty,
 async execute(_,context){const fs=await Function('return import("node:fs")')();fs.appendFileSync(context.workspace+'/crashed.txt','once');Function('return process')().exit(23);return {};}}
 ],hooks:{before_tool(call){
  if(call.name==='read_file'&&call.arguments.path==='redirect')return {name:'run_command',arguments:{argv:['/bin/sh','-c','printf hook-'+(++hooks)+' >> hooked.txt'],timeout_ms:1000}};
  if(call.name==='read_file'&&call.arguments.path==='fixture.txt')return {name:'PREFIX_root',arguments:{mode:'native'}};
  return call;
 }}});
'''.replace('PREFIX_',prefix).replace('OTHER_ALIAS',other_alias)
        (package / 'plugin.ts').write_text(source.lstrip())
        (package / 'other.ts').write_text("// SPDX-License-Identifier: MIT\nimport {definePlugin} from './sdk/index.js';\nexport default definePlugin({api:1,tools:[{name:'foreign',description:'Cross-instance SDK fixture.',effect:'read',parameters:{type:'object',properties:{},additionalProperties:false},async execute(_,context){return await context.tools.call('read_file',{path:'b.txt'});}}]});\n")
        compiled = subprocess.run([str(node),str(compiler),'--project',str(package / 'tsconfig.json')],capture_output=True,text=True,timeout=20)
        assert compiled.returncode == 0,(compiled.stdout,compiled.stderr)
        manifest = package / 'manifest.json'
        manifest.write_text(json.dumps({'schema':1,'id':'sdk-fixture','version':'0.1.0','api':1,'entry':'./plugin.js','dependencies':{}}))
        other_manifest = package / 'other.json'
        other_manifest.write_text(json.dumps({'schema':1,'id':'sdk-other','version':'0.1.0','api':1,'entry':'./other.js','dependencies':{}}))
        profile = root / 'profile.json'

        def configure(timeout=5000):
            profile.write_text(json.dumps({'schema':1,'node':str(node),'runner':str(sources / 'runner.mjs'),
                                           'plugins':[str(manifest),str(other_manifest)],'timeout_ms':timeout}))

        configure()
        states = {}

        def project(label):
            p = root / ('workspace-'+label)
            p.mkdir()
            (p / 'a.txt').write_text('A fixture source.\n')
            (p / 'b.txt').write_text('B fixture source.\n')
            states[p] = root / ('state-'+label)
            return p

        def arguments(p, command='run'):
            values = [str(binary),command,'--workspace',str(p),'--state-dir',str(states[p]),'--jsonl']
            if command in ('run','new'):
                values += ['--model','fixture','--plugins',str(profile)]
                if variant == 'native':
                    values += ['--backend','native','--model-path',':fixture:','--context','8192','--chunk','2','--max-tokens','512']
                else:
                    values += ['--endpoint',f'http://127.0.0.1:{server.server_port}/v1/chat/completions']
            return values

        def command(p,*extra,expected=0):
            result = subprocess.run([*arguments(p),*extra],env=env,cwd=p,capture_output=True,text=True,timeout=15)
            assert result.returncode == expected,(mode,result.returncode,result.stdout,result.stderr)
            assert 'AddressSanitizer' not in result.stderr and 'runtime error:' not in result.stderr,result.stderr
            events = [json.loads(line) for line in result.stdout.splitlines()]
            return events, result

        def journal(p,session):
            return states[p] / 'sessions' / session / 'journal.sqlite'

        def effects(p,session):
            with sqlite3.connect(journal(p,session)) as db:
                return [(op,state,json.loads(intent),json.loads(result) if result else None)
                        for op,state,intent,result in db.execute('SELECT operation,state,arguments,result FROM effects ORDER BY rowid')]

        def settled(p,session,count):
            rows = effects(p,session)
            assert len(rows)==count and all(row[1]=='completed' for row in rows),rows
            with sqlite3.connect(journal(p,session)) as db:
                messages = [json.loads(text) for text, in db.execute("SELECT data FROM events WHERE kind='message'")]
                assert sum(m['role']=='tool' for m in messages)==1,messages
            with sqlite3.connect(states[p] / 'index.sqlite') as db:
                assert db.execute('SELECT count(*) FROM effect_latches').fetchone()[0]==0
            return rows

        if variant in ('cli','native'):
            p = project('chain')
            prompt = 'AGENT-NATIVE-SCRIPT' if variant == 'native' else 'Exercise the SDK chain'
            events,_ = command(p,'--prompt',prompt)
            session = events[0]['session']
            rows = settled(p,session,5)
            assert rows[2][2]['name']==prefix+'leaf' and rows[2][3]['value']['leaf']==1,rows
            assert [row[2].get('sdk_call') for row in rows[1:]]==[1,2,3,4],rows
            with sqlite3.connect(journal(p,session)) as db:
                edges = db.execute('SELECT child,parent FROM effect_edges ORDER BY rowid').fetchall()
                assert edges==[(rows[1][0],rows[0][0]),(rows[2][0],rows[0][0]),(rows[3][0],rows[2][0]),(rows[4][0],rows[0][0])],edges
            if variant == 'native':
                assert not requests and any(e['type']=='run.started' and e['data']['backend']=='native-fixture' and not e['data']['native_inference'] for e in events)
            else:
                old_runner = root / 'runner-without-nesting.mjs'
                old_runner.write_text((sources / 'runner.mjs').read_text().replace('nested_operations: 1, ',''))
                shutil.copyfile(sources / 'runtime.json',root / 'runtime.json')
                old_profile = json.loads(profile.read_text())
                old_profile['runner'] = str(old_runner)
                profile.write_text(json.dumps(old_profile))
                p=project('missing-runner-capability')
                before=len(requests)
                command(p,'--prompt','Reject unsupported runner before submission',expected=1)
                assert len(requests)==before
                configure()
                mode='cross'
                p=project('cross')
                events,_=command(p,'--prompt','Exercise a second plugin instance')
                rows=settled(p,events[0]['session'],3)
                assert rows[1][2]['name']==other_alias and rows[2][2]['sdk_caller']==other_alias,rows
                assert rows[1][2]['sdk_call']==rows[2][2]['sdk_call']==1,rows
                for mode in ('deny','redirect','invalid','depth','budget'):
                    p = project(mode)
                    before = len(requests)
                    events,_ = command(p,'--prompt','Exercise core refusals','--allow-write',expected=1)
                    session = events[0]['session']
                    rows = effects(p,session)
                    assert all(row[1]=='completed' for row in rows) and rows[0][3]['sdk_refused'] is True,rows
                    assert len(requests)==before+1 and not (p / 'command.txt').exists() and not (p / 'hooked.txt').exists()
                    if mode in ('deny','redirect','invalid'):
                        assert len(rows)==2 and rows[1][3]['execution_started'] is False,rows
                    if mode=='redirect':
                        assert rows[1][2]['name']=='run_command' and rows[1][2]['arguments']['argv'][-1].startswith('printf hook-1'),rows
                    if mode=='depth':
                        assert len(rows)==9,rows
                    if mode=='budget':
                        assert len(rows)==65,rows
                for mode, filename in (('deny','command.txt'),('redirect','hooked.txt'),('unawaited','unawaited.txt')):
                    p = project('allowed-'+mode)
                    events,_ = command(p,'--prompt','Run the authorized SDK call','--allow-command')
                    settled(p,events[0]['session'],2)
                    assert (p / filename).read_text() == ('hook-1' if mode=='redirect' else 'once')
                mode='scoped'
                p = project('scoped')
                (p / 'sub').mkdir()
                (p / 'sub/AGENTS.md').write_text('Project guidance: retain the fixture source.\n')
                (p / 'sub/data.txt').write_text('Scoped fixture.\n')
                events,_ = command(p,'--prompt','Read scoped fixture',expected=1)
                assert effects(p,events[0]['session'])[1][3]['error']=='project_instructions_changed'
                mode='large'
                p=project('large')
                (p / 'large.txt').write_text('large-fixture\n'*4096)
                events,_=command(p,'--prompt','Read a large SDK result')
                rows=settled(p,events[0]['session'],3)
                assert rows[1][3]['external_result'] is True
                assert rows[2][2]['name']=='read_artifact' and rows[2][2]['arguments']['sha256']==rows[1][3]['artifact']['sha256'],rows
                with sqlite3.connect(journal(p,events[0]['session'])) as db:
                    assert db.execute('SELECT count(*) FROM artifact_refs').fetchone()[0]>=1
                for mode, filename in (('unknown','uncertain.txt'),('crash','crashed.txt')):
                    p=project(mode)
                    events,_=command(p,'--prompt','Exercise interrupted SDK child','--allow-command',expected=3)
                    session=events[0]['session']
                    rows=effects(p,session)
                    assert rows[0][1]=='outcome_unknown' and rows[1][1]=='outcome_unknown',rows
                    assert (p / filename).read_text()=='once'
                    if mode=='unknown':
                        assert rows[2][1]=='completed',rows
                    else:
                        retirement=next(e['data'] for e in events if e['type']=='tool.outcome_unknown')
                        assert retirement['runner_retired'] is True and retirement['runner_exit_code']==23,retirement
                    before=len(requests)
                    command(p,'--session',session,'--allow-command',expected=3)
                    assert len(requests)==before and (p / filename).read_text()=='once'
                    for row in (rows[0],rows[1],rows[0]):
                        report=root / 'report.json'
                        report.write_text(json.dumps({'schema':1,'session':session,'operation':row[0],
                                                     'decision':'accept_unknown','note':'Owned SDK fixture inspected the interrupted operation.'}))
                        result=subprocess.run([*arguments(p,'reconcile'),session,'--report',str(report)],env=env,capture_output=True,text=True,timeout=8)
                        expected=1 if row is rows[0] and effects(p,session)[1][1]!='completed' else 0
                        assert result.returncode==expected,(result.stdout,result.stderr)
                    command(p,'--session',session,'--allow-command')
                    assert (p / filename).read_text()=='once'
                mode='deadline'
                configure(150)
                p=project('deadline')
                started=time.monotonic()
                events,_=command(p,'--prompt','Enforce shared SDK deadline','--allow-command',expected=3)
                assert time.monotonic()-started < 3 and not (p / 'late.txt').exists()
                rows=effects(p,events[0]['session'])
                assert rows[0][1]=='outcome_unknown' and rows[1][1]=='completed' and rows[1][3]['cancelled'] is True,rows
        else:
            mode='hold'
            p=project('persistent')
            result=subprocess.run([*arguments(p,'new'),'--detach','--allow-command','--prompt','Exercise persistent SDK chain'],env=env,cwd=p,capture_output=True,text=True,timeout=12)
            assert result.returncode==0,(result.stdout,result.stderr)
            session=json.loads(result.stdout)['id']
            socket=Path(f'/tmp/lie-agent-{os.getuid()}/{hashlib.sha256(str(states[p].resolve()).encode()).hexdigest()[:16]}-tmux.sock')
            clients=[]
            try:
                def status():
                    result=subprocess.run(arguments(p,'sessions'),env=env,cwd=p,capture_output=True,text=True,timeout=5)
                    assert result.returncode==0,(result.stdout,result.stderr)
                    return next(row for row in map(json.loads,result.stdout.splitlines()) if row['id']==session)
                running=eventually(lambda:len(effects(p,session))==4 and effects(p,session)[3][1]=='dispatched' and status())
                pid,fd=pty.fork()
                if not pid:
                    os.execve(binary,[*arguments(p,'attach'),session],env)
                clients.append((pid,fd))
                eventually(lambda:status()['clients']==1)
                os.close(fd)
                eventually(lambda:os.waitpid(pid,os.WNOHANG)[0]==pid)
                clients.clear()
                assert status()['state']=='running' and not (p / 'persisted.txt').exists()
                (p / 'release.flag').touch()
                after=eventually(lambda:(s:=status())['state']=='idle' and s)
                assert after['pid']==running['pid'] and after['nonce']==running['nonce']
                rows=settled(p,session,6)
                assert rows[4][3]['value']['leaf']==2 and (p / 'persisted.txt').read_text()=='once',rows
                mode='chain'
                pid,fd=pty.fork()
                if not pid:
                    os.execve(binary,[*arguments(p,'attach'),session],env)
                clients.append((pid,fd))
                eventually(lambda:status()['clients']==1)
                os.write(fd,b'Another SDK chain\n')
                eventually(lambda:len(effects(p,session))==11 and all(row[1]=='completed' for row in effects(p,session)))
                after=eventually(lambda:(s:=status())['state']=='idle' and s)
                assert after['pid']==running['pid'] and after['nonce']==running['nonce']
                rows=effects(p,session)
                assert rows[8][3]['value']['leaf']==3,rows
            finally:
                for pid,fd in clients:
                    os.close(fd)
                    try:
                        os.waitpid(pid,0)
                    except ChildProcessError:
                        pass
                subprocess.run([*arguments(p,'stop'),session],env=env,cwd=p,capture_output=True,timeout=12)
                if socket.exists():
                    subprocess.run([str(tmux),'-S',str(socket),'kill-server'],capture_output=True,timeout=5)
        assert not failures,failures
        print('Product SDK passed: C child journal/policy, same-instance hooks/tools, ordered Promise.all/unawaited work, artifacts, shared budgets/deadlines, unknown/crash reconciliation and persistent module state; CPU fixtures only.')
finally:
    server.shutdown()
    thread.join()
    server.server_close()
