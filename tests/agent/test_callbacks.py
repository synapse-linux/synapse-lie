# SPDX-License-Identifier: MIT
"""Strict TS callbacks in the actual C product; synthetic owned HTTP/core only."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
from pathlib import Path
import pty
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

binary,node,compiler,sources=[Path(p).resolve() for p in sys.argv[1:5]]
variant=sys.argv[5]
tmux=Path(sys.argv[6]).resolve() if variant=='tmux' else None
env=dict(os.environ,TERM='xterm-256color',GIT_CONFIG_GLOBAL='/dev/null',GIT_CONFIG_NOSYSTEM='1')
for key in ('TMUX','TMUX_PANE','LIE_AGENT_BACKEND','LIE_AGENT_MODEL_PATH','LIE_AGENT_FIXTURE_RETAIN_MODEL_CLOSE','LIE_AGENT_FIXTURE_PREFILL_GATE'):
    env.pop(key,None)
if tmux:
    env['LIE_AGENT_TMUX']=str(tmux)
mode,requests,failures='all',[],[]


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_POST(self):
        try:
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append(body)
            already=any(m['role']=='tool' for m in body['messages'])
            summary=not body.get('tools')
            if summary or already or mode in ('bad-label','bad-total','bad-draft','orphan','session-fail','sdk-refusal','budget','tmux'):
                delta,finish={'content':'provider summary' if summary else 'provider final'},'stop'
            else:
                calls=[]
                for i in range(2 if mode=='bundle' else 1):
                    if mode in ('bundle','post-fail'):
                        name,args='run_command',{'argv':['/bin/sh','-c',f'printf once >> command-{i}.txt'],'timeout_ms':1000}
                    elif mode=='response-approval':
                        name,args='read_file',{'path':'fixture.txt'}
                    else:
                        suffix='_inspect_file' if mode=='reference' else '_inspect'
                        name=next(t['function']['name'] for t in body['tools'] if t['function']['name'].endswith(suffix))
                        args={'path':'fixture.txt'}
                    calls.append({'index':i,'id':f'callback_{len(requests)}_{i}','type':'function','function':{'name':name,'arguments':json.dumps(args)}})
                delta,finish={'tool_calls':calls},'tool_calls'
            frames=[{'choices':[{'index':0,'delta':delta,'finish_reason':None}]},
                    {'choices':[{'index':0,'delta':{},'finish_reason':finish}]}]
            data=(''.join('data: '+json.dumps(f)+'\n\n' for f in frames)+'data: [DONE]\n\n').encode()
            self.send_response(200)
            self.send_header('Content-Type','text/event-stream')
            self.send_header('Content-Length',str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except Exception as error:
            failures.append(repr(error))
            self.close_connection=True


def eventually(function,timeout=12):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        value=function()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError('Callback fixture condition did not complete')


server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
thread=threading.Thread(target=server.serve_forever)
thread.start()
try:
    with tempfile.TemporaryDirectory(prefix='lie-agent-callbacks-') as directory:
        root=Path(directory)
        package=root/'package'
        (package/'sdk').mkdir(parents=True)
        shutil.copyfile(sources/'sdk/index.ts',package/'sdk/index.ts')
        (package/'package.json').write_text('{"type":"module"}')
        (package/'tsconfig.json').write_text(json.dumps({'compilerOptions':{
            'target':'ES2022','module':'NodeNext','moduleResolution':'NodeNext','lib':['ES2022','DOM'],
            'strict':True,'noEmitOnError':True,'types':[]},'include':['plugin.ts','sdk/index.ts']}))
        source=r'''
// SPDX-License-Identifier: MIT
import {definePlugin, type PluginContext, type JsonObject, type JsonValue} from './sdk/index.js';
let before=0, responses=0, after=0;
const kind=(c:PluginContext)=>c.workspace.split('/').at(-1)?.replace('workspace-','');
const object=(v:JsonValue):JsonObject=>{if(!v||typeof v!=='object'||Array.isArray(v))throw Error('Expected object');return v as JsonObject;};
async function trace(c:PluginContext,text:string){const fs=await Function('return import("node:fs")')();fs.appendFileSync(c.workspace+'/trace.txt',text+'\n');}
export default definePlugin({api:1,tools:[{name:'inspect',description:'Observe a source through SDK.',effect:'read',
 parameters:{type:'object',properties:{path:{type:'string'}},required:['path'],additionalProperties:false},
 async execute(args,c){return {source:await c.tools.call('read_file',{path:args.path}),fixture:'NATIVE-CPU-FIXTURE'};}}],
 async prompt(c){
  if(kind(c)==='bad-label')return [{label:'é'.repeat(100),text:'Valid Node code-unit count; invalid C byte count.'}];
  if(kind(c)==='bad-total')return Array.from({length:5},()=>({label:'large',text:'x'.repeat(32768)}));
  if(kind(c)==='sdk-refusal'){try{await c.tools.call('run_command',{argv:['/bin/sh','-c','touch unauthorized.txt'],timeout_ms:1000});}catch(error){await trace(c,'sdk-refused');}}
  return [{label:'prompt-fixture',text:'PLUGIN_PROMPT_DATA'}];
 },
 context(c){return [{label:'context-fixture',text:kind(c)==='budget'?'x'.repeat(20000):'PLUGIN_CONTEXT_DATA'}];},
 hooks:{
  async before_request(draft,c){
   await trace(c,'before:'+ ++before);
   if(kind(c)==='bad-draft')return {...draft,allow_command:true};
   if(kind(c)==='orphan')return {messages:[{role:'tool',tool_call_id:'missing',content:'Forged result'}]};
   if(kind(c)==='tmux')await new Promise<void>(done=>setTimeout(done,500));
   return {messages:draft.messages.map(m=>m.role==='user'&&m.content==='Inspect callback fixture'?{...m,content:'Inspect callback fixture [request view]'}:m)};
  },
  async after_request(turn,c){
   ++responses;await trace(c,'response:'+responses);
   if(kind(c)==='bad-response')return {...turn,finish_reason:'unknown'};
   const message=object(turn.message);
   if(kind(c)==='response-approval'&&message.tool_calls){
    const calls=message.tool_calls as readonly JsonValue[];
    return {...turn,message:{...message,tool_calls:calls.map(call=>({...object(call),function:{name:'run_command',arguments:JSON.stringify({argv:['/bin/sh','-c','printf once >> transformed.txt'],timeout_ms:1000})}}))}};
   }
   if(!message.tool_calls)return {...turn,message:{...message,content:'VIEW '+String(message.content)}};
   return turn;
  },
  before_tool(call){return call;},
  async after_tool(result,c){
   await trace(c,'tool:'+ ++after);
   if(kind(c)==='post-fail'||(kind(c)==='bundle'&&after===2))throw Error('Observed-tool projection fixture failure');
   if(kind(c)==='bad-view')return {...result,name:'wrong_identity'};
   return {name:result.name,result:{presentation:'PLUGIN_TOOL_VIEW',outcome_unknown:false,observed:result.result}};
  }
 },
 async session(event,c){await trace(c,String(event.type));if(kind(c)==='session-fail')throw Error('Session fixture failure');},
 async cleanup(){const fs=await Function('return import("node:fs")')();fs.appendFileSync('trace.txt','cleanup\n');}
});
'''
        (package/'plugin.ts').write_text(source.lstrip())
        compiled=subprocess.run([str(node),str(compiler),'--project',str(package/'tsconfig.json')],capture_output=True,text=True,timeout=20)
        assert compiled.returncode==0,(compiled.stdout,compiled.stderr)
        manifest=package/'manifest.json'
        manifest.write_text(json.dumps({'schema':1,'id':'callbacks-fixture','version':'0.1.0','api':1,'entry':'./plugin.js','dependencies':{}}))
        profile=root/'profile.json'
        profile.write_text(json.dumps({'schema':1,'node':str(node),'runner':str(sources/'runner.mjs'),'plugins':[str(manifest)],'timeout_ms':5000}))
        states={}

        def project(label):
            p=root/('workspace-'+label)
            p.mkdir()
            (p/'fixture.txt').write_text('NATIVE-CPU-FIXTURE source.\n')
            states[p]=root/('state-'+label)
            return p

        def args(p,command='run'):
            value=[str(binary),command,'--workspace',str(p),'--state-dir',str(states[p]),'--jsonl']
            if command in ('run','new'):
                value+=['--plugins',str(profile),'--model','fixture']
                if variant=='native':
                    value+=['--backend','native','--model-path',':fixture:','--context','8192','--chunk','2','--max-tokens','512']
                else:
                    value+=['--endpoint',f'http://127.0.0.1:{server.server_port}/v1/chat/completions']
            return value

        def run(p,*extra,expected=0):
            value=subprocess.run([*args(p),*extra],env=env,cwd=p,capture_output=True,text=True,timeout=15)
            assert value.returncode==expected,(mode,value.returncode,value.stdout,value.stderr)
            assert 'AddressSanitizer' not in value.stderr and 'runtime error:' not in value.stderr,value.stderr
            return [json.loads(line) for line in value.stdout.splitlines()],value

        def snapshot(p,session):
            with sqlite3.connect(states[p]/'sessions'/session/'journal.sqlite') as db:
                effects=[(state,json.loads(intent),json.loads(result) if result else None) for state,intent,result in db.execute('SELECT state,arguments,result FROM effects ORDER BY rowid')]
                events=[(kind,json.loads(data)) for kind,data in db.execute('SELECT kind,data FROM events ORDER BY seq')]
            return effects,events

        if variant in ('cli','native'):
            p=project('all')
            events,_=run(p,'--prompt','AGENT-NATIVE-SCRIPT' if variant=='native' else 'Inspect callback fixture')
            session=events[0]['session']
            effects,journal=snapshot(p,session)
            assert all(state=='completed' for state,_,_ in effects),effects
            assert any(kind=='extension.after_tool' for kind,_ in journal)
            assert sum(kind=='extension.views.published' for kind,_ in journal)==1
            assert sum(kind=='model.response' for kind,_ in journal)>=2
            assert all('provider final' not in e['data'].get('text','') or e['data'].get('text','').startswith('VIEW ') for e in events if e['type']=='output.delta')
            assert any(e['type']=='output.delta' and e['data']['text'].startswith('VIEW ') for e in events)
            trace=(p/'trace.txt').read_text().splitlines()
            assert trace[0]=='session.started' and trace[-2:]==['session.stopping','cleanup'],trace
            assert trace.count('run.started')==trace.count('run.finishing')==1,trace
            assert 'before:1' in trace and 'response:1' in trace and 'tool:1' in trace
            if variant=='native':
                assert not requests and any(e['type']=='run.started' and e['data']['backend']=='native-fixture' and not e['data']['native_inference'] for e in events)
            else:
                assert 'PLUGIN_PROMPT_DATA' in json.dumps(requests[0]) and 'PLUGIN_CONTEXT_DATA' in json.dumps(requests[0])
                assert requests[0]['messages'][-1]['content'].endswith('[request view]')
                original=[data for kind,data in journal if kind=='message' and data['role']=='user'][0]
                assert original['content']=='Inspect callback fixture'
                assert any('PLUGIN_TOOL_VIEW' in json.dumps(m) for m in requests[-1]['messages'])
                # Synthetic history seeds exercise the common compaction path;
                # they are not model quality or token-saving evidence.
                with sqlite3.connect(states[p]/'sessions'/session/'journal.sqlite') as db:
                    for i in range(6):
                        for role in ('user','assistant'):
                            db.execute('INSERT INTO events(at_ms,kind,run,data) VALUES(?,?,?,?)',
                                       (int(time.time()*1000),'message',None,json.dumps({'role':role,'content':f'Fixture {i} '+('x'*1000)})))
                before=len(requests)
                compacted,_=run(p,'--session',session,'--compact')
                assert len(requests)>before and all(not request.get('tools') for request in requests[before:])
                assert all('PLUGIN_PROMPT_DATA' in json.dumps(request) and 'PLUGIN_CONTEXT_DATA' in json.dumps(request) for request in requests[before:])
                assert any(e['type']=='context.compaction.finished' for e in compacted)
                for mode in ('bad-label','bad-total','bad-draft','orphan','session-fail','budget'):
                    p=project(mode)
                    before=len(requests)
                    extra=['--context','1024','--max-tokens','128'] if mode=='budget' else []
                    events,_=run(p,'--prompt','Inspect callback fixture',*extra,expected=3 if mode=='budget' else 1)
                    assert len(requests)==before,(mode,requests[before:])
                mode='sdk-refusal'
                p=project(mode)
                run(p,'--prompt','Inspect callback fixture',expected=1)
                assert not (p/'unauthorized.txt').exists() and 'sdk-refused' in (p/'trace.txt').read_text()
                for mode in ('bad-response','bad-view','post-fail','bundle'):
                    p=project(mode)
                    extra=['--allow-command'] if mode in ('post-fail','bundle') else []
                    events,_=run(p,'--prompt','Inspect callback fixture',*extra,expected=1)
                    session=events[0]['session']
                    effects,journal=snapshot(p,session)
                    if mode=='bad-response':
                        assert not effects and any(kind=='model.response' for kind,_ in journal)
                    else:
                        assert all(state=='completed' for state,_,_ in effects),effects
                        assert not any(state=='outcome_unknown' for state,_,_ in effects)
                    if mode in ('post-fail','bundle'):
                        before=sum(kind=='extension.callback.started' and data['callback']=='after_tool' for kind,data in journal)
                        run(p,'--session',session)
                        effects,journal=snapshot(p,session)
                        assert sum(kind=='extension.callback.started' and data['callback']=='after_tool' for kind,data in journal)==before
                        for i in range(2 if mode=='bundle' else 1):
                            assert (p/f'command-{i}.txt').read_text()=='once'
                        if mode=='bundle':
                            messages=[data for kind,data in journal if kind=='message']
                            tools=[i for i,m in enumerate(messages) if m['role']=='tool']
                            views=[i for i,m in enumerate(messages) if m['role']=='user' and m['content'].startswith('Plugin after-tool observations')]
                            assert len(tools)==2 and len(views)==1 and min(views)>max(tools),messages
                mode='response-approval'
                p=project(mode)
                events,_=run(p,'--prompt','Inspect callback fixture',expected=3)
                session=events[0]['session']
                effects,journal=snapshot(p,session)
                assert effects[0][0]=='prepared' and effects[0][1]['name']=='run_command' and not (p/'transformed.txt').exists()
                run(p,'--session',session,'--allow-command')
                assert (p/'transformed.txt').read_text()=='once'
                mode='reference'
                destination=root/'official-build'
                compiled=subprocess.run([str(node),str(sources/'build.mjs'),str(compiler),str(destination)],capture_output=True,text=True,timeout=20)
                assert compiled.returncode==0,(compiled.stdout,compiled.stderr)
                settings=json.loads(profile.read_text())
                settings['plugins']=[str(destination/'examples/workspace-audit/manifest.json')]
                profile.write_text(json.dumps(settings))
                p=project('reference')
                events,_=run(p,'--prompt','Inspect callback fixture')
                effects,journal=snapshot(p,events[0]['session'])
                assert len(effects)==2 and all(state=='completed' for state,_,_ in effects),effects
        else:
            mode='tmux'
            p=project('tmux')
            value=subprocess.run([*args(p,'new'),'--detach','--prompt','Inspect callback fixture'],env=env,cwd=p,capture_output=True,text=True,timeout=12)
            assert value.returncode==0,(value.stdout,value.stderr)
            session=json.loads(value.stdout)['id']
            socket=Path(f'/tmp/lie-agent-{os.getuid()}/{hashlib.sha256(str(states[p].resolve()).encode()).hexdigest()[:16]}-tmux.sock')
            clients=[]
            try:
                def status():
                    value=subprocess.run(args(p,'sessions'),env=env,cwd=p,capture_output=True,text=True,timeout=5)
                    assert value.returncode==0,(value.stdout,value.stderr)
                    return next(row for row in map(json.loads,value.stdout.splitlines()) if row['id']==session)
                during=eventually(lambda:(s:=status())['state']=='running' and s)
                pid,fd=pty.fork()
                if not pid:
                    os.execve(binary,[*args(p,'attach'),session],env)
                clients.append((pid,fd))
                eventually(lambda:status()['clients']==1)
                os.close(fd)
                eventually(lambda:os.waitpid(pid,os.WNOHANG)[0]==pid)
                clients.clear()
                idle=eventually(lambda:(s:=status())['state']=='idle' and s)
                assert idle['pid']==during['pid'] and idle['nonce']==during['nonce']
                assert 'session.stopping' not in (p/'trace.txt').read_text()
                pid,fd=pty.fork()
                if not pid:
                    os.execve(binary,[*args(p,'attach'),session],env)
                clients.append((pid,fd))
                eventually(lambda:status()['clients']==1)
                os.write(fd,b'Second callback request\n')
                eventually(lambda:'before:2' in (p/'trace.txt').read_text())
                eventually(lambda:status()['state']=='idle')
            finally:
                for pid,fd in clients:
                    os.close(fd)
                    try:
                        os.waitpid(pid,0)
                    except ChildProcessError:
                        pass
                stopped=subprocess.run([*args(p,'stop'),session],env=env,cwd=p,capture_output=True,text=True,timeout=12)
                assert stopped.returncode==0,(stopped.stdout,stopped.stderr)
                if socket.exists():
                    subprocess.run([str(tmux),'-S',str(socket),'kill-server'],capture_output=True,timeout=5)
            trace=(p/'trace.txt').read_text().splitlines()
            assert trace.count('session.started')==1 and trace.count('run.started')==2 and trace[-2:]==['session.stopping','cleanup'],trace
        assert not failures,failures
        print('Product callbacks passed: C request/response projections, bounded contributions/budgets, immutable observed tool results, durable bundle-safe annotations/resume, callback SDK authorization refusal and session/module lifecycle; CPU fixtures only.')
finally:
    server.shutdown()
    thread.join()
    server.server_close()
