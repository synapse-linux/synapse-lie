# SPDX-License-Identifier: MIT
"""Run the retained original Q4 tasks followed by eight concurrent tool requests through an owned loopback server."""
from concurrent.futures import ThreadPoolExecutor
import http.client
from threading import Barrier
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

HOST='127.0.0.1'
MODEL='g01-original-qwen'

def write(path,value):
    with path.open('x') as out:
        json.dump(value,out,sort_keys=True,indent=2)
        out.write('\n')

def request(port,path,body=None):
    connection=http.client.HTTPConnection(HOST,port,timeout=100 if body else 1)
    try:
        if body is None:
            connection.request('GET',path)
        else:
            connection.request('POST',path,json.dumps(body),{'Content-Type':'application/json'})
        response=connection.getresponse()
        return response.status,json.loads(response.read(2*1024*1024))
    finally:
        connection.close()

def fixture():
    passage=''.join(f'Log entry {n}: the lamps are blue, the gate is open, and the river is quiet.\n'
                    for n in range(130))
    cases={
        'exact_recall':dict(messages=[{'role':'user','content':
            'Record the case label VIOLET-42.\n'+passage+
            'Return the case label exactly. Output only the label, with no punctuation around it.'}]),
        'structured_math':dict(messages=[{'role':'user','content':
            'There are 17 boxes containing 23 brass washers each. Remove 29 individual washers.\n'+passage+
            'Answer only with a JSON object with the single key remaining and its integer value.'}]),
        'typed_tool':dict(messages=[{'role':'user','content':
            'The warehouse record to look up is 731.\n'+passage+
            'Call inventory_read for that record. Do not invent its value.'}],
            tools=[{'type':'function','function':{'name':'inventory_read',
                'description':'Read one inventory record by integer ID.',
                'parameters':{'type':'object','properties':{'id':{'type':'integer'}},'required':['id']}}}],
            tool_choice={'type':'function','function':{'name':'inventory_read'}}),
    }
    return {key:dict(model=MODEL,max_tokens=96,temperature=0,stream=False,**body) for key,body in cases.items()}

def cohort(port,body):
    start=Barrier(8,timeout=10)
    def submit(index):
        start.wait()
        status,output=request(port,'/v1/chat/completions',body)
        return 'peer'+str(index),dict(input=body,status=status,output=output)
    with ThreadPoolExecutor(max_workers=8) as clients:
        return dict(clients.map(submit,range(8)))

def run(server,weights,basename,api,management,mode):
    assert mode in ('ar','mtp')
    API,MANAGEMENT=int(api),int(management)
    assert API!=MANAGEMENT and min(API,MANAGEMENT)>=32768
    out=Path(basename)
    argv=[server,'--host',HOST,'--management-host',HOST,'--port',str(API),
          '--management-port',str(MANAGEMENT),'--model',weights,'--model-id',MODEL,
          '--context','16384','--prefill-chunk','2048','--max-active','8',
          '--max-output-tokens','96','--thinking','off',
          '--request-timeout-ms','95000','--kv-live-session-cache','off','--kv-cache-ram-mb','0']
    if mode=='mtp':
        argv.append('--mtp')
    write(out.with_suffix('.argv.json'),argv)
    results={}
    with out.with_suffix('.server.log').open('x') as log:
        child=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        try:
            fields=Path(f'/proc/{child.pid}/stat').read_text().rsplit(') ',1)[1].split()
            write(out.with_suffix('.server-identity.json'), dict(
                pid=child.pid, process_group=int(fields[2]), start_ticks=int(fields[19])))
            until=time.monotonic()+120
            ready=None
            while child.poll() is None and time.monotonic()<until:
                try:
                    status,value=request(MANAGEMENT,'/actuator/llm')
                    if status==200 and value['ready']:
                        ready=value
                        break
                except (OSError,http.client.HTTPException):
                    pass
                time.sleep(.1)
            assert ready and ready['scheduler']['policy']=='cold-exclusive', 'Server failed readiness'
            write(out.with_suffix('.ready.json'), ready)
            for name,body in fixture().items():
                status,output=request(API,'/v1/chat/completions',body)
                results[name]=dict(input=body,status=status,output=output)
            results.update(cohort(API,fixture()['typed_tool']))
            deadline=time.monotonic()+5
            while True:
                status,snapshot=request(MANAGEMENT,'/actuator/llm')
                assert status==200
                state=snapshot['scheduler']
                if not (state['active'] or state['queued']) or time.monotonic()>=deadline:
                    write(out.with_suffix('.final.json'),snapshot)
                    break
                time.sleep(.05)
        finally:
            if child.poll() is None:
                child.send_signal(signal.SIGTERM)
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=5)
            write(out.with_suffix('.server-exit.json'),dict(exit=child.returncode))
            write(out.with_suffix('.result.json'),results)
    assert child.returncode==0

if __name__=='__main__':
    run(*sys.argv[1:])
