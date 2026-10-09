# SPDX-License-Identifier: MIT
"""Real installed Harbor/LiteLLM against owned loopback fixtures; no model/task."""
import asyncio
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import threading
import time

os.environ.update(LITELLM_LOCAL_MODEL_COST_MAP='True', DO_NOT_TRACK='true',
                  LITELLM_LOG='ERROR', OPENAI_API_KEY='local-fixture-only')
denied = []
def audit(event, args):
    if event == 'socket.connect':
        address = args[1]
        if not isinstance(address, tuple) or address[0] not in ('127.0.0.1', '::1'):
            denied.append(str(address))
            raise RuntimeError('External transport forbidden in CPU fixture')
sys.addaudithook(audit)

from harbor.llms.chat import Chat
from harbor.llms.lite_llm import LiteLLM
from harbor.llms.base import OutputLengthExceededError
from harbor.llms.recovery import RecoveryLimitError
from harbor.agents.terminus_2.terminus_2 import Terminus2

root = Path(sys.argv[1]).resolve()
profile = json.loads((root/'terminus-schema-profile.json').read_text())
assert importlib.metadata.version('harbor') == '0.20.0'
assert importlib.metadata.version('litellm') == '1.103.2'
answer = json.dumps(dict(analysis='CPU fixture', plan='none', commands=[], task_complete=False))
replies, requests, checks = [], [], []
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_): pass
    def do_POST(self):
        size = int(self.headers['Content-Length']); assert 0 < size < 1024*1024
        body = json.loads(self.rfile.read(size))
        requests.append({'path':self.path, 'body':body})
        if not replies:
            self.send_error(500, 'Unexpected fixture request'); return
        data = replies.pop(0)
        if isinstance(data, tuple):
            pause, data = data; time.sleep(pause)
        raw = json.dumps(data).encode()
        self.send_response(200); self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(raw))); self.end_headers()
        try: self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError): pass
http = ThreadingHTTPServer(('127.0.0.1',0), Handler)
thread = threading.Thread(target=http.serve_forever, daemon=True); thread.start()
base = f'http://127.0.0.1:{http.server_port}/v1'
model_info = dict(max_input_tokens=262144, max_output_tokens=16384,
                  input_cost_per_token=0, output_cost_per_token=0,
                  litellm_provider='openai', mode='chat')
def reply(finish='stop', content=answer):
    return dict(id='chatcmpl-fixture', object='chat.completion', created=0,
                model='qwen3.8-flash-next', choices=[dict(index=0, finish_reason=finish,
                message=dict(role='assistant',content=content,reasoning_content='Synthetic reasoning'))],
                usage=dict(prompt_tokens=23,completion_tokens=17,total_tokens=40,
                           prompt_tokens_details=dict(cached_tokens=5),
                           completion_tokens_details=dict(reasoning_tokens=7)))
def reset(values):
    assert not replies
    replies[:] = values; requests.clear()
def agent_for(label, **bounds):
    kwargs = copy.deepcopy(profile)
    kwargs['lie_recovery'].update(bounds)
    kwargs['extra_body'] = {'reasoning_budget':2048}
    a = Terminus2(logs_dir=root/label, model_name='openai/qwen3.8-flash-next',
                  api_base=base, temperature=0, reasoning_effort='xhigh',
                  model_info=model_info, llm_kwargs={'api_key':'local-fixture-only','num_retries':0},
                  llm_call_kwargs=kwargs, interleaved_thinking=True,
                  enable_summarize=False, record_terminal_session=False)
    return a, Chat(a._llm, interleaved_thinking=True)
def wire_contract():
    for r in requests:
        assert r['path']=='/v1/chat/completions',r
        b=r['body']
        assert b['response_format']==profile['response_format'],b
        assert b['reasoning_budget']==2048,b
        assert b['reasoning_effort']=='xhigh',b
        assert 'lie_recovery' not in b and 'require_response_format' not in b,b
async def run():
    # Real decorators, constructors, serialization, SDK HTTP and parser; no terminal.
    for label, values in [('length-empty-answer',[reply('length',''),reply('stop',''),reply()]),
                          ('normal',[reply()])]:
        reset(values); a,c=agent_for(label)
        out=await a._query_llm(c,'Task fixture')
        assert out.content==answer
        n=len(requests); assert n==len(c.attempts)==len(a._api_request_times)
        assert (c.total_input_tokens,c.total_output_tokens,c.total_cache_tokens)==(23*n,17*n,5*n)
        assert all(x['reasoning_content']=='Synthetic reasoning' for x in c.attempts)
        assert all(x['elapsed_ms']>0 for x in c.attempts)
        if n==3:
            assert [x['outcome'] for x in c.attempts]==['length','thought_only_stop','completed']
            assert c.attempts[0]['request_id']=='chatcmpl-fixture'
        wire_contract()
        assert a._parser.parse_response(out.content).commands==[]
        checks.append(dict(name=label,attempts=c.attempts,requests=copy.deepcopy(requests)))
    for reason in ['length','stop']:
        reset([reply(reason,'')]*3); a,c=agent_for('bound-'+reason,max_attempts=3)
        try: await a._query_llm(c,'Task fixture'); raise AssertionError('Recovery was not bounded')
        except RecoveryLimitError: pass
        assert len(requests)==len(c.attempts)==3 and c.total_output_tokens==51
        wire_contract(); checks.append(dict(name='bound-'+reason,attempts=c.attempts))
    # Exercise explicit schema when Harbor's catalog capability is absent.
    reset([reply()]); a,c=agent_for('catalog-fallback'); a._llm._supports_response_format=False
    assert (await a._query_llm(c,'Task fixture')).content==answer
    wire_contract(); checks.append(dict(name='catalog-fallback-schema-on-wire',requests=copy.deepcopy(requests)))
    reset([(0.25,reply())]); a,c=agent_for('deadline',timeout_seconds=0.05)
    try: await a._query_llm(c,'Task fixture'); raise AssertionError('Deadline was not enforced')
    except RecoveryLimitError: pass
    assert len(c.attempts)==1 and c.attempts[0]['outcome']=='cancelled'
    assert c.attempts[0]['usage'] is None
    checks.append(dict(name='deadline-cancellation',attempts=c.attempts))
    assert not denied,denied
try:
    asyncio.run(asyncio.wait_for(run(),timeout=45))
    (root/'transport-result.json').write_text(json.dumps(dict(actual_exit_code=0,
        scope='Real Harbor/LiteLLM loopback HTTP fixtures; no GPU, model, terminal or full task',
        checks=checks,external_connections=denied),indent=2)+'\n')
    print('PASS: six installed Harbor/LiteLLM loopback transport/recovery controls; NOT INFERENCE')
finally:
    http.shutdown();http.server_close();thread.join(timeout=2)
