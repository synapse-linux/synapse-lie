# SPDX-License-Identifier: MIT
"""CPU-only contract checks of patched method bodies with synthetic transport."""
import __future__
import ast
import asyncio
import copy
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recovery import (RetryPrompt, RecoveryLimitError, bounded_query, record_attempt,
                      reasoning_items, timed_chat)
root = Path(__file__).resolve().parents[2]
staged = root/'evidence/harbor-recovery-patch/staged/harbor'
class OutputLengthExceededError(Exception):
    def __init__(self, message, truncated_response):
        super().__init__(message); self.truncated_response = truncated_response
class ContextLengthExceededError(Exception): pass
class LiteLLMBadRequestError(Exception): pass
class CustomStreamWrapper: pass
class LLMResponse(SimpleNamespace):
    def __init__(self, **kw):
        super().__init__(**dict(dict(response_id=None, extra=None, usage=None,
            prompt_token_ids=None, completion_token_ids=None, logprobs=None,
            reasoning_content=None), **kw))
responses, requests = [], []
async def completion(**kw):
    requests.append(copy.deepcopy(kw))
    r = responses.pop(0)
    if isinstance(r, BaseException): raise r
    if r == 'wait':
        await asyncio.sleep(10)
    return r
scope = dict(globals(), litellm=SimpleNamespace(acompletion=completion, aresponses=completion),
             add_anthropic_caching=lambda messages, model: messages)
def extract(path, name, method=None):
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == name)
    if method: node = next(n for n in node.body if isinstance(n, ast.AsyncFunctionDef) and n.name == method)
    if method: node.decorator_list = []
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec', flags=__future__.annotations.compiler_flag), scope)
    return scope[method or name]
Chat = extract(staged/'llms/chat.py', 'Chat')
class Model:
    call = extract(staged/'llms/lite_llm.py', 'LiteLLM', 'call')
    _call_responses = extract(staged/'llms/lite_llm.py', 'LiteLLM', '_call_responses')
    _use_responses_api = False; _supports_response_format = True
    _model_name = 'openai/qwen3.8-flash-next'; _reasoning_effort = 'xhigh'
    _temperature = 0; _collect_rollout_details = False; _max_thinking_tokens = None; _session_id = None
    _structured_response_prompt_template = 'Schema: {schema}\nPrompt: {prompt}'
    def _build_base_kwargs(self, path): return {}
    def _extract_usage_info(self, response): return SimpleNamespace(**response['usage'])
    def _extract_responses_usage_info(self, response): return SimpleNamespace(**response.usage)
    def _handle_litellm_error(self, exc): raise exc
    def get_model_output_limit(self): return 17
class Agent:
    _query_llm = extract(staged/'agents/terminus_2/terminus_2.py', 'Terminus2', '_query_llm')
    _query_llm_once = extract(staged/'agents/terminus_2/terminus_2.py', 'Terminus2', '_query_llm_once')
    _parser = SimpleNamespace(parse_response=lambda _: SimpleNamespace(warning=None))
    def __init__(self, model, **policy):
        self._llm = model; self._api_request_times = []
        self._llm_call_kwargs = {'lie_recovery': policy}
        self.logger = SimpleNamespace(debug=lambda *a: None, error=lambda *a: None)
usage = dict(prompt_tokens=23, completion_tokens=17, cache_tokens=5, cost_usd=.125)
answer = '{"analysis":"fixture","plan":"none","commands":[],"task_complete":false}'
def response(finish='stop', content=answer):
    return {'id':'fixture-id', 'model':'fixture', 'usage':usage,
            'choices':[{'finish_reason':finish, 'message':{'content':content, 'reasoning_content':'Synthetic reasoning'}}]}
def reset(items, **policy):
    requests.clear(); responses[:] = items
    model = Model(); return model, Chat(model), Agent(model, **policy)

async def checks():
    count = 0
    for preserve in [False, True]:
        model, chat, agent = reset([response('length', ''), response()])
        chat._interleaved_thinking = preserve
        result = await agent._query_llm(chat, 'task')
        assert result.content == answer and len(requests) == 2
        assert (chat.total_input_tokens, chat.total_output_tokens, chat.total_cache_tokens, chat.total_cost) == (46,34,10,.25)
        assert len(agent._api_request_times) == len(chat.attempts) == 2
        assert chat.attempts[0]['request_id'] == 'fixture-id' and chat.attempts[0]['reasoning_content'] == 'Synthetic reasoning'
        assert ('reasoning_content' in chat.messages[1]) == preserve
        assert all('lie_recovery' not in r for r in requests)
        count += 1
    for reason in ['length', 'stop']:
        model, chat, agent = reset([response(reason, '') for _ in range(9)], max_attempts=3)
        try: await agent._query_llm(chat, 'task'); assert False
        except RecoveryLimitError: pass
        assert len(requests) == len(chat.attempts) == len(agent._api_request_times) == 3
        assert chat.total_output_tokens == 51 and len(responses) == 6
        assert chat.attempts[0]['outcome'] == ('length' if reason == 'length' else 'thought_only_stop')
        count += 1
    model, chat, agent = reset([response('length', '')] * 4, max_output_tokens=17)
    try: await agent._query_llm(chat, 'task'); assert False
    except RecoveryLimitError: pass
    assert len(requests) == 1 and chat.total_output_tokens == 17; count += 1
    for signal in [asyncio.CancelledError(), RuntimeError('transport')]:
        model, chat, agent = reset([signal])
        try: await agent._query_llm(chat, 'task'); assert False
        except (asyncio.CancelledError, RuntimeError): pass
        assert len(requests) == len(chat.attempts) == len(agent._api_request_times) == 1
        assert chat.attempts[0]['usage'] is None and chat.total_output_tokens == 0
        count += 1
    model, chat, agent = reset(['wait'], timeout_seconds=.01)
    try: await agent._query_llm(chat, 'task'); assert False
    except RecoveryLimitError: pass
    assert chat.attempts[0]['outcome'] == 'cancelled' and len(agent._api_request_times) == 1; count += 1
    for supported in [True, False]:
        model, chat, agent = reset([response()]); model._supports_response_format = supported
        schema = {'type':'json_schema', 'json_schema': {'name':'terminus', 'schema': {'type':'object'}}}
        await chat.chat('task', response_format=schema, require_response_format=True)
        assert requests[0]['response_format'] == schema and 'require_response_format' not in requests[0]
        count += 1
    for incomplete in [False, True]:
        model, chat, agent = reset([]); model._use_responses_api = True
        thought = {'type':'reasoning', 'content':[{'type':'reasoning_text','text':'Thought'}], 'summary':[{'type':'summary_text','text':'Summary'}]}
        responses.append(SimpleNamespace(id='resp_1', model='fixture', output=[thought], usage=usage,
            status='incomplete' if incomplete else 'completed', incomplete_details=SimpleNamespace(reason='max_output_tokens')))
        try:
            reply = await chat.chat('task')
            assert not incomplete and reply.reasoning_content == 'Thought'
        except OutputLengthExceededError as e:
            assert incomplete and e.llm_response.reasoning_content == 'Thought'
        assert chat.total_output_tokens == 17 and len(chat.attempts) == 1
        assert chat.attempts[0]['extra']['reasoning_items'] == [thought]
        count += 1
    print(json.dumps({'scope':'patched Harbor method bodies; synthetic transport, no installed harness/network/GPU', 'passed':count, 'failed':0}))
asyncio.run(checks())
