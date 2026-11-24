# SPDX-License-Identifier: MIT
"""Audit captured original call contracts; no imports/execution of Harbor."""
import ast,hashlib,json,re
from pathlib import Path
H=Path(__file__).resolve().parent
ROOT=H.parents[2]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((H/'capture-manifest.json').read_bytes())
assert manifest['passed']and manifest['read_only']and not manifest['new_GPU_work']
for name,digest in manifest['source_sha256'].items():assert sha(H/'original-read-only'/name)==digest,name
assert sha(H/'original-config-native.json')==manifest['config_sha256']
config=json.loads((H/'original-config-native.json').read_bytes())
assert config['n_attempts']==1 and config['n_concurrent_trials']==1 and len(config['agents'])==1
agent=config['agents'][0];kw=agent['kwargs'];assert agent['name']=='terminus-2'
assert not any(k in kw for k in ['temperature','parser_name','collect_rollout_details','store_all_messages','llm_call_kwargs'])
assert set(kw['llm_kwargs'])=={'api_key','timeout'}
def method(path,name,member):
 tree=ast.parse(path.read_text());cls=next(x for x in tree.body if isinstance(x,ast.ClassDef)and x.name==name)
 return next(x for x in cls.body if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef))and x.name==member)
def defaults(fn):
 names=[x.arg for x in fn.args.posonlyargs+fn.args.args]
 return {name:value for name,value in zip(names[-len(fn.args.defaults):],fn.args.defaults)}
base=H/'original-read-only/harbor'
path=base/'agents/terminus_2/terminus_2.py'
tree=ast.parse(path.read_text());cls=next(x.name for x in tree.body if isinstance(x,ast.ClassDef)and any(isinstance(y,ast.AsyncFunctionDef)and y.name=='_query_llm'for y in x.body))
params=defaults(method(path,cls,'__init__'))
expected={'temperature':None,'parser_name':'json','llm_call_kwargs':None,'collect_rollout_details':False,'store_all_messages':False,'use_responses_api':False}
assert all(ast.literal_eval(params[k])==v for k,v in expected.items())
query=method(path,cls,'_query_llm')
calls=[x for x in ast.walk(query)if isinstance(x,ast.Call)and isinstance(x.func,ast.Attribute)and isinstance(x.func.value,ast.Name)and x.func.value.id=='chat'and x.func.attr=='chat']
assert len(calls)==2 and {ast.unparse(c.args[0])for c in calls}=={'prompt','summary_prompt'}
for c in calls:
 assert len(c.args)==1 and len(c.keywords)==1 and c.keywords[0].arg is None
 assert ast.unparse(c.keywords[0].value)=='self._llm_call_kwargs'
assert 'self._llm_call_kwargs = dict(llm_call_kwargs) if llm_call_kwargs else {}'in path.read_text()
llm=base/'llms/lite_llm.py';tree=ast.parse(llm.read_text())
cls=next(x.name for x in tree.body if isinstance(x,ast.ClassDef)and any(isinstance(y,ast.AsyncFunctionDef)and y.name=='call'for y in x.body))
assert ast.literal_eval(defaults(method(llm,cls,'__init__'))['temperature'])is None
assert ast.literal_eval(defaults(method(llm,cls,'call'))['response_format'])is None
assert 'if self._temperature is not None:'in llm.read_text()
assert 'completion_kwargs["temperature"] = self._temperature'in llm.read_text()
chat=(base/'llms/chat.py').read_text();assert 'message_history=self._messages'in chat and 'self._messages.extend('in chat
local=['src/chat.c','src/sampling.c','adapters/gufo.cpp','adapters/gufo_tool_constraints.hpp']
retained=ROOT/'evidence/q2-ar-prefill-recovery-20261019/r757-q8-cu-normal-build-r6/lie-q8-cu-normal-build-20261105-r757/workspace'
for n in local:assert sha(ROOT/n)==sha(retained/n),n
parse=(ROOT/'src/chat.c').read_text();sampler=(ROOT/'src/sampling.c').read_text();adapter=(ROOT/'adapters/gufo.cpp').read_text()
assert 'memset(out, 0, sizeof(*out));'in parse and '.top_p = 1,'in parse
assert 'c.temperature=static_cast<float>(o->temperature);'in adapter
assert '.repeat_penalty = 1.0f,'in sampler and 'p->temperature == 0.0f'in sampler
upstream=ROOT/'.deps/gufo-f783fedb/src/core/sampling.hpp'
assert re.search(r'float\s+temperature\s*\{0\.0F\}',upstream.read_text())
mini=ROOT/'evidence/halo-q2-mini-nothink-mtp-20261106-r792'
plan=json.loads((mini/'window-plan.json').read_bytes());assert sha(mini/'window-plan.json')==manifest['plan_sha256']
assert '--debug-request-dir'not in plan['server_arguments']
report=dict(passed=True,scope='Source/configuration contract audit, not captured HTTP/physical-token/model-state proof',
 original_Mini_Harbor_sources_unchanged=True,original_sources_verified=6,
 original_agent_defaults=expected,explicit_sampling_controls_in_task_config=False,
 explicit_response_format_in_configured_original_call=False,
 original_agent_expects_JSON_from_text=True,original_primary_and_summary_calls_checked=2,LIE_default_temperature=0.0,
 pinned_Gufo_sampling_config_default_temperature=0.0,
 greedy_default_difference_from_pinned_Gufo_proven=False,
 original_chat_source_appends_each_user_and_assistant_turn=True,
 exact_current_LIE_sources_equal_retained_R757=local,
 complete_live_HTTP_request_or_physical_ID_capture_enabled=False,
 source_evidence_does_not_prove_actual_device_cache_or_MTP_state_correct=True,
 source_sha256={**manifest['source_sha256'],**{n:sha(ROOT/n)for n in local},
  'official-pinned-Gufo/src/core/sampling.hpp':sha(upstream)},
 original_config_sha256=manifest['config_sha256'],
 no_runtime_or_test_harness_change=True,new_GPU_work=False,causal_attribution_proven=False,
 next_evidence='After existing original Mini retirement, retain full private HTTP/prompt/output-ID witnesses in a separately frozen matched AR/MTP and cache-reuse diagnostic. Do not infer missing original physical IDs from normalized trajectory text.',
 future_grant=False)
with(H/'interface-audit.json').open('x')as f:json.dump(report,f,indent=2);f.write('\n')
print(json.dumps({k:v for k,v in report.items()if k!='source_sha256'},indent=2))
