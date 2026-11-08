# SPDX-License-Identifier: MIT
"""Read exact original client sampling defaults and numeric native config only."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess


H = Path(__file__).resolve().parent
plan_bytes = (H / 'window-plan.json').read_bytes()
expected = hashlib.sha256(plan_bytes).hexdigest()
assert expected == '305b487836e28e86d951b23e07f36ed8bdc3651b10f62774a13e38416c612b26'
source = r'''
import ast,datetime,hashlib,json
from pathlib import Path
P=PLAN;EXPECTED=PLAN_SHA
base=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/P['label']
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==P['boot_id']
assert hashlib.sha256((base/'plan.json').read_bytes()).hexdigest()==EXPECTED
admission=json.loads((base/'admission.json').read_bytes())
assert admission['plan_sha256']==EXPECTED
stat=Path('/proc',str(admission['supervisor_pid']),'stat').read_text().rsplit(') ',1)[1].split()
assert stat[0]not in('Z','X')and int(stat[19])==admission['supervisor_start_ticks']
wanted={'temperature','top_p','top_k','seed','frequency_penalty','presence_penalty'}
def literal(node):
    try:value=ast.literal_eval(node)
    except(ValueError,TypeError,SyntaxError):return None,False
    return (value,True)if type(value)in(int,float,bool,type(None))else(None,False)
rows=[]
for name in('agents/terminus_2/terminus_2.py','llms/chat.py','llms/lite_llm.py'):
    path=Path(P['harbor_original_source_root'])/name
    assert not path.is_symlink()and path.stat().st_size<=4*1024**2
    raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest()
    assert digest==P['harbor_original_sources'][name]
    tree=ast.parse(raw);findings=[]
    for node in ast.walk(tree):
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
            args=node.args.posonlyargs+node.args.args
            for arg,default in zip(args[-len(node.args.defaults):],node.args.defaults):
                value,known=literal(default)
                if arg.arg in wanted and known:
                    findings.append(dict(line=default.lineno,kind='argument_default',parameter=arg.arg,value=value))
            for arg,default in zip(node.args.kwonlyargs,node.args.kw_defaults):
                if default is not None:
                    value,known=literal(default)
                    if arg.arg in wanted and known:
                        findings.append(dict(line=default.lineno,kind='keyword_default',parameter=arg.arg,value=value))
        elif isinstance(node,ast.Call):
            for keyword in node.keywords:
                value,known=literal(keyword.value)
                if keyword.arg in wanted:
                    findings.append(dict(line=keyword.value.lineno,kind='call_keyword',parameter=keyword.arg,
                        constant=known,value=value if known else None,
                        expression=ast.unparse(keyword.value) if not known else None))
            if isinstance(node.func,ast.Attribute)and node.func.attr=='get'and len(node.args)>=2:
                key=node.args[0]
                if isinstance(key,ast.Constant)and key.value in wanted:
                    value,known=literal(node.args[1])
                    if known:findings.append(dict(line=node.lineno,kind='mapping_default',parameter=key.value,value=value))
        elif isinstance(node,ast.Dict):
            for key,value_node in zip(node.keys,node.values):
                if isinstance(key,ast.Constant)and key.value in wanted:
                    value,known=literal(value_node)
                    if known:findings.append(dict(line=value_node.lineno,kind='literal_mapping',parameter=key.value,value=value))
    rows.append(dict(source=name,source_sha256=digest,sampling_source_findings=findings))
job=P['evaluation']['jobs'][0]
root=base/'q2/benchmark/jobs'/job['job_name']
paths=list(root.glob('*__*/config.json'));assert len(paths)==1
path=paths[0];assert not path.is_symlink()and path.resolve().is_relative_to(base.resolve())and path.stat().st_size<=1024**2
raw=path.read_bytes();config=json.loads(raw);explicit=[]
def numeric_settings(value,prefix=''):
    if isinstance(value,dict):
        for key,child in value.items():
            label=prefix+'.'+key if prefix else key
            if key in wanted and type(child)in(int,float,bool,type(None)):
                explicit.append(dict(path=label,value=child))
            elif isinstance(child,(dict,list)):numeric_settings(child,label)
    elif isinstance(value,list):
        for i,child in enumerate(value):numeric_settings(child,prefix+'['+str(i)+']')
numeric_settings(config)
print(json.dumps(dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    label=P['label'],plan_sha256=EXPECTED,source_findings=rows,native_config_sha256=hashlib.sha256(raw).hexdigest(),
    native_explicit_numeric_sampling_settings=explicit,task=job['task'],
    keeper_pid=admission['supervisor_pid'],keeper_start_ticks=admission['supervisor_start_ticks'],
    read_only=True,harness_modified=False,new_model_request=False,new_GPU_window=False,
    server_effective_sampler_not_proven_from_AST_only=True,root_cause_isolated=False,future_grant=False)))
'''.replace('PLAN_SHA', repr(expected)).replace('P=PLAN;', 'P=' + repr(json.loads(plan_bytes)) + ';')
argv = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
        '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
        'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
result = subprocess.run(argv, input=source.encode(), capture_output=True, timeout=45)
record = dict(actual_exit_code=result.returncode, read_only=True,
    observer_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    sent_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
    stderr=result.stderr.decode(errors='replace'))
if result.returncode == 0:
    record['observation'] = json.loads(result.stdout)
else:
    record['stdout'] = result.stdout.decode(errors='replace')
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
(H / ('original-sampling-' + stamp + '.json')).write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record.get('observation', record), indent=2))
raise SystemExit(result.returncode)
