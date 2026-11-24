# SPDX-License-Identifier: MIT
"""Retain old modes and full numerical readers, reject incorrect link recipes."""
from pathlib import Path
import ast,base64,hashlib,json,os,subprocess
H=Path(__file__).resolve().parent;R=H.parents[2]
B=R/'build/q2-iq2-weight-address-qualifier-r583'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
base=json.loads((H/'resume-commands.json').read_text())[0]['argv']
checks=[]
for label,prefix,value,message in [
    ('wrong-architecture','-DCMAKE_HIP_ARCHITECTURES=','gfx1100','requires gfx1151'),
    ('wrong-native-object','-DLIE_IQ2_ROUTED_OBJECT_SHA256=','0'*64,'numerical object digest differs'),
    ('relative-control','-DLIE_IQ2_WIDE_OBJECT=','relative.o','audited WIDE numerical object'),
    ('wrong-global32-object','-DLIE_IQ2_GLOBAL32_OBJECT_SHA256=','0'*64,'numerical object digest differs'),
    ('wrong-buffer32-object','-DLIE_IQ2_BUFFER32_OBJECT_SHA256=','0'*64,'numerical object digest differs'),
    ('wrong-control-symbol','-DLIE_IQ2_CONTROL_SYMBOL=','not_mangled','exact audited CONTROL symbol'),
    ('relative-route-header','-DLIE_REAL_ROUTE_HEADER=','relative.h','validated captured-route header')]:
    args=list(base);args[args.index('-B')+1]=str(B/('reject-v2-'+label))
    indices=[i for i,x in enumerate(args)if x.startswith(prefix)];assert len(indices)==1
    args[indices[0]]=prefix+value
    p=subprocess.run(args,cwd=R,capture_output=True,text=True,timeout=60)
    (H/('v2-'+label+'.log')).write_text(p.stdout+p.stderr)
    assert p.returncode!=0 and message in p.stderr,(label,p.returncode,p.stderr)
    checks.append(dict(test=label,actual_exit_code=p.returncode,expected_refusal=True))
    (H/'source-check-progress.json').write_text(json.dumps(checks,indent=2)+'\n')
raw=json.loads((H/'parent-qualifier-sources.raw.json').read_text())
sources=raw.get('sources',raw.get('files'))
assert sources is not None
if isinstance(sources,list):sources={x['path']:x for x in sources}
folders={}
for role in ['before','after']:
    folder=H/('legacy-v2-'+role);folder.mkdir(exist_ok=False);folders[role]=folder
    for name in ['iq2-real-route-gpu.hpp','iq2-feature-wide-real-graph.hpp']:
        key='tools/qualification/'+name
        item=sources[key]
        assert item['encoding']=='base64'
        content=base64.b64decode(item['data'])
        assert hashlib.sha256(content).hexdigest()==item['sha256']
        (folder/name).write_bytes(content if role=='before'else(R/key).read_bytes())
    (folder/'entry.cpp').write_text('#include "iq2-qualification-common.hpp"\n#include "iq2-feature-wide-probe.h"\nstatic constexpr unsigned TileRows=64;\nstatic constexpr const char*operator_name="retained";\n#include "iq2-real-route-gpu.hpp"\n')
for name,flags in [('legacy64',['-DLIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS=64']),
    ('legacy128',['-DLIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS=128']),
    ('wave128',['-DLIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS=128','-DLIE_IQ2_FEATURE_WAVE_OUTPUT_QUALIFIER=1']),
    ('half128',['-DLIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS=128','-DLIE_IQ2_FEATURE_HALF_STAGE_QUALIFIER=1'])]:
    values={}
    for role,folder in folders.items():
        args=['/opt/rocm/lib/llvm/bin/clang++','-std=c++20','-E','-P','-x','c++',
            '-D__HIP_PLATFORM_AMD__=1','-DLIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC=1',*flags,
            '-I'+str(R/'tools/qualification'),'-I'+str(R/'include'),'-I/opt/rocm/include',
            '-I'+str(B/'fixture-build'),str(folder/'entry.cpp')]
        p=subprocess.run(args,cwd=R,capture_output=True,timeout=60)
        (H/(name+'-'+role+'.stderr')).write_bytes(p.stderr);assert p.returncode==0,p.stderr.decode()
        values[role]=p.stdout
    assert values['before']==values['after'],name
    checks.append(dict(test=name+'-preprocessed-tokens',passed=True,sha256=hashlib.sha256(values['after']).hexdigest()))
key='tools/qualification/review-iq2-feature-wide.py'
item=sources[key];before=base64.b64decode(item['data'])
assert hashlib.sha256(before).hexdigest()==item['sha256']
functions=lambda body:{n.name:ast.dump(n,include_attributes=False)for n in ast.parse(body).body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
a,b=functions(before),functions((R/key).read_bytes());assert a.keys()==b.keys()
unchanged=[k for k in a if k!='comparison_protocol']
for name in unchanged:assert a[name]==b[name],name
for path in ['review-iq2-real-route.py','review-iq2-halfwave.py']:
    old=subprocess.run(['git','show','a381baa35:tools/qualification/'+path],cwd=R,capture_output=True,check=True).stdout
    assert old==(R/'tools/qualification'/path).read_bytes(),path
checks.append(dict(test='full-numerical-FP64-graph-timing-oracles-exact',passed=True,unchanged_feature_functions=unchanged))
out=dict(passed=True,CPU_only=True,GPU_used=False,normal_default_changed=False,checks=checks,
    old_modes_token_exact=True,full_numerical_readers_unchanged=True,source_sha256=sha(Path(__file__)),future_grant=False)
(H/'source-contract-result.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,CPU_only=True,checks=len(checks))),flush=True)
