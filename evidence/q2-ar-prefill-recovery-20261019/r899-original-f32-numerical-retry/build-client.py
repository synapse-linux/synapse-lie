# SPDX-License-Identifier: MIT
"""One corrected C17 client translation/link; retain every numerical image."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

root=Path(sys.argv[1]);read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
plan=read(root/'plan.json')
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
assert sha(root/'qwen_f32_stack_gpu.c')==plan['fixed_client_source_sha256']
assert sha(root/'plan.json')==read(root/'admission.json')['plan_sha256']
s=importlib.util.spec_from_file_location('retained_build_method',root/'build-method.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
out=root/'build';out.mkdir()
result=dict(passed=False,commands=[],GPU_masked=True,numerical_GPU_units_compiled=False,
    model_inference=False,future_grant=False)
try:
    for row in plan['numerical_client_commands']:
        argv=[x.replace('<ROOT>',str(root))for x in row['argv']]
        assert argv[0] in ('/usr/bin/cc','/usr/bin/c++')
        with(out/(row['name']+'.stdout')).open('xb')as stdout,(out/(row['name']+'.stderr')).open('xb')as stderr:
            r=subprocess.run(argv,cwd=row['cwd'],stdout=stdout,stderr=stderr,timeout=90)
        result['commands'].append(dict(name=row['name'],argv=argv,cwd=row['cwd'],actual_exit_code=r.returncode))
        assert r.returncode==0
    binary=out/'qwen-f32-stack-gpu'
    images=m.extract_codeobjects(binary,out/'images')
    actual=[sha(x)for x in images]
    m.check_images(actual,plan['expected_fixture_image_sha256'])
    result.update(binary_sha256=sha(binary),embedded_image_sha256=actual,embedded_images_exact=True,
        fixed_client_source_sha256=sha(root/'qwen_f32_stack_gpu.c'))
    for kind,name in [('compile','client.d'),('link','link.d')]:
        cwd=Path(plan['numerical_client_commands'][0 if kind=='compile'else 1]['cwd'])
        deps=m.dependencies(out/name,cwd)
        actual_deps={x:sha(x)for x in deps}
        expected=plan['external_'+kind+'_dependency_sha256']
        for path,pin in actual_deps.items():
            if Path(path).is_relative_to(root):
                continue
            assert expected.get(path)==pin,'Dependency changed: '+path
        retained={x for x in expected if not x.endswith(('/qwen_f32_stack_gpu.c','/qwen_f32_stack_oracle.h','/qwen_f32_stack_gpu.o'))}
        assert retained.issubset(actual_deps),'Missing retained dependencies'
        result['actual_'+kind+'_dependency_sha256']=actual_deps
    result['passed']=True
except BaseException as error:
    result['error']=repr(error)
(root/'client-build-result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items()if k not in ('commands','actual_compile_dependency_sha256','actual_link_dependency_sha256')}))
raise SystemExit(0 if result['passed']else 1)
