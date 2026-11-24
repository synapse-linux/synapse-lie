# SPDX-License-Identifier: MIT
"""Independently replay source, compile, CTest and full native/private ISA gates."""
import importlib.util,json,subprocess,sys,traceback
from pathlib import Path


def check(root):
    W=root/'workspace';sys.path.insert(0,str(W/'tools/qualification'))
    spec=importlib.util.spec_from_file_location('build',W/'tools/qualification/ssm-epilogue-vector-build.py')
    build=importlib.util.module_from_spec(spec);spec.loader.exec_module(build)
    contract=build.inputs(W)
    for name,pin in json.loads((root/'workspace-inputs.json').read_bytes()).items():
        p=W/name
        assert p.is_file()and not p.is_symlink()and p.stat().st_size==pin['bytes']and build.sha(p)==pin['sha256'],name
    case=json.loads((root/'build-case-result.json').read_bytes())
    assert case['actual_exit_code']==0 and type(case['actual_exit_code'])is int and not case['timed_out']
    out=W/'build';receipt=build.read(out/'build-receipt.json')
    assert receipt['passed']is True and receipt['actual_private_HIP_compilations']==2
    assert receipt['selected_native_compilations']==0 and receipt['actual_CTests']==4
    assert receipt['GPU_masked']is True and receipt['GPU_used']is False
    assert receipt['numerical_GPU_qualified']is False and receipt['performance_measured']is False
    assert receipt['client_linked']is False and receipt['sentinel_linked']is False
    assert receipt['normal_default_changed']is False and receipt['future_grant']is False
    assert build.tests(out/'private-tests.xml')==4
    assert build.commands(out/'private/compile_commands.json')==receipt['actual_compile_commands']
    journal=build.read(out/'commands.json');assert journal==receipt['journal']
    assert [r['name']for r in journal]==['configure','compile','CTest','static-audit']
    assert all(type(r['actual_exit_code'])is int and r['actual_exit_code']==0 for r in journal)
    destination=root/'independent-numerical-images'
    argv=[sys.executable,'-B',str(W/'tools/qualification/ssm-epilogue-vector-audit.py'),
        '--native-object',str(W/'inputs/native.o'),'--sentinel-object',str(out/'sentinel.o'),
        '--candidate-object',str(out/'candidate.o'),'--contract',str(W/'input-contract.json'),
        '--output',str(destination)]
    result=subprocess.run(argv,cwd=W,capture_output=True,text=True,timeout=120)
    (root/'independent-audit.stdout').write_text(result.stdout)
    (root/'independent-audit.stderr').write_text(result.stderr)
    assert result.returncode==0,result.stderr
    replay=build.read(destination/'ISA-audit.json')
    assert replay==receipt['static_audit'] and replay['passed']
    return dict(passed=True,GPU_used=False,model_inference=False,
        actual_private_HIP_compilations=2,selected_native_compilations=0,actual_CTests=4,
        independent_static_audit_identical=True,numerical_GPU_qualified=False,
        performance_measured=False,normal_default_changed=False,future_grant=False,
        static_audit=replay,source_manifest_sha256=receipt['source_manifest_sha256'])


if __name__=='__main__':
    root=Path(sys.argv[1])
    try:out=check(root);code=0
    except BaseException as exc:
        out=dict(passed=False,error=repr(exc),traceback=traceback.format_exc(),
            GPU_used=False,model_inference=False,future_grant=False);code=1
    import hashlib
    out['plan_sha256']=hashlib.sha256((root/'plan.json').read_bytes()).hexdigest()
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out));raise SystemExit(code)
