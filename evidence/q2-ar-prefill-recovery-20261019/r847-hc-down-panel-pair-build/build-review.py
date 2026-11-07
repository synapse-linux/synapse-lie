# SPDX-License-Identifier: MIT
"""Replay actual HC compilation, six CTests and full machine/ABI/resource audit."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import traceback


def check(root):
    workspace = root/'workspace'
    spec = importlib.util.spec_from_file_location('hc_build', workspace/'tools/qualification/hc-down-panel-pair-build.py')
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    contract = build.inputs(workspace)
    for name, record in build.read(root/'workspace-inputs.json').items():
        path = workspace/name
        assert path.is_file() and not path.is_symlink()
        assert path.stat().st_size == record['bytes'] and build.sha(path) == record['sha256'],name
    case = build.read(root/'build-case-result.json')
    assert type(case['actual_exit_code']) is int and case['actual_exit_code'] == 0
    assert not case['timed_out'] and case['GPU_masked'] and not case['model_inference']
    output = workspace/'build'
    receipt = build.read(output/'build-receipt.json')
    fixed = dict(passed=True,GPU_masked=True,GPU_used=False,model_inference=False,
        actual_HIP_translation_units=1,private_control_and_candidate_functions_compiled=2,
        selected_model_compilations=0,actual_CTests=6,client_linked=False,
        numerical_GPU_qualified=False,performance_measured=False,
        normal_default_changed=False,future_grant=False)
    for key,value in fixed.items():
        assert type(receipt[key]) is type(value) and receipt[key] == value,key
    assert receipt['contract'] == contract
    assert build.tests(output/'private-tests.xml') == 6
    assert build.commands(output/'private/compile_commands.json') == receipt['actual_compile_commands']
    journal = build.read(output/'commands.json')
    assert journal == receipt['journal']
    assert [row['name'] for row in journal] == ['configure','compile','CTest','static-audit']
    assert all(type(row['actual_exit_code']) is int and row['actual_exit_code'] == 0
               and not row['timed_out'] for row in journal)
    destination = root/'independent-numerical-images'
    argv = [sys.executable,'-B',str(workspace/'tools/qualification/hc-down-panel-pair-audit.py'),
        '--object',str(output/'panel-pair.o'),'--reference',str(workspace/'inputs/native.hsaco'),
        '--reference-sha256',build.NATIVE_IMAGE_SHA256,
        '--function-sha256',build.NATIVE_FUNCTION_SHA256,
        '--readelf','/opt/rocm/llvm/bin/llvm-readelf','--objdump','/opt/rocm/llvm/bin/llvm-objdump',
        '--output',str(destination)]
    result = subprocess.run(argv,cwd=workspace,capture_output=True,text=True,timeout=180)
    (root/'independent-audit.stdout').write_text(result.stdout)
    (root/'independent-audit.stderr').write_text(result.stderr)
    assert result.returncode == 0,result.stderr
    replay = build.read(destination/'audit.json')
    assert replay['passed'] and build.audit_signature(replay) == build.audit_signature(receipt['static_audit'])
    for directory, audit in [(output/'numerical-images',receipt['static_audit']),(destination,replay)]:
        for role in ['parent','candidate']:
            assert build.sha(directory/(role+'-ISA.txt')) == audit['resources'][role]['disassembly_sha256']
    return dict(**fixed,independent_static_audit_machine_facts_identical=True,
                independent_raw_text_hashes_verified=True,static_audit=replay,
                source_manifest_sha256=receipt['source_manifest_sha256'])


if __name__ == '__main__':
    root = Path(sys.argv[1])
    try:
        result = check(root)
        code = 0
    except BaseException as error:
        result = dict(passed=False,error=repr(error),traceback=traceback.format_exc(),
                      GPU_used=False,model_inference=False,future_grant=False)
        code = 1
    import hashlib
    result['plan_sha256'] = hashlib.sha256((root/'plan.json').read_bytes()).hexdigest()
    (root/'independent-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
    raise SystemExit(code)
