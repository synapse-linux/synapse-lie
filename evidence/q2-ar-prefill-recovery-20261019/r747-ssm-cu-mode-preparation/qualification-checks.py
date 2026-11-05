# SPDX-License-Identifier: MIT
"""CPU-only composition, inherited-oracle regressions and frozen-run integrity."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
Q=ROOT/'tools/qualification'
assert all(os.environ.get(key)=='-1' for key in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
spec=importlib.util.spec_from_file_location('ssm_cu_qualifier',Q/'ssm-cu-mode-qualification-compose.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
files,proof=m.compose(m.inputs())
output=H/'qualification-generated';output.mkdir(exist_ok=True)
for name,raw in files.items():(output/name).write_bytes(raw)
(output/'qualification-composition.json').write_text(json.dumps(proof,indent=2)+'\n')
commands=[]
for name in ('test-ssm-cu-mode-qualification','test-ssm-grid4-fixed-review','test-ssm-full-tokens-review','test-ssm-register-b-review','test-ssm-reviewer-dispatch'):
    argv=[sys.executable,'-B',str(Q/(name+'.py'))]
    run=subprocess.run(argv,cwd=ROOT,capture_output=True,timeout=60)
    (H/(name+'-qualification.stdout')).write_bytes(run.stdout)
    (H/(name+'-qualification.stderr')).write_bytes(run.stderr)
    commands.append(dict(name=name,argv=argv,actual_exit_code=run.returncode))
    (H/'qualification-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    if run.returncode:raise RuntimeError(name+' failed:'+str(run.returncode))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
R=H.parent/'r746-q8-cu-mode-model256k'
p=json.loads((R/'window-plan.json').read_bytes())
assert sha(R/'window-plan.json')==(R/'window-plan.sha256').read_text().strip()
for field in ('source_sha256','analysis_source_sha256'):
    for name,want in p[field].items():assert sha(ROOT/name)==want,name
for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py')]:
    assert sha(R/name)==p[field],name
result=dict(passed=True,source_composition=proof,CPU_test_programs=len(commands),
    actual_exit_codes=[x['actual_exit_code']for x in commands],
    current_R746_frozen_sources_unchanged=True,
    native_numerical_archive_recompiled=False,canonical_oracles_modified=False,
    candidate_HIP_compiled=False,GPU_tested=False,performance_measured=False,
    CMake_configured=False,normal_default_changed=False,new_GPU_window=False)
(H/'qualification-preparation-result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
