# SPDX-License-Identifier: MIT
"""Bind the compiled C17 client ABI to retained R886 inputs; do not link/run."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

HOME=Path(__file__).resolve().parent
ROOT=HOME.parents[1]
BUILD_LABEL='lie-q8-weight-hint-normal-build-20261108-r886'
BASE=ROOT/'evidence/q2-ar-prefill-recovery-20261019/r886-q8-weight-hint-normal-build-retry'/BUILD_LABEL
WORK=BASE/'workspace'
raw=(HOME/'original-f32-build-recipes-complete.json').read_bytes()
recipes=json.loads(raw)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert recipes['parent_build_label']==BUILD_LABEL and recipes['build_executed']is False
controls=json.loads((HOME/'numerical-client-host-controls.json').read_text())
for name,pin in controls['source_sha256'].items():
    if name.startswith('include/'):
        assert sha(ROOT/name)==pin==sha(WORK/name),name
obj=HOME/'numerical-client-controls/actual-GPU-client.o'
assert sha(obj)==controls['actual_GPU_client_object_sha256']
result=subprocess.run(['nm','-u',obj],capture_output=True,text=True,timeout=30)
assert result.returncode==0
required={line.split()[-1]for line in result.stdout.splitlines()if line.split()and line.split()[-1].startswith('lie_')}
expected=set('''lie_gpu_graphs_close lie_gpu_graphs_inspect lie_gpu_graphs_run
 lie_gpu_resources_array lie_gpu_resources_bind_stream lie_gpu_resources_close
 lie_gpu_resources_synchronize lie_gpu_resources_take lie_gpu_transfers_close
 lie_gpu_transfers_copy lie_gpu_transfers_drain lie_gpu_transfers_stage
 lie_hip_gpu_graphs_open lie_hip_gpu_resources_open lie_hip_gpu_transfers_open
 lie_hip_qwen_matrix_open lie_hip_qwen_small_gemm lie_matrix_runtime_close
 lie_matrix_runtime_execute lie_qwen_blas_plan_make lie_qwen_dense_route_make'''.split())
assert required==expected,(sorted(required-expected),sorted(expected-required))
archives={Path(name):pin for name,pin in recipes['retained_R886_archive_input_sha256'].items()}
archive=recipes['matched_arms']['parent']['copy_archive']
archives[Path(archive['read_only_source'])]=archive['source_sha256']
definitions={name:[]for name in required};checked=[]
for remote,pin in archives.items():
    relative=remote.relative_to(Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/BUILD_LABEL/'workspace')
    local=WORK/relative;assert sha(local)==pin,str(local)
    found=subprocess.run(['nm','-g','--defined-only',local],capture_output=True,text=True,timeout=60)
    checked.append(dict(retained_input=str(remote),sha256=pin,bytes=local.stat().st_size,
                        actual_nm_exit_code=found.returncode))
    assert found.returncode==0,found.stderr[:500]
    for line in found.stdout.splitlines():
        fields=line.split()
        if fields and fields[-1]in definitions:definitions[fields[-1]].append(str(remote))
assert all(definitions.values()),[name for name,paths in definitions.items()if not paths]

old=recipes['matched_arms']['parent']['link'][0]
argv=list(old['argv'])
old_objects=[arg for arg in argv if arg.startswith('CMakeFiles/synapse-lie-bench.dir/')and arg.endswith('.o')]
assert len(old_objects)==3
position=argv.index(old_objects[0]);argv=[arg for arg in argv if arg not in old_objects]
argv.insert(position,'<BUILD_ROOT>/numerical-client/qwen_f32_stack_gpu.o')
output=argv.index('-o')+1;argv[output]='<BUILD_ROOT>/numerical-client/qwen-f32-stack-gpu'
for i,arg in enumerate(argv):
    if arg.startswith('-Wl,--dependency-file='):argv[i]='-Wl,--dependency-file=<BUILD_ROOT>/numerical-client/link.d'
    if arg.startswith('-Wl,-Map='):argv[i]='-Wl,-Map=<BUILD_ROOT>/numerical-client/link.map'
    if arg==archive['new_destination']:argv[i]=archive['read_only_source']
assert not any('CMakeFiles/synapse-lie-bench.dir/'in arg for arg in argv)
compile_argv=['/usr/bin/cc','-std=c17','-O2','-g','-Wall','-Wextra','-Werror',
 '-fno-fast-math','-ffp-contract=off','-I<SOURCE_ROOT>/include',
 '-I<SOURCE_ROOT>/tools/qualification','-MMD','-MF','<BUILD_ROOT>/numerical-client/client.d',
 '-c','<SOURCE_ROOT>/tools/qualification/qwen_f32_stack_gpu.c',
 '-o','<BUILD_ROOT>/numerical-client/qwen_f32_stack_gpu.o']
record=dict(schema='lie.original-F32-numerical-client-link-preparation.v1',
 at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 source_recipe_sha256=hashlib.sha256(raw).hexdigest(),
 fixture_source_sha256=sha(ROOT/'tools/qualification/qwen_f32_stack_gpu.c'),
 oracle_source_sha256=sha(ROOT/'tools/qualification/qwen_f32_stack_oracle.h'),
 compiled_C17_object_sha256=sha(obj),required_project_symbols=definitions,
 checked_retained_archives=checked,
 headers_identical_to_retained_parent=True,
 compile=dict(argv=compile_argv,actual_remote_exit_code=None),
 link=dict(argv=argv,cwd=old['cwd'],actual_exit_code=None),
 numerical_source_recompiled=False,matched_private_loader_exercised_by_fixture=False,
 mandatory_fresh_gates=['Post-thinking predecessor and live device/resource/thermal admission',
 'Rehash actual reached compiler/header/archive/library inputs before building',
 'Compile/link and retain actual dependency/map/loaded numerical-image evidence',
 'Obtain bounded original-F32 stack inputs from the frozen model metadata without a whole-model hash',
 'Numerical arrays/FP64/canaries and eager/capture/changed-input replay on device',
 'Actual shared model owner must separately prove original-F32 loader bindings and AR/MTP fallbacks',
 'Original-model quality and fixed-input PP2048/TG128 are separate from this untimed fixture'],
 remote_stage=False,actual_remote_build_executed=False,actual_client_linked=False,
 GPU_used=False,numerics_or_quality_or_performance_qualified=False,future_grant=False)
with(HOME/'numerical-client-link-preparation.json').open('x')as target:
    json.dump(record,target,indent=2);target.write('\n')
print(json.dumps(dict(required_project_symbols=len(required),all_resolved_in_retained_archives=True,
                     actual_client_linked=False,GPU_used=False)))
