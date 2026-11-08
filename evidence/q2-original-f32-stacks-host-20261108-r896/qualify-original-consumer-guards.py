# SPDX-License-Identifier: MIT
"""Run retained C17/C++20 dispatch tests; never perform numerical inference."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import time

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
BUILD = ROOT/'evidence/q2-ar-prefill-recovery-20261019/r886-q8-weight-hint-normal-build-retry/lie-q8-weight-hint-normal-build-20261108-r886'
STRONG = '25907168bb2ebb31abbe691db5aa77ee4965b9102cbf30d144b39ec525c6a536'
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert sha(BUILD/'strong-closure.json') == STRONG
inventory = json.loads((BUILD/'strong-closure.json').read_bytes())['artifact_hashes']
workspace = BUILD/'workspace'
sources = ['src/models/qwen_moe_vector.c','src/models/qwen_hc_state.c',
           'tests/test_qwen_moe_vector.cpp',
           'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/batch.cpp',
           'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp',
           'kernels/hip/qwen_flash/small.hip']
for name in sources:
    assert sha(workspace/name) == inventory['workspace/'+name], name

# Source observations remain distinct from the actually executed C17 guard test.
batch = (workspace/sources[3]).read_text()
executor = (workspace/sources[4]).read_text()
small = (workspace/sources[5]).read_text()
assert 'case core::GgmlType::kF32:\n      return WeightType::kF32;' in batch
assert 'case GgmlType::kF32:\n      return WeightType::kF32;' in executor
assert 'SmallGemm(w.data, EmbeddingType(w.type), x, out, rows, w.rows, w.cols,' in batch
assert 'if (rows <= kDecodeRows)\n    return Dense(w, x, out, rows, error);' in batch
assert 'if (!DenseBatch(l.router, x, base.router, rows, error))' in batch
assert '!DenseBatch(l.ssm_alpha_beta, base.mixed, base.alpha_beta, rows,' in batch
assert 'if (tokens > 8)' in small and 'SmallGemmKernel<type, 8, true>' in small
assert 'case WeightType::kF32:' in small and 'SmallGemmForType<WeightType::kF32>' in small
assert 'MoePrepare(l, s_.mixed, 1, error_msg, router_ready, shared_ready, topk_ready)' in executor
assert 'if (!router_ready && !Dense(l.router, x, s_.router, n_tokens, error_msg))' in executor
assert 'const bool topk_ready = router_ready && topk_option' in executor

retained_test = (workspace/'tests/test_qwen_moe_vector.cpp').read_text()
current_test = (ROOT/'tests/test_qwen_moe_vector.cpp').read_text()
start = current_test.index('static bool same_plan_fields(')
end = current_test.index('static void same(const ref::Launch &a, const ref::Launch &b)')
restored = (current_test[:start]+current_test[end:]).replace(
    'require(same_plan_fields(parent, candidate),',
    'require(std::memcmp(&parent, &candidate, sizeof(parent)) == 0,',1).replace(
    '        plan_comparison_contract();\n','',1)
assert restored == retained_test, 'Unrelated original test behavior changed'
out = HOME/'consumer-guard-controls-retry'
out.mkdir(exist_ok=False)
driver = out/'original-dispatch-fields.cpp'
driver.write_text(current_test)
commands = []
def run(name,argv):
    start = time.monotonic()
    with (out/(name+'.stdout')).open('xb') as stdout, (out/(name+'.stderr')).open('xb') as stderr:
        result = subprocess.run([str(v) for v in argv],cwd=ROOT,stdout=stdout,stderr=stderr,timeout=120)
    commands.append(dict(name=name,argv=[str(v) for v in argv],actual_exit_code=result.returncode,
                         elapsed_seconds=time.monotonic()-start))
    (out/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    assert result.returncode == 0, name

outputs = {}
for mode in ('normal','sanitized'):
    flags = ['-O2'] if mode == 'normal' else ['-O1','-g','-fno-omit-frame-pointer','-fsanitize=address,undefined']
    objects = []
    for unit in ('qwen_moe_vector','qwen_hc_state'):
        obj = out/(mode+'-'+unit+'.o')
        run(mode+'-'+unit,['/usr/bin/cc','-std=c17',*flags,'-Wall','-Wextra','-Werror',
            '-I'+str(workspace/'include'),'-MMD','-MF',str(obj)+'.d','-c',
            workspace/'src/models'/(unit+'.c'),'-o',obj])
        objects.append(obj)
    binary = out/(mode+'-original-dispatch')
    run(mode+'-driver',['/usr/bin/c++','-std=c++20',*flags,'-Wall','-Wextra','-Werror',
        '-I'+str(workspace/'include'),'-I'+str(workspace/'tests'),'-MMD','-MF',out/(mode+'-driver.d'),
        driver,*objects,'-o',binary])
    run(mode+'-run',[binary])
    outputs[mode] = (out/(mode+'-run.stdout')).read_text()
    assert outputs[mode].startswith('Original routed MMVQ actual-dispatch/scratch comparisons: ')
assert outputs['normal'] == outputs['sanitized']
dependencies = {}
for path in out.glob('*.d'):
    for name in path.read_text().replace('\\\n',' ').split(':',1)[1].split():
        source = Path(name).resolve()
        if source == driver.resolve():
            assert sha(source) == sha(ROOT/'tests/test_qwen_moe_vector.cpp')
            continue
        assert source.is_relative_to(workspace.resolve())
        relative = str(source.relative_to(BUILD))
        assert sha(source) == inventory[relative], relative
        dependencies[relative] = sha(source)
record = dict(schema='lie.original-F32-consumer-guard-host-qualification.v1',
    at=datetime.datetime.now(datetime.timezone.utc).isoformat(),actual_command_exits=[r['actual_exit_code']for r in commands],
    parent_strong_sha256=STRONG,source_sha256={name:sha(workspace/name)for name in sources},
    qualification_source_sha256=sha(Path(__file__)),actual_dependency_sha256=dependencies,
    original_test_positive_plan_comparison_uses_named_fields=True,
    original_test_other_behavior_unchanged=True,actual_test_output=outputs,
    current_test_sha256=sha(ROOT/'tests/test_qwen_moe_vector.cpp'),
    retained_original_test_first_attempt_exit_code=1,
    field_padding_diagnostic_sha256=sha(HOME/'plan-fields-diagnosis.json'),
    router_guard_sweep=dict(storage_types=list(range(32)),rows_inclusive=[0,128],prefill=[False,True],
                           F32_expected_eligible=False,F16_expected_rows_inclusive=[2,8]),
    compiled_C17_and_actual_host_enqueue_dispatchers=True,
    DenseBatch_and_MTP_fallback_source_observed=True,DenseBatch_or_MTP_device_fallback_executed=False,
    CPU_fixture_only=True,GPU_used=False,model_forward=False,numerical_equivalence_qualified=False,
    private_build_or_graph_or_image_or_memory_fit_qualified=False,quality_or_performance_qualified=False,
    current_runtime_or_controller_changed=False,future_grant=False)
with (HOME/'original-consumer-guard-qualification.json').open('x') as target:
    json.dump(record,target,indent=2);target.write('\n')
print(json.dumps(dict(actual_command_exits=record['actual_command_exits'],
    actual_test_output=outputs,dependency_hashes=len(dependencies),CPU_fixture_only=True,GPU_used=False)))
