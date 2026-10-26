# SPDX-License-Identifier: MIT
"""Prepare the full counter fixture; no device execution or model hook."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
R = H.parents[2]
B = R / 'build/attention-union-qualifier-r424'
commands = []


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(name, argv):
    with (H / (name + '.log')).open('xb') as log:
        value = subprocess.run([str(x) for x in argv], cwd=R, stdout=log,
                               stderr=subprocess.STDOUT, timeout=300)
    commands.append(dict(name=name, argv=[str(x) for x in argv], actual_exit_code=value.returncode))
    (H / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    assert value.returncode == 0, name


def main():
    assert not B.exists()
    assert all(os.environ.get(k) == '-1' for k in
               ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
    prior = H.parent / 'r423-attention-mask-union-preparation'
    old = load(prior / 'preparation.json')
    device = load(prior / 'compiled-object.json')
    assert old['passed'] and device['passed'] and not old['GPU_used']
    for name,want in old['source_sha256'].items():
        assert sha(R/name) == want, name
    obj = R / device['object']
    assert sha(obj) == device['object_sha256']
    run('configure',['cmake','-G','Ninja','-S',R/'tools/qualification/attention_mask_union_qualification',
        '-B',B,'-DCMAKE_BUILD_TYPE=RelWithDebInfo','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
        '-DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++','-DCMAKE_HIP_ARCHITECTURES=gfx1151',
        '-DLIE_UNION_OBJECT='+str(obj)])
    run('build',['cmake','--build',B,'--parallel','2'])
    run('CTest',['ctest','--test-dir',B,'--output-on-failure','--verbose'])
    binary = B/'lie-attention-union-qualify'
    run('masked-build-info',[binary,'--build-info'])
    identity = load(H/'masked-build-info.log')
    assert identity == dict(synthetic=True,model_inference=False,target='gfx1151',
        operator='attention-mask-union-diagnostic',threads=32,records=35,
        graph_replays=3,performance_assessed=False)
    sys.path.insert(0,str(R/'tools/qualification'))
    from hip_codeobjects import extract_codeobjects
    images=extract_codeobjects(binary,H/'compiled-images')
    assert len(images)==1 and sha(images[0])==device['image_sha256']
    frozen=load(H.parent/'r421-indexer-query-reuse4-model256k/window-plan.json')
    for name,want in frozen['scope_source_sha256'].items():
        assert sha(R/name)==want,name
    source_names=['tools/qualification/review-attention-mask-union.py',
        'tools/qualification/test-attention-mask-union-review.py',
        'tools/qualification/attention-mask-union-gpu.cpp',
        'tools/qualification/attention_mask_union_qualification/CMakeLists.txt']
    out=dict(passed=True,GPU_used=False,model_inference=False,performance_assessed=False,
        full_counter_fixture_compiled=True,model_hook_implemented=False,actual_GPU_launch_verified=False,
        expected_full_array_records=35,expected_changed_input_graph_replays=3,
        independent_oracle='Python whole-row arbitrary-precision bitsets; C++ bit-at-a-time witness; GPU word/lane reductions',
        CPU_oracle_CTests=1,CPU_only_toy_records=3,
        current_R423_sources_unchanged=True,frozen_R421_sources_unchanged=21,
        actual_complete_counter_image_exact_R423=True,image_sha256=device['image_sha256'],
        binary=dict(path=str(binary.relative_to(R)),sha256=sha(binary)),
        source_sha256={n:sha(R/n)for n in source_names},
        old_counter_source_sha256=old['source_sha256'],compile_commands_sha256=sha(B/'compile_commands.json'),
        remaining=['Full device counts/immutability/guards and graph argument/launch verification.',
                   'Actual loaded-module capture and unchanged complete-array CPU replay.',
                   'Opt-in original-model mask diagnostic hook.',
                   'Fresh bounded window only after R421 closure and delivery decision.'],
        normal_default_changed=False,MTP_optimization_paused=True,future_grant=False)
    (H/'preparation.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)


if __name__=='__main__':
    main()
