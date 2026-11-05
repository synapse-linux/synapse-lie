# SPDX-License-Identifier: MIT
"""Bind the actual R725 compiled artifact after independent schedule-aware audit.

R725's frozen build remains failed: its instruction-prefix heuristic was too
strict. No compiler rerun is hidden here; three real commands exited zero and
all original artifacts/retirement are checked before a separate GPU plan.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent
OLD = E / 'r723-hc-up-failure-arrays'
B = E / 'r725-hc-up-ordered-intrinsics-preparation'
read = lambda path: json.loads(path.read_bytes())

def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()

assert not (H / 'method-draft.json').exists()
p = read(OLD / 'method-draft.json')
bp = read(B / 'masked-build-plan.json')
v, ext = read(B / 'verification.json'), read(B / 'external-check.json')
assert v['passed'] is False and v['external_passed'] and ext['passed']
assert read(B / 'actual-masked-build-driver-result.json')['actual_child_exit_code'] == 1
br = B / bp['label']
w = br / 'workspace'
strong, release = read(br / 'strong-closure.json'), read(br / 'release.json')
assert sha(br / 'strong-closure.json') == v['strong_sha256'] == release['strong_closure_sha256']
assert sha(br / 'release.json') == v['release_sha256'] == ext['release_sha256']
for name, digest in strong['artifact_hashes'].items():
    assert sha(br / name) == digest, name
commands = read(w / 'commands.json')
assert len(commands) == 3 and all(row['actual_exit_code'] == 0 for row in commands)
assert '-fno-associative-math' in commands[0]['argv']
contract = read(w / 'contract.json')
for name, digest in contract['input_sha256'].items():
    assert sha(w / name) == digest
sys.path.insert(0, str(ROOT / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from hc_up_chain_isa import check_chains
local = ROOT / 'build/hc-up-ordered-intrinsics-r725'
local.mkdir(exist_ok=False)
for name in ('fixture', 'candidate.o'):
    shutil.copyfile(w / name, local / name)
images = extract_codeobjects(local / 'fixture', H / 'binary-images')
assert len(images) == 2 and sha(images[0]) == contract['native_image_sha256']
candidate = images[1]
assert sha(candidate) != contract['prior_candidate_image_sha256']
rows = {}
for kind, symbol in zip(('normal', 'witness'), contract['candidate_symbols'], strict=True):
    text = subprocess.check_output(['/usr/bin/llvm-objdump', '--disassemble-symbols=' + symbol, str(candidate)], text=True)
    (H / (kind + '-ISA.txt')).write_text(text)
    rows[kind] = check_chains(candidate, symbol, text)
    old = E / 'r716-hc-up-subwave-preparation'
    try:
        check_chains(old / 'private-images/co00.hsaco', symbol, (old / ('candidate-' + kind + '-ISA.txt')).read_text())
    except AssertionError as error:
        rows[kind]['actual_original_bad_module_refused'] = str(error)
    else:
        raise AssertionError('Actual known bad module admitted')
    try:
        check_chains(candidate, symbol, text.replace('v_fma_mix_f32', 'v_fma_mix_f64', 1))
    except (AssertionError, ValueError):
        rows[kind]['changed_ISA_refused'] = True
    else:
        raise AssertionError('Changed ISA admitted')
(H / 'compiler-chain-audit.json').write_text(json.dumps(dict(passed=True, CPU_only=True, GPU_used=False, functions=rows), indent=2) + '\n')
build = dict(passed=True, GPU_used=False, actual_compile_commands_exit0=True,
             frozen_build_gate_passed=False, original_failed_build_retained=True,
             independent_post_release_static_audit_passed=True,
             native_image_exact=True, candidate_recompiled_with_ordered_chains=True,
             binary=dict(path=str((local / 'fixture').relative_to(ROOT)), sha256=sha(local / 'fixture')),
             numerical_object=dict(path=str((local / 'candidate.o').relative_to(ROOT)), sha256=sha(local / 'candidate.o')),
             images={role:dict(path=str(image.relative_to(ROOT)),sha256=sha(image),bytes=image.stat().st_size)
                     for role,image in zip(('parent','candidate'),images,strict=True)},
             compiler_chain_audit_sha256=sha(H / 'compiler-chain-audit.json'),
             original_build_verification_sha256=sha(B / 'verification.json'),
             actual_GPU_numerics=False, actual_operator_timing=False, normal_default_changed=False)
(H / 'local-build-verification.json').write_text(json.dumps(build, indent=2) + '\n')
for name in ('window-runner.py','core-case.py','review.py','launch-window.py','drive-window.py',
             'external-check.py','test-method.py','bootstrap.json','collect.py'):
    shutil.copyfile(OLD / name, H / name)
new_label = 'lie-hc-up-ordered-component-20261105-r726'
p.update(label=new_label, predecessor_pending=bp['label'], diagnostic_failure_recovery=False,
         build_proof_sha256=sha(H / 'local-build-verification.json'),
         hypothesis='Preserve the original separate twelve/eight F32 FMA chains in the two-hidden-per-wave HC-up candidate using a private no-associative-math compile. Require the unchanged complete exact output, FP64, guards and changed-input graph oracle before any timing claim.',
         image_role_purpose={'numerical':'Byte-exact selected native object versus the actual R725 compiler-order-corrected private subwave image. No normal/model caller change.'})
p['numerical_contract']['numerical_object_recompiled'] = True
p['local_inputs'] = {name: str((H / name).relative_to(ROOT)) if name in ('core-case.py','review.py') else path
                     for name,path in p['local_inputs'].items()}
p['local_inputs'].update({'fixture-numerical':build['binary']['path'],
                         'expected-parent.hsaco':build['images']['parent']['path'],
                         'expected-candidate.hsaco':build['images']['candidate']['path']})
p['loaded_images']['numerical'] = {role:{key:build['images'][role][key] for key in ('bytes','sha256')}
                                    for role in ('parent','candidate')}
p['child_plans']['numerical']['loaded_images'] = copy.deepcopy(p['loaded_images']['numerical'])
p['child_plan_sha256']['numerical'] = hashlib.sha256((json.dumps(p['child_plans']['numerical'],sort_keys=True,indent=2)+'\n').encode()).hexdigest()
p['expected_image_sha256'] = {p['case_image_files']['numerical'][role]:row['sha256'] for role,row in p['loaded_images']['numerical'].items()}
p['staged_sha256'] = {name:sha(ROOT / path) for name,path in p['local_inputs'].items()}
p['staged_sizes'] = {name:(ROOT / path).stat().st_size for name,path in p['local_inputs'].items()}
# Keep the same strict frozen scope keys and all eighteen ownership helpers.
source = (H / 'window-runner.py').read_text()
tree = ast.parse(source)
fn = next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='validate_scope')
node = next(node for node in fn.body if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='expected' for t in node.targets))
keys = ast.literal_eval(node.value)
lines = source.splitlines(True)
lines[node.lineno-1:node.end_lineno] = ['    expected=' + repr({key:p[key] for key in keys}) + '\n']
(H / 'window-runner.py').write_text(''.join(lines))
(H / 'external-check.py').write_text((H / 'external-check.py').read_text().replace(read(OLD / 'method-draft.json')['label'],new_label))
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:
    p[key] = sha(H / name)
p['source_sha256'] = {name:sha(ROOT/name) for name in p['source_sha256']}
for path in [ROOT / 'tools/qualification/hc-up-subwave-compose.py',
             ROOT / 'tools/qualification/hc_up_subwave_kernel/CMakeLists.txt',
             ROOT / 'tools/qualification/hc_up_chain_isa.py', H / 'compiler-chain-audit.json',
             B / 'build-ordered.py', H / 'local-build-verification.json']:
    p['source_sha256'][str(path.relative_to(ROOT))] = sha(path)
(H / 'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(passed=True,local_fixture_sha256=build['binary']['sha256'],candidate_image=build['images']['candidate'],GPU_used=False)))
