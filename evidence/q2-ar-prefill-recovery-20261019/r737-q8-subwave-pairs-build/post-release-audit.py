# SPDX-License-Identifier: MIT
"""Verify closed build artifacts independently; never relabel its review exit1."""
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import yaml

home = Path(__file__).resolve().parent
root = home.parents[2]
plan = json.loads((home / 'masked-build-plan.json').read_text())
run = home / plan['label']
workspace = run / 'workspace'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_text())
strong, release = read(run / 'strong-closure.json'), read(run / 'release.json')
verification = read(home / 'verification.json')
assert not verification['passed'] and verification['external_passed']
assert strong['commands'] == [dict(role='build', actual_exit_code=0), dict(role='review', actual_exit_code=1)]
assert sha(run / 'strong-closure.json') == release['strong_closure_sha256'] == verification['strong_sha256']
assert sha(run / 'release.json') == verification['release_sha256']
for name, digest in strong['artifact_hashes'].items():
    assert sha(run / name) == digest, name
commands = read(workspace / 'commands.json')
assert len(commands) == 3 and all(x['actual_exit_code'] == 0 for x in commands)
remote_workspace = str(Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run') / plan['label'] / 'workspace')
names = ['q8-subwave-source-composition', 'q8-subwave-headers-normal', 'q8-subwave-entry-normal',
         'q8-subwave-headers-sanitized', 'q8-subwave-entry-sanitized']
host = home.parent / 'r736-q8-subwave-pairs-preparation/host-normal'
expected_outputs = [read(host / name) for name in (
    'composition.log', 'run-c17-headers.log', 'run-cxx20-contracts.log',
    'run-c17-headers.log', 'run-cxx20-contracts.log')]


def ctests(text):
    pattern = r'^(\d+)/(\d+) Testing: ([^\n]+)\n(.*?)(?=^\d+/\d+ Testing:|^End testing:|\Z)'
    records = re.findall(pattern, text, re.MULTILINE | re.DOTALL)
    assert len(records) == 5 and len(re.findall(r'^End testing:', text, re.MULTILINE)) == 1
    result = []
    for index, ((ordinal, total, name, body), expected) in enumerate(zip(records, names), 1):
        assert (int(ordinal), int(total), name) == (index, 5, expected)
        assert f'{index}/5 Test: {name}\n' in body
        assert len(re.findall(r'^Test Passed\.$', body, re.MULTILINE)) == 1
        assert not re.search(r'^Test (?:Failed|Not Run)', body, re.MULTILINE)
        commands = re.findall(r'^Command: (.+)$', body, re.MULTILINE)
        assert len(commands) == 1
        argv = shlex.split(commands[0])
        expected_argv = ['/usr/bin/python3', '-B', remote_workspace + '/tools/qualification/test-q8-subwave-pairs-compose.py'] \
            if index == 1 else [remote_workspace + '/build/' + name]
        assert argv == expected_argv
        assert body.count('<end of output>') == 1
        output = body.split('Output:\n----------------------------------------------------------\n', 1)[1].split('<end of output>', 1)[0]
        actual = json.loads(output)
        assert actual == expected_outputs[index - 1]
        result.append(dict(name=name, argv=argv, actual_output=actual, passed=True))
    return result


log = (workspace / 'build/Testing/Temporary/LastTest.log').read_text()
records = ctests(log)
mutations = [log.replace('1/5 Testing:', '1/4 Testing:', 1),
             log.replace('2/5 Testing:', '1/5 Testing:', 1),
             log.replace('Test Passed.', 'Test Failed.', 1),
             log.replace('Test Passed.', 'Test Not Run.', 1),
             log.replace('<end of output>', '<missing output>', 1),
             log.replace('"GPU_used": false', '"GPU_used": true', 1),
             log.replace('"coordinates_checked":640', '"coordinates_checked":639', 1),
             log.replace('test-q8-subwave-pairs-compose.py', 'other.py', 1),
             log[:log.index('5/5 Testing:')], log + log]
refused = 0
for bad in mutations:
    assert bad != log
    try:
        ctests(bad)
    except (AssertionError, IndexError, ValueError):
        refused += 1
    else:
        raise AssertionError('Defective CTest record accepted')
sys.path.insert(0, str(workspace / 'tools/qualification'))
from amdgpu_function_isa import count_function, _INSTRUCTION
receipt = read(workspace / 'build-receipt.json')
contract = read(workspace / 'contract.json')
assert receipt['passed'] and receipt['actual_CTests'] == 5
assert sha(workspace / 'candidate.o') == receipt['candidate_object_sha256']
actual = {}
for role in ('parent', 'candidate'):
    original = receipt['static_audit']['objects'][role]
    directory = workspace / 'numerical-images' / role
    image = directory / 'co00.hsaco'
    assert sha(image) == original['image_sha256']
    if role == 'parent':
        assert sha(image) == contract['selected_parent_image_sha256']
        assert sha(workspace / 'control-vector.o') == contract['selected_parent_object_sha256']
    notes = subprocess.check_output(['/usr/bin/llvm-readelf', '--notes', str(image)], text=True)
    metadata = yaml.safe_load(notes[notes.index('amdhsa.kernels:'):].split('\n...')[0])['amdhsa.kernels']
    assert len(metadata) == original['metadata_kernel_count']
    symbol = original['target']['symbol']
    matches = [row for row in metadata if row['.name'] == symbol]
    assert matches == [original['target']['full_metadata']]
    disassembly = subprocess.check_output(['/usr/bin/llvm-objdump', '--disassemble-symbols=' + symbol, str(image)], text=True)
    counted = count_function(image, symbol, disassembly)
    expected = {key: value for key, value in original['target'].items() if key != 'full_metadata'}
    # LLVM23 renamed this opcode in its text renderer. Require the complete
    # address/encoded-word sequence to match the frozen LLVM22 disassembly;
    # only the one observed name pair is allowed to differ. Both raw counts stay.
    remote_text = (directory / 'target-ISA.txt').read_text()
    remote_packets = [m.groups() for m in _INSTRUCTION.finditer(remote_text)]
    local_packets = [m.groups() for m in _INSTRUCTION.finditer(disassembly)]
    assert len(remote_packets) == len(local_packets)
    aliases = 0
    for remote_packet, local_packet in zip(remote_packets, local_packets):
        old_name, old_address, old_words = remote_packet
        new_name, new_address, new_words = local_packet
        assert int(old_address, 16) == int(new_address, 16)
        assert old_words.split() == new_words.split()
        if old_name != new_name:
            assert (old_name, new_name) == ('v_dot4_i32_iu8', 'v_dot4_i32_i8')
            aliases += 1
    normalized = dict(counted)
    normalized['instructions'] = dict(counted['instructions'])
    if aliases:
        assert normalized['instructions'].pop('v_dot4_i32_i8') == aliases
        normalized['instructions']['v_dot4_i32_iu8'] = aliases
    assert normalized == expected
    (home / (role + '-post-release-ISA.txt')).write_text(disassembly)
    actual[role] = dict(**counted, full_metadata=matches[0], image_sha256=sha(image),
        exact_packet_addresses_and_encoded_words=True, LLVM23_dot4_name_aliases=aliases)
assert actual['candidate']['full_metadata']['.group_segment_fixed_size'] == 0
assert actual['candidate']['instructions'].get('s_barrier', 0) == 0
assert actual['candidate']['full_metadata']['.private_segment_fixed_size'] == 0
assert actual['candidate']['full_metadata']['.vgpr_spill_count'] == 0
assert actual['candidate']['full_metadata']['.sgpr_spill_count'] == 0
report = dict(passed=True, GPU_used=False, scope='Independent CPU post-release artifact qualification; original remote review remains exit1',
    frozen_review_exit_code=1, frozen_window_passed=False, compile_and_CTest_exit_codes=[0, 0, 0],
    actual_CTests=records, CTest_negative_controls_refused=refused,
    artifact_hashes_verified=len(strong['artifact_hashes']), selected_native_image_exact=True,
    native_control_recompiled=False, new_HIP_compilation=False, new_GPU_work=False,
    GPU_numerics_verified=False, GPU_graphs_verified=False, operator_performance_measured=False,
    model_performance_measured=False, default_changed=False, objects=actual,
    local_disassembler_version=subprocess.check_output(['/usr/bin/llvm-objdump', '--version'], text=True),
    existing_PyYAML=dict(path=yaml.__file__, version=yaml.__version__, sha256=sha(yaml.__file__)),
    earlier_CPU_validation_failures_retained=True,
    strong_sha256=verification['strong_sha256'], release_sha256=verification['release_sha256'],
    external_retirement_passed=True, future_grant=False)
(home / 'post-release-audit.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(dict(passed=True, actual_CTests=len(records), reader_refusals=refused,
                      artifact_hashes_verified=len(strong['artifact_hashes']), GPU_used=False,
                      candidate_VGPR=actual['candidate']['full_metadata']['.vgpr_count'],
                      candidate_LDS=actual['candidate']['full_metadata']['.group_segment_fixed_size'],
                      candidate_spill_bytes=actual['candidate']['full_metadata']['.private_segment_fixed_size'])))
