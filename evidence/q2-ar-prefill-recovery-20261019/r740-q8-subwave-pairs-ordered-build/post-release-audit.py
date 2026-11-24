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
import xml.etree.ElementTree as ET
xml = ET.parse(workspace / 'ctest.xml').getroot()
records = xml.findall('testcase')
assert len(records) == 5 and {case.attrib['name'] for case in records} == {
    'q8-subwave-reader', 'q8-original-array-reader', 'q8-subwave-client-CLI',
    'q8-subwave-graph-normal', 'q8-subwave-graph-sanitized'}
assert not any(case.find(tag) is not None for case in records for tag in ('failure','error','skipped'))
assert all(case.get('status','run') == 'run' for case in records)
assert commands[2]['argv'] == ['/usr/bin/ctest','--test-dir',remote_workspace+'/client-build',
    '--output-on-failure','--output-junit',remote_workspace+'/ctest.xml']
records = [dict(name=case.attrib['name'], passed=True) for case in records]
refused = 0
sys.path.insert(0, str(workspace / 'tools/qualification'))
from amdgpu_function_isa import count_function, _INSTRUCTION
receipt = read(workspace / 'build-receipt.json')
contract = read(workspace / 'contract.json')
assert receipt['passed'] and receipt['actual_CTests'] == 5
assert sha(workspace / 'candidate.o') == receipt['contract']['objects']['candidate']['sha256']
actual = {}
for role in ('parent', 'candidate'):
    original = receipt['corrected_static_audit']['objects'][role]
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
from hip_codeobjects import verify_expected_codeobjects
roles = {role:dict(path=str(workspace/('expected-'+role+'.hsaco')),
    symbol=contract['symbols']['native' if role=='parent' else 'candidate'],
    function_sha256=contract['images'][role]['function_sha256']) for role in ('parent','candidate')}
linked = verify_expected_codeobjects(workspace / receipt['binary']['path'],home/'post-release-linked-images',roles)
assert sha(workspace / receipt['binary']['path']) == receipt['binary']['sha256']
assert actual['candidate']['image_sha256'] != contract['old_failed_candidate_image_sha256']
assert all(row['actual_exit_code']==0 for row in read(workspace/'numerical-commands.json'))
report=dict(passed=True, frozen_window_passed=False, frozen_review_exit_code=1,
    frozen_review_error='Stale build-directory pathname; actual client-build/CTest5 passed',
    actual_CTests=records, artifact_hashes_verified=len(strong['artifact_hashes']),
    compile_and_link_passed=True, selected_native_image_exact=True, native_control_recompiled=False,
    corrected_candidate_compiled=True, new_GPU_work=False, new_HIP_compilation=False,
    GPU_numerics_verified=False, operator_performance_measured=False, default_changed=False,
    objects=actual, linked_images=linked, strong_sha256=verification['strong_sha256'],
    release_sha256=verification['release_sha256'], external_retirement_passed=True, future_grant=False)
(home/'post-release-audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(passed=True, CTests=len(records), hashes=len(strong['artifact_hashes']),
    candidate_VGPR=actual['candidate']['full_metadata']['.vgpr_count'],GPU_used=False)))
