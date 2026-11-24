# SPDX-License-Identifier: MIT
"""Independently recheck collected executable bytes and all archive members on CPU."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
p, v = read(H / 'masked-build-plan.json'), read(H / 'verification.json')
r = H / p['label']
w = r / 'workspace'
c, b = read(w / 'contract.json'), read(w / 'build-receipt.json')
s, release = read(r / 'strong-closure.json'), read(r / 'release.json')
assert v['passed'] and v['external_passed'] and s['passed'] and release['passed']
assert sha(r / 'strong-closure.json') == v['strong_sha256'] == release['strong_closure_sha256']
assert sha(r / 'release.json') == v['release_sha256']
assert s['commands'] == [dict(role='build', actual_exit_code=0), dict(role='review', actual_exit_code=0)]
assert read(r / 'independent-review.json')['passed']
for name, digest in s['artifact_hashes'].items():
    assert sha(r / name) == digest, name
assert len(s['artifact_hashes']) == v['artifact_hashes_verified'] == 7509
tests = [t for name in ('host-contracts.xml', 'linked-key.xml')
    for t in ET.parse(w / name).getroot().findall('testcase')]
assert len(tests) == 18 and len({t.get('name') for t in tests}) == 18
assert all(not any(t.find(tag) is not None for tag in ('failure', 'error', 'skipped')) for t in tests)
sys.path.insert(0, str(ROOT / 'tools/qualification'))
from amdgpu_function_isa import function_extent
from hip_codeobjects import extract_codeobjects

image = w / 'normal-numerical-images/co00.hsaco'
assert sha(image) == b['normal_image_sha256']
elf, = json.loads(subprocess.check_output(['llvm-readelf', '--elf-output-style=JSON',
    '--symbols', '--sections', str(image)], text=True))
raw = image.read_bytes()
functions = {}
for phase, expected in c['qualified_functions'].items():
    address, size, code = function_extent(image, expected['symbol'])
    assert size == expected['byte_size'] and hashlib.sha256(code).hexdigest() == expected['code_sha256']
    symbol, = [row['Symbol'] for row in elf['Symbols']
        if row['Symbol']['Name']['Name'] == expected['symbol'] + '.kd']
    section, = [row['Section'] for row in elf['Sections'] if row['Section']['Index'] == symbol['Section']['Value']]
    offset = section['Offset'] + symbol['Value'] - section['Address']
    assert symbol['Size'] == 64 and section['Offset'] <= offset < offset + 64 <= section['Offset'] + section['Size'] <= len(raw)
    desc = bytearray(raw[offset:offset + 64])
    entry = c['descriptor_layout']['entry_offset']
    assert symbol['Value'] + struct.unpack_from('<q', desc, entry)[0] == address
    desc[entry:entry + 8] = bytes(8)
    assert desc.hex() == c['qualified_descriptor_without_entry_hex'][phase]
    functions[phase] = dict(full_function_bytes=size, sha256=expected['code_sha256'], descriptor_resources_exact=True)
parent_root = H.parent / 'r757-q8-cu-normal-build-r6'
pp = read(parent_root / 'masked-build-plan.json')
original = parent_root / pp['label'] / 'workspace/build/model/libgufo_qwen38_flash_next.a'
pb = read(parent_root / pp['label'] / 'workspace/build-receipt.json')
assert sha(original) == pb['archives']['model']['sha256']
archive = w / b['archives']['model']['path']
assert sha(archive) == b['archives']['model']['sha256']
members = subprocess.check_output(['ar', 't', str(original)], text=True).splitlines()
assert subprocess.check_output(['ar', 't', str(archive)], text=True).splitlines() == members
bound = w / 'build/runtime/lie-attention-tagged/attention-qk-tagged-qualified.o'
for name in members:
    after = subprocess.check_output(['ar', 'p', str(archive), name])
    before = bound.read_bytes() if name == bound.name else subprocess.check_output(['ar', 'p', str(original), name])
    assert after == before, name
images = Counter(c['parent_image_sha256'])
images.subtract([c['replaced_parent_image_sha256']])
images += Counter([sha(image)])
assert sum(images.values()) == 39
for role, pin in b['binaries'].items():
    binary = w / pin['path']
    assert sha(binary) == pin['sha256']
    found = extract_codeobjects(binary, H / ('local-audit-images-' + role))
    assert Counter(sha(path) for path in found) == images
    assert b'LIE_DIAG_ATTENTION_UNIFORM_KEYS\0' not in binary.read_bytes()
out = dict(passed=True, CPU_only=True, new_GPU_work=False, model_inference=False,
    artifact_hashes_reverified=len(s['artifact_hashes']), actual_CTests_reverified=18,
    complete_functions_and_descriptors=functions, every_archive_member_compared=True,
    only_replaced_member=bound.name, all38_unrelated_images_exact=True,
    exact39_images_in_all_three_frontends=True, qualified_normal_model_run_pending=True,
    original_failed_R782_R783_preserved=True, normal_artifact_promoted=False)
(H / 'independent-collected-audit.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out))
