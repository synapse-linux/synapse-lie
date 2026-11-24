# SPDX-License-Identifier: MIT
"""Review actual normal compilation, exact functions, tests and all three links."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import traceback
import xml.etree.ElementTree as ET

sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
read = lambda path: json.loads(Path(path).read_bytes())


def check(root):
    W = root / 'workspace'
    p, status = read(root / 'plan.json'), read(root / 'build-case-result.json')
    assert p['GPU_masked'] and status['actual_exit_code'] == 0 and not status['timed_out']
    for name, pin in read(root / 'workspace-inputs.json').items():
        assert (W / name).stat().st_size == pin['bytes'] and sha(W / name) == pin['sha256'], name
    c, receipt = read(W / 'contract.json'), read(W / 'build-receipt.json')
    assert receipt['passed'] and receipt['actual_CTests'] == 18 and receipt['numerical_TUs_compiled'] == 1
    assert not receipt['executor_recompiled'] and not receipt['C17_owner_recompiled'] and not receipt['GPU_used']
    commands = read(W / 'commands.json')
    assert commands == receipt['commands'] and commands and all(row['actual_exit_code'] == 0 for row in commands)
    tests = [row for name in ('host-contracts.xml', 'linked-key.xml') for row in ET.parse(W / name).getroot().findall('testcase')]
    expected = {f'attention_tagged_{kind}_{mode}' for kind in ('model', 'automatic', 'compatibility', 'uniform_entry') for mode in ('normal', 'sanitized')}
    expected |= {f'tagged_residency_{kind}_{mode}' for kind in ('normal', 'null_early', 'null_late') for mode in ('normal', 'sanitized')}
    expected |= {'attention_tagged_source_recipe', 'attention_tagged_automatic_policy', 'normal_key_normal', 'normal_key_sanitized'}
    assert len(tests) == 18 and {row.get('name') for row in tests} == expected
    assert all(row.get('status', 'run') == 'run' and not any(row.find(tag) is not None for tag in ('failure', 'error', 'skipped')) for row in tests)
    assert sha(W / 'canonical-executor.cpp') == c['normal_executor_sha256']
    db = read(W / 'build/runtime/compile_commands.json')
    numeric, = [row for row in db if Path(row['file']).name == 'attention_uniform_keys_normal.hip']
    args = shlex.split(numeric['command'])
    assert {'-O3', '-ffast-math', '-fno-finite-math-only', '-std=c++20'}.issubset(args)
    assert numeric == receipt['actual_public_compile_command']
    log = (W / 'build/runtime/.ninja_log').read_text().splitlines()
    produced = {(W / 'build/runtime' / row.split('\t')[3]).resolve() for row in log if row and not row.startswith('#')}
    bound = W / 'build/runtime/lie-attention-tagged/attention-qk-tagged-qualified.o'
    numeric_path = W / 'build/runtime' / args[args.index('-o') + 1]
    assert produced == {bound.resolve(), numeric_path.resolve()}, produced
    sys.path.insert(0, str(W / 'tools/qualification'))
    from hip_codeobjects import extract_codeobjects
    from amdgpu_function_isa import function_extent
    import yaml
    image, = extract_codeobjects(bound, root / 'independent-normal-image')
    assert sha(image) == receipt['normal_image_sha256']
    notes = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf', '--notes', image], text=True)
    metadata = yaml.safe_load(notes[notes.index('amdhsa.kernels:'):].split('\n...')[0])['amdhsa.kernels']
    assert {row['.name'] for row in metadata} == {row['symbol'] for row in c['qualified_functions'].values()}
    elf, = json.loads(subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf', '--elf-output-style=JSON', '--symbols', '--sections', image], text=True))
    raw = image.read_bytes()
    for phase, want in c['qualified_functions'].items():
        address, size, code = function_extent(image, want['symbol'])
        assert size == want['byte_size'] and hashlib.sha256(code).hexdigest() == want['code_sha256']
        assert next(row for row in metadata if row['.name'] == want['symbol']) == want['full_metadata']
        symbol, = [row['Symbol'] for row in elf['Symbols'] if row['Symbol']['Name']['Name'] == want['symbol'] + '.kd']
        section, = [row['Section'] for row in elf['Sections'] if row['Section']['Index'] == symbol['Section']['Value']]
        assert symbol['Type']['Name'] == 'Object' and symbol['Size'] == 64
        offset = section['Offset'] + symbol['Value'] - section['Address']
        assert section['Offset'] <= offset < offset + 64 <= section['Offset'] + section['Size'] <= len(raw)
        descriptor = bytearray(raw[offset:offset + 64]);entry = c['descriptor_layout']['entry_offset']
        assert symbol['Value'] + struct.unpack_from('<q', descriptor, entry)[0] == address
        descriptor[entry:entry + 8] = bytes(8)
        assert descriptor.hex() == c['qualified_descriptor_without_entry_hex'][phase]
    original = Path(c['parent_archive_path'])
    archive = W / receipt['archives']['model']['path']
    assert sha(archive) == receipt['archives']['model']['sha256']
    members = subprocess.check_output(['/usr/bin/ar', 't', original], text=True).splitlines()
    assert subprocess.check_output(['/usr/bin/ar', 't', archive], text=True).splitlines() == members
    for name in members:
        after = subprocess.check_output(['/usr/bin/ar', 'p', archive, name])
        assert after == (bound.read_bytes() if name == bound.name else subprocess.check_output(['/usr/bin/ar', 'p', original, name])), name
    expected_images = Counter(c['parent_image_sha256'])
    expected_images.subtract([c['replaced_parent_image_sha256']]);expected_images += Counter([sha(image)])
    assert sum(expected_images.values()) == 39
    for role, pin in receipt['binaries'].items():
        binary = W / pin['path'];assert sha(binary) == pin['sha256']
        assert Counter(sha(path) for path in extract_codeobjects(binary, root / ('independent-' + role))) == expected_images
        assert b'LIE_DIAG_ATTENTION_UNIFORM_KEYS\0' not in binary.read_bytes()
        assert str(archive) in receipt['link_commands'][role]['argv']
    for pin in c['retained_link_inputs']:
        assert sha(pin['path']) == pin['sha256'], pin['path']
    return dict(passed=True, plan_sha256=sha(root / 'plan.json'), actual_CTests=18,
        canonical_normal_source_verified=True, actual_one_numerical_TU_built=True,
        all38_unrelated_images_exact=True, exact_functions_metadata_and_descriptors=True,
        unchanged_executor_C17_owner_and_other_archive_members=True,
        three_normal_clients_linked=True, actual_linked_handle_tests_passed=True,
        GPU_used=False, model_inference=False, normal_artifact_promoted=False, future_grant=False)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    result = dict(passed=False, plan_sha256=sha(root / 'plan.json'), GPU_used=False)
    try:
        result.update(check(root))
    except BaseException as error:
        result.update(error=repr(error), traceback=traceback.format_exc())
    (root / 'independent-review.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=result['passed'], error=result.get('error'))))
    raise SystemExit(0 if result['passed'] else 1)
