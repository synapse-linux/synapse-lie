# SPDX-License-Identifier: MIT
"""Independently check source composition, four CTests and all retained images."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import traceback
import xml.etree.ElementTree as ET


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check(root):
    read = lambda path: json.loads(path.read_bytes())
    W = root / 'workspace'
    p, status = read(root / 'plan.json'), read(root / 'build-case-result.json')
    assert p['GPU_masked'] and status['actual_exit_code'] == 0 and not status['timed_out']
    for name, pin in read(root / 'workspace-inputs.json').items():
        assert (W / name).stat().st_size == pin['bytes'] and sha(W / name) == pin['sha256'], name
    c, receipt = read(W / 'contract.json'), read(W / 'build-receipt.json')
    assert receipt['passed'] and receipt['actual_CTests'] == 4 and receipt['numerical_TUs_compiled'] == 0
    assert receipt['all39_GPU_images_exact'] and not receipt['GPU_used']
    assert sha(W / 'canonical-executor.cpp') == c['expected_executor_sha256'] == receipt['canonical_executor_sha256']
    tests = ET.parse(W / 'host-contracts.xml').getroot().findall('testcase')
    assert len(tests) == 4 and {row.get('name') for row in tests} == {
        f'matrix_{kind}_{mode}' for kind in ('scope', 'routes') for mode in ('normal', 'sanitized')}
    assert all(not any(row.find(tag) is not None for tag in ('failure', 'error', 'skipped')) for row in tests)
    commands = read(W / 'commands.json')
    assert commands == receipt['commands'] and all(row['actual_exit_code'] == 0 for row in commands)
    assert len([row for row in commands if row['label'] == 'compile-host-executor']) == 1
    original = Path(c['parent_archive_path'])
    archive = W / receipt['archive']['path']
    assert sha(archive) == receipt['archive']['sha256']
    members = subprocess.check_output(['/usr/bin/ar', 't', original], text=True).splitlines()
    assert subprocess.check_output(['/usr/bin/ar', 't', archive], text=True).splitlines() == members
    for name in members:
        expected = (W / 'build/model/executor.cpp.o').read_bytes() if name == 'executor.cpp.o' else subprocess.check_output(['/usr/bin/ar', 'p', original, name])
        assert subprocess.check_output(['/usr/bin/ar', 'p', archive, name]) == expected, name
    sys.path.insert(0, str(W / 'tools/qualification'))
    from hip_codeobjects import extract_codeobjects
    assert set(receipt['binaries']) == {'bench', 'server', 'captured'}
    for role, pin in receipt['binaries'].items():
        binary = W / pin['path']
        assert sha(binary) == pin['sha256']
        images = extract_codeobjects(binary, root / ('independent-' + role))
        assert Counter(sha(path) for path in images) == Counter(c['expected_image_sha256'])
        assert sha(W / 'build/model' / (role + '-fatbin.bin')) == receipt['shared_fatbin_sha256']
        assert str(archive) in receipt['link_commands'][role]['argv']
    for pin in c['retained_link_inputs']:
        assert sha(pin['path']) == pin['sha256']
    return dict(passed=True, plan_sha256=sha(root / 'plan.json'), actual_CTests=4,
        numerical_TUs_compiled=0, host_executor_recompiled=True, all39_GPU_images_exact=True,
        three_normal_clients_linked=True, public_source_composition_verified=True,
        strict_parent_catalog_validation_preserved=True, unchanged_other_archive_members=True,
        GPU_used=False, model_inference=False, actual_crash_replay_qualified=False, future_grant=False)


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
