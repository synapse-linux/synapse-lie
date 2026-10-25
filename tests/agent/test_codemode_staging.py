# SPDX-License-Identifier: MIT
"""Offline staging/profile failures with actual pinned payload bytes; no model."""
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile

node, manifest = map(lambda value: Path(value).resolve(strict=True), sys.argv[1:3])
source = Path(__file__).resolve().parents[2]
stager = source/'tools/agent-codemode-stage.py'
notices = source/'third_party/agent-codemode-notices/sources.json'
environment = {key: value for key, value in os.environ.items()
               if key not in ('NODE_OPTIONS', 'NODE_PATH', 'NODE_COMPILE_CACHE')}

def run(argv, code=0):
    value = subprocess.run(list(map(str, argv)), cwd=root, env=environment, capture_output=True, text=True, timeout=30)
    assert value.returncode == code, (argv, value.returncode, value.stdout, value.stderr)
    return value

with tempfile.TemporaryDirectory(prefix='lie-agent-codemode-stage-') as temporary:
    root = Path(temporary)
    output = root/'installed runtime $(touch escaped)'
    def stage(destination, qualified=manifest, attribution=notices, code=0):
        return run([sys.executable, '-B', stager, '--manifest', qualified, '--notices', attribution,
                    '--output', destination], code)
    stage(output)
    matrix = json.loads((output/'payloads.json').read_text())
    assert all('root' not in record and record['relative_root'] == 'node_modules/'+record['name']
               for record in matrix['records'])
    configuration = root/'private profile with spaces'
    setup = lambda directory: [node, output/'configure.mjs', directory]
    value = json.loads(run(setup(configuration)).stdout)
    profile, runtime = Path(value['profile']), Path(value['runtime_manifest'])
    assert stat.S_IMODE(configuration.stat().st_mode) == 0o700
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in (profile, runtime))
    saved = profile.read_bytes()
    run(setup(configuration), 1)
    assert profile.read_bytes() == saved
    assert not (root/'escaped').exists()
    linked = root/'profile-link'
    linked.symlink_to(configuration, target_is_directory=True)
    run(setup(linked), 1)
    assert profile.read_bytes() == saved
    # A damaged copied byte refuses before a fresh profile directory is made.
    wasm = output/'node_modules/quickjs-wasi/quickjs.wasm'
    original = wasm.read_bytes()
    wasm.write_bytes(original+b'corruption')
    absent = root/'bad-profile'
    assert 'differs from pins' in run(setup(absent), 1).stderr
    assert not absent.exists()
    wasm.write_bytes(original)
    # Source qualification/inventory corruption and incomplete notices cannot stage.
    broken = json.loads(manifest.read_text())
    broken['records'][0]['payload_manifest_sha256'] = '0'*64
    alternate = root/'bad-sources.json'
    alternate.write_text(json.dumps(broken))
    target = root/'refused-stage'
    assert 'identity differs' in stage(target, qualified=alternate, code=1).stderr
    assert not target.exists()
    attribution = json.loads(notices.read_text())
    attribution['redistribution_notice_coverage_complete'] = False
    incomplete = root/'incomplete-notices.json'
    incomplete.write_text(json.dumps(attribution))
    assert 'inventory is incomplete' in stage(target, attribution=incomplete, code=1).stderr
    assert not target.exists()
    # Copy a private source package for the byte fault; qualified cache stays read-only.
    broken = json.loads(manifest.read_text())
    original_root = Path(broken['records'][0]['root'])
    private = root/'private-source'
    shutil.copytree(original_root, private)
    payload = private/next(iter(broken['records'][0]['files']))
    payload.write_bytes(payload.read_bytes()+b'corruption')
    broken['records'][0]['root'] = str(private)
    alternate.write_text(json.dumps(broken))
    assert 'payload bytes differ' in stage(target, qualified=alternate, code=1).stderr
    assert not target.exists()
    marker = root/'existing-output'
    marker.mkdir()
    (marker/'preserved').write_text('keep')
    stage(marker, code=1)
    assert (marker/'preserved').read_text() == 'keep'
    print('Offline payload staging, private profiles, no-overwrite, symlink and byte/inventory refusals passed.')
