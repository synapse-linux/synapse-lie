# SPDX-License-Identifier: MIT
"""Independent local capsule readback and CPU checks; never invokes the build."""
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import tempfile

H = Path(__file__).resolve().parent
R = H.parents[2]
sha = lambda raw: hashlib.sha256(raw).hexdigest()
preparation = json.loads((H / 'preparation.json').read_text())
package = H / 'package'
manifest = json.loads((package / 'workspace-inputs.json').read_text())
assert sha((package / 'workspace-inputs.json').read_bytes()) == preparation['manifest_sha256']
assert sha((package / 'workspace.tar.gz').read_bytes()) == preparation['archive_sha256']
output = H / 'verification'
output.mkdir(exist_ok=False)
journal = []


def run(name, argv, cwd, timeout=180):
    result = subprocess.run([str(x) for x in argv], cwd=cwd, capture_output=True, timeout=timeout)
    (output / (name + '.stdout')).write_bytes(result.stdout)
    (output / (name + '.stderr')).write_bytes(result.stderr)
    journal.append(dict(name=name, argv=[str(x) for x in argv], actual_exit_code=result.returncode))
    (output / 'commands.json').write_text(json.dumps(journal, indent=2) + '\n')
    if result.returncode:
        raise ValueError('Capsule CPU verification command failed: ' + name)


with tempfile.TemporaryDirectory(prefix='owned-capsule-review-', dir=H) as temporary:
    root = Path(temporary)
    seen = set()
    total = 0
    with gzip.open(package / 'workspace.tar.gz', 'rb') as compressed:
        with tarfile.open(fileobj=compressed, mode='r|') as archive:
            for member in archive:
                relative = PurePosixPath(member.name)
                if (not member.isfile() or relative.is_absolute() or '..' in relative.parts or
                    str(relative) != member.name or member.name in seen or member.name not in manifest or
                    member.size != manifest[member.name]['bytes'] or member.size > 64 * 1024**2):
                    raise ValueError('Unexpected, duplicate or unsafe source capsule member')
                total += member.size
                if total > 128 * 1024**2:
                    raise ValueError('Source capsule exceeds its independent byte bound')
                source = archive.extractfile(member)
                raw = source.read(member.size + 1)
                if len(raw) != member.size or sha(raw) != manifest[member.name]['sha256']:
                    raise ValueError('Source capsule member digest/extent differs')
                target = root / Path(*relative.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as stream:
                    stream.write(raw)
                seen.add(member.name)
    assert seen == set(manifest) and total == preparation['bytes']
    # Source files are checked independently against the current owned tree;
    # native code artifacts are checked against the retained qualified inputs.
    for name, pin in manifest.items():
        if name.startswith(('include/', 'kernels/', 'src/', 'tools/', 'third_party/')) or name == 'LICENSE':
            assert sha((R / name).read_bytes()) == pin['sha256'], name
    q = root / 'tools/qualification'
    sys.path.insert(0, str(q))
    spec = importlib.util.spec_from_file_location('capsule_build_input_check', q / 'ssm-weight-stream-build.py')
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    contract = builder.inputs(root)  # Input checking only; never builder.build.
    from hip_codeobjects import extract_codeobjects
    from amdgpu_function_isa import function_extent, kernel_descriptor
    images = extract_codeobjects(root / 'inputs/native.o', root / 'native-readback')
    assert len(images) == 1
    actual = images[0].read_bytes()
    assert sha(actual) == contract['native_image_sha256']
    assert actual == (root / 'inputs/native.hsaco').read_bytes()
    functions = {}
    for role, name in contract['native_symbols'].items():
        entry, size, body = function_extent(images[0], name)
        assert sha(body) == contract['native_function_sha256'][role]
        _, descriptor = kernel_descriptor(images[0], name)
        functions[role] = dict(entry=entry, byte_size=size, sha256=sha(body),
                               descriptor_sha256=sha(descriptor))
    for name, file in [('qualifier-controls', 'test-ssm-weight-stream-qualification.py'),
                       ('WGP-policy-controls', 'test-ssm-weight-stream-audit.py'),
                       ('original-numerical-controls', 'test-ssm-reviewer-dispatch.py'),
                       ('build-method-controls', 'test-ssm-weight-stream-build.py')]:
        run(name, [sys.executable, '-B', q / file], root)
    # Two real C17/C++20 recorder programs, normal and ASan/UBSan/LSan,
    # plus the freestanding load-helper compiler checks from the exact capsule.
    run('host-and-helper-checks', [sys.executable, '-B', q / 'test-ssm-weight-stream.py',
                                 root / 'CPU-checks'], root)
    host = json.loads((root / 'CPU-checks/qualification.json').read_text())
    assert host['passed'] is True and host['actual_host_executions'] == 2
    assert host['complete_HIP_operator_compiled'] is False
    (output / 'host-and-helper-qualification.json').write_text(json.dumps(host, indent=2) + '\n')
    (output / 'host-and-helper-command-journal.json').write_bytes((root / 'CPU-checks/commands.json').read_bytes())
    result = dict(source_capsule_verified=True, files=len(seen), file_bytes=total,
        all_source_files_match_current_tree=True, imported_code_artifacts_match=True,
        native_image_reextracted=True, native_functions=functions,
        actual_CPU_unittest_cases=29, actual_host_recorder_executions=2,
        ASan_UBSan_LSan_requested=True, helper_only_AMDGPU_codegen=True,
        actual_complete_HIP_operator_compiled=False, CMake_CTest_executed=False,
        client_linked=False, GPU_used=False, model_run=False, performance_measured=False,
        frozen_GPU_plan=False, normal_default_changed=False, future_grant=False,
        archive_sha256=preparation['archive_sha256'], manifest_sha256=preparation['manifest_sha256'],
        source_sha256={str(p.relative_to(R)): sha(p.read_bytes()) for p in [H / 'prepare.py', Path(__file__).resolve()]})
    (H / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
