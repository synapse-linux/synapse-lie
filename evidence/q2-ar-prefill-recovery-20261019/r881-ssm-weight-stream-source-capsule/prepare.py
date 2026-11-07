# SPDX-License-Identifier: MIT
"""CPU-only source/code-artifact custody; no stage, admission, build or GPU run."""
import ast
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tarfile

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
Q = R / 'tools/qualification'
sha = lambda raw: hashlib.sha256(raw).hexdigest()
read = lambda path: json.loads(path.read_bytes())
EXTENSIONS = {'.py', '.h', '.hpp', '.inc', '.hip', '.cpp', '.json', '.in'}


def main():
    package = H / 'package'
    if package.exists():
        raise ValueError('Refuse to overwrite an existing SSM source capsule')
    package.mkdir()
    # Reuse the proven SSM source envelope, with current bytes and explicit
    # additions. No source is imported from another repository or workspace.
    previous = read(E / 'r813-ssm-epilogue-vector-link/package/workspace-inputs.json')
    names = {name for name in previous if name.startswith(
        ('include/', 'kernels/', 'src/', 'tools/', 'third_party/')) or name == 'LICENSE'}
    for base in ['include', 'kernels/hip/qwen_flash']:
        names.update(str(p.relative_to(R)) for p in (R / base).rglob('*')
                     if p.is_file() and p.suffix in ('.h', '.hpp', '.inc'))
    for p in Q.iterdir():
        if p.is_file() and (p.suffix in ('.h', '.hpp', '.inc') or
                           p.suffix == '.py' and p.name.startswith(('ssm-', 'test-ssm-', 'review-ssm-'))):
            names.add(str(p.relative_to(R)))
    names.update('tools/qualification/' + name for name in [
        'ssm-weight-stream-probe.hip', 'ssm-weight-stream-compiler-probe.cpp',
        'ssm_weight_stream/CMakeLists.txt', 'ssm_weight_stream_build/CMakeLists.txt',
        'ssm_weight_stream_component/CMakeLists.txt', 'ssm_cu_mode_component/symbols.h.in',
        'ssm-wave16-gpu.cpp', 'capture-loaded-main.cpp'])
    # Resolve existing repository-local literal dependencies. SDK/stdlib and
    # generated private includes remain explicit build-time dependencies.
    todo = list(names)
    while todo:
        name = todo.pop()
        source = R / name
        if not source.is_file() or source.is_symlink() or not source.resolve().is_relative_to(R):
            raise ValueError('Unavailable/foreign SSM source: ' + name)
        if source.suffix != '.py':
            continue
        tree = ast.parse(source.read_bytes())
        literals = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
                    and isinstance(n.value, str) and Path(n.value).suffix in EXTENSIONS]
        literals += [n.name.replace('.', '/') + '.py' for node in ast.walk(tree)
                     if isinstance(node, ast.Import) for n in node.names]
        for value in literals:
            if '\n' in value or Path(value).is_absolute() or '..' in Path(value).parts:
                continue
            for p in [source.parent / value, Q / value, R / value]:
                if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(R):
                    relative = str(p.relative_to(R))
                    if relative not in names:
                        names.add(relative);todo.append(relative)
                    break
    payload = {name: (R / name).read_bytes() for name in sorted(names)}
    # These SSM-owned sources/headers must remain exact to the imported native
    # implementation, even though unrelated Q8 declarations have grown.
    native_seed = E / 'r812-ssm-epilogue-vector-build/package/inputs'
    native_manifest = read(native_seed / 'source-inputs.json')
    exact_names = [
        'kernels/hip/qwen_flash/f16_projection.hip',
        'kernels/hip/qwen_flash/f16_projection_body.inc',
        'kernels/hip/qwen_flash/ssm_q8_buffer.hpp',
        'src/models/qwen_f16_projection.c', 'src/models/qwen_ssm_component.c',
        'include/lie/hip_qwen_f16_projection.h', 'include/lie/qwen_f16_projection.h',
        'include/lie/qwen_ssm_component.h']
    for name in exact_names:
        if sha(payload[name]) != native_manifest[name]['sha256']:
            raise ValueError('Selected SSM numerical/interface source changed: ' + name)
    selected = E / 'r757-q8-cu-normal-build-r6/lie-q8-cu-normal-build-20261105-r757/workspace'
    receipt = read(selected / 'build-receipt.json')
    artifact_sources = {}
    for role, archive_role in [('native', 'model'), ('matrix', 'matrix')]:
        row = receipt['archives'][archive_role]
        path = selected / row['path']
        raw = path.read_bytes()
        if not raw.startswith(b'!<arch>\n') or sha(raw) != row['sha256']:
            raise ValueError('Imported numerical archive differs: ' + role)
        payload['inputs/' + role + '.a'] = raw
        artifact_sources['inputs/' + role + '.a'] = str(path.relative_to(R))
    native_contract = read(native_seed / 'input-contract.json')
    operations = []
    for args in [['ar', 't', str(selected / receipt['archives']['model']['path'])],
                 ['ar', 'p', str(selected / receipt['archives']['model']['path']), 'f16_projection.hip.o']]:
        result = subprocess.run(args, capture_output=True, timeout=60)
        operations.append(dict(argv=args, actual_exit_code=result.returncode, stdout_bytes=len(result.stdout)))
        (H / 'artifact-commands.json').write_text(json.dumps(operations, indent=2) + '\n')
        if result.returncode:
            raise ValueError('Native code archive extraction failed')
        if args[1] == 't':
            if result.stdout.decode().splitlines().count('f16_projection.hip.o') != 1:
                raise ValueError('Missing or ambiguous selected native member')
        else:
            if sha(result.stdout) != native_contract['native_object_sha256']:
                raise ValueError('Extracted native object differs from qualified object')
            payload['inputs/native.o'] = result.stdout
    native_image = (native_seed / 'inputs/native.hsaco').read_bytes()
    if sha(native_image) != native_contract['native_image_sha256']:
        raise ValueError('Qualified complete native image differs')
    payload['inputs/native.hsaco'] = native_image
    contract = {key: native_contract[key] for key in
                ['native_object_sha256', 'native_image_sha256', 'native_symbols', 'native_function_sha256']}
    contract.update(schema='lie.ssm-weight-stream-build-input.v1',
        native_archive_sha256=sha(payload['inputs/native.a']),
        matrix_archive_sha256=sha(payload['inputs/matrix.a']), future_grant=False)
    payload['input-contract.json'] = (json.dumps(contract, indent=2) + '\n').encode()
    payload['build-ssm.py'] = b'''# SPDX-License-Identifier: MIT
import importlib.util
from pathlib import Path
root=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('ssm_weight_policy_build',root/'tools/qualification/ssm-weight-stream-build.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.build(root)
'''
    rows = {name: dict(bytes=len(raw), sha256=sha(raw)) for name, raw in sorted(payload.items())}
    payload['source-inputs.json'] = (json.dumps(rows, indent=2) + '\n').encode()
    inventory = {name: dict(bytes=len(raw), sha256=sha(raw)) for name, raw in sorted(payload.items())}
    (package / 'workspace-inputs.json').write_text(json.dumps(inventory, indent=2) + '\n')
    with (package / 'workspace.tar.gz').open('xb') as output:
        with gzip.GzipFile(fileobj=output, mode='wb', filename='', mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode='w', format=tarfile.PAX_FORMAT) as archive:
                for name, raw in sorted(payload.items()):
                    info = tarfile.TarInfo(name);info.mode=0o644;info.size=len(raw)
                    archive.addfile(info, io.BytesIO(raw))
    result = dict(source_capsule_prepared=True, GPU_plan_frozen=False,
        source_files=len(names), files=len(inventory), bytes=sum(row['bytes'] for row in inventory.values()),
        archive_sha256=sha((package / 'workspace.tar.gz').read_bytes()),
        manifest_sha256=sha((package / 'workspace-inputs.json').read_bytes()),
        actual_remote_access=False, actual_CMake_CTest_HIP=False, GPU_used=False,
        original_model_payload_read_or_hashed=False, artifact_sources=artifact_sources,
        exact_SSM_source_sha256={name: sha(payload[name]) for name in exact_names},
        other_matrix_header_sha256=dict(current=sha(payload['include/lie/qwen_matrix.h']),
            retained=native_manifest['include/lie/qwen_matrix.h']['sha256']),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
        normal_default_changed=False, future_grant=False)
    (H / 'preparation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in
                     ['exact_SSM_source_sha256','artifact_sources','other_matrix_header_sha256']}))


if __name__ == '__main__':
    main()
