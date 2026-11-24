# SPDX-License-Identifier: MIT
"""Export bounded owned source/reference inputs only; no remote contact/admission."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
T = ROOT/'tools/qualification'
E = H.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    assert not (H/'package').exists(), 'No implicit source-package overwrite'
    assert read(H/'audit-final-thermal/result.json')['exit_code'] == 0
    assert read(H/'build-contracts-thermal/result.json')['exit_code'] == 0
    assert read(H/'audit-final/result.json')['negative_control_count'] == 55
    assert read(H/'build-contracts.json')['negative_control_count'] == 99
    source = read(E/'r845-hc-down-panel-pair-preparation/preparation.json')
    # R846 intentionally adds the actual-build reference/audit CTest to the
    # numerical recipe. R845's original kernel/entry/graph source stays exact.
    permitted = {'tools/qualification/hc_down_panel_pair/CMakeLists.txt'}
    for name, digest in source['source_inputs_sha256'].items():
        assert name in permitted or sha(ROOT/name) == digest, name
    package = H/'package'
    workspace = package/'inputs'
    workspace.mkdir(parents=True)
    files = [ROOT/'LICENSE']
    files += sorted((ROOT/'include/lie').rglob('*.h'))
    files += [ROOT/'src/models'/name for name in ['qwen_hc.c','qwen_hc_state.c','qwen_token_ops.c']]
    files += [ROOT/'kernels/hip/qwen_flash'/name for name in [
        'hc_down_f16.hip','hc_down_f16_body.inc','hc_down_fixed_surface.hip',
        'hc_down_half_only.hpp','hc_down_panel_pair.hpp','f16_math.hpp','scalar.hpp']]
    files += sorted(T.glob('*hc-down-panel-pair*.*'))
    files += [T/'hc_down_panel_pair/CMakeLists.txt']
    files += [T/name for name in ['amdgpu_function_isa.py','amdgpu_metadata.py','hip_codeobjects.py',
        'hc-down-chain-gpu.cpp','review-hc-down-chain.py','test-hc-down-buffer-entry.cpp',
        'hc-down-fixed-surface-graph.h','hc-down-half-only-graph.h']]
    files = sorted(set(files))
    assert all(path.is_file() and not path.is_symlink() and path.is_relative_to(ROOT) for path in files)
    assert all('worktrees' not in path.relative_to(ROOT).parts for path in files)
    for path in files:
        target = workspace/path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    native = (E/'r840-indexer-word-model-build/lie-indexer-word-model-build-20261107-r840/'
              'workspace/build/images-captured/co11.hsaco')
    assert sha(native) == '96caa1373a8bf27506c2e46080aea7ab71570c8e1d5c290ae5a60d2491aff0e9'
    (workspace/'inputs').mkdir()
    shutil.copyfile(native, workspace/'inputs/native.hsaco')
    contract = dict(schema='lie.hc-down-panel-pair-build-input.v1',
        native_image_sha256=sha(native),
        native_function_sha256='2c4f0be9f6476db57b290f216f741a658c6dde68f255e66801c12631557267f1',
        native_reference='R840 complete captured model image, actually reached in R842',
        native_body_sha256=sha(ROOT/'kernels/hip/qwen_flash/hc_down_f16_body.inc'),
        kernel_source_sha256=sha(ROOT/'kernels/hip/qwen_flash/hc_down_panel_pair.hpp'),
        private_geometry=dict(M=320,K=10240,T=2048,BM=64,BN=32,BK=256,panels=[2,2,1]),
        intended_HIP_translation_units=1, intended_CPU_CTests=6,
        model_inference=False, model_payload_access=False, GPU_forward_authorized=False,
        client_linked=False, normal_default_changed=False, future_grant=False)
    (workspace/'input-contract.json').write_text(json.dumps(contract, indent=2)+'\n')
    (workspace/'build-hc-panel.py').write_text(
        '# SPDX-License-Identifier: MIT\n'
        'import importlib.util\nfrom pathlib import Path\n'
        'root=Path(__file__).resolve().parent\n'
        "spec=importlib.util.spec_from_file_location('hc_build',root/'tools/qualification/hc-down-panel-pair-build.py')\n"
        'module=importlib.util.module_from_spec(spec)\nspec.loader.exec_module(module)\nmodule.build(root)\n')
    manifest = {str(path.relative_to(workspace)):dict(bytes=path.stat().st_size,sha256=sha(path))
                for path in sorted(workspace.rglob('*')) if path.is_file()}
    (workspace/'source-inputs.json').write_text(json.dumps(manifest, indent=2)+'\n')
    spec = importlib.util.spec_from_file_location('hc_package_build', T/'hc-down-panel-pair-build.py')
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    assert build.inputs(workspace) == contract
    manifest = {str(path.relative_to(workspace)):dict(bytes=path.stat().st_size,sha256=sha(path))
                for path in sorted(workspace.rglob('*')) if path.is_file()}
    (package/'workspace-inputs.json').write_text(json.dumps(manifest, indent=2)+'\n')
    with tarfile.open(package/'workspace.tar.gz','w:gz',compresslevel=1) as archive:
        for name in manifest:
            raw = (workspace/name).read_bytes()
            member = tarfile.TarInfo(name)
            member.size = len(raw)
            member.mode = 0o644
            member.mtime = 0
            archive.addfile(member, io.BytesIO(raw))
    extracted = set()
    with tarfile.open(package/'workspace.tar.gz','r:gz') as archive:
        for member in archive:
            assert member.name in manifest and member.name not in extracted and member.isfile()
            raw = archive.extractfile(member).read()
            assert len(raw) == manifest[member.name]['bytes']
            assert hashlib.sha256(raw).hexdigest() == manifest[member.name]['sha256']
            extracted.add(member.name)
    assert extracted == set(manifest)
    record = dict(passed=True, CPU_only=True, remote_contact=False,
        source_commit_at_export=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        qualification_build_updates_uncommitted_at_export=True,
        owned_source_files=len(files), total_archive_members=len(manifest),
        archive_bytes=(package/'workspace.tar.gz').stat().st_size,
        archive_sha256=sha(package/'workspace.tar.gz'),
        manifest_sha256=sha(package/'workspace-inputs.json'),
        full_archive_and_source_inventory_replayed=True,
        contract=contract, R843_stage_or_controller_changed=False,
        frozen_runtime_plan=False, HIP_compiled=False, GPU_used=False,
        normal_default_changed=False, future_grant=False)
    (H/'package-verification.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record))


if __name__ == '__main__':
    main()
