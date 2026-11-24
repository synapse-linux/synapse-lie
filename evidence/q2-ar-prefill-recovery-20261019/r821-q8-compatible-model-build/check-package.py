# SPDX-License-Identifier: MIT
"""Use the actual bounded stage decoder and exact imported HIP object locally."""
import hashlib,importlib.util,json,subprocess,sys,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def main():
    worker=load('worker',H/'build-case.py');manifest=read(H/'package/workspace-inputs.json')
    with tempfile.TemporaryDirectory(prefix='q8-model-stage-',dir=H) as temporary:
        w=Path(temporary)/'workspace'
        worker.unpack(H/'package/workspace.tar.gz',manifest,w)
        for name,pin in manifest.items():assert sha(w/name)==pin['sha256'],name
        c=read(w/'input-contract.json');raw=w/'inputs/qualified-generic-cu.o'
        assert sha(raw)==c['candidate_object_sha256']
        bound=w/'bound-check.o'
        subprocess.run(['/usr/bin/objcopy','--redefine-sym',c['candidate_symbol']+'=lie_qwen_q8_generic_cu_host_key',
            '--globalize-symbol=lie_qwen_q8_generic_cu_host_key',
            '--redefine-sym','lie_qualify_q8_generic_cu=lie_hip_qwen_q8_generic_cu_enqueue',str(raw),str(bound)],check=True)
        sys.path.insert(0,str(w/'tools/qualification'))
        from hip_codeobjects import extract_codeobjects
        images=extract_codeobjects(bound,w/'bound-images')
        assert len(images)==1 and sha(images[0])==c['candidate_image_sha256']
        symbols=subprocess.check_output(['/usr/bin/nm','-g','--defined-only',str(bound)],text=True)
        assert all(any(line.endswith(' '+name)for line in symbols.splitlines())for name in
            ['lie_qwen_q8_generic_cu_host_key','lie_hip_qwen_q8_generic_cu_enqueue'])
        compose=load('compose',w/'tools/qualification/q8-generic-cu-model-compose.py')
        generated,proof=compose.compose((w/'inputs/selected-executor.cpp').read_bytes())
        assert generated==(w/'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp').read_bytes()
        assert proof==read(w/'inputs/caller-composition.json')
        header,header_proof=compose.compose_header((w/'inputs/selected-executor.hpp').read_bytes())
        assert header==(w/'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.hpp').read_bytes()
        assert header_proof==read(w/'inputs/header-composition.json')
        assert proof['ordinary_AR_semantics_forwarded_to']==['indexer.k','indexer.q','shared.down']
        assert proof['private_executor_header_composition_required']
        assert proof['legacy_helper_signatures_preserved'] and not proof['numerical_bodies_duplicated']
        assert header_proof['legacy_helper_declarations_preserved']
        assert (w/'tools/qualification/check-q8-generic-cu-ABI.py').is_file()
        assert c['expected_actual_CTests']==13 and c['semantic_seam_programs_per_mode']==6
        current=(w/'tools/qualification/check-q8-generic-cu-semantic-seams.py').read_text()
        assert 'ordinary&&!mtp&&!speculative&&!prefill' in current
        assert (w/'evidence/q2-ar-prefill-recovery-20261019/r757-q8-cu-normal-build-r6/lie-q8-cu-normal-build-20261105-r757/workspace/vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.hpp').read_bytes()==(w/'inputs/selected-executor.hpp').read_bytes()
    report=dict(passed=True,actual_bounded_stage_decoder=True,files=len(manifest),
        archive_sha256=sha(H/'package/workspace.tar.gz'),manifest_sha256=sha(H/'package/workspace-inputs.json'),
        actual_host_symbol_binding_verified=True,complete_qualified_HIP_image_unchanged=True,
        exact_model_composition_verified=True,exact_private_header_and_default_exclusions_verified=True,remote_stage=False,HIP_compilation=False,GPU_used=False,future_grant=False)
    (H/'actual-package-check.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
