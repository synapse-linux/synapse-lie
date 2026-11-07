# SPDX-License-Identifier: MIT
"""Check the real bounded unpacker, exact parent and model review refusals."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET

H=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def main():
    worker=load('worker',H/'build-case.py');manifest=read(H/'package/workspace-inputs.json')
    with tempfile.TemporaryDirectory(prefix='indexer-model-package-',dir=H)as temporary:
        w=Path(temporary)/'workspace';worker.unpack(H/'package/workspace.tar.gz',manifest,w)
        for name,pin in manifest.items():assert sha(w/name)==pin['sha256'],name
        sys.path.insert(0,str(w/'tools/qualification'))
        b=load('builder',w/'tools/qualification/indexer-word-model-build.py')
        c=read(w/'input-contract.json')
        assert c['numerical_GPU_compilations']==1 and not c['qualified_word_object_recompiled']
        assert sha(w/'inputs/qualified-word.o')==b.WORD_OBJECT
        assert sha(w/'inputs/expected-scorer.hsaco')==b.SCORER_IMAGE
        from hip_codeobjects import extract_codeobjects
        from amdgpu_function_isa import function_extent
        images=extract_codeobjects(w/'inputs/qualified-word.o',w/'word-images')
        assert len(images)==1 and sha(images[0])==b.WORD_IMAGE
        _,_,body=function_extent(w/'inputs/expected-scorer.hsaco',b.SCORER)
        assert hashlib.sha256(body).hexdigest()==b.SCORER_FUNCTION
        mod=b.load(w,'indexer-word-model-compose')
        composed,proof=mod.compose(w,(w/'inputs/selected-executor.cpp').read_bytes())
        cpp=w/'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp'
        assert cpp.read_bytes()==composed and proof==read(w/'inputs/caller-composition.json')
        assert cpp.with_suffix('.hpp').read_bytes()==(w/'inputs/selected-executor.hpp').read_bytes()
        assert mod.probe(w,composed)
        assert (w/'cmake/provider/Build.cmake').read_text().count(
            '"-DLIE_QWEN_INDEXER_WORD_MODEL_DIAGNOSTIC=${LIE_QWEN_INDEXER_WORD_MODEL_DIAGNOSTIC}"')==1
        assert '-std=c++20'in c['selected_scorer_compile_argv']
        assert '--offload-arch=gfx1151'in c['selected_scorer_compile_argv']
        path=w/'tests.xml';document=ET.Element('testsuite')
        for name in sorted(b.TESTS):ET.SubElement(document,'testcase',name=name)
        ET.ElementTree(document).write(path);assert b.test_result(path)==30
        rejected=0
        for kind in ('missing','extra','duplicate','failure','error','skipped'):
            mutant=ET.fromstring(ET.tostring(document))
            if kind=='missing':mutant.remove(mutant[0])
            elif kind=='extra':ET.SubElement(mutant,'testcase',name='unplanned')
            elif kind=='duplicate':mutant[0].set('name',mutant[1].get('name'))
            else:ET.SubElement(mutant[0],kind)
            ET.ElementTree(mutant).write(path)
            try:b.test_result(path)
            except ValueError:rejected+=1
            else:raise AssertionError('Wrong/skipped actual CTest report accepted')
    result=dict(passed=True,actual_bounded_unpacker=True,files=len(manifest),
        archive_sha256=sha(H/'package/workspace.tar.gz'),manifest_sha256=sha(H/'package/workspace-inputs.json'),
        exact_selected_four_scorer_and_word_image=True,complete_model_inverse_exact=True,
        declared_test_names=30,test_report_refusals=rejected,actual_CTests_executed=0,
        numerical_compilation=False,remote_stage=False,GPU_used=False,future_grant=False)
    (H/'actual-package-check.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
