# SPDX-License-Identifier: MIT
"""Independently review actual normal artifacts; CPU-only and no model launch."""
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import traceback
import xml.etree.ElementTree as ET


def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def check(root):
    root=Path(root);W=root/'workspace'
    read=lambda p:json.loads(p.read_bytes())
    c=read(W/'contract.json');result=read(W/'build/build-receipt.json')
    assert read(root/'build-case-result.json')['actual_exit_code']==0
    assert result['passed']and result['actual_CTests']==38
    assert result['GPU_used']is False and result['model_inference']is False
    assert result['actual_normal_model_GPU_test']is False and result['normal_artifact_promoted']is False
    for name,pin in read(root/'workspace-inputs.json').items():assert sha(W/name)==pin['sha256'],name
    for pin in c['retained_link_inputs']:assert sha(pin['path'])==pin['sha256'],pin['path']
    assert sha(c['HTTP_response']['path'])==c['HTTP_response']['sha256']
    spec=importlib.util.spec_from_file_location('normal_build_contract',W/'build-normal.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    tests=ET.parse(W/'build/tests.xml').getroot().findall('.//testcase')
    assert len(tests)==38 and {x.get('name')for x in tests}==module.expected_tests()
    assert all(x.get('status','run')=='run'and all(x.find(t)is None for t in
        ('failure','error','skipped'))for x in tests)
    assert all(row['actual_exit_code']==0 for row in result['commands'])
    assert set(result['binaries'])=={'bench','server','captured'}
    sys.path.insert(0,str(W/'tools/qualification'))
    from hip_codeobjects import extract_codeobjects
    from amdgpu_function_isa import function_extent,kernel_descriptor
    import yaml
    reference=W/'qualified-hint.hsaco';assert sha(reference)==c['qualified_hint_image_sha256']

    def metadata(image):
        text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','--notes',str(image)],text=True)
        values=yaml.safe_load(text[text.index('amdhsa.kernels:'):].split('\n...')[0])['amdhsa.kernels']
        assert len(values)==1
        return values[0]

    reference_metadata=metadata(reference)
    binaries={}
    for role,value in result['binaries'].items():
        binary=W/value['path'];assert sha(binary)==value['sha256']
        images=extract_codeobjects(binary,root/('review-images-'+role))
        expected=Counter(c['original38_image_sha256'])+Counter([result['normal_hint_image_sha256']])
        assert Counter(sha(p)for p in images)==expected and len(images)==39
        hint,=[p for p in images if sha(p)==result['normal_hint_image_sha256']]
        _,size,body=function_extent(hint,c['hint_symbol'])
        assert size==c['qualified_hint_function_bytes']and hashlib.sha256(body).hexdigest()==c['qualified_hint_function_sha256']
        actual=kernel_descriptor(hint,c['hint_symbol'])[1];prior=kernel_descriptor(reference,c['hint_symbol'])[1]
        assert actual[:16]+actual[24:]==prior[:16]+prior[24:]
        assert metadata(hint)==reference_metadata
        mapping=(W/'build/model'/(role+'-link.map')).read_text()
        for symbol in ('lie_qwen_model_q8_cu_route','lie_hip_qwen_q8_cu_mode_enqueue',
                       'lie_hip_qwen_q8_vector_k_cooperative_automatic'):
            assert symbol in mapping,symbol
        binaries[role]=dict(sha256=sha(binary),images=39,function_bytes_exact=True,descriptor_exact=True)
    for role,pin in result['archives'].items():
        archive=W/pin['path'];old=Path(c['archives'][role]['path'])
        assert sha(archive)==pin['sha256']
        assert set(pin['changed_or_added_members'])==set(c['expected_changed_members'][role])
        assert pin['other_members_exact']
        before=subprocess.check_output(['/usr/bin/ar','t',str(old)],text=True).splitlines()
        after=subprocess.check_output(['/usr/bin/ar','t',str(archive)],text=True).splitlines()
        assert len(before)==len(set(before))and len(after)==len(set(after))
        changed=set(c['expected_changed_members'][role])
        assert set(after)==set(before)|changed
        assert [n for n in after if n in before]==before
        for name in before:
            if name not in changed:
                assert subprocess.check_output(['/usr/bin/ar','p',str(old),name])==subprocess.check_output(
                    ['/usr/bin/ar','p',str(archive),name]),(role,name)
    assert len({sha(W/'build/model'/(role+'-fatbin.bin'))for role in result['binaries']})==1
    return dict(passed=True,actual_CTests=38,actual_normal_clients_linked=True,
        exact_qualified_hint_function_metadata_and_descriptor=True,all38_original_device_images_exact=True,
        unaffected_archive_members_independently_replayed=True,
        actual_GPU_launch_verified=False,model_inference=False,normal_artifact_promoted=False,
        GPU_used=False,binaries=binaries,future_grant=False)


if __name__=='__main__':
    root=Path(sys.argv[1]);out=dict(passed=False,plan_sha256=sha(root/'plan.json'),future_grant=False)
    try:
        out.update(check(root));code=0
    except BaseException as error:
        out.update(error=repr(error),traceback=traceback.format_exc());code=1
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out));raise SystemExit(code)
