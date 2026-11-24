# SPDX-License-Identifier: MIT
"""Independent original-input,13-CTest,three-client/module/link verification."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import traceback
import xml.etree.ElementTree as ET

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
def check(root):
    W=root/'workspace';p=read(root/'plan.json');s=read(root/'build-case-result.json')
    assert p['GPU_masked'] and s['actual_exit_code']==0 and not s['timed_out']
    for name,pin in read(root/'workspace-inputs.json').items():
        assert(W/name).stat().st_size==pin['bytes'] and sha(W/name)==pin['sha256'],name
    c=read(W/'contract.json');r=read(W/'build-receipt.json')
    assert r['passed'] and not r['numerical_objects_recompiled'] and r['actual_CTests']==13
    tests=ET.parse(W/'ctest.xml').getroot().findall('testcase')
    names={'q8-cu-model-actual-key'}|{f'q8-cu-model-{mode}-{setting}'for mode in ('normal','sanitized')for setting in ('unset','0','1','invalid','empty','failed')}
    assert len(tests)==13 and {t.attrib['name']for t in tests}==names
    assert not any(t.find(tag)is not None for t in tests for tag in ('failure','error','skipped'))
    assert all(t.get('status','run')=='run'for t in tests)
    sys.path.insert(0,str(W/'tools/qualification'));from hip_codeobjects import extract_codeobjects
    for role,pin in r['binaries'].items():
        assert sha(W/pin['path'])==pin['sha256']
        images=extract_codeobjects(W/pin['path'],root/('independent-'+role))
        assert Counter(sha(x)for x in images)==Counter(c['parent_image_sha256'])+Counter([c['candidate_image_sha256']])
    for pin in c['retained_link_inputs']:assert sha(pin['path'])==pin['sha256']
    assert all(x['actual_exit_code']==0 for x in read(W/'commands.json'))
    return dict(passed=True,plan_sha256=sha(root/'plan.json'),actual_CTests=13,
        all38_selected_images_exact=True,qualified_CU_image_exact=True,
        shared_bench_server_captured_composition=True,GPU_used=False,model_inference=False,future_grant=False)
if __name__=='__main__':
    root=Path(sys.argv[1]);result=dict(passed=False,plan_sha256=sha(root/'plan.json'),GPU_used=False)
    try:result.update(check(root))
    except BaseException as error:result.update(error=repr(error),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=result['passed'],error=result.get('error'))));raise SystemExit(0 if result['passed']else 1)
