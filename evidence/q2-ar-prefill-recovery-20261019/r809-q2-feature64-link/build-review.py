# SPDX-License-Identifier: MIT
"""Independent host-link review of reused exact Q2 numerical objects."""
from collections import Counter
import importlib.util
import json
from pathlib import Path
import re
import sys
import traceback


def check(root):
    W=root/'workspace'
    sys.path.insert(0,str(W/'tools/qualification'))
    spec=importlib.util.spec_from_file_location('Q2_host_link_review',W/'tools/qualification/q2-feature64-link.py')
    link=importlib.util.module_from_spec(spec);spec.loader.exec_module(link)
    require,sha=link.require,link.sha
    contract,retained=link.validate_reused(W)
    for name,pin in json.loads((root/'workspace-inputs.json').read_bytes()).items():
        p=link.driver.local_file(W,name)
        require(p.stat().st_size==pin['bytes'] and sha(p)==pin['sha256'],'Staged input changed')
    case=json.loads((root/'build-case-result.json').read_bytes())
    require(type(case['actual_exit_code'])is int and case['actual_exit_code']==0 and not case['timed_out'],'Host build failed')
    receipt=json.loads((W/'build/build-receipt.json').read_bytes())
    require(receipt['passed']is True and receipt['actual_new_numerical_compilations']==0 and
            receipt['actual_new_host_compilations']==3 and receipt['retained_actual_CTests']==8 and
            receipt['retained_private_numerical_compilations']==2 and receipt['sentinel_linked']is False,'Incomplete link proof')
    journal=json.loads((W/'build/commands.json').read_bytes())
    require(journal==receipt['commands'] and [r['label'] for r in journal]==['compose-fixture','configure-component',
        'Ninja-component-commands','build-component','masked-build-info'] and
        all(type(r['actual_exit_code'])is int and r['actual_exit_code']==0 and r['error']is None for r in journal),'Wrong actual commands/exits')
    audit=link.audit(W,root/'independent-static-audit.json')
    require(audit==json.loads((W/'build/static-audit.json').read_bytes()) and
            receipt['static_audit_sha256']==sha(W/'build/static-audit.json') and receipt['roles']==audit['roles'],'Static image audit differs')
    lines=(W/'build/component/.ninja_log').read_text().splitlines()
    require(lines[0]=='# ninja log v7','Wrong host execution log')
    executed=[]
    for line in lines[1:]:
        fields=line.split('\t')
        require(len(fields)==5 and re.fullmatch('[0-9a-f]{1,16}',fields[4]),'Invalid host execution row')
        if fields[3].endswith('.o'):
            require(fields[3].endswith(('.cpp.o','.c.o')) and '.hip.o'not in fields[3],'Numerical recompilation in host-only scope')
            executed.append(fields)
    require(len(executed)==3 and len({r[3]for r in executed})==3,'Missing/duplicate actual host compilations')
    binary=W/receipt['binary']['path']
    require(sha(binary)==receipt['binary']['sha256'] and binary.stat().st_size==receipt['binary']['bytes'],'Client changed')
    from hip_codeobjects import extract_codeobjects
    found=extract_codeobjects(binary,root/'independent-client-images')
    expected=[audit['roles'][r]['image_sha256']for r in ['native','candidate']]
    require(Counter(sha(p)for p in found)==Counter(expected) and receipt['linked_image_sha256']==sorted(expected),'Wrong linked images')
    capture=W/'build/metadata-capture-disabled'
    require({p.name for p in capture.iterdir()}=={'expected-parent.hsaco','expected-candidate.hsaco'},'Metadata caused GPU work')
    for pin in contract['installed_pins']:
        p=Path(pin['path']);require(p.stat().st_size==pin['bytes'] and sha(p)==pin['sha256'],'SDK changed')
    link.validate_reused(W)
    return dict(passed=True,plan_sha256=sha(root/'plan.json'),actual_host_compilations=3,
        actual_host_execution_rows=executed,actual_numerical_compilations=0,retained_passed_CTests=8,
        actual_static_image_audit=True,exact_retained_native_and_private_objects=True,sentinel_linked=False,
        binary_sha256=sha(binary),GPU_used=False,actual_GPU_qualification=False,
        model_inference=False,performance_measured=False,future_grant=False)


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    result=dict(passed=False,GPU_used=False,model_inference=False,future_grant=False)
    try:result.update(check(root))
    except BaseException as error:result['error']=repr(error);traceback.print_exc()
    with (root/'independent-review.json').open('x')as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(result))
    raise SystemExit(0 if result['passed']else 1)
