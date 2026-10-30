# SPDX-License-Identifier: MIT
"""Verify the private preparation's evidence and deliberately unclosed GPU gates."""
import base64
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
receipt=R/'docs/development/validation/qwen-q2-code-address-preparation-r630-2026-10-30.json'
r=read(receipt)
assert r==read(H/'result.json') and r['passed']
for key in ('GPU_used','actual_launch_verified','numerical_GPU_qualified','operator_performance_measured',
            'model_performance_measured','quality_assessed','model_inference','normal_default_changed',
            'normal_model_selector','new_quantization','new_weight_layout','new_model_mirror','future_grant'):
    assert r[key]is False,key
assert r['original_width_widening_hypothesis_contradicted'] and r['native_code_loads_already_b128']
assert r['CPU_CTests_passed']==6 and r['actual_CTest_executions']==3
for name,want in r['source_sha256'].items():assert sha(R/name)==want,name
assert sha(H/'publish.py')==r['publication_source_sha256']
for name,item in r['commands'].items():
    path=R/item['path'];assert sha(path)==item['sha256'],name
    result=read(path);assert result['exit_code']==result['child_exit_code']==0
    assert result['reason']is None
suite=ET.parse(H/'CPU-CTest.xml').getroot()
assert sha(H/'CPU-CTest.xml')==r['CTest_XML_sha256']
assert suite.attrib['tests']=='6'
assert all(suite.attrib[key]=='0' for key in ('failures','disabled','skipped'))
assert len(suite.findall('testcase'))==6
assert all(x.attrib['status']=='run'and x.find('failure')is None for x in suite.findall('testcase'))
assert '102400 packets' in next(x.findtext('system-out')for x in suite.findall('testcase')if x.attrib['name']=='q2-code-address-normal')
guard=read(H/'compiler-guards/result.json');assert guard['passed']
assert len(guard['expected_compiler_refusals'])==4
for item in guard['expected_compiler_refusals']:
    assert item['actual_exit_code']!=0 and item['required_diagnostic_observed']
    assert item['required_diagnostic'] in (H/'compiler-guards'/(item['name']+'.stderr.log')).read_text()
failure=read(H/'initial-publication-failure.json')
assert sha(H/'initial-publication-failure.json')==r['initial_publication_failure_sha256']
assert hashlib.sha256(base64.b64decode(failure['source_base64'])).hexdigest()==failure['source_sha256']
assert read(H/failure['actual_result'])['child_exit_code']==failure['actual_exit_code']==1
assert 'AssertionError' in (H/failure['actual_log']).read_text()
audit=read(R/r['ISA_audit']);assert sha(R/r['ISA_audit'])==r['ISA_audit_sha256']
assert audit['passed']and not audit['GPU_used']and audit['selected_functions_exact']==42
for name,want in audit['source_sha256'].items():assert sha(R/name)==want,name
for table in ('objects','images'):
    for name,pin in audit[table].items():assert sha(R/pin['path'])==pin['sha256'],name
for role,resource in audit['resources'].items():
    assert sha(R/resource['disassembly'])==resource['disassembly_sha256']
    assert resource['ISA']['full_function_byte_coverage']
    md=resource['metadata'];counts=resource['ISA']['instructions']
    assert md['.vgpr_count']==96 and md['.group_segment_fixed_size']==18560
    assert md['.private_segment_fixed_size']==md['.vgpr_spill_count']==md['.sgpr_spill_count']==0
    assert counts['global_load_b32']==64 and counts['s_barrier']==8
    assert counts['v_wmma_f32_16x16x16_f16']==12
    assert counts['global_load_b128']==(4 if role=='buffer128' else 8)
    assert counts.get('buffer_load_b128',0)==(4 if role=='buffer128' else 0)
binding=read(R/r['binary_image_proof'])
assert sha(R/r['binary_image_proof'])==r['binary_image_proof_sha256']
assert binding['passed']and binding['complete_numerical_images_embedded']
assert not binding['runtime_module_capture']and not binding['actual_launch_verified']
assert binding['source_audit_sha256']==r['ISA_audit_sha256']
for role,pin in r['binaries'].items():
    assert sha(R/pin['path'])==pin['sha256']
    assert binding['binaries'][role]=={k:pin[k]for k in ('path','sha256','bytes')}
    assert read(H/(role+'-masked-build-info.stdout.json'))==pin['masked_build_info']
    assert read(H/(role+'-masked-build-info.exit.json'))['actual_exit_code']==0
    for image,key in [('parent','original'),('candidate',role)]:
        assert binding['clients'][role][image]['expected_image_sha256']==audit['images'][key]['sha256']
budget=r['byte_budget']
assert budget['requested_weight_bytes_per_chunk']==56492928000
assert budget['requested_byte_count_unchanged_by_both_variants']and not budget['DRAM_traffic_measured']
old=read(R/'evidence/q2-ar-prefill-recovery-20261019/r627-ssm-lds-layout-normal-preparation/build-receipt.json')
for pin in old['binaries'].values():assert sha(R/pin['path'])==pin['sha256']
state=read(H.parent/'CURRENT.json')
assert state['selected_build']==r['selected_build']=='build/q2-ssm-lds-layout-normal-r627'
assert state['r630']['receipt_sha256']==sha(receipt)
assert state['latest_release']['label']=='lie-ssm-lds-layout-normal8k-20261030-r628'
assert state['active_runtime']is None and state['active_gpu_window']is None
assert not state['owned_gpu_work_remaining']
links=0
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
for p in (D/'Q2-CODE-ADDRESS-PREPARATION-R630.md',D/'LATEST-EXPERIMENT-TESTS.md',R/'README.md',R/'docs/PROGRESS.md'):
    text=p.read_text()
    if p.name=='PROGRESS.md':text=text.split('\n## ',1)[0]
    for name in re.findall(r'\]\(([^)]+)\)',text):
        if '://'in name or name.startswith('#'):continue
        assert(p.parent/name.split('#')[0]).exists(),(p,name)
        links+=1
result=dict(passed=True,GPU_used=False,CPU_CTests=6,expected_compiler_refusals=4,
    native_functions_and_full_metadata_exact=42,actual_built_clients_embedded_image_roles=4,
    all_source_object_binary_and_CPU_pins_verified=True,initial_publication_failure_preserved=True,
    initial_width_hypothesis_contradicted=True,GPU_numerical_and_performance_gates_still_open=True,
    normal_selected_build_unchanged=True,links_checked=links,future_grant=False)
(H/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
