# SPDX-License-Identifier: MIT
"""Cross-check exact source, compiled evidence and the still-frozen R623 scope."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

R=Path(__file__).resolve().parents[3]
H=Path(__file__).resolve().parent
assert all(os.environ.get(k)=='-1' for k in
    ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
build=read(H/'build-result.json');audit=read(H/'ISA-audit.json')
assert build['passed'] and audit['passed'] and build['CPU_CTests']==7
assert sha(R/build['object']['path'])==audit['object']['sha256']==build['object']['sha256']
assert sha(R/audit['image']['path'])==audit['image']['sha256']
for item in audit['resources'].values():
    assert item['ISA']['full_function_byte_coverage']
    assert sha(R/item['disassembly'])==item['disassembly_sha256']
    assert not item['runtime_module_captured'] and not item['occupancy_measured']
assert audit['original_native_function_and_metadata_exact']
assert audit['original_native_descriptor_resource_bytes_exact']
assert audit['original_native_code_entry_resolved_independently']
original=read(H/'descriptor-audit-correction.json')
assert sha(H/'audit-failed-source.py')==original['original_source_sha256']
assert read(H/'audit-thermal/result.json')['child_exit_code']==1
assert read(H/'audit-corrected-thermal/result.json')['child_exit_code']==0
assert read(H/'build-thermal/result.json')['child_exit_code']==0
log=(H/'CTest.log').read_text()
assert '100% tests passed out of 7' in log
for expected in ('"refused":8212','"pre_enqueue_refusals":164',
                 '"full_original_16byte_packets":39321600',
                 '"raw_half_patterns":65536','"composition_negatives": 20'):
    assert expected in log, expected
active=read(H.parent/'r623-ssm-lds-colour-model256k/window-plan.json')
for group in ('source_sha256','analysis_source_sha256'):
    for name,want in active[group].items():assert sha(R/name)==want,name
for name,path in active['local_inputs'].items():
    assert sha(R/path)==active['staged_sha256'][name],name
# These refusals must happen before compiler/device discovery, not as a skipped
# test on an unavailable architecture. Preserve each real CMake exit and log.
refusals=[]
for index,target in enumerate(('', 'gfx1100', 'gfx1151;gfx1100')):
    argv=['cmake','-S',str(R/'tools/qualification/hc_down_buffer'),
        '-B',str(H/('refused-target-'+str(index))),'-DCMAKE_HIP_ARCHITECTURES='+target]
    result=subprocess.run(argv,cwd=R,capture_output=True,timeout=30)
    path=H/('refused-target-'+str(index)+'.log')
    with path.open('xb') as stream:stream.write(result.stdout+result.stderr)
    assert result.returncode!=0 and b'Private HC-down operand qualification requires gfx1151' in result.stderr
    assert b'compiler identification' not in result.stdout
    refusals.append(dict(target=target,argv=argv,actual_exit_code=result.returncode,log=str(path.relative_to(R))))
sources={}
for p in sorted((R/'tools/qualification').glob('*hc*down*buffer*')):
    if p.is_file():sources[str(p.relative_to(R))]=sha(p)
sources['tools/qualification/hc_down_buffer/CMakeLists.txt']=sha(R/'tools/qualification/hc_down_buffer/CMakeLists.txt')
for name in ('hc_down_fixed_surface.hip','hc_down_f16.hip','hc_down_f16_body.inc','f16_math.hpp','scalar.hpp'):
    path=R/'kernels/hip/qwen_flash'/name;sources[str(path.relative_to(R))]=sha(path)
for name in ('src/models/qwen_hc.c','include/lie/qwen_hc.h','include/lie/qwen_ssm_q8_address.h'):
    sources[name]=sha(R/name)
record=dict(passed=True,CPU_only=True,GPU_used=False,CPU_CTests=7,
    complete_packet_coordinates=39321600,original_raw_half_patterns=65536,
    actual_entry_pre_enqueue_refusals_per_mode=164,canonical_C17_binding_refusals_per_mode=8212,
    composition_negatives=20,architecture_refusals=refusals,
    native_control_exact=True,descriptor_checker_original_exit1_retained=True,
    active_R623_frozen_sources_and_inputs_unchanged=True,source_sha256=sources,
    no_numerical_GPU_or_performance_claim=True,selected='R584',MTP_paused=True)
(H/'self-check.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps({k:v for k,v in record.items() if k not in ('source_sha256','architecture_refusals')}))
