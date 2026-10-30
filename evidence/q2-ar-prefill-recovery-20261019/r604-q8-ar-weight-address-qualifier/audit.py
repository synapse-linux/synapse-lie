# SPDX-License-Identifier: MIT
"""Bind both actual qualifier binaries to immutable numerical code and shared helpers."""
import ast,hashlib,json,re,subprocess,sys,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-q8-ar-weight-address-qualifier-r604'
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
p=read(H.parent/'r603-q8-ar-weight-address-preparation/ISA-audit.json');assert p['passed']
obj=R/p['numerical_object']['path'];assert sha(obj)==p['numerical_object']['sha256']
# The three centralized load definitions must be text-identical to those compiled
# into the retained numerical object, not a newly invented raw-test analogue.
old=subprocess.check_output(['git','show','71c7366fa:tools/qualification/q8-ar-weight-buffer.hpp'],text=True,cwd=R)
new=(R/'tools/qualification/q8-ar-weight-loads.hpp').read_text()
start=old.index('__device__ __forceinline__ __amdgpu_buffer_rsrc_t Q8ArWeightResource')
end=old.index('__launch_bounds__(64,1)')
assert old[start:end].strip()in new
commands=read(B/'compile_commands.json')
assert not any(x['file'].endswith(('q8-ar-weight-address-probe.hip','vector.hip'))for x in commands)
assert any(x['file'].endswith('q8-ar-weight-raw-probe.hip')for x in commands)
binaries={}
for name in ['lie-q8-ar-weight-address-qualify','lie-q8-ar-weight-raw']:
 path=B/name
 result=subprocess.run([str(path),'--build-info'],capture_output=True,text=True)
 (H/(name+'-build-info.json')).write_text(result.stdout)
 assert result.returncode==0,result.stderr
 images=extract_codeobjects(path,H/(name+'-images'))
 assert len(images)==1
 expected=R/p['candidate_module']['path']
 if name.endswith('qualify'):
  assert images[0].read_bytes()==expected.read_bytes()
  for symbol in [p['native_symbol'],p['candidate_symbol']]:
   assert function_extent(images[0],symbol)[2]==function_extent(expected,symbol)[2]
 binaries['numerical'if name.endswith('qualify')else'raw']=dict(path=str(path.relative_to(R)),sha256=sha(path),
  bytes=path.stat().st_size,image=dict(path=str(images[0].relative_to(R)),sha256=sha(images[0]),bytes=images[0].stat().st_size),
  build_info=json.loads(result.stdout),actual_build_info_exit_code=result.returncode)
assert binaries['raw']['build_info']['integer_transport_only']and binaries['raw']['build_info']['cases']==8
assert binaries['numerical']['build_info']['operator']=='q8-ar-weight-address'
assert read(H/'CTest-corrected-thermal/result.json')['exit_code']==0
log=(B/'Testing/Temporary/LastTest.log').read_text();assert log.count('Test Passed.')==4
(H/'actual-CTest.log').write_text(log)
for name in ['review-q8-k-row-pairs.py','review-q8-fixed-k.py']:
 old=H.parent/'r485-q8-local-owner-component/lie-q8-local-owner-20261027-r485'/name
 assert sha(old)==sha(R/'tools/qualification'/name),name
sources=['tools/qualification/q8-ar-weight-address-probe.h','tools/qualification/q8-ar-weight-loads.hpp',
 'tools/qualification/q8-ar-weight-buffer.hpp','tools/qualification/q8-k-row-pairs-gpu.cpp',
 'tools/qualification/q8_compact_scales_component/CMakeLists.txt','tools/qualification/q8_ar_weight_address_component/CMakeLists.txt',
 'tools/qualification/q8-ar-weight-raw-probe.h','tools/qualification/q8-ar-weight-raw-probe.hip',
 'tools/qualification/q8-ar-weight-raw.cpp','tools/qualification/review-q8-ar-weight-raw.py','tools/qualification/test-q8-ar-weight-raw-review.py',
 'tools/qualification/review-q8-k-row-pairs.py','tools/qualification/review-q8-fixed-k.py']
result=dict(passed=True,GPU_used=False,numerical_object_recompiled=False,numerical_object_unchanged=True,
 numerical_object=p['numerical_object'],exact_R603_complete_module_linked=True,
 load_helpers_centralized_text_exact_to_R603=True,independent_original_numeric_array_FP64_graph_timing_reviewers_unchanged=True,
 actual_numeric_graph_rows=1,actual_numeric_threads=64,conditioned_timing=True,
 raw_cases_planned=8,raw_packets_planned=2624000,all_scale_encodings_per_case=65536,
 raw_code_words_encode_full_block_index=True,host_CTest_groups=4,
 first_CTest_exit_code=8,first_CTest_reason='CMake auto-selected Python3.11 without NumPy;explicit installed /usr/bin/python3 fixes dependency selection,no installation',
 binaries=binaries,graph_symbols=dict(native=p['native_symbol'],candidate=p['candidate_symbol']),
 source_sha256={s:sha(R/s)for s in sources},actual_GPU_run=False,actual_numerical_equivalence_proven=False,
 actual_operator_performance_measured=False,normal_default_changed=False,MTP_paused=True,future_grant=False)
(H/'build-result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,numerical_object_unchanged=True,images_linked=2,host_CTest_groups=4,GPU_used=False)))
