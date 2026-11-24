# SPDX-License-Identifier: MIT
"""Record matched composition, not an AR cause or GPU qualification."""
import base64,hashlib,json,subprocess,tarfile
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
b=read(H/'build-receipt.json');host=read(H/'host-final-checks.json');layout=read(H/'linked-host-layout-audit.json')
assert b['passed']and b['complete_GPU_images_identical_between_arms']and b['shared_6_product_fatbin']
assert host['unique_CTests_passed']==58 and len(host['private_header_compile_refusals'])==5
assert read(H/'host-thermal/result.json')['exit_code']==0
assert read(H/'build-thermal/result.json')['exit_code']==1
assert read(H/'resume-build-thermal/result.json')['exit_code']==0
assert layout['changed_linked_host_functions']==['lie_hip_qwen_iq2_feature_wide128']
assert layout['all_functions_count']==[7313,7313]and all(layout['reached_AR_boundary_same'].values())
for name,want in b['source_sha256'].items():assert sha(R/name)==want,name
pins=[x for role in b['binaries'].values()for x in role.values()]
pins += [*b['archives']['models'].values(),b['archives']['core'],b['archives']['matrix'],*b['objects'].values()]
for item in pins:assert sha(R/item['path'])==item['sha256'],item
files={x['path']:dict(sha256=x['sha256'],bytes=(R/x['path']).stat().st_size)for x in pins}
for role in ['control','candidate']:
 file=R/'build/q2-iq2-global32-composition-r592'/(role+'.o')
 files[str(file.relative_to(R))]=dict(sha256=sha(file),bytes=file.stat().st_size,initial_unmatched_CUID_object=True)
assert len(files)==14
archive=H/'qualified-composition-products.tar.zst'
subprocess.run(['tar','--zstd','-cf',str(archive),*files],cwd=R,check=True)
child=subprocess.Popen(['zstd','-dc',str(archive)],stdout=subprocess.PIPE)
seen=set()
with tarfile.open(fileobj=child.stdout,mode='r|')as stream:
 for member in stream:
  assert member.isfile()and member.name in files and member.name not in seen
  seen.add(member.name);f=stream.extractfile(member)
  assert hashlib.file_digest(f,'sha256').hexdigest()==files[member.name]['sha256']and member.size==files[member.name]['bytes']
  files[member.name]['archive_stream_verified']=True
assert child.wait(timeout=30)==0 and seen==set(files)
write(H/'retained-inventory.json',dict(archive=dict(path=str(archive.relative_to(R)),sha256=sha(archive),bytes=archive.stat().st_size),files=files))
with (R/b['images']['candidate']['path']).open('rb')as f:
 emitted=[s.name for s in ELFFile(f).get_section_by_name('.dynsym').iter_symbols()if s.name.startswith('__hip_cuid_')]
assert len(emitted)==1
peak=read(H/'host-thermal/result.json')['peak_c']['/sys/class/hwmon/hwmon6/temp1_input']
r=dict(schema='synapse-lie.iq2-global32-composition-preparation.v1',passed=True,GPU_used=False,model_inference=False,
 source_harness_prepared=True,production_source_and_numerical_recipes_unchanged=True,
 private_default_selector_axis=[False,True],environment_read_by_normal_entry=False,
 qualified_normal_ON_public_and_all_host_functions_exact_to_R590=True,
 full_shared_GPU_fatbin_identical_for_all_6_products=True,complete_GPU_images_per_product=37,
 other35complete_images_and_global32_image_exact_to_R590=True,
 native_function_full_metadata_tables_exact_to_R590=True,
 requested_stable_cuid_input=b['stable_compilation_unit_id'],emitted_stable_cuid_symbol=emitted[0],
 requested_ID_input_derived_from_R590=True,emitted_complete_native_image_equal_to_R590=False,
 compiler_CUID_hashes_input_ID=True,no_false_parent_whole_image_identity_claim=True,
 initial_CUID_image_assertion_exit1_retained=True,initial_differences_only_CUID_string_and_hash_sections=True,
 complete_image_gate_not_weakened=True,numerical_sources_and_compiler_math_flags_unchanged=True,
 bench_host_function_census=7313,bench_host_functions_changed_between_arms=['lie_hip_qwen_iq2_feature_wide128'],
 remaining7312host_functions_same_addresses_sizes_and_bytes=True,AR_boundaries_addresses_sizes_bytes_exact=True,
 unique_CTests_passed=58,ASan_UBSan_LSan=True,compile_refusals=5,
 recorded_arguments=12,valid_cases_per_process=9,invalid_no_enqueue_per_process=22,scope_cases_per_process=516,
 sticky_failure_without_native_retry=True,actual_device_error_recovery_qualified=False,
 actual_model_launch_verified=False,model_performance_measured=False,causal_AR_regression_explanation=False,
 composition_matched_model_gate_pending=True,selected_normal_R584_retained=True,
 local_GPU_masked=True,CPU_limit_C=98,CPU_peak_C=peak,max_build_jobs=2,
 binaries=b['binaries'],archives=b['archives'],objects=b['objects'],images=b['images'],global32_image=b['global32_image'],
 shared_fatbin_sha256=b['shared_fatbin_sha256'],source_sha256=b['source_sha256'],
 build_receipt=str((H/'build-receipt.json').relative_to(R)),build_receipt_sha256=sha(H/'build-receipt.json'),
 matched_runtime_layout_receipt=str((H/'linked-host-layout-audit.json').relative_to(R)),matched_runtime_layout_sha256=sha(H/'linked-host-layout-audit.json'),
 R589_R591_PP_positives_preserved=True,R591_AR_guard_pending=True,MTP_optimization_paused=True,
 future_grant=False,broader_goal_complete=False)
p=R/'docs/development/validation/qwen-iq2-global32-composition-preparation-2026-10-30.json';write(p,r);write(H/'result.json',r)
c=read(E/'CURRENT.json');record=dict(receipt=str(p.relative_to(R)),sha256=sha(p),GPU_used=False,matched_composition_prepared=True,model_gate_pending=True,selected_normal_changed=False)
c['r592']=record;c.update(latest_completed_block='R592matched composition CPU/ISA/host/product preparation closed;model guard pending',
 last_completed_block='R592same37images and7312unchanged linked host functions',
 current_work='Prepare distinct composition-matched native/global32model comparison;R584selected,R591ARguard pending,no current GPUjob.',
 next='Qualify one composition-matched original-model C1 PP2048/TG128scope;same37images and all host functions/addresses except the intended prefill Boolean argument.',
 next_action='Bind new complete native image and unchanged R590global32image;retain every order/cell and original R591guard. No unchanged R584-vs-R590retry or fitted cutoff.',
 last_goal_turn=dict(classification='progress',closed='R592private typed control,58CTests/fivecompile refusals,matched numerical images and linked hostlayout',goal_complete=False))
write(E/'CURRENT.json',c)
f=R/'third_party/gufo/qwen-iq2-weight-address.json';pr=read(f);pr['composition_control_preparation']=dict(record,production_numerical_source_unchanged=True,model_selected=False);write(f,pr)
print(json.dumps(dict(passed=True,GPU_used=False,receipt=record,matched6product_fatbin=b['shared_fatbin_sha256'],selected_normal_R584_retained=True)),flush=True)
