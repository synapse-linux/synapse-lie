# SPDX-License-Identifier: MIT
"""Prepare one exact-binary panel lifecycle/model comparison, without GPU use."""
import ast,hashlib,json,subprocess
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
OLD=E/'r520-indexer-reuse8-normal256k';PREV=E/'r554-q2-panel-model256k'
BUILD=E/'r553-q2-panel-model-preparation'
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(n,v):(H/n).write_text(json.dumps(v,indent=2)+'\n')
def function(s,name,body):
 n=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)and n.name==name)
 lines=s.splitlines(keepends=True)
 return ''.join(lines[:n.lineno-1])+body+'\n\n'+''.join(lines[n.end_lineno:])
assert not(H/'method-draft.json').exists()
receipt=R/'docs/development/validation/qwen-q2-panel-model-preparation-2026-10-29.json'
b=read(receipt);build=read(BUILD/'bound-build-receipt.json');old=read(OLD/'window-plan.json');prior=read(PREV/'window-plan.json')
assert b['passed']and b['publication_exit_code']==0 and b['ASan_UBSan_LSan_passed']
for n,v in b['implementation_sha256'].items():assert sha(R/n)==v,n
for n,v in b['source_dependency_sha256'].items():assert sha(R/n)==v,n
for n,v in b['binaries'].items():assert sha(R/v['path'])==v['sha256'],n
assert not read(PREV/'verification.json')['passed'] and read(PREV/'verification.json')['external_passed'] and read(PREV/'verification.json')['actual_launch_exit']==1
label='lie-q2-panel-model256k-20261029-r555'
specs=[dict(s,binary='qwen-candidate')for s in old['case_specs']]
for n in ['walk-review.py','reference-frontiers.json','created-storage.json','storage-inspect.py',
          'window_progress.py','launch-window.py','drive-window.py','collect.py','external-check.py','replay.py','observe.py']:
 (H/n).write_text((OLD/n).read_text().replace(old['label'],label))
symbols=prior['graph_symbols'];images={}
for role in ['parent','candidate']:
 matches=[]
 for image in (BUILD/'bound-current-private-images').glob('*.hsaco'):
  with image.open('rb')as f:
   sym=ELFFile(f).get_section_by_name('.symtab')
   if sym and sym.get_symbol_by_name(symbols[role]):matches.append(image)
 assert len(matches)==1,(role,matches)
 (H/('expected-'+role+'.hsaco')).write_bytes(matches[0].read_bytes())
 images[role]=dict(bytes=matches[0].stat().st_size,sha256=sha(matches[0]))
assert images['candidate']['sha256']==b['additional_qualified_image_sha256']
kernel={role:subprocess.check_output(['c++filt',symbol],text=True).strip()for role,symbol in symbols.items()}
assert len(set(kernel.values()))==3
keys=['boot_id','registry_path','model_path','model_assets','normal_cache','expected_source_storage',
      'fixed_environment','expected_identity','expected_event_counts','profiler_path','profiler_sha256','installed_files',
      'ports','leases','lease_policy','cpu_limit_mc','runtime_min_memory_available_kib','min_disk_free_bytes']
p={k:old[k]for k in keys}
p.update(schema='synapse-lie.q2-panel-model256k.v1',label=label,method_only_draft=True,
 predecessor_pending=prior['label'],predecessor_pending_plan_sha256=sha(PREV/'window-plan.json'),
 source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
 source_has_frozen_uncommitted_qualification_updates=True,
 cases=[s['name']for s in specs],case_specs=specs,execute_case_indices=list(range(8)),
 case_seconds={s['name']:900 if s['profiled']else 1800 for s in specs},per_command_seconds=1800,
 whole_seconds=14400,context=262273,chunk=2048,tg=128,depths=list(range(2048,262145,2048)),
 profile_depths=[262144],new_model_processes=8,fresh_process_warmups=2,profile_tg=1,
 same_binary=True,same_executable_path=True,normal_default_changed=False,candidate_is_normal_default=False,
 normal_selected='R509/R520',MTP_optimization_paused=True,future_grant=False,
 variant_environment_by_arm={'OFF':'0','ON':'1'},selector='LIE_DIAG_Q2_WEIGHT_PANEL',
 expected_image=images,loaded_image_sources_by_arm={'OFF':{'parent':'parent','candidate':'parent'},'ON':{'parent':'parent','candidate':'candidate'}},
 loaded_image_scope_by_arm={'OFF':['parent','candidate'],'ON':['parent','candidate']},
 OFF_role_alias_means_native_image_only=True,private_OFF_module_residency_proven=False,
 previous_failed_scope='R554 capture wrapper incorrectly demanded the unused panel image in OFF;actual exit1/strong/release preserved. No numerical/binary/protocol change.',
 min_memory_available_kib=64*1024*1024,
 expected_build_info={n:build['masked_preflight_identities']['captured']for n in ['qwen-control','qwen-candidate']},
 control_binary_sha256=b['binaries']['captured']['sha256'],candidate_binary_sha256=b['binaries']['captured']['sha256'],
 build_receipt_sha256=sha(receipt),hip_fatbin_sha256=b['shared_hip_fatbin_sha256'],
 source_sha256=dict(b['implementation_sha256']),source_dependencies_sha256=b['source_dependency_sha256'],
 graph_symbols=symbols,kernel_names=kernel,mirror_bytes=15854469120,slots=48,
 hypothesis='One lossless original-code panel layout prepared once by the shared C17 model owner; pay48packs/memory at load and use only eligible ordinary2048row prefill down, never ordinary decode.',
 isolation='Same exact R553 captured executable and original physical corpus; process-static panel OFF/ON only. Two separate full256K/TG1 traces, two complete process warmups and four full2K..256K unprofiled ABBA walks.',
 source_policy='Original GGUF read-only; no re-quantization, model payload hashing, remote build, install, tuning, foreign cleanup or MTP resumption.',
 memory_measurement='Resident model diagnostic and full-context reservation plus sampled host available/device usage. Sampling is not exact device high-water accounting.',
 authorization='Standing user authorization for .157 optimization tests; five original-FD and repetitive peer gates waived; fresh registry/boot/KFD/model-stat/RAM/storage/thermal checks and own strong closure remain mandatory.',
 no_remote_build=True,no_install=True,no_tuning=True,no_foreign_cleanup=True,no_model_hash=True,no_model_mutation=True,
 performance_assessed=True,quality_assessed=False,
 qualification={'numerics':'R551 full operator output/raw-code exactness and R553 actual-body CPU lifetime checks. Require all full128-ID vectors at every frontier, matched physical inputs and actual48pack/48perchunk consumer launches.',
 'measurement':'Canonical core-corpus-walk-v2 PP2048/chunk2048/TG128 C1 AR. RAM0/liveOFF/SSD0. Snapshot capture/restore outside suffixPP/TG retained in totals. All warm and slow samples retained.'})
binding=dict(passed=True,shared_frontends=True,private_model_caller_bound=True,normal_default_changed=False,
 build_receipt_sha256=p['build_receipt_sha256'],binary_sha256=p['candidate_binary_sha256'],
 all36_parent_GPU_images_byte_exact=True,additional_qualified_image_sha256=b['additional_qualified_image_sha256'],
 numerical_or_shader_rebuilds=0,new_quantization=False,new_precision_narrowing=False,
 expected_image=images,graph_symbols=symbols,kernel_names=kernel,slots=48,mirror_bytes=p['mirror_bytes'])
write('binding.json',binding)
case=(OLD/'core-case.py').read_text().replace('same_binary=False','same_binary=True')
needle=" env.update(p['fixed_environment'])\n";assert case.count(needle)==1
case=case.replace(needle,needle+" env[p['selector']]='1'if spec['candidate']else'0'\n")
(H/'core-case.py').write_text(case)
review=(OLD/'review.py').read_text()
review=function(review,'expected_specs','def expected_specs():\n return '+repr(specs))
review=review.replace('same_binary\']is False','same_binary\']is True')
needle=" return dict(p['fixed_environment'],LC_ALL='C'";assert needle in review
review=review.replace(needle," return dict(p['fixed_environment'],LIE_DIAG_Q2_WEIGHT_PANEL='1'if s['candidate']else'0',LC_ALL='C'")
# New model-specific assertions are isolated; canonical walk/input/output helpers remain byte-exact.
review=function(review,'check',(H/'review-check-body.py').read_text())
review=function(review,'storage_images',(H/'review-storage-body.py').read_text())
(H/'review.py').write_text(review)
names=['binding.json','core-case.py','created-storage.json','expected-candidate.hsaco','expected-parent.hsaco','profile-review.py','reference-frontiers.json','review.py','storage-inspect.py','walk-review.py','window_progress.py']
p['local_inputs']={n:str((H/n).relative_to(R))for n in names}
p['local_inputs'].update({'qwen-control':b['binaries']['captured']['path'],'qwen-candidate':b['binaries']['captured']['path'],'tokens.json':old['local_inputs']['tokens.json']})
p['staged_sha256']={n:sha(R/v)for n,v in p['local_inputs'].items()};p['staged_sizes']={n:(R/v).stat().st_size for n,v in p['local_inputs'].items()}
runner=(OLD/'window-runner.py').read_text()
runner=function(runner,'expected_specs','def expected_specs():\n return '+repr(specs))
node=next(n for n in ast.parse(runner).body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope')
scope=ast.get_source_segment(runner,node);assign=next(n for n in ast.parse(scope).body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in n.targets))
lines=scope.splitlines(keepends=True);fixed={k:v for k,v in p.items()if k not in ['method_only_draft','predecessor_pending','predecessor_pending_plan_sha256','local_inputs','staged_sha256','staged_sizes','source_commit','source_has_frozen_uncommitted_qualification_updates','source_sha256','source_dependencies_sha256']}
lines[assign.lineno-1:assign.end_lineno]=['    fixed = '+repr(fixed)+'\n'];scope=''.join(lines)
runner=function(runner,'validate_scope',scope)
# Additional observed counters only; original ownership/admission/retirement machinery unchanged.
runner=runner.replace("('gpu_busy_percent','mem_busy_percent','pp_dpm_sclk','pp_dpm_mclk')","('gpu_busy_percent','mem_busy_percent','pp_dpm_sclk','pp_dpm_mclk','mem_info_vram_used','mem_info_gtt_used','mem_info_vis_vram_used')")
(H/'window-runner.py').write_text(runner)
for k,n in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[k]=sha(H/n)
write('method-draft.json',p)
for path in H.glob('*.py'):compile(path.read_text(),str(path),'exec')
print(json.dumps(dict(prepared=True,GPU_used=False,same_binary=True,staged_files=len(p['local_inputs']),measured_frontiers=512,full_warmup_frontiers=256,trace_frontiers=2)))
