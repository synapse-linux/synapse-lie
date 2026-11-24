# SPDX-License-Identifier: MIT
"""Fresh live admission preparation for one corrected masked normal build."""
import datetime,hashlib,importlib.util,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
assert not(H/'masked-build-plan.json').exists(),'No repeated frozen scope'
prior=load('failed_but_retired_predecessor',H/'predecessor.py').bind_collected()
for n in ['normal-method-checks.json','masked-build-method-checks.json']:
 record=read(H/n);assert record['passed']
 for name,pin in record['source_sha256'].items():assert sha(H/name)==pin,name
export=read(H/'workspace-export.json');assert export['passed']and export['all_other_input_bytes_exact']
assert sha(H/'package/workspace.tar.gz')==export['package_sha256']
assert sha(H/'package/workspace-inputs.json')==export['manifest_sha256']
keeper=load('bounded_masked_keeper',H/'build-controller.py');p=read(H/'validation-fixture.json')
p['previous_registry_event']=prior['registry_tail'];assert p['boot_id']==prior['boot_id']
source=keeper.HELPER_SOURCE+'\np='+repr(p)+'\nPRIOR='+repr(prior)+'\n'+r'''
base=Path(PRIOR['remote_root'])
for name,pin in PRIOR['local_terminal_receipt_sha256'].items():assert sha_file(base/name)==pin,name
assert json.loads((base/'release.json').read_bytes())['passed']is False
for identity in [{'pid':PRIOR['supervisor_pid'],'start_ticks':PRIOR['supervisor_start_ticks']},*PRIOR['owned_identities']]:
 path=Path('/proc',str(identity['pid']),'stat')
 try:fields=path.read_text().rsplit(') ',1)[1].split()
 except(FileNotFoundError,ProcessLookupError):continue
 assert fields[0]in('Z','X')or int(fields[19])!=identity['start_ticks'],'Original identity still live'
for item in PRIOR['owned_identities']:assert not group_members(item['process_group'])
raw=Path(p['registry_path']).read_bytes();assert json.loads(raw.splitlines()[-1])==PRIOR['registry_tail']
p['previous_registry_sha256']=digest(raw)
before=precheck(p)
assert not(Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']).exists()
for row in p['installed_files']:
 path=Path(row['path']);assert path.stat().st_size==row['bytes']and sha_file(path)==row['sha256'],str(path)
assert shutil.disk_usage(Path(p['registry_path']).parents[3]).free>=p['min_disk_free_bytes']
precheck(p,before)
print(json.dumps(dict(passed=True,previous_registry_sha256=digest(before),registry_tail=PRIOR['registry_tail'],
 previous_workload_failure_preserved=True,original_supervisor_absent=True,original_owned_groups_absent=True,
 KFD_empty=True,installed_inputs_unchanged=True,model_metadata_unchanged=True,
 temperatures=thermal(p['cpu_limit_mc']),remote_stage=False,admitted=False,GPU_used=False,future_grant=False)))
'''
argv=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes',
 'paperboy@192.168.5.157','env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
result=subprocess.run(argv,input=source.encode(),capture_output=True,timeout=55)
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');base=H/('freeze-live-'+stamp)
base.with_suffix('.stdout').write_bytes(result.stdout);base.with_suffix('.stderr').write_bytes(result.stderr)
base.with_suffix('.json').write_text(json.dumps(dict(actual_exit_code=result.returncode,
 read_only=True,source_sha256=hashlib.sha256(source.encode()).hexdigest(),future_grant=False))+'\n')
assert result.returncode==0,result.stderr.decode(errors='replace')
live=json.loads(result.stdout);assert live['passed']and live['registry_tail']==prior['registry_tail']
p.update(previous_registry_sha256=live['previous_registry_sha256'],predecessor=prior,
 source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
 authorization='Standing direct user authorization for .157 optimization qualification and CPU100C; owner-waived FDs/ports remain empty. One fresh bounded R886 masked normal-Q8 build after actual failed-but-retired R874, changing only the R885 test reference. No model/GPU forward, heavyweight model hash, install, tuning, deployment, foreign cleanup, promotion, reservation or future grant.')
p.pop('test_fixture_only_not_admission')
p['local_freeze_validation']={n:sha(H/n)for n in ['freeze-build.py','predecessor.py','prepare.py','workspace-export.json',
 'normal-method-checks.json','masked-build-method-checks.json','method-suite-result.json']}
for name in keeper.STAGED:
 f=R/p['local_inputs'][name];assert sha(f)==p['staged_sha256'][name]and f.stat().st_size==p['staged_sizes'][name]
keeper.validate(p)
(H/'verified-predecessor.json').write_text(json.dumps(prior,indent=2)+'\n')
(H/'masked-build-plan.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
(H/'masked-build-plan.sha256').write_text(sha(H/'masked-build-plan.json')+'\n')
names=['masked-build-plan.json','masked-build-plan.sha256','build-controller.py','owned-build-helpers.py','build-case.py',
 'build-review.py','launch-build.py','drive-build.py','external-build-check.py','collect-build.py','safe-extraction.py']
(H/'launcher-inputs.json').write_text(json.dumps({n:sha(H/n)for n in names},indent=2)+'\n')
print(json.dumps(dict(passed=True,plan_sha256=sha(H/'masked-build-plan.json'),predecessor_label=prior['label'],
 previous_build_passed=False,admitted=False,remote_stage=False,GPU_used=False,future_grant=False)))
