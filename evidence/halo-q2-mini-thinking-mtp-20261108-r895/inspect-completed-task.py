# SPDX-License-Identifier: MIT
"""Read an already completed native task with the existing unchanged audit body."""
import argparse
import hashlib
import json
from pathlib import Path

HOME=Path(__file__).resolve().parent
REFERENCE=HOME.parent/'halo-q2-mini-nothink-mtp-20261108-r893/inspect-completed-task-1-phase-timing-qualified.py'
PIN='7860e2b10123d509f5f20b44a3d18bbc391867ba36bb6e55d4028e9e3a970578'
PLAN='4436fba3ecb3adbca40b122160117146f67443da83c6fa5de2550d0164c43f8b'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('number',type=int,choices=range(1,20))
number=parser.parse_args().number
raw_plan=(HOME/'window-plan.json').read_bytes()
assert hashlib.sha256(raw_plan).hexdigest()==PLAN
plan=json.loads(raw_plan);task=plan['evaluation']['jobs'][number-1]['task']
output='completed-task-'+str(number)+'-phase-timing-qualified-audit.json'
assert not(HOME/output).exists(),'Never reread or overwrite an existing native audit'
raw=REFERENCE.read_bytes();assert hashlib.sha256(raw).hexdigest()==PIN
source=raw.decode()
changes={
 '201b69841d7fedea965e4eafb425e21a3c0f718387fd6a262e323e71f3953741':PLAN,
 "job=p['evaluation']['jobs'][0];task=job['task'];assert task=='fix-ocaml-gc'":
 f"job=p['evaluation']['jobs'][{number-1}];task=job['task'];assert task=={task!r}",
 "stored=session['task_results'][0]":f"stored=session['task_results'][{number-1}]",
 "row['name']=='runner-01'":f"row['name']=='runner-{number:02d}'",
 'completed-task-1-phase-timing-qualified-audit.json':output}
for before,after in changes.items():
    assert source.count(before)==1,before
    source=source.replace(before,after)
binding=dict(reference_source_sha256=PIN,plan_sha256=PLAN,task=task,
    original_task_number=number,configuration_only_changes=changes,
    transformed_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
    read_only=True,new_model_request=False,original_harness_modified=False,future_grant=False)
with(HOME/('completed-task-'+str(number)+'-source-binding.json')).open('x')as target:
    json.dump(binding,target,indent=2);target.write('\n')
exec(compile(source,str(REFERENCE),'exec'),dict(__file__=__file__,__name__='__main__'))
