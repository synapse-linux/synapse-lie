# SPDX-License-Identifier: MIT
"""Attribute only the two already closed diagnostic decode steps.

No live walk samples, GPU API, model payload or production source are accessed.
The result describes instrumented kernel intervals, never ordinary model t/s.
"""
from collections import Counter
import copy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
E = H.parent
ROOT = H.parents[2]
MODEL = E / 'r785-attention-uniform-keys-normal-model256k'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate(profile, family):
    counts, durations = profile['counts'], profile['durations_ns']
    assert profile['diagnostic_decode_steps'] == 1
    assert set(counts) == set(durations) and counts
    assert all(type(v) is int and v > 0 for v in counts.values())
    assert all(type(v) is int and v > 0 for v in durations.values())
    assert sum(durations.values()) == profile['totals']['kernel_ns']
    total = profile['totals']
    assert total['kernel_ns'] - total['overlap_ns'] + total['gap_ns'] == total['span_ns']
    for name in counts:
        family(name)
    for stem, expected in [('::RouterTopKKernel<', 48), ('::Q2DownRowsKernel<', 48),
                           ('::GdnKernel<', 36)]:
        assert sum(v for name, v in counts.items() if stem in name) == expected


def main():
    plan = read(MODEL / 'window-plan.json')
    want = sha(MODEL / 'window-plan.json')
    assert want == (MODEL / 'window-plan.sha256').read_text().strip()
    proof = read(MODEL / 'actual-model-launch-proof.json')
    assert proof['passed'] and proof['plan_sha256'] == want
    remote = r'''import collections,csv,datetime,hashlib,importlib.util,json,os
from pathlib import Path
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
r=Path(ROOT);want=WANT;expected=EXPECTED
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(r/'plan.json')==want
p=json.loads((r/'plan.json').read_bytes())
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
assert sha(r/'profile-review.py')==REVIEWER
spec=importlib.util.spec_from_file_location('frozen_profile_totals',r/'profile-review.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
profiles=[]
for i in (0,1):
 stem=str(i)+'-'+p['case_specs'][i]['name'];path=r/(stem+'-case-review.json')
 assert path.stat().st_size<32*1024*1024 and sha(path)==expected[path.name]
 q=json.loads(path.read_bytes());ex=json.loads((r/(stem+'-exit.json')).read_bytes())
 assert ex['actual_exit_code']==ex['model_exit_code']==ex['independent_case_review_exit']==0
 assert q['candidate']is bool(i) and q['depth']==262144
 trace=r/q['path'];assert trace.stat().st_size<128*1024*1024 and sha(trace)==q['sha256']
 with trace.open()as source:rows=sorted(csv.DictReader(source),key=lambda v:(int(v['Start_Timestamp']),int(v['End_Timestamp'])))
 phase=None;chunks=0;steps=0;seen=set();decode=[]
 for row in rows:
  a,b=int(row['Start_Timestamp']),int(row['End_Timestamp']);assert 0<=a<b
  key=row['Agent_Id'],row['Dispatch_Id'];assert key not in seen;seen.add(key)
  if '::EmbedKernel('in row['Kernel_Name']:
   grid=int(row['Grid_Size_X']);assert grid%256==0
   if grid//256==2048:assert phase!='decode';chunks+=1;phase='prefill'
   else:assert grid//256==1 and chunks==128;steps+=1;phase='decode'
  if phase=='decode':decode.append((a,b,row))
 assert chunks==128 and steps==1
 counts=dict(collections.Counter(row['Kernel_Name']for _,_,row in decode))
 assert counts==q['decode_counts'] and m.totals(decode)==q['decode']
 assert sum(n for n in counts.values())==len(decode)
 durations=m.duration_map(decode);assert sum(durations.values())==q['decode']['kernel_ns']
 assert sha(trace)==q['sha256'] and sha(path)==expected[path.name]
 profiles.append(dict(candidate=bool(i),review_path=path.name,review_sha256=sha(path),
  trace_path=q['path'],trace_sha256=q['sha256'],diagnostic_decode_steps=steps,
  counts=counts,durations_ns=durations,totals=q['decode']))
assert profiles[0]['counts']==profiles[1]['counts']
print(json.dumps(dict(passed=True,observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 plan_sha256=want,profiles=profiles,new_GPU_work=False,live_walk_samples_read=False,
 model_throughput_measured=False,physical_memory_traffic_measured=False)))
'''
    values = dict(ROOT='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/' + plan['label'],
                  WANT=want, EXPECTED=proof['profile_case_reviews_sha256'],
                  REVIEWER=sha(MODEL / 'profile-review.py'))
    for key, value in values.items():
        remote = remote.replace(key, repr(value))
    command = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
               '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
               'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
    child = subprocess.run(command, input=remote.encode(), capture_output=True, timeout=60)
    (H / 'closed-decode-source.json').write_bytes(child.stdout)
    (H / 'closed-decode-source.stderr').write_bytes(child.stderr)
    (H / 'closed-decode-source-exit.json').write_text(json.dumps(dict(
        actual_exit_code=child.returncode, read_only=True, GPU_used=False,
        source_sha256=sha(Path(__file__)))) + '\n')
    assert child.returncode == 0, child.stderr.decode(errors='replace')
    source = json.loads(child.stdout)
    assert source['passed'] and source['plan_sha256'] == want
    old = E / 'r727-selected-phase-intake'
    previous = read(old / 'intake.json')
    assert read(old / 'verification.json')['intake_sha256'] == sha(old / 'intake.json')
    helper = E / 'r606-selected-sustained-profile/stage-helpers.py'
    assert sha(helper) == previous['family_rule_sha256']
    spec = importlib.util.spec_from_file_location('retained_family_rules', helper)
    rules = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rules)
    aliases = previous['role_normalizations']
    family = lambda name: rules.family(aliases.get(name, name))
    families, kernels = [], []
    for profile in source['profiles']:
        validate(profile, family)
        durations, counts = Counter(), Counter()
        arm = 'candidate' if profile['candidate'] else 'control'
        for name, ns in profile['durations_ns'].items():
            tag = family(name)
            durations[tag] += ns
            counts[tag] += profile['counts'][name]
            kernels.append(dict(arm=arm, name=name, family=tag, kernel_ns=ns,
                                calls=profile['counts'][name]))
        assert sum(durations.values()) == profile['totals']['kernel_ns']
        for tag, ns in durations.most_common():
            families.append(dict(arm=arm, family=tag, kernel_ns=ns, calls=counts[tag],
                ms_per_diagnostic_step=ns / 1e6, share_percent=100 * ns / profile['totals']['kernel_ns']))
    refused = []
    first = next(iter(source['profiles'][0]['counts']))
    for defect in ['divisor', 'missing_count', 'zero_count', 'float_time', 'negative_time',
                   'wrong_total', 'wrong_span', 'unknown_family', 'missing_step_marker']:
        bad = copy.deepcopy(source['profiles'][0])
        if defect == 'divisor': bad['diagnostic_decode_steps'] = 128
        if defect == 'missing_count': del bad['counts'][first]
        if defect == 'zero_count': bad['counts'][first] = 0
        if defect == 'float_time': bad['durations_ns'][first] = 1.5
        if defect == 'negative_time': bad['durations_ns'][first] = -1
        if defect == 'wrong_total': bad['totals']['kernel_ns'] += 1
        if defect == 'wrong_span': bad['totals']['span_ns'] += 1
        if defect == 'unknown_family':
            bad['counts']['unknown kernel'] = bad['counts'].pop(first)
            bad['durations_ns']['unknown kernel'] = bad['durations_ns'].pop(first)
        if defect == 'missing_step_marker':
            key = next(n for n in bad['counts'] if 'RouterTopKKernel<' in n)
            bad['counts'][key] -= 1
        try:
            validate(bad, family)
        except (AssertionError, ValueError):
            refused.append(defect)
        else:
            raise AssertionError('Accepted broken decode accounting: ' + defect)
    out = dict(passed=True, plan_sha256=want, source_sha256=sha(H / 'closed-decode-source.json'),
        inspector_sha256=sha(Path(__file__)), family_rule_sha256=sha(helper),
        family_aliases_sha256=sha(old / 'intake.json'), families=families,
        kernels=sorted(kernels, key=lambda v: (v['arm'], -v['kernel_ns'])),
        negative_controls=refused, unknown_names=0, unknown_duration_ns=0,
        diagnostic_steps_per_arm=1, new_GPU_work=False, live_walk_samples_read=False,
        model_throughput_measured=False, physical_bandwidth_or_occupancy_measured=False,
        next_variant_selected=False, future_grant=False)
    (H / 'closed-decode-attribution.json').write_text(json.dumps(out, indent=2) + '\n')
    with (H / 'closed-decode-families.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(families[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(families)
    print(json.dumps(dict(passed=True, GPU_used=False, refused=len(refused),
        control_families=[x for x in families if x['arm'] == 'control'])))


if __name__ == '__main__':
    main()
