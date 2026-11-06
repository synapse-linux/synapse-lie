# SPDX-License-Identifier: MIT
"""CPU loaded-image envelope faults; these synthetic bytes are not a GPU image."""
import copy,hashlib,importlib.util,json,os,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('review',H/'review.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
rejected=[]
with tempfile.TemporaryDirectory(prefix='CPU-loaded-review-',dir=H)as tmp:
    root=Path(tmp);images={};report=dict(passed=True,memory_objects_observed=2,targets=[])
    for role in ('parent','candidate'):
        raw=b'CPU-only-'+role.encode()
        (root/('expected-'+role+'.hsaco')).write_bytes(raw);(root/('loaded-'+role+'-storage.hsaco')).write_bytes(raw)
        images[role]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        report['targets'].append(dict(name=role,expected_prefix_bytes=len(raw),loaded_storage_bytes=len(raw)))
    info=root/'loaded-codeobjects.json'
    def test(label,bad_report,bad_images):
        info.write_text(json.dumps(bad_report))
        try:m.loaded(root,bad_images)
        except (AssertionError,StopIteration,KeyError):rejected.append(label)
        else:raise AssertionError('Bad image binding accepted: '+label)
    info.write_text(json.dumps(report));m.loaded(root,images)
    for field,value in [('passed',False),('memory_objects_observed',True),('memory_objects_observed',0),('targets',[])]:
        bad=copy.deepcopy(report);bad[field]=value;test(field,bad,images)
    for role in ('parent','candidate'):
        for key,value in [('bytes',0),('sha256','0'*64)]:
            bad=copy.deepcopy(images);bad[role][key]=value;test(role+key,report,bad)
        for key in ('expected_prefix_bytes','loaded_storage_bytes'):
            bad=copy.deepcopy(report);next(x for x in bad['targets']if x['name']==role)[key]+=1;test(role+key,bad,images)
        target=root/('loaded-'+role+'-storage.hsaco');raw=target.read_bytes();target.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
        test(role+'corrupt-loaded',report,images);target.write_bytes(raw)
    bad=copy.deepcopy(report);bad['targets'][1]['name']='parent';test('duplicate-role',bad,images)
    bad=copy.deepcopy(images);bad['other']=bad.pop('parent');test('unexpected-role',report,bad)
assert len(rejected)==16
record=dict(passed=True,GPU_used=False,CPU_only=True,negative_controls=len(rejected),labels=rejected)
(H/'loaded-reader-controls.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
