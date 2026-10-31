# SPDX-License-Identifier: MIT
import copy,importlib.util,json,subprocess,sys,tempfile
from pathlib import Path
P=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('loan_reader',P/'review-output-loan-capture.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
result=subprocess.run([sys.argv[1]],capture_output=True,check=True,timeout=30)
row=json.loads(result.stdout.decode().strip().removeprefix(m.PREFIX))
assert m.record(row,1)['payload_mod256']==[34,32,64]
refused=[]
def reject(label,bad):
    try:m.record(bad,1)
    except(AssertionError,KeyError,TypeError,ValueError):refused.append(label)
    else:raise AssertionError('Accepted '+label)
for key in row:
    bad=copy.deepcopy(row);bad.pop(key);reject('missing-'+key,bad)
for key,value in [('schema','wrong'),('sequence',True),('sequence',2),('rows',1),('m',640),('k',2560),
    ('weights',0),('input',True),('output',2**64-1),('stream',-1),('weights_bytes',1),
    ('input_bytes',0),('output_bytes',True),('payload_mod256',[0,0,0]),('payload_mod256',[True,32,64]),
    ('enqueue_status',False),('model_values_read',True),('performance_valid',True)]:
    bad=copy.deepcopy(row);bad[key]=value;reject(key+str(value),bad)
bad=copy.deepcopy(row);bad['unexpected']=0;reject('extra',bad)
bad=copy.deepcopy(row);bad['output']=bad['input'];bad['payload_mod256'][2]=bad['output']%256;reject('alias',bad)
with tempfile.TemporaryDirectory()as tmp:
    f=Path(tmp)/'metadata.log';rows=[dict(row,sequence=i+1)for i in range(36)]
    valid='ignored native log\n'+'\n'.join(m.PREFIX+json.dumps(r)for r in rows)+'\n'
    f.write_text(valid);proof=m.review_log(f);assert proof['events']==36 and proof['origin_counts'][0]['payload_mod256']==[34,32,64]
    for label,text in [('missing',valid.rsplit(m.PREFIX,1)[0]),('extra',valid+m.PREFIX+json.dumps(row)+'\n'),('marker',valid+'LIE_QWEN_OUTPUT_LOAN_ERROR\n'),('broken',valid+m.PREFIX+'{\n')]:
        f.write_text(text)
        try:m.review_log(f)
        except(AssertionError,ValueError,KeyError,TypeError):refused.append(label)
        else:raise AssertionError('Accepted '+label)
print(json.dumps(dict(passed=True,CPU_only=True,formatter_record_independently_parsed=True,negative_controls=len(refused))))
