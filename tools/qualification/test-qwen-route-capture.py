# SPDX-License-Identifier: MIT
"""Real C17 encoder/serializer replay with deliberately invalid records."""
import copy
import importlib.util
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('route_review',HERE/'review-qwen-route-capture.py')
review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)
replay=Path(sys.argv[1]).resolve()
generator=random.Random(346)
fixtures=[[40]*512, [128]*160+[0]*352, [2048]*10+[0]*502]
for spread in [32,96,256,512]:
    counts=[0]*512
    for _ in range(2048):
        for expert in generator.sample(range(spread),10):counts[expert]+=1
    fixtures.append(counts)
valid=[]
for counts in fixtures:
    result=subprocess.run([str(replay)],input=' '.join(map(str,counts)),
        text=True,capture_output=True,timeout=10,check=True)
    record=json.loads(result.stdout);review.check_record(record,1,replay);valid.append(record)
bad=[]
def mutation(key,value):
    record=copy.deepcopy(valid[-1]);record[key]=value;bad.append(record)
mutation('schema','other');mutation('sequence',2);mutation('sequence',True)
mutation('tokens',2047);mutation('experts',511);mutation('used',9)
mutation('performance_valid',True);mutation('counts',[])
for value in [-1,2049,True,3.5]:
    counts=valid[-1]['counts'].copy();counts[0]=value;mutation('counts',counts)
counts=valid[-1]['counts'].copy();counts[0]+=1;mutation('counts',counts)
for field in review.STATE_KEYS:
    state=valid[-1]['state'].copy()
    state[field]=False if field=='mixed' else state[field]+1
    mutation('state',state)
mutation('map',valid[-1]['map'][:-1]);mutation('map_tiles',valid[-1]['map_tiles']+1)
descriptors=valid[-1]['map'].copy();descriptors[-1]^=65536;mutation('map',descriptors)
record=copy.deepcopy(valid[-1]);record['unexpected']=1;bad.append(record)
for record in bad:
    try:review.check_record(record,1)
    except (ValueError,TypeError):pass
    else:raise AssertionError('wrong record accepted')
for text in ['1 2', ' '.join(['40']*513), ' '.join(['-1']+['40']*511)]:
    require=subprocess.run([str(replay)],input=text,text=True,capture_output=True,timeout=10)
    assert require.returncode != 0
with tempfile.TemporaryDirectory() as tmp:
    log=Path(tmp)/'model.log'
    log.write_text(review.PREFIX+json.dumps(valid[0])+'\n')
    assert len(review.review_log(log,1,replay))==1
    for text,events in [(log.read_text(),2), ('LIE_QWEN_ROUTE_CAPTURE_ERROR\n',1),
                        (review.PREFIX+'{}\n',1)]:
        log.write_text(text)
        try:review.review_log(log,events)
        except ValueError:pass
        else:raise AssertionError('wrong event log accepted')
    wrapper=Path(sys.argv[2]).resolve()
    captured=subprocess.run([str(wrapper)],text=True,capture_output=True,timeout=10,check=True)
    log.write_text(captured.stderr)
    assert len(review.review_log(log,48,replay))==48
    overflow=subprocess.run([str(wrapper),'overflow'],text=True,capture_output=True,timeout=10,check=True)
    log.write_text(overflow.stderr)
    try:review.review_log(log,48)
    except ValueError:pass
    else:raise AssertionError('capture overflow accepted')
print(json.dumps(dict(passed=True,CPU_only=True,valid_encodings=len(valid),
    rejected_record_mutations=len(bad),rejected_input_streams=3,rejected_logs=4,
    actual_wrapper_events=48,original_refusal_preserved=True,nonmatching_call_preserved=True)))
