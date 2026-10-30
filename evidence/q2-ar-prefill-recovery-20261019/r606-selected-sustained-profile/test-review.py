# SPDX-License-Identifier: MIT
"""CPU-only fake trace controls and dry classifier coverage of retained names."""
import collections,copy,csv,hashlib,importlib.util,json,os,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parent
def module(name):
    s=importlib.util.spec_from_file_location(name,H/(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
assert all(os.environ.get(k)=='-1'for k in('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
review=module('review');helper=module('stage-helpers')
names={'embed':'lie::qwen_hip::token_ops::EmbedKernel(int)',
    'router':'lie::qwen_hip::router::RouterTopKKernel<1>(float)',
    'gdn':'lie::qwen_hip::recurrent::GdnKernel<1>(float)',
    'q8':'lie::qwen_hip::vector::mul_mat_vec_q8<1>(float)'}
def fake(depth):
    rows=[]
    def add(name,grid):
        i=len(rows);rows.append(dict(Agent_Id='CPU-only',Dispatch_Id=str(i),Kernel_Name=names[name],Grid_Size_X=str(grid),Start_Timestamp=str(i*20),End_Timestamp=str(i*20+10)))
    for _ in range(depth//2048):add('embed',2048*256);add('q8',2560*32)
    for _ in range(128):
        add('embed',256)
        for _ in range(48):add('router',256)
        for _ in range(36):add('gdn',256)
        add('q8',16384*64)
    return rows
negative=[]
with tempfile.TemporaryDirectory(prefix='CPU-trace-',dir=H)as directory:
    path=Path(directory)/'trace.csv'
    def run(rows,depth):
        with path.open('w',newline='')as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        return review.trace(path,depth,helper)
    for depth in(2048,8192):
        rows=fake(depth);x=run(rows,depth)
        assert x['actual_decode_steps']==128 and x['prefill_chunks']==depth//2048
        assert sum(v['kernel_ns']for v in x['decode']['families'].values())==x['decode']['kernel_ns']
        assert x['decode']['kernel_ns']-x['decode']['overlap_ns']+x['decode']['gap_ns']==x['decode']['span_ns']
        assert x['first_step']['kernel_ns']*127==x['remaining127_steps']['kernel_ns']
    base=fake(2048)
    for label in('duplicate','bad-time','bad-embed','missing-router','missing-gdn','unknown','only127steps'):
        rows=copy.deepcopy(base)
        if label=='duplicate':rows[1]['Dispatch_Id']=rows[0]['Dispatch_Id']
        elif label=='bad-time':rows[1]['End_Timestamp']=rows[1]['Start_Timestamp']
        elif label=='bad-embed':rows[0]['Grid_Size_X']='257'
        elif label=='missing-router':rows.pop(3)
        elif label=='missing-gdn':rows.pop(52)
        elif label=='unknown':rows[1]['Kernel_Name']='unknown_kernel'
        else:rows=rows[:-86]
        try:run(rows,2048)
        except(AssertionError,ValueError,KeyError):negative.append(label)
        else:raise AssertionError('Accepted '+label)
# Full already-qualified actual name inventory, without executing old scripts.
p=json.loads((E/'r586-ssm-q8-buffer-normal8k/window-plan.json').read_bytes())
r=E/'r586-ssm-q8-buffer-normal8k'/p['label'];strong=json.loads((r/'strong-closure.json').read_bytes())
paths=sorted((r/'1-profile-candidate-8192-profile').rglob('*_kernel_trace.csv'));assert len(paths)==1
source=paths[0];digest=hashlib.sha256(source.read_bytes()).hexdigest();assert digest==strong['artifact_hashes'][str(source.relative_to(r))]
hist=collections.Counter()
with source.open()as f:
    for row in csv.DictReader(f):hist[helper.family(row['Kernel_Name'])]+=1
assert len(hist)>=10
out=dict(passed=True,CPU_only=True,GPU_used=False,synthetic_trace_depths=[2048,8192],synthetic_steps_per_trace=128,
    negative_controls=negative,dry_actual_selected_trace_sha256=digest,dry_actual_rows_classified=sum(hist.values()),
    dry_actual_family_counts=dict(hist),no_original_model_run=True)
(H/'review-checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(passed=True,CPU_only=True,negative_controls=len(negative),dry_actual_rows=sum(hist.values()))))
