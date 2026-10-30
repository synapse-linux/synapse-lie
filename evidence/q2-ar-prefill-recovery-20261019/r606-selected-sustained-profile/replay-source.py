import hashlib,importlib.util,json,sys
from pathlib import Path
r=Path(sys.argv[1]);s=importlib.util.spec_from_file_location('replay',r/'review.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
want=hashlib.sha256((r/'plan.json').read_bytes()).hexdigest();x=m.check(r,want);saved=json.loads((r/'independent-review.json').read_bytes())
assert all(saved.get(k)==v for k,v in x.items()),'Frozen review replay differs'
print(json.dumps(dict(passed=True,exact_saved_review_replayed=True,GPU_used=False,plan_sha256=want)))
