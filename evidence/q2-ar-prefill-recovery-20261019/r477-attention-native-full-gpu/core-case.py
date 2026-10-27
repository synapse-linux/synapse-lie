# SPDX-License-Identifier: MIT
import hashlib,json,subprocess,sys
from pathlib import Path
r=Path(sys.argv[1]);assert sys.argv[2:] == ['0'];p=json.loads((r/'plan.json').read_text())
for name,digest in p['staged_sha256'].items():assert hashlib.sha256((r/name).read_bytes()).hexdigest()==digest,name
argv=[str(r/'fixture'),'--qualify',str(r/'arrays.bin.gz')]
with(r/'fixture.jsonl').open('xb')as out,(r/'fixture.stderr').open('xb')as err:
 result=subprocess.run(argv,cwd=r,stdout=out,stderr=err)
with(r/'fixture-exit.json').open('x')as out:json.dump(dict(actual_exit_code=result.returncode,argv=argv),out,indent=2);out.write('\n')
raise SystemExit(result.returncode)
