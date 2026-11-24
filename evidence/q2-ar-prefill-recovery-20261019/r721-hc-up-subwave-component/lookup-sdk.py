# SPDX-License-Identifier: MIT
"""Read installed CPU/GPU library identities; no import of NumPy or GPU work."""
import base64,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent
source='''from pathlib import Path
import hashlib,importlib.util,json
spec=importlib.util.find_spec('numpy');assert spec and spec.origin
root=Path(spec.origin).parent
extension,=root.glob('_core/_multiarray_umath*.so')
paths=[Path(spec.origin),extension,Path('/opt/rocm/lib/libamdhip64.so'),Path('/opt/rocm/lib/libhsa-runtime64.so')]
rows=[]
for path in paths:
 assert path.is_file() and path.stat().st_size<1024**3
 with path.open('rb')as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
 rows.append(dict(path=str(path),bytes=path.stat().st_size,sha256=digest))
print(json.dumps(dict(passed=True,CPU_only=True,NumPy_imported=False,GPU_used=False,files=rows)))
'''
bootstrap='import base64;exec(compile(base64.b64decode("'+base64.b64encode(source.encode()).decode()+'"),"readonly-installed-SDK","exec"))'
r=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157',"python3 -B -c '"+bootstrap+"'"],capture_output=True,text=True,timeout=20)
(H/'SDK-lookup-exit.json').write_text(json.dumps(dict(actual_exit_code=r.returncode,stderr=r.stderr),indent=2)+'\n');(H/'SDK-lookup.json').write_text(r.stdout)
print(r.stdout,r.stderr);raise SystemExit(r.returncode)
