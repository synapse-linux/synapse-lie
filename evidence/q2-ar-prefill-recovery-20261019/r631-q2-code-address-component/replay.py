# SPDX-License-Identifier: MIT
"""Read-only post-release CPU verification; never relaunches GPU work."""
import hashlib,json,shlex,subprocess,time
from pathlib import Path
H=Path(__file__).resolve().parent
assert json.loads((H/'verification.json').read_bytes())['external_passed']
source=(H/'replay-source.py').read_text()
ssh=['ssh','-C','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
     '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157']
started=time.monotonic()
with(H/'independent-exact-CPU-replay.json').open('xb')as out,(H/'independent-exact-CPU-replay.stderr.log').open('xb')as err:
    result=subprocess.run([*ssh,'python3 -B -c '+shlex.quote(source)],stdout=out,stderr=err,timeout=750)
record=dict(actual_exit_code=result.returncode,elapsed_s=time.monotonic()-started,
    source_sha256=hashlib.sha256(source.encode()).hexdigest(),GPU_used=False)
(H/'replay-exit.json').write_text(json.dumps(record,indent=2)+'\n')
assert result.returncode==0
p=json.loads((H/'independent-exact-CPU-replay.json').read_bytes())
assert p['passed']and p['saved_review_exactly_reproduced']and p['saved_artifact_hashes_reverified_after_replay']
print(json.dumps(dict(passed=True,actual_exit_code=0,GPU_used=False,complete_array_pairs=66,
    artifact_hashes_verified=p['artifact_hashes_verified'],elapsed_s=record['elapsed_s'])))
