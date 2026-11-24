# SPDX-License-Identifier: MIT
import datetime,hashlib,json,urllib.request
from pathlib import Path
base=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/halo-q2-mini-nothink-mtp-20261107-r871')
raw=(base/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()=='b21e1f71b6b86f8f4114dacf2782bf5dc7a15969c78eef4d0d219c7b1d9c2a9b'
p=json.loads(raw);assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
s=json.loads((base/'q2/session.json').read_bytes());v=s['server'];f=Path('/proc',str(v['pid']),'stat').read_text().rsplit(') ',1)[1].split()
assert f[0]not in('Z','X')and int(f[19])==v['start_ticks']
def get(path):
 with urllib.request.urlopen(p['management_endpoint']+path,timeout=5)as response:
  bits=response.read(1048576+1);assert len(bits)<=1048576
  return json.loads(bits)
rows=[]
for status in('2xx','4xx','5xx'):
 value=get('/actuator/metrics/http.server.requests?tag=method:POST&tag=status:'+status)
 rows.append(dict(method='POST',status=status,measurements=value['measurements']))
for name in('llm.requests.rejected','llm.responses.tool_errors'):
 rows.append(dict(metric=name,measurements=get('/actuator/metrics/'+name)['measurements']))
value=get('/actuator/llm')
print(json.dumps(dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),metrics=rows,
 scheduler={k:value['scheduler'][k]for k in('completed','cancelled','failed','active','queued')},
 latest_finish=value['completions']['last']['finish'],
 phase_failures={k:value['throughput'][k]['failed_calls']for k in('prefill','decode')},
 read_only=True,new_model_request=False,new_GPU_work=False,raw_text_transferred=False)))
