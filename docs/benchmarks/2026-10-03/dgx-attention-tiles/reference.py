# SPDX-License-Identifier: MIT
from pathlib import Path
import hashlib,json,subprocess,sys,time,urllib.request,urllib.error
root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
out=Path(sys.argv[1]);out.mkdir(exist_ok=False)
container='5917f7e59b320cd4a75ca30a31cc01f49987f3ccc1f59d811e0f65a10bb6660a'
def save(name,value): (out/name).write_text(json.dumps(value,indent=2)+'\n')
def tokenizer(code,name):
 source="import signal;signal.alarm(60)\nfrom tokenizers import Tokenizer\nimport hashlib,json\nt=Tokenizer.from_file('/root/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534/tokenizer.json')\n"+code
 (out/(name+'.py')).write_text(source)
 r=subprocess.run(['docker','exec','-i','-e','CUDA_VISIBLE_DEVICES=','-e','HF_HUB_OFFLINE=1','-e','TOKENIZERS_PARALLELISM=false','-e','PYTHONDONTWRITEBYTECODE=1',container,'python3','-B','-'],input=source,text=True,capture_output=True,timeout=70)
 save(name+'-result.json',{'exit_code':r.returncode,'stderr':r.stderr,'stdout':r.stdout});r.check_returncode();return json.loads(r.stdout)
def health():
 with urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=10) as f: x=json.load(f)
 assert x['ok'] and not x['busy'] and x['requests_running']==0
 return x
for size in [8192,131072]:
 ids=list(map(int,(root/'evidence/attention-model-r1'/(str(size)+'.tokens')).read_text().split()))
 code='ids='+repr(ids)+'\ntext=t.decode(ids,skip_special_tokens=False)\nassert t.encode(text,add_special_tokens=False).ids==ids\nprint(json.dumps({"text":text,"tokens":len(ids),"sha256_i32_le":hashlib.sha256(b"".join(i.to_bytes(4,"little") for i in ids)).hexdigest()}))\n'
 prompt=tokenizer(code,'tokenizer-'+str(size));assert prompt['tokens']==size
 body={'model':'Qwen3.8-Flash-Next','prompt':prompt['text'],'max_tokens':32,'temperature':0,'top_k':20,'top_p':.95,'seed':1234,'draft':False,'stream':False,'return_token_ids':True,'chat_template_kwargs':{'enable_thinking':False}}
 save('request-'+str(size)+'.json',body);save('health-before-'+str(size)+'.json',health())
 req=urllib.request.Request('http://127.0.0.1:8000/v1/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 started=time.monotonic_ns()
 try:
  with urllib.request.urlopen(req,timeout=1800) as f: raw=f.read(4*1024*1024)
 except urllib.error.HTTPError as e:
  save('error-'+str(size)+'.json',{'code':e.code,'body':e.read(1024*1024).decode(errors='replace')});raise
 elapsed=time.monotonic_ns()-started;(out/('response-'+str(size)+'.json')).write_bytes(raw)
 reply=json.loads(raw);save('health-after-'+str(size)+'.json',health())
 assert reply['usage']['prompt_tokens']==size and reply['tensorfold'].get('cached',0)==0
 got=reply['tensorfold'].get('token_ids');evidence='raw server token IDs'
 if got is None:
  text=reply['choices'][0]['text']
  code='ids=t.encode('+repr(text)+',add_special_tokens=False).ids\nprint(json.dumps({"ids":ids,"sha12":hashlib.sha256(",".join(map(str,ids)).encode()).hexdigest()[:12]}))\n'
  rebuilt=tokenizer(code,'output-'+str(size));assert rebuilt['sha12']==reply['tensorfold']['token_sha'];got=rebuilt['ids'];evidence='returned text retokenized, count and 48-bit server token fingerprint agree'
 assert len(got)==reply['usage']['completion_tokens']
 lie=next(json.loads(line) for line in (root/'evidence/attention-model-r1'/('tiled-'+str(size)+'.jsonl')).read_text().splitlines() if json.loads(line)['event']=='request')
 result={'prompt_tokens':size,'prompt_sha256_i32_le':prompt['sha256_i32_le'],'http_wall_ns':elapsed,'usage':reply['usage'],'timings':reply['tensorfold'],'ids':got,'ids_evidence':evidence,'lie_ids_equal':got==lie['ids']}
 save('comparison-'+str(size)+'.json',result);print(json.dumps({k:v for k,v in result.items() if k!='ids'}),flush=True)
