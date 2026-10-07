#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Synthetic sparse payload lifecycle checks only; no GPU or CPU model forward."""
import argparse,importlib.util,json,os,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();out=(ROOT/a.output).resolve();out.mkdir(exist_ok=False)
spec=importlib.util.spec_from_file_location('fixture',ROOT/'tests/glm53_fixture_test.py');fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
audit=json.loads((ROOT/'config/glm53-compatibility-audit.json').read_text());meta=dict(audit['architecture_metadata']);meta.update({'general.architecture':'glm5-next','tokenizer.ggml.model':'gpt2','tokenizer.ggml.pre':'glm4','tokenizer.chat_template':'fixture', 'tokenizer.ggml.tokens':{'element_type':8,'count':154880},'tokenizer.ggml.token_type':{'element_type':5,'count':154880},'tokenizer.ggml.merges':{'element_type':8,'count':321649},'tokenizer.ggml.bos_token_id':154822,'tokenizer.ggml.padding_token_id':154821,'tokenizer.ggml.eos_token_id':154820,'tokenizer.ggml.eot_token_id':154827,'tokenizer.ggml.eom_token_id':154829})
tensors=json.loads((ROOT/'tests/data/glm53-tensors.json').read_text())['tensors'];raw=fixture.serialize(meta,tensors)
base=ROOT/'.deps/glm53-session-lifetime';base.mkdir(exist_ok=True);path=base/'synthetic-payload.gguf';assert not path.exists()
with path.open('xb') as f:f.write(raw);f.truncate(audit['model_identity']['st_size'])
commands=[]
try:
 for variant,flags in [('debug',[]),('sanitized',['-fsanitize=address,undefined','-fno-omit-frame-pointer'])]:
  exe=base/('test_session_'+variant)
  cmd=['cc','-std=c17','-g','-O1','-Wall','-Wextra','-Wpedantic','-Werror','-Wno-unused-parameter','-I',str(ROOT/'include'),str(ROOT/'src/gguf.c'),str(ROOT/'src/models/glm53.c'),str(ROOT/'src/state_layout.c'),str(ROOT/'src/models/glm53/session.c'),str(ROOT/'tests/glm53_session_lifetime.c'),'-pthread','-lm',*flags,'-o',str(exe)]
  for stage,command in [('build',cmd),('test',[str(exe),str(path)])]:
   env=os.environ|{'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
   r=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,timeout=120);tag=variant+'-'+stage
   (out/(tag+'.stdout')).write_bytes(r.stdout);(out/(tag+'.stderr')).write_bytes(r.stderr)
   commands.append(dict(command=command,exit_code=r.returncode,original_weight_access=False,gpu_access=False,model_forward=False))
   (out/'commands.json').write_text(json.dumps(commands,indent=2)+'\n');print(tag,r.returncode,r.stdout.decode(),r.stderr.decode(),flush=True)
   if r.returncode:raise SystemExit(r.returncode)
finally:path.unlink()
