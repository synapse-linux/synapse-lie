#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""C17 session lifetime with unsupported GPU mocks, no numerical model forward."""
import importlib.util,json,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
exe=Path(sys.argv[1]).resolve();work=Path(sys.argv[2]).resolve();work.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('fixture',ROOT/'tests/glm53_fixture_test.py');fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
audit=json.loads((ROOT/'config/glm53-compatibility-audit.json').read_text());meta=dict(audit['architecture_metadata']);meta.update({'general.architecture':'glm5-next','tokenizer.ggml.model':'gpt2','tokenizer.ggml.pre':'glm4','tokenizer.chat_template':'fixture','tokenizer.ggml.tokens':{'element_type':8,'count':154880},'tokenizer.ggml.token_type':{'element_type':5,'count':154880},'tokenizer.ggml.merges':{'element_type':8,'count':321649},'tokenizer.ggml.bos_token_id':154822,'tokenizer.ggml.padding_token_id':154821,'tokenizer.ggml.eos_token_id':154820,'tokenizer.ggml.eot_token_id':154827,'tokenizer.ggml.eom_token_id':154829})
tensors=json.loads((ROOT/'tests/data/glm53-tensors.json').read_text())['tensors'];raw=fixture.serialize(meta,tensors)
with tempfile.TemporaryDirectory(prefix='owned-',dir=work) as d:
 path=Path(d)/'synthetic.gguf'
 with path.open('xb') as f:f.write(raw);f.truncate(audit['model_identity']['st_size'])
 command=[str(exe),str(path)];r=subprocess.run(command,capture_output=True,text=True,timeout=90)
 (work/'result.json').write_text(json.dumps(dict(command=command,exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr,original_weight_access=False,gpu_access=False,model_forward=False),indent=2)+'\n')
 print(r.stdout,r.stderr,end='');raise SystemExit(r.returncode)
