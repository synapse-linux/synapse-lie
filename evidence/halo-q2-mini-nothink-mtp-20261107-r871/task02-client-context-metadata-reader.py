# SPDX-License-Identifier: MIT
import hashlib,json
from pathlib import Path
root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/halo-q2-mini-nothink-mtp-20261107-r871')
raw=(root/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()=='b21e1f71b6b86f8f4114dacf2782bf5dc7a15969c78eef4d0d219c7b1d9c2a9b'
p=json.loads(raw);assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
job=p['evaluation']['jobs'][1];assert job['task']=='fix-ocaml-gc'
file=root/'q2/benchmark/jobs'/job['job_name']/'config.json'
assert file.is_file()and not file.is_symlink()and file.stat().st_size<=1024**2
bits=file.read_bytes();value=json.loads(bits);agents=value['agents'];assert len(agents)==1
args=agents[0]['kwargs'];info=args.get('model_info',{});llm=args.get('llm_kwargs',{})
selected=dict(max_input_tokens=info.get('max_input_tokens'),model_info_max_output_tokens=info.get('max_output_tokens'),model_info_max_tokens=info.get('max_tokens'),enable_summarize=args.get('enable_summarize'),proactive_summarization_threshold=args.get('proactive_summarization_threshold'),llm_max_tokens=llm.get('max_tokens'),llm_max_completion_tokens=llm.get('max_completion_tokens'))
assert all(x is None or type(x)in(int,float,bool)for x in selected.values())
print(json.dumps(dict(actual_native_configuration=selected,configuration_sha256=hashlib.sha256(bits).hexdigest(),raw_configuration_exported=False,read_only=True,new_GPU_work=False,new_model_request=False)))
