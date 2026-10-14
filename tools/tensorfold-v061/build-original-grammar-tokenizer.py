# SPDX-License-Identifier: MIT
"""Build-only original HF->XGrammar TokenizerInfo; no inference or installation.

Run on an admitted reference environment after its actual optional XGrammar
version is established. Runtime C reads this exact serialized original object.
No model weights are read, converted or hashed. Never infer reference parity
from a synthetic vocabulary or a candidate library version alone.
"""
import argparse, hashlib, importlib.metadata, json, os, sys
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--tokenizer',type=Path,required=True)
p.add_argument('--vocabulary',type=int,required=True)
p.add_argument('--stop-id',type=int,action='append',required=True)
p.add_argument('--expect-xgrammar',required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
if a.expect_xgrammar!='0.2.8':raise SystemExit('This source checkpoint pins XGrammar 0.2.8; import the matching original source before using another reference version')
version=importlib.metadata.version('xgrammar')
if version!=a.expect_xgrammar:raise SystemExit(f'Original XGrammar version differs: expected {a.expect_xgrammar}, got {version}')
for name,expected in (('transformers','5.17.0'),('tokenizers','0.23.1')):
    if importlib.metadata.version(name)!=expected:raise SystemExit(f'Original grammar artifact requires recorded {name} {expected}')
if a.vocabulary<=0 or a.vocabulary>2147483616:raise SystemExit('Invalid original logits vocabulary')
if any(x<0 or x>=a.vocabulary for x in a.stop_id):raise SystemExit('Original stop token is outside logits vocabulary')
if a.output.exists() or a.output.with_suffix(a.output.suffix+'.json').exists():raise SystemExit('Original grammar artifact output already exists')
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.dont_write_bytecode=True
tokenizer_sha256=hashlib.sha256(a.tokenizer.read_bytes()).hexdigest()
from transformers import PreTrainedTokenizerFast
import xgrammar as xgr

tokenizer=PreTrainedTokenizerFast(tokenizer_file=str(a.tokenizer))
info=xgr.TokenizerInfo.from_huggingface(tokenizer,vocab_size=a.vocabulary,stop_token_ids=list(a.stop_id))
data=info.serialize_json().encode('utf-8')
if hashlib.sha256(a.tokenizer.read_bytes()).hexdigest()!=tokenizer_sha256:
    raise SystemExit('Original tokenizer changed during TokenizerInfo extraction')
torch=sys.modules.get('torch')
if torch is not None and torch.cuda.is_initialized():raise SystemExit('TokenizerInfo extraction unexpectedly initialized CUDA')
a.output.parent.mkdir(parents=True,exist_ok=True)
with a.output.open('xb') as out:out.write(data)
record={'schema':'lie-original-grammar-tokenizer-v1','xgrammar_version':version,
        'transformers_version':importlib.metadata.version('transformers'),
        'tokenizers_version':importlib.metadata.version('tokenizers'),
        'tokenizer_path':str(a.tokenizer.resolve()),'tokenizer_sha256':tokenizer_sha256,
        'vocabulary':a.vocabulary,'stop_ids':a.stop_id,'artifact_bytes':len(data),
        'artifact_sha256':hashlib.sha256(data).hexdigest(),'original_source':'tensorfold-v0.6.1 engine/grammar.py Grammars.for_model',
        'runtime_python_required':False,'model_weights_read':False,'native_parity_qualified':False}
with a.output.with_suffix(a.output.suffix+'.json').open('x') as out:json.dump(record,out,indent=2);out.write('\n')
print(json.dumps(record))
