# SPDX-License-Identifier: MIT
"""Relink the pinned historical benchmark frontend to the current GPU core."""
from hashlib import file_digest
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

here=Path(__file__).resolve().parent
tree=here.parents[1]
old=tree.with_name('q4-deepseek41-integration')
parent=tree/'build/g01-unified-q4-gate-integ-app-r1'
source=old/'evidence/qwen-cohort-depth256k-20261205-r1/core-bench.c'
program='synapse-lie-bench'
target=parent/'CMakeFiles'/f'{program}.dir'


def sha(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


historical=json.loads((tree.with_name('g01-halo-serving')/'evidence/g01-halo-release-c8-receipt-discovery-20261211-r1'/'retained-plans.json').read_bytes())
assert sha(source)==historical['q2']['plan']['build_proof']['source_sha256']
assert sha(source)==historical['q4']['plan']['build_proof']['source_sha256']
env=dict(os.environ, HIP_VISIBLE_DEVICES='-1', ROCR_VISIBLE_DEVICES='-1', CUDA_VISIBLE_DEVICES='-1',
    LD_LIBRARY_PATH=os.pathsep.join(map(str,(old/'build/model-admission/rocm-headers/lib',
    old/'evidence/qwen-ssm-auto-q2-wide-short-20261204-r1/official-libyaml/usr/lib'))))


def run(name, argv):
    argv=list(map(str,argv))
    (here/f'{name}.argv.json').write_text(json.dumps(argv,indent=2)+'\n')
    with (here/f'{name}.log').open('x') as out:
        result=subprocess.run(argv, env=env, cwd=parent, stdout=out, stderr=subprocess.STDOUT,check=False)
    (here/f'{name}.exit').write_text(f'{result.returncode}\n')
    if result.returncode:
        print((here/f'{name}.log').read_text()[-4000:],file=sys.stderr)
        sys.exit(result.returncode)


compile_args={}
for line in (target/'flags.make').read_text().splitlines():
    for key in ('C_DEFINES','C_INCLUDES','C_FLAGS'):
        if line.startswith(key+' ='):
            compile_args[key]=shlex.split(line.split('=',1)[1])
compiled=here/'core-bench.o'
run('compile-cohort',['cc',*compile_args['C_DEFINES'],*compile_args['C_INCLUDES'],*compile_args['C_FLAGS'],
                      '-iquote',tree/'tools','-c',source,'-o',compiled])
linked=here/program
args=[flag for flag in shlex.split((target/'link.txt').read_text()) if not flag.startswith('-Wl,--dependency-file=')]
old_obj=f'CMakeFiles/{program}.dir/tools/core-bench.c.o'
assert args.count(old_obj)==1 and args[args.index('-o')+1]==program
args[args.index(old_obj)]=str(compiled)
args[args.index('-o')+1]=str(linked)
provider=tree/'build/g01-unified-q4-gate-integ-prov-r1'
obj=provider/'src/models/qwen38_flash_next/CMakeFiles/gufo_qwen38_flash_next.dir'
rocm=tree/'.deps/gufo-state-access-g01-unified-q4-gate-integ-prov-r1/src/models/qwen38_flash_next/kernels/rocm'
cf=[]
for line in (obj/'flags.make').read_text().splitlines():
    if line.startswith(('CXX_DEFINES =','CXX_INCLUDES =','CXX_FLAGS =')):
        cf+=shlex.split(line.split('=',1)[1])
ns=subprocess.check_output(['nm','-u',obj/'engine.cpp.o'],text=True).split()
table={}
for key,name in dict(TARGET='ForwardBatch',MTP='MtpForwardBatch',HEADS='MtpHeads',SELECT='SelectBatchLogits',ROLL='Rollback').items():
    selected,=[sym for sym in ns if '8Executor'+str(len(name))+name+'E' in sym]
    table[key]=selected
(here/'symbols.h').write_text(''.join(f'#define {k} "{v}"\n' for k,v in table.items()))
run('compile-call',['cc',*compile_args['C_DEFINES'],*compile_args['C_INCLUDES'],*compile_args['C_FLAGS'],
    '-c',here/'call.c','-o',here/'call.o'])
run('compile-phase',['c++',*cf,'-Wformat=2','-Werror=format','-I',rocm,'-c',here/'phase.cpp','-o',here/'phase.o'])
symbols=list(table.values())+['lie_hip_qwen_moe_vector','lie_inference_run','lie_qwen_decode_finish','lie_qwen_batch_complete','lie_qwen_mtp_run_rounds']
args[1:1]=[str(here/'phase.o'),str(here/'call.o')]+['-Wl,--wrap='+sym for sym in symbols]
run('link-cohort',args)
run('symbols',['nm',linked])
sym=(here/'symbols.log').read_text()
for symbol in symbols:
    assert '__wrap_'+symbol in sym,symbol
run('parent-build-info',[parent/program,'--build-info'])
run('cohort-build-info',[linked,'--build-info'])
identity=json.loads((here/'cohort-build-info.log').read_bytes())
assert identity==json.loads((here/'parent-build-info.log').read_bytes())
assert identity['build_id']==(here/'source.sha').read_text().strip()
with tempfile.TemporaryDirectory(prefix='g01-c8-fats-',dir=here) as name:
    temporary=Path(name)
    hashes={}
    for role, binary in (('core',parent/program),('cohort',linked)):
        section=temporary/f'{role}.hip'
        # Give objcopy a separate output so the qualified benchmark stays read-only.
        run(f'{role}-hip-image',['objcopy','--dump-section',f'.hip_fatbin={section}',binary,temporary/f'{role}.elf'])
        assert section.stat().st_size>10000
        hashes[role]=sha(section)
assert hashes['core']==hashes['cohort']
(here/'masked-build-proof.json').write_text(json.dumps(dict(passed=True,gpu_run=False,
    identity=identity,parent_sha256=sha(parent/program),cohort_sha256=sha(linked),
    source_sha256=sha(source),hip_fatbin_sha256=hashes['core']),indent=2)+'\n')
print(f"Historical C8 frontend relinked with identical HIP device image: {hashes['core']}")
proof=json.loads((here/'masked-build-proof.json').read_bytes())

provider=tree/'build/g01-unified-q4-gate-integ-prov-r1'
model=tree/'.deps/gufo-state-access-g01-unified-q4-gate-integ-prov-r1/src/models/qwen38_flash_next'
recipes=tree/'adapters/gufo-state'
proof.update(inputs={k:sha(here/k) for k in ('phase.cpp','phase.o','call.c','call.o','core-bench.o','symbols.h','link.py')},
             binary_sha256=sha(linked),gate_recipe=sha(recipes/'qwen-mtp-q4-gate-one-edits.json'),
             gate_launch=sha(tree/'kernels/hip/qwen_flash/moe_batch_wave64.hip'),
             gate_kernel=sha(tree/'kernels/hip/qwen_flash/moe_batch_wave64.hpp'),
             mmq_source=sha(model/'kernels/rocm/mmq/qfn_mmq.hip.cpp'),
             filter_recipe=sha(recipes/'qwen-mtp-vector-filter-edits.json'),
             plain_recipe=sha(recipes/"qwen-mtp-q4-plain-edits.json"),
             inject_recipe=sha(recipes/'qwen-mtp-compact-inject-edits.json'),
             patched_source=sha(model/'kernels/rocm/batch.cpp'),
             engine_source=sha(model/'engine.cpp'),
             cost_recipe=sha(recipes/'qwen-mtp-vector-cost-edits.json'),
             kv_recipe=sha(recipes/'qwen-mtp-vector-kv-edits.json'),
             receipt=sha(provider/'BUILD-RECEIPT.json'))
(here/'masked-build-proof.json').write_text(json.dumps(proof,indent=2)+'\n')
