# SPDX-License-Identifier: MIT
"""Build only the restored selector and its GPU diagnostics, using the pinned SDK flags."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess

p=argparse.ArgumentParser(description=__doc__)
for name in ('capsule','source','sdk','output'):p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args();a.output.mkdir(exist_ok=False);commands=[]

def run(argv):
    code=subprocess.run(argv,cwd=a.output).returncode
    commands.append({'argv':argv,'exit_code':code})
    (a.output/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    if code:raise SystemExit(code)

flags={}
for line in (a.sdk/'CMakeFiles/lie_cuda_qsa.dir/flags.make').read_text().splitlines():
    if ' = ' in line:
        k,v=line.split(' = ',1);flags[k]=v
inc=shlex.split(flags['CUDA_INCLUDES'])
if len(inc)!=2 or inc[0]!='--options-file':raise RuntimeError('Unexpected frozen CUDA include representation')
includes=shlex.split((a.sdk/inc[1]).read_text().replace(str(a.sdk.parent/'source'),str(a.source)))
cuda=['/usr/local/cuda/bin/nvcc']+shlex.split(flags['CUDA_DEFINES'])+includes+shlex.split(flags['CUDA_FLAGS'])
cuda+=['-I'+str(a.capsule/'include'),'-Xcompiler=-fPIC']
# The capsule header must precede the retained SDK header.
cuda=['/usr/local/cuda/bin/nvcc','-I'+str(a.capsule/'include')]+cuda[1:]
run(cuda+['-c',str(a.capsule/'kernels/cuda/qsa_select.cu'),'-o',str(a.output/'selector.o')])
run(cuda+['-c',str(a.capsule/'tests/cuda_qsa_reference.cu'),'-o',str(a.output/'reference.o')])
c=['/usr/bin/cc','-std=c17','-O2','-g','-UNDEBUG','-Wall','-Wextra','-Wpedantic','-Werror','-fPIC',
   '-I'+str(a.capsule/'include'),'-I'+str(a.source/'include'),'-I/usr/local/cuda/include']
link=['/usr/bin/g++','-L/usr/local/cuda/targets/sbsa-linux/lib','-L/usr/local/cuda/targets/sbsa-linux/lib/stubs']
for name,san in [('release',[]),('asan',['-fsanitize=address,undefined','-fno-omit-frame-pointer'])]:
    run(c+san+['-c',str(a.capsule/'src/cuda_qsa_contract.c'),'-o',str(a.output/('contract-'+name+'.o'))])
    run(c+san+['-c',str(a.capsule/'tests/test_cuda_qsa.c'),'-o',str(a.output/('test-'+name+'.o'))])
    run(link+san+[str(a.output/(x+'.o')) for x in ('selector','reference','contract-'+name,'test-'+name)]
        +['-lcudart','-o',str(a.output/('test-qsa-'+name))])
run(link+['-shared',str(a.output/'selector.o'),str(a.output/'contract-release.o'),'-lcudart','-o',str(a.output/'libqsa-selector.so')])
print(json.dumps({'exit_code':0,'numerical_translation_units':1,'whole_sdk_rebuild':False}),flush=True)
