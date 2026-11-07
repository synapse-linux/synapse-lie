# SPDX-License-Identifier: MIT
"""CPU source-bound control/candidate dispatch, never a GPU/model fixture."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('weight_hint_client_composer',HERE/'q8-weight-cache-hint-client-compose.py')
composer=importlib.util.module_from_spec(spec);spec.loader.exec_module(composer)


def section(raw,begin,end):
    assert raw.count(begin)==raw.count(end)==1
    return raw[raw.index(begin):raw.index(end)]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path)
    args=parser.parse_args();temporary=None
    if args.output is None:
        temporary=tempfile.TemporaryDirectory(prefix='lie-q8-weight-hint-',dir='/tmp')
        args.output=Path(temporary.name)/'checks'
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
    source=HERE/'q8-k-row-pairs-gpu.cpp';original=source.read_bytes()
    code,proof=composer.compose(original);text=code.decode()
    (out/'composed-client.cpp').write_bytes(code)
    negatives=[]
    for i,(before,after)in enumerate(composer.EDITS):
        for tag,raw in [('missing',original.replace(before.encode(),b'/* absent client anchor */')),
                        ('duplicate',original+before.encode()),
                        ('already-edited',original.replace(before.encode(),after.encode()))]:
            try:composer.compose(raw)
            except ValueError:negatives.append(f'{tag}-{i}')
            else:raise AssertionError('Accepted changed source anchor')
    names=section(text,'static constexpr const char *Names[]={','static int candidate_submit(')
    submit=section(text,'static int candidate_submit(','static bool candidate_graph_check(')
    binding=section(text,'struct Binding {','static void bytes(')
    run=section(text,'  auto run=[&]','  auto launch=[&]')
    # These are real complete source sections, not duplicated implementations.
    # Only the leaf entry implementations record borrowed arguments on the host.
    unit='// SPDX-License-Identifier: MIT\n'+composer.GUARD+'''
#include "q8-cu-mode-probe.h"
#include "q8-weight-cache-hint-probe.h"
#include <cassert>
#include <cstdio>
#include <cstring>
static unsigned calls[2],total_calls[2];
static const lie_q8_compact_scales_binding *seen_io[2];
static const lie_qwen_dense_request *seen_request[2];
static void *seen_stream[2];
static int statuses[2];
static void require(bool v,const char*){assert(v);}
extern "C" int lie_qualify_q8_cu_mode(const lie_q8_compact_scales_binding*b,
    const lie_qwen_dense_request*r,void*s){
    ++calls[0];++total_calls[0];seen_io[0]=b;seen_request[0]=r;seen_stream[0]=s;return statuses[0];
}
extern "C" int lie_qualify_q8_weight_cache_hint(const lie_q8_compact_scales_binding*b,
    const lie_qwen_dense_request*r,void*s){
    ++calls[1];++total_calls[1];seen_io[1]=b;seen_request[1]=r;seen_stream[1]=s;return statuses[1];
}
'''+names+submit+binding+'''
int main(){
    struct {void *stream;} own{reinterpret_cast<void*>(0x4000)};
'''+run+'''
    Binding v{};
    for(unsigned arm=0;arm<2;++arm){
        for(unsigned i=0;i<2;++i)calls[i]=0;
        run(v,arm);
        assert(calls[arm]==1&&calls[1-arm]==0);
        assert(seen_io[arm]==&v.io&&seen_request[arm]==&v.request&&seen_stream[arm]==own.stream);
    }
    assert(!std::strcmp(Names[0],"'''+composer.CONTROL_SYMBOL+'''"));
    assert(std::strstr(Names[1],"mul_mat_vec_q8_k_weight_hint"));
    assert(std::strcmp(Names[0],Names[1]));
    statuses[0]=-3;statuses[1]=-1;
    assert(lie_qualify_q8_cu_mode(&v.io,&v.request,own.stream)==-3);
    assert(candidate_submit(&v.io,&v.request,own.stream)==-1);
    assert(total_calls[0]==2&&total_calls[1]==2);
    std::puts("{\\"passed\\":true,\\"host_source_dispatch_only\\":true,\\"CU_control_calls\\":2,\\"weight_hint_calls\\":2,\\"GPU_used\\":false}");
}
'''
    generated=out/'dispatch-source.cpp';generated.write_text(unit)
    records=[]
    def command(argv,label,env=None,refuse=False):
        start=time.monotonic();p=subprocess.run(argv,capture_output=True,timeout=60,env=env)
        for suffix,data in [('stdout',p.stdout),('stderr',p.stderr)]:
            (out/(label+'.'+suffix)).write_bytes(data)
        row=dict(argv=argv,actual_exit_code=p.returncode,expected_refusal=refuse,elapsed_s=time.monotonic()-start,
                 stdout_sha256=hashlib.sha256(p.stdout).hexdigest(),stderr_sha256=hashlib.sha256(p.stderr).hexdigest())
        records.append(row);(out/'commands.json').write_text(json.dumps(records,indent=2)+'\n')
        assert (p.returncode!=0 if refuse else p.returncode==0),row
        return p.stdout
    for san in (False,True):
        label='sanitized'if san else'normal';binary=out/label
        argv=['/usr/bin/clang++','-std=c++20','-O3','-UNDEBUG','-Wall','-Wextra','-Werror',
              '-I'+str(ROOT/'include'),'-I'+str(HERE),'-DLIE_Q8_CU_MODE_QUALIFICATION=1',
              '-DLIE_Q8_CU_MODE_SYMBOL="'+composer.CANDIDATE_SYMBOL+'"',str(generated),'-o',str(binary)]
        if san:argv+=['-fsanitize=address,undefined','-fno-omit-frame-pointer']
        command(argv,label+'-compile')
        value=json.loads(command([str(binary)],label+'-execute',env=dict(os.environ,
            ASAN_OPTIONS='detect_leaks=1:halt_on_error=1',UBSAN_OPTIONS='halt_on_error=1')))
        assert value==dict(passed=True,host_source_dispatch_only=True,CU_control_calls=2,weight_hint_calls=2,GPU_used=False)
    for label,defs,wanted in (
        ('missing-role',[],'requires the common one-row CU'),
        ('disabled-role',['-DLIE_Q8_CU_MODE_QUALIFICATION=0'],'requires the common one-row CU'),
        ('mixed-role',['-DLIE_Q8_CU_MODE_QUALIFICATION=1','-DLIE_Q8_SUBWAVE_PAIRS_QUALIFICATION=1'],
         'one selected-CU versus weight-hint axis')):
        command(['/usr/bin/clang++','-std=c++20','-I'+str(ROOT/'include'),'-I'+str(HERE),
                 '-DLIE_Q8_CU_MODE_SYMBOL="'+composer.CANDIDATE_SYMBOL+'"',*defs,
                 '-fsyntax-only',str(generated)],'reject-'+label,refuse=True)
        assert wanted in(out/('reject-'+label+'.stderr')).read_text()
        negatives.append(label)
    result=dict(passed=True,composition=proof,source_negative_controls=negatives,
        source_sections_sha256={k:hashlib.sha256(v.encode()).hexdigest()for k,v in
            [('names',names),('candidate_submit',submit),('binding',binding),('run',run)]},
        actual_commands=len(records),host_recorders_not_real_HIP_entries=True,
        actual_GPU_client_compiled=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        new_GPU_scope=False,performance_measured=False,future_grant=False)
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
