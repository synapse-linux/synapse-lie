# SPDX-License-Identifier: MIT
"""Execute focused C17 and original graph-order controls; never a GPU run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--sanitized',action='store_true')
    args=parser.parse_args()
    for name in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'):
        if os.environ.get(name)!='-1':raise ValueError('GPU visibility must be masked')
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    records=[]
    def run(argv,label):
        with (out/(label+'.log')).open('x') as log:
            result=subprocess.run([str(x) for x in argv],cwd=ROOT,stdout=log,
                stderr=subprocess.STDOUT,check=False,timeout=90)
        record=dict(argv=[str(x) for x in argv],returncode=result.returncode,log=label+'.log')
        records.append(record)
        (out/'commands.json').write_text(json.dumps(records,indent=2)+'\n')
        if result.returncode:raise RuntimeError('Actual command failed: '+label)
    flags=['-O2','-g','-Wall','-Wextra','-Werror','-UNDEBUG','-Iinclude','-pthread']
    if args.sanitized:flags+=['-fsanitize=address,undefined','-fno-omit-frame-pointer']
    sources=['src/gpu_graphs.c','src/models/qwen_q8_generic_cu.c',
        'src/models/qwen_q8_generic_cu_submit.c','src/models/qwen_kernel_plan.c',
        'src/models/qwen_dense.c','src/models/qwen_q8_planar.c',
        'tests/test_qwen_q8_generic_cu_context.c']
    executable=out/'q8-context'
    run(['gcc','-std=c17','-pedantic',*flags,*sources,'-o',executable],'compile-context')
    run([executable],'context')
    run([executable,'failed-residency'],'context-failed-residency')
    graph_object=out/'gpu-graphs.o'
    run(['gcc','-std=c17','-pedantic',*flags,'-c','src/gpu_graphs.c','-o',graph_object],
        'compile-original-graph-owner')
    graph_test=out/'original-graph-contract'
    run(['g++','-std=c++20',*flags,'tests/test_gpu_graphs.cpp',graph_object,'-o',graph_test],
        'compile-original-graph-contract')
    run([graph_test],'original-graph-contract')
    matrix_sources=['tests/test_qwen_matrix.c','src/models/qwen_matrix.c',
        'src/models/qwen_dense.c','src/models/qwen_kernel_plan.c',
        'src/models/qwen_q8_planar.c','src/gguf.c','src/gguf_geometry.c','src/file_mapping.c']
    matrix_test=out/'original-matrix-contract'
    run(['gcc','-std=c17',*flags,'-ffunction-sections','-fdata-sections',*matrix_sources,
        '-Wl,--gc-sections','-lm','-o',matrix_test],'compile-original-matrix-contract')
    run([matrix_test],'original-matrix-contract')
    if not args.sanitized:
        run([sys.executable,'-B','tools/qualification/test-q8-generic-cu-model-compose.py'],
            'model-caller-composition')
    pins={}
    for name in sources+matrix_sources+['include/lie/gpu_graphs.h','include/lie/qwen_q8_generic_cu.h',
        'include/lie/qwen_matrix.h','tests/test_gpu_graphs.cpp',
        'tests/reference/gpu_graphs_original.inc','tests/reference/gpu_graphs_adapter.inc',
        'tests/reference/gpu_graphs_trim_adapter.inc',
        'tools/qualification/q8-generic-cu-model-compose.py',
        'tools/qualification/test-q8-generic-cu-model-compose.py',
        'adapters/gufo_matrix_plan.hpp',
        str(Path(__file__).relative_to(ROOT))]:
        raw=(ROOT/name).read_bytes()
        pins[name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    report=dict(schema='lie.q8-generic-cu-context-controls.v1',passed=True,
        sanitized=args.sanitized,actual_commands=len(records),commands=records,
        policy=json.loads((out/'context.log').read_text()),
        failed_residency=json.loads((out/'context-failed-residency.log').read_text()),
        source_inputs=pins,GPU_used=False,HIP_compiled=False,CTest_executed=False,
        original_graph_order_and_fault_controls_passed=True,
        original_matrix_catalog_contract_passed=True,
        model_performance_measured=False,normal_model_promoted=False,future_grant=False)
    (out/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('commands','source_inputs')}))


if __name__=='__main__':main()
