# SPDX-License-Identifier: MIT
"""Validate source-bound private RNG evidence without CUDA or model initialization."""
from pathlib import Path
import hashlib
import json

BUILD_ADDITIONS=(
    'add_library(lie_cuda_hc_check_rng_contract STATIC src/cuda_hc_check_rng_contract.c)\n'
    'target_include_directories(lie_cuda_hc_check_rng_contract PUBLIC include)\n',
    '  # Original private self-check inputs; not linked into the model executor yet.\n'
    '  add_library(lie_cuda_hc_check_rng_candidate STATIC kernels/cuda/hc_check_rng.cu)\n'
    '  set_target_properties(lie_cuda_hc_check_rng_candidate PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_ARCHITECTURES 121)\n'
    '  target_compile_options(lie_cuda_hc_check_rng_candidate PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3;--fmad=true>)\n'
    '  target_include_directories(lie_cuda_hc_check_rng_candidate PRIVATE include)\n'
    '  target_link_libraries(lie_cuda_hc_check_rng_candidate PUBLIC lie_cuda_hc_check_rng_contract CUDA::cudart)\n',
    '  add_executable(test-hc-check-rng-contract tests/test_hc_check_rng_contract.c)\n'
    '  target_link_libraries(test-hc-check-rng-contract PRIVATE lie_cuda_hc_check_rng_contract)\n'
    '  add_test(NAME hc-check-rng-contract-cpu COMMAND test-hc-check-rng-contract)\n',
)
def preceding_cmake(text):
    for addition in BUILD_ADDITIONS:
        if text.count(addition)!=1:raise RuntimeError('Exact private RNG build additions differ')
        text=text.replace(addition,'',1)
    return text
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def validate_fields(report,frozen):
    if report['exit_code'] or not report['all_fields_exact'] or (report['cases_count'],report['packing_count'],report['frozen_fields_count'])!=(64,6,10):raise RuntimeError('Private RNG scope/counts differ')
    sm,threads=report['multiprocessors'],report['max_threads_per_multiprocessor']
    if (sm,threads)!=(48,1536):raise RuntimeError('Qualified private RNG device geometry differs')
    limit=sm*(threads//256)*256*4;edge=(1,255,256,257,1023,1024,1025,limit-1,limit,limit+1)
    expected=[('upmix-'+str(i),kind,count,2639) for i,(kind,count) in enumerate(((0,409600),(3,102400),(4,102400),(2,5440),(2,174080),(2,10240),(2,327680)))]+[
        ('write-norm-'+str(i),kind,count,1927) for i,(kind,count) in enumerate(((2,71680),(1,10240),(2,28),(2,17920),(1,53760),(2,161280),(1,63)))]+[
        ('boundary-'+str(kind)+'-'+str(i),kind,count,0) for kind in range(5) for i,count in enumerate(edge)]
    if len(report['cases'])!=64 or len(report['fixture_manifest'])!=141:raise RuntimeError('Actual RNG witness coverage differs')
    previous_seed=None;offset=0
    for row,want in zip(report['cases'],expected):
        if (row['name'],row['kind'],row['count'],row['seed'])!=want:raise RuntimeError('Original private RNG sequence differs')
        name,kind,count,seed=want
        if seed!=previous_seed:offset=0
        previous_seed=seed
        if not row['exact'] or not row['counter_exact'] or row['native_sha256']!=row['original_sha256'] or row['bytes']!=count*(4 if kind<=1 else 2):raise RuntimeError('Private RNG bytes differ')
        if row.get('first_byte_mismatch') is not None or row['native_offset_before']!=offset or row['original_offset_before']!=offset or row['native_offset_after']!=row['original_offset_after']:raise RuntimeError('Private RNG frontier differs')
        blocks=min((count+255)//256,sm*(threads//256));unroll=2 if kind==0 else 4
        offset+=((count-1)//(256*blocks*unroll)+1)*4
        if (row['blocks'],row['unroll'],row['native_offset_after'])!=(blocks,unroll,offset):raise RuntimeError('Private RNG original launch policy differs')
        for side in ('original','native'):
            witness=report['fixture_manifest'][name+'-'+side+'.bin']
            if witness['bytes']!=row['bytes'] or witness['sha256']!=row[side+'_sha256']:raise RuntimeError('RNG raw bytes are unbound')
    if len(report['packing'])!=6:raise RuntimeError('Packing witness coverage differs')
    for i,row in enumerate(report['packing']):
        if row['name']!='pack-'+str(i) or row['bytes']!=(204800 if i%3 else 1638400) or not row['exact'] or row['native_sha256']!=row['original_sha256'] or row.get('first_byte_mismatch') is not None:raise RuntimeError('Original GPU packing differs')
        for side in ('original','native'):
            witness=report['fixture_manifest'][row['name']+'-'+side+'.bin']
            if witness['bytes']!=row['bytes'] or witness['sha256']!=row[side+'_sha256']:raise RuntimeError('Packing raw bytes are unbound')
    expected_names={'rows-'+str(rows)+'-'+field+'.bin' for rows in (17,32) for field in ('act','tiled-words','scales','biases','normed')}
    if len(report['frozen_fields'])!=10 or {x['name'] for x in report['frozen_fields']}!=expected_names:raise RuntimeError('Unchanged self-check input coverage differs')
    for row in report['frozen_fields']:
        old=frozen['fixture_manifest'][row['name']]
        if not row['exact'] or (row['bytes'],row['sha256'])!=(old['bytes'],old['sha256']):raise RuntimeError('Private RNG differs from frozen unchanged self-check')
    if report['fixture_manifest']['original-offsets.bin']['bytes']!=1024:raise RuntimeError('Original counter witness size differs')

def verify(root):
    d=root/'docs/benchmarks/2026-10-04/dgx-hc-check-rng'
    load=lambda name:json.loads((d/name).read_text())
    bindings=load('receipt-bindings.json')
    if bindings['exit_code']:raise RuntimeError('Private RNG receipt bindings failed')
    for name,h in bindings['files_sha256'].items():
        if sha(d/name)!=h:raise RuntimeError('Private RNG receipt changed: '+name)
    source=load('source.json');gate=load('qualification.json');report=load('primitive.json')
    names={'include/lie/cuda_hc_check_rng.h','src/cuda_hc_check_rng_contract.c','kernels/cuda/hc_check_rng.cu',
           'tests/test_hc_check_rng_contract.c','tests/cuda_hc_check_rng_equal_input.c',
           'tools/tensorfold-v061/probe-hc-check-rng.py','tools/tensorfold-v061/run-hc-check-rng.py'}
    if set(source['manifest'])!=names or not gate['capsule'].endswith('/'+source['capsule']) or gate['source_files_verified'].get(gate['capsule'])!=7:raise RuntimeError('Native private RNG source scope differs')
    for name,h in source['manifest'].items():
        if sha(root/name)!=h:raise RuntimeError('Qualified private RNG source changed: '+name)
    order=['build','cpu-contract-ordinary','cpu-contract-asan','original-private-rng','equal-input-ordinary','equal-input-asan',*['equal-input-'+x for x in ('memcheck','initcheck','racecheck','synccheck')]]
    if gate['exit_code'] or [x['name'] for x in gate['arms']]!=order or any(x['exit_code'] for x in gate['arms']) or gate['production_files_changed'] or gate['production_model_selection'] or not gate['gpu_free'] or not gate['sources_and_artifacts_preserved']:raise RuntimeError('Private RNG qualification/production boundary differs')
    preceding=json.loads((root/'docs/benchmarks/2026-10-04/dgx-hc-tiled-loader/qualification.json').read_text())
    if gate['qualified_artifacts_sha256']!=preceding['artifacts_sha256'] or gate['compiled_source_manifest_sha256']!=preceding['compiled_source_manifest_sha256']:raise RuntimeError('RNG qualification changed production')
    if gate['candidate_artifacts_sha256']['libhc-check-rng.so']!=report['library_sha256'] or gate['fixture_report_sha256']!=sha(d/'primitive.json'):raise RuntimeError('Actual RNG binary/witness binding differs')
    frozen=json.loads((root/'docs/benchmarks/2026-10-04/dgx-prefill-upmix/primitive.json').read_text());validate_fields(report,frozen)
    failed=load('initial-failure.json');old=load('initial-primitive.json')
    if failed['exit_code']!=125 or [x['exit_code'] for x in failed['arms']]!=[0,0,0,125] or old['all_fields_exact'] or old['exit_code']!=125:raise RuntimeError('Initial FMA failure was not preserved')
    if len(old['cases'])!=64 or any(a['original_sha256']!=b['original_sha256'] for a,b in zip(old['cases'],report['cases'])):raise RuntimeError('Unchanged FMA control differs')
    commands=[json.loads(line)['argv'] for line in (d/'build.log').read_text().splitlines() if line.startswith('{') and '"argv"' in line]
    numerical=[v for v in commands if v[0]=='nvcc' and '-c' in v]
    if len(numerical)!=1 or '--fmad=true' not in numerical[0] or '--fmad=false' in numerical[0]:raise RuntimeError('Original RNG FMA compile policy differs')
    build=load('build-definition.json');actual=sha(root/'CMakeLists.txt')
    if actual!=build['current_sha256'] or hashlib.sha256(preceding_cmake((root/'CMakeLists.txt').read_text()).encode()).hexdigest()!=build['preceding_sha256']:raise RuntimeError('Exact private RNG build reconstruction differs')
    compiled=json.loads((root/'docs/benchmarks/2026-10-04/dgx-hc-tiled-loader/compiled-source.json').read_text())
    if build['preceding_sha256']!=compiled['CMakeLists.txt']:raise RuntimeError('Preceding qualified build differs')
    inspected=load('installed-package.json')
    if sha(root/'third_party/PyTorch-HC-RNG-LICENSE')!=inspected['licenses']['licenses/LICENSE']['sha256']:raise RuntimeError('Installed RNG BSD license differs')
    if inspected['files']['include/ATen/native/cuda/DistributionTemplates.h']['sha256']!='d554022b6e8b61880ca02c7b572d86ef266a649ca044c661384b89bc59bc9c78':raise RuntimeError('Installed RNG launch source differs')
    for filename in ('collection.json','postflight.json','download.json','members.json'):
        if load(filename)['exit_code']:raise RuntimeError('Private RNG archival verification failed')
    collection,post,download,members=[load(x) for x in ('collection.json','postflight.json','download.json','members.json')]
    if len({x['archive_sha256'] for x in (collection,post,download,members)})!=1 or collection['files_verified']!=members['members_verified'] or post['owned_identities_absent']!=collection['owned_identities_absent']+1 or post['qualified_artifacts_sha256']!=gate['qualified_artifacts_sha256']:raise RuntimeError('Archive scope/retirement differs')
    if collection['files'][inspected['archive_inspection_log_name']]!=inspected['inspection_log_sha256']:raise RuntimeError('Installed RNG source inspection is unbound')
    ctest=load('ctest.json')
    if len(ctest)!=6 or any(x['exit_code'] for x in ctest) or any('100% tests passed out of 4' not in (d/name).read_text() for name in ('ctest-ordinary.log','ctest-asan.log')):raise RuntimeError('Focused CTest closure differs')
    for row in report['cases']+report['packing']:
        for side in ('original','native'):
            name='native-hc-check-rng-r2/original-fixtures/'+row['name']+'-'+side+'.bin'
            if collection['files'][name]!=row[side+'_sha256']:raise RuntimeError('Actual archived RNG field differs')
    return {'source_files_verified':7,'rng_fields_exact':64,'counter_transitions_exact':64,'packing_fields_exact':6,
            'frozen_original_fields_exact':10,'production_model_selection':False,'performance_measured':False,
            'archive_members_verified':members['members_verified'],'receipt_sha256':{str((d/name).relative_to(root)):sha(d/name) for name in bindings['files_sha256']}}
