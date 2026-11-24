# SPDX-License-Identifier: MIT
"""Frozen component-run gate: loaded images, real outputs, exits and timings."""
import importlib.util
import json
import math
from pathlib import Path
import re
import sys


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


HERE=Path(__file__).resolve().parent
io=load('lie_retained_qualification_io',HERE/'review-attention-mask-union-run.py')
SCHEMA='synapse-lie.attention-single-query-qualification.v1'
ARGV=['./lie-attention-query-group-qualify','--qualify','.']
STAGE={'lie-attention-query-group-qualify','expected-parent.hsaco','expected-candidate.hsaco',
       'review-attention-query-group.py','review-attention-query-group-run.py',
       'review-attention-mask-union-run.py','core-case.py',
       'mask-8192.bin','mask-32768.bin','mask-131072.bin','mask-262144.bin'}
ARCHIVE_BYTES=1086929404
IMAGE_HASHES={'parent':'ab5dbe1f5d59c0d24e2b541556f7c5924b2969f9f611762ca4d09d0148d3f528',
              'candidate':'d9c8c60f1adf7715e5a608e2972fced802b8a1d21131d1bc8cc071bacd2075fc'}
WAVE_SCHEMA='synapse-lie.attention-wave-staging-qualification.v1'
WAVE_ARGV=['./lie-attention-wave-staging-qualify','--qualify','.']
WAVE_STAGE=(STAGE-{'lie-attention-query-group-qualify'})|{'lie-attention-wave-staging-qualify'}
# This qualification is pinned to the complete R638 object, not a kernel-name
# match. A later compiled instance needs its own reviewed plan and code pin.
WAVE_IMAGE_HASHES={**IMAGE_HASHES,
    'candidate':'189d2d0b0da924d898e20fbd2f5eb8e817f94748c6c6ab965795b9befe2f4f51'}


def loaded_images(root,plan,*,wave_staging=False):
    hashes=WAVE_IMAGE_HASHES if wave_staging else IMAGE_HASHES
    pins=plan['loaded_images'];assert set(pins)==set(hashes)
    report=io.json_file(root,'loaded-codeobjects.json')
    assert set(report)=={'passed','memory_objects_observed','targets'} and report['passed'] is True
    io.integer(report['memory_objects_observed'],2,100000)
    assert type(report['targets'])is list and len(report['targets'])==2
    result={}
    for index,role in enumerate(('parent','candidate')):
        pin=pins[role];assert set(pin)=={'sha256','bytes'}
        assert pin['sha256']==hashes[role]
        io.integer(pin['bytes'],64,16*1024**2)
        expected=io.plain(root,'expected-'+role+'.hsaco',16*1024**2).read_bytes()
        assert expected[:4]==b'\x7fELF' and len(expected)==pin['bytes']
        assert io.digest(root/('expected-'+role+'.hsaco'))==pin['sha256']
        storage=io.plain(root,'loaded-'+role+'-storage.hsaco',64*1024**2)
        assert storage.read_bytes()==expected,'Complete loaded storage differs: '+role
        io.exact_record(report['targets'][index],dict(name=role,
            expected_prefix_bytes=len(expected),loaded_storage_bytes=len(expected)))
        result[role]=dict(sha256=pin['sha256'],complete_storage_bytes=len(expected),
                          full_storage_exact=True)
    return result


def check_envelope(root,expected,*,wave_staging=False):
    """Metadata gate only; it deliberately cannot qualify arrays or GPU work."""
    root=Path(root);assert isinstance(expected,str)and re.fullmatch('[0-9a-f]{64}',expected)
    path=io.plain(root,'plan.json',1024**2);assert io.digest(path)==expected,'Plan hash differs'
    plan=io.decode(path.read_bytes())
    schema,argv,stage=(WAVE_SCHEMA,WAVE_ARGV,WAVE_STAGE) if wave_staging else (SCHEMA,ARGV,STAGE)
    assert plan['schema']==schema and plan['cases']==['fixture'] and plan['fixture_argv']==argv
    pins=plan['staged_sha256'];assert type(pins)is dict and set(pins)==stage
    assert set(plan['staged_sizes'])==stage
    for name,want in pins.items():
        assert type(want)is str and re.fullmatch('[0-9a-f]{64}',want)
        p=io.plain(root,name,64*1024**2);assert io.digest(p)==want,name
        assert p.stat().st_size==plan['staged_sizes'][name],name
    io.exact_record(io.json_file(root,'fixture-exit.json'),
                    dict(actual_exit_code=0,timed_out=False,argv=argv))
    assert io.plain(root,'fixture.stderr.log',1024**2,minimum=0).read_bytes()==b''
    images=loaded_images(root,plan,wave_staging=wave_staging)
    numeric=load('lie_bound_attention_group_archive',root/'review-attention-query-group.py')
    assert plan['numeric_cases']==numeric.specs()
    assert plan['array_archive_bytes']==ARCHIVE_BYTES
    assert plan['numerical_contract']==dict(exactness_class='exact-to-parent' if wave_staging else 'tolerance',
        pair_abs=0 if wave_staging else .0005,pair_rel=0 if wave_staging else .0005,
        FP64_abs=.001,FP64_rel=.001,FP64_all_nontimed_rows=True,
        FP64_timed_rows='first-middle-last',no_model_quality_claim=True)
    log=io.plain(root,'fixture.stdout.jsonl',1024**2)
    raw=log.read_bytes();assert raw.endswith(b'\n')
    # Strict JSON types/constants/duplicate fields precede the independent log gate.
    events=[io.decode(line)for line in raw.splitlines()]
    assert len(events)==122
    report=numeric.check_log(log,wave_staging=wave_staging)
    return dict(plan=plan,images=images,log=report,numeric=numeric,events=events,
                actual_GPU_launch_proven=False,arrays_verified=False)


def check(root,expected,*,wave_staging=False):
    root=Path(root);envelope=check_envelope(root,expected,wave_staging=wave_staging)
    path=io.plain(root,'arrays.bin',ARCHIVE_BYTES)
    assert path.stat().st_size==ARCHIVE_BYTES,'Complete array archive size differs'
    arrays=envelope['numeric'].check_archive(path,exact_pair=wave_staging,
                                            candidate_queries=4 if wave_staging else 1)
    assert arrays['passed'] and arrays['complete_array_records']==23
    events=[e for e in envelope['events']if e['event']=='numeric']
    for actual,logged in zip(arrays['records'],events,strict=True):
        assert actual['index']==logged['index']
        for key in ('pair_max_abs','parent_FP64_max_abs','candidate_FP64_max_abs'):
            assert math.isclose(actual[key],logged[key],rel_tol=1e-7,abs_tol=1e-11),key
        # The archive contains the full C++ FP64 witness. Python independently
        # verifies every witness within1e-11 before this point. Publish the
        # original witness-relative maxima, rather than a different host BLAS's
        # last-bit variation; numerical gates above still use the independent
        # formula. This also makes unchanged cross-host replay deterministic.
        for key in ('parent_FP64_max_abs','candidate_FP64_max_abs'):
            actual[key]=logged[key]
    return dict(arrays,plan_sha256=expected,archive_sha256=io.digest(path),
        images=envelope['images'],log=envelope['log'],actual_GPU_launch_proven=True,
        full_loaded_storage_exact=True,cleanup_verified=True,model_inference=False,
        quality_assessed=False,production_default_changed=False,performance_assessed=False,
        model_performance_assessed=False,operator_performance_assessed=True,
        performance_scope='Synthetic complete operator latency; not model throughput')


if __name__=='__main__':
    assert len(sys.argv)==3 or (len(sys.argv)==4 and sys.argv[3]=='--wave-staging')
    root,expected=Path(sys.argv[1]),sys.argv[2]
    result=dict(passed=False,actual_GPU_launch_proven=False,model_inference=False,
        quality_assessed=False,performance_assessed=False,model_performance_assessed=False,
        operator_performance_assessed=False)
    try:result.update(check(root,expected,wave_staging=len(sys.argv)==4))
    except Exception as exc:result['error']=repr(exc)
    with(root/'independent-review.json').open('x')as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(passed=result['passed'],error=result.get('error'),
        actual_GPU_launch_proven=result['actual_GPU_launch_proven'],
        operator_performance_assessed=result['operator_performance_assessed'])))
    raise SystemExit(0 if result['passed'] else 1)
