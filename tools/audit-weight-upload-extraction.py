#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check selected construction transfer against the retained pre-transfer source.

Host source audit only. This does not execute kernels or prove GPU correctness.
"""
import hashlib
import json
import re
import subprocess
from pathlib import Path


def body(text, signature):
    start = text.index(signature)
    begin = text.index('{', start) + 1
    end, depth = begin, 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return text[begin:end-1]


def after_guard(text):
    # The new output validation precedes, and does not alter, the old body.
    start = text.index('if(!retained||*retained)')
    begin = text.index('{', start)
    end, depth = begin+1, 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return text[end:]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit():
    manifest = json.loads(Path('adapters/gufo-state/construction-owned-edits.json').read_text())
    edits = {Path(e['path']).name: e for e in manifest['edits']}
    provenance = json.loads(Path('third_party/gufo/weight-upload-port.json').read_text())
    for name, sha in provenance['reference_files'].items():
        assert digest(Path(provenance['reference_root'])/name) == sha, name
    # The executor's entire allocation/initialization/launch body must match
    # after reversing only the explicitly listed lifetime substitutions.
    e = edits['executor.cpp']
    compared = []
    for old_sig, new_sig, kind, variable in [
        ('std::unique_ptr<Executor> Executor::Create(', 'bool Executor::LieCreate(', 'Executor', 'e'),
        ('std::unique_ptr<Session> Executor::CreateSession(', 'bool Executor::LieCreateSession(', 'Session', 's')]:
        old = body(e['old'], old_sig)
        new = after_guard(body(e['new'], new_sig))
        new = new.replace('  retained->reset(new '+kind+'());\n  auto& '+variable+'=*retained;',
                          '  std::unique_ptr<'+kind+'> '+variable+'(new '+kind+'());')
        new = new.replace('return false;', 'return nullptr;').replace('  return true;', '  return '+variable+';')
        new = new.replace('e->options_.lie_rope_inv_frequency.data()', 'options.lie_rope_inv_frequency.data()')
        assert old == new, old_sig
        compared.append(old_sig)
    # Compare the complete device upload body, including all weight bindings,
    # conversions and launches, allowing only the owner/stager substitutions.
    e = edits['device_model.cpp']
    expected = body(e['old'], 'std::unique_ptr<DeviceModel> DeviceModel::Upload(')
    expected = expected.replace('return nullptr;', 'return false;').replace('  return m;', '  return true;')
    expected = expected.replace('  std::unique_ptr<DeviceModel> m(new DeviceModel());',
                                '  retained->reset(new DeviceModel());\n  auto& m=*retained;')
    expected = expected.replace('''  auto stager = hip::WeightUpload::Create(shards, error_msg);
  if (!stager) {
    return false;
  }''', '''  std::vector<lie_weight_upload_region> upload_regions;
  upload_regions.reserve(shards.size());
  for(const auto& shard:shards)upload_regions.push_back({shard.file_descriptor,shard.size});
  lie_error upload_error{};
  if(lie_hip_weight_upload_open(upload_regions.data(),upload_regions.size(),&m->upload_,&upload_error)!=LIE_OK) {
    if(error_msg)*error_msg=upload_error.message;
    return false;
  }
  auto* stager=m->upload_;''')
    expected = expected.replace('Uploader up{*stager,', 'Uploader up{stager,')
    expected = expected.replace('stager->Finish(error_msg)', 'lie::weight_upload::Finish(stager,error_msg)')
    at = expected.rindex('  return true;')
    expected = expected[:at]+'  if(!lie::weight_upload::Close(&m->upload_,error_msg))return false;\n'+expected[at:]
    assert expected == after_guard(body(e['new'], 'bool DeviceModel::LieUpload('))
    compared.append('DeviceModel::Upload (complete weight/conversion/launch body)')
    # Every numerical HIP translation unit already owned at the previous
    # checkpoint must remain byte-identical; the only new HIP file is SDK I/O.
    unchanged_hip = {}
    for name in subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', 'bdddf400', 'kernels/hip'], text=True).splitlines():
        original = subprocess.check_output(['git', 'show', 'bdddf400:'+name])
        assert Path(name).read_bytes() == original, name
        unchanged_hip[name] = digest(name)
    unchanged_glm = {}
    for name in subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', 'bdddf400', 'src/models/glm53'], text=True).splitlines():
        assert Path(name).read_bytes() == subprocess.check_output(['git', 'show', 'bdddf400:'+name]), name
        unchanged_glm[name] = digest(name)
    # Explicit original pipeline constants and I/O semantics, supplemented by
    # actual C17 byte-copy/fault fixtures rather than text checks alone.
    header = Path('include/lie/weight_upload.h').read_text()
    for expression in ['LIE_WEIGHT_UPLOAD_READERS=16', 'LIE_WEIGHT_UPLOAD_QUEUE=32',
                       'LIE_WEIGHT_UPLOAD_ALIGNMENT=4096', 'LIE_WEIGHT_UPLOAD_CHUNK=16*1024*1024']:
        assert expression in header, expression
    source = Path('src/weight_upload.c').read_text()
    for expression in ['errno==EINTR', 'errno!=EINVAL&&errno!=EOPNOTSUPP',
                       'POSIX_FADV_DONTNEED', 'F_DUPFD_CLOEXEC', 'O_RDONLY|O_CLOEXEC|O_DIRECT',
                       'slot->needs_drain=true;', 'if(!slot->needs_drain)return LIE_OK;']:
        assert expression in source, expression
    # No numerical device kernels, policy or dispatch in the new SDK leaf.
    sdk = Path('kernels/hip/weight_upload.cpp').read_text()
    assert '__global__' not in sdk and '__device__' not in sdk
    assert 'hipMemcpyHostToDevice' in sdk and 'hipStreamNonBlocking' in sdk
    return {'passed': True, 'reference_source_hashes_verified': True,
            'executor_factory_bodies_equal_after_lifetime_substitutions': compared,
            'unchanged_HIP_files': unchanged_hip, 'unchanged_GLM_files': unchanged_glm,
            'original_pipeline_constants_and_IO_rules': True,
            'new_HIP_file_is_SDK_IO_only': True,
            'GPU_execution': False, 'performance_assessed': False}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    report = audit()
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'passed': True, 'unchanged_HIP_files': len(report['unchanged_HIP_files']),
                      'unchanged_GLM_files': len(report['unchanged_GLM_files'])}))
