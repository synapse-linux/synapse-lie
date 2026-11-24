# SPDX-License-Identifier: MIT
"""Byte-checked compiler invariants for the separate original HC-up chains."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import yaml


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def audit(workspace, destination):
    w, destination = Path(workspace), Path(destination)
    contract = json.loads((w / 'contract.json').read_bytes())
    sys.path.insert(0, str(w))
    from hip_codeobjects import extract_codeobjects
    from amdgpu_function_isa import count_function, function_extent, _INSTRUCTION
    images = extract_codeobjects(w / 'fixture', destination)
    native_sha = contract['native_image_sha256']
    assert len(images) == 2 and sum(sha(path) == native_sha for path in images) == 1
    candidate = next(path for path in images if sha(path) != native_sha)
    assert sha(candidate) != contract['prior_candidate_image_sha256']
    notes = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf', '--notes', str(candidate)], text=True)
    metadata = yaml.safe_load(notes[notes.index('amdhsa.kernels:'):].split('\n...')[0])
    kernels = {row['.name']: row for row in metadata['amdhsa.kernels']}
    assert set(kernels) == set(contract['candidate_symbols'])
    (destination / 'candidate-notes.txt').write_text(notes)
    functions = {}
    for kind, symbol in zip(('normal', 'witness'), contract['candidate_symbols'], strict=True):
        argv = ['/opt/rocm/llvm/bin/llvm-objdump', '--disassemble-symbols=' + symbol, str(candidate)]
        text = subprocess.check_output(argv, text=True)
        (destination / (kind + '-ISA.txt')).write_text(text)
        counted = count_function(candidate, symbol, text)
        matches = list(_INSTRUCTION.finditer(text))
        shuffles = [match for match in matches if match.group(1).startswith(('ds_bpermute', 'ds_swizzle', 'v_permlane'))]
        assert shuffles, 'No actual wave reduction found'
        prefix = text[:shuffles[0].start()]
        fma = len(re.findall(r'\bv_(?:dual_)?fma(?:c|_mix)?_f32(?:_e\d+)?\b', prefix))
        mul = len(re.findall(r'\bv_(?:dual_)?mul_f32(?:_e\d+)?\b', prefix))
        add = len(re.findall(r'\bv_(?:dual_)?add_f32(?:_e\d+)?\b', prefix))
        # Each of4streams must keep low(12FMA) and high(8FMA) separate:
        # two initial products,18 FMAs and one final rounded add per stream.
        assert (fma, mul, add) == (72, 8, 4), (kind, fma, mul, add)
        row = kernels[symbol]
        assert row['.wavefront_size'] == 32 and row['.kernarg_segment_size'] == 56
        assert len(row['.args']) == 7
        functions[kind] = dict(**counted, prefix_FMA=fma, prefix_multiply=mul,
                               prefix_separate_chain_adds=add, full_metadata=row,
                               actual_ISA_sha256=sha(destination / (kind + '-ISA.txt')))
    return dict(passed=True, GPU_used=False, native_image_sha256=native_sha,
                candidate_image_sha256=sha(candidate), candidate_image_bytes=candidate.stat().st_size,
                candidate_image_path=str(candidate.relative_to(w.parent)),
                functions=functions, original_chain_rounding_boundary_present=True,
                actual_GPU_numerics=False, actual_operator_timing=False)
