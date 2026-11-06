# SPDX-License-Identifier: MIT
"""Replay all collected synthetic outputs on CPU without a GPU/model request."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import subprocess

H = Path(__file__).resolve().parent


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    assert all(os.environ.get(key) == '-1' for key in
               ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    verified = json.loads((H / 'verification.json').read_bytes())
    assert verified['passed'] and verified['external_passed'] and verified['actual_GPU_qualification']
    plan = json.loads((H / 'window-plan.json').read_bytes())
    root = H / plan['label']
    strong = json.loads((root / 'strong-closure.json').read_bytes())
    assert sha(root / 'strong-closure.json') == verified['strong_sha256']
    for name, digest in strong['artifact_hashes'].items():
        assert sha(root / name) == digest, name
    spec = importlib.util.spec_from_file_location('full_Q8_saved_review', root / 'review.py')
    review = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(review)
    checker = root / 'fixture-checker'
    elf = subprocess.run(['readelf', '-d', str(checker)], capture_output=True, text=True, timeout=10)
    needed = re.findall(r'\(NEEDED\).*?\[(.*?)\]', elf.stdout)
    assert elf.returncode == 0 and set(needed) == {'libz.so.1', 'libm.so.6', 'libc.so.6'}
    # Safe collection strips execute bits. Temporarily restore only the pinned
    # CPU reader's original permission; preserve all collected file bytes/modes.
    before_mode = stat.S_IMODE(checker.stat().st_mode)
    try:
        checker.chmod(0o500)
        result = review.check(root, sha(H / 'window-plan.json'))
    finally:
        checker.chmod(before_mode)
    saved = json.loads((root / 'independent-review.json').read_bytes())
    assert result == saved, 'CPU replay differs from the frozen original review'
    assert result['full_output_pairs'] == 594 and result['numerical_reference_pairs'] == 90
    assert result['full_FP64_rows'] == 204408 and result['timing_rows'] == 168
    for name, digest in strong['artifact_hashes'].items():
        assert sha(root / name) == digest, name
    record = dict(passed=True, CPU_only=True, new_GPU_work=False, model_inference=False,
        identical_to_frozen_review=True, full_output_pairs=594, numerical_reference_pairs=90,
        full_FP64_rows=204408, timing_rows=168, archive_sha256=sha(root / 'numerical/arrays.bin.gz'),
        input_artifact_hashes_reverified=len(strong['artifact_hashes']),
        actual_CPU_reader_needed=needed, CPU_reader_mode_restored=True,
        independent_review_sha256=sha(root / 'independent-review.json'),
        source_sha256=sha(Path(__file__)), new_model_qualification=False, future_grant=False)
    with (H / 'local-full-array-replay.json').open('x') as stream:
        json.dump(record, stream, indent=2)
        stream.write('\n')
    print(json.dumps(record))


if __name__ == '__main__':
    main()
