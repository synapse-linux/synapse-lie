# SPDX-License-Identifier: MIT
"""Qualify native task comparisons without rewriting rewards or task results.

Only collected, hash-bound files are read. Private stdout, test names and traces
never become report fields. Missing verifier detail remains unclassified.
"""
import collections
import hashlib
import json
from pathlib import Path
import re


UV_INSTALLER = 'https://astral.sh/uv/0.9.5/install.sh'
UV_ARCHIVE = 'https://github.com/astral-sh/uv/releases/download/0.9.5/uv-x86_64-unknown-linux-gnu.tar.gz'
MAX_BYTES = 32 * 1024**2


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def bootstrap_observation(stdout, script, ctrf_present):
    assert type(stdout) is type(script) is str and type(ctrf_present) is bool
    assert len(stdout.encode()) <= MAX_BYTES and len(script.encode()) <= MAX_BYTES
    official_setup = (UV_INSTALLER in script and re.search(r'^uvx[ \t]*\\?[ \t]*$', script, re.M) is not None
                      and 'pytest --ctrf /logs/verifier/ctrf.json' in script)
    curl_503 = re.search(r'^curl: \(22\) The requested URL returned error: 503[ \t]*$', stdout, re.M) is not None
    missing_env = re.search(r'\.local/bin/env: No such file or directory', stdout) is not None
    missing_uvx = re.search(r'uvx: command not found', stdout) is not None
    failed_download = UV_ARCHIVE in stdout and re.search(r'failed to download', stdout, re.I) is not None
    # A 503 line followed by "failed to download" is not a pytest summary.
    pytest_started = re.search(r'^=+ test session starts =+\s*$', stdout, re.M) is not None
    failed = bool(official_setup and curl_503 and failed_download and missing_env
                  and missing_uvx and not pytest_started and not ctrf_present)
    return dict(official_uv_setup=bool(official_setup), curl_HTTP_503_observed=curl_503,
                public_archive_download_failed=bool(failed_download), installed_uv_environment_missing=missing_env,
                uvx_command_not_found=missing_uvx, pytest_session_header_observed=pytest_started,
                CTRF_present=ctrf_present, verifier_bootstrap_failure_observed=failed)


def ctrf_summary(document):
    result = document['results']
    tests, summary = result['tests'], result['summary']
    assert type(tests) is list and len(tests) <= 100000
    counts = collections.Counter(test['status'] for test in tests)
    keys = ('passed', 'failed', 'skipped', 'pending', 'other')
    assert set(counts) <= set(keys)
    assert type(summary['tests']) is int and summary['tests'] == len(tests)
    for key in keys:
        assert type(summary[key]) is int and summary[key] >= 0 and summary[key] == counts[key]
    return {key: summary[key] for key in ('tests', *keys)}


def classify(passed, exception_type, observed, summary):
    assert type(passed) is bool
    failure = observed['verifier_bootstrap_failure_observed']
    assert type(failure) is bool
    if passed:
        assert exception_type is None and not failure
        return dict(classification='NATIVE_PASS', comparison_eligible=True,
                    infrastructure_failure_observed=False)
    if exception_type is not None:
        assert type(exception_type) is str
        # An agent timeout/service exception remains an original task failure,
        # independently of any later verifier bootstrap problem.
        return dict(classification='NATIVE_AGENT_OR_SERVICE_EXCEPTION', comparison_eligible=True,
                    infrastructure_failure_observed=failure)
    if failure:
        return dict(classification='VERIFIER_BOOTSTRAP_HTTP_503', comparison_eligible=False,
                    infrastructure_failure_observed=True)
    if summary is not None and summary['tests'] > 0:
        return dict(classification='NATIVE_VERIFIER_REPORT', comparison_eligible=True,
                    infrastructure_failure_observed=False)
    return dict(classification='VERIFIER_DETAILS_UNAVAILABLE', comparison_eligible=None,
                infrastructure_failure_observed=None)


def annotate(directory, rows, strong_by_window):
    """Annotate rows after their existing complete-retirement reader succeeds."""
    directory = Path(directory)
    records, cached = [], {}
    for row in rows:
        label = row['window']
        assert label in strong_by_window and Path(label).name == label and label not in ('.', '..')
        if label not in cached:
            folder = directory if directory.name == label else directory.parent / label
            root = folder / label
            strong_path = root / 'strong-closure.json'
            assert strong_path.is_file() and not strong_path.is_symlink() and strong_path.stat().st_size <= MAX_BYTES
            raw = strong_path.read_bytes()
            assert sha(raw) == strong_by_window[label]
            strong = json.loads(raw)
            assert strong['label'] == label
            cached[label] = root, strong['artifact_hashes']
        root, inventory = cached[label]
        inputs = {}

        def bound(name, optional=False):
            relative = Path(name)
            assert not relative.is_absolute() and '..' not in relative.parts
            path = root / relative
            assert path.resolve().is_relative_to(root.resolve()) and not path.is_symlink()
            if not path.exists():
                assert optional and name not in inventory
                return None
            assert path.is_file() and path.stat().st_size <= MAX_BYTES
            raw = path.read_bytes()
            assert name in inventory and sha(raw) == inventory[name], name
            inputs[name] = inventory[name]
            return raw

        plan = json.loads(bound('plan.json'))
        assert plan['label'] == label
        jobs = [j for j in plan['evaluation']['jobs'] if j['task'] == row['task']]
        assert len(jobs) == 1
        job = jobs[0]
        assert Path(job['job_name']).name == job['job_name'] and job['job_name'] not in ('.', '..')
        paths = list((root/'q2/benchmark/jobs'/job['job_name']).glob('*__*/result.json'))
        assert len(paths) == 1
        raw = bound(str(paths[0].relative_to(root)))
        assert sha(raw) == row['native_receipt_sha256']
        native = json.loads(raw)
        assert native.get('finished_at') and native['task_name'] in (row['task'], 'terminal-bench/'+row['task'])
        reward = (native.get('verifier_result') or {}).get('rewards') or {}
        error = native.get('exception_info')
        kind = error.get('exception_type') if error else None
        assert row['exception_type'] == kind and row['reward'] == reward.get('reward')
        assert row['passed'] is (reward.get('reward') == 1 and error is None)
        trial = paths[0].parent
        ctrf_raw = bound(str((trial/'verifier/ctrf.json').relative_to(root)), optional=True)
        stdout_raw = bound(str((trial/'verifier/test-stdout.txt').relative_to(root)), optional=True)
        script_name = 'tasks/'+row['task']+'/tests/test.sh'
        script_raw = bound('q2/benchmark/'+script_name, optional=True)
        if script_raw is not None:
            assert sha(script_raw) == plan['benchmark_source_manifest']['files'][script_name]
        summary = ctrf_summary(json.loads(ctrf_raw)) if ctrf_raw is not None else None
        observed = bootstrap_observation((stdout_raw or b'').decode(errors='replace'),
                                         (script_raw or b'').decode(), ctrf_raw is not None)
        result = classify(row['passed'], row['exception_type'], observed, summary)
        record = dict(task=row['task'], window=label, native_receipt_sha256=row['native_receipt_sha256'],
                      **result, bootstrap_observation=observed, native_CTRF_summary=summary,
                      input_sha256=inputs, raw_private_text_exported=False)
        row['verifier_evidence'] = result['classification']
        row['verifier_comparison_eligible'] = result['comparison_eligible']
        row['verifier_infrastructure_failure_observed'] = result['infrastructure_failure_observed']
        row['verifier_evidence_sha256'] = sha(json.dumps(record, sort_keys=True, separators=(',', ':')).encode())
        records.append(record)
    return records
