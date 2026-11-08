# SPDX-License-Identifier: MIT
"""Execute the exact new CMake projection in memory, without target writes."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
old = H.parent / 'r874-q8-weight-hint-normal-build'
raw = (old / 'masked-build-plan.json').read_bytes()
plan, want = json.loads(raw), hashlib.sha256(raw).hexdigest()
p = {k: plan[k] for k in ('label', 'boot_id', 'registry_path')}
p['helper'] = (R / 'tests/qwen_mtp_view_reference.cmake').read_text()
p['manifest'] = (R / 'tests/qwen_mtp_view_reference_edits.json').read_text()
prior = ast.parse((H / 'read-reference.py').read_bytes())
sources = [n.value for n in ast.walk(prior) if isinstance(n, ast.Constant) and
           isinstance(n.value, str) and n.value.startswith('import hashlib,json,os,signal,subprocess,time\n')]
assert len(sources) == 1
source = sources[0]
start, end = source.index('suffix=r"""'), source.index('script=prefix+suffix.encode()')
replacement = '''jsonfd=os.memfd_create('owned-reference-JSON',0)
os.write(jsonfd,p['manifest'].encode());os.lseek(jsonfd,0,os.SEEK_SET)
needle='"${REPOSITORY}/tests/qwen_mtp_view_reference_edits.json"'
assert p['helper'].count(needle)==1
helper=p['helper'].replace(needle,'"/proc/self/fd/'+str(jsonfd)+'"')
suffix=helper+r"""
string(SHA256 code_sha "${code}")
string(SHA256 reference_sha "${restored}")
lie_test_retained_mtp_view_reference(historical_reference "${restored}")
string(SHA256 historic_sha "${historical_reference}")
if(NOT historic_sha STREQUAL "61c3606d9920b7af46729289b73f22898f57bfcbda8ecf211c203c7e0037dbd7")
  message(FATAL_ERROR "Historical R654 source drift remains")
endif()
message(STATUS "LIE_REFERENCE_CODE_SHA=${code_sha}")
message(STATUS "LIE_REFERENCE_BEFORE_SHA=${reference_sha}")
message(STATUS "LIE_REFERENCE_FIXED_SHA=${historic_sha}")
"""
'''
source = source[:start] + replacement + source[end:]
assert source.count('pass_fds=(fd,)') == source.count('os.close(fd)') == 1
source = source.replace('pass_fds=(fd,)', 'pass_fds=(fd,jsonfd)')
source = source.replace('os.close(fd)', 'os.close(fd);os.close(jsonfd)')
source = source.replace('PARAMETERS', repr(p)).replace('WANT', repr(want))
argv = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
        '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
        'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
result = subprocess.run(argv, input=source.encode(), capture_output=True, timeout=210)
record = dict(actual_exit_code=result.returncode,
    local_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    helper_sha256=hashlib.sha256(p['helper'].encode()).hexdigest(),
    manifest_sha256=hashlib.sha256(p['manifest'].encode()).hexdigest(),
    helper_IO_only_rebased_to_anonymous_JSON_fd=True,
    remote_source_sha256=hashlib.sha256(source.encode()).hexdigest(), future_grant=False)
if result.stdout:
    try: record['observed'] = json.loads(result.stdout)
    except json.JSONDecodeError: record['stdout_sha256'] = hashlib.sha256(result.stdout).hexdigest()
if result.returncode: record['stderr'] = result.stderr.decode(errors='replace')
with (H / 'actual-fixed-reference-query.json').open('x') as output:
    json.dump(record, output, indent=2);output.write('\n')
print(json.dumps(record, indent=2))
raise SystemExit(result.returncode)
