# SPDX-License-Identifier: MIT
"""Prepare matched private host-loader link recipes; execute no build or GPU work."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
sys.path.insert(0,str(ROOT/'tools/qualification'))
import qwen_original_f32_stacks as control

BUILD_LABEL = 'lie-q8-weight-hint-normal-build-20261108-r886'
BASE = ROOT/'evidence/q2-ar-prefill-recovery-20261019/r886-q8-weight-hint-normal-build-retry'/BUILD_LABEL
STRONG = '25907168bb2ebb31abbe691db5aa77ee4965b9102cbf30d144b39ec525c6a536'
REMOTE = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/BUILD_LABEL/'workspace'
sha = lambda raw:hashlib.sha256(raw).hexdigest()
read = lambda path:json.loads(path.read_bytes())
assert sha((BASE/'strong-closure.json').read_bytes()) == STRONG
inventory = read(BASE/'strong-closure.json')['artifact_hashes']
inputs = {}
def retained(name):
    raw = (BASE/name).read_bytes()
    assert sha(raw) == inventory[name], name
    inputs[name] = sha(raw)
    return raw

database = json.loads(retained('workspace/build/runtime/compile_commands.json'))
executed = json.loads(retained('workspace/build/commands.json'))
contract = json.loads(retained('workspace/contract.json'))
old = retained('workspace/vendor-selected/src/models/qwen38_flash_next/kernels/rocm/device_model.cpp')
private_path = HOME/'controls/private-device-model.cpp'
private = private_path.read_bytes()
assert control.prepare(old) == private
header = retained('workspace/include/lie/qwen_hc_up_panel_model.h').decode()
assert ('#define LIE_QWEN_HC_UP_PANEL_MODEL_ENABLED \\\n'
        '    (LIE_QWEN_HC_UP_PANEL_MODEL_DEFAULT || LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC)') in header
rows = [r for r in database if Path(r['file']).name == 'device_model.cpp']
assert len(rows) == 1
row = rows[0]
argv = shlex.split(row['command'])
assert argv[0] == '/usr/bin/c++' and argv.count('-std=c++20') == 1
assert argv.count('-c') == argv.count('-o') == 1
assert argv.count('-O2') == 2 and '-g' in argv
assert '-DLIE_QWEN_HC_UP_PANEL_MODEL_DEFAULT=1' in argv
assert '-DLIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC=0' in argv
assert argv[argv.index('-c')+1] == row['file']
archive_name = 'workspace/build/model/libgufo_qwen38_flash_next.a'
archive = BASE/archive_name
retained(archive_name)
listing = subprocess.run(['/usr/bin/ar','t',str(archive)],capture_output=True,check=True).stdout.decode().splitlines()
assert listing.count('device_model.cpp.o') == 1
member = subprocess.run(['/usr/bin/ar','p',str(archive),'device_model.cpp.o'],capture_output=True,check=True).stdout
assert 0 < len(member) < 16*1024**2
with tempfile.TemporaryDirectory(prefix='lie-f32-loader-',dir='/tmp') as folder:
    object_path = Path(folder)/'device_model.cpp.o'
    object_path.write_bytes(member)
    sections = subprocess.run(['/usr/bin/readelf','-SW',str(object_path)],capture_output=True,check=True,text=True).stdout
    assert '.hip_fatbin' not in sections and '.hipFatBinSegment' not in sections
    symbols = subprocess.run(['/usr/bin/nm','-C',str(object_path)],capture_output=True,check=True,text=True).stdout
    required = ['DeviceModel::LiePrepareHcUpPanels(', 'DeviceModel::LieCloseHcUpPanels(']
    assert all(any(' T ' in line and name in line for line in symbols.splitlines()) for name in required)
    dwarf = subprocess.run(['/usr/bin/readelf','--debug-dump=info',str(object_path)],capture_output=True,check=True,text=True).stdout
    producers = [line.split('DW_AT_producer',1)[1].strip() for line in dwarf.splitlines() if 'DW_AT_producer' in line]
assert len(producers) == 1 and 'GNU C++20 16.2.1' in producers[0] and '-O2 -O2' in producers[0]
links = [r for r in executed if r['name'] in ('link-normal-bench','link-normal-server','link-normal-captured')]
assert len(links) == 3 and all(r['actual_exit_code'] == 0 for r in links)
archive_remote = str(REMOTE/'build/model/libgufo_qwen38_flash_next.a')
arms = {}
for arm in ('parent','original-f32'):
    output = '<BUILD_ROOT>/'+arm
    compiled = list(argv)
    source = row['file'] if arm == 'parent' else '<BUILD_ROOT>/original-f32-device-model.cpp'
    compiled[compiled.index('-c')+1] = source
    compiled[compiled.index('-o')+1] = output+'/device_model.cpp.o'
    compiled += ['-MMD','-MF',output+'/device-model.d']
    # The added dependency writer does not change optimizer/format defines.
    restore = list(compiled[:-3]);restore[restore.index('-c')+1] = row['file']
    restore[restore.index('-o')+1] = argv[argv.index('-o')+1]
    assert restore == argv
    private_archive = output+'/libgufo_qwen38_flash_next.a'
    relocated = []
    for link in links:
        args = list(link['argv']);assert args.count(archive_remote) == 1
        assert args.count('-o') == 1
        args[args.index(archive_remote)] = private_archive
        binary = Path(args[args.index('-o')+1]).name
        args[args.index('-o')+1] = output+'/'+binary
        for index,value in enumerate(args):
            for prefix in ('-Wl,--dependency-file=','-Wl,-Map='):
                if value.startswith(prefix):args[index] = prefix+output+'/'+Path(value[len(prefix):]).name
        relocated.append(dict(name=link['name'],argv=args,cwd=link['cwd'],actual_exit_code=None))
    arms[arm] = dict(source_sha256=sha(old if arm == 'parent' else private),
        compile=dict(argv=compiled,cwd=row['directory'],actual_exit_code=None),
        copy_archive=dict(read_only_source=archive_remote,new_destination=private_archive,source_sha256=inputs[archive_name]),
        replace_one_member_argv=['/usr/bin/ar','r',private_archive,output+'/device_model.cpp.o'],
        link=relocated,executed=False)
assert arms['parent']['source_sha256'] == control.PARENT_SHA256
archive_inputs = {}
for role in ('liblie_gufo.a','libgufo_core.a','liblie_qwen_matrix.a'):
    relative = 'workspace/build/model/'+role
    retained(relative)
    archive_inputs[str(REMOTE/'build/model'/role)] = inputs[relative]
record = dict(schema='lie.original-F32-matched-build-recipes.v1',
    at=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='LOCAL_PREPARATION_NOT_ADMITTED',
    source_program_sha256=sha(Path(__file__).read_bytes()),parent_build_label=BUILD_LABEL,
    parent_strong_sha256=STRONG,actual_retained_input_sha256=inputs,
    generator_source_sha256=sha(Path(control.__file__).read_bytes()),
    loader_recipe_kind='Retained generated CMake row; not proof of the originally executed loader argv',
    original_object_producer=producers[0],original_object_sha256=sha(member),original_object_bytes=len(member),
    original_loader_object_has_HIP_image=False,original_HC_methods_present=required,
    HC_layout_macro=dict(derived_by_header=True,MODEL_DEFAULT=1,MODEL_DIAGNOSTIC=0,MODEL_ENABLED=True),
    optimizer_and_defines_identical_between_arms=True,only_added_compile_flags=['-MMD','-MF','<dependency-path>'],
    actual_parent_archive_member_order=listing,matched_arms=arms,
    retained_link_input_lookup=contract['retained_link_inputs'],
    retained_R886_archive_input_sha256=archive_inputs,
    link_input_lookup_is_not_a_request_to_rebuild_or_require_unreached_older_inputs=True,
    mandatory_later_postconditions=['Fresh actual post-thinking predecessor and live masked-build admission',
      'Read-only retained input/toolchain hashes before any build',
      'Bound full actual generated object dependencies',
      'Both loader objects remain host-only and preserve required DeviceModel symbols',
      'Exactly one archive member replaced; every other member byte-identical',
      'All three clients link from the same per-arm archive; masked build-info succeeds',
      'All39 R886 numerical images preserved in each actual linked client',
      'Actual original-value GPU arrays/FP64/graphs/runtime types/loaded images and memory qualification',
      'Fixed-input PP2048/TG128 AR/MTP and original-task quality separately'],
    normal_default_changed=False,current_server_or_controller_changed=False,
    remote_stage=False,build_executed=False,GPU_used=False,model_payload_read=False,
    numerical_or_quality_or_performance_qualified=False,future_grant=False)
with (HOME/'original-f32-build-recipes-complete.json').open('x') as target:
    json.dump(record,target,indent=2);target.write('\n')
print(json.dumps(dict(prepared_matched_arms=2,clients_per_arm=3,changed_archive_members_each=1,
    loader_host_only=True,HC_layout_enabled=True,build_executed=False,GPU_used=False)))
