# SPDX-License-Identifier: MIT
"""Read-only current target gates; no model payload, stage or GPU work."""
import json
import subprocess
from pathlib import Path

H = Path(__file__).resolve().parent
p = json.loads((H / 'readonly-plan.json').read_bytes())
source = (H / 'window-runner.py').read_text().split("if __name__ == '__main__':")[0]
inventory = (H / 'hc-inventory.py').read_text().split("if __name__=='__main__':")[0]
code = source + '\nsignal.alarm(30)\np=' + repr(p) + '\n'
code += "ns={'__name__':'frozen_HC_metadata'};exec(" + repr(inventory) + ",ns)\n"
code += """raw=Path(p['registry_path']).read_bytes();tail=json.loads(raw.splitlines()[-1]);receipt=Path(tail['receipt'])
p['previous_registry_sha256']=digest(raw);p['previous_registry_event']=tail
precheck(p)
cpu=[int(t.read_text())for d in Path('/sys/class/hwmon').glob('hwmon*')if(d/'name').exists()and(d/'name').read_text().strip()=='k10temp'for t in d.glob('temp*_input')]
print(json.dumps(dict(boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),registry_sha256=digest(raw),tail=tail,
strong_sha256=sha_file(receipt.parent/'strong-closure.json'),release_sha256=sha_file(receipt),kfd=kfd(),model_stat=stat(p['model_path']),
memory_available_kib=next(int(x.split()[1])for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')),
disk_free_bytes=shutil.disk_usage(receipt.parent).free,CPU_mC=cpu,profiler_sha256=sha_file(p['profiler_path']),
installed_files={x['path']:sha_file(x['path'])for x in p['installed_files']},storage=inspect(p),
hc_inventory=ns['inspect'](p['model_path'],p['model_assets']['qwen']['stat']))))
"""
run = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o',
                      'ConnectTimeout=15', '-o', 'StrictHostKeyChecking=yes',
                      'paperboy@192.168.5.157', 'python3 -B -'],
                     input=code, text=True, capture_output=True, timeout=45)
(H / 'readonly-lookup.json').write_text(json.dumps(dict(actual_exit_code=run.returncode,
    stdout=run.stdout, stderr=run.stderr), indent=2) + '\n')
assert run.returncode == 0, run.stderr
live = json.loads(run.stdout)
(H / 'readonly-live.json').write_text(json.dumps(live, indent=2) + '\n')
print(json.dumps(dict(readonly=True, GPU_work=False, boot_id=live['boot_id'],
    predecessor=live['tail']['label'], registry_sha256=live['registry_sha256'],
    kfd=live['kfd'], CPU_mC=live['CPU_mC'], memory_available_kib=live['memory_available_kib'],
    disk_free_bytes=live['disk_free_bytes'], original_hc_sources=live['hc_inventory']['actual_source_slots'])))
