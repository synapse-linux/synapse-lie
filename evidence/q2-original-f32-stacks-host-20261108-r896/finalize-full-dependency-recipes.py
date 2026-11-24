# SPDX-License-Identifier: MIT
"""Bind current dependency recipes to the already checked MD object; no build."""
import datetime
import hashlib
import json
from pathlib import Path

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_bytes())
proof_path = HOME / 'full-dependency-preparation-result.json'
proof = read(proof_path)
assert proof['passed'] and proof['local_C17_object_bytes_identical']
assert all(row['actual_exit_code'] == 0 for row in proof['commands'])
assert sha(HOME / 'prepare-full-dependency-recipes.py') == proof['source_program_sha256']
for name, pin in proof['input_sha256'].items():
    assert sha(ROOT / name) == pin
for name, pin in proof['output_sha256'].items():
    assert sha(HOME / name) == pin
for name, pin in proof['actual_local_dependency_sha256'].items():
    assert sha(Path(name)) == pin
obj = HOME / 'full-dependency-controls/MD.o'
assert sha(obj) == sha(HOME / 'full-dependency-controls/MMD.o') == proof['local_C17_object_sha256']

loader = read(HOME / 'original-f32-build-recipes-full-deps.json')
numerical = read(HOME / 'numerical-client-full-deps-preparation.json')
timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
loader['historical_geometry_source_program_sha256'] = loader['source_program_sha256']
loader['source_program_sha256'] = sha(Path(__file__))
loader['derived_from_preparation_sha256'] = sha(HOME / 'original-f32-build-recipes-full-deps.json')
loader['geometry_recipe_sha256'] = proof['input_sha256'][str((HOME / 'original-f32-build-recipes-complete.json').relative_to(ROOT))]
loader['finalized_at'] = timestamp
loader_path = HOME / 'original-f32-build-recipes-full-deps-current.json'
with loader_path.open('x') as file:
    json.dump(loader, file, indent=2)
    file.write('\n')

# The first derivation intentionally retained its base geometry fields. Make
# current build/client provenance explicit rather than describing the earlier
# unlinked object or the pre-MD recipe as the current inputs.
numerical['historical_geometry_recipe_sha256'] = numerical['source_recipe_sha256']
numerical['source_recipe_sha256'] = sha(loader_path)
numerical['source_program_sha256'] = sha(Path(__file__))
numerical['derived_from_preparation_sha256'] = sha(HOME / 'numerical-client-full-deps-preparation.json')
numerical['compiled_C17_object_sha256'] = sha(obj)
numerical['compiled_C17_object_relative_path'] = str(obj.relative_to(ROOT))
numerical['local_C17_client_object_recompiled'] = True
numerical['local_C17_client_compile_actual_exit_code'] = proof['commands'][1]['actual_exit_code']
numerical['GPU_numerical_sources_recompiled'] = False
numerical['finalized_at'] = timestamp
numerical_path = HOME / 'numerical-client-full-deps-current.json'
with numerical_path.open('x') as file:
    json.dump(numerical, file, indent=2)
    file.write('\n')

assert all('-MD' in arm['compile']['argv'] and '-MMD' not in arm['compile']['argv']
           for arm in loader['matched_arms'].values())
assert '-MD' in numerical['compile']['argv'] and '-MMD' not in numerical['compile']['argv']
result = dict(schema='lie.original-F32-current-full-dependency-delivery.v1', passed=True,
              prepared_at=timestamp, producer_sha256=sha(Path(__file__)),
              original_CPU_proof_sha256=sha(proof_path),
              current_recipe_sha256={p.name: sha(p) for p in (loader_path, numerical_path)},
              current_local_C17_object_sha256=sha(obj),
              previous_recipes_and_result_preserved=True,
              current_header_files_rehashed=len(proof['actual_local_dependency_sha256']),
              compiler_or_tests_rerun=False, actual_client_linked=False,
              actual_CPP_loader_compiled=False, actual_target_dependency_closure=False,
              original_model_or_GPU_or_stage_used=False,
              numerical_or_quality_or_performance_qualified=False, future_grant=False)
with (HOME / 'full-dependency-current-delivery.json').open('x') as file:
    json.dump(result, file, indent=2)
    file.write('\n')
print(json.dumps(result))
