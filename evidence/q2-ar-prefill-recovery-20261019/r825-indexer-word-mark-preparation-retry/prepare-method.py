# SPDX-License-Identifier: MIT
"""Correct only the local metadata dependency; preserve R824's failed exit."""
from pathlib import Path
import ast
import hashlib
import json

H = Path(__file__).resolve().parent
OLD = H.parent/'r824-indexer-word-mark-preparation'
assert not (H/'prepare.py').exists()
t = (OLD/'prepare.py').read_text()
t = t.replace('build/q2-indexer-word-mark-r824', 'build/q2-indexer-word-mark-r825')
a = '''    notes = run('native-metadata', ['llvm-readelf', '--notes', image])
    import yaml
    body = notes[notes.index('amdhsa.kernels:'):]
    document = yaml.safe_load(body[:body.index('\\n...')])
    assert document['amdhsa.target'] == 'amdgcn-amd-amdhsa--gfx1151'
    row, = [q for q in document['amdhsa.kernels'] if 'SelectMarkKernel' in q['.name']]'''
b = '''    prior = E/'r824-indexer-word-mark-preparation'
    records = read(prior/'commands.json')
    assert records == [dict(label='native-metadata', argv=['llvm-readelf','--notes',str(image)], actual_exit_code=0)]
    assert read(prior/'preparation-thermal/result.json')['child_exit_code'] == 1
    notes_file = prior/'native-metadata.stdout'
    notes = notes_file.read_text()
    metadata_reader = load(R/'tools/qualification/amdgpu_metadata.py', 'shared_llvm_note_reader')
    symbol = '_ZN3lie8qwen_hip9attention16SelectMarkKernelEPjPKfPKjjjjjj'
    parsed = metadata_reader.read_kernel_notes(notes, symbol)
    row = parsed['fields']
    note_refusals = []
    mutants = [notes.replace('gfx1151', 'gfx1100'), notes.replace(symbol, symbol+'wrong'),
               notes.replace('amdhsa.kernels:', 'missing:'),
               notes.replace('    .vgpr_count:     45', '    .vgpr_count:     true'),
               notes + '\\namdhsa.kernels:\\n',
               notes.replace('    .private_segment_fixed_size: 0', '    .private_segment_fixed_size: 0\\n    .private_segment_fixed_size: 0')]
    for i, text in enumerate(mutants):
        assert text != notes
        try: metadata_reader.read_kernel_notes(text, symbol)
        except ValueError: note_refusals.append(i)
        else: raise AssertionError('Accepted malformed native metadata')
    (H/'retained-metadata.json').write_text(json.dumps(dict(passed=True,
        prior_actual_metadata_exit=0, original_preparation_failure_preserved=True,
        notes_sha256=sha(notes_file), source=str(notes_file.relative_to(R)),
        no_successful_tool_replay=True, metadata_negative_controls=note_refusals),indent=2)+'\\n')'''
assert t.count(a) == 1
t = t.replace(a, b)
t = t.replace("sources = [Path(__file__), composer_path, parent,", "sources = [Path(__file__), R/'tools/qualification/amdgpu_metadata.py', composer_path, parent,")
ast.parse(t)
(H/'prepare.py').write_text(t)
(H/'method.json').write_text(json.dumps(dict(passed=True,
    original_source_sha256=hashlib.sha256((OLD/'prepare.py').read_bytes()).hexdigest(),
    corrected_source_sha256=hashlib.sha256(t.encode()).hexdigest(),
    delta='Reuse successful native LLVM notes;replace optional YAML dependency with restricted shared note reader.',
    numerical_or_header_changes=False, original_failure_preserved=True, GPU_used=False),indent=2)+'\n')
print('Prepared R825 local metadata correction;no remote or GPU work.')
