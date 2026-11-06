# SPDX-License-Identifier: MIT
"""Fix a negative ISA fixture which removed padding, not function bytes."""
from pathlib import Path
import ast
import hashlib
import json

H = Path(__file__).resolve().parent
OLD = H.parent/'r825-indexer-word-mark-preparation-retry'
assert not (H/'prepare.py').exists()
t = (OLD/'prepare.py').read_text().replace('build/q2-indexer-word-mark-r825', 'build/q2-indexer-word-mark-r826')
before = "    assembly = run('native-mark-ISA', ['llvm-objdump', '-d', '--mcpu=gfx1151', '--disassemble-symbols='+symbol, image])"
after = """    ISA_prior = E/'r825-indexer-word-mark-preparation-retry'
    prior_commands = read(ISA_prior/'commands.json')
    assert prior_commands == [dict(label='native-mark-ISA', argv=['llvm-objdump','-d','--mcpu=gfx1151','--disassemble-symbols='+symbol,str(image)],actual_exit_code=0)]
    assembly_file = ISA_prior/'native-mark-ISA.stdout'
    assembly = assembly_file.read_text()
    (H/'retained-ISA.json').write_text(json.dumps(dict(passed=True,source=str(assembly_file.relative_to(R)),sha256=sha(assembly_file),prior_actual_exit_code=0,no_successful_tool_replay=True),indent=2)+'\\n')"""
assert t.count(before) == 1
t = t.replace(before, after)
before = "('truncated', symbol, assembly[:-1000])"
assert t.count(before) == 1
t = t.replace(before, "('truncated-actual-function', symbol, assembly[:assembly.index('s_endpgm')])")
before = "    ISA_refused = []\n"
after = """    # Removing only printed alignment is valid; removing a real return and
    # all following instruction bytes must fail complete ELF-extent coverage.
    padding_only = count_function(image, symbol, assembly[:-1000])
    assert padding_only['code_sha256'] == isa['code_sha256']
    assert padding_only['instruction_packets'] == isa['instruction_packets']
    ISA_refused = []
"""
assert t.count(before) == 1
t = t.replace(before, after)
ast.parse(t)
(H/'prepare.py').write_text(t)
(H/'method.json').write_text(json.dumps(dict(passed=True,
    previous_source_sha256=hashlib.sha256((OLD/'prepare.py').read_bytes()).hexdigest(),
    corrected_source_sha256=hashlib.sha256(t.encode()).hexdigest(),
    delta='Reuse native disassembly;real missing-instruction negative instead of alignment-only truncation.',
    numerical_or_header_changes=False, original_failure_preserved=True, GPU_used=False),indent=2)+'\n')
print('Prepared R826 real instruction-coverage control;no remote or GPU work.')
