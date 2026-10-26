# SPDX-License-Identifier: MIT
"""A persisted session cannot select another build's inference adapter."""
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

remote, native = sys.argv[1:]
environment = {k: v for k, v in os.environ.items() if not k.startswith('LIE_AGENT_')}
with tempfile.TemporaryDirectory(prefix='lie-agent-build-sessions-') as temporary:
    root = Path(temporary)
    project = root/'project'
    project.mkdir()
    (project/'fixture.txt').write_text('NATIVE-CPU-FIXTURE\n')
    state = root/'state'
    command = ['run', '--jsonl', '--model', 'fixture', '--model-path', ':fixture:',
               '--context', '8192', '--chunk', '2', '--max-tokens', '512',
               '--prompt', 'AGENT-NATIVE-SCRIPT', '--state-dir', str(state)]
    first = subprocess.run([native, *command], cwd=project, env=environment,
                           capture_output=True, text=True, timeout=15)
    assert first.returncode == 0, (first.stdout, first.stderr)
    journal, = (state/'sessions').glob('*/journal.sqlite')
    identifier = journal.parent.name
    def snapshot():
        with sqlite3.connect(journal) as connection:
            return (connection.execute('SELECT * FROM metadata').fetchall(),
                    connection.execute('SELECT * FROM events').fetchall())
    for executable, saved in ((remote, 'native'), (native, 'http')):
        with sqlite3.connect(journal) as connection:
            config = json.loads(connection.execute("SELECT value FROM metadata WHERE key='config'").fetchone()[0])
            config['backend'] = saved
            connection.execute("UPDATE metadata SET value=? WHERE key='config'", (json.dumps(config),))
        before = snapshot()
        refused = subprocess.run([executable, 'run', '--session', identifier, '--model', 'fixture',
                                  '--prompt', 'Do not retarget', '--state-dir', str(state)],
                                 cwd=project, env=environment, capture_output=True, text=True, timeout=10)
        assert refused.returncode == 2 and 'does not match this build' in refused.stderr, refused
        assert snapshot() == before, 'Cross-build resume changed the profile or journal'
        refused_resume = subprocess.run([executable, 'resume', identifier, '--detach', '--state-dir', str(state)],
                                       cwd=project, env=environment, capture_output=True, text=True, timeout=10)
        assert refused_resume.returncode == 1 and 'does not match this build' in refused_resume.stderr, refused_resume
        assert snapshot() == before, 'Cross-build persistent resume changed the profile or journal'
        assert 'AddressSanitizer' not in refused_resume.stderr and 'runtime error:' not in refused_resume.stderr
        assert 'AddressSanitizer' not in refused.stderr and 'runtime error:' not in refused.stderr
print('Cross-build foreground session refusal passed; synthetic executor only.')
