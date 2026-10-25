# SPDX-License-Identifier: MIT
"""Offline promotion rejects drift and preserves qualified bytes; no model claims."""
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('assembler', Path(__file__).resolve().parents[2]/'tools/agent-release-assemble.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class ReleaseAssembly(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='lie-release-assembly-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.inputs = self.root/'inputs'
        self.inputs.mkdir()
        self.record = self.root/'qualification.json'
        self.output = self.root/'release'
        self.q = dict(schema=1, product='lie-agent', version='0.1.0-alpha.1',
                      publication_authorized=False, source_digest='fixture-source',
                      evidence=['fixture-only'], gates={'G%02d'%i:True for i in range(1,10)},
                      binaries={}, candidate_archives={})
        for name in module.BINARY_PATHS:
            self.q['binaries'][name] = hashlib.sha256(b'\x7fELF'+name.encode()).hexdigest()
        self.base = {name:b'\x7fELF'+name.encode() for name in module.BINARY_PATHS}
        self.base[module.METADATA] = json.dumps(dict(version=self.q['version'],release_qualified=False)).encode()
        self.write_archive('base',self.base)
        for c in ('codemode','extensions'):
            self.write_archive(c,{'share/lie-agent/'+c+'/fixture':c.encode()})

    def write_archive(self, component, files):
        name = 'lie-agent-0.1.0-alpha.1-Linux-x86_64-lie-agent-'+component+'.tar.gz'
        path = self.inputs/name
        with tarfile.open(path,'w:gz') as archive:
            for key, data in files.items():
                member = tarfile.TarInfo(key)
                member.size = len(data)
                archive.addfile(member,io.BytesIO(data))
        data=path.read_bytes()
        self.q['candidate_archives'][name]={'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
        return path

    def assemble(self):
        self.record.write_text(json.dumps(self.q))
        return module.assemble(self.inputs,self.record,self.output)

    def refused(self):
        with self.assertRaises((ValueError, KeyError)):
            self.assemble()
        self.assertFalse(self.output.exists())

    def test_preserves_bytes_and_attaches_receipt(self):
        result=self.assemble()
        self.assertFalse(result['installed_or_published'])
        for entry in result['artifacts']:
            data=(self.output/entry['file']).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(),entry['sha256'])
            files,_=module.inspect_archive(data)
            if entry['file'].endswith('-base.tar.gz'):
                self.assertTrue(json.loads(files[module.METADATA])['release_qualified'])
                self.assertEqual(files[module.RECORD],self.record.read_bytes())
                for key in module.BINARY_PATHS:self.assertEqual(files[key],self.base[key])
            else:self.assertEqual(data,(self.inputs/entry['file']).read_bytes())
        with self.assertRaises(FileExistsError):self.assemble()

    def test_refuses_false_or_missing_gate(self):
        self.q['gates']['G09']=False
        self.refused()
        del self.q['gates']['G09']
        self.refused()

    def test_refuses_missing_binary_identity(self):
        self.q['binaries'].clear()
        self.refused()

    def test_refuses_changed_candidate(self):
        path=next(self.inputs.glob('*-base.tar.gz'))
        with path.open('ab') as f:f.write(b'changed')
        self.refused()

    def test_refuses_binary_drift(self):
        self.base['bin/lie-agent']+=b'changed'
        self.write_archive('base',self.base)
        self.refused()

    def test_refuses_version_mismatch(self):
        self.base[module.METADATA]=b'{"version":"other","release_qualified":false}'
        self.write_archive('base',self.base)
        self.refused()

    def test_refuses_path_escape(self):
        self.write_archive('extensions',{'../escape':b'x'})
        self.refused()

    def test_refuses_optional_binary_injection(self):
        self.write_archive('extensions',{'bin/lie-agent':self.base['bin/lie-agent']})
        self.refused()

    def test_refuses_conflicting_shared_document(self):
        self.base['share/doc/lie-agent/INSTALL.md']=b'original'
        self.write_archive('base',self.base)
        self.write_archive('extensions',{'share/doc/lie-agent/INSTALL.md':b'changed'})
        self.refused()

    def test_accepts_identical_shared_notice(self):
        self.base['share/doc/lie-agent/licenses/LICENSE']=b'same notice'
        self.write_archive('base',self.base)
        self.write_archive('extensions',{'share/doc/lie-agent/licenses/LICENSE':b'same notice'})
        self.assemble()

if __name__=='__main__':unittest.main()
