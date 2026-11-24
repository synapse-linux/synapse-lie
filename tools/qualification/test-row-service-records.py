# SPDX-License-Identifier: MIT
"""Exercise real wrapper identity/errno/overlap and legacy wire decoding on CPU."""
import copy
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
import row_service_records as records


def main():
    with tempfile.TemporaryDirectory(prefix='lie-service-identity-') as tmp:
        base=Path(tmp);path=base/'forward.bin'
        env={**os.environ,'LIE_DIAG_ROW_SERVICE_EVENTS':str(path)}
        run=subprocess.run([sys.argv[1]],env=env,capture_output=True,text=True,timeout=10)
        assert run.returncode==0,(run.returncode,run.stderr)
        frames=records.read_frames(path,allow_errors=True,keep_records=True)
        assert len(frames)==2
        reads=[e for e in frames[0]['records'] if e['kind']==0]
        assert len(reads)==3 and len(frames[0]['records'])==5
        assert reads[0]['fd']>=0 and reads[0]['offset']==0 and reads[0]['returned']==320
        assert reads[1]['fd']==-1 and reads[1]['returned']==-1 and reads[1]['saved_errno']>0
        assert reads[2]['fd']==reads[0]['fd'] and reads[2]['offset']==320 and reads[2]['returned']==0
        for f in frames:
            for e in f['records']:
                assert e['enter_cpu']>=0 and e['exit_cpu']>=0
                if e['kind']==1:assert e['fd']==e['offset']==-1
        try:records.read_frames(path)
        except AssertionError:pass
        else:raise AssertionError('accepted deliberate EOF/error as complete model reads')
        # Convert only this synthetic fixture to the retained R209 wire. No
        # historical trace is modified and unavailable identity is not invented.
        raw=path.read_bytes();at=0;legacy=bytearray()
        while at<len(raw):
            h=list(records.HEADER.unpack_from(raw,at));at+=records.HEADER.size
            assert h[:2]==[records.MAGIC2,records.RECORD2.size]
            h[0:2]=[records.MAGIC,records.RECORD.size];legacy+=records.HEADER.pack(*h)
            for _ in range(h[2]):
                vals=records.RECORD2.unpack_from(raw,at);at+=records.RECORD2.size
                legacy+=records.RECORD.pack(*vals[:12])
        old=base/'legacy.bin';old.write_bytes(legacy)
        expected=copy.deepcopy(frames)
        for f in expected:
            for e in f['records']:
                for key in ('fd','offset','enter_cpu','exit_cpu'):e.pop(key)
        assert records.read_frames(old,allow_errors=True,keep_records=True)==expected
        mutations={
            'magic':(0,bytes(8)), 'width':(8,struct.pack('<Q',80)),
            'cpu':(records.HEADER.size+92,struct.pack('<i',-1)),
            'padding':(records.HEADER.size+100,struct.pack('<i',1)),
            'decode_fd':(records.HEADER.size+records.RECORD2.size+88,struct.pack('<i',7)),
        }
        for name,(offset,value) in mutations.items():
            bad=bytearray(raw);bad[offset:offset+len(value)]=value
            corrupt=base/(name+'.bin');corrupt.write_bytes(bad)
            try:records.read_frames(corrupt,allow_errors=True)
            except AssertionError:pass
            else:raise AssertionError('accepted '+name)
        for name,data in [('header',raw[:87]),('record',raw[:-1])]:
            corrupt=base/(name+'.bin');corrupt.write_bytes(data)
            try:records.read_frames(corrupt,allow_errors=True)
            except AssertionError:pass
            else:raise AssertionError('accepted truncated '+name)
        overlap=base/'overlap.bin';env['LIE_DIAG_ROW_SERVICE_EVENTS']=str(overlap)
        run=subprocess.run([sys.argv[1],'--overlap'],env=env,capture_output=True,text=True,timeout=10)
        assert run.returncode==0 and not overlap.exists(),(run.returncode,run.stderr)
    print(json.dumps(dict(passed=True,real_wrapper_identity=True,legacy_wire=True,
                         corrupt_streams_rejected=7,overlap_rejected=True,GPU_used=False)))


if __name__=='__main__':main()
