# SPDX-License-Identifier: MIT
"""CPU toy archive and rejecting controls; never hardware qualification."""
import copy
import importlib.util
import io
import json
from pathlib import Path
import struct
import tempfile

source = Path(__file__).with_name('review-attention-mask-union.py')
spec = importlib.util.spec_from_file_location('union_oracle',source)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def slow(raw,s):
    rows,start,pitch = (s[k]for k in ('rows','start_pos','mask_words'))
    result = []
    for first in range(0,rows,4):
        for begin,width in [(first+i,1)for i in range(4)]+[(first,2),(first+2,2),(first,4)]:
            if begin >= rows:
                result.append(0)
                continue
            end = min(rows,begin+width)
            count = 0
            for b in range((start+end+3)//4):
                have = b >= (start+begin+1)//4
                for row in range(begin,end):
                    value = struct.unpack_from('<I',raw,(row*pitch+b//32)*4)[0]
                    have |= ((value >> (b%32)) & 1) != 0
                count += have
            result.append(count)
    return result


specs = [dict(index=0,rows=3,start_pos=8189,mask_words=2050,pattern=0,seed=1),
         dict(index=1,rows=4,start_pos=262140,mask_words=2050,pattern=1,seed=2),
         dict(index=2,rows=9,start_pos=32759,mask_words=2050,pattern=3,seed=3)]
raw_records = []
for s in specs:
    raw = m.input_bytes(s)
    truth = slow(raw,s)
    assert truth == m.oracle(raw,s)
    raw_records.append(dict(header=[s['index'],s['rows'],s['start_pos'],s['mask_words'],(s['rows']+3)//4,
                                   s['rows']*s['mask_words'],len(truth),0],
                            before=raw,after=raw,actual=truth,witness=truth,guard=[0x5ca17eed]*2))
assert raw_records[0]['actual'] == [1,1,0,0,1,0,1]
assert raw_records[1]['actual'] == [65536]*7
assert len(m.cases())==35 and [s['rows']for s in m.cases()[-3:]]==[9]*3
# Independent known xorshift32 first value, plus full/empty recipe checks.
assert struct.unpack_from('<I',m.input_bytes(dict(rows=1,mask_words=1,pattern=2,seed=1)))[0]==270369


def archive(records):
    out = io.BytesIO();out.write(m.MAGIC);out.write(struct.pack('<I',len(records)))
    for r in records:
        out.write(struct.pack('<8I',*r['header']));out.write(r['before']);out.write(r['after'])
        for name in ['actual','witness']:
            out.write(struct.pack('<'+'I'*len(r[name]),*r[name]))
        out.write(struct.pack('<2I',*r['guard']))
    out.write(m.TRAILER);out.write(struct.pack('<I',len(records)))
    return out.getvalue()


rejects = []
with tempfile.TemporaryDirectory(prefix='lie-union-review-') as tmp:
    path = Path(tmp)/'CPU-toy.bin';good = archive(raw_records);path.write_bytes(good)
    accepted = m.check_archive(path,specs)
    assert accepted['passed'] and accepted['complete_array_records']==3
    assert not accepted['actual_GPU_launch_proven'] and not accepted['performance_assessed']
    def reject(label,data,expected=specs):
        path.write_bytes(data)
        try:m.check_archive(path,expected)
        except (AssertionError,ValueError,struct.error):rejects.append(label)
        else:raise AssertionError('Accepted '+label)
    mutations = [
        ('record index',lambda x:x[0]['header'].__setitem__(0,1)),
        ('rows',lambda x:x[0]['header'].__setitem__(1,2049)),
        ('context',lambda x:x[0]['header'].__setitem__(2,262144)),
        ('pitch',lambda x:x[0]['header'].__setitem__(3,0)),
        ('groups',lambda x:x[0]['header'].__setitem__(4,2)),
        ('mask count',lambda x:x[0]['header'].__setitem__(5,1)),
        ('output count',lambda x:x[0]['header'].__setitem__(6,1)),
        ('reserved',lambda x:x[0]['header'].__setitem__(7,1)),
        ('mask mutation',lambda x:x[0].__setitem__('after',b'\1'+x[0]['after'][1:])),
        ('input recipe',lambda x:[x[0].__setitem__(k,b'\1'+x[0][k][1:])for k in ('before','after')]),
        ('wrong actual count',lambda x:x[0]['actual'].__setitem__(0,0)),
        ('wrong CPU witness',lambda x:x[0]['witness'].__setitem__(0,0)),
        ('wrong both answers',lambda x:[x[1].__setitem__(k,[0]*7)for k in ('actual','witness')]),
        ('leading guard',lambda x:x[0]['guard'].__setitem__(0,0)),
        ('trailing guard',lambda x:x[0]['guard'].__setitem__(1,0)),
    ]
    # Deep copies preserve separately mutable actual/witness arrays.
    for label,edit in mutations:
        value=copy.deepcopy(raw_records)
        for r in value:r['actual']=list(r['actual']);r['witness']=list(r['witness'])
        edit(value);reject(label,archive(value))
    reject('magic',b'BROKEN!!'+good[8:])
    reject('record count',good[:8]+struct.pack('<I',2)+good[12:])
    reject('truncated header',good[:20])
    reject('truncated array',good[:1000])
    reject('truncated trailer',good[:-1])
    reject('trailer',good[:-8]+b'BAD!'+good[-4:])
    reject('trailer count',good[:-4]+struct.pack('<I',4))
    reject('trailing data',good+b'\0')
    reject('missing complete record',archive(raw_records[:-1]))
    reject('full hardware inventory required',good,None)
    path.write_bytes(good);assert m.check_archive(path,specs)==accepted
print(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,toy_complete_records=3,
                     rejecting_controls=len(rejects),rejections=rejects,
                     independent_bit_oracle_and_big_integer_agree=True,
                     actual_GPU_launch_proven=False,performance_assessed=False)))
