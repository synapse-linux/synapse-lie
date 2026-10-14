#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Bounded read-only GGUF catalog inspection; no tensor payload or GPU access."""
import argparse
import collections
import datetime
import hashlib
import json
import os
from pathlib import Path
import stat
import struct

LIMIT = 32 * 1024 * 1024
SCALARS = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
NAMES = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',
         10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',
         16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',
         21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',24:'I8',25:'I16',26:'I32',
         27:'I64',28:'F64',29:'IQ1_M',30:'BF16'}


class Reader:
    def __init__(self, stream):
        self.stream = stream

    def take(self, n):
        if n < 0 or self.stream.tell()+n > LIMIT:
            raise ValueError('GGUF header exceeds the 32 MiB inspection limit')
        value = self.stream.read(n)
        if len(value) != n:
            raise ValueError('Truncated GGUF header')
        return value

    def scalar(self, fmt):
        return struct.unpack('<'+fmt, self.take(struct.calcsize('<'+fmt)))[0]

    def string(self):
        return self.take(self.scalar('Q')).decode('utf-8', errors='replace')

    def value(self, kind, keep=True, depth=0):
        if depth > 2:
            raise ValueError('Nested GGUF array depth exceeds inspection scope')
        if kind in SCALARS:
            return self.scalar(SCALARS[kind])
        if kind == 8:
            size = self.scalar('Q')
            if keep:
                return self.take(size).decode('utf-8', errors='replace')
            if self.stream.tell()+size > LIMIT:
                raise ValueError('Skipped string exceeds inspection bound')
            self.stream.seek(size, os.SEEK_CUR)
            return None
        if kind == 9:
            element, count = self.scalar('I'), self.scalar('Q')
            if count > 2000000:
                raise ValueError('Array count exceeds inspection scope')
            collect = keep and count <= 4096
            values = []
            for _ in range(count):
                value = self.value(element, collect, depth+1)
                if collect:
                    values.append(value)
            return values if collect else dict(element_type=element,count=count,values_omitted=True)
        raise ValueError('Unsupported GGUF metadata type: '+str(kind))


def catalog(stream):
    r = Reader(stream)
    if r.take(4) != b'GGUF':
        raise ValueError('Not a little-endian GGUF file')
    version, tensor_count, metadata_count = r.scalar('I'), r.scalar('Q'), r.scalar('Q')
    if version not in (2,3) or tensor_count > 100000 or metadata_count > 10000:
        raise ValueError('Unsupported GGUF version or catalog size')
    metadata = {}
    for _ in range(metadata_count):
        key = r.string()
        if key in metadata:
            raise ValueError('Duplicate GGUF metadata key')
        kind = r.scalar('I')
        metadata[key] = r.value(kind, keep=key not in (
            'tokenizer.ggml.tokens','tokenizer.ggml.scores','tokenizer.ggml.token_type',
            'tokenizer.ggml.merges'))
    tensors, names = [], set()
    for _ in range(tensor_count):
        name, dimensions = r.string(), r.scalar('I')
        if name in names or not 1 <= dimensions <= 4:
            raise ValueError('Duplicate tensor or unsupported dimension count')
        names.add(name)
        shape = [r.scalar('Q') for _ in range(dimensions)]
        if not all(shape):
            raise ValueError('Zero tensor dimension')
        kind, offset = r.scalar('I'), r.scalar('Q')
        tensors.append(dict(name=name,ne=shape,type=kind,type_name=NAMES.get(kind,'T'+str(kind)),offset=offset))
    end = stream.tell()
    alignment = metadata.get('general.alignment',32)
    if not isinstance(alignment,int) or alignment < 1 or alignment > 4096 or alignment & (alignment-1):
        raise ValueError('Invalid GGUF alignment')
    data_offset = (end+alignment-1)//alignment*alignment
    return dict(version=version,metadata=metadata,tensors=tensors,
                catalog_end=end,data_offset=data_offset,tensor_count=tensor_count,
                type_counts=dict(collections.Counter(t['type_name'] for t in tensors)))


def inspect(path):
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NOATIME)
    with os.fdopen(fd,'rb',buffering=0) as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError('Expected a regular model file')
        result = catalog(stream)
        if result['data_offset'] > before.st_size:
            raise ValueError('Catalog exceeds file size')
        for t in result['tensors']:
            if result['data_offset']+t['offset'] >= before.st_size:
                raise ValueError('Tensor offset exceeds model size')
        stream.seek(0)
        result['catalog_sha256'] = hashlib.sha256(Reader(stream).take(result['catalog_end'])).hexdigest()
        after = os.fstat(stream.fileno())
        fields = ('st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns','st_atime_ns')
        if any(getattr(before,k) != getattr(after,k) for k in fields):
            raise ValueError('Model identity changed during read-only inspection')
        result.update(path=str(path),identity={k:getattr(before,k) for k in fields},
            scope='GGUF metadata/tensor catalog only; no tensor payload or complete-model hash',
            gpu_access=False,model_modified=False,read_limit=LIMIT,
            at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            inspector_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.model),indent=2,allow_nan=False))
