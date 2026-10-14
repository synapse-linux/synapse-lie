#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU-only checks for the bounded metadata audit tool, not model inference."""
import importlib.util
import io
from pathlib import Path
import struct
import tempfile

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('header', root/'tools/glm53-inspect-header.py')
header = importlib.util.module_from_spec(spec)
spec.loader.exec_module(header)


def string(value):
    b = value.encode()
    return struct.pack('<Q',len(b))+b


def fixture():
    data = b'GGUF'+struct.pack('<IQQ',3,1,2)
    data += string('general.architecture')+struct.pack('<I',8)+string('fixture')
    data += string('tokenizer.ggml.tokens')+struct.pack('<IIQ',9,8,2)+string('a')+string('b')
    data += string('tensor.weight')+struct.pack('<IQIQ',1,256,16,0)
    return data


def reject(data):
    try:
        header.catalog(io.BytesIO(data))
    except (ValueError,struct.error):
        return
    raise AssertionError('Malformed metadata was accepted')


if __name__ == '__main__':
    data = fixture()
    result = header.catalog(io.BytesIO(data))
    assert result['catalog_end'] == len(data)
    assert result['metadata']['general.architecture'] == 'fixture'
    assert result['metadata']['tokenizer.ggml.tokens']['count'] == 2
    assert result['type_counts'] == {'IQ2_XXS':1}
    assert result['tensors'][0]['ne'] == [256]
    for n in range(len(data)):
        reject(data[:n])
    reject(b'BAD!'+data[4:])
    reject(b'GGUF'+struct.pack('<IQQ',3,100001,0))
    reject(b'GGUF'+struct.pack('<IQQ',3,0,1)+struct.pack('<Q',header.LIMIT+1))
    with tempfile.TemporaryDirectory(prefix='lie-glm53-header-') as name:
        path = Path(name)/'fixture.gguf'
        padding = result['data_offset']-len(data)
        path.write_bytes(data+b'\0'*padding+b'\xa7'*66)
        before = path.read_bytes()
        inspected = header.inspect(path)
        assert inspected['catalog_end'] == len(data)
        assert not inspected['model_modified'] and not inspected['gpu_access']
        assert path.read_bytes() == before
    print('GGUF header CPU fixture: catalog, truncation, bounds and read-only identity pass')
