# SPDX-License-Identifier: MIT
"""Materialize unchanged SmallIndex numerical definitions; source only."""
import hashlib
import importlib.util
import json
from pathlib import Path


def generate(root):
    spec = importlib.util.spec_from_file_location('original_definitions', root / 'tools/tensorfold-v061/extract-pytorch-topk.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    records = []

    def take(capsule, path, needle, guard=False):
        directory = root / 'third_party' / capsule
        inventory = json.loads((directory / 'source.json').read_text())
        assert inventory['commit'] == original.PIN
        data = (directory / path).read_bytes()
        assert hashlib.sha256(data).hexdigest() == inventory['files'][path]['sha256']
        body = original.definition(data.decode(), needle)
        result = body
        if guard:
            start = result.index('(', result.index('__global__'))
            result = result[:start + 1] + 'const uint32_t *lie_guard, ' + result[start + 1:]
            opened = result.index('{', start)
            result = result[:opened + 1] + '\n  if (*lie_guard) return;\n' + result[opened + 1:]
        records.append({'capsule': capsule, 'path': path, 'needle': needle,
                        'kernel_guard_added': guard, 'original_sha256': hashlib.sha256(body.encode()).hexdigest(),
                        'materialized_sha256': hashlib.sha256(result.encode()).hexdigest()})
        return result + '\n'

    header = '''/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original PyTorch9186a08b2c index_select SmallIndex kernel/offset arithmetic.
 * BSD3 notices: third_party/pytorch-9186a08b2c-{candidates,logprobs}/LICENSE.
 * Uniform execution guard only; no ATen runtime or HOST numerical forwarding.
 * Included after original private BF16 dtype and assertion facades. */
#ifndef LIE_CUDA_LOGPROB_ROWS_PINNED_CUH
#define LIE_CUDA_LOGPROB_ROWS_PINNED_CUH
#ifndef CUDA_KERNEL_ASSERT
#define LIE_LOGPROB_ROWS_LOCAL_ASSERT
#define CUDA_KERNEL_ASSERT(cond) \\
  if(__builtin_expect(!static_cast<bool>(cond),0)) { \\
    __assert_fail(#cond,__FILE__,static_cast<unsigned int>(__LINE__),__func__); \\
  }
#endif
namespace lie_logprob_rows_pinned {
namespace cuda {namespace detail {
template<class T,class I>struct TensorInfo {T *data;I sizes[25],strides[25];int dims;};
'''
    header += take('pytorch-9186a08b2c-candidates', 'aten/src/ATen/cuda/detail/TensorInfo.cuh',
                   'template <typename T, typename IndexType, int Dims>\nstruct IndexToOffset')
    header += '}}\n'
    header += take('pytorch-9186a08b2c-logprobs', 'aten/src/ATen/native/cuda/Indexing.cu',
                   'template <typename T, typename IndicesType, typename IndexType, int DstDim, int SrcDim, int IdxDim>\n__global__ void indexSelectSmallIndex', guard=True)
    header += '}\n#ifdef LIE_LOGPROB_ROWS_LOCAL_ASSERT\n#undef CUDA_KERNEL_ASSERT\n#undef LIE_LOGPROB_ROWS_LOCAL_ASSERT\n#endif\n#endif\n'
    return header, {'schema': 1, 'upstream_commit': original.PIN, 'definitions': records,
                    'header_sha256': hashlib.sha256(header.encode()).hexdigest(),
                    'scope': 'Original first-dimension contiguous BF16 index_select <=16 rows',
                    'compiled': False, 'tested': False, 'gpu_numerical_accepted': False}


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2]
    header, metadata = generate(root)
    (root / 'kernels/cuda/logprob_rows_pinned.cuh').write_text(header)
    (root / 'kernels/cuda/logprob_rows_pinned.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print('Materialized original logprob row definitions:', len(metadata['definitions']), '(SOURCE ONLY)')
