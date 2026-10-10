# SPDX-License-Identifier: MIT
"""Materialize original logprob worklets; no build/test/model/SDK/GPU action."""
import hashlib
import importlib.util
import json
from pathlib import Path


def generate(root):
    spec = importlib.util.spec_from_file_location('original_definitions', root / 'tools/tensorfold-v061/extract-pytorch-topk.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    records = []

    def take(capsule, path, needle, guard=False, nvidia=False):
        directory = root / 'third_party' / capsule
        inventory = json.loads((directory / 'source.json').read_text())
        assert inventory['commit'] == original.PIN
        data = (directory / path).read_bytes()
        assert hashlib.sha256(data).hexdigest() == inventory['files'][path]['sha256']
        text=data.decode()
        if nvidia:
            # The first #else belongs to AT_PER_OPERATOR_HEADERS, not the
            # ROCm/NVIDIA thread-count branch. Select the actual CUDA64 body.
            branch = text.index('#if defined(USE_ROCM)\nconstexpr int num_threads()')
            text = text[text.index('#else', branch):]
        body = original.definition(text, needle)
        result = body
        if guard:
            start = result.index('(', result.index('__global__'))
            result = result[:start + 1] + 'const uint32_t *lie_guard, ' + result[start + 1:]
            opened = result.index('{', start)
            result = result[:opened + 1] + '\n  if (*lie_guard) return;\n' + result[opened + 1:]
        records.append({'capsule': capsule, 'path': path, 'needle': needle,
                        'nvidia_section':nvidia, 'kernel_guard_added': guard, 'original_sha256': hashlib.sha256(body.encode()).hexdigest(),
                        'materialized_sha256': hashlib.sha256(result.encode()).hexdigest()})
        return result

    def newer(name, needle, guard=False, nvidia=False):
        return take('pytorch-9186a08b2c-logprobs', 'aten/src/ATen/native/cuda/' + name, needle, guard, nvidia)

    header = '''/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original PyTorch9186a08b2c logprob worklets. Original BSD3 notices:
 * third_party/pytorch-9186a08b2c-{candidates,logprobs}/LICENSE.
 * Original numerical bodies unchanged; arange uniform execution guard only.
 * Include after the private raw-pointwise launch function; no ATen runtime. */
#ifndef LIE_CUDA_LOGPROB_POINTWISE_PINNED_CUH
#define LIE_CUDA_LOGPROB_POINTWISE_PINNED_CUH
namespace lie_pointwise_pinned { namespace logprob {
'''
    header += newer('CompareKernels.cu', 'enum class OpType') + '\n'
    header += newer('CompareKernels.cu', 'template<typename scalar_t>\nstruct CompareFunctor') + '\n'
    header += newer('CompareEQKernel.cu', 'enum class EqOpType') + '\n'
    header += newer('CompareEQKernel.cu', 'template<typename scalar_t>\nstruct CompareEqFunctor') + '\n'
    for name in ('BitwiseOrFunctor', 'BitwiseXorFunctor'):
        header += newer('BinaryBitwiseOpsKernels.cu', 'template<typename scalar_t>\nstruct ' + name) + '\n'
    header += take('pytorch-9186a08b2c-candidates', 'aten/src/ATen/native/cuda/Loops.cuh',
                   'template <typename arg1_t, typename arg2_t, typename return_t, typename func_t>\nstruct BinaryFunctor') + '\n'

    lambdas = (
        ('copy', 'pytorch-9186a08b2c-candidates', 'Copy.cu', '[] GPU_LAMBDA(scalar_t x)'),
        ('less_zero', 'pytorch-9186a08b2c-logprobs', 'CompareKernels.cu', '[=] GPU_LAMBDA (scalar_t lhs) -> bool'),
        ('not_bits', 'pytorch-9186a08b2c-logprobs', 'UnaryOpsKernel.cu', '[]GPU_LAMBDA(scalar_t a) -> scalar_t'),
        ('shift', 'pytorch-9186a08b2c-logprobs', 'BinaryShiftOpsKernels.cu', '[]GPU_LAMBDA(scalar_t a, scalar_t b) -> scalar_t'),
        ('where', 'pytorch-9186a08b2c-logprobs', 'TensorCompare.cu', '[=] GPU_LAMBDA (bool cond_val, scalar_t self_val, scalar_t other_val) -> scalar_t'))
    for name, capsule, file, needle in lambdas:
        body = take(capsule, 'aten/src/ATen/native/cuda/' + file, needle)
        header += 'template<class scalar_t>\ncudaError_t ' + name + '_original(const lie_cuda_logprob_pointwise_args *a,const lie_cuda_logprob_pointwise_sizes *z) {\n'
        if name == 'less_zero':
            header += '    const CompareFunctor<scalar_t> f(OpType::LT);const scalar_t rhs=0;\n'
        header += '    auto f_original=' + body + ';\n'
        if name == 'shift':
            header += '    auto unary=at::native::BUnaryFunctor<scalar_t,scalar_t,scalar_t,decltype(f_original)>(f_original,32);\n    return launch_raw(a,z,unary);\n'
        else:
            header += '    return launch_raw(a,z,f_original);\n'
        header += '}\n'

    header += 'namespace range {\n' + newer('RangeFactories.cu','constexpr int num_threads()',nvidia=True) + '\nconstexpr int thread_work_size=1;\nconstexpr int block_work_size=thread_work_size*num_threads();\n'
    header += newer('RangeFactories.cu', 'template<typename index_t, typename func_t>\nC10_LAUNCH_BOUNDS_1(num_threads())', guard=True) + '\n'
    arange = newer('RangeFactories.cu', '[xstart, xstep]GPU_LAMBDA(int64_t ind) -> scalar_t')
    header += '''inline cudaError_t arange_original(const lie_cuda_logprob_pointwise_args *a,const lie_cuda_logprob_pointwise_sizes *z) {
    using scalar_t=int64_t;using accscalar_t=int64_t;
    const accscalar_t xstart=0,xstep=1;
    auto f=''' + arange + ''';
    elementwise_kernel_with_index<int><<<z->grid_x,num_threads(),0,(cudaStream_t)a->stream>>>(
        (const uint32_t *)a->guard.data,(int)z->elements,f,(int64_t *)a->output.data);
    return cudaGetLastError();
}
}
}}
#endif
'''
    return header, {'schema': 1, 'upstream_commit': original.PIN, 'definitions': records,
                    'header_sha256': hashlib.sha256(header.encode()).hexdigest(),
                    'runtime': 'Private attributed CUDA templates; C17 admission/dispatch; no Torch runtime',
                    'compiled': False, 'tested': False, 'gpu_numerical_accepted': False}


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2]
    header, metadata = generate(root)
    (root / 'kernels/cuda/logprob_pointwise_pinned.cuh').write_text(header)
    (root / 'kernels/cuda/logprob_pointwise_pinned.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print('Materialized original logprob worklets:', len(metadata['definitions']), '(SOURCE ONLY)')
