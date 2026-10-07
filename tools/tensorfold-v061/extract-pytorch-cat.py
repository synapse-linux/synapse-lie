#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Preserve original NVIDIA cat kernels and vector loads without ATen runtime.

Four execution kernels gain only immutable uniform guards. Original numerical
bodies/opaque type/metadata/vector policies are retained. --check is source-only,
not CUDA compilation, numerical or whole-model acceptance.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


def generate(root):
    spec=importlib.util.spec_from_file_location('original',root/'tools/tensorfold-v061/extract-pytorch-topk.py')
    original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    ref=root/'third_party/pytorch-9186a08b2c-candidates';inventory=json.loads((ref/'source.json').read_text())
    assert inventory['commit']==original.PIN
    records=[]
    def take(path,needle,guard=False,until=None):
        full='aten/src/ATen/'+path;raw=(ref/full).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==inventory['files'][full]['sha256']
        text=raw.decode()
        if until:
            start=text.index(needle);body=text[start:text.index(until,start)].rstrip()
        else:body=original.definition(text,needle)
        result=body
        if guard:
            start=result.index('(',result.index('__global__'))
            result=result[:start+1]+'const uint32_t *lie_guard,'+result[start+1:]
            opened=result.index('{',start)
            result=result[:opened+1]+'\n  if (*lie_guard) return;\n'+result[opened+1:]
        records.append({'path':full,'needle':needle,'bounded_by':until,'kernel_guard_added':guard,
            'original_sha256':hashlib.sha256(body.encode()).hexdigest(),'materialized_sha256':hashlib.sha256(result.encode()).hexdigest()})
        return result+'\n'
    shape='native/cuda/Shape.cu';memory='native/cuda/MemoryAccess.cuh'
    header='''/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Generated from PyTorch9186a08b2c. Original BSD3 notice:
 * third_party/pytorch-9186a08b2c-candidates/LICENSE.
 * Original NVIDIA numeric kernels unchanged; uniform execution guards only.
 * NO Torch/ATen runtime. C17 owns HOST geometry and borrowed-span validation. */
#ifndef LIE_CUDA_CAT_PINNED_CUH
#define LIE_CUDA_CAT_PINNED_CUH
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#ifdef USE_ROCM
#error This cat port preserves the recorded NVIDIA path
#endif
namespace lie_cat_pinned {
constexpr int CAT_ARRAY_MAX_INPUT_DIMS=4;
constexpr int ALIGNED_VEC_LOAD_BYTES_16=16;
constexpr int ALIGNED_VEC_LOAD_BYTES_8=8;
namespace at {namespace native {namespace memory {
'''
    header+=take(memory,'template<typename scalar_t, int vec_size>\nstruct alignas(')
    header+=take(memory,'template <bool Value, class... Args>',until='template <class... Args>\ninline constexpr bool dependent_false')
    header+=take(memory,'template <class... Args>\ninline constexpr bool dependent_false',until='template <int Size>\nunion Vec;')
    header+=take(memory,'template <int Size>\nunion Vec;',until='template <>\nunion Vec<4>')
    for needle in ('template <>\nunion Vec<4>','template <>\nunion Vec<8>','template <>\nunion alignas(16) Vec<16>'):
        header+=take(memory,needle)
    # Alternative preprocessor branches open the same if-statements. Bound
    # the exact original methods instead of counting raw alternative braces.
    header+=take(memory,'template <int Alignment, typename T>\n__device__ __inline__ Vec<Alignment> ld_vec',
                 until='template <int Alignment, typename T>\n__device__ __inline__ void st_vec')
    header+=take(memory,'template <int Alignment, typename T>\n__device__ __inline__ void st_vec',
                 until='} // namespace at::native::memory')
    header+='}}}\n'
    header+=take(shape,'template <unsigned N> struct alignas(N) OpaqueType')
    for needle in ('template <typename IndexType, int Dims>\nstruct CatArrIndexToOffset',
                   'template<typename IndexType, unsigned int MaxDims>\nstruct TensorSizeStride',
                   'template <typename T, typename IndexType, int n, int stride_size>\nstruct CatArrInputTensorMetadata'):
        header+=take(shape,needle)
    for needle in ('template <typename T, typename IndexType, int Dims, int batch_size, int stride_size>\n__global__ void CatArrayBatchedCopy(',
                   'template <typename T, typename IndexType, int Dims, int batch_size, int stride_size>\n__global__ void CatArrayBatchedCopy_contig(',
                   'template <typename T, typename IndexType, int Dims, int batch_size, int stride_size, int alignment, int elems_per_vec>\n__global__ void CatArrayBatchedCopy_vectorized(',
                   'template <typename T, typename IndexType, int Dims, int batch_size, int stride_size, int aligned_vec_load_bytes>\n__global__ void CatArrayBatchedCopy_alignedK_contig('):
        header+=take(shape,needle,guard=True)
    header+='}\n#endif\n'
    for forbidden in ('getCurrentCUDAStream','getDeviceProperties','CUDACachingAllocator','TensorBase'):
        assert forbidden not in header
    report={'schema':1,'upstream_commit':original.PIN,'definitions':records,'header_sha256':hashlib.sha256(header.encode()).hexdigest(),
        'guarded_execution_kernels':4,'cuda_compiled':False,'gpu_arithmetic_tested':False,'main_sampler_selected':False,'whole_algorithm_parity':False}
    return header,report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true');args=parser.parse_args()
    root=Path(__file__).resolve().parents[2];source,report=generate(root)
    target=root/'kernels/cuda/cat_pinned.cuh';metadata=root/'kernels/cuda/cat_pinned.json';encoded=json.dumps(report,indent=2,sort_keys=True)+'\n'
    if args.check:assert target.read_text()==source and metadata.read_text()==encoded
    else:target.write_text(source);metadata.write_text(encoded)
    print('Original cat definitions:',len(report['definitions']),'(SOURCE ONLY; NO CUDA ARITHMETIC)')


if __name__=='__main__':main()
