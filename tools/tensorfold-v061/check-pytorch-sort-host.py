#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare actual C17 medium-sort plans with unchanged original HOST selectors.

The original MediumRadixSort::sort method calls an inert fixed-size endpoint;
no CUB sorting, GPU arithmetic or neural CPU forward is executed.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    path = root / 'tools/tensorfold-v061/extract-pytorch-topk.py'
    spec = importlib.util.spec_from_file_location('sort_source', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reference = root / 'third_party/pytorch-9186a08b2c-candidates'
    inventory = json.loads((reference / 'source.json').read_text())
    assert inventory['commit'] == module.PIN
    original_hashes = {}
    sources = {}
    for name in ('aten/src/ATen/native/cuda/Sort.cu', 'aten/src/ATen/native/cuda/Sort.h',
                 'aten/src/ATen/native/cuda/SortUtils.cuh', 'aten/src/ATen/native/cuda/SortingCommon.cuh',
                 'aten/src/ATen/cuda/detail/TensorInfo.cuh', 'aten/src/ATen/CollapseDims.h', 'aten/src/ATen/ceil_div.h'):
        payload = (reference / name).read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        assert len(payload) == inventory['files'][name]['bytes'] and digest == inventory['files'][name]['sha256']
        original_hashes[str((reference / name).relative_to(root))] = digest
        sources[name] = payload.decode()
    common = sources['aten/src/ATen/native/cuda/SortingCommon.cuh']
    sort = sources['aten/src/ATen/native/cuda/Sort.cu']
    method = module.definition(sort[sort.index('struct MediumRadixSort {'):],
                               '  template <int A, typename K, typename V, typename IndexType>\n  void sort(')
    power = module.definition(common, 'inline uint64_t nextHighestPowerOf2(')
    grid = module.definition(common, 'inline bool getGridFromTiles(')
    contiguous = module.definition(sources['aten/src/ATen/cuda/detail/TensorInfo.cuh'],
                                   '__host__ __device__ inline bool isContiguous() const')
    collapse = module.definition(sources['aten/src/ATen/CollapseDims.h'],
                                 'template <typename T>\ninline std::pair<int64_t, int64_t> collapse_dims(')
    ceil = module.definition(sources['aten/src/ATen/ceil_div.h'],
                             'template <typename T, typename = std::enable_if_t<std::is_integral_v<T>>>')
    program = '''// SPDX-License-Identifier: MIT AND BSD-3-Clause
// Unchanged original medium-sort method over inert numerical endpoints.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <utility>
#define __host__
#define __device__
#define C10_ALWAYS_INLINE inline
#define C10_HOST_DEVICE
#define TORCH_CHECK(cond,...) assert(cond)
#define TORCH_INTERNAL_ASSERT(cond,...) assert(cond)
#define HAS_WARP_MERGE_SORT() 1
struct dim3 {unsigned x,y,z;dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}};
namespace at {
''' + ceil + '\n' + collapse + '''
namespace cuda {namespace detail {
template<class T,class I> struct TensorInfo {T *data;I sizes[25],strides[25];int dims;
''' + contiguous + '''
};
}}
namespace native {
constexpr int64_t MAX_GRID_SIZE=65535LL;
''' + grid + '\n' + power + '''
struct MediumRadixSort {
''' + method + '''
  template<int A,int Size,int Items,class K,class V,class I> void fixed_size_sort(
      at::cuda::detail::TensorInfo<K,I> keys,I rows,I k,I stride,
      at::cuda::detail::TensorInfo<V,I> values,I value_stride,bool descending) {
    assert(stride==1 && value_stride==1 && descending);
    assert(keys.dims==values.dims && Size%Items==0);
    dim3 result;assert(getGridFromTiles(rows,result));
    std::printf("[%u,%u,%d,%d,%d,%u,%u,%u,%d,-1]\\n",rows,k,Size,Size/Items,Items,
                result.x,result.y,result.z,A);
  }
};
}}
int main() {
  unsigned rows,k;
  while(std::scanf("%u %u",&rows,&k)==2) {
    at::cuda::detail::TensorInfo<double,uint32_t> keys={};
    at::cuda::detail::TensorInfo<int64_t,uint32_t> values={};
    keys.sizes[0]=rows;keys.sizes[1]=1;keys.strides[0]=k;keys.strides[1]=1;
    auto collapsed=at::collapse_dims(keys.sizes,keys.strides,2,1);
    keys.dims=collapsed.second;keys.strides[collapsed.first]=1;
    values.dims=keys.dims;
    std::copy(keys.sizes,keys.sizes+25,values.sizes);
    std::copy(keys.strides,keys.strides+25,values.strides);
    at::native::MediumRadixSort sorter;
    if(keys.isContiguous())sorter.sort<-2>(keys,rows,k,uint32_t(1),values,uint32_t(1),true);
    else {assert(keys.dims==2);sorter.sort<2>(keys,rows,k,uint32_t(1),values,uint32_t(1),true);}
  }
}
'''
    destination = args.output.resolve()
    source = destination.with_suffix('.original.cpp')
    with source.open('x') as output:
        output.write(program)
    binary = destination.with_suffix('.original')
    command = ['g++', '-std=c++17', '-O0', str(source), '-o', str(binary)]
    compiled = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    destination.with_suffix('.compile.log').write_text(compiled.stdout)
    destination.with_suffix('.compile.exit').write_text(str(compiled.returncode) + '\n')
    compiled.check_returncode()
    native = subprocess.run([str(args.binary.resolve()), '--sort-plan-json'], check=True, text=True, stdout=subprocess.PIPE)
    cases = [json.loads(line) for line in native.stdout.splitlines()]
    assert len(cases) == 208
    query = ''.join(str(case[0]) + ' ' + str(case[1]) + '\n' for case in cases)
    original = subprocess.run([str(binary)], input=query, check=True, text=True, stdout=subprocess.PIPE)
    expected = [json.loads(line) for line in original.stdout.splitlines()]
    assert cases == expected
    report = {'schema': 1, 'upstream_commit': inventory['commit'], 'original_sha256': original_hashes,
              'host_medium_sort_geometry_matches': len(cases),
              'original_medium_sort_method_sha256': hashlib.sha256(method.encode()).hexdigest(),
              'original_power_grid_contiguous_collapse_sha256': [hashlib.sha256(x.encode()).hexdigest() for x in (power,grid,contiguous,collapse)],
              'native_binary_sha256': hashlib.sha256(args.binary.read_bytes()).hexdigest(),
              'original_binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
              'original_fixture_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'compile_command': command, 'compile_exit': compiled.returncode,
              'cases': cases, 'cuda_compiled': False, 'gpu_sort_tested': False,
              'neural_cpu_forward': False, 'actual_cub_sort': False, 'whole_algorithm_parity': False,
              'performance_parity': False}
    with destination.open('x') as output:
        json.dump(report, output, indent=2, sort_keys=True)
        output.write('\n')
    print('Original medium-sort geometry matches:', len(cases), '(HOST ONLY; NO CUDA ARITHMETIC)')


if __name__ == '__main__':
    main()
