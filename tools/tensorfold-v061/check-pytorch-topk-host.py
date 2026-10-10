#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare actual C17 top-k geometry with original HOST selectors/layouts.
No Torch import, numerical selection or CPU/GPU model execution is performed.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--typed', action='store_true', help='Include F32/F64 full-cohort geometry and original allocation extents')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    path = root / 'tools/tensorfold-v061/extract-pytorch-topk.py'
    spec = importlib.util.spec_from_file_location('topk_source', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    expected_header, extraction = module.generate(root)
    assert (root / 'kernels/cuda/topk_pinned.cuh').read_text() == expected_header
    assert json.loads((root / 'kernels/cuda/topk_pinned.json').read_text()) == extraction
    reference = root / 'third_party/pytorch-9186a08b2c-candidates'
    inventory = json.loads((reference / 'source.json').read_text())
    for name, record in inventory['files'].items():
        data = (reference / name).read_bytes()
        assert len(data) == record['bytes'] and hashlib.sha256(data).hexdigest() == record['sha256'], name
    topk = (reference / 'aten/src/ATen/native/cuda/TensorTopK.cu').read_text()
    common = (reference / 'aten/src/ATen/native/cuda/SortingCommon.cuh').read_text()
    collapse = (reference / 'aten/src/ATen/CollapseDims.h').read_text()
    ceil = (reference / 'aten/src/ATen/ceil_div.h').read_text()
    definitions = [module.definition(topk, 'int get_items_per_thread('),
                   module.definition(topk, 'bool should_use_multiblock('),
                   module.definition(common, 'inline bool getGridFromTiles(')]
    collapse_def = module.definition(collapse, 'template <typename T>\ninline std::pair<int64_t, int64_t> collapse_dims(')
    ceil_def = module.definition(ceil, 'template <typename T, typename = std::enable_if_t<std::is_integral_v<T>>>')
    block_expression = re.search(r'dim3 block\(([^\n]+)\);', topk.split('namespace sbtopk', 1)[1]).group(1)
    allocation_names = ('kthValues', 'ks_to_find', 'desired', 'counts', 'digit_cum_sum', 'withinKCounts', 'kthCounts')
    allocations = [re.search(r'auto ' + name + r'_buffer = allocator.allocate\(([^\n]+)\);', topk).group(1)
                   for name in allocation_names]
    program = '''// SPDX-License-Identifier: MIT AND BSD-3-Clause
// Original metadata selectors/layout helper with inert device attributes.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <type_traits>
#include <utility>
#define C10_ALWAYS_INLINE inline
#define C10_HOST_DEVICE
#define TORCH_CHECK(cond,...) assert(cond)
struct dim3 {unsigned x,y,z;dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}};
struct cudaDeviceProp {int multiProcessorCount,regsPerMultiprocessor,maxBlocksPerMultiProcessor;};
namespace at { namespace cuda {
static cudaDeviceProp property;
static cudaDeviceProp *getCurrentDeviceProperties() {return &property;}
} }
constexpr int BLOCK_THREADS=256,MIN_ITEMS_PER_THREAD=4,MAX_ITEMS_PER_THREAD=64;
constexpr int64_t MAX_GRID_SIZE=65535LL;
namespace at {
''' + ceil_def + '\n' + collapse_def + '\n}\nusing at::ceil_div;\n' + '\n'.join(definitions) + '''
int main() {
  unsigned n,v,k,sm,regs,blocks;
  while(std::scanf("%u %u %u %u %u %u",&n,&v,&k,&sm,&regs,&blocks)==6) {
    at::cuda::property={(int)sm,(int)regs,(int)blocks};
    bool mb=should_use_multiblock(n,v);
    int items=mb?get_items_per_thread(n,v):0;
    unsigned per_slice=mb?(unsigned)at::ceil_div((int64_t)v,(int64_t)items*256):0;
    unsigned total=mb?n*per_slice:n;
    int warp_size=32;unsigned inputSliceSize=v;
    unsigned threads=mb?256:(unsigned)(''' + block_expression + ''');
    dim3 grid;assert(getGridFromTiles(total,grid));
    uint32_t sizes[25]={n,1},strides[25]={v,1};
    auto collapsed=at::collapse_dims(sizes,strides,2,1);
    std::printf("[%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%llu]\\n",
      n,v,k,sm,regs,blocks,(unsigned)mb,threads,(unsigned)items,per_slice,total,
      grid.x,grid.y,(unsigned long long)collapsed.second);
  }
}
'''
    if args.typed:
        # Geometry is still the unchanged original selectors above. Sizes use
        # literal original allocator arguments, instantiated as float/double;
        # the packed alignment belongs to our borrowed-span facade, not Torch.
        program = program[:program.index('int main() {')]
        program += '''
template<class T> void original(unsigned n,unsigned v,unsigned k,unsigned sm,unsigned regs,unsigned blocks) {
  using Bitwise=std::conditional_t<sizeof(T)==4,uint32_t,uint64_t>;
  at::cuda::property={(int)sm,(int)regs,(int)blocks};
  bool mb=should_use_multiblock(n,v);
  int items=mb?get_items_per_thread(n,v):0;
  unsigned per_slice=mb?(unsigned)at::ceil_div((int64_t)v,(int64_t)items*256):0;
  unsigned total=mb?n*per_slice:n;
  int warp_size=32;unsigned inputSliceSize=v;
  unsigned threads=mb?256:(unsigned)(''' + block_expression + ''');
  dim3 grid;assert(getGridFromTiles(total,grid));
  uint32_t sizes[25]={n,1},strides[25]={v,1};
  auto collapsed=at::collapse_dims(sizes,strides,2,1);
  uint64_t numInputSlices=n,num_blocks=total;
  constexpr unsigned RADIX_DIGITS=256;
  const uint64_t original_bytes[]={''' + ','.join(allocations) + '''};
  uint64_t offsets[7]={},scratch=0;
  if(mb) for(unsigned i=0;i<7;++i) {
    offsets[i]=scratch;scratch=(scratch+original_bytes[i]+15u)&~uint64_t(15);
  }
  std::printf("[%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%llu,%llu,%llu,%llu",
    (unsigned)sizeof(T),n,v,k,sm,regs,blocks,(unsigned)mb,threads,(unsigned)items,per_slice,total,
    grid.x,grid.y,grid.z,(unsigned long long)collapsed.second,
    (unsigned long long)n*v*sizeof(T),(unsigned long long)n*k*sizeof(T),(unsigned long long)n*k*8);
  for(auto offset:offsets) std::printf(",%llu",(unsigned long long)offset);
  std::printf(",%llu]\\n",(unsigned long long)scratch);
}
int main() {
  unsigned width,n,v,k,sm,regs,blocks;
  while(std::scanf("%u %u %u %u %u %u %u",&width,&n,&v,&k,&sm,&regs,&blocks)==7) {
    if(width==4)original<float>(n,v,k,sm,regs,blocks);
    else {assert(width==8);original<double>(n,v,k,sm,regs,blocks);}
  }
}
'''
    destination = args.output.resolve()
    source = destination.with_suffix('.original.cpp')
    with source.open('x') as out:
        out.write(program)
    binary = destination.with_suffix('.original')
    command = ['g++', '-std=c++17', '-O0', str(source), '-o', str(binary)]
    compiled = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    destination.with_suffix('.compile.log').write_text(compiled.stdout)
    destination.with_suffix('.compile.exit').write_text(str(compiled.returncode) + '\n')
    compiled.check_returncode()
    native = subprocess.run([str(args.binary.resolve()), '--typed-plan-json' if args.typed else '--plan-json'], check=True, text=True, stdout=subprocess.PIPE)
    cases = [json.loads(line) for line in native.stdout.splitlines()]
    assert len(cases) == (2088 if args.typed else 1088)
    query = ''.join(' '.join(str(value) for value in case[:7 if args.typed else 6]) + '\n' for case in cases)
    original = subprocess.run([str(binary)], input=query, check=True, text=True, stdout=subprocess.PIPE)
    original_cases = [json.loads(line) for line in original.stdout.splitlines()]
    assert len(original_cases) == len(cases)
    for got, want in zip(cases, original_cases):
        assert got == want, (got, want)
    report = {'schema': 1, 'upstream_commit': inventory['commit'], 'host_geometry_matches': len(cases),
              'kernel_definition_preservation': extraction,
              'original_selector_sha256': [hashlib.sha256(part.encode()).hexdigest() for part in definitions],
              'original_collapse_sha256': hashlib.sha256(collapse_def.encode()).hexdigest(),
              'single_block_expression': block_expression,
              'typed_full_cohort_geometry': args.typed,
              'original_allocation_expressions': allocations if args.typed else [],
              'native_binary_sha256': hashlib.sha256(args.binary.read_bytes()).hexdigest(),
              'original_binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
              'original_fixture_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'compile_command': command, 'compile_exit': compiled.returncode,
              'cases': cases, 'cuda_compiled': False, 'gpu_topk_tested': False,
              'actual_cub_storage_query': False, 'original_weight_inference': False,
              'performance_parity': False, 'whole_algorithm_parity': False}
    with destination.open('x') as output:
        json.dump(report, output, indent=2, sort_keys=True)
        output.write('\n')
    print('Original top-k geometry matches:', len(cases), 'and unchanged numerical definitions:', len(extraction['definitions']), '(HOST/SOURCE ONLY)')


if __name__ == '__main__':
    main()
