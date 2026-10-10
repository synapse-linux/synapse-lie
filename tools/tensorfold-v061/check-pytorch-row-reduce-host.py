#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare actual C17 geometry with unchanged pinned PyTorch HOST selectors.

The fixture supplies contiguous-F32 TensorIterator metadata and explicit device
attributes. It does not import Torch, load a model or evaluate neural arithmetic.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

PIN = '9186a08b2c12b534aa935ca92e3f94834939c06a'


def definition(source, start):
    at = source.index(start)
    opened = source.index('{', at)
    depth = 1
    end = opened + 1
    while depth:
        depth += (source[end] == '{') - (source[end] == '}')
        end += 1
    if source[end:end + 1] == ';':
        end += 1
    return source[at:end]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--cxx', default='g++')
    parser.add_argument('--typed', action='store_true', help='Compare BF16 argmax/F64 max/I64 sum whole-cohort plans')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    reference = root / 'third_party/pytorch-9186a08b2c-candidates'
    inventory = json.loads((reference / 'source.json').read_text())
    assert inventory['commit'] == PIN
    for name, entry in inventory['files'].items():
        payload = (reference / name).read_bytes()
        assert len(payload) == entry['bytes'] and hashlib.sha256(payload).hexdigest() == entry['sha256'], name
    original = (reference / 'aten/src/ATen/native/cuda/Reduce.cuh').read_text()
    iterator = (reference / 'aten/src/ATen/TensorIterator.cpp').read_text()
    parts = [definition(original, 'static inline int64_t div_up('),
             definition(original, 'static inline int last_pow2('),
             definition(original, 'template <typename T>\nstruct mnt_wrapper'),
             definition(original, 'struct ReduceConfig {'),
             definition(iterator, 'void TensorIteratorBase::coalesce_dimensions()'),
             definition(iterator, 'int TensorIteratorBase::num_reduce_dims() const'),
             definition(original, 'template <typename scalar_t>\nint get_output_vec_size('),
             definition(original, 'template<typename arg_t, typename scalar_t, int vt0, int input_vec_size=vt0>\nReduceConfig setReduceConfig')]
    preamble = r'''// SPDX-License-Identifier: MIT AND BSD-3-Clause
// Extracted original PyTorch HOST metadata selectors; original notice retained
// at third_party/pytorch-9186a08b2c-candidates/LICENSE. NO MODEL FORWARD.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>
#define C10_HOST_DEVICE
#define C10_DEVICE
struct dim3 { unsigned x,y,z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };
static dim3 threadIdx,blockIdx,blockDim,gridDim;
namespace at::cuda {
struct Properties {int multiProcessorCount,maxThreadsPerMultiProcessor;};
static Properties properties;
static int warp_size() {return 32;}
static const Properties *getCurrentDeviceProperties() {return &properties;}
}
namespace c10 {
static std::vector<int> irange(int start,int end) {
  std::vector<int> values;for(int i=start;i<end;++i)values.push_back(i);return values;
}
static std::vector<int> irange(int end) {return irange(0,end);}
}
struct TensorIteratorBase {
  struct Operand {std::vector<int64_t> stride_bytes;};
  std::vector<int64_t> shape_;
  std::vector<Operand> operands_;
  bool has_coalesced_dimensions_=false;
  int64_t n,v;
  TensorIteratorBase(int64_t rows,int64_t cols):shape_{cols,rows},
    operands_{{{cols==1?4:0,4}},{{4,cols*4}}},n(rows),v(cols) {coalesce_dimensions();}
  int64_t num_output_elements() const {return n;}
  int64_t numel() const {return n*v;}
  int ntensors() const {return 2;}
  int noutputs() const {return 1;}
  int ndim() const {return (int)shape_.size();}
  int num_reduce_dims() const;
  void coalesce_dimensions();
  const std::vector<int64_t>& shape() const {return shape_;}
  const std::vector<int64_t>& strides(int arg) const {return operands_[arg].stride_bytes;}
  const void *data_ptr(int) const {return (const void *)UINT64_C(0x100000000);}
};
using TensorIterator=TensorIteratorBase;
'''
    program = preamble + '\n\n'.join(parts) + r'''
int main() {
  unsigned n,v,sm,threads;
  while(std::scanf("%u %u %u %u",&n,&v,&sm,&threads)==4) {
    at::cuda::properties={(int)sm,(int)threads};
    TensorIterator iter{n,v};
    using Pair=std::pair<float,int64_t>;
    static_assert(sizeof(Pair)==16,"Original pair layout");
    auto c=setReduceConfig<Pair,float,4>(iter);
    auto scalar=setReduceConfig<float,float,4>(iter);
    std::printf("[%u,%u,%u,%u,%d,%d,%d,%d,%d,%d,%u,%d,%d,%d,%d,%d,%d,%d,%lld,%d,%d,%d]\n",
      n,v,sm,threads,c.block_width,c.block_height,c.num_threads,c.step_input,c.step_output,
      c.ctas_per_output,c.grid().x,c.input_mult[0],c.input_mult[1],c.input_mult[2],
      c.output_mult[0],c.output_mult[1],c.vectorize_input,c.output_vec_size,
      (long long)c.global_memory_size(),c.semaphore_size(),c.shared_memory_size(),scalar.shared_memory_size());
  }
}
'''
    if args.typed:
        preamble = preamble.replace('TensorIteratorBase(int64_t rows,int64_t cols):shape_{cols,rows},\n    operands_{{{cols==1?4:0,4}},{{4,cols*4}}},n(rows),v(cols) {coalesce_dimensions();}',
            '''int outputs;
  TensorIteratorBase(int64_t rows,int64_t cols,unsigned scalar_bytes,unsigned operation):shape_{cols,rows},
    operands_{{{cols==1?8:0,8}},{{int64_t(scalar_bytes),cols*scalar_bytes}}},n(rows),v(cols),outputs(operation==1?2:1) {
      if(operation==1)operands_.insert(operands_.begin()+1,operands_.front());
      coalesce_dimensions();
    }''')
        preamble = preamble.replace('int ntensors() const {return 2;}','int ntensors() const {return outputs+1;}')
        preamble = preamble.replace('int noutputs() const {return 1;}','int noutputs() const {return outputs;}')
        # The exact original config/iterator methods remain unchanged. BF16
        # here is only a two-byte type used by sizeof in metadata selectors.
        program = preamble + '\n\n'.join(parts) + r'''
struct BF16 {uint16_t bits;};
template<class Scalar,class Acc> void original(unsigned op,unsigned n,unsigned v,unsigned sm,unsigned threads) {
  at::cuda::properties={(int)sm,(int)threads};
  TensorIterator iter{n,v,sizeof(Scalar),op};
  auto c=setReduceConfig<Acc,Scalar,4>(iter);
  auto global=c.global_memory_size();
  uint64_t semaphore_offset=(uint64_t(global)+15u)&~uint64_t(15);
  uint64_t scratch=(semaphore_offset+c.semaphore_size()+15u)&~uint64_t(15);
  std::printf("[%u,%u,%u,%u,%u,%d,%d,%d,%d,%d,%d,%u,%d,%d,%d,%d,%d,%d,%d,%u,%lld,%d,%d,%llu,%llu,%llu,%llu,%llu,%d,%d,%llu,%llu,%llu]\n",
    op,n,v,sm,threads,c.block_width,c.block_height,c.num_threads,c.step_input,c.step_output,
    c.ctas_per_output,c.grid().x,c.input_mult[0],c.input_mult[1],c.input_mult[2],
    c.output_mult[0],c.output_mult[1],c.vectorize_input,c.output_vec_size,(unsigned)sizeof(Acc),
    (long long)global,c.semaphore_size(),c.shared_memory_size(),
    (unsigned long long)n*v*sizeof(Scalar),(unsigned long long)(op==0?0:uint64_t(n)*8),
    (unsigned long long)(op==2?0:uint64_t(n)*8),(unsigned long long)semaphore_offset,(unsigned long long)scratch,
    iter.num_reduce_dims(),iter.ndim()-iter.num_reduce_dims(),(unsigned long long)sizeof(Scalar),8ull,
    (unsigned long long)v*sizeof(Scalar));
}
int main() {
  unsigned op,n,v,sm,threads;
  while(std::scanf("%u %u %u %u %u",&op,&n,&v,&sm,&threads)==5) {
    if(op==0)original<BF16,std::pair<float,int64_t>>(op,n,v,sm,threads);
    else if(op==1)original<double,std::pair<double,int64_t>>(op,n,v,sm,threads);
    else {assert(op==2);original<int64_t,int64_t>(op,n,v,sm,threads);}
  }
}
'''
        program = program.replace('#include <cstdlib>','#include <cstdlib>\n#include <cassert>')
    destination = args.output.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = destination.with_suffix('.original.cpp')
    with source.open('x') as output:
        output.write(program)
    binary = destination.with_suffix('.original')
    compile_command = [args.cxx, '-std=c++17', '-O0', '-fno-fast-math', '-ffp-contract=off',
                       str(source), '-o', str(binary)]
    compiled = subprocess.run(compile_command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    destination.with_suffix('.compile.log').write_text(compiled.stdout)
    destination.with_suffix('.compile.exit').write_text(str(compiled.returncode) + '\n')
    compiled.check_returncode()
    native = subprocess.run([str(args.binary.resolve()), '--plan-json'], check=True,
                            stdout=subprocess.PIPE, text=True)
    cases = [json.loads(line) for line in native.stdout.splitlines()]
    assert len(cases) == (2060 if args.typed else 960)
    query = ''.join(' '.join(str(value) for value in case[:5 if args.typed else 4]) + '\n' for case in cases)
    compared = subprocess.run([str(binary)], input=query, check=True,
                              stdout=subprocess.PIPE, text=True)
    expected = [json.loads(line) for line in compared.stdout.splitlines()]
    assert len(cases) == len(expected)
    for got, want in zip(cases, expected):
        assert got == want, (got, want)
    report = {
        'schema': 1, 'upstream_commit': PIN, 'host_geometry_matches': len(cases),
        'original_definition_sha256': [hashlib.sha256(part.encode()).hexdigest() for part in parts],
        'original_fixture_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'original_binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
        'native_binary_sha256': hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        'compile_command': compile_command, 'compile_exit': compiled.returncode,
        'columns': sorted({case[2 if args.typed else 1] for case in cases}),
        'cohort_rows': sorted({case[1 if args.typed else 0] for case in cases}),
        'device_attributes': sorted({tuple(case[3:5] if args.typed else case[2:4]) for case in cases}),
        'typed_bf16_f64_i64': args.typed,
        'cases': cases, 'cuda_compiled': False, 'gpu_arithmetic_tested': False,
        'original_weight_inference': False, 'performance_parity': False,
        'whole_algorithm_parity': False,
    }
    with destination.open('x') as output:
        json.dump(report, output, indent=2, sort_keys=True)
        output.write('\n')
    print('Original pinned HOST geometry matches:', len(cases), '(NO CUDA ARITHMETIC)')


if __name__ == '__main__':
    main()
