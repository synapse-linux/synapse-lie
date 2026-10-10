#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare actual C17 gather metadata/top-k order to unchanged original source.

Compiles original TensorIterator reorder/coalesce/32-bit methods, original
OffsetCalculator and original sorted top-k control against inert HOST facades.
Tensor payload, CUDA kernels, allocations and CUB are never evaluated. This is
independent metadata/order evidence only, not numerical or engine acceptance.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gather', type=Path, required=True)
    parser.add_argument('--order', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    ref = root / 'third_party/pytorch-9186a08b2c-candidates'
    inventory = json.loads((ref / 'source.json').read_text())
    spec = importlib.util.spec_from_file_location('extract', root / 'tools/tensorfold-v061/extract-pytorch-topk.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    assert inventory['commit'] == original.PIN
    hashes, definitions = {}, {}

    def take(path, needle, nvidia=False):
        full = 'aten/src/ATen/' + path
        raw = (ref / full).read_bytes()
        h = hashlib.sha256(raw).hexdigest()
        assert h == inventory['files'][full]['sha256']
        hashes[full] = h
        text = raw.decode()
        if nvidia:
            text = text[text.index('#else'):]
        result = original.definition(text, needle)
        definitions[needle] = hashlib.sha256(result.encode()).hexdigest()
        return result

    reorder = take('TensorIterator.cpp', 'void TensorIteratorBase::reorder_dimensions()')
    coalesce = take('TensorIterator.cpp', 'void TensorIteratorBase::coalesce_dimensions()')
    indexing = take('TensorIterator.cpp', 'bool TensorIteratorBase::can_use_32bit_indexing() const')
    offsets = take('cuda/detail/OffsetCalculator.cuh', 'template <int NARGS, typename index_t = uint32_t, bool signed_strides = false>')
    divider = '\n'.join(take('cuda/detail/IntegerDivider.cuh', n) for n in (
        'template <typename Value>\nstruct DivMod', 'template <typename Value>\nstruct IntDivider',
        'template <>\nstruct IntDivider<unsigned int>'))
    fast = take('native/cuda/IndexKernelUtils.h', 'template<int alignment>\ninline bool fast_gather_kernel_eligible(')
    threads = take('native/cuda/thread_constants.h', 'constexpr uint32_t num_threads()', True)
    work = take('native/cuda/thread_constants.h', 'constexpr int thread_work_size()', True)
    topk = take('native/cuda/TensorTopK.cpp', 'TORCH_IMPL_FUNC(topk_out_cuda)')
    sort_selector = take('native/cuda/TensorTopK.cpp', 'bool should_use_sort(')
    small = take('native/cuda/Sort.h', 'inline bool should_use_small_sort(')
    program = r'''// SPDX-License-Identifier: MIT AND BSD-3-Clause
// Unchanged original metadata/control methods; inert HOST endpoints only.
#include <algorithm>
#include <array>
#include <cassert>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <type_traits>
#include <vector>
#define C10_HOST_DEVICE
#define C10_WARP_SIZE 32
#define TORCH_CHECK(cond,...) assert(cond)
#define TORCH_IMPL_FUNC(name) void name
namespace c10 {
template<class T>std::vector<T> irange(T end) {std::vector<T> v(end);std::iota(v.begin(),v.end(),0);return v;}
template<class T>std::vector<T> irange(T begin,T end) {std::vector<T> v(end-begin);std::iota(v.begin(),v.end(),begin);return v;}
}
struct Operand {std::vector<int64_t> stride_bytes;bool will_resize=false,is_output=false;};
struct TensorIteratorBase {
    std::vector<int64_t> shape_;std::vector<int> perm_;std::vector<Operand> operands_;
    bool enforce_linear_iteration_=false,is_reduction_=false,has_coalesced_dimensions_=false;
    int ndim()const{return shape_.size();}int ntensors()const{return operands_.size();}
    int64_t numel()const{int64_t n=1;for(auto x:shape_)n*=x;return n;}
    int64_t element_size(int)const{return 8;}
    const std::vector<int64_t>& shape()const{return shape_;}
    const std::vector<int64_t>& strides(int arg)const{return operands_[arg].stride_bytes;}
    void permute_dimensions(const std::vector<int>& p) {
        auto old=shape_;for(int d=0;d<ndim();++d)shape_[d]=old[p[d]];
        for(auto& op:operands_) {auto old_stride=op.stride_bytes;for(int d=0;d<ndim();++d)op.stride_bytes[d]=old_stride[p[d]];}
    }
    void reorder_dimensions();void coalesce_dimensions();bool can_use_32bit_indexing()const;
};
''' + reorder + '\n' + coalesce + '\n' + indexing + r'''
namespace at {namespace cuda {namespace detail {
''' + divider + r'''
}}}
constexpr int MAX_DIMS=25;
''' + offsets + '\n' + threads + '\n' + work + r'''
namespace at {namespace native {
using TensorIterator=::TensorIteratorBase;
namespace memory {
// Alignment cannot change the false last-dim eligibility result: the original
// index-stride check short-circuits before either inert alignment endpoint.
inline int get_alignment(size_t){assert(false);return 16;}
inline int get_alignment(char*){assert(false);return 16;}
}
''' + fast + r'''
}}
static std::vector<int> flow;
struct Tensor {
    unsigned rows,columns;int identity;
    int64_t numel()const{return (int64_t)rows*columns;}
    int64_t size(int64_t)const{return columns;}
    Tensor gather(int64_t dim,const Tensor& indices)const {
        assert(identity==2 && indices.identity==4 && dim==1);flow.push_back(3);return Tensor{rows,columns,5};
    }
    void copy_(const Tensor& src)const {
        assert((identity==2 && src.identity==5)||(identity==1 && src.identity==3));flow.push_back(identity==2?4:5);
    }
};
using TensorBase=Tensor;
struct TensorArg {const Tensor& tensor;const char *name;int position;};
static void checkAllSameGPU(const char*,std::initializer_list<TensorArg> args) {
    assert(args.size()==3);
}
namespace at {
static int64_t maybe_wrap_dim(int64_t dim,const Tensor&) {assert(dim==1);return dim;}
static Tensor empty_like(const Tensor& input) {return Tensor{input.rows,input.columns,input.identity==2?4:3};}
namespace cuda {
static void sort_outf(const Tensor& values,bool stable,int64_t dim,bool,const Tensor& sorted,const Tensor& indices) {
    assert(values.identity==1 && !stable && dim==1 && sorted.identity==3 && indices.identity==4);flow.push_back(2);
}
}
namespace native {
''' + sort_selector + '\n' + small + r'''
static void topk_out_with_sort(const Tensor&,int64_t,int64_t,bool,const Tensor&,const Tensor&) {assert(false);}
static void launch_gather_topk_kernel(const Tensor& self,int64_t k,int64_t dim,bool,const Tensor& values,const Tensor& indices) {
    assert(self.identity==0 && values.identity==1 && indices.identity==2 && values.columns==k && dim==1);flow.push_back(1);
}
static void sortKeyValueInplace(const Tensor& values,const Tensor& indices,int64_t dim,bool) {
    assert(indices.identity==2 && dim==1);if(values.columns>1)flow.push_back(2);
}
''' + topk + r'''
}}
int main() {
    unsigned mode,rows,source,columns,width,largest;
    while(std::scanf("%u",&mode)==1) {
        if(mode==0) {
            assert(std::scanf("%u %u %u",&rows,&source,&columns)==3);
            TensorIteratorBase t;t.shape_={rows,columns};t.operands_={
                {{(int64_t)columns*8,8},false,true},{{(int64_t)source*8,0},false,false},{{(int64_t)columns*8,8},false,false}};
            t.reorder_dimensions();t.coalesce_dimensions();assert(t.can_use_32bit_indexing());
            assert(!at::native::fast_gather_kernel_eligible<16>(t,(char*)16,(char*)32,8,8));
            const int64_t *strides[]={t.strides(0).data(),t.strides(1).data(),t.strides(2).data()};
            OffsetCalculator<3> calc(t.ndim(),t.shape().data(),strides);
            uint32_t n=(uint32_t)t.numel();
            for(uint32_t i:{0u,n/2,n-1}) {
                auto o=calc.get(i);assert(o[0]==i*8 && o[2]==i*8 && o[1]==(i/columns)*(uint64_t)source*8);
            }
            std::printf("[%u,%u,%u,%d,%u,%d,%llu,%llu,%llu,%llu,%llu",rows,source,columns,t.ndim(),num_threads(),thread_work_size(),
                (unsigned long long)((t.numel()+num_threads()*thread_work_size()-1)/(num_threads()*thread_work_size())),
                (unsigned long long)t.numel(),(unsigned long long)rows*source*8,(unsigned long long)t.numel()*8,(unsigned long long)t.numel()*8);
            for(int d=0;d<2;++d)std::printf(",%lld",(long long)(d<t.ndim()?t.shape()[d]:0));
            for(int arg=0;arg<3;++arg)for(int d=0;d<2;++d)std::printf(",%lld",(long long)(d<t.ndim()?t.strides(arg)[d]:0));
            std::puts("]");
        } else {
            assert(mode==1 && std::scanf("%u %u %u %u %u",&rows,&source,&columns,&width,&largest)==5);flow.clear();
            Tensor input{rows,source,0},values{rows,columns,1},indices{rows,columns,2};
            at::native::topk_out_cuda(input,columns,1,largest,true,values,indices);
            std::printf("[%u,%u,%u,%u,%u,[",rows,source,columns,width,largest);
            for(size_t i=0;i<flow.size();++i)std::printf("%s%d",i?",":"",flow[i]);std::puts("]]");
        }
    }
}
'''
    destination = args.output.resolve()
    fixture = destination.with_suffix('.original.cpp')
    with fixture.open('x') as file:
        file.write(program)
    binary = destination.with_suffix('.original')
    command = ['g++', '-std=c++17', '-O0', str(fixture), '-o', str(binary)]
    result = subprocess.run(command, capture_output=True, text=True)
    destination.with_suffix('.compile.command.json').write_text(json.dumps({'argv': command}, indent=2) + '\n')
    destination.with_suffix('.compile.log').write_text(result.stdout + result.stderr)
    destination.with_suffix('.compile.exit').write_text(str(result.returncode) + '\n')
    result.check_returncode()
    gather = subprocess.run([str(args.gather.resolve()), '--plan-json'], capture_output=True, text=True)
    order = subprocess.run([str(args.order.resolve()), '--flow-json'], capture_output=True, text=True)
    for name, run in (('native-gather', gather), ('native-order', order)):
        destination.with_suffix('.' + name + '.log').write_text(run.stdout + run.stderr)
        destination.with_suffix('.' + name + '.exit').write_text(str(run.returncode) + '\n')
        run.check_returncode()
    cases = [json.loads(line) for line in gather.stdout.splitlines()]
    flows = [json.loads(line) for line in order.stdout.splitlines()]
    query = ''.join('0 ' + ' '.join(map(str, c[:3])) + '\n' for c in cases)
    query += ''.join('1 ' + ' '.join(map(str, c[:5])) + '\n' for c in flows)
    result = subprocess.run([str(binary)], input=query, capture_output=True, text=True)
    destination.with_suffix('.query.txt').write_text(query)
    destination.with_suffix('.original.log').write_text(result.stdout + result.stderr)
    destination.with_suffix('.original.exit').write_text(str(result.returncode) + '\n')
    result.check_returncode()
    actual = cases + flows
    expected = [json.loads(line) for line in result.stdout.splitlines()]
    assert actual == expected, [(i, x, y) for i, (x, y) in enumerate(zip(actual, expected)) if x != y][:3]
    report = {'schema': 1, 'upstream_commit': original.PIN, 'original_source_sha256': hashes,
              'original_definition_sha256': definitions, 'geometry_matches': len(cases),
              'order_matches': len(flows), 'original_offset_probes': len(cases) * 3,
              'original_fixture_sha256': hashlib.sha256(fixture.read_bytes()).hexdigest(),
              'original_binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
              'native_gather_sha256': hashlib.sha256(args.gather.read_bytes()).hexdigest(),
              'native_order_sha256': hashlib.sha256(args.order.read_bytes()).hexdigest(),
              'scope': 'Unchanged original HOST iterator metadata, byte-offset probes, ineligible fast path and top-k submit/copy order with inert endpoints only',
              'cases': cases, 'flows': flows, 'cuda_compiled': False, 'gpu_arithmetic_tested': False,
              'main_sampler_selected': False, 'whole_algorithm_parity': False, 'performance_parity': False}
    with destination.open('x') as file:
        json.dump(report, file, sort_keys=True, indent=2)
        file.write('\n')
    print('Original gather metadata:', len(cases), 'top-k orders:', len(flows), '(HOST ONLY; NO CUDA ARITHMETIC)')


if __name__ == '__main__':
    main()
