#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare C17 sort choices/geometry against original HOST source.

Small/medium original methods change CUDA launch syntax only to inert endpoint
calls carrying grid/block. The large original branch selector is unchanged;
its endpoints record original fill geometry/segment-bit expressions. No CUB
query/sort, tensor payload access or neural CPU forward is executed.
"""
import argparse,hashlib,importlib.util,json,re,subprocess
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--binary',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 root=Path(__file__).resolve().parents[2];ref=root/'third_party/pytorch-9186a08b2c-candidates'
 spec=importlib.util.spec_from_file_location('extract',root/'tools/tensorfold-v061/extract-pytorch-topk.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 inventory=json.loads((ref/'source.json').read_text());sources={};hashes={}
 for name in ('native/cuda/Sort.cu','native/cuda/SortStable.cu','native/cuda/SortingCommon.cuh','cuda/detail/KernelUtils.h','cuda/detail/TensorInfo.cuh','CollapseDims.h','ceil_div.h'):
  full='aten/src/ATen/'+name;raw=(ref/full).read_bytes();h=hashlib.sha256(raw).hexdigest();assert h==inventory['files'][full]['sha256'];sources[name]=raw.decode();hashes[full]=h
 sort=sources['native/cuda/Sort.cu'];stable=sources['native/cuda/SortStable.cu'];common=sources['native/cuda/SortingCommon.cuh']
 snippets={}
 def take(key,text,needle):
  snippets[key]=m.definition(text,needle);return snippets[key]
 ceil=take('ceil',sources['ceil_div.h'],'template <typename T, typename = std::enable_if_t<std::is_integral_v<T>>>')
 collapse=take('collapse',sources['CollapseDims.h'],'template <typename T>\ninline std::pair<int64_t, int64_t> collapse_dims(')
 contiguous=take('contiguous',sources['cuda/detail/TensorInfo.cuh'],'__host__ __device__ inline bool isContiguous() const')
 grid=take('grid',common,'inline bool getGridFromTiles(');power=take('power',common,'inline uint64_t nextHighestPowerOf2(')
 blocks=take('blocks',sources['cuda/detail/KernelUtils.h'],'inline int GET_BLOCKS(')
 occupancy=take('occupancy',sort,'template <typename T>\nstatic int minimum_grid_for_occupancy(')
 has_nan=take('has_nan',sort,'template <typename T>\nconstexpr bool has_nan()')
 small=take('small',sort,'struct SmallBitonicSort {');warp=take('warp',sort,'template <int sort_size, int WARP_SIZE>\nstruct WarpMergeSort {');medium=take('medium',sort,'struct MediumRadixSort {')
 inplace=take('inplace_selector',sort,'void sortKeyValueInplace(')
 begin=stable.index('          if (nsegments == 1 ||');end=stable.index('          remaining -= n;',begin)
 branch=stable[begin:end];snippets['large_selector']=branch
 segment_begin=stable.index('  int64_t segment_bits = std::max<int64_t>');segment_end=stable.index(';',segment_begin)+1
 segment=stable[segment_begin:segment_end];snippets['segment_bits']=segment
 def launch_endpoint(text):
  return re.sub(r'<<<grid, block, 0, stream>>>\s*\(', '(grid,block,',text)
 program=r'''// SPDX-License-Identifier: MIT AND BSD-3-Clause
// Original metadata selectors over inert endpoints. NO CUDA arithmetic.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <type_traits>
#include <utility>
#define __host__
#define __device__
#define C10_ALWAYS_INLINE inline
#define C10_HOST_DEVICE
#define C10_WARP_SIZE 32
#define HAS_WARP_MERGE_SORT() 1
#define TORCH_CHECK(cond,...) assert(cond)
#define TORCH_INTERNAL_ASSERT(cond,...) assert(cond)
#define C10_CUDA_CHECK(expr) assert((expr)==0)
#define C10_CUDA_KERNEL_LAUNCH_CHECK() ((void)0)
struct dim3 {unsigned x,y,z;dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}};
struct TensorBase {unsigned rows,columns;unsigned size(int)const{return columns;}};
namespace c10 {template<class T>struct is_complex {static constexpr bool value=false;};struct BFloat16{};struct Half{};}
static unsigned requested_grid,requested_width,kind,sort_size,bx,by,gx,gy,gz,segment_bits;
static int key_dims;
template<class T>int cudaOccupancyMaxPotentialBlockSize(int *grid,int *block,T,int,int){*grid=requested_grid;*block=0;return 0;}
namespace at {
''' + ceil+'\n'+collapse+r'''
template<class T>struct numeric_limits {static T lower_bound(){return -std::numeric_limits<T>::infinity();}static T upper_bound(){return std::numeric_limits<T>::infinity();}};
namespace cuda {
inline void *getCurrentCUDAStream(){return nullptr;}
inline int warp_size(){return 32;}
namespace detail {
template<class T,class I>struct TensorInfo {T *data;I sizes[25],strides[25];int dims;
''' + contiguous+r'''
};
constexpr int CUDA_NUM_THREADS=1024;
''' + blocks+r'''
}}
namespace native {
constexpr int64_t MAX_GRID_SIZE=65535LL;
''' + grid+'\n'+power+'\n'+occupancy+'\n'+has_nan+r'''
template<class T,bool NaN=false>struct LTOp{};
template<class T,bool NaN=false>struct GTOp{};
template<int A,int B,int X,int Y,class K,class V,class Comp,class I>
void bitonicSortKVInPlace(dim3 grid,dim3 block,at::cuda::detail::TensorInfo<K,I>,I,I,I,at::cuda::detail::TensorInfo<V,I>,I,Comp) {
 kind=1;sort_size=32;bx=block.x;by=block.y;gx=grid.x;gy=grid.y;gz=grid.z;key_dims=A;
}
template<int A,int B,int Size,int Y,class K,class V,class Comp,class I,int W>
void warpMergeSortKVInPlace(dim3 grid,dim3 block,at::cuda::detail::TensorInfo<K,I>,I,I,I,at::cuda::detail::TensorInfo<V,I>,I,Comp,K) {
 kind=2;sort_size=Size;bx=block.x;by=block.y;gx=grid.x;gy=grid.y;gz=grid.z;key_dims=A;
}
template<int A,int B,int X,int Items,class K,class V,class I>
void radixSortKVInPlace(dim3 grid,dim3,at::cuda::detail::TensorInfo<K,I>,I,I,I,at::cuda::detail::TensorInfo<V,I>,I,bool) {
 kind=3;sort_size=X*Items;bx=X;by=1;gx=grid.x;gy=grid.y;gz=grid.z;key_dims=A;
}
''' + launch_endpoint(small)+'\n'+launch_endpoint(warp)+'\n'+launch_endpoint(medium)+r'''
template<class T,class S>void run_sort(S sorter,const TensorBase &t,bool descending) {
 at::cuda::detail::TensorInfo<T,uint32_t> keys={};
 at::cuda::detail::TensorInfo<int64_t,uint32_t> ids={};
 keys.sizes[0]=t.rows;keys.sizes[1]=1;keys.strides[0]=t.columns;keys.strides[1]=1;
 auto collapsed=at::collapse_dims(keys.sizes,keys.strides,2,1);keys.dims=collapsed.second;keys.strides[collapsed.first]=1;
 ids.dims=keys.dims;std::copy(keys.sizes,keys.sizes+25,ids.sizes);std::copy(keys.strides,keys.strides+25,ids.strides);
 if(keys.isContiguous())sorter.template sort<-2>(keys,t.rows,t.columns,uint32_t(1),ids,uint32_t(1),descending);
 else sorter.template sort<2>(keys,t.rows,t.columns,uint32_t(1),ids,uint32_t(1),descending);
}
template<class S>void sortCommon(S sorter,const TensorBase &keys,const TensorBase &,int,bool descending) {
 if(requested_width==4)run_sort<float>(sorter,keys,descending);else run_sort<double>(sorter,keys,descending);
}
''' + inplace+r'''
void segmented_sort_large_segments(int64_t,int64_t nsort,int64_t,bool,const void*,void*,void*) {
 kind=4;bx=at::cuda::detail::CUDA_NUM_THREADS;by=1;gx=at::cuda::detail::GET_BLOCKS(nsort);gy=gz=1;
}
void segmented_sort_pairs_by_full_sort(int64_t nsegments,int64_t nsort,int64_t,bool,const void*,void*,void*) {
''' + segment+r'''
 kind=5;::segment_bits=segment_bits;bx=at::cuda::detail::CUDA_NUM_THREADS;by=1;gx=at::cuda::detail::GET_BLOCKS(nsort*nsegments);gy=gz=1;
}
void segmented_sort_pairs(int64_t nsegments,int64_t nsort,int64_t,bool,const void*,void*,void*) {
 kind=6;bx=at::cuda::detail::CUDA_NUM_THREADS;by=1;gx=at::cuda::detail::GET_BLOCKS(nsort*nsegments);gy=gz=1;
}
void large_selector(int64_t nsegments,int64_t nsort,int64_t n) {
 bool descending=true;const void *self_ptr=nullptr;void *values_ptr=nullptr,*indices_ptr=nullptr;
''' + branch+r'''
}
}}
int main() {
 unsigned rows,columns;
 while(std::scanf("%u %u %u %u",&rows,&columns,&requested_width,&requested_grid)==4) {
  kind=sort_size=bx=gx=segment_bits=0;by=gy=gz=1;key_dims=rows==1?-2:2;
  TensorBase t{rows,columns};
  if(columns<=4096)at::native::sortKeyValueInplace(t,t,1,true,false);
  else at::native::large_selector(rows,columns,(int64_t)rows*columns);
  std::printf("[%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%d,-1]\n",rows,columns,requested_width,requested_grid,kind,sort_size,bx,by,gx,gy,gz,segment_bits,key_dims);
 }
}
'''
 destination=a.output.resolve();source=destination.with_suffix('.original.cpp');source.write_text(program);binary=destination.with_suffix('.original')
 command=['g++','-std=c++17','-O0',str(source),'-o',str(binary)];run=subprocess.run(command,capture_output=True,text=True)
 destination.with_suffix('.compile.log').write_text(run.stdout+run.stderr);destination.with_suffix('.compile.exit').write_text(str(run.returncode)+'\n');run.check_returncode()
 native=subprocess.run([str(a.binary.resolve()),'--plan-json'],capture_output=True,text=True,check=True);cases=[json.loads(line) for line in native.stdout.splitlines()]
 query=''.join(' '.join(map(str,c[:4]))+'\n' for c in cases);run=subprocess.run([str(binary)],input=query,capture_output=True,text=True,check=True)
 expected=[json.loads(line) for line in run.stdout.splitlines()];actual=[c[:14] for c in cases]
 assert actual==expected,[(i,x,y) for i,(x,y) in enumerate(zip(actual,expected)) if x!=y][:3]
 report={'schema':1,'upstream_commit':inventory['commit'],'original_source_sha256':hashes,'original_definition_sha256':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in snippets.items()},'original_compile_argv':command,'compile_exit':0,'geometry_matches':len(cases),'native_binary_sha256':hashlib.sha256(a.binary.read_bytes()).hexdigest(),'original_binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'original_fixture_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'scope':'All original algorithm selectors, small/medium launch geometry and large fill geometry/segment bits. Scratch byte counts are outside this independent comparison. Occupancy/CUB are inert HOST endpoints.','cases':actual,'cuda_compiled':False,'gpu_sort_tested':False,'neural_cpu_forward':False,'whole_algorithm_parity':False,'performance_parity':False}
 with destination.open('x') as file:json.dump(report,file,indent=2,sort_keys=True);file.write('\n')
 print('Original all-sort metadata matches:',len(cases),'(HOST ONLY; NO CUDA ARITHMETIC)')
if __name__=='__main__':main()
