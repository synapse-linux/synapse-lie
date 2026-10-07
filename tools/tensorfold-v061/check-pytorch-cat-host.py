#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare C17 cat dispatch to unchanged original parallel_cat HOST control.

Compiles original selectors/metadata/control against inert launch endpoints.
Only launch binding syntax is replaced; no CUDA/tensor payload is evaluated.
The original signed32 ELEMENT indexing predicate is compiled independently.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--native',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=Path(__file__).resolve().parents[2];out=args.output.resolve();out.mkdir()
    spec=importlib.util.spec_from_file_location('original',root/'tools/tensorfold-v061/extract-pytorch-topk.py')
    original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    ref=root/'third_party/pytorch-9186a08b2c-candidates';inventory=json.loads((ref/'source.json').read_text());assert inventory['commit']==original.PIN
    sources={};definitions={}
    def take(path,needle,until=None):
        name='aten/src/ATen/'+path;raw=(ref/name).read_bytes();h=hashlib.sha256(raw).hexdigest();assert h==inventory['files'][name]['sha256'];sources[name]=h
        text=raw.decode()
        if until:
            start=text.index(needle);body=text[start:text.index(until,start)].rstrip()
        else:body=original.definition(text,needle)
        definitions[needle]=hashlib.sha256(body.encode()).hexdigest();return body
    shape='native/cuda/Shape.cu'
    opaque=take(shape,'template <unsigned N> struct alignas(N) OpaqueType')
    types='\n'.join(take(shape,n) for n in ('template<typename IndexType, unsigned int MaxDims>\nstruct TensorSizeStride',
        'template <typename T, typename IndexType, int n, int stride_size>\nstruct CatArrInputTensorMetadata'))
    grid=take(shape,'inline bool getCatGrid(')
    contig_grid=take(shape,'template<typename T, int aligned_vec_load_bytes>\ninline std::tuple<dim3, dim3> getCatGridContig(')
    aligned=take(shape,'inline bool is_aligned_vec4(')
    alignment=take('native/cuda/MemoryAccess.cuh','template <typename T>\n__inline__ size_t get_alignment(')
    indexing=take('native/IndexingUtils.cpp','bool canUse32BitIndexMath(')
    parallel=take(shape,'template <typename scalar_t, int batch_size, int stride_size>\nvoid parallel_cat(')
    # The CUDA launch expression supplies geometry to inert HOST endpoints.
    # Preserve the original metadata/control body, including macro continuations.
    launch_replacements=[]
    def bind(match):
        raw=match.group(1);clean=raw.replace('\\\n',' ').strip()
        assert re.fullmatch(r'catGrid\s*,\s*applyBlock\s*,\s*0\s*,\s*stream\.stream\(\)',clean),clean
        launch_replacements.append(raw)
        return '(i, batchCounter, max_elements_per_tensor, catGrid, applyBlock,'
    parallel=re.sub(r'<<<(.*?)>>>\(',bind,parallel,flags=re.S)
    assert len(launch_replacements)==5
    program=r'''// SPDX-License-Identifier: MIT AND BSD-3-Clause
// Original cat HOST control; inert endpoints, no tensor/CUDA math.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <tuple>
#include <vector>
#define __device__
#define TORCH_CHECK(cond,...) assert(cond)
#define C10_CUDA_KERNEL_LAUNCH_CHECK()
struct dim3 {unsigned int x,y,z;dim3(unsigned int a=1,unsigned int b=1,unsigned int c=1):x(a),y(b),z(c){}};
struct alignas(16) int4 {int x,y,z,w;};
template<class T>auto ceil_div(T a,T b){return a/b+(a%b!=0);}
namespace c10 {using SymInt=int64_t;enum class MemoryFormat {Contiguous,ChannelsLast,ChannelsLast3d};
template<class I>int64_t multiply_integers(I begin,I end){int64_t n=1;for(;begin!=end;++begin)n*=*begin;return n;}}
static unsigned sm;
namespace at {namespace cuda {
struct Props {unsigned multiProcessorCount;};
static Props props;static const Props *getCurrentDeviceProperties(){props.multiProcessorCount=sm;return &props;}
struct CUDAStream {void *stream()const{return nullptr;}};
static CUDAStream getCurrentCUDAStream(){return {};}
}}
struct Tensor {
    std::array<int64_t,2> shape,stride_;uintptr_t pointer;
    int64_t numel()const{return shape[0]*shape[1];}int dim()const{return 2;}
    int64_t size(int i)const{return shape[i];}int64_t stride(int i)const{return stride_[i];}
    int64_t sym_numel()const{return numel();}int64_t sym_size(int i)const{return size(i);}int64_t sym_stride(int i)const{return stride(i);}
    const auto& sizes()const{return shape;}const auto& strides()const{return stride_;}
    const void *const_data_ptr()const{return (const void*)pointer;}void *mutable_data_ptr()const{return (void*)pointer;}
};
using TensorBase=Tensor;
struct Entry {Tensor value;const Tensor& get()const{return value;}};
using MaterializedITensorListRef=std::vector<Entry>;
static std::vector<std::array<uint32_t,14>> records;
static unsigned current_scalar;
namespace at {namespace native {namespace memory {
'''+alignment+r'''
}}}
constexpr int CAT_ARRAY_MAX_INPUT_DIMS=4,CAT_ARRAY_BATCH_SIZE=128,ALIGNED_VEC_LOAD_BYTES_16=16,ALIGNED_VEC_LOAD_BYTES_8=8;
'''+opaque+'\n'+types+'\n'+indexing+'\n'+grid+'\n'+contig_grid+'\n'+aligned+r'''
template<int Kind,int D,int B,int S,class T,class U>
static void record(unsigned first,unsigned count,unsigned maximum,dim3 g,dim3 b,CatArrInputTensorMetadata<T,U,B,S> inputs,TensorSizeStride<U,4> output,U stride) {
    records.push_back({first,count,inputs.offset[0],Kind,g.x,g.y,b.x,maximum,D,Kind==0?stride:0,
        output.tensorSize[0],output.tensorSize[1],output.tensorStride[0],output.tensorStride[1]});
}
template<class T,class U,int D,int B,int S>
static void CatArrayBatchedCopy(unsigned first,unsigned count,unsigned maximum,dim3 g,dim3 b,T*,CatArrInputTensorMetadata<T,U,B,S> m,TensorSizeStride<U,4> o,int,U s){record<3,D,B,S>(first,count,maximum,g,b,m,o,s);}
template<class T,class U,int D,int B,int S>
static void CatArrayBatchedCopy_contig(unsigned first,unsigned count,unsigned maximum,dim3 g,dim3 b,T*,CatArrInputTensorMetadata<T,U,B,S> m,TensorSizeStride<U,4> o,int,U s){record<2,D,B,S>(first,count,maximum,g,b,m,o,s);}
template<class T,class U,int D,int B,int S,int A,int V>
static void CatArrayBatchedCopy_vectorized(unsigned first,unsigned count,unsigned maximum,dim3 g,dim3 b,char*,CatArrInputTensorMetadata<T,U,B,S> m,TensorSizeStride<U,4> o,int,U s){record<0,D,B,S>(first,count,maximum,g,b,m,o,s);}
template<class T,class U,int D,int B,int S,int A>
static void CatArrayBatchedCopy_alignedK_contig(unsigned first,unsigned count,unsigned maximum,dim3 g,dim3 b,T*,CatArrInputTensorMetadata<T,U,B,S> m,TensorSizeStride<U,4> o,int,U s){record<1,D,B,S>(first,count,maximum,g,b,m,o,s);}
'''+parallel+r'''
template<class T>void execute(const Tensor& result,const MaterializedITensorListRef& inputs,int dim,bool contiguous) {
    if(!result.numel())return;
    if(contiguous)parallel_cat<T,128,1>(result,inputs,dim,2,c10::MemoryFormat::Contiguous);
    else parallel_cat<T,64,64>(result,inputs,dim,2,c10::MemoryFormat::Contiguous);
}
int main() {
    unsigned dim,count;unsigned long long pointer;
    while(std::scanf("%u %u %u %u %llu",&current_scalar,&dim,&count,&sm,&pointer)==5) {
        Tensor result{{0,0},{0,1},(uintptr_t)pointer};MaterializedITensorListRef inputs;records.clear();
        bool contiguous=true;uint64_t total=0;
        for(unsigned i=0;i<count;++i) {
            unsigned rows,cols,broadcast;unsigned long long p;assert(std::scanf("%u %u %u %llu",&rows,&cols,&broadcast,&p)==4);
            Tensor t{{rows,cols},{broadcast?0:(cols?cols:1),1},(uintptr_t)p};assert(canUse32BitIndexMath(t,INT32_MAX));
            inputs.push_back({t});total+=dim?cols:rows;
            if(rows>1 && cols && broadcast)contiguous=false;
        }
        result.shape={dim?inputs[0].get().size(0):(int64_t)total,dim?(int64_t)total:inputs[0].get().size(1)};result.stride_[0]=result.shape[1];
        assert(canUse32BitIndexMath(result,INT32_MAX));
        switch(current_scalar){case 2:execute<OpaqueType<2>>(result,inputs,dim,contiguous);break;case 4:execute<OpaqueType<4>>(result,inputs,dim,contiguous);break;case 8:execute<OpaqueType<8>>(result,inputs,dim,contiguous);break;default:assert(false);}
        std::putchar('[');
        for(size_t r=0;r<records.size();++r){std::printf("%s[",r?",":"");for(size_t i=0;i<14;++i)std::printf("%s%u",i?",":"",records[r][i]);std::putchar(']');}
        std::puts("]");
    }
}
'''
    fixture=out/'cat.original.cpp';fixture.write_text(program);binary=out/'cat.original';command=['g++','-std=c++17','-O0',str(fixture),'-o',str(binary)]
    result=subprocess.run(command,capture_output=True,text=True)
    (out/'compile.command.json').write_text(json.dumps({'argv':command,'launch_binding_replacements':launch_replacements},indent=2)+'\n')
    (out/'compile.log').write_text(result.stdout+result.stderr);(out/'compile.exit').write_text(str(result.returncode)+'\n');result.check_returncode()
    command=[str(args.native.resolve()),'--plan-json'];result=subprocess.run(command,capture_output=True,text=True)
    (out/'native.command.json').write_text(json.dumps({'argv':command},indent=2)+'\n');(out/'native.log').write_text(result.stdout+result.stderr);(out/'native.exit').write_text(str(result.returncode)+'\n');result.check_returncode()
    cases=[json.loads(line) for line in result.stdout.splitlines()]
    query=''.join(' '.join(map(str,c['args']))+'\n'+''.join(' '.join(map(str,x))+'\n' for x in c['inputs']) for c in cases)
    (out/'query.txt').write_text(query);result=subprocess.run([str(binary)],input=query,capture_output=True,text=True)
    (out/'original.log').write_text(result.stdout+result.stderr);(out/'original.exit').write_text(str(result.returncode)+'\n');result.check_returncode()
    expected=[json.loads(line) for line in result.stdout.splitlines()];actual=[c['batches'] for c in cases]
    assert len(actual)==len(expected) and actual==expected,[(i,x,y) for i,(x,y) in enumerate(zip(actual,expected)) if x!=y][:3]
    receipt={'schema':1,'upstream_commit':original.PIN,'scope':'Original HOST parallel_cat geometry/selector/order and element-index bound over inert endpoints; NO CUDA math/model/performance',
        'source_sha256':sources,'definition_sha256':definitions,'native_sha256':hashlib.sha256(args.native.read_bytes()).hexdigest(),
        'cases':len(cases),'batch_matches':sum(len(x) for x in actual),'launch_binding_replacements':5,
        'gpu_arithmetic_tested':False,'main_sampler_selected':False,'whole_algorithm_parity':False}
    (out/'verification.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n');print(json.dumps({'cases':len(cases),'batch_matches':receipt['batch_matches'],'HOST_ONLY':True}))


if __name__=='__main__':main()
