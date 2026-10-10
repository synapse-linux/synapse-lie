# SPDX-License-Identifier: MIT
"""Materialize the separate original grammar operations; source only."""
import hashlib,importlib.util,json
from pathlib import Path

def module(root,file,name):
    spec=importlib.util.spec_from_file_location(name,root/'tools/tensorfold-v061'/file)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value

def generate(root):
    original=module(root,'extract-pytorch-topk.py','original_definitions')
    point=module(root,'extract-pytorch-pointwise.py','original_pointwise')
    base,unused,inherited=point.generate(root)
    base=base.replace('LIE_CUDA_POINTWISE_PINNED_CUH','LIE_CUDA_GRAMMAR_POINTWISE_BASE_CUH').replace('lie_pointwise_pinned','lie_grammar_pointwise_pinned')
    base=base.replace('enum class ScalarType:uint8_t {Int=3,','enum class ScalarType:uint8_t {Byte=0,Int=3,')
    base=base.replace('case ScalarType::Bool:return 1;','case ScalarType::Byte:case ScalarType::Bool:return 1;')
    base=base.replace('_(bool,Bool) _(int32_t,Int)','_(uint8_t,Byte) _(bool,Bool) _(int32_t,Int)')
    records=[]
    def text(capsule,path):
        ref=root/'third_party'/capsule;manifest=json.loads((ref/'source.json').read_text());assert manifest['commit']==original.PIN
        data=(ref/path).read_bytes();assert hashlib.sha256(data).hexdigest()==manifest['files'][path]['sha256'];return data.decode()
    def take(capsule,path,needle,context=None,guard=False):
        source=text(capsule,path)
        if context:source=original.definition(source,context)
        body=original.definition(source,needle);result=body
        if guard:
            at=result.index('(',result.index('__global__'));result=result[:at+1]+'const uint32_t *lie_guard, '+result[at+1:]
            at=result.index('{',at);result=result[:at+1]+'\n  if (*lie_guard) return;\n'+result[at+1:]
        records.append({'capsule':capsule,'path':path,'needle':needle,'context':context,'kernel_guard_added':guard,
            'original_sha256':hashlib.sha256(body.encode()).hexdigest(),'materialized_sha256':hashlib.sha256(result.encode()).hexdigest()})
        return result
    def old(name,needle,**kwargs):return take('pytorch-9186a08b2c-candidates','aten/src/ATen/'+name,needle,**kwargs)
    def raw(name,needle,**kwargs):return take('pytorch-9186a08b2c-logprobs','aten/src/ATen/native/cuda/'+name,needle,**kwargs)
    def macro(name,body):
        body=body.replace('#pragma unroll', '_Pragma("unroll")')
        return '#define '+name+' '+body.replace('\n',' \\\n')+'\n'
    # The strided cast worklet also needs the original dtype-aware overloads.
    dynamic = 'using c10::ScalarType;\n'
    dynamic += old('native/cuda/CUDALoops.cuh',
        'template <typename traits, typename func_t, typename index_t, size_t... I>')+'\n'
    dynamic += old('native/cuda/CUDALoops.cuh', '''template <
    typename func_t,
    typename index_t,
    typename traits = function_traits<func_t>>
C10_HOST_DEVICE typename traits::result_type invoke(
    const func_t& f,
    char* const C10_RESTRICT data[],
    const index_t strides[],
    const ScalarType dtypes[],''')+'\n'
    anchor = 'template<typename arg1_t, typename arg2_t, typename return_t, typename func_t>'
    base = base.replace(anchor, dynamic+anchor, 1)
    # Original noncontiguous dynamic CUDA cast, rather than assuming contiguity.
    loops=text('pytorch-9186a08b2c-candidates','aten/src/ATen/native/cuda/CUDALoops.cuh')
    start=loops.index('launch_legacy_kernel<128, 4>(numel, [=] GPU_LAMBDA(int idx)')
    body=original.definition(loops[start:],'[=] GPU_LAMBDA(int idx)')
    records.append({'capsule':'pytorch-9186a08b2c-candidates','path':'aten/src/ATen/native/cuda/CUDALoops.cuh',
        'needle':'NVIDIA noncontiguous dynamic-cast legacy lambda','kernel_guard_added':False,
        'original_sha256':hashlib.sha256(body.encode()).hexdigest(),'materialized_sha256':hashlib.sha256(body.encode()).hexdigest()})
    work='''/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Generated original Torch9186a08b2c grammar worklets; retained BSD3 notices.
 * No fused mask, ATen runtime or CPU numerical path. */
#ifndef LIE_CUDA_GRAMMAR_WORKLETS_CUH
#define LIE_CUDA_GRAMMAR_WORKLETS_CUH
'''+macro('LIE_ORIGINAL_GRAMMAR_CAST_LEGACY',body)+'''namespace lie_grammar_pointwise_pinned { namespace grammar {
'''
    work+=raw('BinaryBitwiseOpsKernels.cu','template<typename scalar_t>\nstruct BitwiseAndFunctor')+'\n'
    for name,body,setup in [
        ('shift',raw('BinaryShiftOpsKernels.cu','[]GPU_LAMBDA(scalar_t a, scalar_t b) -> scalar_t',context='void rshift_kernel_cuda'),'using scalar_t=uint8_t;'),
        ('and', 'at::native::BUnaryFunctor<uint8_t,uint8_t,uint8_t,BitwiseAndFunctor<uint8_t>>(BitwiseAndFunctor<uint8_t>(),1)',''),
        ('bool_not',raw('UnaryOpsKernel.cu','[]GPU_LAMBDA(bool a)',context='void bitwise_not_kernel_cuda'),''),
        ('copy_bool',old('native/cuda/Copy.cu','[] GPU_LAMBDA(scalar_t x)'),'using scalar_t=bool;'),
        ('copy_bf16',old('native/cuda/Copy.cu','[] GPU_LAMBDA(scalar_t x)'),'using scalar_t=c10::BFloat16;'),
        ('masked_fill',raw('Indexing.cu','[value_] GPU_LAMBDA(scalar_t self, bool mask) -> scalar_t',context='void masked_fill_kernel'),'using scalar_t=c10::BFloat16;const scalar_t value_=scalar_t(-INFINITY);')]:
        work+='inline cudaError_t '+name+'_original(const lie_cuda_grammar_point_args *a,const lie_cuda_grammar_point_sizes *z) {\n'+setup+'\n    auto f='+body+';\n    return launch_grammar(a,z,f);\n}\n'
    work+='namespace range {\n'
    ranges=text('pytorch-9186a08b2c-logprobs','aten/src/ATen/native/cuda/RangeFactories.cu');ranges=ranges[ranges.index('#else'):]
    threads=original.definition(ranges,'constexpr int num_threads()')
    records.append({'capsule':'pytorch-9186a08b2c-logprobs','path':'aten/src/ATen/native/cuda/RangeFactories.cu','needle':'NVIDIA num_threads',
        'original_sha256':hashlib.sha256(threads.encode()).hexdigest(),'materialized_sha256':hashlib.sha256(threads.encode()).hexdigest()})
    work+=threads+'\nconstexpr int thread_work_size=1;\nconstexpr int block_work_size=thread_work_size*num_threads();\n'
    work+=raw('RangeFactories.cu','template<typename index_t, typename func_t>\nC10_LAUNCH_BOUNDS_1(num_threads())',guard=True)+'\n'
    assert 'CUDA_ACC_TYPE(uint8_t, int64_t)' in text('pytorch-9186a08b2c-grammar-mask','aten/src/ATen/AccumulateType.h')
    work+='inline cudaError_t shifts_original(const lie_cuda_grammar_point_args *a,const lie_cuda_grammar_point_sizes *z) {\nusing scalar_t=uint8_t;using accscalar_t=int64_t;const accscalar_t xstart=0,xstep=1;\nauto f='+raw('RangeFactories.cu','[xstart, xstep]GPU_LAMBDA(int64_t ind) -> scalar_t')+''';
    elementwise_kernel_with_index<int><<<z->grid_x,num_threads(),0,(cudaStream_t)a->stream>>>((const uint32_t *)a->guard.data,(int)z->elements,f,(uint8_t *)a->output.data);
    return cudaGetLastError();
}
}}
'''+macro('LIE_ORIGINAL_BOOL_COPY_WORKLET',old('native/cuda/Copy.cu','[] GPU_LAMBDA(scalar_t x)'))+'''
}
#endif
'''
    index='''/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original IndexKernel128x4/opaque BF16 numerical body; uniform guard only.
 * BSD3 notices in retained PyTorch source capsules. */
#ifndef LIE_CUDA_GRAMMAR_INDEX_PINNED_CUH
#define LIE_CUDA_GRAMMAR_INDEX_PINNED_CUH
#define C10_LAUNCH_BOUNDS_2(nt,nb) __launch_bounds__(nt,nb)
#define C10_DEVICE __device__
#define CUDA_KERNEL_ASSERT(cond) \\
  if(__builtin_expect(!static_cast<bool>(cond),0)) { \\
    __assert_fail(#cond,__FILE__,static_cast<unsigned int>(__LINE__),__func__); \\
  }
namespace lie_grammar_index_pinned {
constexpr int launch_bound2=4;
'''
    index+=old('native/cuda/IndexKernel.cu','template<int nt, int vt, typename func_t>\nC10_LAUNCH_BOUNDS_2(nt, launch_bound2)',guard=True)+'\n'
    index+=old('native/cuda/IndexKernel.cu','template <int N> struct alignas(N) OpaqueType')+'\n'
    gather=old('native/cuda/IndexKernel.cu','[]C10_DEVICE(char* const out_data, const char* const in_data, const int64_t offset)',context='void index_kernel_impl')
    put=old('native/cuda/IndexKernel.cu','[]C10_DEVICE(char* const out_data, const char* const in_data, const int64_t offset)',context='void index_put_kernel_impl')
    loop=old('native/cuda/IndexKernel.cu','[=]__device__(int idx)',context='void gpu_index_kernel')
    index+='}\n'+macro('LIE_ORIGINAL_GRAMMAR_INDEX_GATHER',gather)+macro('LIE_ORIGINAL_GRAMMAR_INDEX_PUT',put)+macro('LIE_ORIGINAL_GRAMMAR_INDEX_LOOP',loop)+'#endif\n'
    report={'schema':1,'upstream_commit':original.PIN,'inherited_original_pointwise_definitions':inherited['definitions'],
        'definitions':records,'base_sha256':hashlib.sha256(base.encode()).hexdigest(),'worklets_sha256':hashlib.sha256(work.encode()).hexdigest(),
        'index_sha256':hashlib.sha256(index.encode()).hexdigest(),'private_dtype_facade_addition':'Byte=0 / original uint8 DynamicCast domain',
        'compiled':False,'tested':False,'gpu_numerical_accepted':False}
    return base,work,index,report

if __name__=='__main__':
    root=Path(__file__).resolve().parents[2];base,work,index,report=generate(root)
    for name,source in [('grammar_pointwise_base.cuh',base),('grammar_worklets_pinned.cuh',work),('grammar_index_pinned.cuh',index)]:
        (root/'kernels/cuda'/name).write_text(source)
    (root/'kernels/cuda/grammar_ops_pinned.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Original grammar numerical definitions',len(report['definitions']),'inherited',len(report['inherited_original_pointwise_definitions']),'SOURCE ONLY')
