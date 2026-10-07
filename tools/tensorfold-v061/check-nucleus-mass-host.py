#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare C17 mass composition to unchanged original HOST tensor control.

The original nucleus_rows/_stacked/one_rank AST runs over inert shape/dtype
facades, stopping at _shares. Original TensorIterator methods independently
prove singleton-world and last-axis reduction metadata equal. No tensor payload,
GPU/CPU model forward, CUDA math or performance is evaluated.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
from types import SimpleNamespace


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=Path(__file__).resolve().parents[2]
    output=args.output.resolve();output.mkdir()
    path=root/'third_party/tensorfold-v061-path/src/tensorfold/cuda/sampling.py'
    source=path.read_text();tree=ast.parse(source)
    selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('nucleus_rows','_stacked','one_rank')]
    assert len(selected)==3
    module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)]+selected,type_ignores=[])
    ast.fix_missing_locations(module)
    trace=[]
    def bits(v):return struct.unpack('<Q',struct.pack('<d',v))[0]
    class Boundary(Exception):pass
    class Tensor:
        def __init__(self,shape,dtype,role):self.shape=tuple(shape);self.dtype=dtype;self.role=role
        def numel(self):
            n=1
            for s in self.shape:n*=s
            return n
        def float(self):
            assert self.dtype==2 and self.role=='logits';trace.append([0,0,*self.shape,0]);return Tensor(self.shape,4,'f32')
        def double(self):
            assert self.dtype==4 and self.role=='f32';trace.append([0,1,*self.shape,0]);return Tensor(self.shape,8,'f64')
        def __truediv__(self,value):
            assert self.dtype==8 and self.role=='f64';trace.append([0,2,*self.shape,bits(value)]);return Tensor(self.shape,8,'scaled')
        def max(self,dim):
            assert self.dtype==8
            if dim<0:dim+=len(self.shape)
            if self.role=='scaled':assert dim==1;trace.append([1,1,*self.shape,0]);role='row_top'
            else:
                assert self.role=='row_top' and self.shape[0]==1 and dim==0
                trace.append([1,1,self.shape[1],1,0]);role='top'
            return SimpleNamespace(values=Tensor(self.shape[:dim]+self.shape[dim+1:],8,role))
        def contiguous(self):return self
        def view(self,shape_or_dtype):
            if shape_or_dtype==-1:return Tensor((self.numel(),),self.dtype,self.role)
            assert shape_or_dtype in (4,8)
            return Tensor((*self.shape[:-1],self.shape[-1]*self.dtype//shape_or_dtype),shape_or_dtype,self.role)
        def reshape(self,*shape):
            known=1
            for s in shape:
                if s!=-1:known*=s
            assert self.numel()%known==0
            shape=tuple(self.numel()//known if s==-1 else s for s in shape)
            assert self.numel()==Tensor(shape,self.dtype,self.role).numel()
            return Tensor(shape,self.dtype,self.role)
        def __getitem__(self,key):
            if key is None:return Tensor((1,*self.shape),self.dtype,self.role)
            assert self.role=='top' and key==(slice(None),None)
            return Tensor((*self.shape,1),self.dtype,self.role)
        def __sub__(self,other):
            assert self.role=='scaled' and other.role=='top' and other.shape==(self.shape[0],1)
            trace.append([0,3,*self.shape,0]);return Tensor(self.shape,8,'sub')
        def __mul__(self,value):
            assert self.role=='exp' and value==2.0**40
            trace.append([0,5,*self.shape,bits(value)]);return Tensor(self.shape,8,'weighted')
        def to(self,dtype):
            assert self.role=='floor' and dtype==64;trace.append([0,7,*self.shape,0]);return Tensor(self.shape,64,'mass')
    def exp(t):
        assert t.role=='sub';trace.append([0,4,*t.shape,0]);return Tensor(t.shape,8,'exp')
    def floor(t):
        assert t.role=='weighted';trace.append([0,6,*t.shape,0]);return Tensor(t.shape,8,'floor')
    def shares(gather,scaled,mass,count,offset,id_map):
        assert scaled.role=='scaled' and mass.role=='mass' and scaled.shape==mass.shape
        assert count==1024 and offset==0 and id_map is None
        raise Boundary()
    namespace={'torch':SimpleNamespace(float32=4,int64=64,exp=exp,floor=floor),
        'MASS':2.0**40,'NUCLEUS':1024,'_shares':shares}
    exec(compile(module,str(path),'exec'),namespace)
    result=subprocess.run([str(args.native.resolve()),'--flow-json'],capture_output=True,text=True)
    (output/'native.command.json').write_text(json.dumps({'argv':[str(args.native.resolve()),'--flow-json']},indent=2)+'\n')
    (output/'native.log').write_text(result.stdout+result.stderr);(output/'native.exit').write_text(str(result.returncode)+'\n');result.check_returncode()
    actual=[json.loads(line) for line in result.stdout.splitlines()]
    cohorts=[];expected=[]
    for rows in (1,2,7,35,128,65535):
        for columns in (1,2,127,512,1025,79591,248320):
            for temperature in (1e-9,1e-6,0.01,0.7,1.0,2.0):
                if rows*columns>((2**31-1+7)//8):continue
                trace.clear()
                try:namespace['nucleus_rows'](Tensor((rows,columns),2,'logits'),[0]*rows,SimpleNamespace(temperature=temperature))
                except Boundary:pass
                else:raise AssertionError('Original shares boundary was not reached')
                assert len(trace)==10;expected.extend(trace);cohorts.append((rows,columns,temperature))
    (output/'original-flow.json').write_text(json.dumps(expected)+'\n')
    assert len(actual)==len(expected) and actual==expected,[(i,x,y) for i,(x,y) in enumerate(zip(actual,expected)) if x!=y][:3]
    spec=importlib.util.spec_from_file_location('original',root/'tools/tensorfold-v061/extract-pytorch-topk.py')
    original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    ref=root/'third_party/pytorch-9186a08b2c-candidates';inventory=json.loads((ref/'source.json').read_text())
    raw=(ref/'aten/src/ATen/TensorIterator.cpp').read_bytes();sha=hashlib.sha256(raw).hexdigest()
    assert inventory['commit']==original.PIN and inventory['files']['aten/src/ATen/TensorIterator.cpp']['sha256']==sha
    definitions={name:original.definition(raw.decode(),'void TensorIteratorBase::'+name+'()') for name in ('reorder_dimensions','coalesce_dimensions')}
    program=r'''// SPDX-License-Identifier: MIT AND BSD-3-Clause
// Original PyTorch TensorIterator methods; inert HOST metadata only.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>
namespace c10 {
template<class T>std::vector<T> irange(T end){std::vector<T> v(end);std::iota(v.begin(),v.end(),0);return v;}
template<class T>std::vector<T> irange(T begin,T end){std::vector<T> v(end-begin);std::iota(v.begin(),v.end(),begin);return v;}
}
struct Operand {std::vector<int64_t> stride_bytes;bool will_resize=false,is_output=false;};
struct TensorIteratorBase {
    std::vector<int64_t> shape_;std::vector<int> perm_;std::vector<Operand> operands_;
    bool enforce_linear_iteration_=false,is_reduction_=true,has_coalesced_dimensions_=false;
    int ndim()const{return shape_.size();}int ntensors()const{return operands_.size();}
    void permute_dimensions(const std::vector<int>& p) {
        auto old=shape_;for(int d=0;d<ndim();++d)shape_[d]=old[p[d]];
        for(auto& op:operands_){auto old_stride=op.stride_bytes;for(int d=0;d<ndim();++d)op.stride_bytes[d]=old_stride[p[d]];}
    }
    void reorder_dimensions();void coalesce_dimensions();
};
'''+definitions['reorder_dimensions']+'\n'+definitions['coalesce_dimensions']+r'''
int main() {
    for(int64_t rows=1;rows<=65535;++rows) {
        TensorIteratorBase world,last;
        world.shape_={1,rows};world.operands_={{{0,8},false,true},{{0,8},false,true},{{rows*8,8},false,false}};
        last.shape_={rows,1};last.operands_={{{8,0},false,true},{{8,0},false,true},{{8,8},false,false}};
        world.reorder_dimensions();world.coalesce_dimensions();last.reorder_dimensions();last.coalesce_dimensions();
        assert(world.shape_==last.shape_ && world.ndim()==1 && world.shape_[0]==rows);
        for(int arg=0;arg<3;++arg)assert(world.operands_[arg].stride_bytes==last.operands_[arg].stride_bytes);
    }
    std::puts("65535 original singleton-world axis/coalescing layouts match (HOST METADATA ONLY)");
}
'''
    fixture=output/'world-axis.original.cpp';fixture.write_text(program);binary=output/'world-axis.original'
    command=['g++','-std=c++17','-O0',str(fixture),'-o',str(binary)]
    result=subprocess.run(command,capture_output=True,text=True)
    (output/'compile.command.json').write_text(json.dumps({'argv':command},indent=2)+'\n')
    (output/'compile.log').write_text(result.stdout+result.stderr);(output/'compile.exit').write_text(str(result.returncode)+'\n');result.check_returncode()
    result=subprocess.run([str(binary)],capture_output=True,text=True)
    (output/'world-axis.log').write_text(result.stdout+result.stderr);(output/'world-axis.exit').write_text(str(result.returncode)+'\n');result.check_returncode()
    receipt={'schema':1,'scope':'Original HOST tensor order and singleton-world reduction metadata only; NO CUDA math/model/performance',
        'tensorfold_source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'tensorfold_commit':'17c73e189f5e6a5304cda7ea37f086f9c49b4788',
        'pytorch_commit':original.PIN,'pytorch_iterator_sha256':sha,'original_definition_sha256':{n:hashlib.sha256(v.encode()).hexdigest() for n,v in definitions.items()},
        'native_sha256':hashlib.sha256(args.native.read_bytes()).hexdigest(),'cohorts':len(cohorts),'operation_matches':len(expected),
        'singleton_world_metadata_matches':65535,'gpu_arithmetic_tested':False,'main_sampler_selected':False,'whole_algorithm_parity':False}
    (output/'verification.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'cohorts':len(cohorts),'operation_matches':len(expected),'singleton_world_metadata_matches':65535,'HOST_ONLY':True}))


if __name__=='__main__':main()
