# SPDX-License-Identifier: MIT
"""Reversible coordinate-only Q2 edit and reuse of the complete operator fixture."""
import argparse,hashlib,importlib.util,json
from pathlib import Path
BEGIN='__launch_bounds__(256) __global__ void RoutedQ2HalfStorageKernel('
END='// Experimental activation representation; original encoded weights stay intact.'
BEFORE_TILE='  const std::int32_t tile = tiles[blockIdx.y];'
AFTER_TILE='''  static_assert(BM==128 && BN==48 && BK==2 && kQ2 && kScaled &&
      !kPair && !kPacked && !kWmmaBanks && !kPairedCodeLoad &&
      !kLiveActStores && !kTemporalCodeReuse);
  const auto coordinate = ::lie_q2_grid4_unchecked(blockIdx.x,blockIdx.y,descriptors);
  const std::int32_t tile = tiles[coordinate.descriptor];'''
BEFORE_FEATURE='  const int r_block = static_cast<int>(blockIdx.x) * kRows;'
AFTER_FEATURE='  const int r_block = static_cast<int>(coordinate.feature) * kRows;'
BEFORE_COUNT='    const void* __restrict__ w_up) {\n#endif'
AFTER_COUNT='    const void* __restrict__ w_up, std::uint32_t descriptors) {\n#endif'

def compose(raw):
    source=raw.decode()
    if source.count(BEGIN)!=1 or source.count(END)!=1:
        raise ValueError('Canonical Q2 body boundary changed')
    start=source.index(BEGIN);stop=source.index(END,start)
    body=source[start:stop]
    if body.count(BEFORE_TILE)!=1 or body.count(BEFORE_FEATURE)!=1 or body.count(BEFORE_COUNT)!=1 or \
            body.count('blockIdx.')!=2 or 'gridDim.' in body:
        raise ValueError('Canonical Q2 coordinate reads changed')
    new=body.replace(BEFORE_TILE,AFTER_TILE,1).replace(BEFORE_FEATURE,AFTER_FEATURE,1)
    new=new.replace(BEFORE_COUNT,AFTER_COUNT,1)
    new=new.replace('RoutedQ2HalfStorageKernel','RoutedQ2Grid4Kernel',1)
    reverse=new.replace('RoutedQ2Grid4Kernel','RoutedQ2HalfStorageKernel',1)
    reverse=reverse.replace(AFTER_TILE,BEFORE_TILE,1).replace(AFTER_FEATURE,BEFORE_FEATURE,1)
    reverse=reverse.replace(AFTER_COUNT,BEFORE_COUNT,1)
    assert reverse==body
    changed=source[:start]+new+source[stop:]
    assert changed[:start]==source[:start] and changed[start+len(new):]==source[stop:]
    return changed.encode(),dict(canonical_sha256=hashlib.sha256(raw).hexdigest(),
        coordinate_reads_replaced=2,reverse_exact=True,numerical_values_or_order_changed=False,
        guards_removed=False,persistent_numerical_copy=False,
        grid_feature_blocks=20,descriptor_group_max=4,partial_groups=True,
        explicit_uint32_descriptor_argument=True,no_gridDim_or_hidden_count=True)

def fixture(raw):
    # The existing generator already preserves full-array/FP64 checks and all
    # changed-input graph/argument/edge checks. Only the private role is renamed.
    old=Path(__file__).with_name('q2-code-address-compose.py')
    spec=importlib.util.spec_from_file_location('q2_existing_fixture',old)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    text=module.compose(raw.decode(),'global32')
    edits=[('#include "lie/hip_qwen_q2_code_address.h"','#include "q2-grid4-probe.h"'),
        ('LIE_Q2_CANDIDATE_CODE_ADDRESS','LIE_Q2_CANDIDATE_GRID4'),
        ('RoutedQ2CodeGlobal32Kernel','RoutedQ2Grid4Kernel'),
        ('lie_hip_qwen_routed_q2_code_global32','lie_qualify_q2_grid4'),
        ('q2-code-global32','q2-grid4')]
    for a,b in edits:
        assert a in text,a
        text=text.replace(a,b)
    anchor='      need(param.kernelParams,"Captured argument array missing");'
    assert text.count(anchor)==1
    extra='''
      if (arm) {
       std::uint32_t descriptor_count=0;
       need(param.kernelParams[12],"Captured descriptor count storage missing");
       std::memcpy(&descriptor_count,param.kernelParams[12],sizeof descriptor_count);
       need(descriptor_count==candidate.tiles,"Captured descriptor count differs");
       std::printf("{\\"grid_count_binding\\":true,\\"argument\\":12,\\"bytes\\":4,\\"actual\\":%u,\\"expected\\":%u}\\n",descriptor_count,candidate.tiles);
      }'''
    text=text.replace(anchor,anchor+extra,1)
    return text.encode()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--canonical',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--fixture',type=Path)
    p.add_argument('--fixture-output',type=Path)
    a=p.parse_args();out,proof=compose(a.canonical.read_bytes());a.output.write_bytes(out)
    if a.fixture or a.fixture_output:
        if not a.fixture or not a.fixture_output:p.error('Both fixture paths are required')
        raw=a.fixture.read_bytes();result=fixture(raw);a.fixture_output.write_bytes(result)
        proof['fixture_sha256']=hashlib.sha256(raw).hexdigest()
        proof['generated_fixture_sha256']=hashlib.sha256(result).hexdigest()
    proof['generated_sha256']=hashlib.sha256(out).hexdigest()
    a.output.with_suffix('.composition.json').write_text(json.dumps(proof,indent=2)+'\n')
