# SPDX-License-Identifier: MIT
"""Reuse the qualified Q2 coordinate composition; add only a reuse predicate."""
import argparse,hashlib,importlib.util,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('q2_reuse4_parent_composer',HERE/'q2-grid4-compose.py')
parent=importlib.util.module_from_spec(spec);spec.loader.exec_module(parent)
OLD='::lie_q2_grid4_unchecked(blockIdx.x,blockIdx.y,descriptors)'
NEW='::lie_q2_reuse4_unchecked(blockIdx.x,blockIdx.y,descriptors,tiles)'

def compose(raw):
    prior,proof=parent.compose(raw)
    text=prior.decode()
    if text.count(OLD)!=1 or text.count('RoutedQ2Grid4Kernel')!=1:
        raise ValueError('Qualified coordinate composition changed')
    text=text.replace(OLD,NEW,1).replace('RoutedQ2Grid4Kernel','RoutedQ2Reuse4Kernel',1)
    assert text.replace(NEW,OLD,1).replace('RoutedQ2Reuse4Kernel','RoutedQ2Grid4Kernel',1).encode()==prior
    proof.update(parent_composition_sha256=hashlib.sha256(prior).hexdigest(),
        expert_reuse_predicate='any equal low16 expert IDs in the physical group of at most four',
        native_without_expert_reuse=True,decision_uniform_per_physical_group=True,
        descriptor_values_unchanged=True,numerical_values_or_order_changed=False)
    return text.encode(),proof

def fixture(raw):
    text=parent.fixture(raw).decode()
    for a,b in [('q2-grid4-probe.h','q2-reuse4-probe.h'),
                ('LIE_Q2_CANDIDATE_GRID4','LIE_Q2_CANDIDATE_REUSE4'),
                ('RoutedQ2Grid4Kernel','RoutedQ2Reuse4Kernel'),
                ('lie_qualify_q2_grid4','lie_qualify_q2_reuse4'),('q2-grid4','q2-reuse4')]:
        if a not in text:raise ValueError('Missing fixture role: '+a)
        text=text.replace(a,b)
    # Same graph, borrowed addresses and descriptor count; mutate the *contents*
    # between replays so a stale host decision cannot satisfy this fixture.
    old='     for(unsigned pass=0;pass<3;++pass){for(auto&v:hx)v=half_bits(value(v)*-.5f+(pass+1)/16.0f);put(x,hx);blank();ck(hipGraphLaunch(d.replay,d.stream));ck(hipStreamSynchronize(d.stream));verify(true);}'
    new='''     const auto original_tiles=tiles;
     for(unsigned pass=0;pass<3;++pass){
      tiles=original_tiles;
      if(pass==1)std::stable_sort(tiles.begin(),tiles.end(),[](int32_t a,int32_t b){
       const uint32_t x=uint32_t(a),y=uint32_t(b);
       return (x>>16)!=(y>>16)?(x>>16)<(y>>16):(x&65535)<(y&65535);
      });
      if(pass==2)std::reverse(tiles.begin(),tiles.end());
      put(dt,tiles);
      std::printf("{\\"routing_binding\\":true,\\"pass\\":%u,\\"case\\":%u,\\"tiles\\":[",pass,cases);
      for(size_t i=0;i<tiles.size();++i)std::printf("%s%d",i?",":"",tiles[i]);
      std::printf("]}\\n");
      for(auto&v:hx)v=half_bits(value(v)*-.5f+(pass+1)/16.0f);
      put(x,hx);blank();ck(hipGraphLaunch(d.replay,d.stream));
      ck(hipStreamSynchronize(d.stream));verify(true);
     }
     tiles=original_tiles;put(dt,tiles);'''
    if text.count(old)!=1:raise ValueError('Changed-input graph replay boundary changed')
    text=text.replace(old,new,1)
    return ('#include <algorithm>\n'+text).encode()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--canonical',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--fixture',type=Path);p.add_argument('--fixture-output',type=Path)
    a=p.parse_args();out,proof=compose(a.canonical.read_bytes());a.output.write_bytes(out)
    if a.fixture or a.fixture_output:
        if not a.fixture or not a.fixture_output:p.error('Both fixture paths are required')
        raw=a.fixture.read_bytes();result=fixture(raw);a.fixture_output.write_bytes(result)
        proof['fixture_sha256']=hashlib.sha256(raw).hexdigest()
        proof['generated_fixture_sha256']=hashlib.sha256(result).hexdigest()
    proof['generated_sha256']=hashlib.sha256(out).hexdigest()
    a.output.with_suffix('.composition.json').write_text(json.dumps(proof,indent=2)+'\n')
