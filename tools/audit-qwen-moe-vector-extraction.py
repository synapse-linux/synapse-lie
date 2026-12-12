#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify owned routed vector numerical source and host launch recording; no GPU."""
import argparse,hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def function(s,name):
    m=re.search(r'(?:template\s*<[^\n]+>\s*)?(?:static\s+)?(?:__device__\s+)?(?:__forceinline__\s+)?(?:float|int|void|T) '+re.escape(name)+r'\(',s)
    if not m:raise ValueError(name)
    b=s.index('{',m.start());i=b+1;d=1
    while d:d+=(s[i]=='{')-(s[i]=='}');i+=1
    return s[m.start():i]
def split(s):
    parts=[];at=0;d=0
    for i,c in enumerate(s):
        if c in '([{':d+=1
        elif c in ')]}':d-=1
        elif c==',' and not d:parts.append(s[at:i].strip());at=i+1
    parts.append(s[at:].strip());return parts
def recording(s):
    pattern=re.compile(r'((?:mul_mat_vec_q_moe|mul_mat_vec_moe_grouped|mul_mat_vec_moe_batch|group_moe_slots|group_moe_batch|Q2DownRowsKernel)(?:<[^>\n]+>)?)\s*<<<(.*?)>>>\s*\(',re.S)
    out='';at=0;count=0
    for m in pattern.finditer(s):
        if m.start()<at:continue
        config=split(m.group(2));assert len(config)==4
        a=m.end();i=a;depth=1
        while depth:depth+=(s[i]=='(')-(s[i]==')');i+=1
        out+=s[at:m.start()]+'((void)('+config[3]+'),record('+m.group(1).strip()+','+config[0]+','+config[1]+','+s[a:i-1]+'))'
        at=i;count+=1
    return out+s[at:],count
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference',type=Path,help='Alternate path to the same hash-pinned ROCm source tree')
    parser.add_argument('--wave64-only',action='store_true',help='Check the wave64 source delta only')
    args=parser.parse_args()
    p=json.loads((ROOT/'third_party/gufo/qwen-moe-vector-port.json').read_text());ref=args.reference or ROOT/p['reference_directory']
    assert p['source_pin']=='f783fedb9bea2ec7de941f6da4e02f4a4596b29e'
    for n,h in p['reference_files'].items():assert hashlib.sha256((ref/n).read_bytes()).hexdigest()==h,n
    src=(ref/'mmq/mmvq.hip.cpp').read_text();wave=(ref/'mmq/moe_wave64.hip.cpp').read_text();fixed=(ref/'q2_decode_down_rows.inc').read_text();dot=(ref/'mmq/vecdotq.hpp').read_text();gg=(ref/'mmq/ggml-common.h').read_text()
    parts={
      'vector':src[src.index('typedef float (*vec_dot_q_hip_t)'):src.index('template<ggml_type type, int tokens = 2>')],
      'wave64':wave[wave.index('template<bool single_request>'):wave.index('void mul_mat_vec_moe_batch_wave64')],
      'fixed_q2':fixed[fixed.index('template<ggml_type type, int c_rows_per_block'):],
      'q4_fragment':dot[dot.index('struct Q4MoeFragment'):]}
    if args.wave64_only:
        parts = {'wave64': parts['wave64']}
    for n,part in parts.items():
        assert hashlib.sha256(part.encode()).hexdigest()==p['exact_sections'][n],n
        if n == 'wave64':
            # Only the optional template parameter and the occupancy guard may differ.
            for old, new in (('template<bool single_request>', 'template<bool single_request, bool all_groups = false>'),
                             ('int token = 0;\n    {', 'int token = 0;\n    if constexpr (!all_groups) {')):
                assert part.count(old) == 1, old
                part = part.replace(old, new)
        target='moe_batch_wave64.hpp' if n=='wave64' else 'moe_dot.hpp' if n=='q4_fragment' else 'moe_vector.hpp'
        assert part in (ROOT/'kernels/hip/qwen_flash'/target).read_text(),n
    if args.wave64_only:
        out = {'scope': 'wave64-only', 'source_pin': p['source_pin'],
               'reference_sha256': p['exact_sections']['wave64'],
               'local_section_sha256': hashlib.sha256(part.encode()).hexdigest()}
        with args.output.open('x') as f:
            json.dump(out, f, indent=2)
            f.write('\n')
        print(json.dumps(out))
        return
    a=gg.index('GGML_TABLE_BEGIN(uint64_t, iq2xxs_grid, 256)');b=gg.index('GGML_TABLE_END()',a)+len('GGML_TABLE_END()');table=gg[a:b]
    assert hashlib.sha256(table.encode()).hexdigest()==p['exact_sections']['iq2_codebook']
    assert table in (ROOT/'kernels/hip/quantized_codebooks.hpp').read_text()
    assert 'using ::lie::hip_formats::iq2xxs_grid;' in (ROOT/'kernels/hip/qwen_flash/iq2_magnitudes.hpp').read_text()
    target=(ROOT/'kernels/hip/qwen_flash/moe_dot.hpp').read_text()
    packed=(ROOT/'kernels/hip/packed_dot.hpp').read_text()
    for n,h in p['exact_dot_functions'].items():
        part=function(dot,n);assert hashlib.sha256(part.encode()).hexdigest()==h,n;assert part in (packed if '_impl' in n else target),n
    shared=(ROOT/'kernels/hip/qwen_flash/vector_math.hpp').read_text()
    for n in ['get_int_b2','get_int_b4','vec_dot_q8_0_q8_1_impl','vec_dot_q8_0_q8_1']:assert function(dot,n) in (shared if n=='vec_dot_q8_0_q8_1' else packed),n
    assert '#define FAST_FP16_AVAILABLE' in (ref/'mmq/common.hpp').read_text()
    assert '#define FAST_FP16_AVAILABLE' in packed
    original=function(wave,'mul_mat_vec_moe_batch_wave64')+'\n'+src[src.index('template<ggml_type type, int tokens = 2>'):src.index('}  // namespace qfn_mmq',src.index('template<ggml_type type, int tokens = 2>'))]
    converted,count=recording(original)
    assert count==11 and converted in (ROOT/'tests/reference/qwen_moe_vector_launch.hpp').read_text()
    f=(ref/'q2_decode_down_rows.hip').read_text();a=f.index('  Q2DownRowsKernel<');b=f.index('  return hipGetLastError()',a)
    converted,c=recording(f[a:b].replace('packed.get()','input'));assert c==1 and converted in (ROOT/'tests/reference/qwen_moe_vector_launch.hpp').read_text()
    recipe=json.loads((ROOT/'adapters/gufo-state/moe-vector-owned-edits.json').read_text());texts={}
    for e in recipe['edits']:
        n=e['path'].split('/rocm/',1)[1]
        if n not in texts:texts[n]=(ref/n).read_text()
        assert texts[n].count(e['old'])==1,(n,e['old'][:80]);texts[n]=texts[n].replace(e['old'],e['new'])
    for n in ['mmq/mmvq.hip.cpp','mmq/moe_wave64.hip.cpp','q2_decode_down_rows.hip']:
        assert '__global__' not in texts[n] and '<<<' not in texts[n],n
    assert 'mul_mat_vec_q8_dispatch' not in texts['mmq/mmvq.hpp']
    assert 'using MoeBatchGroup=::lie_qwen_moe_batch_group;' in texts['mmq/mmvq.hpp']
    for n in ['moe_layout.hpp','moe_dot.hpp','moe_vector.hpp','moe_vector.hip','moe_batch_wave64.hpp','moe_batch_wave64.hip','iq2_magnitudes.hpp']:
        text=(ROOT/'kernels/hip/qwen_flash'/n).read_text()
        assert 'ggml_backend' not in text and 'ggml_tensor' not in text and 'gufo::' not in text,n
        assert not any('src/models/' in line for line in text.splitlines() if line.startswith('#include')),n
    assert 'kernels/hip/qwen_flash/moe_batch_wave64.hip)' in (ROOT/'cmake/qwen-matrix.cmake').read_text()
    out={'passed':True,'numerical_sections':len(parts)+1,'exact_dot_functions':len(p['exact_dot_functions']),'shared_owned_load_dot_helpers':4,'original_launch_expressions_recorded':12,'adapter_edits':len(recipe['edits']),'formats':p['formats'],'numerical_runtime_types':False,'legacy_context_pool_retired':False,'gpu_run':False,'numerical_parity_assessed':False,'performance_assessed':False}
    with args.output.open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps(out))
if __name__=='__main__':main()
