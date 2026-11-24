# SPDX-License-Identifier: MIT
"""Private reversible LDS-fragment lookahead over the selected SSM grid4 body."""
import hashlib, importlib.util, json
from pathlib import Path
R=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('retained_ssm_composer',Path(__file__).with_name('ssm-k32-loop-compose.py'))
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
START='        __builtin_memcpy(&a_lo[i], &c[0], 32);\n        if constexpr (!kHcUpChains)\n          __builtin_memcpy(&a_hi[i], &c[2], 32);\n      }\n'
END='#endif\n    }\n    __syncthreads();\n'
AFTER='      // Private LDS-fragment lookahead. The cooperative global A/B stage,\n      // K16 chain order and both cross-wave barriers remain unchanged.\n      static_assert(kSsmConv && !kHcMix && !kAttention && !kHalfWeights &&\n          !kHcUpChains && !kCompactA && !kRegisterA && !kRegisterB &&\n          !kFullTokenTile && !kQualifiedSsmSmallTile && !kWave16 &&\n          BM==256 && BN==128 && BK==2 && WM==8 && WN==1 && kRowGroup==1);\n      const auto read_b_fragment = [&](int j, v16h& lo, v16h& hi) {\n        const int t = (((wave_tok * kWaveTokTiles) + j) * 16) + sub_lane;\n        uint4 words[4];\n#pragma unroll\n        for (int q=0; q<4; ++q)\n          words[q]=s_b[kb][t][LIE_QWEN_SSM_LDS_SLOT(kb,t,q)];\n        __builtin_memcpy(&lo,&words[0],32);\n        __builtin_memcpy(&hi,&words[2],32);\n      };\n      v16h b_current_lo, b_current_hi;\n      read_b_fragment(0,b_current_lo,b_current_hi);\n#pragma unroll\n      for (int j=0; j<kWaveTokTiles; ++j) {\n        v16h b_next_lo{}, b_next_hi{};\n        if (j+1<kWaveTokTiles) {\n          read_b_fragment(j+1,b_next_lo,b_next_hi);\n          // Issue the next LDS fragment before this independent accumulator.\n          // Compiler scheduling only: no value-consuming asm or GPU barrier.\n          __builtin_amdgcn_sched_barrier(0);\n        }\n#pragma unroll\n        for (int i=0; i<kWaveRowTiles; ++i) {\n          acc[i][j]=Wmma(a_lo[i],b_current_lo,acc[i][j]);\n          acc[i][j]=Wmma(a_hi[i],b_current_hi,acc[i][j]);\n        }\n        __builtin_amdgcn_sched_barrier(0);\n        if (j+1<kWaveTokTiles) {\n          b_current_lo=b_next_lo;\n          b_current_hi=b_next_hi;\n        }\n      }\n'
def compose(raw):
    fixed,proof=base.grid.compose(raw)
    text=fixed.decode()
    if text.count(START)!=1 or text.count(END)!=1 or AFTER in text:
        raise ValueError('Selected SSM fragment boundary changed')
    begin=text.index(START)+len(START);end=text.index(END,begin)
    before=text[begin:end]
    if not before.startswith('#pragma unroll\n      for (int j = 0; j < kWaveTokTiles; ++j) {') or before.count('acc[i][j] = Wmma(')!=2:
        raise ValueError('Selected SSM B consumer changed')
    out=text[:begin]+AFTER+text[end:]
    assert out.replace(AFTER,before,1)==text
    assert out.count('__syncthreads()')==text.count('__syncthreads()')
    return out.encode(),dict(canonical_sha256=hashlib.sha256(raw).hexdigest(),
        current_grid4_sha256=hashlib.sha256(fixed).hexdigest(),grid_proof=proof,
        removed_fragment_sha256=hashlib.sha256(before.encode()).hexdigest(),
        only_new_change='One-token-tile LDS B-fragment lookahead',
        reverse_projection_exact=True,cooperative_global_stages_unchanged=True,
        numerical_values_or_K16_order_changed=False,CTA_barriers_unchanged=True,
        private_qualifier_only=True,performance_assessed=False)
def rename(raw,operation):
    out=getattr(base,operation)(raw)
    return out.replace(b'SsmK32Loop',b'SsmBLookahead').replace(b'ssm_k32_loop',b'ssm_b_lookahead').replace(b'ssm-k32-loop',b'ssm-b-lookahead')
if __name__=='__main__':
    import sys
    if sys.argv[1:2]in [['--host-test'],['--entry'],['--native-declarations']]:
        src,dst=map(Path,sys.argv[2:]);op={'--host-test':'host_test','--entry':'entry','--native-declarations':'native_declarations'}[sys.argv[1]]
        dst.write_bytes(rename(src.read_bytes(),op))
    else:
        src,dst=map(Path,sys.argv[1:]);out,proof=compose(src.read_bytes())
        dst.write_bytes(out);dst.with_suffix('.composition.json').write_text(json.dumps(proof,indent=2)+'\n')
