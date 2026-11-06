# SPDX-License-Identifier: MIT
"""Private two-mark qualifier over the retained complete-array score fixture.

No generation, numeric oracle, guards, immutable checking, archive comparison,
input rotation or event timing body is reimplemented. The selected scorer and
both numerical mark objects are imported unchanged, never rebuilt here.
"""
import hashlib
import json
from pathlib import Path

PARENT = 'db218cd360a00678dabe9aab1ed664e3e699976e8cfc522b9d6033a6c70e58f7'


def compose(raw):
    if hashlib.sha256(raw).hexdigest() != PARENT:
        raise ValueError('Full-array fixture parent differs')
    text = raw.decode()
    edits = []
    def replace(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError('Private fixture anchor missing or ambiguous: '+old[:80])
        at = text.index(old)
        edits.append((at, old, new))
        text = text[:at]+new+text[at+len(old):]
    replace('#include "indexer-query-pair.h"', '#include "indexer-query-pair.h"\n#include "indexer-word-launch.h"')
    start = text.index('#ifdef LIE_QUALIFY_INDEXER_FLOAT_CARRY\n')
    end = text.index('static constexpr std::array<unsigned,4> Depths')
    replace(text[start:end], 'static constexpr bool CarryStudy=true;\nstatic constexpr unsigned Arms=2;\n')
    start = text.index('// All six permutations')
    end = text.index('struct Spec', start)
    replace(text[start:end], '')
    start = text.index(' void run(unsigned arm,hipStream_t stream)')
    end = text.index(' bool immutable()', start)
    replace(text[start:end], ''' void run(unsigned arm,hipStream_t stream){auto b=binding(arm);
  require(lie_qualify_indexer_word_run(&b,stream,arm==1),"Word mark chain refused");
  check(hipGetLastError());}
''')
    start = text.index('static void graph_contract(')
    end = text.index('int main(', start)
    replace(text[start:end], '#include "indexer-word-graph.inc"\n')
    start = text.index(' if(CarryStudy&&argc==2')
    end = text.index(' if(argc!=3', start)
    replace(text[start:end], ''' if(argc==2&&!std::strcmp(argv[1],"--build-info")){std::puts("{\\"synthetic\\":true,\\"model_inference\\":false,\\"target\\":\\"gfx1151\\",\\"operator\\":\\"indexer-word-mark\\",\\"arms\\":[\\"selected-four-native-mark\\",\\"selected-four-word-mark\\"],\\"contexts\\":[8192,32768,131072,262144],\\"numeric_cases\\":24,\\"queries\\":\\"F32\\",\\"pooled_keys\\":\\"F16\\",\\"scores\\":\\"F32\\",\\"same_scorer\\":true,\\"distinct_marks\\":true,\\"performance_assessed\\":false}");return 0;}
''')
    replace('bytes(archive,CarryStudy?"LIEIXP02":"LIEIXP01",8);',
            'require(lie_indexer_word_launch_reset(),"Launch owner reset");bytes(archive,"LIEIXW01",8);')
    replace('if(i==0)lie::qualify::capture_loaded_images(std::filesystem::path(argv[2]).parent_path(),CarryStudy);',
            'if(i==0){require(lie_indexer_word_launch_seal(),"Kernel identity sealing");lie::qualify::capture_loaded_images(std::filesystem::path(argv[2]).parent_path(),true);}')
    replace('graph_contract(g,513,65600);', 'graph_contract(g,d);')
    start = text.index('   if(CarryStudy)std::puts(')
    end = text.index('   for(unsigned replay=', start)
    replace(text[start:end], '')
    replace('timing_graph_contract(gs,depth);', 'timing_graph_contract(gs,banks,depth);')
    replace('unsigned arm=CarryStudy?Orders[round%6][order]:(round+order)%2;',
            'unsigned arm=(round+order)%2;')
    start = text.index('    if constexpr(CarryStudy)std::printf(')
    end = text.index('++timings;', start)
    original = text[start:end]
    two_arm = original[original.index('else std::printf(')+len('else '):]
    replace(original, '    '+two_arm)
    replace('  complete=true;', '''  const auto launches=lie_indexer_word_launch_statistics();
  require(launches.control_chains==49&&launches.candidate_chains==49&&
    launches.forwarded_calls==196&&launches.suppressed_native_calls==49&&
    launches.discoveries==3&&launches.refusals==0&&launches.sealed&&!launches.active,
    "Complete actual launch binding ledger");
  std::puts("{\\"launch_binding_contract\\":true,\\"control_chains\\":49,\\"candidate_chains\\":49,\\"forwarded_calls\\":196,\\"suppressed_native_calls\\":49,\\"identity_discoveries\\":3,\\"refusals\\":0,\\"sealed\\":true}");
  complete=true;''')
    inverse = text
    for at, old, new in reversed(edits):
        if inverse[at:at+len(new)] != new:
            raise ValueError('Private fixture inverse differs')
        inverse = inverse[:at]+old+inverse[at+len(new):]
    if inverse != raw.decode():
        raise ValueError('Private fixture inverse is not exact')
    # Extract unchanged data/oracle-facing bodies from both versions. These
    # comparisons are independent of the selection/graph/plumbing edits.
    def region(value, begin, end):
        return value[value.index(begin):value.index(end, value.index(begin))]
    parent = raw.decode()
    preserved = [('case_generators', 'struct Spec', ' void run(unsigned arm'),
        ('immutable_archive_guards', ' bool immutable()', 'static void graph_contract(')]
    for name, begin, end in preserved:
        tail = '#include "indexer-word-graph.inc"' if name == 'immutable_archive_guards' else end
        if region(parent, begin, end) != region(text, begin, tail):
            raise ValueError('Preserved fixture body changed: '+name)
    result = text.encode()
    receipt = dict(passed=True, parent_sha256=PARENT,
        generated_sha256=hashlib.sha256(result).hexdigest(), edits=len(edits), inverse_exact=True,
        numerical_generation_and_guard_archive_bodies_exact=True,
        same_selected_scorer=True, native_and_candidate_marks_distinct=True,
        numerical_objects_rebuilt=False, model_default_changed=False,
        GPU_used=False, GPU_numerically_qualified=False, performance_measured=False)
    return result, receipt


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--parent', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--reuse-exact', action='store_true')
    args = ap.parse_args()
    result, receipt = compose(args.parent.read_bytes())
    if args.output.exists():
        if not args.reuse_exact or args.output.is_symlink() or args.output.read_bytes() != result:
            raise ValueError('Existing private GPU source differs')
    else:
        with args.output.open('xb') as f:
            f.write(result)
    print(json.dumps(receipt))
