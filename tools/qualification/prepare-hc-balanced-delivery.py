# SPDX-License-Identifier: MIT
"""Prepare a prospective automatic HC policy without editing frozen inputs."""
import base64
import difflib
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[1]).resolve()
OUT.mkdir(parents=True, exist_ok=True)


def replace(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old), count)
    return text.replace(old, new)


def sha(data):
    return hashlib.sha256(data).hexdigest()


paths = ["kernels/hip/qwen_flash/hc_moe_model_entry.inc", "kernels/hip/qwen_flash/hc.hip",
         "cmake/qwen-hc-delivery.cmake", "cmake/gufo-runtime/CMakeLists.txt",
         "tests/test_hc_moe_model_entry.cpp", "tests/qwen_hc_moe_balanced_build_contract.cmake"]
before = {path: (ROOT / path).read_text() for path in paths}
after = dict(before)
diagnostic = "#if defined(LIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC) && LIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC"
either = ("#if (defined(LIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC) && LIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC) || "
          + "\\" + "\n    (defined(LIE_QWEN_HC_MOE_BALANCED_ENABLED) && LIE_QWEN_HC_MOE_BALANCED_ENABLED)")
entry = replace(before[paths[0]], diagnostic, either, 2)
conflict = """#if defined(LIE_QWEN_HC_MOE_BALANCED_ENABLED) && LIE_QWEN_HC_MOE_BALANCED_ENABLED && \
    defined(LIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC) && LIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC
#error "HC balanced normal and diagnostic policies are mutually exclusive"
#endif
"""
entry = replace(entry, "// Shared production enqueue; numerical selection remains with the C17 owner.\n",
                "// Shared production enqueue; numerical selection remains with the C17 owner.\n" + conflict)
setting = """  static const bool balanced=lie_kernel_variant_enabled(
      true,std::getenv("LIE_DIAG_HC_MOE_BALANCED"));"""
entry = replace(entry, setting, diagnostic + "\n" + setting + "\n#else\n"
                "  constexpr bool balanced=true;\n#endif")
after[paths[0]] = entry
after[paths[1]] = replace(before[paths[1]], diagnostic, either)
policy = """
# The shared C17 selector retains the existing phase/shape/span contract.
function(lie_qwen_hc_moe_balanced_default output optimized architecture diagnostic issue_diagnostic register_diagnostic)
  lie_qwen_hc_moe_issue_fence_default(parent "${optimized}" "${architecture}"
    "${issue_diagnostic}" "${register_diagnostic}")
  set(enabled OFF)
  if(parent AND NOT diagnostic)
    set(enabled ON)
  endif()
  set(${output} ${enabled} PARENT_SCOPE)
endfunction()
"""
after[paths[2]] += policy
normal = """lie_qwen_hc_moe_balanced_default(hc_moe_balanced_default_enabled
  "${LIE_QWEN_Q2_OPTIMIZED}" "${LIE_HIP_ARCHITECTURE}"
  "${LIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC}"
  "${LIE_QWEN_HC_MOE_ISSUE_FENCE_MODEL_DIAGNOSTIC}"
  "${LIE_QWEN_HC_REGISTER_EVEN_DIAGNOSTIC}")
set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/hc.hip"
  TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
  "LIE_QWEN_HC_MOE_BALANCED_ENABLED=$<BOOL:${hc_moe_balanced_default_enabled}>")
"""
after[paths[3]] = replace(before[paths[3]], "# HC balanced model qualification end.",
                         normal + "# HC balanced model qualification end.")
test = replace(before[paths[4]], diagnostic,
               "#if defined(LIE_QWEN_HC_MOE_BALANCED_ENABLED) && LIE_QWEN_HC_MOE_BALANCED_ENABLED\n"
               " const bool expected_balanced=true;\n#elif defined(LIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC) && LIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC")
after[paths[4]] = test
after[paths[5]] = replace(before[paths[5]],
    'string(APPEND expected ";LIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC=1")',
    'string(APPEND expected ";LIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC=1;LIE_QWEN_HC_MOE_BALANCED_ENABLED=0")\n'
    '    else()\n'
    '      string(APPEND expected ";LIE_QWEN_HC_MOE_BALANCED_ENABLED=1")')
# Private include rewrites are a host harness detail, not part of the patch.
test = replace(test, '#include "../kernels/hip/qwen_flash/hc_moe_model_entry.inc"',
               '#include "prospective-entry.inc"')
(OUT / "prospective-entry.inc").write_text(entry)
(OUT / "prospective-entry-test.cpp").write_text(test)
(OUT / "prospective-policy.cmake").write_text(after[paths[2]])
runtime = after[paths[3]]
start = runtime.index("option(LIE_QWEN_HC_MOE_ISSUE_FENCE_MODEL_DIAGNOSTIC")
finish = runtime.index("# HC balanced model qualification end.")
block = runtime[start:finish]
block = replace(block, 'include("${LIE_ROOT}/cmake/qwen-hc-delivery.cmake")',
                'include("' + str(OUT / "prospective-policy.cmake") + '")')
(OUT / "prospective-runtime-block.cmake").write_text(block)
# Run the existing updated build contract against a private source view.
view = OUT / "contract-repository"
for path in [paths[1], paths[2], paths[3], paths[5]]:
    target = view / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(after[path])
patch = "".join("".join(difflib.unified_diff(before[path].splitlines(keepends=True),
                     after[path].splitlines(keepends=True), fromfile="a/" + path, tofile="b/" + path))
                for path in paths)
(OUT / "prospective.patch").write_text(patch)
envelopes = {path: dict(sha256=sha(text.encode()), bytes=len(text.encode()),
                        base64=base64.b64encode(text.encode()).decode()) for path, text in after.items()}
(OUT / "prospective-sources.raw.json").write_text(json.dumps(envelopes, indent=2) + "\n")
assert all((ROOT / path).read_text() == before[path] for path in paths)
record = dict(passed=True, applied=False, GPU_used=False, normal_default_changed=False,
              state="PROSPECTIVE_AUTOMATIC_DELIVERY_SOURCE_ONLY_HOST_CHECKS_PENDING",
              original_sha256={path: sha(text.encode()) for path, text in before.items()},
              proposed_sha256={path: sha(text.encode()) for path, text in after.items()},
              proposed_patch_sha256=sha(patch.encode()),
              original_C17_selector_unchanged=True, kernel_math_sources_unchanged=True,
              compiler_and_model_acceptance_pending=True, source_generator_sha256=sha(Path(__file__).read_bytes()))
(OUT / "source-proof.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(dict(passed=True, applied=False, source_files=len(paths))))
