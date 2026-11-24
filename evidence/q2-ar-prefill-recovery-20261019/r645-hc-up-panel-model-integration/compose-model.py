# SPDX-License-Identifier: MIT
"""Reversible HC private source hooks over the selected common model engine."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
base=R/'build/q2-indexer-carry-normal-r406/provider-source'
sub='src/models/qwen38_flash_next/'
entries=[]
def edit(file,old,new):entries.append(dict(path=sub+file,old=old,new=new))
edit('kernels/rocm/device_model.hpp','#include "lie/qwen_q8_planar_owner.h"',
 '#include "lie/qwen_q8_planar_owner.h"\n#include "lie/qwen_hc_up_panel_model.h"')
edit('kernels/rocm/device_model.hpp','  const Config& config() const noexcept { return config_; }',
 '''#if LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC
  bool LiePrepareHcUpPanels(std::uint64_t,std::uint32_t,std::uint64_t,bool,std::string*);
  bool LieCloseHcUpPanels(std::string*);
  lie_gpu_weight_mirror_owner* LieHcUpPanelOwner() const noexcept { return lie_hc_panels_; }
  lie_qwen_hc_up_panel_mode LieHcUpPanelMode() const noexcept { return lie_hc_panel_mode_; }
#endif
  const Config& config() const noexcept { return config_; }''')
edit('kernels/rocm/device_model.hpp','  std::size_t max_q8_cols_{32};',
 '''  std::size_t max_q8_cols_{32};
#if LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC
  lie_gpu_weight_mirror_owner* lie_hc_panels_{nullptr};
  lie_gpu_resources* lie_hc_panel_pending_{nullptr};
  lie_qwen_hc_up_panel_mode lie_hc_panel_mode_{LIE_QWEN_HC_UP_PANEL_DISABLED};
  bool lie_hc_panel_attempted_{false};
  std::size_t lie_hc_panel_accounted_{0};
#endif''')
for file in ('kernels/rocm/device_model.cpp','kernels/rocm/executor.cpp'):
 edit(file,'#include "lie/hip_gpu_resources.hpp"',
  '#include "lie/hip_gpu_resources.hpp"\n#if LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC\n#include "qualification/hc-up-panel-probe.h"\n#endif')
edit('kernels/rocm/device_model.cpp','bool DeviceModel::LieCloseResources(std::string* error) {',
 '''#include "hip/qwen-hc-up-panel-model.inc"

bool DeviceModel::LieCloseResources(std::string* error) {
#if LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC
  if(!LieCloseHcUpPanels(error))return false;
#endif''')
edit('engine.cpp','      case LIE_QWEN_BUILD_FINISH:\n        m->options_.lie_steering_values={};',
 '''      case LIE_QWEN_BUILD_FINISH:
#if LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC
        if(!m->device_->LiePrepareHcUpPanels(
              m->SessionBytes(core::SessionMode::kAutoregressive,options.max_context),
              options.decode_concurrency,m->DeferredScratchBytes(),
              static_cast<bool>(m->vision_ && *m->vision_),error_msg) ||
           !m->executor_->LieBindHcUpPanels(error_msg))return LIE_BACKEND_FAILED;
#endif
        m->options_.lie_steering_values={};''')
edit('kernels/rocm/executor.hpp','  bool LieCloseResources(std::string* error);\n  void LieBindAttentionDispatch',
 '''  bool LieCloseResources(std::string* error);
#if LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC
  bool LieBindHcUpPanels(std::string*);
  bool LieDropHcUpPanels(std::string*);
#endif
  void LieBindAttentionDispatch''')
edit('kernels/rocm/executor.hpp','  mutable lie_qwen_stage_cache stage_cache_{};',
 '''  mutable lie_qwen_stage_cache stage_cache_{};
#if LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC
  lie_gpu_weight_mirror_borrow lie_hc_panel_borrow_{};
  bool LieHcUpPanelMix(const DeviceMixer&,const lie_qwen_hqv_binding*,const float*,
      float*,float*,std::uint32_t,bool,bool,const float*,const float*,bool*,std::string*) const;
#endif''')
edit('kernels/rocm/executor.cpp','bool Executor::LieCloseResources(std::string* error) {',
 '#include "hip/qwen-hc-up-panel-executor.inc"\n\nbool Executor::LieCloseResources(std::string* error) {')
edit('kernels/rocm/executor.cpp','  stream_=nullptr;counts_ready_=nullptr;return true;',
 '''  stream_=nullptr;counts_ready_=nullptr;
#if LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC
  if(!LieDropHcUpPanels(error))return false;
#endif
  return true;''')
edit('kernels/rocm/executor.cpp','  if(!lie::hip_resources::Good(a,error_msg))return false;\n  return true;',
 '''  if(!lie::hip_resources::Good(a,error_msg))return false;
#if LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC
  if(model.LieHcUpPanelOwner()&&!e->LieBindHcUpPanels(error_msg))return false;
#endif
  return true;''')
edit('kernels/rocm/executor.cpp',
 '''  } else if (epilogue_route.kind == LIE_QWEN_HC_EPILOGUE_DEFERRED) {
    if (!HcMixDeferredNorm(''',
 '''  } else if (epilogue_route.kind == LIE_QWEN_HC_EPILOGUE_DEFERRED) {
    bool lie_panel_handled=false;
#if LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC
    if(!LieHcUpPanelMix(m,nullptr,res,mixed,inject,n_tokens,ordinary_prefill,
        fused_inject,deferred.scales,deferred.gamma,&lie_panel_handled,error_msg))return false;
#endif
    if (!lie_panel_handled && !HcMixDeferredNorm(''')
edit('kernels/rocm/executor.cpp',
 '''    if (use_q8_view) {
      if (!lie_hip_qwen_hc_q8_norm_view_mix(&view_binding,stream_)) {''',
 '''    if (use_q8_view) {
      bool lie_panel_handled=false;
#if LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC
      if(!LieHcUpPanelMix(m,&view_binding,res,mixed,inject,n_tokens,ordinary_prefill,
          false,nullptr,nullptr,&lie_panel_handled,error_msg))return false;
#endif
      if (!lie_panel_handled && !lie_hip_qwen_hc_q8_norm_view_mix(&view_binding,stream_)) {''')
manifest=dict(source_pin='f783fedb9bea2ec7de941f6da4e02f4a4596b29e',
 purpose='Private R644 original-F16 HC panel shared model preparation, lifetime and two consumer hooks; no normal selection',edits=entries)
manifest['SPDX-License-Identifier']='MIT'
(R/'adapters/gufo-state/qwen-hc-up-panel-model-candidate-edits.json').write_text(json.dumps(manifest,indent=2)+'\n')
B=R/'build/hc-up-panel-model-r645/source';B.mkdir(parents=True,exist_ok=True)
identity={}
for name in dict.fromkeys(e['path'] for e in entries):
 original=R/'build/attention-fixed-surface-normal-tests-r482/executor.cpp' if name.endswith('/executor.cpp') else base/name
 raw=original.read_text();s=raw
 for e in entries:
  if e['path']!=name:continue
  assert s.count(e['old'])==1,(name,e['old'],s.count(e['old']))
  s=s.replace(e['old'],e['new'])
 inverse=s
 for e in reversed(entries):
  if e['path']==name:
   assert inverse.count(e['new'])==1;inverse=inverse.replace(e['new'],e['old'])
 assert inverse==raw
 out=B/name;out.parent.mkdir(parents=True,exist_ok=True);out.write_text(s)
 identity[name]=dict(parent=str(original.relative_to(R)),parent_sha256=hashlib.sha256(raw.encode()).hexdigest(),candidate_sha256=hashlib.sha256(s.encode()).hexdigest())
(H/'composition.json').write_text(json.dumps(dict(passed=True,GPU_used=False,files=identity,edits=len(entries),full_inverse_exact=True),indent=2)+'\n')
print(json.dumps(dict(passed=True,files=len(identity),edits=len(entries),full_inverse_exact=True)))
