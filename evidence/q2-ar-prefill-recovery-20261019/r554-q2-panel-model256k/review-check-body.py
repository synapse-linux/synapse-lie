# SPDX-License-Identifier: MIT
def check(r,want):
 assert sha(r/'plan.json')==want;p=json.loads((r/'plan.json').read_text())
 assert p['schema']=='synapse-lie.q2-panel-model256k.v1'and p['case_specs']==expected_specs()
 assert p['cases']==[s['name']for s in expected_specs()]and p['candidate_is_normal_default']is False
 for n,d in p['staged_sha256'].items():assert sha(r/n)==d,n
 b=json.loads((r/'binding.json').read_text())
 assert b['passed']and b['shared_frontends']and b['private_model_caller_bound']
 assert b['all36_parent_GPU_images_byte_exact']and b['numerical_or_shader_rebuilds']==0
 assert b['build_receipt_sha256']==p['build_receipt_sha256']
 assert b['binary_sha256']==p['control_binary_sha256']==p['candidate_binary_sha256']==p['staged_sha256']['qwen-control']==p['staged_sha256']['qwen-candidate']
 assert not b['new_precision_narrowing']and not b['new_quantization']
 assert p['same_binary']is True and p['same_executable_path']is True and p['normal_default_changed']is False
 assert p['variant_environment_by_arm']=={'OFF':'0','ON':'1'}and p['selector']=='LIE_DIAG_Q2_WEIGHT_PANEL'
 assert p['profile_depths']==[262144]
 for k in ['graph_symbols','kernel_names','expected_image','slots','mirror_bytes']:assert p[k]==b[k]
 profiles=[profile_check(r,i,p)for i in [0,1]]
 runs=[check_case(r,i,p)for i in range(2,8)]
 for v in profiles:assert v['output_ids']==runs[0]['points'][v['depth']//2048-1]['native_output_ids'][:1]
 return dict(passed=True,runs=runs,profiles=profiles,points=rates(runs),profile_ledgers=[timing_ledger(*profiles,p)],
  actual_original_model_frontiers=770,measured_frontiers=512,predeclared_warmup_frontiers=256,diagnostic_frontiers=2,
  all_physical_prefixes_and_full_native_outputs_checked=True,actual_panel_pack_and_consumer_launches_verified=True,
  unchanged_other_dispatch_geometry_verified=True,loaded_selected_whole_images_verified=True,
  normal_default_changed=False,quality_assessed=False,MTP_optimization_paused=True,excluded_samples=0,ABBA=True)
