	.amdgcn_target "amdgcn-amd-amdhsa-unknown-gfx1151"
	.amdhsa_code_object_version 6
	.text
	.hidden	ssm_stream_scale_native         ; -- Begin function ssm_stream_scale_native
	.globl	ssm_stream_scale_native
	.p2align	7
	.type	ssm_stream_scale_native,@function
ssm_stream_scale_native:                ; @ssm_stream_scale_native
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mov_b32 s4, exec_lo
	s_delay_alu instid0(SALU_CYCLE_1)
	s_mov_b32 s5, s4
.LBB0_1:                                ; =>This Inner Loop Header: Depth=1
	v_readfirstlane_b32 s0, v0
	v_readfirstlane_b32 s1, v1
	v_readfirstlane_b32 s2, v2
	v_readfirstlane_b32 s3, v3
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)
	v_cmpx_eq_u64_e32 s[0:1], v[0:1]
	v_cmpx_eq_u64_e32 s[2:3], v[2:3]
	buffer_load_u16 v5, v4, s[0:3], 0 offen
	s_and_not1_wrexec_b32 s5, s5
                                        ; implicit-def: $vgpr0_vgpr1_vgpr2_vgpr3
                                        ; implicit-def: $vgpr4
	s_cbranch_execnz .LBB0_1
; %bb.2:
	s_mov_b32 exec_lo, s4
	s_waitcnt vmcnt(0)
	v_mov_b32_e32 v0, v5
	s_setpc_b64 s[30:31]
.Lfunc_end0:
	.size	ssm_stream_scale_native, .Lfunc_end0-ssm_stream_scale_native
                                        ; -- End function
	.set .Lssm_stream_scale_native.num_vgpr, 6
	.set .Lssm_stream_scale_native.num_agpr, 0
	.set .Lssm_stream_scale_native.numbered_sgpr, 32
	.set .Lssm_stream_scale_native.num_named_barrier, 0
	.set .Lssm_stream_scale_native.private_seg_size, 0
	.set .Lssm_stream_scale_native.uses_vcc, 0
	.set .Lssm_stream_scale_native.uses_flat_scratch, 0
	.set .Lssm_stream_scale_native.has_dyn_sized_stack, 0
	.set .Lssm_stream_scale_native.has_recursion, 0
	.set .Lssm_stream_scale_native.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Function info:
; codeLenInByte = 76
; TotalNumSgprs: 32
; NumVgprs: 6
; ScratchSize: 0
; MemoryBound: 0
	.text
	.hidden	ssm_stream_scale_candidate      ; -- Begin function ssm_stream_scale_candidate
	.globl	ssm_stream_scale_candidate
	.p2align	7
	.type	ssm_stream_scale_candidate,@function
ssm_stream_scale_candidate:             ; @ssm_stream_scale_candidate
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mov_b32 s4, exec_lo
	s_delay_alu instid0(SALU_CYCLE_1)
	s_mov_b32 s5, s4
.LBB1_1:                                ; =>This Inner Loop Header: Depth=1
	v_readfirstlane_b32 s0, v0
	v_readfirstlane_b32 s1, v1
	v_readfirstlane_b32 s2, v2
	v_readfirstlane_b32 s3, v3
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)
	v_cmpx_eq_u64_e32 s[0:1], v[0:1]
	v_cmpx_eq_u64_e32 s[2:3], v[2:3]
	buffer_load_u16 v5, v4, s[0:3], 0 offen slc
	s_and_not1_wrexec_b32 s5, s5
                                        ; implicit-def: $vgpr0_vgpr1_vgpr2_vgpr3
                                        ; implicit-def: $vgpr4
	s_cbranch_execnz .LBB1_1
; %bb.2:
	s_mov_b32 exec_lo, s4
	s_waitcnt vmcnt(0)
	v_mov_b32_e32 v0, v5
	s_setpc_b64 s[30:31]
.Lfunc_end1:
	.size	ssm_stream_scale_candidate, .Lfunc_end1-ssm_stream_scale_candidate
                                        ; -- End function
	.set .Lssm_stream_scale_candidate.num_vgpr, 6
	.set .Lssm_stream_scale_candidate.num_agpr, 0
	.set .Lssm_stream_scale_candidate.numbered_sgpr, 32
	.set .Lssm_stream_scale_candidate.num_named_barrier, 0
	.set .Lssm_stream_scale_candidate.private_seg_size, 0
	.set .Lssm_stream_scale_candidate.uses_vcc, 0
	.set .Lssm_stream_scale_candidate.uses_flat_scratch, 0
	.set .Lssm_stream_scale_candidate.has_dyn_sized_stack, 0
	.set .Lssm_stream_scale_candidate.has_recursion, 0
	.set .Lssm_stream_scale_candidate.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Function info:
; codeLenInByte = 76
; TotalNumSgprs: 32
; NumVgprs: 6
; ScratchSize: 0
; MemoryBound: 0
	.text
	.hidden	ssm_stream_codes_native         ; -- Begin function ssm_stream_codes_native
	.globl	ssm_stream_codes_native
	.p2align	7
	.type	ssm_stream_codes_native,@function
ssm_stream_codes_native:                ; @ssm_stream_codes_native
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mov_b32 s4, exec_lo
	s_delay_alu instid0(SALU_CYCLE_1)
	s_mov_b32 s5, s4
.LBB2_1:                                ; =>This Inner Loop Header: Depth=1
	v_readfirstlane_b32 s0, v0
	v_readfirstlane_b32 s1, v1
	v_readfirstlane_b32 s2, v2
	v_readfirstlane_b32 s3, v3
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)
	v_cmpx_eq_u64_e32 s[0:1], v[0:1]
	v_cmpx_eq_u64_e32 s[2:3], v[2:3]
	buffer_load_b128 v[5:8], v4, s[0:3], 0 offen
	s_and_not1_wrexec_b32 s5, s5
                                        ; implicit-def: $vgpr0_vgpr1_vgpr2_vgpr3
                                        ; implicit-def: $vgpr4
	s_cbranch_execnz .LBB2_1
; %bb.2:
	s_mov_b32 exec_lo, s4
	s_waitcnt vmcnt(0)
	v_dual_mov_b32 v0, v5 :: v_dual_mov_b32 v1, v6
	v_dual_mov_b32 v2, v7 :: v_dual_mov_b32 v3, v8
	s_setpc_b64 s[30:31]
.Lfunc_end2:
	.size	ssm_stream_codes_native, .Lfunc_end2-ssm_stream_codes_native
                                        ; -- End function
	.set .Lssm_stream_codes_native.num_vgpr, 9
	.set .Lssm_stream_codes_native.num_agpr, 0
	.set .Lssm_stream_codes_native.numbered_sgpr, 32
	.set .Lssm_stream_codes_native.num_named_barrier, 0
	.set .Lssm_stream_codes_native.private_seg_size, 0
	.set .Lssm_stream_codes_native.uses_vcc, 0
	.set .Lssm_stream_codes_native.uses_flat_scratch, 0
	.set .Lssm_stream_codes_native.has_dyn_sized_stack, 0
	.set .Lssm_stream_codes_native.has_recursion, 0
	.set .Lssm_stream_codes_native.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Function info:
; codeLenInByte = 88
; TotalNumSgprs: 32
; NumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
	.text
	.hidden	ssm_stream_codes_candidate      ; -- Begin function ssm_stream_codes_candidate
	.globl	ssm_stream_codes_candidate
	.p2align	7
	.type	ssm_stream_codes_candidate,@function
ssm_stream_codes_candidate:             ; @ssm_stream_codes_candidate
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mov_b32 s4, exec_lo
	s_delay_alu instid0(SALU_CYCLE_1)
	s_mov_b32 s5, s4
.LBB3_1:                                ; =>This Inner Loop Header: Depth=1
	v_readfirstlane_b32 s0, v0
	v_readfirstlane_b32 s1, v1
	v_readfirstlane_b32 s2, v2
	v_readfirstlane_b32 s3, v3
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)
	v_cmpx_eq_u64_e32 s[0:1], v[0:1]
	v_cmpx_eq_u64_e32 s[2:3], v[2:3]
	buffer_load_b128 v[5:8], v4, s[0:3], 0 offen slc
	s_and_not1_wrexec_b32 s5, s5
                                        ; implicit-def: $vgpr0_vgpr1_vgpr2_vgpr3
                                        ; implicit-def: $vgpr4
	s_cbranch_execnz .LBB3_1
; %bb.2:
	s_mov_b32 exec_lo, s4
	s_waitcnt vmcnt(0)
	v_dual_mov_b32 v0, v5 :: v_dual_mov_b32 v1, v6
	v_dual_mov_b32 v2, v7 :: v_dual_mov_b32 v3, v8
	s_setpc_b64 s[30:31]
.Lfunc_end3:
	.size	ssm_stream_codes_candidate, .Lfunc_end3-ssm_stream_codes_candidate
                                        ; -- End function
	.set .Lssm_stream_codes_candidate.num_vgpr, 9
	.set .Lssm_stream_codes_candidate.num_agpr, 0
	.set .Lssm_stream_codes_candidate.numbered_sgpr, 32
	.set .Lssm_stream_codes_candidate.num_named_barrier, 0
	.set .Lssm_stream_codes_candidate.private_seg_size, 0
	.set .Lssm_stream_codes_candidate.uses_vcc, 0
	.set .Lssm_stream_codes_candidate.uses_flat_scratch, 0
	.set .Lssm_stream_codes_candidate.has_dyn_sized_stack, 0
	.set .Lssm_stream_codes_candidate.has_recursion, 0
	.set .Lssm_stream_codes_candidate.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Function info:
; codeLenInByte = 88
; TotalNumSgprs: 32
; NumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
	.text
	.p2alignl 7, 3214868480
	.fill 96, 4, 3214868480
	.section	.AMDGPU.gpr_maximums,"",@progbits
	.set amdgpu.max_num_vgpr, 9
	.set amdgpu.max_num_agpr, 0
	.set amdgpu.max_num_sgpr, 32
	.set amdgpu.max_num_named_barrier, 0
	.text
	.ident	"clang version 23.1.4"
	.section	".note.GNU-stack","",@progbits
	.addrsig
	.amdgpu_metadata
---
amdhsa.kernels:  []
amdhsa.target:   amdgcn-amd-amdhsa-unknown-gfx1151
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
