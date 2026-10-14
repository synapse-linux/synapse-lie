
/tmp/glm53-packed-isa-ku3pu399/bench.1.hipv4-amdgcn-amd-amdhsa--gfx1151:	file format elf64-amdgpu

Disassembly of section .text:

0000000000008500 <_ZN10glm53_qwenL18q8_decode_pipelineILj4096EEEvPKNS_10block_q8_0EPKNS_10block_q8_1EPfj>:
	s_load_b32 s3, s[0:1], 0x18                                // 000000008500: F40000C0 F8000018
	s_waitcnt lgkmcnt(0)                                       // 000000008508: BF89FC07
	s_cmp_ge_u32 s2, s3                                        // 00000000850C: BF090302
	s_cbranch_scc1 155                                         // 000000008510: BFA2009B <_ZN10glm53_qwenL18q8_decode_pipelineILj4096EEEvPKNS_10block_q8_0EPKNS_10block_q8_1EPfj+0x280>
	s_clause 0x1                                               // 000000008514: BF850001
	s_load_b128 s[4:7], s[0:1], null                           // 000000008518: F4080100 F8000000
	s_load_b64 s[0:1], s[0:1], 0x10                            // 000000008520: F4040000 F8000010
	v_lshrrev_b32_e32 v1, 2, v0                                // 000000008528: 32020082
	v_dual_mov_b32 v5, 0 :: v_dual_and_b32 v2, 3, v0           // 00000000852C: CA240080 05020083
	s_mul_i32 s8, s2, 0x1100                                   // 000000008534: 9608FF02 00001100
	s_mul_hi_u32 s3, s2, 0x1100                                // 00000000853C: 9683FF02 00001100
	s_delay_alu instid0(VALU_DEP_1)                            // 000000008544: BF870001
	v_lshlrev_b32_e32 v6, 3, v2                                // 000000008548: 300C0483
	s_waitcnt lgkmcnt(0)                                       // 00000000854C: BF89FC07
	v_mad_u64_u32 v[3:4], null, v1, 36, s[6:7]                 // 000000008550: D6FE7C03 00194901
	s_add_u32 s4, s4, s8                                       // 000000008558: 80040804
	s_addc_u32 s5, s5, s3                                      // 00000000855C: 82050305
	s_mov_b32 s3, 0                                            // 000000008560: BE830080
	v_mad_u64_u32 v[1:2], null, v1, 34, s[4:5]                 // 000000008564: D6FE7C01 00114501
	s_mov_b32 s4, -16                                          // 00000000856C: BE8400D0
	v_add_co_u32 v3, vcc_lo, 0x120, v3                         // 000000008570: D7006A03 000206FF 00000120
	s_delay_alu instid0(VALU_DEP_1)                            // 00000000857C: BF870001
	v_add_co_ci_u32_e64 v4, null, 0, v4, vcc_lo                // 000000008580: D5207C04 01AA0880
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000008588: BF870092
	v_add_co_u32 v8, vcc_lo, v3, v6                            // 00000000858C: D7006A08 00020D03
	v_add_co_ci_u32_e64 v9, null, 0, v4, vcc_lo                // 000000008594: D5207C09 01AA0880
	v_add_co_u32 v10, vcc_lo, v1, v6                           // 00000000859C: D7006A0A 00020D01
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000085A4: BF870001
	v_add_co_ci_u32_e64 v11, null, 0, v2, vcc_lo               // 0000000085A8: D5207C0B 01AA0480
	global_load_d16_b16 v7, v[1:2], off                        // 0000000085B0: DC820000 077C0001
	s_clause 0x2                                               // 0000000085B8: BF850002
	global_load_b32 v16, v[3:4], off offset:-288               // 0000000085BC: DC521EE0 107C0003
	global_load_b32 v17, v[3:4], off                           // 0000000085C4: DC520000 117C0003
	global_load_b64 v[12:13], v[8:9], off offset:-284          // 0000000085CC: DC561EE4 0C7C0008
	s_clause 0x1                                               // 0000000085D4: BF850001
	global_load_b64 v[14:15], v[10:11], off offset:2           // 0000000085D8: DC560002 0E7C000A
	global_load_b64 v[10:11], v[10:11], off offset:274         // 0000000085E0: DC560112 0A7C000A
	global_load_b64 v[8:9], v[8:9], off offset:4               // 0000000085E8: DC560004 087C0008
	global_load_d16_hi_b16 v7, v[1:2], off offset:272          // 0000000085F0: DC8E0110 077C0001
	v_add_co_u32 v1, vcc_lo, 0x220, v1                         // 0000000085F8: D7006A01 000202FF 00000220
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 000000008604: BF8700A1
	v_add_co_ci_u32_e64 v2, null, 0, v2, vcc_lo                // 000000008608: D5207C02 01AA0480
	v_add_co_u32 v3, vcc_lo, 0x240, v3                         // 000000008610: D7006A03 000206FF 00000240
	v_add_co_ci_u32_e64 v4, null, 0, v4, vcc_lo                // 00000000861C: D5207C04 01AA0880
	s_add_i32 s4, s4, 16                                       // 000000008624: 81049004
	s_delay_alu instid0(SALU_CYCLE_1)                          // 000000008628: BF870009
	s_cmpk_gt_u32 s4, 0x6f                                     // 00000000862C: B584006F
	s_waitcnt vmcnt(0)                                         // 000000008630: BF8903F7
	v_cvt_f32_f16_e32 v18, v7.l                                // 000000008634: 7E241707
	v_dot4_i32_iu8 v12, v14, v12, 0 neg_lo:[1,1,0]             // 000000008638: CC16400C 7A02190E
	v_cvt_f32_f16_e32 v14, v16.l                               // 000000008640: 7E1C1710
	v_dot4_i32_iu8 v8, v10, v8, 0 neg_lo:[1,1,0]               // 000000008644: CC164008 7A02110A
	v_cvt_f32_f16_e32 v7, v7.h                                 // 00000000864C: 7E0E1787
	s_delay_alu instid0(VALU_DEP_4) | instskip(SKIP_3) | instid1(VALU_DEP_4)// 000000008650: BF870244
	v_dot4_i32_iu8 v10, v15, v13, v12 neg_lo:[1,1,0]           // 000000008654: CC16400A 7C321B0F
	v_cvt_f32_f16_e32 v12, v17.l                               // 00000000865C: 7E181711
	v_mul_f32_e32 v13, v18, v14                                // 000000008660: 101A1D12
	v_dot4_i32_iu8 v8, v11, v9, v8 neg_lo:[1,1,0]              // 000000008664: CC164008 7C22130B
	v_cvt_f32_i32_e32 v9, v10                                  // 00000000866C: 7E120B0A
	s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_3)// 000000008670: BF870194
	v_mul_f32_e32 v7, v7, v12                                  // 000000008674: 100E1907
	v_cvt_f32_i32_e32 v8, v8                                   // 000000008678: 7E100B08
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000000867C: BF870093
	v_fmac_f32_e32 v5, v13, v9                                 // 000000008680: 560A130D
	v_fmac_f32_e32 v5, v7, v8                                  // 000000008684: 560A1107
	s_cbranch_scc0 65471                                       // 000000008688: BFA1FFBF <_ZN10glm53_qwenL18q8_decode_pipelineILj4096EEEvPKNS_10block_q8_0EPKNS_10block_q8_1EPfj+0x88>
	v_mbcnt_lo_u32_b32 v1, -1, 0                               // 00000000868C: D71F0001 000100C1
	s_mov_b32 s4, exec_lo                                      // 000000008694: BE84007E
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_2) | instid1(VALU_DEP_3)// 000000008698: BF8701B1
	v_xor_b32_e32 v2, 16, v1                                   // 00000000869C: 3A040290
	v_xor_b32_e32 v3, 8, v1                                    // 0000000086A0: 3A060288
	v_xor_b32_e32 v4, 4, v1                                    // 0000000086A4: 3A080284
	v_cmp_gt_i32_e32 vcc_lo, 32, v2                            // 0000000086A8: 7C8804A0
	v_cndmask_b32_e32 v2, v1, v2, vcc_lo                       // 0000000086AC: 02040501
	s_delay_alu instid0(VALU_DEP_4) | instskip(SKIP_3) | instid1(VALU_DEP_1)// 0000000086B0: BF8700C4
	v_cmp_gt_i32_e32 vcc_lo, 32, v3                            // 0000000086B4: 7C8806A0
	v_cndmask_b32_e32 v3, v1, v3, vcc_lo                       // 0000000086B8: 02060701
	v_cmp_gt_i32_e32 vcc_lo, 32, v4                            // 0000000086BC: 7C8808A0
	v_cndmask_b32_e32 v4, v1, v4, vcc_lo                       // 0000000086C0: 02080901
	v_lshlrev_b32_e32 v4, 2, v4                                // 0000000086C4: 30080882
	s_delay_alu instid0(VALU_DEP_4)                            // 0000000086C8: BF870004
	v_lshlrev_b32_e32 v3, 2, v3                                // 0000000086CC: 30060682
	v_lshlrev_b32_e32 v2, 2, v2                                // 0000000086D0: 30040482
	ds_bpermute_b32 v2, v2, v5                                 // 0000000086D4: DACC0000 02000502
	s_waitcnt lgkmcnt(0)                                       // 0000000086DC: BF89FC07
	v_add_f32_e32 v2, v5, v2                                   // 0000000086E0: 06040505
	ds_bpermute_b32 v3, v3, v2                                 // 0000000086E4: DACC0000 03000203
	s_waitcnt lgkmcnt(0)                                       // 0000000086EC: BF89FC07
	v_add_f32_e32 v2, v2, v3                                   // 0000000086F0: 06040702
	ds_bpermute_b32 v3, v4, v2                                 // 0000000086F4: DACC0000 03000204
	v_xor_b32_e32 v4, 2, v1                                    // 0000000086FC: 3A080282
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 000000008700: BF8700A1
	v_cmp_gt_i32_e32 vcc_lo, 32, v4                            // 000000008704: 7C8808A0
	v_cndmask_b32_e32 v4, v1, v4, vcc_lo                       // 000000008708: 02080901
	v_lshlrev_b32_e32 v4, 2, v4                                // 00000000870C: 30080882
	s_waitcnt lgkmcnt(0)                                       // 000000008710: BF89FC07
	v_add_f32_e32 v2, v2, v3                                   // 000000008714: 06040702
	ds_bpermute_b32 v3, v4, v2                                 // 000000008718: DACC0000 03000204
	v_xor_b32_e32 v4, 1, v1                                    // 000000008720: 3A080281
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_2) | instid1(VALU_DEP_1)// 000000008724: BF8700B1
	v_cmp_gt_i32_e32 vcc_lo, 32, v4                            // 000000008728: 7C8808A0
	s_waitcnt lgkmcnt(0)                                       // 00000000872C: BF89FC07
	v_dual_cndmask_b32 v4, v1, v4 :: v_dual_add_f32 v1, v2, v3 // 000000008730: CA480901 04000702
	v_lshlrev_b32_e32 v2, 2, v4                                // 000000008738: 30040882
	ds_bpermute_b32 v2, v2, v1                                 // 00000000873C: DACC0000 02000102
	v_cmpx_eq_u32_e32 0, v0                                    // 000000008744: 7D940080
	s_cbranch_execz 13                                         // 000000008748: BFA5000D <_ZN10glm53_qwenL18q8_decode_pipelineILj4096EEEvPKNS_10block_q8_0EPKNS_10block_q8_1EPfj+0x280>
	s_waitcnt lgkmcnt(0)                                       // 00000000874C: BF89FC07
	v_dual_add_f32 v0, v1, v2 :: v_dual_mov_b32 v1, 0          // 000000008750: C9100501 00000080
	s_lshl_b64 s[2:3], s[2:3], 2                               // 000000008758: 84828202
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000000875C: BF870099
	s_add_u32 s0, s0, s2                                       // 000000008760: 80000200
	v_cmp_class_f32_e64 vcc_lo, v0, 0x1f8                      // 000000008764: D47E006A 0001FF00 000001F8
	s_addc_u32 s1, s1, s3                                      // 000000008770: 82010301
	v_cndmask_b32_e32 v0, 0, v0, vcc_lo                        // 000000008774: 02000080
	global_store_b32 v1, v0, s[0:1]                            // 000000008778: DC6A0000 00000001
	s_endpgm                                                   // 000000008780: BFB00000
		...
