
/tmp/glm53-packed-isa-9jvef0wk/bench.1.hipv4-amdgcn-amd-amdhsa--gfx1151:	file format elf64-amdgpu

Disassembly of section .text:

000000000000f800 <_ZN10glm53_qwenL17mul_mat_vec_q_moeILNS_9ggml_typeE8ELi1ELb0EEEvPKvS3_PKiPfjjjjjjjjjS3_>:
	s_mov_b32 s20, s3                                          // 00000000F800: BE940003
	s_clause 0x1                                               // 00000000F804: BF850001
	s_load_b32 s3, s[0:1], 0x5c                                // 00000000F808: F40000C0 F800005C
	s_load_b256 s[8:15], s[0:1], 0x20                          // 00000000F810: F40C0200 F8000020
	v_bfe_u32 v1, v0, 10, 10                                   // 00000000F818: D6100001 02291500
	s_waitcnt lgkmcnt(0)                                       // 00000000F820: BF89FC07
	s_lshr_b32 s3, s3, 16                                      // 00000000F824: 85039003
	s_delay_alu instid0(VALU_DEP_1) | instid1(SALU_CYCLE_1)    // 00000000F828: BF870481
	v_mad_u64_u32 v[1:2], null, s4, s3, v[1:2]                 // 00000000F82C: D6FE7C01 04040604
	s_mov_b32 s3, exec_lo                                      // 00000000F834: BE83007E
	v_cmpx_gt_u32_e64 s15, v1                                  // 00000000F838: D4CC007E 0002020F
	s_cbranch_execz 185                                        // 00000000F840: BFA500B9 <_ZN10glm53_qwenL17mul_mat_vec_q_moeILNS_9ggml_typeE8ELi1ELb0EEEvPKvS3_PKiPfjjjjjjjjjS3_+0x328>
	s_clause 0x1                                               // 00000000F844: BF850001
	s_load_b32 s3, s[0:1], 0x40                                // 00000000F848: F40000C0 F8000040
	s_load_b128 s[4:7], s[0:1], 0x10                           // 00000000F850: F4080100 F8000010
	s_waitcnt lgkmcnt(0)                                       // 00000000F858: BF89FC07
	v_mad_u64_u32 v[2:3], null, v1, s3, s[20:21]               // 00000000F85C: D6FE7C02 00500701
	v_mov_b32_e32 v3, 0                                        // 00000000F864: 7E060280
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_2) | instid1(VALU_DEP_3)// 00000000F868: BF8701B1
	v_lshlrev_b64 v[4:5], 2, v[2:3]                            // 00000000F86C: D73C0004 00020482
	v_bfe_u32 v2, v0, 2, 8                                     // 00000000F874: D6100002 02210500
	v_and_b32_e32 v0, 0x3ff, v0                                // 00000000F87C: 360000FF 000003FF
	v_add_co_u32 v4, vcc_lo, s4, v4                            // 00000000F884: D7006A04 00020804
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(SALU_CYCLE_1)// 00000000F88C: BF8704A1
	v_add_co_ci_u32_e64 v5, null, s5, v5, vcc_lo               // 00000000F890: D5207C05 01AA0A05
	s_lshr_b32 s4, s8, 5                                       // 00000000F898: 85048508
	v_cmp_gt_u32_e64 s3, s4, v2                                // 00000000F89C: D44C0003 00020404
	global_load_b32 v4, v[4:5], off                            // 00000000F8A4: DC520000 047C0004
	s_waitcnt vmcnt(0)                                         // 00000000F8AC: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v4                            // 00000000F8B0: 7C8208C1
	s_and_b32 s5, vcc_lo, s3                                   // 00000000F8B4: 8B05036A
	s_delay_alu instid0(SALU_CYCLE_1)                          // 00000000F8B8: BF870009
	s_and_saveexec_b32 s3, s5                                  // 00000000F8BC: BE832005
	s_cbranch_execz 80                                         // 00000000F8C0: BFA50050 <_ZN10glm53_qwenL17mul_mat_vec_q_moeILNS_9ggml_typeE8ELi1ELb0EEEvPKvS3_PKiPfjjjjjjjjjS3_+0x204>
	v_mul_lo_u32 v3, v1, s11                                   // 00000000F8C4: D72C0003 00001701
	s_load_b128 s[16:19], s[0:1], null                         // 00000000F8CC: F4080400 F8000000
	v_lshlrev_b32_e32 v7, 2, v0                                // 00000000F8D4: 300E0082
	s_add_i32 s0, s9, -1                                       // 00000000F8D8: 8100C109
	v_max_i32_e32 v4, 0, v4                                    // 00000000F8DC: 24080880
	s_min_u32 s0, s2, s0                                       // 00000000F8E0: 89800002
	v_and_b32_e32 v10, 3, v0                                   // 00000000F8E4: 36140083
	s_mul_i32 s0, s0, s10                                      // 00000000F8E8: 96000A00
	v_mad_u64_u32 v[5:6], null, v3, 36, 0                      // 00000000F8EC: D6FE7C05 02014903
	v_lshrrev_b32_e32 v3, 2, v0                                // 00000000F8F4: 32060082
	v_and_b32_e32 v11, 12, v7                                  // 00000000F8F8: 36160E8C
	s_delay_alu instid0(VALU_DEP_2)                            // 00000000F8FC: BF870002
	v_mad_u64_u32 v[8:9], null, v3, 36, v[5:6]                 // 00000000F900: D6FE7C08 04154903
	v_mad_u64_u32 v[4:5], null, v4, s13, s[0:1]                // 00000000F908: D6FE7C04 00001B04
	v_mov_b32_e32 v3, 0                                        // 00000000F910: 7E060280
	v_lshlrev_b32_e32 v7, 3, v10                               // 00000000F914: 300E1483
	s_mov_b32 s1, 0                                            // 00000000F918: BE810080
	s_waitcnt lgkmcnt(0)                                       // 00000000F91C: BF89FC07
	s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000000F920: BF870094
	v_add_co_u32 v5, vcc_lo, s18, v8                           // 00000000F924: D7006A05 00021012
	v_add_co_ci_u32_e64 v6, null, s19, v9, vcc_lo              // 00000000F92C: D5207C06 01AA1213
	v_lshlrev_b32_e32 v8, 1, v11                               // 00000000F934: 30101681
	s_set_inst_prefetch_distance 0x1                           // 00000000F938: BF840001
	s_nop 0                                                    // 00000000F93C: BF800000
	v_add_nc_u32_e32 v11, v4, v2                               // 00000000F940: 4A160504
	v_add_co_u32 v9, vcc_lo, v5, v7                            // 00000000F944: D7006A09 00020F05
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_3)// 00000000F94C: BF870191
	v_add_co_ci_u32_e64 v10, null, 0, v6, vcc_lo               // 00000000F950: D5207C0A 01AA0C80
	v_mad_i64_i32 v[11:12], null, v11, 34, s[16:17]            // 00000000F958: D6FF7C0B 0041450B
	v_add_nc_u32_e32 v2, 8, v2                                 // 00000000F960: 4A040488
	global_load_b64 v[13:14], v[9:10], off offset:4            // 00000000F964: DC560004 0D7C0009
	v_add_co_u32 v9, vcc_lo, v11, v8                           // 00000000F96C: D7006A09 0002110B
	s_delay_alu instid0(VALU_DEP_1)                            // 00000000F974: BF870001
	v_add_co_ci_u32_e64 v10, null, 0, v12, vcc_lo              // 00000000F978: D5207C0A 01AA1880
	v_cmp_le_u32_e32 vcc_lo, s4, v2                            // 00000000F980: 7C960404
	global_load_b32 v17, v[5:6], off                           // 00000000F984: DC520000 117C0005
	s_clause 0x1                                               // 00000000F98C: BF850001
	global_load_b64 v[15:16], v[9:10], off offset:2            // 00000000F990: DC560002 0F7C0009
	global_load_d16_b16 v9, v[11:12], off                      // 00000000F998: DC820000 097C000B
	v_add_co_u32 v5, s0, 0x120, v5                             // 00000000F9A0: D7000005 00020AFF 00000120
	s_delay_alu instid0(VALU_DEP_1)                            // 00000000F9AC: BF870001
	v_add_co_ci_u32_e64 v6, null, 0, v6, s0                    // 00000000F9B0: D5207C06 00020C80
	s_or_b32 s1, vcc_lo, s1                                    // 00000000F9B8: 8C01016A
	s_waitcnt vmcnt(2)                                         // 00000000F9BC: BF890BF7
	v_cvt_f32_f16_e32 v10, v17.l                               // 00000000F9C0: 7E141711
	s_waitcnt vmcnt(1)                                         // 00000000F9C4: BF8907F7
	v_dot4_i32_iu8 v11, v15, v13, 0 neg_lo:[1,1,0]             // 00000000F9C8: CC16400B 7A021B0F
	s_waitcnt vmcnt(0)                                         // 00000000F9D0: BF8903F7
	v_cvt_f32_f16_e32 v9, v9.l                                 // 00000000F9D4: 7E121709
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 00000000F9D8: BF870112
	v_dot4_i32_iu8 v11, v16, v14, v11 neg_lo:[1,1,0]           // 00000000F9DC: CC16400B 7C2E1D10
	v_mul_f32_e32 v9, v9, v10                                  // 00000000F9E4: 10121509
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000000F9E8: BF870092
	v_cvt_f32_i32_e32 v10, v11                                 // 00000000F9EC: 7E140B0B
	v_fmac_f32_e32 v3, v9, v10                                 // 00000000F9F0: 56061509
	s_and_not1_b32 exec_lo, exec_lo, s1                        // 00000000F9F4: 917E017E
	s_cbranch_execnz 65489                                     // 00000000F9F8: BFA6FFD1 <_ZN10glm53_qwenL17mul_mat_vec_q_moeILNS_9ggml_typeE8ELi1ELb0EEEvPKvS3_PKiPfjjjjjjjjjS3_+0x140>
	s_set_inst_prefetch_distance 0x2                           // 00000000F9FC: BF840002
	s_or_b32 exec_lo, exec_lo, s1                              // 00000000FA00: 8C7E017E
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 00000000FA04: BF8700A9
	s_or_b32 exec_lo, exec_lo, s3                              // 00000000FA08: 8C7E037E
	v_mbcnt_lo_u32_b32 v2, -1, 0                               // 00000000FA0C: D71F0002 000100C1
	v_xor_b32_e32 v4, 16, v2                                   // 00000000FA14: 3A080490
	v_xor_b32_e32 v5, 8, v2                                    // 00000000FA18: 3A0A0488
	s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_3)// 00000000FA1C: BF8701A2
	v_cmp_gt_i32_e32 vcc_lo, 32, v4                            // 00000000FA20: 7C8808A0
	v_cndmask_b32_e32 v4, v2, v4, vcc_lo                       // 00000000FA24: 02080902
	v_cmp_gt_i32_e32 vcc_lo, 32, v5                            // 00000000FA28: 7C880AA0
	v_cndmask_b32_e32 v5, v2, v5, vcc_lo                       // 00000000FA2C: 020A0B02
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_4)// 00000000FA30: BF870211
	v_lshlrev_b32_e32 v5, 2, v5                                // 00000000FA34: 300A0A82
	v_lshlrev_b32_e32 v4, 2, v4                                // 00000000FA38: 30080882
	ds_bpermute_b32 v4, v4, v3                                 // 00000000FA3C: DACC0000 04000304
	s_waitcnt lgkmcnt(0)                                       // 00000000FA44: BF89FC07
	v_add_f32_e32 v3, v3, v4                                   // 00000000FA48: 06060903
	ds_bpermute_b32 v4, v5, v3                                 // 00000000FA4C: DACC0000 04000305
	v_xor_b32_e32 v5, 4, v2                                    // 00000000FA54: 3A0A0484
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 00000000FA58: BF8700A1
	v_cmp_gt_i32_e32 vcc_lo, 32, v5                            // 00000000FA5C: 7C880AA0
	v_cndmask_b32_e32 v5, v2, v5, vcc_lo                       // 00000000FA60: 020A0B02
	v_lshlrev_b32_e32 v5, 2, v5                                // 00000000FA64: 300A0A82
	s_waitcnt lgkmcnt(0)                                       // 00000000FA68: BF89FC07
	v_add_f32_e32 v3, v3, v4                                   // 00000000FA6C: 06060903
	ds_bpermute_b32 v4, v5, v3                                 // 00000000FA70: DACC0000 04000305
	v_xor_b32_e32 v5, 2, v2                                    // 00000000FA78: 3A0A0482
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 00000000FA7C: BF8700A1
	v_cmp_gt_i32_e32 vcc_lo, 32, v5                            // 00000000FA80: 7C880AA0
	v_cndmask_b32_e32 v5, v2, v5, vcc_lo                       // 00000000FA84: 020A0B02
	v_lshlrev_b32_e32 v5, 2, v5                                // 00000000FA88: 300A0A82
	s_waitcnt lgkmcnt(0)                                       // 00000000FA8C: BF89FC07
	v_add_f32_e32 v3, v3, v4                                   // 00000000FA90: 06060903
	ds_bpermute_b32 v4, v5, v3                                 // 00000000FA94: DACC0000 04000305
	v_xor_b32_e32 v5, 1, v2                                    // 00000000FA9C: 3A0A0481
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_3) | instid1(VALU_DEP_2)// 00000000FAA0: BF870141
	v_cmp_gt_i32_e32 vcc_lo, 32, v5                            // 00000000FAA4: 7C880AA0
	v_cndmask_b32_e32 v2, v2, v5, vcc_lo                       // 00000000FAA8: 02040B02
	v_cmp_eq_u32_e32 vcc_lo, 0, v0                             // 00000000FAAC: 7C940080
	s_waitcnt lgkmcnt(0)                                       // 00000000FAB0: BF89FC07
	v_dual_add_f32 v2, v3, v4 :: v_dual_lshlrev_b32 v5, 2, v2  // 00000000FAB4: C9220903 02040482
	ds_bpermute_b32 v3, v5, v2                                 // 00000000FABC: DACC0000 03000205
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 00000000FAC4: 8B7E6A7E
	s_cbranch_execz 23                                         // 00000000FAC8: BFA50017 <_ZN10glm53_qwenL17mul_mat_vec_q_moeILNS_9ggml_typeE8ELi1ELb0EEEvPKvS3_PKiPfjjjjjjjjjS3_+0x328>
	v_mul_lo_u32 v0, v1, s12                                   // 00000000FACC: D72C0000 00001901
	s_mul_i32 s0, s14, s20                                     // 00000000FAD4: 9600140E
	s_waitcnt lgkmcnt(0)                                       // 00000000FAD8: BF89FC07
	v_dual_mov_b32 v1, 0 :: v_dual_add_f32 v2, v2, v3          // 00000000FADC: CA080080 01020702
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_3)// 00000000FAE4: BF870191
	v_cmp_class_f32_e64 vcc_lo, v2, 0x1f8                      // 00000000FAE8: D47E006A 0001FF02 000001F8
	v_add3_u32 v0, s0, s2, v0                                  // 00000000FAF4: D6550000 04000400
	v_cndmask_b32_e32 v2, 0, v2, vcc_lo                        // 00000000FAFC: 02040480
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000000FB00: BF870092
	v_lshlrev_b64 v[0:1], 2, v[0:1]                            // 00000000FB04: D73C0000 00020082
	v_add_co_u32 v0, vcc_lo, s6, v0                            // 00000000FB0C: D7006A00 00020006
	s_delay_alu instid0(VALU_DEP_1)                            // 00000000FB14: BF870001
	v_add_co_ci_u32_e64 v1, null, s7, v1, vcc_lo               // 00000000FB18: D5207C01 01AA0207
	global_store_b32 v[0:1], v2, off                           // 00000000FB20: DC6A0000 007C0200
	s_endpgm                                                   // 00000000FB28: BFB00000
