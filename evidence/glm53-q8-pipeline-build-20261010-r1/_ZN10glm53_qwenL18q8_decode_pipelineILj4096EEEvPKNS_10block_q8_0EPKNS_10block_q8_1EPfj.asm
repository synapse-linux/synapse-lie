
/tmp/glm53-packed-isa-9jvef0wk/bench.1.hipv4-amdgcn-amd-amdhsa--gfx1151:	file format elf64-amdgpu

Disassembly of section .text:

0000000000008500 <_ZN10glm53_qwenL18q8_decode_pipelineILj4096EEEvPKNS_10block_q8_0EPKNS_10block_q8_1EPfj>:
	s_load_b32 s3, s[0:1], 0x18                                // 000000008500: F40000C0 F8000018
	v_lshrrev_b32_e32 v1, 5, v0                                // 000000008508: 32020085
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_2) | instid1(VALU_DEP_1)// 00000000850C: BF8700B1
	v_lshl_or_b32 v1, s2, 2, v1                                // 000000008510: D6560001 04050402
	s_mov_b32 s2, exec_lo                                      // 000000008518: BE82007E
	s_waitcnt lgkmcnt(0)                                       // 00000000851C: BF89FC07
	v_cmpx_gt_u32_e64 s3, v1                                   // 000000008520: D4CC007E 00020203
	s_cbranch_execz 167                                        // 000000008528: BFA500A7 <_ZN10glm53_qwenL18q8_decode_pipelineILj4096EEEvPKNS_10block_q8_0EPKNS_10block_q8_1EPfj+0x2c8>
	s_clause 0x1                                               // 00000000852C: BF850001
	s_load_b128 s[4:7], s[0:1], null                           // 000000008530: F4080100 F8000000
	s_load_b64 s[0:1], s[0:1], 0x10                            // 000000008538: F4040000 F8000010
	v_bfe_u32 v5, v0, 2, 3                                     // 000000008540: D6100005 020D0500
	v_dual_mov_b32 v2, 0 :: v_dual_and_b32 v7, 3, v0           // 000000008548: CA240080 02060083
	v_and_b32_e32 v0, 31, v0                                   // 000000008550: 3600009F
	s_mov_b32 s2, 8                                            // 000000008554: BE820088
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_3)// 000000008558: BF870192
	v_mov_b32_e32 v15, v2                                      // 00000000855C: 7E1E0302
	v_lshlrev_b32_e32 v11, 3, v7                               // 000000008560: 30160E83
	s_waitcnt lgkmcnt(0)                                       // 000000008564: BF89FC07
	v_mad_u64_u32 v[3:4], null, 0x1100, v1, s[4:5]             // 000000008568: D6FE7C03 001202FF 00001100
	s_delay_alu instid0(VALU_DEP_1)                            // 000000008574: BF870001
	v_mad_u64_u32 v[3:4], null, v5, 34, v[3:4]                 // 000000008578: D6FE7C03 040D4505
	v_mad_u64_u32 v[5:6], null, v5, 36, s[6:7]                 // 000000008580: D6FE7C05 00194905
	s_set_inst_prefetch_distance 0x1                           // 000000008588: BF840001
	s_branch 14                                                // 00000000858C: BFA0000E <_ZN10glm53_qwenL18q8_decode_pipelineILj4096EEEvPKNS_10block_q8_0EPKNS_10block_q8_1EPfj+0xc8>
	s_nop 0                                                    // 000000008590: BF800000
	s_nop 0                                                    // 000000008594: BF800000
	s_nop 0                                                    // 000000008598: BF800000
	s_nop 0                                                    // 00000000859C: BF800000
	s_nop 0                                                    // 0000000085A0: BF800000
	s_nop 0                                                    // 0000000085A4: BF800000
	s_nop 0                                                    // 0000000085A8: BF800000
	s_nop 0                                                    // 0000000085AC: BF800000
	s_nop 0                                                    // 0000000085B0: BF800000
	s_nop 0                                                    // 0000000085B4: BF800000
	s_nop 0                                                    // 0000000085B8: BF800000
	s_nop 0                                                    // 0000000085BC: BF800000
	s_and_not1_b32 vcc_lo, exec_lo, s3                         // 0000000085C0: 916A037E
	s_cbranch_vccz 54                                          // 0000000085C4: BFA30036 <_ZN10glm53_qwenL18q8_decode_pipelineILj4096EEEvPKNS_10block_q8_0EPKNS_10block_q8_1EPfj+0x1a0>
	s_waitcnt vmcnt(1)                                         // 0000000085C8: BF8907F7
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000085CC: BF870091
	v_add_co_u32 v7, vcc_lo, v5, v11                           // 0000000085D0: D7006A07 00021705
	v_add_co_ci_u32_e64 v8, null, 0, v6, vcc_lo                // 0000000085D8: D5207C08 01AA0C80
	s_waitcnt vmcnt(0)                                         // 0000000085E0: BF8903F7
	v_add_co_u32 v9, vcc_lo, v3, v11                           // 0000000085E4: D7006A09 00021703
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000085EC: BF870001
	v_add_co_ci_u32_e64 v10, null, 0, v4, vcc_lo               // 0000000085F0: D5207C0A 01AA0880
	global_load_d16_b16 v13, v[3:4], off                       // 0000000085F8: DC820000 0D7C0003
	s_clause 0x1                                               // 000000008600: BF850001
	global_load_b32 v14, v[5:6], off                           // 000000008604: DC520000 0E7C0005
	global_load_b64 v[7:8], v[7:8], off offset:4               // 00000000860C: DC560004 077C0007
	global_load_b64 v[9:10], v[9:10], off offset:2             // 000000008614: DC560002 097C0009
	v_mov_b32_e32 v12, v15                                     // 00000000861C: 7E18030F
	s_cmpk_lt_u32 s2, 0x80                                     // 000000008620: B6820080
	s_mov_b32 s3, -1                                           // 000000008624: BE8300C1
	s_waitcnt vmcnt(3)                                         // 000000008628: BF890FF7
	v_cvt_f32_f16_e32 v13, v13.l                               // 00000000862C: 7E1A170D
	s_waitcnt vmcnt(2)                                         // 000000008630: BF890BF7
	v_cvt_f32_f16_e32 v14, v14.l                               // 000000008634: 7E1C170E
	s_cbranch_scc0 65505                                       // 000000008638: BFA1FFE1 <_ZN10glm53_qwenL18q8_decode_pipelineILj4096EEEvPKNS_10block_q8_0EPKNS_10block_q8_1EPfj+0xc0>
	s_waitcnt vmcnt(0)                                         // 00000000863C: BF8903F7
	v_dot4_i32_iu8 v15, v9, v7, 0 neg_lo:[1,1,0]               // 000000008640: CC16400F 7A020F09
	s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 000000008648: BF8700A2
	v_mul_f32_e32 v16, v13, v14                                // 00000000864C: 10201D0D
	v_add_co_u32 v3, vcc_lo, 0x110, v3                         // 000000008650: D7006A03 000206FF 00000110
	v_add_co_ci_u32_e64 v4, null, 0, v4, vcc_lo                // 00000000865C: D5207C04 01AA0880
	s_delay_alu instid0(VALU_DEP_4) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 000000008664: BF8700A4
	v_dot4_i32_iu8 v15, v10, v8, v15 neg_lo:[1,1,0]            // 000000008668: CC16400F 7C3E110A
	v_add_co_u32 v5, vcc_lo, 0x120, v5                         // 000000008670: D7006A05 00020AFF 00000120
	v_add_co_ci_u32_e64 v6, null, 0, v6, vcc_lo                // 00000000867C: D5207C06 01AA0C80
	s_delay_alu instid0(VALU_DEP_3) | instskip(SKIP_2) | instid1(VALU_DEP_1)// 000000008684: BF8700B3
	v_cvt_f32_i32_e32 v15, v15                                 // 000000008688: 7E1E0B0F
	s_add_i32 s2, s2, 8                                        // 00000000868C: 81028802
	s_mov_b32 s3, 0                                            // 000000008690: BE830080
	v_fma_f32 v15, v16, v15, v12                               // 000000008694: D613000F 04321F10
	s_branch 65480                                             // 00000000869C: BFA0FFC8 <_ZN10glm53_qwenL18q8_decode_pipelineILj4096EEEvPKNS_10block_q8_0EPKNS_10block_q8_1EPfj+0xc0>
	s_set_inst_prefetch_distance 0x2                           // 0000000086A0: BF840002
	v_mbcnt_lo_u32_b32 v4, -1, 0                               // 0000000086A4: D71F0004 000100C1
	s_waitcnt vmcnt(0)                                         // 0000000086AC: BF8903F7
	v_dot4_i32_iu8 v3, v9, v7, 0 neg_lo:[1,1,0]                // 0000000086B0: CC164003 7A020F09
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000086B8: BF870112
	v_xor_b32_e32 v5, 16, v4                                   // 0000000086BC: 3A0A0890
	v_dot4_i32_iu8 v3, v10, v8, v3 neg_lo:[1,1,0]              // 0000000086C0: CC164003 7C0E110A
	s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_3)// 0000000086C8: BF8701A2
	v_cmp_gt_i32_e32 vcc_lo, 32, v5                            // 0000000086CC: 7C880AA0
	v_mul_f32_e32 v6, v13, v14                                 // 0000000086D0: 100C1D0D
	v_cvt_f32_i32_e32 v3, v3                                   // 0000000086D4: 7E060B03
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_2)// 0000000086D8: BF870121
	v_dual_cndmask_b32 v5, v4, v5 :: v_dual_fmac_f32 v12, v6, v3// 0000000086DC: CA400B04 050C0706
	v_xor_b32_e32 v6, 4, v4                                    // 0000000086E4: 3A0C0884
	v_lshlrev_b32_e32 v3, 2, v5                                // 0000000086E8: 30060A82
	v_xor_b32_e32 v5, 8, v4                                    // 0000000086EC: 3A0A0888
	ds_bpermute_b32 v3, v3, v12                                // 0000000086F0: DACC0000 03000C03
	v_cmp_gt_i32_e32 vcc_lo, 32, v5                            // 0000000086F8: 7C880AA0
	v_cndmask_b32_e32 v5, v4, v5, vcc_lo                       // 0000000086FC: 020A0B04
	v_cmp_gt_i32_e32 vcc_lo, 32, v6                            // 000000008700: 7C880CA0
	s_waitcnt lgkmcnt(0)                                       // 000000008704: BF89FC07
	v_add_f32_e32 v3, v12, v3                                  // 000000008708: 0606070C
	v_cndmask_b32_e32 v6, v4, v6, vcc_lo                       // 00000000870C: 020C0D04
	s_delay_alu instid0(VALU_DEP_1)                            // 000000008710: BF870001
	v_lshlrev_b32_e32 v6, 2, v6                                // 000000008714: 300C0C82
	v_lshlrev_b32_e32 v5, 2, v5                                // 000000008718: 300A0A82
	ds_bpermute_b32 v5, v5, v3                                 // 00000000871C: DACC0000 05000305
	s_waitcnt lgkmcnt(0)                                       // 000000008724: BF89FC07
	v_add_f32_e32 v3, v3, v5                                   // 000000008728: 06060B03
	ds_bpermute_b32 v5, v6, v3                                 // 00000000872C: DACC0000 05000306
	v_xor_b32_e32 v6, 2, v4                                    // 000000008734: 3A0C0882
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_2) | instid1(VALU_DEP_1)// 000000008738: BF8700B1
	v_cmp_gt_i32_e32 vcc_lo, 32, v6                            // 00000000873C: 7C880CA0
	v_cndmask_b32_e32 v6, v4, v6, vcc_lo                       // 000000008740: 020C0D04
	s_waitcnt lgkmcnt(0)                                       // 000000008744: BF89FC07
	v_dual_add_f32 v3, v3, v5 :: v_dual_lshlrev_b32 v6, 2, v6  // 000000008748: C9220B03 03060C82
	ds_bpermute_b32 v5, v6, v3                                 // 000000008750: DACC0000 05000306
	v_xor_b32_e32 v6, 1, v4                                    // 000000008758: 3A0C0881
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_3) | instid1(VALU_DEP_2)// 00000000875C: BF870141
	v_cmp_gt_i32_e32 vcc_lo, 32, v6                            // 000000008760: 7C880CA0
	v_cndmask_b32_e32 v4, v4, v6, vcc_lo                       // 000000008764: 02080D04
	v_cmp_eq_u32_e32 vcc_lo, 0, v0                             // 000000008768: 7C940080
	s_waitcnt lgkmcnt(0)                                       // 00000000876C: BF89FC07
	v_dual_add_f32 v3, v3, v5 :: v_dual_lshlrev_b32 v4, 2, v4  // 000000008770: C9220B03 03040882
	ds_bpermute_b32 v4, v4, v3                                 // 000000008778: DACC0000 04000304
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 000000008780: 8B7E6A7E
	s_cbranch_execz 16                                         // 000000008784: BFA50010 <_ZN10glm53_qwenL18q8_decode_pipelineILj4096EEEvPKNS_10block_q8_0EPKNS_10block_q8_1EPfj+0x2c8>
	v_lshlrev_b64 v[0:1], 2, v[1:2]                            // 000000008788: D73C0000 00020282
	s_waitcnt lgkmcnt(0)                                       // 000000008790: BF89FC07
	v_add_f32_e32 v2, v3, v4                                   // 000000008794: 06040903
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000008798: BF870092
	v_add_co_u32 v0, vcc_lo, s0, v0                            // 00000000879C: D7006A00 00020000
	v_add_co_ci_u32_e64 v1, null, s1, v1, vcc_lo               // 0000000087A4: D5207C01 01AA0201
	s_delay_alu instid0(VALU_DEP_3)                            // 0000000087AC: BF870003
	v_cmp_class_f32_e64 vcc_lo, v2, 0x1f8                      // 0000000087B0: D47E006A 0001FF02 000001F8
	v_cndmask_b32_e32 v2, 0, v2, vcc_lo                        // 0000000087BC: 02040480
	global_store_b32 v[0:1], v2, off                           // 0000000087C0: DC6A0000 007C0200
	s_endpgm                                                   // 0000000087C8: BFB00000
		...
