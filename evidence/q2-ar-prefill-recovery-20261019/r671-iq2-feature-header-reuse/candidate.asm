
/home/paperboy/workspace/projects/synapse-linux/synapse-lie/worktrees/refactor-core-integration/build/iq2-feature-header-reuse-r671/candidate.hsaco:	file format elf64-amdgpu

Disassembly of section .text:

0000000000002700 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_>:
	s_load_b128 s[8:11], s[0:1], 0x10                          // 000000002700: F4080200 F8000010
	s_mov_b32 s4, s3                                           // 000000002708: BE840003
	s_mov_b32 s5, 0                                            // 00000000270C: BE850080
	v_lshrrev_b32_e32 v1, 3, v0                                // 000000002710: 32020083
	s_lshl_b64 s[6:7], s[4:5], 2                               // 000000002714: 84868204
	s_load_b64 s[4:5], s[0:1], 0x20                            // 000000002718: F4040100 F8000020
	v_mov_b32_e32 v3, -1                                       // 000000002720: 7E0602C1
	s_waitcnt lgkmcnt(0)                                       // 000000002724: BF89FC07
	s_add_u32 s6, s8, s6                                       // 000000002728: 80060608
	s_addc_u32 s7, s9, s7                                      // 00000000272C: 82070709
	s_load_b32 s6, s[6:7], null                                // 000000002730: F4000183 F8000000
	s_waitcnt lgkmcnt(0)                                       // 000000002738: BF89FC07
	s_and_b32 s3, s6, 0xffff                                   // 00000000273C: 8B03FF06 0000FFFF
	s_ashr_i32 s6, s6, 9                                       // 000000002744: 86068906
	s_lshl_b32 s7, s3, 2                                       // 000000002748: 84078203
	s_and_b32 s22, s6, 0xffffff80                              // 00000000274C: 8B16FF06 FFFFFF80
	s_load_b64 s[8:9], s[10:11], s7                            // 000000002754: F4040205 0E000000
	v_or_b32_e32 v2, s22, v1                                   // 00000000275C: 38040216
	s_mov_b32 s6, exec_lo                                      // 000000002760: BE86007E
	s_waitcnt lgkmcnt(0)                                       // 000000002764: BF89FC07
	s_sub_i32 s9, s9, s8                                       // 000000002768: 81890809
	s_delay_alu instid0(VALU_DEP_1) | instid1(SALU_CYCLE_1)    // 00000000276C: BF870481
	v_cmpx_gt_i32_e64 s9, v2                                   // 000000002770: D4C4007E 00020409
	s_cbranch_execz 12                                         // 000000002778: BFA5000C <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0xac>
	v_add_nc_u32_e32 v2, s8, v2                                // 00000000277C: 4A040408
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000002780: BF870091
	v_ashrrev_i32_e32 v3, 31, v2                               // 000000002784: 3406049F
	v_lshlrev_b64 v[2:3], 2, v[2:3]                            // 000000002788: D73C0002 00020482
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000002790: BF870091
	v_add_co_u32 v2, vcc_lo, s4, v2                            // 000000002794: D7006A02 00020404
	v_add_co_ci_u32_e64 v3, null, s5, v3, vcc_lo               // 00000000279C: D5207C03 01AA0605
	global_load_b32 v3, v[2:3], off                            // 0000000027A4: DC520000 037C0002
	s_or_b32 exec_lo, exec_lo, s6                              // 0000000027AC: 8C7E067E
	s_load_b64 s[6:7], s[0:1], 0x8                             // 0000000027B0: F4040180 F8000008
	v_and_b32_e32 v2, 7, v0                                    // 0000000027B8: 36040087
	v_mov_b32_e32 v178, 0                                      // 0000000027BC: 7F640280
	v_mov_b32_e32 v179, 0                                      // 0000000027C0: 7F660280
	s_mov_b32 s10, exec_lo                                     // 0000000027C4: BE8A007E
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000027C8: BF870093
	v_lshlrev_b32_e32 v4, 3, v2                                // 0000000027CC: 30080483
	v_lshlrev_b32_e32 v6, 1, v4                                // 0000000027D0: 300C0881
	s_waitcnt vmcnt(0)                                         // 0000000027D4: BF8903F7
	v_cmpx_lt_i32_e32 -1, v3                                   // 0000000027D8: 7D8206C1
	s_cbranch_execz 9                                          // 0000000027DC: BFA50009 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x104>
	s_waitcnt lgkmcnt(0)                                       // 0000000027E0: BF89FC07
	v_mad_u64_u32 v[3:4], null, 0x1400, v3, s[6:7]             // 0000000027E4: D6FE7C03 001A06FF 00001400
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000027F0: BF870091
	v_add_co_u32 v178, vcc_lo, v3, v6                          // 0000000027F4: D7006AB2 00020D03
	v_add_co_ci_u32_e64 v179, null, 0, v4, vcc_lo              // 0000000027FC: D5207CB3 01AA0880
	s_or_b32 exec_lo, exec_lo, s10                             // 000000002804: 8C7E0A7E
	v_or_b32_e32 v3, 0x100, v0                                 // 000000002808: 380600FF 00000100
	s_mov_b32 s10, exec_lo                                     // 000000002810: BE8A007E
	v_mov_b32_e32 v4, -1                                       // 000000002814: 7E0802C1
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000002818: BF870092
	v_lshrrev_b32_e32 v3, 3, v3                                // 00000000281C: 32060683
	v_add_nc_u32_e32 v5, s22, v3                               // 000000002820: 4A0A0616
	s_delay_alu instid0(VALU_DEP_1)                            // 000000002824: BF870001
	v_cmpx_gt_i32_e64 s9, v5                                   // 000000002828: D4C4007E 00020A09
	s_cbranch_execz 12                                         // 000000002830: BFA5000C <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x164>
	v_add_nc_u32_e32 v4, s8, v5                                // 000000002834: 4A080A08
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000002838: BF870091
	v_ashrrev_i32_e32 v5, 31, v4                               // 00000000283C: 340A089F
	v_lshlrev_b64 v[4:5], 2, v[4:5]                            // 000000002840: D73C0004 00020882
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000002848: BF870091
	v_add_co_u32 v4, vcc_lo, s4, v4                            // 00000000284C: D7006A04 00020804
	v_add_co_ci_u32_e64 v5, null, s5, v5, vcc_lo               // 000000002854: D5207C05 01AA0A05
	global_load_b32 v4, v[4:5], off                            // 00000000285C: DC520000 047C0004
	s_or_b32 exec_lo, exec_lo, s10                             // 000000002864: 8C7E0A7E
	v_mov_b32_e32 v180, 0                                      // 000000002868: 7F680280
	v_mov_b32_e32 v181, 0                                      // 00000000286C: 7F6A0280
	s_mov_b32 s10, exec_lo                                     // 000000002870: BE8A007E
	s_waitcnt vmcnt(0)                                         // 000000002874: BF8903F7
	v_cmpx_lt_i32_e32 -1, v4                                   // 000000002878: 7D8208C1
	s_cbranch_execz 9                                          // 00000000287C: BFA50009 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x1a4>
	s_waitcnt lgkmcnt(0)                                       // 000000002880: BF89FC07
	v_mad_u64_u32 v[4:5], null, 0x1400, v4, s[6:7]             // 000000002884: D6FE7C04 001A08FF 00001400
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000002890: BF870091
	v_add_co_u32 v180, vcc_lo, v4, v6                          // 000000002894: D7006AB4 00020D04
	v_add_co_ci_u32_e64 v181, null, 0, v5, vcc_lo              // 00000000289C: D5207CB5 01AA0A80
	s_or_b32 exec_lo, exec_lo, s10                             // 0000000028A4: 8C7E0A7E
	v_or_b32_e32 v4, 0x200, v0                                 // 0000000028A8: 380800FF 00000200
	v_mov_b32_e32 v5, -1                                       // 0000000028B0: 7E0A02C1
	s_mov_b32 s10, exec_lo                                     // 0000000028B4: BE8A007E
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000028B8: BF870092
	v_lshrrev_b32_e32 v4, 3, v4                                // 0000000028BC: 32080883
	v_add_nc_u32_e32 v7, s22, v4                               // 0000000028C0: 4A0E0816
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000028C4: BF870001
	v_cmpx_gt_i32_e64 s9, v7                                   // 0000000028C8: D4C4007E 00020E09
	s_cbranch_execz 12                                         // 0000000028D0: BFA5000C <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x204>
	v_add_nc_u32_e32 v7, s8, v7                                // 0000000028D4: 4A0E0E08
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000028D8: BF870091
	v_ashrrev_i32_e32 v8, 31, v7                               // 0000000028DC: 34100E9F
	v_lshlrev_b64 v[7:8], 2, v[7:8]                            // 0000000028E0: D73C0007 00020E82
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000028E8: BF870091
	v_add_co_u32 v7, vcc_lo, s4, v7                            // 0000000028EC: D7006A07 00020E04
	v_add_co_ci_u32_e64 v8, null, s5, v8, vcc_lo               // 0000000028F4: D5207C08 01AA1005
	global_load_b32 v5, v[7:8], off                            // 0000000028FC: DC520000 057C0007
	s_or_b32 exec_lo, exec_lo, s10                             // 000000002904: 8C7E0A7E
	v_mov_b32_e32 v182, 0                                      // 000000002908: 7F6C0280
	v_mov_b32_e32 v183, 0                                      // 00000000290C: 7F6E0280
	s_mov_b32 s10, exec_lo                                     // 000000002910: BE8A007E
	s_waitcnt vmcnt(0)                                         // 000000002914: BF8903F7
	v_cmpx_lt_i32_e32 -1, v5                                   // 000000002918: 7D820AC1
	s_cbranch_execz 9                                          // 00000000291C: BFA50009 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x244>
	s_waitcnt lgkmcnt(0)                                       // 000000002920: BF89FC07
	v_mad_u64_u32 v[7:8], null, 0x1400, v5, s[6:7]             // 000000002924: D6FE7C07 001A0AFF 00001400
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000002930: BF870091
	v_add_co_u32 v182, vcc_lo, v7, v6                          // 000000002934: D7006AB6 00020D07
	v_add_co_ci_u32_e64 v183, null, 0, v8, vcc_lo              // 00000000293C: D5207CB7 01AA1080
	s_or_b32 exec_lo, exec_lo, s10                             // 000000002944: 8C7E0A7E
	v_or_b32_e32 v5, 0x300, v0                                 // 000000002948: 380A00FF 00000300
	s_mov_b32 s10, exec_lo                                     // 000000002950: BE8A007E
	v_mov_b32_e32 v7, -1                                       // 000000002954: 7E0E02C1
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000002958: BF870092
	v_lshrrev_b32_e32 v5, 3, v5                                // 00000000295C: 320A0A83
	v_add_nc_u32_e32 v8, s22, v5                               // 000000002960: 4A100A16
	s_delay_alu instid0(VALU_DEP_1)                            // 000000002964: BF870001
	v_cmpx_gt_i32_e64 s9, v8                                   // 000000002968: D4C4007E 00021009
	s_cbranch_execz 12                                         // 000000002970: BFA5000C <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x2a4>
	v_add_nc_u32_e32 v7, s8, v8                                // 000000002974: 4A0E1008
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000002978: BF870091
	v_ashrrev_i32_e32 v8, 31, v7                               // 00000000297C: 34100E9F
	v_lshlrev_b64 v[7:8], 2, v[7:8]                            // 000000002980: D73C0007 00020E82
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000002988: BF870091
	v_add_co_u32 v7, vcc_lo, s4, v7                            // 00000000298C: D7006A07 00020E04
	v_add_co_ci_u32_e64 v8, null, s5, v8, vcc_lo               // 000000002994: D5207C08 01AA1005
	global_load_b32 v7, v[7:8], off                            // 00000000299C: DC520000 077C0007
	s_or_b32 exec_lo, exec_lo, s10                             // 0000000029A4: 8C7E0A7E
	s_clause 0x1                                               // 0000000029A8: BF850001
	s_load_b64 s[4:5], s[0:1], 0x58                            // 0000000029AC: F4040100 F8000058
	s_load_b64 s[10:11], s[0:1], null                          // 0000000029B4: F4040280 F8000000
	v_mov_b32_e32 v184, 0                                      // 0000000029BC: 7F700280
	v_mov_b32_e32 v185, 0                                      // 0000000029C0: 7F720280
	s_mov_b32 s12, exec_lo                                     // 0000000029C4: BE8C007E
	s_waitcnt vmcnt(0)                                         // 0000000029C8: BF8903F7
	v_cmpx_lt_i32_e32 -1, v7                                   // 0000000029CC: 7D820EC1
	s_cbranch_execz 9                                          // 0000000029D0: BFA50009 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x2f8>
	s_waitcnt lgkmcnt(0)                                       // 0000000029D4: BF89FC07
	v_mad_u64_u32 v[7:8], null, 0x1400, v7, s[6:7]             // 0000000029D8: D6FE7C07 001A0EFF 00001400
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000029E4: BF870091
	v_add_co_u32 v184, vcc_lo, v7, v6                          // 0000000029E8: D7006AB8 00020D07
	v_add_co_ci_u32_e64 v185, null, 0, v8, vcc_lo              // 0000000029F0: D5207CB9 01AA1080
	s_or_b32 exec_lo, exec_lo, s12                             // 0000000029F8: 8C7E0C7E
	s_lshl_b32 s12, s2, 7                                      // 0000000029FC: 840C8702
	v_lshrrev_b32_e32 v6, 1, v0                                // 000000002A00: 320C0081
	s_mulk_i32 s3, 0x280                                       // 000000002A04: B8030280
	s_ashr_i32 s13, s12, 31                                    // 000000002A08: 860D9F0C
	s_add_u32 s2, s3, s12                                      // 000000002A0C: 80020C03
	v_dual_mov_b32 v167, 0 :: v_dual_and_b32 v194, 1, v0       // 000000002A10: CA240080 A7C20081
	v_or_b32_e32 v7, s2, v6                                    // 000000002A18: 380E0C02
	s_addc_u32 s2, 0, s13                                      // 000000002A1C: 82020D80
	s_delay_alu instid0(VALU_DEP_2)                            // 000000002A20: BF870002
	v_dual_mov_b32 v164, 0 :: v_dual_lshlrev_b32 v9, 3, v194   // 000000002A24: CA220080 A4098483
	v_dual_mov_b32 v168, 0 :: v_dual_mov_b32 v165, 0           // 000000002A2C: CA100080 A8A40080
	s_waitcnt lgkmcnt(0)                                       // 000000002A34: BF89FC07
	v_mad_u64_u32 v[186:187], null, 0x294, v7, s[10:11]        // 000000002A38: D6FE7CBA 002A0EFF 00000294
	v_mad_u64_u32 v[188:189], null, 0x294, v7, s[4:5]          // 000000002A44: D6FE7CBC 00120EFF 00000294
	v_mov_b32_e32 v166, 0                                      // 000000002A50: 7F4C0280
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_4)// 000000002A54: BF870213
	v_mad_i32_i24 v187, 0x294, s2, v187                        // 000000002A58: D60A00BB 06EC04FF 00000294
	v_add_co_u32 v7, vcc_lo, v186, v9                          // 000000002A64: D7006A07 000213BA
	s_delay_alu instid0(VALU_DEP_4) | instskip(SKIP_1) | instid1(VALU_DEP_4)// 000000002A6C: BF870224
	v_mad_i32_i24 v189, 0x294, s2, v189                        // 000000002A70: D60A00BD 06F404FF 00000294
	v_cmp_ne_u64_e64 s2, 0, v[178:179]                         // 000000002A7C: D45D0002 00036480
	v_add_co_ci_u32_e64 v8, null, 0, v187, vcc_lo              // 000000002A84: D5207C08 01AB7680
	v_add_co_u32 v9, vcc_lo, v188, v9                          // 000000002A8C: D7006A09 000213BC
	s_delay_alu instid0(VALU_DEP_1)                            // 000000002A94: BF870001
	v_add_co_ci_u32_e64 v10, null, 0, v189, vcc_lo             // 000000002A98: D5207C0A 01AB7A80
	s_clause 0x1                                               // 000000002AA0: BF850001
	global_load_d16_b16 v195, v[186:187], off                  // 000000002AA4: DC820000 C37C00BA
	global_load_b64 v[190:191], v[7:8], off offset:2           // 000000002AAC: DC560002 BE7C0007
	s_clause 0x1                                               // 000000002AB4: BF850001
	global_load_b64 v[192:193], v[9:10], off offset:2          // 000000002AB8: DC560002 C07C0009
	global_load_d16_b16 v177, v[188:189], off                  // 000000002AC0: DC820000 B17C00BC
	s_and_saveexec_b32 s3, s2                                  // 000000002AC8: BE832002
	s_cbranch_execz 2                                          // 000000002ACC: BFA50002 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x3d8>
	global_load_b128 v[165:168], v[178:179], off               // 000000002AD0: DC5E0000 A57C00B2
	s_or_b32 exec_lo, exec_lo, s3                              // 000000002AD8: 8C7E037E
	v_cmp_ne_u64_e64 s3, 0, v[180:181]                         // 000000002ADC: D45D0003 00036880
	v_dual_mov_b32 v163, 0 :: v_dual_mov_b32 v162, 0           // 000000002AE4: CA100080 A3A20080
	v_mov_b32_e32 v161, 0                                      // 000000002AEC: 7F420280
	s_and_saveexec_b32 s4, s3                                  // 000000002AF0: BE842003
	s_cbranch_execz 2                                          // 000000002AF4: BFA50002 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x400>
	global_load_b128 v[161:164], v[180:181], off               // 000000002AF8: DC5E0000 A17C00B4
	s_or_b32 exec_lo, exec_lo, s4                              // 000000002B00: 8C7E047E
	v_cmp_ne_u64_e64 s4, 0, v[182:183]                         // 000000002B04: D45D0004 00036C80
	v_dual_mov_b32 v172, 0 :: v_dual_mov_b32 v175, 0           // 000000002B0C: CA100080 ACAE0080
	v_dual_mov_b32 v176, 0 :: v_dual_mov_b32 v173, 0           // 000000002B14: CA100080 B0AC0080
	v_mov_b32_e32 v174, 0                                      // 000000002B1C: 7F5C0280
	s_and_saveexec_b32 s5, s4                                  // 000000002B20: BE852004
	s_cbranch_execz 2                                          // 000000002B24: BFA50002 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x430>
	global_load_b128 v[173:176], v[182:183], off               // 000000002B28: DC5E0000 AD7C00B6
	s_or_b32 exec_lo, exec_lo, s5                              // 000000002B30: 8C7E057E
	s_clause 0x1                                               // 000000002B34: BF850001
	s_load_b64 s[10:11], s[0:1], 0x28                          // 000000002B38: F4040280 F8000028
	s_load_b64 s[14:15], s[0:1], 0x38                          // 000000002B40: F4040380 F8000038
	v_cmp_ne_u64_e64 s0, 0, v[184:185]                         // 000000002B48: D45D0000 00037080
	v_dual_mov_b32 v171, 0 :: v_dual_mov_b32 v170, 0           // 000000002B50: CA100080 ABAA0080
	v_mov_b32_e32 v169, 0                                      // 000000002B58: 7F520280
	s_and_saveexec_b32 s1, s0                                  // 000000002B5C: BE812000
	s_cbranch_execz 2                                          // 000000002B60: BFA50002 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x46c>
	global_load_b128 v[169:172], v[184:185], off               // 000000002B64: DC5E0000 A97C00B8
	s_or_b32 exec_lo, exec_lo, s1                              // 000000002B6C: 8C7E017E
	s_sub_i32 s1, s9, s22                                      // 000000002B70: 81811609
	v_mad_u32_u24 v7, 0x81, v2, v5                             // 000000002B74: D60B0007 041604FF 00000081
	s_add_i32 s5, s1, 15                                       // 000000002B80: 81058F01
	v_mad_u32_u24 v8, 0x81, v2, v4                             // 000000002B84: D60B0008 041204FF 00000081
	s_ashr_i32 s6, s5, 31                                      // 000000002B90: 86069F05
	v_mad_u32_u24 v9, 0x81, v2, v3                             // 000000002B94: D60B0009 040E04FF 00000081
	s_lshr_b32 s6, s6, 28                                      // 000000002BA0: 85069C06
	v_mad_u32_u24 v2, 0x81, v2, v1                             // 000000002BA4: D60B0002 040604FF 00000081
	s_add_i32 s5, s5, s6                                       // 000000002BB0: 81050605
	v_lshrrev_b32_e32 v196, 5, v0                              // 000000002BB4: 33880085
	s_ashr_i32 s5, s5, 4                                       // 000000002BB8: 86058405
	s_mov_b32 s30, 2                                           // 000000002BBC: BE9E0082
	s_min_i32 s5, s5, 8                                        // 000000002BC0: 89058805
	s_mov_b64 s[16:17], 0                                      // 000000002BC4: BE900180
	s_lshl_b32 s5, s5, 4                                       // 000000002BC8: 84058405
	s_cmp_gt_i32 s1, 0                                         // 000000002BCC: BF028001
	v_cmp_gt_i32_e32 vcc_lo, s5, v5                            // 000000002BD0: 7C880A05
	v_lshlrev_b32_e32 v10, 1, v194                             // 000000002BD4: 30158481
	s_cselect_b32 s23, -1, 0                                   // 000000002BD8: 981780C1
	s_cmp_gt_i32 s1, 16                                        // 000000002BDC: BF029001
	s_cselect_b32 s24, -1, 0                                   // 000000002BE0: 981880C1
	v_cndmask_b32_e32 v11, -1, v7, vcc_lo                      // 000000002BE4: 02160EC1
	v_cmp_gt_i32_e32 vcc_lo, s5, v4                            // 000000002BE8: 7C880805
	v_bfe_u32 v4, v0, 2, 2                                     // 000000002BEC: D6100004 02090500
	v_or_b32_e32 v5, 1, v10                                    // 000000002BF4: 380A1481
	s_cmp_gt_i32 s1, 32                                        // 000000002BF8: BF02A001
	v_cmp_lt_i32_e64 s7, -1, v11                               // 000000002BFC: D4410007 000216C1
	v_cndmask_b32_e32 v12, -1, v8, vcc_lo                      // 000000002C04: 021810C1
	v_cmp_gt_i32_e32 vcc_lo, s5, v3                            // 000000002C08: 7C880605
	v_xor_b32_e32 v7, v10, v4                                  // 000000002C0C: 3A0E090A
	v_xor_b32_e32 v4, v5, v4                                   // 000000002C10: 3A080905
	v_bfe_u32 v8, v0, 1, 2                                     // 000000002C14: D6100008 02090300
	s_cselect_b32 s25, -1, 0                                   // 000000002C1C: 981980C1
	v_cndmask_b32_e32 v3, -1, v9, vcc_lo                       // 000000002C20: 020612C1
	v_cmp_gt_i32_e32 vcc_lo, s5, v1                            // 000000002C24: 7C880205
	v_and_b32_e32 v197, 15, v0                                 // 000000002C28: 378A008F
	v_lshlrev_b32_e32 v5, 4, v7                                // 000000002C2C: 300A0E84
	v_lshlrev_b32_e32 v7, 6, v6                                // 000000002C30: 300E0C86
	v_lshlrev_b32_e32 v4, 4, v4                                // 000000002C34: 30080884
	v_cndmask_b32_e32 v2, -1, v2, vcc_lo                       // 000000002C38: 020404C1
	v_lshl_or_b32 v1, v196, 4, v197                            // 000000002C3C: D6560001 071509C4
	v_xor_b32_e32 v13, 1, v8                                   // 000000002C44: 3A1A1081
	v_or_b32_e32 v199, v5, v7                                  // 000000002C48: 398E0F05
	v_or_b32_e32 v200, v4, v7                                  // 000000002C4C: 39900F04
	v_or_b32_e32 v7, 0x2000, v7                                // 000000002C50: 380E0EFF 00002000
	v_lshlrev_b32_e32 v198, 2, v1                              // 000000002C58: 318C0282
	s_cmp_gt_i32 s1, 48                                        // 000000002C5C: BF02B001
	v_cmp_lt_i32_e64 s5, -1, v3                                // 000000002C60: D4410005 000206C1
	s_cselect_b32 s26, -1, 0                                   // 000000002C68: 981A80C1
	v_or_b32_e32 v202, v5, v7                                  // 000000002C6C: 39940F05
	v_mad_u32_u24 v9, v1, 60, v198                             // 000000002C70: D60B0009 07197901
	v_or_b32_e32 v203, v4, v7                                  // 000000002C78: 39960F04
	v_lshlrev_b32_e32 v4, 4, v13                               // 000000002C7C: 30081A84
	v_lshlrev_b32_e32 v5, 6, v1                                // 000000002C80: 300A0286
	v_mul_i32_i24_e32 v13, 0xffffffc4, v1                      // 000000002C84: 121A02FF FFFFFFC4
	v_xor_b32_e32 v1, 2, v8                                    // 000000002C8C: 3A021082
	s_cmp_gt_i32 s1, 64                                        // 000000002C90: BF02C001
	v_cmp_lt_i32_e64 s6, -1, v12                               // 000000002C94: D4410006 000218C1
	s_cselect_b32 s27, -1, 0                                   // 000000002C9C: 981B80C1
	s_cmpk_gt_i32 s1, 0x50                                     // 000000002CA0: B2810050
	v_lshl_or_b32 v209, v1, 4, v5                              // 000000002CA4: D65600D1 04150901
	v_dual_mov_b32 v1, 0 :: v_dual_lshlrev_b32 v6, 2, v6       // 000000002CAC: CA220080 01060C82
	s_cselect_b32 s28, -1, 0                                   // 000000002CB4: 981C80C1
	s_cmpk_gt_i32 s1, 0x60                                     // 000000002CB8: B2810060
	s_delay_alu instid0(VALU_DEP_1)                            // 000000002CBC: BF870001
	v_dual_mov_b32 v7, v1 :: v_dual_lshlrev_b32 v10, 4, v8     // 000000002CC0: CA220101 070A1084
	s_cselect_b32 s29, -1, 0                                   // 000000002CC8: 981D80C1
	s_cmpk_gt_i32 s1, 0x70                                     // 000000002CCC: B2810070
	v_cmp_lt_i32_e64 s1, -1, v2                                // 000000002CD0: D4410001 000204C1
	v_dual_mov_b32 v2, v1 :: v_dual_lshlrev_b32 v211, 4, v2    // 000000002CD8: CA220101 02D20484
	v_dual_mov_b32 v3, v1 :: v_dual_lshlrev_b32 v212, 4, v3    // 000000002CE0: CA220101 03D40684
	v_lshl_or_b32 v201, v194, 10, v6                           // 000000002CE8: D65600C9 041915C2
	v_or_b32_e32 v6, 0x2000, v5                                // 000000002CF0: 380C0AFF 00002000
	s_cselect_b32 s31, -1, 0                                   // 000000002CF8: 981F80C1
	s_delay_alu instid0(VALU_DEP_1)                            // 000000002CFC: BF870001
	v_or_b32_e32 v206, v6, v10                                 // 000000002D00: 399C1506
	v_or_b32_e32 v207, v6, v4                                  // 000000002D04: 399E0906
	v_mov_b32_e32 v6, v1                                       // 000000002D08: 7E0C0301
	v_add_nc_u32_e32 v205, v9, v4                              // 000000002D0C: 4B9A0909
	v_xor_b32_e32 v4, 3, v8                                    // 000000002D10: 3A081083
	v_mov_b32_e32 v8, v1                                       // 000000002D14: 7E100301
	s_delay_alu instid0(VALU_DEP_2)                            // 000000002D18: BF870002
	v_lshl_or_b32 v210, v4, 4, v5                              // 000000002D1C: D65600D2 04150904
	v_mov_b32_e32 v4, v1                                       // 000000002D24: 7E080301
	v_mov_b32_e32 v5, v1                                       // 000000002D28: 7E0A0301
	v_add_nc_u32_e32 v204, v9, v10                             // 000000002D2C: 4B981509
	v_lshlrev_b32_e32 v213, 4, v12                             // 000000002D30: 31AA1884
	v_lshlrev_b32_e32 v214, 4, v11                             // 000000002D34: 31AC1684
	v_dual_mov_b32 v24, v8 :: v_dual_add_nc_u32 v215, v9, v13  // 000000002D38: CA200108 18D61B09
	v_dual_mov_b32 v40, v8 :: v_dual_mov_b32 v37, v5           // 000000002D40: CA100108 28240105
	v_dual_mov_b32 v56, v8 :: v_dual_mov_b32 v53, v5           // 000000002D48: CA100108 38340105
	v_dual_mov_b32 v72, v8 :: v_dual_mov_b32 v69, v5           // 000000002D50: CA100108 48440105
	v_dual_mov_b32 v88, v8 :: v_dual_mov_b32 v85, v5           // 000000002D58: CA100108 58540105
	v_dual_mov_b32 v104, v8 :: v_dual_mov_b32 v101, v5         // 000000002D60: CA100108 68640105
	v_dual_mov_b32 v120, v8 :: v_dual_mov_b32 v117, v5         // 000000002D68: CA100108 78740105
	v_dual_mov_b32 v16, v8 :: v_dual_mov_b32 v13, v5           // 000000002D70: CA100108 100C0105
	v_dual_mov_b32 v32, v8 :: v_dual_mov_b32 v29, v5           // 000000002D78: CA100108 201C0105
	v_dual_mov_b32 v48, v8 :: v_dual_mov_b32 v45, v5           // 000000002D80: CA100108 302C0105
	v_dual_mov_b32 v64, v8 :: v_dual_mov_b32 v61, v5           // 000000002D88: CA100108 403C0105
	v_dual_mov_b32 v80, v8 :: v_dual_mov_b32 v77, v5           // 000000002D90: CA100108 504C0105
	v_dual_mov_b32 v96, v8 :: v_dual_mov_b32 v93, v5           // 000000002D98: CA100108 605C0105
	v_dual_mov_b32 v112, v8 :: v_dual_mov_b32 v109, v5         // 000000002DA0: CA100108 706C0105
	v_dual_mov_b32 v128, v8 :: v_dual_mov_b32 v125, v5         // 000000002DA8: CA100108 807C0105
	v_dual_mov_b32 v21, v5 :: v_dual_lshlrev_b32 v208, 4, v197 // 000000002DB0: CA220105 15D18A84
	v_dual_mov_b32 v23, v7 :: v_dual_mov_b32 v22, v6           // 000000002DB8: CA100107 17160106
	v_dual_mov_b32 v20, v4 :: v_dual_mov_b32 v19, v3           // 000000002DC0: CA100104 14120103
	v_dual_mov_b32 v18, v2 :: v_dual_mov_b32 v39, v7           // 000000002DC8: CA100102 12260107
	v_dual_mov_b32 v17, v1 :: v_dual_mov_b32 v38, v6           // 000000002DD0: CA100101 11260106
	v_dual_mov_b32 v35, v3 :: v_dual_mov_b32 v36, v4           // 000000002DD8: CA100103 23240104
	v_dual_mov_b32 v33, v1 :: v_dual_mov_b32 v34, v2           // 000000002DE0: CA100101 21220102
	v_dual_mov_b32 v55, v7 :: v_dual_mov_b32 v54, v6           // 000000002DE8: CA100107 37360106
	v_dual_mov_b32 v51, v3 :: v_dual_mov_b32 v52, v4           // 000000002DF0: CA100103 33340104
	v_dual_mov_b32 v49, v1 :: v_dual_mov_b32 v50, v2           // 000000002DF8: CA100101 31320102
	v_dual_mov_b32 v71, v7 :: v_dual_mov_b32 v70, v6           // 000000002E00: CA100107 47460106
	v_dual_mov_b32 v67, v3 :: v_dual_mov_b32 v68, v4           // 000000002E08: CA100103 43440104
	v_dual_mov_b32 v65, v1 :: v_dual_mov_b32 v66, v2           // 000000002E10: CA100101 41420102
	v_dual_mov_b32 v87, v7 :: v_dual_mov_b32 v86, v6           // 000000002E18: CA100107 57560106
	v_dual_mov_b32 v83, v3 :: v_dual_mov_b32 v84, v4           // 000000002E20: CA100103 53540104
	v_dual_mov_b32 v81, v1 :: v_dual_mov_b32 v82, v2           // 000000002E28: CA100101 51520102
	v_dual_mov_b32 v103, v7 :: v_dual_mov_b32 v102, v6         // 000000002E30: CA100107 67660106
	v_dual_mov_b32 v99, v3 :: v_dual_mov_b32 v100, v4          // 000000002E38: CA100103 63640104
	v_dual_mov_b32 v97, v1 :: v_dual_mov_b32 v98, v2           // 000000002E40: CA100101 61620102
	v_dual_mov_b32 v119, v7 :: v_dual_mov_b32 v118, v6         // 000000002E48: CA100107 77760106
	v_dual_mov_b32 v115, v3 :: v_dual_mov_b32 v116, v4         // 000000002E50: CA100103 73740104
	v_dual_mov_b32 v113, v1 :: v_dual_mov_b32 v114, v2         // 000000002E58: CA100101 71720102
	v_dual_mov_b32 v15, v7 :: v_dual_mov_b32 v14, v6           // 000000002E60: CA100107 0F0E0106
	v_dual_mov_b32 v11, v3 :: v_dual_mov_b32 v12, v4           // 000000002E68: CA100103 0B0C0104
	v_dual_mov_b32 v9, v1 :: v_dual_mov_b32 v10, v2            // 000000002E70: CA100101 090A0102
	v_dual_mov_b32 v31, v7 :: v_dual_mov_b32 v30, v6           // 000000002E78: CA100107 1F1E0106
	v_dual_mov_b32 v27, v3 :: v_dual_mov_b32 v28, v4           // 000000002E80: CA100103 1B1C0104
	v_dual_mov_b32 v25, v1 :: v_dual_mov_b32 v26, v2           // 000000002E88: CA100101 191A0102
	v_dual_mov_b32 v47, v7 :: v_dual_mov_b32 v46, v6           // 000000002E90: CA100107 2F2E0106
	v_dual_mov_b32 v43, v3 :: v_dual_mov_b32 v44, v4           // 000000002E98: CA100103 2B2C0104
	v_dual_mov_b32 v41, v1 :: v_dual_mov_b32 v42, v2           // 000000002EA0: CA100101 292A0102
	v_dual_mov_b32 v63, v7 :: v_dual_mov_b32 v62, v6           // 000000002EA8: CA100107 3F3E0106
	v_dual_mov_b32 v59, v3 :: v_dual_mov_b32 v60, v4           // 000000002EB0: CA100103 3B3C0104
	v_dual_mov_b32 v57, v1 :: v_dual_mov_b32 v58, v2           // 000000002EB8: CA100101 393A0102
	v_dual_mov_b32 v79, v7 :: v_dual_mov_b32 v78, v6           // 000000002EC0: CA100107 4F4E0106
	v_dual_mov_b32 v75, v3 :: v_dual_mov_b32 v76, v4           // 000000002EC8: CA100103 4B4C0104
	v_dual_mov_b32 v73, v1 :: v_dual_mov_b32 v74, v2           // 000000002ED0: CA100101 494A0102
	v_dual_mov_b32 v95, v7 :: v_dual_mov_b32 v94, v6           // 000000002ED8: CA100107 5F5E0106
	v_dual_mov_b32 v91, v3 :: v_dual_mov_b32 v92, v4           // 000000002EE0: CA100103 5B5C0104
	v_dual_mov_b32 v89, v1 :: v_dual_mov_b32 v90, v2           // 000000002EE8: CA100101 595A0102
	v_dual_mov_b32 v111, v7 :: v_dual_mov_b32 v110, v6         // 000000002EF0: CA100107 6F6E0106
	v_dual_mov_b32 v107, v3 :: v_dual_mov_b32 v108, v4         // 000000002EF8: CA100103 6B6C0104
	v_dual_mov_b32 v105, v1 :: v_dual_mov_b32 v106, v2         // 000000002F00: CA100101 696A0102
	v_dual_mov_b32 v127, v7 :: v_dual_mov_b32 v126, v6         // 000000002F08: CA100107 7F7E0106
	v_dual_mov_b32 v123, v3 :: v_dual_mov_b32 v124, v4         // 000000002F10: CA100103 7B7C0104
	v_dual_mov_b32 v121, v1 :: v_dual_mov_b32 v122, v2         // 000000002F18: CA100101 797A0102
	s_branch 10                                                // 000000002F20: BFA0000A <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x84c>
	s_add_i32 s30, s30, 2                                      // 000000002F24: 811E821E
	s_add_u32 s16, s16, 0x80                                   // 000000002F28: 8010FF10 00000080
	s_addc_u32 s17, s17, 0                                     // 000000002F30: 82118011
	s_cmpk_gt_u32 s18, 0x4d                                    // 000000002F34: B592004D
	s_waitcnt vmcnt(0)                                         // 000000002F38: BF8903F7
	s_barrier                                                  // 000000002F3C: BFBD0000
	buffer_gl0_inv                                             // 000000002F40: E0AC0000 00000000
	s_cbranch_scc1 1206                                        // 000000002F48: BFA204B6 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x1b24>
	s_waitcnt vmcnt(2)                                         // 000000002F4C: BF890BF7
	v_alignbit_b32 v129, v191, v190, 29                        // 000000002F50: D6160081 02777DBF
	v_lshrrev_b32_e32 v216, 27, v191                           // 000000002F58: 33B17E9B
	v_and_b32_e32 v130, 0xff, v190                             // 000000002F5C: 37057CFF 000000FF
	v_lshrrev_b32_e32 v132, 4, v191                            // 000000002F64: 33097E84
	s_getpc_b64 s[18:19]                                       // 000000002F68: BE924700
	s_add_u32 s18, s18, 0xffffdb54                             // 000000002F6C: 8012FF12 FFFFDB54
	s_addc_u32 s19, s19, -1                                    // 000000002F74: 8213FF13 FFFFFFFF
	v_and_b32_e32 v129, 0x3f8, v129                            // 000000002F7C: 370302FF 000003F8
	v_or_b32_e32 v216, 1, v216                                 // 000000002F84: 39B1B081
	v_lshrrev_b32_e32 v137, 11, v191                           // 000000002F88: 33137E8B
	s_getpc_b64 s[20:21]                                       // 000000002F8C: BE944700
	s_add_u32 s20, s20, 0xffffe330                             // 000000002F90: 8014FF14 FFFFE330
	s_addc_u32 s21, s21, -1                                    // 000000002F98: 8215FF15 FFFFFFFF
	v_lshrrev_b32_e32 v139, 18, v191                           // 000000002FA0: 33177E92
	v_add_co_u32 v129, s33, s20, v129                          // 000000002FA4: D7002181 00030214
	v_lshrrev_b32_e32 v131, 5, v190                            // 000000002FAC: 33077C85
	v_and_b32_e32 v134, 0x3f8, v132                            // 000000002FB0: 370D08FF 000003F8
	v_cvt_f32_ubyte0_e32 v216, v216                            // 000000002FB8: 7FB023D8
	v_lshlrev_b32_e32 v133, 3, v130                            // 000000002FBC: 310B0483
	v_add_co_ci_u32_e64 v130, null, s21, 0, s33                // 000000002FC0: D5207C82 00850015
	s_waitcnt vmcnt(1)                                         // 000000002FC8: BF8907F7
	v_alignbit_b32 v140, v193, v192, 29                        // 000000002FCC: D616008C 027781C1
	v_and_b32_e32 v137, 0x3f8, v137                            // 000000002FD4: 371312FF 000003F8
	v_lshrrev_b32_e32 v143, 4, v193                            // 000000002FDC: 331F8284
	v_lshrrev_b32_e32 v138, 13, v190                           // 000000002FE0: 33157C8D
	v_and_b32_e32 v139, 0x3f8, v139                            // 000000002FE4: 371716FF 000003F8
	v_and_b32_e32 v135, 0x7f8, v131                            // 000000002FEC: 370F06FF 000007F8
	v_lshrrev_b32_e32 v144, 11, v193                           // 000000002FF4: 3321828B
	v_mul_f32_e32 v216, 0x3e000000, v216                       // 000000002FF8: 11B1B0FF 3E000000
	global_load_b64 v[131:132], v133, s[18:19]                 // 000000003000: DC560000 83120085
	global_load_b64 v[129:130], v[129:130], off                // 000000003008: DC560000 817C0081
	v_add_co_u32 v133, s33, s20, v134                          // 000000003010: D7002185 00030C14
	v_and_b32_e32 v141, 0x3f8, v140                            // 000000003018: 371B18FF 000003F8
	v_add_co_ci_u32_e64 v134, null, s21, 0, s33                // 000000003020: D5207C86 00850015
	v_add_co_u32 v137, s33, s20, v137                          // 000000003028: D7002189 00031214
	v_lshrrev_b32_e32 v146, 18, v193                           // 000000003030: 33258292
	v_and_b32_e32 v143, 0x3f8, v143                            // 000000003034: 371F1EFF 000003F8
	v_and_b32_e32 v149, 0x7f8, v138                            // 00000000303C: 372B14FF 000007F8
	v_add_co_ci_u32_e64 v138, null, s21, 0, s33                // 000000003044: D5207C8A 00850015
	v_add_co_u32 v139, s33, s20, v139                          // 00000000304C: D700218B 00031614
	v_and_b32_e32 v145, 0x3f8, v144                            // 000000003054: 372320FF 000003F8
	v_add_co_ci_u32_e64 v140, null, s21, 0, s33                // 00000000305C: D5207C8C 00850015
	v_add_co_u32 v141, s33, s20, v141                          // 000000003064: D700218D 00031A14
	v_and_b32_e32 v147, 0x3f8, v146                            // 00000000306C: 372724FF 000003F8
	v_add_co_ci_u32_e64 v142, null, s21, 0, s33                // 000000003074: D5207C8E 00850015
	v_add_co_u32 v143, s33, s20, v143                          // 00000000307C: D700218F 00031E14
	v_lshrrev_b32_e32 v151, 21, v190                           // 000000003084: 332F7C95
	v_add_co_ci_u32_e64 v144, null, s21, 0, s33                // 000000003088: D5207C90 00850015
	v_add_co_u32 v145, s33, s20, v145                          // 000000003090: D7002191 00032214
	v_and_b32_e32 v152, 0xff, v192                             // 000000003098: 373180FF 000000FF
	v_add_co_ci_u32_e64 v146, null, s21, 0, s33                // 0000000030A0: D5207C92 00850015
	v_add_co_u32 v147, s20, s20, v147                          // 0000000030A8: D7001493 00032614
	v_lshrrev_b32_e32 v153, 5, v192                            // 0000000030B0: 33338085
	global_load_b64 v[135:136], v135, s[18:19]                 // 0000000030B4: DC560000 87120087
	global_load_b64 v[133:134], v[133:134], off                // 0000000030BC: DC560000 857C0085
	v_lshrrev_b32_e32 v154, 13, v192                           // 0000000030C4: 3335808D
	s_clause 0x1                                               // 0000000030C8: BF850001
	global_load_b64 v[137:138], v[137:138], off                // 0000000030CC: DC560000 897C0089
	global_load_b64 v[139:140], v[139:140], off                // 0000000030D4: DC560000 8B7C008B
	v_add_co_ci_u32_e64 v148, null, s21, 0, s20                // 0000000030DC: D5207C94 00510015
	v_and_b32_e32 v151, 0x7f8, v151                            // 0000000030E4: 372F2EFF 000007F8
	v_lshrrev_b32_e32 v156, 21, v192                           // 0000000030EC: 33398095
	s_clause 0x2                                               // 0000000030F0: BF850002
	global_load_b64 v[141:142], v[141:142], off                // 0000000030F4: DC560000 8D7C008D
	global_load_b64 v[143:144], v[143:144], off                // 0000000030FC: DC560000 8F7C008F
	global_load_b64 v[145:146], v[145:146], off                // 000000003104: DC560000 917C0091
	s_waitcnt vmcnt(9)                                         // 00000000310C: BF8927F7
	v_cvt_f32_f16_e64 v218, v177.l                             // 000000003110: D58B00DA 000001B1
	v_lshlrev_b32_e32 v155, 3, v152                            // 000000003118: 31373083
	v_and_b32_e32 v157, 0x7f8, v153                            // 00000000311C: 373B32FF 000007F8
	v_and_b32_e32 v158, 0x7f8, v154                            // 000000003124: 373D34FF 000007F8
	global_load_b64 v[147:148], v[147:148], off                // 00000000312C: DC560000 937C0093
	s_clause 0x1                                               // 000000003134: BF850001
	global_load_b64 v[149:150], v149, s[18:19]                 // 000000003138: DC560000 95120095
	global_load_b64 v[151:152], v151, s[18:19]                 // 000000003140: DC560000 97120097
	v_and_b32_e32 v159, 0x7f8, v156                            // 000000003148: 373F38FF 000007F8
	v_mul_f32_e32 v218, 0x3e000000, v218                       // 000000003150: 11B5B4FF 3E000000
	s_clause 0x3                                               // 000000003158: BF850003
	global_load_b64 v[153:154], v155, s[18:19]                 // 00000000315C: DC560000 9912009B
	global_load_b64 v[155:156], v157, s[18:19]                 // 000000003164: DC560000 9B12009D
	global_load_b64 v[157:158], v158, s[18:19]                 // 00000000316C: DC560000 9D12009E
	global_load_b64 v[159:160], v159, s[18:19]                 // 000000003174: DC560000 9F12009F
	v_lshrrev_b32_e32 v217, 27, v193                           // 00000000317C: 33B3829B
	v_mov_b16_e64 v219.h, 0 op_sel:[0,1]                       // 000000003180: D59C40DB 00000080
	v_fma_mixlo_f16 v219, v216, v195, 0 op_sel_hi:[0,1,0]      // 000000003188: CC2100DB 120387D8
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000003190: BF870093
	v_or_b32_e32 v217, 1, v217                                 // 000000003194: 39B3B281
	v_cvt_f32_ubyte0_e32 v217, v217                            // 000000003198: 7FB223D9
	s_waitcnt vmcnt(14)                                        // 00000000319C: BF893BF7
	v_and_b32_e32 v129, 0x80808080, v129                       // 0000000031A0: 370302FF 80808080
	v_and_b32_e32 v130, 0x80808080, v130                       // 0000000031A8: 370504FF 80808080
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000031B0: BF870112
	v_xor_b32_e32 v129, v129, v131                             // 0000000031B4: 3B030781
	v_xor_b32_e32 v130, v130, v132                             // 0000000031B8: 3B050982
	s_waitcnt vmcnt(12)                                        // 0000000031BC: BF8933F7
	v_and_b32_e32 v133, 0x80808080, v133                       // 0000000031C0: 370B0AFF 80808080
	v_and_b32_e32 v134, 0x80808080, v134                       // 0000000031C8: 370D0CFF 80808080
	s_waitcnt vmcnt(11)                                        // 0000000031D0: BF892FF7
	v_and_b32_e32 v137, 0x80808080, v137                       // 0000000031D4: 371312FF 80808080
	v_and_b32_e32 v138, 0x80808080, v138                       // 0000000031DC: 371514FF 80808080
	s_waitcnt vmcnt(10)                                        // 0000000031E4: BF892BF7
	v_and_b32_e32 v139, 0x80808080, v139                       // 0000000031E8: 371716FF 80808080
	v_and_b32_e32 v140, 0x80808080, v140                       // 0000000031F0: 371918FF 80808080
	v_xor_b32_e32 v131, v133, v135                             // 0000000031F8: 3B070F85
	s_waitcnt vmcnt(9)                                         // 0000000031FC: BF8927F7
	v_and_b32_e32 v141, 0x80808080, v141                       // 000000003200: 371B1AFF 80808080
	v_and_b32_e32 v142, 0x80808080, v142                       // 000000003208: 371D1CFF 80808080
	s_waitcnt vmcnt(8)                                         // 000000003210: BF8923F7
	v_and_b32_e32 v143, 0x80808080, v143                       // 000000003214: 371F1EFF 80808080
	v_and_b32_e32 v144, 0x80808080, v144                       // 00000000321C: 372120FF 80808080
	s_waitcnt vmcnt(7)                                         // 000000003224: BF891FF7
	v_and_b32_e32 v145, 0x80808080, v145                       // 000000003228: 372322FF 80808080
	v_and_b32_e32 v146, 0x80808080, v146                       // 000000003230: 372524FF 80808080
	s_waitcnt vmcnt(6)                                         // 000000003238: BF891BF7
	v_and_b32_e32 v147, 0x80808080, v147                       // 00000000323C: 372726FF 80808080
	v_and_b32_e32 v148, 0x80808080, v148                       // 000000003244: 372928FF 80808080
	v_xor_b32_e32 v132, v134, v136                             // 00000000324C: 3B091186
	s_waitcnt vmcnt(5)                                         // 000000003250: BF8917F7
	v_xor_b32_e32 v133, v137, v149                             // 000000003254: 3B0B2B89
	v_xor_b32_e32 v134, v138, v150                             // 000000003258: 3B0D2D8A
	s_waitcnt vmcnt(4)                                         // 00000000325C: BF8913F7
	v_xor_b32_e32 v135, v139, v151                             // 000000003260: 3B0F2F8B
	v_xor_b32_e32 v136, v140, v152                             // 000000003264: 3B11318C
	s_waitcnt vmcnt(3)                                         // 000000003268: BF890FF7
	v_xor_b32_e32 v137, v141, v153                             // 00000000326C: 3B13338D
	v_xor_b32_e32 v138, v142, v154                             // 000000003270: 3B15358E
	s_waitcnt vmcnt(2)                                         // 000000003274: BF890BF7
	v_xor_b32_e32 v139, v143, v155                             // 000000003278: 3B17378F
	v_xor_b32_e32 v140, v144, v156                             // 00000000327C: 3B193990
	s_waitcnt vmcnt(1)                                         // 000000003280: BF8907F7
	v_xor_b32_e32 v141, v145, v157                             // 000000003284: 3B1B3B91
	v_xor_b32_e32 v142, v146, v158                             // 000000003288: 3B1D3D92
	s_waitcnt vmcnt(0)                                         // 00000000328C: BF8903F7
	v_xor_b32_e32 v143, v147, v159                             // 000000003290: 3B1F3F93
	v_xor_b32_e32 v144, v148, v160                             // 000000003294: 3B214194
	ds_store_b128 v199, v[129:132]                             // 000000003298: DB7C0000 000081C7
	ds_store_b128 v200, v[133:136]                             // 0000000032A0: DB7C0000 000085C8
	ds_store_b32 v201, v219 offset:16384                       // 0000000032A8: D8344000 0000DBC9
	v_fma_mixlo_f16 v219, v218, v217, 0                        // 0000000032B0: CC2100DB 0203B3DA
	ds_store_b128 v202, v[137:140]                             // 0000000032B8: DB7C0000 000089CA
	ds_store_b128 v203, v[141:144]                             // 0000000032C0: DB7C0000 00008DCB
	ds_store_b32 v201, v219 offset:16896                       // 0000000032C8: D8344200 0000DBC9
	s_and_saveexec_b32 s18, s1                                 // 0000000032D0: BE922001
	s_cbranch_execnz 963                                       // 0000000032D4: BFA603C3 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x1ae4>
	s_or_b32 exec_lo, exec_lo, s18                             // 0000000032D8: 8C7E127E
	s_and_saveexec_b32 s18, s5                                 // 0000000032DC: BE922005
	s_cbranch_execnz 965                                       // 0000000032E0: BFA603C5 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x1af8>
	s_or_b32 exec_lo, exec_lo, s18                             // 0000000032E4: 8C7E127E
	s_and_saveexec_b32 s18, s6                                 // 0000000032E8: BE922006
	s_cbranch_execnz 967                                       // 0000000032EC: BFA603C7 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x1b0c>
	s_or_b32 exec_lo, exec_lo, s18                             // 0000000032F0: 8C7E127E
	s_and_saveexec_b32 s18, s7                                 // 0000000032F4: BE922007
	ds_store_b128 v214, v[169:172] offset:18432                // 0000000032F8: DB7C4800 0000A9D6
	s_or_b32 exec_lo, exec_lo, s18                             // 000000003300: 8C7E127E
	s_add_i32 s18, s30, -2                                     // 000000003304: 8112C21E
	s_waitcnt lgkmcnt(0)                                       // 000000003308: BF89FC07
	s_cmpk_gt_u32 s18, 0x4d                                    // 00000000330C: B592004D
	s_barrier                                                  // 000000003310: BFBD0000
	buffer_gl0_inv                                             // 000000003314: E0AC0000 00000000
	s_cbranch_scc1 96                                          // 00000000331C: BFA20060 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0xda0>
	s_and_b32 s21, s30, 6                                      // 000000003320: 8B15861E
	s_delay_alu instid0(SALU_CYCLE_1)                          // 000000003324: BF870009
	s_cmp_eq_u32 s21, 0                                        // 000000003328: BF068015
	v_or_b32_e32 v129, s21, v194                               // 00000000332C: 39038415
	s_cselect_b32 s19, -1, 0                                   // 000000003330: 981380C1
	s_lshr_b32 s20, s30, 3                                     // 000000003334: 8514831E
	s_cmp_lg_u32 s21, 0                                        // 000000003338: BF078015
	s_mulk_i32 s20, 0x42                                       // 00000000333C: B8140042
	v_lshlrev_b32_e32 v131, 3, v129                            // 000000003340: 31070283
	v_add_co_u32 v129, vcc_lo, v186, s20                       // 000000003344: D7006A81 000029BA
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_2)// 00000000334C: BF870111
	v_add_co_ci_u32_e64 v130, null, 0, v187, vcc_lo            // 000000003350: D5207C82 01AB7680
	v_add_co_u32 v132, vcc_lo, v129, v131                      // 000000003358: D7006A84 00030781
	s_delay_alu instid0(VALU_DEP_1)                            // 000000003360: BF870001
	v_add_co_ci_u32_e64 v133, null, 0, v130, vcc_lo            // 000000003364: D5207C85 01AB0480
	global_load_b64 v[190:191], v[132:133], off offset:2       // 00000000336C: DC560002 BE7C0084
	s_cbranch_scc1 2                                           // 000000003374: BFA20002 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0xc80>
	global_load_d16_b16 v195, v[129:130], off                  // 000000003378: DC820000 C37C0081
	v_add_co_u32 v129, vcc_lo, v188, s20                       // 000000003380: D7006A81 000029BC
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_2)// 000000003388: BF870111
	v_add_co_ci_u32_e64 v130, null, 0, v189, vcc_lo            // 00000000338C: D5207C82 01AB7A80
	v_add_co_u32 v131, vcc_lo, v129, v131                      // 000000003394: D7006A83 00030781
	s_delay_alu instid0(VALU_DEP_1)                            // 00000000339C: BF870001
	v_add_co_ci_u32_e64 v132, null, 0, v130, vcc_lo            // 0000000033A0: D5207C84 01AB0480
	s_and_not1_b32 vcc_lo, exec_lo, s19                        // 0000000033A8: 916A137E
	global_load_b64 v[192:193], v[131:132], off offset:2       // 0000000033AC: DC560002 C07C0083
	s_cbranch_vccnz 2                                          // 0000000033B4: BFA40002 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0xcc0>
	global_load_d16_b16 v177, v[129:130], off                  // 0000000033B8: DC820000 B17C0081
	v_dual_mov_b32 v164, 0 :: v_dual_mov_b32 v167, 0           // 0000000033C0: CA100080 A4A60080
	v_dual_mov_b32 v168, 0 :: v_dual_mov_b32 v165, 0           // 0000000033C8: CA100080 A8A40080
	v_mov_b32_e32 v166, 0                                      // 0000000033D0: 7F4C0280
	s_and_saveexec_b32 s19, s2                                 // 0000000033D4: BE932002
	s_cbranch_execz 7                                          // 0000000033D8: BFA50007 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0xcf8>
	v_add_co_u32 v129, vcc_lo, v178, s16                       // 0000000033DC: D7006A81 000021B2
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000033E4: BF870001
	v_add_co_ci_u32_e64 v130, null, s17, v179, vcc_lo          // 0000000033E8: D5207C82 01AB6611
	global_load_b128 v[165:168], v[129:130], off offset:128    // 0000000033F0: DC5E0080 A57C0081
	s_or_b32 exec_lo, exec_lo, s19                             // 0000000033F8: 8C7E137E
	v_dual_mov_b32 v163, 0 :: v_dual_mov_b32 v162, 0           // 0000000033FC: CA100080 A3A20080
	v_mov_b32_e32 v161, 0                                      // 000000003404: 7F420280
	s_and_saveexec_b32 s19, s3                                 // 000000003408: BE932003
	s_cbranch_execz 7                                          // 00000000340C: BFA50007 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0xd2c>
	v_add_co_u32 v129, vcc_lo, v180, s16                       // 000000003410: D7006A81 000021B4
	s_delay_alu instid0(VALU_DEP_1)                            // 000000003418: BF870001
	v_add_co_ci_u32_e64 v130, null, s17, v181, vcc_lo          // 00000000341C: D5207C82 01AB6A11
	global_load_b128 v[161:164], v[129:130], off offset:128    // 000000003424: DC5E0080 A17C0081
	s_or_b32 exec_lo, exec_lo, s19                             // 00000000342C: 8C7E137E
	v_dual_mov_b32 v169, 0 :: v_dual_mov_b32 v176, 0           // 000000003430: CA100080 A9B00080
	v_dual_mov_b32 v175, 0 :: v_dual_mov_b32 v174, 0           // 000000003438: CA100080 AFAE0080
	v_mov_b32_e32 v173, 0                                      // 000000003440: 7F5A0280
	s_and_saveexec_b32 s19, s4                                 // 000000003444: BE932004
	s_cbranch_execz 7                                          // 000000003448: BFA50007 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0xd68>
	v_add_co_u32 v129, vcc_lo, v182, s16                       // 00000000344C: D7006A81 000021B6
	s_delay_alu instid0(VALU_DEP_1)                            // 000000003454: BF870001
	v_add_co_ci_u32_e64 v130, null, s17, v183, vcc_lo          // 000000003458: D5207C82 01AB6E11
	global_load_b128 v[173:176], v[129:130], off offset:128    // 000000003460: DC5E0080 AD7C0081
	s_or_b32 exec_lo, exec_lo, s19                             // 000000003468: 8C7E137E
	v_dual_mov_b32 v170, 0 :: v_dual_mov_b32 v171, 0           // 00000000346C: CA100080 AAAA0080
	v_mov_b32_e32 v172, 0                                      // 000000003474: 7F580280
	s_and_saveexec_b32 s19, s0                                 // 000000003478: BE932000
	s_cbranch_execz 7                                          // 00000000347C: BFA50007 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0xd9c>
	v_add_co_u32 v129, vcc_lo, v184, s16                       // 000000003480: D7006A81 000021B8
	s_delay_alu instid0(VALU_DEP_1)                            // 000000003488: BF870001
	v_add_co_ci_u32_e64 v130, null, s17, v185, vcc_lo          // 00000000348C: D5207C82 01AB7211
	global_load_b128 v[169:172], v[129:130], off offset:128    // 000000003494: DC5E0080 A97C0081
	s_or_b32 exec_lo, exec_lo, s19                             // 00000000349C: 8C7E137E
	ds_load_b128 v[129:132], v204                              // 0000000034A0: DBFC0000 810000CC
	ds_load_b128 v[140:143], v205                              // 0000000034A8: DBFC0000 8C0000CD
	ds_load_b32 v144, v198 offset:16384                        // 0000000034B0: D8D84000 900000C6
	ds_load_b128 v[147:150], v206                              // 0000000034B8: DBFC0000 930000CE
	s_waitcnt lgkmcnt(3)                                       // 0000000034C0: BF89FC37
	v_and_b32_e32 v134, 0x3030303, v130                        // 0000000034C4: 370D04FF 03030303
	v_and_b32_e32 v133, 0x3030303, v129                        // 0000000034CC: 370B02FF 03030303
	v_and_b32_e32 v135, 0x3030303, v131                        // 0000000034D4: 370F06FF 03030303
	v_and_b32_e32 v136, 0x3030303, v132                        // 0000000034DC: 371108FF 03030303
	s_waitcnt lgkmcnt(2)                                       // 0000000034E4: BF89FC27
	v_and_b32_e32 v137, 0x3030303, v140                        // 0000000034E8: 371318FF 03030303
	v_perm_b32 v134, 0x406000, 0x406000, v134                  // 0000000034F0: D6440086 0619FEFF 00406000
	v_and_b32_e32 v138, 0x3030303, v141                        // 0000000034FC: 37151AFF 03030303
	v_and_b32_e32 v139, 0x3030303, v142                        // 000000003504: 37171CFF 03030303
	v_perm_b32 v133, 0x406000, 0x406000, v133                  // 00000000350C: D6440085 0615FEFF 00406000
	v_perm_b32 v135, 0x406000, 0x406000, v135                  // 000000003518: D6440087 061DFEFF 00406000
	v_perm_b32 v136, 0x406000, 0x406000, v136                  // 000000003524: D6440088 0621FEFF 00406000
	v_perm_b32 v137, 0x406000, 0x406000, v137                  // 000000003530: D6440089 0625FEFF 00406000
	v_perm_b32 v146, v134, v130, 0x1050004                     // 00000000353C: D6440092 03FF0586 01050004
	v_perm_b32 v145, 0x406000, 0x406000, v138                  // 000000003548: D6440091 0629FEFF 00406000
	v_perm_b32 v138, v133, v129, 0x1050004                     // 000000003554: D644008A 03FF0385 01050004
	v_perm_b32 v133, v133, v129, 0x3070206                     // 000000003560: D6440085 03FF0385 03070206
	v_perm_b32 v134, v134, v130, 0x3070206                     // 00000000356C: D6440086 03FF0586 03070206
	v_perm_b32 v151, v135, v131, 0x1050004                     // 000000003578: D6440097 03FF0787 01050004
	v_perm_b32 v135, v135, v131, 0x3070206                     // 000000003584: D6440087 03FF0787 03070206
	v_perm_b32 v152, v136, v132, 0x1050004                     // 000000003590: D6440098 03FF0988 01050004
	v_perm_b32 v153, v137, v140, 0x1050004                     // 00000000359C: D6440099 03FF1989 01050004
	v_perm_b32 v140, v137, v140, 0x3070206                     // 0000000035A8: D644008C 03FF1989 03070206
	s_waitcnt lgkmcnt(1)                                       // 0000000035B4: BF89FC17
	v_pk_fma_f16 v131, v146, v144, v144 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 0000000035B8: CC0E6083 0E432192
	v_perm_b32 v146, 0x406000, 0x406000, v139                  // 0000000035C0: D6440092 062DFEFF 00406000
	ds_load_b32 v160, v215 offset:16896                        // 0000000035CC: D8D84200 A00000D7
	ds_load_b128 v[155:158], v207                              // 0000000035D4: DBFC0000 9B0000CF
	v_perm_b32 v136, v136, v132, 0x3070206                     // 0000000035DC: D6440088 03FF0988 03070206
	v_pk_fma_f16 v129, v138, v144, v144 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 0000000035E8: CC0E6081 0E43218A
	v_pk_fma_f16 v130, v133, v144, v144 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 0000000035F0: CC0E6082 0E432185
	v_pk_fma_f16 v132, v134, v144, v144 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 0000000035F8: CC0E6084 0E432186
	v_pk_fma_f16 v133, v151, v144, v144 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003600: CC0E6085 0E432197
	v_pk_fma_f16 v134, v135, v144, v144 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003608: CC0E6086 0E432187
	v_pk_fma_f16 v135, v152, v144, v144 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003610: CC0E6087 0E432198
	v_pk_fma_f16 v138, v140, v144, v144 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003618: CC0E608A 0E43218C
	v_perm_b32 v140, v145, v141, 0x1050004                     // 000000003620: D644008C 03FF1B91 01050004
	v_perm_b32 v141, v145, v141, 0x3070206                     // 00000000362C: D644008D 03FF1B91 03070206
	v_and_b32_e32 v145, 0x3030303, v143                        // 000000003638: 37231EFF 03030303
	v_perm_b32 v151, v146, v142, 0x1050004                     // 000000003640: D6440097 03FF1D92 01050004
	s_waitcnt lgkmcnt(2)                                       // 00000000364C: BF89FC27
	v_and_b32_e32 v152, 0x3030303, v147                        // 000000003650: 373126FF 03030303
	v_pk_fma_f16 v139, v140, v144, v144 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003658: CC0E608B 0E43218C
	v_pk_fma_f16 v140, v141, v144, v144 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003660: CC0E608C 0E43218D
	v_perm_b32 v145, 0x406000, 0x406000, v145                  // 000000003668: D6440091 0645FEFF 00406000
	v_pk_fma_f16 v141, v151, v144, v144 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003674: CC0E608D 0E432197
	v_perm_b32 v151, 0x406000, 0x406000, v152                  // 00000000367C: D6440097 0661FEFF 00406000
	v_and_b32_e32 v152, 0x3030303, v148                        // 000000003688: 373128FF 03030303
	v_pk_fma_f16 v137, v153, v144, v144 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003690: CC0E6089 0E432199
	v_perm_b32 v142, v146, v142, 0x3070206                     // 000000003698: D644008E 03FF1D92 03070206
	v_perm_b32 v146, v145, v143, 0x1050004                     // 0000000036A4: D6440092 03FF1F91 01050004
	v_and_b32_e32 v153, 0x3030303, v149                        // 0000000036B0: 37332AFF 03030303
	v_perm_b32 v152, 0x406000, 0x406000, v152                  // 0000000036B8: D6440098 0661FEFF 00406000
	v_perm_b32 v145, v145, v143, 0x3070206                     // 0000000036C4: D6440091 03FF1F91 03070206
	v_and_b32_e32 v154, 0x3030303, v150                        // 0000000036D0: 37352CFF 03030303
	v_pk_fma_f16 v143, v146, v144, v144 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 0000000036D8: CC0E608F 0E432192
	v_perm_b32 v146, v151, v147, 0x1050004                     // 0000000036E0: D6440092 03FF2797 01050004
	v_perm_b32 v147, v151, v147, 0x3070206                     // 0000000036EC: D6440093 03FF2797 03070206
	v_perm_b32 v151, v152, v148, 0x1050004                     // 0000000036F8: D6440097 03FF2998 01050004
	v_perm_b32 v153, 0x406000, 0x406000, v153                  // 000000003704: D6440099 0665FEFF 00406000
	v_perm_b32 v148, v152, v148, 0x3070206                     // 000000003710: D6440094 03FF2998 03070206
	s_waitcnt lgkmcnt(0)                                       // 00000000371C: BF89FC07
	v_and_b32_e32 v152, 0x3030303, v155                        // 000000003720: 373136FF 03030303
	v_pk_fma_f16 v136, v136, v144, v144 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003728: CC0E6088 0E432188
	v_pk_fma_f16 v142, v142, v144, v144 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003730: CC0E608E 0E43218E
	v_pk_fma_f16 v144, v145, v144, v144 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003738: CC0E6090 0E432191
	v_pk_fma_f16 v145, v146, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003740: CC0E6091 0E834192
	v_pk_fma_f16 v146, v147, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003748: CC0E6092 0E834193
	v_pk_fma_f16 v147, v151, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003750: CC0E6093 0E834197
	v_perm_b32 v151, v153, v149, 0x1050004                     // 000000003758: D6440097 03FF2B99 01050004
	v_perm_b32 v154, 0x406000, 0x406000, v154                  // 000000003764: D644009A 0669FEFF 00406000
	v_perm_b32 v159, 0x406000, 0x406000, v152                  // 000000003770: D644009F 0661FEFF 00406000
	v_and_b32_e32 v152, 0x3030303, v156                        // 00000000377C: 373138FF 03030303
	v_perm_b32 v153, v153, v149, 0x3070206                     // 000000003784: D6440099 03FF2B99 03070206
	v_pk_fma_f16 v149, v151, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003790: CC0E6095 0E834197
	v_perm_b32 v151, v154, v150, 0x1050004                     // 000000003798: D6440097 03FF2D9A 01050004
	v_perm_b32 v154, v154, v150, 0x3070206                     // 0000000037A4: D644009A 03FF2D9A 03070206
	v_perm_b32 v216, 0x406000, 0x406000, v152                  // 0000000037B0: D64400D8 0661FEFF 00406000
	v_pk_fma_f16 v150, v153, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 0000000037BC: CC0E6096 0E834199
	v_perm_b32 v153, v159, v155, 0x1050004                     // 0000000037C4: D6440099 03FF379F 01050004
	v_and_b32_e32 v217, 0x3030303, v158                        // 0000000037D0: 37B33CFF 03030303
	v_pk_fma_f16 v152, v154, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 0000000037D8: CC0E6098 0E83419A
	v_perm_b32 v154, v159, v155, 0x3070206                     // 0000000037E0: D644009A 03FF379F 03070206
	v_and_b32_e32 v155, 0x3030303, v157                        // 0000000037EC: 37373AFF 03030303
	v_perm_b32 v159, v216, v156, 0x1050004                     // 0000000037F4: D644009F 03FF39D8 01050004
	v_perm_b32 v156, v216, v156, 0x3070206                     // 000000003800: D644009C 03FF39D8 03070206
	v_pk_fma_f16 v148, v148, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 00000000380C: CC0E6094 0E834194
	v_pk_fma_f16 v151, v151, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003814: CC0E6097 0E834197
	v_perm_b32 v216, 0x406000, 0x406000, v155                  // 00000000381C: D64400D8 066DFEFF 00406000
	v_pk_fma_f16 v155, v159, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003828: CC0E609B 0E83419F
	v_perm_b32 v159, 0x406000, 0x406000, v217                  // 000000003830: D644009F 0765FEFF 00406000
	v_pk_fma_f16 v153, v153, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 00000000383C: CC0E6099 0E834199
	v_pk_fma_f16 v154, v154, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003844: CC0E609A 0E83419A
	v_perm_b32 v217, v216, v157, 0x1050004                     // 00000000384C: D64400D9 03FF3BD8 01050004
	v_perm_b32 v216, v216, v157, 0x3070206                     // 000000003858: D64400D8 03FF3BD8 03070206
	v_perm_b32 v218, v159, v158, 0x1050004                     // 000000003864: D64400DA 03FF3D9F 01050004
	v_perm_b32 v219, v159, v158, 0x3070206                     // 000000003870: D64400DB 03FF3D9F 03070206
	v_pk_fma_f16 v156, v156, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 00000000387C: CC0E609C 0E83419C
	v_pk_fma_f16 v157, v217, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003884: CC0E609D 0E8341D9
	v_pk_fma_f16 v158, v216, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 00000000388C: CC0E609E 0E8341D8
	v_pk_fma_f16 v159, v218, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003894: CC0E609F 0E8341DA
	v_pk_fma_f16 v160, v219, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 00000000389C: CC0E60A0 0E8341DB
	s_and_not1_b32 vcc_lo, exec_lo, s23                        // 0000000038A4: 916A177E
	s_cbranch_vccnz 19                                         // 0000000038A8: BFA40013 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x11f8>
	ds_load_b128 v[216:219], v208 offset:18432                 // 0000000038AC: DBFC4800 D80000D0
	ds_load_b128 v[220:223], v208 offset:20496                 // 0000000038B4: DBFC5010 DC0000D0
	ds_load_b128 v[224:227], v208 offset:22560                 // 0000000038BC: DBFC5820 E00000D0
	ds_load_b128 v[228:231], v208 offset:24624                 // 0000000038C4: DBFC6030 E40000D0
	s_waitcnt lgkmcnt(2)                                       // 0000000038CC: BF89FC27
	v_wmma_f32_16x16x16_f16 v[113:120], v[129:136], v[216:223], v[113:120]// 0000000038D0: CC404071 1DC7B181
	v_wmma_f32_16x16x16_f16 v[121:128], v[145:152], v[216:223], v[121:128]// 0000000038D8: CC404079 1DE7B191
	s_waitcnt lgkmcnt(0)                                       // 0000000038E0: BF89FC07
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000038E4: BF870112
	v_wmma_f32_16x16x16_f16 v[113:120], v[137:144], v[224:231], v[113:120]// 0000000038E8: CC404071 1DC7C189
	v_wmma_f32_16x16x16_f16 v[121:128], v[153:160], v[224:231], v[121:128]// 0000000038F0: CC404079 1DE7C199
	s_and_not1_b32 vcc_lo, exec_lo, s24                        // 0000000038F8: 916A187E
	s_cbranch_vccnz 19                                         // 0000000038FC: BFA40013 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x124c>
	ds_load_b128 v[216:219], v208 offset:18688                 // 000000003900: DBFC4900 D80000D0
	ds_load_b128 v[220:223], v208 offset:20752                 // 000000003908: DBFC5110 DC0000D0
	ds_load_b128 v[224:227], v208 offset:22816                 // 000000003910: DBFC5920 E00000D0
	ds_load_b128 v[228:231], v208 offset:24880                 // 000000003918: DBFC6130 E40000D0
	s_waitcnt lgkmcnt(2)                                       // 000000003920: BF89FC27
	v_wmma_f32_16x16x16_f16 v[97:104], v[129:136], v[216:223], v[97:104]// 000000003924: CC404061 1D87B181
	v_wmma_f32_16x16x16_f16 v[105:112], v[145:152], v[216:223], v[105:112]// 00000000392C: CC404069 1DA7B191
	s_waitcnt lgkmcnt(0)                                       // 000000003934: BF89FC07
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 000000003938: BF870112
	v_wmma_f32_16x16x16_f16 v[97:104], v[137:144], v[224:231], v[97:104]// 00000000393C: CC404061 1D87C189
	v_wmma_f32_16x16x16_f16 v[105:112], v[153:160], v[224:231], v[105:112]// 000000003944: CC404069 1DA7C199
	s_and_not1_b32 vcc_lo, exec_lo, s25                        // 00000000394C: 916A197E
	s_cbranch_vccnz 19                                         // 000000003950: BFA40013 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x12a0>
	ds_load_b128 v[216:219], v208 offset:18944                 // 000000003954: DBFC4A00 D80000D0
	ds_load_b128 v[220:223], v208 offset:21008                 // 00000000395C: DBFC5210 DC0000D0
	ds_load_b128 v[224:227], v208 offset:23072                 // 000000003964: DBFC5A20 E00000D0
	ds_load_b128 v[228:231], v208 offset:25136                 // 00000000396C: DBFC6230 E40000D0
	s_waitcnt lgkmcnt(2)                                       // 000000003974: BF89FC27
	v_wmma_f32_16x16x16_f16 v[81:88], v[129:136], v[216:223], v[81:88]// 000000003978: CC404051 1D47B181
	v_wmma_f32_16x16x16_f16 v[89:96], v[145:152], v[216:223], v[89:96]// 000000003980: CC404059 1D67B191
	s_waitcnt lgkmcnt(0)                                       // 000000003988: BF89FC07
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 00000000398C: BF870112
	v_wmma_f32_16x16x16_f16 v[81:88], v[137:144], v[224:231], v[81:88]// 000000003990: CC404051 1D47C189
	v_wmma_f32_16x16x16_f16 v[89:96], v[153:160], v[224:231], v[89:96]// 000000003998: CC404059 1D67C199
	s_and_not1_b32 vcc_lo, exec_lo, s26                        // 0000000039A0: 916A1A7E
	s_cbranch_vccnz 19                                         // 0000000039A4: BFA40013 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x12f4>
	ds_load_b128 v[216:219], v208 offset:19200                 // 0000000039A8: DBFC4B00 D80000D0
	ds_load_b128 v[220:223], v208 offset:21264                 // 0000000039B0: DBFC5310 DC0000D0
	ds_load_b128 v[224:227], v208 offset:23328                 // 0000000039B8: DBFC5B20 E00000D0
	ds_load_b128 v[228:231], v208 offset:25392                 // 0000000039C0: DBFC6330 E40000D0
	s_waitcnt lgkmcnt(2)                                       // 0000000039C8: BF89FC27
	v_wmma_f32_16x16x16_f16 v[65:72], v[129:136], v[216:223], v[65:72]// 0000000039CC: CC404041 1D07B181
	v_wmma_f32_16x16x16_f16 v[73:80], v[145:152], v[216:223], v[73:80]// 0000000039D4: CC404049 1D27B191
	s_waitcnt lgkmcnt(0)                                       // 0000000039DC: BF89FC07
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000039E0: BF870112
	v_wmma_f32_16x16x16_f16 v[65:72], v[137:144], v[224:231], v[65:72]// 0000000039E4: CC404041 1D07C189
	v_wmma_f32_16x16x16_f16 v[73:80], v[153:160], v[224:231], v[73:80]// 0000000039EC: CC404049 1D27C199
	s_and_not1_b32 vcc_lo, exec_lo, s27                        // 0000000039F4: 916A1B7E
	s_cbranch_vccnz 19                                         // 0000000039F8: BFA40013 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x1348>
	ds_load_b128 v[216:219], v208 offset:19456                 // 0000000039FC: DBFC4C00 D80000D0
	ds_load_b128 v[220:223], v208 offset:21520                 // 000000003A04: DBFC5410 DC0000D0
	ds_load_b128 v[224:227], v208 offset:23584                 // 000000003A0C: DBFC5C20 E00000D0
	ds_load_b128 v[228:231], v208 offset:25648                 // 000000003A14: DBFC6430 E40000D0
	s_waitcnt lgkmcnt(2)                                       // 000000003A1C: BF89FC27
	v_wmma_f32_16x16x16_f16 v[49:56], v[129:136], v[216:223], v[49:56]// 000000003A20: CC404031 1CC7B181
	v_wmma_f32_16x16x16_f16 v[57:64], v[145:152], v[216:223], v[57:64]// 000000003A28: CC404039 1CE7B191
	s_waitcnt lgkmcnt(0)                                       // 000000003A30: BF89FC07
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 000000003A34: BF870112
	v_wmma_f32_16x16x16_f16 v[49:56], v[137:144], v[224:231], v[49:56]// 000000003A38: CC404031 1CC7C189
	v_wmma_f32_16x16x16_f16 v[57:64], v[153:160], v[224:231], v[57:64]// 000000003A40: CC404039 1CE7C199
	s_and_not1_b32 vcc_lo, exec_lo, s28                        // 000000003A48: 916A1C7E
	s_cbranch_vccnz 19                                         // 000000003A4C: BFA40013 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x139c>
	ds_load_b128 v[216:219], v208 offset:19712                 // 000000003A50: DBFC4D00 D80000D0
	ds_load_b128 v[220:223], v208 offset:21776                 // 000000003A58: DBFC5510 DC0000D0
	ds_load_b128 v[224:227], v208 offset:23840                 // 000000003A60: DBFC5D20 E00000D0
	ds_load_b128 v[228:231], v208 offset:25904                 // 000000003A68: DBFC6530 E40000D0
	s_waitcnt lgkmcnt(2)                                       // 000000003A70: BF89FC27
	v_wmma_f32_16x16x16_f16 v[33:40], v[129:136], v[216:223], v[33:40]// 000000003A74: CC404021 1C87B181
	v_wmma_f32_16x16x16_f16 v[41:48], v[145:152], v[216:223], v[41:48]// 000000003A7C: CC404029 1CA7B191
	s_waitcnt lgkmcnt(0)                                       // 000000003A84: BF89FC07
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 000000003A88: BF870112
	v_wmma_f32_16x16x16_f16 v[33:40], v[137:144], v[224:231], v[33:40]// 000000003A8C: CC404021 1C87C189
	v_wmma_f32_16x16x16_f16 v[41:48], v[153:160], v[224:231], v[41:48]// 000000003A94: CC404029 1CA7C199
	s_and_not1_b32 vcc_lo, exec_lo, s29                        // 000000003A9C: 916A1D7E
	s_cbranch_vccnz 19                                         // 000000003AA0: BFA40013 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x13f0>
	ds_load_b128 v[216:219], v208 offset:19968                 // 000000003AA4: DBFC4E00 D80000D0
	ds_load_b128 v[220:223], v208 offset:22032                 // 000000003AAC: DBFC5610 DC0000D0
	ds_load_b128 v[224:227], v208 offset:24096                 // 000000003AB4: DBFC5E20 E00000D0
	ds_load_b128 v[228:231], v208 offset:26160                 // 000000003ABC: DBFC6630 E40000D0
	s_waitcnt lgkmcnt(2)                                       // 000000003AC4: BF89FC27
	v_wmma_f32_16x16x16_f16 v[17:24], v[129:136], v[216:223], v[17:24]// 000000003AC8: CC404011 1C47B181
	v_wmma_f32_16x16x16_f16 v[25:32], v[145:152], v[216:223], v[25:32]// 000000003AD0: CC404019 1C67B191
	s_waitcnt lgkmcnt(0)                                       // 000000003AD8: BF89FC07
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 000000003ADC: BF870112
	v_wmma_f32_16x16x16_f16 v[17:24], v[137:144], v[224:231], v[17:24]// 000000003AE0: CC404011 1C47C189
	v_wmma_f32_16x16x16_f16 v[25:32], v[153:160], v[224:231], v[25:32]// 000000003AE8: CC404019 1C67C199
	s_and_not1_b32 vcc_lo, exec_lo, s31                        // 000000003AF0: 916A1F7E
	s_cbranch_vccnz 19                                         // 000000003AF4: BFA40013 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x1444>
	ds_load_b128 v[216:219], v208 offset:20224                 // 000000003AF8: DBFC4F00 D80000D0
	ds_load_b128 v[220:223], v208 offset:22288                 // 000000003B00: DBFC5710 DC0000D0
	ds_load_b128 v[224:227], v208 offset:24352                 // 000000003B08: DBFC5F20 E00000D0
	ds_load_b128 v[228:231], v208 offset:26416                 // 000000003B10: DBFC6730 E40000D0
	s_waitcnt lgkmcnt(2)                                       // 000000003B18: BF89FC27
	v_wmma_f32_16x16x16_f16 v[1:8], v[129:136], v[216:223], v[1:8]// 000000003B1C: CC404001 1C07B181
	v_wmma_f32_16x16x16_f16 v[9:16], v[145:152], v[216:223], v[9:16]// 000000003B24: CC404009 1C27B191
	s_waitcnt lgkmcnt(0)                                       // 000000003B2C: BF89FC07
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 000000003B30: BF870112
	v_wmma_f32_16x16x16_f16 v[1:8], v[137:144], v[224:231], v[1:8]// 000000003B34: CC404001 1C07C189
	v_wmma_f32_16x16x16_f16 v[9:16], v[153:160], v[224:231], v[9:16]// 000000003B3C: CC404009 1C27C199
	ds_load_b128 v[129:132], v209                              // 000000003B44: DBFC0000 810000D1
	ds_load_b128 v[140:143], v210                              // 000000003B4C: DBFC0000 8C0000D2
	ds_load_2addr_stride64_b32 v[159:160], v198 offset0:68 offset1:70// 000000003B54: D8E04644 9F0000C6
	ds_load_b128 v[147:150], v209 offset:8192                  // 000000003B5C: DBFC2000 930000D1
	ds_load_b128 v[155:158], v210 offset:8192                  // 000000003B64: DBFC2000 9B0000D2
	s_waitcnt lgkmcnt(4)                                       // 000000003B6C: BF89FC47
	v_and_b32_e32 v134, 0x3030303, v130                        // 000000003B70: 370D04FF 03030303
	v_and_b32_e32 v135, 0x3030303, v131                        // 000000003B78: 370F06FF 03030303
	v_and_b32_e32 v136, 0x3030303, v132                        // 000000003B80: 371108FF 03030303
	v_and_b32_e32 v133, 0x3030303, v129                        // 000000003B88: 370B02FF 03030303
	s_waitcnt lgkmcnt(3)                                       // 000000003B90: BF89FC37
	v_and_b32_e32 v137, 0x3030303, v140                        // 000000003B94: 371318FF 03030303
	v_and_b32_e32 v138, 0x3030303, v141                        // 000000003B9C: 37151AFF 03030303
	v_perm_b32 v134, 0x406000, 0x406000, v134                  // 000000003BA4: D6440086 0619FEFF 00406000
	v_perm_b32 v135, 0x406000, 0x406000, v135                  // 000000003BB0: D6440087 061DFEFF 00406000
	v_perm_b32 v136, 0x406000, 0x406000, v136                  // 000000003BBC: D6440088 0621FEFF 00406000
	v_perm_b32 v133, 0x406000, 0x406000, v133                  // 000000003BC8: D6440085 0615FEFF 00406000
	v_perm_b32 v137, 0x406000, 0x406000, v137                  // 000000003BD4: D6440089 0625FEFF 00406000
	v_perm_b32 v144, 0x406000, 0x406000, v138                  // 000000003BE0: D6440090 0629FEFF 00406000
	v_perm_b32 v145, v134, v130, 0x1050004                     // 000000003BEC: D6440091 03FF0586 01050004
	v_perm_b32 v134, v134, v130, 0x3070206                     // 000000003BF8: D6440086 03FF0586 03070206
	v_perm_b32 v146, v135, v131, 0x1050004                     // 000000003C04: D6440092 03FF0787 01050004
	v_perm_b32 v135, v135, v131, 0x3070206                     // 000000003C10: D6440087 03FF0787 03070206
	v_perm_b32 v151, v136, v132, 0x1050004                     // 000000003C1C: D6440097 03FF0988 01050004
	v_and_b32_e32 v139, 0x3030303, v142                        // 000000003C28: 37171CFF 03030303
	v_perm_b32 v138, v133, v129, 0x1050004                     // 000000003C30: D644008A 03FF0385 01050004
	v_perm_b32 v133, v133, v129, 0x3070206                     // 000000003C3C: D6440085 03FF0385 03070206
	v_perm_b32 v136, v136, v132, 0x3070206                     // 000000003C48: D6440088 03FF0988 03070206
	v_perm_b32 v152, v137, v140, 0x1050004                     // 000000003C54: D6440098 03FF1989 01050004
	v_perm_b32 v140, v137, v140, 0x3070206                     // 000000003C60: D644008C 03FF1989 03070206
	s_waitcnt lgkmcnt(2)                                       // 000000003C6C: BF89FC27
	v_pk_fma_f16 v131, v145, v159, v159 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003C70: CC0E6083 0E7F3F91
	v_pk_fma_f16 v132, v134, v159, v159 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003C78: CC0E6084 0E7F3F86
	v_pk_fma_f16 v134, v135, v159, v159 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003C80: CC0E6086 0E7F3F87
	v_pk_fma_f16 v135, v151, v159, v159 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003C88: CC0E6087 0E7F3F97
	v_perm_b32 v145, v144, v141, 0x1050004                     // 000000003C90: D6440091 03FF1B90 01050004
	v_and_b32_e32 v151, 0x3030303, v143                        // 000000003C9C: 372F1EFF 03030303
	v_pk_fma_f16 v129, v138, v159, v159 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003CA4: CC0E6081 0E7F3F8A
	v_pk_fma_f16 v130, v133, v159, v159 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003CAC: CC0E6082 0E7F3F85
	v_pk_fma_f16 v133, v146, v159, v159 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003CB4: CC0E6085 0E7F3F92
	v_perm_b32 v146, 0x406000, 0x406000, v139                  // 000000003CBC: D6440092 062DFEFF 00406000
	v_pk_fma_f16 v138, v140, v159, v159 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003CC8: CC0E608A 0E7F3F8C
	v_perm_b32 v140, v144, v141, 0x3070206                     // 000000003CD0: D644008C 03FF1B90 03070206
	v_pk_fma_f16 v139, v145, v159, v159 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003CDC: CC0E608B 0E7F3F91
	v_perm_b32 v144, 0x406000, 0x406000, v151                  // 000000003CE4: D6440090 065DFEFF 00406000
	s_waitcnt lgkmcnt(1)                                       // 000000003CF0: BF89FC17
	v_and_b32_e32 v145, 0x3030303, v147                        // 000000003CF4: 372326FF 03030303
	v_and_b32_e32 v151, 0x3030303, v148                        // 000000003CFC: 372F28FF 03030303
	v_perm_b32 v141, v146, v142, 0x1050004                     // 000000003D04: D644008D 03FF1D92 01050004
	v_perm_b32 v142, v146, v142, 0x3070206                     // 000000003D10: D644008E 03FF1D92 03070206
	v_perm_b32 v146, v144, v143, 0x1050004                     // 000000003D1C: D6440092 03FF1F90 01050004
	v_perm_b32 v145, 0x406000, 0x406000, v145                  // 000000003D28: D6440091 0645FEFF 00406000
	v_perm_b32 v151, 0x406000, 0x406000, v151                  // 000000003D34: D6440097 065DFEFF 00406000
	v_pk_fma_f16 v137, v152, v159, v159 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003D40: CC0E6089 0E7F3F98
	v_perm_b32 v144, v144, v143, 0x3070206                     // 000000003D48: D6440090 03FF1F90 03070206
	v_pk_fma_f16 v143, v146, v159, v159 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003D54: CC0E608F 0E7F3F92
	v_perm_b32 v146, v145, v147, 0x1050004                     // 000000003D5C: D6440092 03FF2791 01050004
	v_and_b32_e32 v152, 0x3030303, v149                        // 000000003D68: 37312AFF 03030303
	v_perm_b32 v147, v145, v147, 0x3070206                     // 000000003D70: D6440093 03FF2791 03070206
	v_perm_b32 v153, v151, v148, 0x1050004                     // 000000003D7C: D6440099 03FF2997 01050004
	v_and_b32_e32 v154, 0x3030303, v150                        // 000000003D88: 37352CFF 03030303
	v_pk_fma_f16 v145, v146, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003D90: CC0E6091 0E834192
	v_perm_b32 v152, 0x406000, 0x406000, v152                  // 000000003D98: D6440098 0661FEFF 00406000
	v_pk_fma_f16 v146, v147, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003DA4: CC0E6092 0E834193
	v_pk_fma_f16 v147, v153, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003DAC: CC0E6093 0E834199
	v_perm_b32 v153, 0x406000, 0x406000, v154                  // 000000003DB4: D6440099 0669FEFF 00406000
	s_waitcnt lgkmcnt(0)                                       // 000000003DC0: BF89FC07
	v_and_b32_e32 v154, 0x3030303, v155                        // 000000003DC4: 373536FF 03030303
	v_perm_b32 v148, v151, v148, 0x3070206                     // 000000003DCC: D6440094 03FF2997 03070206
	v_perm_b32 v151, v152, v149, 0x1050004                     // 000000003DD8: D6440097 03FF2B98 01050004
	v_pk_fma_f16 v136, v136, v159, v159 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003DE4: CC0E6088 0E7F3F88
	v_pk_fma_f16 v140, v140, v159, v159 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003DEC: CC0E608C 0E7F3F8C
	v_perm_b32 v154, 0x406000, 0x406000, v154                  // 000000003DF4: D644009A 0669FEFF 00406000
	v_pk_fma_f16 v141, v141, v159, v159 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003E00: CC0E608D 0E7F3F8D
	v_pk_fma_f16 v142, v142, v159, v159 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003E08: CC0E608E 0E7F3F8E
	v_pk_fma_f16 v144, v144, v159, v159 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003E10: CC0E6090 0E7F3F90
	v_perm_b32 v152, v152, v149, 0x3070206                     // 000000003E18: D6440098 03FF2B98 03070206
	v_pk_fma_f16 v149, v151, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003E24: CC0E6095 0E834197
	v_perm_b32 v151, v153, v150, 0x1050004                     // 000000003E2C: D6440097 03FF2D99 01050004
	v_perm_b32 v153, v153, v150, 0x3070206                     // 000000003E38: D6440099 03FF2D99 03070206
	v_and_b32_e32 v159, 0x3030303, v156                        // 000000003E44: 373F38FF 03030303
	v_perm_b32 v216, v154, v155, 0x1050004                     // 000000003E4C: D64400D8 03FF379A 01050004
	v_pk_fma_f16 v150, v152, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003E58: CC0E6096 0E834198
	v_perm_b32 v154, v154, v155, 0x3070206                     // 000000003E60: D644009A 03FF379A 03070206
	v_pk_fma_f16 v152, v153, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003E6C: CC0E6098 0E834199
	v_perm_b32 v159, 0x406000, 0x406000, v159                  // 000000003E74: D644009F 067DFEFF 00406000
	v_and_b32_e32 v155, 0x3030303, v157                        // 000000003E80: 37373AFF 03030303
	v_pk_fma_f16 v153, v216, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003E88: CC0E6099 0E8341D8
	v_and_b32_e32 v216, 0x3030303, v158                        // 000000003E90: 37B13CFF 03030303
	v_pk_fma_f16 v148, v148, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003E98: CC0E6094 0E834194
	v_perm_b32 v217, v159, v156, 0x1050004                     // 000000003EA0: D64400D9 03FF399F 01050004
	v_perm_b32 v156, v159, v156, 0x3070206                     // 000000003EAC: D644009C 03FF399F 03070206
	v_perm_b32 v159, 0x406000, 0x406000, v155                  // 000000003EB8: D644009F 066DFEFF 00406000
	v_perm_b32 v216, 0x406000, 0x406000, v216                  // 000000003EC4: D64400D8 0761FEFF 00406000
	v_pk_fma_f16 v151, v151, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003ED0: CC0E6097 0E834197
	v_pk_fma_f16 v155, v217, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003ED8: CC0E609B 0E8341D9
	v_pk_fma_f16 v154, v154, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003EE0: CC0E609A 0E83419A
	v_perm_b32 v217, v159, v157, 0x1050004                     // 000000003EE8: D64400D9 03FF3B9F 01050004
	v_perm_b32 v159, v159, v157, 0x3070206                     // 000000003EF4: D644009F 03FF3B9F 03070206
	v_perm_b32 v218, v216, v158, 0x1050004                     // 000000003F00: D64400DA 03FF3DD8 01050004
	v_perm_b32 v216, v216, v158, 0x3070206                     // 000000003F0C: D64400D8 03FF3DD8 03070206
	v_pk_fma_f16 v156, v156, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003F18: CC0E609C 0E83419C
	v_pk_fma_f16 v157, v217, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003F20: CC0E609D 0E8341D9
	v_pk_fma_f16 v158, v159, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003F28: CC0E609E 0E83419F
	v_pk_fma_f16 v159, v218, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003F30: CC0E609F 0E8341DA
	v_pk_fma_f16 v160, v216, v160, v160 op_sel:[0,0,1] op_sel_hi:[1,0,1]// 000000003F38: CC0E60A0 0E8341D8
	s_and_not1_b32 vcc_lo, exec_lo, s23                        // 000000003F40: 916A177E
	s_cbranch_vccnz 19                                         // 000000003F44: BFA40013 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x1894>
	ds_load_b128 v[216:219], v208 offset:26688                 // 000000003F48: DBFC6840 D80000D0
	ds_load_b128 v[220:223], v208 offset:28752                 // 000000003F50: DBFC7050 DC0000D0
	ds_load_b128 v[224:227], v208 offset:30816                 // 000000003F58: DBFC7860 E00000D0
	ds_load_b128 v[228:231], v208 offset:32880                 // 000000003F60: DBFC8070 E40000D0
	s_waitcnt lgkmcnt(2)                                       // 000000003F68: BF89FC27
	v_wmma_f32_16x16x16_f16 v[113:120], v[129:136], v[216:223], v[113:120]// 000000003F6C: CC404071 1DC7B181
	v_wmma_f32_16x16x16_f16 v[121:128], v[145:152], v[216:223], v[121:128]// 000000003F74: CC404079 1DE7B191
	s_waitcnt lgkmcnt(0)                                       // 000000003F7C: BF89FC07
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 000000003F80: BF870112
	v_wmma_f32_16x16x16_f16 v[113:120], v[137:144], v[224:231], v[113:120]// 000000003F84: CC404071 1DC7C189
	v_wmma_f32_16x16x16_f16 v[121:128], v[153:160], v[224:231], v[121:128]// 000000003F8C: CC404079 1DE7C199
	s_and_not1_b32 vcc_lo, exec_lo, s24                        // 000000003F94: 916A187E
	s_cbranch_vccnz 19                                         // 000000003F98: BFA40013 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x18e8>
	ds_load_b128 v[216:219], v208 offset:26944                 // 000000003F9C: DBFC6940 D80000D0
	ds_load_b128 v[220:223], v208 offset:29008                 // 000000003FA4: DBFC7150 DC0000D0
	ds_load_b128 v[224:227], v208 offset:31072                 // 000000003FAC: DBFC7960 E00000D0
	ds_load_b128 v[228:231], v208 offset:33136                 // 000000003FB4: DBFC8170 E40000D0
	s_waitcnt lgkmcnt(2)                                       // 000000003FBC: BF89FC27
	v_wmma_f32_16x16x16_f16 v[97:104], v[129:136], v[216:223], v[97:104]// 000000003FC0: CC404061 1D87B181
	v_wmma_f32_16x16x16_f16 v[105:112], v[145:152], v[216:223], v[105:112]// 000000003FC8: CC404069 1DA7B191
	s_waitcnt lgkmcnt(0)                                       // 000000003FD0: BF89FC07
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 000000003FD4: BF870112
	v_wmma_f32_16x16x16_f16 v[97:104], v[137:144], v[224:231], v[97:104]// 000000003FD8: CC404061 1D87C189
	v_wmma_f32_16x16x16_f16 v[105:112], v[153:160], v[224:231], v[105:112]// 000000003FE0: CC404069 1DA7C199
	s_and_not1_b32 vcc_lo, exec_lo, s25                        // 000000003FE8: 916A197E
	s_cbranch_vccnz 19                                         // 000000003FEC: BFA40013 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x193c>
	ds_load_b128 v[216:219], v208 offset:27200                 // 000000003FF0: DBFC6A40 D80000D0
	ds_load_b128 v[220:223], v208 offset:29264                 // 000000003FF8: DBFC7250 DC0000D0
	ds_load_b128 v[224:227], v208 offset:31328                 // 000000004000: DBFC7A60 E00000D0
	ds_load_b128 v[228:231], v208 offset:33392                 // 000000004008: DBFC8270 E40000D0
	s_waitcnt lgkmcnt(2)                                       // 000000004010: BF89FC27
	v_wmma_f32_16x16x16_f16 v[81:88], v[129:136], v[216:223], v[81:88]// 000000004014: CC404051 1D47B181
	v_wmma_f32_16x16x16_f16 v[89:96], v[145:152], v[216:223], v[89:96]// 00000000401C: CC404059 1D67B191
	s_waitcnt lgkmcnt(0)                                       // 000000004024: BF89FC07
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 000000004028: BF870112
	v_wmma_f32_16x16x16_f16 v[81:88], v[137:144], v[224:231], v[81:88]// 00000000402C: CC404051 1D47C189
	v_wmma_f32_16x16x16_f16 v[89:96], v[153:160], v[224:231], v[89:96]// 000000004034: CC404059 1D67C199
	s_and_not1_b32 vcc_lo, exec_lo, s26                        // 00000000403C: 916A1A7E
	s_cbranch_vccnz 19                                         // 000000004040: BFA40013 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x1990>
	ds_load_b128 v[216:219], v208 offset:27456                 // 000000004044: DBFC6B40 D80000D0
	ds_load_b128 v[220:223], v208 offset:29520                 // 00000000404C: DBFC7350 DC0000D0
	ds_load_b128 v[224:227], v208 offset:31584                 // 000000004054: DBFC7B60 E00000D0
	ds_load_b128 v[228:231], v208 offset:33648                 // 00000000405C: DBFC8370 E40000D0
	s_waitcnt lgkmcnt(2)                                       // 000000004064: BF89FC27
	v_wmma_f32_16x16x16_f16 v[65:72], v[129:136], v[216:223], v[65:72]// 000000004068: CC404041 1D07B181
	v_wmma_f32_16x16x16_f16 v[73:80], v[145:152], v[216:223], v[73:80]// 000000004070: CC404049 1D27B191
	s_waitcnt lgkmcnt(0)                                       // 000000004078: BF89FC07
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 00000000407C: BF870112
	v_wmma_f32_16x16x16_f16 v[65:72], v[137:144], v[224:231], v[65:72]// 000000004080: CC404041 1D07C189
	v_wmma_f32_16x16x16_f16 v[73:80], v[153:160], v[224:231], v[73:80]// 000000004088: CC404049 1D27C199
	s_and_not1_b32 vcc_lo, exec_lo, s27                        // 000000004090: 916A1B7E
	s_cbranch_vccnz 19                                         // 000000004094: BFA40013 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x19e4>
	ds_load_b128 v[216:219], v208 offset:27712                 // 000000004098: DBFC6C40 D80000D0
	ds_load_b128 v[220:223], v208 offset:29776                 // 0000000040A0: DBFC7450 DC0000D0
	ds_load_b128 v[224:227], v208 offset:31840                 // 0000000040A8: DBFC7C60 E00000D0
	ds_load_b128 v[228:231], v208 offset:33904                 // 0000000040B0: DBFC8470 E40000D0
	s_waitcnt lgkmcnt(2)                                       // 0000000040B8: BF89FC27
	v_wmma_f32_16x16x16_f16 v[49:56], v[129:136], v[216:223], v[49:56]// 0000000040BC: CC404031 1CC7B181
	v_wmma_f32_16x16x16_f16 v[57:64], v[145:152], v[216:223], v[57:64]// 0000000040C4: CC404039 1CE7B191
	s_waitcnt lgkmcnt(0)                                       // 0000000040CC: BF89FC07
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000040D0: BF870112
	v_wmma_f32_16x16x16_f16 v[49:56], v[137:144], v[224:231], v[49:56]// 0000000040D4: CC404031 1CC7C189
	v_wmma_f32_16x16x16_f16 v[57:64], v[153:160], v[224:231], v[57:64]// 0000000040DC: CC404039 1CE7C199
	s_and_not1_b32 vcc_lo, exec_lo, s28                        // 0000000040E4: 916A1C7E
	s_cbranch_vccnz 19                                         // 0000000040E8: BFA40013 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x1a38>
	ds_load_b128 v[216:219], v208 offset:27968                 // 0000000040EC: DBFC6D40 D80000D0
	ds_load_b128 v[220:223], v208 offset:30032                 // 0000000040F4: DBFC7550 DC0000D0
	ds_load_b128 v[224:227], v208 offset:32096                 // 0000000040FC: DBFC7D60 E00000D0
	ds_load_b128 v[228:231], v208 offset:34160                 // 000000004104: DBFC8570 E40000D0
	s_waitcnt lgkmcnt(2)                                       // 00000000410C: BF89FC27
	v_wmma_f32_16x16x16_f16 v[33:40], v[129:136], v[216:223], v[33:40]// 000000004110: CC404021 1C87B181
	v_wmma_f32_16x16x16_f16 v[41:48], v[145:152], v[216:223], v[41:48]// 000000004118: CC404029 1CA7B191
	s_waitcnt lgkmcnt(0)                                       // 000000004120: BF89FC07
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 000000004124: BF870112
	v_wmma_f32_16x16x16_f16 v[33:40], v[137:144], v[224:231], v[33:40]// 000000004128: CC404021 1C87C189
	v_wmma_f32_16x16x16_f16 v[41:48], v[153:160], v[224:231], v[41:48]// 000000004130: CC404029 1CA7C199
	s_and_not1_b32 vcc_lo, exec_lo, s29                        // 000000004138: 916A1D7E
	s_cbranch_vccnz 19                                         // 00000000413C: BFA40013 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x1a8c>
	ds_load_b128 v[216:219], v208 offset:28224                 // 000000004140: DBFC6E40 D80000D0
	ds_load_b128 v[220:223], v208 offset:30288                 // 000000004148: DBFC7650 DC0000D0
	ds_load_b128 v[224:227], v208 offset:32352                 // 000000004150: DBFC7E60 E00000D0
	ds_load_b128 v[228:231], v208 offset:34416                 // 000000004158: DBFC8670 E40000D0
	s_waitcnt lgkmcnt(2)                                       // 000000004160: BF89FC27
	v_wmma_f32_16x16x16_f16 v[17:24], v[129:136], v[216:223], v[17:24]// 000000004164: CC404011 1C47B181
	v_wmma_f32_16x16x16_f16 v[25:32], v[145:152], v[216:223], v[25:32]// 00000000416C: CC404019 1C67B191
	s_waitcnt lgkmcnt(0)                                       // 000000004174: BF89FC07
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 000000004178: BF870112
	v_wmma_f32_16x16x16_f16 v[17:24], v[137:144], v[224:231], v[17:24]// 00000000417C: CC404011 1C47C189
	v_wmma_f32_16x16x16_f16 v[25:32], v[153:160], v[224:231], v[25:32]// 000000004184: CC404019 1C67C199
	s_and_not1_b32 vcc_lo, exec_lo, s31                        // 00000000418C: 916A1F7E
	s_cbranch_vccnz 64356                                      // 000000004190: BFA4FB64 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x824>
	ds_load_b128 v[216:219], v208 offset:28480                 // 000000004194: DBFC6F40 D80000D0
	ds_load_b128 v[220:223], v208 offset:30544                 // 00000000419C: DBFC7750 DC0000D0
	ds_load_b128 v[224:227], v208 offset:32608                 // 0000000041A4: DBFC7F60 E00000D0
	ds_load_b128 v[228:231], v208 offset:34672                 // 0000000041AC: DBFC8770 E40000D0
	s_waitcnt lgkmcnt(2)                                       // 0000000041B4: BF89FC27
	v_wmma_f32_16x16x16_f16 v[1:8], v[129:136], v[216:223], v[1:8]// 0000000041B8: CC404001 1C07B181
	v_wmma_f32_16x16x16_f16 v[9:16], v[145:152], v[216:223], v[9:16]// 0000000041C0: CC404009 1C27B191
	s_waitcnt lgkmcnt(0)                                       // 0000000041C8: BF89FC07
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000041CC: BF870112
	v_wmma_f32_16x16x16_f16 v[1:8], v[137:144], v[224:231], v[1:8]// 0000000041D0: CC404001 1C07C189
	v_wmma_f32_16x16x16_f16 v[9:16], v[153:160], v[224:231], v[9:16]// 0000000041D8: CC404009 1C27C199
	s_branch 64336                                             // 0000000041E0: BFA0FB50 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x824>
	ds_store_b128 v211, v[165:168] offset:18432                // 0000000041E4: DB7C4800 0000A5D3
	s_or_b32 exec_lo, exec_lo, s18                             // 0000000041EC: 8C7E127E
	s_and_saveexec_b32 s18, s5                                 // 0000000041F0: BE922005
	s_cbranch_execz 64571                                      // 0000000041F4: BFA5FC3B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0xbe4>
	ds_store_b128 v212, v[161:164] offset:18432                // 0000000041F8: DB7C4800 0000A1D4
	s_or_b32 exec_lo, exec_lo, s18                             // 000000004200: 8C7E127E
	s_and_saveexec_b32 s18, s6                                 // 000000004204: BE922006
	s_cbranch_execz 64569                                      // 000000004208: BFA5FC39 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0xbf0>
	ds_store_b128 v213, v[173:176] offset:18432                // 00000000420C: DB7C4800 0000ADD5
	s_or_b32 exec_lo, exec_lo, s18                             // 000000004214: 8C7E127E
	s_and_saveexec_b32 s18, s7                                 // 000000004218: BE922007
	s_cbranch_execnz 64566                                     // 00000000421C: BFA6FC36 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0xbf8>
	s_branch 64567                                             // 000000004220: BFA0FC37 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0xc00>
	v_dual_mul_f32 v129, 0xbfb8aa3b, v113 :: v_dual_lshlrev_b32 v134, 3, v0// 000000004224: C8E2E2FF 81860083 BFB8AA3B
	v_mul_f32_e32 v133, 0xbfb8aa3b, v114                       // 000000004230: 110AE4FF BFB8AA3B
	v_mul_u32_u24_e32 v131, 0x48, v197                         // 000000004238: 17078AFF 00000048
	v_lshrrev_b32_e32 v132, 2, v0                              // 000000004240: 33080082
	s_delay_alu instid0(VALU_DEP_4)                            // 000000004244: BF870004
	v_exp_f32_e32 v130, v129                                   // 000000004248: 7F044B81
	v_dual_mul_f32 v114, v114, v122 :: v_dual_lshlrev_b32 v129, 1, v0// 00000000424C: C8E2F572 72800081
	v_dual_mul_f32 v113, v113, v121 :: v_dual_mul_f32 v122, 0xbfb8aa3b, v115// 000000004254: C8C6F371 717AE6FF BFB8AA3B
	v_exp_f32_e32 v121, v133                                   // 000000004260: 7EF24B85
	v_dual_mul_f32 v115, v115, v123 :: v_dual_mul_f32 v124, v116, v124// 000000004264: C8C6F773 737CF974
	v_mul_f32_e32 v123, 0xbfb8aa3b, v116                       // 00000000426C: 10F6E8FF BFB8AA3B
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(TRANS32_DEP_3)// 000000004274: BF870393
	v_exp_f32_e32 v116, v122                                   // 000000004278: 7EE84B7A
	v_add_f32_e32 v130, 1.0, v130                              // 00000000427C: 070504F2
	s_lshl_b64 s[0:1], s[12:13], 2                             // 000000004280: 8480820C
	v_lshrrev_b32_e32 v0, 6, v0                                // 000000004284: 32000086
	s_add_u32 s0, s14, s0                                      // 000000004288: 8000000E
	v_rcp_f32_e32 v122, v130                                   // 00000000428C: 7EF45582
	v_add_f32_e32 v121, 1.0, v121                              // 000000004290: 06F2F2F2
	v_mul_f32_e32 v130, 0xbfb8aa3b, v117                       // 000000004294: 1104EAFF BFB8AA3B
	v_mul_f32_e32 v117, v117, v125                             // 00000000429C: 10EAFB75
	v_mad_u32_u24 v125, 0x480, v196, v131                      // 0000000042A0: D60B007D 060F88FF 00000480
	v_add_f32_e32 v131, 1.0, v116                              // 0000000042AC: 0706E8F2
	v_exp_f32_e32 v123, v123                                   // 0000000042B0: 7EF64B7B
	v_exp_f32_e32 v130, v130                                   // 0000000042B4: 7F044B82
	s_addc_u32 s1, s15, s1                                     // 0000000042B8: 8201010F
	v_and_or_b32 v116, v132, 4, v125                           // 0000000042BC: D6570074 05F50984
	v_mul_f32_e32 v113, v113, v122                             // 0000000042C4: 10E2F571
	v_mul_f32_e32 v122, 0xbfb8aa3b, v118                       // 0000000042C8: 10F4ECFF BFB8AA3B
	v_rcp_f32_e32 v121, v121                                   // 0000000042D0: 7EF25579
	ds_store_b32 v116, v113                                    // 0000000042D4: D8340000 00007174
	v_mul_f32_e32 v118, v118, v126                             // 0000000042DC: 10ECFD76
	v_mul_f32_e32 v113, v114, v121                             // 0000000042E0: 10E2F372
	v_exp_f32_e32 v114, v122                                   // 0000000042E4: 7EE44B7A
	v_add_f32_e32 v121, 1.0, v130                              // 0000000042E8: 06F304F2
	ds_store_b32 v116, v113 offset:8                           // 0000000042EC: D8340008 00007174
	v_rcp_f32_e32 v121, v121                                   // 0000000042F4: 7EF25579
	v_add_f32_e32 v114, 1.0, v114                              // 0000000042F8: 06E4E4F2
	v_rcp_f32_e32 v125, v131                                   // 0000000042FC: 7EFA5583
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 000000004300: BF8700A1
	v_rcp_f32_e32 v114, v114                                   // 000000004304: 7EE45572
	v_add_f32_e32 v123, 1.0, v123                              // 000000004308: 06F6F6F2
	v_rcp_f32_e32 v122, v123                                   // 00000000430C: 7EF4557B
	s_delay_alu instid0(TRANS32_DEP_3)                         // 000000004310: BF870007
	v_mul_f32_e32 v113, v115, v125                             // 000000004314: 10E2FB73
	ds_store_b32 v116, v113 offset:16                          // 000000004318: D8340010 00007174
	v_bfe_u32 v123, v129, 4, 3                                 // 000000004320: D610007B 020D0981
	v_mul_f32_e32 v113, v124, v122                             // 000000004328: 10E2F57C
	ds_store_b32 v116, v113 offset:24                          // 00000000432C: D8340018 00007174
	v_mul_f32_e32 v113, v117, v121                             // 000000004334: 10E2F375
	v_and_b32_e32 v121, 0x7e, v129                             // 000000004338: 36F302FF 0000007E
	v_dual_mul_f32 v115, 0xbfb8aa3b, v119 :: v_dual_mul_f32 v122, 0xbfb8aa3b, v120// 000000004340: C8C6EEFF 737AF0FF BFB8AA3B
	ds_store_b32 v116, v113 offset:32                          // 00000000434C: D8340020 00007174
	v_exp_f32_e32 v115, v115                                   // 000000004354: 7EE64B73
	v_exp_f32_e32 v117, v122                                   // 000000004358: 7EEA4B7A
	v_mul_f32_e32 v114, v118, v114                             // 00000000435C: 10E4E576
	ds_store_b32 v116, v114 offset:40                          // 000000004360: D8340028 00007274
	v_mul_f32_e32 v118, v119, v127                             // 000000004368: 10ECFF77
	v_mul_u32_u24_e32 v123, 0x480, v123                        // 00000000436C: 16F6F6FF 00000480
	v_dual_add_f32 v122, 1.0, v115 :: v_dual_add_f32 v117, 1.0, v117// 000000004374: C908E6F2 7A74EAF2
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 00000000437C: BF870112
	v_and_or_b32 v115, v134, 56, v123                          // 000000004380: D6570073 05ED7186
	v_rcp_f32_e32 v113, v122                                   // 000000004388: 7EE2557A
	s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)// 00000000438C: BF870322
	v_rcp_f32_e32 v114, v117                                   // 000000004390: 7EE45575
	v_mul_f32_e32 v117, v120, v128                             // 000000004394: 10EB0178
	v_mul_f32_e32 v113, v118, v113                             // 000000004398: 10E2E376
	v_lshlrev_b32_e32 v118, 2, v121                            // 00000000439C: 30ECF282
	ds_store_b32 v116, v113 offset:48                          // 0000000043A0: D8340030 00007174
	v_mul_f32_e32 v119, v117, v114                             // 0000000043A8: 10EEE575
	v_add_co_u32 v113, s0, s0, v118                            // 0000000043AC: D7000071 0002EC00
	v_or_b32_e32 v117, s22, v0                                 // 0000000043B4: 38EA0016
	v_add_co_ci_u32_e64 v114, null, s1, 0, s0                  // 0000000043B8: D5207C72 00010001
	s_mov_b32 s0, exec_lo                                      // 0000000043C0: BE80007E
	ds_store_b32 v116, v119 offset:56                          // 0000000043C4: D8340038 00007774
	s_waitcnt lgkmcnt(0)                                       // 0000000043CC: BF89FC07
	s_barrier                                                  // 0000000043D0: BFBD0000
	buffer_gl0_inv                                             // 0000000043D4: E0AC0000 00000000
	v_cmpx_gt_i32_e64 s9, v117                                 // 0000000043DC: D4C4007E 0002EA09
	s_cbranch_execz 27                                         // 0000000043E4: BFA5001B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x1d54>
	v_add_nc_u32_e32 v117, s8, v117                            // 0000000043E8: 4AEAEA08
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000043EC: BF870091
	v_ashrrev_i32_e32 v118, 31, v117                           // 0000000043F0: 34ECEA9F
	v_lshlrev_b64 v[117:118], 2, v[117:118]                    // 0000000043F4: D73C0075 0002EA82
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000043FC: BF870091
	v_add_co_u32 v117, vcc_lo, s10, v117                       // 000000004400: D7006A75 0002EA0A
	v_add_co_ci_u32_e64 v118, null, s11, v118, vcc_lo          // 000000004408: D5207C76 01AAEC0B
	global_load_b32 v117, v[117:118], off                      // 000000004410: DC520000 757C0075
	s_waitcnt vmcnt(0)                                         // 000000004418: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v117                          // 00000000441C: 7C82EAC1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 000000004420: 8B7E6A7E
	s_cbranch_execz 11                                         // 000000004424: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x1d54>
	v_mad_u32_u24 v118, 0x48, v0, v115                         // 000000004428: D60B0076 05CE00FF 00000048
	v_mad_u64_u32 v[120:121], null, 0xa00, v117, v[113:114]    // 000000004434: D6FE7C78 05C6EAFF 00000A00
	ds_load_b64 v[118:119], v118                               // 000000004440: D9D80000 76000076
	s_waitcnt lgkmcnt(0)                                       // 000000004448: BF89FC07
	global_store_b64 v[120:121], v[118:119], off               // 00000000444C: DC6E0000 007C7678
	s_or_b32 exec_lo, exec_lo, s0                              // 000000004454: 8C7E007E
	v_or_b32_e32 v117, 0x200, v129                             // 000000004458: 38EB02FF 00000200
	s_mov_b32 s0, exec_lo                                      // 000000004460: BE80007E
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000004464: BF870091
	v_lshrrev_b32_e32 v119, 7, v117                            // 000000004468: 32EEEA87
	v_or_b32_e32 v117, s22, v119                               // 00000000446C: 38EAEE16
	s_delay_alu instid0(VALU_DEP_1)                            // 000000004470: BF870001
	v_cmpx_gt_i32_e64 s9, v117                                 // 000000004474: D4C4007E 0002EA09
	s_cbranch_execz 27                                         // 00000000447C: BFA5001B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x1dec>
	v_add_nc_u32_e32 v117, s8, v117                            // 000000004480: 4AEAEA08
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000004484: BF870091
	v_ashrrev_i32_e32 v118, 31, v117                           // 000000004488: 34ECEA9F
	v_lshlrev_b64 v[117:118], 2, v[117:118]                    // 00000000448C: D73C0075 0002EA82
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000004494: BF870091
	v_add_co_u32 v117, vcc_lo, s10, v117                       // 000000004498: D7006A75 0002EA0A
	v_add_co_ci_u32_e64 v118, null, s11, v118, vcc_lo          // 0000000044A0: D5207C76 01AAEC0B
	global_load_b32 v117, v[117:118], off                      // 0000000044A8: DC520000 757C0075
	s_waitcnt vmcnt(0)                                         // 0000000044B0: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v117                          // 0000000044B4: 7C82EAC1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 0000000044B8: 8B7E6A7E
	s_cbranch_execz 11                                         // 0000000044BC: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x1dec>
	v_mad_u32_u24 v118, 0x48, v119, v115                       // 0000000044C0: D60B0076 05CEEEFF 00000048
	ds_load_b64 v[120:121], v118                               // 0000000044CC: D9D80000 78000076
	v_mad_u64_u32 v[117:118], null, 0xa00, v117, v[113:114]    // 0000000044D4: D6FE7C75 05C6EAFF 00000A00
	s_waitcnt lgkmcnt(0)                                       // 0000000044E0: BF89FC07
	global_store_b64 v[117:118], v[120:121], off               // 0000000044E4: DC6E0000 007C7875
	s_or_b32 exec_lo, exec_lo, s0                              // 0000000044EC: 8C7E007E
	v_or_b32_e32 v117, 0x400, v129                             // 0000000044F0: 38EB02FF 00000400
	s_mov_b32 s0, exec_lo                                      // 0000000044F8: BE80007E
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000044FC: BF870091
	v_lshrrev_b32_e32 v118, 7, v117                            // 000000004500: 32ECEA87
	v_or_b32_e32 v117, s22, v118                               // 000000004504: 38EAEC16
	s_delay_alu instid0(VALU_DEP_1)                            // 000000004508: BF870001
	v_cmpx_gt_i32_e64 s9, v117                                 // 00000000450C: D4C4007E 0002EA09
	s_cbranch_execz 27                                         // 000000004514: BFA5001B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x1e84>
	v_add_nc_u32_e32 v120, s8, v117                            // 000000004518: 4AF0EA08
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000000451C: BF870091
	v_ashrrev_i32_e32 v121, 31, v120                           // 000000004520: 34F2F09F
	v_lshlrev_b64 v[120:121], 2, v[120:121]                    // 000000004524: D73C0078 0002F082
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000000452C: BF870091
	v_add_co_u32 v120, vcc_lo, s10, v120                       // 000000004530: D7006A78 0002F00A
	v_add_co_ci_u32_e64 v121, null, s11, v121, vcc_lo          // 000000004538: D5207C79 01AAF20B
	global_load_b32 v117, v[120:121], off                      // 000000004540: DC520000 757C0078
	s_waitcnt vmcnt(0)                                         // 000000004548: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v117                          // 00000000454C: 7C82EAC1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 000000004550: 8B7E6A7E
	s_cbranch_execz 11                                         // 000000004554: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x1e84>
	v_mad_u32_u24 v120, 0x48, v118, v115                       // 000000004558: D60B0078 05CEECFF 00000048
	v_mad_u64_u32 v[122:123], null, 0xa00, v117, v[113:114]    // 000000004564: D6FE7C7A 05C6EAFF 00000A00
	ds_load_b64 v[120:121], v120                               // 000000004570: D9D80000 78000078
	s_waitcnt lgkmcnt(0)                                       // 000000004578: BF89FC07
	global_store_b64 v[122:123], v[120:121], off               // 00000000457C: DC6E0000 007C787A
	s_or_b32 exec_lo, exec_lo, s0                              // 000000004584: 8C7E007E
	v_or_b32_e32 v117, 0x600, v129                             // 000000004588: 38EB02FF 00000600
	s_mov_b32 s0, exec_lo                                      // 000000004590: BE80007E
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000004594: BF870091
	v_lshrrev_b32_e32 v117, 7, v117                            // 000000004598: 32EAEA87
	v_or_b32_e32 v120, s22, v117                               // 00000000459C: 38F0EA16
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000045A0: BF870001
	v_cmpx_gt_i32_e64 s9, v120                                 // 0000000045A4: D4C4007E 0002F009
	s_cbranch_execz 27                                         // 0000000045AC: BFA5001B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x1f1c>
	v_add_nc_u32_e32 v120, s8, v120                            // 0000000045B0: 4AF0F008
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000045B4: BF870091
	v_ashrrev_i32_e32 v121, 31, v120                           // 0000000045B8: 34F2F09F
	v_lshlrev_b64 v[120:121], 2, v[120:121]                    // 0000000045BC: D73C0078 0002F082
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000045C4: BF870091
	v_add_co_u32 v120, vcc_lo, s10, v120                       // 0000000045C8: D7006A78 0002F00A
	v_add_co_ci_u32_e64 v121, null, s11, v121, vcc_lo          // 0000000045D0: D5207C79 01AAF20B
	global_load_b32 v120, v[120:121], off                      // 0000000045D8: DC520000 787C0078
	s_waitcnt vmcnt(0)                                         // 0000000045E0: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v120                          // 0000000045E4: 7C82F0C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 0000000045E8: 8B7E6A7E
	s_cbranch_execz 11                                         // 0000000045EC: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x1f1c>
	v_mad_u32_u24 v121, 0x48, v117, v115                       // 0000000045F0: D60B0079 05CEEAFF 00000048
	v_mad_u64_u32 v[123:124], null, 0xa00, v120, v[113:114]    // 0000000045FC: D6FE7C7B 05C6F0FF 00000A00
	ds_load_b64 v[121:122], v121                               // 000000004608: D9D80000 79000079
	s_waitcnt lgkmcnt(0)                                       // 000000004610: BF89FC07
	global_store_b64 v[123:124], v[121:122], off               // 000000004614: DC6E0000 007C797B
	s_or_b32 exec_lo, exec_lo, s0                              // 00000000461C: 8C7E007E
	v_dual_mul_f32 v120, 0xbfb8aa3b, v97 :: v_dual_mul_f32 v121, 0xbfb8aa3b, v98// 000000004620: C8C6C2FF 7878C4FF BFB8AA3B
	v_dual_mul_f32 v122, 0xbfb8aa3b, v99 :: v_dual_mul_f32 v123, 0xbfb8aa3b, v100// 00000000462C: C8C6C6FF 7A7AC8FF BFB8AA3B
	v_dual_mul_f32 v99, v99, v107 :: v_dual_mul_f32 v100, v100, v108// 000000004638: C8C6D763 6364D964
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_3)// 000000004640: BF870193
	v_exp_f32_e32 v120, v120                                   // 000000004644: 7EF04B78
	v_exp_f32_e32 v121, v121                                   // 000000004648: 7EF24B79
	v_mul_f32_e32 v98, v98, v106                               // 00000000464C: 10C4D562
	v_exp_f32_e32 v106, v123                                   // 000000004650: 7ED44B7B
	s_waitcnt_vscnt null, 0x0                                  // 000000004654: BC7C0000
	s_barrier                                                  // 000000004658: BFBD0000
	buffer_gl0_inv                                             // 00000000465C: E0AC0000 00000000
	v_mul_f32_e32 v107, 0xbfb8aa3b, v101                       // 000000004664: 10D6CAFF BFB8AA3B
	v_mul_f32_e32 v101, v101, v109                             // 00000000466C: 10CADB65
	v_dual_mul_f32 v97, v97, v105 :: v_dual_add_f32 v120, 1.0, v120// 000000004670: C8C8D361 6178F0F2
	v_add_f32_e32 v121, 1.0, v121                              // 000000004678: 06F2F2F2
	v_exp_f32_e32 v105, v122                                   // 00000000467C: 7ED24B7A
	s_or_b32 s0, s22, 16                                       // 000000004680: 8C009016
	v_rcp_f32_e32 v120, v120                                   // 000000004684: 7EF05578
	v_rcp_f32_e32 v108, v121                                   // 000000004688: 7ED85579
	s_mov_b32 s1, exec_lo                                      // 00000000468C: BE81007E
	s_delay_alu instid0(TRANS32_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000004690: BF870097
	v_dual_add_f32 v106, 1.0, v106 :: v_dual_add_f32 v105, 1.0, v105// 000000004694: C908D4F2 6A68D2F2
	v_rcp_f32_e32 v106, v106                                   // 00000000469C: 7ED4556A
	s_delay_alu instid0(TRANS32_DEP_3)                         // 0000000046A0: BF870007
	v_dual_mul_f32 v97, v97, v120 :: v_dual_mul_f32 v120, 0xbfb8aa3b, v102// 0000000046A4: C8C6F161 6178CCFF BFB8AA3B
	ds_store_b32 v116, v97                                     // 0000000046B0: D8340000 00006174
	v_mul_f32_e32 v97, v98, v108                               // 0000000046B8: 10C2D962
	v_exp_f32_e32 v98, v120                                    // 0000000046BC: 7EC44B78
	v_rcp_f32_e32 v105, v105                                   // 0000000046C0: 7ED25569
	v_mul_f32_e32 v108, 0xbfb8aa3b, v103                       // 0000000046C4: 10D8CEFF BFB8AA3B
	v_exp_f32_e32 v107, v107                                   // 0000000046CC: 7ED64B6B
	s_delay_alu instid0(TRANS32_DEP_3)                         // 0000000046D0: BF870007
	v_add_f32_e32 v98, 1.0, v98                                // 0000000046D4: 06C4C4F2
	ds_store_b32 v116, v97 offset:8                            // 0000000046D8: D8340008 00006174
	v_mul_f32_e32 v97, v99, v105                               // 0000000046E0: 10C2D363
	v_mul_f32_e32 v105, 0xbfb8aa3b, v104                       // 0000000046E4: 10D2D0FF BFB8AA3B
	v_exp_f32_e32 v99, v108                                    // 0000000046EC: 7EC64B6C
	ds_store_b32 v116, v97 offset:16                           // 0000000046F0: D8340010 00006174
	v_mul_f32_e32 v97, v100, v106                              // 0000000046F8: 10C2D564
	v_exp_f32_e32 v100, v105                                   // 0000000046FC: 7EC84B69
	v_add_f32_e32 v107, 1.0, v107                              // 000000004700: 06D6D6F2
	v_rcp_f32_e32 v98, v98                                     // 000000004704: 7EC45562
	ds_store_b32 v116, v97 offset:24                           // 000000004708: D8340018 00006174
	v_add_f32_e32 v99, 1.0, v99                                // 000000004710: 06C6C6F2
	v_add_f32_e32 v100, 1.0, v100                              // 000000004714: 06C8C8F2
	v_rcp_f32_e32 v107, v107                                   // 000000004718: 7ED6556B
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000000471C: BF870092
	v_rcp_f32_e32 v99, v99                                     // 000000004720: 7EC65563
	v_rcp_f32_e32 v100, v100                                   // 000000004724: 7EC85564
	s_delay_alu instid0(TRANS32_DEP_3)                         // 000000004728: BF870007
	v_mul_f32_e32 v97, v101, v107                              // 00000000472C: 10C2D765
	v_mul_f32_e32 v101, v102, v110                             // 000000004730: 10CADD66
	ds_store_b32 v116, v97 offset:32                           // 000000004734: D8340020 00006174
	v_dual_mul_f32 v97, v101, v98 :: v_dual_mul_f32 v98, v103, v111// 00000000473C: C8C6C565 6162DF67
	ds_store_b32 v116, v97 offset:40                           // 000000004744: D8340028 00006174
	v_mul_f32_e32 v97, v98, v99                                // 00000000474C: 10C2C762
	v_or_b32_e32 v99, s0, v0                                   // 000000004750: 38C60000
	v_mul_f32_e32 v98, v104, v112                              // 000000004754: 10C4E168
	ds_store_b32 v116, v97 offset:48                           // 000000004758: D8340030 00006174
	v_mul_f32_e32 v97, v98, v100                               // 000000004760: 10C2C962
	ds_store_b32 v116, v97 offset:56                           // 000000004764: D8340038 00006174
	s_waitcnt lgkmcnt(0)                                       // 00000000476C: BF89FC07
	s_barrier                                                  // 000000004770: BFBD0000
	buffer_gl0_inv                                             // 000000004774: E0AC0000 00000000
	v_cmpx_gt_i32_e64 s9, v99                                  // 00000000477C: D4C4007E 0002C609
	s_cbranch_execz 33                                         // 000000004784: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x210c>
	s_ashr_i32 s2, s8, 31                                      // 000000004788: 86029F08
	s_ashr_i32 s3, s22, 31                                     // 00000000478C: 86039F16
	s_add_u32 s4, s8, s22                                      // 000000004790: 80041608
	s_addc_u32 s2, s2, s3                                      // 000000004794: 82020302
	v_add_co_u32 v97, s3, s4, v0                               // 000000004798: D7000361 00020004
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000047A0: BF870091
	v_add_co_ci_u32_e64 v98, null, s2, 0, s3                   // 0000000047A4: D5207C62 000D0002
	v_lshlrev_b64 v[97:98], 2, v[97:98]                        // 0000000047AC: D73C0061 0002C282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000047B4: BF870091
	v_add_co_u32 v97, vcc_lo, s10, v97                         // 0000000047B8: D7006A61 0002C20A
	v_add_co_ci_u32_e64 v98, null, s11, v98, vcc_lo            // 0000000047C0: D5207C62 01AAC40B
	global_load_b32 v97, v[97:98], off offset:64               // 0000000047C8: DC520040 617C0061
	s_waitcnt vmcnt(0)                                         // 0000000047D0: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v97                           // 0000000047D4: 7C82C2C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 0000000047D8: 8B7E6A7E
	s_cbranch_execz 11                                         // 0000000047DC: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x210c>
	v_mad_u32_u24 v98, 0x48, v0, v115                          // 0000000047E0: D60B0062 05CE00FF 00000048
	v_mad_u64_u32 v[100:101], null, 0xa00, v97, v[113:114]     // 0000000047EC: D6FE7C64 05C6C2FF 00000A00
	ds_load_b64 v[98:99], v98                                  // 0000000047F8: D9D80000 62000062
	s_waitcnt lgkmcnt(0)                                       // 000000004800: BF89FC07
	global_store_b64 v[100:101], v[98:99], off                 // 000000004804: DC6E0000 007C6264
	s_or_b32 exec_lo, exec_lo, s1                              // 00000000480C: 8C7E017E
	v_add_nc_u32_e32 v97, s0, v119                             // 000000004810: 4AC2EE00
	s_mov_b32 s1, exec_lo                                      // 000000004814: BE81007E
	s_delay_alu instid0(VALU_DEP_1)                            // 000000004818: BF870001
	v_cmpx_gt_i32_e64 s9, v97                                  // 00000000481C: D4C4007E 0002C209
	s_cbranch_execz 33                                         // 000000004824: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x21ac>
	s_ashr_i32 s2, s8, 31                                      // 000000004828: 86029F08
	s_ashr_i32 s3, s22, 31                                     // 00000000482C: 86039F16
	s_add_u32 s4, s8, s22                                      // 000000004830: 80041608
	s_addc_u32 s2, s2, s3                                      // 000000004834: 82020302
	v_add_co_u32 v97, s3, s4, v119                             // 000000004838: D7000361 0002EE04
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000004840: BF870091
	v_add_co_ci_u32_e64 v98, null, s2, 0, s3                   // 000000004844: D5207C62 000D0002
	v_lshlrev_b64 v[97:98], 2, v[97:98]                        // 00000000484C: D73C0061 0002C282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000004854: BF870091
	v_add_co_u32 v97, vcc_lo, s10, v97                         // 000000004858: D7006A61 0002C20A
	v_add_co_ci_u32_e64 v98, null, s11, v98, vcc_lo            // 000000004860: D5207C62 01AAC40B
	global_load_b32 v97, v[97:98], off offset:64               // 000000004868: DC520040 617C0061
	s_waitcnt vmcnt(0)                                         // 000000004870: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v97                           // 000000004874: 7C82C2C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 000000004878: 8B7E6A7E
	s_cbranch_execz 11                                         // 00000000487C: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x21ac>
	v_mad_u32_u24 v98, 0x48, v119, v115                        // 000000004880: D60B0062 05CEEEFF 00000048
	v_mad_u64_u32 v[100:101], null, 0xa00, v97, v[113:114]     // 00000000488C: D6FE7C64 05C6C2FF 00000A00
	ds_load_b64 v[98:99], v98                                  // 000000004898: D9D80000 62000062
	s_waitcnt lgkmcnt(0)                                       // 0000000048A0: BF89FC07
	global_store_b64 v[100:101], v[98:99], off                 // 0000000048A4: DC6E0000 007C6264
	s_or_b32 exec_lo, exec_lo, s1                              // 0000000048AC: 8C7E017E
	v_add_nc_u32_e32 v97, s0, v118                             // 0000000048B0: 4AC2EC00
	s_mov_b32 s1, exec_lo                                      // 0000000048B4: BE81007E
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000048B8: BF870001
	v_cmpx_gt_i32_e64 s9, v97                                  // 0000000048BC: D4C4007E 0002C209
	s_cbranch_execz 33                                         // 0000000048C4: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x224c>
	s_ashr_i32 s2, s8, 31                                      // 0000000048C8: 86029F08
	s_ashr_i32 s3, s22, 31                                     // 0000000048CC: 86039F16
	s_add_u32 s4, s8, s22                                      // 0000000048D0: 80041608
	s_addc_u32 s2, s2, s3                                      // 0000000048D4: 82020302
	v_add_co_u32 v97, s3, s4, v118                             // 0000000048D8: D7000361 0002EC04
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000048E0: BF870091
	v_add_co_ci_u32_e64 v98, null, s2, 0, s3                   // 0000000048E4: D5207C62 000D0002
	v_lshlrev_b64 v[97:98], 2, v[97:98]                        // 0000000048EC: D73C0061 0002C282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000048F4: BF870091
	v_add_co_u32 v97, vcc_lo, s10, v97                         // 0000000048F8: D7006A61 0002C20A
	v_add_co_ci_u32_e64 v98, null, s11, v98, vcc_lo            // 000000004900: D5207C62 01AAC40B
	global_load_b32 v97, v[97:98], off offset:64               // 000000004908: DC520040 617C0061
	s_waitcnt vmcnt(0)                                         // 000000004910: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v97                           // 000000004914: 7C82C2C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 000000004918: 8B7E6A7E
	s_cbranch_execz 11                                         // 00000000491C: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x224c>
	v_mad_u32_u24 v98, 0x48, v118, v115                        // 000000004920: D60B0062 05CEECFF 00000048
	v_mad_u64_u32 v[100:101], null, 0xa00, v97, v[113:114]     // 00000000492C: D6FE7C64 05C6C2FF 00000A00
	ds_load_b64 v[98:99], v98                                  // 000000004938: D9D80000 62000062
	s_waitcnt lgkmcnt(0)                                       // 000000004940: BF89FC07
	global_store_b64 v[100:101], v[98:99], off                 // 000000004944: DC6E0000 007C6264
	s_or_b32 exec_lo, exec_lo, s1                              // 00000000494C: 8C7E017E
	v_add_nc_u32_e32 v97, s0, v117                             // 000000004950: 4AC2EA00
	s_mov_b32 s0, exec_lo                                      // 000000004954: BE80007E
	s_delay_alu instid0(VALU_DEP_1)                            // 000000004958: BF870001
	v_cmpx_gt_i32_e64 s9, v97                                  // 00000000495C: D4C4007E 0002C209
	s_cbranch_execz 33                                         // 000000004964: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x22ec>
	s_ashr_i32 s1, s8, 31                                      // 000000004968: 86019F08
	s_ashr_i32 s2, s22, 31                                     // 00000000496C: 86029F16
	s_add_u32 s3, s8, s22                                      // 000000004970: 80031608
	s_addc_u32 s1, s1, s2                                      // 000000004974: 82010201
	v_add_co_u32 v97, s2, s3, v117                             // 000000004978: D7000261 0002EA03
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000004980: BF870091
	v_add_co_ci_u32_e64 v98, null, s1, 0, s2                   // 000000004984: D5207C62 00090001
	v_lshlrev_b64 v[97:98], 2, v[97:98]                        // 00000000498C: D73C0061 0002C282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000004994: BF870091
	v_add_co_u32 v97, vcc_lo, s10, v97                         // 000000004998: D7006A61 0002C20A
	v_add_co_ci_u32_e64 v98, null, s11, v98, vcc_lo            // 0000000049A0: D5207C62 01AAC40B
	global_load_b32 v97, v[97:98], off offset:64               // 0000000049A8: DC520040 617C0061
	s_waitcnt vmcnt(0)                                         // 0000000049B0: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v97                           // 0000000049B4: 7C82C2C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 0000000049B8: 8B7E6A7E
	s_cbranch_execz 11                                         // 0000000049BC: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x22ec>
	v_mad_u32_u24 v98, 0x48, v117, v115                        // 0000000049C0: D60B0062 05CEEAFF 00000048
	v_mad_u64_u32 v[100:101], null, 0xa00, v97, v[113:114]     // 0000000049CC: D6FE7C64 05C6C2FF 00000A00
	ds_load_b64 v[98:99], v98                                  // 0000000049D8: D9D80000 62000062
	s_waitcnt lgkmcnt(0)                                       // 0000000049E0: BF89FC07
	global_store_b64 v[100:101], v[98:99], off                 // 0000000049E4: DC6E0000 007C6264
	s_or_b32 exec_lo, exec_lo, s0                              // 0000000049EC: 8C7E007E
	v_dual_mul_f32 v97, 0xbfb8aa3b, v81 :: v_dual_mul_f32 v98, 0xbfb8aa3b, v82// 0000000049F0: C8C6A2FF 6162A4FF BFB8AA3B
	v_dual_mul_f32 v99, 0xbfb8aa3b, v83 :: v_dual_mul_f32 v100, 0xbfb8aa3b, v84// 0000000049FC: C8C6A6FF 6364A8FF BFB8AA3B
	v_dual_mul_f32 v83, v83, v91 :: v_dual_mul_f32 v84, v84, v92// 000000004A08: C8C6B753 5354B954
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_3)// 000000004A10: BF870193
	v_exp_f32_e32 v97, v97                                     // 000000004A14: 7EC24B61
	v_exp_f32_e32 v98, v98                                     // 000000004A18: 7EC44B62
	v_mul_f32_e32 v81, v81, v89                                // 000000004A1C: 10A2B351
	v_exp_f32_e32 v89, v99                                     // 000000004A20: 7EB24B63
	s_waitcnt_vscnt null, 0x0                                  // 000000004A24: BC7C0000
	s_barrier                                                  // 000000004A28: BFBD0000
	buffer_gl0_inv                                             // 000000004A2C: E0AC0000 00000000
	s_or_b32 s0, s22, 32                                       // 000000004A34: 8C00A016
	s_mov_b32 s1, exec_lo                                      // 000000004A38: BE81007E
	v_dual_mul_f32 v82, v82, v90 :: v_dual_add_f32 v97, 1.0, v97// 000000004A3C: C8C8B552 5260C2F2
	v_add_f32_e32 v98, 1.0, v98                                // 000000004A44: 06C4C4F2
	v_exp_f32_e32 v90, v100                                    // 000000004A48: 7EB44B64
	v_add_f32_e32 v89, 1.0, v89                                // 000000004A4C: 06B2B2F2
	v_rcp_f32_e32 v97, v97                                     // 000000004A50: 7EC25561
	v_rcp_f32_e32 v92, v98                                     // 000000004A54: 7EB85562
	v_mul_f32_e32 v91, 0xbfb8aa3b, v85                         // 000000004A58: 10B6AAFF BFB8AA3B
	s_delay_alu instid0(TRANS32_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)// 000000004A60: BF870117
	v_dual_mul_f32 v85, v85, v93 :: v_dual_add_f32 v90, 1.0, v90// 000000004A64: C8C8BB55 555AB4F2
	v_exp_f32_e32 v91, v91                                     // 000000004A6C: 7EB64B5B
	s_delay_alu instid0(TRANS32_DEP_3)                         // 000000004A70: BF870007
	v_mul_f32_e32 v81, v81, v97                                // 000000004A74: 10A2C351
	ds_store_b32 v116, v81                                     // 000000004A78: D8340000 00005174
	v_dual_mul_f32 v81, v82, v92 :: v_dual_mul_f32 v92, 0xbfb8aa3b, v87// 000000004A80: C8C6B952 515CAEFF BFB8AA3B
	v_rcp_f32_e32 v89, v89                                     // 000000004A8C: 7EB25559
	v_rcp_f32_e32 v90, v90                                     // 000000004A90: 7EB4555A
	ds_store_b32 v116, v81 offset:8                            // 000000004A94: D8340008 00005174
	v_add_f32_e32 v91, 1.0, v91                                // 000000004A9C: 06B6B6F2
	v_mul_f32_e32 v81, v83, v89                                // 000000004AA0: 10A2B353
	v_mul_f32_e32 v89, 0xbfb8aa3b, v88                         // 000000004AA4: 10B2B0FF BFB8AA3B
	ds_store_b32 v116, v81 offset:16                           // 000000004AAC: D8340010 00005174
	v_mul_f32_e32 v81, v84, v90                                // 000000004AB4: 10A2B554
	v_exp_f32_e32 v84, v89                                     // 000000004AB8: 7EA84B59
	v_mul_f32_e32 v97, 0xbfb8aa3b, v86                         // 000000004ABC: 10C2ACFF BFB8AA3B
	v_exp_f32_e32 v83, v92                                     // 000000004AC4: 7EA64B5C
	v_rcp_f32_e32 v91, v91                                     // 000000004AC8: 7EB6555B
	ds_store_b32 v116, v81 offset:24                           // 000000004ACC: D8340018 00005174
	v_add_f32_e32 v84, 1.0, v84                                // 000000004AD4: 06A8A8F2
	v_exp_f32_e32 v82, v97                                     // 000000004AD8: 7EA44B61
	v_add_f32_e32 v83, 1.0, v83                                // 000000004ADC: 06A6A6F2
	v_mul_f32_e32 v81, v85, v91                                // 000000004AE0: 10A2B755
	v_mul_f32_e32 v85, v86, v94                                // 000000004AE4: 10AABD56
	v_rcp_f32_e32 v84, v84                                     // 000000004AE8: 7EA85554
	v_rcp_f32_e32 v83, v83                                     // 000000004AEC: 7EA65553
	ds_store_b32 v116, v81 offset:32                           // 000000004AF0: D8340020 00005174
	v_add_f32_e32 v82, 1.0, v82                                // 000000004AF8: 06A4A4F2
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(TRANS32_DEP_1)// 000000004AFC: BF870291
	v_rcp_f32_e32 v82, v82                                     // 000000004B00: 7EA45552
	v_dual_mul_f32 v81, v85, v82 :: v_dual_mul_f32 v82, v87, v95// 000000004B04: C8C6A555 5152BF57
	ds_store_b32 v116, v81 offset:40                           // 000000004B0C: D8340028 00005174
	v_mul_f32_e32 v81, v82, v83                                // 000000004B14: 10A2A752
	v_or_b32_e32 v83, s0, v0                                   // 000000004B18: 38A60000
	v_mul_f32_e32 v82, v88, v96                                // 000000004B1C: 10A4C158
	ds_store_b32 v116, v81 offset:48                           // 000000004B20: D8340030 00005174
	v_mul_f32_e32 v81, v82, v84                                // 000000004B28: 10A2A952
	ds_store_b32 v116, v81 offset:56                           // 000000004B2C: D8340038 00005174
	s_waitcnt lgkmcnt(0)                                       // 000000004B34: BF89FC07
	s_barrier                                                  // 000000004B38: BFBD0000
	buffer_gl0_inv                                             // 000000004B3C: E0AC0000 00000000
	v_cmpx_gt_i32_e64 s9, v83                                  // 000000004B44: D4C4007E 0002A609
	s_cbranch_execz 33                                         // 000000004B4C: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x24d4>
	s_ashr_i32 s2, s8, 31                                      // 000000004B50: 86029F08
	s_ashr_i32 s3, s22, 31                                     // 000000004B54: 86039F16
	s_add_u32 s4, s8, s22                                      // 000000004B58: 80041608
	s_addc_u32 s2, s2, s3                                      // 000000004B5C: 82020302
	v_add_co_u32 v81, s3, s4, v0                               // 000000004B60: D7000351 00020004
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000004B68: BF870091
	v_add_co_ci_u32_e64 v82, null, s2, 0, s3                   // 000000004B6C: D5207C52 000D0002
	v_lshlrev_b64 v[81:82], 2, v[81:82]                        // 000000004B74: D73C0051 0002A282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000004B7C: BF870091
	v_add_co_u32 v81, vcc_lo, s10, v81                         // 000000004B80: D7006A51 0002A20A
	v_add_co_ci_u32_e64 v82, null, s11, v82, vcc_lo            // 000000004B88: D5207C52 01AAA40B
	global_load_b32 v81, v[81:82], off offset:128              // 000000004B90: DC520080 517C0051
	s_waitcnt vmcnt(0)                                         // 000000004B98: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v81                           // 000000004B9C: 7C82A2C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 000000004BA0: 8B7E6A7E
	s_cbranch_execz 11                                         // 000000004BA4: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x24d4>
	v_mad_u32_u24 v82, 0x48, v0, v115                          // 000000004BA8: D60B0052 05CE00FF 00000048
	v_mad_u64_u32 v[84:85], null, 0xa00, v81, v[113:114]       // 000000004BB4: D6FE7C54 05C6A2FF 00000A00
	ds_load_b64 v[82:83], v82                                  // 000000004BC0: D9D80000 52000052
	s_waitcnt lgkmcnt(0)                                       // 000000004BC8: BF89FC07
	global_store_b64 v[84:85], v[82:83], off                   // 000000004BCC: DC6E0000 007C5254
	s_or_b32 exec_lo, exec_lo, s1                              // 000000004BD4: 8C7E017E
	v_or_b32_e32 v81, s0, v119                                 // 000000004BD8: 38A2EE00
	s_mov_b32 s1, exec_lo                                      // 000000004BDC: BE81007E
	s_delay_alu instid0(VALU_DEP_1)                            // 000000004BE0: BF870001
	v_cmpx_gt_i32_e64 s9, v81                                  // 000000004BE4: D4C4007E 0002A209
	s_cbranch_execz 33                                         // 000000004BEC: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x2574>
	s_ashr_i32 s2, s8, 31                                      // 000000004BF0: 86029F08
	s_ashr_i32 s3, s22, 31                                     // 000000004BF4: 86039F16
	s_add_u32 s4, s8, s22                                      // 000000004BF8: 80041608
	s_addc_u32 s2, s2, s3                                      // 000000004BFC: 82020302
	v_add_co_u32 v81, s3, s4, v119                             // 000000004C00: D7000351 0002EE04
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000004C08: BF870091
	v_add_co_ci_u32_e64 v82, null, s2, 0, s3                   // 000000004C0C: D5207C52 000D0002
	v_lshlrev_b64 v[81:82], 2, v[81:82]                        // 000000004C14: D73C0051 0002A282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000004C1C: BF870091
	v_add_co_u32 v81, vcc_lo, s10, v81                         // 000000004C20: D7006A51 0002A20A
	v_add_co_ci_u32_e64 v82, null, s11, v82, vcc_lo            // 000000004C28: D5207C52 01AAA40B
	global_load_b32 v81, v[81:82], off offset:128              // 000000004C30: DC520080 517C0051
	s_waitcnt vmcnt(0)                                         // 000000004C38: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v81                           // 000000004C3C: 7C82A2C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 000000004C40: 8B7E6A7E
	s_cbranch_execz 11                                         // 000000004C44: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x2574>
	v_mad_u32_u24 v82, 0x48, v119, v115                        // 000000004C48: D60B0052 05CEEEFF 00000048
	v_mad_u64_u32 v[84:85], null, 0xa00, v81, v[113:114]       // 000000004C54: D6FE7C54 05C6A2FF 00000A00
	ds_load_b64 v[82:83], v82                                  // 000000004C60: D9D80000 52000052
	s_waitcnt lgkmcnt(0)                                       // 000000004C68: BF89FC07
	global_store_b64 v[84:85], v[82:83], off                   // 000000004C6C: DC6E0000 007C5254
	s_or_b32 exec_lo, exec_lo, s1                              // 000000004C74: 8C7E017E
	v_or_b32_e32 v81, s0, v118                                 // 000000004C78: 38A2EC00
	s_mov_b32 s1, exec_lo                                      // 000000004C7C: BE81007E
	s_delay_alu instid0(VALU_DEP_1)                            // 000000004C80: BF870001
	v_cmpx_gt_i32_e64 s9, v81                                  // 000000004C84: D4C4007E 0002A209
	s_cbranch_execz 33                                         // 000000004C8C: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x2614>
	s_ashr_i32 s2, s8, 31                                      // 000000004C90: 86029F08
	s_ashr_i32 s3, s22, 31                                     // 000000004C94: 86039F16
	s_add_u32 s4, s8, s22                                      // 000000004C98: 80041608
	s_addc_u32 s2, s2, s3                                      // 000000004C9C: 82020302
	v_add_co_u32 v81, s3, s4, v118                             // 000000004CA0: D7000351 0002EC04
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000004CA8: BF870091
	v_add_co_ci_u32_e64 v82, null, s2, 0, s3                   // 000000004CAC: D5207C52 000D0002
	v_lshlrev_b64 v[81:82], 2, v[81:82]                        // 000000004CB4: D73C0051 0002A282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000004CBC: BF870091
	v_add_co_u32 v81, vcc_lo, s10, v81                         // 000000004CC0: D7006A51 0002A20A
	v_add_co_ci_u32_e64 v82, null, s11, v82, vcc_lo            // 000000004CC8: D5207C52 01AAA40B
	global_load_b32 v81, v[81:82], off offset:128              // 000000004CD0: DC520080 517C0051
	s_waitcnt vmcnt(0)                                         // 000000004CD8: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v81                           // 000000004CDC: 7C82A2C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 000000004CE0: 8B7E6A7E
	s_cbranch_execz 11                                         // 000000004CE4: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x2614>
	v_mad_u32_u24 v82, 0x48, v118, v115                        // 000000004CE8: D60B0052 05CEECFF 00000048
	v_mad_u64_u32 v[84:85], null, 0xa00, v81, v[113:114]       // 000000004CF4: D6FE7C54 05C6A2FF 00000A00
	ds_load_b64 v[82:83], v82                                  // 000000004D00: D9D80000 52000052
	s_waitcnt lgkmcnt(0)                                       // 000000004D08: BF89FC07
	global_store_b64 v[84:85], v[82:83], off                   // 000000004D0C: DC6E0000 007C5254
	s_or_b32 exec_lo, exec_lo, s1                              // 000000004D14: 8C7E017E
	v_or_b32_e32 v81, s0, v117                                 // 000000004D18: 38A2EA00
	s_mov_b32 s0, exec_lo                                      // 000000004D1C: BE80007E
	s_delay_alu instid0(VALU_DEP_1)                            // 000000004D20: BF870001
	v_cmpx_gt_i32_e64 s9, v81                                  // 000000004D24: D4C4007E 0002A209
	s_cbranch_execz 33                                         // 000000004D2C: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x26b4>
	s_ashr_i32 s1, s8, 31                                      // 000000004D30: 86019F08
	s_ashr_i32 s2, s22, 31                                     // 000000004D34: 86029F16
	s_add_u32 s3, s8, s22                                      // 000000004D38: 80031608
	s_addc_u32 s1, s1, s2                                      // 000000004D3C: 82010201
	v_add_co_u32 v81, s2, s3, v117                             // 000000004D40: D7000251 0002EA03
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000004D48: BF870091
	v_add_co_ci_u32_e64 v82, null, s1, 0, s2                   // 000000004D4C: D5207C52 00090001
	v_lshlrev_b64 v[81:82], 2, v[81:82]                        // 000000004D54: D73C0051 0002A282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000004D5C: BF870091
	v_add_co_u32 v81, vcc_lo, s10, v81                         // 000000004D60: D7006A51 0002A20A
	v_add_co_ci_u32_e64 v82, null, s11, v82, vcc_lo            // 000000004D68: D5207C52 01AAA40B
	global_load_b32 v81, v[81:82], off offset:128              // 000000004D70: DC520080 517C0051
	s_waitcnt vmcnt(0)                                         // 000000004D78: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v81                           // 000000004D7C: 7C82A2C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 000000004D80: 8B7E6A7E
	s_cbranch_execz 11                                         // 000000004D84: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x26b4>
	v_mad_u32_u24 v82, 0x48, v117, v115                        // 000000004D88: D60B0052 05CEEAFF 00000048
	v_mad_u64_u32 v[84:85], null, 0xa00, v81, v[113:114]       // 000000004D94: D6FE7C54 05C6A2FF 00000A00
	ds_load_b64 v[82:83], v82                                  // 000000004DA0: D9D80000 52000052
	s_waitcnt lgkmcnt(0)                                       // 000000004DA8: BF89FC07
	global_store_b64 v[84:85], v[82:83], off                   // 000000004DAC: DC6E0000 007C5254
	s_or_b32 exec_lo, exec_lo, s0                              // 000000004DB4: 8C7E007E
	v_dual_mul_f32 v81, 0xbfb8aa3b, v65 :: v_dual_mul_f32 v82, 0xbfb8aa3b, v66// 000000004DB8: C8C682FF 515284FF BFB8AA3B
	v_dual_mul_f32 v83, 0xbfb8aa3b, v67 :: v_dual_mul_f32 v84, 0xbfb8aa3b, v68// 000000004DC4: C8C686FF 535488FF BFB8AA3B
	v_dual_mul_f32 v67, v67, v75 :: v_dual_mul_f32 v68, v68, v76// 000000004DD0: C8C69743 43449944
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_3)// 000000004DD8: BF870193
	v_exp_f32_e32 v81, v81                                     // 000000004DDC: 7EA24B51
	v_exp_f32_e32 v82, v82                                     // 000000004DE0: 7EA44B52
	v_mul_f32_e32 v65, v65, v73                                // 000000004DE4: 10829341
	v_exp_f32_e32 v73, v83                                     // 000000004DE8: 7E924B53
	s_waitcnt_vscnt null, 0x0                                  // 000000004DEC: BC7C0000
	s_barrier                                                  // 000000004DF0: BFBD0000
	buffer_gl0_inv                                             // 000000004DF4: E0AC0000 00000000
	s_or_b32 s0, s22, 48                                       // 000000004DFC: 8C00B016
	s_mov_b32 s1, exec_lo                                      // 000000004E00: BE81007E
	v_dual_mul_f32 v66, v66, v74 :: v_dual_add_f32 v81, 1.0, v81// 000000004E04: C8C89542 4250A2F2
	v_add_f32_e32 v82, 1.0, v82                                // 000000004E0C: 06A4A4F2
	v_exp_f32_e32 v74, v84                                     // 000000004E10: 7E944B54
	v_add_f32_e32 v73, 1.0, v73                                // 000000004E14: 069292F2
	v_rcp_f32_e32 v81, v81                                     // 000000004E18: 7EA25551
	v_rcp_f32_e32 v76, v82                                     // 000000004E1C: 7E985552
	v_mul_f32_e32 v75, 0xbfb8aa3b, v69                         // 000000004E20: 10968AFF BFB8AA3B
	s_delay_alu instid0(TRANS32_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)// 000000004E28: BF870117
	v_dual_mul_f32 v69, v69, v77 :: v_dual_add_f32 v74, 1.0, v74// 000000004E2C: C8C89B45 454A94F2
	v_exp_f32_e32 v75, v75                                     // 000000004E34: 7E964B4B
	s_delay_alu instid0(TRANS32_DEP_3)                         // 000000004E38: BF870007
	v_mul_f32_e32 v65, v65, v81                                // 000000004E3C: 1082A341
	ds_store_b32 v116, v65                                     // 000000004E40: D8340000 00004174
	v_dual_mul_f32 v65, v66, v76 :: v_dual_mul_f32 v76, 0xbfb8aa3b, v71// 000000004E48: C8C69942 414C8EFF BFB8AA3B
	v_rcp_f32_e32 v73, v73                                     // 000000004E54: 7E925549
	v_rcp_f32_e32 v74, v74                                     // 000000004E58: 7E94554A
	ds_store_b32 v116, v65 offset:8                            // 000000004E5C: D8340008 00004174
	v_add_f32_e32 v75, 1.0, v75                                // 000000004E64: 069696F2
	v_mul_f32_e32 v65, v67, v73                                // 000000004E68: 10829343
	v_mul_f32_e32 v73, 0xbfb8aa3b, v72                         // 000000004E6C: 109290FF BFB8AA3B
	ds_store_b32 v116, v65 offset:16                           // 000000004E74: D8340010 00004174
	v_mul_f32_e32 v65, v68, v74                                // 000000004E7C: 10829544
	v_exp_f32_e32 v68, v73                                     // 000000004E80: 7E884B49
	v_mul_f32_e32 v81, 0xbfb8aa3b, v70                         // 000000004E84: 10A28CFF BFB8AA3B
	v_exp_f32_e32 v67, v76                                     // 000000004E8C: 7E864B4C
	v_rcp_f32_e32 v75, v75                                     // 000000004E90: 7E96554B
	ds_store_b32 v116, v65 offset:24                           // 000000004E94: D8340018 00004174
	v_add_f32_e32 v68, 1.0, v68                                // 000000004E9C: 068888F2
	v_exp_f32_e32 v66, v81                                     // 000000004EA0: 7E844B51
	v_add_f32_e32 v67, 1.0, v67                                // 000000004EA4: 068686F2
	v_mul_f32_e32 v65, v69, v75                                // 000000004EA8: 10829745
	v_mul_f32_e32 v69, v70, v78                                // 000000004EAC: 108A9D46
	v_rcp_f32_e32 v68, v68                                     // 000000004EB0: 7E885544
	v_rcp_f32_e32 v67, v67                                     // 000000004EB4: 7E865543
	ds_store_b32 v116, v65 offset:32                           // 000000004EB8: D8340020 00004174
	v_add_f32_e32 v66, 1.0, v66                                // 000000004EC0: 068484F2
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(TRANS32_DEP_1)// 000000004EC4: BF870291
	v_rcp_f32_e32 v66, v66                                     // 000000004EC8: 7E845542
	v_dual_mul_f32 v65, v69, v66 :: v_dual_mul_f32 v66, v71, v79// 000000004ECC: C8C68545 41429F47
	ds_store_b32 v116, v65 offset:40                           // 000000004ED4: D8340028 00004174
	v_mul_f32_e32 v65, v66, v67                                // 000000004EDC: 10828742
	v_or_b32_e32 v67, s0, v0                                   // 000000004EE0: 38860000
	v_mul_f32_e32 v66, v72, v80                                // 000000004EE4: 1084A148
	ds_store_b32 v116, v65 offset:48                           // 000000004EE8: D8340030 00004174
	v_mul_f32_e32 v65, v66, v68                                // 000000004EF0: 10828942
	ds_store_b32 v116, v65 offset:56                           // 000000004EF4: D8340038 00004174
	s_waitcnt lgkmcnt(0)                                       // 000000004EFC: BF89FC07
	s_barrier                                                  // 000000004F00: BFBD0000
	buffer_gl0_inv                                             // 000000004F04: E0AC0000 00000000
	v_cmpx_gt_i32_e64 s9, v67                                  // 000000004F0C: D4C4007E 00028609
	s_cbranch_execz 33                                         // 000000004F14: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x289c>
	s_ashr_i32 s2, s8, 31                                      // 000000004F18: 86029F08
	s_ashr_i32 s3, s22, 31                                     // 000000004F1C: 86039F16
	s_add_u32 s4, s8, s22                                      // 000000004F20: 80041608
	s_addc_u32 s2, s2, s3                                      // 000000004F24: 82020302
	v_add_co_u32 v65, s3, s4, v0                               // 000000004F28: D7000341 00020004
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000004F30: BF870091
	v_add_co_ci_u32_e64 v66, null, s2, 0, s3                   // 000000004F34: D5207C42 000D0002
	v_lshlrev_b64 v[65:66], 2, v[65:66]                        // 000000004F3C: D73C0041 00028282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000004F44: BF870091
	v_add_co_u32 v65, vcc_lo, s10, v65                         // 000000004F48: D7006A41 0002820A
	v_add_co_ci_u32_e64 v66, null, s11, v66, vcc_lo            // 000000004F50: D5207C42 01AA840B
	global_load_b32 v65, v[65:66], off offset:192              // 000000004F58: DC5200C0 417C0041
	s_waitcnt vmcnt(0)                                         // 000000004F60: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v65                           // 000000004F64: 7C8282C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 000000004F68: 8B7E6A7E
	s_cbranch_execz 11                                         // 000000004F6C: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x289c>
	v_mad_u32_u24 v66, 0x48, v0, v115                          // 000000004F70: D60B0042 05CE00FF 00000048
	v_mad_u64_u32 v[68:69], null, 0xa00, v65, v[113:114]       // 000000004F7C: D6FE7C44 05C682FF 00000A00
	ds_load_b64 v[66:67], v66                                  // 000000004F88: D9D80000 42000042
	s_waitcnt lgkmcnt(0)                                       // 000000004F90: BF89FC07
	global_store_b64 v[68:69], v[66:67], off                   // 000000004F94: DC6E0000 007C4244
	s_or_b32 exec_lo, exec_lo, s1                              // 000000004F9C: 8C7E017E
	v_add_nc_u32_e32 v65, s0, v119                             // 000000004FA0: 4A82EE00
	s_mov_b32 s1, exec_lo                                      // 000000004FA4: BE81007E
	s_delay_alu instid0(VALU_DEP_1)                            // 000000004FA8: BF870001
	v_cmpx_gt_i32_e64 s9, v65                                  // 000000004FAC: D4C4007E 00028209
	s_cbranch_execz 33                                         // 000000004FB4: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x293c>
	s_ashr_i32 s2, s8, 31                                      // 000000004FB8: 86029F08
	s_ashr_i32 s3, s22, 31                                     // 000000004FBC: 86039F16
	s_add_u32 s4, s8, s22                                      // 000000004FC0: 80041608
	s_addc_u32 s2, s2, s3                                      // 000000004FC4: 82020302
	v_add_co_u32 v65, s3, s4, v119                             // 000000004FC8: D7000341 0002EE04
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000004FD0: BF870091
	v_add_co_ci_u32_e64 v66, null, s2, 0, s3                   // 000000004FD4: D5207C42 000D0002
	v_lshlrev_b64 v[65:66], 2, v[65:66]                        // 000000004FDC: D73C0041 00028282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000004FE4: BF870091
	v_add_co_u32 v65, vcc_lo, s10, v65                         // 000000004FE8: D7006A41 0002820A
	v_add_co_ci_u32_e64 v66, null, s11, v66, vcc_lo            // 000000004FF0: D5207C42 01AA840B
	global_load_b32 v65, v[65:66], off offset:192              // 000000004FF8: DC5200C0 417C0041
	s_waitcnt vmcnt(0)                                         // 000000005000: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v65                           // 000000005004: 7C8282C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 000000005008: 8B7E6A7E
	s_cbranch_execz 11                                         // 00000000500C: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x293c>
	v_mad_u32_u24 v66, 0x48, v119, v115                        // 000000005010: D60B0042 05CEEEFF 00000048
	v_mad_u64_u32 v[68:69], null, 0xa00, v65, v[113:114]       // 00000000501C: D6FE7C44 05C682FF 00000A00
	ds_load_b64 v[66:67], v66                                  // 000000005028: D9D80000 42000042
	s_waitcnt lgkmcnt(0)                                       // 000000005030: BF89FC07
	global_store_b64 v[68:69], v[66:67], off                   // 000000005034: DC6E0000 007C4244
	s_or_b32 exec_lo, exec_lo, s1                              // 00000000503C: 8C7E017E
	v_add_nc_u32_e32 v65, s0, v118                             // 000000005040: 4A82EC00
	s_mov_b32 s1, exec_lo                                      // 000000005044: BE81007E
	s_delay_alu instid0(VALU_DEP_1)                            // 000000005048: BF870001
	v_cmpx_gt_i32_e64 s9, v65                                  // 00000000504C: D4C4007E 00028209
	s_cbranch_execz 33                                         // 000000005054: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x29dc>
	s_ashr_i32 s2, s8, 31                                      // 000000005058: 86029F08
	s_ashr_i32 s3, s22, 31                                     // 00000000505C: 86039F16
	s_add_u32 s4, s8, s22                                      // 000000005060: 80041608
	s_addc_u32 s2, s2, s3                                      // 000000005064: 82020302
	v_add_co_u32 v65, s3, s4, v118                             // 000000005068: D7000341 0002EC04
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005070: BF870091
	v_add_co_ci_u32_e64 v66, null, s2, 0, s3                   // 000000005074: D5207C42 000D0002
	v_lshlrev_b64 v[65:66], 2, v[65:66]                        // 00000000507C: D73C0041 00028282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005084: BF870091
	v_add_co_u32 v65, vcc_lo, s10, v65                         // 000000005088: D7006A41 0002820A
	v_add_co_ci_u32_e64 v66, null, s11, v66, vcc_lo            // 000000005090: D5207C42 01AA840B
	global_load_b32 v65, v[65:66], off offset:192              // 000000005098: DC5200C0 417C0041
	s_waitcnt vmcnt(0)                                         // 0000000050A0: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v65                           // 0000000050A4: 7C8282C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 0000000050A8: 8B7E6A7E
	s_cbranch_execz 11                                         // 0000000050AC: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x29dc>
	v_mad_u32_u24 v66, 0x48, v118, v115                        // 0000000050B0: D60B0042 05CEECFF 00000048
	v_mad_u64_u32 v[68:69], null, 0xa00, v65, v[113:114]       // 0000000050BC: D6FE7C44 05C682FF 00000A00
	ds_load_b64 v[66:67], v66                                  // 0000000050C8: D9D80000 42000042
	s_waitcnt lgkmcnt(0)                                       // 0000000050D0: BF89FC07
	global_store_b64 v[68:69], v[66:67], off                   // 0000000050D4: DC6E0000 007C4244
	s_or_b32 exec_lo, exec_lo, s1                              // 0000000050DC: 8C7E017E
	v_add_nc_u32_e32 v65, s0, v117                             // 0000000050E0: 4A82EA00
	s_mov_b32 s0, exec_lo                                      // 0000000050E4: BE80007E
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000050E8: BF870001
	v_cmpx_gt_i32_e64 s9, v65                                  // 0000000050EC: D4C4007E 00028209
	s_cbranch_execz 33                                         // 0000000050F4: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x2a7c>
	s_ashr_i32 s1, s8, 31                                      // 0000000050F8: 86019F08
	s_ashr_i32 s2, s22, 31                                     // 0000000050FC: 86029F16
	s_add_u32 s3, s8, s22                                      // 000000005100: 80031608
	s_addc_u32 s1, s1, s2                                      // 000000005104: 82010201
	v_add_co_u32 v65, s2, s3, v117                             // 000000005108: D7000241 0002EA03
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005110: BF870091
	v_add_co_ci_u32_e64 v66, null, s1, 0, s2                   // 000000005114: D5207C42 00090001
	v_lshlrev_b64 v[65:66], 2, v[65:66]                        // 00000000511C: D73C0041 00028282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005124: BF870091
	v_add_co_u32 v65, vcc_lo, s10, v65                         // 000000005128: D7006A41 0002820A
	v_add_co_ci_u32_e64 v66, null, s11, v66, vcc_lo            // 000000005130: D5207C42 01AA840B
	global_load_b32 v65, v[65:66], off offset:192              // 000000005138: DC5200C0 417C0041
	s_waitcnt vmcnt(0)                                         // 000000005140: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v65                           // 000000005144: 7C8282C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 000000005148: 8B7E6A7E
	s_cbranch_execz 11                                         // 00000000514C: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x2a7c>
	v_mad_u32_u24 v66, 0x48, v117, v115                        // 000000005150: D60B0042 05CEEAFF 00000048
	v_mad_u64_u32 v[68:69], null, 0xa00, v65, v[113:114]       // 00000000515C: D6FE7C44 05C682FF 00000A00
	ds_load_b64 v[66:67], v66                                  // 000000005168: D9D80000 42000042
	s_waitcnt lgkmcnt(0)                                       // 000000005170: BF89FC07
	global_store_b64 v[68:69], v[66:67], off                   // 000000005174: DC6E0000 007C4244
	s_or_b32 exec_lo, exec_lo, s0                              // 00000000517C: 8C7E007E
	v_dual_mul_f32 v65, 0xbfb8aa3b, v49 :: v_dual_mul_f32 v66, 0xbfb8aa3b, v50// 000000005180: C8C662FF 414264FF BFB8AA3B
	v_dual_mul_f32 v67, 0xbfb8aa3b, v51 :: v_dual_mul_f32 v68, 0xbfb8aa3b, v52// 00000000518C: C8C666FF 434468FF BFB8AA3B
	v_dual_mul_f32 v51, v51, v59 :: v_dual_mul_f32 v52, v52, v60// 000000005198: C8C67733 33347934
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_3)// 0000000051A0: BF870193
	v_exp_f32_e32 v65, v65                                     // 0000000051A4: 7E824B41
	v_exp_f32_e32 v66, v66                                     // 0000000051A8: 7E844B42
	v_mul_f32_e32 v49, v49, v57                                // 0000000051AC: 10627331
	v_exp_f32_e32 v57, v67                                     // 0000000051B0: 7E724B43
	s_waitcnt_vscnt null, 0x0                                  // 0000000051B4: BC7C0000
	s_barrier                                                  // 0000000051B8: BFBD0000
	buffer_gl0_inv                                             // 0000000051BC: E0AC0000 00000000
	s_or_b32 s0, s22, 64                                       // 0000000051C4: 8C00C016
	s_mov_b32 s1, exec_lo                                      // 0000000051C8: BE81007E
	v_dual_mul_f32 v50, v50, v58 :: v_dual_add_f32 v65, 1.0, v65// 0000000051CC: C8C87532 324082F2
	v_add_f32_e32 v66, 1.0, v66                                // 0000000051D4: 068484F2
	v_exp_f32_e32 v58, v68                                     // 0000000051D8: 7E744B44
	v_add_f32_e32 v57, 1.0, v57                                // 0000000051DC: 067272F2
	v_rcp_f32_e32 v65, v65                                     // 0000000051E0: 7E825541
	v_rcp_f32_e32 v60, v66                                     // 0000000051E4: 7E785542
	v_mul_f32_e32 v59, 0xbfb8aa3b, v53                         // 0000000051E8: 10766AFF BFB8AA3B
	s_delay_alu instid0(TRANS32_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000051F0: BF870117
	v_dual_mul_f32 v53, v53, v61 :: v_dual_add_f32 v58, 1.0, v58// 0000000051F4: C8C87B35 353A74F2
	v_exp_f32_e32 v59, v59                                     // 0000000051FC: 7E764B3B
	s_delay_alu instid0(TRANS32_DEP_3)                         // 000000005200: BF870007
	v_mul_f32_e32 v49, v49, v65                                // 000000005204: 10628331
	ds_store_b32 v116, v49                                     // 000000005208: D8340000 00003174
	v_dual_mul_f32 v49, v50, v60 :: v_dual_mul_f32 v60, 0xbfb8aa3b, v55// 000000005210: C8C67932 313C6EFF BFB8AA3B
	v_rcp_f32_e32 v57, v57                                     // 00000000521C: 7E725539
	v_rcp_f32_e32 v58, v58                                     // 000000005220: 7E74553A
	ds_store_b32 v116, v49 offset:8                            // 000000005224: D8340008 00003174
	v_add_f32_e32 v59, 1.0, v59                                // 00000000522C: 067676F2
	v_mul_f32_e32 v49, v51, v57                                // 000000005230: 10627333
	v_mul_f32_e32 v57, 0xbfb8aa3b, v56                         // 000000005234: 107270FF BFB8AA3B
	ds_store_b32 v116, v49 offset:16                           // 00000000523C: D8340010 00003174
	v_mul_f32_e32 v49, v52, v58                                // 000000005244: 10627534
	v_exp_f32_e32 v52, v57                                     // 000000005248: 7E684B39
	v_mul_f32_e32 v65, 0xbfb8aa3b, v54                         // 00000000524C: 10826CFF BFB8AA3B
	v_exp_f32_e32 v51, v60                                     // 000000005254: 7E664B3C
	v_rcp_f32_e32 v59, v59                                     // 000000005258: 7E76553B
	ds_store_b32 v116, v49 offset:24                           // 00000000525C: D8340018 00003174
	v_add_f32_e32 v52, 1.0, v52                                // 000000005264: 066868F2
	v_exp_f32_e32 v50, v65                                     // 000000005268: 7E644B41
	v_add_f32_e32 v51, 1.0, v51                                // 00000000526C: 066666F2
	v_mul_f32_e32 v49, v53, v59                                // 000000005270: 10627735
	v_mul_f32_e32 v53, v54, v62                                // 000000005274: 106A7D36
	v_rcp_f32_e32 v52, v52                                     // 000000005278: 7E685534
	v_rcp_f32_e32 v51, v51                                     // 00000000527C: 7E665533
	ds_store_b32 v116, v49 offset:32                           // 000000005280: D8340020 00003174
	v_add_f32_e32 v50, 1.0, v50                                // 000000005288: 066464F2
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(TRANS32_DEP_1)// 00000000528C: BF870291
	v_rcp_f32_e32 v50, v50                                     // 000000005290: 7E645532
	v_dual_mul_f32 v49, v53, v50 :: v_dual_mul_f32 v50, v55, v63// 000000005294: C8C66535 31327F37
	ds_store_b32 v116, v49 offset:40                           // 00000000529C: D8340028 00003174
	v_mul_f32_e32 v49, v50, v51                                // 0000000052A4: 10626732
	v_or_b32_e32 v51, s0, v0                                   // 0000000052A8: 38660000
	v_mul_f32_e32 v50, v56, v64                                // 0000000052AC: 10648138
	ds_store_b32 v116, v49 offset:48                           // 0000000052B0: D8340030 00003174
	v_mul_f32_e32 v49, v50, v52                                // 0000000052B8: 10626932
	ds_store_b32 v116, v49 offset:56                           // 0000000052BC: D8340038 00003174
	s_waitcnt lgkmcnt(0)                                       // 0000000052C4: BF89FC07
	s_barrier                                                  // 0000000052C8: BFBD0000
	buffer_gl0_inv                                             // 0000000052CC: E0AC0000 00000000
	v_cmpx_gt_i32_e64 s9, v51                                  // 0000000052D4: D4C4007E 00026609
	s_cbranch_execz 33                                         // 0000000052DC: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x2c64>
	s_ashr_i32 s2, s8, 31                                      // 0000000052E0: 86029F08
	s_ashr_i32 s3, s22, 31                                     // 0000000052E4: 86039F16
	s_add_u32 s4, s8, s22                                      // 0000000052E8: 80041608
	s_addc_u32 s2, s2, s3                                      // 0000000052EC: 82020302
	v_add_co_u32 v49, s3, s4, v0                               // 0000000052F0: D7000331 00020004
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000052F8: BF870091
	v_add_co_ci_u32_e64 v50, null, s2, 0, s3                   // 0000000052FC: D5207C32 000D0002
	v_lshlrev_b64 v[49:50], 2, v[49:50]                        // 000000005304: D73C0031 00026282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000000530C: BF870091
	v_add_co_u32 v49, vcc_lo, s10, v49                         // 000000005310: D7006A31 0002620A
	v_add_co_ci_u32_e64 v50, null, s11, v50, vcc_lo            // 000000005318: D5207C32 01AA640B
	global_load_b32 v49, v[49:50], off offset:256              // 000000005320: DC520100 317C0031
	s_waitcnt vmcnt(0)                                         // 000000005328: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v49                           // 00000000532C: 7C8262C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 000000005330: 8B7E6A7E
	s_cbranch_execz 11                                         // 000000005334: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x2c64>
	v_mad_u32_u24 v50, 0x48, v0, v115                          // 000000005338: D60B0032 05CE00FF 00000048
	v_mad_u64_u32 v[52:53], null, 0xa00, v49, v[113:114]       // 000000005344: D6FE7C34 05C662FF 00000A00
	ds_load_b64 v[50:51], v50                                  // 000000005350: D9D80000 32000032
	s_waitcnt lgkmcnt(0)                                       // 000000005358: BF89FC07
	global_store_b64 v[52:53], v[50:51], off                   // 00000000535C: DC6E0000 007C3234
	s_or_b32 exec_lo, exec_lo, s1                              // 000000005364: 8C7E017E
	v_or_b32_e32 v49, s0, v119                                 // 000000005368: 3862EE00
	s_mov_b32 s1, exec_lo                                      // 00000000536C: BE81007E
	s_delay_alu instid0(VALU_DEP_1)                            // 000000005370: BF870001
	v_cmpx_gt_i32_e64 s9, v49                                  // 000000005374: D4C4007E 00026209
	s_cbranch_execz 33                                         // 00000000537C: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x2d04>
	s_ashr_i32 s2, s8, 31                                      // 000000005380: 86029F08
	s_ashr_i32 s3, s22, 31                                     // 000000005384: 86039F16
	s_add_u32 s4, s8, s22                                      // 000000005388: 80041608
	s_addc_u32 s2, s2, s3                                      // 00000000538C: 82020302
	v_add_co_u32 v49, s3, s4, v119                             // 000000005390: D7000331 0002EE04
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005398: BF870091
	v_add_co_ci_u32_e64 v50, null, s2, 0, s3                   // 00000000539C: D5207C32 000D0002
	v_lshlrev_b64 v[49:50], 2, v[49:50]                        // 0000000053A4: D73C0031 00026282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000053AC: BF870091
	v_add_co_u32 v49, vcc_lo, s10, v49                         // 0000000053B0: D7006A31 0002620A
	v_add_co_ci_u32_e64 v50, null, s11, v50, vcc_lo            // 0000000053B8: D5207C32 01AA640B
	global_load_b32 v49, v[49:50], off offset:256              // 0000000053C0: DC520100 317C0031
	s_waitcnt vmcnt(0)                                         // 0000000053C8: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v49                           // 0000000053CC: 7C8262C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 0000000053D0: 8B7E6A7E
	s_cbranch_execz 11                                         // 0000000053D4: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x2d04>
	v_mad_u32_u24 v50, 0x48, v119, v115                        // 0000000053D8: D60B0032 05CEEEFF 00000048
	v_mad_u64_u32 v[52:53], null, 0xa00, v49, v[113:114]       // 0000000053E4: D6FE7C34 05C662FF 00000A00
	ds_load_b64 v[50:51], v50                                  // 0000000053F0: D9D80000 32000032
	s_waitcnt lgkmcnt(0)                                       // 0000000053F8: BF89FC07
	global_store_b64 v[52:53], v[50:51], off                   // 0000000053FC: DC6E0000 007C3234
	s_or_b32 exec_lo, exec_lo, s1                              // 000000005404: 8C7E017E
	v_or_b32_e32 v49, s0, v118                                 // 000000005408: 3862EC00
	s_mov_b32 s1, exec_lo                                      // 00000000540C: BE81007E
	s_delay_alu instid0(VALU_DEP_1)                            // 000000005410: BF870001
	v_cmpx_gt_i32_e64 s9, v49                                  // 000000005414: D4C4007E 00026209
	s_cbranch_execz 33                                         // 00000000541C: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x2da4>
	s_ashr_i32 s2, s8, 31                                      // 000000005420: 86029F08
	s_ashr_i32 s3, s22, 31                                     // 000000005424: 86039F16
	s_add_u32 s4, s8, s22                                      // 000000005428: 80041608
	s_addc_u32 s2, s2, s3                                      // 00000000542C: 82020302
	v_add_co_u32 v49, s3, s4, v118                             // 000000005430: D7000331 0002EC04
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005438: BF870091
	v_add_co_ci_u32_e64 v50, null, s2, 0, s3                   // 00000000543C: D5207C32 000D0002
	v_lshlrev_b64 v[49:50], 2, v[49:50]                        // 000000005444: D73C0031 00026282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000000544C: BF870091
	v_add_co_u32 v49, vcc_lo, s10, v49                         // 000000005450: D7006A31 0002620A
	v_add_co_ci_u32_e64 v50, null, s11, v50, vcc_lo            // 000000005458: D5207C32 01AA640B
	global_load_b32 v49, v[49:50], off offset:256              // 000000005460: DC520100 317C0031
	s_waitcnt vmcnt(0)                                         // 000000005468: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v49                           // 00000000546C: 7C8262C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 000000005470: 8B7E6A7E
	s_cbranch_execz 11                                         // 000000005474: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x2da4>
	v_mad_u32_u24 v50, 0x48, v118, v115                        // 000000005478: D60B0032 05CEECFF 00000048
	v_mad_u64_u32 v[52:53], null, 0xa00, v49, v[113:114]       // 000000005484: D6FE7C34 05C662FF 00000A00
	ds_load_b64 v[50:51], v50                                  // 000000005490: D9D80000 32000032
	s_waitcnt lgkmcnt(0)                                       // 000000005498: BF89FC07
	global_store_b64 v[52:53], v[50:51], off                   // 00000000549C: DC6E0000 007C3234
	s_or_b32 exec_lo, exec_lo, s1                              // 0000000054A4: 8C7E017E
	v_or_b32_e32 v49, s0, v117                                 // 0000000054A8: 3862EA00
	s_mov_b32 s0, exec_lo                                      // 0000000054AC: BE80007E
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000054B0: BF870001
	v_cmpx_gt_i32_e64 s9, v49                                  // 0000000054B4: D4C4007E 00026209
	s_cbranch_execz 33                                         // 0000000054BC: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x2e44>
	s_ashr_i32 s1, s8, 31                                      // 0000000054C0: 86019F08
	s_ashr_i32 s2, s22, 31                                     // 0000000054C4: 86029F16
	s_add_u32 s3, s8, s22                                      // 0000000054C8: 80031608
	s_addc_u32 s1, s1, s2                                      // 0000000054CC: 82010201
	v_add_co_u32 v49, s2, s3, v117                             // 0000000054D0: D7000231 0002EA03
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000054D8: BF870091
	v_add_co_ci_u32_e64 v50, null, s1, 0, s2                   // 0000000054DC: D5207C32 00090001
	v_lshlrev_b64 v[49:50], 2, v[49:50]                        // 0000000054E4: D73C0031 00026282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000054EC: BF870091
	v_add_co_u32 v49, vcc_lo, s10, v49                         // 0000000054F0: D7006A31 0002620A
	v_add_co_ci_u32_e64 v50, null, s11, v50, vcc_lo            // 0000000054F8: D5207C32 01AA640B
	global_load_b32 v49, v[49:50], off offset:256              // 000000005500: DC520100 317C0031
	s_waitcnt vmcnt(0)                                         // 000000005508: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v49                           // 00000000550C: 7C8262C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 000000005510: 8B7E6A7E
	s_cbranch_execz 11                                         // 000000005514: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x2e44>
	v_mad_u32_u24 v50, 0x48, v117, v115                        // 000000005518: D60B0032 05CEEAFF 00000048
	v_mad_u64_u32 v[52:53], null, 0xa00, v49, v[113:114]       // 000000005524: D6FE7C34 05C662FF 00000A00
	ds_load_b64 v[50:51], v50                                  // 000000005530: D9D80000 32000032
	s_waitcnt lgkmcnt(0)                                       // 000000005538: BF89FC07
	global_store_b64 v[52:53], v[50:51], off                   // 00000000553C: DC6E0000 007C3234
	s_or_b32 exec_lo, exec_lo, s0                              // 000000005544: 8C7E007E
	v_dual_mul_f32 v49, 0xbfb8aa3b, v33 :: v_dual_mul_f32 v50, 0xbfb8aa3b, v34// 000000005548: C8C642FF 313244FF BFB8AA3B
	v_dual_mul_f32 v51, 0xbfb8aa3b, v35 :: v_dual_mul_f32 v52, 0xbfb8aa3b, v36// 000000005554: C8C646FF 333448FF BFB8AA3B
	v_dual_mul_f32 v35, v35, v43 :: v_dual_mul_f32 v36, v36, v44// 000000005560: C8C65723 23245924
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_3)// 000000005568: BF870193
	v_exp_f32_e32 v49, v49                                     // 00000000556C: 7E624B31
	v_exp_f32_e32 v50, v50                                     // 000000005570: 7E644B32
	v_mul_f32_e32 v33, v33, v41                                // 000000005574: 10425321
	v_exp_f32_e32 v41, v51                                     // 000000005578: 7E524B33
	s_waitcnt_vscnt null, 0x0                                  // 00000000557C: BC7C0000
	s_barrier                                                  // 000000005580: BFBD0000
	buffer_gl0_inv                                             // 000000005584: E0AC0000 00000000
	s_or_b32 s0, s22, 0x50                                     // 00000000558C: 8C00FF16 00000050
	s_mov_b32 s1, exec_lo                                      // 000000005594: BE81007E
	v_dual_mul_f32 v34, v34, v42 :: v_dual_add_f32 v49, 1.0, v49// 000000005598: C8C85522 223062F2
	v_add_f32_e32 v50, 1.0, v50                                // 0000000055A0: 066464F2
	v_exp_f32_e32 v42, v52                                     // 0000000055A4: 7E544B34
	v_add_f32_e32 v41, 1.0, v41                                // 0000000055A8: 065252F2
	v_rcp_f32_e32 v49, v49                                     // 0000000055AC: 7E625531
	v_rcp_f32_e32 v44, v50                                     // 0000000055B0: 7E585532
	v_mul_f32_e32 v43, 0xbfb8aa3b, v37                         // 0000000055B4: 10564AFF BFB8AA3B
	s_delay_alu instid0(TRANS32_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000055BC: BF870117
	v_dual_mul_f32 v37, v37, v45 :: v_dual_add_f32 v42, 1.0, v42// 0000000055C0: C8C85B25 252A54F2
	v_exp_f32_e32 v43, v43                                     // 0000000055C8: 7E564B2B
	s_delay_alu instid0(TRANS32_DEP_3)                         // 0000000055CC: BF870007
	v_mul_f32_e32 v33, v33, v49                                // 0000000055D0: 10426321
	ds_store_b32 v116, v33                                     // 0000000055D4: D8340000 00002174
	v_dual_mul_f32 v33, v34, v44 :: v_dual_mul_f32 v44, 0xbfb8aa3b, v39// 0000000055DC: C8C65922 212C4EFF BFB8AA3B
	v_rcp_f32_e32 v41, v41                                     // 0000000055E8: 7E525529
	v_rcp_f32_e32 v42, v42                                     // 0000000055EC: 7E54552A
	ds_store_b32 v116, v33 offset:8                            // 0000000055F0: D8340008 00002174
	v_add_f32_e32 v43, 1.0, v43                                // 0000000055F8: 065656F2
	v_mul_f32_e32 v33, v35, v41                                // 0000000055FC: 10425323
	v_mul_f32_e32 v41, 0xbfb8aa3b, v40                         // 000000005600: 105250FF BFB8AA3B
	ds_store_b32 v116, v33 offset:16                           // 000000005608: D8340010 00002174
	v_mul_f32_e32 v33, v36, v42                                // 000000005610: 10425524
	v_exp_f32_e32 v36, v41                                     // 000000005614: 7E484B29
	v_mul_f32_e32 v49, 0xbfb8aa3b, v38                         // 000000005618: 10624CFF BFB8AA3B
	v_exp_f32_e32 v35, v44                                     // 000000005620: 7E464B2C
	v_rcp_f32_e32 v43, v43                                     // 000000005624: 7E56552B
	ds_store_b32 v116, v33 offset:24                           // 000000005628: D8340018 00002174
	v_add_f32_e32 v36, 1.0, v36                                // 000000005630: 064848F2
	v_exp_f32_e32 v34, v49                                     // 000000005634: 7E444B31
	v_add_f32_e32 v35, 1.0, v35                                // 000000005638: 064646F2
	v_mul_f32_e32 v33, v37, v43                                // 00000000563C: 10425725
	v_mul_f32_e32 v37, v38, v46                                // 000000005640: 104A5D26
	v_rcp_f32_e32 v36, v36                                     // 000000005644: 7E485524
	v_rcp_f32_e32 v35, v35                                     // 000000005648: 7E465523
	ds_store_b32 v116, v33 offset:32                           // 00000000564C: D8340020 00002174
	v_add_f32_e32 v34, 1.0, v34                                // 000000005654: 064444F2
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(TRANS32_DEP_1)// 000000005658: BF870291
	v_rcp_f32_e32 v34, v34                                     // 00000000565C: 7E445522
	v_dual_mul_f32 v33, v37, v34 :: v_dual_mul_f32 v34, v39, v47// 000000005660: C8C64525 21225F27
	ds_store_b32 v116, v33 offset:40                           // 000000005668: D8340028 00002174
	v_mul_f32_e32 v33, v34, v35                                // 000000005670: 10424722
	v_or_b32_e32 v35, s0, v0                                   // 000000005674: 38460000
	v_mul_f32_e32 v34, v40, v48                                // 000000005678: 10446128
	ds_store_b32 v116, v33 offset:48                           // 00000000567C: D8340030 00002174
	v_mul_f32_e32 v33, v34, v36                                // 000000005684: 10424922
	ds_store_b32 v116, v33 offset:56                           // 000000005688: D8340038 00002174
	s_waitcnt lgkmcnt(0)                                       // 000000005690: BF89FC07
	s_barrier                                                  // 000000005694: BFBD0000
	buffer_gl0_inv                                             // 000000005698: E0AC0000 00000000
	v_cmpx_gt_i32_e64 s9, v35                                  // 0000000056A0: D4C4007E 00024609
	s_cbranch_execz 33                                         // 0000000056A8: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x3030>
	s_ashr_i32 s2, s8, 31                                      // 0000000056AC: 86029F08
	s_ashr_i32 s3, s22, 31                                     // 0000000056B0: 86039F16
	s_add_u32 s4, s8, s22                                      // 0000000056B4: 80041608
	s_addc_u32 s2, s2, s3                                      // 0000000056B8: 82020302
	v_add_co_u32 v33, s3, s4, v0                               // 0000000056BC: D7000321 00020004
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000056C4: BF870091
	v_add_co_ci_u32_e64 v34, null, s2, 0, s3                   // 0000000056C8: D5207C22 000D0002
	v_lshlrev_b64 v[33:34], 2, v[33:34]                        // 0000000056D0: D73C0021 00024282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000056D8: BF870091
	v_add_co_u32 v33, vcc_lo, s10, v33                         // 0000000056DC: D7006A21 0002420A
	v_add_co_ci_u32_e64 v34, null, s11, v34, vcc_lo            // 0000000056E4: D5207C22 01AA440B
	global_load_b32 v33, v[33:34], off offset:320              // 0000000056EC: DC520140 217C0021
	s_waitcnt vmcnt(0)                                         // 0000000056F4: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v33                           // 0000000056F8: 7C8242C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 0000000056FC: 8B7E6A7E
	s_cbranch_execz 11                                         // 000000005700: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x3030>
	v_mad_u32_u24 v34, 0x48, v0, v115                          // 000000005704: D60B0022 05CE00FF 00000048
	v_mad_u64_u32 v[36:37], null, 0xa00, v33, v[113:114]       // 000000005710: D6FE7C24 05C642FF 00000A00
	ds_load_b64 v[34:35], v34                                  // 00000000571C: D9D80000 22000022
	s_waitcnt lgkmcnt(0)                                       // 000000005724: BF89FC07
	global_store_b64 v[36:37], v[34:35], off                   // 000000005728: DC6E0000 007C2224
	s_or_b32 exec_lo, exec_lo, s1                              // 000000005730: 8C7E017E
	v_add_nc_u32_e32 v33, s0, v119                             // 000000005734: 4A42EE00
	s_mov_b32 s1, exec_lo                                      // 000000005738: BE81007E
	s_delay_alu instid0(VALU_DEP_1)                            // 00000000573C: BF870001
	v_cmpx_gt_i32_e64 s9, v33                                  // 000000005740: D4C4007E 00024209
	s_cbranch_execz 33                                         // 000000005748: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x30d0>
	s_ashr_i32 s2, s8, 31                                      // 00000000574C: 86029F08
	s_ashr_i32 s3, s22, 31                                     // 000000005750: 86039F16
	s_add_u32 s4, s8, s22                                      // 000000005754: 80041608
	s_addc_u32 s2, s2, s3                                      // 000000005758: 82020302
	v_add_co_u32 v33, s3, s4, v119                             // 00000000575C: D7000321 0002EE04
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005764: BF870091
	v_add_co_ci_u32_e64 v34, null, s2, 0, s3                   // 000000005768: D5207C22 000D0002
	v_lshlrev_b64 v[33:34], 2, v[33:34]                        // 000000005770: D73C0021 00024282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005778: BF870091
	v_add_co_u32 v33, vcc_lo, s10, v33                         // 00000000577C: D7006A21 0002420A
	v_add_co_ci_u32_e64 v34, null, s11, v34, vcc_lo            // 000000005784: D5207C22 01AA440B
	global_load_b32 v33, v[33:34], off offset:320              // 00000000578C: DC520140 217C0021
	s_waitcnt vmcnt(0)                                         // 000000005794: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v33                           // 000000005798: 7C8242C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 00000000579C: 8B7E6A7E
	s_cbranch_execz 11                                         // 0000000057A0: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x30d0>
	v_mad_u32_u24 v34, 0x48, v119, v115                        // 0000000057A4: D60B0022 05CEEEFF 00000048
	v_mad_u64_u32 v[36:37], null, 0xa00, v33, v[113:114]       // 0000000057B0: D6FE7C24 05C642FF 00000A00
	ds_load_b64 v[34:35], v34                                  // 0000000057BC: D9D80000 22000022
	s_waitcnt lgkmcnt(0)                                       // 0000000057C4: BF89FC07
	global_store_b64 v[36:37], v[34:35], off                   // 0000000057C8: DC6E0000 007C2224
	s_or_b32 exec_lo, exec_lo, s1                              // 0000000057D0: 8C7E017E
	v_add_nc_u32_e32 v33, s0, v118                             // 0000000057D4: 4A42EC00
	s_mov_b32 s1, exec_lo                                      // 0000000057D8: BE81007E
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000057DC: BF870001
	v_cmpx_gt_i32_e64 s9, v33                                  // 0000000057E0: D4C4007E 00024209
	s_cbranch_execz 33                                         // 0000000057E8: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x3170>
	s_ashr_i32 s2, s8, 31                                      // 0000000057EC: 86029F08
	s_ashr_i32 s3, s22, 31                                     // 0000000057F0: 86039F16
	s_add_u32 s4, s8, s22                                      // 0000000057F4: 80041608
	s_addc_u32 s2, s2, s3                                      // 0000000057F8: 82020302
	v_add_co_u32 v33, s3, s4, v118                             // 0000000057FC: D7000321 0002EC04
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005804: BF870091
	v_add_co_ci_u32_e64 v34, null, s2, 0, s3                   // 000000005808: D5207C22 000D0002
	v_lshlrev_b64 v[33:34], 2, v[33:34]                        // 000000005810: D73C0021 00024282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005818: BF870091
	v_add_co_u32 v33, vcc_lo, s10, v33                         // 00000000581C: D7006A21 0002420A
	v_add_co_ci_u32_e64 v34, null, s11, v34, vcc_lo            // 000000005824: D5207C22 01AA440B
	global_load_b32 v33, v[33:34], off offset:320              // 00000000582C: DC520140 217C0021
	s_waitcnt vmcnt(0)                                         // 000000005834: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v33                           // 000000005838: 7C8242C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 00000000583C: 8B7E6A7E
	s_cbranch_execz 11                                         // 000000005840: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x3170>
	v_mad_u32_u24 v34, 0x48, v118, v115                        // 000000005844: D60B0022 05CEECFF 00000048
	v_mad_u64_u32 v[36:37], null, 0xa00, v33, v[113:114]       // 000000005850: D6FE7C24 05C642FF 00000A00
	ds_load_b64 v[34:35], v34                                  // 00000000585C: D9D80000 22000022
	s_waitcnt lgkmcnt(0)                                       // 000000005864: BF89FC07
	global_store_b64 v[36:37], v[34:35], off                   // 000000005868: DC6E0000 007C2224
	s_or_b32 exec_lo, exec_lo, s1                              // 000000005870: 8C7E017E
	v_add_nc_u32_e32 v33, s0, v117                             // 000000005874: 4A42EA00
	s_mov_b32 s0, exec_lo                                      // 000000005878: BE80007E
	s_delay_alu instid0(VALU_DEP_1)                            // 00000000587C: BF870001
	v_cmpx_gt_i32_e64 s9, v33                                  // 000000005880: D4C4007E 00024209
	s_cbranch_execz 33                                         // 000000005888: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x3210>
	s_ashr_i32 s1, s8, 31                                      // 00000000588C: 86019F08
	s_ashr_i32 s2, s22, 31                                     // 000000005890: 86029F16
	s_add_u32 s3, s8, s22                                      // 000000005894: 80031608
	s_addc_u32 s1, s1, s2                                      // 000000005898: 82010201
	v_add_co_u32 v33, s2, s3, v117                             // 00000000589C: D7000221 0002EA03
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000058A4: BF870091
	v_add_co_ci_u32_e64 v34, null, s1, 0, s2                   // 0000000058A8: D5207C22 00090001
	v_lshlrev_b64 v[33:34], 2, v[33:34]                        // 0000000058B0: D73C0021 00024282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000058B8: BF870091
	v_add_co_u32 v33, vcc_lo, s10, v33                         // 0000000058BC: D7006A21 0002420A
	v_add_co_ci_u32_e64 v34, null, s11, v34, vcc_lo            // 0000000058C4: D5207C22 01AA440B
	global_load_b32 v33, v[33:34], off offset:320              // 0000000058CC: DC520140 217C0021
	s_waitcnt vmcnt(0)                                         // 0000000058D4: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v33                           // 0000000058D8: 7C8242C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 0000000058DC: 8B7E6A7E
	s_cbranch_execz 11                                         // 0000000058E0: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x3210>
	v_mad_u32_u24 v34, 0x48, v117, v115                        // 0000000058E4: D60B0022 05CEEAFF 00000048
	v_mad_u64_u32 v[36:37], null, 0xa00, v33, v[113:114]       // 0000000058F0: D6FE7C24 05C642FF 00000A00
	ds_load_b64 v[34:35], v34                                  // 0000000058FC: D9D80000 22000022
	s_waitcnt lgkmcnt(0)                                       // 000000005904: BF89FC07
	global_store_b64 v[36:37], v[34:35], off                   // 000000005908: DC6E0000 007C2224
	s_or_b32 exec_lo, exec_lo, s0                              // 000000005910: 8C7E007E
	v_dual_mul_f32 v33, 0xbfb8aa3b, v17 :: v_dual_mul_f32 v34, 0xbfb8aa3b, v18// 000000005914: C8C622FF 212224FF BFB8AA3B
	v_dual_mul_f32 v35, 0xbfb8aa3b, v19 :: v_dual_mul_f32 v36, 0xbfb8aa3b, v20// 000000005920: C8C626FF 232428FF BFB8AA3B
	v_dual_mul_f32 v19, v19, v27 :: v_dual_mul_f32 v20, v20, v28// 00000000592C: C8C63713 13143914
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_3)// 000000005934: BF870193
	v_exp_f32_e32 v33, v33                                     // 000000005938: 7E424B21
	v_exp_f32_e32 v34, v34                                     // 00000000593C: 7E444B22
	v_mul_f32_e32 v17, v17, v25                                // 000000005940: 10223311
	v_exp_f32_e32 v25, v35                                     // 000000005944: 7E324B23
	s_waitcnt_vscnt null, 0x0                                  // 000000005948: BC7C0000
	s_barrier                                                  // 00000000594C: BFBD0000
	buffer_gl0_inv                                             // 000000005950: E0AC0000 00000000
	s_or_b32 s0, s22, 0x60                                     // 000000005958: 8C00FF16 00000060
	s_mov_b32 s1, exec_lo                                      // 000000005960: BE81007E
	v_dual_mul_f32 v18, v18, v26 :: v_dual_add_f32 v33, 1.0, v33// 000000005964: C8C83512 122042F2
	v_add_f32_e32 v34, 1.0, v34                                // 00000000596C: 064444F2
	v_exp_f32_e32 v26, v36                                     // 000000005970: 7E344B24
	v_add_f32_e32 v25, 1.0, v25                                // 000000005974: 063232F2
	v_rcp_f32_e32 v33, v33                                     // 000000005978: 7E425521
	v_rcp_f32_e32 v28, v34                                     // 00000000597C: 7E385522
	v_mul_f32_e32 v27, 0xbfb8aa3b, v21                         // 000000005980: 10362AFF BFB8AA3B
	s_delay_alu instid0(TRANS32_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)// 000000005988: BF870117
	v_dual_mul_f32 v21, v21, v29 :: v_dual_add_f32 v26, 1.0, v26// 00000000598C: C8C83B15 151A34F2
	v_exp_f32_e32 v27, v27                                     // 000000005994: 7E364B1B
	s_delay_alu instid0(TRANS32_DEP_3)                         // 000000005998: BF870007
	v_mul_f32_e32 v17, v17, v33                                // 00000000599C: 10224311
	ds_store_b32 v116, v17                                     // 0000000059A0: D8340000 00001174
	v_dual_mul_f32 v17, v18, v28 :: v_dual_mul_f32 v28, 0xbfb8aa3b, v23// 0000000059A8: C8C63912 111C2EFF BFB8AA3B
	v_rcp_f32_e32 v25, v25                                     // 0000000059B4: 7E325519
	v_rcp_f32_e32 v26, v26                                     // 0000000059B8: 7E34551A
	ds_store_b32 v116, v17 offset:8                            // 0000000059BC: D8340008 00001174
	v_add_f32_e32 v27, 1.0, v27                                // 0000000059C4: 063636F2
	v_mul_f32_e32 v17, v19, v25                                // 0000000059C8: 10223313
	v_mul_f32_e32 v25, 0xbfb8aa3b, v24                         // 0000000059CC: 103230FF BFB8AA3B
	ds_store_b32 v116, v17 offset:16                           // 0000000059D4: D8340010 00001174
	v_mul_f32_e32 v17, v20, v26                                // 0000000059DC: 10223514
	v_exp_f32_e32 v20, v25                                     // 0000000059E0: 7E284B19
	v_mul_f32_e32 v33, 0xbfb8aa3b, v22                         // 0000000059E4: 10422CFF BFB8AA3B
	v_exp_f32_e32 v19, v28                                     // 0000000059EC: 7E264B1C
	v_rcp_f32_e32 v27, v27                                     // 0000000059F0: 7E36551B
	ds_store_b32 v116, v17 offset:24                           // 0000000059F4: D8340018 00001174
	v_add_f32_e32 v20, 1.0, v20                                // 0000000059FC: 062828F2
	v_exp_f32_e32 v18, v33                                     // 000000005A00: 7E244B21
	v_add_f32_e32 v19, 1.0, v19                                // 000000005A04: 062626F2
	v_mul_f32_e32 v17, v21, v27                                // 000000005A08: 10223715
	v_mul_f32_e32 v21, v22, v30                                // 000000005A0C: 102A3D16
	v_rcp_f32_e32 v20, v20                                     // 000000005A10: 7E285514
	v_rcp_f32_e32 v19, v19                                     // 000000005A14: 7E265513
	ds_store_b32 v116, v17 offset:32                           // 000000005A18: D8340020 00001174
	v_add_f32_e32 v18, 1.0, v18                                // 000000005A20: 062424F2
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(TRANS32_DEP_1)// 000000005A24: BF870291
	v_rcp_f32_e32 v18, v18                                     // 000000005A28: 7E245512
	v_dual_mul_f32 v17, v21, v18 :: v_dual_mul_f32 v18, v23, v31// 000000005A2C: C8C62515 11123F17
	ds_store_b32 v116, v17 offset:40                           // 000000005A34: D8340028 00001174
	v_mul_f32_e32 v17, v18, v19                                // 000000005A3C: 10222712
	v_or_b32_e32 v19, s0, v0                                   // 000000005A40: 38260000
	v_mul_f32_e32 v18, v24, v32                                // 000000005A44: 10244118
	ds_store_b32 v116, v17 offset:48                           // 000000005A48: D8340030 00001174
	v_mul_f32_e32 v17, v18, v20                                // 000000005A50: 10222912
	ds_store_b32 v116, v17 offset:56                           // 000000005A54: D8340038 00001174
	s_waitcnt lgkmcnt(0)                                       // 000000005A5C: BF89FC07
	s_barrier                                                  // 000000005A60: BFBD0000
	buffer_gl0_inv                                             // 000000005A64: E0AC0000 00000000
	v_cmpx_gt_i32_e64 s9, v19                                  // 000000005A6C: D4C4007E 00022609
	s_cbranch_execz 33                                         // 000000005A74: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x33fc>
	s_ashr_i32 s2, s8, 31                                      // 000000005A78: 86029F08
	s_ashr_i32 s3, s22, 31                                     // 000000005A7C: 86039F16
	s_add_u32 s4, s8, s22                                      // 000000005A80: 80041608
	s_addc_u32 s2, s2, s3                                      // 000000005A84: 82020302
	v_add_co_u32 v17, s3, s4, v0                               // 000000005A88: D7000311 00020004
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005A90: BF870091
	v_add_co_ci_u32_e64 v18, null, s2, 0, s3                   // 000000005A94: D5207C12 000D0002
	v_lshlrev_b64 v[17:18], 2, v[17:18]                        // 000000005A9C: D73C0011 00022282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005AA4: BF870091
	v_add_co_u32 v17, vcc_lo, s10, v17                         // 000000005AA8: D7006A11 0002220A
	v_add_co_ci_u32_e64 v18, null, s11, v18, vcc_lo            // 000000005AB0: D5207C12 01AA240B
	global_load_b32 v17, v[17:18], off offset:384              // 000000005AB8: DC520180 117C0011
	s_waitcnt vmcnt(0)                                         // 000000005AC0: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v17                           // 000000005AC4: 7C8222C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 000000005AC8: 8B7E6A7E
	s_cbranch_execz 11                                         // 000000005ACC: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x33fc>
	v_mad_u32_u24 v18, 0x48, v0, v115                          // 000000005AD0: D60B0012 05CE00FF 00000048
	v_mad_u64_u32 v[20:21], null, 0xa00, v17, v[113:114]       // 000000005ADC: D6FE7C14 05C622FF 00000A00
	ds_load_b64 v[18:19], v18                                  // 000000005AE8: D9D80000 12000012
	s_waitcnt lgkmcnt(0)                                       // 000000005AF0: BF89FC07
	global_store_b64 v[20:21], v[18:19], off                   // 000000005AF4: DC6E0000 007C1214
	s_or_b32 exec_lo, exec_lo, s1                              // 000000005AFC: 8C7E017E
	v_or_b32_e32 v17, s0, v119                                 // 000000005B00: 3822EE00
	s_mov_b32 s1, exec_lo                                      // 000000005B04: BE81007E
	s_delay_alu instid0(VALU_DEP_1)                            // 000000005B08: BF870001
	v_cmpx_gt_i32_e64 s9, v17                                  // 000000005B0C: D4C4007E 00022209
	s_cbranch_execz 33                                         // 000000005B14: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x349c>
	s_ashr_i32 s2, s8, 31                                      // 000000005B18: 86029F08
	s_ashr_i32 s3, s22, 31                                     // 000000005B1C: 86039F16
	s_add_u32 s4, s8, s22                                      // 000000005B20: 80041608
	s_addc_u32 s2, s2, s3                                      // 000000005B24: 82020302
	v_add_co_u32 v17, s3, s4, v119                             // 000000005B28: D7000311 0002EE04
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005B30: BF870091
	v_add_co_ci_u32_e64 v18, null, s2, 0, s3                   // 000000005B34: D5207C12 000D0002
	v_lshlrev_b64 v[17:18], 2, v[17:18]                        // 000000005B3C: D73C0011 00022282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005B44: BF870091
	v_add_co_u32 v17, vcc_lo, s10, v17                         // 000000005B48: D7006A11 0002220A
	v_add_co_ci_u32_e64 v18, null, s11, v18, vcc_lo            // 000000005B50: D5207C12 01AA240B
	global_load_b32 v17, v[17:18], off offset:384              // 000000005B58: DC520180 117C0011
	s_waitcnt vmcnt(0)                                         // 000000005B60: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v17                           // 000000005B64: 7C8222C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 000000005B68: 8B7E6A7E
	s_cbranch_execz 11                                         // 000000005B6C: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x349c>
	v_mad_u32_u24 v18, 0x48, v119, v115                        // 000000005B70: D60B0012 05CEEEFF 00000048
	v_mad_u64_u32 v[20:21], null, 0xa00, v17, v[113:114]       // 000000005B7C: D6FE7C14 05C622FF 00000A00
	ds_load_b64 v[18:19], v18                                  // 000000005B88: D9D80000 12000012
	s_waitcnt lgkmcnt(0)                                       // 000000005B90: BF89FC07
	global_store_b64 v[20:21], v[18:19], off                   // 000000005B94: DC6E0000 007C1214
	s_or_b32 exec_lo, exec_lo, s1                              // 000000005B9C: 8C7E017E
	v_or_b32_e32 v17, s0, v118                                 // 000000005BA0: 3822EC00
	s_mov_b32 s1, exec_lo                                      // 000000005BA4: BE81007E
	s_delay_alu instid0(VALU_DEP_1)                            // 000000005BA8: BF870001
	v_cmpx_gt_i32_e64 s9, v17                                  // 000000005BAC: D4C4007E 00022209
	s_cbranch_execz 33                                         // 000000005BB4: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x353c>
	s_ashr_i32 s2, s8, 31                                      // 000000005BB8: 86029F08
	s_ashr_i32 s3, s22, 31                                     // 000000005BBC: 86039F16
	s_add_u32 s4, s8, s22                                      // 000000005BC0: 80041608
	s_addc_u32 s2, s2, s3                                      // 000000005BC4: 82020302
	v_add_co_u32 v17, s3, s4, v118                             // 000000005BC8: D7000311 0002EC04
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005BD0: BF870091
	v_add_co_ci_u32_e64 v18, null, s2, 0, s3                   // 000000005BD4: D5207C12 000D0002
	v_lshlrev_b64 v[17:18], 2, v[17:18]                        // 000000005BDC: D73C0011 00022282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005BE4: BF870091
	v_add_co_u32 v17, vcc_lo, s10, v17                         // 000000005BE8: D7006A11 0002220A
	v_add_co_ci_u32_e64 v18, null, s11, v18, vcc_lo            // 000000005BF0: D5207C12 01AA240B
	global_load_b32 v17, v[17:18], off offset:384              // 000000005BF8: DC520180 117C0011
	s_waitcnt vmcnt(0)                                         // 000000005C00: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v17                           // 000000005C04: 7C8222C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 000000005C08: 8B7E6A7E
	s_cbranch_execz 11                                         // 000000005C0C: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x353c>
	v_mad_u32_u24 v18, 0x48, v118, v115                        // 000000005C10: D60B0012 05CEECFF 00000048
	v_mad_u64_u32 v[20:21], null, 0xa00, v17, v[113:114]       // 000000005C1C: D6FE7C14 05C622FF 00000A00
	ds_load_b64 v[18:19], v18                                  // 000000005C28: D9D80000 12000012
	s_waitcnt lgkmcnt(0)                                       // 000000005C30: BF89FC07
	global_store_b64 v[20:21], v[18:19], off                   // 000000005C34: DC6E0000 007C1214
	s_or_b32 exec_lo, exec_lo, s1                              // 000000005C3C: 8C7E017E
	v_or_b32_e32 v17, s0, v117                                 // 000000005C40: 3822EA00
	s_mov_b32 s0, exec_lo                                      // 000000005C44: BE80007E
	s_delay_alu instid0(VALU_DEP_1)                            // 000000005C48: BF870001
	v_cmpx_gt_i32_e64 s9, v17                                  // 000000005C4C: D4C4007E 00022209
	s_cbranch_execz 33                                         // 000000005C54: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x35dc>
	s_ashr_i32 s1, s8, 31                                      // 000000005C58: 86019F08
	s_ashr_i32 s2, s22, 31                                     // 000000005C5C: 86029F16
	s_add_u32 s3, s8, s22                                      // 000000005C60: 80031608
	s_addc_u32 s1, s1, s2                                      // 000000005C64: 82010201
	v_add_co_u32 v17, s2, s3, v117                             // 000000005C68: D7000211 0002EA03
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005C70: BF870091
	v_add_co_ci_u32_e64 v18, null, s1, 0, s2                   // 000000005C74: D5207C12 00090001
	v_lshlrev_b64 v[17:18], 2, v[17:18]                        // 000000005C7C: D73C0011 00022282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005C84: BF870091
	v_add_co_u32 v17, vcc_lo, s10, v17                         // 000000005C88: D7006A11 0002220A
	v_add_co_ci_u32_e64 v18, null, s11, v18, vcc_lo            // 000000005C90: D5207C12 01AA240B
	global_load_b32 v17, v[17:18], off offset:384              // 000000005C98: DC520180 117C0011
	s_waitcnt vmcnt(0)                                         // 000000005CA0: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v17                           // 000000005CA4: 7C8222C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 000000005CA8: 8B7E6A7E
	s_cbranch_execz 11                                         // 000000005CAC: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x35dc>
	v_mad_u32_u24 v18, 0x48, v117, v115                        // 000000005CB0: D60B0012 05CEEAFF 00000048
	v_mad_u64_u32 v[20:21], null, 0xa00, v17, v[113:114]       // 000000005CBC: D6FE7C14 05C622FF 00000A00
	ds_load_b64 v[18:19], v18                                  // 000000005CC8: D9D80000 12000012
	s_waitcnt lgkmcnt(0)                                       // 000000005CD0: BF89FC07
	global_store_b64 v[20:21], v[18:19], off                   // 000000005CD4: DC6E0000 007C1214
	s_or_b32 exec_lo, exec_lo, s0                              // 000000005CDC: 8C7E007E
	v_dual_mul_f32 v17, 0xbfb8aa3b, v1 :: v_dual_mul_f32 v18, 0xbfb8aa3b, v2// 000000005CE0: C8C602FF 111204FF BFB8AA3B
	v_dual_mul_f32 v19, 0xbfb8aa3b, v3 :: v_dual_mul_f32 v20, 0xbfb8aa3b, v4// 000000005CEC: C8C606FF 131408FF BFB8AA3B
	v_dual_mul_f32 v3, v3, v11 :: v_dual_mul_f32 v4, v4, v12   // 000000005CF8: C8C61703 03041904
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_3)// 000000005D00: BF870193
	v_exp_f32_e32 v17, v17                                     // 000000005D04: 7E224B11
	v_exp_f32_e32 v18, v18                                     // 000000005D08: 7E244B12
	v_mul_f32_e32 v1, v1, v9                                   // 000000005D0C: 10021301
	v_exp_f32_e32 v9, v19                                      // 000000005D10: 7E124B13
	s_waitcnt_vscnt null, 0x0                                  // 000000005D14: BC7C0000
	s_barrier                                                  // 000000005D18: BFBD0000
	buffer_gl0_inv                                             // 000000005D1C: E0AC0000 00000000
	s_or_b32 s0, s22, 0x70                                     // 000000005D24: 8C00FF16 00000070
	s_mov_b32 s1, exec_lo                                      // 000000005D2C: BE81007E
	v_dual_mul_f32 v2, v2, v10 :: v_dual_add_f32 v17, 1.0, v17 // 000000005D30: C8C81502 021022F2
	v_add_f32_e32 v18, 1.0, v18                                // 000000005D38: 062424F2
	v_exp_f32_e32 v10, v20                                     // 000000005D3C: 7E144B14
	v_add_f32_e32 v9, 1.0, v9                                  // 000000005D40: 061212F2
	v_rcp_f32_e32 v17, v17                                     // 000000005D44: 7E225511
	v_rcp_f32_e32 v12, v18                                     // 000000005D48: 7E185512
	v_mul_f32_e32 v11, 0xbfb8aa3b, v5                          // 000000005D4C: 10160AFF BFB8AA3B
	s_delay_alu instid0(TRANS32_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)// 000000005D54: BF870117
	v_dual_mul_f32 v5, v5, v13 :: v_dual_add_f32 v10, 1.0, v10 // 000000005D58: C8C81B05 050A14F2
	v_exp_f32_e32 v11, v11                                     // 000000005D60: 7E164B0B
	s_delay_alu instid0(TRANS32_DEP_3)                         // 000000005D64: BF870007
	v_mul_f32_e32 v1, v1, v17                                  // 000000005D68: 10022301
	ds_store_b32 v116, v1                                      // 000000005D6C: D8340000 00000174
	v_dual_mul_f32 v1, v2, v12 :: v_dual_mul_f32 v12, 0xbfb8aa3b, v7// 000000005D74: C8C61902 010C0EFF BFB8AA3B
	v_rcp_f32_e32 v9, v9                                       // 000000005D80: 7E125509
	v_rcp_f32_e32 v10, v10                                     // 000000005D84: 7E14550A
	ds_store_b32 v116, v1 offset:8                             // 000000005D88: D8340008 00000174
	v_add_f32_e32 v11, 1.0, v11                                // 000000005D90: 061616F2
	v_mul_f32_e32 v1, v3, v9                                   // 000000005D94: 10021303
	v_mul_f32_e32 v9, 0xbfb8aa3b, v8                           // 000000005D98: 101210FF BFB8AA3B
	ds_store_b32 v116, v1 offset:16                            // 000000005DA0: D8340010 00000174
	v_mul_f32_e32 v1, v4, v10                                  // 000000005DA8: 10021504
	v_exp_f32_e32 v4, v9                                       // 000000005DAC: 7E084B09
	v_mul_f32_e32 v17, 0xbfb8aa3b, v6                          // 000000005DB0: 10220CFF BFB8AA3B
	v_exp_f32_e32 v3, v12                                      // 000000005DB8: 7E064B0C
	v_rcp_f32_e32 v11, v11                                     // 000000005DBC: 7E16550B
	ds_store_b32 v116, v1 offset:24                            // 000000005DC0: D8340018 00000174
	v_add_f32_e32 v4, 1.0, v4                                  // 000000005DC8: 060808F2
	v_exp_f32_e32 v2, v17                                      // 000000005DCC: 7E044B11
	v_add_f32_e32 v3, 1.0, v3                                  // 000000005DD0: 060606F2
	v_mul_f32_e32 v1, v5, v11                                  // 000000005DD4: 10021705
	v_mul_f32_e32 v5, v6, v14                                  // 000000005DD8: 100A1D06
	v_rcp_f32_e32 v4, v4                                       // 000000005DDC: 7E085504
	v_rcp_f32_e32 v3, v3                                       // 000000005DE0: 7E065503
	ds_store_b32 v116, v1 offset:32                            // 000000005DE4: D8340020 00000174
	v_add_f32_e32 v2, 1.0, v2                                  // 000000005DEC: 060404F2
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(TRANS32_DEP_1)// 000000005DF0: BF870291
	v_rcp_f32_e32 v2, v2                                       // 000000005DF4: 7E045502
	v_dual_mul_f32 v1, v5, v2 :: v_dual_mul_f32 v2, v7, v15    // 000000005DF8: C8C60505 01021F07
	ds_store_b32 v116, v1 offset:40                            // 000000005E00: D8340028 00000174
	v_mul_f32_e32 v1, v2, v3                                   // 000000005E08: 10020702
	v_or_b32_e32 v3, s0, v0                                    // 000000005E0C: 38060000
	v_mul_f32_e32 v2, v8, v16                                  // 000000005E10: 10042108
	ds_store_b32 v116, v1 offset:48                            // 000000005E14: D8340030 00000174
	v_mul_f32_e32 v1, v2, v4                                   // 000000005E1C: 10020902
	ds_store_b32 v116, v1 offset:56                            // 000000005E20: D8340038 00000174
	s_waitcnt lgkmcnt(0)                                       // 000000005E28: BF89FC07
	s_barrier                                                  // 000000005E2C: BFBD0000
	buffer_gl0_inv                                             // 000000005E30: E0AC0000 00000000
	v_cmpx_gt_i32_e64 s9, v3                                   // 000000005E38: D4C4007E 00020609
	s_cbranch_execz 33                                         // 000000005E40: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x37c8>
	s_ashr_i32 s2, s8, 31                                      // 000000005E44: 86029F08
	s_ashr_i32 s3, s22, 31                                     // 000000005E48: 86039F16
	s_add_u32 s4, s8, s22                                      // 000000005E4C: 80041608
	s_addc_u32 s2, s2, s3                                      // 000000005E50: 82020302
	v_add_co_u32 v1, s3, s4, v0                                // 000000005E54: D7000301 00020004
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005E5C: BF870091
	v_add_co_ci_u32_e64 v2, null, s2, 0, s3                    // 000000005E60: D5207C02 000D0002
	v_lshlrev_b64 v[1:2], 2, v[1:2]                            // 000000005E68: D73C0001 00020282
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005E70: BF870091
	v_add_co_u32 v1, vcc_lo, s10, v1                           // 000000005E74: D7006A01 0002020A
	v_add_co_ci_u32_e64 v2, null, s11, v2, vcc_lo              // 000000005E7C: D5207C02 01AA040B
	global_load_b32 v1, v[1:2], off offset:448                 // 000000005E84: DC5201C0 017C0001
	s_waitcnt vmcnt(0)                                         // 000000005E8C: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v1                            // 000000005E90: 7C8202C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 000000005E94: 8B7E6A7E
	s_cbranch_execz 11                                         // 000000005E98: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x37c8>
	v_mad_u32_u24 v0, 0x48, v0, v115                           // 000000005E9C: D60B0000 05CE00FF 00000048
	ds_load_b64 v[2:3], v0                                     // 000000005EA8: D9D80000 02000000
	v_mad_u64_u32 v[0:1], null, 0xa00, v1, v[113:114]          // 000000005EB0: D6FE7C00 05C602FF 00000A00
	s_waitcnt lgkmcnt(0)                                       // 000000005EBC: BF89FC07
	global_store_b64 v[0:1], v[2:3], off                       // 000000005EC0: DC6E0000 007C0200
	s_or_b32 exec_lo, exec_lo, s1                              // 000000005EC8: 8C7E017E
	v_add_nc_u32_e32 v0, s0, v119                              // 000000005ECC: 4A00EE00
	s_mov_b32 s1, exec_lo                                      // 000000005ED0: BE81007E
	s_delay_alu instid0(VALU_DEP_1)                            // 000000005ED4: BF870001
	v_cmpx_gt_i32_e64 s9, v0                                   // 000000005ED8: D4C4007E 00020009
	s_cbranch_execz 33                                         // 000000005EE0: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x3868>
	s_ashr_i32 s2, s8, 31                                      // 000000005EE4: 86029F08
	s_ashr_i32 s3, s22, 31                                     // 000000005EE8: 86039F16
	s_add_u32 s4, s8, s22                                      // 000000005EEC: 80041608
	s_addc_u32 s2, s2, s3                                      // 000000005EF0: 82020302
	v_add_co_u32 v0, s3, s4, v119                              // 000000005EF4: D7000300 0002EE04
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005EFC: BF870091
	v_add_co_ci_u32_e64 v1, null, s2, 0, s3                    // 000000005F00: D5207C01 000D0002
	v_lshlrev_b64 v[0:1], 2, v[0:1]                            // 000000005F08: D73C0000 00020082
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005F10: BF870091
	v_add_co_u32 v0, vcc_lo, s10, v0                           // 000000005F14: D7006A00 0002000A
	v_add_co_ci_u32_e64 v1, null, s11, v1, vcc_lo              // 000000005F1C: D5207C01 01AA020B
	global_load_b32 v0, v[0:1], off offset:448                 // 000000005F24: DC5201C0 007C0000
	s_waitcnt vmcnt(0)                                         // 000000005F2C: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v0                            // 000000005F30: 7C8200C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 000000005F34: 8B7E6A7E
	s_cbranch_execz 11                                         // 000000005F38: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x3868>
	v_mad_u32_u24 v1, 0x48, v119, v115                         // 000000005F3C: D60B0001 05CEEEFF 00000048
	v_mad_u64_u32 v[3:4], null, 0xa00, v0, v[113:114]          // 000000005F48: D6FE7C03 05C600FF 00000A00
	ds_load_b64 v[1:2], v1                                     // 000000005F54: D9D80000 01000001
	s_waitcnt lgkmcnt(0)                                       // 000000005F5C: BF89FC07
	global_store_b64 v[3:4], v[1:2], off                       // 000000005F60: DC6E0000 007C0103
	s_or_b32 exec_lo, exec_lo, s1                              // 000000005F68: 8C7E017E
	v_add_nc_u32_e32 v0, s0, v118                              // 000000005F6C: 4A00EC00
	s_mov_b32 s1, exec_lo                                      // 000000005F70: BE81007E
	s_delay_alu instid0(VALU_DEP_1)                            // 000000005F74: BF870001
	v_cmpx_gt_i32_e64 s9, v0                                   // 000000005F78: D4C4007E 00020009
	s_cbranch_execz 33                                         // 000000005F80: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x3908>
	s_ashr_i32 s2, s8, 31                                      // 000000005F84: 86029F08
	s_ashr_i32 s3, s22, 31                                     // 000000005F88: 86039F16
	s_add_u32 s4, s8, s22                                      // 000000005F8C: 80041608
	s_addc_u32 s2, s2, s3                                      // 000000005F90: 82020302
	v_add_co_u32 v0, s3, s4, v118                              // 000000005F94: D7000300 0002EC04
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005F9C: BF870091
	v_add_co_ci_u32_e64 v1, null, s2, 0, s3                    // 000000005FA0: D5207C01 000D0002
	v_lshlrev_b64 v[0:1], 2, v[0:1]                            // 000000005FA8: D73C0000 00020082
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000005FB0: BF870091
	v_add_co_u32 v0, vcc_lo, s10, v0                           // 000000005FB4: D7006A00 0002000A
	v_add_co_ci_u32_e64 v1, null, s11, v1, vcc_lo              // 000000005FBC: D5207C01 01AA020B
	global_load_b32 v0, v[0:1], off offset:448                 // 000000005FC4: DC5201C0 007C0000
	s_waitcnt vmcnt(0)                                         // 000000005FCC: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v0                            // 000000005FD0: 7C8200C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 000000005FD4: 8B7E6A7E
	s_cbranch_execz 11                                         // 000000005FD8: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x3908>
	v_mad_u32_u24 v1, 0x48, v118, v115                         // 000000005FDC: D60B0001 05CEECFF 00000048
	v_mad_u64_u32 v[3:4], null, 0xa00, v0, v[113:114]          // 000000005FE8: D6FE7C03 05C600FF 00000A00
	ds_load_b64 v[1:2], v1                                     // 000000005FF4: D9D80000 01000001
	s_waitcnt lgkmcnt(0)                                       // 000000005FFC: BF89FC07
	global_store_b64 v[3:4], v[1:2], off                       // 000000006000: DC6E0000 007C0103
	s_or_b32 exec_lo, exec_lo, s1                              // 000000006008: 8C7E017E
	v_add_nc_u32_e32 v0, s0, v117                              // 00000000600C: 4A00EA00
	s_mov_b32 s0, exec_lo                                      // 000000006010: BE80007E
	s_delay_alu instid0(VALU_DEP_1)                            // 000000006014: BF870001
	v_cmpx_gt_i32_e64 s9, v0                                   // 000000006018: D4C4007E 00020009
	s_cbranch_execz 33                                         // 000000006020: BFA50021 <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x39a8>
	s_ashr_i32 s1, s8, 31                                      // 000000006024: 86019F08
	s_ashr_i32 s2, s22, 31                                     // 000000006028: 86029F16
	s_add_u32 s3, s8, s22                                      // 00000000602C: 80031608
	s_addc_u32 s1, s1, s2                                      // 000000006030: 82010201
	v_add_co_u32 v0, s2, s3, v117                              // 000000006034: D7000200 0002EA03
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000000603C: BF870091
	v_add_co_ci_u32_e64 v1, null, s1, 0, s2                    // 000000006040: D5207C01 00090001
	v_lshlrev_b64 v[0:1], 2, v[0:1]                            // 000000006048: D73C0000 00020082
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000006050: BF870091
	v_add_co_u32 v0, vcc_lo, s10, v0                           // 000000006054: D7006A00 0002000A
	v_add_co_ci_u32_e64 v1, null, s11, v1, vcc_lo              // 00000000605C: D5207C01 01AA020B
	global_load_b32 v0, v[0:1], off offset:448                 // 000000006064: DC5201C0 007C0000
	s_waitcnt vmcnt(0)                                         // 00000000606C: BF8903F7
	v_cmp_lt_i32_e32 vcc_lo, -1, v0                            // 000000006070: 7C8200C1
	s_and_b32 exec_lo, exec_lo, vcc_lo                         // 000000006074: 8B7E6A7E
	s_cbranch_execz 11                                         // 000000006078: BFA5000B <_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_+0x39a8>
	v_mad_u32_u24 v1, 0x48, v117, v115                         // 00000000607C: D60B0001 05CEEAFF 00000048
	v_mad_u64_u32 v[3:4], null, 0xa00, v0, v[113:114]          // 000000006088: D6FE7C03 05C600FF 00000A00
	ds_load_b64 v[1:2], v1                                     // 000000006094: D9D80000 01000001
	s_waitcnt lgkmcnt(0)                                       // 00000000609C: BF89FC07
	global_store_b64 v[3:4], v[1:2], off                       // 0000000060A0: DC6E0000 007C0103
	s_or_b32 exec_lo, exec_lo, s0                              // 0000000060A8: 8C7E007E
	s_waitcnt_vscnt null, 0x0                                  // 0000000060AC: BC7C0000
	s_barrier                                                  // 0000000060B0: BFBD0000
	buffer_gl0_inv                                             // 0000000060B4: E0AC0000 00000000
	s_endpgm                                                   // 0000000060BC: BFB00000
