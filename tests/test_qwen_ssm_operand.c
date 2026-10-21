/* SPDX-License-Identifier: MIT */
#include "lie/qwen_ssm_operand.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>
#define CHECK(x) do { if(!(x)){fprintf(stderr,"SSM operand line %d: %s\n",__LINE__,#x);return 1;} } while(0)
int main(void) {
    lie_qwen_ssm_operand_plan p,old;
    memset(&p,0xa5,sizeof p);old=p;
    CHECK(!lie_qwen_ssm_operand_plan_make(16384,2560,83886079,&p));
    CHECK(!memcmp(&p,&old,sizeof p));
    CHECK(!lie_qwen_ssm_operand_plan_make(16383,2560,SIZE_MAX,&p));
    CHECK(!lie_qwen_ssm_operand_plan_make(16384,2559,SIZE_MAX,&p));
    CHECK(!lie_qwen_ssm_operand_plan_make(SIZE_MAX,2560,SIZE_MAX,&p));
    CHECK(!lie_qwen_ssm_operand_plan_make(16384,2560,SIZE_MAX,NULL));
    CHECK(!memcmp(&p,&old,sizeof p));
    CHECK(lie_qwen_ssm_operand_plan_make(16384,2560,83886080,&p));
    CHECK(p.source_bytes==16384u*80u*34u&&p.operand_bytes==16384u*2560u*2u);
    CHECK(lie_qwen_ssm_operand_plan_valid(&p));
#define BAD_FIELD(field) do {old=p; ++old.field;CHECK(!lie_qwen_ssm_operand_plan_valid(&old));} while(0)
    BAD_FIELD(abi_version);BAD_FIELD(m);BAD_FIELD(k);BAD_FIELD(blocks);
    BAD_FIELD(pack_grid);BAD_FIELD(source_bytes);BAD_FIELD(operand_bytes);
#undef BAD_FIELD
    CHECK(!lie_qwen_ssm_operand_plan_valid(NULL));
    const void *source=(const void *)(uintptr_t)0x10000000;
    void *operand=(void *)(uintptr_t)0x20000000;
    CHECK(lie_qwen_ssm_operand_pack_valid(source,p.source_bytes,operand,p.operand_bytes,&p));
    CHECK(!lie_qwen_ssm_operand_pack_valid(source,p.source_bytes-1,operand,p.operand_bytes,&p));
    CHECK(!lie_qwen_ssm_operand_pack_valid(source,p.source_bytes,operand,p.operand_bytes-1,&p));
    CHECK(!lie_qwen_ssm_operand_pack_valid(source,p.source_bytes,(void *)source,p.operand_bytes,&p));
    CHECK(!lie_qwen_ssm_operand_pack_valid(source,p.source_bytes,(void *)(uintptr_t)0x20000001,p.operand_bytes,&p));
    CHECK(!lie_qwen_ssm_operand_pack_valid(NULL,p.source_bytes,operand,p.operand_bytes,&p));
    CHECK(!lie_qwen_ssm_operand_pack_valid((const void *)(UINTPTR_MAX-1),p.source_bytes,operand,p.operand_bytes,&p));
    lie_qwen_ssm_operand_io io={.operand=operand,.input=(void *)(uintptr_t)0x30000000,
      .conv_weights=(void *)(uintptr_t)0x40000000,.history=(void *)(uintptr_t)0x50000000,
      .qkv=(void *)(uintptr_t)0x60000000,.convolved=(void *)(uintptr_t)0x70000000,
      .operand_bytes=p.operand_bytes,.input_bytes=2049u*2560u*2,
      .conv_bytes=10240u*4*4,.history_bytes=10240u*3*4,
      .qkv_bytes=2049u*16384u*4,.convolved_bytes=2049u*10240u*4,.rows=2049};
    const lie_qwen_ssm_operand_io valid=io;
    for(unsigned n=1024;n<=2049;++n){io.rows=n;CHECK(lie_qwen_ssm_operand_io_valid(&io,&p));}
    io=valid;
#define BAD_SPAN(field,bytes) do {io=valid;io.field=NULL;CHECK(!lie_qwen_ssm_operand_io_valid(&io,&p));io=valid;io.bytes=0;CHECK(!lie_qwen_ssm_operand_io_valid(&io,&p));} while(0)
    BAD_SPAN(operand,operand_bytes);BAD_SPAN(input,input_bytes);
    BAD_SPAN(conv_weights,conv_bytes);BAD_SPAN(history,history_bytes);
    BAD_SPAN(qkv,qkv_bytes);BAD_SPAN(convolved,convolved_bytes);
#undef BAD_SPAN
    io=valid;io.qkv_bytes--;CHECK(!lie_qwen_ssm_operand_io_valid(&io,&p));
    io=valid;io.input=io.operand;CHECK(!lie_qwen_ssm_operand_io_valid(&io,&p));
    io=valid;io.convolved=io.qkv;CHECK(!lie_qwen_ssm_operand_io_valid(&io,&p));
    io=valid;io.rows=1023;CHECK(!lie_qwen_ssm_operand_io_valid(&io,&p));
    io.rows=0;CHECK(!lie_qwen_ssm_operand_io_valid(&io,&p));
    io.rows=(uint32_t)INT_MAX+1u;CHECK(!lie_qwen_ssm_operand_io_valid(&io,&p));
    CHECK(!lie_qwen_ssm_operand_io_valid(NULL,&p));
    lie_qwen_q8_planar_plan planar;
    CHECK(lie_qwen_q8_planar_plan_make(16384,2560,SIZE_MAX,&planar));
    io=valid;io.operand_bytes=planar.mirror_bytes;
    CHECK(lie_qwen_ssm_planar_io_valid(&io,&planar));
    CHECK(planar.mirror_bytes==44564480 && planar.codes_bytes==41943040 &&
      planar.scales_bytes==2621440);
    io.operand_bytes--;CHECK(!lie_qwen_ssm_planar_io_valid(&io,&planar));
    io=valid;io.operand_bytes=planar.mirror_bytes;io.input=io.operand;
    CHECK(!lie_qwen_ssm_planar_io_valid(&io,&planar));
    io=valid;io.operand_bytes=planar.mirror_bytes;io.operand=(void *)(uintptr_t)0x20000004;
    CHECK(!lie_qwen_ssm_planar_io_valid(&io,&planar));
    io=valid;io.operand_bytes=planar.mirror_bytes;io.rows=1023;
    CHECK(!lie_qwen_ssm_planar_io_valid(&io,&planar));
    CHECK(!lie_qwen_ssm_planar_io_valid(NULL,&planar));
    CHECK(!lie_qwen_ssm_planar_io_valid(&valid,NULL));
    CHECK(lie_qwen_q8_planar_plan_make(2560,6144,SIZE_MAX,&planar));
    CHECK(!lie_qwen_ssm_planar_io_valid(&valid,&planar));
    lie_qwen_ssm_panel_plan panel,saved;
    memset(&panel,0xa5,sizeof panel);saved=panel;
    CHECK(!lie_qwen_ssm_panel_plan_make(16384,2560,44564479,&panel));
    CHECK(!lie_qwen_ssm_panel_plan_make(16383,2560,SIZE_MAX,&panel));
    CHECK(!lie_qwen_ssm_panel_plan_make(16384,2528,SIZE_MAX,&panel));
    CHECK(!lie_qwen_ssm_panel_plan_make(SIZE_MAX,2560,SIZE_MAX,&panel));
    CHECK(!lie_qwen_ssm_panel_plan_make(16384,2560,SIZE_MAX,NULL));
    CHECK(!memcmp(&panel,&saved,sizeof panel));
    CHECK(lie_qwen_ssm_panel_plan_make(16384,2560,44564480,&panel));
    CHECK(panel.panel_blocks==8&&panel.panel_bytes==272&&
      panel.mirror_bytes==panel.source_bytes&&panel.blocks%8==0);
#define BAD_PANEL(field) do {saved=panel;++saved.field;CHECK(!lie_qwen_ssm_panel_plan_valid(&saved));} while(0)
    BAD_PANEL(abi_version);BAD_PANEL(m);BAD_PANEL(k);BAD_PANEL(blocks);
    BAD_PANEL(pack_grid);BAD_PANEL(panel_blocks);BAD_PANEL(panel_bytes);
    BAD_PANEL(source_bytes);BAD_PANEL(mirror_bytes);
#undef BAD_PANEL
    CHECK(!lie_qwen_ssm_panel_plan_valid(NULL));
    CHECK(lie_qwen_ssm_panel_pack_valid(source,panel.source_bytes,
      operand,panel.mirror_bytes,&panel));
    CHECK(!lie_qwen_ssm_panel_pack_valid(source,panel.source_bytes-1,
      operand,panel.mirror_bytes,&panel));
    CHECK(!lie_qwen_ssm_panel_pack_valid(source,panel.source_bytes,
      operand,panel.mirror_bytes-1,&panel));
    CHECK(!lie_qwen_ssm_panel_pack_valid(source,panel.source_bytes,
      (void*)source,panel.mirror_bytes,&panel));
    CHECK(!lie_qwen_ssm_panel_pack_valid(source,panel.source_bytes,
      (void*)((uintptr_t)operand+2),panel.mirror_bytes,&panel));
    CHECK(!lie_qwen_ssm_panel_pack_valid((void*)(UINTPTR_MAX-1),panel.source_bytes,
      operand,panel.mirror_bytes,&panel));
    io=valid;io.operand_bytes=panel.mirror_bytes;
    CHECK(lie_qwen_ssm_panel_io_valid(&io,&panel));
    io.operand_bytes--;CHECK(!lie_qwen_ssm_panel_io_valid(&io,&panel));
    io=valid;io.operand_bytes=panel.mirror_bytes;io.input=io.operand;
    CHECK(!lie_qwen_ssm_panel_io_valid(&io,&panel));
    CHECK(!lie_qwen_ssm_panel_io_valid(NULL,&panel));
    CHECK(!lie_qwen_ssm_panel_io_valid(&valid,NULL));
    // Every panel byte is owned exactly once; codes are16-byte aligned.
    unsigned char mapped[272]={0};
    for(unsigned b=0;b<8;++b){
      CHECK((16+32*b)%16==0);
      for(unsigned i=0;i<2;++i)CHECK(mapped[2*b+i]++==0);
      for(unsigned i=0;i<32;++i)CHECK(mapped[16+32*b+i]++==0);
    }
    for(unsigned i=0;i<272;++i)CHECK(mapped[i]==1);
    puts("SSM operand budget/span/shape, planar and panel binding contracts passed");return 0;
}
