/* SPDX-License-Identifier: MIT */
/* Host-only launch rejection; not GPU arithmetic or performance evidence. */
#include "ssm-row-serial-probe.h"
#include <assert.h>
#include <stdalign.h>
#include <stdio.h>

int main(void) {
  alignas(16) unsigned char data[32]={0};
  const void *p[6]={data,data,data,data,data,data};
  lie_qwen_f16_projection_plan plan;
#define CHECK(n,m,k,c,t) lie_qualify_ssm_row_serial_binding_plan( \
    p[0],p[1],p[2],p[3],p[4],p[5],n,m,k,c,t,&plan)
  const unsigned rows[]={1024,1025,1055,1056,2047,2048,2049,8192};
  for(unsigned i=0;i<sizeof rows/sizeof rows[0];++i) {
    assert(CHECK(rows[i],16384,2560,10240,4));
    assert(plan.threads==256&&plan.grid_y==64&&
           plan.grid_x==(rows[i]+127)/128);
  }
  assert(!CHECK(0,16384,2560,10240,4));
  assert(!CHECK(1023,16384,2560,10240,4));
  assert(!CHECK(8193,16384,2560,10240,4));
  assert(!CHECK(UINT32_MAX,16384,2560,10240,4));
  assert(!CHECK(2048,16383,2560,10240,4));
  assert(!CHECK(2048,16384,2528,10240,4));
  assert(!CHECK(2048,16384,2560,10239,4));
  assert(!CHECK(2048,16384,2560,10240,3));
  for(unsigned i=0;i<6;++i) {
    p[i]=NULL;assert(!CHECK(2048,16384,2560,10240,4));
    p[i]=data+1;assert(!CHECK(2048,16384,2560,10240,4));p[i]=data;
  }
  assert(!lie_qualify_ssm_row_serial_binding_plan(data,data,data,data,data,data,
      2048,16384,2560,10240,4,NULL));
#undef CHECK
  puts("SSM private launch envelope: 8 valid shapes, 21 invalid bindings passed");
  return 0;
}
