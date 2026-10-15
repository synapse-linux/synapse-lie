/* SPDX-License-Identifier: MIT */
/* Run the exact probe consumer against a zero-delay synthetic producer. */
#define main resident_capture_main
#include "../tools/resident-capture.c"
#undef main
#include "fake_executor.h"
#include <assert.h>
int main(void) {
  char directory[]="/tmp/lie-resident-probe-XXXXXX";
  assert(mkdtemp(directory));
  char input[128],output[128];
  snprintf(input,sizeof(input),"%s/input.json",directory);
  snprintf(output,sizeof(output),"%s/output.jsonl",directory);
  FILE *f=fopen(input,"w");assert(f);
  assert(fputs("[0,10,10,10]\n",f)>=0);assert(!fclose(f));
  fake_live_sessions(true);fake_decode_delay_ns(0);
  char *argv[]={"resident-capture",":fixture:",input,output,NULL};
  assert(resident_capture_main(4,argv)==0);
  fake_calls calls=fake_calls_snapshot();assert(calls.create==3&&calls.close==3);
  assert(!unlink(input));assert(!unlink(output));assert(!rmdir(directory));
  puts("resident probe credit/retirement: PASS (synthetic, no inference)");return 0;
}
