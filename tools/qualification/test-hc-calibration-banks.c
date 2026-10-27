/* SPDX-License-Identifier: MIT */
#include "hc-calibration-policy.h"
#include "artifact_sha256.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
static void digest(const void*p,size_t n,char out[65]) {
 lie_artifact_sha256 s;lie_artifact_sha256_init(&s);
 lie_artifact_sha256_update(&s,p,n);lie_artifact_sha256_finish(&s,out);
}
int main(void) {
 const size_t wn=(size_t)LIE_HC_CALIBRATION_M*LIE_HC_CALIBRATION_K+32;
 const size_t xn=(size_t)LIE_HC_CALIBRATION_ROWS*LIE_HC_CALIBRATION_K+32;
 uint16_t*w=malloc(wn*2),*x=malloc(xn*2);assert(w&&x);
 char wsha[65],xsha[65],known[65];digest("abc",3,known);
 assert(!strcmp(known,"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
 for(unsigned b=0;b<3;++b) {
  assert(lie_hc_calibration_fill(w,wn,x,xn,b));digest(w,wn*2,wsha);digest(x,xn*2,xsha);
  printf("{\"bank\":%u,\"weights_sha256\":\"%s\",\"input_sha256\":\"%s\"}\n",b,wsha,xsha);
 }
 free(w);free(x);return 0;
}
