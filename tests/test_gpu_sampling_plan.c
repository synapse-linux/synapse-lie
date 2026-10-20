/* SPDX-License-Identifier: MIT */
/* C17 launch/size contract only: no GPU, probability math or model inference. */
#include "lie/gpu_sampling.h"
#include <assert.h>
#include <math.h>
#include <string.h>
static lie_gpu_sampling_parameters params(void){return (lie_gpu_sampling_parameters){.temperature=0.8f,.top_p=1,.repeat_penalty=1,.uniform=0.25};}
int main(void){
 lie_gpu_sampling_plan p,before;memset(&before,0x5a,sizeof(before));p=before;
 assert(lie_gpu_sampling_argmax_plan_make(0,SIZE_MAX,0,&p)&&p.route==LIE_GPU_SAMPLE_NONE);
 assert(lie_gpu_sampling_argmax_plan_make(SIZE_MAX,0,0,&p)&&p.route==LIE_GPU_SAMPLE_NONE);
 assert(lie_gpu_sampling_argmax_plan_make(3,4096,100,&p)&&!p.tiled_argmax&&p.first.x==3&&p.first.threads==256);
 assert(lie_gpu_sampling_argmax_plan_make(3,4097,11,&p)&&!p.tiled_argmax);
 assert(lie_gpu_sampling_argmax_plan_make(3,4097,12,&p)&&p.tiled_argmax&&p.first.x==2&&p.first.y==3&&p.scratch_indices_offset==6&&p.finish.x==3);
 p=before;assert(!lie_gpu_sampling_argmax_plan_make(SIZE_MAX,5,0,&p));assert(!memcmp(&p,&before,sizeof(p)));
 lie_gpu_sampling_parameters a=params();
 for(size_t n=1;n<=1048577;n=n<16383?16383:n+1){
  assert(lie_gpu_sampling_plan_make(n,&a,0,4,true,3,0.5f,0,0.99,&p));
  assert(p.route==(n>=16384&&n<=1048576?LIE_GPU_SAMPLE_SEGMENTED:LIE_GPU_SAMPLE_LINEAR));
  if(p.route==LIE_GPU_SAMPLE_SEGMENTED)assert(p.shared_bytes==((n+255)/256)*sizeof(float)&&p.first.x==256&&p.first.threads==128&&p.finish.threads==256);
  if(n==16385)n=1048575;
 }
 assert(lie_gpu_sampling_plan_make(248320,&a,0,64,false,0,0,0,0,&p)&&p.route==LIE_GPU_SAMPLE_LINEAR&&!p.prepare_logits);
 a.top_k=1;
 assert(lie_gpu_sampling_plan_make(100,&a,0,64,false,0,0,0,0,&p)&&p.route==LIE_GPU_SAMPLE_ARGMAX&&p.prepare_logits);
 p=before;assert(!lie_gpu_sampling_plan_make(100,&a,0,64,true,1,1,0.25,0.5,&p)&&!memcmp(&p,&before,sizeof(p)));
 a.min_keep=2;assert(lie_gpu_sampling_plan_make(100,&a,3,64,true,1,1,0.25,0.5,&p)&&p.route==LIE_GPU_SAMPLE_SORTED&&p.apply_penalties&&p.penalties.x==1);
 a=params();a.top_p=0.9f;assert(lie_gpu_sampling_plan_make(100,&a,0,64,false,0,0,0,0,&p)&&p.route==LIE_GPU_SAMPLE_SORTED);
 a=params();a.min_p=0.05f;assert(lie_gpu_sampling_plan_make(100,&a,0,64,false,0,0,0,0,&p)&&p.route==LIE_GPU_SAMPLE_LINEAR);
 a.min_keep=2;assert(lie_gpu_sampling_plan_make(100,&a,0,64,false,0,0,0,0,&p)&&p.route==LIE_GPU_SAMPLE_SORTED);
 a=params();a.temperature=0;
 assert(lie_gpu_sampling_plan_make(100,&a,1,1,false,0,0,0,0,&p)&&p.route==LIE_GPU_SAMPLE_ARGMAX&&p.prepare_logits);
 a=params();
 for(unsigned bad=0;bad<8;++bad){
  p=before;lie_gpu_sampling_parameters q=a;size_t count=0,cap=4,drafts=1;float mass=1;double accept=0.25,residual=0.75;
  if(bad==0)q.uniform=NAN;
  if(bad==1)count=5;
  if(bad==2)drafts=0;
  if(bad==3)mass=INFINITY;
  if(bad==4)mass=0;
  if(bad==5)accept=1;
  if(bad==6)residual=-0.1;
  if(bad==7)q.temperature=0;
  bool speculative=bad!=0;
  assert(!lie_gpu_sampling_plan_make(100,&q,count,cap,speculative,drafts,mass,accept,residual,&p));
  assert(!memcmp(&p,&before,sizeof(p)));
 }
 assert(lie_gpu_sampling_sort_plan_make(257,&p)&&p.prepare.x==2&&p.prepare.threads==256);
 size_t bytes=123;
 assert(lie_gpu_sampling_workspace_bytes(0,SIZE_MAX,SIZE_MAX,&bytes)&&!bytes);
 assert(lie_gpu_sampling_workspace_bytes(17,5,31,&bytes));
 assert(bytes==2*17*(sizeof(float)+sizeof(uint32_t))+5*(sizeof(lie_sampling_penalty)+sizeof(uint32_t)+sizeof(float))+sizeof(uint32_t)+31);
 bytes=123;assert(!lie_gpu_sampling_workspace_bytes(SIZE_MAX,5,31,&bytes)&&bytes==123);
 assert(!lie_gpu_sampling_workspace_bytes(1,SIZE_MAX,31,&bytes)&&bytes==123);
 assert(!lie_gpu_sampling_workspace_bytes(1,0,SIZE_MAX,&bytes)&&bytes==123);
 return 0;
}
