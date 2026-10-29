// SPDX-License-Identifier: MIT
// CPU-only actual binding bodies with fake SDK/queues. No model forward.
#include "lie/qwen_q2_panel_model.h"
#include "lie/hip_gpu_resources.hpp"
#include "lie/memory_live.h"
#include "lie/gguf.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using __half=std::uint16_t;
static constexpr std::uint64_t GiB=UINT64_C(1073741824),Bytes=330301440;
struct Backend {
  std::uintptr_t next=UINT64_C(0x4000000000);
  unsigned live=0,packs=0,consumers=0,native_half=0,native_float=0;
  unsigned properties=0,memory=0,host=0,child_opens=0,fail_pack_at=0;
  bool consumer_failure=false,partial_child_failure=false,close_failure=false;
  int wave=32;
  std::uint64_t available=100*GiB;
} gpu;
static lie_status alloc(void*,const lie_gpu_resource_request* q,void** out,lie_error*) {
  assert(q->kind==LIE_GPU_DEVICE&&q->bytes==Bytes&&!q->zero);
  *out=reinterpret_cast<void*>(gpu.next);gpu.next+=GiB;++gpu.live;return LIE_OK;
}
static lie_status zero(void*,lie_gpu_resource_kind,void*,size_t,void*,bool,lie_error*) {
  assert(false);return LIE_BACKEND_FAILED;
}
static lie_status release(void*,lie_gpu_resource_kind,void*,lie_error*) {
  assert(gpu.live);--gpu.live;return LIE_OK;
}
static lie_status drain(void*,void*,lie_error*) {
  return gpu.close_failure?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_gpu_resources* open_root() {
  const lie_gpu_resource_operations ops{nullptr,alloc,zero,release,drain};
  const lie_gpu_resource_options options{LIE_GPU_RESOURCES_ABI,sizeof(options),0,0,0,{}};
  lie_gpu_resources* root=nullptr;
  assert(lie_gpu_resources_open(0,nullptr,&ops,&options,&root,nullptr)==LIE_OK);
  return root;
}
extern "C" lie_status lie_hip_gpu_resources_open(std::uint32_t,void*,
    lie_gpu_resources** out,lie_error*) {
  ++gpu.child_opens;*out=open_root();return gpu.partial_child_failure?LIE_BACKEND_FAILED:LIE_OK;
}
struct hipDeviceProp_t {char gcnArchName[32];int warpSize;};
static constexpr int hipSuccess=0;
static int hipGetDeviceProperties(hipDeviceProp_t* p,int) {
  ++gpu.properties;std::strcpy(p->gcnArchName,"gfx1151:sramecc-");p->warpSize=gpu.wave;return 0;
}
static int hipMemGetInfo(std::size_t* free,std::size_t* total) {
  ++gpu.memory;*free=gpu.available;*total=128*GiB;return 0;
}
extern "C" lie_status lie_memory_live_read_host(std::uint64_t* total,
    std::uint64_t* available,std::uint32_t* known,lie_error*) {
  ++gpu.host;*total=128*GiB;*available=gpu.available;*known=1;return LIE_OK;
}
extern "C" bool lie_qualify_q2_weight_panel_pack(const void* source,size_t sb,
    void* panel,size_t pb,unsigned experts,void* stream) {
  assert(source&&panel&&source!=panel&&sb==Bytes&&pb==Bytes&&experts==512&&!stream);
  assert(reinterpret_cast<std::uintptr_t>(source)==UINT64_C(0x4000000000)+gpu.packs*GiB);
  assert(reinterpret_cast<std::uintptr_t>(panel)==UINT64_C(0x4000000000)+(48+gpu.packs)*GiB);
  return ++gpu.packs!=gpu.fail_pack_at;
}
static lie_qwen_routed_bindings expected{};
extern "C" bool lie_qualify_q2_weight_panel(const lie_qwen_routed_request* r,
    const lie_qwen_routed_bindings* b,const void* mirror,size_t bytes,void* stream) {
  assert(lie_qwen_routed_q2_down_diagnostic_eligible(r)&&b&&mirror&&bytes==Bytes);
  assert(b->weights!=mirror&&b->input&&b->inverse&&b->tiles&&b->bounds&&b->rows_out);
  assert(b->rows_in==b->rows_out&&b->output_half&&!b->output&&!b->up&&!b->swiglu_gate);
  assert(r->m==2560&&r->k==640&&r->tile_rows==48&&r->tiles==173&&r->storage_type==10&&!r->packed);
  assert(b->weights==expected.weights&&b->input==expected.input&&b->inverse==expected.inverse);
  assert(b->tiles==expected.tiles&&b->bounds==expected.bounds&&b->rows_out==expected.rows_out);
  assert(b->output_half==expected.output_half&&reinterpret_cast<std::uintptr_t>(mirror)==
      reinterpret_cast<std::uintptr_t>(expected.weights)+48*GiB);
  assert(stream==reinterpret_cast<void*>(std::uintptr_t{64}));
  ++gpu.consumers;return !gpu.consumer_failure;
}
template<class Out> static bool native(const void* weights,const __half* input,
    const float* inverse,const std::int32_t* tiles,std::uint32_t count,
    std::uint32_t rows,const std::int32_t* bounds,const std::int32_t* slots,
    Out* output,std::size_t m,std::size_t k,void* stream) {
  assert(weights&&input&&inverse&&tiles&&count&&rows&&bounds&&slots&&output);
  assert(weights==expected.weights&&input==expected.input&&inverse==expected.inverse);
  assert(tiles==expected.tiles&&bounds==expected.bounds&&slots==expected.rows_out&&count==173);
  assert(static_cast<void*>(output)==expected.output_half);
  assert(m==2560&&k==640&&stream==reinterpret_cast<void*>(std::uintptr_t{64}));
  return true;
}
static bool RoutedQ2ScaledHalfGemm(const void* w,const __half* x,const float* inv,
    const std::int32_t* t,std::uint32_t n,std::uint32_t rows,const std::int32_t* b,
    const std::int32_t* slots,__half* out,std::size_t m,std::size_t k,void* stream) {
  ++gpu.native_half;return native(w,x,inv,t,n,rows,b,slots,out,m,k,stream);
}
static bool RoutedQ2ScaledGemm(const void* w,const __half* x,const float* inv,
    const std::int32_t* t,std::uint32_t n,std::uint32_t rows,const std::int32_t* b,
    const std::int32_t* slots,float* out,std::size_t m,std::size_t k,void* stream) {
  ++gpu.native_float;return native(w,x,inv,t,n,rows,b,slots,out,m,k,stream);
}
struct DeviceTensor {void* data{};std::uint32_t type=10,cols=768,rows=2560,experts=512;};
struct DeviceLayer {DeviceTensor ffn_down_exps;};
struct Config {std::uint32_t hidden_size=2560,expert_ff=640;};
class DeviceModel {
public:
  lie_gpu_resources* resources_=nullptr;
  std::vector<DeviceLayer> layers_;
  bool has_mtp_=false;
  std::size_t bytes_=0,lie_q2_panel_accounted_=0;
  lie_qwen_q2_panel_owner* lie_q2_panels_=nullptr;
  lie_gpu_resources* lie_q2_panel_pending_=nullptr;
  bool lie_q2_panel_attempted_=false;
  lie_qwen_q2_panel_model_mode lie_q2_panel_mode_=LIE_QWEN_Q2_PANEL_MODEL_DISABLED;
  Config config_;
  const auto& layers() const{return layers_;}
  const auto& config() const{return config_;}
  auto* LieQ2PanelOwner() const{return lie_q2_panels_;}
  bool LieQ2PanelConsume() const noexcept {
    return lie_q2_panels_&&lie_q2_panel_mode_==LIE_QWEN_Q2_PANEL_MODEL_RESIDENT_PANEL;
  }
  bool LiePrepareQ2Panels(std::uint64_t,std::uint32_t,std::uint64_t,bool,std::string*);
  bool LieCloseQ2Panels(std::string*);
};
class Executor {
public:
  const DeviceModel* model_;
  lie_qwen_q2_panel_borrow lie_q2_panel_borrow_{};
  void* stream_=reinterpret_cast<void*>(std::uintptr_t{64});
  struct {std::int32_t* routed_tiles;std::int32_t* routed_bounds;
    std::int32_t* rows_slot;float* down_e;} s_{};
  struct {std::uint32_t tile_rows=48,down_tiles=173;} route_;
  explicit Executor(const DeviceModel& model):model_(&model){}
  const auto& config() const{return model_->config();}
  bool LieBindQ2Panels(std::string*);
  bool LieDropQ2Panels(std::string*);
  bool LieQ2PanelDown(const DeviceLayer&,bool,const __half*,const float*,
      std::uint32_t,bool,std::string*) const;
};
#define LIE_QWEN_Q2_WEIGHT_PANEL_MODEL_DIAGNOSTIC 1
#include "../adapters/hip/qwen-q2-panel-model.inc"
#include "../adapters/hip/qwen-q2-panel-executor.inc"
static void setup(DeviceModel& d) {
  assert(!gpu.live);gpu=Backend{};d.resources_=open_root();d.layers_.resize(48);
  const lie_gpu_resource_request request{LIE_GPU_DEVICE,Bytes,0,100,false};
  for(auto& l:d.layers_){assert(lie_gpu_resources_take(d.resources_,&request,
      &l.ffn_down_exps.data,nullptr)==LIE_OK);d.bytes_+=Bytes;}
}
static void close(DeviceModel& d) {
  std::string error;
  assert(d.LieCloseQ2Panels(&error));
  assert(lie_gpu_resources_close(&d.resources_,nullptr)==LIE_OK&&!gpu.live);
}
static void budgets() {
  lie_qwen_q2_panel_plan source{};
  assert(lie_qwen_q2_panel_model_source_plan(10,2560,768,640,512,&source));
  assert(source.logical_k==640&&source.physical_k==768&&source.source_bytes==Bytes);
  assert(!lie_qwen_q2_panel_model_source_plan(10,2560,640,640,512,&source));
  assert(!lie_qwen_q2_panel_model_source_plan(10,2560,640,768,512,&source));
  const lie_qwen_q2_panel_memory valid{100*GiB,128*GiB,100*GiB,8*GiB,GiB,48,1};
  lie_qwen_q2_panel_budget out{};
  assert(lie_qwen_q2_panel_budget_make(&valid,&out,nullptr)==LIE_OK);
  assert(out.mirror_bytes==48*Bytes&&out.future_session_bytes==8*GiB&&
      out.deferred_scratch==GiB&&out.reserve_bytes==128*GiB/10&&out.available_bytes==100*GiB);
  auto equal=valid;equal.device_free=out.mirror_bytes+out.future_session_bytes+
      out.deferred_scratch+out.reserve_bytes;
  assert(lie_qwen_q2_panel_budget_make(&equal,&out,nullptr)==LIE_OK);
  const auto saved=out;--equal.device_free;
  assert(lie_qwen_q2_panel_budget_make(&equal,&out,nullptr)==LIE_RESOURCE_LIMIT);
  assert(!std::memcmp(&out,&saved,sizeof out));
  for(unsigned i=0;i<8;++i) {
    auto bad=valid;
    switch(i){case 0:bad.layers=47;break;case 1:bad.sessions=9;break;
      case 2:bad.host_total=0;break;case 3:bad.host_available=129*GiB;break;
      case 4:bad.sessions=8;bad.session_bytes=UINT64_MAX;break;
      case 5:bad.deferred_scratch=UINT64_MAX;break;case 6:bad.device_free=1;break;
      default:bad.host_available=1;}
    const auto expected=i<2?LIE_INVALID:LIE_RESOURCE_LIMIT;
    assert(lie_qwen_q2_panel_budget_make(&bad,&out,nullptr)==expected);
    assert(!std::memcmp(&out,&saved,sizeof out));
  }
}
static void modes() {
  const char* disabled[]={nullptr,"","0","false","1x","prepared-native ",
      " prepared-native","PREPARED-NATIVE"};
  for(const char* s:disabled)
    assert(lie_qwen_q2_panel_model_mode_parse(s)==LIE_QWEN_Q2_PANEL_MODEL_DISABLED);
  assert(lie_qwen_q2_panel_model_mode_parse("1")==LIE_QWEN_Q2_PANEL_MODEL_RESIDENT_PANEL);
  assert(lie_qwen_q2_panel_model_mode_parse("prepared-native")==LIE_QWEN_Q2_PANEL_MODEL_RESIDENT_NATIVE);
}
static void native_paths() {
  for(unsigned mode=0;mode<7;++mode) {
    DeviceModel d;setup(d);std::string error;
    setenv("LIE_DIAG_Q2_WEIGHT_PANEL",mode==0?"0":"1",1);
    if(mode==1)d.has_mtp_=true;
    if(mode==2)d.layers_[47].ffn_down_exps.type=8;
    if(mode==3)gpu.wave=64;
    if(mode==4)gpu.available=GiB;
    if(mode==6)d.layers_[0].ffn_down_exps.cols=640;
    assert(d.LiePrepareQ2Panels(8*GiB,1,GiB,mode==5,&error));
    assert(!d.LieQ2PanelOwner()&&!gpu.child_opens&&!gpu.packs&&d.bytes_==48*Bytes);
    assert(!d.LiePrepareQ2Panels(8*GiB,1,GiB,false,&error));
    close(d);
  }
}
static void resident_and_retire(bool panel) {
  DeviceModel d;setup(d);std::string error;
  setenv("LIE_DIAG_Q2_WEIGHT_PANEL",panel?"1":"prepared-native",1);
  assert(d.LiePrepareQ2Panels(8*GiB,1,GiB,false,&error));
  assert(gpu.packs==48&&gpu.live==96&&d.bytes_==96*Bytes);
  assert(d.LieQ2PanelConsume()==panel);
  Executor e(d);assert(e.LieBindQ2Panels(&error));
  assert(!d.LieCloseQ2Panels(&error)&&gpu.live==96);
  const __half scaled[2]={1,2};const float inverse[2]={1,1};
  std::int32_t tiles[2]={0,1},bounds[2]={0,1},slots[2]={1,0};float output[2]={};
  e.s_={tiles,bounds,slots,output};
  expected={nullptr,nullptr,scaled,inverse,nullptr,tiles,bounds,slots,slots,nullptr,output};
  setenv("LIE_DIAG_Q2_WEIGHT_PANEL",panel?"0":"1",1); // Model choice is immutable.
  for(const auto& l:d.layers_) {
    expected.weights=l.ffn_down_exps.data;
    assert(e.LieQ2PanelDown(l,true,scaled,inverse,2048,true,&error));
  }
  const unsigned consumers=panel?48:0,native_count=panel?0:48;
  assert(gpu.consumers==consumers&&gpu.packs==48&&gpu.native_half==native_count&&!gpu.native_float);
  expected.weights=d.layers_[0].ffn_down_exps.data;
  assert(e.LieQ2PanelDown(d.layers_[0],true,scaled,inverse,1,true,&error));
  assert(e.LieQ2PanelDown(d.layers_[0],true,scaled,inverse,2048,false,&error));
  assert(e.LieQ2PanelDown(d.layers_[0],false,scaled,inverse,2048,true,&error));
  e.route_.tile_rows=16;
  assert(e.LieQ2PanelDown(d.layers_[0],true,scaled,inverse,2048,true,&error));
  assert(gpu.native_half==native_count+3&&gpu.native_float==1&&gpu.consumers==consumers);
  e.route_.tile_rows=48;gpu.consumer_failure=true;
  const bool success=e.LieQ2PanelDown(d.layers_[0],true,scaled,inverse,2048,true,&error);
  assert(success==!panel);
  assert(gpu.consumers==consumers+(panel?1:0)&&
      gpu.native_half==native_count+3+(panel?0:1)&&gpu.native_float==1);
  assert(e.LieDropQ2Panels(&error));assert(e.LieDropQ2Panels(&error));
  gpu.close_failure=true;
  assert(!d.LieCloseQ2Panels(&error)&&d.LieQ2PanelOwner()&&gpu.live==96&&d.bytes_==96*Bytes);
  gpu.close_failure=false;
  close(d);assert(d.bytes_==48*Bytes&&!d.LieQ2PanelConsume());
}
static void partial_prepare(const char* setting) {
  DeviceModel d;setup(d);std::string error;gpu.fail_pack_at=4;
  setenv("LIE_DIAG_Q2_WEIGHT_PANEL",setting,1);
  assert(!d.LiePrepareQ2Panels(8*GiB,1,GiB,false,&error));
  assert(gpu.packs==4&&gpu.live==52&&d.bytes_==48*Bytes);
  Executor e(d);assert(!e.LieBindQ2Panels(&error));
  assert(!e.lie_q2_panel_borrow_.ticket);
  close(d);
  DeviceModel partial;setup(partial);gpu.partial_child_failure=true;
  assert(!partial.LiePrepareQ2Panels(8*GiB,1,GiB,false,&error));
  assert(!partial.LieQ2PanelOwner()&&partial.lie_q2_panel_pending_&&!gpu.packs&&gpu.live==48);
  close(partial);
}
int main() {
  budgets();modes();native_paths();
  resident_and_retire(true);resident_and_retire(false);
  partial_prepare("1");partial_prepare("prepared-native");
  unsetenv("LIE_DIAG_Q2_WEIGHT_PANEL");
  std::puts("CPU-only actual Q2 model binding: fit,48-slot publication,immutable phase selection,sticky failures and retirement passed");
}
