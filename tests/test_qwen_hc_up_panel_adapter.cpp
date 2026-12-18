// SPDX-License-Identifier: MIT
// Actual adapter bodies, fake vendor leaves: CPU lifecycle/binding evidence only.
#ifndef LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC
#define LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC 1
#endif
#include "lie/qwen_hc_up_panel_model.h"
#include "lie/qwen_hc_q8_norm_view.h"
#include "lie/gguf.h"
#include "hc-up-panel-probe.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#define CHECK(x) do {if(!(x)){std::fprintf(stderr,"HC adapter line %d: %s\n",__LINE__,#x);std::abort();}}while(0)
static constexpr std::uint64_t GiB=UINT64_C(1073741824);
struct FakeRoot {std::uintptr_t next;unsigned live{},packs{},allocs{},drains{};};
static FakeRoot mirrors{UINT64_C(0x8000000000)};
static unsigned submits=0,residencies=0;static bool pack_failure=false,submit_failure=false;
static lie_hcp_binding submitted{};
static unsigned submitted_variant=LIE_HCP_NATIVE;
static const char* fake_arch="gfx1151";
static int fake_warp=32;
static bool fake_host_known=true;
static lie_status allocation(void* context,const lie_gpu_resource_request* q,void** out,lie_error*) {
  auto& f=*static_cast<FakeRoot*>(context);CHECK(q->kind==LIE_GPU_DEVICE&&!q->zero);
  *out=reinterpret_cast<void*>(f.next);f.next+=q->bytes+4096;++f.live;++f.allocs;return LIE_OK;
}
static lie_status zero(void*,lie_gpu_resource_kind,void*,size_t,void*,bool,lie_error*) {CHECK(false);return LIE_INVALID;}
static lie_status release(void* context,lie_gpu_resource_kind,void*,lie_error*) {
  auto& f=*static_cast<FakeRoot*>(context);CHECK(f.live);--f.live;return LIE_OK;
}
static lie_status drain(void* context,void*,lie_error*) {++static_cast<FakeRoot*>(context)->drains;return LIE_OK;}
static lie_gpu_resources* root(FakeRoot* f) {
  lie_gpu_resources* r=nullptr;const lie_gpu_resource_operations ops{f,allocation,zero,release,drain};
  const lie_gpu_resource_options o{1,sizeof o,0,0,0,{}};
  CHECK(lie_gpu_resources_open(0,nullptr,&ops,&o,&r,nullptr)==LIE_OK);return r;
}
namespace lie::hip_resources {
static bool Open(std::uint32_t,void*,lie_gpu_resources** r,std::string*) {*r=root(&mirrors);return true;}
static bool Close(lie_gpu_resources** r,std::string* e) {
  if (!*r) return true;
  lie_error detail{};
  const auto rc = lie_gpu_resources_close(r, &detail);
  if(rc&&e)*e=detail.message;
  return rc==LIE_OK;
}
}
struct hipDeviceProp_t {char gcnArchName[32];int warpSize;};
struct hipFuncAttributes {int unused;};
static constexpr int hipSuccess=0;
static int hipGetDeviceProperties(hipDeviceProp_t* p,int) {std::strcpy(p->gcnArchName,fake_arch);p->warpSize=fake_warp;return hipSuccess;}
static int hipMemGetInfo(size_t* f,size_t* t) {*f=100*GiB;*t=128*GiB;return hipSuccess;}
static int hipFuncGetAttributes(hipFuncAttributes*,const void* p) {CHECK(p);++residencies;return hipSuccess;}
static lie_status fake_host(std::uint64_t* total,std::uint64_t* available,std::uint32_t* known,lie_error*) {
  *total=128*GiB;*available=100*GiB;*known=fake_host_known;return LIE_OK;
}
extern "C" bool lie_qualify_hcp_pack(const lie_hcp_pack* p,void*) {
  CHECK(lie_hcp_pack_valid(p));++mirrors.packs;return !pack_failure;
}
extern "C" bool lie_qualify_hcp_submit(const lie_hcp_binding* b,unsigned variant,void*) {
  CHECK(variant==LIE_HCP_RESIDENT||variant==LIE_HCP_SSM_PANEL);
  CHECK(lie_hcp_valid(b));
  if(variant==LIE_HCP_SSM_PANEL)CHECK(b->kind==LIE_HCP_DEFERRED&&!b->inject&&b->rows==2048);
  submitted=*b;submitted_variant=variant;++submits;return !submit_failure;
}
extern "C" const void* lie_qualify_hcp_function(unsigned kind,unsigned variant) {
  CHECK(kind<2&&(variant<2||(kind==LIE_HCP_DEFERRED&&variant==LIE_HCP_SSM_PANEL)));
  return reinterpret_cast<void*>(std::uintptr_t(128+64*kind+16*variant));
}
extern "C" const void* lie_qualify_hcp_pack_function() {return reinterpret_cast<void*>(std::uintptr_t(64));}
struct DeviceTensor {
  void* data{};unsigned type{LIE_GGUF_F16},lie_source_type{LIE_GGUF_F16};
  unsigned rows{10240},cols{320},experts{1};const float* f32()const{return static_cast<float*>(data);}
};
struct DeviceMixer {DeviceTensor up,inject;};
struct DeviceLayer {DeviceMixer hc_attn,hc_ffn;};
struct DeviceModel {
  struct {unsigned hidden_size{2560},hc_count{4},hc_low_rank{320};} config_;
  FakeRoot source{UINT64_C(0x1000000000)};
  lie_gpu_resources* resources_{root(&source)};
  std::vector<DeviceLayer> layers_{48};bool has_mtp_{false};
  size_t bytes_{},lie_hc_panel_accounted_{};bool lie_hc_panel_attempted_{};
  lie_gpu_weight_mirror_owner* lie_hc_panels_{};lie_gpu_resources* lie_hc_panel_pending_{};
  lie_qwen_hc_up_panel_mode lie_hc_panel_mode_{LIE_QWEN_HC_UP_PANEL_DISABLED};
  DeviceModel() {
    for(auto& l:layers_)for(auto* m:{&l.hc_attn,&l.hc_ffn}) {
      lie_gpu_resource_request q{LIE_GPU_DEVICE,LIE_HC_UP_PANEL_BYTES,0,100,false};
      CHECK(lie_gpu_resources_take(resources_,&q,&m->up.data,nullptr)==LIE_OK);
      bytes_+=LIE_HC_UP_PANEL_BYTES;
      m->inject.data=reinterpret_cast<void*>(UINT64_C(0x3000000000));
    }
  }
  ~DeviceModel(){CHECK(LieCloseHcUpPanels(nullptr));CHECK(lie_gpu_resources_close(&resources_,nullptr)==LIE_OK);}
  bool LiePrepareHcUpPanels(std::uint64_t,std::uint32_t,std::uint64_t,bool,bool,std::string*);
  bool LieCloseHcUpPanels(std::string*);
  auto* LieHcUpPanelOwner()const{return lie_hc_panels_;}
  auto LieHcUpPanelMode()const{return lie_hc_panel_mode_;}
};
#define lie_memory_live_read_host fake_host
#include "hip/qwen-hc-up-panel-model.inc"
#undef lie_memory_live_read_host
struct Executor {
  explicit Executor(DeviceModel* m):model_(m) {}
  DeviceModel* model_;void* stream_{reinterpret_cast<void*>(std::uintptr_t(32))};
  struct {float* hc_gate{reinterpret_cast<float*>(UINT64_C(0x5000000000))};void* x_half{reinterpret_cast<void*>(UINT64_C(0x5100000000))};}s_;
  lie_gpu_weight_mirror_borrow lie_hc_panel_borrow_{};
  bool LieBindHcUpPanels(std::string*);bool LieDropHcUpPanels(std::string*);
  bool LieHcUpPanelMix(const DeviceMixer&,const lie_qwen_hqv_binding*,const float*,float*,float*,std::uint32_t,
      bool,bool,const float*,const float*,bool*,std::string*,bool=false)const;
};
#include "hip/qwen-hc-up-panel-executor.inc"
static void test_mode(const char* mode, bool mtp=false) {
  CHECK(!(mode?setenv("LIE_DIAG_HC_UP_PANEL",mode,1):unsetenv("LIE_DIAG_HC_UP_PANEL")));
  mirrors={UINT64_C(0x8000000000)};submits=0;residencies=0;
  DeviceModel model;model.has_mtp_=mtp;const size_t original=model.bytes_;std::string error;
  CHECK(model.LiePrepareHcUpPanels(GiB,8,GiB,false,mtp,&error));
  CHECK(model.bytes_==original+96u*LIE_HC_UP_PANEL_BYTES&&mirrors.packs==96&&residencies==6);
  CHECK(!model.LiePrepareHcUpPanels(GiB,8,GiB,false,mtp,&error)&&mirrors.packs==96);
  Executor e{&model};CHECK(e.LieBindHcUpPanels(&error));bool handled=true;
  const auto* res=reinterpret_cast<float*>(UINT64_C(0x5200000000));
  auto* mixed=reinterpret_cast<float*>(UINT64_C(0x5300000000));
  auto* inject=reinterpret_cast<float*>(UINT64_C(0x5400000000));
  const auto* scales=reinterpret_cast<float*>(UINT64_C(0x5500000000));
  const auto* gamma=reinterpret_cast<float*>(UINT64_C(0x5600000000));
  const auto& mixer=model.layers_[1].hc_attn;
  CHECK(e.LieHcUpPanelMix(mixer,nullptr,res,mixed,inject,2048,true,true,scales,gamma,&handled,&error));
  const bool panel=!LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC || (mode&&std::strcmp(mode,"1")==0);
  CHECK(handled==panel&&submits==(panel?1u:0u));
  if(panel)CHECK(submitted_variant==LIE_HCP_RESIDENT&&submitted.inject&&submitted.span[LIE_HCP_INJECT].data==inject);
  CHECK(e.LieHcUpPanelMix(mixer,nullptr,res,mixed,inject,2048,true,false,scales,gamma,&handled,&error,true));
  CHECK(handled==panel&&submits==(panel?2u:0u));
  if(panel)CHECK(submitted_variant==LIE_HCP_SSM_PANEL&&!submitted.inject&&submitted.span[LIE_HCP_HALF].data==e.s_.x_half);
  CHECK(e.LieHcUpPanelMix(mixer,nullptr,res,mixed,inject,1,true,false,scales,gamma,&handled,&error)&&!handled);
  CHECK(e.LieHcUpPanelMix(mixer,nullptr,res,mixed,inject,2048,false,false,scales,gamma,&handled,&error)&&!handled);
  if (mtp) {
    const DeviceMixer predictor{};
    CHECK(e.LieHcUpPanelMix(predictor,nullptr,res,mixed,inject,2048,false,false,
                           scales,gamma,&handled,&error)&&!handled);
  }
  if(panel) {
    lie_qwen_hqv_binding view{2048,{}};
    const size_t bytes[LIE_QWEN_HQV_COUNT]={2048u*10240*4,2048u*2560*4,2048u*12*4,10240*4,4*10240*4,
      2048u*10240*4,2048u*10240*2,2048u*4*4,2048u*12*4,320*10240*2,10240*320*2,
      2048u*320*4,2048u*320*2,2048u*2560*4,2048u*2560*2,128u*80*576};
    for(unsigned i=0;i<LIE_QWEN_HQV_COUNT;++i)view.span[i]={reinterpret_cast<void*>(UINT64_C(0x6000000000)+i*128*GiB/1024),bytes[i]};
    view.span[LIE_QWEN_HQV_UP_W].data=mixer.up.data;
    CHECK(lie_qwen_hqv_valid(&view));
    CHECK(e.LieHcUpPanelMix(mixer,&view,res,mixed,inject,2048,true,false,nullptr,nullptr,&handled,&error)&&handled);
    CHECK(submitted.kind==LIE_HCP_VIEW&&!submitted.inject&&submitted.span[LIE_HCP_LOW].data==view.span[LIE_QWEN_HQV_LOW_HALF].data);
    submit_failure=true;const unsigned before=submits;
    CHECK(!e.LieHcUpPanelMix(mixer,nullptr,res,mixed,inject,2048,true,false,scales,gamma,&handled,&error)&&handled&&submits==before+1);
    CHECK(!e.LieHcUpPanelMix(mixer,nullptr,res,mixed,inject,2048,true,false,scales,gamma,&handled,&error,true));
    CHECK(handled&&submits==before+2&&submitted_variant==LIE_HCP_SSM_PANEL);
    submit_failure=false;
  }
  CHECK(mirrors.allocs==96&&mirrors.packs==96&&mirrors.drains==96);
  CHECK(!model.LieCloseHcUpPanels(&error)&&model.bytes_==original+96u*LIE_HC_UP_PANEL_BYTES);
  CHECK(e.LieDropHcUpPanels(&error));CHECK(model.LieCloseHcUpPanels(&error)&&model.bytes_==original&&!mirrors.live);
}
static void exclusions_and_failure() {
  for(unsigned scenario=0;scenario<8;++scenario) {
    mirrors={UINT64_C(0x8000000000)};DeviceModel model;std::string error;
    if(scenario==0)model.layers_[10].hc_ffn.up.lie_source_type=LIE_GGUF_F32;
    if(scenario==1)model.has_mtp_=true;
    if(scenario==3)fake_arch="gfx1100";
    if(scenario==4)fake_arch="gfx11510";
    if(scenario==5)fake_warp=64;
    if(scenario==6)fake_host_known=false;
    CHECK(model.LiePrepareHcUpPanels(scenario==2?UINT64_MAX:GiB,8,GiB,scenario==7,false,&error));
    CHECK(!model.lie_hc_panels_&&!mirrors.allocs&&!mirrors.packs);
    fake_arch="gfx1151";fake_warp=32;fake_host_known=true;
  }
  mirrors={UINT64_C(0x8000000000)};DeviceModel model;std::string error;
  pack_failure=true;
  CHECK(!model.LiePrepareHcUpPanels(GiB,8,GiB,false,false,&error)&&model.lie_hc_panels_);
  pack_failure=false;
  Executor e{&model};CHECK(!e.LieBindHcUpPanels(&error));
  CHECK(model.LieCloseHcUpPanels(&error)&&!mirrors.live);
}
int main() {
#if LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC
  test_mode("prepared-native");test_mode("1");
#else
  test_mode(nullptr);test_mode("0");test_mode("prepared-native");test_mode("invalid-setting");
#endif
  test_mode("1",true);
  CHECK(!setenv("LIE_DIAG_HC_UP_PANEL","1",1));
  exclusions_and_failure();
  CHECK(!unsetenv("LIE_DIAG_HC_UP_PANEL"));
  std::puts("CPU-only actual HC adapter bodies: enumeration, two consumers, fallback, failure and retirement pass");
}
