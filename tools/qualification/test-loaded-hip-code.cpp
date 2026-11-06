// SPDX-License-Identifier: MIT
// Host-only mock loader/file-lifetime checks. Never GPU/module qualification.
#include "capture-loaded-hip-code.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
static std::array<std::vector<unsigned char>,3> images;
static unsigned objects=2;
static unsigned mode=0;
static unsigned main_calls=0;
static unsigned extension_queries=0;
static int main_result=0;
extern "C" int __wrap_main(int,char**);
extern "C" int __real_main(int argc,char** argv) {
 assert(argv && argv[0] && std::strcmp(argv[0],"owned-fixture")==0);
 assert(argc==1 || (argc==2 && argv[1] && std::strcmp(argv[1],"--build-info")==0));
 ++main_calls;return main_result;
}
#ifdef LIE_QUALIFY_INDEXER_CARRY_WRAPPER
extern "C" int lie_diag_prefill_run(int argc,char** argv,int(*client)(int,char**)) {
 return client(argc,argv);
}
#endif
extern "C" hsa_status_t hsa_ven_amd_loader_loaded_code_object_get_info(
    hsa_loaded_code_object_t object,hsa_ven_amd_loader_loaded_code_object_info_t key,
    void*out){
 unsigned i=unsigned(object.handle-1);if(i>=objects)return HSA_STATUS_ERROR;
 switch(key){
 case HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_CODE_OBJECT_STORAGE_TYPE:
  *static_cast<uint32_t*>(out)=HSA_VEN_AMD_LOADER_CODE_OBJECT_STORAGE_TYPE_MEMORY;break;
 case HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_CODE_OBJECT_STORAGE_MEMORY_BASE:
  *static_cast<uint64_t*>(out)=mode==2?0:reinterpret_cast<uintptr_t>(images[i].data());break;
 case HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_CODE_OBJECT_STORAGE_MEMORY_SIZE:
  *static_cast<uint64_t*>(out)=images[i].size();break;
 default:return HSA_STATUS_ERROR;
 }return HSA_STATUS_SUCCESS;
}
extern "C" hsa_status_t hsa_ven_amd_loader_executable_iterate_loaded_code_objects(
    hsa_executable_t e,hsa_status_t(*callback)(hsa_executable_t,hsa_loaded_code_object_t,void*),void*data){
 for(unsigned i=0;i<(mode==1?1u:objects);++i){auto s=callback(e,hsa_loaded_code_object_t{uint64_t(i+1)},data);if(s!=HSA_STATUS_SUCCESS)return s;}
 return HSA_STATUS_SUCCESS;
}
extern "C" hsa_status_t hsa_ven_amd_loader_iterate_executables(
    hsa_status_t(*callback)(hsa_executable_t,void*),void*data){return callback(hsa_executable_t{1},data);}
extern "C" hsa_status_t hsa_system_get_major_extension_table(
    uint16_t extension,uint16_t major,size_t size,void* table){
 ++extension_queries;
 assert(extension==HSA_EXTENSION_AMD_LOADER&&major==1&&size==sizeof(hsa_ven_amd_loader_1_03_pfn_t));
 auto&api=*static_cast<hsa_ven_amd_loader_1_03_pfn_t*>(table);api={};
 api.hsa_ven_amd_loader_loaded_code_object_get_info=hsa_ven_amd_loader_loaded_code_object_get_info;
 api.hsa_ven_amd_loader_executable_iterate_loaded_code_objects=hsa_ven_amd_loader_executable_iterate_loaded_code_objects;
 api.hsa_ven_amd_loader_iterate_executables=hsa_ven_amd_loader_iterate_executables;
 return HSA_STATUS_SUCCESS;
}
template<class F>static void reject(F fn){bool failed=false;try{fn();}catch(const std::exception&){failed=true;}assert(failed);}
int main(){
 char pattern[]="/tmp/lie-loaded-image-test-XXXXXX";const char*tmp=mkdtemp(pattern);assert(tmp);
 const std::filesystem::path root(tmp);
 std::fprintf(stderr,"Owned host fixture directory: %s\n",tmp);
 for(unsigned i=0;i<3;++i){images[i].assign(80,0);std::memcpy(images[i].data(),"\x7f" "ELF",4);images[i][30]=static_cast<unsigned char>(i+1);}
 auto prepare=[&](const char*name,unsigned targets=2){auto p=root/name;assert(std::filesystem::create_directory(p));for(unsigned i=0;i<targets;++i)lie::qualify::save_code(p/("expected-"+std::string(lie::qualify::image_roles[i])+".hsaco"),images[i].data(),64);return p;};
 auto good=prepare("good");lie::qualify::capture_loaded_images(good);
 assert(lie::qualify::code_input(good/"loaded-parent-storage.hsaco")==images[0]);
 assert(lie::qualify::code_input(good/"loaded-candidate-storage.hsaco")==images[1]);
 reject([&]{lie::qualify::save_code(good/"loaded-parent-storage.hsaco",images[0].data(),80);});
 assert(symlink("expected-parent.hsaco",(good/"symlink").c_str())==0);
 reject([&]{lie::qualify::code_input(good/"symlink");});
 lie::qualify::save_code(good/"short",images[0].data(),4);
 reject([&]{lie::qualify::code_input(good/"short");});
 auto invalid=images[0];invalid[0]=0;lie::qualify::save_code(good/"badelf",invalid.data(),80);
 reject([&]{lie::qualify::code_input(good/"badelf");});
 mode=1;auto missing=prepare("missing");reject([&]{lie::qualify::capture_loaded_images(missing);});
 mode=2;auto invalidbase=prepare("base");reject([&]{lie::qualify::capture_loaded_images(invalidbase);});
 assert(std::filesystem::exists(missing/"loaded-codeobjects.json"));
 assert(std::filesystem::exists(invalidbase/"loaded-codeobjects.json"));
 // The native-only scope must not require or claim an unused candidate image.
 mode=1;auto native=prepare("native-only",1);
 lie::qualify::capture_loaded_images(native,lie::qualify::LoadedImageScope::native_only);
 assert(lie::qualify::code_input(native/"loaded-parent-storage.hsaco")==images[0]);
 assert(!std::filesystem::exists(native/"loaded-candidate-storage.hsaco"));
 auto no_native=prepare("native-missing",1);auto saved_image=images[0];images[0][30]^=1;
 reject([&]{lie::qualify::capture_loaded_images(no_native,lie::qualify::LoadedImageScope::native_only);});
 images[0]=saved_image;
 auto badscope=prepare("bad-scope",1);
 reject([&]{lie::qualify::capture_loaded_images(badscope,static_cast<lie::qualify::LoadedImageScope>(99));});
 // The wrapper follows the exact original main once, preserves failed exits,
 // leaves capture disabled unless requested, and fails missing image evidence.
 char marker[]="owned-fixture";char* argv[]={marker,nullptr};
 unsetenv("LIE_DIAG_CODEOBJECT_DIRECTORY");
 unsetenv("LIE_DIAG_INDEXER_FLOAT_CARRY");
 assert(__wrap_main(1,argv)==0 && main_calls==1);
 auto capture=prepare("wrapped");mode=0;
 assert(setenv("LIE_DIAG_CODEOBJECT_DIRECTORY",capture.c_str(),1)==0);
#if defined(LIE_QUALIFY_INDEXER_CARRY_WRAPPER) && !defined(LIE_QUALIFY_INDEXER_NORMAL_DELIVERY)
 assert(setenv("LIE_DIAG_INDEXER_FLOAT_CARRY","1",1)==0);
#endif
 main_result=7;assert(__wrap_main(1,argv)==7 && main_calls==2);
#if defined(LIE_CAPTURE_FAILED_QUALIFICATION)
 assert(std::filesystem::exists(capture/"loaded-codeobjects.json"));
 capture=prepare("wrapped-after-failure");
 assert(setenv("LIE_DIAG_CODEOBJECT_DIRECTORY",capture.c_str(),1)==0);
#else
 assert(!std::filesystem::exists(capture/"loaded-codeobjects.json"));
#endif
 main_result=0;assert(__wrap_main(1,argv)==0 && main_calls==3);
 assert(lie::qualify::code_input(capture/"loaded-parent-storage.hsaco")==images[0]);
 assert(setenv("LIE_DIAG_CODEOBJECT_DIRECTORY",(root/"absent").c_str(),1)==0);
 assert(__wrap_main(1,argv)==1 && main_calls==4);
 unsetenv("LIE_DIAG_CODEOBJECT_DIRECTORY");
#if defined(LIE_QUALIFY_INDEXER_NORMAL_DELIVERY)
 unsigned before=main_calls;mode=1;
 auto normal_missing=prepare("wrapped-normal-missing",2);
 assert(setenv("LIE_DIAG_CODEOBJECT_DIRECTORY",normal_missing.c_str(),1)==0);
 assert(__wrap_main(1,argv)==1 && main_calls==before+1);
 assert(!std::filesystem::exists(normal_missing/"loaded-candidate-storage.hsaco"));
 for(const char* value : {"0","1","01"}) {
  assert(setenv("LIE_DIAG_INDEXER_FLOAT_CARRY",value,1)==0);
  assert(__wrap_main(1,argv)==1 && main_calls==before+1);
 }
 unsetenv("LIE_DIAG_CODEOBJECT_DIRECTORY");
 unsetenv("LIE_DIAG_INDEXER_FLOAT_CARRY");mode=0;
#elif defined(LIE_QUALIFY_INDEXER_CARRY_WRAPPER)
 unsigned before=main_calls;mode=1;
 auto off=prepare("wrapped-off",1);
 assert(setenv("LIE_DIAG_CODEOBJECT_DIRECTORY",off.c_str(),1)==0);
 assert(setenv("LIE_DIAG_INDEXER_FLOAT_CARRY","0",1)==0);
 assert(__wrap_main(1,argv)==0 && main_calls==before+1);
 assert(lie::qualify::code_input(off/"loaded-parent-storage.hsaco")==images[0]);
 assert(!std::filesystem::exists(off/"loaded-candidate-storage.hsaco"));
 auto on_missing=prepare("wrapped-on-missing",2);
 assert(setenv("LIE_DIAG_CODEOBJECT_DIRECTORY",on_missing.c_str(),1)==0);
 assert(setenv("LIE_DIAG_INDEXER_FLOAT_CARRY","1",1)==0);
 assert(__wrap_main(1,argv)==1 && main_calls==before+2);
 assert(!std::filesystem::exists(on_missing/"loaded-candidate-storage.hsaco"));
 unsetenv("LIE_DIAG_INDEXER_FLOAT_CARRY");
 assert(__wrap_main(1,argv)==1 && main_calls==before+2);
 assert(setenv("LIE_DIAG_INDEXER_FLOAT_CARRY","01",1)==0);
 assert(__wrap_main(1,argv)==1 && main_calls==before+2);
 unsetenv("LIE_DIAG_CODEOBJECT_DIRECTORY");
 unsetenv("LIE_DIAG_INDEXER_FLOAT_CARRY");
 mode=0;
#endif
 auto triple=prepare("triple",3);objects=3;
 lie::qualify::capture_loaded_images(triple,true);
 assert(lie::qualify::code_input(triple/"loaded-carry-storage.hsaco")==images[2]);
 objects=2;auto absent_carry=prepare("absent-carry",3);
 reject([&]{lie::qualify::capture_loaded_images(absent_carry,true);});
 auto missing_input=prepare("missing-carry-input");
 reject([&]{lie::qualify::capture_loaded_images(missing_input,true);});
 auto alias=prepare("aliased-carry");
 lie::qualify::save_code(alias/"expected-carry.hsaco",images[1].data(),64);
 reject([&]{lie::qualify::capture_loaded_images(alias,true);});
 // Legacy two-role captures may intentionally bind the same native module.
 auto same=prepare("legacy-same");
 std::filesystem::remove(same/"expected-candidate.hsaco");
 lie::qualify::save_code(same/"expected-candidate.hsaco",images[0].data(),64);
 lie::qualify::capture_loaded_images(same);
#if !defined(LIE_QUALIFY_INDEXER_CARRY_WRAPPER)
 // Metadata must call the original main once and must never query the loader
 // or save images, even with valid capture inputs and failed-capture enabled.
 auto metadata=prepare("metadata");
 assert(setenv("LIE_DIAG_CODEOBJECT_DIRECTORY",metadata.c_str(),1)==0);
 const unsigned calls_before=main_calls,queries_before=extension_queries;
 char info[]="--build-info";char* info_argv[]={marker,info,nullptr};
 main_result=0;assert(__wrap_main(2,info_argv)==0 && main_calls==calls_before+1);
 main_result=9;assert(__wrap_main(2,info_argv)==9 && main_calls==calls_before+2);
 assert(extension_queries==queries_before);
 assert(!std::filesystem::exists(metadata/"loaded-codeobjects.json"));
 assert(!std::filesystem::exists(metadata/"loaded-parent-storage.hsaco"));
 assert(!std::filesystem::exists(metadata/"loaded-candidate-storage.hsaco"));
 unsetenv("LIE_DIAG_CODEOBJECT_DIRECTORY");
#endif
 std::filesystem::remove_all(root);
 std::puts("Mock loader: exact native-only/two/three-image roles, 11 negative controls, wrapper lifecycle checked; no GPU execution");return 0;
}
