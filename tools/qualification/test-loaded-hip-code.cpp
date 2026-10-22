// SPDX-License-Identifier: MIT
// Host-only mock loader/file-lifetime checks. Never GPU/module qualification.
#include "capture-loaded-hip-code.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
static std::array<std::vector<unsigned char>,2> images;
static unsigned mode=0;
static unsigned main_calls=0;
static int main_result=0;
extern "C" int __wrap_main(int,char**);
extern "C" int __real_main(int argc,char** argv) {
 assert(argc==1 && argv && argv[0] && std::strcmp(argv[0],"owned-fixture")==0);
 ++main_calls;return main_result;
}
extern "C" hsa_status_t hsa_ven_amd_loader_loaded_code_object_get_info(
    hsa_loaded_code_object_t object,hsa_ven_amd_loader_loaded_code_object_info_t key,
    void*out){
 unsigned i=unsigned(object.handle-1);if(i>1)return HSA_STATUS_ERROR;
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
 for(unsigned i=0;i<(mode==1?1u:2u);++i){auto s=callback(e,hsa_loaded_code_object_t{uint64_t(i+1)},data);if(s!=HSA_STATUS_SUCCESS)return s;}
 return HSA_STATUS_SUCCESS;
}
extern "C" hsa_status_t hsa_ven_amd_loader_iterate_executables(
    hsa_status_t(*callback)(hsa_executable_t,void*),void*data){return callback(hsa_executable_t{1},data);}
extern "C" hsa_status_t hsa_system_get_major_extension_table(
    uint16_t extension,uint16_t major,size_t size,void* table){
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
 for(unsigned i=0;i<2;++i){images[i].assign(80,0);std::memcpy(images[i].data(),"\x7f" "ELF",4);images[i][30]=static_cast<unsigned char>(i+1);}
 auto prepare=[&](const char*name){auto p=root/name;assert(std::filesystem::create_directory(p));for(unsigned i=0;i<2;++i)lie::qualify::save_code(p/(i?"expected-candidate.hsaco":"expected-parent.hsaco"),images[i].data(),64);return p;};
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
 // The wrapper follows the exact original main once, preserves failed exits,
 // leaves capture disabled unless requested, and fails missing image evidence.
 char marker[]="owned-fixture";char* argv[]={marker,nullptr};
 unsetenv("LIE_DIAG_CODEOBJECT_DIRECTORY");
 assert(__wrap_main(1,argv)==0 && main_calls==1);
 auto capture=prepare("wrapped");mode=0;
 assert(setenv("LIE_DIAG_CODEOBJECT_DIRECTORY",capture.c_str(),1)==0);
 main_result=7;assert(__wrap_main(1,argv)==7 && main_calls==2);
 assert(!std::filesystem::exists(capture/"loaded-codeobjects.json"));
 main_result=0;assert(__wrap_main(1,argv)==0 && main_calls==3);
 assert(lie::qualify::code_input(capture/"loaded-parent-storage.hsaco")==images[0]);
 assert(setenv("LIE_DIAG_CODEOBJECT_DIRECTORY",(root/"absent").c_str(),1)==0);
 assert(__wrap_main(1,argv)==1 && main_calls==4);
 unsetenv("LIE_DIAG_CODEOBJECT_DIRECTORY");
 std::filesystem::remove_all(root);
 std::puts("Mock loader: 2 exact images, 6 negative controls, 4 main-wrapper paths; no GPU execution");return 0;
}
