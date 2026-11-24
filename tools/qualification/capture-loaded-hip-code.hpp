// SPDX-License-Identifier: MIT
// Inspect only this process's loaded executable images, never model payloads.
#ifndef LIE_QUALIFY_CAPTURE_LOADED_HIP_CODE_HPP
#define LIE_QUALIFY_CAPTURE_LOADED_HIP_CODE_HPP
#include <hsa/hsa_ven_amd_loader.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>
namespace lie::qualify {
struct LoadedImages {
 std::filesystem::path root;
 std::array<std::vector<unsigned char>,3> expected;
 std::array<std::size_t,3> stored{};
 hsa_ven_amd_loader_1_03_pfn_t api{};
 unsigned matched=0,memory_objects=0;
 bool callback_error=false;
 unsigned targets=2;
};
inline constexpr std::array<const char*,3> image_roles={"parent","candidate","carry"};
inline std::vector<unsigned char> code_input(const std::filesystem::path&p){
 int fd=open(p.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
 if(fd<0)throw std::runtime_error("Cannot read expected code image");
 struct stat st{};
 if(fstat(fd,&st)||!S_ISREG(st.st_mode)||st.st_size<64||st.st_size>16*1024*1024){close(fd);throw std::runtime_error("Expected code image bound");}
 std::vector<unsigned char> bytes;
 try{bytes.resize(static_cast<size_t>(st.st_size));}catch(...){close(fd);throw;}
 size_t used=0;
 while(used<bytes.size()){auto n=read(fd,bytes.data()+used,bytes.size()-used);if(n<0&&errno==EINTR)continue;if(n<=0){close(fd);throw std::runtime_error("Short expected code image");}used+=size_t(n);}
 if(close(fd))throw std::runtime_error("Expected code image close");
 if(std::memcmp(bytes.data(),"\x7f" "ELF",4))throw std::runtime_error("Expected ELF code image");
 return bytes;
}
inline void save_code(const std::filesystem::path&p,const void*base,size_t size){
 int fd=open(p.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600);
 if(fd<0)throw std::runtime_error("Cannot preserve loaded code image");
 size_t used=0;auto*bytes=static_cast<const unsigned char*>(base);
 while(used<size){auto n=write(fd,bytes+used,size-used);if(n<0&&errno==EINTR)continue;if(n<=0){close(fd);throw std::runtime_error("Loaded code image write");}used+=size_t(n);}
 int rc=fsync(fd);int closed=close(fd);
 if(rc||closed)throw std::runtime_error("Loaded code image sync/close");
}
inline hsa_status_t loaded_object(hsa_executable_t,hsa_loaded_code_object_t object,void*data){
 auto&c=*static_cast<LoadedImages*>(data);
 try{
  uint32_t kind=0;auto get=[&](auto attr,void*out){if(c.api.hsa_ven_amd_loader_loaded_code_object_get_info(object,attr,out)!=HSA_STATUS_SUCCESS)throw std::runtime_error("Loaded code query");};
  get(HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_CODE_OBJECT_STORAGE_TYPE,&kind);
  if(kind!=HSA_VEN_AMD_LOADER_CODE_OBJECT_STORAGE_TYPE_MEMORY)return HSA_STATUS_SUCCESS;
  uint64_t base=0,size=0;get(HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_CODE_OBJECT_STORAGE_MEMORY_BASE,&base);get(HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_CODE_OBJECT_STORAGE_MEMORY_SIZE,&size);
  if(!base||size<64||size>64*1024*1024||base>UINT64_MAX-size)throw std::runtime_error("Loaded code memory bound");
  ++c.memory_objects;const auto*ptr=reinterpret_cast<const unsigned char*>(static_cast<uintptr_t>(base));
  for(unsigned i=0;i<c.targets;++i){
   if(c.matched&(1u<<i))continue;
   if(size<c.expected[i].size()||std::memcmp(ptr,c.expected[i].data(),c.expected[i].size()))continue;
   save_code(c.root/("loaded-"+std::string(image_roles[i])+"-storage.hsaco"),ptr,size);
   c.stored[i]=size;c.matched|=1u<<i;
  }
  return HSA_STATUS_SUCCESS;
 }catch(...){c.callback_error=true;return HSA_STATUS_ERROR;}
}
inline hsa_status_t loaded_executable(hsa_executable_t e,void*data){
 auto&c=*static_cast<LoadedImages*>(data);
 return c.api.hsa_ven_amd_loader_executable_iterate_loaded_code_objects(e,loaded_object,data);
}
enum class LoadedImageScope { native_only, native_and_candidate, three_arm_carry };
inline void capture_loaded_images(const std::filesystem::path&root,LoadedImageScope scope){
 LoadedImages c{root,{}};
 switch(scope){
 case LoadedImageScope::native_only:c.targets=1;break;
 case LoadedImageScope::native_and_candidate:c.targets=2;break;
 case LoadedImageScope::three_arm_carry:c.targets=3;break;
 default:throw std::runtime_error("Invalid loaded-image scope");
 }
 for(unsigned i=0;i<c.targets;++i)c.expected[i]=code_input(root/("expected-"+std::string(image_roles[i])+".hsaco"));
 if(scope==LoadedImageScope::three_arm_carry)for(unsigned i=0;i<c.targets;++i)for(unsigned j=0;j<i;++j)
  if(c.expected[i]==c.expected[j])throw std::runtime_error("Expected carry-study code roles must be distinct");
 auto status=hsa_system_get_major_extension_table(HSA_EXTENSION_AMD_LOADER,1,sizeof(c.api),&c.api);
 if(status!=HSA_STATUS_SUCCESS||!c.api.hsa_ven_amd_loader_iterate_executables||
    !c.api.hsa_ven_amd_loader_executable_iterate_loaded_code_objects||
    !c.api.hsa_ven_amd_loader_loaded_code_object_get_info)
   throw std::runtime_error("Required HSA loader extension unavailable");
 status=c.api.hsa_ven_amd_loader_iterate_executables(loaded_executable,&c);
 const bool passed=status==HSA_STATUS_SUCCESS&&!c.callback_error&&c.matched==((1u<<c.targets)-1u);
 std::string report="{\"passed\":"+std::string(passed?"true":"false")+",\"memory_objects_observed\":"+std::to_string(c.memory_objects)+",\"targets\":[";
 for(unsigned i=0;i<c.targets;++i){if(i)report+=",";report+="{\"name\":\""+std::string(image_roles[i])+"\",\"expected_prefix_bytes\":"+std::to_string(c.expected[i].size())+",\"loaded_storage_bytes\":"+std::to_string(c.stored[i])+"}";}
 report+="]}\n";save_code(root/"loaded-codeobjects.json",report.data(),report.size());
 if(!passed)throw std::runtime_error("Expected loaded native/candidate code images not found");
}
// Existing two/three-arm fixtures keep their original strict requirements.
inline void capture_loaded_images(const std::filesystem::path&root,bool include_carry=false){
 capture_loaded_images(root,include_carry?LoadedImageScope::three_arm_carry:LoadedImageScope::native_and_candidate);
}
}
#endif
