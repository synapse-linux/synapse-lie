// SPDX-License-Identifier: MIT
// Real temporary-file mmap/FD ownership and selected parsers, no model/GPU.
#include "lie/file_mapping.h"
#include "lie/gguf.h"
#include "src/core/gguf_reader.hpp"
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <memory>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
static std::atomic<int> map_failure{0},unmap_failure{0},fd_failure{0};
static unsigned maps=0,unmaps=0,advice=0,closed=0;
static int released_number=-1;
static lie_file_mapping **reentrant=nullptr;
extern "C" void *__real_mmap(void*,size_t,int,int,int,off_t);
extern "C" void *__wrap_mmap(void *a,size_t bytes,int prot,int flags,int fd,off_t at) {
    assert(!a&&prot==PROT_READ&&flags==MAP_PRIVATE&&at==0&&fd>=0);
    if(map_failure.exchange(0)){errno=ENOMEM;return MAP_FAILED;}
    void *p=__real_mmap(a,bytes,prot,flags,fd,at);if(p!=MAP_FAILED)++maps;return p;
}
extern "C" int __real_munmap(void*,size_t);
extern "C" int __wrap_munmap(void *p,size_t n) {
    if(reentrant) {
        auto **slot=reentrant;reentrant=nullptr;auto *before=*slot;lie_error e{};
        assert(lie_file_mapping_close(slot,&e)==LIE_INVALID&&*slot==before);
    }
    if(unmap_failure.exchange(0)){errno=EBUSY;return -1;}
    int rc=__real_munmap(p,n);if(!rc)++unmaps;return rc;
}
extern "C" int __real_close(int);
extern "C" int __wrap_close(int fd) {
    int rc=__real_close(fd);if(!rc)++closed;
    if(fd_failure.exchange(0)){released_number=fd;errno=EIO;return -1;}
    return rc;
}
extern "C" int __real_madvise(void*,size_t,int);
extern "C" int __wrap_madvise(void *p,size_t n,int what) {
    assert(what==MADV_SEQUENTIAL);++advice;return __real_madvise(p,n,what);
}
static void number(std::vector<unsigned char>& b,uint64_t n,unsigned width) {
    for(unsigned i=0;i<width;++i)b.push_back((unsigned char)(n>>(8*i)));
}
static void text(std::vector<unsigned char>& b,const std::string& s) {
    number(b,s.size(),8);b.insert(b.end(),s.begin(),s.end());
}
static std::vector<unsigned char> gguf(unsigned index,unsigned count) {
    std::vector<unsigned char> b{'G','G','U','F'};
    number(b,3,4);number(b,1,8);number(b,count>1?4:1,8);
    text(b,"general.architecture");number(b,8,4);text(b,"qwen38");
    if(count>1) {
        text(b,"split.count");number(b,4,4);number(b,count,4);
        text(b,"split.no");number(b,4,4);number(b,index,4);
        text(b,"split.tensors.count");number(b,10,4);number(b,count,8);
    }
    text(b,"tensor_"+std::to_string(index));number(b,1,4);number(b,4,8);
    number(b,0,4);number(b,0,8);while(b.size()%32)b.push_back(0);
    const float values[]{1,2,3,4};auto *p=(const unsigned char*)values;
    b.insert(b.end(),p,p+sizeof(values));return b;
}
struct Files {
    std::filesystem::path dir;
    Files(){char path[]="/tmp/lie-mapping-XXXXXX";assert(mkdtemp(path));dir=path;}
    std::string write(const char *name,const std::vector<unsigned char>& bytes) {
        auto path=(dir/name).string();int fd=open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL,0600);
        assert(fd>=0);size_t done=0;
        while(done<bytes.size()){auto n=::write(fd,bytes.data()+done,bytes.size()-done);assert(n>0);done+=(size_t)n;}
        assert(!close(fd));return path;
    }
    ~Files(){std::filesystem::remove_all(dir);}
};
static void raw_owner(const std::string& path) {
    lie_error e{};lie_file_mapping *m=nullptr;
    assert(lie_file_mapping_open(path.c_str(),O_WRONLY,&m,&e)==LIE_INVALID&&!m);
    assert(lie_file_mapping_open(path.c_str(),O_RDONLY,&m,&e)==LIE_OK&&m);
    map_failure=1;assert(lie_file_mapping_map(m,4096,false,&e)==LIE_RESOURCE_LIMIT);
    assert(lie_file_mapping_close(&m,&e)==LIE_OK&&!m);
    assert(lie_file_mapping_open(path.c_str(),O_RDONLY,&m,&e)==LIE_OK);
    assert(lie_file_mapping_map(m,128,true,&e)==LIE_OK);
    const void *view=lie_file_mapping_data(m,nullptr);assert(view);
    unsigned before=closed;auto *saved=m;unmap_failure=1;
    assert(lie_file_mapping_close(&m,&e)==LIE_BACKEND_FAILED&&m==saved&&closed==before);
    assert(!lie_file_mapping_data(m,nullptr)&&lie_file_mapping_descriptor(m)==-1);
    assert(!std::memcmp(view,"GGUF",4)); // Failed munmap retained the actual mapping.
    reentrant=&m;assert(lie_file_mapping_close(&m,&e)==LIE_OK&&!m);
    assert(lie_file_mapping_open(path.c_str(),O_RDONLY,&m,&e)==LIE_OK);
    fd_failure=1;assert(lie_file_mapping_close(&m,&e)==LIE_BACKEND_FAILED&&m);
    int reused=open(path.c_str(),O_RDONLY);assert(reused==released_number);
    assert(lie_file_mapping_close(&m,&e)==LIE_OK&&!m&&fcntl(reused,F_GETFD)>=0);
    assert(!close(reused));
}
static void c17_payload(const std::string& path) {
    lie_error e{};lie_gguf_catalog *c=nullptr;
    assert(lie_gguf_catalog_open(path.c_str(),&c,&e)==LIE_OK&&c);
    lie_gguf_payload *p=nullptr;unsigned before=advice;
    assert(lie_gguf_payload_open(c,&p,&e)==LIE_OK&&p&&advice==before);
    const void *data=nullptr;size_t n=0;
    assert(lie_gguf_payload_tensor(p,"tensor_0",&data,&n,&e)==LIE_OK&&n==16);
    const float expected[]{1,2,3,4};assert(!std::memcmp(data,expected,16));
    unmap_failure=1;auto *saved=p;
    assert(lie_gguf_payload_close_checked(&p,&e)==LIE_BACKEND_FAILED&&p==saved);
    assert(lie_gguf_payload_check_identity(p,&e)!=LIE_OK);
    assert(lie_gguf_payload_close_checked(&p,&e)==LIE_OK&&!p);
    map_failure=1;assert(lie_gguf_payload_open(c,&p,&e)==LIE_RESOURCE_LIMIT&&!p);
    map_failure=fd_failure=1;
    assert(lie_gguf_payload_open(c,&p,&e)==LIE_RESOURCE_LIMIT&&p&&std::strstr(e.message,"cleanup"));
    assert(lie_gguf_payload_close_checked(&p,&e)==LIE_OK&&!p);
    fd_failure=1;assert(lie_gguf_catalog_close_checked(&c,&e)==LIE_BACKEND_FAILED&&c);
    assert(lie_gguf_catalog_check_identity(c,&e)!=LIE_OK);
    assert(lie_gguf_catalog_close_checked(&c,&e)==LIE_OK&&!c);
}
static void qwen_reader(const std::string& path,unsigned count) {
    std::shared_ptr<gufo::core::GgufReader> r;std::string e;
    assert(gufo::core::GgufReader::LieOpenFile(path,&r,&e)&&r);
    // Move both single-file owners and split parents whose metadata borrows
    // the first shard. The parent must continue to pin that shard after moves.
    auto moved=std::make_shared<gufo::core::GgufReader>(std::move(*r));
    assert(!r->GetMetadataCount());r=moved;
    std::shared_ptr<gufo::core::GgufReader> replacement;
    assert(gufo::core::GgufReader::LieOpenFile(path,&replacement,&e));
    *replacement=std::move(*r);r=replacement;
    assert(r->GetMappedRegions().size()==count&&r->GetTensorCount()==count);
    if(count>1)assert(r->GetMetadataUint32("split.count")==count);
    const float expected[]{1,2,3,4};
    for(unsigned i=0;i<count;++i) {
        auto *t=r->FindTensor("tensor_"+std::to_string(i));
        assert(t&&t->size_bytes==16&&!std::memcmp(t->data,expected,16));
    }
    unmap_failure=1;auto saved=r;
    assert(!r->LieClose(&e)&&r==saved);
    assert(r->LieClose(&e));r.reset();saved.reset();
}
int main() {
    Files files;auto single=files.write("single.gguf",gguf(0,1));
    raw_owner(single);c17_payload(single);qwen_reader(single,1);
    auto first=files.write("split-00001-of-00002.gguf",gguf(0,2));
    auto second=files.write("split-00002-of-00002.gguf",gguf(1,2));
    qwen_reader(first,2);qwen_reader(second,2);
    auto missing=files.write("missing-00001-of-00002.gguf",gguf(0,2));
    std::shared_ptr<gufo::core::GgufReader> r;std::string error;
    assert(!gufo::core::GgufReader::LieOpenFile(missing,&r,&error)&&r);
    unmap_failure=1;assert(!r->LieClose(&error)&&r);assert(r->LieClose(&error));r.reset();
    auto bad=files.write("bad.gguf",std::vector<unsigned char>(24,0));
    assert(!gufo::core::GgufReader::LieOpenFile(bad,&r,&error)&&r);
    unmap_failure=1;assert(!r->LieClose(&error)&&r);assert(r->LieClose(&error));r.reset();
    lie_gguf_catalog *c=nullptr;lie_error e{};
    assert(lie_gguf_catalog_open(bad.c_str(),&c,&e)!=LIE_OK&&!c);
    fd_failure=1;
    assert(lie_gguf_catalog_open(bad.c_str(),&c,&e)!=LIE_OK&&c&&std::strstr(e.message,"cleanup"));
    assert(lie_gguf_catalog_close_checked(&c,&e)==LIE_OK&&!c);
    assert(maps==unmaps);
    std::printf("CPU shared Qwen/GLM mapping: %u maps/unmaps, single/split/partial readers, exact F32 bytes and failed release/FD reuse pass; no GPU/model forward\n",maps);
}
