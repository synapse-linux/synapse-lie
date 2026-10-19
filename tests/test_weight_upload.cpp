// SPDX-License-Identifier: MIT
// Actual HIP leaves + C17 pipeline, deferred CPU fake copies. NOT-INFERENCE.
#include "lie/hip_weight_upload.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
struct Copy {void* destination;const void* source;size_t bytes;};
struct Stream {std::vector<Copy> copies;};
struct SDK {
    std::mutex mutex;
    std::map<void*,char> live;
    std::vector<char> events;
    std::atomic<char> fault{0};
    std::atomic<int> direct_errno{0};
    std::atomic<int> interrupted_reads{0};
    std::atomic<bool> eof{false},short_reads{false};
    bool partial=false,reenter=false;
    lie_weight_upload **owner=nullptr;
    ~SDK(){assert(live.empty());}
};
static SDK *sdk;
static std::atomic<int> fail_create{-1},create_calls{0},fail_close{0},failed_descriptor{-1};
extern "C" int __real_close(int);
extern "C" int __wrap_close(int fd) {
    int rc=__real_close(fd);
    if(fail_close.exchange(0)){failed_descriptor=fd;errno=EIO;return -1;}
    return rc;
}
extern "C" ssize_t __real_pread(int,void*,size_t,off_t);
extern "C" ssize_t __wrap_pread(int fd,void *p,size_t n,off_t at) {
    if(sdk->interrupted_reads.exchange(0)){errno=EINTR;return -1;}
    if(sdk->eof)return 0;
    if(sdk->direct_errno.load()&&(fcntl(fd,F_GETFL)&O_DIRECT)) {
        errno=sdk->direct_errno.load();return -1;
    }
    if(sdk->short_reads)n=std::min(n,size_t(73));
    return __real_pread(fd,p,n,at);
}
extern "C" int __real_pthread_create(pthread_t*,const pthread_attr_t*,void*(*)(void*),void*);
extern "C" int __wrap_pthread_create(pthread_t *t,const pthread_attr_t *a,void*(*fn)(void*),void *p) {
    int call=create_calls++;
    if(call==fail_create.load())return EAGAIN;
    return __real_pthread_create(t,a,fn,p);
}
static unsigned count(char event) {
    std::lock_guard lock(sdk->mutex);return (unsigned)std::count(sdk->events.begin(),sdk->events.end(),event);
}
const char *hipGetErrorString(int) {return "injected staging fault";}
int hipHostMalloc(void **out,size_t bytes,unsigned flags) {
    std::lock_guard lock(sdk->mutex);sdk->events.push_back('A');assert(flags==0);
    assert(bytes==LIE_WEIGHT_UPLOAD_CHUNK+LIE_WEIGHT_UPLOAD_ALIGNMENT);
    if(sdk->fault!='A'||sdk->partial){assert(!posix_memalign(out,4096,bytes));sdk->live[*out]='A';}
    if(sdk->reenter) {
        lie_error e{};auto *before=*sdk->owner;
        assert(lie_weight_upload_close(sdk->owner,&e)==LIE_INVALID&&*sdk->owner==before);
    }
    return sdk->fault=='A'?1:0;
}
int hipStreamCreateWithFlags(void **out,unsigned flags) {
    std::lock_guard lock(sdk->mutex);sdk->events.push_back('C');assert(flags==hipStreamNonBlocking);
    if(sdk->fault!='C'||sdk->partial){*out=new Stream;sdk->live[*out]='C';}
    return sdk->fault=='C'?1:0;
}
int hipMemcpyAsync(void *destination,const void *source,size_t bytes,hipMemcpyKind kind,void *stream) {
    std::lock_guard lock(sdk->mutex);sdk->events.push_back('M');assert(kind==hipMemcpyHostToDevice&&bytes<=LIE_WEIGHT_UPLOAD_CHUNK);
    assert(sdk->live.at(stream)=='C');static_cast<Stream*>(stream)->copies.push_back({destination,source,bytes});
    return sdk->fault=='M'?1:0;
}
int hipStreamSynchronize(void *stream) {
    std::lock_guard lock(sdk->mutex);sdk->events.push_back('D');
    assert(sdk->live.at(stream)=='C');if(sdk->fault=='D')return 1;
    auto *s=static_cast<Stream*>(stream);
    for(auto& copy:s->copies)std::memcpy(copy.destination,copy.source,copy.bytes);
    s->copies.clear();return 0;
}
int hipStreamDestroy(void *stream) {
    std::lock_guard lock(sdk->mutex);sdk->events.push_back('R');
    assert(sdk->live.at(stream)=='C');if(sdk->fault=='R')return 1;
    auto *s=static_cast<Stream*>(stream);assert(s->copies.empty());delete s;sdk->live.erase(stream);return 0;
}
int hipHostFree(void *buffer) {
    std::lock_guard lock(sdk->mutex);sdk->events.push_back('H');
    assert(sdk->live.at(buffer)=='A');if(sdk->fault=='H')return 1;
    std::free(buffer);sdk->live.erase(buffer);return 0;
}
struct File {
    int fd;std::vector<unsigned char> data;
    explicit File(size_t bytes):data(bytes) {
        char path[]="/tmp/lie-weight-upload-XXXXXX";fd=mkstemp(path);assert(fd>=0);assert(!unlink(path));
        for(size_t i=0;i<bytes;++i)data[i]=(unsigned char)((i*17+3)%251);
        size_t done=0;while(done<bytes){ssize_t n=write(fd,data.data()+done,bytes-done);assert(n>0);done+=(size_t)n;}
    }
    ~File(){assert(fcntl(fd,F_GETFD)>=0);assert(!close(fd));}
};
static lie_weight_upload *open(File &file,SDK &record) {
    sdk=&record;create_calls=0;lie_weight_upload *p=nullptr;record.owner=&p;
    lie_error e{};const lie_weight_upload_region region{file.fd,file.data.size()};
    assert(lie_hip_weight_upload_open(&region,1,&p,&e)==LIE_OK&&p);
    record.owner=nullptr;assert(create_calls==16&&count('A')==16&&count('C')==16);
    return p;
}
int main() {
    File file(LIE_WEIGHT_UPLOAD_CHUNK+16384);
    for(int direct:{0,EINVAL,EOPNOTSUPP}) {
        SDK record;sdk=&record;record.direct_errno=direct;
        lie_weight_upload *p=open(file,record);lie_error e{};
        std::thread other([&]{assert(lie_weight_upload_finish(p,&e)==LIE_WRONG_OWNER);});other.join();
        const size_t bytes=LIE_WEIGHT_UPLOAD_CHUNK+8193;std::vector<unsigned char> output(bytes,0);
        assert(lie_weight_upload_copy(p,0,7,bytes,output.data(),&e)==LIE_OK);
        assert(lie_weight_upload_finish(p,&e)==LIE_OK);
        assert(!std::memcmp(output.data(),file.data.data()+7,bytes));
        assert(count('M')==2&&count('D')==2);
        assert(lie_weight_upload_copy(p,0,file.data.size(),0,nullptr,&e)==LIE_OK);
        assert(lie_weight_upload_close(&p,&e)==LIE_OK&&!p);
        assert(count('D')==2&&count('R')==16&&count('H')==16);
    }
    {
        SDK record;record.direct_errno=EINVAL;record.interrupted_reads=1;record.short_reads=true;
        auto *p=open(file,record);lie_error e{};unsigned char output[1025]{};
        assert(lie_weight_upload_copy(p,0,31,sizeof(output),output,&e)==LIE_OK);
        assert(lie_weight_upload_finish(p,&e)==LIE_OK);
        assert(!std::memcmp(output,file.data.data()+31,sizeof(output)));
        assert(lie_weight_upload_close(&p,&e)==LIE_OK&&!p&&count('M')==1);
    }
    for(bool eof:{false,true}) {
        SDK record;record.direct_errno=EIO;record.eof=eof;
        auto *p=open(file,record);lie_error e{};unsigned char output=77;
        assert(lie_weight_upload_copy(p,0,1,1,&output,&e)==LIE_OK);
        assert(lie_weight_upload_finish(p,&e)==LIE_BACKEND_FAILED);
        assert(output==77&&!count('M'));
        assert(lie_weight_upload_close(&p,&e)==LIE_OK&&!p);
    }
    for(char failure:{'D','M','R','H'}) {
        SDK record;auto *p=open(file,record);lie_error e{};record.fault=failure;
        std::vector<unsigned char> output(1025,0);
        if(failure=='D'||failure=='M') {
            assert(lie_weight_upload_copy(p,0,13,output.size(),output.data(),&e)==LIE_OK);
            assert(lie_weight_upload_finish(p,&e)==LIE_BACKEND_FAILED);
            assert(count('M')==1);
        }
        // A failed async copy is uncertain even if its SDK return is failure.
        if(failure=='M')record.fault='D';
        auto *before=p;
        assert(lie_weight_upload_close(&p,&e)==LIE_BACKEND_FAILED&&p==before);
        assert(lie_weight_upload_finish(p,&e)==LIE_BACKEND_FAILED);
        record.fault=0;assert(lie_weight_upload_close(&p,&e)==LIE_OK&&!p);
        if(failure=='D'||failure=='M')assert(!std::memcmp(output.data(),file.data.data()+13,output.size())&&count('M')==1);
    }
    for(char failure:{'A','C'}) {
        SDK record;sdk=&record;record.fault=failure;record.partial=true;
        lie_weight_upload *p=nullptr;lie_error e{};const lie_weight_upload_region region{file.fd,file.data.size()};
        assert(lie_hip_weight_upload_open(&region,1,&p,&e)==LIE_BACKEND_FAILED&&p);
        record.fault=0;assert(lie_weight_upload_close(&p,&e)==LIE_OK&&!p);
    }
    {
        SDK record;sdk=&record;lie_weight_upload *p=nullptr;record.owner=&p;record.reenter=true;
        lie_error e{};const lie_weight_upload_region region{file.fd,file.data.size()};
        create_calls=0;fail_create=3;
        assert(lie_hip_weight_upload_open(&region,1,&p,&e)==LIE_BACKEND_FAILED&&p);
        fail_create=-1;assert(lie_weight_upload_close(&p,&e)==LIE_OK&&!p);
    }
    {
        SDK record;auto *p=open(file,record);lie_error e{};
        fail_close=1;assert(lie_weight_upload_close(&p,&e)==LIE_BACKEND_FAILED&&p);
        int reused=dup(file.fd);assert(reused>=0&&reused==failed_descriptor.load());
        assert(lie_weight_upload_close(&p,&e)==LIE_OK&&!p&&fcntl(reused,F_GETFD)>=0);assert(!close(reused));
    }
    {
        SDK record;auto *p=open(file,record);lie_error e{};unsigned char untouched=77;
        assert(lie_weight_upload_copy(p,0,file.data.size(),1,&untouched,&e)==LIE_INVALID&&untouched==77);
        assert(lie_weight_upload_finish(p,&e)==LIE_INVALID&&!count('M'));
        assert(lie_weight_upload_close(&p,&e)==LIE_OK&&!p);
    }
    std::puts("CPU C17 original weight pipeline: byte copies, bounds, partial creation, deferred SDK faults, thread/FD retirement pass; no GPU or model forward");
}
