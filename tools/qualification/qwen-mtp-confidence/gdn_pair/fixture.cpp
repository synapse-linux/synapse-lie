// SPDX-License-Identifier: MIT
// Synthetic GDN only. Exercise a pending rank-one update across batch boundaries.
#include "lie/qwen_recurrent.h"
#include <hip/hip_runtime_api.h>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <vector>

using Item = lie_qwen_gdn_batch_item;
extern "C" void gdn_forward(bool,const Item*,const float*,const float*);
extern "C" void gdn_materialize(float*,float*,float*);

namespace {
constexpr unsigned users=8, layers=36, steps=16, k=16, v=48, dim=128;
constexpr unsigned matrix=v*dim*dim, vector=v*dim, keys=k*dim;
constexpr unsigned update=keys+2*v+vector, channels=2*keys+vector, guard=128;
constexpr unsigned pair_stride=update+guard;
constexpr unsigned rejected[steps]={3,5,5,4,4,5,5,5,6,5,3,4,5,5,6,6};

void check(hipError_t err) {
    if (err!=hipSuccess) throw std::runtime_error(hipGetErrorString(err));
}
void require(bool ok,const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

template<class T> struct Buffer {
    T *p{};
    size_t n;
    explicit Buffer(size_t size): n(size) { check(hipMalloc(reinterpret_cast<void **>(&p),n*sizeof(T))); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    ~Buffer() { if (hipFree(p)!=hipSuccess) std::abort(); }
    void fill(int b) { check(hipMemset(p,b,n*sizeof(T))); }
    void load(const std::vector<T>& data) {
        require(data.size()<=n,"input overflow");
        check(hipMemcpy(p,data.data(),data.size()*sizeof(T),hipMemcpyHostToDevice));
    }
};
void seed(Buffer<float>& b,uint32_t x,float amplitude,float bias=0) {
    std::vector<float> data(b.n);
    for(auto& f:data) {
        x ^= x<<13;
        x ^= x>>17;
        x ^= x<<5;
        f=bias+amplitude*(static_cast<int>(x>>8)-8388608)/8388608.0f;
    }
    b.load(data);
}

using Mask=std::array<unsigned,steps>;
Mask trajectory() {
    Mask result{};
    for(unsigned t=0;t<steps;++t) {
        for(unsigned j=0;j<users-rejected[t];++j)
            result[t]|=1u<<((t*3+j)%users);
    }
    return result;
}

struct Inputs {
    Buffer<float> q{steps*users*2*keys}, key{q.n}, ab{steps*users*4*v};
    Buffer<float> conv{steps*users*2*channels}, a{v}, dt{v};
    Inputs() {
        seed(q,23,0.14f);
        seed(key,83,0.14f);
        seed(ab,119,1.8f);
        seed(conv,179,0.95f);
        seed(a,52,0.15f,-0.2f);
        seed(dt,12,0.45f);
    }
};

struct Pass {
    const bool late;
    const unsigned depth;
    Buffer<float> state, bank, raw;
    Buffer<Item> items;
    std::vector<Item> host;
    Inputs& in;
    Pass(bool pending,unsigned count,Inputs& data):late(pending),depth(count),
        state(depth*users*matrix+guard),bank(depth*users*(late?2*pair_stride:matrix)+guard),
        raw(users*2*vector+guard),items(steps*depth*users),host(items.n),in(data) {}

    Item *group(unsigned t,unsigned layer) { return &host[(t*depth+layer)*users]; }
    void prepare(const Mask& masks) {
        for(unsigned t=0;t<steps;++t) for(unsigned l=0;l<depth;++l) for(unsigned u=0;u<users;++u) {
            Item &x=group(t,l)[u];
            const unsigned id=l*users+u, input=t*users+u;
            x.n_tokens=2;
            x.conv_scratch=in.conv.p+input*2*channels;
            x.qn=in.q.p+input*2*keys;
            x.kn=in.key.p+input*2*keys;
            x.alpha_beta=in.ab.p+input*4*v;
            x.state=state.p+id*matrix;
            x.raw=raw.p+u*2*vector;
            float **p=x.state_snapshots.rows;
            if (late) {
                p[0]=bank.p+(id*2+(t%2))*pair_stride;
                p[1]=t && (masks[t-1]&(1u<<u)) ? bank.p+(id*2+1-t%2)*pair_stride : nullptr;
                require(p[0]!=p[1],"update overwritten while in use");
            } else p[0]=bank.p+id*matrix;
        }
        items.load(host);
    }
    void advance(unsigned t,unsigned mask) {
        for(unsigned l=0;l<depth;++l)
            gdn_forward(late,items.p+(t*depth+l)*users,in.a.p,in.dt.p);
        if (!late)
            for(unsigned u=0;u<users;++u) if (!(mask&(1u<<u)))
                for(unsigned l=0;l<depth;++l) {
                    const auto &x=group(t,l)[u];
                    gdn_materialize(x.state,x.state_snapshots.rows[0],nullptr);
                }
        check(hipGetLastError());
    }
    // A final flush pays for canonical state on every accepted last position.
    void flush(unsigned mask) {
        if (!late) return;
        for(unsigned u=0;u<users;++u) if (mask&(1u<<u))
            for(unsigned l=0;l<depth;++l) {
                const auto &x=group(steps-1,l)[u];
                gdn_materialize(x.state,x.state,x.state_snapshots.rows[0]);
            }
        check(hipGetLastError());
    }
};

std::vector<uint32_t> words(const float *p,size_t n) {
    std::vector<uint32_t> out(n);
    check(hipMemcpy(out.data(),p,4*n,hipMemcpyDeviceToHost));
    return out;
}
bool equal(const std::vector<uint32_t>& ref,const std::vector<uint32_t>& actual) {
    if (ref.size()!=actual.size()) return false;
    for(size_t i=0;i<ref.size();++i)
        if(ref[i]!=actual[i] || !std::isfinite(std::bit_cast<float>(ref[i]))) return false;
    return true;
}
void compare(const char *stage,unsigned trial,unsigned step,const float *a,const float *b,size_t n) {
    auto x=words(a,n),y=words(b,n);
    if(!equal(x,y)) {
        size_t i=0;
        while(i<n && x[i]==y[i] && std::isfinite(std::bit_cast<float>(x[i]))) ++i;
        std::fprintf(stderr,"%s trial %u step %u word %zu %08x %08x\n",stage,trial,step,i,x.at(i),y.at(i));
        throw std::runtime_error("bit mismatch or nonfinite word");
    }
    y[n/2]^=1;
    require(!equal(x,y),"one-bit defect undetected");
}
void intact(const float *p) {
    for(auto x:words(p,guard)) require(x==0xa5a5a5a5u,"guard");
}

void validate(Inputs& inputs) {
    Pass a(false,1,inputs),b(true,1,inputs);
    Buffer<float> restored(users*matrix);
    Mask all{},none{},alternate{};
    all.fill(255);
    for(unsigned i=0;i<steps;++i) alternate[i]=i%2?0x55:0xaa;
    unsigned trial=0;
    for(const auto& mask:{none,all,alternate,trajectory()}) {
        for(auto *arm:{&a,&b}) {
            arm->prepare(mask);
            arm->bank.fill(0xa5);
            arm->raw.fill(0xa5);
            seed(arm->state,4711+trial,0.3f);
            check(hipMemset(arm->state.p+users*matrix,0xa5,4*guard));
        }
        for(unsigned t=0;t<steps;++t) {
            a.advance(t,mask[t]);
            b.advance(t,mask[t]);
            check(hipDeviceSynchronize());
            compare("raw",trial,t,a.raw.p,b.raw.p,users*2*vector);
            for(unsigned u=0;u<users;++u) {
                const auto &x=b.group(t,0)[u];
                gdn_materialize(restored.p+u*matrix,x.state,
                                mask[t]&(1u<<u)?x.state_snapshots.rows[0]:nullptr);
                intact(x.state_snapshots.rows[0]+update);
            }
            check(hipDeviceSynchronize());
            compare("state",trial,t,a.state.p,restored.p,users*matrix);
        }
        b.flush(mask.back());
        check(hipDeviceSynchronize());
        compare("flush",trial,steps,a.state.p,b.state.p,users*matrix);
        for(auto *arm:{&a,&b}) {
            intact(arm->state.p+users*matrix);
            intact(arm->bank.p+arm->bank.n-guard);
            intact(arm->raw.p+users*2*vector);
        }
        ++trial;
    }
    std::printf("{\"trials\":%u,\"steps\":%u,\"raw\":%u,\"state\":%u,\"flush\":%u,"
                "\"guard\":%u,\"bit_fault\":true}\n",trial,steps,trial*steps*users*2*vector,
                trial*steps*users*matrix,trial*users*matrix,guard);
    std::fflush(stdout);
}

void measure(Inputs& inputs) {
    const auto mask=trajectory();
    Pass a(false,layers,inputs),b(true,layers,inputs);
    a.prepare(mask);
    b.prepare(mask);
    hipEvent_t begin,end;
    check(hipEventCreate(&begin));
    check(hipEventCreate(&end));
    for(unsigned i=0;i<28;++i) {
        auto &arm=(i%4==1 || i%4==2)?b:a;
        arm.state.fill(0);
        check(hipDeviceSynchronize());
        check(hipEventRecord(begin));
        for(unsigned t=0;t<steps;++t) arm.advance(t,mask[t]);
        arm.flush(mask.back());
        check(hipEventRecord(end));
        check(hipEventSynchronize(end));
        float ms=0;
        check(hipEventElapsedTime(&ms,begin,end));
        require(ms>0 && std::isfinite(ms),"bad timer");
        std::printf("{\"index\":%u,\"pending\":%u,\"layers\":%u,\"ms\":%.9g}\n",
                    i,unsigned(arm.late),layers,double(ms));
    }
    check(hipEventDestroy(begin));
    check(hipEventDestroy(end));
    // Both arms have completed their final timed iteration with the same initial conditions.
    for(unsigned l=0;l<layers;++l)
        compare("final",4,l,a.state.p+l*users*matrix,b.state.p+l*users*matrix,users*matrix);
    std::printf("{\"final_state\":%u}\n",layers*users*matrix);
}
} // namespace

int main(int argc,char **argv) {
    if(argc==2 && std::string_view(argv[1])=="--build-info") {
        std::puts(R"({"build_id":"g01-gdn-pair-r1","synthetic":true})");
        return 0;
    }
    if(argc!=1) return 2;
    try {
        hipDeviceProp_t prop{};
        check(hipGetDeviceProperties(&prop,0));
        require(std::string_view(prop.gcnArchName).starts_with("gfx1151"),"wrong device");
        Inputs inputs;
        validate(inputs);
        measure(inputs);
        return 0;
    } catch(const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 1;
    }
}
