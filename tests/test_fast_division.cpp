// SPDX-License-Identifier: MIT
#include "lie/fast_division.h"
#include "reference/fast_division_original.hpp"
#include <cstring>
#include <iostream>
extern "C" bool lie_test_fast_division_c(uint64_t,lie_fast_division_values *);
static void require(bool ok,const char *message) {
    if(!ok)throw std::runtime_error(message);
}
static void compare(uint64_t d,size_t &cases) {
    const auto original=lie::fast_division_reference::init_fastdiv_values(d);
    lie_fast_division_values c{},cpp{};
    require(lie_test_fast_division_c(d,&c)&&lie_fast_division_make(d,&cpp),
            "Valid original host metadata refused");
    require(c.multiplier==original.x&&c.shift==original.y&&c.divisor==original.z,
            "C17 metadata differs from the original");
    require(cpp.multiplier==c.multiplier&&cpp.shift==c.shift&&cpp.divisor==c.divisor,
            "C17 and C++ header consumers differ");
    ++cases;
}
int main() {
    try {
        size_t cases=0;
        for(uint64_t d=1;d<=65536;++d)compare(d,cases);
        for(unsigned bit=1;bit<32;++bit) {
            const uint64_t power=UINT64_C(1)<<bit;
            for(uint64_t d:{power-1,power,power+1})compare(d,cases);
        }
        uint32_t state=0x8a17c319;
        for(size_t i=0;i<65536;++i) {
            state=state*UINT32_C(1664525)+UINT32_C(1013904223);
            compare(state?state:1,cases);
        }
        compare(UINT32_MAX,cases);
        compare(UINT32_MAX-1,cases);
        lie_fast_division_values saved{123,456,789};
        for(uint64_t d:{UINT64_C(0),UINT64_C(1)<<32,UINT64_MAX}) {
            bool refused=false;
            try {lie::fast_division_reference::init_fastdiv_values(d);}
            catch(const std::runtime_error&) {refused=true;}
            require(refused,"Original invalid-bound oracle unexpectedly accepted");
            auto c=saved,cpp=saved;
            require(!lie_test_fast_division_c(d,&c)&&!lie_fast_division_make(d,&cpp),
                    "Invalid host metadata accepted");
            require(std::memcmp(&saved,&c,sizeof(c))==0&&std::memcmp(&saved,&cpp,sizeof(cpp))==0,
                    "Refused metadata published partial output");
        }
        require(!lie_test_fast_division_c(1,nullptr)&&!lie_fast_division_make(1,nullptr),
                "Null host metadata output accepted");
        std::cout<<"original_host_metadata_cases="<<cases
                 <<" c17_and_cpp=true gpu_execution=false device_division_qualified=false\n";
        return 0;
    } catch(const std::exception &e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
