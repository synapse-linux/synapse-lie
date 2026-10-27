// SPDX-License-Identifier: MIT
// Shared actual graph-node contract; host tests never dereference device pointers.
template<class T> static T graph_arg(const hipKernelNodeParams& p,unsigned i) {
    T value{};
    if(!p.kernelParams || !p.kernelParams[i]) throw std::runtime_error("Missing graph argument");
    std::memcpy(&value,p.kernelParams[i],sizeof(value));
    return value;
}
static void validate_wave_scale_graph(const hipKernelNodeParams& p,
                                     const lie_hmn_binding& b,unsigned v) {
    if(p.gridDim.x!=b.rows || p.gridDim.y!=1 || p.gridDim.z!=1 ||
       p.blockDim.x!=256 || p.blockDim.y!=1 || p.blockDim.z!=1 ||
       p.sharedMemBytes!=0 || p.extra!=nullptr ||
       p.func!=lie_qualify_hc_moe_wave_scale_kernel(v))
        throw std::runtime_error("Graph launch geometry/function mismatch");
    const unsigned slots[]={LIE_HMN_RES,LIE_HMN_EXPERT,LIE_HMN_WEIGHTS,
        LIE_HMN_SHARED,LIE_HMN_GATE,LIE_HMN_INJECT,LIE_HMN_GAMMA,
        LIE_HMN_SCALES,LIE_HMN_HALF,LIE_HMN_NEXT_W,LIE_HMN_NEXT};
    const unsigned args[]={0,1,2,3,4,7,9,10,13,14,15};
    for(unsigned i=0;i<11;++i)
        if(graph_arg<void*>(p,args[i])!=b.buffer[slots[i]].data)
            throw std::runtime_error("Graph borrowed pointer mismatch");
    if(graph_arg<unsigned>(p,5)!=b.gate_stride ||
       graph_arg<unsigned>(p,6)!=b.used || graph_arg<unsigned>(p,8)!=b.parts ||
       graph_arg<unsigned>(p,11)!=b.hidden ||
       std::bit_cast<unsigned>(graph_arg<float>(p,12))!=std::bit_cast<unsigned>(1e-6f))
        throw std::runtime_error("Graph scalar argument mismatch");
    std::printf("{\"graph_binding\":%u,\"argument_values_checked\":16,"
                "\"pointer_values_checked\":11,\"grid\":[%u,1,1],"
                "\"block\":[256,1,1],\"gate_stride\":%u,\"used\":%u,"
                "\"parts\":%u,\"hidden\":%u,\"eps_bits\":%u,"
                "\"in_place_next\":true,\"distinct_function\":true}\n",
                v,b.rows,b.gate_stride,b.used,b.parts,b.hidden,
                std::bit_cast<unsigned>(1e-6f));
}
