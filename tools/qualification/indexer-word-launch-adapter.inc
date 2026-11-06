// SPDX-License-Identifier: MIT
// Shared verbatim by the actual HIP adapter and recorder-only CPU fixtures.
extern "C" bool lie_hip_qwen_indexer_float_carry(const lie_qwen_indexer_pair_binding*,void*);
extern "C" bool lie_hip_qwen_indexer_word_mark(const lie_qwen_indexer_pair_binding*,void*);
extern "C" hipError_t __real_hipLaunchKernel(const void*,dim3,dim3,void**,std::size_t,hipStream_t);
namespace {
constexpr const char *Score="_ZN12_GLOBAL__N_128IndexerQueryFloatCarry4ScoreEPKfPK6__halfPfjPKjjjjj";
constexpr const char *Native="_ZN3lie8qwen_hip9attention16SelectMarkKernelEPjPKfPKjjjjjj";
constexpr const char *Word="_ZN3lie8qwen_hip12indexer_word21IndexerWordMarkKernelEPjPKfPKjjjjjj";
template<class T>T value(void**args,unsigned i){T v{};std::memcpy(&v,args[i],sizeof v);return v;}
bool arguments(void**args,unsigned count){if(!args)return false;for(unsigned i=0;i<count;++i)if(!args[i])return false;return true;}
}
extern "C" bool lie_qualify_indexer_word_run(const lie_qwen_indexer_pair_binding*b,void*stream,bool candidate){
    if(!lie_indexer_word_launch_begin(b,reinterpret_cast<std::uintptr_t>(stream),candidate))return false;
    const bool actual=lie_hip_qwen_indexer_float_carry(b,stream);
    return lie_indexer_word_launch_end(actual);
}
extern "C" hipError_t __wrap_hipLaunchKernel(const void*function,dim3 grid,dim3 block,
    void**args,std::size_t shared,hipStream_t stream){
    if(!lie_indexer_word_launch_active())return __real_hipLaunchKernel(function,grid,block,args,shared,stream);
    const auto identity=reinterpret_cast<std::uintptr_t>(function);
    unsigned role=lie_indexer_word_launch_role(identity);
    if(!role&&lie_indexer_word_launch_discovery_allowed()){
        const char*symbol=hipKernelNameRefByPtr(function,stream);
        if(symbol){
            if(!std::strcmp(symbol,Score))role=LIE_INDEXER_WORD_SCORE;
            else if(!std::strcmp(symbol,Native))role=LIE_INDEXER_WORD_NATIVE;
            else if(!std::strcmp(symbol,Word))role=LIE_INDEXER_WORD_CANDIDATE;
        }
        if(!role||!lie_indexer_word_launch_bind(role,identity)){
            lie_indexer_word_launch_fail();return hipErrorInvalidValue;
        }
    }
    // Validate the registered identity before choosing the known argument ABI.
    if(!role||!arguments(args,role==LIE_INDEXER_WORD_SCORE?9:8)){
        lie_indexer_word_launch_fail();return hipErrorInvalidValue;
    }
    lie_indexer_word_launch_view v{};
    v.function=identity;v.stream=reinterpret_cast<std::uintptr_t>(stream);v.shared=shared;
    v.grid[0]=grid.x;v.grid[1]=grid.y;v.grid[2]=grid.z;
    v.block[0]=block.x;v.block[1]=block.y;v.block[2]=block.z;
    if(role==LIE_INDEXER_WORD_SCORE){
        v.query=value<const float*>(args,0);v.keys=value<const void*>(args,1);
        v.scores=value<float*>(args,2);v.rows=value<std::uint32_t>(args,3);
        v.position=value<const std::uint32_t*>(args,4);v.first=value<std::uint32_t>(args,5);
        v.ratio=value<std::uint32_t>(args,6);v.budget=value<std::uint32_t>(args,7);
        v.blocks=value<std::uint32_t>(args,8);
    }else{
        v.mask=value<std::uint32_t*>(args,0);v.scores=value<float*>(args,1);
        v.position=value<const std::uint32_t*>(args,2);v.first=value<std::uint32_t>(args,3);
        v.ratio=value<std::uint32_t>(args,4);v.budget=value<std::uint32_t>(args,5);
        v.words=value<std::uint32_t>(args,6);v.blocks=value<std::uint32_t>(args,7);
    }
    const unsigned action=lie_indexer_word_launch_observe(role,&v);
    if(action==LIE_INDEXER_WORD_FORWARD){
        const auto status=__real_hipLaunchKernel(function,grid,block,args,shared,stream);
        lie_indexer_word_launch_status(static_cast<int>(status));return status;
    }
    if(action==LIE_INDEXER_WORD_REPLACE){
        // The candidate entry's own C17 validation is exercised too. The
        // original binding remains borrowed only through this enqueue call.
        lie_qwen_indexer_pair_binding b{};
        // Supply the complete original binding through the C17 owner, rather
        // than reconstructing spans from unchecked kernel arguments.
        if(!lie_indexer_word_launch_binding(&b)||!lie_hip_qwen_indexer_word_mark(&b,stream)){
            lie_indexer_word_launch_fail();return hipErrorInvalidValue;
        }
        // Original enqueue entries do not query HIP's last error. Preserve a
        // failed recursive forward here and in the sticky C17 chain verdict.
        return static_cast<hipError_t>(lie_indexer_word_launch_error());
    }
    return hipErrorInvalidValue;
}
