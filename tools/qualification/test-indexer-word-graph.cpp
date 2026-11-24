// SPDX-License-Identifier: MIT
// Execute the actual graph checker against a recorder API; no GPU invocation.
#include "indexer-word-launch.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
struct dim3 { uint32_t x=1,y=1,z=1; };
struct hipKernelNodeParams {
    void*func{};dim3 gridDim,blockDim;unsigned sharedMemBytes{};
    void**kernelParams{};void**extra{};
};
enum hipGraphNodeType { hipGraphNodeTypeKernel,hipGraphNodeTypeOther };
struct node;
using hipGraphNode_t=node*;
struct node {
    hipKernelNodeParams params{};
    hipGraphNodeType type=hipGraphNodeTypeKernel;
    lie_qwen_indexer_pair_binding borrowed{};
    std::array<void*,9> args{};
    std::vector<hipGraphNode_t> previous;
};
using hipGraph_t=std::vector<hipGraphNode_t>*;
static int hipGraphGetNodes(hipGraph_t g,hipGraphNode_t*nodes,size_t*n){
    if(nodes)std::copy_n(g->begin(),std::min(*n,g->size()),nodes);
    *n=g->size();return 0;
}
static int hipGraphNodeGetType(hipGraphNode_t n,hipGraphNodeType*t){*t=n->type;return 0;}
static int hipGraphKernelNodeGetParams(hipGraphNode_t n,hipKernelNodeParams*p){*p=n->params;return 0;}
static int hipGraphNodeGetDependencies(hipGraphNode_t n,hipGraphNode_t*out,size_t*count){
    if(out)std::copy_n(n->previous.begin(),std::min(*count,n->previous.size()),out);
    *count=n->previous.size();return 0;
}
static void check(int status){if(status)throw std::runtime_error("Recorder error");}
static void require(bool ok,const char*msg){if(!ok)throw std::runtime_error(msg);}
static constexpr unsigned Arms=2;
struct Data {
    unsigned bank;
    lie_qwen_indexer_pair_binding binding(unsigned arm)const{
        return {reinterpret_cast<const float*>(0x100000000ULL+bank*0x200000ULL),
            reinterpret_cast<const void*>(0x200000000ULL),
            reinterpret_cast<uint32_t*>(0x300000000ULL+bank*0x10000000ULL+arm*0x8000000ULL),
            reinterpret_cast<float*>(0x400000000ULL+bank*0x20000000ULL+arm*0x10000000ULL),
            reinterpret_cast<const uint32_t*>(0x500000000ULL),
            512*512*4,65600*128*2,512*2050*4,512*65600*4,512,0,4,512,2050,65600};
    }
};
#include "indexer-word-graph.inc"
static unsigned rejected;
template<class F>static void reject(F function){
    bool refused=false;try{function();}catch(const std::runtime_error&){refused=true;}
    assert(refused);++rejected;
}
static void identities(){
    assert(lie_indexer_word_launch_reset());Data data{0};auto b=data.binding(0);
    assert(lie_indexer_word_launch_begin(&b,6,false));
    for(unsigned role=1;role<=3;++role)assert(lie_indexer_word_launch_bind(role,role));
    lie_indexer_word_launch_view view{};view.stream=6;view.block[0]=256;
    view.block[1]=view.block[2]=view.grid[2]=1;
    view.scores=b.scores;view.position=b.position;view.ratio=4;view.budget=512;view.blocks=65600;
    view.function=1;view.grid[0]=128;view.grid[1]=257;
    view.query=b.query;view.keys=b.keys;view.rows=512;
    assert(lie_indexer_word_launch_observe(1,&view)==LIE_INDEXER_WORD_FORWARD);
    lie_indexer_word_launch_status(0);view.function=2;view.grid[0]=512;view.grid[1]=1;
    view.mask=b.mask;view.words=2050;
    assert(lie_indexer_word_launch_observe(2,&view)==LIE_INDEXER_WORD_FORWARD);
    lie_indexer_word_launch_status(0);assert(lie_indexer_word_launch_end(true));
    assert(lie_indexer_word_launch_seal());
}
static void fill(node&n,const Data&d,unsigned arm,bool mark){
    n.borrowed=d.binding(arm);auto&b=n.borrowed;
    n.params.func=reinterpret_cast<void*>(mark?arm+2:1);
    n.params.gridDim={mark?512u:128u,mark?1u:257u,1};n.params.blockDim={256,1,1};
    if(mark)n.args={&b.mask,&b.scores,&b.position,&b.first_token,&b.ratio,
                    &b.budget,&b.mask_words,&b.max_blocks,nullptr};
    else n.args={&b.query,&b.keys,&b.scores,&b.rows,&b.position,&b.first_token,
                 &b.ratio,&b.budget,&b.max_blocks};
    n.params.kernelParams=n.args.data();
}
static void exercise(const std::vector<Data>&banks,const std::vector<unsigned>&arms){
    const size_t count=banks.size()*arms.size()*2;
    std::vector<node>nodes(count);std::vector<hipGraphNode_t>graph;
    std::vector<const Data*>borrowed;for(const auto&b:banks)borrowed.push_back(&b);
    for(size_t a=0;a<arms.size();++a)for(size_t bank=0;bank<banks.size();++bank)
    for(unsigned stage=0;stage<2;++stage){
        size_t i=(a*banks.size()+bank)*2+stage;
        fill(nodes[i],banks[bank],arms[a],stage!=0);
        if(i)nodes[i].previous.push_back(&nodes[i-1]);
        graph.push_back(&nodes[i]);
    }
    std::reverse(graph.begin(),graph.end());
    auto valid=[&]{word_graph(&graph,borrowed,arms);};valid();
    for(size_t i=0;i<count;++i){
        auto&n=nodes[i];const unsigned nargs=i%2?8:9;
        for(unsigned arg=0;arg<nargs;++arg){
            unsigned bytes=i%2?(arg<3?8:4):((arg<3||arg==4)?8:4);
            for(unsigned byte=0;byte<bytes;++byte){
                auto*p=static_cast<unsigned char*>(n.args[arg]);p[byte]^=1;
                reject(valid);p[byte]^=1;
            }
            void* saved=n.args[arg];n.args[arg]=nullptr;reject(valid);n.args[arg]=saved;
        }
        void*function=n.params.func;n.params.func=reinterpret_cast<void*>(9);reject(valid);n.params.func=function;
        for(auto dim:{&n.params.gridDim.x,&n.params.gridDim.y,&n.params.gridDim.z,
                     &n.params.blockDim.x,&n.params.blockDim.y,&n.params.blockDim.z}){
            ++*dim;reject(valid);--*dim;
        }
        n.params.sharedMemBytes=16;reject(valid);n.params.sharedMemBytes=0;
        n.params.extra=n.args.data();reject(valid);n.params.extra=nullptr;
        n.type=hipGraphNodeTypeOther;reject(valid);n.type=hipGraphNodeTypeKernel;
        auto previous=n.previous;n.previous.push_back(&nodes[(i+1)%count]);reject(valid);n.previous=previous;
        if(i){n.previous.clear();reject(valid);n.previous=previous;}
        if(i>1){n.previous[0]=&nodes[0];reject(valid);n.previous=previous;}
    }
    auto last=graph.back();graph.pop_back();reject(valid);graph.push_back(last);
    graph[0]=graph[1];reject(valid);graph[0]=&nodes.back();valid();
}
int main(){
    (void)&graph_contract;(void)&timing_graph_contract;
    identities();exercise({Data{0}},{0,1});
    exercise({Data{0},Data{1},Data{2}},{0});
    exercise({Data{0},Data{1},Data{2}},{1});
    std::printf("{\"passed\":true,\"actual_graph_checker\":true,\"positive_graphs\":3,"
        "\"refused_mutations\":%u,\"GPU_used\":false}\n",rejected);
    return 0;
}
