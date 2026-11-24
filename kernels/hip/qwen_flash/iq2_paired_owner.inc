// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Shared original paired-projection arithmetic; includer binds only feature/CTA width.
#if defined(LIE_IQ2_FEATURE_HEADER_REUSE_QUALIFICATION)
#if !defined(LIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER) || !LIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER
#error "IQ2 header reuse is an isolated numerical qualifier only"
#endif
#if defined(LIE_IQ2_FEATURE_ADDRESS_QUALIFICATION) || \
    defined(LIE_IQ2_FEATURE_WAVE_OUTPUT_QUALIFICATION) || \
    defined(LIE_IQ2_FEATURE_HALF_STAGE_QUALIFICATION)
#error "Do not combine IQ2 header reuse with another numerical axis"
#endif
  static_assert(BN==128 && Rows==128 && CombinedRows==256 && Threads==256);
#endif
#if defined(LIE_IQ2_FEATURE_ADDRESS_QUALIFICATION)
#if (!defined(LIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER) || !LIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER) && \
    (!defined(LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC) || !LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC) && \
    (!defined(LIE_QWEN_IQ2_WEIGHT_GLOBAL32_ENABLED) || !LIE_QWEN_IQ2_WEIGHT_GLOBAL32_ENABLED)
#error "IQ2 address ownership requires numerical qualification or qualified model delivery"
#endif
#if ((defined(LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC) && \
      LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC) || \
     (defined(LIE_QWEN_IQ2_WEIGHT_GLOBAL32_ENABLED) && LIE_QWEN_IQ2_WEIGHT_GLOBAL32_ENABLED)) && \
    LIE_IQ2_WEIGHT_ADDRESS_MODE != 1
#error "Only qualified global32 may enter model delivery"
#endif
#if LIE_IQ2_WEIGHT_ADDRESS_MODE != 1 && LIE_IQ2_WEIGHT_ADDRESS_MODE != 2
#error "Invalid private IQ2 weight address mode"
#endif
#if defined(LIE_IQ2_FEATURE_WAVE_OUTPUT_QUALIFICATION) || defined(LIE_IQ2_FEATURE_HALF_STAGE_QUALIFICATION)
#error "Do not combine IQ2 addressing with another numerical axis"
#endif
  static_assert(BN==128 && Rows==128 && CombinedRows==256 && Threads==256);
#endif
#if defined(LIE_IQ2_FEATURE_WAVE_OUTPUT_QUALIFICATION) && \
    (!defined(LIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER) || !LIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER)
#error "Wave-owned IQ2 output is an isolated numerical qualifier only"
#endif
#if defined(LIE_IQ2_FEATURE_HALF_STAGE_QUALIFICATION) && \
    (!defined(LIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER) || !LIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER)
#error "Rounded IQ2 operand staging is an isolated numerical qualifier only"
#endif
#if defined(LIE_IQ2_FEATURE_HALF_STAGE_QUALIFICATION) && \
    defined(LIE_IQ2_FEATURE_WAVE_OUTPUT_QUALIFICATION)
#error "IQ2 staging and output-ownership experiments must stay separate"
#endif
  constexpr int BK=2,Chunks=4,TokenTiles=BN/16,ActStride=BN+1;
#if defined(LIE_IQ2_FEATURE_HALF_STAGE_QUALIFICATION)
  static_assert(BN==128 && Rows==128 && CombinedRows==256 && Threads==256);
  constexpr int StoredChunks=2*Chunks;
  constexpr int CodeBytes=CombinedRows*StoredChunks*16;
  constexpr int ScaleBytes=0;
#else
  constexpr int CodeBytes=CombinedRows*Chunks*16;
  constexpr int ScaleBytes=BK*CombinedRows*4;
#endif
  constexpr int ActBytes=BK*4*ActStride*16;
  constexpr int LdsBytes=CodeBytes+ScaleBytes+ActBytes;
  constexpr int Fetches=(BN*BK*4)/Threads;
  static_assert(Fetches==2 || Fetches==4 || Fetches==8);
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[LdsBytes];
  auto* codes=reinterpret_cast<uint4*>(lds);
  auto* scales=reinterpret_cast<std::uint32_t*>(lds+CodeBytes);
  auto* act=reinterpret_cast<uint4*>(lds+CodeBytes+ScaleBytes);
  const int tid=int(threadIdx.x),wave=tid>>5,lane=tid&31;
  const int sub=lane&15,half=lane>>4,group_k=tid&1;
  const std::int32_t descriptor=tiles[blockIdx.y];
  const int expert=descriptor&0xffff,tile=(descriptor>>16)*BN;
  const int begin=pad_bounds[expert],rows=pad_bounds[expert+1]-begin;
  const int live=std::min(TokenTiles,(rows-tile+15)/16);
  const int feature=int(blockIdx.x)*Rows;
  constexpr std::size_t RowBytes=K/256*66;
#if defined(LIE_IQ2_FEATURE_ADDRESS_QUALIFICATION)
  const std::uint8_t* expert_weight[2];
  const std::uint32_t row_offset=lie_iq2_weight_row_offset(feature,tid);
#if LIE_IQ2_WEIGHT_ADDRESS_MODE == 2
  __amdgpu_buffer_rsrc_t weight_resources[2];
#endif
#pragma unroll
  for(int u=0;u<2;++u){
    const auto* base=static_cast<const std::uint8_t*>(u?w_up:w);
    expert_weight[u]=base+std::size_t(expert)*M*RowBytes;
#if LIE_IQ2_WEIGHT_ADDRESS_MODE == 2
    weight_resources[u]=lie_iq2_weight_buffer(expert_weight[u]);
#endif
  }
#else
  const std::uint8_t* weight[2];
#pragma unroll
  for(int u=0;u<2;++u){
    const auto* base=static_cast<const std::uint8_t*>(u?w_up:w);
    weight[u]=base+(std::size_t(expert)*M+feature+(tid>>1))*RowBytes;
  }
#endif
  uint2 prefetched[2];
  __half prefetched_d[2];
  const __half* input[Fetches];
  int slot[Fetches];
  uint4 values[Fetches];
#pragma unroll
  for(int i=0;i<Fetches;++i){
    const int chunk=tid+i*Threads,t=chunk/(BK*4),quarter=chunk%(BK*4);
    const int local=tile+t;
    const int src=local<rows?rows_in[begin+local]:-1;
    input[i]=src>=0?x+std::size_t(src)*K+quarter*8:nullptr;
    slot[i]=t<live*16?quarter*ActStride+t:-1;
  }
#if defined(LIE_IQ2_FEATURE_HALF_STAGE_QUALIFICATION)
  const auto swizzle=[](int row,int chunk){return row*StoredChunks+(chunk^((row>>1)&7));};
#else
  const auto swizzle=[](int row,int chunk){return row*Chunks+(chunk^((row>>1)&3));};
#endif
  const auto fetch=[&](int kb0){
#pragma unroll
    for(int u=0;u<2;++u){
      const int k32=kb0+group_k;
#if defined(LIE_IQ2_FEATURE_ADDRESS_QUALIFICATION)
      const std::uint32_t scale_offset=lie_iq2_weight_scale_offset(row_offset,k32);
      const std::uint32_t code_offset=lie_iq2_weight_code_offset(scale_offset,k32);
#if LIE_IQ2_WEIGHT_ADDRESS_MODE == 1
      __builtin_memcpy(&prefetched[u],expert_weight[u]+code_offset,8);
      __builtin_memcpy(&prefetched_d[u],expert_weight[u]+scale_offset,2);
#else
      prefetched[u]=lie_iq2_weight_buffer_codes(weight_resources[u],code_offset);
      const std::uint16_t scale_bits=lie_iq2_weight_buffer_scale(weight_resources[u],scale_offset);
      __builtin_memcpy(&prefetched_d[u],&scale_bits,2);
#endif
#else
      const auto* block=weight[u]+(k32/8)*66;
      __builtin_memcpy(&prefetched[u],block+2+(k32%8)*8,8);
#if defined(LIE_IQ2_FEATURE_HEADER_REUSE_QUALIFICATION)
      // Both group_k lanes stay in this superblock for four BK=2 stages.
      // Keep the original half bits in the existing prefetch slot. commit()
      // consumes them before fetch() advances to the next stage; no extra
      // current-stage state or change to widening/scale rounding is needed.
      if((kb0&7)==0)
#endif
      __builtin_memcpy(&prefetched_d[u],block,2);
#endif
    }
#pragma unroll
    for(int i=0;i<Fetches;++i)
      values[i]=input[i]?*reinterpret_cast<const uint4*>(input[i]+kb0*32):make_uint4(0,0,0,0);
  };
  const auto commit=[&](){
#pragma unroll
    for(int u=0;u<2;++u){
      const uint2 group=prefetched[u];
      const int row=(tid>>1)+u*Rows;
#if defined(LIE_IQ2_FEATURE_HALF_STAGE_QUALIFICATION)
      // Each producer owns one K32 group. Preserve the original rounded scale
      // and packed-half FMA; publish each rounded operand once for both
      // replicated WMMA half-waves. No persistent expanded weight copy exists.
      const float scale=__half2float(prefetched_d[u])*float(2*(group.y>>28)+1)*0.125F;
      const std::uint32_t sb=__builtin_bit_cast(std::uint16_t,__float2half_rn(scale));
      const __half2 pair=__builtin_bit_cast(__half2,sb);
      const __half2 scale2=__low2half2(pair),bias2=__high2half2(pair);
#pragma unroll
      for(int part=0;part<4;++part){
        const unsigned code=(group.x>>(8*part))&255u,sign=(group.y>>(7*part))&127u;
        const uint2 magnitude=reinterpret_cast<const uint2*>(kIq2HalfHighGrid)[code];
        const uint2 mask=reinterpret_cast<const uint2*>(ksigns64)[sign];
        const uint2 decoded=make_uint2(magnitude.x^(mask.x&0x80808080u),magnitude.y^(mask.y&0x80808080u));
        __half2 halves[4];
        Iq2HalfBytesToHalves(decoded.x,scale2,bias2,halves[0],halves[1]);
        Iq2HalfBytesToHalves(decoded.y,scale2,bias2,halves[2],halves[3]);
        uint4 rounded;
        __builtin_memcpy(&rounded,halves,16);
        codes[swizzle(row,4*group_k+part)]=rounded;
      }
#else
      if constexpr(BN==128){
        // Retain the accepted wide group-owned compact commit.
        uint2 decoded[4];
#pragma unroll
        for(int part=0;part<4;++part){
          const unsigned code=(group.x>>(8*part))&255u,sign=(group.y>>(7*part))&127u;
          const uint2 magnitude=reinterpret_cast<const uint2*>(kIq2HalfHighGrid)[code];
          const uint2 mask=reinterpret_cast<const uint2*>(ksigns64)[sign];
          decoded[part]=make_uint2(magnitude.x^(mask.x&0x80808080u),magnitude.y^(mask.y&0x80808080u));
        }
        codes[swizzle(row,2*group_k)]=make_uint4(decoded[0].x,decoded[0].y,decoded[1].x,decoded[1].y);
        codes[swizzle(row,2*group_k+1)]=make_uint4(decoded[2].x,decoded[2].y,decoded[3].x,decoded[3].y);
      }else{
        // Retain native narrow quad-lane decode ownership for each projection.
        const int part=lane&3;
#pragma unroll
        for(int owner=0;owner<4;++owner){
          const int peer_lane=(lane&~3)+owner,peer_tid=(tid&~3)+owner;
          const std::uint32_t indices=__shfl(group.x,peer_lane,32),signs=__shfl(group.y,peer_lane,32);
          const unsigned code=(indices>>(8*part))&255u,sign=(signs>>(7*part))&127u;
          const uint2 magnitude=reinterpret_cast<const uint2*>(kIq2HalfHighGrid)[code];
          const uint2 mask=reinterpret_cast<const uint2*>(ksigns64)[sign];
          const uint2 decoded=make_uint2(magnitude.x^(mask.x&0x80808080u),magnitude.y^(mask.y&0x80808080u));
          const int peer_row=(peer_tid>>1)+u*Rows,chunk=2*(peer_tid&1)+(part>>1);
          reinterpret_cast<uint2*>(codes+swizzle(peer_row,chunk))[part&1]=decoded;
        }
      }
      const float scale=__half2float(prefetched_d[u])*float(2*(group.y>>28)+1)*0.125F;
      scales[group_k*CombinedRows+row]=__builtin_bit_cast(std::uint16_t,__float2half_rn(scale));
#endif
    }
#pragma unroll
    for(int i=0;i<Fetches;++i)if(slot[i]>=0)act[slot[i]]=values[i];
  };
  v8f gate[TokenTiles],up[TokenTiles];
#pragma unroll
  for(int j=0;j<TokenTiles;++j){gate[j]=v8f{};up[j]=v8f{};}
  const auto operand=[&](int row,int kb,v16h&lo,v16h&hi){
#if defined(LIE_IQ2_FEATURE_HALF_STAGE_QUALIFICATION)
    const uint4 rounded[4]={codes[swizzle(row,4*kb)],codes[swizzle(row,4*kb+1)],
      codes[swizzle(row,4*kb+2)],codes[swizzle(row,4*kb+3)]};
    __builtin_memcpy(&lo,&rounded[0],32);__builtin_memcpy(&hi,&rounded[2],32);
#else
    const __half2 sb=__builtin_bit_cast(__half2,scales[kb*CombinedRows+row]);
    const __half2 scale=__low2half2(sb),bias=__high2half2(sb);
    const uint4 c0=codes[swizzle(row,2*kb)],c1=codes[swizzle(row,2*kb+1)];
    const std::uint32_t words[8]={c0.x,c0.y,c0.z,c0.w,c1.x,c1.y,c1.z,c1.w};
    __half2 halves[16];
#pragma unroll
    for(int i=0;i<8;++i)
      Iq2HalfBytesToHalves(words[i],scale,bias,halves[2*i],halves[2*i+1]);
    __builtin_memcpy(&lo,&halves[0],32);__builtin_memcpy(&hi,&halves[8],32);
#endif
  };
  const auto compute=[&](){
#pragma unroll
    for(int kb=0;kb<BK;++kb){
      v16h gl,gh,ul,uh;
      operand(wave*16+sub,kb,gl,gh);
      operand(wave*16+sub+Rows,kb,ul,uh);
#pragma unroll
      for(int j=0;j<TokenTiles;++j){
        asm volatile("" ::: "memory");
        if(j>=live)continue;
        const uint4* fragment=act+kb*4*ActStride+j*16+sub;
        uint4 b[4];
#pragma unroll
        for(int q=0;q<4;++q)b[q]=fragment[q*ActStride];
        v16h bl,bh;__builtin_memcpy(&bl,&b[0],32);__builtin_memcpy(&bh,&b[2],32);
        // Each projection retains its original ordered K16 products. Share B
        // within this wave rather than loading it again in an up-only wave.
        gate[j]=Wmma(gl,bl,gate[j]);gate[j]=Wmma(gh,bh,gate[j]);
        up[j]=Wmma(ul,bl,up[j]);up[j]=Wmma(uh,bh,up[j]);
      }
    }
  };
  fetch(0);
  for(int kb0=0;kb0<K/32;kb0+=BK){
    commit();__syncthreads();
    if(kb0+BK<K/32)fetch(kb0+BK);
    compute();__syncthreads();
  }
  // Preserve the native CTA-coalesced output unless the isolated qualifier
  // explicitly selects wave-owned output. Neither branch changes the product.
  // Only the already-F32 product moves before LDS, which stores four planes
  // rather than separate gate/up planes. This is not dead-epilogue pruning.
  constexpr int Stride=18,Plane=16*Stride;
  static_assert((Threads/32)*Plane*sizeof(float)<=LdsBytes);
  float* base=reinterpret_cast<float*>(lds);
  float* scratch=base+wave*Plane;
#pragma unroll
  for(int j=0;j<TokenTiles;++j){
#pragma unroll
    for(int l=0;l<8;++l){
      float product=up[j][l]*gate[j][l];asm volatile("" : "+v"(product));
      float value=product*SigmoidF(gate[j][l]);asm volatile("" : "+v"(value));
      scratch[sub*Stride+2*l+half]=value;
    }
#if defined(LIE_IQ2_FEATURE_WAVE_OUTPUT_QUALIFICATION)
    static_assert(BN==128 && Rows==128 && Threads==256);
    // The final compute CTA barrier above protects reuse of the stage LDS.
    // This scratch plane is now read and overwritten by its own wave only.
    // HIP's primitive supplies wavefront release/acquire memory fences too.
    __syncwarp();
#pragma unroll
    for(int round=0;round<4;++round){
      const int flat=(round*32+lane)*2,t=tile+j*16+flat/16;
      const int r=wave*16+flat%16;
      if(t<rows){
        const int dst=rows_out[begin+t];
        if(dst>=0){
          const int idx=(flat/16)*Stride+flat%16;
          const float2 value=*reinterpret_cast<const float2*>(scratch+idx);
          *reinterpret_cast<float2*>(out+std::size_t(dst)*M+feature+r)=value;
        }
      }
    }
    __syncwarp();
#else
    __syncthreads();
#pragma unroll
    for(int round=0;round<4;++round){
      const int flat=(round*Threads+tid)*2,t=tile+j*16+flat/Rows,r=flat%Rows;
      if(t<rows){
        const int dst=rows_out[begin+t];
        if(dst>=0){
          const int idx=(r/16)*Plane+(flat/Rows)*Stride+r%16;
          const float2 value=*reinterpret_cast<const float2*>(base+idx);
          *reinterpret_cast<float2*>(out+std::size_t(dst)*M+feature+r)=value;
        }
      }
    }
    __syncthreads();
#endif
  }
