// SPDX-License-Identifier: MIT
// Exact F32 rolling convolution from the qualified packed Grid4 projection.
          static_assert(kSsmConv && kOutputTokens==32 &&
                        kWaveRowTiles==2 && WM==8 && WN==1 &&
                        !kSsmSlidingEpilogue && !kSsmScratchReuse && !kWave16);
          constexpr std::uint32_t channels=10240;
          constexpr unsigned tokens_per_lane=8;
          const unsigned row_l=4*(lane_id % 8);
          const unsigned start_token=(lane_id / 8)*tokens_per_lane;
          const unsigned row=r0+row_l;
          const auto tile_load=[&](unsigned tok_l) {
            return Load4(tile_scratch + tok_l*kOutputStride + row_l);
          };
          if (row < channels) {
            const float4 w0=Load4(conv_w+(row+0)*4);
            const float4 w1=Load4(conv_w+(row+1)*4);
            const float4 w2=Load4(conv_w+(row+2)*4);
            const float4 w3=Load4(conv_w+(row+3)*4);
            float4 x0{},x1{},x2{};
            if (start_token) {
              x0=tile_load(start_token-3);
              x1=tile_load(start_token-2);
              x2=tile_load(start_token-1);
            }
#pragma unroll
            for (unsigned k=0; k<tokens_per_lane; ++k) {
              const unsigned tok_l=start_token+k;
              const std::size_t tok=t0+tok_l;
              const float4 current=tile_load(tok_l);
              if (tok < batch) {
                if (tok_l < 3 || tok_l >= kOutputTokens-3 || tok+3 >= batch)
                  *reinterpret_cast<float4*>(y+tok*m+row)=current;
                if (tok_l >= 3) {
                  const float4 value{
                    SsmConv4Value(w0,x0.x,x1.x,x2.x,current.x),
                    SsmConv4Value(w1,x0.y,x1.y,x2.y,current.y),
                    SsmConv4Value(w2,x0.z,x1.z,x2.z,current.z),
                    SsmConv4Value(w3,x0.w,x1.w,x2.w,current.w)};
                  *reinterpret_cast<float4*>(conv_out+tok*channels+row)=value;
                }
              }
              x0=x1;
              x1=x2;
              x2=current;
            }
          } else {
#pragma unroll
            for (unsigned k=0; k<tokens_per_lane; ++k) {
              const unsigned tok_l=start_token+k;
              const std::size_t tok=t0+tok_l;
              if (tok < batch)
                *reinterpret_cast<float4*>(y+tok*m+row)=tile_load(tok_l);
            }
          }
