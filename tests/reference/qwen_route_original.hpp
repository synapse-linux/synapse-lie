// SPDX-License-Identifier: MIT
// Exact retained original host routing functions; HIP operations are recorded.
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>
namespace lie::route_reference {
struct Config { std::uint32_t num_experts, num_experts_used; };
constexpr std::uint32_t kRoutedTileRowsNarrow=16, kRoutedTileRowsWide=48;
struct lie_iq2_tile_spans {std::uint32_t wide,tail;};


int lie_iq2_mixed_tiles(const uint32_t* counts, uint32_t experts,
                        uint32_t tokens, uint32_t used, int32_t* map,
                        size_t capacity, struct lie_iq2_tile_spans* spans) {
  if (!counts || !map || !spans || !experts || experts > 512 || !tokens ||
      tokens > 8192 || !used || used > experts)
    return 0;
  uint32_t total = 0, wide = 0, tail = 0;
  for (uint32_t e = 0; e < experts; ++e) {
    if (counts[e] > tokens)
      return 0;
    const uint32_t groups = (counts[e] + 63u) / 64u;
    wide += groups / 2u;
    tail += groups & 1u;
    total += counts[e];
  }
  if (total != tokens * used || (size_t)wide + tail > capacity)
    return 0;
  uint32_t wi = 0, ti = wide;
  for (uint32_t e = 0; e < experts; ++e) {
    const uint32_t groups = (counts[e] + 63u) / 64u;
    for (uint32_t j = 0; j < groups / 2u; ++j)
      map[wi++] = (int32_t)(e | (j << 16));
    if (groups & 1u)
      map[ti++] = (int32_t)(e | ((groups - 1u) << 16));
  }
  spans->wide = wide;
  spans->tail = tail;
  return 1;
}

std::uint32_t RoutedTileRows(std::size_t slots, const Config& c) {
  return slots >= static_cast<std::size_t>(16) * c.num_experts
             ? kRoutedTileRowsWide
             : kRoutedTileRowsNarrow;
}
std::size_t RoutedTileCapacity(std::size_t slots, const Config& c) {
  return (slots + static_cast<std::size_t>(c.num_experts) * 15) /
             kRoutedTileRowsNarrow +
         c.num_experts + 1;
}
int RoutedTileCols(std::uint32_t n_tokens, std::uint32_t n_used,
                   std::uint32_t n_experts) {
  const std::uint32_t mean =
      std::max<std::uint32_t>(1, n_tokens * n_used / std::max(n_experts, 1u));
  for (int cols = 16; cols < 80; cols += 16) {
    if (static_cast<std::uint32_t>(cols) >= 2 * mean) {
      return cols;
    }
  }
  return 80;
}
int qfn_mmq_routed_tile_cols_for_counts(
        const unsigned int *counts, int n_experts) {

    if (!counts || n_experts <= 0) return 0;
    constexpr int kPanel = 16;
    int best_cols = 0;
    long long best_cost = 0;
    for (int w = 16; w <= 80; w += 16) {
        long long cost = 0;
        for (int e = 0; e < n_experts; e++) {
            const unsigned int c = counts[e];
            if (c == 0u) continue;
            cost += (long long)((c + (unsigned int)w - 1u) / (unsigned int)w) *
                    (long long)(w + kPanel);
        }
        if (best_cols == 0 || cost < best_cost) {
            best_cols = w;
            best_cost = cost;
        }
    }
    return best_cols;
}
struct Limits {int rows=0,cols=0;};
inline Limits limits;
inline void qfn_mmq_set_routed_max_expert_rows(int r){limits.rows=r>0?r:0;}
inline void qfn_mmq_set_routed_tile_cols(int c){limits.cols=c>0?c:0;}
inline bool matrix=true;
inline unsigned events=0,uploads=0;
inline std::size_t uploaded_bytes=0;
inline int event_error=0;
inline bool ExpertMatrixRows(std::uint32_t){return matrix;}
inline int hipEventSynchronize(int){++events;return event_error;}
constexpr int hipMemcpyHostToDevice=1;
inline int hipMemcpyAsync(void*,const void*,std::size_t bytes,int,int){++uploads;uploaded_bytes=bytes;return 0;}
inline bool Check(int e,const char*,std::string*){return e==0;}
inline void AssignError(std::string* e,const char* s){if(e)*e=s;}
struct DeviceTensor {std::uint32_t experts;};
struct Executor {
 Config c;
 const Config& config()const{return c;}
 std::uint32_t* counts_host_;
 std::int32_t* tiles_host_;
 int counts_ready_=0,stream_=0;
 struct {std::int32_t* routed_tiles;}s_{};
  mutable std::uint32_t routed_max_rows_{0};  ///< 0 = no readback yet
  mutable std::uint32_t routed_n_tiles_{0};   ///< down projection tiles
  mutable std::uint32_t routed_64_tiles_{0};  ///< appended 64-token tiles
  mutable std::uint32_t routed_pair_offset_{0};
  mutable std::uint32_t routed_pair_tiles_{0};
  mutable std::uint32_t routed_pair_rows_{64};
  mutable std::uint32_t routed_iq2_tail_tiles_{0};
  mutable bool routed_iq2_mixed_{false};
  mutable std::uint32_t routed_tile_rows_{48};  ///< token rows per tile
  mutable int routed_tile_cols_{0};
 void RoutedHints(const DeviceTensor&,std::uint32_t)const;
 bool RouteHints(std::uint32_t,std::string*,bool)const;
};
void Executor::RoutedHints(const DeviceTensor& w,
                           std::uint32_t n_tokens) const {
  // The column grid is bounded by the largest expert bucket and the tile
  // width fitted to the whole distribution (see RouteHints); the fallback
  // bound is the token count with a tile near twice the mean bucket.
  if (routed_max_rows_ > 0) {
    qfn_mmq_set_routed_max_expert_rows(static_cast<int>(routed_max_rows_));
    qfn_mmq_set_routed_tile_cols(routed_tile_cols_);
    return;
  }
  qfn_mmq_set_routed_max_expert_rows(static_cast<int>(n_tokens));
  qfn_mmq_set_routed_tile_cols(
      RoutedTileCols(n_tokens, config().num_experts_used, w.experts));
}
bool Executor::RouteHints(std::uint32_t n_tokens, std::string* error_msg,
                          bool mixed_iq2) const {
  // Every column tile past an expert's bucket still costs a dispatch and a
  // full shared-memory reservation, so the grid is cut to the real largest
  // bucket. Counts are downloaded before the shared expert; wait only for
  // that download while the shared expert continues on the same stream.
  const Config& c = config();
  routed_max_rows_ = 0;
  routed_64_tiles_ = 0;
  routed_pair_tiles_ = 0;
  routed_pair_offset_ = 0;
  routed_pair_rows_ = 64;
  routed_iq2_tail_tiles_ = 0;
  routed_iq2_mixed_ = false;
  if (!ExpertMatrixRows(n_tokens)) {
    return true;
  }
  if (!Check(hipEventSynchronize(counts_ready_), "expert counts", error_msg)) {
    return false;
  }
  // The F16 expert GEMM launches one block per (expert, row tile of its
  // 16-padded bucket): the map is built here and uploaded ahead of the
  // launches on the same stream.
  std::uint32_t max_rows = 0;
  std::uint32_t n_tiles = 0;
  routed_tile_rows_ = RoutedTileRows(
      static_cast<std::size_t>(n_tokens) * c.num_experts_used, c);
  for (std::uint32_t e = 0; e < c.num_experts; ++e) {
    const std::uint32_t padded = (counts_host_[e] + 15u) / 16u * 16u;
    max_rows = std::max(max_rows, counts_host_[e]);
    for (std::uint32_t j = 0;
         j < (padded + routed_tile_rows_ - 1) / routed_tile_rows_; ++j) {
      tiles_host_[n_tiles++] = static_cast<std::int32_t>(e | (j << 16));
    }
  }
  routed_max_rows_ = std::max<std::uint32_t>(1, max_rows);
  routed_n_tiles_ = n_tiles;
  // Append the 64-token map for gate/up and eligible down projections.
  // Wide expert buckets also get a 128-token gate/up map: it amortizes
  // weight decoding, while short buckets retain the cheaper 64-token tile.
  if (mixed_iq2 && n_tokens >= 1024 && n_tokens <= 8192 &&
      c.num_experts <= 512 && routed_tile_rows_ == kRoutedTileRowsWide) {
    // Keep the original down map at offset zero. Append only the two
    // gate/up spans; their total fits one existing map-capacity reservation.
    lie_iq2_tile_spans spans{};
    const auto capacity = RoutedTileCapacity(
        static_cast<std::size_t>(n_tokens) * c.num_experts_used, c);
    if (!lie_iq2_mixed_tiles(counts_host_, c.num_experts, n_tokens,
                             c.num_experts_used, tiles_host_ + n_tiles,
                             capacity, &spans)) {
      AssignError(error_msg, "invalid IQ2 mixed expert map");
      return false;
    }
    routed_pair_offset_ = n_tiles;
    routed_pair_rows_ = 128;
    routed_pair_tiles_ = spans.wide;
    routed_iq2_tail_tiles_ = spans.tail;
    routed_iq2_mixed_ = true;
    n_tiles += spans.wide + spans.tail;
  } else if (n_tokens >= 1024 && routed_tile_rows_ == kRoutedTileRowsWide) {
    for (std::uint32_t e = 0; e < c.num_experts; ++e) {
      const std::uint32_t padded = (counts_host_[e] + 15u) / 16u * 16u;
      for (std::uint32_t j = 0; j < (padded + 63u) / 64u; ++j)
        tiles_host_[n_tiles++] = static_cast<std::int32_t>(e | (j << 16));
    }
    routed_64_tiles_ = n_tiles - routed_n_tiles_;
    routed_pair_offset_ = routed_n_tiles_;
    routed_pair_tiles_ = routed_64_tiles_;
    std::uint32_t tiles_128 = 0;
    for (std::uint32_t e = 0; e < c.num_experts; ++e) {
      tiles_128 += (counts_host_[e] + 127u) / 128u;
    }
    if (tiles_128 * 4 <= routed_64_tiles_ * 3) {
      routed_pair_rows_ = 128;
      routed_pair_offset_ = n_tiles;
      routed_pair_tiles_ = tiles_128;
      for (std::uint32_t e = 0; e < c.num_experts; ++e) {
        for (std::uint32_t j = 0; j < (counts_host_[e] + 127u) / 128u; ++j) {
          tiles_host_[n_tiles++] = static_cast<std::int32_t>(e | (j << 16));
        }
      }
    }
  }
  routed_tile_cols_ = qfn_mmq_routed_tile_cols_for_counts(
      counts_host_, static_cast<int>(c.num_experts));
  return n_tiles == 0 || Check(hipMemcpyAsync(s_.routed_tiles, tiles_host_,
                                              n_tiles * sizeof(std::int32_t),
                                              hipMemcpyHostToDevice, stream_),
                               "routed tile map upload", error_msg);
}
}
