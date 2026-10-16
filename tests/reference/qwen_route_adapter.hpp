// SPDX-License-Identifier: MIT
// Actual typed adapter functions from route-owned-edits.json; HIP boundaries recorded.
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>
namespace lie::route_adapter {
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
  return lie_qwen_route_capacity(slots, c.num_experts);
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
  mutable lie_qwen_route_state route_{0,0,0,0,0,64,0,48,0,false};
 lie_qwen_route_limits RoutedHints(const DeviceTensor&,std::uint32_t)const;
 bool RouteHints(std::uint32_t,std::string*,bool)const;
};
lie_qwen_route_limits Executor::RoutedHints(const DeviceTensor& w,
                           std::uint32_t n_tokens) const {
  return lie_qwen_route_limits_make(&route_, n_tokens,
                                    config().num_experts_used, w.experts);
}
bool Executor::RouteHints(std::uint32_t n_tokens, std::string* error_msg,
                          bool mixed_iq2) const {
  const Config& c = config();
  lie_qwen_route_reset(&route_);
  if (!ExpertMatrixRows(n_tokens)) return true;
  // Retain the original count-readback fence and ordered map upload. The C17
  // owner observes host counts only after this event; it performs no HIP work.
  if (!Check(hipEventSynchronize(counts_ready_), "expert counts", error_msg))
    return false;
  const auto capacity = 3 * RoutedTileCapacity(
      static_cast<std::size_t>(n_tokens) * c.num_experts_used, c);
  std::size_t n_tiles = 0;
  if (!lie_qwen_route_prepare(counts_host_, c.num_experts, n_tokens,
                              c.num_experts_used, mixed_iq2, tiles_host_,
                              capacity, &route_, &n_tiles)) {
    AssignError(error_msg, "invalid IQ2 mixed expert map");
    return false;
  }
  return n_tiles == 0 || Check(hipMemcpyAsync(s_.routed_tiles, tiles_host_,
                                              n_tiles * sizeof(std::int32_t),
                                              hipMemcpyHostToDevice, stream_),
                               "routed tile map upload", error_msg);
}
}
