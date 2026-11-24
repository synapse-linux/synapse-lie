// SPDX-License-Identifier: MIT
// Full original-Q8 byte transport and all half-scale encodings; no timing.
#include <hip/hip_runtime.h>
#include <zlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
#include "output-q8-address.h"
template<bool> __global__ void LieOutputQ8TransportKernel(const uint8_t *, uint8_t *);
extern template __global__ void LieOutputQ8TransportKernel<false>(const uint8_t *, uint8_t *);
extern template __global__ void LieOutputQ8TransportKernel<true>(const uint8_t *, uint8_t *);
static void check(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
static void require(bool v, const char *m) { if (!v) throw std::runtime_error(m); }
int main(int argc, char **argv) {
  if (argc == 2 && !std::strcmp(argv[1], "--build-info")) {
    std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"output-q8-byte-transport\",\"source_bytes\":16711680,\"alignment_phases\":8,\"arms\":2,\"performance_assessed\":false}");
    return 0;
  }
  if (argc != 3 || std::strcmp(argv[1], "--qualify")) return 2;
  const int fd = open(argv[2], O_CREAT | O_EXCL | O_WRONLY, 0600);
  if (fd < 0) return 2;
  gzFile archive = gzdopen(fd, "wb1");
  if (!archive) { close(fd); return 2; }
  hipStream_t stream = nullptr;
  uint8_t *input = nullptr, *output = nullptr;
  bool passed = false, closed = true;
  unsigned cases = 0;
  try {
    hipDeviceProp_t p{}; check(hipGetDeviceProperties(&p, 0));
    require(!std::strncmp(p.gcnArchName, "gfx1151", 7) && p.warpSize == 32, "Unexpected target");
    constexpr uint32_t W = LIE_OUTPUT_Q8_BYTES, G = 64;
    std::vector<uint8_t> source(W), expected(W + 2 * G + 16), observed(W + 2 * G);
    for (uint32_t b = 0; b < W / 34; ++b) {
      const uint16_t scale = static_cast<uint16_t>(b);
      std::memcpy(source.data() + b * 34, &scale, 2);
      for (uint32_t q = 0; q < 32; ++q)
        source[b * 34 + 2 + q] = static_cast<uint8_t>((b * 37 + q * 19) ^ (b >> 8));
    }
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    check(hipMalloc(&input, expected.size())); check(hipMalloc(&output, observed.size()));
    for (unsigned phase = 0; phase < 16; phase += 2) {
      std::fill(expected.begin(), expected.end(), 0x5a);
      std::memcpy(expected.data() + G + phase, source.data(), W);
      check(hipMemcpyAsync(input, expected.data(), expected.size(), hipMemcpyHostToDevice, stream));
      for (unsigned arm = 0; arm < 2; ++arm) {
        check(hipMemsetAsync(output, 0xa5, observed.size(), stream));
        const dim3 grid((W / 34 + 255) / 256), block(256);
        if (arm) hipLaunchKernelGGL((LieOutputQ8TransportKernel<true>), grid, block, 0, stream, input + G + phase, output + G);
        else hipLaunchKernelGGL((LieOutputQ8TransportKernel<false>), grid, block, 0, stream, input + G + phase, output + G);
        check(hipGetLastError());
        check(hipMemcpyAsync(observed.data(), output, observed.size(), hipMemcpyDeviceToHost, stream));
        check(hipStreamSynchronize(stream));
        const uint32_t header[8] = {0x51524238, 1, phase, arm, W, G, W + 2 * G, 0};
        require(gzwrite(archive, header, sizeof(header)) == sizeof(header) &&
                gzwrite(archive, observed.data(), observed.size()) == int(observed.size()), "Transport archive write failed");
        require(!std::memcmp(observed.data() + G, source.data(), W), "Original Q8 bytes changed");
        for (unsigned j = 0; j < G; ++j)
          require(observed[j] == 0xa5 && observed[G + W + j] == 0xa5, "Transport guard changed");
        std::printf("{\"q8_transport\":true,\"phase\":%u,\"arm\":%u,\"bytes\":%u,\"mismatches\":0,\"guards\":true}\n", phase, arm, W);
        ++cases;
      }
      std::vector<uint8_t> after(expected.size());
      check(hipMemcpyAsync(after.data(), input, after.size(), hipMemcpyDeviceToHost, stream));
      check(hipStreamSynchronize(stream)); require(after == expected, "Source bytes changed");
    }
    passed = cases == 16;
  } catch (const std::exception &e) { std::fprintf(stderr, "Q8 output transport: %s\n", e.what()); }
  if (stream && hipStreamSynchronize(stream) != hipSuccess) closed = false;
  if (input && hipFree(input) != hipSuccess) closed = false;
  if (output && hipFree(output) != hipSuccess) closed = false;
  if (stream && hipStreamDestroy(stream) != hipSuccess) closed = false;
  const bool archived = gzclose(archive) == Z_OK;
  std::printf("{\"complete\":%s,\"cases\":%u,\"closed\":%s,\"archive_closed\":%s,\"performance_assessed\":false}\n", passed ? "true" : "false", cases, closed ? "true" : "false", archived ? "true" : "false");
  return passed && closed && archived ? 0 : 1;
}
