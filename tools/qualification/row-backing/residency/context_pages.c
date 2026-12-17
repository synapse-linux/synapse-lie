// SPDX-License-Identifier: MIT
// G01.B qualification only. No weights, inference, timing or provider override.
#include <hip/hip_runtime_api.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#define IDENTITY "{\"probe\":\"qwen-context-pages\",\"version\":1}"
#define TRY(call) do { \
    hipError_t error_ = (call); \
    if (error_ != hipSuccess) { \
        fprintf(stderr, "%s returned %d\n", #call, (int)error_); \
        goto out; \
    } \
} while (0)
#define RETIRE(call) do { \
    hipError_t error_ = (call); \
    if (error_ != hipSuccess) { \
        fprintf(stderr, "%s retirement returned %d\n", #call, (int)error_); \
        result = 1; \
    } \
} while (0)

static int probe(void) {
    int result = 1, device = -1, supported = -1, runtime = 0, driver = 0;
    hipStream_t stream = NULL;
    hipGraph_t graph = NULL;
    hipGraphExec_t executable = NULL;
    hipMemGenericAllocationHandle_t handles[2] = {NULL, NULL};
    bool mapped[2] = {false, false}, capturing = false;
    size_t grain = 0, reserved = 0, launches = 0;
    void *base = NULL;
    unsigned char *part[2] = {NULL, NULL};
    unsigned char received[64], pattern[64];
    TRY(hipSetDevice(0));
    TRY(hipGetDevice(&device));
    TRY(hipRuntimeGetVersion(&runtime));
    TRY(hipDriverGetVersion(&driver));
    TRY(hipDeviceGetAttribute(&supported, hipDeviceAttributeVirtualMemoryManagementSupported, device));
    if (device != 0 || (supported != 0 && supported != 1)) goto out;
    fprintf(stderr, "device=%d runtime=%d driver=%d vmm=%d\n", device, runtime, driver, supported);
    if (!supported) {
        result = 0; // A negative capability answer is a valid observation.
        goto out;
    }

    hipMemAllocationProp prop = {.type = hipMemAllocationTypePinned,
                                 .location = {.type = hipMemLocationTypeDevice, .id = device}};
    hipMemAccessDesc access = {.location = prop.location, .flags = hipMemAccessFlagsProtReadWrite};
    TRY(hipMemGetAllocationGranularity(&grain, &prop, hipMemAllocationGranularityMinimum));
    if (grain < sizeof(pattern) || grain > 16u * 1024 * 1024) goto out;
    // VA only for one full raw index. Back just the first two adjacent granules.
    const size_t index_bytes = 524288u * 512u;
    reserved = ((index_bytes + grain - 1) / grain) * grain;
    TRY(hipMemAddressReserve(&base, reserved, 0, NULL, 0));
    if (!base) goto out;
    TRY(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    for (size_t i = 0; i < 2; ++i) {
        part[i] = (unsigned char *)base + i * grain;
        TRY(hipMemCreate(&handles[i], grain, &prop, 0));
        TRY(hipMemMap(part[i], grain, 0, handles[i], 0));
        mapped[i] = true;
        TRY(hipMemSetAccess(part[i], grain, &access, 1));
        TRY(hipMemsetAsync(part[i], 0, grain, stream));
        TRY(hipStreamSynchronize(stream));
        if (i == 0) {
            TRY(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
            capturing = true;
            TRY(hipMemsetAsync(part[0], 0xa5, 16, stream));
            hipError_t end = hipStreamEndCapture(stream, &graph);
            capturing = false;
            TRY(end);
            TRY(hipGraphInstantiate(&executable, graph, NULL, NULL, 0));
        } else {
            // Validate old data and newly zeroed bytes before replay can mask damage.
            TRY(hipMemcpy(received, part[1] - 32, 64, hipMemcpyDeviceToHost));
            for (size_t n = 0; n < 64; ++n)
                if (received[n] != (n < 32 ? 0x37 : 0)) goto out;
            TRY(hipMemsetAsync(part[0], 0, 16, stream));
        }
        TRY(hipGraphLaunch(executable, stream));
        TRY(hipStreamSynchronize(stream));
        ++launches;
        TRY(hipMemcpy(received, part[0], 16, hipMemcpyDeviceToHost));
        for (size_t n = 0; n < 16; ++n)
            if (received[n] != 0xa5) goto out;
        if (i == 0) {
            TRY(hipMemsetAsync(part[0] + grain - 32, 0x37, 32, stream));
            TRY(hipStreamSynchronize(stream));
        }
    }
    // Snapshot-like copy crossing the physical boundary in both directions.
    for (size_t n = 0; n < sizeof(pattern); ++n) pattern[n] = (unsigned char)(n + 1);
    TRY(hipMemcpy(part[1] - 32, pattern, sizeof(pattern), hipMemcpyHostToDevice));
    TRY(hipMemcpy(received, part[1] - 32, sizeof(received), hipMemcpyDeviceToHost));
    if (memcmp(received, pattern, sizeof(pattern))) goto out;
    result = 0;
out:
    if (capturing) RETIRE(hipStreamEndCapture(stream, &graph));
    if (stream) RETIRE(hipStreamSynchronize(stream));
    if (executable) RETIRE(hipGraphExecDestroy(executable));
    if (graph) RETIRE(hipGraphDestroy(graph));
    if (stream) RETIRE(hipStreamDestroy(stream));
    for (int i = 1; i >= 0; --i) {
        if (mapped[i]) RETIRE(hipMemUnmap(part[i], grain));
        if (handles[i]) RETIRE(hipMemRelease(handles[i]));
    }
    if (base) RETIRE(hipMemAddressFree(base, reserved));
    if (!result)
        printf("{\"device\":%d,\"runtime\":%d,\"driver\":%d,\"supported\":%d,"
               "\"granularity\":%zu,\"reserved\":%zu,\"mapped\":%zu,"
               "\"launches\":%zu,\"copy_bytes\":%zu}\n",
               device, runtime, driver, supported, grain, reserved, 2 * grain, launches,
               supported ? sizeof(pattern) : 0u);
    return result;
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    if (strcmp(argv[1], "--build-info") == 0) {
        puts(IDENTITY);
        return 0;
    }
    return strcmp(argv[1], "--probe") == 0 ? probe() : 2;
}
