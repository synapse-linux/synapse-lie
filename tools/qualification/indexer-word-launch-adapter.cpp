// SPDX-License-Identifier: MIT
// Thin HIP ABI decoder; the launch sequence/borrow validation owner is C17.
#include "indexer-word-launch.h"
#include <hip/hip_runtime_api.h>
#include <cstdint>
#include <cstring>
#include "indexer-word-launch-adapter.inc"
