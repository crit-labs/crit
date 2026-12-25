// The CUDA calls Core's passes over a captured graph make (graph_copies.cu, graph_reads.cu), by the names this toolkit has:
// those that carry edge data are suffixed from CUDA 12.3 and the only form from 13.0. An older toolkit does not build the
// passes, and its graphs stay as they were captured.
#pragma once
#include <cuda_runtime.h>

#if CUDART_VERSION >= 13000
#define CRIT_GRAPH(name) name
#define CRIT_CAPTURE_INFO cudaStreamGetCaptureInfo
#elif CUDART_VERSION >= 12030
#define CRIT_GRAPH(name) name##_v2
#define CRIT_CAPTURE_INFO cudaStreamGetCaptureInfo_v3
#else
#error "Core's passes over a captured graph need CUDA 12.3 or later"
#endif
