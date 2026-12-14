// crit's kernel core: the records the declared decode rows (declared_rows.cuh) take, apart from the kernels, so a
// binding that packs or checks them compiles with the host compiler.
#pragma once
#include <cstdint>

namespace crit::kcore::declared {

// The records the declared rows take, as int-block-experts' and fp8-block-rows' Python layers pack them (struct
// "<QQiifi", "<QQiiiifi" and "<ii8i8i"): a kernel that runs these rows for those packages declares its own types with
// these layouts or uses these.
struct IntBlockMatrix {   // codes [rows][cols / 2], E4M3 scales [rows][cols / 16]; a weight is value * scale * post
    const std::uint8_t* codes = nullptr;
    const std::uint8_t* scales = nullptr;
    int rows = 0, cols = 0;
    float post = 1.0f;
    int int4 = 0;   // 1: INT4 values; 0: E2M1 x 2
};
struct IntBlockActs {     // values [row][ld] int8, scales [row][lds] FP32, one per `block` (16 or 32) values
    const std::int8_t* values = nullptr;
    const float* scales = nullptr;
    int ld = 0, lds = 0, block = 16;
    int rows = 0;   // activation rows (the tuning table's row count; 0: the job count)
};
struct Fp8BlockMatrix {   // codes [rows][cols] E4M3; scales [ceil(rows / scale_rows)][cols / scale_k], FP32 or E8M0
    const std::uint8_t* codes = nullptr;
    const void* scales = nullptr;
    int rows = 0, cols = 0, scale_rows = 1, scale_k = 32;
    float post = 1.0f;
    int scale_e8m0 = 0;
    int order = 0;           // the codes' blocks of 32 a row: 0 in order, 1 in blockscaled_order.cuh's VisitOrder
};
struct Fp8BlockActs {     // codes [row][ld] E4M3, scales [row][lds] FP32, one per `group` codes (a multiple of 32)
    const std::uint8_t* codes = nullptr;
    const float* scales = nullptr;
    int ld = 0, lds = 0, group = 32;
};
constexpr int kJobTokens = 8;
struct RowJob {           // one matrix and up to 8 activation rows; out[out_row[j]][r]
    int matrix = 0;
    int tokens = 0;
    int act_row[kJobTokens] = {};
    int out_row[kJobTokens] = {};
};

}  // namespace crit::kcore::declared
