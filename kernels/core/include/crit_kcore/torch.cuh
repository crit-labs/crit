// crit's kernel core: the torch a kernel's binding uses (torch::Tensor, its dtypes and the tensor factories), without
// <torch/torch.h>. That header brings all of libtorch's C++ frontend (autograd, nn, optim, data): about 40 s of nvcc
// and 12 s of the host compiler per file that includes it, most of a kernel's first build. ATen holds every name a
// binding asks for; torch/types.h names them in torch:: the same way (a file includes this or that, not both).
#pragma once
// The tensor with its methods and the three factories bindings call: <ATen/ATen.h> (every operator's function) took
// about 2 s more a binding file under the host compiler.
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/from_blob.h>
#include <ATen/ops/zeros.h>

namespace torch {
using namespace at;
using Dtype = at::ScalarType;
constexpr auto kUInt8 = at::kByte;
constexpr auto kInt8 = at::kChar;
constexpr auto kInt16 = at::kShort;
constexpr auto kInt32 = at::kInt;
constexpr auto kInt64 = at::kLong;
constexpr auto kFloat16 = at::kHalf;
constexpr auto kFloat32 = at::kFloat;
constexpr auto kFloat64 = at::kDouble;
}
