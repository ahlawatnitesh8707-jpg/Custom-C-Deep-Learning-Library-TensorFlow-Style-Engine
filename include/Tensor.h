#pragma once
#include "Matrix.h"
namespace customdl {
// Dense networks use rank-two tensors throughout: batch rows, feature columns.
using Tensor = Matrix;
} // namespace customdl
