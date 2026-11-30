#pragma once
#include "Tensor.h"
namespace customdl {
struct Parameter {
    Tensor value;
    Tensor gradient;
    explicit Parameter(Tensor initial);
};
class Layer {
  public:
    virtual ~Layer() = default;
    virtual Tensor predict(const Tensor &input) const = 0;
    virtual Tensor forward(const Tensor &input) = 0;
    virtual Tensor backward(const Tensor &upstream) = 0;
    virtual std::vector<Parameter *> parameters() { return {}; }
};
} // namespace customdl
