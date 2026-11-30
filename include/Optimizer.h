#pragma once
#include "Layer.h"
namespace customdl {
class Optimizer {
  public:
    virtual ~Optimizer() = default;
    virtual void step(const std::vector<Parameter *> &parameters, double learningRate) = 0;
};
// The same update serves stochastic, mini-batch and full-batch descent.
class SGD final : public Optimizer {
  public:
    void step(const std::vector<Parameter *> &parameters, double learningRate) override;
};
} // namespace customdl
