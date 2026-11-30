#pragma once
#include "Layer.h"
#include <optional>
namespace customdl {
class Activation : public Layer {
  public:
    Tensor predict(const Tensor &input) const override;
    Tensor forward(const Tensor &input) override;
    Tensor backward(const Tensor &upstream) override;

  protected:
    virtual double activate(double x) const = 0;
    virtual double slope(double output) const = 0;
    std::optional<Tensor> output_;
};
class ReLU final : public Activation {
    double activate(double x) const override;
    double slope(double output) const override;
};
class Sigmoid final : public Activation {
    double activate(double x) const override;
    double slope(double output) const override;
};
class Tanh final : public Activation {
    double activate(double x) const override;
    double slope(double output) const override;
};
} // namespace customdl
