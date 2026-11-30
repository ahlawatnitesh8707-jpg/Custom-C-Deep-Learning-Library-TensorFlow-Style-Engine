#pragma once
#include "Tensor.h"
namespace customdl {
class Loss {
  public:
    virtual ~Loss() = default;
    double value(const Tensor &prediction, const Tensor &target) const;
    Tensor gradient(const Tensor &prediction, const Tensor &target) const;

  private:
    virtual double element(double p, double y) const = 0;
    virtual double derivative(double p, double y) const = 0;
};
class MSE final : public Loss {
    double element(double p, double y) const override;
    double derivative(double p, double y) const override;
};
class BCE final : public Loss {
    double element(double p, double y) const override;
    double derivative(double p, double y) const override;
};
} // namespace customdl
