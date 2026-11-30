#include "Activation.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace customdl {
Tensor Activation::predict(const Tensor &x) const {
    return x.map([this](double value) { return activate(value); });
}
Tensor Activation::forward(const Tensor &x) {
    Tensor result = predict(x);
    output_ = result;
    return result;
}
double ReLU::activate(double x) const { return std::max(0.0, x); }
double ReLU::slope(double y) const { return y > 0 ? 1.0 : 0.0; }
double Sigmoid::activate(double x) const {
    const double e = std::exp(-std::abs(x));
    return x >= 0 ? 1.0 / (1.0 + e) : e / (1.0 + e);
}
double Sigmoid::slope(double y) const { return y * (1 - y); }
double Tanh::activate(double x) const { return std::tanh(x); }
double Tanh::slope(double y) const { return 1 - y * y; }
} // namespace customdl
namespace customdl {
Tensor Activation::backward(const Tensor &upstream) {
    if (!output_)
        throw std::logic_error("Activation backward requires a training forward pass");
    output_->requireSame(upstream);
    Tensor dx = upstream.hadamard(output_->map([this](double y) { return slope(y); }));
    output_.reset();
    return dx;
}
} // namespace customdl
