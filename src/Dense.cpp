#include "Dense.h"
#include <cmath>
#include <stdexcept>
#include <utility>
namespace customdl {
Parameter::Parameter(Tensor initial)
    : value(std::move(initial)), gradient(value.rows(), value.cols()) {}
namespace {
Tensor initialWeights(size_t inputs, size_t outputs, std::mt19937::result_type seed) {
    std::mt19937 rng(seed);
    return Tensor::random(inputs, outputs, std::sqrt(6.0 / (double(inputs) + outputs)), rng);
}
} // namespace
Dense::Dense(size_t inputs, size_t outputs, std::mt19937::result_type seed)
    : weights_(initialWeights(inputs, outputs, seed)), bias_(Tensor(1, outputs)) {}
Tensor Dense::predict(const Tensor &x) const {
    Tensor result = x.matmul(weights_.value);
    result.addRow(bias_.value);
    return result;
}
Tensor Dense::forward(const Tensor &x) {
    Tensor result = predict(x);
    input_ = x;
    return result;
}
} // namespace customdl
namespace customdl {
Tensor Dense::backward(const Tensor &upstream) {
    if (!input_)
        throw std::logic_error("Dense backward requires a training forward pass");
    if (upstream.rows() != input_->rows() || upstream.cols() != weights_.value.cols())
        throw std::invalid_argument("Dense upstream gradient shape mismatch");
    Tensor dx = upstream.matmul(weights_.value.transpose());
    weights_.gradient = input_->transpose().matmul(upstream);
    bias_.gradient = upstream.sumRows();
    input_.reset();
    return dx;
}
} // namespace customdl
