#include "Loss.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace customdl {
double Loss::value(const Tensor &p, const Tensor &y) const {
    p.requireSame(y);
    double sum = 0;
    for (size_t i = 0; i < p.rows(); ++i)
        for (size_t j = 0; j < p.cols(); ++j)
            sum += element(p(i, j), y(i, j));
    return sum / p.size();
}
Tensor Loss::gradient(const Tensor &p, const Tensor &y) const {
    p.requireSame(y);
    Tensor result(p.rows(), p.cols());
    for (size_t i = 0; i < p.rows(); ++i)
        for (size_t j = 0; j < p.cols(); ++j)
            result(i, j) = derivative(p(i, j), y(i, j)) / p.size();
    return result;
}
double MSE::element(double p, double y) const { return (p - y) * (p - y); }
double MSE::derivative(double p, double y) const { return 2 * (p - y); }
namespace {
constexpr double epsilon = 1e-12;
double interior(double p, double y) {
    if (!(p >= 0 && p <= 1 && y >= 0 && y <= 1))
        throw std::invalid_argument("BCE expects probabilities and targets in [0,1]");
    return std::clamp(p, epsilon, 1 - epsilon);
}
double bceSlope(double q, double y) { return (q - y) / (q * (1 - q)); }
} // namespace
double BCE::element(double p, double y) const {
    const double q = interior(p, y);
    // Continue along the tangent outside the stable interval. The reported
    // gradient then remains finite and matches the loss near either endpoint.
    return -y * std::log(q) - (1 - y) * std::log1p(-q) + (p - q) * bceSlope(q, y);
}
double BCE::derivative(double p, double y) const { return bceSlope(interior(p, y), y); }
} // namespace customdl
