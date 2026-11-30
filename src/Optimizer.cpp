#include "Optimizer.h"
#include <cmath>
#include <stdexcept>
namespace customdl {
void SGD::step(const std::vector<Parameter *> &parameters, double learningRate) {
    if (!(learningRate > 0) || !std::isfinite(learningRate))
        throw std::invalid_argument("Learning rate must be positive and finite");
    for (const auto *p : parameters) {
        if (!p)
            throw std::invalid_argument("Null parameter");
        p->value.requireSame(p->gradient);
    }
    for (auto *p : parameters)
        p->value.addScaled(p->gradient, -learningRate);
}
} // namespace customdl
