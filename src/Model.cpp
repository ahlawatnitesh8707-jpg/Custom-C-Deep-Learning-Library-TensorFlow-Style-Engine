#include "Model.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
namespace customdl {
Tensor Model::predict(const Tensor &input) const {
    if (layers_.empty())
        throw std::logic_error("Cannot predict with an empty model");
    Tensor activation = layers_.front()->predict(input);
    for (size_t i = 1; i < layers_.size(); ++i)
        activation = layers_[i]->predict(activation);
    return activation;
}
std::vector<double> Model::fit(const Dataset &data, const Loss &loss, Optimizer &optimizer,
                               const FitOptions &options) {
    if (layers_.empty())
        throw std::logic_error("Cannot train an empty model");
    if (!options.epochs || !options.batchSize || !(options.learningRate > 0) ||
        !std::isfinite(options.learningRate))
        throw std::invalid_argument("Invalid fit options");
    std::vector<Parameter *> parameters;
    for (auto &layer : layers_) {
        auto block = layer->parameters();
        parameters.insert(parameters.end(), block.begin(), block.end());
    }
    std::vector<size_t> order(data.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::mt19937 rng(options.seed);
    std::vector<double> history;
    history.reserve(options.epochs);
    for (size_t epoch = 0; epoch < options.epochs; ++epoch) {
        if (options.shuffle)
            std::shuffle(order.begin(), order.end(), rng);
        double totalLoss = 0;
        for (size_t start = 0; start < data.size();) {
            const size_t count = std::min(options.batchSize, data.size() - start);
            auto [activation, target] = data.batch(order, start, count);
            for (auto &layer : layers_)
                activation = layer->forward(activation);
            totalLoss += count * loss.value(activation, target);
            Tensor gradient = loss.gradient(activation, target);
            for (auto it = layers_.rbegin(); it != layers_.rend(); ++it)
                gradient = (*it)->backward(gradient);
            optimizer.step(parameters, options.learningRate);
            start += count;
        }
        history.push_back(totalLoss / data.size());
        if (options.logEvery &&
            (epoch == 0 || (epoch + 1) % options.logEvery == 0 || epoch + 1 == options.epochs))
            std::cout << "Epoch " << epoch + 1 << "  loss " << history.back() << '\n';
    }
    return history;
}
} // namespace customdl
