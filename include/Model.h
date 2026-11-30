#pragma once
#include "Dataset.h"
#include "Loss.h"
#include "Optimizer.h"
#include <memory>
namespace customdl {
struct FitOptions {
    size_t epochs = 100;
    size_t batchSize = 1;
    double learningRate = 0.01;
    bool shuffle = true;
    std::mt19937::result_type seed = 42;
    size_t logEvery = 10; // Zero disables logging.
};
class Model {
  public:
    template <class T> void add(T layer) {
        layers_.push_back(std::make_unique<T>(std::move(layer)));
    }
    Tensor predict(const Tensor &input) const;
    std::vector<double> fit(const Dataset &data, const Loss &loss, Optimizer &optimizer,
                            const FitOptions &options = {});

  private:
    std::vector<std::unique_ptr<Layer>> layers_;
};
} // namespace customdl
