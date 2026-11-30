#pragma once
#include "Layer.h"
#include <optional>
namespace customdl {
class Dense final : public Layer {
  public:
    Dense(size_t inputs, size_t outputs, std::mt19937::result_type seed = std::random_device{}());
    Tensor predict(const Tensor &input) const override;
    Tensor forward(const Tensor &input) override;
    Tensor backward(const Tensor &upstream) override;
    std::vector<Parameter *> parameters() override { return {&weights_, &bias_}; }

  private:
    Parameter weights_, bias_;
    std::optional<Tensor> input_;
};
} // namespace customdl
