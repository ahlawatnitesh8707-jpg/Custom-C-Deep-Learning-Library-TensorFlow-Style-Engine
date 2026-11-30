#pragma once
#include "Tensor.h"
#include <utility>
namespace customdl {
class Dataset {
  public:
    Dataset(Tensor features, Tensor labels);
    size_t size() const noexcept { return features_.rows(); }
    const Tensor &features() const noexcept { return features_; }
    const Tensor &labels() const noexcept { return labels_; }
    std::pair<Tensor, Tensor> batch(const std::vector<size_t> &order, size_t start,
                                    size_t count) const;

  private:
    Tensor features_, labels_;
};
} // namespace customdl
