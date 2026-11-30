#include "Dataset.h"
#include <stdexcept>
namespace customdl {
Dataset::Dataset(Tensor features, Tensor labels)
    : features_(std::move(features)), labels_(std::move(labels)) {
    if (features_.rows() != labels_.rows())
        throw std::invalid_argument("Dataset row count mismatch");
}
std::pair<Tensor, Tensor> Dataset::batch(const std::vector<size_t> &order, size_t start,
                                         size_t count) const {
    if (!count || start > order.size() || count > order.size() - start)
        throw std::out_of_range("Invalid batch range");
    Tensor x(count, features_.cols()), y(count, labels_.cols());
    for (size_t i = 0; i < count; ++i) {
        size_t row = order[start + i];
        for (size_t j = 0; j < x.cols(); ++j)
            x(i, j) = features_(row, j);
        for (size_t j = 0; j < y.cols(); ++j)
            y(i, j) = labels_(row, j);
    }
    return {std::move(x), std::move(y)};
}
} // namespace customdl
