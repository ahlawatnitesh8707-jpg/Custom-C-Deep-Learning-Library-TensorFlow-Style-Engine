#include "Matrix.h"
#include <algorithm>
#include <cmath>
#include <ostream>
#include <stdexcept>
namespace customdl {
Matrix::Matrix(size_t rows, size_t cols, double value) : rows_(rows), cols_(cols) {
    if (!rows || !cols || rows > data_.max_size() / cols)
        throw std::invalid_argument("Invalid matrix dimensions");
    data_.assign(rows * cols, value);
}
Matrix::Matrix(std::initializer_list<std::initializer_list<double>> rows)
    : Matrix(rows.size(), rows.size() ? rows.begin()->size() : 0) {
    auto dest = data_.begin();
    for (const auto &row : rows) {
        if (row.size() != cols_)
            throw std::invalid_argument("Ragged matrix");
        dest = std::copy(row.begin(), row.end(), dest);
    }
}
Matrix Matrix::random(size_t rows, size_t cols, double radius, std::mt19937 &rng) {
    if (!std::isfinite(radius) || radius < 0)
        throw std::invalid_argument("Invalid radius");
    Matrix result(rows, cols);
    // Explicit integer-to-real mapping gives repeatable initialization across STL vendors.
    for (double &x : result.data_)
        x = (2.0 * rng() / rng.max() - 1.0) * radius;
    return result;
}
size_t Matrix::index(size_t row, size_t col) const {
    if (row >= rows_ || col >= cols_)
        throw std::out_of_range("Matrix index");
    return row * cols_ + col;
}
double &Matrix::operator()(size_t r, size_t c) { return data_[index(r, c)]; }
double Matrix::operator()(size_t r, size_t c) const { return data_[index(r, c)]; }
void Matrix::requireSame(const Matrix &b) const {
    if (rows_ != b.rows_ || cols_ != b.cols_)
        throw std::invalid_argument("Matrix shape mismatch");
}
void Matrix::addScaled(const Matrix &b, double scale) {
    requireSame(b);
    for (size_t i = 0; i < size(); ++i)
        data_[i] += scale * b.data_[i];
}
Matrix Matrix::operator+(const Matrix &b) const {
    Matrix out(*this);
    out.addScaled(b, 1);
    return out;
}
Matrix Matrix::operator-(const Matrix &b) const {
    Matrix out(*this);
    out.addScaled(b, -1);
    return out;
}
Matrix Matrix::operator*(double scale) const {
    return map([scale](double x) { return x * scale; });
}
Matrix Matrix::hadamard(const Matrix &b) const {
    requireSame(b);
    Matrix out(*this);
    for (size_t i = 0; i < size(); ++i)
        out.data_[i] *= b.data_[i];
    return out;
}
Matrix Matrix::matmul(const Matrix &b) const {
    if (cols_ != b.rows_)
        throw std::invalid_argument("Incompatible matmul dimensions");
    Matrix out(rows_, b.cols_);
    for (size_t i = 0; i < rows_; ++i)
        for (size_t k = 0; k < cols_; ++k)
            for (size_t j = 0; j < b.cols_; ++j)
                out.data_[i * b.cols_ + j] += data_[i * cols_ + k] * b.data_[k * b.cols_ + j];
    return out;
}
Matrix Matrix::transpose() const {
    Matrix out(cols_, rows_);
    for (size_t i = 0; i < rows_; ++i)
        for (size_t j = 0; j < cols_; ++j)
            out(j, i) = (*this)(i, j);
    return out;
}
void Matrix::addRow(const Matrix &bias) {
    if (bias.rows_ != 1 || bias.cols_ != cols_)
        throw std::invalid_argument("Invalid bias shape");
    for (size_t i = 0; i < size(); ++i)
        data_[i] += bias.data_[i % cols_];
}
Matrix Matrix::sumRows() const {
    Matrix out(1, cols_);
    for (size_t i = 0; i < size(); ++i)
        out.data_[i % cols_] += data_[i];
    return out;
}
std::ostream &operator<<(std::ostream &out, const Matrix &m) {
    for (size_t i = 0; i < m.rows(); ++i) {
        for (size_t j = 0; j < m.cols(); ++j)
            out << (j ? " " : "[") << m(i, j);
        out << "]\n";
    }
    return out;
}
} // namespace customdl
