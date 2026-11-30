#pragma once
#include <cstddef>
#include <initializer_list>
#include <iosfwd>
#include <random>
#include <vector>
namespace customdl {
using std::size_t;
class Matrix {
  public:
    Matrix(size_t rows, size_t cols, double value = 0);
    Matrix(std::initializer_list<std::initializer_list<double>> rows);
    static Matrix random(size_t rows, size_t cols, double radius, std::mt19937 &rng);
    size_t rows() const noexcept { return rows_; }
    size_t cols() const noexcept { return cols_; }
    size_t size() const noexcept { return data_.size(); }
    double &operator()(size_t row, size_t col);
    double operator()(size_t row, size_t col) const;
    void requireSame(const Matrix &other) const;
    Matrix operator+(const Matrix &other) const;
    Matrix operator-(const Matrix &other) const;
    Matrix operator*(double scale) const;
    Matrix hadamard(const Matrix &other) const;
    Matrix matmul(const Matrix &other) const;
    Matrix transpose() const;
    void addRow(const Matrix &bias);
    Matrix sumRows() const;
    void addScaled(const Matrix &other, double scale);
    template <class Function> Matrix map(Function function) const {
        Matrix result(rows_, cols_);
        for (size_t i = 0; i < size(); ++i)
            result.data_[i] = function(data_[i]);
        return result;
    }

  private:
    size_t rows_, cols_;
    std::vector<double> data_;
    size_t index(size_t row, size_t col) const;
};
std::ostream &operator<<(std::ostream &out, const Matrix &matrix);
} // namespace customdl
