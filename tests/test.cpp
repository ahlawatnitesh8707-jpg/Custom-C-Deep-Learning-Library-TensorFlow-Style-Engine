#include "Activation.h"
#include "Dense.h"
#include "Loss.h"
#include "Model.h"
#include "Optimizer.h"
#include "Tensor.h"
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace customdl;
void near(double actual, double expected, double tolerance = 1e-8) {
    if (!(std::abs(actual - expected) <= tolerance))
        throw std::runtime_error("Expected " + std::to_string(expected) + ", got " +
                                 std::to_string(actual));
}
void equal(const Tensor &a, const Tensor &b, double tolerance = 1e-8) {
    a.requireSame(b);
    for (size_t i = 0; i < a.rows(); ++i)
        for (size_t j = 0; j < a.cols(); ++j)
            near(a(i, j), b(i, j), tolerance);
}
template <class Exception, class F> void rejects(F f) {
    try {
        f();
    } catch (const Exception &) {
        return;
    }
    throw std::runtime_error("Expected exception");
}
void matrix() {
    Tensor a{{1, 2, 3}, {4, 5, 6}}, b{{7, 8}, {9, 10}, {11, 12}};
    equal(a.matmul(b), {{58, 64}, {139, 154}});
    equal(a.transpose(), {{1, 4}, {2, 5}, {3, 6}});
    equal(a + a, a * 2);
    equal(a - a, Tensor(2, 3));
    equal(a.hadamard(a), {{1, 4, 9}, {16, 25, 36}});
    rejects<std::invalid_argument>([&] { a.matmul(a); });
    rejects<std::invalid_argument>([&] { a + b; });
    rejects<std::out_of_range>([&] { a(0, 3); });
}
void run(const char *name, void (*test)()) {
    test();
    std::cout << "PASS " << name << '\n';
}
void forwardLayers() {
    Dense dense(2, 2, 1);
    auto p = dense.parameters();
    p[0]->value = {{1, 2}, {3, 4}};
    p[1]->value = {{-1, 1}};
    equal(dense.forward({{1, 2}, {0, 1}}), {{6, 11}, {2, 5}});
    equal(ReLU().forward({{-1, 0, 2}}), {{0, 0, 2}});
    equal(Sigmoid().forward({{-1000, 0, 1000}}), {{0, 0.5, 1}});
    near(Tanh().forward({{0.3}})(0, 0), std::tanh(0.3));
}
void losses() {
    Tensor p{{0.2, 0.6}, {0.4, 0.8}}, y{{0, 1}, {1, 0}};
    const MSE mse;
    const BCE bce;
    near(mse.value(p, y), 0.30);
    near(bce.value(p, y), -std::log(0.8 * 0.6 * 0.4 * 0.2) / 4);
    for (const Loss *loss : std::vector<const Loss *>{&mse, &bce}) {
        auto g = loss->gradient(p, y);
        for (size_t i = 0; i < 2; ++i)
            for (size_t j = 0; j < 2; ++j) {
                Tensor hi = p, lo = p;
                hi(i, j) += 1e-6;
                lo(i, j) -= 1e-6;
                near(g(i, j), (loss->value(hi, y) - loss->value(lo, y)) / 2e-6);
            }
    }
    Tensor edge{{0, 1}}, opposite{{1, 0}};
    if (!std::isfinite(bce.value(edge, opposite)))
        throw std::runtime_error("Nonfinite BCE");
    near(bce.gradient(edge, opposite)(0, 0), -0.5e12, 1);
    rejects<std::invalid_argument>([&] { bce.value({{1.1}}, {{0}}); });
}
template <class F> Tensor numerical(Tensor &argument, F objective) {
    Tensor result(argument.rows(), argument.cols());
    constexpr double h = 1e-6;
    for (size_t i = 0; i < argument.rows(); ++i)
        for (size_t j = 0; j < argument.cols(); ++j) {
            const double saved = argument(i, j);
            argument(i, j) = saved + h;
            const double plus = objective();
            argument(i, j) = saved - h;
            const double minus = objective();
            argument(i, j) = saved;
            result(i, j) = (plus - minus) / (2 * h);
        }
    return result;
}
void backprop() {
    Tensor x{{-2, 0.4}, {1, -0.7}}, upstream{{2, -3}, {1, 5}};
    ReLU relu;
    Sigmoid sigmoid;
    Tanh tanh;
    auto dot = [&](const Tensor &output) {
        auto sum = output.hadamard(upstream).sumRows();
        return sum(0, 0) + sum(0, 1);
    };
    for (Layer *layer : std::vector<Layer *>{&relu, &sigmoid, &tanh}) {
        layer->forward(x);
        equal(layer->backward(upstream), numerical(x, [&] { return dot(layer->predict(x)); }));
        rejects<std::logic_error>([&] { layer->backward(upstream); });
    }
    relu.forward({{0}});
    equal(relu.backward({{9}}), {{0}});
    Dense dense(2, 2, 73);
    dense.forward(x);
    auto objective = [&] { return dot(dense.predict(x)); };
    equal(dense.backward(upstream), numerical(x, objective));
    for (Parameter *param : dense.parameters())
        equal(param->gradient, numerical(param->value, objective));
}
void optimizer() {
    Parameter weights(Tensor{{2, 3}}), bias(Tensor{{1}});
    weights.gradient = {{1, -2}};
    bias.gradient = {{3}};
    SGD sgd;
    sgd.step({&weights, &bias}, 0.5);
    equal(weights.value, {{1.5, 4}});
    equal(bias.value, {{-0.5}});
    rejects<std::invalid_argument>([&] { sgd.step({&weights}, 0); });
    bias.gradient = {{1, 2}};
    rejects<std::invalid_argument>([&] { sgd.step({&weights, &bias}, 0.5); });
    equal(weights.value, {{1.5, 4}});
}
void training() {
    Dataset data({{0}, {0}, {0}}, {{1}, {1}, {3}});
    for (size_t batchSize : {1, 2, 3, 9}) {
        Model model;
        model.add(Dense(1, 1, 5));
        FitOptions options{1, batchSize, 0.1, false, 0, 0};
        SGD sgd;
        auto history = model.fit(data, MSE{}, sgd, options);
        double expected = batchSize == 1 ? 0.888 : (batchSize == 2 ? 0.76 : 1.0 / 3);
        near(model.predict({{0}})(0, 0), expected);
        if (batchSize == 2)
            near(history.at(0), (2 + 2.8 * 2.8) / 3);
    }
    auto batch = data.batch({2, 0, 1}, 0, 2);
    equal(batch.second, {{3}, {1}});
    rejects<std::invalid_argument>([] { Dataset invalid({{0}}, {{1}, {2}}); });
    rejects<std::logic_error>([] { Model{}.predict({{1}}); });
}
void networkGradient() {
    Dense hidden(2, 3, 19), output(3, 2, 37);
    Tanh tanh;
    Sigmoid sigmoid;
    BCE loss;
    Tensor x{{1.2, -0.7}, {0.2, 0.6}, {0.1, -1.4}}, y{{1, 0}, {0, 1}, {1, 1}};
    auto objective = [&] {
        auto h = tanh.predict(hidden.predict(x));
        return loss.value(sigmoid.predict(output.predict(h)), y);
    };
    auto p = sigmoid.forward(output.forward(tanh.forward(hidden.forward(x))));
    auto g = sigmoid.backward(loss.gradient(p, y));
    g = output.backward(g);
    g = tanh.backward(g);
    g = hidden.backward(g);
    equal(g, numerical(x, objective));
    for (Dense *layer : {&hidden, &output})
        for (auto *param : layer->parameters())
            equal(param->gradient, numerical(param->value, objective));
}
int main() {
    try {
        run("networkGradient", networkGradient);
        run("training", training);
        run("optimizer", optimizer);
        run("backprop", backprop);
        run("losses", losses);
        run("forwardLayers", forwardLayers);
        run("matrix", matrix);
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
