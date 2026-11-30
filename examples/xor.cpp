#include "xor.h"
#include "Activation.h"
#include "Dense.h"
#include "Model.h"
#include <cmath>
#include <iomanip>
#include <iostream>
using namespace customdl;
int runXor() {
    Dataset data({{0, 0}, {0, 1}, {1, 0}, {1, 1}}, {{0}, {1}, {1}, {0}});
    Model model;
    model.add(Dense(2, 8, 7));
    model.add(ReLU());
    model.add(Dense(8, 1, 43));
    model.add(Sigmoid());

    BCE loss;
    SGD optimizer;
    FitOptions options;
    options.epochs = 5000;
    options.batchSize = 4;
    options.learningRate = 0.2;
    options.shuffle = false;
    options.logEvery = 1000;
    model.fit(data, loss, optimizer, options);

    const auto p = model.predict(data.features());
    std::cout << std::fixed << std::setprecision(8) << "Final BCE " << loss.value(p, data.labels())
              << '\n';
    bool converged = true;
    for (size_t i = 0; i < data.size(); ++i) {
        std::cout << '[' << int(data.features()(i, 0)) << ", " << int(data.features()(i, 1))
                  << "] -> " << p(i, 0) << '\n';
        converged = converged && std::abs(p(i, 0) - data.labels()(i, 0)) < 0.05;
    }
    return converged ? 0 : 1;
}
