# CustomDL

CustomDL is a CPU-only C++17 library for training sequential dense neural networks. Matrix products, activations, loss reductions, gradients and parameter updates are implemented with the standard library. The example trains on the four XOR samples from random initial weights.

## Build and run

Install a C++17 compiler and CMake 3.16 or later. From the extracted CustomDL directory on macOS or Linux, run:

```bash
mkdir build
cd build
cmake ..
cmake --build .
./CustomDL
```

From that same build directory:

```bash
./customdl_tests          # Run the unit and gradient checks directly
./xor_example             # Train XOR and print all probabilities
ctest --output-on-failure # Run both test targets
```

On macOS the default system C++ compiler is typically Apple Clang. To select a different compiler, use a fresh build directory and set CXX before the initial configure, for example `CXX=clang++ cmake ..`. The code uses standard C++17 and the build has no dependency downloads. Validation for this release used GCC 14.2 on Linux.

## Source map

```text
CustomDL/
  CMakeLists.txt
  README.md
  include/
    Matrix.h      Tensor.h     Layer.h       Dense.h
    Activation.h  Loss.h       Optimizer.h   Dataset.h   Model.h
  src/
    Matrix.cpp    Dense.cpp    Activation.cpp   Loss.cpp
    Optimizer.cpp Dataset.cpp  Model.cpp        main.cpp
  examples/
    xor.h         xor.cpp
  tests/
    test.cpp
```

The CMake library target is `customdl_engine`. Both demo executables use the same entry point and experiment. The numeric and training APIs live in namespace `customdl`.

## Architecture and ownership

| Component | Responsibility |
|---|---|
| Matrix / Tensor | Own contiguous row-major doubles. Tensor is a rank-two alias for Matrix. Rows represent examples and columns represent features or outputs. |
| Dataset | Own aligned features and labels. Gather rows using one index order for both tensors. |
| Layer | Define training forward, const inference, backward and parameter enumeration. |
| Dense | Own a weight matrix and a row of biases, each paired with its most recent batch gradient. |
| Activation | Apply a scalar function per element. Cache its outputs for differentiation. Activations have zero trainable parameters. |
| Loss | Reduce element losses to a scalar mean and return a prediction-shaped gradient. |
| Optimizer | Consume parameter references after a complete backward pass. SGD updates each parameter in place. |
| Model | Own layers through unique pointers, orchestrate mini-batches and return one mean loss per epoch. |

Matrix construction validates positive dimensions, storage size and rectangular initializers. A size-only constructor fills with zeros. Addition, subtraction and Hadamard multiplication require identical shapes. Matrix multiplication requires matching inner dimensions. Only the dedicated bias operation broadcasts a single row. Transpose and arithmetic results own their storage. Indexed access checks bounds, and the stream insertion operator prints one row per line. The multiplication loop reuses each left-hand scalar while traversing contiguous right-hand and output rows.

Training forward retains one batch of inputs per Dense layer and outputs per activation. A successful backward consumes each cache. Calls to predict are const and leave training caches alone. To add a layer, implement these operations and expose any owned Parameter objects. To add a loss, implement its scalar value and derivative. Layer-level reverse traversal supplies the chain rule, so a general computation graph and an Operation class are unnecessary for this architecture.

## Forward propagation

For a batch of B examples with I input features and O output features:

| Quantity | Shape | Meaning |
|---|---|---|
| X | B × I | Input batch |
| W | I × O | Trainable weights |
| b | 1 × O | Trainable biases |
| Z, A | B × O | Preactivation and activation |

Each example uses the same weights and biases:

```text
Z[i,j] = sum_k X[i,k] W[k,j] + b[0,j]
A[i,j] = f(Z[i,j])
```

In matrix form this gives Z = XW + b with row broadcasting. The next layer receives A. Dense draws weights uniformly from the Xavier interval ±sqrt(6/(I+O)) and initializes biases to zero. Separate seeds initialize the two XOR layers.

## Backpropagation derivation

Let H = ∂L/∂A arrive from the following layer. Each activation depends only on its own input, giving G[i,j] = ∂L/∂Z[i,j] = H[i,j] f′(Z[i,j]). For a Dense layer the chain rule then gives:

```text
∂L/∂W[k,j] = sum_i G[i,j] X[i,k]       dW = transpose(X) G
∂L/∂b[0,j] = sum_i G[i,j]              db = sumRows(G)
∂L/∂X[i,k] = sum_j G[i,j] W[k,j]       dX = G transpose(W)
```

Every row uses W[k,j] with coefficient X[i,k] and uses b[0,j] with coefficient one, so both parameter derivatives sum contributions over the batch. Every output column depends on X[i,k], so its derivative sums over output features. The result shapes are I × O, 1 × O and B × I respectively. The loss has already divided by the number of output elements. A second division in Dense would shrink the updates incorrectly. All layers finish computing dX with the forward-pass weights before SGD updates any layer.

## Activations and gradient flow

| Activation | Forward | Local derivative |
|---|---|---|
| ReLU | max(0,z) | 1 for z > 0, otherwise 0, including the chosen subgradient at zero |
| Sigmoid | 1/(1+exp(−z)) | a(1−a), where a is the output |
| Tanh | tanh(z) | 1−a² |

Sigmoid evaluates exp(−abs(z)). For negative inputs it returns e/(1+e), and for positive inputs it returns 1/(1+e). This avoids exponential overflow. Sigmoid slopes are at most 1/4 and approach zero in the tails. Tanh also saturates. Multiplying small local derivatives across layers can make early gradients vanish. ReLU passes the incoming gradient on its positive branch, but inactive units receive zero gradient. The weight matrices also affect how gradients grow or shrink.

## Losses and gradient descent

Let N = B × O. Both losses average over all N scalar outputs.

- **MSE** uses mean((p−y)²). Its derivative with respect to each p is 2(p−y)/N.
- **BCE** accepts probabilities and targets in [0,1], including soft targets. Its interior element loss is −y log(p) − (1−y) log(1−p). Differentiation gives (p−y)/(p(1−p)N). The implementation uses log1p for log(1−p).
- **Boundary policy** uses q = clamp(p, ε, 1−ε), ε = 10⁻¹². The implemented element value is BCE(q,y) + (p−q) × BCE′(q,y). This linear continuation keeps endpoint values and derivatives finite and mutually consistent. As with any probability-space loss, an exactly saturated sigmoid can still have a zero backward derivative.
- **SGD** applies θ ← θ − η ∂L/∂θ to weights and biases. Batch size 1 gives a stochastic update per sample. Intermediate sizes apply mini-batch descent. A size at least as large as the dataset applies full-batch descent.

## Training workflow and API

With the public headers Model.h, Dense.h and Activation.h included, a small training program can use:

```cpp
using namespace customdl;
Dataset data({{0,0},{0,1},{1,0},{1,1}}, {{0},{1},{1},{0}});
Model model;
model.add(Dense(2,8,7));
model.add(ReLU());
model.add(Dense(8,1,43));
model.add(Sigmoid());

SGD optimizer;
FitOptions options;
options.epochs = 5000;
options.batchSize = 4;
options.learningRate = 0.2;
options.shuffle = false;
options.logEvery = 1000;
auto history = model.fit(data, BCE{}, optimizer, options);
Tensor probabilities = model.predict(data.features());
```

Each epoch optionally shuffles a shared row index, slices batches, runs forward, evaluates loss, traverses layers in reverse and applies one update. A short final batch uses its actual size. Epoch loss weights batch means by row count, so a short batch has proportional influence. History measures predictions before each batch update. To evaluate the final parameters, call predict and evaluate the loss again. Set logEvery to zero for silent training. Calling fit again continues from current parameters and starts a fresh history and shuffle sequence.

## XOR experiment

A single linear boundary cannot separate the two positive corners from the two negative corners. Eight ReLU units give the model piecewise-linear hidden features, which the final Dense layer combines before sigmoid maps its score to a probability. The network has 33 trainable scalars: 16 + 8 in the hidden layer and 8 + 1 in the output layer.

The run above produced epoch losses of 0.823100 (1), 0.00816013 (1000), 0.00272458 (2000) and 0.000752018 (5000). After the final parameter update BCE was **0.00075179**.

| Input | Label | Learned probability |
|---|---:|---:|
| 0, 0 | 0 | 0.00164634 |
| 0, 1 | 1 | 0.99948874 |
| 1, 0 | 1 | 0.99948674 |
| 1, 1 | 0 | 0.00033465 |

The executable trains afresh and returns success only if every probability is within 0.05 of its label. Initialization matters: in an earlier run, hidden seed 42 and output seed 43 left two predictions near 0.5. The published experiment fixes seeds 7 and 43 and disables shuffling. All four points serve as training examples. This test measures optimization on the XOR truth table.

## Verification

The unit executable checks matrix arithmetic, invalid inputs, batched Dense forward, all three activation functions, MSE and BCE, endpoint handling, SGD updates, batch size 1, a short final batch, and full-batch training. Centered differences use (L(θ+h)−L(θ−h))/(2h) with h = 10⁻⁶. Tests compare numerical derivatives with analytical input, weight and bias gradients, including a composed two-layer network with multiple outputs. ReLU checks avoid its kink for finite differences and verify its chosen derivative at zero separately. Assertions stay active in Release builds. CTest also launches the XOR convergence test.

## Limits and extensions

The engine supports dense, rank-two, double-precision CPU calculations and a single sequential path. Transposes and batch gathers allocate storage. Training retains one outstanding batch per layer and supports one training caller per model. Datasets must fit in memory. Reproducible layer initialization requires explicit seeds; shuffled order can vary across standard library implementations. The experiment does not establish a universal convergence guarantee.

Possible extensions include fused BCE-with-logits for stronger gradients under extreme saturation, optimizer state for Adam or momentum, parameter save/load, contiguous matrix views, and higher-rank tensors for convolutional networks.
