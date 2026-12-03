# micrograd

A minimal scalar-valued automatic differentiation (autograd) engine and neural network library implemented from scratch in Python, inspired by Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd).

> **Note:** This is a personal learning project built to understand the fundamentals of neural networks, backpropagation, and gradients from the ground up.

## Overview

This project builds reverse-mode backpropagation and a small Multi-Layer Perceptron (MLP) from first principles in a single module ([`src/micrograd.py`](src/micrograd.py)):

- **Autograd Engine (`Value`)** — Wraps scalar values, records operations in a dynamic computation graph (DAG), and computes gradients via reverse-mode autodiff (`backward()`) using topological sorting.
  - Supported operations: addition (`+`), subtraction (`-`), negation (`-x`), multiplication (`*`), division (`/`), power (`**`), `exp()`, and `tanh()`.
- **Neural Network Modules (`Neuron`, `Layer`, `MLP`)** — Minimal PyTorch-style abstractions using `tanh` activations and a `.parameters()` interface for gradient descent.
- **Graph Visualization (`trace`, `draw_dot`)** — Exports computation graphs showing each node's label, value (`data`), gradient (`grad`), and operation using Graphviz.
- **Training Example** — Trains a 3-layer MLP (`MLP(3, [4, 4, 1])`) on a 4-example dataset for 20 gradient descent iterations using squared-error loss.

## Project Structure

```text
.
├── README.md
└── src/
    └── micrograd.py
```

## Getting Started

### Prerequisites

- Python 3.10+
- Optional: [Graphviz](https://graphviz.org/download/) system binary (`dot`) if you render graphs with `draw_dot` (e.g., `brew install graphviz` on macOS).

### Installation

```bash
git clone https://github.com/HedrisTemmyTop/micrograd.git
cd micrograd
python3 -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib graphviz
```

### Running the Training Loop

```bash
python src/micrograd.py
```

This initializes a `3 -> 4 -> 4 -> 1` MLP and prints the step index and loss over 20 training iterations.

## Example Usage

### Scalar Autograd

```python
from src.micrograd import Value

a = Value(2.0, label="a")
b = Value(-3.0, label="b")
c = Value(10.0, label="c")
L = (a * b + c) * Value(-2.0, label="f")

L.backward()
print(f"L = {L.data}, dL/da = {a.grad}, dL/db = {b.grad}")
```

### Training an MLP

```python
from src.micrograd import MLP

model = MLP(3, [4, 4, 1])
xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
]
ys = [1.0, -1.0, -1.0, 1.0]

for step in range(20):
    ypred = [model(x) for x in xs]
    loss = sum((yout - ygt) ** 2 for ygt, yout in zip(ys, ypred))

    for p in model.parameters():
        p.grad = 0.0
    loss.backward()

    for p in model.parameters():
        p.data += -0.05 * p.grad

    print(step, loss.data)
```

## Acknowledgements

Built while following Andrej Karpathy's [*The spelled-out intro to neural networks and backpropagation: building micrograd*](https://www.youtube.com/watch?v=VMj-3S1tku0).
