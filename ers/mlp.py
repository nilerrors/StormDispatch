"""A small multilayer perceptron in numpy: one hidden layer, trained with mini-batch gradient descent.

    hidden  h = ReLU(x W1 + b1)
    output  y_hat = h W2 + b2                         (linear: the outputs are counts, a regression)
    loss    L = 1/2 * mean over samples and outputs of (y_hat - y)^2         (quadratic loss)

Backpropagation, for a batch of n samples and m outputs:
    dL/dy_hat = (y_hat - y) / (n * m)
    dL/dW2 = h^T dL/dy_hat          dL/db2 = column sums of dL/dy_hat
    dL/dh  = dL/dy_hat W2^T         dL/da1 = dL/dh where a1 = x W1 + b1 > 0, else 0   (ReLU derivative)
    dL/dW1 = x^T dL/da1             dL/db1 = column sums of dL/da1
Gradient descent step: every parameter p becomes p - learning_rate * dL/dp.

Weights start as He initialisation (normal with standard deviation sqrt(2 / fan_in)), biases at zero.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class Gradients:
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray


class MLP:
    def __init__(self, n_in: int, n_hidden: int, n_out: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / n_hidden), size=(n_hidden, n_out))
        self.b2 = np.zeros(n_out)

    # ------------------------------------------------------------ forward, loss, backward
    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (y_hat, a1, h): the output and the hidden pre-activation and activation (needed for backward)."""
        a1 = x @ self.W1 + self.b1
        h = np.maximum(a1, 0.0)
        return h @ self.W2 + self.b2, a1, h

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)[0]

    @staticmethod
    def loss(y_hat: np.ndarray, y: np.ndarray) -> float:
        return float(0.5 * np.mean((y_hat - y) ** 2))

    def gradients(self, x: np.ndarray, y: np.ndarray) -> tuple[float, Gradients]:
        y_hat, a1, h = self.forward(x)
        d_out = (y_hat - y) / y.size
        d_hidden = (d_out @ self.W2.T) * (a1 > 0)
        grads = Gradients(W1=x.T @ d_hidden, b1=d_hidden.sum(axis=0), W2=h.T @ d_out, b2=d_out.sum(axis=0))
        return self.loss(y_hat, y), grads

    def step(self, grads: Gradients, learning_rate: float) -> None:
        self.W1 -= learning_rate * grads.W1
        self.b1 -= learning_rate * grads.b1
        self.W2 -= learning_rate * grads.W2
        self.b2 -= learning_rate * grads.b2

    def train_epoch(self, x: np.ndarray, y: np.ndarray, learning_rate: float, batch_size: int,
                    rng: np.random.Generator) -> float:
        """One pass over the data in shuffled mini-batches. Returns the mean batch loss."""
        order = rng.permutation(len(x))
        losses = []
        for start in range(0, len(x), batch_size):
            batch = order[start:start + batch_size]
            loss, grads = self.gradients(x[batch], y[batch])
            self.step(grads, learning_rate)
            losses.append(loss)
        return float(np.mean(losses))

    # ------------------------------------------------------------ copies and files
    def parameters(self) -> dict[str, np.ndarray]:
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def copy(self) -> "MLP":
        clone = MLP.__new__(MLP)
        for name, value in self.parameters().items():
            setattr(clone, name, value.copy())
        return clone

    @classmethod
    def from_parameters(cls, parameters: dict[str, np.ndarray]) -> "MLP":
        model = cls.__new__(cls)
        for name in ("W1", "b1", "W2", "b2"):
            setattr(model, name, np.asarray(parameters[name], dtype=float))
        return model


def train(model: MLP, x_train: np.ndarray, y_train: np.ndarray, x_valid: np.ndarray, y_valid: np.ndarray,
          learning_rate: float, epochs: int, batch_size: int, seed: int,
          patience: Optional[int] = None) -> tuple[MLP, list[dict[str, float]]]:
    """Train for up to `epochs` epochs and keep the weights of the epoch with the lowest validation loss
    (early stopping: stop after `patience` epochs without improvement). Returns the best model and the history."""
    rng = np.random.default_rng(seed)
    best, best_loss, since_best = model.copy(), np.inf, 0
    history = []
    for epoch in range(1, epochs + 1):
        train_loss = model.train_epoch(x_train, y_train, learning_rate, batch_size, rng)
        valid_loss = MLP.loss(model.predict(x_valid), y_valid)
        history.append({"epoch": epoch, "train_loss": train_loss, "valid_loss": valid_loss})
        if valid_loss < best_loss:
            best, best_loss, since_best = model.copy(), valid_loss, 0
        else:
            since_best += 1
            if patience is not None and since_best >= patience:
                break
    return best, history


def save_npz(path: Path, model: MLP, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **model.parameters(), **arrays)


def load_npz(path: Path) -> tuple[MLP, dict[str, np.ndarray]]:
    with np.load(path) as data:
        arrays = {name: data[name] for name in data.files}
    model = MLP.from_parameters(arrays)
    return model, {name: value for name, value in arrays.items() if name not in model.parameters()}
