"""Multilayer Perceptron (MLP) yang diimplementasikan langsung dengan NumPy.

Arsitektur utama Tugas Besar JST ini:

    Input -> Dense 64 -> BatchNorm -> ReLU -> Dropout 0,30
          -> Dense 32 -> BatchNorm -> ReLU -> Dropout 0,20
          -> Dense output (sigmoid untuk biner, softmax untuk multikelas)

Forward propagation, backpropagation, BatchNormalization, Dropout, dan
optimizer (AdamW / Adam / SGD momentum) ditulis eksplisit di berkas ini
supaya setiap tahapan JST dapat dijelaskan dan diperiksa, bukan kotak
hitam. Implementasi ini hanya membutuhkan NumPy, sehingga ringan
dijalankan dan mudah dipasang di laptop biasa.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np


def _activation(name: str, z: np.ndarray) -> np.ndarray:
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "tanh":
        return np.tanh(z)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    raise ValueError(f"Aktivasi tidak dikenal: {name}")


def _activation_grad(name: str, z: np.ndarray, a: np.ndarray) -> np.ndarray:
    if name == "relu":
        return (z > 0).astype(np.float64)
    if name == "tanh":
        return 1.0 - a**2
    if name == "sigmoid":
        return a * (1.0 - a)
    raise ValueError(f"Aktivasi tidak dikenal: {name}")


class MLPClassifierNP:
    """MLP untuk klasifikasi biner (output_dim=1) atau multikelas."""

    def __init__(
        self,
        input_dim: int,
        hidden_layers: tuple[int, ...] = (64, 32),
        output_dim: int = 1,
        activation: str = "relu",
        dropout_rates: tuple[float, ...] | None = None,
        use_batchnorm: bool = True,
        optimizer: str = "adamw",
        learning_rate: float | None = None,
        weight_decay: float = 1e-4,
        batch_size: int = 32,
        max_epochs: int = 100,
        patience: int = 10,
        label_smoothing: float = 0.0,
        class_weight: str | None = "balanced",
        seed: int = 42,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_layers = tuple(hidden_layers)
        self.output_dim = output_dim
        self.activation = activation
        if dropout_rates is None:
            default = [0.30, 0.20, 0.10, 0.10]
            dropout_rates = tuple(default[: len(self.hidden_layers)])
        self.dropout_rates = tuple(dropout_rates)
        self.use_batchnorm = use_batchnorm
        self.optimizer = optimizer
        if learning_rate is None:
            learning_rate = 0.01 if optimizer == "sgd" else 0.001
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.label_smoothing = label_smoothing
        self.class_weight = class_weight
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.history_: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
        self.best_epoch_ = 0
        self._init_params()

    # ------------------------------------------------------------------
    # Inisialisasi parameter
    # ------------------------------------------------------------------
    def _init_params(self) -> None:
        dims = [self.input_dim, *self.hidden_layers, self.output_dim]
        self.layers: list[dict] = []
        for i in range(len(dims) - 1):
            fan_in, fan_out = dims[i], dims[i + 1]
            is_output = i == len(dims) - 2
            if self.activation == "relu" and not is_output:
                scale = np.sqrt(2.0 / fan_in)          # He initialization
            else:
                scale = np.sqrt(2.0 / (fan_in + fan_out))  # Xavier/Glorot
            layer = {
                "W": self.rng.normal(0.0, scale, size=(fan_in, fan_out)),
                "b": np.zeros(fan_out),
            }
            if self.use_batchnorm and not is_output:
                layer["gamma"] = np.ones(fan_out)
                layer["beta"] = np.zeros(fan_out)
                layer["running_mean"] = np.zeros(fan_out)
                layer["running_var"] = np.ones(fan_out)
            self.layers.append(layer)
        self._reset_optimizer_state()

    def _param_items(self):
        for li, layer in enumerate(self.layers):
            for key in ("W", "b", "gamma", "beta"):
                if key in layer:
                    yield (li, key), layer[key]

    def _reset_optimizer_state(self) -> None:
        self._opt_t = 0
        self._opt_m = {k: np.zeros_like(v) for k, v in self._param_items()}
        self._opt_v = {k: np.zeros_like(v) for k, v in self._param_items()}
        self._opt_velocity = {k: np.zeros_like(v) for k, v in self._param_items()}

    def count_params(self) -> tuple[int, int]:
        """Kembalikan (total parameter, parameter terlatih)."""
        total = 0
        trainable = 0
        for layer in self.layers:
            total += layer["W"].size + layer["b"].size
            trainable += layer["W"].size + layer["b"].size
            if "gamma" in layer:
                total += 2 * layer["gamma"].size + 2 * layer["running_mean"].size
                trainable += 2 * layer["gamma"].size
        return int(total), int(trainable)

    # ------------------------------------------------------------------
    # Forward propagation
    # ------------------------------------------------------------------
    def _forward(self, X: np.ndarray, training: bool):
        caches = []
        a = X
        n_layers = len(self.layers)
        for li, layer in enumerate(self.layers):
            is_output = li == n_layers - 1
            cache = {"a_prev": a}
            z = a @ layer["W"] + layer["b"]
            if not is_output and self.use_batchnorm:
                if training:
                    mu = z.mean(axis=0)
                    var = z.var(axis=0)
                    layer["running_mean"] = 0.9 * layer["running_mean"] + 0.1 * mu
                    layer["running_var"] = 0.9 * layer["running_var"] + 0.1 * var
                else:
                    mu = layer["running_mean"]
                    var = layer["running_var"]
                std_inv = 1.0 / np.sqrt(var + 1e-5)
                z_hat = (z - mu) * std_inv
                z_bn = layer["gamma"] * z_hat + layer["beta"]
                cache.update({"z": z, "mu": mu, "var": var,
                              "std_inv": std_inv, "z_hat": z_hat})
                z_act = z_bn
            else:
                cache["z"] = z
                z_act = z
            if is_output:
                if self.output_dim == 1:
                    a = 1.0 / (1.0 + np.exp(-np.clip(z_act, -30, 30)))
                else:
                    shifted = z_act - z_act.max(axis=1, keepdims=True)
                    exp = np.exp(shifted)
                    a = exp / exp.sum(axis=1, keepdims=True)
                cache["z_act"] = z_act
            else:
                a = _activation(self.activation, z_act)
                cache["z_act"] = z_act
                cache["a_act"] = a
                rate = self.dropout_rates[li] if li < len(self.dropout_rates) else 0.0
                if training and rate > 0.0:
                    keep = 1.0 - rate
                    mask = (self.rng.random(a.shape) < keep).astype(np.float64) / keep
                    a = a * mask
                    cache["dropout_mask"] = mask
            cache["a_out"] = a
            caches.append(cache)
        return a, caches

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        proba, _ = self._forward(np.asarray(X, dtype=np.float64), training=False)
        if self.output_dim == 1:
            p = proba.ravel()
            return np.column_stack([1.0 - p, p])
        return proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    # ------------------------------------------------------------------
    # Loss dan backpropagation
    # ------------------------------------------------------------------
    def _targets(self, y: np.ndarray) -> np.ndarray:
        n = len(y)
        if self.output_dim == 1:
            t = y.astype(np.float64).reshape(-1, 1)
            if self.label_smoothing > 0:
                t = t * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
            return t
        t = np.zeros((n, self.output_dim))
        t[np.arange(n), y] = 1.0
        if self.label_smoothing > 0:
            t = t * (1.0 - self.label_smoothing) + self.label_smoothing / self.output_dim
        return t

    def _sample_weights(self, y: np.ndarray) -> np.ndarray:
        if self.class_weight != "balanced":
            return np.ones(len(y))
        classes, counts = np.unique(y, return_counts=True)
        weight_map = {c: len(y) / (len(classes) * n) for c, n in zip(classes, counts)}
        return np.array([weight_map[v] for v in y], dtype=np.float64)

    def _loss(self, proba: np.ndarray, y: np.ndarray,
              sample_weight: np.ndarray | None = None) -> float:
        eps = 1e-12
        t = self._targets(y)
        if self.output_dim == 1:
            p = np.clip(proba, eps, 1.0 - eps)
            per_sample = -(t * np.log(p) + (1.0 - t) * np.log(1.0 - p)).ravel()
        else:
            p = np.clip(proba, eps, 1.0)
            per_sample = -(t * np.log(p)).sum(axis=1)
        if sample_weight is None:
            return float(per_sample.mean())
        return float(np.average(per_sample, weights=sample_weight))

    def _loss_and_grads(self, X: np.ndarray, y: np.ndarray,
                        sample_weight: np.ndarray):
        proba, caches = self._forward(X, training=True)
        loss = self._loss(proba, y, sample_weight)
        t = self._targets(y)
        w = (sample_weight / sample_weight.sum()).reshape(-1, 1)
        # Gradien loss terhadap logit output: (p - t) untuk BCE+sigmoid
        # maupun cross-entropy+softmax.
        dz = (proba - t) * w
        grads: dict[tuple[int, str], np.ndarray] = {}
        n_layers = len(self.layers)
        for li in reversed(range(n_layers)):
            layer = self.layers[li]
            cache = caches[li]
            is_output = li == n_layers - 1
            if not is_output:
                if "dropout_mask" in cache:
                    dz = dz * cache["dropout_mask"]
                dz = dz * _activation_grad(self.activation,
                                           cache["z_act"], cache["a_act"])
                if self.use_batchnorm:
                    z, mu, var = cache["z"], cache["mu"], cache["var"]
                    std_inv, z_hat = cache["std_inv"], cache["z_hat"]
                    n = z.shape[0]
                    grads[(li, "gamma")] = (dz * z_hat).sum(axis=0)
                    grads[(li, "beta")] = dz.sum(axis=0)
                    dz_hat = dz * layer["gamma"]
                    dvar = (dz_hat * (z - mu) * -0.5 * std_inv**3).sum(axis=0)
                    dmu = (dz_hat * -std_inv).sum(axis=0) \
                        + dvar * (-2.0 * (z - mu)).mean(axis=0)
                    dz = dz_hat * std_inv + dvar * 2.0 * (z - mu) / n + dmu / n
            grads[(li, "W")] = cache["a_prev"].T @ dz
            grads[(li, "b")] = dz.sum(axis=0)
            if li > 0:
                dz = dz @ layer["W"].T
        return loss, grads

    # ------------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------------
    def _apply_grads(self, grads: dict) -> None:
        self._opt_t += 1
        lr = self.learning_rate
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for key, param in self._param_items():
            grad = grads[key].copy()
            is_weight = key[1] == "W"
            if self.optimizer == "adamw":
                if is_weight:
                    param -= lr * self.weight_decay * param  # decoupled decay
                m, v = self._opt_m[key], self._opt_v[key]
                m[:] = beta1 * m + (1 - beta1) * grad
                v[:] = beta2 * v + (1 - beta2) * grad**2
                m_hat = m / (1 - beta1**self._opt_t)
                v_hat = v / (1 - beta2**self._opt_t)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)
            elif self.optimizer == "adam":
                if is_weight:
                    grad += self.weight_decay * param  # L2 di dalam gradien
                m, v = self._opt_m[key], self._opt_v[key]
                m[:] = beta1 * m + (1 - beta1) * grad
                v[:] = beta2 * v + (1 - beta2) * grad**2
                m_hat = m / (1 - beta1**self._opt_t)
                v_hat = v / (1 - beta2**self._opt_t)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)
            elif self.optimizer == "sgd":
                if is_weight:
                    grad += self.weight_decay * param
                velocity = self._opt_velocity[key]
                velocity[:] = 0.9 * velocity - lr * grad
                param += velocity
            else:
                raise ValueError(f"Optimizer tidak dikenal: {self.optimizer}")

    # ------------------------------------------------------------------
    # Training dengan early stopping
    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray,
            X_val: np.ndarray, y_val: np.ndarray) -> "MLPClassifierNP":
        X = np.asarray(X, dtype=np.float64)
        X_val = np.asarray(X_val, dtype=np.float64)
        y = np.asarray(y).astype(int)
        y_val = np.asarray(y_val).astype(int)
        sample_weight = self._sample_weights(y)
        best_val = np.inf
        best_state = None
        epochs_without_improvement = 0
        self.history_ = {"train_loss": [], "val_loss": []}
        for epoch in range(1, self.max_epochs + 1):
            order = self.rng.permutation(len(X))
            X_shuffled, y_shuffled = X[order], y[order]
            w_shuffled = sample_weight[order]
            for start in range(0, len(X), self.batch_size):
                end = start + self.batch_size
                _, grads = self._loss_and_grads(
                    X_shuffled[start:end], y_shuffled[start:end],
                    w_shuffled[start:end])
                self._apply_grads(grads)
            train_proba, _ = self._forward(X, training=False)
            val_proba, _ = self._forward(X_val, training=False)
            train_loss = self._loss(train_proba, y)
            val_loss = self._loss(val_proba, y_val)
            self.history_["train_loss"].append(train_loss)
            self.history_["val_loss"].append(val_loss)
            if val_loss < best_val - 1e-6:
                best_val = val_loss
                self.best_epoch_ = epoch
                best_state = copy.deepcopy(self.layers)
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.patience:
                    break
        if best_state is not None:
            self.layers = best_state
        return self

    # ------------------------------------------------------------------
    # Simpan / muat model
    # ------------------------------------------------------------------
    def config_dict(self) -> dict:
        return {
            "model_type": "mlp",
            "input_dim": self.input_dim,
            "hidden_layers": list(self.hidden_layers),
            "output_dim": self.output_dim,
            "activation": self.activation,
            "dropout_rates": list(self.dropout_rates),
            "use_batchnorm": self.use_batchnorm,
            "optimizer": self.optimizer,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "label_smoothing": self.label_smoothing,
            "best_epoch": self.best_epoch_,
        }

    def save(self, path: str | Path) -> None:
        arrays = {"config_json": np.array(json.dumps(self.config_dict()))}
        for li, layer in enumerate(self.layers):
            for key, value in layer.items():
                arrays[f"layer{li}_{key}"] = value
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "MLPClassifierNP":
        data = np.load(path, allow_pickle=False)
        config = json.loads(str(data["config_json"]))
        model = cls(
            input_dim=config["input_dim"],
            hidden_layers=tuple(config["hidden_layers"]),
            output_dim=config["output_dim"],
            activation=config["activation"],
            dropout_rates=tuple(config["dropout_rates"]),
            use_batchnorm=config["use_batchnorm"],
            optimizer=config["optimizer"],
            learning_rate=config["learning_rate"],
            weight_decay=config["weight_decay"],
            batch_size=config["batch_size"],
            label_smoothing=config["label_smoothing"],
        )
        model.best_epoch_ = config.get("best_epoch", 0)
        for li, layer in enumerate(model.layers):
            for key in list(layer.keys()):
                layer[key] = data[f"layer{li}_{key}"].astype(np.float64)
        return model
