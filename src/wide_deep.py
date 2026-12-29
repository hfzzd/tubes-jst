"""Wide & Deep classifier yang diimplementasikan dengan NumPy.

Wide:  kombinasi linear langsung dari fitur input.
Deep:  hidden layer MLP terregularisasi.
Output: wide_logits + deep_logits, lalu sigmoid/softmax.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np


BASE = dict(units=(128, 64), activation="relu", optimizer="Adam", lr=0.003,
            dropout=0.0, batch=128)
CHANGES = {
    "K1 Baseline": {},
    "K2 Neuron lebih besar": dict(units=(256, 128)),
    "K3 Deep": dict(units=(128, 64, 32)),
    "K4 Aktivasi tanh": dict(activation="tanh"),
    "K5 Aktivasi swish": dict(activation="swish"),
    "K6 Optimizer SGD": dict(optimizer="SGD", lr=0.05),
    "K7 Optimizer RMSprop": dict(optimizer="RMSprop"),
    "K8 Dropout 0.2": dict(dropout=0.2),
    "K9 Batch size 32": dict(batch=32),
}
CONFIGS = {name: {**BASE, **change} for name, change in CHANGES.items()}
EPOCHS, PATIENCE = 100, 15


def _relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)


class WideDeepClassifierNP:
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
        self.dropout_rates = tuple(dropout_rates or (0.30, 0.20, 0.10, 0.10))[:len(self.hidden_layers)]
        self.use_batchnorm = use_batchnorm
        self.optimizer = optimizer
        self.learning_rate = learning_rate if learning_rate is not None else (0.01 if optimizer.lower() == "sgd" else 0.001)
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

    def _activation(self, z: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return _relu(z)
        if self.activation == "tanh":
            return np.tanh(z)
        if self.activation == "swish":
            return z / (1.0 + np.exp(-np.clip(z, -30, 30)))
        if self.activation == "sigmoid":
            return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        raise ValueError(f"Aktivasi tidak dikenal: {self.activation}")

    def _activation_grad(self, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return (z > 0).astype(np.float64)
        if self.activation == "tanh":
            return 1.0 - a**2
        if self.activation == "swish":
            sigmoid = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
            return sigmoid + z * sigmoid * (1.0 - sigmoid)
        if self.activation == "sigmoid":
            return a * (1.0 - a)
        raise ValueError(f"Aktivasi tidak dikenal: {self.activation}")

    def _init_params(self) -> None:
        scale = np.sqrt(1.0 / self.input_dim)
        self.W_wide = self.rng.normal(0.0, scale, size=(self.input_dim, self.output_dim))
        self.b_wide = np.zeros(self.output_dim)

        dims = [self.input_dim, *self.hidden_layers]
        self.layers: list[dict] = []
        for i, (fan_in, fan_out) in enumerate(zip(dims[:-1], dims[1:])):
            deep_scale = np.sqrt(2.0 / fan_in) if self.activation == "relu" else np.sqrt(2.0 / (fan_in + fan_out))
            layer = {
                "W": self.rng.normal(0.0, deep_scale, size=(fan_in, fan_out)),
                "b": np.zeros(fan_out),
            }
            if self.use_batchnorm:
                layer.update({"gamma": np.ones(fan_out), "beta": np.zeros(fan_out),
                              "running_mean": np.zeros(fan_out), "running_var": np.ones(fan_out)})
            self.layers.append(layer)
        if self.hidden_layers:
            fan_in = self.hidden_layers[-1]
            scale_out = np.sqrt(2.0 / (fan_in + self.output_dim))
        else:
            fan_in = self.input_dim
            scale_out = np.sqrt(1.0 / fan_in)
        self.W_deep = self.rng.normal(0.0, scale_out, size=(fan_in, self.output_dim))
        self.b_deep = np.zeros(self.output_dim)
        self._reset_optimizer_state()

    def _param_items(self):
        yield ("wide", "W"), self.W_wide
        yield ("wide", "b"), self.b_wide
        yield ("deep_output", "W"), self.W_deep
        yield ("deep_output", "b"), self.b_deep
        for li, layer in enumerate(self.layers):
            for key in ("W", "b", "gamma", "beta"):
                if key in layer:
                    yield (li, key), layer[key]

    def _reset_optimizer_state(self) -> None:
        self._opt_t = 0
        self._opt_m = {k: np.zeros_like(v) for k, v in self._param_items()}
        self._opt_v = {k: np.zeros_like(v) for k, v in self._param_items()}
        self._opt_rms = {k: np.zeros_like(v) for k, v in self._param_items()}
        self._opt_velocity = {k: np.zeros_like(v) for k, v in self._param_items()}

    def count_params(self) -> tuple[int, int]:
        total = int(self.W_wide.size + self.b_wide.size + self.W_deep.size + self.b_deep.size)
        trainable = total
        for layer in self.layers:
            total += layer["W"].size + layer["b"].size
            trainable += layer["W"].size + layer["b"].size
            if "gamma" in layer:
                total += 2 * layer["gamma"].size + 2 * layer["running_mean"].size
                trainable += 2 * layer["gamma"].size
        return total, trainable

    def _forward(self, X: np.ndarray, training: bool):
        wide_logits = X @ self.W_wide + self.b_wide
        a = X
        caches = []
        for li, layer in enumerate(self.layers):
            z = a @ layer["W"] + layer["b"]
            cache = {"a_prev": a, "z": z}
            if self.use_batchnorm:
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
                z_act = layer["gamma"] * z_hat + layer["beta"]
                cache.update({"mu": mu, "var": var, "std_inv": std_inv, "z_hat": z_hat})
            else:
                z_act = z
            z_act_raw = z_act
            a = self._activation(z_act_raw)
            cache.update({"z_act": z_act_raw, "a_act": a})
            rate = self.dropout_rates[li] if li < len(self.dropout_rates) else 0.0
            if training and rate > 0.0:
                keep = 1.0 - rate
                mask = (self.rng.random(a.shape) < keep).astype(np.float64) / keep
                a = a * mask
                cache["dropout_mask"] = mask
            cache["a_out"] = a
            caches.append(cache)
        deep_logits = (a @ self.W_deep + self.b_deep) if self.hidden_layers else (a @ self.W_deep + self.b_deep)
        logits = wide_logits + deep_logits
        if self.output_dim == 1:
            proba = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
        else:
            shifted = logits - logits.max(axis=1, keepdims=True)
            exp = np.exp(shifted)
            proba = exp / exp.sum(axis=1, keepdims=True)
        return proba, caches, wide_logits, deep_logits

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        proba, _, _, _ = self._forward(np.asarray(X, dtype=np.float64), training=False)
        if self.output_dim == 1:
            p = proba.ravel()
            return np.column_stack([1.0 - p, p])
        return proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def _targets(self, y: np.ndarray) -> np.ndarray:
        y = y.astype(int)
        if self.output_dim == 1:
            t = y.reshape(-1, 1).astype(np.float64)
            if self.label_smoothing:
                t = t * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
            return t
        t = np.zeros((len(y), self.output_dim))
        t[np.arange(len(y)), y] = 1.0
        if self.label_smoothing:
            t = t * (1.0 - self.label_smoothing) + self.label_smoothing / self.output_dim
        return t

    def _sample_weights(self, y: np.ndarray) -> np.ndarray:
        if self.class_weight != "balanced":
            return np.ones(len(y), dtype=np.float64)
        classes, counts = np.unique(y, return_counts=True)
        weight_map = {c: len(y) / (len(classes) * n) for c, n in zip(classes, counts)}
        return np.array([weight_map[v] for v in y], dtype=np.float64)

    def _loss(self, proba: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
        eps = 1e-12
        t = self._targets(y)
        if self.output_dim == 1:
            p = np.clip(proba, eps, 1.0 - eps)
            per_sample = -(t * np.log(p) + (1.0 - t) * np.log(1.0 - p)).ravel()
        else:
            per_sample = -(t * np.log(np.clip(proba, eps, 1.0))).sum(axis=1)
        return float(per_sample.mean() if sample_weight is None else np.average(per_sample, weights=sample_weight))

    def _loss_and_grads(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray):
        proba, caches, _, _ = self._forward(X, training=True)
        loss = self._loss(proba, y, sample_weight)
        t = self._targets(y)
        w = (sample_weight / sample_weight.sum()).reshape(-1, 1)
        dz = (proba - t) * w
        grads: dict = {}

        deep_a = X if not self.hidden_layers else caches[-1]["a_out"]
        grads[("deep_output", "W")] = deep_a.T @ dz
        grads[("deep_output", "b")] = dz.sum(axis=0)

        if self.hidden_layers:
            dz = dz @ self.W_deep.T
            for li in reversed(range(len(self.layers))):
                layer = self.layers[li]
                cache = caches[li]
                if "dropout_mask" in cache:
                    dz = dz * cache["dropout_mask"]
                dz = dz * self._activation_grad(cache["z_act"], cache["a_act"])
                if self.use_batchnorm:
                    z = cache["z"]
                    mu, var = cache["mu"], cache["var"]
                    std_inv, z_hat = cache["std_inv"], cache["z_hat"]
                    n = z.shape[0]
                    grads[(li, "gamma")] = (dz * z_hat).sum(axis=0)
                    grads[(li, "beta")] = dz.sum(axis=0)
                    dz_hat = dz * layer["gamma"]
                    dvar = (dz_hat * (z - mu) * -0.5 * std_inv**3).sum(axis=0)
                    dmu = (dz_hat * -std_inv).sum(axis=0) + dvar * (-2.0 * (z - mu)).mean(axis=0)
                    dz = dz_hat * std_inv + dvar * 2.0 * (z - mu) / n + dmu / n
                grads[(li, "W")] = cache["a_prev"].T @ dz
                grads[(li, "b")] = dz.sum(axis=0)
                if li > 0:
                    dz = dz @ layer["W"].T
                else:
                    dz = dz @ layer["W"].T
        grads[("wide", "W")] = X.T @ ((proba - t) * w)
        grads[("wide", "b")] = ((proba - t) * w).sum(axis=0)
        return loss, grads

    def _apply_grads(self, grads: dict) -> None:
        self._opt_t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        optimizer = self.optimizer.lower()
        for key, param in self._param_items():
            grad = grads[key].copy()
            is_weight = key[1] == "W"
            if optimizer == "adamw":
                if is_weight:
                    param -= self.learning_rate * self.weight_decay * param
                m, v = self._opt_m[key], self._opt_v[key]
                m[:] = beta1 * m + (1 - beta1) * grad
                v[:] = beta2 * v + (1 - beta2) * grad**2
                m_hat = m / (1 - beta1**self._opt_t)
                v_hat = v / (1 - beta2**self._opt_t)
                param -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)
            elif optimizer == "adam":
                if is_weight:
                    grad += self.weight_decay * param
                m, v = self._opt_m[key], self._opt_v[key]
                m[:] = beta1 * m + (1 - beta1) * grad
                v[:] = beta2 * v + (1 - beta2) * grad**2
                m_hat = m / (1 - beta1**self._opt_t)
                v_hat = v / (1 - beta2**self._opt_t)
                param -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)
            elif optimizer == "rmsprop":
                if is_weight:
                    grad += self.weight_decay * param
                rms = self._opt_rms[key]
                rms[:] = 0.9 * rms + 0.1 * grad**2
                param -= self.learning_rate * grad / (np.sqrt(rms) + eps)
            elif optimizer == "sgd":
                if is_weight:
                    grad += self.weight_decay * param
                velocity = self._opt_velocity[key]
                velocity[:] = 0.9 * velocity - self.learning_rate * grad
                param += velocity
            else:
                raise ValueError(f"Optimizer tidak dikenal: {self.optimizer}")

    def fit(self, X: np.ndarray, y: np.ndarray,
            X_val: np.ndarray, y_val: np.ndarray) -> "WideDeepClassifierNP":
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
                    X_shuffled[start:end], y_shuffled[start:end], w_shuffled[start:end])
                self._apply_grads(grads)
            train_proba, _, _, _ = self._forward(X, training=False)
            val_proba, _, _, _ = self._forward(X_val, training=False)
            train_loss = self._loss(train_proba, y)
            val_loss = self._loss(val_proba, y_val)
            self.history_["train_loss"].append(train_loss)
            self.history_["val_loss"].append(val_loss)
            if val_loss < best_val - 1e-6:
                best_val = val_loss
                self.best_epoch_ = epoch
                best_state = {
                    "W_wide": self.W_wide.copy(), "b_wide": self.b_wide.copy(),
                    "W_deep": self.W_deep.copy(), "b_deep": self.b_deep.copy(),
                    "layers": copy.deepcopy(self.layers),
                }
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.patience:
                    break
        if best_state is not None:
            self.W_wide = best_state["W_wide"]
            self.b_wide = best_state["b_wide"]
            self.W_deep = best_state["W_deep"]
            self.b_deep = best_state["b_deep"]
            self.layers = best_state["layers"]
        return self

    def config_dict(self) -> dict:
        return {
            "model_type": "wide_deep",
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
        arrays = {
            "config_json": np.array(json.dumps(self.config_dict())),
            "W_wide": self.W_wide,
            "b_wide": self.b_wide,
            "W_deep": self.W_deep,
            "b_deep": self.b_deep,
        }
        for li, layer in enumerate(self.layers):
            for key, value in layer.items():
                arrays[f"layer{li}_{key}"] = value
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "WideDeepClassifierNP":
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
        model.W_wide = data["W_wide"].astype(np.float64)
        model.b_wide = data["b_wide"].astype(np.float64)
        model.W_deep = data["W_deep"].astype(np.float64)
        model.b_deep = data["b_deep"].astype(np.float64)
        for li, layer in enumerate(model.layers):
            for key in list(layer.keys()):
                layer[key] = data[f"layer{li}_{key}"].astype(np.float64)
        return model
