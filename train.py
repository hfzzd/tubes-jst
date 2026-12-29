"""Eksperimen dan training final Tugas Besar JST.

Alur yang dipakai (sama untuk kedua dataset):

1. Data dibagi stratified 80% training / 20% test. Data test dikunci
   dan hanya dipakai sekali di akhir untuk model final.
2. Pada data training dilakukan eksperimen bertahap dengan stratified
   5-fold cross-validation untuk mencari konfigurasi terbaik:
   ukuran hidden layer, fungsi aktivasi, optimizer, regularisasi
   (Dropout/BatchNorm), dan label smoothing pada loss.
   Di dalam setiap fold, 15% data fold-training dipakai sebagai
   validation untuk early stopping, dan statistik preprocessing
   hanya di-fit dari data inner-training tersebut.
3. Konfigurasi dengan F1-score cross-validation tertinggi dilatih
   ulang sebagai model final, lalu dievaluasi satu kali pada data test.
4. Model final, preprocessor, tabel eksperimen, grafik, dan ringkasan
   metrik disimpan ke folder models/ dan results/.

Jalankan:  python train.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             log_loss, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.data import (BODY_NUMERIC, FITNESS_NUMERIC, fit_preprocessor,
                      load_body, load_fitness, save_preprocessor, transform)
from src.mlp import MLPClassifierNP
from src.wide_deep import (CONFIGS as WIDE_DEEP_CONFIGS, EPOCHS as WIDE_DEEP_EPOCHS,
                           PATIENCE as WIDE_DEEP_PATIENCE,
                           WideDeepClassifierNP)

ROOT = Path(__file__).resolve().parent
SEED = 42

DATASETS = {
    "fitness": {
        "label": "Fitness Classification (Synthetic)",
        "path": ROOT / "data" / "fitness_dataset.csv",
        "loader": load_fitness,
        "numeric": FITNESS_NUMERIC,
        "output_dim": 1,
        "class_names": ["Tidak fit (0)", "Fit (1)"],
        "batch_size": 32,
        "max_epochs": 100,
        "patience": 10,
    },
    "body": {
        "label": "Body Performance",
        "path": ROOT / "data" / "bodyPerformance.csv",
        "loader": load_body,
        "numeric": BODY_NUMERIC,
        "output_dim": 4,
        "class_names": ["A", "B", "C", "D"],
        "batch_size": 64,
        "max_epochs": 80,
        "patience": 8,
    },
}

BASE_CONFIG = {
    "hidden_layers": (64, 32),
    "activation": "relu",
    "optimizer": "adamw",
    "use_batchnorm": True,
    "dropout": True,
    "label_smoothing": 0.0,
    "architecture": "mlp",
}


def experiment_configs() -> list[dict]:
    """Daftar konfigurasi eksperimen MLP (tanpa Wide & Deep)."""
    configs = []

    def add(stage: str, name: str, **overrides):
        cfg = dict(BASE_CONFIG)
        cfg.update(overrides)
        cfg["stage"] = stage
        cfg["name"] = name
        configs.append(cfg)

    add("Arsitektur", "Perceptron linear (tanpa hidden layer)", hidden_layers=())
    add("Arsitektur", "MLP 16", hidden_layers=(16,))
    add("Arsitektur", "MLP 32-16", hidden_layers=(32, 16))
    add("Arsitektur", "MLP 64-32 (utama)", hidden_layers=(64, 32))
    add("Arsitektur", "MLP 128-64", hidden_layers=(128, 64))
    add("Aktivasi", "MLP 64-32 tanh", activation="tanh")
    add("Aktivasi", "MLP 64-32 sigmoid", activation="sigmoid")
    add("Optimizer", "MLP 64-32 Adam", optimizer="adam")
    add("Optimizer", "MLP 64-32 SGD momentum", optimizer="sgd")
    add("Regularisasi", "MLP 64-32 tanpa Dropout", dropout=False)
    add("Regularisasi", "MLP 64-32 tanpa BatchNorm", use_batchnorm=False)
    add("Regularisasi", "MLP 64-32 tanpa Dropout & BatchNorm",
        dropout=False, use_batchnorm=False)
    add("Loss", "MLP 64-32 label smoothing 0,05", label_smoothing=0.05)
    return configs


def wide_deep_experiment_configs() -> list[dict]:
    """Konfigurasi eksperimen khusus arsitektur Wide & Deep."""
    return [
        {
            **BASE_CONFIG,
            "architecture": "wide_deep",
            "hidden_layers": tuple(params["units"]),
            "activation": params["activation"],
            "optimizer": params["optimizer"],
            "learning_rate": params["lr"],
            "dropout_rates": tuple(params["dropout"] for _ in params["units"]),
            "batch_size": params["batch"],
            "max_epochs": WIDE_DEEP_EPOCHS,
            "patience": WIDE_DEEP_PATIENCE,
            "stage": "Konfigurasi",
            "name": name,
        }
        for name, params in WIDE_DEEP_CONFIGS.items()
    ]


def build_model(cfg: dict, spec: dict, input_dim: int, seed: int):
    hidden = tuple(cfg["hidden_layers"])
    if "dropout_rates" in cfg:
        dropout_rates = tuple(cfg["dropout_rates"])
    elif cfg["dropout"]:
        default = [0.30, 0.20, 0.10, 0.10]
        dropout_rates = tuple(default[: len(hidden)])
    else:
        dropout_rates = tuple(0.0 for _ in hidden)
    model_args = dict(
        input_dim=input_dim,
        hidden_layers=hidden,
        output_dim=spec["output_dim"],
        activation=cfg["activation"],
        dropout_rates=dropout_rates,
        use_batchnorm=cfg["use_batchnorm"],
        optimizer=cfg["optimizer"],
        batch_size=cfg.get("batch_size", spec["batch_size"]),
        max_epochs=cfg.get("max_epochs", spec["max_epochs"]),
        patience=cfg.get("patience", spec["patience"]),
        label_smoothing=cfg["label_smoothing"],
        class_weight="balanced",
        seed=seed,
    )
    if cfg.get("architecture") == "wide_deep":
        model_args["learning_rate"] = cfg["learning_rate"]
        return WideDeepClassifierNP(**model_args)
    return MLPClassifierNP(**model_args)


def compute_metrics(y_true: np.ndarray, proba: np.ndarray,
                    output_dim: int) -> dict:
    y_pred = np.argmax(proba, axis=1)
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro",
                                           zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro",
                                     zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "log_loss": log_loss(y_true, proba, labels=list(range(proba.shape[1]))),
    }
    if output_dim == 1:
        metrics["f1_positive"] = f1_score(y_true, y_pred, zero_division=0)
        metrics["roc_auc"] = roc_auc_score(y_true, proba[:, 1])
        metrics["selection_f1"] = metrics["f1_positive"]
    else:
        metrics["f1_positive"] = metrics["f1_macro"]
        metrics["roc_auc"] = roc_auc_score(y_true, proba, multi_class="ovr",
                                           average="macro")
        metrics["selection_f1"] = metrics["f1_macro"]
    return metrics


def run_cv_experiments(key: str, spec: dict, X: pd.DataFrame,
                       y: np.ndarray, train_idx: np.ndarray,
                       configs: list[dict] | None = None,
                       family: str = "mlp") -> pd.DataFrame:
    configs = configs if configs is not None else experiment_configs()
    X_train_full = X.iloc[train_idx]
    y_train_full = y[train_idx]
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    # Checkpoint per konfigurasi: bila proses terputus, konfigurasi yang
    # sudah selesai tidak diulang. Hapus berkas checkpoint untuk
    # menjalankan ulang eksperimen dari awal.
    checkpoint_path = ROOT / "results" / f"checkpoint_{family}_{key}.csv"
    rows = []
    done_configs = set()
    if checkpoint_path.exists():
        checkpoint = pd.read_csv(checkpoint_path)
        rows = checkpoint.to_dict("records")
        done_configs = set(checkpoint["config"])
        if done_configs:
            print(f"[{key}] Melanjutkan dari checkpoint: "
                  f"{len(done_configs)} konfigurasi sudah selesai.",
                  flush=True)
    for cfg in configs:
        if cfg["name"] in done_configs:
            continue
        fold_metrics = []
        fold_times = []
        fold_epochs = []
        params_total = params_trainable = 0
        for fold, (fold_train_pos, fold_val_pos) in enumerate(
                splitter.split(X_train_full, y_train_full)):
            X_fold = X_train_full.iloc[fold_train_pos]
            y_fold = y_train_full[fold_train_pos]
            X_outer = X_train_full.iloc[fold_val_pos]
            y_outer = y_train_full[fold_val_pos]
            inner_idx, val_idx = train_test_split(
                np.arange(len(X_fold)), test_size=0.15, stratify=y_fold,
                random_state=100 + fold)
            preprocessor = fit_preprocessor(X_fold.iloc[inner_idx],
                                            spec["numeric"])
            X_inner = transform(X_fold.iloc[inner_idx], preprocessor)
            X_val = transform(X_fold.iloc[val_idx], preprocessor)
            X_outer_t = transform(X_outer, preprocessor)
            model = build_model(cfg, spec, X.shape[1], seed=SEED + fold)
            params_total, params_trainable = model.count_params()
            start = time.perf_counter()
            model.fit(X_inner, y_fold[inner_idx], X_val, y_fold[val_idx])
            fold_times.append(time.perf_counter() - start)
            fold_epochs.append(model.best_epoch_)
            proba = model.predict_proba(X_outer_t)
            fold_metrics.append(compute_metrics(y_outer, proba,
                                                spec["output_dim"]))
        row = {"dataset": key, "stage": cfg["stage"], "config": cfg["name"],
               "hidden_layers": "-".join(map(str, cfg["hidden_layers"])) or "0",
               "activation": cfg["activation"], "optimizer": cfg["optimizer"],
               "batchnorm": cfg["use_batchnorm"],
               "dropout": (cfg["dropout_rates"][0]
                           if "dropout_rates" in cfg and cfg["dropout_rates"]
                           else cfg["dropout"]),
               "learning_rate": cfg.get("learning_rate", np.nan),
               "batch_size": cfg.get("batch_size", spec["batch_size"]),
               "max_epochs": cfg.get("max_epochs", spec["max_epochs"]),
               "patience": cfg.get("patience", spec["patience"]),
               "label_smoothing": cfg["label_smoothing"],
               "params_total": params_total,
               "params_trainable": params_trainable,
               "train_time_s_mean": float(np.mean(fold_times)),
               "best_epoch_mean": float(np.mean(fold_epochs))}
        for metric in fold_metrics[0]:
            values = [m[metric] for m in fold_metrics]
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values))
        rows.append(row)
        pd.DataFrame(rows).to_csv(checkpoint_path, index=False)
        print(f"[{key}] {cfg['name']}: F1={row['selection_f1_mean']:.4f} "
              f"+/- {row['selection_f1_std']:.4f}, "
              f"acc={row['accuracy_mean']:.4f}, "
              f"waktu={row['train_time_s_mean']:.2f}s", flush=True)
    order = {cfg["name"]: i for i, cfg in enumerate(configs)}
    result = pd.DataFrame(rows)
    result["_order"] = result["config"].map(order)
    return result.sort_values("_order").drop(columns="_order") \
        .reset_index(drop=True)


def train_final(key: str, spec: dict, X: pd.DataFrame, y: np.ndarray,
                train_idx: np.ndarray, test_idx: np.ndarray,
                best_cfg: dict, family: str = "mlp") -> dict:
    X_train, y_train = X.iloc[train_idx], y[train_idx]
    X_test, y_test = X.iloc[test_idx], y[test_idx]
    inner_idx, val_idx = train_test_split(
        np.arange(len(X_train)), test_size=0.15, stratify=y_train,
        random_state=SEED)
    preprocessor = fit_preprocessor(X_train.iloc[inner_idx], spec["numeric"])
    X_inner = transform(X_train.iloc[inner_idx], preprocessor)
    X_val = transform(X_train.iloc[val_idx], preprocessor)
    X_test_t = transform(X_test, preprocessor)
    model = build_model(best_cfg, spec, X.shape[1], seed=SEED)
    start = time.perf_counter()
    model.fit(X_inner, y_train[inner_idx], X_val, y_train[val_idx])
    train_time = time.perf_counter() - start
    # Waktu inferensi: rata-rata dari 20 kali prediksi data test.
    start = time.perf_counter()
    for _ in range(20):
        proba = model.predict_proba(X_test_t)
    inference_ms_per_1000 = (time.perf_counter() - start) / 20 / len(X_test) * 1000 * 1000
    metrics = compute_metrics(y_test, proba, spec["output_dim"])
    y_pred = np.argmax(proba, axis=1)
    cm = confusion_matrix(y_test, y_pred,
                          labels=list(range(len(spec["class_names"]))))
    params_total, params_trainable = model.count_params()
    (ROOT / "models").mkdir(exist_ok=True)
    model_filename = f"{key}_mlp.npz" if family == "mlp" else f"{key}_wide_deep.npz"
    model.save(ROOT / "models" / model_filename)
    save_preprocessor(preprocessor, ROOT / "models" / f"{key}_preprocessor.json")
    result = {
        "dataset": key,
        "label": spec["label"],
        "n_total": int(len(X)),
        "n_train": int(len(X_train)),
        "n_inner_train": int(len(inner_idx)),
        "n_validation": int(len(val_idx)),
        "n_test": int(len(X_test)),
        "input_dim": int(X.shape[1]),
        "features": list(X.columns),
        "class_names": spec["class_names"],
        "class_distribution": {spec["class_names"][i]: int((y == i).sum())
                               for i in range(len(spec["class_names"]))},
        "best_config": {k: (list(v) if isinstance(v, tuple) else v)
                        for k, v in best_cfg.items()},
        "params_total": params_total,
        "params_trainable": params_trainable,
        "best_epoch": int(model.best_epoch_),
        "epochs_run": int(len(model.history_["train_loss"])),
        "train_time_s": float(train_time),
        "inference_ms_per_1000": float(inference_ms_per_1000),
        "test_metrics": {k: float(v) for k, v in metrics.items()},
        "confusion_matrix": cm.tolist(),
        "history": model.history_,
    }
    print(f"[{key}] FINAL {best_cfg['name']}: test acc="
          f"{metrics['accuracy']:.4f} F1={metrics['selection_f1']:.4f} "
          f"AUC={metrics['roc_auc']:.4f}", flush=True)
    return result


def save_charts(summary: dict, experiments: dict[str, pd.DataFrame]) -> None:
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "font.size": 9})
    for key, result in summary.items():
        if key not in ("fitness", "body"):
            continue
        short = {"fitness": "Fitness", "body": "Body Performance"}[key]
        # Kurva loss training/validation model final.
        history = result["history"]
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        ax.plot(history["train_loss"], label="Training loss")
        ax.plot(history["val_loss"], label="Validation loss")
        ax.axvline(result["best_epoch"] - 1, color="gray", linestyle="--",
                   label=f"Epoch terbaik ({result['best_epoch']})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(f"Kurva loss - {short}")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(results_dir / f"training_curve_{key}.png")
        plt.close(fig)
        # Confusion matrix data test.
        cm = np.array(result["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(4.6, 4.0))
        image = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(result["class_names"])),
                      result["class_names"], rotation=20, ha="left")
        ax.set_yticks(range(len(result["class_names"])),
                      result["class_names"])
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        ax.set_title(f"Confusion matrix test - {short}")
        threshold = cm.max() / 2 if cm.max() else 0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > threshold else "black")
        fig.colorbar(image, ax=ax, shrink=0.85)
        fig.tight_layout()
        fig.savefig(results_dir / f"confusion_matrix_{key}.png")
        plt.close(fig)
        # Perbandingan F1 cross-validation antar konfigurasi.
        df = experiments[key].sort_values("selection_f1_mean")
        fig, ax = plt.subplots(figsize=(7.0, 4.6))
        ax.barh(df["config"], df["selection_f1_mean"],
                xerr=df["selection_f1_std"], color="#3b6ea5",
                error_kw={"capsize": 3, "elinewidth": 0.8})
        ax.set_xlabel("F1-score cross-validation (rata-rata +/- std)")
        ax.set_title(f"Perbandingan konfigurasi - {short}")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(results_dir / f"experiment_f1_{key}.png")
        plt.close(fig)
    wd_experiments = experiments.get("wide_deep", {})
    for key, result in summary.get("wide_deep", {}).items():
        short = {"fitness": "Fitness", "body": "Body Performance"}[key]
        history = result["history"]
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        ax.plot(history["train_loss"], label="Training loss")
        ax.plot(history["val_loss"], label="Validation loss")
        ax.axvline(result["best_epoch"] - 1, color="gray", linestyle="--",
                   label=f"Epoch terbaik ({result['best_epoch']})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(f"Kurva loss Wide & Deep - {short}")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(results_dir / f"training_curve_wide_deep_{key}.png")
        plt.close(fig)

        cm = np.array(result["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(4.6, 4.0))
        image = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(result["class_names"])),
                      result["class_names"], rotation=20, ha="left")
        ax.set_yticks(range(len(result["class_names"])),
                      result["class_names"])
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        ax.set_title(f"Confusion matrix Wide & Deep - {short}")
        threshold = cm.max() / 2 if cm.max() else 0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > threshold else "black")
        fig.colorbar(image, ax=ax, shrink=0.85)
        fig.tight_layout()
        fig.savefig(results_dir / f"confusion_matrix_wide_deep_{key}.png")
        plt.close(fig)

        df = wd_experiments[key].sort_values("selection_f1_mean")
        fig, ax = plt.subplots(figsize=(7.0, 4.6))
        ax.barh(df["config"], df["selection_f1_mean"],
                xerr=df["selection_f1_std"], color="#3b6ea5",
                error_kw={"capsize": 3, "elinewidth": 0.8})
        ax.set_xlabel("F1-score cross-validation Wide & Deep")
        ax.set_title(f"Perbandingan konfigurasi Wide & Deep - {short}")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(results_dir / f"experiment_f1_wide_deep_{key}.png")
        plt.close(fig)


def main() -> None:
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    summary = {}
    experiments = {}
    summary["wide_deep"] = {}
    experiments["wide_deep"] = {}
    mlp_configs = experiment_configs()
    wd_configs = wide_deep_experiment_configs()
    mlp_by_name = {c["name"]: c for c in mlp_configs}
    wd_by_name = {c["name"]: c for c in wd_configs}
    for key, spec in DATASETS.items():
        X, y = spec["loader"](spec["path"])
        train_idx, test_idx = train_test_split(
            np.arange(len(X)), test_size=0.20, stratify=y,
            random_state=SEED)
        print(f"\n=== {spec['label']}: {len(X)} data, {X.shape[1]} fitur, "
              f"train={len(train_idx)}, test={len(test_idx)} ===", flush=True)
        df = run_cv_experiments(key, spec, X, y, train_idx,
                                configs=mlp_configs, family="mlp")
        df.to_csv(ROOT / "results" / f"experiments_{key}.csv", index=False)
        experiments[key] = df
        best_row = df.sort_values(
            ["selection_f1_mean", "roc_auc_mean", "params_total"],
            ascending=[False, False, True]).iloc[0]
        best_cfg = mlp_by_name[best_row["config"]]
        print(f"[{key}] MLP terbaik CV: {best_row['config']} "
              f"(F1={best_row['selection_f1_mean']:.4f})", flush=True)
        summary[key] = train_final(key, spec, X, y, train_idx, test_idx,
                                   best_cfg)
        summary[key]["best_cv"] = {
            "config": str(best_row["config"]),
            "f1_mean": float(best_row["selection_f1_mean"]),
            "f1_std": float(best_row["selection_f1_std"]),
            "accuracy_mean": float(best_row["accuracy_mean"]),
            "roc_auc_mean": float(best_row["roc_auc_mean"]),
        }
        main_row = df[df["config"] == "MLP 64-32 (utama)"].iloc[0]
        summary[key]["main_config_cv"] = {
            "config": "MLP 64-32 (utama)",
            "f1_mean": float(main_row["selection_f1_mean"]),
            "f1_std": float(main_row["selection_f1_std"]),
            "accuracy_mean": float(main_row["accuracy_mean"]),
            "roc_auc_mean": float(main_row["roc_auc_mean"]),
            "params_total": int(main_row["params_total"]),
            "train_time_s_mean": float(main_row["train_time_s_mean"]),
        }

        wd_df = run_cv_experiments(key, spec, X, y, train_idx,
                                   configs=wd_configs,
                                   family="wide_deep_v2")
        wd_df.to_csv(ROOT / "results" / f"experiments_wide_deep_{key}.csv",
                     index=False)
        experiments["wide_deep"][key] = wd_df
        wd_best_row = wd_df.sort_values(
            ["selection_f1_mean", "roc_auc_mean", "params_total"],
            ascending=[False, False, True]).iloc[0]
        wd_best_cfg = wd_by_name[wd_best_row["config"]]
        print(f"[{key}] Wide & Deep terbaik CV: "
              f"{wd_best_row['config']} "
              f"(F1={wd_best_row['selection_f1_mean']:.4f})", flush=True)
        summary["wide_deep"][key] = train_final(
            key, spec, X, y, train_idx, test_idx, wd_best_cfg,
            family="wide_deep")
        summary["wide_deep"][key]["best_cv"] = {
            "config": str(wd_best_row["config"]),
            "f1_mean": float(wd_best_row["selection_f1_mean"]),
            "f1_std": float(wd_best_row["selection_f1_std"]),
            "accuracy_mean": float(wd_best_row["accuracy_mean"]),
            "roc_auc_mean": float(wd_best_row["roc_auc_mean"]),
        }
    save_charts(summary, experiments)
    (ROOT / "results" / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSelesai. Hasil di results/, model di models/.")


if __name__ == "__main__":
    main()
