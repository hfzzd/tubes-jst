"""GUI Streamlit Tugas Besar Jaringan Syaraf Tiruan (IFB-351).

Menampilkan prediksi model MLP final untuk kedua dataset kelompok,
arsitektur dan hasil eksperimen, serta ringkasan dataset.

Jalankan dari folder proyek:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.data import (body_frame, fitness_frame, load_preprocessor,
                      transform)
from src.mlp import MLPClassifierNP
from src.wide_deep import WideDeepClassifierNP

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Tugas Besar JST - MLP & Wide Deep",
                   page_icon="🧠", layout="wide")


@st.cache_resource
def load_model(key: str):
    path = ROOT / "models" / f"{key}_mlp.npz"
    data = np.load(path, allow_pickle=False)
    config = json.loads(str(data["config_json"]))
    if config.get("model_type") == "wide_deep":
        model = WideDeepClassifierNP.load(path)
    else:
        model = MLPClassifierNP.load(path)
    preprocessor = load_preprocessor(ROOT / "models" / f"{key}_preprocessor.json")
    return model, preprocessor


@st.cache_resource
def load_wide_deep_model(key: str):
    path = ROOT / "models" / f"{key}_wide_deep.npz"
    model = WideDeepClassifierNP.load(path)
    preprocessor = load_preprocessor(ROOT / "models" / f"{key}_preprocessor.json")
    return model, preprocessor


@st.cache_data
def load_summary() -> dict:
    path = ROOT / "results" / "summary.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def model_ready(key: str) -> bool:
    return (ROOT / "models" / f"{key}_mlp.npz").exists()


def wide_deep_model_ready(key: str) -> bool:
    return (ROOT / "models" / f"{key}_wide_deep.npz").exists()


def prediction_model_ready(key: str, architecture: str) -> bool:
    if architecture == "wide_deep":
        return wide_deep_model_ready(key)
    return model_ready(key)


def load_prediction_model(key: str, architecture: str):
    if architecture == "wide_deep":
        return load_wide_deep_model(key)
    return load_model(key)


def page_fitness(architecture: str = "mlp") -> None:
    model_name = "Wide & Deep" if architecture == "wide_deep" else "MLP"
    st.header("Prediksi Kebugaran (Fitness Classification)")
    st.write(
        f"Model {model_name} memprediksi apakah seseorang tergolong **fit** atau "
        "**tidak fit** berdasarkan data kesehatan dan gaya hidup. "
        "Dataset latihnya bersifat sintetis, jadi hasil ini untuk "
        "keperluan pembelajaran, bukan diagnosis medis.")
    if not prediction_model_ready("fitness", architecture):
        st.error(f"Model {model_name} belum dilatih. Jalankan `python train.py` terlebih dahulu.")
        return
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Umur (tahun)", 18, 90, 35)
        height = st.number_input("Tinggi badan (cm)", 130, 210, 170)
        weight = st.number_input("Berat badan (kg)", 30, 200, 70)
        heart_rate = st.number_input("Detak jantung istirahat (bpm)",
                                     40.0, 130.0, 70.0, step=1.0)
        blood_pressure = st.number_input("Tekanan darah sistolik (mmHg)",
                                         80.0, 200.0, 120.0, step=1.0)
    with col2:
        sleep = st.slider("Rata-rata jam tidur per hari", 0.0, 12.0, 7.5, 0.5)
        nutrition = st.slider("Kualitas nutrisi (skala 0-10)", 0.0, 10.0, 5.0, 0.5)
        activity = st.slider("Indeks aktivitas fisik (skala 1-5)", 1.0, 5.0, 3.0, 0.5)
        smokes = st.selectbox("Merokok?", ["Tidak", "Ya"])
        gender = st.selectbox("Jenis kelamin", ["F", "M"],
                              format_func=lambda v: "Perempuan (F)" if v == "F" else "Laki-laki (M)")
    bmi = weight / ((height / 100) ** 2)
    st.caption(f"BMI terhitung otomatis: **{bmi:.1f}**")
    if st.button("Prediksi kebugaran", type="primary"):
        raw = pd.DataFrame([{
            "age": age, "height_cm": height, "weight_kg": weight,
            "heart_rate": heart_rate, "blood_pressure": blood_pressure,
            "sleep_hours": sleep, "nutrition_quality": nutrition,
            "activity_index": activity,
            "smokes": "yes" if smokes == "Ya" else "no",
            "gender": gender,
        }])
        model, preprocessor = load_prediction_model("fitness", architecture)
        proba = model.predict_proba(transform(fitness_frame(raw), preprocessor))[0]
        p_fit = float(proba[1])
        label = "FIT" if p_fit >= 0.5 else "TIDAK FIT"
        st.subheader(f"Hasil prediksi: {label}")
        st.progress(p_fit, text=f"Probabilitas fit: {p_fit:.1%}")
        st.write(f"Probabilitas tidak fit: **{proba[0]:.1%}** | "
                 f"Probabilitas fit: **{p_fit:.1%}**")


def page_body(architecture: str = "mlp") -> None:
    model_name = "Wide & Deep" if architecture == "wide_deep" else "MLP"
    st.header("Prediksi Kelas Performa Tubuh (Body Performance)")
    st.write(
        f"Model {model_name} diadaptasi dengan output softmax 4 kelas, "
        "memprediksi kelas performa tubuh **A (terbaik) sampai D** "
        "berdasarkan pengukuran fisik dan hasil tes kebugaran.")
    if not prediction_model_ready("body", architecture):
        st.error(f"Model {model_name} belum dilatih. Jalankan `python train.py` terlebih dahulu.")
        return
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Umur (tahun)", 18, 80, 32, key="body_age")
        gender = st.selectbox("Jenis kelamin", ["F", "M"], key="body_gender",
                              format_func=lambda v: "Perempuan (F)" if v == "F" else "Laki-laki (M)")
        height = st.number_input("Tinggi badan (cm)", 130.0, 210.0, 169.0, key="body_height")
        weight = st.number_input("Berat badan (kg)", 30.0, 180.0, 67.0, key="body_weight")
        body_fat = st.number_input("Persentase lemak tubuh (%)", 3.0, 60.0, 23.0, key="body_fat")
        diastolic = st.number_input("Tekanan darah diastolik (mmHg)", 40.0, 140.0, 79.0, key="body_diastolic")
    with col2:
        systolic = st.number_input("Tekanan darah sistolik (mmHg)", 80.0, 220.0, 130.0, key="body_systolic")
        grip = st.number_input("Kekuatan genggaman (kg)", 0.0, 80.0, 38.0, key="body_grip")
        bend = st.number_input("Sit and bend forward (cm)", -30.0, 60.0, 16.0, key="body_bend")
        situps = st.number_input("Jumlah sit-up", 0, 100, 40, key="body_situps")
        jump = st.number_input("Broad jump (cm)", 0.0, 350.0, 193.0, key="body_jump")
    if st.button("Prediksi kelas performa", type="primary"):
        raw = pd.DataFrame([{
            "age": age, "gender": gender, "height_cm": height,
            "weight_kg": weight, "body fat_%": body_fat,
            "diastolic": diastolic, "systolic": systolic,
            "gripForce": grip, "sit and bend forward_cm": bend,
            "sit-ups counts": situps, "broad jump_cm": jump,
        }])
        model, preprocessor = load_prediction_model("body", architecture)
        proba = model.predict_proba(transform(body_frame(raw), preprocessor))[0]
        classes = ["A", "B", "C", "D"]
        best = classes[int(proba.argmax())]
        st.subheader(f"Hasil prediksi: kelas {best}")
        chart = pd.DataFrame({"Kelas": classes, "Probabilitas": proba})
        st.bar_chart(chart, x="Kelas", y="Probabilitas")
        st.dataframe(chart.assign(Probabilitas=(chart["Probabilitas"] * 100).round(1)
                                  .astype(str) + "%"),
                     hide_index=True)


def page_architecture() -> None:
    prediction_tab, experiments_tab = st.tabs(
        ["Prediksi", "Arsitektur & Hasil Eksperimen"])
    with prediction_tab:
        page_predictions("mlp")
    with experiments_tab:
        page_mlp_experiments()


def page_predictions(architecture: str) -> None:
    dataset = st.selectbox(
        "Dataset prediksi", ["Fitness", "Body Performance"],
        key=f"{architecture}_prediction_dataset")
    if dataset == "Fitness":
        page_fitness(architecture)
    else:
        page_body(architecture)


def page_mlp_experiments() -> None:
    st.header("Arsitektur MLP dan Hasil Eksperimen")
    summary = load_summary()
    st.markdown(
        """
        **Arsitektur utama yang diusulkan dan diuji** adalah Multilayer
        Perceptron (MLP) teregularisasi dua hidden layer:

        `Input -> Dense 64 -> BatchNorm -> ReLU -> Dropout 0,30
        -> Dense 32 -> BatchNorm -> ReLU -> Dropout 0,20 -> Output`

        Outputnya sigmoid 1 neuron dengan loss binary cross-entropy untuk
        dataset Fitness, dan softmax 4 neuron dengan loss categorical
        cross-entropy untuk dataset Body Performance. Optimizer utamanya
        AdamW. Konfigurasi final tiap dataset dipilih dari hasil
        cross-validation di bawah ini, bukan dari data test.
        """)
    if not summary:
        st.info("Hasil eksperimen belum tersedia. Jalankan `python train.py`.")
        return
    for key in ("fitness", "body"):
        if key not in summary:
            continue
        result = summary[key]
        st.subheader(result["label"])
        cfg = result["best_config"]
        metrics = result["test_metrics"]
        cols = st.columns(4)
        cols[0].metric("Konfigurasi final", cfg["name"])
        cols[1].metric("Akurasi test", f"{metrics['accuracy']:.1%}")
        cols[2].metric("F1-score test", f"{metrics['selection_f1']:.3f}")
        cols[3].metric("ROC-AUC test", f"{metrics['roc_auc']:.3f}")
        st.write(
            f"Parameter total **{result['params_total']:,}** "
            f"(terlatih {result['params_trainable']:,}), epoch terbaik "
            f"**{result['best_epoch']}**, waktu training "
            f"**{result['train_time_s']:.1f} detik**, inferensi "
            f"**{result['inference_ms_per_1000']:.1f} ms per 1.000 data**.")
        exp_path = ROOT / "results" / f"experiments_{key}.csv"
        if exp_path.exists():
            df = pd.read_csv(exp_path)
            show = df[["stage", "config", "selection_f1_mean",
                       "selection_f1_std", "accuracy_mean", "roc_auc_mean",
                       "params_total", "train_time_s_mean"]].copy()
            show.columns = ["Tahap", "Konfigurasi", "F1 CV", "Std F1",
                            "Akurasi CV", "ROC-AUC CV", "Parameter",
                            "Waktu training (s)"]
            st.dataframe(show.round(4), hide_index=True)
        for image, caption in [
                (f"experiment_f1_{key}.png", "Perbandingan F1 cross-validation"),
                (f"training_curve_{key}.png", "Kurva loss model final"),
                (f"confusion_matrix_{key}.png", "Confusion matrix data test")]:
            path = ROOT / "results" / image
            if path.exists():
                st.image(str(path), caption=caption)


def page_wide_deep() -> None:
    prediction_tab, experiments_tab = st.tabs(
        ["Prediksi", "Arsitektur & Hasil Eksperimen"])
    with prediction_tab:
        page_predictions("wide_deep")
    with experiments_tab:
        page_wide_deep_experiments()


def page_wide_deep_experiments() -> None:
    st.header("Arsitektur Wide & Deep dan Hasil Eksperimen")
    st.markdown(
        """
        **Arsitektur Wide & Deep** terdiri dari dua jalur:

        - **Wide:** `Input -> Linear/Logit`
        - **Deep:** `Input -> Dense -> BatchNorm -> Aktivasi -> Dropout -> ... -> Dense`
        - **Gabungan:** `Wide logits + Deep logits -> Sigmoid/Softmax`

        Konfigurasi di bawah ini diuji khusus untuk Wide & Deep melalui
        5-fold cross-validation. Hasilnya terpisah dari eksperimen MLP.
        """)
    summary = load_summary()
    wd_summary = summary.get("wide_deep", {}) if summary else {}
    if not wd_summary:
        st.info("Hasil Wide & Deep belum tersedia. Jalankan `python train.py`.")
        return
    for key, result in wd_summary.items():
        st.subheader(result["label"])
        cfg = result["best_config"]
        metrics = result["test_metrics"]
        cols = st.columns(4)
        cols[0].metric("Konfigurasi final", cfg["name"])
        cols[1].metric("Akurasi test", f"{metrics['accuracy']:.1%}")
        cols[2].metric("F1-score test", f"{metrics['selection_f1']:.3f}")
        cols[3].metric("ROC-AUC test", f"{metrics['roc_auc']:.3f}")
        st.write(
            f"Parameter total **{result['params_total']:,}** "
            f"(terlatih {result['params_trainable']:,}), epoch terbaik "
            f"**{result['best_epoch']}**, waktu training "
            f"**{result['train_time_s']:.1f} detik**.")
        exp_path = ROOT / "results" / f"experiments_wide_deep_{key}.csv"
        if exp_path.exists():
            df = pd.read_csv(exp_path)
            required_columns = [
                "stage", "config", "selection_f1_mean", "selection_f1_std",
                "accuracy_mean", "roc_auc_mean", "hidden_layers", "activation",
                "optimizer", "learning_rate", "dropout", "batch_size",
                "params_total", "train_time_s_mean",
            ]
            if all(column in df.columns for column in required_columns):
                show = df[required_columns].copy()
                show.columns = ["Tahap", "Konfigurasi", "F1 CV", "Std F1",
                                "Akurasi CV", "ROC-AUC CV", "Units", "Aktivasi",
                                "Optimizer", "Learning rate", "Dropout",
                                "Batch size", "Parameter", "Waktu training (s)"]
                st.dataframe(show.round(4), hide_index=True)
            else:
                st.info("Jalankan `python train.py` untuk memperbarui hasil konfigurasi Wide & Deep.")
        for image, caption in [
                (f"experiment_f1_wide_deep_{key}.png",
                 "Perbandingan F1 cross-validation Wide & Deep"),
                (f"training_curve_wide_deep_{key}.png",
                 "Kurva loss model Wide & Deep final"),
                (f"confusion_matrix_wide_deep_{key}.png",
                 "Confusion matrix Wide & Deep data test")]:
            path = ROOT / "results" / image
            if path.exists():
                st.image(str(path), caption=caption)


def page_dataset() -> None:
    st.header("Dataset")
    st.markdown(
        """
        Kelompok kami beranggotakan **2 orang** dan memakai dua dataset
        publik dari Kaggle:

        1. **Fitness Classification Dataset (Synthetic)** -
           [kaggle.com/datasets/muhammedderric/fitness-classification-dataset-synthetic](https://www.kaggle.com/datasets/muhammedderric/fitness-classification-dataset-synthetic)
           (2.000 data, klasifikasi biner `is_fit`, lisensi CC0).
        2. **Body Performance Data** -
           [kaggle.com/datasets/kukuroo3/body-performance-data](https://www.kaggle.com/datasets/kukuroo3/body-performance-data)
           (13.393 data, kelas performa A-D, lisensi CC0).
        """)
    for filename, title in [("fitness_dataset.csv", "Fitness Classification (152023094 - Hafizd Ammar Buana)"),
                            ("bodyPerformance.csv", "Body Performance (152023095 - Rizki Fauzi)")]:
        path = ROOT / "data" / filename
        if path.exists():
            df = pd.read_csv(path)
            st.subheader(title)
            st.write(f"Bentuk data: **{df.shape[0]:,} baris x {df.shape[1]} kolom**")
            st.dataframe(df.head(10), hide_index=True)


def main() -> None:
    st.title("🧠 Tugas Besar Jaringan Syaraf Tiruan")
    st.caption("IFB-351 Jaringan Syaraf Tiruan Kelas AA - "
               "Eksperimen MLP dan Wide & Deep")
    menu = st.sidebar.radio(
        "Menu",
        ["Dataset", "MLP (152023094 - Hafizd Ammar Buana)",
         "Wide & Deep (152023095 - Rizki Fauzi)"])
    if menu == "MLP (152023094 - Hafizd Ammar Buana)":
        page_architecture()
    elif menu == "Wide & Deep (152023095 - Rizki Fauzi)":
        page_wide_deep()
    else:
        page_dataset()


if __name__ == "__main__":
    main()
