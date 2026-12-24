"""Tahap evaluasi akhir: evaluasi sekali model terpilih pada test terkunci.

Aturan (ADR 0005):

* Input adalah artefak ``train.csv``, ``validation.csv``, dan ``test.csv``
  hasil tahap split. Test terkunci hanya dibaca di tahap ini dan tidak pernah
  diubah.
* Model terpilih (``model_selected.pkl``, hasil refit train+validation)
  diprediksi tepat satu kali pada test. Prediksi yang sama dipakai untuk
  seluruh metrik test.
* Metrik test: accuracy, precision/recall/F1 per kelas ``-1`` dan ``1`` beserta
  macro, classification report, dan confusion matrix dengan urutan label
  ``(-1, 1)``.
* 5-fold CV terstratifikasi dihitung **hanya di train** (``tuning.cv_folds``,
  ``shuffle=True``, ``random_state=seed``) untuk konfigurasi model terpilih
  serta Random Forest dan SVM.
* ROC-AUC dan average precision (mAP) memakai kelas positif phishing
  (``-1``): skor phishing adalah probabilitas kelas ``-1`` (``predict_proba``)
  atau negasi ``decision_function`` bila kelas positif sklearn adalah ``1``.
  Skor selalu berorientasi "semakin tinggi semakin phishing". Average precision
  dihitung dari skor yang sama untuk model terpilih, Random Forest, dan SVM
  (``sklearn.metrics.average_precision_score``).
* McNemar post-hoc Random Forest vs SVM dijalankan **hanya pada baris test
  berkelas phishing (-1)**: ``b`` = RF benar & SVM salah, ``c`` = RF salah &
  SVM benar; dilaporkan ``both_right``, ``both_wrong``, chi-square dengan
  koreksi kontinuitas, dan p-value binomial eksak dua sisi (dihitung dengan
  jumlah peluang kategori yang tidak lebih besar dari peluang teramati).
* Feature importance memakai model Random Forest final (``model_rf.pkl``),
  termasuk saat model terpilih adalah SVM, untuk seluruh 30 fitur.
* Tidak ada diagnostik seen/unseen (ADR 0005).
* Plot PNG ditulis ke ``paths.output_dir``: ``confusion_matrix_best.png``,
  ``model_comparison.png``, dan ``feature_importance.png`` memakai backend
  non-interaktif ``Agg``.
* Blok ``acceptance`` menilai metrik test terhadap ambang
  ``[acceptance]`` (default ``min_accuracy=0.90``, ``min_f1_phishing=0.95``):
  setiap kriteria memuat target, capaian, selisih ``achieved - target``, dan
  status lulus; blok juga memuat status keseluruhan. Kriteria yang belum
  terpenuhi tidak menggagalkan tahap evaluasi.

Artefak yang ditulis: ``artifacts/evaluate_metrics.json`` (metrik lengkap),
tiga PNG di direktori output, entri tahap ``evaluate`` di
``artifacts/manifest.json`` (sidik jari artefak, path plot, ``test_read=true``),
dan satu baris baru di ``artifacts/runs.jsonl`` (riwayat run append-only,
lihat ``phishing.history``).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Backend non-interaktif + direktori konfigurasi Matplotlib yang bisa ditulis
# sebelum matplotlib diimpor.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
try:
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
except OSError:
    pass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.svm import SVC

from . import split, train
from .artifacts import sha256_file, write_json_artifact
from .config import Config
from .history import record_run_entry
from .manifest import MANIFEST_FILENAME, config_sha256, record_stage
from .preprocess import CLASSES, FEATURE_COLUMNS, TARGET_COLUMN

METRICS_FILENAME = "evaluate_metrics.json"
PLOT_CONFUSION_MATRIX = "confusion_matrix_best.png"
PLOT_MODEL_COMPARISON = "model_comparison.png"
PLOT_FEATURE_IMPORTANCE = "feature_importance.png"

PHISHING_CLASS = -1
LEGITIMATE_CLASS = 1
LABEL_ORDER: tuple[int, ...] = tuple(CLASSES)
TOP_FEATURES = 10
Z_95 = 1.96

SCORE_DEFINITION = (
    "phishing score (0..1): predict_proba kelas -1, atau sigmoid dari "
    "decision_function yang diorientasikan ke kelas -1 (negasi bila kelas "
    "positif sklearn adalah 1); semakin tinggi semakin phishing"
)
ACCEPTANCE_DIFFERENCE_DEFINITION = (
    "achieved - target: positif berarti capaian di atas ambang (lulus), "
    "negatif berarti capaian di bawah ambang (tidak lulus)"
)


class EvaluateError(ValueError):
    """Data atau artefak tidak memenuhi kontrak tahap evaluasi."""


@dataclass(frozen=True)
class EvaluateResult:
    """Lokasi artefak dan metrik yang dihasilkan tahap evaluasi."""

    metrics_path: Path
    metrics: dict[str, Any]
    plot_paths: dict[str, Path]
    manifest_path: Path
    history_path: Path
    history_entry: dict[str, Any]
    history_count: int


def _to_jsonable(value: Any) -> Any:
    """Ubah nilai numpy/path menjadi tipe JSON murni secara rekursif."""
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _final_estimator(model: Any) -> Any:
    """Ambil estimator akhir dari Pipeline (atau model itu sendiri)."""
    steps = getattr(model, "steps", None)
    if steps:
        return steps[-1][1]
    return model


def _classifier_name(model: Any) -> str:
    """Nama kandidat model berdasarkan estimator akhirnya."""
    final = _final_estimator(model)
    if isinstance(final, RandomForestClassifier):
        return train.CANDIDATE_RANDOM_FOREST
    if isinstance(final, SVC):
        return train.CANDIDATE_SVM
    if isinstance(final, DummyClassifier):
        return train.CANDIDATE_DUMMY
    return type(final).__name__


def _selected_hyperparameters(
    artifacts_dir: Path, selected_name: str
) -> dict[str, Any]:
    """Hyperparameter model terpilih dari ``best_params.json`` bila ada."""
    try:
        best_params = train.load_best_params(artifacts_dir)
    except (OSError, ValueError):
        return {}
    if not isinstance(best_params, dict):
        return {}
    candidates = best_params.get("candidates")
    if not isinstance(candidates, dict):
        return {}
    params = candidates.get(selected_name)
    if not isinstance(params, dict):
        return {}
    return _to_jsonable(params)


def _validate_frame(frame: pd.DataFrame, name: str) -> None:
    """Pastikan himpunan punya kolom wajib, target sah, dan kedua kelas."""
    missing = [
        column
        for column in (*FEATURE_COLUMNS, TARGET_COLUMN)
        if column not in frame.columns
    ]
    if missing:
        raise EvaluateError(
            f"Himpunan {name} tidak memiliki kolom wajib: {', '.join(missing)}"
        )
    if frame.empty:
        raise EvaluateError(f"Himpunan {name} kosong.")
    if not bool(frame[TARGET_COLUMN].isin(list(CLASSES)).all()):
        raise EvaluateError(
            f"Himpunan {name} memiliki target di luar {{-1, 1}}."
        )
    if frame[TARGET_COLUMN].nunique() < 2:
        raise EvaluateError(
            f"Himpunan {name} harus memuat kedua kelas {{-1, 1}}."
        )


def wilson_interval(
    accuracy: float, n: int, z: float = Z_95
) -> dict[str, float]:
    """Selang kepercayaan Wilson 95% untuk proporsi accuracy."""
    if n <= 0:
        raise EvaluateError("Jumlah baris harus lebih besar dari 0.")
    z2 = z * z
    denominator = 1.0 + z2 / n
    center = (accuracy + z2 / (2.0 * n)) / denominator
    half = (
        z
        * np.sqrt(accuracy * (1.0 - accuracy) / n + z2 / (4.0 * n * n))
        / denominator
    )
    return {
        "low": float(max(0.0, center - half)),
        "high": float(min(1.0, center + half)),
        "z": float(z),
    }


def _chi2_survival_1df(statistic: float) -> float:
    """Nilai survival chi-square 1 derajat kebebasan tanpa SciPy."""
    if statistic <= 0.0:
        return 1.0
    return float(math.erfc(math.sqrt(statistic / 2.0)))


def _exact_binomial_two_sided_pvalue(successes: int, trials: int) -> float:
    """P-value binomial dua sisi ``p=0.5`` secara eksak tanpa SciPy.

    P-value adalah jumlah peluang kategori yang tidak lebih besar dari peluang
    kategori teramati (definisi dua sisi yang sama dengan ``scipy.stats.binomtest``).
    """
    if trials <= 0:
        return 1.0
    denominator = 2.0 ** trials
    observed = math.comb(trials, successes) / denominator
    threshold = observed * (1.0 + 1e-7)
    total = 0.0
    for k in range(trials + 1):
        probability = math.comb(trials, k) / denominator
        if probability <= threshold:
            total += probability
    return float(min(1.0, total))


def _sigmoid(values: np.ndarray) -> np.ndarray:
    """Petakan skor mentah ke rentang 0..1 secara monoton tanpa mengubah urutan."""
    clipped = np.clip(np.asarray(values, dtype=float), -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def phishing_scores(model: Any, features: pd.DataFrame) -> np.ndarray:
    """Skor keyakinan phishing 0..1: semakin tinggi semakin phishing.

    Random Forest (dan model dengan ``predict_proba``) memakai probabilitas
    kelas ``-1``. SVM (``SVC`` tanpa ``probability=True``) memakai orientasi
    ``decision_function`` ke kelas ``-1`` lalu sigmoid, sehingga skor selalu
    0..1 dan urutannya sama dengan ``decision_function`` (ROC-AUC/AP tidak
    berubah). Nilai 0,5 adalah titik netral; semakin dekat ke 1 semakin yakin
    phishing.
    """
    final = _final_estimator(model)
    classes = [int(label) for label in getattr(final, "classes_", LABEL_ORDER)]
    if PHISHING_CLASS not in classes:
        raise EvaluateError("Model tidak mengenal kelas phishing (-1).")

    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(features), dtype=float)
        return probabilities[:, classes.index(PHISHING_CLASS)]

    if hasattr(model, "decision_function"):
        decision = np.asarray(model.decision_function(features), dtype=float)
        if decision.ndim != 1:
            raise EvaluateError(
                "decision_function harus mengembalikan skor 1D untuk klasifikasi biner."
            )
        # decision_function > 0 memprediksi classes_[-1]; orientasikan agar
        # nilai lebih besar selalu berarti lebih phishing (-1).
        oriented = decision if classes[-1] == PHISHING_CLASS else -decision
        return _sigmoid(oriented)

    raise EvaluateError(
        "Model tidak menyediakan predict_proba maupun decision_function untuk ROC-AUC."
    )


def _test_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, Any]:
    """Metrik test lengkap untuk prediksi model terpilih."""
    labels = list(LABEL_ORDER)
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    accuracy = float(accuracy_score(y_true, y_pred))
    n_rows = int(len(y_true))

    def per_class(key: str) -> dict[str, float]:
        return {
            str(label): float(report[str(label)][key]) for label in labels
        }

    return {
        "rows": n_rows,
        "accuracy": accuracy,
        "precision": per_class("precision"),
        "recall": per_class("recall"),
        "f1": per_class("f1-score"),
        "macro": {
            "precision": float(report["macro avg"]["precision"]),
            "recall": float(report["macro avg"]["recall"]),
            "f1": float(report["macro avg"]["f1-score"]),
        },
        "classification_report": report,
        "classification_report_text": report_text,
        "confusion_matrix": {
            "labels": labels,
            "matrix": [[int(value) for value in row] for row in matrix],
            "tp_phishing": int(matrix[0][0]),
            "fn_phishing": int(matrix[0][1]),
            "fp_phishing": int(matrix[1][0]),
            "tn_legitimate": int(matrix[1][1]),
        },
        "accuracy_wilson_95ci": wilson_interval(accuracy, n_rows),
    }


def compute_cv(
    model: Any,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    config: Config,
) -> dict[str, Any]:
    """CV terstratifikasi di train untuk satu konfigurasi model.

    ``StratifiedKFold`` memakai ``shuffle=True`` dan ``random_state=seed``.
    Mengembalikan rata-rata dan std accuracy serta F1 phishing (``-1``) plus
    rincian per fold. Test tidak pernah disentuh.
    """
    cv_folds = int(config.tuning.cv_folds)
    class_counts = y_train.value_counts()
    minority = int(class_counts.min()) if not class_counts.empty else 0
    if cv_folds > minority:
        raise EvaluateError(
            f"tuning.cv_folds={cv_folds} melebihi jumlah baris kelas "
            f"minoritas di train ({minority})."
        )
    cv = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=int(config.seed),
    )
    scores = cross_validate(
        clone(model),
        x_train,
        y_train,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "f1_phishing": make_scorer(
                f1_score, pos_label=PHISHING_CLASS, zero_division=0
            ),
        },
        error_score="raise",
    )
    accuracy_values = np.asarray(scores["test_accuracy"], dtype=float)
    f1_values = np.asarray(scores["test_f1_phishing"], dtype=float)
    return {
        "accuracy_mean": float(accuracy_values.mean()),
        "accuracy_std": float(accuracy_values.std()),
        "f1_phishing_mean": float(f1_values.mean()),
        "f1_phishing_std": float(f1_values.std()),
        "folds": [
            {
                "fold": index + 1,
                "accuracy": float(accuracy_value),
                "f1_phishing": float(f1_value),
            }
            for index, (accuracy_value, f1_value) in enumerate(
                zip(accuracy_values, f1_values)
            )
        ],
    }


def mcnemar_phishing(
    y_true: pd.Series | np.ndarray,
    rf_pred: np.ndarray,
    svm_pred: np.ndarray,
) -> dict[str, Any]:
    """Uji McNemar post-hoc RF vs SVM, hanya pada baris test kelas phishing.

    ``b`` = RF benar dan SVM salah; ``c`` = RF salah dan SVM benar. Statistik
    chi-square memakai koreksi kontinuitas Yates: ``(|b-c|-1)^2 / (b+c)``.
    Bila tidak ada pasangan diskordan, statistik 0 dan p-value 1.
    """
    y_true_array = np.asarray(y_true)
    rf_array = np.asarray(rf_pred)
    svm_array = np.asarray(svm_pred)
    if not (len(y_true_array) == len(rf_array) == len(svm_array)):
        raise EvaluateError("Panjang y_true, prediksi RF, dan prediksi SVM harus sama.")

    phishing_mask = y_true_array == PHISHING_CLASS
    rows = int(phishing_mask.sum())
    truth = y_true_array[phishing_mask]
    rf_correct = rf_array[phishing_mask] == truth
    svm_correct = svm_array[phishing_mask] == truth

    b = int(np.sum(rf_correct & ~svm_correct))
    c = int(np.sum(~rf_correct & svm_correct))
    both_right = int(np.sum(rf_correct & svm_correct))
    both_wrong = int(np.sum(~rf_correct & ~svm_correct))
    discordant = b + c

    if discordant > 0:
        chi2_stat = (abs(b - c) - 1) ** 2 / discordant
        p_chi2 = _chi2_survival_1df(chi2_stat)
        p_exact = _exact_binomial_two_sided_pvalue(b, discordant)
    else:
        chi2_stat = 0.0
        p_chi2 = 1.0
        p_exact = 1.0

    return {
        "comparison": "random_forest vs svm",
        "dataset": "test",
        "subset": "phishing",
        "positive_class": PHISHING_CLASS,
        "rows": rows,
        "b": b,
        "c": c,
        "b_meaning": "random_forest benar & svm salah",
        "c_meaning": "random_forest salah & svm benar",
        "both_right": both_right,
        "both_wrong": both_wrong,
        "discordant": discordant,
        "chi2_continuity": float(chi2_stat),
        "p_value_chi2": p_chi2,
        "p_value_exact_binomial": p_exact,
        "continuity_correction": True,
        "exact_method": "binomial dua sisi p=0.5",
    }


def feature_importance(rf_model: Any) -> dict[str, Any]:
    """Feature importance Random Forest final untuk seluruh 30 fitur."""
    final = _final_estimator(rf_model)
    if not hasattr(final, "feature_importances_"):
        raise EvaluateError(
            "Model Random Forest tidak memiliki feature_importances_."
        )
    importances = np.asarray(final.feature_importances_, dtype=float)
    if len(importances) != len(FEATURE_COLUMNS):
        raise EvaluateError(
            f"Jumlah feature importance ({len(importances)}) tidak sama dengan "
            f"jumlah fitur ({len(FEATURE_COLUMNS)})."
        )
    # Stable sort: nilai sama mempertahankan urutan FEATURE_COLUMNS.
    pairs = sorted(
        zip(FEATURE_COLUMNS, importances.tolist()),
        key=lambda item: -item[1],
    )
    top_pairs = pairs[:TOP_FEATURES]
    return {
        "model": train.CANDIDATE_RANDOM_FOREST,
        "source": train.RF_MODEL_FILENAME,
        "all_features": {name: float(value) for name, value in pairs},
        "top_n": len(top_pairs),
        "top": [
            {
                "rank": index + 1,
                "feature": name,
                "importance": float(value),
            }
            for index, (name, value) in enumerate(top_pairs)
        ],
        "top_sum": float(sum(value for _, value in top_pairs)),
    }


def _score_metric_blocks(
    y_test: pd.Series,
    models: dict[str, Any],
    x_test: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    """Blok ROC-AUC dan average precision dari skor phishing yang sama.

    Kedua blok memakai definisi skor dan kelas positif phishing (``-1``) yang
    sama sehingga nilainya konsisten dan mudah ditambah metrik berbasis skor
    lain di masa depan.
    """
    y_binary = (np.asarray(y_test) == PHISHING_CLASS).astype(int)
    base: dict[str, Any] = {
        "positive_class": PHISHING_CLASS,
        "positive_label": "phishing (-1)",
        "score_definition": SCORE_DEFINITION,
    }
    roc_auc: dict[str, Any] = dict(base)
    average_precision: dict[str, Any] = dict(base)
    def clamp_unit(value: float) -> float:
        # Skor sklearn bisa menghasilkan 1.0000000000000002 karena pembulatan
        # floating point saat klasifikasi sempurna; jaga kontrak 0..1.
        return float(min(1.0, max(0.0, value)))

    for name, model in models.items():
        scores = phishing_scores(model, x_test)
        roc_auc[name] = clamp_unit(roc_auc_score(y_binary, scores))
        average_precision[name] = clamp_unit(
            average_precision_score(y_binary, scores)
        )
    return {"roc_auc": roc_auc, "average_precision": average_precision}


def acceptance_block(
    test_metrics: dict[str, Any], config: Config
) -> dict[str, Any]:
    """Nilai metrik test terhadap kriteria penerimaan dari konfigurasi.

    ``difference = achieved - target`` untuk setiap kriteria; nilai positif
    berarti memenuhi ambang. Kegagalan kriteria hanya dicatat di blok ini dan
    tidak melempar error, sehingga tahap evaluasi tetap selesai.
    """
    thresholds = {
        "accuracy": float(config.acceptance.min_accuracy),
        "f1_phishing": float(config.acceptance.min_f1_phishing),
    }
    config_thresholds = {
        "min_accuracy": thresholds["accuracy"],
        "min_f1_phishing": thresholds["f1_phishing"],
    }
    achieved = {
        "accuracy": float(test_metrics["accuracy"]),
        "f1_phishing": float(test_metrics["f1"][str(PHISHING_CLASS)]),
    }
    criteria: dict[str, dict[str, Any]] = {}
    for name, target in thresholds.items():
        value = achieved[name]
        difference = value - target
        criteria[name] = {
            "target": target,
            "achieved": value,
            "difference": difference,
            "pass": bool(value >= target),
        }
    failed = [name for name, item in criteria.items() if not item["pass"]]
    return {
        "criteria": criteria,
        "passed": not failed,
        "failed_criteria": failed,
        "config": config_thresholds,
        "difference_definition": ACCEPTANCE_DIFFERENCE_DEFINITION,
        "policy": "kegagalan kriteria tidak menggagalkan tahap evaluasi",
    }


def _save_figure(fig: Any, path: Path) -> None:
    """Simpan figur PNG lalu selalu tutup figur."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)


def plot_confusion_matrix(
    confusion: dict[str, Any],
    selected_model: str,
    accuracy: float,
    path: Path,
) -> Path:
    """Plot confusion matrix model terpilih pada test."""
    labels = confusion["labels"]
    matrix = np.asarray(confusion["matrix"], dtype=int)
    display = {
        PHISHING_CLASS: "Phishing (-1)",
        LEGITIMATE_CLASS: "Legitimate (1)",
    }
    tick_labels = [display.get(label, str(label)) for label in labels]

    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    image = ax.imshow(matrix, cmap="Blues")
    threshold = matrix.max() / 2.0 if matrix.size else 0.0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = int(matrix[row, column])
            color = "white" if value > threshold else "#111827"
            ax.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                color=color,
                fontsize=14,
                fontweight="bold",
            )
    ax.set_xticks(range(len(tick_labels)), labels=tick_labels)
    ax.set_yticks(range(len(tick_labels)), labels=tick_labels)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(
        f"Confusion Matrix — Model Terpilih ({selected_model})\n"
        f"Akurasi test = {accuracy:.4f}"
    )
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    _save_figure(fig, path)
    return path


def plot_model_comparison(
    rf_test_accuracy: float,
    svm_test_accuracy: float,
    rf_cv_accuracy: float,
    svm_cv_accuracy: float,
    path: Path,
) -> Path:
    """Plot batang akurasi test dan CV (train) Random Forest vs SVM."""
    models = ["Random Forest", "SVM"]
    test_values = [rf_test_accuracy, svm_test_accuracy]
    cv_values = [rf_cv_accuracy, svm_cv_accuracy]
    positions = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    test_bars = ax.bar(
        positions - width / 2,
        test_values,
        width,
        label="Akurasi test",
        color="#2563eb",
    )
    cv_bars = ax.bar(
        positions + width / 2,
        cv_values,
        width,
        label="Akurasi CV (train)",
        color="#93c5fd",
    )
    for bars in (test_bars, cv_bars):
        for bar in bars:
            height = float(bar.get_height())
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.01,
                f"{height:.4f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    ax.set_xticks(positions, models)
    ax.set_ylim(0.0, 1.1)
    ax.set_ylabel("Akurasi")
    ax.set_title("Perbandingan Akurasi: Random Forest vs SVM")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save_figure(fig, path)
    return path


def plot_feature_importance(
    top_features: list[dict[str, Any]], path: Path
) -> Path:
    """Plot batang fitur terpenting Random Forest."""
    ordered = list(reversed(top_features))
    names = [str(item["feature"]) for item in ordered]
    values = [float(item["importance"]) for item in ordered]

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.barh(names, values, color="#2563eb")
    for index, value in enumerate(values):
        ax.text(
            value + 0.005,
            index,
            f"{value:.2%}",
            va="center",
            fontsize=9,
        )
    ax.set_xlabel("Kontribusi terhadap penurunan impurity")
    if len(ordered) == TOP_FEATURES:
        title = "Sepuluh Fitur Terpenting — Random Forest"
    else:
        title = f"{len(ordered)} Fitur Terpenting — Random Forest"
    ax.set_title(title)
    max_value = max(values) if values else 0.0
    ax.set_xlim(0.0, max_value * 1.18 if max_value > 0 else 1.0)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    _save_figure(fig, path)
    return path


def _format_evaluate_log_entry(metrics: dict[str, Any], config: Config) -> str:
    """Format satu blok Markdown untuk catatan eksekusi evaluasi."""
    test = metrics["test"]
    cm = test["confusion_matrix"]
    ap = metrics["average_precision"]
    auc = metrics["roc_auc"]
    cv = metrics["cv"]["selected"]
    rows = metrics["rows"]
    lines = [
        "# Catatan eksekusi evaluate",
        "",
        f"- Waktu eksekusi: {metrics['executed_at']}",
        f"- Konfigurasi: `{metrics['config_sha256']}`",
        f"- Model terpilih: `{metrics['selected_model']}`",
        f"- Baris: train {rows['train']}, validation {rows['validation']}, "
        f"test {rows['test']}",
        f"- Test: dievaluasi sekali (test_read={metrics['test_read']})",
        "",
        "| Metrik (test) | Nilai |",
        "|---|---|",
        f"| Accuracy | {test['accuracy']:.4f} |",
        f"| Precision phishing | {test['precision']['-1']:.4f} |",
        f"| Recall phishing | {test['recall']['-1']:.4f} |",
        f"| F1 phishing | {test['f1']['-1']:.4f} |",
        f"| F1 macro | {test['macro']['f1']:.4f} |",
        f"| ROC-AUC phishing | {auc['selected']:.4f} |",
        f"| Average precision (mAP) phishing | {ap['selected']:.4f} |",
        f"| ROC-AUC SVM | {auc['svm']:.4f} |",
        f"| Average precision (mAP) SVM | {ap['svm']:.4f} |",
        f"| CV accuracy (train) | {cv['accuracy_mean']:.4f} ± {cv['accuracy_std']:.4f} |",
        f"| CV F1 phishing (train) | {cv['f1_phishing_mean']:.4f} ± {cv['f1_phishing_std']:.4f} |",
        "",
        "## Confusion matrix (test)",
        "",
        f"- TP phishing: {cm['tp_phishing']}, FN phishing: {cm['fn_phishing']}, "
        f"FP phishing: {cm['fp_phishing']}, TN legitimate: {cm['tn_legitimate']}",
        "",
        "## McNemar (random_forest vs svm, subset phishing)",
        "",
        f"- b={metrics['mcnemar']['b']}, c={metrics['mcnemar']['c']}, "
        f"p-value exact={metrics['mcnemar']['p_value_exact_binomial']:.4f}",
    ]
    lines += [
        "",
        f"Hash hasil artefak (evaluate_metrics.json): "
        f"`{metrics['result_hash']}`",
    ]
    return "\n".join(lines) + "\n"


def _write_evaluate_note(
    log_dir: Path, metrics: dict[str, Any], config: Config, executed_at: datetime
) -> Path:
    """Tulis catatan eksekusi evaluasi satu berkas per tanggal (UTC)."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"evaluate-{executed_at.date().isoformat()}.md"
    entry = _format_evaluate_log_entry(metrics, config)
    if log_path.exists():
        existing = log_path.read_text(encoding="utf-8").rstrip("\n")
        text = existing + "\n\n---\n\n" + entry
    else:
        text = entry
    log_path.write_text(text, encoding="utf-8")
    return log_path


def run_evaluate(config: Config) -> EvaluateResult:
    """Jalankan tahap evaluasi akhir dan tulis metrik, plot, serta manifest.

    Raises:
        FileNotFoundError: artefak split/model belum ada.
        EvaluateError: data/artefak tidak memenuhi kontrak evaluasi.
    """
    artifacts_dir = Path(config.paths.artifacts_dir)
    output_dir = Path(config.paths.output_dir)

    train_frame, validation_frame = split.load_train_validation(config)
    test_frame = split.load_test(config)
    _validate_frame(train_frame, "train")
    _validate_frame(test_frame, "test")

    x_train = train_frame[list(FEATURE_COLUMNS)]
    y_train = train_frame[TARGET_COLUMN]
    x_test = test_frame[list(FEATURE_COLUMNS)]
    y_test = test_frame[TARGET_COLUMN]

    selected_model = train.load_selected_model(artifacts_dir)
    rf_model = train.load_rf_model(artifacts_dir)
    svm_model = train.load_svm_model(artifacts_dir)

    selected_name = _classifier_name(selected_model)
    if selected_name not in train.CANDIDATE_ORDER:
        raise EvaluateError(
            f"Model terpilih tidak dikenal: {selected_name}"
        )

    # Prediksi test: setiap model dipanggil tepat satu kali pada test terkunci.
    selected_pred = np.asarray(selected_model.predict(x_test))
    rf_pred = np.asarray(rf_model.predict(x_test))
    svm_pred = np.asarray(svm_model.predict(x_test))

    test_metrics = _test_metrics(y_test, selected_pred)
    score_blocks = _score_metric_blocks(
        y_test,
        {
            "selected": selected_model,
            "random_forest": rf_model,
            "svm": svm_model,
        },
        x_test,
    )
    roc_auc = score_blocks["roc_auc"]
    average_precision = score_blocks["average_precision"]

    # CV hanya di train. Bila model terpilih adalah RF/SVM, konfigurasi yang
    # sama tidak dihitung dua kali.
    cv_models: dict[str, Any] = {
        train.CANDIDATE_RANDOM_FOREST: rf_model,
        train.CANDIDATE_SVM: svm_model,
        selected_name: selected_model,
    }
    cv_by_model = {
        name: compute_cv(model, x_train, y_train, config)
        for name, model in cv_models.items()
    }
    cv_block = {
        "data": "train",
        "rows": int(len(train_frame)),
        "folds": int(config.tuning.cv_folds),
        "strategy": "StratifiedKFold",
        "shuffle": True,
        "random_state": int(config.seed),
        "selected_model": selected_name,
        "selected": cv_by_model[selected_name],
        "models": cv_by_model,
    }

    mcnemar = mcnemar_phishing(y_test, rf_pred, svm_pred)
    importance = feature_importance(rf_model)
    acceptance = acceptance_block(test_metrics, config)
    selected_hyperparameters = _selected_hyperparameters(
        artifacts_dir, selected_name
    )

    metrics: dict[str, Any] = {
        "stage": "evaluate",
        "selected_model": selected_name,
        "selected_hyperparameters": selected_hyperparameters,
        "label_order": [int(label) for label in LABEL_ORDER],
        "positive_class": PHISHING_CLASS,
        "rows": {
            "train": int(len(train_frame)),
            "validation": int(len(validation_frame)),
            "test": int(len(test_frame)),
        },
        "test": test_metrics,
        "cv": cv_block,
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "mcnemar": mcnemar,
        "feature_importance": importance,
        "acceptance": acceptance,
        "test_read": True,
    }
    metrics = _to_jsonable(metrics)
    executed_at = datetime.now(timezone.utc)
    metrics["executed_at"] = executed_at.isoformat(timespec="seconds")
    metrics["config_sha256"] = config_sha256(config)
    if config.paths.log_dir is not None:
        metrics["log_path"] = str(
            Path(config.paths.log_dir)
            / f"evaluate-{executed_at.date().isoformat()}.md"
        )

    result_hash = sha256_file(
        write_json_artifact(artifacts_dir / METRICS_FILENAME, metrics)
    )
    metrics["result_hash"] = result_hash
    metrics_path = write_json_artifact(
        artifacts_dir / METRICS_FILENAME, metrics
    )

    if config.paths.log_dir is not None:
        _write_evaluate_note(
            Path(config.paths.log_dir), metrics, config, executed_at
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    plot_paths = {
        "confusion_matrix": output_dir / PLOT_CONFUSION_MATRIX,
        "model_comparison": output_dir / PLOT_MODEL_COMPARISON,
        "feature_importance": output_dir / PLOT_FEATURE_IMPORTANCE,
    }
    plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        selected_name,
        test_metrics["accuracy"],
        plot_paths["confusion_matrix"],
    )
    plot_model_comparison(
        float(accuracy_score(y_test, rf_pred)),
        float(accuracy_score(y_test, svm_pred)),
        cv_by_model[train.CANDIDATE_RANDOM_FOREST]["accuracy_mean"],
        cv_by_model[train.CANDIDATE_SVM]["accuracy_mean"],
        plot_paths["model_comparison"],
    )
    plot_feature_importance(
        importance["top"], plot_paths["feature_importance"]
    )

    manifest = record_stage(
        artifacts_dir,
        stage="evaluate",
        config=config,
        artifact_paths=[metrics_path, *plot_paths.values()],
        extra={
            "selected_model": selected_name,
            "hyperparameters": selected_hyperparameters,
            "test_read": True,
            "test_rows": int(len(test_frame)),
            "cv_folds": int(config.tuning.cv_folds),
            "seed": int(config.seed),
            "test_accuracy": test_metrics["accuracy"],
            "test_f1_phishing": test_metrics["f1"]["-1"],
            "roc_auc_phishing": roc_auc["selected"],
            "average_precision_phishing": average_precision["selected"],
            "acceptance_passed": acceptance["passed"],
            "acceptance_failed_criteria": acceptance["failed_criteria"],
            "plots": {
                name: str(path) for name, path in plot_paths.items()
            },
            "metrics_file": METRICS_FILENAME,
        },
    )
    history_entry, history_count, history_path = record_run_entry(
        artifacts_dir, metrics, manifest
    )

    return EvaluateResult(
        metrics_path=metrics_path,
        metrics=metrics,
        plot_paths=plot_paths,
        manifest_path=artifacts_dir / MANIFEST_FILENAME,
        history_path=history_path,
        history_entry=history_entry,
        history_count=history_count,
    )
