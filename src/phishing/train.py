"""Tahap training: tuning GridSearchCV, pemilihan di validation, refit train+val.

Aturan (ADR 0004):

* Input hanya artefak ``train.csv`` dan ``validation.csv``; test tetap terkunci
  untuk evaluasi akhir dan tidak pernah dibaca tahap ini.
* Random Forest di-tuning ``GridSearchCV`` dengan ``StratifiedKFold``
  (``shuffle=True``, seed dari konfigurasi) di data train memakai grid
  ``[tuning.random_forest]``; SVM memakai grid ``[tuning.svm]`` dengan
  ``StandardScaler`` di dalam ``Pipeline``.
* Metrik tuning dan pemilihan adalah F1 kelas phishing (``-1``); accuracy
  menjadi tie-break. Dummy (``most_frequent``) tetap kandidat baseline tanpa
  grid: di-fit di train lalu dievaluasi di validation.
* Model terpilih adalah kandidat dengan F1 phishing validation tertinggi,
  tie-break accuracy validation, lalu urutan kandidat tetap
  ``random_forest``, ``svm``, ``dummy``.
* Konfigurasi terbaik model terpilih di-refit pada gabungan train+validation.
  Konfigurasi terbaik Random Forest dan SVM juga di-refit pada gabungan yang
  sama untuk perbandingan post-hoc di tahap evaluasi (#16).

Artefak yang ditulis (semua di ``artifacts_dir``):

* ``model_selected.joblib`` — model terpilih, sudah di-refit train+validation.
* ``model_rf.joblib`` — Random Forest terbaik, di-refit train+validation.
* ``model_svm.joblib`` — SVM terbaik (scaling di dalam pipeline), di-refit
  train+validation.
* ``best_params.json`` — parameter terbaik per kandidat + model terpilih.
* ``train_summary.json`` — ringkasan tuning, metrik validation, jumlah baris,
  dan penanda bahwa test tidak dibaca.

Entri tahap ``train`` juga ditambahkan ke ``artifacts/manifest.json``.

Loader untuk tahap berikutnya (#16/#17)::

    from phishing.train import (
        load_best_params,
        load_models,
        load_selected_model,
        load_train_summary,
    )

    model = load_selected_model(config.paths.artifacts_dir)
    predictions = model.predict(frame[list(FEATURE_COLUMNS)])

``predict`` menerima ``DataFrame`` dengan kolom ``FEATURE_COLUMNS`` dan
mengembalikan label ``-1``/``1``.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .artifacts import read_json_artifact, write_json_artifact
from .config import Config
from .manifest import MANIFEST_FILENAME, record_stage
from .preprocess import CLASSES, FEATURE_COLUMNS, TARGET_COLUMN
from .split import load_train_validation

SELECTED_MODEL_FILENAME = "model_selected.joblib"
RF_MODEL_FILENAME = "model_rf.joblib"
SVM_MODEL_FILENAME = "model_svm.joblib"
BEST_PARAMS_FILENAME = "best_params.json"
SUMMARY_FILENAME = "train_summary.json"

CANDIDATE_RANDOM_FOREST = "random_forest"
CANDIDATE_SVM = "svm"
CANDIDATE_DUMMY = "dummy"
# Urutan kandidat dipakai sebagai tie-break terakhir setelah F1 dan accuracy.
CANDIDATE_ORDER: tuple[str, ...] = (
    CANDIDATE_RANDOM_FOREST,
    CANDIDATE_SVM,
    CANDIDATE_DUMMY,
)

SELECTION_METRIC = "f1_phishing"
TIE_BREAK_METRIC = "accuracy"
SCORER_F1 = "f1_phishing"
SCORER_ACCURACY = "accuracy"

# Nilai dibulatkan sebelum tie-break agar selisih numerik sangat kecil tidak
# mengalahkan aturan tie-break yang eksplisit.
_TIE_DECIMALS = 12


class TrainError(ValueError):
    """Data latih tidak memenuhi kontrak tahap training."""


@dataclass(frozen=True)
class CandidateResult:
    """Hasil satu model kandidat: pipeline, parameter, metrik CV/validation."""

    name: str
    pipeline: Pipeline
    best_params: dict[str, Any]
    grid_size: int | None
    cv_metrics: dict[str, float] | None
    validation_metrics: dict[str, float]


@dataclass(frozen=True)
class TrainResult:
    """Lokasi artefak dan ringkasan yang dihasilkan tahap training."""

    selected_model: str
    selected_model_path: Path
    rf_model_path: Path
    svm_model_path: Path
    best_params_path: Path
    summary_path: Path
    manifest_path: Path
    summary: dict[str, Any]


def phishing_f1_scorer() -> Any:
    """Scorer F1 kelas phishing (``-1``) untuk GridSearchCV."""
    return make_scorer(f1_score, pos_label=-1, zero_division=0)


def build_random_forest_pipeline(seed: int) -> Pipeline:
    """Pipeline Random Forest dengan seed tetap."""
    return Pipeline(
        [
            (
                "classifier",
                RandomForestClassifier(random_state=int(seed), n_jobs=-1),
            )
        ]
    )


def build_svm_pipeline(seed: int) -> Pipeline:
    """Pipeline SVM dengan ``StandardScaler`` di dalam pipeline."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", SVC(random_state=int(seed))),
        ]
    )


def candidate_param_grids(config: Config) -> dict[str, dict[str, list[Any]]]:
    """Grid hyperparameter tiap kandidat, dinamespace ke langkah pipeline."""
    return {
        CANDIDATE_RANDOM_FOREST: {
            f"classifier__{key}": list(values)
            for key, values in config.tuning.random_forest.items()
        },
        CANDIDATE_SVM: {
            f"classifier__{key}": list(values)
            for key, values in config.tuning.svm.items()
        },
    }


def _classification_metrics(
    y_true: pd.Series, y_pred: Any
) -> dict[str, float]:
    """Metrik biner yang dilaporkan untuk setiap kandidat di validation."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_phishing": float(
            precision_score(y_true, y_pred, pos_label=-1, zero_division=0)
        ),
        "recall_phishing": float(
            recall_score(y_true, y_pred, pos_label=-1, zero_division=0)
        ),
        "f1_phishing": float(
            f1_score(y_true, y_pred, pos_label=-1, zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
    }


def _validate_training_frame(frame: pd.DataFrame, name: str) -> None:
    """Pastikan himpunan punya kolom wajib, data, dan target yang sah."""
    missing = [
        column
        for column in (*FEATURE_COLUMNS, TARGET_COLUMN)
        if column not in frame.columns
    ]
    if missing:
        raise TrainError(
            f"Himpunan {name} tidak memiliki kolom wajib: {', '.join(missing)}"
        )
    if frame.empty:
        raise TrainError(f"Himpunan {name} kosong.")
    if not bool(frame[TARGET_COLUMN].isin(list(CLASSES)).all()):
        raise TrainError(f"Himpunan {name} memiliki target di luar {{-1, 1}}.")
    if name == "train" and frame[TARGET_COLUMN].nunique() < 2:
        raise TrainError(
            "Himpunan train harus memuat kedua kelas agar StratifiedKFold "
            "terdefinisi."
        )


def _rank_key(
    name: str, metrics: Mapping[str, float]
) -> tuple[float, float, int]:
    """Kunci pemilihan: F1 phishing desc, accuracy desc, urutan kandidat."""
    return (
        -round(float(metrics[SELECTION_METRIC]), _TIE_DECIMALS),
        -round(float(metrics[TIE_BREAK_METRIC]), _TIE_DECIMALS),
        CANDIDATE_ORDER.index(name),
    )


def _select_best_cv_index(cv_results: Mapping[str, Any]) -> int:
    """Indeks kombinasi dengan mean F1 phishing tertinggi, tie-break accuracy."""
    f1_values = cv_results[f"mean_test_{SCORER_F1}"]
    accuracy_values = cv_results[f"mean_test_{SCORER_ACCURACY}"]
    count = len(cv_results["params"])

    def key(index: int) -> tuple[float, float, int]:
        return (
            -round(float(f1_values[index]), _TIE_DECIMALS),
            -round(float(accuracy_values[index]), _TIE_DECIMALS),
            index,
        )

    return min(range(count), key=key)


def select_candidate(
    validation_metrics: Mapping[str, Mapping[str, float]],
) -> str:
    """Pilih kandidat berdasarkan F1 phishing validation, tie-break accuracy.

    Tie-break terakhir adalah urutan tetap :data:`CANDIDATE_ORDER`, sehingga
    baseline Dummy hanya menang bila benar-benar lebih baik (bukan seri).

    Raises:
        TrainError: mapping kosong atau berisi nama kandidat tak dikenal.
    """
    if not validation_metrics:
        raise TrainError("Tidak ada kandidat untuk dipilih.")
    unknown = [
        name for name in validation_metrics if name not in CANDIDATE_ORDER
    ]
    if unknown:
        raise TrainError(
            "Kandidat tidak dikenal: " + ", ".join(sorted(unknown))
        )
    return min(
        validation_metrics,
        key=lambda name: _rank_key(name, validation_metrics[name]),
    )


def _tune_candidate(
    name: str,
    pipeline: Pipeline,
    param_grid: dict[str, list[Any]],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_validation: pd.DataFrame,
    y_validation: pd.Series,
    config: Config,
) -> CandidateResult:
    """Tuning satu kandidat di train, lalu evaluasi konfigurasi terbaik di validation."""
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring={
            SCORER_F1: phishing_f1_scorer(),
            SCORER_ACCURACY: "accuracy",
        },
        cv=StratifiedKFold(
            n_splits=int(config.tuning.cv_folds),
            shuffle=True,
            random_state=int(config.seed),
        ),
        refit=False,
        error_score="raise",
    )
    search.fit(x_train, y_train)
    cv_results = search.cv_results_
    best_index = _select_best_cv_index(cv_results)
    best_params = dict(cv_results["params"][best_index])

    fitted = clone(pipeline).set_params(**best_params)
    fitted.fit(x_train, y_train)
    cv_metrics = {
        "f1_phishing": float(
            cv_results[f"mean_test_{SCORER_F1}"][best_index]
        ),
        "f1_phishing_std": float(
            cv_results[f"std_test_{SCORER_F1}"][best_index]
        ),
        "accuracy": float(
            cv_results[f"mean_test_{SCORER_ACCURACY}"][best_index]
        ),
        "accuracy_std": float(
            cv_results[f"std_test_{SCORER_ACCURACY}"][best_index]
        ),
    }
    validation_metrics = _classification_metrics(
        y_validation, fitted.predict(x_validation)
    )
    return CandidateResult(
        name=name,
        pipeline=fitted,
        best_params=best_params,
        grid_size=len(cv_results["params"]),
        cv_metrics=cv_metrics,
        validation_metrics=validation_metrics,
    )


def _dummy_candidate(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_validation: pd.DataFrame,
    y_validation: pd.Series,
) -> CandidateResult:
    """Baseline Dummy ``most_frequent`` tanpa grid."""
    fitted = DummyClassifier(strategy="most_frequent")
    fitted.fit(x_train, y_train)
    validation_metrics = _classification_metrics(
        y_validation, fitted.predict(x_validation)
    )
    return CandidateResult(
        name=CANDIDATE_DUMMY,
        pipeline=Pipeline([("classifier", fitted)]),
        best_params={},
        grid_size=None,
        cv_metrics=None,
        validation_metrics=validation_metrics,
    )


def _refit(candidate: CandidateResult, frame: pd.DataFrame) -> Pipeline:
    """Refit konfigurasi kandidat pada himpunan yang diberikan."""
    estimator = clone(candidate.pipeline)
    estimator.fit(frame[list(FEATURE_COLUMNS)], frame[TARGET_COLUMN])
    return estimator


def _write_joblib(path: str | Path, payload: Any) -> Path:
    """Tulis objek joblib secara atomik (berkas sementara lalu ``os.replace``)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        joblib.dump(payload, tmp_path)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def _load_joblib(path: Path, stage_hint: str = "train"):
    if not path.is_file():
        raise FileNotFoundError(
            f"Artefak tidak ditemukan: {path}. Jalankan tahap {stage_hint} "
            "terlebih dahulu."
        )
    return joblib.load(path)


def _class_distribution(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame[TARGET_COLUMN].value_counts().reindex(
        list(CLASSES), fill_value=0
    )
    return {str(int(label)): int(count) for label, count in counts.items()}


def run_train(config: Config) -> TrainResult:
    """Jalankan tahap training, tulis artefak model + ringkasan, perbarui manifest.

    Raises:
        FileNotFoundError: artefak train/validation belum ada.
        TrainError: data tidak memenuhi kontrak training.
    """
    artifacts_dir = Path(config.paths.artifacts_dir)
    train_frame, validation_frame = load_train_validation(artifacts_dir)
    _validate_training_frame(train_frame, "train")
    _validate_training_frame(validation_frame, "validation")

    x_train = train_frame[list(FEATURE_COLUMNS)]
    y_train = train_frame[TARGET_COLUMN]
    x_validation = validation_frame[list(FEATURE_COLUMNS)]
    y_validation = validation_frame[TARGET_COLUMN]

    grids = candidate_param_grids(config)
    candidates: dict[str, CandidateResult] = {
        CANDIDATE_RANDOM_FOREST: _tune_candidate(
            CANDIDATE_RANDOM_FOREST,
            build_random_forest_pipeline(config.seed),
            grids[CANDIDATE_RANDOM_FOREST],
            x_train,
            y_train,
            x_validation,
            y_validation,
            config,
        ),
        CANDIDATE_SVM: _tune_candidate(
            CANDIDATE_SVM,
            build_svm_pipeline(config.seed),
            grids[CANDIDATE_SVM],
            x_train,
            y_train,
            x_validation,
            y_validation,
            config,
        ),
        CANDIDATE_DUMMY: _dummy_candidate(
            x_train, y_train, x_validation, y_validation
        ),
    }

    selected_model = select_candidate(
        {
            name: candidate.validation_metrics
            for name, candidate in candidates.items()
        }
    )

    combined = pd.concat([train_frame, validation_frame], ignore_index=True)
    final_models = {
        name: _refit(candidate, combined)
        for name, candidate in candidates.items()
    }

    selected_model_path = _write_joblib(
        artifacts_dir / SELECTED_MODEL_FILENAME, final_models[selected_model]
    )
    rf_model_path = _write_joblib(
        artifacts_dir / RF_MODEL_FILENAME,
        final_models[CANDIDATE_RANDOM_FOREST],
    )
    svm_model_path = _write_joblib(
        artifacts_dir / SVM_MODEL_FILENAME, final_models[CANDIDATE_SVM]
    )

    best_params = {
        "selection_metric": SELECTION_METRIC,
        "tie_break_metric": TIE_BREAK_METRIC,
        "selected_model": selected_model,
        "candidates": {
            name: candidate.best_params
            for name, candidate in candidates.items()
        },
    }
    best_params_path = write_json_artifact(
        artifacts_dir / BEST_PARAMS_FILENAME, best_params
    )

    validation_metrics = {
        name: candidate.validation_metrics
        for name, candidate in candidates.items()
    }
    summary: dict[str, Any] = {
        "seed": int(config.seed),
        "cv_folds": int(config.tuning.cv_folds),
        "cv_strategy": "StratifiedKFold(shuffle=True)",
        "selected_model": selected_model,
        "best_params": {
            name: candidate.best_params
            for name, candidate in candidates.items()
        },
        "selection": {
            "metric": SELECTION_METRIC,
            "tie_break": TIE_BREAK_METRIC,
            "selected_model": selected_model,
            "validation_f1_phishing": {
                name: metrics["f1_phishing"]
                for name, metrics in validation_metrics.items()
            },
            "validation_accuracy": {
                name: metrics["accuracy"]
                for name, metrics in validation_metrics.items()
            },
        },
        "models": {
            name: {
                "best_params": candidate.best_params,
                "grid_size": candidate.grid_size,
                "cv": candidate.cv_metrics,
                "validation": candidate.validation_metrics,
                "refit_on": "train+validation",
            }
            for name, candidate in candidates.items()
        },
        "rows": {
            "train": int(len(train_frame)),
            "validation": int(len(validation_frame)),
            "train_validation": int(len(combined)),
        },
        "class_distribution": {
            "train": _class_distribution(train_frame),
            "validation": _class_distribution(validation_frame),
            "train_validation": _class_distribution(combined),
        },
        "test_read": False,
        "test_locked": True,
        "artifacts": {
            "model_selected": SELECTED_MODEL_FILENAME,
            "model_rf": RF_MODEL_FILENAME,
            "model_svm": SVM_MODEL_FILENAME,
            "best_params": BEST_PARAMS_FILENAME,
        },
    }
    summary_path = write_json_artifact(
        artifacts_dir / SUMMARY_FILENAME, summary
    )

    manifest = record_stage(
        artifacts_dir,
        stage="train",
        config=config,
        artifact_paths=[
            selected_model_path,
            rf_model_path,
            svm_model_path,
            best_params_path,
            summary_path,
        ],
        extra={
            "selected_model": selected_model,
            "selection_metric": SELECTION_METRIC,
            "tie_break": TIE_BREAK_METRIC,
            "validation": validation_metrics,
            "rows": summary["rows"],
            "cv_folds": int(config.tuning.cv_folds),
            "seed": int(config.seed),
            "test_read": False,
            "test_locked": True,
        },
    )

    return TrainResult(
        selected_model=selected_model,
        selected_model_path=selected_model_path,
        rf_model_path=rf_model_path,
        svm_model_path=svm_model_path,
        best_params_path=best_params_path,
        summary_path=summary_path,
        manifest_path=artifacts_dir / MANIFEST_FILENAME,
        summary=summary,
    )


def load_selected_model(artifacts_dir: str | Path):
    """Muat model terpilih (sudah di-refit train+validation)."""
    return _load_joblib(Path(artifacts_dir) / SELECTED_MODEL_FILENAME)


def load_rf_model(artifacts_dir: str | Path):
    """Muat model Random Forest final (refit train+validation)."""
    return _load_joblib(Path(artifacts_dir) / RF_MODEL_FILENAME)


def load_svm_model(artifacts_dir: str | Path):
    """Muat model SVM final (refit train+validation, scaler di pipeline)."""
    return _load_joblib(Path(artifacts_dir) / SVM_MODEL_FILENAME)


def load_models(artifacts_dir: str | Path) -> dict[str, Any]:
    """Muat ketiga artefak model sebagai mapping nama kandidat -> estimator."""
    return {
        CANDIDATE_RANDOM_FOREST: load_rf_model(artifacts_dir),
        CANDIDATE_SVM: load_svm_model(artifacts_dir),
        "selected": load_selected_model(artifacts_dir),
    }


def load_best_params(artifacts_dir: str | Path) -> dict[str, Any]:
    """Baca ``best_params.json`` (parameter terbaik per kandidat)."""
    return read_json_artifact(Path(artifacts_dir) / BEST_PARAMS_FILENAME)


def load_train_summary(artifacts_dir: str | Path) -> dict[str, Any]:
    """Baca ``train_summary.json`` (metrik tuning dan pemilihan)."""
    return read_json_artifact(Path(artifacts_dir) / SUMMARY_FILENAME)
