"""Tahap prediksi: profil sampel dari CSV memakai model terpilih.

Aturan (ADR 0008):

* Input adalah berkas CSV profil sampel (``config.paths.samples_csv``, default
  ``samples/profiles.csv``), bukan data yang di-hardcode di modul ini.
* Input divalidasi dengan skema fitur yang sama seperti pipeline: tepat 30
  kolom fitur (:data:`phishing.preprocess.FEATURE_COLUMNS`) dengan domain
  ``{-1, 0, 1}``, tanpa missing value, tanpa kolom fitur duplikat/tak dikenal.
  Kolom identitas profil (``profile`` atau ``name``) wajib ada. Kolom target
  ``class`` opsional; bila ada, domainnya divalidasi ``{-1, 1}`` dan dipakai
  untuk membandingkan prediksi dengan kelas acuan.
* Input wajib memuat minimal tiga profil; daftar yang lebih pendek ditolak
  agar demo tetap bermakna.
* Prediksi memakai model terpilih yang sudah di-refit train+validation
  (``artifacts/model_selected.pkl`` lewat
  :func:`phishing.train.load_selected_model`). Tahap ini tidak pernah membaca
  atau mengubah ``dataset/split/test/test.csv``; test tetap terkunci untuk
  evaluasi.

Artefak yang ditulis (semua di ``artifacts_dir``):

* ``predictions.csv`` — satu baris per profil: ``profile``, ``true_class``,
  ``predicted_code`` (``-1``/``1``), ``predicted_label``
  (``"Phishing"``/``"Legitimate"``), ``correct`` (``"yes"``/``"no"``;
  kosong bila kelas acuan tidak tersedia), dan ``phishing_score`` (0..1,
  definisi skor yang sama dengan evaluasi/ROC-AUC/AP).
* ``predict_summary.json`` — jumlah baris, path/sidik jari input, nama dan
  sumber model, penanda ``test_read``/``test_locked``, definisi skor, serta
  daftar prediksi berisi ``phishing_score`` per profil. Kunci ``rows``
  dipakai CLI untuk melaporkan jumlah profil.

Entri tahap ``predict`` juga ditambahkan ke ``artifacts/manifest.json``.

Tiga profil bawaan di ``samples/profiles.csv`` sengaja mewakili tiga kasus:

* ``Phising32Source`` — phishing yang jelas: indikator URL (IP, URL panjang,
  shortener, ``@``, redirect, prefix/suffix, subdomain) mengarah ke phishing,
  HTTPS dan fitur konten/statistik juga merugikan. Kelas acuan ``-1``.
* ``ISA`` — legitimate yang jelas: URL pendek tanpa IP/``@``/subdomain, HTTPS
  aktif, umur domain dan DNS sehat, serta konten, peringkat, dan statistik
  mendukung. Kelas acuan ``1``.
* ``phishunt`` — borderline/ambigu: URL relatif bersih dan HTTPS aktif, tetapi
  beberapa fitur konten dan statistik masih mencurigakan. Kelas acuan ``-1``;
  karena fiturnya bercampur, keputusan model dapat berbeda dari label acuan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .artifacts import sha256_file, write_csv_artifact, write_json_artifact
from .config import Config
from .manifest import config_sha256
from .evaluate import SCORE_DEFINITION, EvaluateError, phishing_scores
from .manifest import MANIFEST_FILENAME, record_stage
from .preprocess import CLASSES, FEATURE_COLUMNS, TARGET_COLUMN
from .train import SELECTED_MODEL_FILENAME, load_selected_model, load_train_summary

# Nama kolom identitas profil yang diterima pada CSV sampel.
PROFILE_COLUMNS: tuple[str, ...] = ("profile", "name")
PROFILE_ID_COLUMN = "profile"
MIN_PROFILE_ROWS = 3
PREDICTIONS_FILENAME = "predictions.csv"
SUMMARY_FILENAME = "predict_summary.json"

TRUE_CLASS_COLUMN = "true_class"
PREDICTED_CODE_COLUMN = "predicted_code"
PREDICTED_LABEL_COLUMN = "predicted_label"
CORRECT_COLUMN = "correct"
PHISHING_SCORE_COLUMN = "phishing_score"

LABELS: dict[int, str] = {-1: "Phishing", 1: "Legitimate"}

_RESULT_COLUMNS: tuple[str, ...] = (
    PROFILE_ID_COLUMN,
    TRUE_CLASS_COLUMN,
    PREDICTED_CODE_COLUMN,
    PREDICTED_LABEL_COLUMN,
    CORRECT_COLUMN,
    PHISHING_SCORE_COLUMN,
)


class PredictError(ValueError):
    """Input profil atau hasil prediksi tidak memenuhi kontrak tahap predict."""


@dataclass(frozen=True)
class PredictResult:
    """Lokasi artefak dan ringkasan yang dihasilkan tahap prediksi."""

    predictions_path: Path
    summary_path: Path
    manifest_path: Path
    summary: dict[str, Any]


def _sample_values(series: pd.Series, limit: int = 5) -> list[Any]:
    """Ambil beberapa nilai unik untuk pesan error tanpa mengubah data."""
    values = series.dropna().unique().tolist()
    sample: list[Any] = []
    for value in values[:limit]:
        sample.append(value.item() if hasattr(value, "item") else value)
    return sample


def _raise_schema_errors(errors: list[str]) -> None:
    if errors:
        raise PredictError(
            "Validasi skema profil sampel gagal:\n  - " + "\n  - ".join(errors)
        )


def validate_profile_frame(frame: pd.DataFrame) -> str:
    """Validasi skema profil sampel dan kembalikan nama kolom identitas.

    Aturan: tepat 30 kolom fitur dengan domain ``{-1, 0, 1}``, tanpa missing
    value, tanpa kolom duplikat/tak dikenal; satu kolom identitas ``profile``
    atau ``name`` wajib ada; target ``class`` opsional tetapi bila ada harus
    berdomain ``{-1, 1}``.

    Returns:
        Nama kolom identitas profil yang ditemukan (``profile`` atau ``name``).

    Raises:
        PredictError: bila satu atau lebih aturan skema dilanggar.
    """
    errors: list[str] = []

    duplicated = frame.columns[frame.columns.duplicated()].tolist()
    if duplicated:
        errors.append("nama kolom duplikat: " + ", ".join(map(str, duplicated)))

    identifier_columns = [
        column for column in PROFILE_COLUMNS if column in frame.columns
    ]
    if not identifier_columns:
        errors.append(
            "kolom identitas profil hilang: sertakan kolom 'profile' atau 'name'"
        )
    elif len(identifier_columns) > 1:
        errors.append(
            "kolom identitas profil ambigu: gunakan hanya salah satu dari "
            "'profile' atau 'name'"
        )

    missing_columns = [
        column for column in FEATURE_COLUMNS if column not in frame.columns
    ]
    if missing_columns:
        errors.append("kolom fitur wajib hilang: " + ", ".join(missing_columns))

    allowed_columns = set(FEATURE_COLUMNS) | set(PROFILE_COLUMNS) | {TARGET_COLUMN}
    unknown_columns = [
        str(column) for column in frame.columns if column not in allowed_columns
    ]
    if unknown_columns:
        errors.append("kolom tidak dikenal: " + ", ".join(unknown_columns))

    if errors:
        _raise_schema_errors(errors)

    if frame.empty:
        raise PredictError(
            "Validasi skema profil sampel gagal:\n  - data profil kosong"
        )

    identifier = identifier_columns[0]
    has_target = TARGET_COLUMN in frame.columns
    checked_columns = [*FEATURE_COLUMNS, identifier]
    if has_target:
        checked_columns.append(TARGET_COLUMN)

    missing_values = {
        column: int(frame[column].isna().sum())
        for column in checked_columns
        if frame[column].isna().any()
    }
    if missing_values:
        detail = ", ".join(
            f"{column}={count}" for column, count in missing_values.items()
        )
        errors.append(f"missing value ditemukan: {detail}")

    for column in FEATURE_COLUMNS:
        series = frame[column]
        invalid_mask = series.notna() & ~series.isin([-1, 0, 1])
        if invalid_mask.any():
            samples = _sample_values(series[invalid_mask])
            errors.append(
                f"domain fitur '{column}' di luar {{-1, 0, 1}}: "
                f"{int(invalid_mask.sum())} baris, contoh {samples}"
            )

    if has_target:
        target = frame[TARGET_COLUMN]
        invalid_target = target.notna() & ~target.isin(list(CLASSES))
        if invalid_target.any():
            samples = _sample_values(target[invalid_target])
            errors.append(
                f"domain target '{TARGET_COLUMN}' di luar {{-1, 1}}: "
                f"{int(invalid_target.sum())} baris, contoh {samples}"
            )

    identifiers = frame[identifier]
    blank_identifiers = identifiers.isna() | (
        identifiers.astype(str).str.strip() == ""
    )
    if blank_identifiers.any():
        errors.append(
            f"identitas profil '{identifier}' kosong: "
            f"{int(blank_identifiers.sum())} baris"
        )

    _raise_schema_errors(errors)
    return identifier


def load_profile_frame(path: str | Path) -> pd.DataFrame:
    """Baca berkas CSV profil sampel.

    Raises:
        FileNotFoundError: berkas profil tidak ditemukan.
        PredictError: berkas kosong atau bukan CSV yang valid.
    """
    profile_path = Path(path)
    if not profile_path.is_file():
        raise FileNotFoundError(f"Berkas profil sampel tidak ditemukan: {profile_path}")
    try:
        return pd.read_csv(profile_path)
    except pd.errors.EmptyDataError as exc:
        raise PredictError(f"Berkas profil sampel kosong: {profile_path}") from exc
    except pd.errors.ParserError as exc:
        raise PredictError(
            f"Berkas profil sampel tidak bisa dibaca sebagai CSV: {profile_path}: {exc}"
        ) from exc


def _selected_model_name(artifacts_dir: Path, model: Any) -> str:
    """Nama model terpilih dari ``train_summary.json`` atau dari estimator."""
    try:
        summary = load_train_summary(artifacts_dir)
    except (OSError, ValueError, KeyError, TypeError):
        summary = None
    if isinstance(summary, dict):
        name = summary.get("selected_model")
        if not isinstance(name, str) or not name:
            selection = summary.get("selection")
            if isinstance(selection, dict):
                name = selection.get("selected_model")
        if isinstance(name, str) and name:
            return name

    named_steps = getattr(model, "named_steps", None)
    estimator = (
        named_steps.get("classifier", model)
        if isinstance(named_steps, dict)
        else model
    )
    class_names = {
        "RandomForestClassifier": "random_forest",
        "SVC": "svm",
        "DummyClassifier": "dummy",
    }
    estimator_name = type(estimator).__name__
    return class_names.get(estimator_name, estimator_name)


def _format_predict_log_entry(summary: dict[str, Any]) -> str:
    """Format satu blok Markdown untuk catatan eksekusi prediksi."""
    lines = [
        "# Catatan eksekusi prediksi",
        "",
        f"- Waktu eksekusi: {summary['executed_at']}",
        f"- Konfigurasi: `{summary['config_sha256']}`",
        f"- Sumber profil: `{summary['input_path']}` ({summary['rows']} baris, "
        f"sha256 `{summary['input_sha256'][:12]}…`)",
        f"- Model: `{summary['model_name']}` (dari `{summary['model_source']}`)",
        f"- Test: terkunci (test_read={summary['test_read']}, "
        f"test_locked={summary['test_locked']})",
    ]
    if summary.get("has_true_class"):
        lines.append(
            f"- Benar: {summary['correct_count']} dari {summary['rows']} "
            f"(accuracy {summary['accuracy']:.4f})"
        )
    lines += [
        "",
        "| Profil | Kelas acuan | Prediksi | Skor phishing | Benar? |",
        "|---|---|---|---|---|",
    ]
    for entry in summary["predictions"]:
        true_class = entry["true_class"]
        true_label = "" if true_class is None else str(true_class)
        correct = "" if entry["correct"] is None else str(entry["correct"])
        lines.append(
            f"| {entry['profile']} | {true_label} | {entry['predicted_label']} "
            f"({entry['predicted_code']}) | {entry['phishing_score']:.4f} | "
            f"{correct} |"
        )
    lines += [
        "",
        f"Hash hasil artefak (predict_summary.json): "
        f"`{summary.get('result_hash', '-')}`",
    ]
    return "\n".join(lines) + "\n"


def _write_predict_note(
    log_dir: Path, summary: dict[str, Any], executed_at: datetime
) -> Path:
    """Tulis catatan eksekusi prediksi satu berkas per tanggal (UTC)."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"predict-{executed_at.date().isoformat()}.md"
    entry = _format_predict_log_entry(summary)
    if log_path.exists():
        existing = log_path.read_text(encoding="utf-8").rstrip("\n")
        text = existing + "\n\n---\n\n" + entry
    else:
        text = entry
    log_path.write_text(text, encoding="utf-8")
    return log_path


def run_predict(config: Config) -> PredictResult:
    """Jalankan tahap prediksi profil sampel, tulis artefak + manifest.

    Raises:
        FileNotFoundError: berkas profil atau model terpilih tidak ditemukan.
        PredictError: input profil tidak valid atau model mengeluarkan label
            di luar ``{-1, 1}``.
    """
    artifacts_dir = Path(config.paths.artifacts_dir)
    samples_path = Path(config.paths.samples_csv)

    frame = load_profile_frame(samples_path)
    input_sha256_before = sha256_file(samples_path)
    identifier = validate_profile_frame(frame)
    if len(frame) < MIN_PROFILE_ROWS:
        raise PredictError(
            f"Berkas profil sampel harus memuat minimal {MIN_PROFILE_ROWS} "
            f"baris; ditemukan {len(frame)} baris: {samples_path}"
        )

    model_path = artifacts_dir / SELECTED_MODEL_FILENAME
    model = load_selected_model(artifacts_dir)
    model_name = _selected_model_name(artifacts_dir, model)

    features = frame.loc[:, list(FEATURE_COLUMNS)]
    predicted_codes = [int(value) for value in model.predict(features)]
    invalid_predictions = sorted(
        {code for code in predicted_codes if code not in CLASSES}
    )
    if invalid_predictions:
        raise PredictError(
            "Model terpilih mengeluarkan label di luar {-1, 1}: "
            + ", ".join(map(str, invalid_predictions))
        )
    try:
        raw_scores = phishing_scores(model, features)
    except EvaluateError as exc:
        raise PredictError(str(exc)) from exc
    scores = [float(value) for value in raw_scores]
    if len(scores) != len(predicted_codes):
        raise PredictError(
            "Jumlah skor phishing tidak sama dengan jumlah profil."
        )
    if any(not math.isfinite(score) or not 0.0 <= score <= 1.0 for score in scores):
        raise PredictError("Skor phishing model terpilih berada di luar rentang 0..1.")

    has_target = TARGET_COLUMN in frame.columns
    profile_ids = frame[identifier].astype(str).tolist()
    true_classes: list[Any] = []
    correctness: list[Any] = []
    prediction_entries: list[dict[str, Any]] = []

    for index, profile_id in enumerate(profile_ids):
        predicted_code = predicted_codes[index]
        predicted_label = LABELS[predicted_code]
        if has_target:
            true_class: Any = int(frame[TARGET_COLUMN].iloc[index])
            correct = "yes" if true_class == predicted_code else "no"
        else:
            true_class = None
            correct = None
        true_classes.append(true_class if true_class is not None else "")
        correctness.append(correct if correct is not None else "")
        prediction_entries.append(
            {
                "profile": profile_id,
                "true_class": true_class,
                "predicted_code": predicted_code,
                "predicted_label": predicted_label,
                "correct": correct,
                "phishing_score": scores[index],
            }
        )

    predictions = pd.DataFrame(
        {
            PROFILE_ID_COLUMN: profile_ids,
            TRUE_CLASS_COLUMN: true_classes,
            PREDICTED_CODE_COLUMN: predicted_codes,
            PREDICTED_LABEL_COLUMN: [LABELS[code] for code in predicted_codes],
            CORRECT_COLUMN: correctness,
            PHISHING_SCORE_COLUMN: scores,
        },
        columns=list(_RESULT_COLUMNS),
    )

    summary: dict[str, Any] = {
        "rows": int(len(frame)),
        "input_path": str(samples_path),
        "input_sha256": input_sha256_before,
        "profile_column": identifier,
        "has_true_class": has_target,
        "model": {
            "name": model_name,
            "source": SELECTED_MODEL_FILENAME,
            "path": str(model_path),
        },
        "model_name": model_name,
        "model_source": SELECTED_MODEL_FILENAME,
        "score_definition": SCORE_DEFINITION,
        "test_read": False,
        "test_locked": True,
        "predictions": prediction_entries,
    }
    if has_target:
        correct_count = sum(
            1 for entry in prediction_entries if entry["correct"] == "yes"
        )
        summary["correct_count"] = int(correct_count)
        summary["accuracy"] = float(correct_count / len(prediction_entries))

    input_sha256_after = sha256_file(samples_path)
    if input_sha256_after != input_sha256_before:
        raise RuntimeError(f"Berkas profil berubah selama prediksi: {samples_path}")

    predictions_path = artifacts_dir / PREDICTIONS_FILENAME
    summary_path = artifacts_dir / SUMMARY_FILENAME
    write_csv_artifact(predictions_path, predictions)
    executed_at = datetime.now(timezone.utc)
    summary["executed_at"] = executed_at.isoformat(timespec="seconds")
    summary["config_sha256"] = config_sha256(config)
    if config.paths.log_dir is not None:
        summary["log_path"] = str(
            Path(config.paths.log_dir)
            / f"predict-{executed_at.date().isoformat()}.md"
        )
    result_hash = sha256_file(write_json_artifact(summary_path, summary))
    summary["result_hash"] = result_hash
    summary_path = write_json_artifact(summary_path, summary)
    if config.paths.log_dir is not None:
        _write_predict_note(Path(config.paths.log_dir), summary, executed_at)

    manifest = record_stage(
        artifacts_dir,
        stage="predict",
        config=config,
        artifact_paths=[predictions_path, summary_path],
        extra={
            "rows": summary["rows"],
            "input_path": summary["input_path"],
            "model": model_name,
            "model_source": SELECTED_MODEL_FILENAME,
            "test_read": False,
            "predictions": prediction_entries,
        },
    )

    return PredictResult(
        predictions_path=predictions_path,
        summary_path=summary_path,
        manifest_path=artifacts_dir / MANIFEST_FILENAME,
        summary=summary,
    )
