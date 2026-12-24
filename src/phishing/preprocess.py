"""Tahap preprocessing: validasi data mentah dan dedupe pola fitur.

Aturan (ADR 0001):

* Data mentah tidak pernah diubah; hanya dibaca.
* Kolom ``Index`` dibuang bila ada.
* Satu pola fitur (30 nilai fitur, tanpa label) menjadi satu baris data bersih.
* Label data bersih adalah suara terbanyak pada pola tersebut.
* Pola yang suaranya seri dibuang dan jumlahnya dicatat.

Artefak yang ditulis: ``preprocessed.csv`` di direktori data mentah (data
bersih; default ``dataset/preprocessed.csv``) dan ``artifacts/preprocess_summary.json``
(ringkasan), lalu entri tahap ``preprocess`` ditambahkan ke
``artifacts/manifest.json``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .artifacts import sha256_file, write_csv_artifact, write_json_artifact
from .config import Config
from .manifest import MANIFEST_FILENAME, config_sha256, record_stage

INDEX_COLUMN = "Index"
TARGET_COLUMN = "class"
CLASSES = (-1, 1)

# Urutan mengikuti header dataset mentah. Kolom inilah yang membentuk pola fitur.
FEATURE_COLUMNS: tuple[str, ...] = (
    "UsingIP",
    "LongURL",
    "ShortURL",
    "Symbol@",
    "Redirecting//",
    "PrefixSuffix-",
    "SubDomains",
    "HTTPS",
    "DomainRegLen",
    "Favicon",
    "NonStdPort",
    "HTTPSDomainURL",
    "RequestURL",
    "AnchorURL",
    "LinksInScriptTags",
    "ServerFormHandler",
    "InfoEmail",
    "AbnormalURL",
    "WebsiteForwarding",
    "StatusBarCust",
    "DisableRightClick",
    "UsingPopupWindow",
    "IframeRedirection",
    "AgeofDomain",
    "DNSRecording",
    "WebsiteTraffic",
    "PageRank",
    "GoogleIndex",
    "LinksPointingToPage",
    "StatsReport",
)
REQUIRED_COLUMNS: tuple[str, ...] = FEATURE_COLUMNS + (TARGET_COLUMN,)
ALLOWED_COLUMNS: tuple[str, ...] = REQUIRED_COLUMNS + (INDEX_COLUMN,)

CLEAN_DATA_FILENAME = "preprocessed.csv"
SUMMARY_FILENAME = "preprocess_summary.json"


def _format_log_entry(summary: dict[str, Any]) -> str:
    """Format satu blok Markdown untuk catatan eksekusi preprocess."""
    distribution = summary["class_distribution"]
    columns = [
        ("Baris mentah", summary["rows_raw"]),
        ("Pola fitur unik", summary["patterns_raw"]),
        ("Baris duplikat", summary["duplicate_rows"]),
        ("Pola konflik", summary["conflict_patterns"]),
        ("Pola seri", summary["tie_patterns"]),
        ("Baris bersih", summary["rows_clean"]),
        ("Phishing (-1)", distribution["-1"]),
        ("Legitimate (1)", distribution["1"]),
        ("SHA-256 data mentah", f"`{summary['raw_data_sha256']}`"),
    ]
    lines = [
        "# Catatan eksekusi preprocess",
        "",
        f"- Waktu eksekusi: {summary['executed_at']}",
        f"- Konfigurasi: `{summary['config_sha256']}`",
        "",
        "| Ukuran | Nilai |",
        "|---|---|",
    ]
    lines += [f"| {label} | {value} |" for label, value in columns]
    if summary.get("result_hash"):
        lines += [
            "",
            f"Hash hasil artefak (preprocessed.csv): `{summary['result_hash']}`",
        ]
    return "\n".join(lines) + "\n"


def _write_preprocess_note(
    log_dir: Path, summary: dict[str, Any], executed_at: datetime
) -> Path:
    """Tulis catatan eksekusi preprocess satu berkas per tanggal (UTC).

    Run pada tanggal yang sama menambah blok baru di akhir berkas; run pada
    tanggal berikutnya membuat berkas baru sehingga tidak ada berkas monolitik.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"preprocess-{executed_at.date().isoformat()}.md"
    entry = _format_log_entry(summary)
    if log_path.exists():
        existing = log_path.read_text(encoding="utf-8").rstrip("\n")
        # Pisahkan blok lama dan baru dengan garis horizontal.
        text = existing + "\n\n---\n\n" + entry
    else:
        text = entry
    log_path.write_text(text, encoding="utf-8")
    return log_path


class SchemaError(ValueError):
    """Skema data mentah tidak memenuhi kontrak preprocessing."""


@dataclass(frozen=True)
class PreprocessResult:
    """Lokasi artefak dan ringkasan yang dihasilkan tahap preprocessing."""

    clean_data_path: Path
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


def validate_schema(frame: pd.DataFrame) -> None:
    """Validasi skema data mentah.

    Memeriksa kolom wajib, kolom tak dikenal, missing value, domain fitur
    ``{-1, 0, 1}``, dan domain target ``{-1, 1}``. Semua pelanggaran
    dikumpulkan lalu dilempar sebagai satu ``SchemaError`` dengan pesan jelas.

    Raises:
        SchemaError: bila satu atau lebih aturan skema dilanggar.
    """
    errors: list[str] = []

    duplicated = frame.columns[frame.columns.duplicated()].tolist()
    if duplicated:
        errors.append("nama kolom duplikat: " + ", ".join(map(str, duplicated)))

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing_columns:
        errors.append("kolom wajib hilang: " + ", ".join(missing_columns))

    unknown_columns = [
        str(column) for column in frame.columns if column not in ALLOWED_COLUMNS
    ]
    if unknown_columns:
        errors.append("kolom tidak dikenal: " + ", ".join(unknown_columns))

    if missing_columns or unknown_columns or duplicated:
        raise SchemaError("Validasi skema data mentah gagal:\n  - " + "\n  - ".join(errors))

    if frame.empty:
        raise SchemaError("Validasi skema data mentah gagal:\n  - data mentah kosong")

    missing_values = {
        column: int(frame[column].isna().sum())
        for column in REQUIRED_COLUMNS
        if frame[column].isna().any()
    }
    if missing_values:
        detail = ", ".join(f"{column}={count}" for column, count in missing_values.items())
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

    target = frame[TARGET_COLUMN]
    invalid_target = target.notna() & ~target.isin(list(CLASSES))
    if invalid_target.any():
        samples = _sample_values(target[invalid_target])
        errors.append(
            f"domain target '{TARGET_COLUMN}' di luar {{-1, 1}}: "
            f"{int(invalid_target.sum())} baris, contoh {samples}"
        )

    if errors:
        raise SchemaError("Validasi skema data mentah gagal:\n  - " + "\n  - ".join(errors))


def _class_distribution(labels: pd.Series) -> dict[str, int]:
    counts = labels.value_counts().reindex(list(CLASSES), fill_value=0)
    return {str(int(label)): int(count) for label, count in counts.items()}


def dedupe_patterns(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Dedupe pola fitur dengan label suara terbanyak.

    Args:
        frame: data mentah yang sudah lolos :func:`validate_schema` (kolom
            ``Index`` boleh masih ada; kolom itu diabaikan).

    Returns:
        ``(clean_frame, summary)``. ``clean_frame`` berkolom 30 fitur +
        ``class``, satu baris per pola fitur yang tidak seri, terurut menurut
        nilai fitur. ``summary`` memuat jumlah baris/pola/duplikat, pola
        konflik, pola seri, dan distribusi kelas.
    """
    working = frame[list(FEATURE_COLUMNS) + [TARGET_COLUMN]]
    grouped = working.groupby(
        list(FEATURE_COLUMNS), sort=True, dropna=False
    )[TARGET_COLUMN]
    counts = grouped.value_counts().unstack(fill_value=0)
    counts = counts.reindex(columns=list(CLASSES), fill_value=0)

    patterns = counts.index.to_frame(index=False)
    positives = counts[1].to_numpy()
    negatives = counts[-1].to_numpy()
    tie_mask = positives == negatives
    keep_mask = ~tie_mask
    labels = np.where(positives > negatives, 1, -1)

    clean = patterns.loc[keep_mask].reset_index(drop=True)
    clean[TARGET_COLUMN] = labels[keep_mask]
    clean = clean.astype({column: int for column in FEATURE_COLUMNS + (TARGET_COLUMN,)})

    summary: dict[str, Any] = {
        "rows_raw": int(len(working)),
        "patterns_raw": int(len(counts)),
        "duplicate_rows": int(len(working) - len(counts)),
        "conflict_patterns": int(((positives > 0) & (negatives > 0)).sum()),
        "tie_patterns": int(tie_mask.sum()),
        "rows_clean": int(len(clean)),
        "class_distribution": _class_distribution(clean[TARGET_COLUMN]),
        "raw_class_distribution": _class_distribution(working[TARGET_COLUMN]),
    }
    return clean, summary


def run_preprocess(config: Config) -> PreprocessResult:
    """Jalankan tahap preprocessing dan tulis artefak + manifest.

    Data bersih ditulis di samping data mentah (direktori ``raw_data`` sebagai
    ``preprocessed.csv``); ringkasan, log, dan manifest tetap di
    ``artifacts_dir``.

    Raises:
        FileNotFoundError: berkas data mentah tidak ditemukan.
        SchemaError: skema data mentah tidak valid.
    """
    raw_path = Path(config.paths.raw_data)
    if not raw_path.is_file():
        raise FileNotFoundError(f"Data mentah tidak ditemukan: {raw_path}")

    raw_sha256_before = sha256_file(raw_path)
    frame = pd.read_csv(raw_path)
    validate_schema(frame)

    if INDEX_COLUMN in frame.columns:
        frame = frame.drop(columns=[INDEX_COLUMN])

    clean, summary = dedupe_patterns(frame)

    raw_sha256_after = sha256_file(raw_path)
    if raw_sha256_before != raw_sha256_after:
        raise RuntimeError(
            f"Data mentah berubah selama preprocessing: {raw_path}"
        )

    summary["raw_data_path"] = str(raw_path)
    summary["raw_data_sha256"] = raw_sha256_before

    artifacts_dir = Path(config.paths.artifacts_dir)
    clean_data_path = Path(config.paths.raw_data).parent / CLEAN_DATA_FILENAME
    summary_path = artifacts_dir / SUMMARY_FILENAME
    write_csv_artifact(clean_data_path, clean)
    executed_at = datetime.now(timezone.utc)
    summary["executed_at"] = executed_at.isoformat(timespec="seconds")
    summary["result_hash"] = sha256_file(clean_data_path)
    summary["config_sha256"] = config_sha256(config)
    write_json_artifact(summary_path, summary)

    if config.paths.log_dir is not None:
        log_path = _write_preprocess_note(Path(config.paths.log_dir), summary, executed_at)
        summary["log_path"] = str(log_path)
        write_json_artifact(summary_path, summary)

    record_stage(
        artifacts_dir,
        stage="preprocess",
        config=config,
        artifact_paths=[clean_data_path, summary_path],
    )
    return PreprocessResult(
        clean_data_path=clean_data_path,
        summary_path=summary_path,
        manifest_path=artifacts_dir / MANIFEST_FILENAME,
        summary=summary,
    )
