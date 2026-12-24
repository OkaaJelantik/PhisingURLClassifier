"""Tahap split: pembagian terstratifikasi data bersih 70/15/15.

Aturan (ADR 0002):

* Input adalah artefak data bersih ``preprocessed.csv`` di direktori data mentah
  (default ``dataset/preprocessed.csv``) hasil preprocessing; data mentah tidak
  disentuh.
* Data bersih dibagi menjadi train, validation, dan test dengan rasio dari
  konfigurasi dan seed tetap.
* Pembagian terstratifikasi: proporsi kelas ``-1``/``1`` di setiap himpunan
  mengikuti distribusi data bersih.
* Setiap pola fitur hanya muncul di satu himpunan; karena data bersih sudah
  dedupe, pembagian baris tanpa tumpang tindih sudah menjaminnya.
* Deterministik: seed dan data yang sama menghasilkan pembagian identik.

Test terkunci: artefak ``test.csv`` hanya boleh dibaca tahap evaluasi akhir
(``python -m phishing evaluate``). Tahap training hanya memakai ``train.csv``
dan ``validation.csv``; modul ini menyediakan :func:`load_train_validation`
dan :func:`load_test` agar batas itu eksplisit di kode.

Artefak yang ditulis: ``dataset/split/train/train.csv``,
``dataset/split/validation/validation.csv``, ``dataset/split/test/test.csv``
(masing-masing 30 fitur + ``class``; direktori ``dataset/split`` berada di
samping data mentah), ``artifacts/split_summary.json``, dan log eksekusi
per tanggal ``artifacts/log/split-YYYY-MM-DD.md``; entri tahap ``split``
ditambahkan ke ``artifacts/manifest.json``.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .artifacts import (
    read_csv_artifact,
    sha256_file,
    write_csv_artifact,
    write_json_artifact,
)
from .config import Config
from .manifest import MANIFEST_FILENAME, config_sha256, record_stage
from .preprocess import (
    CLASSES,
    CLEAN_DATA_FILENAME,
    FEATURE_COLUMNS,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
)

TRAIN_FILENAME = "train.csv"
VALIDATION_FILENAME = "validation.csv"
TEST_FILENAME = "test.csv"
SUMMARY_FILENAME = "split_summary.json"
SPLIT_DIRNAME = "split"
SPLIT_SUBDIRS = ("train", "validation", "test")

MIN_ROWS = 3
_RATIO_TOLERANCE = 1e-9
_SET_NAMES = ("train", "validation", "test")


def split_dir_for(config: Config) -> Path:
    """Direktori keluaran split: ``<dir data mentah>/split``."""
    return Path(config.paths.raw_data).parent / SPLIT_DIRNAME


def split_paths_for(config: Config) -> dict[str, Path]:
    """Lokasi ketiga berkas split untuk sebuah konfigurasi.

    Berkas split ditulis di direktori ``split`` yang sejajar dengan data mentah
    (``<dir data mentah>/split``), sama seperti data bersih yang ditulis di
    samping data mentah.
    """
    base = split_dir_for(config)
    return {
        "train": base / "train" / TRAIN_FILENAME,
        "validation": base / "validation" / VALIDATION_FILENAME,
        "test": base / "test" / TEST_FILENAME,
    }


class SplitError(ValueError):
    """Data bersih tidak memenuhi kontrak tahap split."""


@dataclass(frozen=True)
class SplitData:
    """Tiga himpunan hasil split data bersih."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


@dataclass(frozen=True)
class SplitResult:
    """Lokasi artefak dan ringkasan yang dihasilkan tahap split."""

    train_path: Path
    validation_path: Path
    test_path: Path
    summary_path: Path
    manifest_path: Path
    summary: dict[str, Any]


def validate_clean_data(frame: pd.DataFrame) -> None:
    """Validasi skema artefak data bersih sebelum dibagi.

    Memeriksa kolom tepat 30 fitur + ``class``, tidak ada missing value,
    domain fitur ``{-1, 0, 1}``, domain target ``{-1, 1}``, dan tidak ada pola
    fitur duplikat.

    Raises:
        SplitError: bila satu atau lebih aturan dilanggar.
    """
    errors: list[str] = []

    duplicated_columns = frame.columns[frame.columns.duplicated()].tolist()
    if duplicated_columns:
        errors.append("nama kolom duplikat: " + ", ".join(map(str, duplicated_columns)))

    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in frame.columns
    ]
    if missing_columns:
        errors.append("kolom wajib hilang: " + ", ".join(missing_columns))

    unknown_columns = [
        str(column) for column in frame.columns if column not in REQUIRED_COLUMNS
    ]
    if unknown_columns:
        errors.append("kolom tidak dikenal: " + ", ".join(unknown_columns))

    if missing_columns or unknown_columns or duplicated_columns:
        raise SplitError(
            "Validasi data bersih gagal:\n  - " + "\n  - ".join(errors)
        )

    if frame.empty:
        raise SplitError("Validasi data bersih gagal:\n  - data bersih kosong")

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
            errors.append(
                f"domain fitur '{column}' di luar {{-1, 0, 1}}: "
                f"{int(invalid_mask.sum())} baris"
            )

    target = frame[TARGET_COLUMN]
    invalid_target = target.notna() & ~target.isin(list(CLASSES))
    if invalid_target.any():
        errors.append(
            f"domain target '{TARGET_COLUMN}' di luar {{-1, 1}}: "
            f"{int(invalid_target.sum())} baris"
        )

    if errors:
        raise SplitError(
            "Validasi data bersih gagal:\n  - " + "\n  - ".join(errors)
        )

    duplicate_patterns = int(frame.duplicated(subset=list(FEATURE_COLUMNS)).sum())
    if duplicate_patterns:
        raise SplitError(
            f"Data bersih memiliki {duplicate_patterns} baris dengan pola fitur "
            "duplikat; jalankan ulang tahap preprocess."
        )


def _apportion(n: int, ratios: Sequence[float]) -> list[int]:
    """Bagi ``n`` item ke beberapa himpunan menurut ``ratios`` (metode sisa terbesar)."""
    quotas = [n * ratio for ratio in ratios]
    counts = [math.floor(quota) for quota in quotas]
    remainder = n - sum(counts)
    order = sorted(
        range(len(ratios)), key=lambda index: (-(quotas[index] - counts[index]), index)
    )
    for index in order[:remainder]:
        counts[index] += 1
    return counts


def _pop_for_empty(bucket: list[int], labels: np.ndarray) -> int:
    """Ambil satu indeks dari ``bucket``; utamakan kelas yang masih punya sisa."""
    class_counts = Counter(int(labels[index]) for index in bucket)
    for position in range(len(bucket) - 1, -1, -1):
        if class_counts[int(labels[bucket[position]])] > 1:
            return bucket.pop(position)
    return bucket.pop()


def _stratified_indices(
    labels: np.ndarray, ratios: tuple[float, float, float], seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tentukan indeks train/validation/test secara terstratifikasi dan deterministik."""
    rng = np.random.default_rng(seed)
    buckets: list[list[int]] = [[], [], []]

    for label in sorted(np.unique(labels).tolist()):
        class_indices = np.flatnonzero(labels == label)
        rng.shuffle(class_indices)
        counts = _apportion(len(class_indices), ratios)
        start = 0
        for bucket, count in zip(buckets, counts):
            bucket.extend(class_indices[start : start + count].tolist())
            start += count

    # Fixture kecil bisa membuat satu himpunan kosong karena pembulatan.
    # Geser satu baris dari himpunan terbesar agar ketiganya terisi bila data cukup.
    for _ in range(len(buckets)):
        empties = [index for index, bucket in enumerate(buckets) if not bucket]
        if not empties:
            break
        moved = False
        for empty in empties:
            donors = [
                index for index, bucket in enumerate(buckets) if len(bucket) > 1
            ]
            if not donors:
                break
            donor = max(donors, key=lambda index: len(buckets[index]))
            buckets[empty].append(_pop_for_empty(buckets[donor], labels))
            moved = True
        if not moved:
            break

    if any(not bucket for bucket in buckets):
        raise SplitError(
            "Data bersih tidak bisa dibagi menjadi train, validation, dan test "
            "yang semuanya tidak kosong."
        )

    return tuple(  # type: ignore[return-value]
        np.array(sorted(bucket), dtype=int) for bucket in buckets
    )


def stratified_split(
    frame: pd.DataFrame,
    *,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
    seed: int,
) -> SplitData:
    """Bagi data bersih menjadi train/validation/test terstratifikasi.

    Setiap pola fitur hanya masuk ke satu himpunan. Urutan baris di dalam tiap
    himpunan mengikuti urutan data bersih agar artefak stabil.

    Raises:
        SplitError: data bersih tidak valid, terlalu kecil, atau rasio tidak sah.
    """
    validate_clean_data(frame)
    ratios = (float(train_ratio), float(validation_ratio), float(test_ratio))
    if any(ratio <= 0 for ratio in ratios):
        raise SplitError("Semua rasio split harus lebih besar dari 0.")
    if abs(sum(ratios) - 1.0) > _RATIO_TOLERANCE:
        raise SplitError("Jumlah rasio split harus 1.0.")
    if len(frame) < MIN_ROWS:
        raise SplitError(
            f"Data bersih minimal {MIN_ROWS} baris agar train, validation, dan "
            f"test tidak kosong (ditemukan {len(frame)})."
        )

    ordered = frame.loc[:, list(REQUIRED_COLUMNS)].reset_index(drop=True)
    labels = ordered[TARGET_COLUMN].to_numpy()
    train_indices, validation_indices, test_indices = _stratified_indices(
        labels, ratios, int(seed)
    )
    return SplitData(
        train=ordered.iloc[train_indices].reset_index(drop=True),
        validation=ordered.iloc[validation_indices].reset_index(drop=True),
        test=ordered.iloc[test_indices].reset_index(drop=True),
    )


def _class_distribution(labels: pd.Series) -> dict[str, int]:
    counts = labels.value_counts().reindex(list(CLASSES), fill_value=0)
    return {str(int(label)): int(count) for label, count in counts.items()}


def _format_split_log_entry(summary: dict[str, Any], config: Config) -> str:
    """Format satu blok Markdown untuk catatan eksekusi split."""
    distribution = summary["class_distribution"]
    rows = summary["rows"]
    ratios = summary["ratios"]
    lines = [
        "# Catatan eksekusi split",
        "",
        f"- Waktu eksekusi: {summary['executed_at']}",
        f"- Konfigurasi: `{summary['config_sha256']}`",
        f"- Sumber: `{summary['source_path']}` "
        f"({summary['rows_clean']} baris, sha256 `{summary['source_sha256'][:12]}…`)",
        f"- Seed: {summary['seed']}",
        f"- Rasio: train {ratios['train']}, validation {ratios['validation']}, "
        f"test {ratios['test']}",
        "",
        "| Himpunan | Baris | Phishing (-1) | Legitimate (1) | Berkas |",
        "|---|---|---|---|---|",
    ]
    for name in _SET_NAMES:
        dist = distribution[name]
        lines.append(
            f"| {name} | {rows[name]} | {dist['-1']} | {dist['1']} | "
            f"`{summary['paths'][name]}` |"
        )
    lines += [
        "",
        f"Hash hasil artefak (sha256 split_summary): `{config_sha256(config)}`",
    ]
    return "\n".join(lines) + "\n"


def _write_split_note(
    log_dir: Path, summary: dict[str, Any], config: Config, executed_at: datetime
) -> Path:
    """Tulis catatan eksekusi split satu berkas per tanggal (UTC).

    Run pada tanggal yang sama menambah blok baru di akhir berkas; run pada
    tanggal berikutnya membuat berkas baru ``split-YYYY-MM-DD.md``.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"split-{executed_at.date().isoformat()}.md"
    entry = _format_split_log_entry(summary, config)
    if log_path.exists():
        existing = log_path.read_text(encoding="utf-8").rstrip("\n")
        text = existing + "\n\n---\n\n" + entry
    else:
        text = entry
    log_path.write_text(text, encoding="utf-8")
    return log_path


def run_split(config: Config) -> SplitResult:
    """Jalankan tahap split dan tulis artefak + manifest.

    Raises:
        FileNotFoundError: artefak data bersih belum ada.
        SplitError: data bersih tidak valid atau tidak bisa dibagi.
    """
    artifacts_dir = Path(config.paths.artifacts_dir)
    clean_path = Path(config.paths.raw_data).parent / CLEAN_DATA_FILENAME
    if not clean_path.is_file():
        raise FileNotFoundError(
            f"Data bersih tidak ditemukan: {clean_path}. "
            "Jalankan tahap preprocess terlebih dahulu."
        )

    clean = read_csv_artifact(clean_path)
    split = stratified_split(
        clean,
        train_ratio=config.split.train,
        validation_ratio=config.split.validation,
        test_ratio=config.split.test,
        seed=config.seed,
    )

    ratios = {
        "train": float(config.split.train),
        "validation": float(config.split.validation),
        "test": float(config.split.test),
    }
    frames = {
        "train": split.train,
        "validation": split.validation,
        "test": split.test,
    }
    rows = {name: int(len(frame)) for name, frame in frames.items()}
    class_distribution = {
        name: _class_distribution(frame[TARGET_COLUMN])
        for name, frame in frames.items()
    }
    split_dir = split_dir_for(config)
    paths = {
        "train": split_dir / "train" / TRAIN_FILENAME,
        "validation": split_dir / "validation" / VALIDATION_FILENAME,
        "test": split_dir / "test" / TEST_FILENAME,
    }
    summary: dict[str, Any] = {
        "seed": int(config.seed),
        "ratios": ratios,
        "rows_clean": int(len(clean)),
        "rows": rows,
        "class_distribution": class_distribution,
        "source_path": str(clean_path),
        "source_sha256": sha256_file(clean_path),
        "paths": {name: str(path) for name, path in paths.items()},
        "test_locked": True,
    }

    train_path = write_csv_artifact(paths["train"], split.train)
    validation_path = write_csv_artifact(paths["validation"], split.validation)
    test_path = write_csv_artifact(paths["test"], split.test)

    executed_at = datetime.now(timezone.utc)
    summary["executed_at"] = executed_at.isoformat(timespec="seconds")
    summary["config_sha256"] = config_sha256(config)
    if config.paths.log_dir is not None:
        log_path = _write_split_note(
            Path(config.paths.log_dir), summary, config, executed_at
        )
        summary["log_path"] = str(log_path)
    summary_path = write_json_artifact(artifacts_dir / SUMMARY_FILENAME, summary)

    record_stage(
        artifacts_dir,
        stage="split",
        config=config,
        artifact_paths=[train_path, validation_path, test_path, summary_path],
        extra={
            "seed": int(config.seed),
            "ratios": ratios,
            "rows": rows,
            "class_distribution": class_distribution,
            "source_sha256": summary["source_sha256"],
            "test_locked": True,
        },
    )
    return SplitResult(
        train_path=train_path,
        validation_path=validation_path,
        test_path=test_path,
        summary_path=summary_path,
        manifest_path=artifacts_dir / MANIFEST_FILENAME,
        summary=summary,
    )


def _require_file(path: Path, stage_hint: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(
            f"Artefak tidak ditemukan: {path}. Jalankan tahap {stage_hint} terlebih dahulu."
        )
    return path


def load_split(config: Config) -> SplitData:
    """Baca ketiga artefak split (train, validation, test)."""
    paths = split_paths_for(config)
    return SplitData(
        train=read_csv_artifact(_require_file(paths["train"], "split")),
        validation=read_csv_artifact(_require_file(paths["validation"], "split")),
        test=read_csv_artifact(_require_file(paths["test"], "split")),
    )


def load_train_validation(
    config: Config,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Baca hanya train dan validation.

    Dipakai tahap training agar test tetap terkunci sampai evaluasi akhir.
    """
    paths = split_paths_for(config)
    train = read_csv_artifact(_require_file(paths["train"], "split"))
    validation = read_csv_artifact(_require_file(paths["validation"], "split"))
    return train, validation


def load_test(config: Config) -> pd.DataFrame:
    """Baca himpunan test; hanya untuk tahap evaluasi akhir."""
    path = _require_file(split_paths_for(config)["test"], "split")
    return read_csv_artifact(path)
