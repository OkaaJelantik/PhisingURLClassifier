"""Pemuatan dan validasi konfigurasi TOML workflow.

Satu berkas konfigurasi (default ``configs/train.toml``) adalah sumber tunggal
parameter workflow: seed, lokasi berkas, rasio split, grid tuning, dan jumlah
fold cross-validation. Modul ini memvalidasi parameter wajib sedini mungkin
dengan pesan yang menyebut kunci yang bermasalah, lalu mengembalikan objek
``Config`` bertipe yang dipakai seluruh tahap dan orkestrator.

Path relatif di konfigurasi diresolusikan terhadap direktori kerja saat ini;
jalankan CLI dari akar repositori.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = "configs/train.toml"
_SPLIT_TOLERANCE = 1e-9
DEFAULT_MIN_ACCURACY = 0.90
DEFAULT_MIN_F1_PHISHING = 0.95


class ConfigError(ValueError):
    """Berkas konfigurasi tidak bisa dibaca atau parameter wajib tidak valid."""


@dataclass(frozen=True)
class PathsConfig:
    """Lokasi berkas dan direktori yang dipakai workflow."""

    raw_data: Path
    artifacts_dir: Path
    output_dir: Path
    samples_csv: Path
    log_dir: Path | None = None


@dataclass(frozen=True)
class SplitConfig:
    """Rasio split data bersih menjadi train, validation, dan test."""

    train: float
    validation: float
    test: float


@dataclass(frozen=True)
class TuningConfig:
    """Jumlah fold CV dan grid hyperparameter model kandidat."""

    cv_folds: int
    random_forest: dict[str, list[Any]]
    svm: dict[str, list[Any]]


@dataclass(frozen=True)
class AcceptanceConfig:
    """Ambang kriteria penerimaan evaluasi (keduanya 0..1; makin tinggi makin ketat)."""

    min_accuracy: float
    min_f1_phishing: float


@dataclass(frozen=True)
class Config:
    """Konfigurasi workflow yang sudah divalidasi.

    ``raw`` menyimpan isi TOML apa adanya agar manifest run dapat mencatat
    konfigurasi lengkap tanpa kehilangan kunci yang belum dipakai tahap ini.
    """

    source_path: Path
    raw: dict[str, Any]
    seed: int
    paths: PathsConfig
    split: SplitConfig
    tuning: TuningConfig
    acceptance: AcceptanceConfig


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_str(table: dict[str, Any], key: str, label: str, errors: list[str]) -> Any:
    if key not in table:
        errors.append(f"kunci wajib '{label}.{key}' tidak ada")
        return None
    value = table[key]
    if not isinstance(value, str) or not value.strip():
        errors.append(f"'{label}.{key}' harus berupa string tidak kosong")
        return None
    return value


def _require_list(table: dict[str, Any], key: str, label: str, errors: list[str]) -> Any:
    if key not in table:
        errors.append(f"kunci wajib '{label}.{key}' tidak ada")
        return None
    value = table[key]
    if not isinstance(value, list) or not value:
        errors.append(f"'{label}.{key}' harus berupa list tidak kosong")
        return None
    return value


def _parse_config(raw: dict[str, Any], source_path: Path) -> Config:
    errors: list[str] = []

    seed = raw.get("seed")
    if "seed" not in raw:
        errors.append("kunci wajib 'seed' tidak ada")
    elif not _is_int(seed):
        errors.append("'seed' harus berupa bilangan bulat")

    paths_table = raw.get("paths")
    if not isinstance(paths_table, dict):
        errors.append("tabel wajib '[paths]' tidak ada")
        paths_table = {}
    raw_data = _require_str(paths_table, "raw_data", "paths", errors)
    artifacts_dir = _require_str(paths_table, "artifacts_dir", "paths", errors)
    output_dir = _require_str(paths_table, "output_dir", "paths", errors)
    samples_csv = _require_str(paths_table, "samples_csv", "paths", errors)
    log_dir = paths_table.get("log_dir")
    if log_dir is not None and (not isinstance(log_dir, str) or not log_dir.strip()):
        errors.append("'paths.log_dir' harus berupa string tidak kosong")
        log_dir = None

    split_table = raw.get("split")
    if not isinstance(split_table, dict):
        errors.append("tabel wajib '[split]' tidak ada")
        split_table = {}
    ratios: dict[str, float] = {}
    for name in ("train", "validation", "test"):
        if name not in split_table:
            errors.append(f"kunci wajib 'split.{name}' tidak ada")
        elif not _is_number(split_table[name]):
            errors.append(f"'split.{name}' harus berupa angka")
        else:
            ratio = float(split_table[name])
            if ratio <= 0:
                errors.append(f"'split.{name}' harus lebih besar dari 0")
            ratios[name] = ratio
    if len(ratios) == 3 and abs(sum(ratios.values()) - 1.0) > _SPLIT_TOLERANCE:
        errors.append(
            "rasio 'split.train' + 'split.validation' + 'split.test' harus berjumlah 1.0"
        )

    tuning_table = raw.get("tuning")
    if not isinstance(tuning_table, dict):
        errors.append("tabel wajib '[tuning]' tidak ada")
        tuning_table = {}

    cv_folds = tuning_table.get("cv_folds")
    if "cv_folds" not in tuning_table:
        errors.append("kunci wajib 'tuning.cv_folds' tidak ada")
    elif not _is_int(cv_folds) or cv_folds < 2:
        errors.append("'tuning.cv_folds' harus berupa bilangan bulat >= 2")

    rf_table = tuning_table.get("random_forest")
    if not isinstance(rf_table, dict):
        errors.append("tabel wajib '[tuning.random_forest]' tidak ada")
        rf_table = {}
    rf_grid: dict[str, list[Any]] = {}
    for name in ("n_estimators", "max_depth", "min_samples_leaf"):
        value = _require_list(rf_table, name, "tuning.random_forest", errors)
        if value is not None:
            rf_grid[name] = value

    svm_table = tuning_table.get("svm")
    if not isinstance(svm_table, dict):
        errors.append("tabel wajib '[tuning.svm]' tidak ada")
        svm_table = {}
    svm_grid: dict[str, list[Any]] = {}
    for name in ("C", "gamma"):
        value = _require_list(svm_table, name, "tuning.svm", errors)
        if value is not None:
            svm_grid[name] = value

    acceptance_table = raw.get("acceptance", {})
    if not isinstance(acceptance_table, dict):
        errors.append("'[acceptance]' harus berupa tabel")
        acceptance_table = {}
    acceptance_values: dict[str, float] = {}
    for name, default in (
        ("min_accuracy", DEFAULT_MIN_ACCURACY),
        ("min_f1_phishing", DEFAULT_MIN_F1_PHISHING),
    ):
        if name not in acceptance_table:
            acceptance_values[name] = default
            continue
        value = acceptance_table[name]
        if not _is_number(value):
            errors.append(f"'acceptance.{name}' harus berupa angka 0..1")
            continue
        number = float(value)
        if not 0.0 <= number <= 1.0:
            errors.append(
                f"'acceptance.{name}' harus berada di rentang 0..1, "
                f"bukan {number:g}"
            )
            continue
        acceptance_values[name] = number

    if errors:
        detail = "\n".join(f"  - {error}" for error in errors)
        raise ConfigError(
            f"Konfigurasi '{source_path}' tidak valid:\n{detail}"
        )

    return Config(
        source_path=source_path,
        raw=raw,
        seed=int(seed),
        paths=PathsConfig(
            raw_data=Path(raw_data),
            artifacts_dir=Path(artifacts_dir),
            output_dir=Path(output_dir),
            samples_csv=Path(samples_csv),
            log_dir=Path(log_dir) if log_dir is not None else None,
        ),
        split=SplitConfig(
            train=float(split_table["train"]),
            validation=float(split_table["validation"]),
            test=float(split_table["test"]),
        ),
        tuning=TuningConfig(
            cv_folds=int(cv_folds),
            random_forest=rf_grid,
            svm=svm_grid,
        ),
        acceptance=AcceptanceConfig(
            min_accuracy=acceptance_values["min_accuracy"],
            min_f1_phishing=acceptance_values["min_f1_phishing"],
        ),
    )


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> Config:
    """Muat dan validasi konfigurasi TOML.

    Raises:
        ConfigError: berkas tidak ada, TOML tidak valid, atau parameter wajib
            hilang/tidak sesuai.
    """
    source_path = Path(path)
    if not source_path.is_file():
        raise ConfigError(f"Berkas konfigurasi tidak ditemukan: {source_path}")
    try:
        with open(source_path, "rb") as handle:
            raw = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(
            f"Konfigurasi '{source_path}' bukan TOML yang valid: {exc}"
        ) from exc
    return _parse_config(raw, source_path)
