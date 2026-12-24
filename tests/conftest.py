"""Fixture bersama untuk tes paket phishing."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

# Pastikan paket src/phishing bisa diimpor walau proyek belum di-install editable.
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from phishing.preprocess import FEATURE_COLUMNS, TARGET_COLUMN  # noqa: E402

BASE_PROFILE = tuple(1 if index % 2 == 0 else -1 for index in range(len(FEATURE_COLUMNS)))


def make_row(profile: tuple[int, ...], label: int, index: int | None = None) -> dict[str, int]:
    """Bangun satu baris data mentah dari pola fitur dan label."""
    row: dict[str, int] = {}
    if index is not None:
        row["Index"] = index
    row.update({column: value for column, value in zip(FEATURE_COLUMNS, profile)})
    row[TARGET_COLUMN] = label
    return row


def make_frame(rows: list[dict[str, int]]) -> pd.DataFrame:
    """DataFrame mentah dengan urutan kolom dataset asli (Index di depan)."""
    columns = ["Index", *FEATURE_COLUMNS, TARGET_COLUMN]
    return pd.DataFrame(rows, columns=columns)


def make_clean_frame(
    n_phishing: int = 200, n_legitimate: int = 100
) -> pd.DataFrame:
    """Data bersih sintetis: setiap baris punya pola fitur unik."""
    rows: list[dict[str, int]] = []
    total = n_phishing + n_legitimate
    for index in range(total):
        label = -1 if index < n_phishing else 1
        pattern = tuple(
            1 if (index >> bit) & 1 else -1
            for bit in range(len(FEATURE_COLUMNS))
        )
        row: dict[str, int] = dict(zip(FEATURE_COLUMNS, pattern))
        row[TARGET_COLUMN] = label
        rows.append(row)
    return pd.DataFrame(rows, columns=[*FEATURE_COLUMNS, TARGET_COLUMN])


@pytest.fixture
def base_profile() -> tuple[int, ...]:
    return BASE_PROFILE


@pytest.fixture
def raw_frame() -> pd.DataFrame:
    """Data mentah kecil berisi duplikat, konflik, dan pola seri.

    Pola A: label 1 tiga kali, label -1 sekali -> suara terbanyak 1.
    Pola B: label -1 dua kali, label 1 sekali -> suara terbanyak -1.
    Pola C: label 1 dan -1 masing-masing sekali -> seri, dibuang.
    Pola D: label -1 sekali -> tunggal, dipertahankan.
    """
    profile_a = BASE_PROFILE
    profile_b = tuple(-value for value in BASE_PROFILE)
    profile_c = tuple(0 for _ in BASE_PROFILE)
    profile_d = tuple(1 for _ in BASE_PROFILE)

    rows = [
        make_row(profile_a, 1, 0),
        make_row(profile_a, 1, 1),
        make_row(profile_a, 1, 2),
        make_row(profile_a, -1, 3),
        make_row(profile_b, -1, 4),
        make_row(profile_b, -1, 5),
        make_row(profile_b, 1, 6),
        make_row(profile_c, 1, 7),
        make_row(profile_c, -1, 8),
        make_row(profile_d, -1, 9),
    ]
    return make_frame(rows)


@pytest.fixture
def raw_csv(tmp_path: Path, raw_frame: pd.DataFrame) -> Path:
    path = tmp_path / "raw.csv"
    raw_frame.to_csv(path, index=False)
    return path


def write_config(
    path: Path,
    *,
    raw_data: Path,
    artifacts_dir: Path,
    output_dir: Path | None = None,
    samples_csv: Path | None = None,
    log_dir: Path | None = None,
    seed: int = 42,
    extra: str = "",
) -> Path:
    """Tulis konfigurasi TOML kecil untuk fixture tes."""
    output_dir = output_dir or (path.parent / "output")
    samples_csv = samples_csv or (path.parent / "profiles.csv")
    log_line = f'log_dir = "{log_dir.as_posix()}"\n' if log_dir is not None else ""
    text = f"""seed = {seed}

[paths]
raw_data = "{raw_data.as_posix()}"
artifacts_dir = "{artifacts_dir.as_posix()}"
output_dir = "{output_dir.as_posix()}"
samples_csv = "{samples_csv.as_posix()}"
{log_line}
[split]
train = 0.70
validation = 0.15
test = 0.15

[tuning]
cv_folds = 5

[tuning.random_forest]
n_estimators = [10]
max_depth = [2]
min_samples_leaf = [1]

[tuning.svm]
C = [1.0]
gamma = [0.01]
{extra}"""
    path.write_text(text, encoding="utf-8")
    return path
