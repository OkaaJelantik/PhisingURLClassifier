"""Tes pemuatan dan validasi konfigurasi TOML."""

from __future__ import annotations

from pathlib import Path

import pytest

from phishing.config import ConfigError, load_config
from conftest import write_config

ROOT = Path(__file__).resolve().parents[1]


def test_repository_config_has_required_parameters() -> None:
    config = load_config(ROOT / "configs" / "train.toml")

    assert config.seed == 42
    assert config.paths.raw_data == Path("dataset/phishing.csv")
    assert config.paths.artifacts_dir == Path("artifacts")
    assert config.paths.output_dir == Path("output")
    assert config.paths.samples_csv == Path("samples/profiles.csv")

    assert config.split.train == pytest.approx(0.70)
    assert config.split.validation == pytest.approx(0.15)
    assert config.split.test == pytest.approx(0.15)

    assert config.tuning.cv_folds == 5
    assert set(config.tuning.random_forest) >= {
        "n_estimators",
        "max_depth",
        "min_samples_leaf",
    }
    assert set(config.tuning.svm) >= {"C", "gamma"}
    assert config.raw["seed"] == 42


def test_missing_seed_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "broken.toml"
    path.write_text(
        """[paths]
raw_data = "raw.csv"
artifacts_dir = "artifacts"
output_dir = "output"
samples_csv = "samples.csv"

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
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="seed"):
        load_config(path)


def test_missing_tuning_key_is_reported(tmp_path: Path, raw_csv: Path) -> None:
    path = write_config(
        tmp_path / "broken.toml",
        raw_data=raw_csv,
        artifacts_dir=tmp_path / "artifacts",
    )
    text = path.read_text(encoding="utf-8").replace("max_depth = [2]\n", "")
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ConfigError, match="max_depth"):
        load_config(path)


def test_split_ratios_must_sum_to_one(tmp_path: Path, raw_csv: Path) -> None:
    path = write_config(
        tmp_path / "broken.toml",
        raw_data=raw_csv,
        artifacts_dir=tmp_path / "artifacts",
    )
    text = path.read_text(encoding="utf-8").replace("test = 0.15", "test = 0.30")
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ConfigError, match="berjumlah 1.0"):
        load_config(path)


def test_missing_config_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="tidak ditemukan"):
        load_config(tmp_path / "tidak-ada.toml")
