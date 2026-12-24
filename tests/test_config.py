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
    assert config.paths.log_dir == Path("artifacts/log")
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
    assert config.acceptance.min_accuracy == pytest.approx(0.90)
    assert config.acceptance.min_f1_phishing == pytest.approx(0.95)


def test_acceptance_defaults_when_section_absent(
    tmp_path: Path, raw_csv: Path
) -> None:
    path = write_config(
        tmp_path / "train.toml",
        raw_data=raw_csv,
        artifacts_dir=tmp_path / "artifacts",
    )

    config = load_config(path)

    assert config.acceptance.min_accuracy == pytest.approx(0.90)
    assert config.acceptance.min_f1_phishing == pytest.approx(0.95)


def test_acceptance_thresholds_can_be_overridden(
    tmp_path: Path, raw_csv: Path
) -> None:
    path = write_config(
        tmp_path / "train.toml",
        raw_data=raw_csv,
        artifacts_dir=tmp_path / "artifacts",
        extra="\n[acceptance]\nmin_accuracy = 0.80\nmin_f1_phishing = 0.85\n",
    )

    config = load_config(path)

    assert config.acceptance.min_accuracy == pytest.approx(0.80)
    assert config.acceptance.min_f1_phishing == pytest.approx(0.85)


def test_acceptance_partial_section_keeps_missing_default(
    tmp_path: Path, raw_csv: Path
) -> None:
    path = write_config(
        tmp_path / "train.toml",
        raw_data=raw_csv,
        artifacts_dir=tmp_path / "artifacts",
        extra="\n[acceptance]\nmin_accuracy = 0.75\n",
    )

    config = load_config(path)

    assert config.acceptance.min_accuracy == pytest.approx(0.75)
    assert config.acceptance.min_f1_phishing == pytest.approx(0.95)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("min_accuracy", "1.5"),
        ("min_f1_phishing", "-0.1"),
        ("min_accuracy", "\"0.9\""),
        ("min_f1_phishing", "true"),
    ],
)
def test_acceptance_threshold_out_of_range_or_not_number_is_rejected(
    tmp_path: Path, raw_csv: Path, key: str, value: str
) -> None:
    path = write_config(
        tmp_path / "train.toml",
        raw_data=raw_csv,
        artifacts_dir=tmp_path / "artifacts",
        extra=f"\n[acceptance]\n{key} = {value}\n",
    )

    with pytest.raises(ConfigError, match=key) as excinfo:
        load_config(path)
    message = str(excinfo.value).lower()
    assert "0..1" in message or "0 sampai 1" in message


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
