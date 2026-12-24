"""Tes invariant tahap evaluasi akhir.

Fixture kecil hermetic: data bersih sintetis dengan pola fitur unik, split
deterministik, dan model Random Forest/SVM kecil yang di-dump ke direktori
artefak sementara. Evaluasi tidak pernah membaca data mentah dan tidak
mengubah artefak test.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from conftest import make_clean_frame, write_config

from phishing import evaluate, split, train
from phishing.artifacts import read_json_artifact, sha256_file
from phishing.config import Config, load_config
from phishing.preprocess import FEATURE_COLUMNS, TARGET_COLUMN
from phishing.train import build_random_forest_pipeline, build_svm_pipeline


def _binom_two_sided_pvalue(successes: int, trials: int) -> float:
    """P-value binomial dua sisi p=0.5 sebagai pembanding independen."""
    if trials <= 0:
        return 1.0
    denominator = 2.0 ** trials
    observed = math.comb(trials, successes) / denominator
    threshold = observed * (1.0 + 1e-7)
    return min(
        1.0,
        sum(
            math.comb(trials, k) / denominator
            for k in range(trials + 1)
            if math.comb(trials, k) / denominator <= threshold
        ),
    )


def _build_fixture(
    tmp_path: Path,
    *,
    selected: str = "random_forest",
    cv_folds: int | None = None,
    extra_config: str = "",
) -> tuple[Config, Path, Path]:
    """Siapkan artefak split + model kecil; kembalikan (config, artifacts, raw)."""
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    clean = make_clean_frame(100, 60)
    parts = split.stratified_split(
        clean,
        train_ratio=0.70,
        validation_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )
    split_dir = tmp_path / "dataset" / "raw" / "split"
    for name, frame in (
        ("train", parts.train),
        ("validation", parts.validation),
        ("test", parts.test),
    ):
        (split_dir / name).mkdir(parents=True, exist_ok=True)
        frame.to_csv(split_dir / name / f"{name}.csv", index=False)

    combined = pd.concat([parts.train, parts.validation], ignore_index=True)
    features = combined[list(FEATURE_COLUMNS)]
    target = combined[TARGET_COLUMN]
    rf = build_random_forest_pipeline(42)
    rf.set_params(
        classifier__n_estimators=5,
        classifier__max_depth=3,
        classifier__min_samples_leaf=1,
        classifier__n_jobs=1,
    )
    rf.fit(features, target)
    svm = build_svm_pipeline(42)
    svm.set_params(classifier__C=1.0, classifier__gamma="scale")
    svm.fit(features, target)
    models = {"random_forest": rf, "svm": svm}
    for path, model in (
        (artifacts_dir / train.SELECTED_MODEL_FILENAME, models[selected]),
        (artifacts_dir / train.RF_MODEL_FILENAME, rf),
        (artifacts_dir / train.SVM_MODEL_FILENAME, svm),
    ):
        with path.open("wb") as handle:
            pickle.dump(model, handle)

    raw_path = tmp_path / "dataset" / "raw" / "raw_never_read.csv"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    config_path = write_config(
        tmp_path / "train.toml",
        raw_data=raw_path,
        artifacts_dir=artifacts_dir,
        output_dir=tmp_path / "output",
        samples_csv=tmp_path / "samples.csv",
        log_dir=tmp_path / "log",
        extra=extra_config,
    )
    if cv_folds is not None:
        text = config_path.read_text(encoding="utf-8")
        text = text.replace("cv_folds = 5", f"cv_folds = {cv_folds}")
        config_path.write_text(text, encoding="utf-8")
    return load_config(config_path), artifacts_dir, raw_path


def _all_keys(value: object) -> list[str]:
    """Kumpulkan semua nama kunci JSON secara rekursif."""
    keys: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            keys.append(str(key))
            keys.extend(_all_keys(item))
    elif isinstance(value, list):
        for item in value:
            keys.extend(_all_keys(item))
    return keys


class CountingPipeline(Pipeline):
    """Pipeline yang menghitung panggilan ``predict`` pada instance-nya."""

    def predict(self, X):  # type: ignore[override]
        self.predict_calls = getattr(self, "predict_calls", 0) + 1
        return super().predict(X)


def _as_counting_pipeline(model: Pipeline) -> CountingPipeline:
    counting = CountingPipeline.__new__(CountingPipeline)
    counting.__dict__.update(model.__dict__)
    counting.predict_calls = 0
    return counting


def test_run_evaluate_writes_complete_metrics_artifacts_and_manifest(
    tmp_path: Path,
) -> None:
    config, artifacts_dir, raw_path = _build_fixture(tmp_path)
    test_path = tmp_path / "dataset" / "raw" / "split" / "test" / "test.csv"
    test_hash = sha256_file(test_path)
    test_mtime = test_path.stat().st_mtime_ns

    train_frame = pd.read_csv(tmp_path / "dataset" / "raw" / "split" / "train" / "train.csv")
    validation_frame = pd.read_csv(tmp_path / "dataset" / "raw" / "split" / "validation" / "validation.csv")
    test_frame = pd.read_csv(test_path)
    x_test = test_frame[list(FEATURE_COLUMNS)]
    y_test = test_frame[TARGET_COLUMN]

    result = evaluate.run_evaluate(config)

    assert result.metrics_path == artifacts_dir / "evaluate_metrics.json"
    assert result.metrics_path.is_file()
    assert result.metrics == read_json_artifact(result.metrics_path)
    assert result.manifest_path == artifacts_dir / "manifest.json"
    assert result.manifest_path.is_file()
    log_path = Path(result.metrics["log_path"])
    assert log_path.parent == tmp_path / "log"
    assert log_path.name.startswith("evaluate-")
    assert log_path.suffix == ".md"
    log_text = log_path.read_text(encoding="utf-8")
    assert "# Catatan eksekusi evaluate" in log_text
    assert result.metrics["selected_model"] in log_text
    assert "Average precision (mAP) phishing" in log_text
    assert "Confusion matrix (test)" in log_text
    assert result.metrics["result_hash"] in log_text
    assert result.metrics["result_hash"] != sha256_file(result.metrics_path)
    assert isinstance(result.metrics["result_hash"], str)
    assert len(result.metrics["result_hash"]) == 64
    assert set(result.plot_paths) == {
        "confusion_matrix",
        "model_comparison",
        "feature_importance",
    }
    for name, plot_path in result.plot_paths.items():
        assert plot_path.is_file(), name
        assert plot_path.parent == tmp_path / "output"
        assert plot_path.stat().st_size > 0
        assert plot_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    metrics = result.metrics
    assert metrics["selected_model"] == "random_forest"
    assert metrics["label_order"] == [-1, 1]
    assert metrics["positive_class"] == -1
    assert metrics["test_read"] is True
    assert metrics["rows"] == {
        "train": len(train_frame),
        "validation": len(validation_frame),
        "test": len(test_frame),
    }

    selected = train.load_selected_model(artifacts_dir)
    direct_pred = selected.predict(x_test)
    test_metrics = metrics["test"]
    assert test_metrics["rows"] == len(test_frame)
    assert test_metrics["accuracy"] == pytest.approx(
        accuracy_score(y_test, direct_pred)
    )
    for label in ("-1", "1"):
        assert set(test_metrics["precision"]) >= {"-1", "1"}
        assert test_metrics["precision"][label] == pytest.approx(
            precision_score(
                y_test, direct_pred, pos_label=int(label), zero_division=0
            )
        )
        assert test_metrics["recall"][label] == pytest.approx(
            recall_score(
                y_test, direct_pred, pos_label=int(label), zero_division=0
            )
        )
        assert test_metrics["f1"][label] == pytest.approx(
            f1_score(
                y_test, direct_pred, pos_label=int(label), zero_division=0
            )
        )
    assert set(test_metrics["macro"]) >= {"precision", "recall", "f1"}
    assert isinstance(test_metrics["classification_report"], dict)
    assert isinstance(test_metrics["classification_report_text"], str)
    assert test_metrics["confusion_matrix"]["labels"] == [-1, 1]
    assert (
        test_metrics["confusion_matrix"]["matrix"]
        == confusion_matrix(y_test, direct_pred, labels=[-1, 1]).tolist()
    )

    cv = metrics["cv"]
    assert cv["data"] == "train"
    assert cv["rows"] == len(train_frame)
    assert cv["folds"] == 5
    assert cv["shuffle"] is True
    assert cv["random_state"] == 42
    assert cv["selected_model"] == "random_forest"
    for name in ("random_forest", "svm"):
        block = cv["models"][name]
        assert 0.0 <= block["accuracy_mean"] <= 1.0
        assert block["accuracy_std"] >= 0.0
        assert 0.0 <= block["f1_phishing_mean"] <= 1.0
        assert block["f1_phishing_std"] >= 0.0
        assert len(block["folds"]) == 5
    assert cv["selected"] == cv["models"][cv["selected_model"]]

    rf = train.load_rf_model(artifacts_dir)
    svm = train.load_svm_model(artifacts_dir)
    y_binary = (y_test == -1).astype(int)
    rf_scores = rf.predict_proba(x_test)[
        :, list(rf.classes_).index(-1)
    ]
    svm_scores = -svm.decision_function(x_test)
    roc_auc = metrics["roc_auc"]
    assert roc_auc["positive_class"] == -1
    assert "predict_proba" in roc_auc["score_definition"]
    assert roc_auc["random_forest"] == pytest.approx(
        roc_auc_score(y_binary, rf_scores)
    )
    assert roc_auc["svm"] == pytest.approx(
        roc_auc_score(y_binary, svm_scores)
    )
    assert 0.0 <= roc_auc["selected"] <= 1.0

    mcnemar = metrics["mcnemar"]
    y_true_array = y_test.to_numpy()
    rf_pred = rf.predict(x_test)
    svm_pred = svm.predict(x_test)
    phishing_mask = y_true_array == -1
    rf_ok = (rf_pred == y_true_array)[phishing_mask]
    svm_ok = (svm_pred == y_true_array)[phishing_mask]
    expected_b = int(np.sum(rf_ok & ~svm_ok))
    expected_c = int(np.sum(~rf_ok & svm_ok))
    assert mcnemar["subset"] == "phishing"
    assert mcnemar["rows"] == int(phishing_mask.sum())
    assert mcnemar["b"] == expected_b
    assert mcnemar["c"] == expected_c
    assert mcnemar["both_right"] == int(np.sum(rf_ok & svm_ok))
    assert mcnemar["both_wrong"] == int(np.sum(~rf_ok & ~svm_ok))
    assert mcnemar["rows"] == (
        mcnemar["b"]
        + mcnemar["c"]
        + mcnemar["both_right"]
        + mcnemar["both_wrong"]
    )
    if expected_b + expected_c:
        assert mcnemar["chi2_continuity"] == pytest.approx(
            (abs(expected_b - expected_c) - 1) ** 2
            / (expected_b + expected_c)
        )
        assert mcnemar["p_value_exact_binomial"] == pytest.approx(
            _binom_two_sided_pvalue(expected_b, expected_b + expected_c)
        )
    assert 0.0 <= mcnemar["p_value_chi2"] <= 1.0

    importance = metrics["feature_importance"]
    assert importance["model"] == "random_forest"
    assert set(importance["all_features"]) == set(FEATURE_COLUMNS)
    assert len(importance["all_features"]) == 30
    assert sum(importance["all_features"].values()) == pytest.approx(
        1.0, abs=1e-6
    )
    assert 0 < importance["top_n"] <= 10
    assert len(importance["top"]) == importance["top_n"]
    top_values = [item["importance"] for item in importance["top"]]
    assert top_values == sorted(top_values, reverse=True)
    rf_importance = rf.named_steps["classifier"].feature_importances_
    for feature, value in zip(FEATURE_COLUMNS, rf_importance):
        assert importance["all_features"][feature] == pytest.approx(
            float(value)
        )

    # Tidak ada diagnostik seen/unseen dalam artefak metrik.
    assert "seen" not in json.dumps(metrics).lower()
    assert not [
        key
        for key in _all_keys(metrics)
        if "seen" in key.lower()
    ]

    # Test dan data mentah tidak berubah (data mentah bahkan tidak ada).
    assert sha256_file(test_path) == test_hash
    assert test_path.stat().st_mtime_ns == test_mtime
    assert not raw_path.exists()

    manifest = read_json_artifact(artifacts_dir / "manifest.json")
    assert "evaluate" in manifest["stages"]
    stage = manifest["stages"]["evaluate"]
    assert stage["test_read"] is True
    assert stage["selected_model"] == "random_forest"
    assert stage["test_rows"] == len(test_frame)
    assert stage["plots"] == {
        name: str(path) for name, path in result.plot_paths.items()
    }
    fingerprints = {
        entry["sha256"] for entry in stage["artifacts"]
    }
    assert sha256_file(result.metrics_path) in fingerprints
    for plot_path in result.plot_paths.values():
        assert sha256_file(plot_path) in fingerprints


def test_evaluate_reports_average_precision_for_selected_and_candidates(
    tmp_path: Path,
) -> None:
    config, artifacts_dir, _raw_path = _build_fixture(tmp_path)
    result = evaluate.run_evaluate(config)

    test_frame = pd.read_csv(tmp_path / "dataset" / "raw" / "split" / "test" / "test.csv")
    x_test = test_frame[list(FEATURE_COLUMNS)]
    y_test = test_frame[TARGET_COLUMN]
    y_binary = (y_test == -1).astype(int)

    rf = train.load_rf_model(artifacts_dir)
    svm = train.load_svm_model(artifacts_dir)
    rf_scores = rf.predict_proba(x_test)[:, list(rf.classes_).index(-1)]
    svm_scores = -svm.decision_function(x_test)

    ap = result.metrics["average_precision"]
    assert ap["positive_class"] == -1
    assert "predict_proba" in ap["score_definition"]
    assert ap["random_forest"] == pytest.approx(
        average_precision_score(y_binary, rf_scores)
    )
    assert ap["svm"] == pytest.approx(
        average_precision_score(y_binary, svm_scores)
    )
    assert ap["selected"] == pytest.approx(ap["random_forest"])
    for key in ("selected", "random_forest", "svm"):
        assert 0.0 <= ap[key] <= 1.0

    manifest = read_json_artifact(artifacts_dir / "manifest.json")
    stage = manifest["stages"]["evaluate"]
    assert stage["average_precision_phishing"] == pytest.approx(ap["selected"])


def test_evaluate_average_precision_selected_follows_svm_when_selected_is_svm(
    tmp_path: Path,
) -> None:
    config, artifacts_dir, _raw_path = _build_fixture(
        tmp_path, selected="svm"
    )
    result = evaluate.run_evaluate(config)

    test_frame = pd.read_csv(tmp_path / "dataset" / "raw" / "split" / "test" / "test.csv")
    x_test = test_frame[list(FEATURE_COLUMNS)]
    y_test = test_frame[TARGET_COLUMN]
    y_binary = (y_test == -1).astype(int)

    svm = train.load_svm_model(artifacts_dir)
    svm_scores = -svm.decision_function(x_test)

    ap = result.metrics["average_precision"]
    assert result.metrics["selected_model"] == "svm"
    assert ap["selected"] == pytest.approx(ap["svm"])
    assert ap["svm"] == pytest.approx(
        average_precision_score(y_binary, svm_scores)
    )


def test_evaluate_reads_test_once_and_predicts_selected_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, artifacts_dir, _raw_path = _build_fixture(tmp_path)
    test_frame = pd.read_csv(tmp_path / "dataset" / "raw" / "split" / "test" / "test.csv")
    x_test = test_frame[list(FEATURE_COLUMNS)]
    y_test = test_frame[TARGET_COLUMN]

    real_load_test = split.load_test
    load_test_calls: list[Config] = []

    def counting_load_test(config_arg):
        load_test_calls.append(config_arg)
        return real_load_test(config_arg)

    monkeypatch.setattr(split, "load_test", counting_load_test)

    real_load_selected = train.load_selected_model
    holder: dict[str, CountingPipeline] = {}

    def counting_load_selected(artifacts_dir_arg):
        model = _as_counting_pipeline(
            real_load_selected(artifacts_dir_arg)
        )
        holder["model"] = model
        return model

    monkeypatch.setattr(
        train, "load_selected_model", counting_load_selected
    )

    result = evaluate.run_evaluate(config)

    assert len(load_test_calls) == 1
    counting = holder["model"]
    assert counting.predict_calls == 1
    assert result.metrics["test"]["accuracy"] == pytest.approx(
        accuracy_score(y_test, counting.predict(x_test))
    )


def test_evaluate_uses_rf_model_for_importance_when_selected_is_svm(
    tmp_path: Path,
) -> None:
    config, artifacts_dir, _raw_path = _build_fixture(
        tmp_path, selected="svm"
    )
    result = evaluate.run_evaluate(config)

    assert result.metrics["selected_model"] == "svm"
    assert result.metrics["feature_importance"]["model"] == "random_forest"

    test_frame = pd.read_csv(tmp_path / "dataset" / "raw" / "split" / "test" / "test.csv")
    svm = train.load_svm_model(artifacts_dir)
    svm_pred = svm.predict(test_frame[list(FEATURE_COLUMNS)])
    assert result.metrics["test"]["accuracy"] == pytest.approx(
        accuracy_score(test_frame[TARGET_COLUMN], svm_pred)
    )

    rf = train.load_rf_model(artifacts_dir)
    rf_importance = rf.named_steps["classifier"].feature_importances_
    for feature, value in zip(FEATURE_COLUMNS, rf_importance):
        assert result.metrics["feature_importance"]["all_features"][
            feature
        ] == pytest.approx(float(value))


def test_mcnemar_phishing_only_uses_phishing_rows() -> None:
    y_true = np.array([-1, -1, -1, -1, 1, 1, 1])
    rf_pred = np.array([-1, -1, 1, 1, 1, 1, -1])
    svm_pred = np.array([-1, 1, -1, 1, 1, -1, -1])

    result = evaluate.mcnemar_phishing(y_true, rf_pred, svm_pred)

    assert result["rows"] == 4
    assert result["b"] == 1
    assert result["c"] == 1
    assert result["both_right"] == 1
    assert result["both_wrong"] == 1
    assert result["discordant"] == 2
    assert result["chi2_continuity"] == pytest.approx(0.5)
    assert result["p_value_chi2"] == pytest.approx(
        math.erfc(math.sqrt(0.5 / 2.0))
    )
    assert result["p_value_exact_binomial"] == pytest.approx(
        _binom_two_sided_pvalue(1, 2)
    )


def test_mcnemar_without_discordant_pairs() -> None:
    y_true = np.array([-1, -1, 1])
    result = evaluate.mcnemar_phishing(
        y_true, np.array([-1, -1, 1]), np.array([-1, -1, 1])
    )
    assert result["rows"] == 2
    assert result["discordant"] == 0
    assert result["chi2_continuity"] == 0.0
    assert result["p_value_chi2"] == 1.0
    assert result["p_value_exact_binomial"] == 1.0


def test_cv_uses_config_folds_on_train_only(tmp_path: Path) -> None:
    config, artifacts_dir, _raw_path = _build_fixture(tmp_path, cv_folds=3)
    train_frame = pd.read_csv(tmp_path / "dataset" / "raw" / "split" / "train" / "train.csv")

    result = evaluate.run_evaluate(config)

    cv = result.metrics["cv"]
    assert cv["folds"] == 3
    assert cv["data"] == "train"
    assert cv["rows"] == len(train_frame)
    assert len(cv["selected"]["folds"]) == 3
    for block in cv["models"].values():
        assert len(block["folds"]) == 3


def test_evaluate_requires_test_artifact(tmp_path: Path) -> None:
    config, artifacts_dir, _raw_path = _build_fixture(tmp_path)
    (tmp_path / "dataset" / "raw" / "split" / "test" / "test.csv").unlink()

    with pytest.raises(FileNotFoundError):
        evaluate.run_evaluate(config)


def test_cli_evaluate_subcommand(tmp_path: Path) -> None:
    config, artifacts_dir, _raw_path = _build_fixture(tmp_path)
    test_hash = sha256_file(tmp_path / "dataset" / "raw" / "split" / "test" / "test.csv")
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src") + os.pathsep + env.get(
        "PYTHONPATH", ""
    )
    env["MPLCONFIGDIR"] = "/tmp/matplotlib"

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "phishing",
            "--config",
            str(config.source_path),
            "evaluate",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert completed.returncode == 0, completed.stderr
    stdout = completed.stdout.lower()
    assert "evaluasi selesai" in stdout
    assert "metrik" in stdout
    assert "plot" in stdout
    assert "manifest" in stdout
    assert "accuracy" in stdout
    assert "precision" in stdout
    assert "recall" in stdout
    assert "f1-score" in stdout
    assert "confusion" in stdout
    assert "average precision" in stdout
    assert "acceptance" in stdout
    assert "tidak lulus" in stdout or "lulus" in stdout
    assert (artifacts_dir / "evaluate_metrics.json").is_file()
    for filename in (
        evaluate.PLOT_CONFUSION_MATRIX,
        evaluate.PLOT_MODEL_COMPARISON,
        evaluate.PLOT_FEATURE_IMPORTANCE,
    ):
        assert (tmp_path / "output" / filename).is_file()
    assert sha256_file(tmp_path / "dataset" / "raw" / "split" / "test" / "test.csv") == test_hash
    manifest = read_json_artifact(artifacts_dir / "manifest.json")
    assert manifest["stages"]["evaluate"]["test_read"] is True


def test_evaluate_writes_acceptance_block_with_defaults(
    tmp_path: Path,
) -> None:
    config, artifacts_dir, _raw_path = _build_fixture(tmp_path)
    result = evaluate.run_evaluate(config)

    block = result.metrics["acceptance"]
    assert block["config"] == {
        "min_accuracy": pytest.approx(0.90),
        "min_f1_phishing": pytest.approx(0.95),
    }
    assert "achieved - target" in block["difference_definition"]

    test_metrics = result.metrics["test"]
    expected_achieved = {
        "accuracy": test_metrics["accuracy"],
        "f1_phishing": test_metrics["f1"]["-1"],
    }
    expected_targets = {
        "accuracy": 0.90,
        "f1_phishing": 0.95,
    }
    assert set(block["criteria"]) == {"accuracy", "f1_phishing"}
    for name in ("accuracy", "f1_phishing"):
        criterion = block["criteria"][name]
        assert criterion["target"] == pytest.approx(expected_targets[name])
        assert criterion["achieved"] == pytest.approx(expected_achieved[name])
        assert criterion["difference"] == pytest.approx(
            expected_achieved[name] - expected_targets[name]
        )
        assert criterion["pass"] is (
            expected_achieved[name] >= expected_targets[name]
        )
    assert block["passed"] is all(
        criterion["pass"] for criterion in block["criteria"].values()
    )
    assert block["failed_criteria"] == [
        name
        for name, criterion in block["criteria"].items()
        if not criterion["pass"]
    ]

    artifact = read_json_artifact(artifacts_dir / "evaluate_metrics.json")
    assert artifact["acceptance"] == block


def test_acceptance_thresholds_change_pass_fail_results(
    tmp_path: Path,
) -> None:
    pass_config, _pass_artifacts, _ = _build_fixture(
        tmp_path / "low",
        extra_config="\n[acceptance]\nmin_accuracy = 0.0\nmin_f1_phishing = 0.0\n",
    )
    pass_result = evaluate.run_evaluate(pass_config)

    fail_config, _fail_artifacts, _ = _build_fixture(
        tmp_path / "high",
        extra_config="\n[acceptance]\nmin_accuracy = 1.0\nmin_f1_phishing = 1.0\n",
    )
    fail_result = evaluate.run_evaluate(fail_config)

    assert pass_result.metrics["acceptance"]["config"] == {
        "min_accuracy": pytest.approx(0.0),
        "min_f1_phishing": pytest.approx(0.0),
    }
    assert fail_result.metrics["acceptance"]["config"] == {
        "min_accuracy": pytest.approx(1.0),
        "min_f1_phishing": pytest.approx(1.0),
    }
    assert pass_result.metrics["acceptance"]["passed"] is True
    # Ambang 1.0 membuat kriteria gagal bila metrik di bawah 1.0; jika
    # metrik sempurna, frasa ini memastikan keduanya konsisten.
    for name, criterion in fail_result.metrics["acceptance"]["criteria"].items():
        assert criterion["pass"] is (criterion["achieved"] >= 1.0)
    assert fail_result.metrics["acceptance"]["passed"] == all(
        criterion["pass"]
        for criterion in fail_result.metrics["acceptance"]["criteria"].values()
    )
    # Metrik test tidak berubah oleh ambang penerimaan.
    assert fail_result.metrics["test"]["accuracy"] == pytest.approx(
        pass_result.metrics["test"]["accuracy"]
    )


def test_failing_acceptance_does_not_abort_evaluation_or_cli(
    tmp_path: Path,
) -> None:
    config, artifacts_dir, _raw_path = _build_fixture(
        tmp_path,
        extra_config="\n[acceptance]\nmin_accuracy = 1.0\nmin_f1_phishing = 1.0\n",
    )

    result = evaluate.run_evaluate(config)

    block = result.metrics["acceptance"]
    if block["passed"]:
        pytest.skip("fixture mencapai metrik sempurna; tidak ada kriteria gagal")
    assert block["failed_criteria"]
    assert result.metrics_path.is_file()
    assert read_json_artifact(result.metrics_path)["acceptance"] == block
    manifest = read_json_artifact(artifacts_dir / "manifest.json")
    assert manifest["stages"]["evaluate"]["test_read"] is True

    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src") + os.pathsep + env.get(
        "PYTHONPATH", ""
    )
    env["MPLCONFIGDIR"] = "/tmp/matplotlib"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "phishing",
            "--config",
            str(config.source_path),
            "evaluate",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    assert "acceptance" in completed.stdout.lower()
    assert "tidak lulus" in completed.stdout.lower()
