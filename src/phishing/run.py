"""Orkestrasi ``run`` end-to-end dan self-check invariant.

``python -m phishing run`` menjalankan lima tahap berurutan dalam satu proses:

    preprocess -> split -> train -> evaluate -> predict

Setiap tahap menulis artefaknya sendiri secara atomik dan menambahkan entri ke
satu manifest run (``artifacts/manifest.json``). Sebelum tahap pertama, manifest
baru disiapkan dengan :func:`phishing.manifest.start_manifest`. Bila run gagal
di tengah, manifest run sebelumnya dipulihkan sehingga artefak run lama tetap
tercatat dan tidak rusak.

Setelah kelima tahap selesai, :func:`run_self_check` memverifikasi invariant
eksekusi penuh dan melempar :class:`SelfCheckError` (turunan ``ValueError``)
bila ada yang gagal; CLI menangkapnya dan mengembalikan exit code 1.

Invariant yang diperiksa self-check:

* manifest memuat identitas run (versi, seed, ``config_sha256``) yang cocok
  dengan konfigurasi yang dijalankan;
* manifest memuat tepat lima tahap berurutan;
* setiap artefak yang dicatat manifest ada, tidak kosong, ukuran dan
  sidik jari SHA-256-nya cocok, dan artefak wajib tiap tahap tercatat;
* training tidak membaca test (``test_read=false``, ``test_locked=true``);
* evaluasi membaca test (``test_read=true``) dan metriknya memuat kunci wajib
  (accuracy, precision, recall, F1, classification report, confusion matrix,
  CV, ROC-AUC, average precision, McNemar, feature importance); blok average
  precision harus memuat model terpilih, Random Forest, dan SVM dengan nilai
  di rentang 0..1 serta definisi skor yang sama dengan ROC-AUC;
* blok acceptance memuat kriteria accuracy dan f1_phishing dengan target
  sesuai konfigurasi, capaian sesuai metrik test, selisih = capaian - target,
  status lulus/tidak lulus per kriteria, dan status keseluruhan yang konsisten;
* model terpilih konsisten antara ringkasan training, metrik evaluasi, dan
  manifest;
* riwayat run (``artifacts/runs.jsonl``) memuat entri terbaru yang cocok
  dengan artefak evaluasi dan manifest, serta seluruh run id unik;
* artefak prediksi memuat minimal tiga profil dengan kode ``{-1, 1}``, kolom
  ``phishing_score`` bernilai 0..1, dan skor per profil di ringkasan prediksi
  cocok dengan kolom tersebut serta definisi skor evaluasi;
* data mentah dan artefak data bersih tidak berubah sidik jarinya selama run.

Menjalankan ulang ``run`` dengan konfigurasi yang sama menulis manifest baru
(entri tahap dan ``finished_at`` baru) sambil menimpa artefak tahap secara
atomik; artefak run sebelumnya tetap valid sampai ditimpa.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from . import __version__
from .artifacts import read_csv_artifact, read_json_artifact, sha256_file
from .config import Config
from .evaluate import (
    METRICS_FILENAME as EVALUATE_METRICS_FILENAME,
    PHISHING_CLASS,
    PLOT_CONFUSION_MATRIX,
    PLOT_FEATURE_IMPORTANCE,
    PLOT_MODEL_COMPARISON,
    EvaluateResult,
    run_evaluate,
)
from .history import (
    HistoryError,
    build_run_entry,
    read_run_entries,
)
from .manifest import (
    MANIFEST_FILENAME,
    MANIFEST_VERSION,
    config_sha256,
    load_manifest,
    start_manifest,
)
from .predict import (
    MIN_PROFILE_ROWS,
    PHISHING_SCORE_COLUMN,
    PREDICTED_CODE_COLUMN,
    PREDICTIONS_FILENAME,
    SUMMARY_FILENAME as PREDICT_SUMMARY_FILENAME,
    PredictResult,
    run_predict,
)
from .preprocess import (
    CLEAN_DATA_FILENAME,
    SUMMARY_FILENAME as PREPROCESS_SUMMARY_FILENAME,
    PreprocessResult,
    run_preprocess,
)
from .split import (
    TEST_FILENAME,
    TRAIN_FILENAME,
    VALIDATION_FILENAME,
    SUMMARY_FILENAME as SPLIT_SUMMARY_FILENAME,
    SplitResult,
    run_split,
    split_dir_for,
)
from .train import (
    BEST_PARAMS_FILENAME,
    RF_MODEL_FILENAME,
    SELECTED_MODEL_FILENAME,
    SUMMARY_FILENAME as TRAIN_SUMMARY_FILENAME,
    SVM_MODEL_FILENAME,
    TrainResult,
    run_train,
)

STAGE_ORDER: tuple[str, ...] = (
    "preprocess",
    "split",
    "train",
    "evaluate",
    "predict",
)

# Tahap yang diperiksa self-check untuk ``compare`` (tanpa prediksi).
COMPARE_STAGE_ORDER: tuple[str, ...] = (
    "preprocess",
    "split",
    "train",
    "evaluate",
)

# Artefak wajib tiap tahap. Path relatif terhadap ``artifacts_dir`` kecuali
# plot evaluasi yang berada di ``output_dir``.
REQUIRED_ARTIFACTS: dict[str, tuple[str, ...]] = {
    "preprocess": (CLEAN_DATA_FILENAME, PREPROCESS_SUMMARY_FILENAME),
    "split": (
        TRAIN_FILENAME,
        VALIDATION_FILENAME,
        TEST_FILENAME,
        SPLIT_SUMMARY_FILENAME,
    ),
    "train": (
        SELECTED_MODEL_FILENAME,
        RF_MODEL_FILENAME,
        SVM_MODEL_FILENAME,
        BEST_PARAMS_FILENAME,
        TRAIN_SUMMARY_FILENAME,
    ),
    "evaluate": (EVALUATE_METRICS_FILENAME,),
    "predict": (PREDICTIONS_FILENAME, PREDICT_SUMMARY_FILENAME),
}

EVALUATE_PLOTS: tuple[str, ...] = (
    PLOT_CONFUSION_MATRIX,
    PLOT_MODEL_COMPARISON,
    PLOT_FEATURE_IMPORTANCE,
)

MIN_PREDICTION_ROWS = MIN_PROFILE_ROWS

# Kunci wajib artefak metrik evaluasi (lihat ``evaluate.run_evaluate``).
METRICS_REQUIRED_KEYS: tuple[str, ...] = (
    "stage",
    "selected_model",
    "label_order",
    "positive_class",
    "rows",
    "test",
    "cv",
    "roc_auc",
    "average_precision",
    "mcnemar",
    "feature_importance",
    "acceptance",
    "test_read",
)
TEST_METRICS_REQUIRED_KEYS: tuple[str, ...] = (
    "rows",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "macro",
    "classification_report",
    "classification_report_text",
    "confusion_matrix",
)


class SelfCheckError(ValueError):
    """Invariant eksekusi penuh tidak terpenuhi setelah ``run`` selesai."""


@dataclass(frozen=True)
class RunResult:
    """Hasil orkestrasi lima tahap beserta laporan self-check.

    Attributes:
        manifest_path: lokasi manifest run.
        manifest: isi manifest run yang sudah lengkap (lima tahap).
        preprocess: hasil tahap preprocessing.
        split: hasil tahap split.
        train: hasil tahap training.
        evaluate: hasil tahap evaluasi (termasuk metrik test).
        predict: hasil tahap prediksi.
        self_check: laporan self-check dengan kunci ``passed`` dan ``checks``.
    """

    manifest_path: Path
    manifest: dict[str, Any]
    preprocess: PreprocessResult
    split: SplitResult
    train: TrainResult
    evaluate: EvaluateResult
    predict: PredictResult
    self_check: dict[str, Any]


def _check(
    checks: list[dict[str, Any]],
    name: str,
    passed: bool,
    detail: str,
) -> None:
    checks.append({"name": name, "passed": bool(passed), "detail": detail})


def _resolve_artifact(
    config: Config, entry_path: str | Path
) -> Path:
    """Resolusi path entri manifest.

    Artefak tahap dicatat relatif terhadap direktori kerjanya (misalnya
    ``dataset/preprocessed.csv`` relatif terhadap akar repo); plot evaluasi
    dapat dicatat relatif terhadap direktori kerja atau absolut.
    """
    artifacts_dir = Path(config.paths.artifacts_dir)
    output_dir = Path(config.paths.output_dir)
    path = Path(entry_path)
    if path.is_absolute():
        return path
    for base in (
        artifacts_dir.parent,
        Path.cwd(),
        artifacts_dir,
        output_dir,
    ):
        candidate = base / path
        if candidate.exists():
            return candidate
    if len(path.parts) == 1:
        return artifacts_dir / path
    return path


def _acceptance_problems(metrics: dict[str, Any], config: Config) -> list[str]:
    """Periksa keberadaan dan konsistensi blok acceptance terhadap konfigurasi
    dan metrik test."""
    problems: list[str] = []
    block = metrics.get("acceptance")
    if not isinstance(block, dict):
        return ["blok 'acceptance' tidak ada"]
    criteria = block.get("criteria")
    if not isinstance(criteria, dict):
        return ["blok 'acceptance.criteria' tidak ada"]
    config_block = block.get("config")
    expected_targets = {
        "accuracy": float(config.acceptance.min_accuracy),
        "f1_phishing": float(config.acceptance.min_f1_phishing),
    }
    expected_config = {
        "min_accuracy": expected_targets["accuracy"],
        "min_f1_phishing": expected_targets["f1_phishing"],
    }
    if not isinstance(config_block, dict):
        problems.append("blok 'acceptance.config' tidak ada")
    else:
        for key, expected in expected_config.items():
            value = config_block.get(key)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or abs(float(value) - expected) > 1e-12
            ):
                problems.append(
                    f"acceptance.config.{key}={value!r} != {expected!r}"
                )
    test_block = metrics.get("test") if isinstance(metrics.get("test"), dict) else {}
    f1_block = test_block.get("f1") if isinstance(test_block.get("f1"), dict) else {}
    expected_achieved = {
        "accuracy": test_block.get("accuracy"),
        "f1_phishing": f1_block.get("-1"),
    }
    checked: list[str] = []
    for name, target in expected_targets.items():
        item = criteria.get(name)
        if not isinstance(item, dict):
            problems.append(f"acceptance.criteria.{name} tidak ada")
            continue
        checked.append(name)
        achieved_expected = expected_achieved[name]
        target_value = item.get("target")
        achieved_value = item.get("achieved")
        difference_value = item.get("difference")
        pass_value = item.get("pass")
        for label, value in (
            ("target", target_value),
            ("achieved", achieved_value),
            ("difference", difference_value),
        ):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                problems.append(
                    f"acceptance.criteria.{name}.{label}={value!r} bukan angka"
                )
        if not isinstance(pass_value, bool):
            problems.append(
                f"acceptance.criteria.{name}.pass={pass_value!r} bukan boolean"
            )
        if (
            isinstance(target_value, (int, float))
            and not isinstance(target_value, bool)
            and abs(float(target_value) - target) > 1e-12
        ):
            problems.append(
                f"acceptance.criteria.{name}.target={target_value!r} != {target!r}"
            )
        if (
            achieved_expected is None
            or not isinstance(achieved_value, (int, float))
            or isinstance(achieved_value, bool)
            or abs(float(achieved_value) - float(achieved_expected)) > 1e-12
        ):
            problems.append(
                f"acceptance.criteria.{name}.achieved={achieved_value!r} "
                f"!= {achieved_expected!r}"
            )
        elif (
            isinstance(target_value, (int, float))
            and not isinstance(target_value, bool)
            and (
                not isinstance(difference_value, (int, float))
                or isinstance(difference_value, bool)
                or abs(
                    float(difference_value)
                    - (float(achieved_value) - float(target_value))
                )
                > 1e-12
            )
        ):
            problems.append(
                f"acceptance.criteria.{name}.difference={difference_value!r} "
                "tidak sama dengan achieved - target"
            )
        if (
            isinstance(pass_value, bool)
            and isinstance(target_value, (int, float))
            and not isinstance(target_value, bool)
            and isinstance(achieved_value, (int, float))
            and not isinstance(achieved_value, bool)
        ):
            expected_pass = float(achieved_value) >= float(target_value)
            if pass_value is not expected_pass:
                problems.append(
                    f"acceptance.criteria.{name}.pass={pass_value!r} "
                    f"tidak sesuai capaian"
                )
    failed_expected = [
        name
        for name in checked
        if isinstance(criteria.get(name), dict)
        and criteria[name].get("pass") is False
    ]
    failed_reported = block.get("failed_criteria")
    if not isinstance(failed_reported, list):
        problems.append("acceptance.failed_criteria bukan list")
    elif failed_reported != failed_expected:
        problems.append(
            f"acceptance.failed_criteria={failed_reported!r} != {failed_expected!r}"
        )
    passed_reported = block.get("passed")
    passed_expected = not failed_expected and len(checked) == len(expected_targets)
    if not isinstance(passed_reported, bool):
        problems.append("acceptance.passed bukan boolean")
    elif passed_reported is not passed_expected:
        problems.append(
            f"acceptance.passed={passed_reported!r} != {passed_expected!r}"
        )
    return problems


def run_self_check(
    config: Config, *, include_predict: bool = True
) -> dict[str, Any]:
    """Verifikasi invariant eksekusi penuh dan kembalikan laporan self-check.

    Args:
        config: konfigurasi run yang sudah divalidasi.
        include_predict: bila ``False``, verifikasi empat tahap
            (preprocess, split, train, evaluate) dan lewati cek prediksi;
            dipakai oleh :func:`phishing.compare.run_compare`.

    Returns:
        Laporan ``{"passed": True, "checks": [{"name", "passed", "detail"}]}``
        bila semua invariant terpenuhi.

    Raises:
        ManifestError: manifest tidak bisa dibaca atau strukturnya rusak.
        SelfCheckError: satu atau lebih invariant gagal.
    """
    artifacts_dir = Path(config.paths.artifacts_dir)
    output_dir = Path(config.paths.output_dir)
    manifest = load_manifest(artifacts_dir)
    stages = manifest.get("stages", {})
    checks: list[dict[str, Any]] = []

    # 1. Identitas manifest cocok dengan konfigurasi yang dijalankan.
    identity_problems: list[str] = []
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        identity_problems.append(
            f"manifest_version={manifest.get('manifest_version')!r}"
        )
    if manifest.get("version") != __version__:
        identity_problems.append(f"version={manifest.get('version')!r}")
    if manifest.get("seed") != config.seed:
        identity_problems.append(
            f"seed manifest={manifest.get('seed')!r}, config={config.seed!r}"
        )
    if manifest.get("config_sha256") != config_sha256(config):
        identity_problems.append("config_sha256 manifest != config")
    if manifest.get("config") != config.raw:
        identity_problems.append("config manifest != isi konfigurasi")
    _check(
        checks,
        "manifest_fields",
        not identity_problems,
        "seed, versi, config_sha256, dan config cocok"
        if not identity_problems
        else "; ".join(identity_problems),
    )

    expected_stages = STAGE_ORDER if include_predict else COMPARE_STAGE_ORDER
    stage_label = "lima" if include_predict else "empat"

    # 2. Manifest memuat tepat tahap yang diharapkan secara berurutan.
    stage_names = tuple(stages)
    _check(
        checks,
        "manifest_stages",
        stage_names == expected_stages,
        "tahap manifest: " + ", ".join(stage_names or ("(kosong)",)),
    )

    # 3. Setiap tahap punya artefak lengkap dan sidik jari cocok.
    for stage in expected_stages:
        entry = stages.get(stage)
        problems: list[str] = []
        recorded_paths: set[Path] = set()
        if not isinstance(entry, dict):
            _check(checks, f"artifacts_{stage}", False, "entri tahap tidak ada")
            continue
        artifacts = entry.get("artifacts")
        if not isinstance(artifacts, list) or not artifacts:
            problems.append("daftar artefak kosong")
            artifacts = []
        for item in artifacts:
            if not isinstance(item, dict) or "path" not in item:
                problems.append("entri artefak tanpa path")
                continue
            path = _resolve_artifact(config, item["path"])
            recorded_paths.add(path.resolve())
            if not path.is_file():
                problems.append(f"{item['path']}: berkas tidak ada")
                continue
            size = path.stat().st_size
            if size <= 0:
                problems.append(f"{item['path']}: berkas kosong")
            if item.get("bytes") != size:
                problems.append(
                    f"{item['path']}: bytes manifest={item.get('bytes')} "
                    f"!= {size}"
                )
            digest = sha256_file(path)
            if item.get("sha256") != digest:
                problems.append(f"{item['path']}: sha256 tidak cocok")

        expected: list[Path] = [
            artifacts_dir / name for name in REQUIRED_ARTIFACTS[stage]
        ]
        if stage == "preprocess":
            expected = [Path(config.paths.raw_data).parent / CLEAN_DATA_FILENAME]
            expected.append(artifacts_dir / PREPROCESS_SUMMARY_FILENAME)
        elif stage == "split":
            expected = [
                split_dir_for(config) / sub / name
                for sub, name in (
                    ("train", TRAIN_FILENAME),
                    ("validation", VALIDATION_FILENAME),
                    ("test", TEST_FILENAME),
                )
            ]
            expected.append(artifacts_dir / SPLIT_SUMMARY_FILENAME)
        if stage == "evaluate":
            expected.extend(output_dir / name for name in EVALUATE_PLOTS)
        for path in expected:
            if not path.is_file():
                problems.append(f"artefak wajib hilang: {path}")
            elif path.resolve() not in recorded_paths:
                problems.append(f"artefak wajib tidak tercatat di manifest: {path}")
        _check(
            checks,
            f"artifacts_{stage}",
            not problems,
            f"{len(artifacts)} artefak cocok dengan sidik jari manifest"
            if not problems
            else "; ".join(problems),
        )

    # 4. Test tetap terkunci selama training.
    train_summary: dict[str, Any] = {}
    try:
        train_summary = read_json_artifact(artifacts_dir / TRAIN_SUMMARY_FILENAME)
    except (OSError, ValueError):
        pass
    train_stage = stages.get("train", {})
    locked_problems: list[str] = []
    if train_summary.get("test_read") is not False:
        locked_problems.append(
            f"train_summary.test_read={train_summary.get('test_read')!r}"
        )
    if train_stage.get("test_read") is not False:
        locked_problems.append(
            f"manifest train.test_read={train_stage.get('test_read')!r}"
        )
    if train_stage.get("test_locked") is not True:
        locked_problems.append(
            f"manifest train.test_locked={train_stage.get('test_locked')!r}"
        )
    _check(
        checks,
        "train_test_locked",
        not locked_problems,
        "test_read=false dan test_locked=true pada training"
        if not locked_problems
        else "; ".join(locked_problems),
    )

    # 5. Evaluasi membaca test dan metrik lengkap.
    metrics: dict[str, Any] = {}
    metrics_problems: list[str] = []
    try:
        metrics = read_json_artifact(artifacts_dir / EVALUATE_METRICS_FILENAME)
    except (OSError, ValueError) as exc:
        metrics_problems.append(f"metrik tidak bisa dibaca: {exc}")
    if metrics:
        missing_keys = [
            key for key in METRICS_REQUIRED_KEYS if key not in metrics
        ]
        if missing_keys:
            metrics_problems.append(
                "kunci metrik hilang: " + ", ".join(missing_keys)
            )
        if metrics.get("test_read") is not True:
            metrics_problems.append(
                f"metrics.test_read={metrics.get('test_read')!r}"
            )
        test_block = metrics.get("test")
        if not isinstance(test_block, dict):
            metrics_problems.append("blok 'test' tidak ada")
        else:
            missing_test = [
                key
                for key in TEST_METRICS_REQUIRED_KEYS
                if key not in test_block
            ]
            if missing_test:
                metrics_problems.append(
                    "kunci metrik test hilang: " + ", ".join(missing_test)
                )
        for key in ("cv", "roc_auc", "mcnemar", "feature_importance"):
            if not isinstance(metrics.get(key), dict):
                metrics_problems.append(f"blok '{key}' tidak ada")
        average_precision = metrics.get("average_precision")
        roc_auc_block = metrics.get("roc_auc")
        if not isinstance(average_precision, dict):
            metrics_problems.append("blok 'average_precision' tidak ada")
        else:
            if (
                isinstance(roc_auc_block, dict)
                and average_precision.get("score_definition")
                != roc_auc_block.get("score_definition")
            ):
                metrics_problems.append(
                    "score_definition average_precision != roc_auc"
                )
            if average_precision.get("positive_class") != PHISHING_CLASS:
                metrics_problems.append(
                    "average_precision.positive_class="
                    f"{average_precision.get('positive_class')!r}"
                )
            for name in ("selected", "random_forest", "svm"):
                value = average_precision.get(name)
                if not isinstance(value, (int, float)) or not (
                    0.0 <= float(value) <= 1.0
                ):
                    metrics_problems.append(
                        f"average_precision.{name}={value!r} tidak valid"
                    )
    evaluate_stage = stages.get("evaluate", {})
    if evaluate_stage.get("test_read") is not True:
        metrics_problems.append(
            f"manifest evaluate.test_read={evaluate_stage.get('test_read')!r}"
        )
    _check(
        checks,
        "evaluate_metrics",
        not metrics_problems,
        "test_read=true dan kunci metrik lengkap"
        if not metrics_problems
        else "; ".join(metrics_problems),
    )

    # 5b. Blok acceptance ada dan konsisten dengan konfigurasi serta metrik.
    acceptance_problems = _acceptance_problems(metrics, config)
    _check(
        checks,
        "acceptance_criteria",
        not acceptance_problems,
        "blok acceptance cocok dengan konfigurasi dan metrik test"
        if not acceptance_problems
        else "; ".join(acceptance_problems),
    )

    # 6. Model terpilih konsisten antara training, evaluasi, dan manifest.
    selection_problems: list[str] = []
    train_selected = train_summary.get("selected_model")
    evaluate_selected = metrics.get("selected_model")
    manifest_selected = evaluate_stage.get("selected_model")
    if not train_selected:
        selection_problems.append("selected_model training tidak ada")
    if evaluate_selected != train_selected:
        selection_problems.append(
            f"evaluate.selected_model={evaluate_selected!r} != "
            f"train.selected_model={train_selected!r}"
        )
    if manifest_selected != train_selected:
        selection_problems.append(
            f"manifest evaluate.selected_model={manifest_selected!r} != "
            f"train.selected_model={train_selected!r}"
        )
    _check(
        checks,
        "selected_model_consistent",
        not selection_problems,
        f"model terpilih: {train_selected}"
        if not selection_problems
        else "; ".join(selection_problems),
    )

    # 7. Metrik manifest cocok dengan artefak metrik.
    metric_consistency_problems: list[str] = []
    test_block = metrics.get("test") if isinstance(metrics, dict) else None
    if isinstance(test_block, dict):
        accuracy = test_block.get("accuracy")
        manifest_accuracy = evaluate_stage.get("test_accuracy")
        if manifest_accuracy is None or accuracy is None or abs(
            float(manifest_accuracy) - float(accuracy)
        ) > 1e-12:
            metric_consistency_problems.append(
                f"test_accuracy manifest={manifest_accuracy!r} != {accuracy!r}"
            )
        f1_block = test_block.get("f1", {})
        f1_phishing = f1_block.get("-1") if isinstance(f1_block, dict) else None
        manifest_f1 = evaluate_stage.get("test_f1_phishing")
        if manifest_f1 is None or f1_phishing is None or abs(
            float(manifest_f1) - float(f1_phishing)
        ) > 1e-12:
            metric_consistency_problems.append(
                f"test_f1_phishing manifest={manifest_f1!r} != {f1_phishing!r}"
            )
        ap_block = metrics.get("average_precision")
        ap_selected = (
            ap_block.get("selected") if isinstance(ap_block, dict) else None
        )
        manifest_ap = evaluate_stage.get("average_precision_phishing")
        if manifest_ap is None or ap_selected is None or abs(
            float(manifest_ap) - float(ap_selected)
        ) > 1e-12:
            metric_consistency_problems.append(
                "average_precision_phishing manifest="
                f"{manifest_ap!r} != {ap_selected!r}"
            )
    else:
        metric_consistency_problems.append("blok test tidak tersedia")
    _check(
        checks,
        "manifest_metrics_consistent",
        not metric_consistency_problems,
        "test_accuracy, test_f1_phishing, dan average_precision_phishing "
        "manifest cocok dengan metrik"
        if not metric_consistency_problems
        else "; ".join(metric_consistency_problems),
    )

    # 7b. Riwayat run append-only: entri terbaru ada dan cocok dengan artefak.
    history_problems: list[str] = []
    try:
        history_entries = read_run_entries(artifacts_dir)
    except (HistoryError, OSError) as exc:
        history_entries = []
        history_problems.append(f"riwayat run tidak bisa dibaca: {exc}")
    if not history_entries:
        if not history_problems:
            history_problems.append(
                "berkas riwayat run tidak ada atau kosong"
            )
    else:
        seen_run_ids: set[str] = set()
        for index, entry in enumerate(history_entries, start=1):
            run_id = entry.get("run_id")
            if not isinstance(run_id, str) or not run_id:
                history_problems.append(
                    f"entri riwayat #{index} tidak memuat run_id"
                )
            elif run_id in seen_run_ids:
                history_problems.append(f"run_id duplikat: {run_id}")
            else:
                seen_run_ids.add(run_id)
        latest = history_entries[-1]
        try:
            expected = build_run_entry(
                metrics, manifest, run_id=latest.get("run_id")
            )
        except HistoryError as exc:
            history_problems.append(
                f"entri riwayat terbaru tidak dapat direkonstruksi: {exc}"
            )
        else:
            if latest != expected:
                differing = sorted(
                    key
                    for key in set(expected) | set(latest)
                    if latest.get(key) != expected.get(key)
                )
                history_problems.append(
                    "entri riwayat terbaru tidak cocok dengan artefak "
                    "evaluasi/manifest: " + ", ".join(differing)
                )
    _check(
        checks,
        "run_history",
        not history_problems,
        f"{len(history_entries)} entri riwayat; entri terbaru cocok dengan "
        "artefak evaluasi dan manifest"
        if not history_problems
        else "; ".join(history_problems),
    )

    # 8. Prediksi memuat minimal tiga profil dengan label sah.
    prediction_problems: list[str] = []
    try:
        predictions = read_csv_artifact(artifacts_dir / PREDICTIONS_FILENAME)
    except (OSError, ValueError) as exc:
        predictions = None
        prediction_problems.append(f"predictions.csv tidak bisa dibaca: {exc}")
    if predictions is not None:
        if len(predictions) < MIN_PREDICTION_ROWS:
            prediction_problems.append(
                f"jumlah prediksi {len(predictions)} < {MIN_PREDICTION_ROWS}"
            )
        if PREDICTED_CODE_COLUMN not in predictions.columns:
            prediction_problems.append(
                f"kolom '{PREDICTED_CODE_COLUMN}' tidak ada"
            )
        else:
            invalid = sorted(
                {
                    int(value)
                    for value in predictions[PREDICTED_CODE_COLUMN]
                    if int(value) not in (-1, 1)
                }
            )
            if invalid:
                prediction_problems.append(
                    "predicted_code di luar {-1, 1}: "
                    + ", ".join(map(str, invalid))
                )
        if PHISHING_SCORE_COLUMN not in predictions.columns:
            prediction_problems.append(
                f"kolom '{PHISHING_SCORE_COLUMN}' tidak ada"
            )
        else:
            scores = pd.to_numeric(
                predictions[PHISHING_SCORE_COLUMN], errors="coerce"
            )
            if scores.isna().any():
                prediction_problems.append(
                    f"nilai '{PHISHING_SCORE_COLUMN}' tidak numerik atau kosong"
                )
            else:
                out_of_range = int((~scores.between(0.0, 1.0)).sum())
                if out_of_range:
                    prediction_problems.append(
                        f"nilai '{PHISHING_SCORE_COLUMN}' di luar rentang "
                        f"0..1 pada {out_of_range} baris"
                    )

    prediction_summary = None
    try:
        prediction_summary = read_json_artifact(
            artifacts_dir / PREDICT_SUMMARY_FILENAME
        )
    except (OSError, ValueError) as exc:
        prediction_problems.append(
            f"{PREDICT_SUMMARY_FILENAME} tidak bisa dibaca: {exc}"
        )
    if isinstance(prediction_summary, dict):
        score_definition = prediction_summary.get("score_definition")
        average_precision_block = (
            metrics.get("average_precision") if isinstance(metrics, dict) else None
        )
        if (
            isinstance(average_precision_block, dict)
            and score_definition
            != average_precision_block.get("score_definition")
        ):
            prediction_problems.append(
                "score_definition prediksi != average_precision evaluasi"
            )
        entries = prediction_summary.get("predictions")
        if not isinstance(entries, list):
            prediction_problems.append(
                "ringkasan prediksi tidak memuat daftar predictions"
            )
        elif predictions is not None:
            if len(entries) != len(predictions):
                prediction_problems.append(
                    f"jumlah skor ringkasan {len(entries)} != "
                    f"{len(predictions)} baris predictions.csv"
                )
            summary_scores: dict[str, float] = {}
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                profile = entry.get("profile")
                value = entry.get("phishing_score")
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not 0.0 <= float(value) <= 1.0
                ):
                    prediction_problems.append(
                        f"ringkasan '{profile}' tidak memuat "
                        f"{PHISHING_SCORE_COLUMN} 0..1 yang sah"
                    )
                    continue
                summary_scores[str(profile)] = float(value)
            if (
                predictions is not None
                and PHISHING_SCORE_COLUMN in predictions.columns
                and len(summary_scores) == len(predictions)
            ):
                for row in predictions.itertuples(index=False):
                    profile = str(getattr(row, "profile"))
                    csv_score = float(getattr(row, PHISHING_SCORE_COLUMN))
                    summary_score = summary_scores.get(profile)
                    if summary_score is None or abs(
                        summary_score - csv_score
                    ) > 1e-9:
                        prediction_problems.append(
                            f"{PHISHING_SCORE_COLUMN} profil '{profile}' "
                            "tidak sama antara predictions.csv dan ringkasan"
                        )
    predict_stage = stages.get("predict", {})
    if predict_stage.get("rows") != (
        len(predictions) if predictions is not None else None
    ):
        prediction_problems.append(
            f"manifest predict.rows={predict_stage.get('rows')!r} != "
            f"{len(predictions) if predictions is not None else None!r}"
        )
    if include_predict:
        _check(
            checks,
            "predictions_valid",
            not prediction_problems,
            f"{len(predictions) if predictions is not None else 0} prediksi sah"
            if not prediction_problems
            else "; ".join(prediction_problems),
        )

    # 9. Data mentah dan data bersih tidak berubah sidik jarinya.
    provenance_problems: list[str] = []
    try:
        preprocess_summary = read_json_artifact(
            artifacts_dir / PREPROCESS_SUMMARY_FILENAME
        )
        raw_path = Path(config.paths.raw_data)
        if not raw_path.is_file():
            provenance_problems.append(f"data mentah tidak ada: {raw_path}")
        elif preprocess_summary.get("raw_data_sha256") != sha256_file(raw_path):
            provenance_problems.append(
                "raw_data_sha256 tidak cocok dengan data mentah saat ini"
            )
    except (OSError, ValueError) as exc:
        provenance_problems.append(f"ringkasan preprocess tidak terbaca: {exc}")
    try:
        split_summary = read_json_artifact(
            artifacts_dir / SPLIT_SUMMARY_FILENAME
        )
        clean_path = Path(config.paths.raw_data).parent / CLEAN_DATA_FILENAME
        if not clean_path.is_file():
            provenance_problems.append(f"data bersih tidak ada: {clean_path}")
        elif split_summary.get("source_sha256") != sha256_file(clean_path):
            provenance_problems.append(
                "split_summary.source_sha256 tidak cocok dengan data bersih"
            )
    except (OSError, ValueError) as exc:
        provenance_problems.append(f"ringkasan split tidak terbaca: {exc}")
    _check(
        checks,
        "data_provenance",
        not provenance_problems,
        "sidik jari data mentah dan data bersih cocok"
        if not provenance_problems
        else "; ".join(provenance_problems),
    )

    failures = [check for check in checks if not check["passed"]]
    report: dict[str, Any] = {
        "passed": not failures,
        "checks": checks,
        "passed_count": len(checks) - len(failures),
        "total_count": len(checks),
    }
    if failures:
        detail = "\n".join(
            f"  - {check['name']}: {check['detail']}" for check in failures
        )
        raise SelfCheckError(
            f"Self-check gagal ({len(failures)} dari {len(checks)} cek):\n"
            f"{detail}"
        )
    return report


def run_all(config: Config) -> RunResult:
    """Jalankan seluruh lima tahap berurutan lalu self-check eksekusi penuh.

    Manifest baru disiapkan lebih dulu (:func:`start_manifest`); setiap tahap
    memperbarui manifest dan menulis artefaknya secara atomik. Bila satu tahap
    atau self-check gagal, manifest run sebelumnya (bila ada) dipulihkan agar
    artefak run lama tetap tercatat; error diteruskan apa adanya (CLI -> exit
    code 1) dan tahap lanjutan tidak dijalankan.

    Args:
        config: konfigurasi run yang sudah divalidasi.

    Returns:
        :class:`RunResult` dengan hasil tiap tahap dan laporan self-check.

    Raises:
        FileNotFoundError, SchemaError, SplitError, TrainError, EvaluateError,
        PredictError, SelfCheckError: bila tahap atau self-check gagal.
    """
    artifacts_dir = Path(config.paths.artifacts_dir)
    manifest_path = artifacts_dir / MANIFEST_FILENAME
    previous_manifest = (
        manifest_path.read_bytes() if manifest_path.is_file() else None
    )
    start_manifest(artifacts_dir, config)

    try:
        preprocess_result = run_preprocess(config)
        split_result = run_split(config)
        train_result = run_train(config)
        evaluate_result = run_evaluate(config)
        predict_result = run_predict(config)

        self_check = run_self_check(config)
    except BaseException:
        if previous_manifest is not None:
            tmp_path = manifest_path.with_name(
                f".{manifest_path.name}.restore.tmp"
            )
            tmp_path.write_bytes(previous_manifest)
            os.replace(tmp_path, manifest_path)
        raise

    manifest = load_manifest(artifacts_dir)
    return RunResult(
        manifest_path=manifest_path,
        manifest=manifest,
        preprocess=preprocess_result,
        split=split_result,
        train=train_result,
        evaluate=evaluate_result,
        predict=predict_result,
        self_check=self_check,
    )
