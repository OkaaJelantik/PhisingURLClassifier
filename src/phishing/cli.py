"""Command line interface ``python -m phishing``.

Subcommand yang tersedia: ``preprocess``, ``split``, ``train``, ``evaluate``,
``predict``, dan ``run`` (orkestrasi lima tahap + self-check).
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

import pandas as pd

from . import __version__
from .config import DEFAULT_CONFIG_PATH, Config, ConfigError, load_config
from .manifest import ManifestError
from .preprocess import SchemaError, run_preprocess
from .split import SplitError, run_split
from .train import TrainError, run_train


def build_parser() -> argparse.ArgumentParser:
    """Bangun parser CLI beserta seluruh subcommand tahap."""
    parser = argparse.ArgumentParser(
        prog="python -m phishing",
        description="Workflow klasifikasi deteksi website phishing.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--config",
        "-c",
        default=DEFAULT_CONFIG_PATH,
        help=f"berkas konfigurasi TOML (default: {DEFAULT_CONFIG_PATH})",
    )
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="TAHAP")

    preprocess_parser = subparsers.add_parser(
        "preprocess",
        help="validasi data mentah lalu dedupe pola fitur menjadi data bersih",
    )
    preprocess_parser.add_argument(
        "--config",
        "-c",
        default=argparse.SUPPRESS,
        help=f"berkas konfigurasi TOML (default: {DEFAULT_CONFIG_PATH})",
    )
    preprocess_parser.set_defaults(handler=_handle_preprocess)

    split_parser = subparsers.add_parser(
        "split",
        help="bagi data bersih terstratifikasi 70/15/15 (test terkunci)",
    )
    split_parser.add_argument(
        "--config",
        "-c",
        default=argparse.SUPPRESS,
        help=f"berkas konfigurasi TOML (default: {DEFAULT_CONFIG_PATH})",
    )
    split_parser.set_defaults(handler=_handle_split)

    train_parser = subparsers.add_parser(
        "train",
        help="tuning GridSearchCV, pilih model di validation, refit train+val",
    )
    train_parser.add_argument(
        "--config",
        "-c",
        default=argparse.SUPPRESS,
        help=f"berkas konfigurasi TOML (default: {DEFAULT_CONFIG_PATH})",
    )
    train_parser.set_defaults(handler=_handle_train)

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="evaluasi akhir model terpilih sekali pada test yang terkunci",
    )
    evaluate_parser.add_argument(
        "--config",
        "-c",
        default=argparse.SUPPRESS,
        help=f"berkas konfigurasi TOML (default: {DEFAULT_CONFIG_PATH})",
    )
    evaluate_parser.set_defaults(handler=_handle_evaluate)

    predict_parser = subparsers.add_parser(
        "predict",
        help="prediksi profil sampel dari CSV memakai model terpilih",
    )
    predict_parser.add_argument(
        "--config",
        "-c",
        default=argparse.SUPPRESS,
        help=f"berkas konfigurasi TOML (default: {DEFAULT_CONFIG_PATH})",
    )
    predict_parser.set_defaults(handler=_handle_predict)

    run_parser = subparsers.add_parser(
        "run",
        help="jalankan kelima tahap berurutan lalu self-check eksekusi penuh",
    )
    run_parser.add_argument(
        "--config",
        "-c",
        default=argparse.SUPPRESS,
        help=f"berkas konfigurasi TOML (default: {DEFAULT_CONFIG_PATH})",
    )
    run_parser.set_defaults(handler=_handle_run)
    return parser


def _handle_preprocess(config: Config) -> int:
    result = run_preprocess(config)
    summary = result.summary
    print("Tahap preprocessing selesai.")
    print(
        f"  Data mentah : {summary['rows_raw']} baris, "
        f"{summary['patterns_raw']} pola fitur"
    )
    print(
        f"  Duplikat    : {summary['duplicate_rows']} baris, "
        f"{summary['conflict_patterns']} pola konflik, "
        f"{summary['tie_patterns']} pola seri dibuang"
    )
    distribution = summary["class_distribution"]
    print(
        f"  Data bersih : {summary['rows_clean']} baris "
        f"(phishing={distribution['-1']}, legitimate={distribution['1']})"
    )
    print(f"  Artefak     : {result.clean_data_path}")
    print(f"  Ringkasan   : {result.summary_path}")
    print(f"  Manifest    : {result.manifest_path}")
    return 0


def _handle_split(config: Config) -> int:
    result = run_split(config)
    summary = result.summary
    rows = summary["rows"]
    distribution = summary["class_distribution"]
    print("Tahap split selesai (test terkunci untuk evaluasi akhir).")
    print(
        f"  Data bersih : {summary['rows_clean']} baris, "
        f"seed={summary['seed']}, rasio="
        f"{summary['ratios']['train']:g}/"
        f"{summary['ratios']['validation']:g}/"
        f"{summary['ratios']['test']:g}"
    )
    for name in ("train", "validation", "test"):
        print(
            f"  {name.capitalize():<11}: {rows[name]} baris "
            f"(phishing={distribution[name]['-1']}, "
            f"legitimate={distribution[name]['1']})"
        )
    print(f"  Artefak     : {result.train_path.parent}")
    print(f"  Ringkasan   : {result.summary_path}")
    print(f"  Manifest    : {result.manifest_path}")
    return 0


def _handle_train(config: Config) -> int:
    result = run_train(config)
    summary = result.summary
    rows = summary["rows"]
    selection = summary["selection"]
    print("Tahap training selesai (test tidak dibaca; tetap terkunci).")
    print(
        f"  Data        : train={rows['train']} baris, "
        f"validation={rows['validation']} baris, "
        f"refit={rows['train_validation']} baris"
    )
    print(
        f"  Tuning      : GridSearchCV {summary['cv_folds']}-fold "
        f"terstratifikasi, seed={summary['seed']}, "
        f"metrik={selection['metric']} (tie-break {selection['tie_break']})"
    )
    for name in ("random_forest", "svm", "dummy"):
        metrics = summary["models"][name]["validation"]
        print(
            f"  {name:<12}: validation F1(phishing)="
            f"{metrics['f1_phishing']:.4f}, accuracy={metrics['accuracy']:.4f}"
        )
    selected = selection["selected_model"]
    selected_metrics = summary["models"][selected]["validation"]
    print(
        f"  Terpilih    : {selected} "
        f"(F1={selected_metrics['f1_phishing']:.4f}, "
        f"accuracy={selected_metrics['accuracy']:.4f})"
    )
    print(f"  Model       : {result.selected_model_path}")
    print(f"  Model RF    : {result.rf_model_path}")
    print(f"  Model SVM   : {result.svm_model_path}")
    print(f"  Parameter   : {result.best_params_path}")
    print(f"  Ringkasan   : {result.summary_path}")
    print(f"  Manifest    : {result.manifest_path}")
    return 0


def _handle_evaluate(config: Config) -> int:
    from .evaluate import run_evaluate

    result = run_evaluate(config)
    test_metrics = result.metrics["test"]
    print("Tahap evaluasi selesai (test dievaluasi sekali).")
    print(f"  Accuracy    : {test_metrics['accuracy']:.4f}")
    print(f"  Precision   : {test_metrics['precision']['-1']:.4f}")
    print(f"  Recall      : {test_metrics['recall']['-1']:.4f}")
    print(f"  F1-Score    : {test_metrics['f1']['-1']:.4f}")
    print(
        f"  Confusion   : {test_metrics['confusion_matrix']['matrix']}"
    )
    print(
        "  Average precision (mAP): "
        f"{result.metrics['average_precision']['selected']:.4f}"
    )
    _print_acceptance(result.metrics["acceptance"])
    print(f"  Metrik      : {result.metrics_path}")
    for name, path in result.plot_paths.items():
        print(f"  Plot {name:<10}: {path}")
    print(f"  Manifest    : {result.manifest_path}")
    print(
        f"  Riwayat     : {result.history_count} entri "
        f"({result.history_path})"
    )
    return 0


def _print_acceptance(acceptance: dict) -> None:
    """Cetak status kriteria penerimaan beserta target, capaian, selisih."""
    status = "LULUS" if acceptance["passed"] else "TIDAK LULUS"
    print(f"  Acceptance  : {status}")
    for name, item in acceptance["criteria"].items():
        verdict = "lulus" if item["pass"] else "tidak lulus"
        print(
            f"    {name:<12}: target={item['target']:.4f}, "
            f"capaian={item['achieved']:.4f}, "
            f"selisih={item['difference']:+.4f} -> {verdict}"
        )


def _print_prediction_scores(summary: dict) -> None:
    """Cetak skor phishing per profil dari ringkasan prediksi."""
    entries = summary.get("predictions", [])
    print("  Skor phishing per profil:")
    for entry in entries:
        score = entry.get("phishing_score")
        score_text = f"{score:.4f}" if isinstance(score, (int, float)) else "?"
        print(
            f"    {entry.get('profile', '?')}: phishing_score={score_text} "
            f"(prediksi={entry.get('predicted_label', '?')}, "
            f"benar={entry.get('correct')})"
        )


def _handle_predict(config: Config) -> int:
    from .predict import run_predict

    result = run_predict(config)
    print("Tahap prediksi selesai.")
    print(f"  Profil      : {result.summary.get('rows', '?')} baris")
    _print_prediction_scores(result.summary)
    print(f"  Prediksi    : {result.predictions_path}")
    print(f"  Ringkasan   : {result.summary_path}")
    print(f"  Manifest    : {result.manifest_path}")
    return 0


def _handle_run(config: Config) -> int:
    from .run import run_all

    result = run_all(config)
    preprocess_summary = result.preprocess.summary
    split_summary = result.split.summary
    train_summary = result.train.summary
    metrics = result.evaluate.metrics
    test_metrics = metrics["test"]
    prediction_summary = result.predict.summary

    print("=== Tahap 1/5: preprocessing ===")
    print(
        f"  Data mentah : {preprocess_summary['rows_raw']} baris -> "
        f"data bersih {preprocess_summary['rows_clean']} baris "
        f"({preprocess_summary['duplicate_rows']} duplikat, "
        f"{preprocess_summary['conflict_patterns']} pola konflik, "
        f"{preprocess_summary['tie_patterns']} pola seri dibuang)"
    )
    print("=== Tahap 2/5: split ===")
    rows = split_summary["rows"]
    print(
        f"  train={rows['train']}, validation={rows['validation']}, "
        f"test={rows['test']} (test terkunci untuk evaluasi akhir)"
    )
    print("=== Tahap 3/5: training ===")
    print(
        f"  Model terpilih: {train_summary['selected_model']} "
        f"(GridSearchCV {train_summary['cv_folds']}-fold, "
        f"seed={train_summary['seed']}, test_read={train_summary['test_read']})"
    )
    print("=== Tahap 4/5: evaluasi ===")
    print(f"  Model       : {metrics['selected_model']}")
    print(f"  Test        : {test_metrics['rows']} baris")
    print(f"  Accuracy    : {test_metrics['accuracy']:.4f}")
    print(
        f"  F1 phishing : {test_metrics['f1']['-1']:.4f}, "
        f"F1 macro={test_metrics['macro']['f1']:.4f}"
    )
    print(
        f"  Precision/Recall phishing: "
        f"{test_metrics['precision']['-1']:.4f} / "
        f"{test_metrics['recall']['-1']:.4f}"
    )
    print(
        f"  Confusion matrix: "
        f"{test_metrics['confusion_matrix']['matrix']}"
    )
    print(f"  ROC-AUC     : {metrics['roc_auc']['selected']:.4f}")
    print(
        "  Average precision (mAP): "
        f"{metrics['average_precision']['selected']:.4f}"
    )
    _print_acceptance(metrics["acceptance"])
    print(f"  Metrik      : {result.evaluate.metrics_path}")
    for name, path in result.evaluate.plot_paths.items():
        print(f"  Plot {name:<10}: {path}")
    print(
        f"  Riwayat     : {result.evaluate.history_count} entri "
        f"({result.evaluate.history_path})"
    )
    print("=== Tahap 5/5: prediksi ===")
    print(f"  Profil      : {prediction_summary.get('rows', '?')} baris")
    _print_prediction_scores(prediction_summary)
    print(f"  Prediksi    : {result.predict.predictions_path}")
    print("=== Self-check ===")
    for check in result.self_check["checks"]:
        print(f"  [OK] {check['name']}: {check['detail']}")
    print(
        f"  {result.self_check['passed_count']}/"
        f"{result.self_check['total_count']} cek lulus"
    )
    print("=== Manifest ===")
    print(f"  Manifest    : {result.manifest_path}")
    print(f"  Seed        : {result.manifest['seed']}")
    print(
        "  Tahap       : " + ", ".join(result.manifest["stages"])
    )
    print(
        "  Config hash : " + result.manifest["config_sha256"]
    )
    print("Run end-to-end selesai; self-check lulus.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Jalankan CLI dan kembalikan exit code (0 sukses, non-nol gagal)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        return int(args.handler(config))
    except (
        ConfigError,
        SchemaError,
        SplitError,
        TrainError,
        ManifestError,
        ValueError,
        FileNotFoundError,
        OSError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        print(f"Error: data tidak bisa dibaca: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
