"""Orkestrasi ``compare`` multi-seed.

``python -m phishing compare --seeds 42,7,13`` menjalankan preprocessing
sekali di awal, lalu untuk setiap seed dalam urutan eksekusi menjalankan split,
training, dan evaluasi. Setiap evaluasi menambah tepat satu entri ke riwayat run
(``artifacts/runs.jsonl``). Prediksi tidak dijalankan; artefak tahap akhir
(model, metrik, manifest) mencerminkan seed terakhir.

Setelah semua seed selesai, :func:`run_self_check` memverifikasi invariant
empat tahap (preprocess, split, train, evaluate) pada konfigurasi efektif seed
terakhir, lalu ringkasan perbandingan ditulis ke
``artifacts/compare_summary.json``. Setiap baris ringkasan memuat metrik seed
tersebut dan selisihnya terhadap baris sebelumnya dalam urutan eksekusi:
``delta = current - previous`` untuk setiap kunci metrik riwayat run.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

from .artifacts import write_json_artifact
from .config import Config
from .evaluate import EvaluateResult, run_evaluate
from .history import RUN_METRIC_KEYS
from .manifest import MANIFEST_FILENAME, load_manifest, start_manifest
from .preprocess import PreprocessResult, run_preprocess
from .run import COMPARE_STAGE_ORDER, run_self_check
from .split import SplitResult, run_split
from .train import TrainResult, run_train

COMPARE_SUMMARY_FILENAME = "compare_summary.json"
DELTA_DEFINITION = "current - previous"
DELTA_DESCRIPTION = (
    "Selisih metrik baris sekarang dikurangi baris sebelumnya dalam urutan "
    "eksekusi seed (current - previous); nilai positif berarti metrik sekarang "
    "lebih besar."
)


@dataclass(frozen=True)
class CompareResult:
    """Hasil perbandingan multi-seed beserta artefak dan self-check.

    Attributes:
        summary_path: lokasi ringkasan perbandingan JSON.
        summary: isi ringkasan perbandingan (baris per seed dan delta).
        entries: entri riwayat run yang ditambahkan, sesuai urutan eksekusi.
        manifest_path: lokasi manifest run.
        manifest: manifest akhir (mencerminkan seed terakhir).
        preprocess: hasil preprocessing yang dijalankan sekali di awal.
        split: hasil split seed terakhir.
        train: hasil training seed terakhir.
        evaluate: hasil evaluasi seed terakhir.
        self_check: laporan self-check empat tahap pada seed terakhir.
    """

    summary_path: Path
    summary: dict[str, Any]
    entries: list[dict[str, Any]]
    manifest_path: Path
    manifest: dict[str, Any]
    preprocess: PreprocessResult
    split: SplitResult
    train: TrainResult
    evaluate: EvaluateResult
    self_check: dict[str, Any]


def parse_seeds(
    spec: str | Sequence[int] | None, *, default_seed: int
) -> list[int]:
    """Ubah spesifikasi ``--seeds`` menjadi daftar seed berurutan.

    ``None`` berarti memakai seed dari konfigurasi. String dipisah koma,
    misalnya ``"42,7,13"``; entri kosong atau bukan bilangan bulat ditolak
    dengan :class:`ValueError`.
    """
    if spec is None:
        return [int(default_seed)]
    if isinstance(spec, str):
        text = spec.strip()
        if not text:
            raise ValueError(
                "Daftar seed kosong; gunakan misalnya --seeds 42,7,13."
            )
        seeds: list[int] = []
        for part in text.split(","):
            token = part.strip()
            if not token:
                raise ValueError(
                    f"Daftar seed tidak valid: {spec!r} memuat entri kosong; "
                    "gunakan format seperti 42,7,13."
                )
            try:
                seeds.append(int(token))
            except ValueError as exc:
                raise ValueError(
                    f"Seed tidak valid: {token!r} bukan bilangan bulat; "
                    "gunakan format seperti 42,7,13."
                ) from exc
        return seeds
    seeds = []
    for item in spec:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(
                f"Seed tidak valid: {item!r} bukan bilangan bulat."
            )
        seeds.append(int(item))
    if not seeds:
        raise ValueError("Daftar seed kosong; berikan minimal satu seed.")
    return seeds


def with_seed(config: Config, seed: int) -> Config:
    """Salinan konfigurasi efektif dengan seed (termasuk ``raw["seed"]``)."""
    value = int(seed)
    return replace(config, seed=value, raw={**config.raw, "seed": value})


def build_comparison_summary(
    entries: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Bangun ringkasan perbandingan dari entri riwayat run berurutan."""
    rows: list[dict[str, Any]] = []
    previous_metrics: dict[str, Any] | None = None
    for entry in entries:
        metrics = {
            key: entry["metrics"][key] for key in RUN_METRIC_KEYS
        }
        deltas: dict[str, Any] | None
        if previous_metrics is None:
            deltas = None
        else:
            deltas = {
                key: metrics[key] - previous_metrics[key]
                for key in RUN_METRIC_KEYS
            }
        rows.append(
            {
                "run_id": entry["run_id"],
                "seed": entry["seed"],
                "selected_model": entry["selected_model"],
                "metrics": metrics,
                "acceptance_passed": entry["acceptance_passed"],
                "deltas": deltas,
            }
        )
        previous_metrics = metrics
    if not rows:
        raise ValueError("Ringkasan perbandingan membutuhkan minimal satu seed.")
    return {
        "stage": "compare",
        "seeds": [row["seed"] for row in rows],
        "delta_definition": DELTA_DEFINITION,
        "delta_description": DELTA_DESCRIPTION,
        "metric_keys": list(RUN_METRIC_KEYS),
        "entries": rows,
        "last_seed": rows[-1]["seed"],
    }


def run_compare(
    config: Config, *, seeds: str | Sequence[int] | None = None
) -> CompareResult:
    """Jalankan perbandingan multi-seed tanpa tahap prediksi.

    Preprocessing dijalankan sekali dengan konfigurasi dasar; setiap seed
    memakai konfigurasi efektif sendiri (``seed`` dan ``raw["seed"]``)
    untuk split, training, dan evaluasi. Manifest run sebelumnya (bila ada)
    dipulihkan bila terjadi kegagalan, sama seperti :func:`phishing.run.run_all`.
    """
    resolved_seeds = parse_seeds(seeds, default_seed=config.seed)
    artifacts_dir = Path(config.paths.artifacts_dir)
    manifest_path = artifacts_dir / MANIFEST_FILENAME
    previous_manifest = (
        manifest_path.read_bytes() if manifest_path.is_file() else None
    )
    start_manifest(artifacts_dir, config)

    try:
        preprocess_result = run_preprocess(config)
        entries: list[dict[str, Any]] = []
        split_result: SplitResult | None = None
        train_result: TrainResult | None = None
        evaluate_result: EvaluateResult | None = None
        for seed in resolved_seeds:
            seed_config = with_seed(config, seed)
            split_result = run_split(seed_config)
            train_result = run_train(seed_config)
            evaluate_result = run_evaluate(seed_config)
            entries.append(evaluate_result.history_entry)

        final_config = with_seed(config, resolved_seeds[-1])
        self_check = run_self_check(final_config, include_predict=False)
        summary = build_comparison_summary(entries)
        summary_path = write_json_artifact(
            artifacts_dir / COMPARE_SUMMARY_FILENAME, summary
        )
    except BaseException:
        if previous_manifest is not None:
            tmp_path = manifest_path.with_name(
                f".{manifest_path.name}.restore.tmp"
            )
            tmp_path.write_bytes(previous_manifest)
            os.replace(tmp_path, manifest_path)
        raise

    assert split_result is not None
    assert train_result is not None
    assert evaluate_result is not None
    manifest = load_manifest(artifacts_dir)
    return CompareResult(
        summary_path=summary_path,
        summary=summary,
        entries=entries,
        manifest_path=manifest_path,
        manifest=manifest,
        preprocess=preprocess_result,
        split=split_result,
        train=train_result,
        evaluate=evaluate_result,
        self_check=self_check,
    )
