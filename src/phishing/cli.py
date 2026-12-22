"""Command line interface ``python -m phishing``.

Subcommand yang tersedia saat ini: ``preprocess`` dan ``split``. Tiket
berikutnya menambahkan ``train``, ``evaluate``, ``predict``, dan ``run`` pada
parser yang sama.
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
        ManifestError,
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
