# Paket `src/phishing` dengan CLI per tahap

Workflow dipecah menjadi paket `src/phishing/` dengan satu modul per tahap (`preprocess`, `split`, `train`, `evaluate`, `predict`) plus modul bersama untuk config, artefak, dan manifest. Satu perintah `uv run python -m phishing run` menjalankan seluruh alur; subcommand per tahap memungkinkan tahap dijalankan ulang secara terpisah. Notebook `src/demo.ipynb` dan tes mengimpor library yang sama. Alternatif file datar di `src/` ditolak karena orkestrator dan modul tahap bercampur; folder per tahap ditolak sebagai overkill untuk 4–5 tahap.
