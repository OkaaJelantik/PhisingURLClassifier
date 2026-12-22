# Pensiunkan `src/pipeline.py` sebagai jalur eksekusi

Setelah `uv run python -m phishing run` end-to-end terbukti membentuk seluruh artefak, manifest, plot, dan lulus self-check, skrip `src/pipeline.py` lama (split 80/20, diagnostik seen/unseen, pemilihan model di test) dihapus. Keputusan: paket `src/phishing/` menjadi satu-satunya jalur eksekusi yang dipakai CLI, notebook `src/demo.ipynb`, dan tes. Alternatif mempertahankan `src/pipeline.py` sebagai alias atau jalur legacy ditolak karena dua jalur eksekusi dapat menghasilkan artefak dan angka yang berbeda.
