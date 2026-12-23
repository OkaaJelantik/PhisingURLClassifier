# Handoff Dev → Sesi Laporan (brief)

Status: semua ticket #13–#19 (anak spec #12) selesai, commit `2e67241`..`9b309dc`, issue #12–#19 CLOSED.
Cakupan: **implementasi kode baru**; `output/laporan.md` dan `output/laporan.docx` sengaja belum disentuh.

## 1. Perubahan besar dari versi lama
- Pipeline lama 7 tahap dengan split 80/20 + diagnostik seen/unseen dan file `src/pipeline.py` **dipensiunkan** (ADR 0009). Tidak ada lagi dua jalur eksekusi.
- Kode kini paket `src/phishing/` dengan **lima tahap** dan CLI `python -m phishing <tahap>`.
- Split baru **70% train / 15% validation / 15% test**, terstratifikasi, seed 42, test terkunci sampai evaluasi akhir.
- Dedupe per **pola fitur** (suara terbanyak; pola konflik & seri dibuang): 11.054 → 5.772 baris.
- Notebook `src/demo.ipynb` ditulis ulang: hanya memakai library `phishing` yang sama dengan CLI; otomatis menjalankan `run_all` bila artefak belum ada.
- Model disimpan `pickle` `.pkl` (bukan `.joblib`); tidak ada import langsung `joblib`/`scipy` (menjaga guardrail dependensi).

## 2. Alur lima tahap (`src/phishing/`)
| Tahap | Modul | Inti |
|---|---|---|
| Preprocess | `preprocess.py` | validasi skema, buang `Index`, dedupe pola fitur → 5.772 baris (2.972 phishing / 2.800 legit) |
| Split | `split.py` | 70/15/15 → 4.040 / 866 / 866; test terkunci (`test_locked: true`) |
| Train | `train.py` | kandidat Dummy, RF, SVM RBF; `GridSearchCV` 5-fold di train; pilih via F1 phishing validation; refit train+validation; test tidak dibaca |
| Evaluate | `evaluate.py` | evaluasi sekali di test; metrik per kelas, macro, classification report, confusion matrix, Wilson 95% CI; 5-fold CV; ROC-AUC; McNemar RF vs SVM (hanya baris test phishing); feature importance RF; 3 plot |
| Predict | `predict.py` | baca `samples/profiles.csv` minimal 3 profil, pakai `model_selected.pkl`, tulis `predictions.csv` + `predict_summary.json`; tidak membaca test |

Orkestrasi: `run.py` menjalankan 5 tahap + `run_self_check` **13 cek** dan menulis `artifacts/manifest.json`; bila gagal, manifest sukses sebelumnya dipulihkan. CLI per tahap di `cli.py`; konfigurasi tunggal di `configs/train.toml`; subcommand `evaluate` mencetak Accuracy/Precision/Recall/F1/Confusion.

## 3. Hasil run terakhir (seed 42, artefak di `artifacts/`)
- Model terpilih: **Random Forest** (`n_estimators=100`, `max_depth=20`, `min_samples_leaf=1`).
- Test 866 baris: **accuracy 95,73%**; phishing (kelas `-1`): precision 0,9616, recall 0,9552, F1 0,9584; macro F1 0,9572.
- Confusion matrix `[[426, 20], [17, 403]]` (TP 426, FN 20, FP 17, TN 403).
- CV 5-fold di train — RF: accuracy 95,77% ± 0,56%, F1 phishing 95,87% ± 0,53%; SVM: accuracy 95,57% ± 0,28%, F1 phishing 95,69% ± 0,25%.
- ROC-AUC model terpilih 0,9930 (SVM 0,9931).
- McNemar (446 baris test phishing): b=4, c=7, both_right=422, both_wrong=13, chi-square koreksi kontinuitas 0,3636, p=0,5465 (eksak binomial 0,5488) → tidak signifikan.
- Feature importance RF: `HTTPS` 0,3238; `AnchorURL` 0,2430; `SubDomains` 0,0560; `PrefixSuffix-` 0,0537; `WebsiteTraffic` 0,0533 (top-10 = 0,8590 total).
- Prediksi 3 profil: `Phising32Source` → Phishing (benar), `ISA` → Legitimate (benar), `phishunt` → Legitimate (salah); 2/3 benar.

Plot: `output/confusion_matrix_best.png`, `output/model_comparison.png`, `output/feature_importance.png`.
Artefak data/model: `artifacts/preprocessed.csv`, `train.csv`, `validation.csv`, `test.csv`, `evaluate_metrics.json`, `best_params.json`, `train_summary.json`, `model_selected.pkl`, `model_rf.pkl`, `model_svm.pkl`, `predictions.csv`, `predict_summary.json`, `manifest.json`.

## 4. File yang ditambah/diubah/dihapus
- **Baru:** `src/phishing/{__init__,__main__,config,artifacts,manifest,preprocess,split,train,evaluate,predict,run,cli}.py`; `configs/train.toml`; `samples/profiles.csv`; `tests/{conftest,test_config,test_preprocess,test_split,test_train,test_evaluate,test_predict,test_cli_e2e,test_run_e2e}.py`; ADR `0001`–`0009` (0009 = pensiun pipeline lama); `pyproject.toml` (deps: pandas, numpy, scikit-learn, matplotlib, seaborn, jupyterlab, ipykernel, nbconvert; dev: pytest).
- **Dihapus:** `src/pipeline.py` (satu jalur eksekusi).
- **Diubah:** `src/demo.ipynb` (16 sel, import paket `phishing`, auto-run bila artefak belum ada), `PRD.md`, `README.md`, `GLOSSARY.md`, `docs/adr/0005-cakupan-evaluasi.md` (catatan McNemar khusus phishing sesuai ticket #16), `context/project.md`, `AGENTS.md` (jumlah graph 14 komponen / 25 koneksi).
- **Tidak diubah (read-only):** `dataset/phishing.csv`, `regresi3.py`. **Belum diubah (ranah laporan):** `output/laporan.md`, `output/laporan.docx`.

## 5. Commit
`2e67241` fondasi paket/config/manifest/preprocess → `23ce354` split → `372084e` training → `3fbfeb8` evaluasi + plot → `e89423c` prediksi → `b7d8cb3` orkestrasi run + self-check → `773d646` pensiun pipeline lama + selaraskan dokumen → `9b309dc` lepas dependensi implisit (`pickle`/`math`), CLI evaluate cetak metrik, predict min 3 profil, manifest dipulihkan saat run gagal.

## 6. Catatan untuk sesi laporan
- Laporan lama masih memuat angka 80/20 dan angka 97,38% (seen/unseen) — semua angka di bagian 3 di atas adalah hasil workflow baru dan menggantikannya.
- Verifikasi: `uv run pytest -q` → 67 passed; `uv run python -m phishing run` → 13/13 cek lulus; notebook dieksekusi tanpa error. Jalankan ulang `uv run python -m phishing run` bila butuh regenerasi artefak/plot.
- McNemar hanya subset phishing (`mcnemar.subset = "phishing"`, `rows = 446`) karena ticket #16; ini mempersempit bunyi spec yang menyebut "pada test".
- Wilson 95% CI dan exact binomial tetap ada (fitur tambahan); `scipy`/`joblib` dihapus dari import kode agar sesuai daftar dependensi PRD.
