# Dataset phishing.csv

## Umum

Src: Kaggle.`dataset/phishing.csv` (read-only). 
- X = 30 fitur diskrit `{-1, 0, 1}` (`-1` berperilaku phishing, `0` netral, `1` legitimate)
- y = `class` (`-1` Phishing, `1` Legitimate). 
- Dataset bukan raw URL, melainkan profil web.

## Fitur

| # | Fitur | Artefak yang dinilai | Nilai |
|---|---|---|---|
| 1 | `UsingIP` | URL memakai alamat IP, bukan nama domain | -1 / 1 |
| 2 | `LongURL` | URL terlalu panjang | -1 / 0 / 1 |
| 3 | `ShortURL` | URL memakai layanan pemendek | -1 / 1 |
| 4 | `Symbol@` | URL memuat `@` | -1 / 1 |
| 5 | `Redirecting//` | URL memakai `//` pemindah | -1 / 1 |
| 6 | `PrefixSuffix-` | domain memakai awalan/akhiran `-` | -1 / 1 |
| 7 | `SubDomains` | jumlah subdomain | -1 / 0 / 1 |
| 8 | `HTTPS` | penggunaan HTTPS | -1 / 0 / 1 |
| 9 | `DomainRegLen` | usia registrasi domain | -1 / 1 |
| 10 | `Favicon` | favicon dimuat dari domain lain | -1 / 1 |
| 11 | `NonStdPort` | memakai port non-standar | -1 / 1 |
| 12 | `HTTPSDomainURL` | nama domain di URL memakai HTTPS | -1 / 1 |
| 13 | `RequestURL` | persentase akses ke luar domain | -1 / 1 |
| 14 | `AnchorURL` | tautan halaman ke situs lain | -1 / 0 / 1 |
| 15 | `LinksInScriptTags` | tautan di dalam script/tag | -1 / 0 / 1 |
| 16 | `ServerFormHandler` | formulir dikirim ke domain lain | -1 / 0 / 1 |
| 17 | `InfoEmail` | email tersedia di halaman | -1 / 1 |
| 18 | `AbnormalURL` | identitas URL dicatat aneh | -1 / 1 |
| 19 | `WebsiteForwarding` | halaman mengalihkan ke situs lain | 0 / 1 |
| 20 | `StatusBarCust` | status bar diubah | -1 / 1 |
| 21 | `DisableRightClick` | klik kanan dimatikan | -1 / 1 |
| 22 | `UsingPopupWindow` | memakai jendela pop-up | -1 / 1 |
| 23 | `IframeRedirection` | memakai iframe | -1 / 1 |
| 24 | `AgeofDomain` | usia domain sejak terdaftar | -1 / 1 |
| 25 | `DNSRecording` | domain tercatat di DNS | -1 / 1 |
| 26 | `WebsiteTraffic` | populasi trafik situs | -1 / 0 / 1 |
| 27 | `PageRank` | peringkat halaman | -1 / 1 |
| 28 | `GoogleIndex` | domain terindeks Google | -1 / 1 |
| 29 | `LinksPointingToPage` | jumlah tautan ke halaman | -1 / 0 / 1 |
| 30 | `StatsReport` | domain memakai layanan statistik/analitik | -1 / 1 |

## Properti

| Ukuran | Nilai |
|---|---|
| Baris mentah | 11.054 |
| Kolom | 32 (30 fitur + `class` + `Index`) |
| Missing value | 0 |
| Pola fitur unik | 5.785 |
| Baris duplikat pola | 5.269 |
| Pola konflik label | 64 |
| Pola suara seri | 13 |
| Baris bersih setelah dedupe | 5.772 |
| Distribusi mentah | Phishing 4.897 (44,30%) : Legitimate 6.157 (55,70%) |
| Distribusi bersih | Phishing 2.972 (51,5%) : Legitimate 2.800 (48,5%) |
| Split (seed 42) | train 4.040, validation 866, test 866 (test terkunci) |

## Tata letak hasil

```
dataset/
├── phishing.csv                    data mentah (read-only)
├── preprocessed.csv                data bersih hasil preprocess
└── split/
    ├── train/train.csv
    ├── validation/validation.csv
    └── test/test.csv
```

Penjelasan tiap tahap ada di:
- [preprocess.md](preprocess.md) — dedupe pola dan data bersih
- [split.md](split.md) — pembagian 70/15/15 dan test terkunci
- [train.md](train.md) — tuning, pemilihan model, refit, log training
- [evaluate.md](evaluate.md) — metrik akhir dan mAP
- [predict.md](predict.md) — prediksi profil sampel
