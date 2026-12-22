# Protokol split 70/15/15 dengan test terkunci

Konfigurasi lama memilih model berdasarkan akurasi test, sehingga test ikut mengarahkan keputusan model. Keputusan: data bersih dibagi terstratifikasi 70% train / 15% validation / 15% test; train dipakai untuk fitting dan cross-validation, validation untuk tuning dan pemilihan model, dan test hanya disentuh sekali pada evaluasi akhir. Alternatif 80/20 dengan CV di train ditolak karena tidak memisahkan keputusan pemilihan model dari angka yang dilaporkan.
