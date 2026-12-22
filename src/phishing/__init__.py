"""Paket workflow klasifikasi deteksi website phishing.

Paket ini menyediakan satu modul per tahap (``preprocess``, ``split``,
``train``, ``evaluate``, ``predict``) plus modul bersama untuk konfigurasi,
artefak tahap, dan manifest run. Tahap-tahap berkomunikasi lewat artefak di
``artifacts/`` sesuai ADR 0003.
"""

__version__ = "0.1.0"
