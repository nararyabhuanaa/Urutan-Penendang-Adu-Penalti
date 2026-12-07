# Analisis Kompleksitas Algoritma: Urutan Penendang Adu Penalti (`n!`)

Aplikasi Streamlit sederhana untuk membandingkan *running time* algoritma faktorial **iteratif** dan **rekursif** pada studi kasus jumlah kemungkinan urutan penendang adu penalti dari `n` pemain (`n!`).

## Fitur

- **Mode Data klub**: memilih klub dari dataset `FIFA17_official_data.csv` untuk melihat daftar pemain dan menghitung `n!` sesuai jumlah pemain di klub tersebut.
- **Mode Multi-n**: menguji beberapa ukuran input `n` sekaligus (`1` sampai `10.000`).
- **Pilihan algoritma**: `Iteratif`, `Rekursif`, atau `Bandingkan keduanya`.
- **Visualisasi & analisis**: tabel perbandingan waktu (detik & ms), grafik *running time* (skala normal atau logaritmik), serta estimasi kompleksitas (*slope* log-log dan rasio penggandaan untuk `n >= 500`).

## Struktur File

- `app.py` — kode utama aplikasi Streamlit.
- `FIFA17_official_data.csv` — dataset pemain dan klub FIFA 17 (kolom `Name` dan `Club`).
- `requirements.txt` — daftar dependensi Python (`streamlit`, `pandas`, `numpy`, `matplotlib`).

## Cara Menjalankan Secara Lokal

1. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan aplikasi:
   ```bash
   streamlit run app.py
   ```
