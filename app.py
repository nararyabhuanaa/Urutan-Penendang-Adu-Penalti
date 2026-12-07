"""
Aplikasi AKA: Perbandingan running time faktorial Iteratif vs Rekursif.
Topik   : banyaknya kemungkinan urutan penendang adu penalti dari n pemain = n!
Dataset : FIFA17_official_data.csv (kolom "Name" dan "Club")
Jalankan: streamlit run app.py
Mantap
"""
import os
import re
import sys
import time
import threading

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- konfigurasi
NAMA_FILE = "FIFA17_official_data.csv"
BATAS_N = 10000                     # batas maksimum n
ULANG = 5                           # jumlah pengulangan untuk rata-rata waktu
KANDIDAT_STACK = (
    32 * 1024 * 1024,   # 32 MB
    16 * 1024 * 1024,   # 16 MB
    8 * 1024 * 1024,    # 8 MB
    0,                  # ukuran stack default OS
)
PILIHAN_ALGO = ["Iteratif", "Rekursif", "Bandingkan keduanya"]

sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))   # izinkan rekursi sedalam 10.000 level
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)   # len(str(n!)) tidak dibatasi untuk n besar


# ---------------------------------------------------------------- data
@st.cache_data
def load_data():
    """Baca CSV sekali saja (di-cache), hanya kolom Name dan Club."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), NAMA_FILE)
    return pd.read_csv(path, usecols=["Name", "Club"])


def ambil_pemain(klub):
    """Ambil daftar nama pemain dari satu klub (di luar pengukuran waktu)."""
    df = load_data()
    return df.loc[df["Club"] == klub, "Name"].dropna().tolist()


# ---------------------------------------------------------------- algoritma
def fakt_iteratif(n):
    """n! secara iteratif: loop 1..n, hasil dikalikan i. Waktu O(n) perkalian."""
    hasil = 1
    for i in range(1, n + 1):
        hasil *= i
    return hasil


def fakt_rekursif(n):
    """n! secara rekursif: n * (n-1)!, base case n <= 1 mengembalikan 1."""
    if n <= 1:
        return 1
    return n * fakt_rekursif(n - 1)


def ukur_rekursif(n, ulang=ULANG):
    """
    Jalankan dan ukur fakt_rekursif(n) sebanyak `ulang` kali di thread dengan
    ukuran stack yang didukung OS agar waktu pembuatan thread tidak ikut terukur.
    """
    wadah = {}

    def target():
        try:
            total, hasil = 0.0, None
            for _ in range(ulang):
                mulai = time.perf_counter()
                hasil = fakt_rekursif(n)
                total += time.perf_counter() - mulai
            wadah["waktu"] = total / ulang
            wadah["hasil"] = hasil
        except Exception as e:      # termasuk RecursionError
            wadah["error"] = e

    t = None
    for ukuran in KANDIDAT_STACK:
        stack_lama = None
        try:
            stack_lama = threading.stack_size(ukuran)
            t = threading.Thread(target=target)
            t.start()
            break
        except (ValueError, RuntimeError, MemoryError):
            t = None
        finally:
            if stack_lama is not None:
                threading.stack_size(stack_lama)   # kembalikan agar thread lain normal

    if t is None:
        return ukur(fakt_rekursif, n, ulang)

    t.join()

    if "error" in wadah:
        raise wadah["error"]
    return wadah["waktu"], wadah["hasil"]


# ---------------------------------------------------------------- pengukuran
def ukur(fungsi, n, ulang=ULANG):
    """Jalankan fungsi(n) sebanyak `ulang` kali; kembalikan (rata-rata detik, hasil)."""
    total, hasil = 0.0, None
    for _ in range(ulang):
        mulai = time.perf_counter()
        hasil = fungsi(n)
        total += time.perf_counter() - mulai
    return total / ulang, hasil


def jalankan_multi_n(daftar_n, algo):
    """
    Ukur algoritma terpilih untuk setiap n.
    Return: (DataFrame hasil, daftar n yang gagal pada rekursif).
    Nilai waktu NaN = tidak dijalankan atau gagal.
    """
    baris, gagal = [], []
    for n in daftar_n:
        t_it, t_rek, hasil = np.nan, np.nan, None

        if algo != "Rekursif":
            t_it, hasil = ukur(fakt_iteratif, n)

        if algo != "Iteratif":
            try:
                t_rek, h2 = ukur_rekursif(n)
                if hasil is None:
                    hasil = h2
            except (RecursionError, MemoryError, RuntimeError, ValueError) as e:
                gagal.append((n, f"{type(e).__name__}: {e}"))     # jangan crash, lanjut ke n berikutnya

        digit = len(str(hasil)) if hasil is not None else None
        rasio = t_rek / t_it if not (np.isnan(t_it) or np.isnan(t_rek)) and t_it > 0 else np.nan
        baris.append({"n": n, "digit": digit, "it": t_it, "rek": t_rek, "rasio": rasio})
        del hasil                   # bebaskan memori bilangan besar

    return pd.DataFrame(baris), gagal


# ---------------------------------------------------------------- estimasi
def estimasi_kompleksitas(n_list, waktu_list):
    """
    Estimasi dari titik n >= 500:
    - slope log-log lewat numpy.polyfit(log n, log waktu, 1)
    - rasio penggandaan t(2n)/t(n) untuk pasangan n yang cocok
    Return None bila titik kurang dari 2.
    """
    data = {int(n): float(t) for n, t in zip(n_list, waktu_list)
            if n >= 500 and not np.isnan(t) and t > 0}
    if len(data) < 2:
        return None
    ns = sorted(data)
    slope = np.polyfit(np.log(ns), np.log([data[n] for n in ns]), 1)[0]
    rasio = [(n, 2 * n, data[2 * n] / data[n]) for n in ns if 2 * n in data]
    return {"slope": float(slope), "rasio": rasio}


def tafsir_slope(slope):
    """Tafsiran singkat slope log-log."""
    if slope < 1.3:
        return "mendekati O(n)"
    if slope < 1.7:
        return "di antara O(n) dan O(n²)"
    return "mendekati O(n²)"


# ---------------------------------------------------------------- validasi
def parse_daftar_n(teks):
    """Ubah teks '1, 10, 20' menjadi list int. Return (list, pesan_error)."""
    if not teks or not teks.strip():
        return None, "Input kosong. Masukkan minimal satu nilai n."
    token = [t for t in re.split(r"[,\s;]+", teks.strip()) if t]
    angka = []
    for t in token:
        if not re.fullmatch(r"\d+|-\d+", t):
            return None, f"'{t}' bukan bilangan bulat."
        angka.append(int(t))
    if any(n < 1 for n in angka):
        return None, "Semua n harus >= 1."
    lebih = [n for n in angka if n > BATAS_N]
    if lebih:
        return None, f"n maksimum {BATAS_N:,}. Nilai yang melebihi batas: {lebih}".replace(",", ".")
    return sorted(set(angka)), None


# ---------------------------------------------------------------- tampilan
def tampil_tabel(df, algo, gagal):
    """Tampilkan tabel perbandingan running time (diformat jadi teks)."""
    def fmt(x, kali=1.0, fmt_str="{:.8f}", kosong="-"):
        return kosong if x is None or pd.isna(x) else fmt_str.format(x * kali)

    def kolom_waktu(nama, dijalankan):
        kosong = "gagal" if dijalankan else "-"
        return (df[nama].apply(lambda x: fmt(x, 1, "{:.8f}", kosong)),
                df[nama].apply(lambda x: fmt(x, 1000, "{:.4f}", kosong)))

    it_s, it_ms = kolom_waktu("it", algo != "Rekursif")
    rk_s, rk_ms = kolom_waktu("rek", algo != "Iteratif")
    tabel = pd.DataFrame({
        "n": df["n"],
        "Jumlah digit n!": df["digit"].apply(lambda x: "-" if x is None or pd.isna(x) else str(int(x))),
        "Iteratif (detik)": it_s, "Iteratif (ms)": it_ms,
        "Rekursif (detik)": rk_s, "Rekursif (ms)": rk_ms,
        "Rasio rekursif/iteratif": df["rasio"].apply(lambda x: fmt(x, 1, "{:.2f}")),
    })
    st.dataframe(tabel, use_container_width=True, hide_index=True)
    if gagal:
        detail = "; ".join(f"n={n} ({err})" for n, err in gagal)
        st.warning(f"Rekursif gagal pada: {detail}")


def tampil_grafik(df, algo, skala_log):
    """Grafik garis running time (X = n, Y = detik), dua garis + legend."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if algo != "Rekursif":
        d = df.dropna(subset=["it"])
        ax.plot(d["n"], d["it"], marker="o", label="Iteratif")
    if algo != "Iteratif":
        d = df.dropna(subset=["rek"])
        ax.plot(d["n"], d["rek"], marker="s", label="Rekursif")
    if skala_log:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_title("Running Time Faktorial: Iteratif vs Rekursif")
    ax.set_xlabel("n (jumlah pemain)")
    ax.set_ylabel("Waktu rata-rata (detik)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)


def tampil_estimasi(df, algo):
    """Tampilkan slope log-log, rasio penggandaan, dan catatan teori."""
    st.subheader("Estimasi kompleksitas (titik n ≥ 500)")
    kolom = [("Iteratif", "it")] if algo == "Iteratif" else \
            [("Rekursif", "rek")] if algo == "Rekursif" else \
            [("Iteratif", "it"), ("Rekursif", "rek")]
    for nama, k in kolom:
        hasil = estimasi_kompleksitas(df["n"], df[k])
        if hasil is None:
            st.write(f"**{nama}**: butuh minimal 2 titik dengan n ≥ 500 yang berhasil.")
            continue
        st.write(f"**{nama}**: slope log-log = {hasil['slope']:.2f} → {tafsir_slope(hasil['slope'])}")
        for n1, n2, r in hasil["rasio"]:
            st.write(f"- t({n2}) / t({n1}) = {r:.2f}")


def tampil_hasil(h, skala_log):
    """Tampilkan semua keluaran dari hasil yang tersimpan di session_state."""
    df, algo = h["df"], h["algo"]
    if h["mode"] == "klub":
        n = int(df.loc[0, "n"])
        digit_val = df.loc[0, "digit"]
        digit_str = "-" if pd.isna(digit_val) else str(int(digit_val))
        st.success(f"Klub {h['klub']}: n = {n} pemain, n! punya {digit_str} digit.")
        for nama, k in [("Iteratif", "it"), ("Rekursif", "rek")]:
            if not pd.isna(df.loc[0, k]):
                t = df.loc[0, k]
                st.write(f"Waktu {nama}: {t:.8f} detik ({t * 1000:.4f} ms)")
    st.subheader("Tabel perbandingan running time")
    tampil_tabel(df, algo, h["gagal"])
    st.subheader("Grafik running time")
    tampil_grafik(df, algo, skala_log)
    if h["mode"] == "multi":
        tampil_estimasi(df, algo)


# ---------------------------------------------------------------- main
def main():
    st.set_page_config(page_title="AKA: Faktorial Penalti", layout="wide")
    st.title("Urutan Penendang Adu Penalti (n!)")
    st.write("Perbandingan running time algoritma faktorial **iteratif** vs **rekursif**.")

    mode = st.radio("Mode", ["Data klub", "Multi-n"], horizontal=True)
    algo = st.radio("Algoritma", PILIHAN_ALGO, horizontal=True)
    skala_log = st.checkbox("Skala log pada grafik (sumbu X dan Y)")

    if mode == "Data klub":
        try:
            klub_list = sorted(load_data()["Club"].dropna().unique())
        except (FileNotFoundError, ValueError) as e:
            st.error(f"Gagal membaca {NAMA_FILE}: {e}")
            st.stop()
        klub = st.selectbox("Pilih klub", klub_list)
        pemain = ambil_pemain(klub)
        if not pemain:
            st.error("Klub tidak ditemukan atau tidak memiliki pemain.")
            st.stop()
        n = len(pemain)
        st.write(f"Jumlah pemain (n) = **{n}**")
        st.dataframe(pd.DataFrame({"Nama pemain": pemain}), use_container_width=True, hide_index=True)

        if n > BATAS_N:
            st.error(f"n melebihi batas {BATAS_N}.")
        elif st.button("Hitung n!"):
            with st.spinner("Menghitung..."):
                df, gagal = jalankan_multi_n([n], algo)
            st.session_state["hasil"] = {"mode": "klub", "klub": klub,
                                         "df": df, "gagal": gagal, "algo": algo}
    else:
        teks = st.text_input("Daftar n (pisahkan dengan koma)",
                             "1, 10, 20, 50, 100, 500, 1000, 5000, 10000")
        if st.button("Jalankan"):
            daftar_n, error = parse_daftar_n(teks)
            if error:
                st.error(error)
                st.session_state.pop("hasil", None)
            else:
                with st.spinner("Mengukur running time..."):
                    df, gagal = jalankan_multi_n(daftar_n, algo)
                st.session_state["hasil"] = {"mode": "multi", "df": df,
                                             "gagal": gagal, "algo": algo}

    h = st.session_state.get("hasil")
    if h and h["mode"] == ("klub" if mode == "Data klub" else "multi"):
        tampil_hasil(h, skala_log)


if __name__ == "__main__":
    main()
