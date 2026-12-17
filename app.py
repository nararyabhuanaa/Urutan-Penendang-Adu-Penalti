"""Aplikasi Streamlit untuk membandingkan running time faktorial iteratif vs rekursif.

Studi kasus : banyaknya kemungkinan urutan penendang adu penalti dari n pemain (n!).
Dataset     : FIFA17_official_data.csv (kolom "Name" dan "Club").
Cara jalan  : streamlit run app.py
"""

from __future__ import annotations

import math
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------
NAMA_FILE = "FIFA17_official_data.csv"
PATH_DATA = Path(__file__).resolve().parent / NAMA_FILE

BATAS_N = 10_000
JUMLAH_ULANG = 10
BATAS_REKURSI = 20_000
DEFAULT_MULTI_N = "1, 10, 20, 50, 100, 500, 1000, 5000, 10000"

MODE_KLUB = "Data klub"
MODE_MULTI = "Multi-n"

ALGO_ITERATIF = "Iteratif"
ALGO_REKURSIF = "Rekursif"
ALGO_KEDUANYA = "Bandingkan keduanya"
PILIHAN_ALGO = [ALGO_ITERATIF, ALGO_REKURSIF, ALGO_KEDUANYA]

# Izinkan kedalaman rekursi hingga BATAS_N tanpa terkena batas bawaan Python (1000).
sys.setrecursionlimit(max(sys.getrecursionlimit(), BATAS_REKURSI))


# ---------------------------------------------------------------------------
# Akses Data
# ---------------------------------------------------------------------------
@st.cache_data
def muat_dataset() -> pd.DataFrame:
    """Membaca dataset FIFA 17 (di-cache), hanya mengambil kolom Name dan Club."""
    return pd.read_csv(PATH_DATA, usecols=["Name", "Club"])


def ambil_pemain(klub: str) -> list[str]:
    """Mengembalikan daftar nama pemain dari klub terpilih."""
    df = muat_dataset()
    return df.loc[df["Club"] == klub, "Name"].dropna().tolist()


# ---------------------------------------------------------------------------
# Algoritma
# ---------------------------------------------------------------------------
def faktorial_iteratif(n: int) -> int:
    """Menghitung n! secara iteratif dengan perulangan 1..n (O(n) perkalian)."""
    hasil = 1
    for i in range(1, n + 1):
        hasil *= i
    return hasil


def faktorial_rekursif(n: int) -> int:
    """Menghitung n! secara rekursif dengan base case n <= 1 mengembalikan 1."""
    if n <= 1:
        return 1
    return n * faktorial_rekursif(n - 1)


# ---------------------------------------------------------------------------
# Pengukuran Running Time
# ---------------------------------------------------------------------------
def ukur_waktu(
    fungsi: Callable[[int], int],
    n: int,
    ulang: int = JUMLAH_ULANG,
) -> tuple[float, int]:
    """Menjalankan ``fungsi(n)`` sebanyak ``ulang`` kali dan mengembalikan ``(rata_rata_detik, hasil)``."""
    total_waktu = 0.0
    hasil = 0
    for _ in range(ulang):
        mulai = time.perf_counter()
        hasil = fungsi(n)
        total_waktu += time.perf_counter() - mulai
    return total_waktu / ulang, hasil


def jalankan_pengukuran(
    daftar_n: list[int],
    algoritma: str,
) -> tuple[pd.DataFrame, list[tuple[int, str]]]:
    """Mengukur running time algoritma terpilih untuk setiap nilai pada ``daftar_n``.

    Returns:
        Tuple ``(df_hasil, daftar_gagal)``, dengan nilai waktu yang tidak dijalankan
        atau gagal disimpan sebagai ``None`` / ``NaN``.
    """
    baris: list[dict[str, Any]] = []
    gagal: list[tuple[int, str]] = []

    for n in daftar_n:
        waktu_it: float | None = None
        waktu_rek: float | None = None
        nilai: int | None = None

        if algoritma != ALGO_REKURSIF:
            waktu_it, nilai = ukur_waktu(faktorial_iteratif, n)

        if algoritma != ALGO_ITERATIF:
            try:
                waktu_rek, nilai_rek = ukur_waktu(faktorial_rekursif, n)
                if nilai is None:
                    nilai = nilai_rek
            except (RecursionError, MemoryError) as err:
                gagal.append((n, f"{type(err).__name__}: {err}"))

        jumlah_digit = int(math.log10(nilai)) + 1 if nilai is not None else None
        rasio = waktu_rek / waktu_it if waktu_it and waktu_rek else None

        baris.append({
            "n": n,
            "digit": jumlah_digit,
            "it": waktu_it,
            "rek": waktu_rek,
            "rasio": rasio,
        })

    return pd.DataFrame(baris), gagal


# ---------------------------------------------------------------------------
# Validasi Input
# ---------------------------------------------------------------------------
def parse_daftar_n(teks: str) -> tuple[list[int] | None, str | None]:
    """Mengubah teks dipisahkan koma/spasi/titik koma menjadi list integer terurut unik.

    Returns:
        ``(daftar_n, None)`` jika valid, atau ``(None, pesan_error)`` jika tidak valid.
    """
    if not teks or not teks.strip():
        return None, "Input kosong. Masukkan minimal satu nilai n."

    token = [t for t in re.split(r"[,\s;]+", teks.strip()) if t]
    angka: list[int] = []

    for t in token:
        try:
            angka.append(int(t))
        except ValueError:
            return None, f"'{t}' bukan bilangan bulat."

    if any(n < 1 for n in angka):
        return None, "Semua n harus >= 1."

    melebihi_batas = [n for n in angka if n > BATAS_N]
    if melebihi_batas:
        batas_str = f"{BATAS_N:,}".replace(",", ".")
        return None, f"n maksimum {batas_str}. Nilai yang melebihi batas: {melebihi_batas}"

    return sorted(set(angka)), None


# ---------------------------------------------------------------------------
# Tampilan UI
# ---------------------------------------------------------------------------
def _format_angka(
    nilai: Any,
    pengali: float = 1.0,
    pola: str = "{:.8f}",
    kosong: str = "-",
) -> str:
    """Memformat angka dengan aman; mengembalikan ``kosong`` jika bernilai NaN/None."""
    return kosong if pd.isna(nilai) else pola.format(nilai * pengali)


def tampilkan_tabel(
    df: pd.DataFrame,
    algoritma: str,
    gagal: list[tuple[int, str]],
) -> None:
    """Menampilkan tabel perbandingan running time beserta peringatan jika ada yang gagal."""
    def format_kolom_waktu(kolom: str, dijalankan: bool) -> tuple[pd.Series, pd.Series]:
        kosong = "gagal" if dijalankan else "-"
        detik = df[kolom].apply(lambda x: _format_angka(x, 1.0, "{:.8f}", kosong))
        milidetik = df[kolom].apply(lambda x: _format_angka(x, 1000.0, "{:.4f}", kosong))
        return detik, milidetik

    it_s, it_ms = format_kolom_waktu("it", algoritma != ALGO_REKURSIF)
    rk_s, rk_ms = format_kolom_waktu("rek", algoritma != ALGO_ITERATIF)

    tabel = pd.DataFrame({
        "n": df["n"],
        "Jumlah digit n!": df["digit"].apply(lambda x: _format_angka(x, 1.0, "{:.0f}")),
        "Iteratif (detik)": it_s,
        "Iteratif (ms)": it_ms,
        "Rekursif (detik)": rk_s,
        "Rekursif (ms)": rk_ms,
        "Rasio rekursif/iteratif": df["rasio"].apply(lambda x: _format_angka(x, 1.0, "{:.2f}")),
    })

    st.dataframe(tabel, use_container_width=True, hide_index=True)

    if gagal:
        detail = "; ".join(f"n={n} ({err})" for n, err in gagal)
        st.warning(f"Rekursif gagal pada: {detail}")


def tampilkan_grafik(df: pd.DataFrame, algoritma: str, skala_log: bool) -> None:
    """Menampilkan grafik garis running time (detik) terhadap ukuran input n."""
    fig, ax = plt.subplots(figsize=(8, 4.5))

    if algoritma != ALGO_REKURSIF:
        data_valid = df.dropna(subset=["it"])
        ax.plot(data_valid["n"], data_valid["it"], marker="o", label=ALGO_ITERATIF)

    if algoritma != ALGO_ITERATIF:
        data_valid = df.dropna(subset=["rek"])
        ax.plot(data_valid["n"], data_valid["rek"], marker="s", label=ALGO_REKURSIF)

    if skala_log:
        ax.set_xscale("log")
        ax.set_yscale("log")

    ax.set_title("Running Time Faktorial: Iteratif vs Rekursif")
    ax.set_xlabel("n (jumlah pemain)")
    ax.set_ylabel("Waktu rata-rata (detik)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


def tampilkan_hasil(hasil: dict[str, Any], skala_log: bool) -> None:
    """Menampilkan ringkasan, tabel perbandingan, dan grafik dari session state."""
    df: pd.DataFrame = hasil["df"]
    algoritma: str = hasil["algo"]

    if hasil["mode"] == MODE_KLUB:
        n = int(df.loc[0, "n"])
        nilai_digit = df.loc[0, "digit"]
        digit_str = "-" if pd.isna(nilai_digit) else str(int(nilai_digit))
        st.success(f"Klub {hasil['klub']}: n = {n} pemain, n! punya {digit_str} digit.")

        for label, kolom in [(ALGO_ITERATIF, "it"), (ALGO_REKURSIF, "rek")]:
            if not pd.isna(df.loc[0, kolom]):
                waktu = df.loc[0, kolom]
                st.write(f"Waktu {label}: {waktu:.8f} detik ({waktu * 1000:.4f} ms)")

    st.subheader("Tabel perbandingan running time")
    tampilkan_tabel(df, algoritma, hasil["gagal"])

    st.subheader("Grafik running time")
    tampilkan_grafik(df, algoritma, skala_log)


# ---------------------------------------------------------------------------
# Aplikasi Utama
# ---------------------------------------------------------------------------
def main() -> None:
    """Titik masuk utama aplikasi Streamlit."""
    st.set_page_config(page_title="AKA: Faktorial Penalti", layout="wide")
    st.title("Urutan Penendang Adu Penalti (n!)")
    st.write("Perbandingan running time algoritma faktorial **iteratif** vs **rekursif**.")

    mode = st.radio("Mode", [MODE_KLUB, MODE_MULTI], horizontal=True)
    algoritma = st.radio("Algoritma", PILIHAN_ALGO, horizontal=True)
    skala_log = st.checkbox("Skala log pada grafik (sumbu X dan Y)")

    if mode == MODE_KLUB:
        try:
            daftar_klub = sorted(muat_dataset()["Club"].dropna().unique())
        except (FileNotFoundError, ValueError) as err:
            st.error(f"Gagal membaca {NAMA_FILE}: {err}")
            st.stop()

        klub_terpilih = st.selectbox("Pilih klub", daftar_klub)
        daftar_pemain = ambil_pemain(klub_terpilih)
        n = len(daftar_pemain)

        st.write(f"Jumlah pemain (n) = **{n}**")
        st.dataframe(
            pd.DataFrame({"Nama pemain": daftar_pemain}),
            use_container_width=True,
            hide_index=True,
        )

        if st.button("Hitung n!"):
            with st.spinner("Menghitung..."):
                df, gagal = jalankan_pengukuran([n], algoritma)
            st.session_state["hasil"] = {
                "mode": MODE_KLUB,
                "klub": klub_terpilih,
                "df": df,
                "gagal": gagal,
                "algo": algoritma,
            }
    else:
        teks_input = st.text_input("Daftar n (pisahkan dengan koma)", DEFAULT_MULTI_N)
        if st.button("Jalankan"):
            daftar_n, error = parse_daftar_n(teks_input)
            if error:
                st.error(error)
                st.session_state.pop("hasil", None)
            elif daftar_n is not None:
                with st.spinner("Mengukur running time..."):
                    df, gagal = jalankan_pengukuran(daftar_n, algoritma)
                st.session_state["hasil"] = {
                    "mode": MODE_MULTI,
                    "df": df,
                    "gagal": gagal,
                    "algo": algoritma,
                }

    hasil_tersimpan = st.session_state.get("hasil")
    if hasil_tersimpan and hasil_tersimpan["mode"] == mode:
        tampilkan_hasil(hasil_tersimpan, skala_log)


if __name__ == "__main__":
    main()
