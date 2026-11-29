"""
pages/wordcloud.py
───────────────────
Baca data otomatis dari st.session_state["df_hasil"].
Tidak perlu upload file di halaman ini.
Visualisasi kata-kata paling sering muncul per kategori sentimen.
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from collections import Counter

ORDER = ["baik", "netral", "kurang baik"]
WARNA = {"Semua": "#6366f1", "baik": "#10b981", "netral": "#3b82f6", "kurang baik": "#ef4444"}
COLORMAP = {"Semua": "viridis", "baik": "Greens", "netral": "Blues", "kurang baik": "Reds"}


def _buat_wordcloud(teks_series: pd.Series, judul: str, colormap: str = "viridis"):
    teks_gabung = " ".join(teks_series.dropna().astype(str))
    if not teks_gabung.strip():
        st.info(f"Tidak ada teks untuk: {judul}")
        return
    wc = WordCloud(
        width=1000, height=450,
        background_color="white",
        colormap=colormap,
        max_words=120,
        collocations=False,
    ).generate(teks_gabung)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(judul, fontsize=14, fontweight="bold", pad=10)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _bar_top_n(teks_series: pd.Series, label: str, n: int = 20):
    semua_kata = " ".join(teks_series.dropna().astype(str)).split()
    freq = Counter(semua_kata).most_common(n)
    if not freq:
        st.info("Tidak ada data untuk kategori ini.")
        return
    df_freq   = pd.DataFrame(freq, columns=["Kata", "Frekuensi"])
    warna_bar = WARNA.get(label, "#6366f1")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(df_freq["Kata"][::-1], df_freq["Frekuensi"][::-1], color=warna_bar, edgecolor="white")
    ax.set_title(f"Top {n} Kata — {label}", fontweight="bold")
    ax.set_xlabel("Frekuensi")
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def show():
    st.title("☁️ WordCloud Ulasan")
    st.markdown(
        "Visualisasi kata-kata yang paling sering muncul pada setiap kategori sentimen, "
        "diambil otomatis dari data yang sudah diupload di menu **Prediksi Ulasan**."
    )
    st.divider()

    # ══════════════════════════════════════════════════════════════════
    # Cek session_state
    # ══════════════════════════════════════════════════════════════════
    if "df_hasil" not in st.session_state:
        st.warning(
            "⚠️ Data belum tersedia. "
            "Silakan upload CSV mentah di menu **Prediksi Ulasan** terlebih dahulu."
        )
        return

    df = st.session_state["df_hasil"].copy()
    st.success(f"✅ Data dari Prediksi Ulasan — **{len(df):,} baris**")

    if "ulasan_bersih" not in df.columns:
        st.error("❌ Kolom `ulasan_bersih` tidak ditemukan di data.")
        return

    # Tentukan kolom label
    if "label" in df.columns:
        kolom_label = "label"
    elif "prediksi_lr" in df.columns:
        kolom_label = "prediksi_lr"
        st.caption("ℹ️ Menggunakan kolom `prediksi_lr` sebagai kategori sentimen.")
    else:
        kolom_label = None

    # ══════════════════════════════════════════════════════════════════
    # INFO DATA
    # ══════════════════════════════════════════════════════════════════
    if kolom_label:
        lc = df[kolom_label].value_counts()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Data",     f"{len(df):,}")
        c2.metric("✅ Baik",        f"{lc.get('baik', 0):,}")
        c3.metric("🔵 Netral",      f"{lc.get('netral', 0):,}")
        c4.metric("❌ Kurang Baik", f"{lc.get('kurang baik', 0):,}")
    else:
        st.metric("Total Data", f"{len(df):,}")

    # ══════════════════════════════════════════════════════════════════
    # PENJELASAN
    # ══════════════════════════════════════════════════════════════════
    with st.expander("ℹ️ Bagaimana WordCloud ini dibuat?", expanded=False):
        st.markdown("""
        **Cara kerja visualisasi WordCloud:**

        1. **Sumber data**: kolom `ulasan_bersih` hasil preprocessing (sudah bersih dari stopword, sudah di-stem)
        2. **Pengelompokan**: berdasarkan kolom `label` dari rating (baik / netral / kurang baik)
        3. **Frekuensi kata**: semua teks per kategori digabung, lalu dihitung kemunculan tiap kata
        4. **WordCloud**: kata yang lebih sering muncul ditampilkan lebih besar
        5. **Bar chart**: menampilkan ranking frekuensi kata secara eksplisit

        Karena teks sudah dipreprocessing, kata yang muncul adalah **kata dasar** yang bermakna.
        """)

    st.divider()

    # ══════════════════════════════════════════════════════════════════
    # WORDCLOUD PER KATEGORI
    # ══════════════════════════════════════════════════════════════════
    st.subheader("☁️ WordCloud per Kategori Sentimen")

    if kolom_label:
        tab_all, tab_baik, tab_netral, tab_kurang = st.tabs([
            "🌐 Semua", "✅ Baik", "🔵 Netral", "❌ Kurang Baik",
        ])

        with tab_all:
            st.markdown(f"Menampilkan wordcloud dari **seluruh {len(df):,} ulasan**.")
            _buat_wordcloud(df["ulasan_bersih"], "WordCloud — Semua Ulasan", "viridis")

        with tab_baik:
            sub = df[df[kolom_label] == "baik"]
            st.markdown(f"**Jumlah data 'baik':** {len(sub):,} ulasan")
            if len(sub) == 0:
                st.info("Tidak ada data dengan label 'baik'.")
            else:
                _buat_wordcloud(sub["ulasan_bersih"], "WordCloud — Ulasan Baik", "Greens")

        with tab_netral:
            sub = df[df[kolom_label] == "netral"]
            st.markdown(f"**Jumlah data 'netral':** {len(sub):,} ulasan")
            if len(sub) == 0:
                st.info("Tidak ada data dengan label 'netral'.")
            else:
                _buat_wordcloud(sub["ulasan_bersih"], "WordCloud — Ulasan Netral", "Blues")

        with tab_kurang:
            sub = df[df[kolom_label] == "kurang baik"]
            st.markdown(f"**Jumlah data 'kurang baik':** {len(sub):,} ulasan")
            if len(sub) == 0:
                st.info("Tidak ada data dengan label 'kurang baik'.")
            else:
                _buat_wordcloud(sub["ulasan_bersih"], "WordCloud — Ulasan Kurang Baik", "Reds")
    else:
        _buat_wordcloud(df["ulasan_bersih"], "WordCloud — Semua Ulasan", "viridis")

    # ══════════════════════════════════════════════════════════════════
    # TOP N KATA
    # ══════════════════════════════════════════════════════════════════
    st.divider()
    st.subheader("📊 Frekuensi Kata Terbanyak")

    col_opt1, col_opt2 = st.columns(2)
    with col_opt1:
        pilihan = ["Semua"] + ([l for l in ORDER if l in df[kolom_label].unique()] if kolom_label else [])
        filter_label = st.selectbox("Pilih kategori:", pilihan)
    with col_opt2:
        top_n = st.slider("Tampilkan top N kata:", min_value=10, max_value=50, value=20, step=5)

    teks_filter = (
        df["ulasan_bersih"]
        if filter_label == "Semua" or not kolom_label
        else df[df[kolom_label] == filter_label]["ulasan_bersih"]
    )

    if len(teks_filter) == 0:
        st.info("Tidak ada data untuk kategori ini.")
    else:
        st.markdown(f"Menampilkan **top {top_n} kata** dari **{len(teks_filter):,} ulasan** kategori *{filter_label}*.")
        _bar_top_n(teks_filter, filter_label, n=top_n)

        # Tabel frekuensi
        with st.expander("📋 Lihat tabel frekuensi kata"):
            semua_kata = " ".join(teks_filter.dropna().astype(str)).split()
            freq_all   = Counter(semua_kata).most_common(top_n)
            df_freq    = pd.DataFrame(freq_all, columns=["Kata", "Frekuensi"])
            df_freq.index = df_freq.index + 1
            st.dataframe(df_freq, use_container_width=True)