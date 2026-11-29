"""
pages/data_preprocessing.py

Upload CSV mentah → 6 tahap preprocessing NLP → simpan ke session_state.
Label diberikan oleh MODEL di halaman Prediksi Ulasan (bukan di sini).
Auto-rename kolom hasil scraping ke nama standar sistem.
"""

import re
import io
import streamlit as st
import pandas as pd

KOLOM_WAJIB    = ["ulasan"]
KOLOM_OPSIONAL = ["rating", "nama_rs", "nama_pengguna", "tanggal"]

# Mapping otomatis: nama kolom scraping → nama standar sistem
RENAME_MAP = {
    "review_text":   "ulasan",
    "reviewer_name": "nama_pengguna",
    "place_name":    "nama_rs",
    "date":          "tanggal",
    # rating tetap rating
}

TAHAPAN = [
    {
        "no": 1, "key": "case_folding", "judul": "Case Folding", "icon": "🔡",
        "kolom": "tahap_casefolding", "sebelum": "ulasan",
        "deskripsi": "Mengubah seluruh teks menjadi **huruf kecil**.",
        "contoh_in":  "Dokter SANGAT Ramah!",
        "contoh_out": "dokter sangat ramah!",
    },
    {
        "no": 2, "key": "cleaning", "judul": "Data Cleaning", "icon": "🧹",
        "kolom": "tahap_cleaning", "sebelum": "tahap_casefolding",
        "deskripsi": "Hapus **URL**, **mention**, **hashtag**, **angka**, dan **simbol**.",
        "contoh_in":  "dokter sangat ramah! @rsabc #review 10/10",
        "contoh_out": "dokter sangat ramah",
    },
    {
        "no": 3, "key": "tokenizing", "judul": "Tokenizing", "icon": "✂️",
        "kolom": "tahap_tokenizing", "sebelum": "tahap_cleaning",
        "deskripsi": "Memecah kalimat menjadi **token kata** (NLTK word_tokenize).",
        "contoh_in":  "dokter sangat ramah dan profesional",
        "contoh_out": "['dokter', 'sangat', 'ramah', 'dan', 'profesional']",
    },
    {
        "no": 4, "key": "normalisasi", "judul": "Normalisasi Slang", "icon": "📖",
        "kolom": "tahap_normalisasi", "sebelum": "tahap_tokenizing",
        "deskripsi": "Ganti **kata tidak baku / alay** menggunakan kamus *colloquial-indonesian-lexicon*.",
        "contoh_in":  "['oke', 'bgt', 'gk']",
        "contoh_out": "['oke', 'banget', 'tidak']",
    },
    {
        "no": 5, "key": "stopword", "judul": "Stopword Removal", "icon": "🚫",
        "kolom": "tahap_stopword", "sebelum": "tahap_normalisasi",
        "deskripsi": "Hapus kata umum tidak bermakna. Kata negasi (*tidak, bukan, kurang, belum, tanpa*) dipertahankan.",
        "contoh_in":  "['dokter', 'sangat', 'ramah', 'dan', 'profesional']",
        "contoh_out": "['dokter', 'ramah', 'profesional']",
    },
    {
        "no": 6, "key": "stemming", "judul": "Stemming", "icon": "🌱",
        "kolom": "ulasan_bersih", "sebelum": "tahap_stopword",
        "deskripsi": "Ubah kata berimbuhan menjadi **kata dasar** (Sastrawi). Hasil disimpan di `ulasan_bersih`.",
        "contoh_in":  "['pelayanan', 'bagus', 'profesional']",
        "contoh_out": "layan bagus profesional",
    },
]

KEY_TO_TAHAP = {t["key"]: t for t in TAHAPAN}


def _buat_template_excel() -> bytes:
    """Generate template Excel di memori — header kolom saja, tanpa baris contoh data.
    Kolom sinkron dengan KOLOM_WAJIB/OPSIONAL di atas. Kolom 'rating' opsional sesuai banner info.
    Menambahkan comment pada header kolom wajib, plus catatan teks yang selalu
    terlihat di bawah tabel (tidak perlu hover) sebagai keterangan kolom wajib/opsional."""
    from openpyxl.comments import Comment

    df_template = pd.DataFrame(columns=[
        "nama_rs", "nama_pengguna", "ulasan", "rating", "tanggal",
    ])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df_template.to_excel(writer, index=False, sheet_name="Template")

        ws = writer.sheets["Template"]

        # Comment pada header kolom wajib (muncul saat hover)
        kolom_index = {col: idx + 1 for idx, col in enumerate(df_template.columns)}
        for kolom in KOLOM_WAJIB:
            if kolom in kolom_index:
                cell = ws.cell(row=1, column=kolom_index[kolom])
                cell.comment = Comment("Kolom WAJIB diisi.", "Sistem")

        # Catatan selalu terlihat (tanpa perlu hover), beberapa baris di bawah header
        catatan_row = 3
        ws.cell(
            row=catatan_row, column=1,
            value="NB : Kolom yang wajib hanya ulasan, selain itu opsional silahkan isi sesuai dengan yang ada.",
        )
        ws.merge_cells(
            start_row=catatan_row, start_column=1,
            end_row=catatan_row, end_column=len(df_template.columns),
        )

    return buf.getvalue()


def _auto_rename(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Rename kolom hasil scraping ke nama standar. Return (df_renamed, log_perubahan)."""
    log = []
    rename_actual = {}
    for kolom_lama, kolom_baru in RENAME_MAP.items():
        if kolom_lama in df.columns and kolom_baru not in df.columns:
            rename_actual[kolom_lama] = kolom_baru
            log.append(f"`{kolom_lama}` → `{kolom_baru}`")
    if rename_actual:
        df = df.rename(columns=rename_actual)
    return df, log


def show(sub_page: str = "overview"):
    if sub_page == "overview" or sub_page not in KEY_TO_TAHAP:
        _show_overview()
    else:
        _show_tahap(KEY_TO_TAHAP[sub_page])


def _show_overview():
    st.title("📂 Data & Preprocessing")
    st.caption("Upload CSV data mentah. Sistem menjalankan 6 tahap preprocessing NLP secara otomatis.")
    st.divider()

    # Jika sudah ada data
    if "df_hasil" in st.session_state:
        df = st.session_state["df_hasil"]
        col_a, col_b = st.columns([3, 1])
        with col_a:
            st.success(f"Data preprocessing aktif: **{len(df):,} baris** — siap ke Prediksi Ulasan.")
        with col_b:
            if st.button("Reset & Upload Ulang", type="secondary", use_container_width=True):
                for k in ["df_hasil", "data_siap"]:
                    st.session_state.pop(k, None)
                st.rerun()
        st.divider()
        _tampilkan_ringkasan(df)
        return

    # Pipeline info
    st.markdown("#### 6 Tahap Preprocessing")
    cols = st.columns(3)
    for i, t in enumerate(TAHAPAN):
        with cols[i % 3]:
            st.markdown(f"""
            <div style="border:1px solid #e5e7eb;border-radius:10px;padding:14px 16px;margin-bottom:10px;background:#fff">
                <div style="font-size:0.7rem;font-weight:600;color:#9ca3af;letter-spacing:1px;text-transform:uppercase">Step {t['no']}</div>
                <div style="font-size:0.95rem;font-weight:600;color:#111827;margin:4px 0">{t['icon']} {t['judul']}</div>
                <div style="font-size:0.82rem;color:#6b7280">{t['deskripsi']}</div>
            </div>""", unsafe_allow_html=True)

    st.divider()

    # Upload
    st.markdown("#### Upload CSV")
    st.markdown(
        "<div style='background:#eff6ff;border:1px solid #3b82f6;border-radius:8px;"
        "padding:12px 16px;margin-bottom:16px;font-size:0.85rem'>"
        "<b>Kolom wajib:</b> <code>ulasan</code> atau <code>review_text</code> &nbsp;|&nbsp; "
        "<b>Kolom opsional:</b> <code>rating</code>, <code>nama_rs</code>/<code>place_name</code>, "
        "<code>nama_pengguna</code>/<code>reviewer_name</code>, <code>tanggal</code>/<code>date</code><br>"
        "<b>Kolom hasil scraping akan otomatis disesuaikan</b> — tidak perlu rename manual."
        "</div>",
        unsafe_allow_html=True,
    )

    col_up, col_dl = st.columns([3, 1])

    with col_up:
        uploaded = st.file_uploader(
            label="",
            type=["csv"],
            key="upload_csv_mentah",
            label_visibility="collapsed",
        )

    with col_dl:
        st.download_button(
            "📥 Download Template",
            data=_buat_template_excel(),
            file_name="template_ulasan.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    if uploaded is None:
        with st.expander("Contoh format CSV (standar)"):
            st.caption("Format standar:")
            st.dataframe(pd.DataFrame({
                "nama_rs":       ["RSIA Muntilan", "RSUD Muntilan"],
                "nama_pengguna": ["User A", "User B"],
                "ulasan":        ["Dokternya sangat ramah dan cepat", "Antriannya lama sekali"],
                "rating":        [5, 1],
                "tanggal":       ["2024-01-01", "2024-01-02"],
            }), use_container_width=True, hide_index=True)

        with st.expander("Contoh format CSV (hasil scraping — otomatis dikenali)"):
            st.caption("Format scraping — kolom akan otomatis di-rename:")
            st.dataframe(pd.DataFrame({
                "place_name":    ["RSIA Muntilan", "RSUD Muntilan"],
                "reviewer_name": ["User A", "User B"],
                "review_text":   ["Dokternya sangat ramah dan cepat", "Antriannya lama sekali"],
                "rating":        [5, 1],
                "date":          ["2024-01-01", "2024-01-02"],
            }), use_container_width=True, hide_index=True)
        return

    # Baca CSV
    try:
        df_raw = pd.read_csv(uploaded, encoding="utf-8-sig")
    except Exception:
        try:
            df_raw = pd.read_csv(uploaded, encoding="latin-1")
        except Exception as e:
            st.error(f"Gagal membaca CSV: {e}")
            return

    # AUTO RENAME 
    df_raw, log_rename = _auto_rename(df_raw)
    if log_rename:
        st.toast(f"Kolom otomatis disesuaikan: {', '.join(log_rename)}")
        
    # Validasi kolom wajib
    if "ulasan" not in df_raw.columns:
        st.error("Kolom wajib `ulasan` atau `review_text` tidak ditemukan.")
        st.info(f"Kolom yang tersedia: {list(df_raw.columns)}")
        return

    df_raw = df_raw.dropna(subset=["ulasan"]).reset_index(drop=True)
    df_raw["ulasan"] = df_raw["ulasan"].astype(str).str.strip()
    df_raw = df_raw[df_raw["ulasan"] != ""].reset_index(drop=True)

    st.success(f"CSV berhasil dibaca — **{len(df_raw):,} baris**")
    with st.expander("Preview data (5 baris pertama)"):
        st.dataframe(df_raw.head(5), use_container_width=True)

    st.divider()
    st.caption("⏳ Proses stemming membutuhkan beberapa menit tergantung jumlah data.")
    if st.button("▶ Jalankan Preprocessing", type="primary", key="btn_run"):
        _jalankan_preprocessing(df_raw)


def _jalankan_preprocessing(df_raw: pd.DataFrame):
    import urllib.request, nltk

    with st.status("Memuat komponen NLP...", expanded=True) as status:
        try:
            st.write("Download NLTK data...")
            nltk.download("stopwords", quiet=True)
            nltk.download("punkt",     quiet=True)
            nltk.download("punkt_tab", quiet=True)
            from nltk.corpus   import stopwords as nltk_sw
            from nltk.tokenize import word_tokenize

            st.write("Memuat Sastrawi Stemmer...")
            from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
            stemmer = StemmerFactory().create_stemmer()

            st.write("Download kamus slangword...")
            try:
                urllib.request.urlretrieve(
                    "https://raw.githubusercontent.com/nasalsabila/kamus-alay/master/colloquial-indonesian-lexicon.csv",
                    "/tmp/slangwords.csv"
                )
                slang_df   = pd.read_csv("/tmp/slangwords.csv")
                slang_dict = dict(zip(slang_df["slang"], slang_df["formal"]))
                st.write(f"Kamus slang siap ({len(slang_dict):,} kata)")
            except Exception:
                slang_dict = {}
                st.write("Kamus slang gagal didownload, lanjut tanpa normalisasi")

            stop_words = set(nltk_sw.words("indonesian"))
            for kata in ["tidak", "bukan", "kurang", "belum", "tanpa"]:
                stop_words.discard(kata)

            status.update(label="Komponen NLP siap!", state="complete")
        except Exception as e:
            status.update(label=f"Gagal: {e}", state="error")
            return

    df    = df_raw.copy()
    total = len(df)

    def cleaning(text):
        text = re.sub(r"http\S+|www\S+", "", text)
        text = re.sub(r"@\w+|#\w+",      "", text)
        text = re.sub(r"[^a-z\s]",        "", text)
        text = re.sub(r"\s+",             " ", text).strip()
        return text

    bar = st.progress(0, text="Memulai preprocessing...")

    bar.progress(5,  text="Step 1 — Case Folding...")
    df["tahap_casefolding"] = df["ulasan"].apply(lambda x: str(x).lower())

    bar.progress(20, text="Step 2 — Cleaning...")
    df["tahap_cleaning"] = df["tahap_casefolding"].apply(cleaning)

    bar.progress(35, text="Step 3 — Tokenizing...")
    df["tahap_tokenizing"] = df["tahap_cleaning"].apply(word_tokenize)

    bar.progress(50, text="Step 4 — Normalisasi Slang...")
    df["tahap_normalisasi"] = df["tahap_tokenizing"].apply(
        lambda tokens: [slang_dict.get(t, t) for t in tokens]
    )

    bar.progress(65, text="Step 5 — Stopword Removal...")
    df["tahap_stopword"] = df["tahap_normalisasi"].apply(
        lambda tokens: [t for t in tokens if t not in stop_words and len(t) > 1]
    )

    bar.progress(70, text="Step 6 — Stemming (harap tunggu)...")
    hasil_stem = []
    for i, tokens in enumerate(df["tahap_stopword"].tolist()):
        hasil_stem.append([stemmer.stem(t) for t in tokens])
        if i % max(1, total // 20) == 0:
            pct = 70 + int((i / total) * 25)
            bar.progress(min(95, pct), text=f"Stemming {i+1}/{total}...")

    df["tahap_stemming"] = hasil_stem
    df["ulasan_bersih"]  = df["tahap_stemming"].apply(lambda x: " ".join(x))

    bar.progress(100, text="Preprocessing selesai!")
    
    df["ulasan"] = df["ulasan"].str.strip()
    df = df.drop_duplicates(subset=["ulasan"], keep="first").reset_index(drop=True)

    df = df[df["ulasan_bersih"].str.strip() != ""].reset_index(drop=True)

    st.session_state["df_hasil"]  = df
    st.session_state["data_siap"] = True

    st.success(f"✅ Selesai! **{len(df):,} baris** siap dilanjutkan ke Prediksi Ulasan.")
    st.balloons()
    st.rerun()


def _show_tahap(t: dict):
    st.title(f"{t['icon']} {t['judul']}")
    st.caption(f"Step {t['no']} dari 6 — {t['deskripsi']}")
    st.divider()

    if "df_hasil" not in st.session_state:
        st.warning("Belum ada data. Silakan upload dan jalankan preprocessing di Overview terlebih dahulu.")
        return

    df         = st.session_state["df_hasil"]
    total      = len(df)
    kolom_sblm = t.get("sebelum", "ulasan")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Baris", f"{total:,}")
    if kolom_sblm in df.columns:
        rata_sblm = df[kolom_sblm].dropna().apply(
    lambda x: len(x) if isinstance(x, list) else len(str(x).split())
).mean()
        c2.metric("Rata-rata Kata Sebelum", f"{rata_sblm:.1f}")
    if t["kolom"] in df.columns:
        rata_sdh = df[t["kolom"]].dropna().apply(
    lambda x: len(x) if isinstance(x, list) else len(str(x).split())
).mean()
        c3.metric("Rata-rata Kata Sesudah", f"{rata_sdh:.1f}")

    st.divider()
    st.markdown("#### Contoh Transformasi (5 Baris Pertama)")

    for i in range(min(5, total)):
        row      = df.iloc[i]
        val_sblm = str(row.get(kolom_sblm, "-")) if kolom_sblm in df.columns else "-"
        val_sdh  = str(row.get(t["kolom"], "-"))
        st.markdown(f"""
        <div style="margin-bottom:10px">
            <div style="font-size:0.7rem;font-weight:600;color:#9ca3af;letter-spacing:0.8px;
                        text-transform:uppercase;margin-bottom:6px">Baris {i+1}</div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px">
                <div>
                    <div style="font-size:0.7rem;font-weight:600;color:#9ca3af;
                                letter-spacing:0.8px;text-transform:uppercase;margin-bottom:4px">Sebelum</div>
                    <div style="background:#f9fafb;border:1px solid #e5e7eb;border-radius:8px;
                                padding:10px 14px;font-size:0.82rem;color:#374151;
                                font-family:monospace;word-break:break-word">{val_sblm}</div>
                </div>
                <div>
                    <div style="font-size:0.7rem;font-weight:600;color:#9ca3af;
                                letter-spacing:0.8px;text-transform:uppercase;margin-bottom:4px">Sesudah</div>
                    <div style="background:#f9fafb;border:1px solid #e5e7eb;border-radius:8px;
                                padding:10px 14px;font-size:0.82rem;color:#374151;
                                font-family:monospace;word-break:break-word">{val_sdh}</div>
                </div>
            </div>
        </div>""", unsafe_allow_html=True)

    st.divider()
    kolom_tampil = list(dict.fromkeys(
        [c for c in ["ulasan", kolom_sblm, t["kolom"]] if c in df.columns]
    ))
    st.dataframe(df[kolom_tampil].reset_index(drop=True), use_container_width=True)


def _tampilkan_ringkasan(df: pd.DataFrame):
    total       = len(df)
    rata_mentah = df["ulasan"].dropna().apply(lambda x: len(str(x).split())).mean()
    rata_bersih = df["ulasan_bersih"].dropna().apply(lambda x: len(str(x).split())).mean()
    reduksi     = ((rata_mentah - rata_bersih) / rata_mentah * 100) if rata_mentah > 0 else 0

    st.markdown("#### Ringkasan Preprocessing")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Data",            f"{total:,}")
    c2.metric("Rata-rata Kata Mentah", f"{rata_mentah:.1f}")
    c3.metric("Rata-rata Kata Bersih", f"{rata_bersih:.1f}")
    c4.metric("Reduksi Kata",          f"{reduksi:.1f}%")

    if "label" in df.columns:
        lc = df["label"].value_counts()
        st.divider()
        st.markdown("#### Distribusi Kelas (Hasil Prediksi Model)")
        ca, cb, cc, cd = st.columns(4)
        ca.metric("Total",          f"{total:,}")
        cb.metric("✅ Baik",        f"{lc.get('baik',0):,}")
        cc.metric("🔵 Netral",      f"{lc.get('netral',0):,}")
        cd.metric("❌ Kurang Baik", f"{lc.get('kurang baik',0):,}")
    else:
        st.info("Kelas belum ada — lanjut ke menu **Prediksi Ulasan** untuk menjalankan model.")

    st.divider()
    kolom_tampil = [c for c in [
        "nama_rs", "nama_pengguna", "tanggal", "ulasan",
        "ulasan_bersih", "rating", "label", "confidence",
    ] if c in df.columns]
    st.dataframe(df[kolom_tampil].reset_index(drop=True), use_container_width=True)

    st.download_button(
        "⬇️ Download Hasil Preprocessing (CSV)",
        data=df[kolom_tampil].to_csv(index=False).encode("utf-8-sig"),
        file_name="hasil_preprocessing.csv",
        mime="text/csv",
    )