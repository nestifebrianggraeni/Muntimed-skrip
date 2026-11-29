"""
pages/prediksi.py

Mode A: Prediksi teks tunggal
Mode B: Prediksi batch dari Data & Preprocessing

Pipeline menerima teks string langsung (ulasan_bersih hasil preprocessing).
TF-IDF sudah ada di dalam pipeline — tidak perlu transform manual.
"""

import io
import numpy as np
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from utils.model_loader  import load_models
from utils.preprocessing import load_preprocessing, preprocess

ORDER    = ["baik", "netral", "kurang baik"]
WARNA    = {"baik": "#16a34a", "netral": "#2563eb", "kurang baik": "#dc2626"}
LABEL_ID = {"baik": "Baik", "netral": "Netral", "kurang baik": "Kurang Baik"}

CSS = """
<style>
/* TIDAK pakai @import Google Fonts — mencegah font bleeding ke elemen Streamlit */

/* Hanya scope ke elemen HTML custom kita, BUKAN selector * atau elemen Streamlit */
.result-wrap, .result-wrap *,
.conf-section, .conf-section *,
.stats-grid, .stats-grid *,
.section-header,
.prepro-box,
.prepro-label {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}

.result-wrap {
    display: flex;
    align-items: stretch;
    gap: 0;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid #e5e7eb;
    margin: 20px 0 8px 0;
}
.result-stripe { width: 6px; flex-shrink: 0; }
.result-stripe.baik       { background: #16a34a; }
.result-stripe.netral     { background: #2563eb; }
.result-stripe.kurang     { background: #dc2626; }
.result-body-inner { padding: 20px 24px; flex: 1; }
.result-label {
    font-size: 1.25rem;
    font-weight: 600;
    margin: 0 0 4px 0;
    letter-spacing: -0.3px;
}
.result-label.baik   { color: #16a34a; }
.result-label.netral { color: #2563eb; }
.result-label.kurang { color: #dc2626; }
.result-sub { font-size: 0.83rem; color: #6b7280; margin: 0; font-weight: 400; }

.conf-section { margin: 12px 0 20px 0; }
.conf-row { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; }
.conf-label {
    width: 85px; font-size: 0.8rem; font-weight: 500; color: #374151;
    flex-shrink: 0; font-family: 'DM Mono', monospace !important;
}
.conf-track { flex: 1; background: #f3f4f6; border-radius: 4px; height: 8px; overflow: hidden; }
.conf-fill { height: 100%; border-radius: 4px; transition: width 0.5s ease; }
.conf-pct {
    width: 44px; text-align: right; font-size: 0.78rem; font-weight: 600;
    color: #111827; font-family: 'DM Mono', monospace !important; flex-shrink: 0;
}

.stats-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin: 16px 0;
}
.stat-box { border: 1px solid #e5e7eb; border-radius: 10px; padding: 16px 18px; background: #fff; }
.stat-box .num { font-size: 1.8rem; font-weight: 600; line-height: 1; letter-spacing: -1px; color: #111827; }
.stat-box .lbl { font-size: 0.75rem; color: #6b7280; margin-top: 4px; font-weight: 400; }
.stat-box.s-baik   { border-left: 3px solid #16a34a; }
.stat-box.s-netral { border-left: 3px solid #2563eb; }
.stat-box.s-kurang { border-left: 3px solid #dc2626; }
.stat-box .num.c-baik   { color: #16a34a; }
.stat-box .num.c-netral { color: #2563eb; }
.stat-box .num.c-kurang { color: #dc2626; }

.section-header {
    font-size: 0.7rem; font-weight: 600; letter-spacing: 1.2px;
    text-transform: uppercase; color: #9ca3af;
    margin: 28px 0 12px 0; padding-bottom: 8px; border-bottom: 1px solid #f3f4f6;
}
.prepro-box {
    background: #f9fafb; border: 1px solid #e5e7eb; border-radius: 8px;
    padding: 14px 16px; font-size: 0.82rem; color: #374151;
    font-family: 'DM Mono', monospace !important; word-break: break-word; margin-top: 4px;
}
.prepro-label {
    font-size: 0.7rem; font-weight: 600; letter-spacing: 0.8px;
    text-transform: uppercase; color: #9ca3af; margin-bottom: 4px;
    font-family: 'DM Sans', sans-serif !important;
}
</style>
"""


# ─────────────────────────────────────────────────────────────────────────────
def _get_proba(pipeline, teks_list):
    """Ambil probabilitas dari pipeline. teks_list adalah list of string."""
    try:
        proba   = pipeline.predict_proba(teks_list)[0]
        classes = list(pipeline.classes_)
        return classes, proba
    except Exception:
        return None, None


def _render_confidence(classes, proba, pred_label):
    rows_html = ""
    for cls, p in sorted(zip(classes, proba), key=lambda x: -x[1]):
        pct   = p * 100
        color = WARNA.get(cls, "#94a3b8")
        bold  = "font-weight:700;" if cls == pred_label else ""
        rows_html += f"""
        <div class="conf-row">
            <div class="conf-label" style="{bold}">{LABEL_ID.get(cls, cls)}</div>
            <div class="conf-track">
                <div class="conf-fill" style="width:{pct:.1f}%;background:{color}"></div>
            </div>
            <div class="conf-pct">{pct:.1f}%</div>
        </div>"""
    st.markdown(f'<div class="conf-section">{rows_html}</div>', unsafe_allow_html=True)


def _pie_distribusi(series: pd.Series):
    counts = {l: int((series == l).sum()) for l in ORDER}
    labels = [l for l in ORDER if counts[l] > 0]
    sizes  = [counts[l] for l in labels]
    colors = [WARNA[l] for l in labels]

    fig, ax = plt.subplots(figsize=(4, 4))
    fig.patch.set_facecolor("none")
    ax.set_facecolor("none")
    wedges, texts, autotexts = ax.pie(
        sizes, labels=None, autopct="%1.1f%%", colors=colors,
        startangle=90, wedgeprops={"edgecolor": "white", "linewidth": 2},
        pctdistance=0.75,
    )
    for at in autotexts:
        at.set_fontsize(9); at.set_fontweight("600"); at.set_color("white")
    legend_patches = [mpatches.Patch(color=WARNA[l], label=LABEL_ID.get(l, l)) for l in labels]
    ax.legend(handles=legend_patches, loc="lower center", bbox_to_anchor=(0.5, -0.18),
              ncol=len(labels), fontsize=8, frameon=False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _tampilkan_hasil_batch(df: pd.DataFrame):
    pred_counts = df["label"].value_counts()
    total       = len(df)
    n_baik      = pred_counts.get("baik", 0)
    n_netral    = pred_counts.get("netral", 0)
    n_kurang    = pred_counts.get("kurang baik", 0)

    st.markdown(f"""
    <div class="stats-grid">
        <div class="stat-box">
            <div class="num">{total:,}</div>
            <div class="lbl">Total Ulasan</div>
        </div>
        <div class="stat-box s-baik">
            <div class="num c-baik">{n_baik:,}</div>
            <div class="lbl">Baik &nbsp;({n_baik/total*100:.1f}%)</div>
        </div>
        <div class="stat-box s-netral">
            <div class="num c-netral">{n_netral:,}</div>
            <div class="lbl">Netral &nbsp;({n_netral/total*100:.1f}%)</div>
        </div>
        <div class="stat-box s-kurang">
            <div class="num c-kurang">{n_kurang:,}</div>
            <div class="lbl">Kurang Baik &nbsp;({n_kurang/total*100:.1f}%)</div>
        </div>
    </div>""", unsafe_allow_html=True)

    col_tbl, col_pie = st.columns([1.5, 1])
    with col_tbl:
        st.markdown('<div class="section-header">Distribusi Kelas</div>', unsafe_allow_html=True)
        df_dist = pd.DataFrame({
            "Kelas":   [LABEL_ID.get(l, l) for l in ORDER],
            "Jumlah":     [pred_counts.get(l, 0) for l in ORDER],
            "Persentase": [f"{pred_counts.get(l,0)/total*100:.1f}%" for l in ORDER],
        })
        st.dataframe(df_dist, use_container_width=True, hide_index=True)
    with col_pie:
        st.markdown('<div class="section-header">Proporsi</div>', unsafe_allow_html=True)
        _pie_distribusi(df["label"])

    st.markdown('<div class="section-header">Tabel Hasil Prediksi — Cek Kelas Per Baris</div>', unsafe_allow_html=True)
    st.caption("Gunakan filter di bawah untuk memeriksa kebenaran kelas yang diprediksi model satu per satu.")

    col_f1, col_f2, col_f3 = st.columns([2, 2, 1])
    with col_f1:
        filter_pred = st.selectbox(
            "Filter kelas:",
            ["Semua"] + [LABEL_ID.get(l, l) for l in ORDER],
            key="filter_batch_show",
        )
    with col_f2:
        if "ulasan" in df.columns:
            cari = st.text_input("Cari kata dalam ulasan:", placeholder="ketik kata kunci...", key="cari_ulasan")
        else:
            cari = ""
    with col_f3:
        tampil_bersih = st.checkbox("Tampilkan ulasan_bersih", value=False, key="chk_bersih")

    label_map_rev = {"Baik": "baik", "Netral": "netral", "Kurang Baik": "kurang baik"}
    filter_raw    = label_map_rev.get(filter_pred, None)
    df_tampil     = df if filter_pred == "Semua" else df[df["label"] == filter_raw]

    if cari.strip() and "ulasan" in df_tampil.columns:
        df_tampil = df_tampil[df_tampil["ulasan"].str.contains(cari.strip(), case=False, na=False)]

    # Kolom yang ditampilkan — selalu tampilkan No, ulasan, label, confidence
    kolom_utama = ["No", "ulasan", "label", "confidence"]
    kolom_ekstra = [c for c in ["nama_rs", "nama_pengguna", "rating", "tanggal"] if c in df.columns]
    if tampil_bersih and "ulasan_bersih" in df.columns:
        kolom_ekstra.append("ulasan_bersih")

    df_show = df_tampil.copy().reset_index(drop=True)
    df_show.index += 1
    df_show.index.name = "No"
    df_show = df_show.reset_index()

    kolom_final = [c for c in (["No"] + kolom_ekstra + ["ulasan", "ulasan_bersih", "label", "confidence"]) if c in df_show.columns]
    # deduplicate
    seen = set()
    kolom_final = [c for c in kolom_final if not (c in seen or seen.add(c))]

    # Warna label pada tabel
    def style_label(val):
        warna = {"baik": "#dcfce7", "netral": "#dbeafe", "kurang baik": "#fee2e2"}.get(val, "")
        return f"background-color: {warna}; font-weight: 600" if warna else ""

    st.dataframe(
        df_show[kolom_final].style.applymap(style_label, subset=["label"]),
        use_container_width=True,
        height=420,
    )
    info_filter = f"(filter: {filter_pred})" if filter_pred != "Semua" else ""
    info_cari   = f'  |  pencarian: "{cari}"' if cari.strip() else ""
    st.caption(f"Menampilkan **{len(df_tampil):,}** dari **{total:,}** ulasan {info_filter}{info_cari}")

    st.markdown('<div class="section-header">Unduh Hasil</div>', unsafe_allow_html=True)
    c_csv, c_xl = st.columns(2)
    with c_csv:
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        st.download_button(
            "Download CSV",
            buf.getvalue().encode("utf-8-sig"),
            "hasil_prediksi.csv", "text/csv",
            use_container_width=True,
        )
    with c_xl:
        try:
            import openpyxl  # noqa
            buf2 = io.BytesIO()
            with pd.ExcelWriter(buf2, engine="openpyxl") as w:
                df.to_excel(w, index=False, sheet_name="Hasil Prediksi")
            st.download_button(
                "Download Excel", buf2.getvalue(),
                "hasil_prediksi.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        except ModuleNotFoundError:
            st.warning("openpyxl belum terinstall.")

    # st.info("Data tersimpan di sesi — WordCloud dan Komparasi Model otomatis menggunakan data ini.")


def _jalankan_prediksi(df: pd.DataFrame, models: dict):
    """
    Jalankan prediksi batch menggunakan pipeline.
    Pipeline menerima list of string (ulasan_bersih) langsung —
    tidak perlu transform TF-IDF manual.
    """
    with st.spinner("Menjalankan prediksi..."):
        # Gunakan ulasan_bersih jika ada, fallback ke ulasan mentah
        kolom_teks = "ulasan_bersih" if "ulasan_bersih" in df.columns else "ulasan"
        teks_list  = df[kolom_teks].fillna("").astype(str).tolist()

        # Pipeline langsung predict dari teks string
        df["label"] = models["lr"].predict(teks_list)

        # Confidence score
        try:
            y_proba          = models["lr"].predict_proba(teks_list)
            df["confidence"] = [f"{p.max()*100:.1f}%" for p in y_proba]
        except Exception:
            df["confidence"] = "-"

    st.session_state["df_hasil"]  = df
    st.session_state["data_siap"] = True
    st.success(f"Prediksi selesai — {len(df):,} ulasan berhasil dianalisis.")
    st.divider()
    _tampilkan_hasil_batch(df)


def show():
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("Prediksi Ulasan Klasifikasi")
    st.caption("Klasifikasi otomatis menggunakan Logistic Regression. Tersedia dua mode: teks tunggal atau batch CSV.")
    st.divider()

    models = load_models()
    comp   = load_preprocessing()

    if models.get("lr") is None:
        st.error("Model tidak ditemukan. Pastikan `pipeline_lr.pkl` ada di root project.")
        return

    # ── MODE A — Teks Tunggal ─────────────────────────────────────────────
    st.markdown('<div class="section-header">Mode A — Teks Tunggal</div>', unsafe_allow_html=True)
    st.caption("Ketik satu ulasan, model langsung mengklasifikasikan kelas beserta nilai kepercayaan.")

    teks_input = st.text_area(
        "Teks ulasan:",
        height=110,
        placeholder="Contoh: Dokternya sangat ramah dan cepat menangani pasien...",
        key="teks_tunggal",
        label_visibility="collapsed",
    )

    if st.button("Prediksi", type="primary", key="btn_teks"):
        if not teks_input.strip():
            st.warning("Teks tidak boleh kosong.")
        else:
            with st.spinner("Memproses..."):
                # Preprocessing teks dulu
                teks_bersih = preprocess(teks_input, comp)

                # Pipeline langsung terima list of string
                pred           = models["lr"].predict([teks_bersih])[0]
                classes, proba = _get_proba(models["lr"], [teks_bersih])

            css_cls = "baik" if pred == "baik" else ("netral" if pred == "netral" else "kurang")
            deskripsi = {
                "baik":        "Pasien merasa puas dengan layanan yang diberikan.",
                "netral":      "Terdapat pujian sekaligus kritik dalam ulasan ini.",
                "kurang baik": "Pasien tidak puas dengan layanan yang diberikan.",
            }.get(pred, "")

            st.markdown(f"""
            <div class="result-wrap">
                <div class="result-stripe {css_cls}"></div>
                <div class="result-body-inner">
                    <p class="result-label {css_cls}">{LABEL_ID.get(pred, pred)}</p>
                    <p class="result-sub">{deskripsi}</p>
                </div>
            </div>""", unsafe_allow_html=True)

            if classes is not None and proba is not None:
                idx      = classes.index(pred)
                conf_val = proba[idx] * 100
                st.metric("Confidence Score", f"{conf_val:.2f}%")
                _render_confidence(classes, proba, pred)

            with st.expander("Lihat teks setelah preprocessing"):
                st.markdown('<div class="prepro-label">Teks Asli</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="prepro-box">{teks_input}</div>', unsafe_allow_html=True)
                st.markdown('<div class="prepro-label" style="margin-top:10px">Setelah Preprocessing</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="prepro-box">{teks_bersih if teks_bersih.strip() else "(kosong — semua kata terfilter)"}</div>',
                    unsafe_allow_html=True,
                )

    st.divider()

    # ── MODE B — Prediksi Batch 
    st.markdown('<div class="section-header">Mode B — Prediksi Batch</div>', unsafe_allow_html=True)
    st.caption("Prediksi seluruh data yang sudah diproses di menu Data & Preprocessing sekaligus.")

    if "df_hasil" not in st.session_state:
        st.warning("Belum ada data. Silakan upload dan proses CSV di menu Data & Preprocessing terlebih dahulu.")
        return

    df = st.session_state["df_hasil"].copy()
    sudah_prediksi = "label" in df.columns and "confidence" in df.columns

    if sudah_prediksi:
        col_info, col_ulang = st.columns([3, 1])
        with col_info:
            st.success(f"Data aktif: {len(df):,} baris — prediksi sudah tersedia.")
        with col_ulang:
            if st.button("Prediksi Ulang", type="secondary", use_container_width=True):
                df_baru = df.drop(columns=["label", "confidence"], errors="ignore")
                _jalankan_prediksi(df_baru, models)
                return
        st.divider()
        _tampilkan_hasil_batch(df)
    else:
        st.info(f"Data preprocessing tersedia: {len(df):,} baris — belum diprediksi.")
        with st.expander("Preview data (5 baris)"):
            kolom_prev = [c for c in ["nama_rs", "ulasan", "ulasan_bersih", "rating"] if c in df.columns]
            st.dataframe(df[kolom_prev].head(5), use_container_width=True)
        st.divider()
        if st.button("Jalankan Prediksi Batch", type="primary", key="btn_pred_batch"):
            _jalankan_prediksi(df, models)