"""
app.py — Entry point Streamlit
Navigasi sidebar dengan streamlit-option-menu + sub-menu preprocessing.
+ Query param routing: URL ikut berubah saat ganti halaman.
"""

import streamlit as st
from streamlit_option_menu import option_menu

st.set_page_config(
    page_title="MuntiMed",
    page_icon="assets/logo.png",
    layout="wide",
    initial_sidebar_state="expanded",
)

from pages import (
    beranda,
    prediksi,
    data_preprocessing,
    analisis_klasifikasi,
    wordcloud,
)

# ── CSS Global ──────────────────────────────────────────────────────────────
st.markdown("""
<style>

/* ══════════════════════════════════════════════════════
   1. Sembunyikan navigasi bawaan Streamlit (multi-page)
      INI PENYEBAB "ouble_arrow_right" muncul di sidebar
   ══════════════════════════════════════════════════════ */
[data-testid="stSidebarNav"]          { display: none !important; }
[data-testid="stSidebarNavContainer"] { display: none !important; }
[data-testid="stSidebarNavItems"]     { display: none !important; }

/* ══════════════════════════════════════════════════════
   2. FIX ICON BLEEDING — Material Symbols bocor jadi teks
      Terjadi di Streamlit 1.57.0: font belum termuat
      tapi nama icon sudah di-render sebagai teks biasa.
      Contoh: "upload", "arrow_right", "double_arrow_right"
   ══════════════════════════════════════════════════════ */
span.material-symbols-rounded,
span.material-symbols-outlined,
span.material-symbols-sharp,
span.material-icons {
    font-size:      0            !important;
    color:          transparent  !important;
    width:          20px         !important;
    display:        inline-block !important;
    overflow:       hidden       !important;
    vertical-align: middle       !important;
}

/* ══════════════════════════════════════════════════════
   3. FIX FILE UPLOADER "uploadupload" DOBEL
      Di Streamlit 1.57.0 icon Material di dalam dropzone
      bocor sebagai teks — fix dengan sembunyikan span icon
      tapi biarkan teks instruksi dan tombol tetap kelihatan
   ══════════════════════════════════════════════════════ */
[data-testid="stFileUploaderDropzone"] button span.material-symbols-rounded,
[data-testid="stFileUploaderDropzone"] button span.material-symbols-outlined,
[data-testid="stFileUploaderDropzone"] button span.material-icons,
[data-testid="stFileUploaderDropzoneInstructions"] span.material-symbols-rounded,
[data-testid="stFileUploaderDropzoneInstructions"] span.material-symbols-outlined,
[data-testid="stFileUploaderDropzoneInstructions"] span.material-icons {
    font-size: 0     !important;
    width:     0     !important;
    overflow:  hidden!important;
    display:   inline-block !important;
}

/* Pastikan teks & tombol di dropzone tetap kelihatan */
[data-testid="stFileUploaderDropzoneInstructions"] p,
[data-testid="stFileUploaderDropzoneInstructions"] small,
[data-testid="stFileUploaderDropzone"] button {
    visibility: visible !important;
    font-size:  14px    !important;
    color:      inherit !important;
}

/* ══════════════════════════════════════════════════════
   4. Reset font global ke system font
      Mencegah font icon "meracuni" teks biasa
   ══════════════════════════════════════════════════════ */
html, body, p, div, button, input, label, textarea, select {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI",
                 "Source Sans Pro", Roboto, sans-serif !important;
}

/* ══════════════════════════════════════════════════════
   5. Kembalikan bootstrap-icons untuk option_menu
      Jangan di-override supaya icon sidebar tetap bekerja
   ══════════════════════════════════════════════════════ */
.nav-link i.bi,
.nav-link .icon,
i.bi {
    font-family: "bootstrap-icons" !important;
    font-size:   14px !important;
}

/* ══════════════════════════════════════════════════════
   6. Sidebar — layout & tombol sub-menu
   ══════════════════════════════════════════════════════ */
[data-testid="stSidebar"] > div:first-child {
    padding: 1rem 0.75rem !important;
}

[data-testid="stSidebar"] .stButton > button {
    font-size:       13px        !important;
    padding:         6px 10px   !important;
    text-align:      left        !important;
    justify-content: flex-start  !important;
    border-radius:   6px         !important;
    border:          none        !important;
    background:      transparent !important;
    color:           #cbd5e1     !important;
    width:           100%        !important;
    margin:          1px 0       !important;
    white-space:     nowrap      !important;
    overflow:        hidden      !important;
    text-overflow:   ellipsis    !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(255,255,255,0.08) !important;
    color: #fff !important;
}

/* Tombol aktif (type=primary) */
[data-testid="stSidebar"] .stButton > button[kind="primary"],
[data-testid="stSidebar"] .stButton > button[kind="primaryFormSubmit"] {
    background:  rgba(29,111,164,0.35) !important;
    color:       #fff !important;
    font-weight: 600  !important;
}
[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
    color: #111827 !important;
}

/* Label section sub-menu */
.submenu-parent {
    font-size:      10px;
    font-weight:    700;
    letter-spacing: 1px;
    text-transform: uppercase;
    color:          #64748b;
    padding:        12px 4px 4px 4px;
    margin-bottom:  2px;
}

/* ══════════════════════════════════════════════════════
   7. FIX EXPANDER ICON BLEEDING
      "oardVM" / "oardNaive" = sisa dari "keyboard_arrow_right"
      icon toggle expander bocor sebagai teks di header
   ══════════════════════════════════════════════════════ */

/* Target span icon di dalam header expander */
[data-testid="stExpander"] summary span.material-symbols-rounded,
[data-testid="stExpander"] summary span.material-symbols-outlined,
[data-testid="stExpander"] summary span.material-symbols-sharp,
[data-testid="stExpander"] summary span.material-icons,
details summary span.material-symbols-rounded,
details summary span.material-symbols-outlined,
details summary span.material-icons,
.streamlit-expanderHeader span.material-symbols-rounded,
.streamlit-expanderHeader span.material-symbols-outlined,
.streamlit-expanderHeader span.material-icons {
    font-size:   0            !important;
    color:       transparent  !important;
    width:       20px         !important;
    display:     inline-block !important;
    overflow:    hidden       !important;
}

/* Pastikan teks label expander tetap terlihat */
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary label,
[data-testid="stExpanderDetails"] p,
.streamlit-expanderHeader p,
.streamlit-expanderHeader label {
    visibility: visible !important;
    color:      inherit !important;
}

/* ══════════════════════════════════════════════════════
   8. Sidebar collapse button — jaga tombol tetap muncul
   ══════════════════════════════════════════════════════ */
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="stSidebarCollapseButton"]   button {
    display:    inline-flex !important;
    visibility: visible     !important;
    opacity:    1           !important;
}
[data-testid="stSidebarCollapsedControl"] span:not(:has(svg)),
[data-testid="stSidebarCollapseButton"]   span:not(:has(svg)) {
    font-size: 0           !important;
    color:     transparent !important;
}

</style>
""", unsafe_allow_html=True)

# ── Sub-halaman preprocessing ────────────────────────────────────────────────
PREPRO_PAGES = [
    ("Case Folding",      "🔡", "case_folding"),
    ("Data Cleaning",     "🧹", "cleaning"),
    ("Tokenizing",        "✂️",  "tokenizing"),
    ("Normalisasi Slang", "📖", "normalisasi"),
    ("Stopword Removal",  "🚫", "stopword"),
    ("Stemming",          "🌱", "stemming"),
]

# Daftar semua halaman utama (urutan harus sama dengan option_menu)
PAGE_KEYS = [
    "Beranda",
    "Data & Preprocessing",
    "Prediksi Ulasan",
    "Analisis Klasifikasi",
    "WordCloud",
]


def _status_data():
    """Status data aktif di bagian bawah sidebar."""
    if "df_hasil" in st.session_state:
        df = st.session_state["df_hasil"]
        n  = len(df)
        if "label" in df.columns:
            st.sidebar.success(f"✅ **{n:,} baris** (sudah diprediksi)")
        else:
            st.sidebar.info(f"⚙️ **{n:,} baris** — belum diprediksi")
    else:
        st.sidebar.warning("⚠️ Belum ada data")


# ── Query Param — baca halaman aktif dari URL ────────────────────────────────
# Kalau user buka URL ?page=Prediksi+Ulasan maka langsung ke sana
_url_page   = st.query_params.get("page", "Beranda")
_default_idx = PAGE_KEYS.index(_url_page) if _url_page in PAGE_KEYS else 0

# Untuk sub-menu preprocessing: baca juga dari URL ?sub=cleaning dst.
_url_sub = st.query_params.get("sub", "overview")


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.image("assets/logo.png", use_container_width=True)

    st.markdown(
        "<div style='text-align:center; padding: 4px 0 4px 0'>"
        "<p style='color:#94a3b8; font-size:11px; margin:0'>Analisis Layanan Kesehatan</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.divider()

    menu = option_menu(
        menu_title=None,
        options=PAGE_KEYS,
        icons=[
            "house-fill",
            "gear-fill",
            "search",
            "bar-chart-line-fill",
            "cloud-fill",
        ],
        # ↓ Pakai default_index dari URL, bukan hardcode 0
        default_index=_default_idx,
        styles={
            "container":         {"padding": "0", "margin": "0"},
            "icon":              {"font-size": "14px"},
            "nav-link":          {
                "font-size":     "13px",
                "margin":        "1px 0",
                "padding":       "8px 10px",
                "border-radius": "6px",
            },
            "nav-link-selected": {"background-color": "#1d6fa4"},
        },
    )

    # ── Tulis halaman aktif ke URL ───────────────────────────────────────
    st.query_params["page"] = menu

    # ── Sub-menu Data & Preprocessing ───────────────────────────────────
    if menu == "Data & Preprocessing":
        st.markdown(
            "<div class='submenu-parent'>Tahap Preprocessing</div>",
            unsafe_allow_html=True,
        )

        # Inisialisasi session dari URL kalau belum ada
        if "prepro_sub" not in st.session_state:
            st.session_state["prepro_sub"] = _url_sub

        # Tombol Overview
        if st.button(
            "📋  Overview & Upload",
            key="sub_overview",
            use_container_width=True,
            type="primary" if st.session_state["prepro_sub"] == "overview" else "secondary",
        ):
            st.session_state["prepro_sub"] = "overview"
            st.query_params["sub"] = "overview"
            st.rerun()

        # Tombol tiap tahap
        for label, icon, key in PREPRO_PAGES:
            is_active = st.session_state["prepro_sub"] == key
            if st.button(
                f"{icon}  {label}",
                key=f"sub_{key}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state["prepro_sub"] = key
                st.query_params["sub"] = key   # ← tulis sub ke URL
                st.rerun()
    else:
        # Kalau keluar dari Data & Preprocessing, bersihkan query param sub
        if "sub" in st.query_params:
            del st.query_params["sub"]

    st.divider()
    _status_data()
    st.markdown(
        "<div style='text-align:center; font-size:0.8rem; color:#9ca3af;'>· Logistic Regression</div>",
        unsafe_allow_html=True,
    )


# ── Routing utama ────────────────────────────────────────────────────────────
if menu == "Beranda":
    beranda.show()

elif menu == "Data & Preprocessing":
    sub = st.session_state.get("prepro_sub", "overview")
    data_preprocessing.show(sub_page=sub)

elif menu == "Prediksi Ulasan":
    prediksi.show()

elif menu == "Analisis Klasifikasi":
    analisis_klasifikasi.show()

elif menu == "WordCloud":
    wordcloud.show()