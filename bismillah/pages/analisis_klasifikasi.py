"""
pages/analisis_klasifikasi.py
──────────────────────────────
Disesuaikan dengan notebook terbaru:
  - Total data: 2.127 (dari 2.198 raw)
  - Distribusi: Baik=1590, Netral=300, Kurang Baik=237
  - Train: 1701 | Test: 426
  - K-Fold: nilai aktual dari notebook (gambar)
  - Confusion Matrix & Classification Report: LR & NB dari notebook terbaru
  - Confusion Matrix CV: dari hasil cross_val_predict (gambar notebook)
  - Wordcloud: frekuensi kata terbaru
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from wordcloud import WordCloud

# ══════════════════════════════════════════════════════════════════════════════
# KONSTANTA
# ══════════════════════════════════════════════════════════════════════════════
WARNA_MODEL = {
    "SVM":                 "#ef4444",
    "Naive Bayes":         "#10b981",
    "Logistic Regression": "#3b82f6",
}
LABEL_ORDER = ["baik", "kurang baik", "netral"]
WARNA_LABEL = {
    "baik":        "#16a34a",
    "kurang baik": "#dc2626",
    "netral":      "#2563eb",
}

CSS = """
<style>
.section-title, .section-sub, .step-badge,
.step-card, .step-card *,
.flow-box, .flow-box *,
.flow-num, .flow-label, .flow-title, .flow-arrow,
.tbl-label, .info-box, .info-box *,
.pipeline-step, .pipeline-step *,
.pipeline-num, .pipeline-title, .pipeline-desc,
.section-divider {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
.section-title {
    font-size: 1.15rem; font-weight: 600; color: #111827;
    margin: 0 0 4px 0; letter-spacing: -0.3px;
}
.section-sub { font-size: 0.82rem; color: #6b7280; margin: 0 0 16px 0; }
.step-badge {
    display: inline-block; background: #1d4ed8; color: white;
    font-size: 0.7rem; font-weight: 700; letter-spacing: 1px;
    text-transform: uppercase; padding: 3px 10px;
    border-radius: 20px; margin-bottom: 8px;
}
.flow-box {
    border: 2px solid #e5e7eb; border-radius: 12px;
    padding: 18px 22px; background: #f8fafc; text-align: center;
}
.flow-num { font-size: 2rem; font-weight: 700; color: #1d4ed8; line-height: 1; }
.flow-label { font-size: 0.78rem; color: #6b7280; margin-top: 4px; }
.flow-title { font-size: 0.92rem; font-weight: 600; color: #111827; margin-bottom: 2px; }
.flow-arrow {
    display: flex; align-items: center; justify-content: center;
    font-size: 1.6rem; color: #94a3b8; padding: 0 4px;
}
.section-divider { border: none; border-top: 2px solid #f1f5f9; margin: 32px 0; }
.info-box {
    background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 8px;
    padding: 12px 16px; font-size: 0.83rem; color: #1e40af; margin-bottom: 16px;
}
.pipeline-step {
    display: flex; align-items: flex-start; gap: 14px;
    padding: 14px 18px; border: 1px solid #e5e7eb;
    border-radius: 10px; margin-bottom: 10px; background: #fff;
}
.pipeline-num {
    background: #1d4ed8; color: white; font-weight: 700; font-size: 0.85rem;
    width: 28px; height: 28px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    flex-shrink: 0; margin-top: 2px;
}
.pipeline-title { font-weight: 600; font-size: 0.92rem; color: #111827; }
.pipeline-desc { font-size: 0.8rem; color: #6b7280; margin-top: 2px; line-height: 1.5; }
</style>
"""

# ══════════════════════════════════════════════════════════════════════════════
# DATA — DISESUAIKAN DENGAN GAMBAR NOTEBOOK
# ══════════════════════════════════════════════════════════════════════════════

# Distribusi label SETELAH VALIDASI MANUAL (sebelum preprocessing) — untuk metric card Tab 2
DIST_LABEL_VALIDASI = {"baik": 1661, "netral": 300, "kurang baik": 237}
TOTAL_DATA_VALIDASI = 2198

# Distribusi label FINAL setelah preprocessing (2.127 data) — untuk chart di bawahnya
DIST_LABEL_FINAL = {"baik": 1590, "netral": 300, "kurang baik": 237}
TOTAL_DATA_FINAL = 2127

INFO_DATASET = {
    "total":       2127,
    "total_train": 1701,
    "total_test":   426,
    "dist_train": {"baik": 1217, "netral": 240, "kurang baik": 189},
    "dist_test":  {"baik": 318,  "netral": 60,  "kurang baik": 48},
}

# ── K-Fold 10-Fold — diperbarui sesuai gambar notebook ──────────────────────
# per fold: [accuracy, precision, recall, f1]
KFOLD_SCORES = {
    "SVM": {
        "folds": [
            [0.8538, 0.7151, 0.7248, 0.7179],
            [0.8412, 0.7074, 0.7280, 0.7172],
            [0.8588, 0.7277, 0.7126, 0.7162],
            [0.8765, 0.7750, 0.8176, 0.7945],
            [0.8647, 0.7323, 0.8124, 0.7648],
            [0.8471, 0.7260, 0.7110, 0.7183],
            [0.8882, 0.7807, 0.7519, 0.7647],
            [0.8353, 0.6934, 0.6872, 0.6860],
            [0.8471, 0.7074, 0.7223, 0.7109],
            [0.8529, 0.7516, 0.8595, 0.7943],
        ],
        "mean": [0.8566, 0.7317, 0.7527, 0.7385],
        "std":  [0.0154, None, None, None],
    },
    "Naive Bayes": {
        "folds": [
            [0.8830, 0.8160, 0.7939, 0.7757],
            [0.8294, 0.6889, 0.6982, 0.6856],
            [0.9059, 0.8185, 0.8268, 0.8114],
            [0.8647, 0.7462, 0.8160, 0.7734],
            [0.8647, 0.7419, 0.8160, 0.7697],
            [0.7824, 0.6254, 0.6895, 0.6498],
            [0.9118, 0.8170, 0.8184, 0.8175],
            [0.8059, 0.6491, 0.6887, 0.6659],
            [0.8588, 0.7279, 0.8134, 0.7605],
            [0.8588, 0.7611, 0.8432, 0.7829],
        ],
        "mean": [0.8565, 0.7392, 0.7804, 0.7492],
        "std":  [0.0389, None, None, None],
    },
    "Logistic Regression": {
        "folds": [
            [0.8772, 0.7550, 0.7501, 0.7464],
            [0.9000, 0.8062, 0.8469, 0.8247],
            [0.9000, 0.8033, 0.8281, 0.8151],
            [0.8706, 0.7649, 0.8412, 0.7973],
            [0.8529, 0.7257, 0.8370, 0.7665],
            [0.8294, 0.6934, 0.7330, 0.7112],
            [0.8882, 0.7612, 0.7894, 0.7721],
            [0.8471, 0.7229, 0.7336, 0.7256],
            [0.8529, 0.7215, 0.7922, 0.7495],
            [0.8706, 0.7724, 0.8935, 0.8195],
        ],
        "mean": [0.8689, 0.7527, 0.8045, 0.7728],
        "std":  [0.0222, None, None, None],
    },
}

# Test Set
# HASIL_TEST_SET = {
#     "SVM": {
#         "accuracy": 0.89,
#         "per_kelas": {
#             "baik":        {"precision": 0.97, "recall": 0.94, "f1": 0.96, "support": 330},
#             "kurang baik": {"precision": 0.71, "recall": 0.74, "f1": 0.73, "support": 47},
#             "netral":      {"precision": 0.64, "recall": 0.72, "f1": 0.68, "support": 60},
#         },
#         "macro_avg":    {"precision": 0.77, "recall": 0.80, "f1": 0.79},
#         "weighted_avg": {"precision": 0.90, "recall": 0.89, "f1": 0.89},
#         "confusion_matrix": [[311, 4, 15], [3, 35, 9], [7, 10, 43]],
#     },
#     "Naive Bayes": {
#         "accuracy": 0.90,
#         "per_kelas": {
#             "baik":        {"precision": 0.99, "recall": 0.95, "f1": 0.97, "support": 330},
#             "kurang baik": {"precision": 0.62, "recall": 0.91, "f1": 0.74, "support": 47},
#             "netral":      {"precision": 0.77, "recall": 0.67, "f1": 0.71, "support": 60},
#         },
#         "macro_avg":    {"precision": 0.79, "recall": 0.84, "f1": 0.81},
#         "weighted_avg": {"precision": 0.92, "recall": 0.90, "f1": 0.91},
#         "confusion_matrix": [[312, 9, 9], [1, 43, 3], [3, 17, 40]],
#     },
#     "Logistic Regression": {
#         "accuracy": 0.90,
#         "per_kelas": {
#             "baik":        {"precision": 0.98, "recall": 0.94, "f1": 0.96, "support": 330},
#             "kurang baik": {"precision": 0.72, "recall": 0.83, "f1": 0.77, "support": 47},
#             "netral":      {"precision": 0.65, "recall": 0.73, "f1": 0.69, "support": 60},
#         },
#         "macro_avg":    {"precision": 0.78, "recall": 0.83, "f1": 0.81},
#         "weighted_avg": {"precision": 0.91, "recall": 0.90, "f1": 0.90},
#         "confusion_matrix": [[309, 4, 17], [1, 39, 7], [5, 11, 44]],
#     },
# }

# ══════════════════════════════════════════════════════════════════════════════
# DATA CROSS VALIDATION — hardcode dari gambar notebook (cross_val_predict)
# ══════════════════════════════════════════════════════════════════════════════
# HASIL_CV = {
#     "SVM": {
#         "accuracy": 0.86,
#         "per_kelas": {
#             "baik":        {"precision": 0.95, "recall": 0.93, "f1": 0.94, "support": 1317},
#             "kurang baik": {"precision": 0.64, "recall": 0.64, "f1": 0.64, "support": 190},
#             "netral":      {"precision": 0.62, "recall": 0.70, "f1": 0.65, "support": 240},
#         },
#         "macro_avg":    {"precision": 0.73, "recall": 0.75, "f1": 0.74},
#         "weighted_avg": {"precision": 0.87, "recall": 0.86, "f1": 0.87},
#         "confusion_matrix": [
#             [1220, 34,  63],
#             [  27, 121, 42],
#             [  37,  35, 168],
#         ],
#     },
#     "Naive Bayes": {
#         "accuracy": 0.86,
#         "per_kelas": {
#             "baik":        {"precision": 0.96, "recall": 0.91, "f1": 0.93, "support": 1317},
#             "kurang baik": {"precision": 0.59, "recall": 0.83, "f1": 0.69, "support": 190},
#             "netral":      {"precision": 0.67, "recall": 0.64, "f1": 0.65, "support": 240},
#         },
#         "macro_avg":    {"precision": 0.74, "recall": 0.79, "f1": 0.76},
#         "weighted_avg": {"precision": 0.88, "recall": 0.86, "f1": 0.87},
#         "confusion_matrix": [
#             [1197, 62,  58],
#             [  13, 158, 19],
#             [  37,  49, 154],
#         ],
#     },
#     "Logistic Regression": {
#         "accuracy": 0.87,
#         "per_kelas": {
#             "baik":        {"precision": 0.96, "recall": 0.92, "f1": 0.94, "support": 1317},
#             "kurang baik": {"precision": 0.63, "recall": 0.73, "f1": 0.67, "support": 190},
#             "netral":      {"precision": 0.64, "recall": 0.71, "f1": 0.67, "support": 240},
#         },
#         "macro_avg":    {"precision": 0.74, "recall": 0.79, "f1": 0.76},
#         "weighted_avg": {"precision": 0.88, "recall": 0.87, "f1": 0.87},
#         "confusion_matrix": [
#             [1212, 39,  66],
#             [  22, 138, 30],
#             [  27,  42, 171],
#         ],
#     },
# }

# ══════════════════════════════════════════════════════════════════════════════
# FREKUENSI KATA — dari Image 6
# ══════════════════════════════════════════════════════════════════════════════
KATA_FREKUENSI = {
    "layan": 1618, "ramah": 879,  "dokter": 471, "awat": 466,
    "muntilan": 403, "bagus": 375, "pasien": 354, "tidak": 337,
    "tugas": 323,  "rs": 302,    "nya": 285,    "muas": 284,
    "sakit": 261,  "ruang": 249,  "terimakasih": 236, "rawat": 233,
    "cepat": 226,  "rumah": 203,  "rsud": 194,   "moga": 183,
    "daftar": 179, "jam": 175,    "aisyiyah": 172, "bersih": 161,
    "alhamdulillah": 160, "bantu": 154, "tunggu": 151, "igd": 150,
    "nyaman": 149, "periksa": 143,
}

# ══════════════════════════════════════════════════════════════════════════════
# HELPER CHART
# ══════════════════════════════════════════════════════════════════════════════

def _bar_komparasi(df_metrik, kolom, judul):
    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("none")
    names  = df_metrik["Model"].tolist()
    values = df_metrik[kolom].tolist()
    colors = [WARNA_MODEL.get(m, "#888") for m in names]
    bars   = ax.bar(names, values, color=colors, width=0.45, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.003,
                f"{val:.4f}", ha="center", fontsize=11, fontweight="bold")
    ax.set_title(judul, fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Nilai")
    ymax = max(values)
    ax.set_ylim(ymax*0.85, min(ymax*1.12, 1.0))
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _confusion_matrix_plot(cm_data, model_name):
    cm  = np.array(cm_data)
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor("none")
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(LABEL_ORDER)))
    ax.set_yticks(range(len(LABEL_ORDER)))
    ax.set_xticklabels(LABEL_ORDER, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(LABEL_ORDER, fontsize=9)
    thresh = cm.max()/2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                    color="white" if cm[i,j] > thresh else "black",
                    fontsize=12, fontweight="bold")
    ax.set_title(f"Confusion Matrix\n{model_name}", fontsize=11, fontweight="bold")
    ax.set_ylabel("Aktual")
    ax.set_xlabel("Prediksi")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _grafik_kfold():
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("none")
    folds = range(1, 11)
    styles = [
        ("SVM",                 "o", "#ef4444"),
        ("Naive Bayes",         "s", "#10b981"),
        ("Logistic Regression", "^", "#3b82f6"),
    ]
    for nama, marker, color in styles:
        scores = [row[0] for row in KFOLD_SCORES[nama]["folds"]]
        ax.plot(folds, [s*100 for s in scores],
                marker=marker, color=color, label=nama, linewidth=2, markersize=7)

    ax.set_xlabel("Cross-Validation Fold", fontsize=11)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_title("Accuracy of Three Models – 10-Fold Cross Validation",
                 fontsize=12, fontweight="bold")
    ax.set_xticks(range(1, 11))

    # Legend utama
    handles, labels = ax.get_legend_handles_labels()
    # Tambahkan keterangan mean di legend
    mean_labels = []
    for nama, _, color in styles:
        mean_acc = KFOLD_SCORES[nama]["mean"][0] * 100
        std_acc  = KFOLD_SCORES[nama]["std"][0] * 100
        mean_labels.append(f"{nama}  (mean={mean_acc:.2f}%, ±{std_acc:.2f}%)")

    ax.legend(handles, mean_labels, fontsize=9, loc="lower right",
              framealpha=0.9, edgecolor="#e5e7eb")

    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_ylim(50, 100)
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _wordcloud_chart():
    kata_frekuensi = {
        "layan": 1618, "ramah": 879,  "dokter": 471, "awat": 466,
        "muntilan": 403, "bagus": 375, "pasien": 354, "tidak": 337,
        "tugas": 323,  "rs": 302,    "nya": 285,    "muas": 284,
        "sakit": 261,  "ruang": 249,  "terimakasih": 236, "rawat": 233,
        "cepat": 226,  "rumah": 203,  "rsud": 194,   "moga": 183,
        "daftar": 179, "jam": 175,    "aisyiyah": 172, "bersih": 161,
        "alhamdulillah": 160, "bantu": 154, "tunggu": 151, "igd": 150,
        "nyaman": 149, "periksa": 143, "lahir": 140, "kasih": 137,
        "anak": 120,   "terima": 118, "tangan": 116, "bangsal": 114,
        "baik": 112,   "sehat": 110,  "obat": 107,   "tingkat": 106,
        "kali": 104,   "inap": 104,   "bidan": 101,  "antri": 101,
        "ya": 98,      "bpjs": 97,    "pol": 96,     "mudah": 94,
        "fasilitas": 90, "masuk": 85, "banget": 80,  "kurang": 79,
        "sabar": 74,   "salin": 71,   "alam": 70,    "puas": 69,
        "orang": 68,   "belum": 68,   "jaga": 66,    "pakai": 62,
        "mohon": 62,   "sukses": 61,  "satpam": 61,  "hasil": 60,
        "jalan": 60,   "kalo": 60,    "parkir": 60,  "maju": 59,
        "tolong": 58,  "bayi": 57,    "kamar": 56,   "ambil": 56,
        "langsung": 53, "pulang": 52, "pagi": 51,    "bilang": 51,
        "sopan": 50,   "depan": 49,   "rsa": 49,     "keluarga": 49,
        "informasi": 49, "panggil": 48, "proses": 48, "jadwal": 48,
        "kontrol": 47, "operasi": 47, "nomor": 46,   "sedia": 45,
        "hati": 42,    "lengkap": 42, "sih": 42,     "istri": 42,
        "pas": 41,     "tempat": 41,  "kecewa": 41,  "rsia": 40,
        "tanggap": 40, "cekat": 40,   "bawa": 40,    "mbak": 40,
    }
    wc = WordCloud(
        width=1200, height=600,
        background_color="black",
        colormap="viridis",
        max_words=150,
        prefer_horizontal=0.7,
    ).generate_from_frequencies(kata_frekuensi)
    fig, ax = plt.subplots(figsize=(14, 7))
    fig.patch.set_facecolor("black")
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("Wordcloud - Semua Ulasan RS Muntilan",
                 fontsize=16, color="white", pad=15, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def show():
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("Analisis Klasifikasi")
    st.caption(
        "Dokumentasi lengkap alur penelitian: dari data mentah, preprocessing teks, labelling, "
        "hingga evaluasi model klasifikasi sentimen ulasan layanan kesehatan RS Muntilan."
    )

    tab_prepro, tab_label, tab_model = st.tabs([
        "Preprocessing", "Labelling", "Evaluasi Model"
    ])

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 1 — PREPROCESSING
    # ══════════════════════════════════════════════════════════════════════════
    with tab_prepro:

        col_a, col_arr, col_b = st.columns([3, 0.6, 3])
        with col_a:
            st.markdown(
                '<div class="flow-box">'
                '<div class="flow-title">Data Mentah</div>'
                '<div class="flow-num">2.198</div>'
                '<div class="flow-label">ulasan dari 3 sumber Google Maps<br>'
                '(RSIA + RSUD + Data Eksternal Muntilan)</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        with col_arr:
            st.markdown('<div class="flow-arrow">→</div>', unsafe_allow_html=True)
        with col_b:
            st.markdown(
                '<div class="flow-box" style="border-color:#bbf7d0;background:#f0fdf4">'
                '<div class="flow-title">Data Siap Model</div>'
                '<div class="flow-num" style="color:#16a34a">2.127</div>'
                '<div class="flow-label">setelah preprocessing 6 tahap,<br>'
                'labelling & validasi manual (duplikat bersih)</div>'
                '</div>',
                unsafe_allow_html=True,
            )

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        st.markdown("#### Preprocessing (6 Tahap)")
        st.caption(
            "Setiap tahap ditampilkan beserta contoh 2–3 baris data nyata "
            "sesuai output notebook."
        )

        # TAHAP 1
        st.markdown(
            '<div class="pipeline-step"><div class="pipeline-num">1</div>'
            '<div style="width:100%"><div class="pipeline-title">Case Folding</div>'
            '<div class="pipeline-desc">Mengubah seluruh teks menjadi huruf kecil '
            'agar tidak ada perbedaan antara kata kapital dan non-kapital.</div>'
            '</div></div>', unsafe_allow_html=True,
        )
        st.dataframe(pd.DataFrame({
            "ulasan (asli)": [
                "Alhamdulillah, pengalaman kami di rsia Muntilan, puas dgn pelayanan yg ada, tenaga kerja berpengalaman, responsif, Tetap semangat untuk seluruh karyawan dan kader muhammadiyah.... Pagi sore puter wirid mashaa Allah membuat hati tenang dan bahagia",
                "Pelayanannya bagus, perawat dan bidan di bangsal Firdaus ramah ramah, gercep, semoga fasilitasnya tambah lengkap.",
                "Pelayanannya sangat memuaskan, dokter dan perawatnya jg baik-baik, ramahh, tanggap dan sangat cekatan. Berdasarkan pengalaman saya dari masuk igd sampai dibangsal firdaus semua perawatnya sangatt baik, ramah, responsif dan ditangani oleh tenaga kerja yg profesional. Fasilitas sangat lengkap",
                "Terimakasih rs aisiyah muntilan,simbah saya dirawat ruang firdaus,para nakes sangat profesional, sabar dalam memberikan pelayanan, semoga kedepannya semakin lebih baik, sukses terus rs aisiyah 😍😍",
                "pada tgl 4 februari orangtua saya terapi difisioterapi rs ini pelayanan sangatlah buruk...sudah tau bpk saya sakit jaln sulit dikata2in sama perawat rs tersebut..sehingga membuat mls mengikuti terapi dirs tersebut...saya perhatikan menegement kurang ketat menyeleksi pegawainya,haturnuwun",
            ],
            "tahap_casefolding": [
                "alhamdulillah, pengalaman kami di rsia muntilan, puas dgn pelayanan yg ada, tenaga kerja berpengalaman, responsif, tetap semangat untuk seluruh karyawan dan kader muhammadiyah.... pagi sore puter wirid mashaa allah membuat hati tenang dan bahagia",
                "pelayanannya bagus, perawat dan bidan di bangsal firdaus ramah ramah, gercep, semoga fasilitasnya tambah lengkap.",
                "pelayanannya sangat memuaskan, dokter dan perawatnya jg baik-baik, ramahh, tanggap dan sangat cekatan. berdasarkan pengalaman saya dari masuk igd sampai dibangsal firdaus semua perawatnya sangatt baik, ramah, responsif dan ditangani oleh tenaga kerja yg profesional. fasilitas sangat lengkap",
                "terimakasih rs aisiyah muntilan,simbah saya dirawat ruang firdaus,para nakes sangat profesional, sabar dalam memberikan pelayanan, semoga kedepannya semakin lebih baik, sukses terus rs aisiyah 😍😍",
                "pada tgl 4 februari orangtua saya terapi difisioterapi rs ini pelayanan sangatlah buruk...sudah tau bpk saya sakit jaln sulit dikata2in sama perawat rs tersebut..sehingga membuat mls mengikuti terapi dirs tersebut...saya perhatikan menegement kurang ketat menyeleksi pegawainya,haturnuwun",
            ],
        }), use_container_width=True, hide_index=True)

        # TAHAP 2
        st.markdown(
            '<div class="pipeline-step"><div class="pipeline-num">2</div>'
            '<div style="width:100%"><div class="pipeline-title">Data Cleaning</div>'
            '<div class="pipeline-desc">Menghapus URL, mention (@), hashtag (#), '
            'angka, tanda baca, simbol, dan spasi berlebih yang tidak bermakna.</div>'
            '</div></div>', unsafe_allow_html=True,
        )
        st.dataframe(pd.DataFrame({
            "tahap_casefolding": [
                "alhamdulillah, pengalaman kami di rsia muntilan, puas dgn pelayanan yg ada, tenaga kerja berpengalaman, responsif, tetap semangat untuk seluruh karyawan dan kader muhammadiyah.... pagi sore puter wirid mashaa allah membuat hati tenang dan bahagia",
                "pelayanannya bagus, perawat dan bidan di bangsal firdaus ramah ramah, gercep, semoga fasilitasnya tambah lengkap.",
                "pelayanannya sangat memuaskan, dokter dan perawatnya jg baik-baik, ramahh, tanggap dan sangat cekatan. berdasarkan pengalaman saya dari masuk igd sampai dibangsal firdaus semua perawatnya sangatt baik, ramah, responsif dan ditangani oleh tenaga kerja yg profesional. fasilitas sangat lengkap",
                "terimakasih rs aisiyah muntilan,simbah saya dirawat ruang firdaus,para nakes sangat profesional, sabar dalam memberikan pelayanan, semoga kedepannya semakin lebih baik, sukses terus rs aisiyah 😍😍",
                "pada tgl 4 februari orangtua saya terapi difisioterapi rs ini pelayanan sangatlah buruk...sudah tau bpk saya sakit jaln sulit dikata2in sama perawat rs tersebut..sehingga membuat mls mengikuti terapi dirs tersebut...saya perhatikan menegement kurang ketat menyeleksi pegawainya,haturnuwun",
            ],
            "tahap_cleaning": [
                "alhamdulillah pengalaman kami di rsia muntilan puas dgn pelayanan yg ada tenaga kerja berpengalaman responsif tetap semangat untuk seluruh karyawan dan kader muhammadiyah pagi sore puter wirid mashaa allah membuat hati tenang dan bahagia",
                "pelayanannya bagus perawat dan bidan di bangsal firdaus ramah ramah gercep semoga fasilitasnya tambah lengkap",
                "pelayanannya sangat memuaskan dokter dan perawatnya jg baik baik ramahh tanggap dan sangat cekatan berdasarkan pengalaman saya dari masuk igd sampai dibangsal firdaus semua perawatnya sangatt baik ramah responsif dan ditangani oleh tenaga kerja yg profesional fasilitas sangat lengkap",
                "terimakasih rs aisiyah muntilan simbah saya dirawat ruang firdaus para nakes sangat profesional sabar dalam memberikan pelayanan semoga kedepannya semakin lebih baik sukses terus rs aisiyah",
                "pada tgl februari orangtua saya terapi difisioterapi rs ini pelayanan sangatlah buruk sudah tau bpk saya sakit jaln sulit dikatain sama perawat rs tersebut sehingga membuat mls mengikuti terapi dirs tersebut saya perhatikan menegement kurang ketat menyeleksi pegawainya haturnuwun",
            ],
        }), use_container_width=True, hide_index=True)

        # TAHAP 3
        st.markdown(
            '<div class="pipeline-step"><div class="pipeline-num">3</div>'
            '<div style="width:100%"><div class="pipeline-title">Tokenizing</div>'
            '<div class="pipeline-desc">Memecah kalimat menjadi daftar token/kata '
            'menggunakan NLTK <code>word_tokenize</code>.</div>'
            '</div></div>', unsafe_allow_html=True,
        )
        st.dataframe(pd.DataFrame({
            "tahap_cleaning": [
                "alhamdulillah pengalaman kami di rsia muntilan puas dgn pelayanan yg ada tenaga kerja berpengalaman responsif tetap semangat untuk seluruh karyawan dan kader muhammadiyah pagi sore puter wirid mashaa allah membuat hati tenang dan bahagia",
                "pelayanannya bagus perawat dan bidan di bangsal firdaus ramah ramah gercep semoga fasilitasnya tambah lengkap",
                "pelayanannya sangat memuaskan dokter dan perawatnya jg baik baik ramahh tanggap dan sangat cekatan berdasarkan pengalaman saya dari masuk igd sampai dibangsal firdaus semua perawatnya sangatt baik ramah responsif dan ditangani oleh tenaga kerja yg profesional fasilitas sangat lengkap",
                "terimakasih rs aisiyah muntilan simbah saya dirawat ruang firdaus para nakes sangat profesional sabar dalam memberikan pelayanan semoga kedepannya semakin lebih baik sukses terus rs aisiyah",
                "pada tgl februari orangtua saya terapi difisioterapi rs ini pelayanan sangatlah buruk sudah tau bpk saya sakit jaln sulit dikatain sama perawat rs tersebut sehingga membuat mls mengikuti terapi dirs tersebut saya perhatikan menegement kurang ketat menyeleksi pegawainya haturnuwun",
            ],
            "tahap_tokenizing": [
                "['alhamdulillah', 'pengalaman', 'kami', 'di', 'rsia', 'muntilan', 'puas', 'dgn', 'pelayanan', 'yg', 'ada', 'tenaga', 'kerja', 'berpengalaman', 'responsif', 'tetap', 'semangat', 'untuk', 'seluruh', 'karyawan', 'dan', 'kader', 'muhammadiyah', 'pagi', 'sore', 'puter', 'wirid', 'mashaa', 'allah', 'membuat', 'hati', 'tenang', 'dan', 'bahagia']",
                "['pelayanannya', 'bagus', 'perawat', 'dan', 'bidan', 'di', 'bangsal', 'firdaus', 'ramah', 'ramah', 'gercep', 'semoga', 'fasilitasnya', 'tambah', 'lengkap']",
                "['pelayanannya', 'sangat', 'memuaskan', 'dokter', 'dan', 'perawatnya', 'jg', 'baik', 'baik', 'ramahh', 'tanggap', 'dan', 'sangat', 'cekatan', 'berdasarkan', 'pengalaman', 'saya', 'dari', 'masuk', 'igd', 'sampai', 'dibangsal', 'firdaus', 'semua', 'perawatnya', 'sangatt', 'baik', 'ramah', 'responsif', 'dan', 'ditangani', 'oleh', 'tenaga', 'kerja', 'yg', 'profesional', 'fasilitas', 'sangat', 'lengkap']",
                "['terimakasih', 'rs', 'aisiyah', 'muntilan', 'simbah', 'saya', 'dirawat', 'ruang', 'firdaus', 'para', 'nakes', 'sangat', 'profesional', 'sabar', 'dalam', 'memberikan', 'pelayanan', 'semoga', 'kedepannya', 'semakin', 'lebih', 'baik', 'sukses', 'terus', 'rs', 'aisiyah']",
                "['pada', 'tgl', 'februari', 'orangtua', 'saya', 'terapi', 'difisioterapi', 'rs', 'ini', 'pelayanan', 'sangatlah', 'buruk', 'sudah', 'tau', 'bpk', 'saya', 'sakit', 'jaln', 'sulit', 'dikatain', 'sama', 'perawat', 'rs', 'tersebut', 'sehingga', 'membuat', 'mls', 'mengikuti', 'terapi', 'dirs', 'tersebut', 'saya', 'perhatikan', 'menegement', 'kurang', 'ketat', 'menyeleksi', 'pegawainya', 'haturnuwun']",
            ],
        }), use_container_width=True, hide_index=True)

        # TAHAP 4
        st.markdown(
            '<div class="pipeline-step"><div class="pipeline-num">4</div>'
            '<div style="width:100%"><div class="pipeline-title">Normalisasi Slang</div>'
            '<div class="pipeline-desc">Mengganti kata tidak baku/alay menggunakan kamus '
            '<em>colloquial-indonesian-lexicon</em>. '
            'Contoh: <code>banget → sangat</code>, <code>gak → tidak</code>.</div>'
            '</div></div>', unsafe_allow_html=True,
        )
        st.dataframe(pd.DataFrame({
            "tahap_tokenizing": [
                "['alhamdulillah', 'pengalaman', 'kami', 'di', 'rsia', 'muntilan', 'puas', 'dgn', 'pelayanan', 'yg', 'ada', 'tenaga', 'kerja', 'berpengalaman', 'responsif', 'tetap', 'semangat', 'untuk', 'seluruh', 'karyawan', 'dan', 'kader', 'muhammadiyah', 'pagi', 'sore', 'puter', 'wirid', 'mashaa', 'allah', 'membuat', 'hati', 'tenang', 'dan', 'bahagia']",
                "['pelayanannya', 'bagus', 'perawat', 'dan', 'bidan', 'di', 'bangsal', 'firdaus', 'ramah', 'ramah', 'gercep', 'semoga', 'fasilitasnya', 'tambah', 'lengkap']",
                "['pelayanannya', 'sangat', 'memuaskan', 'dokter', 'dan', 'perawatnya', 'jg', 'baik', 'baik', 'ramahh', 'tanggap', 'dan', 'sangat', 'cekatan', 'berdasarkan', 'pengalaman', 'saya', 'dari', 'masuk', 'igd', 'sampai', 'dibangsal', 'firdaus', 'semua', 'perawatnya', 'sangatt', 'baik', 'ramah', 'responsif', 'dan', 'ditangani', 'oleh', 'tenaga', 'kerja', 'yg', 'profesional', 'fasilitas', 'sangat', 'lengkap']",
                "['terimakasih', 'rs', 'aisiyah', 'muntilan', 'simbah', 'saya', 'dirawat', 'ruang', 'firdaus', 'para', 'nakes', 'sangat', 'profesional', 'sabar', 'dalam', 'memberikan', 'pelayanan', 'semoga', 'kedepannya', 'semakin', 'lebih', 'baik', 'sukses', 'terus', 'rs', 'aisiyah']",
                "['pada', 'tgl', 'februari', 'orangtua', 'saya', 'terapi', 'difisioterapi', 'rs', 'ini', 'pelayanan', 'sangatlah', 'buruk', 'sudah', 'tau', 'bpk', 'saya', 'sakit', 'jaln', 'sulit', 'dikatain', 'sama', 'perawat', 'rs', 'tersebut', 'sehingga', 'membuat', 'mls', 'mengikuti', 'terapi', 'dirs', 'tersebut', 'saya', 'perhatikan', 'menegement', 'kurang', 'ketat', 'menyeleksi', 'pegawainya', 'haturnuwun']",
            ],
            "tahap_normalisasi": [
                "['alhamdulillah', 'pengalaman', 'kami', 'di', 'rsia', 'muntilan', 'puas', 'dengan', 'pelayanan', 'yang', 'ada', 'tenaga', 'kerja', 'berpengalaman', 'responsif', 'tetap', 'semangat', 'untuk', 'seluruh', 'karyawan', 'dan', 'kader', 'muhammadiyah', 'pagi', 'sore', 'puter', 'wirid', 'mashaa', 'allah', 'membuat', 'hati', 'tenang', 'dan', 'bahagia']",
                "['pelayanannya', 'bagus', 'perawat', 'dan', 'bidan', 'di', 'bangsal', 'firdaus', 'ramah', 'ramah', 'gerak cepat', 'semoga', 'fasilitasnya', 'tambah', 'lengkap']",
                "['pelayanannya', 'sangat', 'memuaskan', 'dokter', 'dan', 'perawatnya', 'juga', 'baik', 'baik', 'ramah', 'tanggap', 'dan', 'sangat', 'cekatan', 'berdasarkan', 'pengalaman', 'saya', 'dari', 'masuk', 'igd', 'sampai', 'dibangsal', 'firdaus', 'semua', 'perawatnya', 'sangat', 'baik', 'ramah', 'responsif', 'dan', 'ditangani', 'oleh', 'tenaga', 'kerja', 'yang', 'profesional', 'fasilitas', 'sangat', 'lengkap']",
                "['terima kasih', 'rs', 'aisiyah', 'muntilan', 'simbah', 'saya', 'dirawat', 'ruang', 'firdaus', 'para', 'nakes', 'sangat', 'profesional', 'sabar', 'dalam', 'memberikan', 'pelayanan', 'semoga', 'kedepannya', 'semakin', 'lebih', 'baik', 'sukses', 'terus', 'rs', 'aisiyah']",
                "['pada', 'tanggal', 'februari', 'orangtua', 'saya', 'terapi', 'fisioterapi', 'rs', 'ini', 'pelayanan', 'sangatlah', 'buruk', 'sudah', 'tahu', 'bapak', 'saya', 'sakit', 'jalan', 'sulit', 'dikatain', 'sama', 'perawat', 'rs', 'tersebut', 'sehingga', 'membuat', 'malas', 'mengikuti', 'terapi', 'rs', 'tersebut', 'saya', 'perhatikan', 'manajemen', 'kurang', 'ketat', 'menyeleksi', 'pegawainya', 'haturnuwun']",
            ],
        }), use_container_width=True, hide_index=True)

        # TAHAP 5
        st.markdown(
            '<div class="pipeline-step"><div class="pipeline-num">5</div>'
            '<div style="width:100%"><div class="pipeline-title">Stopword Removal</div>'
            '<div class="pipeline-desc">Menghapus kata umum yang tidak bermakna. '
            'Kata negasi (<code>tidak, bukan, kurang, belum, tanpa</code>) '
            '<strong>tetap dipertahankan</strong> karena penting untuk kelas kurang baik.</div>'
            '</div></div>', unsafe_allow_html=True,
        )
        st.dataframe(pd.DataFrame({
            "tahap_normalisasi": [
                "['alhamdulillah', 'pengalaman', 'kami', 'di', 'rsia', 'muntilan', 'puas', 'dengan', 'pelayanan', 'yang', 'ada', 'tenaga', 'kerja', 'berpengalaman', 'responsif', 'tetap', 'semangat', 'untuk', 'seluruh', 'karyawan', 'dan', 'kader', 'muhammadiyah', 'pagi', 'sore', 'puter', 'wirid', 'mashaa', 'allah', 'membuat', 'hati', 'tenang', 'dan', 'bahagia']",
                "['pelayanannya', 'bagus', 'perawat', 'dan', 'bidan', 'di', 'bangsal', 'firdaus', 'ramah', 'ramah', 'gerak cepat', 'semoga', 'fasilitasnya', 'tambah', 'lengkap']",
                "['pelayanannya', 'sangat', 'memuaskan', 'dokter', 'dan', 'perawatnya', 'juga', 'baik', 'baik', 'ramah', 'tanggap', 'dan', 'sangat', 'cekatan', 'berdasarkan', 'pengalaman', 'saya', 'dari', 'masuk', 'igd', 'sampai', 'dibangsal', 'firdaus', 'semua', 'perawatnya', 'sangat', 'baik', 'ramah', 'responsif', 'dan', 'ditangani', 'oleh', 'tenaga', 'kerja', 'yang', 'profesional', 'fasilitas', 'sangat', 'lengkap']",
                "['terima kasih', 'rs', 'aisiyah', 'muntilan', 'simbah', 'saya', 'dirawat', 'ruang', 'firdaus', 'para', 'nakes', 'sangat', 'profesional', 'sabar', 'dalam', 'memberikan', 'pelayanan', 'semoga', 'kedepannya', 'semakin', 'lebih', 'baik', 'sukses', 'terus', 'rs', 'aisiyah']",
                "['pada', 'tanggal', 'februari', 'orangtua', 'saya', 'terapi', 'fisioterapi', 'rs', 'ini', 'pelayanan', 'sangatlah', 'buruk', 'sudah', 'tahu', 'bapak', 'saya', 'sakit', 'jalan', 'sulit', 'dikatain', 'sama', 'perawat', 'rs', 'tersebut', 'sehingga', 'membuat', 'malas', 'mengikuti', 'terapi', 'rs', 'tersebut', 'saya', 'perhatikan', 'manajemen', 'kurang', 'ketat', 'menyeleksi', 'pegawainya', 'haturnuwun']",
            ],
            "tahap_stopword": [
                "['alhamdulillah', 'pelayanannya', 'bagus', 'dokter', 'perawatnya', 'ramah']",
                "['pelayanannya', 'bagus', 'perawat', 'bidan', 'bangsal', 'firdaus', 'ramah', 'ramah', 'gerak cepat', 'fasilitasnya', 'tambah', 'lengkap']",
                "['pelayanannya', 'memuaskan', 'dokter', 'perawatnya', 'baik', 'baik', 'ramah', 'tanggap', 'cekatan', 'pengalaman', 'masuk', 'igd', 'dibangsal', 'firdaus', 'perawatnya', 'baik', 'ramah', 'responsif', 'ditangani', 'tenaga', 'kerja', 'profesional', 'fasilitas', 'lengkap']",
                "['terima kasih', 'rs', 'aisiyah', 'muntilan', 'simbah', 'dirawat', 'ruang', 'firdaus', 'nakes', 'profesional', 'sabar', 'pelayanan', 'kedepannya', 'baik', 'sukses', 'rs', 'aisiyah']",
                "['tanggal', 'februari', 'orangtua', 'terapi', 'fisioterapi', 'rs', 'pelayanan', 'buruk', 'bapak', 'sakit', 'jalan', 'sulit', 'dikatain', 'perawat', 'rs', 'malas', 'terapi', 'manajemen', 'kurang', 'ketat', 'menyeleksi', 'pegawainya', 'haturnuwun']",
            ],
        }), use_container_width=True, hide_index=True)

        # TAHAP 6
        st.markdown(
            '<div class="pipeline-step"><div class="pipeline-num">6</div>'
            '<div style="width:100%"><div class="pipeline-title">Stemming</div>'
            '<div class="pipeline-desc">Mengubah kata berimbuhan menjadi kata dasar '
            'menggunakan <strong>Sastrawi</strong>. Hasil disimpan di kolom <code>ulasan_bersih</code>. '
            'Contoh: <code>pelayanannya → layan</code>, <code>perawatnya → awat</code>.</div>'
            '</div></div>', unsafe_allow_html=True,
        )
        st.dataframe(pd.DataFrame({
            "tahap_stopword": [
                "['alhamdulillah', 'pelayanannya', 'bagus', 'dokter', 'perawatnya', 'ramah']",
                "['pelayanannya', 'bagus', 'perawat', 'bidan', 'bangsal', 'firdaus', 'ramah', 'ramah', 'gerak cepat', 'fasilitasnya', 'tambah', 'lengkap']",
                "['pelayanannya', 'memuaskan', 'dokter', 'perawatnya', 'baik', 'baik', 'ramah', 'tanggap', 'cekatan', 'pengalaman', 'masuk', 'igd', 'dibangsal', 'firdaus', 'perawatnya', 'baik', 'ramah', 'responsif', 'ditangani', 'tenaga', 'kerja', 'profesional', 'fasilitas', 'lengkap']",
                "['terima kasih', 'rs', 'aisiyah', 'muntilan', 'simbah', 'dirawat', 'ruang', 'firdaus', 'nakes', 'profesional', 'sabar', 'pelayanan', 'kedepannya', 'baik', 'sukses', 'rs', 'aisiyah']",
                "['tanggal', 'februari', 'orangtua', 'terapi', 'fisioterapi', 'rs', 'pelayanan', 'buruk', 'bapak', 'sakit', 'jalan', 'sulit', 'dikatain', 'perawat', 'rs', 'malas', 'terapi', 'manajemen', 'kurang', 'ketat', 'menyeleksi', 'pegawainya', 'haturnuwun']",
            ],
            "ulasan_bersih (hasil stemming)": [
                "alhamdulillah alam rsia muntilan puas layan tenaga kerja alam responsif semangat karyawan kader muhammadiyah pagi sore puter wirid mashaa allah hati tenang bahagia",
                "layan bagus awat bidan bangsal firdaus ramah ramah gerak cepat fasilitas tambah lengkap",
                "layan puas dokter awat baik baik ramah tanggap cekat alam masuk igd bangsal firdaus awat baik ramah responsif tangan tenaga kerja profesional fasilitas lengkap",
                "terima kasih rs aisiyah muntilan simbah rawat ruang firdaus nakes profesional sabar layan depan baik sukses rs aisiyah",
                "tanggal februari orang tua terapi fisioterapi rs layan buruk bapak sakit jalan sulit kata awat rs malas terapi manajemen kurang ketat seleksi pegawai haturnuwun",
            ],
        }), use_container_width=True, hide_index=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
        st.markdown("#### Ringkasan Hasil Preprocessing")
        c1, c2, c3 = st.columns(3)
        c1.metric("Data Masuk (Raw)", "2.198", help="Total ulasan dari 3 file CSV")
        c2.metric("Data Siap Model", "2.127", delta="-71", delta_color="off",
                  help="Setelah hapus duplikat & baris kosong")
        c3.metric("Kolom Hasil", "ulasan_bersih", help="Teks siap masuk TF-IDF dan model")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 2 — LABELLING
    # ══════════════════════════════════════════════════════════════════════════
    with tab_label:

        st.markdown('<span class="step-badge">Tahap 1</span>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Labelling Otomatis Berdasarkan Rating</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Label diberikan secara otomatis berdasarkan nilai rating Google Maps.</div>', unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)
        for col, (lbl, color, rating_range) in zip(
            [col1, col2, col3],
            [("Baik", "#16a34a", "Rating ≥ 4"),
             ("Netral", "#2563eb", "Rating = 3"),
             ("Kurang Baik", "#dc2626", "Rating ≤ 2")]
        ):
            col.markdown(
                f'<div style="background:{color};border-radius:10px;padding:14px;text-align:center;color:white">'
                f'<div style="font-size:1rem;font-weight:700">{lbl}</div>'
                f'<div style="font-size:0.78rem;opacity:0.9;margin-top:4px">{rating_range}</div>'
                f'</div>', unsafe_allow_html=True
            )

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        st.markdown('<span class="step-badge">Tahap 2</span>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Validasi Manual</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-sub">Setiap label dibaca dan dicek kesesuaiannya dengan isi ulasan. '
            'Label yang tidak sesuai dikoreksi secara manual, kemudian data di-upload ulang ke notebook.</div>',
            unsafe_allow_html=True
        )

        total = TOTAL_DATA_VALIDASI
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Data",  f"{total:,}")
        c2.metric("Baik",        f"{DIST_LABEL_VALIDASI['baik']:,}",        f"{DIST_LABEL_VALIDASI['baik']/total*100:.1f}%")
        c3.metric("Netral",      f"{DIST_LABEL_VALIDASI['netral']:,}",      f"{DIST_LABEL_VALIDASI['netral']/total*100:.1f}%")
        c4.metric("Kurang Baik", f"{DIST_LABEL_VALIDASI['kurang baik']:,}", f"{DIST_LABEL_VALIDASI['kurang baik']/total*100:.1f}%")

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        st.markdown("#### Visualisasi Distribusi Label")
        fig, ax = plt.subplots(figsize=(8, 5))
        fig.patch.set_facecolor("none")
        order  = ["baik", "netral", "kurang baik"]
        counts = [DIST_LABEL_FINAL[l] for l in order]
        colors = ["#1a3a6b", "#1a8a8a", "#5a9a5a"]
        bars = ax.bar(order, counts, color=colors, width=0.5, edgecolor="white")
        for bar, val in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 15,
                    str(val), ha="center", va="bottom", fontsize=12,
                    fontweight="bold", color="#333333")
        ax.set_ylabel("Jumlah Review", fontsize=12)
        ax.set_title("Distribusi Klasifikasi Ulasan Rumah Sakit", fontsize=14, fontweight="bold", pad=15)
        ax.set_ylim(0, max(counts) + 150)
        ax.spines[["top","right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
        st.markdown("#### Wordcloud — Semua Ulasan RS Muntilan")
        st.caption("Kata-kata yang paling sering muncul di seluruh ulasan setelah preprocessing.")
        _wordcloud_chart()

        # ── TOP N KATA ─────────────────────────────────────────────────────
        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
        st.markdown("#### Bar Chart Frekuensi Kata")
        st.caption("Ranking kata berdasarkan jumlah kemunculan pada seluruh ulasan (ulasan_bersih).")

        col_opt1, col_opt2 = st.columns(2)
        with col_opt1:
            top_n = st.slider("Tampilkan top N kata:", min_value=10, max_value=20, value=20, step=5)

        kata_list  = list(KATA_FREKUENSI.keys())[:top_n]
        freq_list  = list(KATA_FREKUENSI.values())[:top_n]

        fig, ax = plt.subplots(figsize=(8, top_n * 0.4 + 1))
        fig.patch.set_facecolor("none")
        ax.barh(kata_list[::-1], freq_list[::-1], color="#6366f1", edgecolor="white")
        ax.set_title(f"Top {top_n} Kata — Semua Ulasan", fontweight="bold", fontsize=13)
        ax.set_xlabel("Frekuensi")
        ax.grid(axis="x", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        # Tabel frekuensi
        with st.expander("Lihat tabel frekuensi kata"):
            df_freq = pd.DataFrame({
                "Rank": range(1, top_n + 1),
                "Kata": kata_list,
                "Frekuensi": freq_list,
            })
            df_freq.index = df_freq.index + 1
            st.dataframe(df_freq, use_container_width=True, hide_index=True)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 3 — EVALUASI MODEL
    # ══════════════════════════════════════════════════════════════════════════
    with tab_model:
        st.markdown(
            '<div class="info-box">Evaluasi tiga model klasifikasi: SVM, Naive Bayes, dan Logistic Regression. '
            'Dilakukan dengan 10-Fold Cross Validation pada data training dan evaluasi final pada test set (20%).</div>',
            unsafe_allow_html=True
        )

        st.markdown("#### Dataset & Split")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Data",       f"{INFO_DATASET['total']:,}")
        c2.metric("Data Train (80%)", f"{INFO_DATASET['total_train']:,}")
        c3.metric("Data Test (20%)",  f"{INFO_DATASET['total_test']:,}")
        c4.metric("Jumlah Kelas",     "3")

        # ── K-FOLD ────────────────────────────────────────────────────────────
        st.markdown("##### 10-Fold Stratified Cross Validation")
        st.caption("Dilakukan pada data training dengan SMOTE oversampling per fold.")
        st.divider()

        best_kfold = max(KFOLD_SCORES, key=lambda k: KFOLD_SCORES[k]["mean"][0])
        c1, c2, c3 = st.columns(3)
        for col, nama in zip([c1, c2, c3], ["SVM", "Naive Bayes", "Logistic Regression"]):
            mean_acc = KFOLD_SCORES[nama]["mean"][0] * 100
            std_acc  = KFOLD_SCORES[nama]["std"][0] * 100
            col.metric(
                f"{'⭐ ' if nama == best_kfold else ''}{nama}",
                f"{mean_acc:.2f}%",
                f"±{std_acc:.2f}%"
            )

        st.divider()
        _grafik_kfold()

        st.divider()
        for nama in ["SVM", "Naive Bayes", "Logistic Regression"]:
            with st.expander(f"{nama}"):
                rows = []
                for i, fold_vals in enumerate(KFOLD_SCORES[nama]["folds"]):
                    rows.append({
                        "Fold":      f"Fold {i+1}",
                        "Accuracy":  f"{fold_vals[0]:.4f}",
                        "Precision": f"{fold_vals[1]:.4f}",
                        "Recall":    f"{fold_vals[2]:.4f}",
                        "F1-Score":  f"{fold_vals[3]:.4f}",
                    })
                mean_v = KFOLD_SCORES[nama]["mean"]
                std_v  = KFOLD_SCORES[nama]["std"]
                rows.append({
                    "Fold":      "Mean",
                    "Accuracy":  f"{mean_v[0]:.4f}",
                    "Precision": f"{mean_v[1]:.4f}",
                    "Recall":    f"{mean_v[2]:.4f}",
                    "F1-Score":  f"{mean_v[3]:.4f}",
                })
                rows.append({
                    "Fold":      "Std Dev",
                    "Accuracy":  f"±{std_v[0]:.4f}",
                    "Precision": "-",
                    "Recall":    "-",
                    "F1-Score":  "-",
                })
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        # ── TEST SET & CONFUSION MATRIX — dinonaktifkan ──────────────────────
        # (uncomment sub2/sub3 jika ingin ditampilkan kembali)

        # ── CONFUSION MATRIX CV ───────────────────────────────────────────────
        # with sub4:
        #     st.markdown("##### Confusion Matrix — Cross Validation (Data Train, 1.747 data)")
        #     st.caption(
        #         "Dihasilkan dari `cross_val_predict` pada data training (1.747). "
        #         "Menggambarkan performa model saat cross validation, bukan test set final."
        #     )
        #     st.divider()

        #     c1, c2, c3 = st.columns(3)
        #     for col, nama in zip([c1, c2, c3], ["SVM", "Naive Bayes", "Logistic Regression"]):
        #         col.metric(
        #             nama,
        #             f"{HASIL_CV[nama]['accuracy']:.0%}",
        #             help="Accuracy dari classification report CV"
        #         )

        #     st.divider()

        #     cols = st.columns(3)
        #     for col, (nama, data) in zip(cols, HASIL_CV.items()):
        #         with col:
        #             _confusion_matrix_plot(data["confusion_matrix"], f"{nama}\n(CV)")

        #     st.divider()

        #     st.markdown("##### Classification Report CV per Model")
        #     st.caption("Support = jumlah data training per kelas (total 1.747).")
        #     for nama, data in HASIL_CV.items():
        #         with st.expander(f"{nama} — Accuracy CV: {data['accuracy']:.2%}"):
        #             rows_r = []
        #             for kls in LABEL_ORDER:
        #                 d = data["per_kelas"][kls]
        #                 rows_r.append({
        #                     "Kelas":     kls,
        #                     "Precision": d["precision"],
        #                     "Recall":    d["recall"],
        #                     "F1":        d["f1"],
        #                     "Support":   d["support"],
        #                 })
        #             rows_r.append({
        #                 "Kelas":     "macro avg",
        #                 "Precision": data["macro_avg"]["precision"],
        #                 "Recall":    data["macro_avg"]["recall"],
        #                 "F1":        data["macro_avg"]["f1"],
        #                 "Support":   1747,
        #             })
        #             rows_r.append({
        #                 "Kelas":     "weighted avg",
        #                 "Precision": data["weighted_avg"]["precision"],
        #                 "Recall":    data["weighted_avg"]["recall"],
        #                 "F1":        data["weighted_avg"]["f1"],
        #                 "Support":   1747,
        #             })
        #             st.dataframe(pd.DataFrame(rows_r), use_container_width=True, hide_index=True)

        #     st.divider()

        #     st.markdown("##### Ringkasan Perbandingan Hasil CV")
        #     rows_sum = []
        #     for nama, data in HASIL_CV.items():
        #         rows_sum.append({
        #             "Model":           nama,
        #             "Accuracy":        data["accuracy"],
        #             "Macro Precision": data["macro_avg"]["precision"],
        #             "Macro Recall":    data["macro_avg"]["recall"],
        #             "Macro F1":        data["macro_avg"]["f1"],
        #             "Weighted F1":     data["weighted_avg"]["f1"],
        #         })
        #     df_cv = pd.DataFrame(rows_sum)
        #     metrik_cols_cv = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Weighted F1"]
        #     best_cv = df_cv.loc[df_cv["Macro F1"].idxmax(), "Model"]

        #     def hl_cv(row):
        #         return ["background:#dcfce7;font-weight:bold"] * len(row) if row["Model"] == best_cv else [""] * len(row)

        #     st.dataframe(
        #         df_cv.style.apply(hl_cv, axis=1).format({c: "{:.4f}" for c in metrik_cols_cv}),
        #         use_container_width=True, hide_index=True
        #     )

        #     st.markdown(
        #         "**Cara membaca:** Diagonal utama = prediksi benar. "
        #         "Nilai di luar diagonal = prediksi salah (misklasifikasi). "
        #         "Support pada tabel CV menggunakan jumlah data training (1.747)."
        #     )