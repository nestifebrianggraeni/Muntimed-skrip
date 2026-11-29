"""
pages/beranda.py
────────────────
Halaman landing page yang menjelaskan sistem secara global.
"""

import streamlit as st


def show():

    st.markdown("""
    <style>
    .beranda-wrap, .beranda-wrap p, .beranda-wrap h1, .beranda-wrap h2,
    .beranda-wrap h3, .beranda-wrap h4, .beranda-wrap span, .beranda-wrap div,
    .hero-box, .hero-box *, .hero-badge,
    .stat-row, .stat-card, .stat-card *,
    .senti-card, .senti-card *,
    .sec-title,
    .model-card, .model-card *,
    .info-box, .info-box * {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }

        .hero-box {
            background: linear-gradient(135deg, #0f2942 0%, #1d6fa4 60%, #2596d4 100%);
            border-radius: 18px;
            padding: 44px 40px 38px 40px;
            color: white;
            margin-bottom: 10px;
            position: relative;
            overflow: hidden;
        }
        .hero-box::before {
            content: "🏥";
            position: absolute;
            font-size: 160px;
            right: 30px;
            top: -10px;
            opacity: 0.25;
        }
        .hero-box h1 {
            font-size: 2rem;
            font-weight: 800;
            margin: 0 0 8px 0;
            line-height: 1.25;
            color: white;
        }
        .hero-box p {
            font-size: 1rem;
            opacity: 0.88;
            margin: 0;
            line-height: 1.6;
        }
        .hero-badge {
            display: inline-block;
            background: rgba(255,255,255,0.18);
            border: 1px solid rgba(255,255,255,0.3);
            border-radius: 30px;
            padding: 4px 14px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.5px;
            margin-bottom: 16px;
        }

        .stat-row { display: flex; gap: 14px; margin: 18px 0; }
        .stat-card {
            flex: 1;
            border-radius: 14px;
            padding: 20px 18px;
            text-align: center;
            border: 1.5px solid #e8edf2;
            background: #f8fafc;
        }
        .stat-card .stat-num {
            font-size: 1.9rem;
            font-weight: 800;
            line-height: 1;
            margin-bottom: 4px;
        }
        .stat-card .stat-label {
            font-size: 0.78rem;
            color: #64748b;
            font-weight: 500;
        }
        .stat-baik   { border-color: #22c55e33; background: #f0fdf4; }
        .stat-baik   .stat-num { color: #16a34a; }
        .stat-netral { border-color: #3b82f633; background: #eff6ff; }
        .stat-netral .stat-num { color: #2563eb; }
        .stat-kurang { border-color: #ef444433; background: #fff1f2; }
        .stat-kurang .stat-num { color: #dc2626; }

        .senti-card {
            border-radius: 14px;
            padding: 20px;
            height: 100%;
            border-left: 5px solid;
        }
        .senti-card h4 { font-size: 1rem; font-weight: 700; margin: 0 0 6px 0; }
        .senti-card p  { font-size: 0.84rem; margin: 0; color: #374151; line-height: 1.5; }
        .senti-baik   { border-color: #22c55e; background: #f0fdf4; }
        .senti-netral { border-color: #3b82f6; background: #eff6ff; }
        .senti-kurang { border-color: #ef4444; background: #fff1f2; }

        .sec-title {
            font-size: 1.1rem;
            font-weight: 700;
            color: #0f2942;
            margin: 4px 0 14px 0;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .model-card {
            border-radius: 12px;
            padding: 18px 16px;
            background: #f8fafc;
            border: 1.5px solid #e2e8f0;
            text-align: center;
            height: 100%;
        }
        .model-card .model-icon { font-size: 1.6rem; margin-bottom: 6px; }
        .model-card h5 { font-size: 0.88rem; font-weight: 700; color: #1e293b; margin: 0 0 4px 0; }
        .model-card p  { font-size: 0.78rem; color: #64748b; margin: 0; line-height: 1.4; }
        .model-badge {
            display: inline-block;
            margin-top: 8px;
            background: #fef9c3;
            border: 1px solid #fde047;
            border-radius: 20px;
            padding: 2px 10px;
            font-size: 0.7rem;
            font-weight: 600;
            color: #854d0e;
        }

        .info-box {
            background: #f0f9ff;
            border: 1.5px solid #bae6fd;
            border-radius: 12px;
            padding: 16px 20px;
            font-size: 0.84rem;
            color: #0c4a6e;
            line-height: 1.6;
        }
        .info-box b { color: #0284c7; }
    </style>
    <div class="beranda-wrap">
    """, unsafe_allow_html=True)

    # ── HERO ──────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero-box">
        <div class="hero-badge">🔬 NLP · Machine Learning · Bahasa Indonesia</div>
        <h1>Sistem Analisis Layanan Kesehatan<br>Ulasan RS Muntilan</h1>
        <p>Mengklasifikasikan ulasan pasien secara otomatis ke dalam tiga kategori klasifikasi
        menggunakan tiga model machine learning — <b>SVM</b>, <b>Naive Bayes</b>, dan
        <b>Logistic Regression</b> — dengan pipeline NLP lengkap Bahasa Indonesia.</p>
    </div>
    """, unsafe_allow_html=True)

    # ── STATS ─────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="stat-row">
        <div class="stat-card stat-baik">
            <div class="stat-num">2,127</div>
            <div class="stat-label">Total Data Ulasan</div>
        </div>
        <div class="stat-card stat-netral">
            <div class="stat-num">3</div>
            <div class="stat-label">Kelas Klasifikasi</div>
        </div>
        <div class="stat-card stat-kurang">
            <div class="stat-num">10-Fold</div>
            <div class="stat-label">Cross Validation</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # KELAS KLASIFIKASI 
    st.markdown('<div class="sec-title">Kelas Klasifikasi</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="senti-card senti-baik">
            <h4>✅ Baik</h4>
            <p>Ulasan positif — pasien merasa puas dan memberikan pengalaman positif dengan pelayanan rumah sakit.</p>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="senti-card senti-netral">
            <h4>🔵 Netral</h4>
            <p>Ulasan campuran — pasien memiliki kesan beragam, ada pujian sekaligus kritik, tidak condong ke satu sisi.</p>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="senti-card senti-kurang">
            <h4>❌ Kurang Baik</h4>
            <p>Ulasan negatif — pasien tidak puas dengan pelayanan yang diterima.</p>
        </div>""", unsafe_allow_html=True)

    st.divider()

    #  MODEL KLASIFIKASI 
    st.markdown('<div class="sec-title">Model Klasifikasi</div>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown("""
        <div class="model-card">
            <h5>SVM</h5>
            <p>Support Vector Machine dengan kernel linear</p>
        </div>""", unsafe_allow_html=True)
    with m2:
        st.markdown("""
        <div class="model-card">
            <h5>Naive Bayes</h5>
            <p>Complement Naive Bayes untuk data tidak seimbang</p>
        </div>""", unsafe_allow_html=True)
    with m3:
        st.markdown("""
        <div class="model-card">
            <h5>Logistic Regression</h5>
            <p>Logistic Regression dengan class weight balanced</p>
            <div class="model-badge">⭐ Model Terbaik</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div style="margin-top:12px; padding:12px 16px; background:#f8fafc;
                border:1.5px solid #e2e8f0; border-radius:10px;
                font-size:0.82rem; color:#475569; line-height:1.6;">
        <b style="color:#1e293b;">Catatan penggunaan model:</b><br>
        &nbsp;&nbsp;• <b>Prediksi teks tunggal</b> — menggunakan <b>Logistic Regression</b>
        (model dengan akurasi terbaik) beserta nilai <i>confidence</i>.<br>
        &nbsp;&nbsp;• <b>Analisis Klasifikasi</b> — menjalankan ketiga model (SVM, Naive Bayes,
        dan Logistic Regression) untuk <b>komparasi performa</b> menggunakan evaluasi 10-Fold Cross Validation.
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ALUR PENGGUNAAN
    st.markdown('<div class="sec-title">Alur Penggunaan Sistem</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="display:flex; align-items:stretch; gap:0; margin-bottom:18px;">

      <div style="flex:1; background:#f0f7ff; border:1.5px solid #bfdbfe;
                  border-radius:14px 0 0 14px; padding:20px 18px; text-align:center;">
        <div style="font-size:1.6rem; margin-bottom:8px;">📂</div>
        <div style="font-size:0.75rem; font-weight:700; color:#1d4ed8;
                    letter-spacing:0.5px; margin-bottom:4px;">LANGKAH 1</div>
        <div style="font-size:0.88rem; font-weight:700; color:#1e293b; margin-bottom:6px;">
          Data &amp; Preprocessing
        </div>
        <div style="font-size:0.78rem; color:#475569; line-height:1.55;">
          Upload file <b>CSV</b> berisi ulasan pasien. Sistem otomatis menjalankan
          seluruh pipeline NLP dan menampilkan data mentah vs data bersih.
        </div>
      </div>

      <div style="display:flex; align-items:center; padding:0 6px;
                  background:linear-gradient(#e0f2fe,#dcfce7);
                  border-top:1.5px solid #bfdbfe; border-bottom:1.5px solid #bbf7d0;">
        <span style="font-size:1.3rem; color:#64748b;">▶</span>
      </div>

      <div style="flex:1; background:#f0fdf4; border:1.5px solid #bbf7d0;
                  border-left:none; border-right:none; padding:20px 18px; text-align:center;">
        <div style="font-size:1.6rem; margin-bottom:8px;">🧠</div>
        <div style="font-size:0.75rem; font-weight:700; color:#16a34a;
                    letter-spacing:0.5px; margin-bottom:4px;">LANGKAH 2</div>
        <div style="font-size:0.88rem; font-weight:700; color:#1e293b; margin-bottom:6px;">
          Prediksi &amp; Analisis Klasifikasi
        </div>
        <div style="font-size:0.78rem; color:#475569; line-height:1.55;">
          Gunakan <b>Prediksi Ulasan</b> untuk teks tunggal, atau <b>Analisis Klasifikasi</b>
          untuk prediksi batch seluruh CSV. Hasil dilengkapi nilai <i>confidence</i>.
        </div>
      </div>

      <div style="display:flex; align-items:center; padding:0 6px;
                  background:linear-gradient(#dcfce7,#fdf4ff);
                  border-top:1.5px solid #bbf7d0; border-bottom:1.5px solid #e9d5ff;">
        <span style="font-size:1.3rem; color:#64748b;">▶</span>
      </div>

      <div style="flex:1; background:#fdf4ff; border:1.5px solid #e9d5ff;
                  border-radius:0 14px 14px 0; padding:20px 18px; text-align:center;">
        <div style="font-size:1.6rem; margin-bottom:8px;">☁️</div>
        <div style="font-size:0.75rem; font-weight:700; color:#7c3aed;
                    letter-spacing:0.5px; margin-bottom:4px;">LANGKAH 3</div>
        <div style="font-size:0.88rem; font-weight:700; color:#1e293b; margin-bottom:6px;">
          WordCloud
        </div>
        <div style="font-size:0.78rem; color:#475569; line-height:1.55;">
          Lihat visualisasi kata-kata dominan per kategori sentimen —
          <i>Baik</i>, <i>Netral</i>, dan <i>Kurang Baik</i> — sebagai insight aspek layanan.
        </div>
      </div>

    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # PANDUAN NAVIGASI
    st.markdown("""
    <div class="info-box">
        <b>Panduan Navigasi:</b><br>
        &nbsp;&nbsp;• <b>Data &amp; Preprocessing</b> — upload CSV, lihat data mentah vs bersih dan detail tiap tahap preprocessing<br>
        &nbsp;&nbsp;• <b>Prediksi Ulasan</b> — masukkan teks ulasan untuk diprediksi menggunakan <b>Logistic Regression</b> beserta nilai confidence<br>
        &nbsp;&nbsp;• <b>Analisis Klasifikasi</b> — prediksi batch seluruh CSV, evaluasi 10-Fold CV, dan komparasi performa ketiga model<br>
        &nbsp;&nbsp;• <b>WordCloud</b> — visualisasi kata paling sering muncul per kategori sentimen
    </div>
    </div>
    """, unsafe_allow_html=True)