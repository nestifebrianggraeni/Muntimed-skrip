"""
utils/preprocessing.py
───────────────────────
Pipeline preprocessing NLP Bahasa Indonesia, sesuai notebook:
  1. Case Folding
  2. Cleaning  (hapus URL, mention, simbol, angka)
  3. Tokenizing (NLTK word_tokenize)
  4. Normalisasi Slang  (kamus-alay dari GitHub)
  5. Stopword Removal   (negasi dipertahankan)
  6. Stemming           (Sastrawi)

Komponen di-cache oleh Streamlit agar hanya di-load sekali.
"""

import re
import urllib.request
import streamlit as st
import pandas as pd


@st.cache_resource(show_spinner="Memuat komponen NLP…")
def load_preprocessing():
    """
    Download & inisialisasi semua komponen preprocessing.
    Kembalikan dict kosong jika ada dependency yang gagal diimport.
    """
    try:
        import nltk
        nltk.download("stopwords", quiet=True)
        nltk.download("punkt",     quiet=True)
        nltk.download("punkt_tab", quiet=True)

        from nltk.corpus   import stopwords
        from nltk.tokenize import word_tokenize
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

        # ── Stemmer ──
        factory = StemmerFactory()
        stemmer = factory.create_stemmer()

        # ── Stopwords — pertahankan kata negasi ──
        stop_words = set(stopwords.words("indonesian"))
        for kata in ["tidak", "bukan", "kurang", "belum", "tanpa"]:
            stop_words.discard(kata)

        # ── Kamus slang (kamus-alay) ──
        try:
            url = (
                "https://raw.githubusercontent.com/nasalsabila/"
                "kamus-alay/master/colloquial-indonesian-lexicon.csv"
            )
            urllib.request.urlretrieve(url, "/tmp/slangwords.csv")
            slang_df   = pd.read_csv("/tmp/slangwords.csv")
            slang_dict = dict(zip(slang_df["slang"], slang_df["formal"]))
        except Exception:
            slang_dict = {}

        return {
            "stemmer":      stemmer,
            "stop_words":   stop_words,
            "word_tokenize": word_tokenize,
            "slang_dict":   slang_dict,
        }

    except Exception:
        return {}


# ─────────────────────────────────────────────
# Fungsi preprocessing utama
# ─────────────────────────────────────────────

def preprocess(teks: str, comp: dict) -> str:
    """
    Jalankan full preprocessing pipeline sesuai notebook.

    Parameters
    ----------
    teks : str   — teks mentah dari pengguna / CSV
    comp : dict  — hasil load_preprocessing()

    Returns
    -------
    str — teks sudah bersih, siap di-transform TF-IDF
    """
    # Fallback jika komponen tidak ter-load
    if not comp:
        return str(teks).lower()

    # 1. Case folding
    teks = str(teks).lower()

    # 2. Cleaning
    teks = re.sub(r"http\S+|www\S+", "", teks)   # hapus URL
    teks = re.sub(r"@\w+|#\w+",      "", teks)   # hapus mention & hashtag
    teks = re.sub(r"[^a-z\s]",        "", teks)   # hapus angka & simbol
    teks = re.sub(r"\s+",             " ", teks).strip()

    # 3. Tokenizing
    tokens = comp["word_tokenize"](teks)

    # 4. Normalisasi slang
    tokens = [comp["slang_dict"].get(t, t) for t in tokens]

    # 5. Stopword removal
    tokens = [t for t in tokens if t not in comp["stop_words"] and len(t) > 1]

    # 6. Stemming
    tokens = [comp["stemmer"].stem(t) for t in tokens]

    return " ".join(tokens)