"""
utils/model_loader.py
─────────────────────
Load pipeline sklearn/imblearn utuh (tfidf + smote + clf sudah jadi satu).
SMOTE hanya aktif saat .fit(), tidak saat .predict() — aman untuk inferensi.
"""

import pickle
import streamlit as st

@st.cache_resource
def load_models():
    try:
        with open("pipeline_lr.pkl", "rb") as f:
            return {"lr": pickle.load(f)}
    except FileNotFoundError:
        return {"lr": None}
    except Exception as e:
        st.warning(f"⚠️ Gagal load pipeline_lr.pkl: {e}")
        return {"lr": None}

def model_siap(models: dict) -> bool:
    return models.get("lr") is not None