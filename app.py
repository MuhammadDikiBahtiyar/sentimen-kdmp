import io
import os
import re
import json
from functools import lru_cache

import emoji
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# ==============================================================================
# KONFIGURASI HALAMAN & GAYA UI
# ==============================================================================
st.set_page_config(
    page_title="Analisis Sentimen KDMP — TF-IDF vs IndoBERT-FT",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .badge-negatif {
        display: inline-block; padding: 0.4rem 1rem; border-radius: 999px;
        background-color: #FEE2E2; color: #991B1B; font-weight: 700; font-size: 1.15rem;
    }
    .badge-netral {
        display: inline-block; padding: 0.4rem 1rem; border-radius: 999px;
        background-color: #FEF3C7; color: #92400E; font-weight: 700; font-size: 1.15rem;
    }
    .badge-positif {
        display: inline-block; padding: 0.4rem 1rem; border-radius: 999px;
        background-color: #DCFCE7; color: #166534; font-weight: 700; font-size: 1.15rem;
    }
    .model-card {
        border: 1px solid #E2E8F0; border-radius: 12px; padding: 1.25rem 1.4rem;
        background-color: #F8FAFC;
    }
    .model-title { font-size: 1.05rem; font-weight: 700; color: #1E293B; margin-bottom: 0.25rem; }
    .model-sub { font-size: 0.85rem; color: #64748B; margin-bottom: 0.9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

LABELS = ["negatif", "netral", "positif"]
LABEL_DISPLAY = {"negatif": "Negatif", "netral": "Netral", "positif": "Positif"}
LABEL_COLORS = {"negatif": "#DC2626", "netral": "#D97706", "positif": "#16A34A"}
LOCAL_MODEL_DIR = "models"
DEFAULT_HF_REPO = os.environ.get("HF_MODEL_REPO", "").strip()
KAMUS_URL = "https://raw.githubusercontent.com/nasalsabila/kamus-alay/master/colloquial-indonesian-lexicon.csv"

# ==============================================================================
# PRA-PEMROSESAN TEKS (IDENTIK 100% DENGAN NOTEBOOK v8)
# ==============================================================================
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@[\w.]+")
HASHTAG_RE = re.compile(r"#(\w+)")
NONALPHA_RE = re.compile(r"[^a-z\s]")
REPEAT_RE = re.compile(r"([a-z])\1{2,}")
SPACE_RE = re.compile(r"\s+")

MANUAL_NORM = {
    "gk": "tidak", "ga": "tidak", "gak": "tidak", "nggak": "tidak",
    "enggak": "tidak", "engga": "tidak", "ngga": "tidak", "tdk": "tidak",
    "g": "tidak", "yg": "yang", "dgn": "dengan", "krn": "karena",
    "utk": "untuk", "sdh": "sudah", "udh": "sudah", "udah": "sudah",
    "blm": "belum", "bgt": "banget", "aja": "saja", "kalo": "kalau",
    "klo": "kalau", "jd": "jadi", "tp": "tapi", "dr": "dari",
    "sm": "sama", "kopdes": "koperasi desa",
}
NEGASI = {
    "tidak", "tak", "bukan", "belum", "jangan", "kurang",
    "tanpa", "nggak", "gak", "enggak", "ga",
}


@st.cache_resource(show_spinner=False)
def load_nlp_resources(hf_repo: str = ""):
    norm_dict = {}
    for candidate in (os.path.join(LOCAL_MODEL_DIR, "norm_dict.json"), "norm_dict.json"):
        if os.path.exists(candidate):
            with open(candidate, "r", encoding="utf-8") as f:
                norm_dict = json.load(f)
            break

    if not norm_dict and hf_repo:
        try:
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(repo_id=hf_repo, filename="norm_dict.json")
            with open(p, "r", encoding="utf-8") as f:
                norm_dict = json.load(f)
        except Exception:
            pass

    if not norm_dict:
        try:
            k_df = pd.read_csv(KAMUS_URL).dropna(subset=["slang", "formal"])
            norm_dict = dict(
                zip(
                    k_df["slang"].astype(str).str.lower().str.strip(),
                    k_df["formal"].astype(str).str.lower().str.strip(),
                )
            )
        except Exception:
            norm_dict = {}

    norm_dict.update(MANUAL_NORM)
    stopwords = set(StopWordRemoverFactory().get_stop_words()) - NEGASI
    stemmer = StemmerFactory().create_stemmer()
    return norm_dict, stopwords, stemmer


def make_preprocessor(norm_dict, stopwords, stemmer):
    @lru_cache(maxsize=20000)
    def stem_word(w: str) -> str:
        return stemmer.stem(w)

    def preprocess_p5(text: str) -> str:
        t = str(text).lower()
        t = URL_RE.sub(" ", t)
        t = MENTION_RE.sub(" ", t)
        t = HASHTAG_RE.sub(r" \1 ", t)
        t = emoji.replace_emoji(t, replace=" ")
        t = NONALPHA_RE.sub(" ", t)
        t = REPEAT_RE.sub(r"\1", t)
        tokens = SPACE_RE.sub(" ", t).strip().split()
        tokens = " ".join(norm_dict.get(w, w) for w in tokens).split()
        tokens = [w for w in tokens if w not in stopwords]
        tokens = [stem_word(w) for w in tokens]
        return " ".join(tokens)

    return preprocess_p5


@st.cache_resource(show_spinner="Memuat model TF-IDF + SVM Polinomial...")
def load_tfidf_svm(hf_repo: str = ""):
    for candidate in (os.path.join(LOCAL_MODEL_DIR, "tfidf_svm_poly.joblib"), "tfidf_svm_poly.joblib"):
        if os.path.exists(candidate):
            return joblib.load(candidate), f"Lokal ({candidate})"
    if hf_repo:
        try:
            from huggingface_hub import hf_hub_download
            dl = hf_hub_download(repo_id=hf_repo, filename="tfidf_svm_poly.joblib")
            return joblib.load(dl), f"HF Hub ({hf_repo})"
        except Exception as e:
            return None, f"Gagal unduh dari HF Hub: {e}"
    return None, "Belum tersedia"


def softmax_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def svm_predict_with_scores(pipeline_model, X_input):
    preds = pipeline_model.predict(X_input)
    if hasattr(pipeline_model, "predict_proba"):
        try:
            scores = pipeline_model.predict_proba(X_input)
            return preds, scores, "Probabilitas"
        except Exception:
            pass
    if hasattr(pipeline_model, "decision_function"):
        df_scores = pipeline_model.decision_function(X_input)
        return preds, softmax_np(df_scores), "Skor Relatif Margin"
    return preds, None, ""


# ==============================================================================
# DATA HASIL PENELITIAN RESMI (EKSPERIMEN PENUH v8)
# ==============================================================================
DF_DIST = pd.DataFrame({
    "Kelas": ["Negatif", "Netral", "Positif"],
    "Jumlah": [2183, 981, 1520],
    "Persen": [46.61, 20.94, 32.45],
})

DF_VARIAN_INSET = pd.DataFrame({
    "Varian": ["L1 (InSet Murni)", "L2 (+ Normalisasi)", "L3 (+ Normalisasi + Negasi)"],
    "Negatif": [2300, 2545, 2183],
    "Netral": [1026, 903, 981],
    "Positif": [1358, 1236, 1520],
})

DF_VIDEO = pd.DataFrame({
    "Video": ["V1 (@kompascom)", "V2 (@andriexecutive)", "V3 (@i)"],
    "Negatif": [1734, 433, 16],
    "Netral": [768, 208, 5],
    "Positif": [1300, 201, 19],
    "Total": [3802, 842, 40],
})

DF_TOP_KATA = pd.DataFrame({
    "Polaritas": ["Negatif"] * 10 + ["Positif"] * 10,
    "Kata": [
        "gas", "beli", "tutup", "kecil", "belanja", "lama", "usaha", "isi", "beda", "begini",
        "harga", "presiden", "murah", "banget", "jual", "lebih", "pas", "langsung", "lihat", "coba",
    ],
    "Frekuensi": [
        271, 243, 163, 161, 126, 95, 86, 80, 77, 76,
        495, 369, 173, 161, 129, 115, 114, 107, 76, 74,
    ],
    "Bobot": [
        -4, -1, -2, -3, -1, -4, -3, -3, -2, -1,
        3, 3, 1, 1, 1, 1, 3, 3, 3, 1,
    ],
})

DF_CV5X5 = pd.DataFrame([
    {"Representasi": "TF-IDF", "Kernel": "Linear", "Varian": "Parameter bawaan", "Mean": 0.6917, "SD": 0.0184},
    {"Representasi": "TF-IDF", "Kernel": "RBF", "Varian": "Parameter bawaan", "Mean": 0.6837, "SD": 0.0209},
    {"Representasi": "TF-IDF", "Kernel": "Polinomial", "Varian": "Parameter bawaan", "Mean": 0.5186, "SD": 0.0183},
    {"Representasi": "TF-IDF", "Kernel": "Sigmoid", "Varian": "Parameter bawaan", "Mean": 0.6827, "SD": 0.0194},
    {"Representasi": "TF-IDF", "Kernel": "Linear", "Varian": "Optuna-TPE", "Mean": 0.6940, "SD": 0.0207},
    {"Representasi": "TF-IDF", "Kernel": "RBF", "Varian": "Optuna-TPE", "Mean": 0.6945, "SD": 0.0208},
    {"Representasi": "TF-IDF", "Kernel": "Polinomial", "Varian": "Optuna-TPE", "Mean": 0.6987, "SD": 0.0204},
    {"Representasi": "TF-IDF", "Kernel": "Sigmoid", "Varian": "Optuna-TPE", "Mean": 0.6940, "SD": 0.0208},
    {"Representasi": "IndoBERT (Fine-Tuned)", "Kernel": "Linear", "Varian": "Parameter bawaan", "Mean": 0.6169, "SD": 0.0221},
    {"Representasi": "IndoBERT (Fine-Tuned)", "Kernel": "RBF", "Varian": "Parameter bawaan", "Mean": 0.6593, "SD": 0.0127},
    {"Representasi": "IndoBERT (Fine-Tuned)", "Kernel": "Polinomial", "Varian": "Parameter bawaan", "Mean": 0.6457, "SD": 0.0190},
    {"Representasi": "IndoBERT (Fine-Tuned)", "Kernel": "Sigmoid", "Varian": "Parameter bawaan", "Mean": 0.6546, "SD": 0.0138},
    {"Representasi": "IndoBERT (Fine-Tuned)", "Kernel": "Linear", "Varian": "Optuna-TPE", "Mean": 0.6594, "SD": 0.0207},
    {"Representasi": "IndoBERT (Fine-Tuned)", "Kernel": "RBF", "Varian": "Optuna-TPE", "Mean": 0.6592, "SD": 0.0210},
    {"Representasi": "IndoBERT (Fine-Tuned)", "Kernel": "Polinomial", "Varian": "Optuna-TPE", "Mean": 0.6596, "SD": 0.0188},
    {"Representasi": "IndoBERT (Fine-Tuned)", "Kernel": "Sigmoid", "Varian": "Optuna-TPE", "Mean": 0.6599, "SD": 0.0206},
])

DF_TEST_V8 = pd.DataFrame([
    {"Representasi": "TF-IDF", "Kernel": "Linear", "Akurasi": 0.7236, "Macro-F1": 0.7120, "CI 95%": "[0.6805, 0.7431]", "F1 Negatif": 0.7654, "F1 Netral": 0.6839, "F1 Positif": 0.6868},
    {"Representasi": "TF-IDF", "Kernel": "RBF", "Akurasi": 0.7247, "Macro-F1": 0.7118, "CI 95%": "[0.6802, 0.7424]", "F1 Negatif": 0.7687, "F1 Netral": 0.6788, "F1 Positif": 0.6880},
    {"Representasi": "TF-IDF", "Kernel": "Polinomial ★", "Akurasi": 0.7385, "Macro-F1": 0.7284, "CI 95%": "[0.6958, 0.7574]", "F1 Negatif": 0.7785, "F1 Netral": 0.7098, "F1 Positif": 0.6970},
    {"Representasi": "TF-IDF", "Kernel": "Sigmoid", "Akurasi": 0.7236, "Macro-F1": 0.7120, "CI 95%": "[0.6805, 0.7431]", "F1 Negatif": 0.7654, "F1 Netral": 0.6839, "F1 Positif": 0.6868},
    {"Representasi": "IndoBERT-FT", "Kernel": "Linear", "Akurasi": 0.7172, "Macro-F1": 0.6981, "CI 95%": "[0.6678, 0.7297]", "F1 Negatif": 0.7672, "F1 Netral": 0.6404, "F1 Positif": 0.6866},
    {"Representasi": "IndoBERT-FT", "Kernel": "RBF", "Akurasi": 0.7172, "Macro-F1": 0.6981, "CI 95%": "[0.6678, 0.7297]", "F1 Negatif": 0.7672, "F1 Netral": 0.6404, "F1 Positif": 0.6866},
    {"Representasi": "IndoBERT-FT", "Kernel": "Polinomial", "Akurasi": 0.7150, "Macro-F1": 0.6932, "CI 95%": "[0.6613, 0.7248]", "F1 Negatif": 0.7689, "F1 Netral": 0.6395, "F1 Positif": 0.6713},
    {"Representasi": "IndoBERT-FT", "Kernel": "Sigmoid ★", "Akurasi": 0.7161, "Macro-F1": 0.6977, "CI 95%": "[0.6666, 0.7289]", "F1 Negatif": 0.7643, "F1 Netral": 0.6389, "F1 Positif": 0.6898},
    {"Representasi": "IndoBERT-FT", "Kernel": "End-to-End Softmax", "Akurasi": 0.7193, "Macro-F1": 0.7013, "CI 95%": "[0.6686, 0.7313]", "F1 Negatif": 0.7720, "F1 Netral": 0.6466, "F1 Positif": 0.6852},
])

DF_HYP = pd.DataFrame([
    {"Hipotesis": "H1 — Antar-kernel pada TF-IDF", "Metode Uji": "Uji t Nadeau–Bengio + Holm (6 pasangan)", "Ringkasan Statistik": "0/6 pasangan signifikan (semua p_Holm = 1.0000)", "Keputusan": "Tidak terdukung"},
    {"Hipotesis": "H2 — Antar-kernel pada IndoBERT-FT", "Metode Uji": "Uji t Nadeau–Bengio + Holm (6 pasangan)", "Ringkasan Statistik": "0/6 pasangan signifikan (semua p_Holm = 1.0000)", "Keputusan": "Tidak terdukung"},
    {"Hipotesis": "H3 — TF-IDF terbaik vs IndoBERT-FT terbaik", "Metode Uji": "Bootstrap berpasangan 95% + McNemar eksak", "Ringkasan Statistik": "Selisih +0.0308, CI [-0.0020, 0.0631], p_McNemar = 0.1919", "Keputusan": "Tidak terdukung"},
    {"Hipotesis": "H4 — Optuna-TPE > Parameter bawaan", "Metode Uji": "Uji t satu sisi Nadeau–Bengio + Holm (8 model)", "Ringkasan Statistik": "Signifikan pada 2/8 model: TF-IDF Polinomial (+0.1801) & IndoBERT-FT Linear (+0.0425)", "Keputusan": "Terdukung sebagian"},
])

DF_SENS = pd.DataFrame([
    {"Model": "TF-IDF + SVM Polinomial", "Kelompok": "V1 (n=739)", "Akurasi": 0.7375, "Macro-F1": 0.7282},
    {"Model": "TF-IDF + SVM Polinomial", "Kelompok": "V2–V3 (n=198)", "Akurasi": 0.7424, "Macro-F1": 0.7222},
    {"Model": "IndoBERT-FT + SVM Sigmoid", "Kelompok": "V1 (n=739)", "Akurasi": 0.7091, "Macro-F1": 0.6884},
    {"Model": "IndoBERT-FT + SVM Sigmoid", "Kelompok": "V2–V3 (n=198)", "Akurasi": 0.7424, "Macro-F1": 0.7234},
])

# ==============================================================================
# SIDEBAR
# ==============================================================================
with st.sidebar:
    st.title("📊 Sentimen KDMP")
    st.caption("Model Terbaik v8: TF-IDF (T2) + SVM Polinomial Optuna-TPE")
    st.divider()

    hf_repo_input = st.text_input(
        "Repo Hugging Face Model (opsional)",
        value=DEFAULT_HF_REPO,
        placeholder="contoh: dikibahtiyar/kdmp-sentiment-models-v8",
        help="Biarkan kosong jika file `tfidf_svm_poly.joblib` sudah diunggah ke repositori GitHub ini.",
    ).strip()

    norm_dict, stopwords_set, stemmer_obj = load_nlp_resources(hf_repo_input)
    preprocess_p5 = make_preprocessor(norm_dict, stopwords_set, stemmer_obj)
    tfidf_pipe, tfidf_src = load_tfidf_svm(hf_repo_input)

    st.markdown("**Status Model Prediksi:**")
    st.markdown(f"- TF-IDF + SVM Polinomial: {'✅ Aktif' if tfidf_pipe is not None else '⚠️ Belum dimuat'}")
    st.caption(f"Sumber: `{tfidf_src}`")

    st.divider()
    st.markdown(
        """
        **Ringkasan Penelitian (v8)**
        - **Dataset:** 4.684 komentar TikTok KDMP (3.747 latih, 937 uji)
        - **Pelabelan:** Leksikon InSet L3 (normalisasi + negasi)
        - **Model Aktif Web:** TF-IDF (kata 1–2 & karakter 2–5) + SVM Polinomial Optuna-TPE (Macro-F1 Uji **0,7284**; Akurasi **73,85%**)
        - **Pembanding:** IndoBERT *fine-tuned* (`indobenchmark/indobert-base-p1`, hasil lengkap di Tab Evaluasi)
        """
    )

# ==============================================================================
# HEADER UTAMA
# ==============================================================================
st.title("Analisis Sentimen Komentar TikTok — Koperasi Desa Merah Putih (KDMP)")
st.markdown(
    "Aplikasi klasifikasi sentimen berbasis model terbaik penelitian (**TF-IDF + SVM Polinomial Optuna-TPE**) "
    "beserta dashboard eksplorasi data dan perbandingan lengkap terhadap **IndoBERT (*Fine-Tuned*)**."
)

tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Prediksi Komentar",
    "📂 Analisis Massal (CSV/Excel)",
    "📈 Dashboard Data KDMP",
    "🧪 Hasil Evaluasi & Hipotesis (v8)",
])


def render_badge(label: str) -> str:
    return f'<span class="badge-{label}">{LABEL_DISPLAY[label]}</span>'


# ==============================================================================
# TAB 1 — PREDIKSI KOMENTAR REAL-TIME
# ==============================================================================
with tab1:
    if tfidf_pipe is None:
        st.warning(
            "File model `tfidf_svm_poly.joblib` belum ditemukan. "
            "Unggah `tfidf_svm_poly.joblib` dan `norm_dict.json` (dari `MyDrive/TA_KDMP/web_models_v8/`) "
            "ke repositori GitHub Anda (boleh di folder utama atau folder `models/`), atau isi kolom "
            "`Repo Hugging Face Model` di sidebar."
        )

    st.subheader("Uji Coba Klasifikasi Sentimen Komentar")
    contoh_komentar = {
        "Positif (Dukungan)": "Alhamdulillah program koperasi desa merah putih sangat membantu warga, semoga harga sembako jadi lebih murah dan lancar.",
        "Negatif (Kekhawatiran)": "Takutnya nanti malah jadi sarang korupsi dan bikin warung kecil di desa pada tutup karena kalah saing.",
        "Netral (Pertanyaan)": "Kapan koperasi desa merah putih di kecamatan sebelah mulai dibuka dan syarat daftarnya apa saja?",
        "Negasi": "Program ini bukan tidak bagus, tapi pelaksanaannya di lapangan jangan sampai asal-asalan.",
        "Bahasa Gaul": "Pas lu dateng tu gas tabungnya aja kaga ada wkwkwk cuma buat konten doang ya pak",
    }

    cols_btn = st.columns(len(contoh_komentar))
    for col, (judul, teks_c) in zip(cols_btn, contoh_komentar.items()):
        if col.button(judul, use_container_width=True):
            st.session_state["input_komentar"] = teks_c

    teks_user = st.text_area(
        "Masukkan komentar TikTok terkait Koperasi Desa Merah Putih (KDMP):",
        key="input_komentar",
        height=110,
        placeholder="Ketik atau tempel komentar di sini...",
    )

    if st.button("Analisis Sentimen", type="primary"):
        if not teks_user.strip():
            st.info("Silakan masukkan teks komentar terlebih dahulu.")
        elif tfidf_pipe is None:
            st.error("Model `tfidf_svm_poly.joblib` belum tersedia.")
        else:
            teks_p5 = preprocess_p5(teks_user)
            preds_t, scores_t, kind_t = svm_predict_with_scores(tfidf_pipe, [teks_p5])
            lbl_t = LABELS[int(preds_t[0])]

            c_left, c_right = st.columns([1.2, 1.8])
            with c_left:
                st.markdown('<div class="model-card">', unsafe_allow_html=True)
                st.markdown('<div class="model-title">Hasil Prediksi — TF-IDF + SVM Polinomial</div>', unsafe_allow_html=True)
                st.markdown('<div class="model-sub">Model Terbaik Penelitian v8 (Macro-F1 Uji: 0,7284 | Akurasi: 73,85%)</div>', unsafe_allow_html=True)
                st.markdown(render_badge(lbl_t), unsafe_allow_html=True)
                st.write("")
                if scores_t is not None:
                    st.caption(f"{kind_t} per kelas:")
                    for i, l in enumerate(LABELS):
                        st.progress(float(scores_t[0, i]), text=f"{LABEL_DISPLAY[l]}: {scores_t[0, i]*100:.1f}%")
                st.markdown("</div>", unsafe_allow_html=True)

            with c_right:
                if scores_t is not None:
                    df_sc = pd.DataFrame({
                        "Kelas": [LABEL_DISPLAY[l] for l in LABELS],
                        "Skor (%)": (scores_t[0] * 100).round(2),
                    })
                    fig_sc = px.bar(
                        df_sc, x="Kelas", y="Skor (%)", color="Kelas", text="Skor (%)",
                        color_discrete_map={"Negatif": "#DC2626", "Netral": "#D97706", "Positif": "#16A34A"},
                        title="Distribusi Skor Keyakinan Model per Kelas",
                    )
                    fig_sc.update_yaxes(range=[0, 105])
                    fig_sc.update_layout(showlegend=False, height=290, margin=dict(t=40, b=10))
                    st.plotly_chart(fig_sc, use_container_width=True)

            with st.expander("Lihat Tahap Pra-pemrosesan Teks (P5 — Normalisasi + Stopword - Negasi + Stemming)"):
                st.markdown(f"**Teks Asli:** `{teks_user}`")
                st.markdown(f"**Hasil Pra-pemrosesan P5:** `{teks_p5}`")


# ==============================================================================
# TAB 2 — ANALISIS MASSAL (BATCH UPLOAD CSV / EXCEL)
# ==============================================================================
with tab2:
    st.subheader("Klasifikasi Massal Komentar Baru")
    st.write("Unggah berkas `.csv` atau `.xlsx` berisi kumpulan komentar, pilih kolom teks, lalu unduh hasil klasifikasi otomatisnya.")

    uploaded = st.file_uploader("Unggah file komentar (.csv atau .xlsx)", type=["csv", "xlsx"])
    if uploaded is not None:
        try:
            df_in = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
        except Exception as e:
            st.error(f"Gagal membaca file: {e}")
            df_in = None

        if df_in is not None and len(df_in) > 0:
            st.write(f"Jumlah baris terbaca: **{len(df_in):,}**")
            st.dataframe(df_in.head(5), use_container_width=True)

            default_idx = 0
            for idx_c, col_name in enumerate(df_in.columns):
                if str(col_name).lower() in ("komentar", "text", "comment", "ulasan"):
                    default_idx = idx_c
                    break
            text_col = st.selectbox("Pilih kolom yang berisi teks komentar:", df_in.columns, index=default_idx)

            if tfidf_pipe is None:
                st.warning("Model `tfidf_svm_poly.joblib` belum dimuat.")
            elif st.button("Jalankan Analisis Massal", type="primary"):
                teks_list = df_in[text_col].fillna("").astype(str).tolist()
                df_out = df_in.copy()

                with st.spinner("Memproses pra-pemrosesan P5 dan klasifikasi SVM Polinomial..."):
                    prep_list = [preprocess_p5(t) for t in teks_list]
                    p_t, sc_t, _ = svm_predict_with_scores(tfidf_pipe, prep_list)
                    df_out["teks_praproses_p5"] = prep_list
                    df_out["prediksi_sentimen"] = [LABELS[int(i)] for i in p_t]
                    if sc_t is not None:
                        df_out["skor_negatif"] = sc_t[:, 0].round(4)
                        df_out["skor_netral"] = sc_t[:, 1].round(4)
                        df_out["skor_positif"] = sc_t[:, 2].round(4)

                st.success(f"Analisis massal selesai untuk {len(df_out):,} komentar!")
                vc = df_out["prediksi_sentimen"].value_counts().reindex(LABELS, fill_value=0).reset_index()
                vc.columns = ["Sentimen", "Jumlah"]
                fig_b = px.bar(
                    vc, x="Sentimen", y="Jumlah", color="Sentimen",
                    color_discrete_map=LABEL_COLORS, text="Jumlah",
                    title="Ringkasan Hasil Klasifikasi Sentimen",
                )
                fig_b.update_layout(showlegend=False, height=340)
                st.plotly_chart(fig_b, use_container_width=True)

                st.dataframe(df_out.head(50), use_container_width=True)

                buf_xlsx = io.BytesIO()
                with pd.ExcelWriter(buf_xlsx, engine="openpyxl") as writer:
                    df_out.to_excel(writer, index=False, sheet_name="Hasil_Sentimen")

                dl1, dl2 = st.columns(2)
                dl1.download_button(
                    "⬇️ Unduh Hasil (.xlsx)",
                    data=buf_xlsx.getvalue(),
                    file_name="hasil_prediksi_kdmp.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
                dl2.download_button(
                    "⬇️ Unduh Hasil (.csv)",
                    data=df_out.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_prediksi_kdmp.csv",
                    mime="text/csv",
                    use_container_width=True,
                )


# ==============================================================================
# TAB 3 — DASHBOARD EKSPLORASI DATA KDMP
# ==============================================================================
with tab3:
    st.subheader("Profil Dataset Komentar TikTok KDMP")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Data Hasil Scraping", "5.604", "3 video sumber")
    k2.metric("Data Bersih (Unik)", "4.684", "3.747 latih / 937 uji")
    k3.metric("Dominasi Sentimen", "Negatif (46,61%)", "2.183 komentar")
    k4.metric("Cakupan Leksikon InSet", "83,30%", "3.902 komentar cocok >=1 kata")

    g1, g2 = st.columns(2)
    with g1:
        fig_dist = px.pie(
            DF_DIST, names="Kelas", values="Jumlah", hole=0.45,
            color="Kelas",
            color_discrete_map={"Negatif": "#DC2626", "Netral": "#D97706", "Positif": "#16A34A"},
            title="Distribusi Sentimen Utama — InSet L3 (N = 4.684)",
        )
        fig_dist.update_traces(textinfo="percent+label+value")
        st.plotly_chart(fig_dist, use_container_width=True)

    with g2:
        df_var_melt = DF_VARIAN_INSET.melt(id_vars="Varian", var_name="Sentimen", value_name="Jumlah")
        fig_var = px.bar(
            df_var_melt, x="Varian", y="Jumlah", color="Sentimen", barmode="group",
            color_discrete_map={"Negatif": "#DC2626", "Netral": "#D97706", "Positif": "#16A34A"},
            title="Perbandingan Varian Pelabelan InSet (L1 → L2 → L3)",
        )
        st.plotly_chart(fig_var, use_container_width=True)
        st.caption("Proporsi label berubah: L1 → L2 sebesar 9,56% (448), L2 → L3 sebesar 9,78% (458), dan L1 → L3 sebesar 12,32% (577 komentar).")

    st.divider()
    g3, g4 = st.columns(2)
    with g3:
        df_vid_melt = DF_VIDEO.melt(id_vars="Video", value_vars=["Negatif", "Netral", "Positif"], var_name="Sentimen", value_name="Jumlah")
        fig_vid = px.bar(
            df_vid_melt, x="Video", y="Jumlah", color="Sentimen", barmode="stack",
            color_discrete_map={"Negatif": "#DC2626", "Netral": "#D97706", "Positif": "#16A34A"},
            title="Distribusi Sentimen per Video Sumber (V1, V2, V3)",
        )
        st.plotly_chart(fig_vid, use_container_width=True)

    with g4:
        fig_sens = px.bar(
            DF_SENS, x="Kelompok", y="Macro-F1", color="Model", barmode="group", text_auto=".4f",
            color_discrete_map={"TF-IDF + SVM Polinomial": "#1D4ED8", "IndoBERT-FT + SVM Sigmoid": "#EA580C"},
            title="Analisis Sensitivitas: Kinerja Data Uji V1 vs V2–V3",
        )
        fig_sens.update_yaxes(range=[0.60, 0.80])
        st.plotly_chart(fig_sens, use_container_width=True)
        st.caption("Pada kelompok video minoritas V2–V3 (n=198), IndoBERT-FT + SVM Sigmoid sedikit melampaui Macro-F1 TF-IDF (0,7234 vs 0,7222).")

    st.divider()
    st.subheader("Kata Leksikon InSet Paling Sering Muncul (Top 10 per Polaritas)")
    k_neg, k_pos = st.columns(2)
    with k_neg:
        sub_n = DF_TOP_KATA[DF_TOP_KATA["Polaritas"] == "Negatif"].sort_values("Frekuensi")
        fig_kn = px.bar(sub_n, x="Frekuensi", y="Kata", orientation="h", text="Frekuensi",
                        color_discrete_sequence=["#DC2626"], title="Top 10 Kata Polaritas Negatif")
        st.plotly_chart(fig_kn, use_container_width=True)
    with k_pos:
        sub_p = DF_TOP_KATA[DF_TOP_KATA["Polaritas"] == "Positif"].sort_values("Frekuensi")
        fig_kp = px.bar(sub_p, x="Frekuensi", y="Kata", orientation="h", text="Frekuensi",
                        color_discrete_sequence=["#16A34A"], title="Top 10 Kata Polaritas Positif")
        st.plotly_chart(fig_kp, use_container_width=True)


# ==============================================================================
# TAB 4 — HASIL EVALUASI & UJI HIPOTESIS (v8)
# ==============================================================================
with tab4:
    st.subheader("Perbandingan Macro-F1 Validasi Silang 5×5 (Parameter Bawaan vs Optuna-TPE)")
    fig_cv = px.bar(
        DF_CV5X5,
        x="Kernel",
        y="Mean",
        error_y="SD",
        color="Varian",
        facet_col="Representasi",
        barmode="group",
        color_discrete_map={"Parameter bawaan": "#EA580C", "Optuna-TPE": "#2563EB"},
        labels={"Mean": "Macro-F1 (rata-rata CV 5×5)", "Kernel": ""},
    )
    fig_cv.update_yaxes(range=[0.45, 0.76])
    fig_cv.update_layout(height=420, legend=dict(orientation="h", y=1.14, x=0.35))
    st.plotly_chart(fig_cv, use_container_width=True)

    st.subheader("Evaluasi Akhir pada Data Uji (n = 937, Bootstrap 1.000×)")
    st.dataframe(
        DF_TEST_V8.style.format({
            "Akurasi": "{:.4f}", "Macro-F1": "{:.4f}",
            "F1 Negatif": "{:.4f}", "F1 Netral": "{:.4f}", "F1 Positif": "{:.4f}",
        }),
        use_container_width=True,
        hide_index=True,
    )
    st.caption("★ = kernel terbaik tiap representasi yang dipilih berdasarkan CV 5×5 (bukan data uji).")

    st.subheader("Ringkasan Uji Hipotesis (H1–H4)")
    st.dataframe(DF_HYP, use_container_width=True, hide_index=True)

    with st.expander("Perbandingan Tambahan: IndoBERTweet Frozen (v6) vs IndoBERT Fine-Tuned (v8)"):
        df_cmp = pd.DataFrame([
            {"Versi": "v6 — IndoBERTweet Frozen", "Kernel Terbaik Transformer": "RBF", "CV 5×5 Macro-F1": 0.5793, "Uji Macro-F1": 0.6086, "Akurasi Uji": "62,01%", "Selisih vs TF-IDF": "+0,1191 (Signifikan)", "Trial Linear Tidak Konvergen": "39 / 144 (27,08%)"},
            {"Versi": "v8 — IndoBERT Fine-Tuned", "Kernel Terbaik Transformer": "Sigmoid", "CV 5×5 Macro-F1": 0.6599, "Uji Macro-F1": 0.6977, "Akurasi Uji": "71,61%", "Selisih vs TF-IDF": "+0,0308 (Tidak signifikan)", "Trial Linear Tidak Konvergen": "0 / 161 (0,00%)"},
        ])
        st.dataframe(df_cmp, use_container_width=True, hide_index=True)
