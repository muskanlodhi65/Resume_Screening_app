# app.py
"""
GreenVision ATS Analyzer — Final runnable version
- Dark neon-green theme, white headings/placeholders
- Upload resume: PDF/TXT/PNG/JPG/JPEG (OCR via pytesseract)
- Paste/upload Job Description (JD)
- Stylish visuals: donut ATS chart, gradient bars
- Category prediction (TF-IDF + OneVsRest KNN) with per-category similarity
- Skill extraction, missing skills, short resume summary
- Downloadable PDF report
"""

import streamlit as st
import pandas as pd
import numpy as np
import re
import io
import os
import pickle
import base64
from pathlib import Path
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import cm

from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import cosine_similarity

import nltk
nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

import pdfplumber
from PIL import Image
import pytesseract
from matplotlib.backends.backend_pdf import PdfPages

# If Tesseract binary isn't on PATH, uncomment and set the correct path:
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ---------------------------
# Page + CSS (neon green, dark)
# ---------------------------
st.set_page_config(page_title="GreenVision ATS Analyzer", layout="wide", initial_sidebar_state="expanded")
st.markdown(
    """
<style>
:root{ --bg:#060d0c; --white:#ffffff; --neon1:#18ff8e; --neon2:#06b64b; --muted:#9aa7bf; }
body { background-color: var(--bg); color: var(--white); }
.block-container{ padding:18px 26px; }

h1,h2,h3,h4,h5,h6 { color: var(--black) !important; }

/* Inputs and placeholders */
.stTextArea>div>div>textarea, .stTextInput>div>div>input, .stFileUploader>div {
  background: #042219 !important;
  color: var(--white) !important;
  border-radius: 8px !important;
  padding: 8px;
}
textarea::placeholder, input::placeholder { color: var(--white) !important; opacity:0.9; }

/* file uploader text color */
.stFileUploader p, .stFileUploader label { color: var(--white) !important; }

/* buttons */
.stButton>button {
  background: linear-gradient(90deg, var(--neon1), var(--neon2)) !important;
  color: #00210a !important; font-weight:600; border-radius:10px !important; padding:8px 12px;
}

/* cards */
.card { background: linear-gradient(180deg,#06221b,#041211); border-radius:12px; padding:14px; box-shadow:0 12px 30px rgba(0,0,0,0.6); color:#e6fff0; }

.small-muted { color: var(--muted); font-size:12px; }

/* ensure textarea clickable above overlays */
div[data-testid="stTextArea"] > div { pointer-events: auto !important; position: relative !important; z-index: 9999 !important; }
textarea { z-index: 9999 !important; position: relative !important; }
</style>
""",
    unsafe_allow_html=True,
)

STOPWORDS = set(stopwords.words("english"))

# ---------------------------
# Helpers: extraction & cleaning
# ---------------------------
def extract_text_from_pdf(file_bytes: bytes) -> str:
    out = ""
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for p in pdf.pages:
                out += (p.extract_text() or "") + "\n"
    except Exception:
        try:
            out = file_bytes.decode("utf-8", errors="ignore")
        except Exception:
            out = ""
    return out


def extract_text_from_image(file_bytes: bytes) -> str:
    try:
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        txt = pytesseract.image_to_string(img)
        return txt
    except Exception:
        return ""


def read_text_file(file_bytes: bytes) -> str:
    try:
        return file_bytes.decode("utf-8")
    except Exception:
        return file_bytes.decode("latin-1", errors="ignore")


def clean_text(txt: str) -> str:
    """Clean text safely — fixed regex to avoid bad character ranges."""
    if not isinstance(txt, str):
        return ""
    txt = re.sub(r"http\S+", " ", txt)
    txt = re.sub(r"\S+@\S+", " ", txt)
    # keep letters, numbers, common punctuation, whitespace and hyphen
    txt = re.sub(r"[^0-9A-Za-z\n\.,;:()&%#/\s\-]", " ", txt)
    txt = re.sub(r"\r\n|\r|\n", " ", txt)
    txt = re.sub(r"\s+", " ", txt)
    return txt.strip().lower()


def top_tokens(text: str, n=30):
    tokens = re.findall(r"\w{2,}", (text or "").lower())
    tokens = [t for t in tokens if t not in STOPWORDS]
    freq = Counter(tokens)
    return [w for w, _ in freq.most_common(n)]


def short_summary(resume_text: str, n_sent=3):
    sents = re.split(r"(?<=[.!?])\s+", (resume_text or "").strip())
    picks = [s for s in sents if len(s.split()) > 4][:n_sent]
    return " ".join(picks) if picks else (resume_text[:200] if resume_text else "")


# ---------------------------
# ATS compute & utilities
# ---------------------------
def compute_ats_score(resume_text: str, jd_text: str, top_k_keywords=30):
    resume_clean = clean_text(resume_text)
    jd_clean = clean_text(jd_text)

    has_email = bool(re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", resume_text))
    has_phone = bool(re.search(r"\b(\+?\d{10,15})\b", re.sub(r"\s+", "", resume_text)))
    contact_score = 1.0 if (has_email or has_phone) else 0.0

    headings = ["education", "experience", "skills", "projects", "certificat", "summary"]
    headings_found = sum(1 for h in headings if h in resume_clean)
    formatting_score = min(1.0, headings_found / 3.0)

    jd_terms = top_tokens(jd_clean, n=top_k_keywords)
    resume_terms = set(top_tokens(resume_clean, n=1000))
    keywords_found = [t for t in jd_terms if t in resume_terms]
    keyword_coverage = len(keywords_found) / max(1, len(jd_terms))

    tf = TfidfVectorizer(stop_words="english")
    try:
        vecs = tf.fit_transform([resume_clean, jd_clean])
        cos = float(cosine_similarity(vecs[0], vecs[1])[0][0])
    except Exception:
        cos = 0.0

    wc = len(re.findall(r"\w+", resume_clean))
    if wc < 100:
        length_score = 0.35
    elif wc < 300:
        length_score = 0.65
    elif wc < 800:
        length_score = 1.0
    else:
        length_score = 0.85

    combined = 0.45 * cos + 0.30 * keyword_coverage + 0.15 * contact_score + 0.10 * formatting_score
    combined_pct = round(max(0, min(1, combined)) * 100, 2)
    missing = [t for t in jd_terms if t not in resume_terms]

    return {
        "cosine_similarity": round(cos, 3),
        "keyword_coverage": round(keyword_coverage, 3),
        "contact_score": int(contact_score),
        "formatting_score": round(formatting_score, 3),
        "length_score": round(length_score, 3),
        "combined_percent": combined_pct,
        "keywords_jd_top": jd_terms,
        "keywords_found": keywords_found,
        "missing_skills": missing,
        "resume_word_count": wc,
    }


# ---------------------------
# Model helpers: train/load
# ---------------------------
@st.cache_data(show_spinner=False)
def load_dataset(path_or_file):
    if hasattr(path_or_file, "read"):
        try:
            return pd.read_csv(path_or_file)
        except Exception:
            path_or_file.seek(0)
            return pd.read_csv(path_or_file)
    else:
        return pd.read_csv(path_or_file)


@st.cache_resource(show_spinner=False)
def train_model(df: pd.DataFrame):
    df = df.dropna(subset=["Resume", "Category"]).reset_index(drop=True)
    if "Cleaned_Resume" not in df.columns:
        df["Cleaned_Resume"] = df["Resume"].astype(str).apply(clean_text)
    le = LabelEncoder()
    y = le.fit_transform(df["Category"])
    tfidf = TfidfVectorizer(stop_words="english", max_features=20000, ngram_range=(1, 2))
    X = tfidf.fit_transform(df["Cleaned_Resume"])
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.18, random_state=42, stratify=y)
    except Exception:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.18, random_state=42)
    clf = OneVsRestClassifier(KNeighborsClassifier(n_neighbors=5, n_jobs=-1))
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    centroids = {}
    for cat in df["Category"].unique():
        docs = df.loc[df["Category"] == cat, "Cleaned_Resume"].astype(str).tolist()
        if not docs:
            continue
        M = tfidf.transform(docs)
        centroids[cat] = M.mean(axis=0)
    return {"model": clf, "tfidf": tfidf, "le": le, "accuracy": acc, "df": df, "centroids": centroids}


# ---------------------------
# Sidebar: dataset & model controls
# ---------------------------
st.sidebar.title("Model & Dataset")
dataset_path = st.sidebar.text_input("Local dataset (.csv)", value=r"C:\Users\Dell\Downloads\UpdatedResumeDataSet.csv.zip")
upload_dataset = st.sidebar.file_uploader("Or upload dataset (.csv)", type=["csv", "zip"])
retrain = st.sidebar.button("Retrain model")

MODEL_PKL = Path("clf.pkl")
TFIDF_PKL = Path("tfidf.pkl")
LE_PKL = Path("le.pkl")
CENT_PKL = Path("centroids.pkl")
model_artifacts = None
df_loaded = None

if upload_dataset is not None:
    try:
        df_loaded = load_dataset(upload_dataset)
        st.sidebar.success(f"Uploaded: {df_loaded.shape[0]} rows")
    except Exception as e:
        st.sidebar.error("Upload failed: " + str(e))
else:
    if os.path.exists(dataset_path):
        try:
            df_loaded = load_dataset(dataset_path)
            st.sidebar.success(f"Loaded: {df_loaded.shape[0]} rows")
        except Exception as e:
            st.sidebar.error("Failed to load: " + str(e))

if retrain:
    if df_loaded is None:
        st.sidebar.error("No dataset to train.")
    else:
        with st.spinner("Retraining model..."):
            try:
                model_artifacts = train_model(df_loaded)
                pickle.dump(model_artifacts["model"], open(MODEL_PKL, "wb"))
                pickle.dump(model_artifacts["tfidf"], open(TFIDF_PKL, "wb"))
                pickle.dump(model_artifacts["le"], open(LE_PKL, "wb"))
                try:
                    pickle.dump(model_artifacts.get("centroids", {}), open(CENT_PKL, "wb"))
                except Exception:
                    pass
                st.sidebar.success(f"Retrained & saved. Acc={model_artifacts['accuracy']:.3f}")
            except Exception as e:
                st.sidebar.error("Retrain failed: " + str(e))

# Load saved model if present
if model_artifacts is None and MODEL_PKL.exists() and TFIDF_PKL.exists() and LE_PKL.exists():
    try:
        clf = pickle.load(open(MODEL_PKL, "rb"))
        tfidf = pickle.load(open(TFIDF_PKL, "rb"))
        le = pickle.load(open(LE_PKL, "rb"))
        centroids = None
        if CENT_PKL.exists():
            try:
                centroids = pickle.load(open(CENT_PKL, "rb"))
            except Exception:
                centroids = None
        model_artifacts = {"model": clf, "tfidf": tfidf, "le": le, "accuracy": None, "df": df_loaded, "centroids": centroids}
        st.sidebar.success("Loaded saved model.")
    except Exception as e:
        st.sidebar.error("Load saved model failed: " + str(e))

# Auto-train if dataset present and no model
if model_artifacts is None and df_loaded is not None:
    with st.spinner("Training model automatically..."):
        try:
            model_artifacts = train_model(df_loaded)
            pickle.dump(model_artifacts["model"], open(MODEL_PKL, "wb"))
            pickle.dump(model_artifacts["tfidf"], open(TFIDF_PKL, "wb"))
            pickle.dump(model_artifacts["le"], open(LE_PKL, "wb"))
            try:
                pickle.dump(model_artifacts.get("centroids", {}), open(CENT_PKL, "wb"))
            except Exception:
                pass
            st.sidebar.success(f"Model trained & saved. Acc={model_artifacts['accuracy']:.3f}")
        except Exception as e:
            st.sidebar.error("Auto-train failed: " + str(e))


# ---------------------------
# Main UI
# ---------------------------
st.title(" GreenVision ATS Analyzer — Professional Resume Review")

col_left, col_right = st.columns([2.5, 1])

with col_left:
    st.markdown("<h3 style='color:white;'>Upload Resume</h3>", unsafe_allow_html=True)
    uploaded = st.file_uploader("Drop PDF / TXT / IMG (PNG, JPG, JPEG)", type=["pdf", "txt", "png", "jpg", "jpeg"])
    st.markdown("<h3 style='color:white;'>Job Description (JD)</h3>", unsafe_allow_html=True)

    # JD textarea (clickable and visible)
    jd_text = st.text_area(
        "Paste JD here (or upload below)",
        height=160,
        placeholder="e.g. Python, ML, SQL, PowerBI...",
        key="jd_area"
    )

    jd_upload = st.file_uploader("Optional: Upload JD (txt/pdf)", type=["txt", "pdf"], key="jd_up")

    if jd_upload is not None and not jd_text.strip():
        jb = jd_upload.read()
        jd_text = extract_text_from_pdf(jb) if jd_upload.name.lower().endswith(".pdf") else read_text_file(jb)

    report_bytes = None

    if uploaded is not None:
        raw = uploaded.read()
        name = uploaded.name.lower()
        resume_text = ""
        if name.endswith(".pdf"):
            resume_text = extract_text_from_pdf(raw)
        elif name.endswith(".txt"):
            resume_text = read_text_file(raw)
        else:
            resume_text = extract_text_from_image(raw)

        if len(resume_text.strip()) < 6:
            st.warning("Could not extract text. If image-based, ensure Tesseract installed and image quality is good.")
        else:
            st.markdown("<h4 style='color:white;'>Resume preview</h4>", unsafe_allow_html=True)
            st.write(clean_text(resume_text)[:900] + " ...")

            if jd_text.strip():
                st.markdown("<h4 style='color:white;'>JD preview</h4>", unsafe_allow_html=True)
                st.write(clean_text(jd_text)[:700] + " ...")
            else:
                st.info("Paste/upload a Job Description to compute ATS matching.")

            # ATS analysis & visuals
            st.markdown("<h3 style='color:white;'>ATS Match & Suggestions</h3>", unsafe_allow_html=True)

            if jd_text.strip():
                with st.spinner("Analyzing resume vs JD..."):
                    ats = compute_ats_score(resume_text, jd_text, top_k_keywords=40)

                ats_pct = int(ats["combined_percent"])

                # donut chart
                fig, ax = plt.subplots(figsize=(3.2, 3.2), facecolor="#060d0c")
                ax.pie([ats_pct, 100 - ats_pct], colors=["#19c97b", "#073727"], startangle=90,
                       wedgeprops=dict(width=0.36, edgecolor="white"))
                ax.text(0, 0, f"{ats_pct}%", ha="center", va="center", color="white", fontsize=18, fontweight="bold")
                ax.set(aspect="equal")
                st.pyplot(fig)

                # animated progress
                prog = st.progress(0)
                for i in range(0, ats_pct + 1, max(1, ats_pct // 12 or 1)):
                    prog.progress(min(i, ats_pct))

                st.write("Cosine similarity:", ats["cosine_similarity"])
                st.write("Keyword coverage:", ats["keyword_coverage"])
                st.write("Resume word count:", ats["resume_word_count"])

                st.markdown("<h4 style='color:white;'>Top missing skills from JD</h4>", unsafe_allow_html=True)
                if ats["missing_skills"]:
                    st.write(ats["missing_skills"][:40])
                else:
                    st.success("No major missing top-JD keywords found.")

                st.markdown("<h4 style='color:white;'>Keywords Found (from JD)</h4>", unsafe_allow_html=True)
                st.write(ats["keywords_found"][:50])

                # stylish gradient bars for keywords
                kw = ats["keywords_jd_top"][:20]
                flags = np.array([1 if k in ats["keywords_found"] else 0 for k in kw])
                fig2, ax2 = plt.subplots(figsize=(8, 4), facecolor="#060d0c")
                y = np.arange(len(kw))
                cmap = cm.get_cmap("Greens")
                colors = [cmap(0.55 + 0.4 * (i / len(kw))) if flags[i] else (0.45, 0.45, 0.45, 0.6) for i in range(len(kw))]
                ax2.barh(y, flags, color=colors, edgecolor="white", height=0.6)
                ax2.set_yticks(y)
                ax2.set_yticklabels(kw, color="white")
                ax2.set_xticks([0, 1])
                ax2.set_xticklabels(["No", "Yes"], color="white")
                ax2.invert_yaxis()
                ax2.set_xlim(-0.05, 1.05)
                ax2.spines["left"].set_color("white")
                ax2.spines["bottom"].set_color("white")
                ax2.tick_params(colors="white")
                ax2.set_xlabel("Present in Resume (Yes/No)", color="white")
                st.pyplot(fig2)
            else:
                st.info("Provide JD to compute ATS match and visuals.")

            # Category prediction & similarity (for uploaded resume only)
            st.markdown("<h3 style='color:white;'>Category Prediction & Similarity</h3>", unsafe_allow_html=True)
            if model_artifacts is not None:
                try:
                    model = model_artifacts["model"]
                    tfidf = model_artifacts["tfidf"]
                    le = model_artifacts["le"]
                    centroids = model_artifacts.get("centroids", None)
                    vec = tfidf.transform([clean_text(resume_text)])
                    pred = model.predict(vec)[0]
                    try:
                        pred_label = le.inverse_transform([int(pred)])[0]
                    except Exception:
                        pred_label = str(pred)
                    st.success(f"Predicted Category: {pred_label}")
                    if model_artifacts.get("accuracy") is not None:
                        st.caption(f"Model test accuracy: {model_artifacts['accuracy']:.3f}")

                    if centroids:
                        sims = {}
                        for cat, cent in centroids.items():
                            try:
                                sim = float(cosine_similarity(vec, cent)[0][0])
                            except Exception:
                                try:
                                    cent_arr = np.asarray(cent).reshape(-1)
                                    sim = float(cosine_similarity(vec.toarray(), cent_arr.reshape(1, -1))[0][0])
                                except Exception:
                                    sim = 0.0
                            sims[cat] = sim
                        ser = pd.Series(sims).sort_values(ascending=False)
                        topk = ser.head(6)
                        fig3, ax3 = plt.subplots(figsize=(7, 3.5), facecolor="#060d0c")
                        norm = (topk - topk.min()) / (topk.max() - topk.min() + 1e-9)
                        cmap2 = cm.get_cmap("Greens")
                        colors = [cmap2(0.4 + 0.5 * float(v)) for v in norm]
                        ax3.barh(topk.index[::-1], topk.values[::-1], color=colors, edgecolor="white")
                        ax3.set_xlabel("Similarity (cosine)", color="white")
                        ax3.tick_params(colors="white")
                        ax3.spines["left"].set_color("white")
                        ax3.spines["bottom"].set_color("white")
                        ax3.set_xlim(0, 1)
                        st.pyplot(fig3)
                    else:
                        st.info("Centroids not available. Retrain model to enable per-category visualization.")
                except Exception as e:
                    st.error("Prediction failed: " + str(e))
            else:
                st.info("No trained model loaded. Upload dataset or retrain in the sidebar.")

            # quick AI-like summary
            st.markdown("<h3 style='color:white;'>Quick Summary</h3>", unsafe_allow_html=True)
            st.write(short_summary(resume_text, n_sent=3))

            # PDF report generation if JD present
            if jd_text.strip():
                buf = io.BytesIO()
                with PdfPages(buf) as pdf:
                    # page 1: summary
                    figA = plt.figure(figsize=(8.27, 11.69), facecolor="#060d0c")
                    plt.axis("off")
                    text = (
                        f"GreenVision ATS Report\n\nATS Score: {ats['combined_percent']}%\nCosine: {ats['cosine_similarity']}\n"
                        f"Keyword coverage: {ats['keyword_coverage']}\n\nMissing skills:\n"
                        + ", ".join(ats["missing_skills"][:50])
                    )
                    plt.text(0.01, 0.99, text, color="white", fontsize=11, va="top")
                    pdf.savefig(figA, bbox_inches="tight", facecolor=figA.get_facecolor())
                    plt.close(figA)

                    # page 2: donut
                    figB, axB = plt.subplots(figsize=(6, 6), facecolor="#060d0c")
                    axB.pie([ats_pct, 100 - ats_pct], colors=["#19c97b", "#073727"], startangle=90, wedgeprops=dict(width=0.36, edgecolor="white"))
                    axB.text(0, 0, f"{ats_pct}%", ha="center", va="center", color="white", fontsize=18)
                    axB.set(aspect="equal")
                    pdf.savefig(figB, bbox_inches="tight", facecolor=figB.get_facecolor())
                    plt.close(figB)

                buf.seek(0)
                report_bytes = buf.read()
                b64 = base64.b64encode(report_bytes).decode()
                href = f'<a href="data:application/octet-stream;base64,{b64}" download="greenviz_ats_report.pdf">⬇️ Download PDF report</a>'
                st.markdown(href, unsafe_allow_html=True)

with col_right:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("### Quick Actions")
    if MODEL_PKL.exists() and TFIDF_PKL.exists() and LE_PKL.exists():
        st.download_button("⬇️ Download model (clf.pkl)", data=open(MODEL_PKL, "rb").read(), file_name="clf.pkl")
        st.download_button("⬇️ Download vectorizer (tfidf.pkl)", data=open(TFIDF_PKL, "rb").read(), file_name="tfidf.pkl")
        st.download_button("⬇️ Download label encoder (le.pkl)", data=open(LE_PKL, "rb").read(), file_name="le.pkl")
        if CENT_PKL.exists():
            st.download_button("⬇️ Download centroids", data=open(CENT_PKL, "rb").read(), file_name="centroids.pkl")
    else:
        st.write("No saved model files found. Train model in sidebar.")
    st.markdown("---")
    st.markdown("### Dataset info")
    if df_loaded is not None:
        st.write(f"Rows: {df_loaded.shape[0]}")
        if "Category" in df_loaded.columns:
            st.write("Unique categories:", df_loaded["Category"].nunique())
    else:
        st.write("No dataset loaded.")
    st.markdown("</div>", unsafe_allow_html=True)

# Dataset samples display (safe)
st.markdown("---")
st.header("Dataset Samples (if available)")
df_vis = None
if model_artifacts is not None and model_artifacts.get("df") is not None:
    df_vis = model_artifacts["df"].copy()
elif df_loaded is not None:
    df_vis = df_loaded.copy()

if df_vis is not None:
    if "Cleaned_Resume" not in df_vis.columns and "Resume" in df_vis.columns:
        df_vis["Cleaned_Resume"] = df_vis["Resume"].astype(str).apply(clean_text)
    n = min(6, len(df_vis))
    if n > 0 and "Category" in df_vis.columns:
        st.dataframe(df_vis[["Category", "Cleaned_Resume"]].sample(n).reset_index(drop=True))
    else:
        st.info("No sample rows to display.")
else:
    st.info("Upload dataset in sidebar to see samples.")
