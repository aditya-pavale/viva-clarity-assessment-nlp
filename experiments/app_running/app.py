import streamlit as st
import numpy as np
import pandas as pd

from sklearn.neighbors import NeighborhoodComponentsAnalysis
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sentence_transformers import SentenceTransformer
import gensim.downloader as api

# ============================================================
# CONFIG
# ============================================================

BERT_XLSX    = "student_teacher_with_bert.xlsx"
MPNET_XLSX   = "student_teacher_with_mpnet.xlsx"
ROBERTA_XLSX = "student_teacher_with_roberta.xlsx"
GLOVE_XLSX   = "student_teacher_with_glove.xlsx"

# Use relatively light sentence-transformer models
EMBED_CONFIG = {
    "BERT": {
        "file": BERT_XLSX,
        "prefix": "bert_",
        "dim": 768,
        # use a 768-dim BERT sentence model
        "st_model": "sentence-transformers/bert-base-nli-mean-tokens",
        "desc": "768-dim BERT sentence embeddings",
        "best_model": "MLP",
    },
    "RoBERTa": {
        "file": ROBERTA_XLSX,
        "prefix": "roberta_",
        "dim": 1024,
        # use a 1024-dim RoBERTa model
        "st_model": "sentence-transformers/stsb-roberta-large",
        "desc": "1024-dim RoBERTa sentence embeddings",
        "best_model": "STACKING",
    },
    "MPNet": {
        "file": MPNET_XLSX,
        "prefix": "mpnet_",
        "dim": 768,
        # already 768-dim, so this one was fine
        "st_model": "sentence-transformers/all-mpnet-base-v2",
        "desc": "768-dim MPNet sentence embeddings",
        "best_model": "STACKING",
    },
    "GloVe": {
        "file": GLOVE_XLSX,
        "prefix": "glove_",
        "dim": 300,
        "glove_name": "glove-wiki-gigaword-300",
        "desc": "300-dim GloVe word vectors (static)",
        "best_model": "RF",
    },
}


CLARITY_TEXT = {
    1: "1 – Low clarity (vague / incomplete answer)",
    2: "2 – Medium clarity (partially correct, missing detail)",
    3: "3 – High clarity (clear, complete and well-structured)",
}

# ============================================================
# LIGHTWEIGHT CACHING HELPERS (no Streamlit "Running ..." log)
# ============================================================

def get_sentence_model(embedding_name: str, model_name: str):
    key = f"sent_model_{embedding_name}"
    if key not in st.session_state:
        st.session_state[key] = SentenceTransformer(model_name)
    return st.session_state[key]

def get_glove_model(glove_name: str):
    key = f"glove_model_{glove_name}"
    if key not in st.session_state:
        st.session_state[key] = api.load(glove_name)
    return st.session_state[key]

@st.cache_resource
def load_dataset(embedding_name: str):
    cfg = EMBED_CONFIG[embedding_name]
    df = pd.read_excel(cfg["file"])
    target_col = "Label"
    emb_cols = [c for c in df.columns if c.startswith(cfg["prefix"])]

    X = df[emb_cols].values
    y = df[target_col].values

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    return X, y_enc, le

def build_best_model(embedding_name: str):
    best = EMBED_CONFIG[embedding_name]["best_model"]

    if best == "MLP":
        return MLPClassifier(
            hidden_layer_sizes=(100, 50),
            activation="tanh",
            learning_rate="constant",
            max_iter=500,
            random_state=42,
        )

    if best == "RF":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=1,
            random_state=42,
        )

    if best == "STACKING":
        base_estimators = [
            ("lr",  LogisticRegression(max_iter=1000, C=10, solver="lbfgs")),
            ("svm", SVC(probability=True, C=10, kernel="rbf", random_state=42)),
            ("rf",  RandomForestClassifier(
                n_estimators=200, max_depth=10, min_samples_split=5,
                min_samples_leaf=1, random_state=42
            )),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(100, 50),
                activation="tanh",
                learning_rate="constant",
                max_iter=500,
                random_state=42,
            )),
            ("knn", KNeighborsClassifier(n_neighbors=14, weights="distance")),
        ]
        final_estimator = RandomForestClassifier(
            n_estimators=200, max_depth=5, random_state=42
        )
        return StackingClassifier(
            estimators=base_estimators,
            final_estimator=final_estimator,
            cv=5,
        )

    return LogisticRegression(max_iter=1000)

@st.cache_resource
def train_pipeline(embedding_name: str):
    """
    Train NCA + StandardScaler + best model pipeline for the selected embedding.
    Uses the precomputed Excel embeddings. Training happens once per embedding.
    """
    X, y_enc, le = load_dataset(embedding_name)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    nca = NeighborhoodComponentsAnalysis(n_components=2, random_state=42)
    X_train_nca = nca.fit_transform(X_train, y_train)
    X_test_nca = nca.transform(X_test)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_nca)
    X_test_scaled = scaler.transform(X_test_nca)

    model = build_best_model(embedding_name)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    # Refit on all data for deployment
    X_all_nca = nca.fit_transform(X, y_enc)
    scaler = StandardScaler()
    X_all_scaled = scaler.fit_transform(X_all_nca)
    model.fit(X_all_scaled, y_enc)

    metrics = {
        "test_accuracy": acc,
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
    }

    return nca, scaler, model, le, metrics

# ============================================================
# EMBEDDING FUNCTIONS FOR USER INPUT
# ============================================================

def get_embedding_vector(text: str, embedding_name: str) -> np.ndarray:
    cfg = EMBED_CONFIG[embedding_name]

    if embedding_name == "GloVe":
        glove = get_glove_model(cfg["glove_name"])
        tokens = [t.lower() for t in text.split()]
        vecs = [glove[w] for w in tokens if w in glove]
        if not vecs:
            emb = np.zeros(cfg["dim"], dtype=np.float32)
        else:
            emb = np.mean(vecs, axis=0)
        return emb.reshape(1, -1)

    model = get_sentence_model(embedding_name, cfg["st_model"])
    emb = model.encode([text], normalize_embeddings=False)[0]
    return emb.reshape(1, -1)

def predict_clarity(text: str, embedding_name: str, status_container=None):
    if status_container is not None:
        status_container.update(label=f"{embedding_name}: preparing classifier...", state="running")
    nca, scaler, model, le, metrics = train_pipeline(embedding_name)

    if status_container is not None:
        status_container.write("Encoding viva answer...")
    emb = get_embedding_vector(text, embedding_name)

    if status_container is not None:
        status_container.write("Running clarity prediction...")
    X_nca = nca.transform(emb)
    X_scaled = scaler.transform(X_nca)

    proba = model.predict_proba(X_scaled)[0]
    pred_idx = np.argmax(proba)
    pred_label = int(le.inverse_transform([pred_idx])[0])

    if status_container is not None:
        status_container.update(label=f"{embedding_name}: assessment complete", state="complete")

    return pred_label, proba, le.classes_, metrics

# ============================================================
# STREAMLIT UI – Apple-style login look + upgraded loading UX
# ============================================================

st.set_page_config(
    page_title="Clarity Assessment in Viva Answers",
    layout="centered"
)

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top, #1f2933 0, #050608 55%, #000000 100%);
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", system-ui, sans-serif;
        color: #f5f5f7;
    }
    header {visibility: hidden;}
    .block-container {
        padding-top: 3rem;
        padding-bottom: 3rem;
        max-width: 520px;
        margin: 0 auto;
    }
    .apple-card {
        background: rgba(15, 15, 20, 0.72);
        border-radius: 26px;
        padding: 32px 34px 30px 34px;
        border: 1px solid rgba(255,255,255,0.12);
        box-shadow: 0 28px 60px rgba(0,0,0,0.7);
        backdrop-filter: blur(28px);
    }
    .apple-title {
        font-size: 24px;
        font-weight: 600;
        text-align: center;
        margin-bottom: 4px;
        color: #f5f5f7;
    }
    .apple-subtitle {
        font-size: 13px;
        text-align: center;
        color: #a1a1a6;
        margin-bottom: 26px;
    }
    .apple-footer {
        margin-top: 26px;
        font-size: 11px;
        color: #8e8e93;
        text-align: center;
    }
    .stTextArea textarea {
        border-radius: 16px !important;
        background: rgba(28, 28, 34, 0.95) !important;
        color: #f5f5f7 !important;
        border: 1px solid rgba(255,255,255,0.16) !important;
    }
    .stSelectbox div[data-baseweb="select"] > div {
        border-radius: 999px !important;
        background: rgba(28, 28, 34, 0.95) !important;
        border: 1px solid rgba(255,255,255,0.16) !important;
    }
    .stButton > button {
        width: 100%;
        border-radius: 999px;
        padding: 0.55rem 1.2rem;
        border: none;
        background: linear-gradient(135deg, #0071e3, #2997ff);
        color: #ffffff;
        font-weight: 600;
        font-size: 14px;
        letter-spacing: 0.02em;
        box-shadow: 0 10px 24px rgba(0, 113, 227, 0.55);
    }
    .stButton > button:hover {
        filter: brightness(1.08);
        box-shadow: 0 14px 32px rgba(0, 113, 227, 0.75);
    }
    .result-title {
        font-size: 14px;
        font-weight: 600;
        margin-top: 16px;
        margin-bottom: 4px;
    }
    .result-badge {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 999px;
        background: rgba(72, 199, 116, 0.18);
        border: 1px solid rgba(48, 209, 88, 0.65);
        font-size: 13px;
        color: #4cd964;
        margin-bottom: 4px;
    }
    .metric-row {
        display: flex;
        gap: 16px;
        margin-top: 10px;
        margin-bottom: 2px;
    }
    .metric-pill {
        flex: 1;
        padding: 6px 10px;
        border-radius: 14px;
        background: rgba(44, 44, 50, 0.95);
        border: 1px solid rgba(99, 99, 102, 0.5);
        font-size: 12px;
        color: #f5f5f7;
        text-align: center;
    }
    .metric-pill span {
        display: block;
        font-size: 11px;
        color: #a1a1a6;
        margin-top: 2px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header card
st.markdown(
    """
    <div class="apple-card">
        <div class="apple-logo"></div>
        <div class="apple-title">Clarity Assessment</div>
        <div class="apple-subtitle">
            Viva answer scoring using transformer embeddings & classic ML.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Main interaction card
with st.container():
    st.markdown("<div class='apple-card'>", unsafe_allow_html=True)

    embedding_choice = st.selectbox(
        "Embedding",
        ["BERT", "RoBERTa", "MPNet", "GloVe"],
        help="The selected embedding decides which trained pipeline is used.",
    )
    st.caption(EMBED_CONFIG[embedding_choice]["desc"])

    st.markdown("<div style='height: 6px'></div>", unsafe_allow_html=True)

    user_text = st.text_area(
        "Student's viva answer",
        height=140,
        placeholder="Type or paste the student's viva answer here...",
    )

    run = st.button("Assess Clarity")

    if run:
        if not user_text.strip():
            st.warning("Please enter an answer before running the assessment.")
        else:
            # New step-by-step status widget (instead of plain spinner)
            with st.status(
                f"Running {embedding_choice}-based clarity assessment...",
                expanded=True,
            ) as status:
                status.write("Preparing pipeline (NCA + classifier)...")
                label, proba, classes, metrics = predict_clarity(
                    user_text, embedding_choice, status_container=status
                )

            st.markdown("<div class='result-title'>Predicted clarity</div>", unsafe_allow_html=True)
            st.markdown(
                f"<div class='result-badge'>{CLARITY_TEXT.get(label, str(label))}</div>",
                unsafe_allow_html=True,
            )

            st.markdown("<div class='result-title'>Confidence</div>", unsafe_allow_html=True)
            prob_str = ", ".join(
                [f"Class {int(c)}: {p:.3f}" for c, p in zip(classes, proba)]
            )
            st.write(prob_str)

            st.markdown("<div class='result-title'>Model performance (held-out test)</div>", unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="metric-row">
                    <div class="metric-pill">
                        {metrics['test_accuracy']:.3f}
                        <span>Accuracy</span>
                    </div>
                    <div class="metric-pill">
                        {metrics['macro_f1']:.3f}
                        <span>Macro F1</span>
                    </div>
                    <div class="metric-pill">
                        {metrics['weighted_f1']:.3f}
                        <span>Weighted F1</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.caption(
                f"Pipeline: {embedding_choice} embeddings → NCA (2D) → StandardScaler "
                f"→ best model from research ({EMBED_CONFIG[embedding_choice]['best_model']})."
            )

    st.markdown(
        """
        <div class="apple-footer">
            Clarity Assessment in Viva Answers · NLP + NCA + Classical ML<br/>
            Based on transformer embeddings (BERT, RoBERTa, MPNet) and GloVe.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("</div>", unsafe_allow_html=True)
