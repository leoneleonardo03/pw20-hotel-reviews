
import streamlit as st
import pandas as pd
import joblib
from utils import ensure_dir, ts, join_title_body
import os
import io

st.set_page_config(page_title="Hotel Reviews Triage", page_icon="🏨", layout="centered")

@st.cache_resource
def load_models():
    dept_pipe = joblib.load("models/department_clf.joblib")
    sent_pipe = joblib.load("models/sentiment_clf.joblib")
    return dept_pipe, sent_pipe

dept_pipe, sent_pipe = load_models()

st.title("Smistamento recensioni & Analisi del tono")
st.markdown("Predice **reparto** e **polarità** a partire da **titolo + testo**.")

st.header("Predizione singola")
col1, col2 = st.columns(2)
with col1:
    title_in = st.text_input("Titolo", value="", placeholder="Es. Camera pulita e personale cortese")
with col2:
    body_in = st.text_area("Testo", value="", height=120, placeholder="Es. Check-in rapido, ma la colazione non era all'altezza")

if st.button("Esegui predizione", type="primary", use_container_width=True):
    if not title_in.strip() and not body_in.strip():
        st.warning("Inserire almeno il titolo o il testo.")
    else:
        text = (title_in.strip() + " " + body_in.strip()).strip()
        dept_pred = dept_pipe.predict([text])[0]
        dept_proba = dept_pipe.predict_proba([text]).max()
        sent_pred = sent_pipe.predict([text])[0]
        sent_proba = sent_pipe.predict_proba([text]).max()

        st.success("Predizione eseguita.")
        st.metric("Reparto proposto", dept_pred)
        st.metric("Polarità stimata", sent_pred)
        st.caption(f"Confidenza reparto: {dept_proba:.3f} • confidenza polarità: {sent_proba:.3f}")

st.header("Predizione batch da CSV")
st.write("Il file deve contenere le colonne **id, title, body** (UTF-8).")
up = st.file_uploader("Carica CSV", type=["csv"])
if up is not None:
    try:
        df = pd.read_csv(up, encoding="utf-8")
    except UnicodeDecodeError:
        st.error("Codifica non UTF-8. Convertire il file in UTF-8 e ricaricarlo.")
        df = None

    if df is not None:
        needed = {"id", "title", "body"}
        if not needed.issubset(set(df.columns)):
            missing = needed.difference(set(df.columns))
            st.error(f"Mancano colonne obbligatorie: {missing}")
        else:
            st.dataframe(df.head(5), use_container_width=True)
            if st.button("Esegui batch", use_container_width=True):
                texts = df.apply(lambda r: join_title_body(r, "title", "body"), axis=1)
                dept_pred = dept_pipe.predict(texts)
                dept_proba = dept_pipe.predict_proba(texts).max(axis=1)
                sent_pred = sent_pipe.predict(texts)
                sent_proba = sent_pipe.predict_proba(texts).max(axis=1)

                out = df.copy()
                out["pred_department"] = dept_pred
                out["pred_department_proba"] = dept_proba
                out["pred_sentiment"] = sent_pred
                out["pred_sentiment_proba"] = sent_proba

                ensure_dir("predictions")
                fname = f"predictions/predictions_{ts()}.csv"
                out.to_csv(fname, index=False, encoding="utf-8")

                st.success(f"Completato. File salvato in: `{fname}`")
                buff = io.BytesIO(out.to_csv(index=False).encode("utf-8"))
                st.download_button(
                    label="Scarica il CSV risultati",
                    data=buff,
                    file_name=os.path.basename(fname),
                    mime="text/csv",
                    use_container_width=True
                )
