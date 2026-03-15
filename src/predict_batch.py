
import argparse
import os
import pandas as pd
import joblib
from utils import ensure_dir, ts, join_title_body

def main():
    ap = argparse.ArgumentParser(description="Batch inference on hotel reviews CSV")
    ap.add_argument("--input", required=True, help="Path to CSV with columns: id, title, body")
    ap.add_argument("--outdir", default="predictions", help="Output folder")
    ap.add_argument("--dept_model", default="models/department_clf.joblib", help="Department model pipeline")
    ap.add_argument("--sent_model", default="models/sentiment_clf.joblib", help="Sentiment model pipeline")
    ap.add_argument("--encoding", default="utf-8", help="CSV encoding")
    args = ap.parse_args()

    ensure_dir(args.outdir)

    dept_pipe = joblib.load(args.dept_model)
    sent_pipe = joblib.load(args.sent_model)

    df = pd.read_csv(args.input, encoding=args.encoding)

    needed = {"id", "title", "body"}
    if not needed.issubset(set(df.columns)):
        missing = needed.difference(set(df.columns))
        raise ValueError(f"Mancano colonne obbligatorie: {missing}")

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

    outfile = os.path.join(args.outdir, f"predictions_{ts()}.csv")
    out.to_csv(outfile, index=False, encoding="utf-8")
    print(f"[OK] Salvato: {outfile}")

if __name__ == "__main__":
    main()
