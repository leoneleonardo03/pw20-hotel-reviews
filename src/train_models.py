
import os, json
import pandas as pd
import numpy as np
from utils import ensure_dir, join_title_body
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

RANDOM_STATE = 42

def plot_cm(cm, labels, title, outfile):
    plt.figure(figsize=(5.2,4.6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.title(title); plt.xlabel("Predetto"); plt.ylabel("Reale")
    plt.tight_layout(); plt.savefig(outfile, dpi=150); plt.close()

def plot_f1bars(f1_by_class, labels, title, outfile):
    plt.figure(figsize=(6,3.8))
    sns.barplot(x=labels, y=[f1_by_class.get(lbl, 0.0) for lbl in labels], color="#4C78A8")
    plt.ylim(0,1); plt.ylabel("F1"); plt.title(title)
    plt.tight_layout(); plt.savefig(outfile, dpi=150); plt.close()

def f1_per_class(y_true, y_pred, labels):
    scores = {}
    for lbl in labels:
        y_true_bin = (y_true == lbl).astype(int)
        y_pred_bin = (y_pred == lbl).astype(int)
        scores[lbl] = f1_score(y_true_bin, y_pred_bin, zero_division=0)
    return scores

def main():
    ensure_dir("models"); ensure_dir("reports/figures")

    df = pd.read_csv("data/reviews_synth.csv", encoding="utf-8")
    text = df.apply(lambda r: join_title_body(r, "title", "body"), axis=1)

    # Reparto (multi-classe)
    y_dept = df["department"].astype(str)
    Xtr, Xte, ytr, yte = train_test_split(
        text, y_dept, test_size=0.2, random_state=RANDOM_STATE, stratify=y_dept
    )
    dept_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
        )),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
    ])
    dept_pipe.fit(Xtr, ytr)
    ypred_dept = dept_pipe.predict(Xte)
    acc_dept = accuracy_score(yte, ypred_dept)
    f1m_dept = f1_score(yte, ypred_dept, average="macro")
    labels_dept = sorted(y_dept.unique())
    cm_dept = confusion_matrix(yte, ypred_dept, labels=labels_dept)
    plot_cm(cm_dept, labels_dept, "Matrice di confusione — Reparto", "reports/figures/cm_department_clf.png")
    f1_dept_class = f1_per_class(yte.values, ypred_dept, labels_dept)
    plot_f1bars(f1_dept_class, labels_dept, "F1 per classe — Reparto", "reports/figures/f1bar_department_clf.png")
    joblib.dump(dept_pipe, "models/department_clf.joblib")

    # Polarità (binaria)
    y_sent = df["sentiment"].astype(str)
    Xtr2, Xte2, ytr2, yte2 = train_test_split(
        text, y_sent, test_size=0.2, random_state=RANDOM_STATE, stratify=y_sent
    )
    sent_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
        )),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
    ])
    sent_pipe.fit(Xtr2, ytr2)
    ypred_sent = sent_pipe.predict(Xte2)
    acc_sent = accuracy_score(yte2, ypred_sent)
    f1m_sent = f1_score(yte2, ypred_sent, average="macro")
    labels_sent = sorted(y_sent.unique())
    cm_sent = confusion_matrix(yte2, ypred_sent, labels=labels_sent)
    plot_cm(cm_sent, labels_sent, "Matrice di confusione — Polarità", "reports/figures/cm_sentiment_clf.png")
    f1_sent_class = f1_per_class(yte2.values, ypred_sent, labels_sent)
    plot_f1bars(f1_sent_class, labels_sent, "F1 per classe — Polarità", "reports/figures/f1bar_sentiment_clf.png")
    joblib.dump(sent_pipe, "models/sentiment_clf.joblib")

    summary = {
        "department": {"accuracy": acc_dept, "f1_macro": f1m_dept, "f1_by_class": f1_dept_class},
        "sentiment":  {"accuracy": acc_sent, "f1_macro": f1m_sent, "f1_by_class": f1_sent_class}
    }
    with open("reports/metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("[OK] Training e report generati.")

if __name__ == "__main__":
    main()
