# Hotel Reviews Triage — PW20

Prototipo che ho realizzato per **smistare le recensioni alberghiere** verso il **reparto competente** (Housekeeping, Reception, Food & Beverage) e stimare la **polarità** (*positive* / *negative*). Ho volutamente privilegiato una pipeline **interpretabile e riproducibile**: **TF‑IDF (1,2) + LogisticRegression**. L’interfaccia è in **Streamlit** (predizione singola + batch CSV).

---

## Versione avanzata (cloud‑native)

Oltre alla versione base (aderente alla traccia), ho sviluppato una **versione avanzata** in cui ho portato il progetto in ottica **Cloud / Infrastructure & Platform Engineering** (Kubernetes/OpenShift):

- **Repo advanced**: https://github.com/leoneleonardo03/pw20-hotel-reviews-advanced
- **Docker image (pubblica)**: `docker.io/leoneleonardogh03/pw20-hotel-reviews-advanced:v1.0.0-advanced`

La versione advanced introduce: **soglie di confidenza**, etichetta **incerto**, **fallback** opzionale sul reparto, containerizzazione **Docker** e deploy ripetibile su **Kubernetes** (PVC, ConfigMap, Service/Ingress TLS).

---

## Caratteristiche principali

- Dataset sintetico in italiano, **400 righe bilanciate** (`data/reviews_synth.csv`), schema: `id,title,body,department,sentiment`.
- Rappresentazione: TF‑IDF con `ngram_range=(1,2)` e `strip_accents='unicode'`.
- Modello: Logistic Regression — multi‑classe (reparto) e binaria (polarità).
- Valutazione: split 80/20 con stratificazione; accuracy e F1 macro; figure essenziali (matrice di confusione, F1 per classe).
- UI: Streamlit con predizione singola e batch (upload CSV), download risultati e salvataggio in `predictions/`.
- Riproducibilità: seed fissato, dipendenze minime, modelli serializzati (`joblib`), comandi documentati.

---

## Struttura del progetto

```
pw20-hotel-reviews/
├─ README.md
├─ requirements.txt
├─ .gitignore
├─ data/
│  └─ reviews_synth.csv
├─ models/
│  ├─ department_clf.joblib
│  └─ sentiment_clf.joblib
├─ reports/
│  ├─ metrics_summary.json
│  ├─ figures/
│  │  ├─ cm_department_clf.png
│  │  ├─ f1bar_department_clf.png
│  │  ├─ cm_sentiment_clf.png
│  │  └─ f1bar_sentiment_clf.png
│  └─ Leone_Leonardo_Danilo_0312401871.docx
├─ predictions/           # output batch (CSV) generati dalla UI/CLI
└─ src/
   ├─ app.py              # UI Streamlit (singolo + batch)
   ├─ predict_batch.py    # inferenza batch da CLI
   ├─ train_models.py     # training + metriche + figure + modelli .joblib
   └─ utils.py            # utility comuni (timestamp, path, join titolo+testo)
```

---

## Requisiti

- Python 3.11+
- Nessun requisito GPU.
- (Consigliato) Editor: VS Code.
- (Linux/WSL/macOS) assicurarsi di avere `pip` e `venv`.

---

## Setup & Avvio (Linux / WSL / macOS)

Posizionarsi nella root del progetto e creare un virtual env:

```bash
cd /percorso-alla-root/pw20-hotel-reviews

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Avvio UI Streamlit (il port‑forward su WSL/VS Code è automatico):

```bash
python -m streamlit run src/app.py
```

- Predizione singola: inserire Titolo + Testo → vedere reparto e polarità con confidenze.
- Batch CSV: caricare un file con colonne `id,title,body` in UTF‑8 → output salvato in `predictions/predictions_<timestamp>.csv` (scaricabile dalla UI).

Inferenza batch da CLI (senza UI):

```bash
python src/predict_batch.py --input data/reviews_synth.csv
```

(Opzionale) Training completo:

```bash
python src/train_models.py
```

Aggiorna: `models/*.joblib`, `reports/figures/*.png`, `reports/metrics_summary.json`.

---

## Setup & Avvio (Windows)

Aprire PowerShell nella root del progetto:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Avvio UI:

```powershell
python -m streamlit run src/app.py
```

Batch da CLI:

```powershell
python src\predict_batch.py --input dataeviews_synth.csv
```

(Opzionale) Training:

```powershell
python src	rain_models.py
```

Se PowerShell blocca l’attivazione del venv: eseguire una sola volta
`Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`, poi riaprire la shell e lanciare `.venv\Scripts\Activate.ps1`.

---

## Note sui dati & encoding

- Il dataset è sintetico e UTF‑8 (`data/reviews_synth.csv`).
- Se si caricano CSV esterni in batch, usare UTF‑8 e le colonne esatte `id,title,body` (case‑sensitive).
- Se si ottiene `UnicodeDecodeError` in upload: ri‑salvare il CSV in UTF‑8 (senza BOM) e riprovare.

---

## Troubleshooting rapido

- La UI non si apre → copiare nel browser l’URL che Streamlit stampa (di solito http://localhost:8501).
- `streamlit: command not found` → il venv non è attivo; rilanciare `source .venv/bin/activate` (Linux/WSL/macOS) o `.venv\Scripts\Activate.ps1` (Windows), poi `python -m streamlit run src/app.py`.
- Porta occupata → Streamlit userà 8502/8503; l’URL corretto è sempre stampato in console.
- Colonne mancanti in batch → usare esattamente `id,title,body`.
- Modelli non "Pipeline" → rigenerare con `python src/train_models.py`.

---

## Perché TF‑IDF + Logistic Regression (in breve)

- Interpretabile: decisioni motivabili leggendo pesi e feature.
- Leggero e riproducibile: tempi di addestramento/inferenza ridotti, nessuna dipendenza “pesante”.
- Adeguato a testi brevi (recensioni sintetiche, lessico tematico) con ngram (1,2) per catturare collocazioni utili.

---

## Autore

Leone Leonardo Danilo
