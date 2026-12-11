# NISG 311 Grievance Intelligence

A reproducible AI/ML portfolio project that routes a citizen-service grievance to the
most likely responsible agency. It uses text classification, a held-out test set,
baseline comparison, and an intuitive Streamlit demo.

## Important context

This project uses **New York City's public 311 Service Requests** data. It is **not**
Indian government data and is not an official NISG, India, or municipal system.
The dataset demonstrates the citizen-service triage pattern; terminology, agency
codes, borough names, policies, and response processes are US/NYC-specific.

The model predicts an agency from a short complaint description. It is a
decision-support classifier, not an emergency routing system. Confidence does not
represent legal or operational certainty, and data may contain reporting bias,
historical patterns, incomplete fields, and label noise.

## Dataset and provenance

- Source: NYC Open Data
- Dataset: **311 Service Requests from 2020 to Present**
- Dataset ID: `erm2-nwe9`
- Official CSV: https://data.cityofnewyork.us/resource/erm2-nwe9.csv
- License page: https://opendata.cityofnyc.org/overview/#terms
- Acquisition: bounded, recent records; 8,000 by default
- Kept fields: unique key, dates, agency, agency name, complaint type, descriptor,
  borough, status
- Removed: address, coordinates, and other unnecessary location identifiers
- Privacy: no personal or address fields are retained

`data/PROVENANCE.json` records source, download parameters, record counts, and a
SHA-256 hash when official data is used.

### Real sample or transparent fallback

`data/processed/nyc_311_sample.csv` is checked in only after an official download
succeeds. `data/processed/nyc_311_clean.csv` contains the cleaned bounded training
set. These files contain real source records and must not be described as Indian
government data.

If the official endpoint is unavailable, run:

```powershell
py src/acquire.py --fallback-demo
```

This creates a synthetic fallback explicitly labeled in `data/PROVENANCE.json`.
The fallback is for UI and pipeline testing only, never presented as authentic
311 data.

## Setup and run

Windows PowerShell:

```powershell
cd nisg-311-grievance-intelligence
py -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
py -m pip install -r requirements.txt
py src/acquire.py --limit 8000
py src/train.py
py -m streamlit run src/app.py
```

Open the URL printed by Streamlit, typically `http://localhost:8501`.

To keep setup reproducible with the provided environment, a virtual environment is
recommended but not required.

## Reproducibility commands

```powershell
# Official data (bounded to 10,000 maximum)
py src/acquire.py --limit 8000

# Training with 80/20 stratified held-out split and random seed 42
py src/train.py

# Tests
py -m pytest -q

# Direct sample training
py src/acquire.py --limit 100
py src/train.py
```

## Architecture

```text
NYC Open Data CSV
        |
        v
bounded acquisition -> field whitelist -> text cleaning
        |
        v
complaint_type + descriptor
        |
        v
TF-IDF (1-2 grams) -> balanced Logistic Regression
        |
        v
held-out metrics + model + confusion matrix + Streamlit UI
```

The acquisition script avoids address and coordinate fields. The training pipeline
uses a stratified 80/20 split and compares a majority-class baseline against
TF-IDF + Logistic Regression.

## Evaluation

`reports/metrics.json` contains accuracy, macro F1, weighted F1, per-class values,
and the held-out row counts. `reports/confusion_matrix.png` visualizes where the
router confuses agencies.

The baseline and model metrics must be evaluated together. The real-data model may
have strong performance for frequent service categories and weaker performance for
sparse or ambiguous classes.

## Resume bullets

- Built a reproducible citizen-grievance routing pipeline using NYC Open Data,
  bounded acquisition, data provenance, TF-IDF features, and Logistic Regression.
- Evaluated a held-out test set against a majority-class baseline using accuracy,
  macro F1, weighted F1, and a confusion matrix.
- Delivered a validated Streamlit decision-support application with model
  artifacts, tests, setup instructions, privacy controls, and transparent fallback
  behavior.

## Interview talking points

1. **What is the modeling target?** Agency routing based on complaint text.
2. **Why this baseline?** It exposes whether the learned model beats a trivial
   most-common-class prediction.
3. **Why stratified splitting?** It preserves class proportions in a multi-class
   test set.
4. **Why TF-IDF + Logistic Regression?** It is fast, reproducible, explainable,
   and a strong text baseline for short descriptions.
5. **What are the limitations?** US/NYC context, reporting bias, class imbalance,
   misspellings, and ambiguous categories.
6. **How is this production-safe?** It is a demo; it is not used for emergency or
   final service decisions, and predictions include operator-review guidance.
7. **How is privacy handled?** The pipeline retains only selected public operational
   fields and deliberately removes addresses and coordinates.

## Project structure

- `src/acquire.py`: bounded official download and cleaning
- `src/train.py`: baseline, model training, evaluation, and artifacts
- `src/app.py`: local Streamlit application
- `tests/test_pipeline.py`: data, artifact, provenance, and privacy checks
- `data/`: raw, cleaned, and sample datasets plus provenance
- `models/`: saved scikit-learn pipeline
- `reports/`: metrics and confusion matrix
