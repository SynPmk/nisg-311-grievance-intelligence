"""Train and evaluate an interpretable agency-routing text classifier."""

import json
import random
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


SEED = 42


def load_data(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    required = {"text", "agency"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    data = data.dropna(subset=["text", "agency"])
    return data


def train(project_root: Path) -> dict:
    random.seed(SEED)
    data_path = project_root / "data" / "processed" / "nyc_311_clean.csv"
    data = load_data(data_path)

    counts = data["agency"].value_counts()
    eligible = counts[counts >= 5].index
    data = data[data["agency"].isin(eligible)].copy()
    if data["agency"].nunique() < 2:
        raise ValueError("At least two agency classes are needed for training")

    X_train, X_test, y_train, y_test = train_test_split(
        data["text"],
        data["agency"],
        test_size=0.20,
        random_state=SEED,
        stratify=data["agency"],
    )

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_pred = baseline.predict(X_test)

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=30000,
        )),
        ("classifier", LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            random_state=SEED,
        )),
    ])
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    report = classification_report(
        y_test,
        prediction,
        zero_division=0,
        output_dict=True,
    )
    metrics = {
        "random_seed": SEED,
        "test_size": 0.20,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "class_count": int(data["agency"].nunique()),
        "baseline_accuracy": round(float(accuracy_score(y_test, baseline_pred)), 4),
        "baseline_macro_f1": round(float(f1_score(y_test, baseline_pred, average="macro")), 4),
        "model_accuracy": round(float(accuracy_score(y_test, prediction)), 4),
        "model_macro_f1": round(float(f1_score(y_test, prediction, average="macro")), 4),
        "model_weighted_f1": round(float(f1_score(y_test, prediction, average="weighted")), 4),
        "class_rows": counts.loc[eligible].sort_values(ascending=False).to_dict(),
        "classification_report": report,
    }

    models_dir = project_root / "models"
    reports_dir = project_root / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, models_dir / "agency_router.joblib")

    (reports_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        prediction,
        xticks_rotation=45,
        ax=ax,
        cmap="Blues",
        colorbar=False,
    )
    ax.set_title("Held-out agency routing confusion matrix")
    fig.tight_layout()
    fig.savefig(reports_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    return metrics


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    print(json.dumps(train(project_root), indent=2))
