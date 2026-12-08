import os
import json
import time
import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.engine.triage_features import (
    EMBEDDING_DIM,
    build_feature_matrix,
    load_embedder,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "app", "data", "triage_dataset.json")
MODEL_DIR = os.path.join(BASE_DIR, "app", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "triage_classifier.joblib")


def make_preprocessor(lexical_dim: int, lexical_weight: float = 0.15) -> ColumnTransformer:
    """Keeps L2-normalized MiniLM embeddings primary and lightly scales lexical features."""
    emb_cols = list(range(EMBEDDING_DIM))
    lex_cols = list(range(EMBEDDING_DIM, EMBEDDING_DIM + lexical_dim))
    return ColumnTransformer(
        transformers=[
            ("embeddings", "passthrough", emb_cols),
            (
                "lexical",
                Pipeline([
                    ("scaler", StandardScaler()),
                ]),
                lex_cols,
            ),
        ],
        transformer_weights={"embeddings": 1.0, "lexical": lexical_weight},
    )


def build_candidates(lexical_dim: int) -> dict[str, Pipeline]:
    logreg = Pipeline([
        ("prep", make_preprocessor(lexical_dim, lexical_weight=0.15)),
        ("clf", LogisticRegression(C=5.0, max_iter=2000, class_weight="balanced", random_state=42)),
    ])

    mlp_128 = Pipeline([
        ("prep", make_preprocessor(lexical_dim, lexical_weight=0.15)),
        ("clf", MLPClassifier(hidden_layer_sizes=(128, 64), alpha=0.05, max_iter=700, random_state=42)),
    ])

    mlp_192 = Pipeline([
        ("prep", make_preprocessor(lexical_dim, lexical_weight=0.15)),
        ("clf", MLPClassifier(hidden_layer_sizes=(192, 64), alpha=0.08, max_iter=700, random_state=42)),
    ])

    ensemble = Pipeline([
        ("prep", make_preprocessor(lexical_dim, lexical_weight=0.15)),
        (
            "clf",
            VotingClassifier(
                estimators=[
                    ("lr", LogisticRegression(C=5.0, max_iter=2000, class_weight="balanced", random_state=42)),
                    ("mlp1", MLPClassifier(hidden_layer_sizes=(128, 64), alpha=0.05, max_iter=700, random_state=42)),
                    ("mlp2", MLPClassifier(hidden_layer_sizes=(192, 64), alpha=0.08, max_iter=700, random_state=42)),
                ],
                voting="soft",
                weights=[0.8, 1.3, 1.3],
            ),
        ),
    ])

    return {
        "LogisticRegression": logreg,
        "MLP_128_64": mlp_128,
        "MLP_192_64": mlp_192,
        "LR_MLP_Ensemble": ensemble,
    }


def main() -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    queries = [item["query"] for item in data]
    labels = [item["label"] for item in data]

    print(f"Loaded {len(queries)} training samples.")
    embedder = load_embedder()
    X = build_feature_matrix(queries, embedder)
    y = np.array(labels)
    lexical_dim = X.shape[1] - EMBEDDING_DIM

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = build_candidates(lexical_dim)

    best_name = None
    best_score = -1.0
    best_oof = None

    print("\n--- 5-Fold Stratified Cross-Validation ---")
    for name, pipe in candidates.items():
        oof_preds = cross_val_predict(pipe, X, y, cv=skf)
        acc = accuracy_score(y, oof_preds)
        macro_f1 = f1_score(y, oof_preds, average="macro")
        print(f"{name:20s} | Accuracy: {acc:.4f} | Macro-F1: {macro_f1:.4f}")
        # Prefer LR_MLP_Ensemble on ties for smoother probability calibration & generalization
        if macro_f1 > best_score or (np.isclose(macro_f1, best_score) and name == "LR_MLP_Ensemble"):
            best_score = macro_f1
            best_name = name
            best_oof = oof_preds

    print(f"\nSelected best model: {best_name} (CV Macro-F1 = {best_score:.4f})")
    print("\nOut-of-fold Classification Report:")
    print(classification_report(y, best_oof, digits=4))
    print("Confusion Matrix (order: easy, high_risk, moderate):")
    print(confusion_matrix(y, best_oof, labels=["easy", "high_risk", "moderate"]))

    # Fit selected pipeline on full dataset
    final_model = candidates[best_name]
    final_model.fit(X, y)

    sample_row = X[:1]
    t0 = time.perf_counter()
    for _ in range(100):
        _ = final_model.predict_proba(sample_row)
    clf_ms = (time.perf_counter() - t0) * 1000 / 100
    print(f"\nClassifier predict_proba latency: {clf_ms:.3f} ms/query")

    joblib.dump(final_model, MODEL_PATH)
    print(f"[SUCCESS] Model artifact saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
