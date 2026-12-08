import os
import joblib
import numpy as np

from app.core.config import DEFAULT_MAX_BUDGET_USD
from app.core.schemas import ComplexityEstimate
from app.engine.triage_features import (
    EMBEDDING_DIM,
    build_feature_matrix,
    extract_multimodal_flags,
    extract_tool_flags,
    load_embedder,
)

# Path to the serialized ML pipeline trained via train_triage.py
MODEL_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "models", "triage_classifier.joblib")
)

# Load the local CPU embedding model (singleton, prefers local cache)
embedder = load_embedder()

# Load trained triage classifier pipeline
classifier = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


def estimate_complexity(
    query: str,
    has_document: bool = False,
    has_image: bool = False,
    has_audio: bool = False,
) -> ComplexityEstimate:
    """Classifies query difficulty and tool/modality requirements locally on CPU."""
    q_clean = query.strip()
    needs_retrieval, needs_calculator = extract_tool_flags(q_clean)
    needs_vision, needs_audio = extract_multimodal_flags(
        q_clean, has_image=has_image, has_audio=has_audio
    )

    if classifier is not None and q_clean:
        expected_dims = getattr(classifier, "n_features_in_", EMBEDDING_DIM)
        if expected_dims == EMBEDDING_DIM:
            features = embedder.encode(
                [q_clean], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
            )
        else:
            features = build_feature_matrix([q_clean], embedder)

        probs = classifier.predict_proba(features)[0]
        classes = list(classifier.classes_)
        best_idx = int(np.argmax(probs))
        predicted_tier = str(classes[best_idx])
        confidence = float(probs[best_idx])
    else:
        predicted_tier = "moderate"
        confidence = 0.50

    # Calibration & safety guards:
    # 1. Attached documents always require retrieval and at least moderate tier.
    if has_document:
        needs_retrieval = True
        if predicted_tier == "easy":
            predicted_tier = "moderate"

    # 2. Attached images/audio require at least moderate tier.
    if has_image or has_audio:
        if predicted_tier == "easy":
            predicted_tier = "moderate"

    # 3. Queries needing RAG or deterministic math should not route to the trivial tier.
    if (needs_retrieval or needs_calculator) and predicted_tier == "easy":
        predicted_tier = "moderate"

    # 4. Guard against low-confidence under-routing from easy -> moderate.
    if predicted_tier == "easy" and confidence < 0.60:
        predicted_tier = "moderate"

    budget_map = {
        "easy": 0.002,
        "moderate": 0.010,
        "high_risk": DEFAULT_MAX_BUDGET_USD,
    }

    model_label = (
        type(classifier[-1]).__name__
        if classifier is not None and hasattr(classifier, "__getitem__")
        else "FallbackHeuristic"
    )
    return ComplexityEstimate(
        complexity=predicted_tier,
        needs_retrieval=needs_retrieval,
        needs_calculator=needs_calculator,
        needs_vision=needs_vision,
        needs_audio=needs_audio,
        reasoning=f"Classified as '{predicted_tier}' by local {model_label} (p={confidence:.2f}).",
        max_budget_usd=budget_map.get(predicted_tier, 0.010),
    )
