"""Pure prediction helpers for the Streamlit app.

Kept free of torch/streamlit imports so the label, confidence, and
formatting logic in ``app.py`` can be unit-tested with the standard
library alone (the same reason CI only installs pytest).

Class order matches ``models/config.json``: index 0 is NORMAL and
index 1 is PNEUMONIA.
"""

from __future__ import annotations

from collections.abc import Sequence

CLASS_NAMES = ("NORMAL", "PNEUMONIA")


def label_for_index(index: int) -> str:
    """Return the class label for a model output index."""
    if index not in range(len(CLASS_NAMES)):
        raise ValueError(f"class index {index} out of range for {CLASS_NAMES}")
    return CLASS_NAMES[index]


def _validate(probabilities: Sequence[float]) -> list[float]:
    probs = [float(p) for p in probabilities]
    if len(probs) != len(CLASS_NAMES):
        raise ValueError(
            f"expected {len(CLASS_NAMES)} probabilities, got {len(probs)}"
        )
    if any(p < 0.0 or p > 1.0 for p in probs):
        raise ValueError(f"probabilities must be within [0, 1]: {probs}")
    if abs(sum(probs) - 1.0) > 0.01:
        raise ValueError(f"probabilities should sum to ~1.0: {probs}")
    return probs


def predicted_index(probabilities: Sequence[float]) -> int:
    """Return the index of the most probable class (first wins ties)."""
    probs = _validate(probabilities)
    return max(range(len(probs)), key=probs.__getitem__)


def format_percent(probability: float) -> str:
    """Format a probability as a one-decimal percentage, e.g. ``"97.0%"``."""
    if probability < 0.0 or probability > 1.0:
        raise ValueError(f"probability must be within [0, 1]: {probability}")
    return f"{probability * 100:.1f}%"


def summarize_prediction(probabilities: Sequence[float]) -> dict:
    """Summarize a two-class softmax output for display in the app.

    Returns the predicted index/label, its confidence as a percentage,
    and the formatted per-class percentages shown as metrics.
    """
    probs = _validate(probabilities)
    index = predicted_index(probs)
    return {
        "index": index,
        "label": label_for_index(index),
        "confidence_percent": probs[index] * 100,
        "normal_percent": format_percent(probs[0]),
        "pneumonia_percent": format_percent(probs[1]),
    }
