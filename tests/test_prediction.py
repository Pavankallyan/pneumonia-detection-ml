import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from prediction import (
    CLASS_NAMES,
    format_percent,
    label_for_index,
    predicted_index,
    summarize_prediction,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_class_names_match_committed_config():
    config = json.loads((REPO_ROOT / "models" / "config.json").read_text())
    assert list(CLASS_NAMES) == config["class_names"]
    assert config["class_to_idx"] == {"NORMAL": 0, "PNEUMONIA": 1}


def test_label_for_index():
    assert label_for_index(0) == "NORMAL"
    assert label_for_index(1) == "PNEUMONIA"


def test_label_for_index_rejects_out_of_range():
    for bad in (-1, 2):
        with pytest.raises(ValueError):
            label_for_index(bad)


def test_predicted_index_pneumonia():
    assert predicted_index([0.03, 0.97]) == 1


def test_predicted_index_normal():
    assert predicted_index([0.82, 0.18]) == 0


def test_predicted_index_tie_returns_first():
    # Matches torch.argmax, which the app used before this extraction.
    assert predicted_index([0.5, 0.5]) == 0


def test_predicted_index_rejects_wrong_length():
    for bad in ([], [1.0], [0.2, 0.3, 0.5]):
        with pytest.raises(ValueError):
            predicted_index(bad)


def test_predicted_index_rejects_out_of_range_values():
    for bad in ([-0.1, 1.1], [1.2, -0.2]):
        with pytest.raises(ValueError):
            predicted_index(bad)


def test_predicted_index_rejects_non_normalized():
    with pytest.raises(ValueError):
        predicted_index([0.2, 0.2])


def test_format_percent():
    assert format_percent(0.0) == "0.0%"
    assert format_percent(0.1234) == "12.3%"
    assert format_percent(0.97) == "97.0%"
    assert format_percent(1.0) == "100.0%"


def test_format_percent_rejects_out_of_range():
    for bad in (-0.01, 1.01):
        with pytest.raises(ValueError):
            format_percent(bad)


def test_summarize_prediction_pneumonia():
    assert summarize_prediction([0.03, 0.97]) == {
        "index": 1,
        "label": "PNEUMONIA",
        "confidence_percent": 97.0,
        "normal_percent": "3.0%",
        "pneumonia_percent": "97.0%",
    }


def test_summarize_prediction_normal():
    summary = summarize_prediction([0.82, 0.18])
    assert summary["index"] == 0
    assert summary["label"] == "NORMAL"
    assert summary["confidence_percent"] == pytest.approx(82.0)
    assert summary["normal_percent"] == "82.0%"
    assert summary["pneumonia_percent"] == "18.0%"
