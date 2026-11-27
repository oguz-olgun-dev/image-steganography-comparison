import numpy as np
import pytest

from src.steganalysis.classifier import (
    determine_threshold,
    classify_image,
    calculate_classification_metrics,
)

from src.utils.paths import (
    STEGO_DIR,
    get_stego_path,
)


# ==========================================
# 1. THRESHOLD TESTLERI
# ==========================================

def test_determine_threshold_perfect_separation():

    calibration = [
        {"true_label": 0, "detection_score": 0.1},
        {"true_label": 0, "detection_score": 0.2},
        {"true_label": 1, "detection_score": 0.6},
        {"true_label": 1, "detection_score": 0.8},
    ]

    result = determine_threshold(calibration)

    assert result["threshold"] == pytest.approx(0.6)
    assert result["youden_j"] == 1.0
    assert result["calibration_tpr"] == 1.0
    assert result["calibration_fpr"] == 0.0
    assert result["calibration_auc"] == 1.0


def test_determine_threshold_tie():

    # Butun skorlar ayni: J = 0. Dusuk FPR secilir.
    calibration = [
        {"true_label": 0, "detection_score": 0.5},
        {"true_label": 1, "detection_score": 0.5},
    ]

    result = determine_threshold(calibration)

    assert result["threshold"] == np.nextafter(1.0, np.inf)
    assert result["youden_j"] == 0.0
    assert result["calibration_fpr"] == 0.0
    assert result["calibration_tpr"] == 0.0
    assert result["calibration_auc"] == 0.5


@pytest.mark.parametrize("score", [np.nan, np.inf, -0.1, 1.1])
def test_determine_threshold_invalid_score(score):

    calibration = [
        {"true_label": 0, "detection_score": 0.1},
        {"true_label": 1, "detection_score": score},
    ]

    with pytest.raises(ValueError):
        determine_threshold(calibration)


# ==========================================
# 2. SINIFLANDIRMA TESTLERI
# ==========================================

@pytest.mark.parametrize(
    "score, expected_label",
    [
        (0.4, 0),
        (0.5, 1),
        (0.6, 1),
    ]
)
def test_classify_image(score, expected_label):

    assert classify_image(
        detection_score=score,
        threshold=0.5
    ) == expected_label


def test_classification_metrics_known_values():

    rows = [
        {"true_label": 0, "predicted_label": 0, "detection_score": 0.1},
        {"true_label": 0, "predicted_label": 1, "detection_score": 0.6},
        {"true_label": 1, "predicted_label": 0, "detection_score": 0.4},
        {"true_label": 1, "predicted_label": 1, "detection_score": 0.9},
    ]

    result = calculate_classification_metrics(rows)

    assert result["total_samples"] == 4
    assert result["cover_count"] == 2
    assert result["stego_count"] == 2

    for key in ("tn", "fp", "fn", "tp"):
        assert result[key] == 1

    for key in (
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "detection_rate",
        "false_positive_rate",
        "true_negative_rate",
        "false_negative_rate",
        "balanced_accuracy",
    ):
        assert result[key] == pytest.approx(0.5)

    assert result["roc_auc"] == pytest.approx(0.75)
    assert result["mean_cover_score"] == pytest.approx(0.35)
    assert result["mean_stego_score"] == pytest.approx(0.65)


def test_classification_metrics_no_positive_predictions():

    rows = [
        {"true_label": 0, "predicted_label": 0, "detection_score": 0.1},
        {"true_label": 1, "predicted_label": 0, "detection_score": 0.2},
    ]

    result = calculate_classification_metrics(rows)

    assert result["accuracy"] == 0.5
    assert result["precision"] == 0.0
    assert result["f1_score"] == 0.0
    assert result["detection_rate"] == 0.0
    assert result["false_positive_rate"] == 0.0
    assert result["roc_auc"] == 1.0


def test_classification_metrics_missing_class():

    rows = [
        {"true_label": 0, "predicted_label": 0, "detection_score": 0.1},
    ]

    with pytest.raises(ValueError):
        calculate_classification_metrics(rows)


# ==========================================
# 3. STEGO DOSYA YOLU TESTLERI
# ==========================================

@pytest.mark.parametrize(
    "method, relative_path",
    [
        ("LSB", "LSB/normal/0.2bpp/1.pgm"),
        ("DCT", "DCT/0.2bpp/1.pgm"),
        ("DWT", "DWT/0.2bpp/1.pgm"),
    ]
)
def test_get_stego_path(method, relative_path):

    result = get_stego_path(
        method=method,
        target_bpp=0.2,
        image_name="1.pgm"
    )

    assert result == STEGO_DIR / relative_path


def test_get_stego_path_unknown_method():

    with pytest.raises(ValueError):
        get_stego_path("UNKNOWN", 0.2, "1.pgm")
