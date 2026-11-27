import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    roc_auc_score,
)


# ==========================================
# 1. YOUDEN J THRESHOLD
# ==========================================

def determine_threshold(
    calibration_results
):
    """
    Kalibrasyon verileri uzerinden
    Youden J indeksini maksimum yapan
    tespit esigini belirler.
    """

    y_true = np.array([
        row["true_label"]
        for row in calibration_results
    ])

    y_scores = np.array([
        row["detection_score"]
        for row in calibration_results
    ])

    if not np.isfinite(y_scores).all():

        raise ValueError(
            "Gecersiz kalibrasyon skoru."
        )

    if not (
        (y_scores >= 0)
        & (y_scores <= 1)
    ).all():

        raise ValueError(
            "Tespit skorlari 0-1 araliginda olmali."
        )

    fpr, tpr, thresholds = roc_curve(
        y_true,
        y_scores,
        drop_intermediate=False
    )

    youden_scores = tpr - fpr

    thresholds = thresholds.copy()

    thresholds[
        ~np.isfinite(thresholds)
    ] = np.nextafter(1.0, np.inf)

    max_youden = np.max(
        youden_scores
    )

    candidate_indices = np.flatnonzero(
        np.isclose(
            youden_scores,
            max_youden
        )
    )

    # Esit Youden J degerinde
    # daha dusuk FPR tercih edilir.
    best_index = min(
        candidate_indices,
        key=lambda i: (
            fpr[i],
            -thresholds[i]
        )
    )

    threshold = float(
        thresholds[best_index]
    )

    return {
        "threshold": threshold,

        "youden_j": float(
            youden_scores[best_index]
        ),

        "calibration_tpr": float(
            tpr[best_index]
        ),

        "calibration_fpr": float(
            fpr[best_index]
        ),

        "calibration_auc": float(
            roc_auc_score(
                y_true,
                y_scores
            )
        ),
    }


# ==========================================
# 2. COVER / STEGO CLASSIFICATION
# ==========================================

def classify_image(
    detection_score,
    threshold
):
    """Tespit skorunu esige gore cover (0) veya stego (1) olarak siniflandirir."""

    return int(
        detection_score >= threshold
    )


# ==========================================
# 3. CONFUSION MATRIX VE METRIKLER
# ==========================================

def calculate_classification_metrics(
    rows
):
    """Cover / stego siniflandirma metriklerini hesaplar."""

    y_true = [
        row["true_label"]
        for row in rows
    ]

    y_pred = [
        row["predicted_label"]
        for row in rows
    ]

    y_scores = [
        row["detection_score"]
        for row in rows
    ]

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    tn = int(tn)
    fp = int(fp)
    fn = int(fn)
    tp = int(tp)

    if tn + fp == 0 or tp + fn == 0:

        raise ValueError(
            "Her iki sinif da bulunmalidir."
        )

    tpr = tp / (tp + fn)

    fpr = fp / (fp + tn)

    tnr = tn / (tn + fp)

    fnr = fn / (fn + tp)

    return {
        "total_samples": len(rows),

        "cover_count": tn + fp,

        "stego_count": tp + fn,

        "tn": tn,

        "fp": fp,

        "fn": fn,

        "tp": tp,

        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "f1_score": f1_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "detection_rate": tpr,

        "false_positive_rate": fpr,

        "true_negative_rate": tnr,

        "false_negative_rate": fnr,

        "balanced_accuracy": (
            (tpr + tnr) / 2
        ),

        "roc_auc": roc_auc_score(
            y_true,
            y_scores
        ),

        "mean_cover_score": float(
            np.mean([
                row["detection_score"]
                for row in rows
                if row["true_label"] == 0
            ])
        ),

        "mean_stego_score": float(
            np.mean([
                row["detection_score"]
                for row in rows
                if row["true_label"] == 1
            ])
        ),
    }
