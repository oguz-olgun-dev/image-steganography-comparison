import numpy as np
import pandas as pd

from src.steganalysis.classifier import (
    determine_threshold,
    classify_image,
    calculate_classification_metrics,
)

from src.steganalysis.rs_analysis import (
    analyze_rs,
    DEFAULT_MASK,
)

from src.utils.paths import (
    get_results_dir,
    get_stego_path,
)

from src.utils.dataset import (
    get_bossbase_images,
)

from src.utils.image_io import (
    load_grayscale_image,
)

from src.utils.experiment_helpers import (
    DEFAULT_BPP_VALUES,
)

from src.utils.file_handler import (
    save_results,
)


# ==========================================
# 1. DENEY AYARLARI
# ==========================================

IMAGE_LIMIT = 100

PILOT_MODE = False

PILOT_CALIBRATION_COUNT = 4

PILOT_TEST_COUNT = 6

EXPECTED_CALIBRATION_COUNT = 20

EXPECTED_TEST_COUNT = 80

BPP_VALUES = DEFAULT_BPP_VALUES

METHODS = [
    "LSB",
    "DCT",
    "DWT",
]

RS_MASK = DEFAULT_MASK

CALIBRATION_METHOD = "LSB"


# ==========================================
# 2. DOSYA YOLLARI
# ==========================================

STEGANALYSIS_PATH = get_results_dir(
    "STEGANALYSIS"
)

CHI_SQUARE_SPLIT_CSV = (
    STEGANALYSIS_PATH
    / "CHI_SQUARE"
    / "dataset_split.csv"
)

RESULTS_PATH = (
    STEGANALYSIS_PATH
    / "RS"
)

# Pilot sonuclari ana deneyden ayri tut.
if PILOT_MODE:
    RESULTS_PATH = RESULTS_PATH / "pilot"

RESULTS_PATH.mkdir(
    parents=True,
    exist_ok=True
)


METRICS_CSV = (
    RESULTS_PATH
    / "rs_metrics.csv"
)

SUMMARY_CSV = (
    RESULTS_PATH
    / "rs_summary.csv"
)

CALIBRATION_CSV = (
    RESULTS_PATH
    / "rs_calibration.csv"
)

THRESHOLD_CSV = (
    RESULTS_PATH
    / "rs_threshold.csv"
)

SPLIT_CSV = (
    RESULTS_PATH
    / "dataset_split.csv"
)


# ==========================================
# 3. DATASET SPLIT
# ==========================================

def load_dataset_split(image_files):
    """
    Chi-Square deneyinde kullanilan
    dataset split dosyasini okur.

    Yeni bir rastgele bolme yapilmaz.
    """

    if not CHI_SQUARE_SPLIT_CSV.exists():

        raise FileNotFoundError(
            "Chi-Square dataset split bulunamadi: "
            f"{CHI_SQUARE_SPLIT_CSV}"
        )

    split_df = pd.read_csv(
        CHI_SQUARE_SPLIT_CSV
    )

    required_columns = {
        "image",
        "split",
        "split_seed",
    }

    if not required_columns.issubset(
        split_df.columns
    ):

        raise ValueError(
            "Dataset split sutunlari eksik."
        )

    if len(split_df) != IMAGE_LIMIT:

        raise ValueError(
            "Dataset split goruntu sayisi gecersiz."
        )

    if not split_df["image"].is_unique:

        raise ValueError(
            "Dataset split tekrar eden goruntu iceriyor."
        )

    if not split_df["split"].isin(
        ["calibration", "test"]
    ).all():

        raise ValueError(
            "Gecersiz split etiketi."
        )

    image_lookup = {
        path.name: path
        for path in image_files
    }

    if set(split_df["image"]) != set(image_lookup):

        raise ValueError(
            "Dataset split ile cover goruntuleri "
            "birbiriyle uyusmuyor."
        )

    calibration_df = split_df[
        split_df["split"] == "calibration"
    ]

    test_df = split_df[
        split_df["split"] == "test"
    ]

    if len(calibration_df) != EXPECTED_CALIBRATION_COUNT:

        raise ValueError(
            "Kalibrasyon goruntu sayisi gecersiz."
        )

    if len(test_df) != EXPECTED_TEST_COUNT:

        raise ValueError(
            "Test goruntu sayisi gecersiz."
        )

    # Pilot modunda mevcut kumelerin
    # ilk kayitlari kullanilir.
    if PILOT_MODE:

        calibration_df = calibration_df.head(
            PILOT_CALIBRATION_COUNT
        )

        test_df = test_df.head(
            PILOT_TEST_COUNT
        )

    calibration_images = [
        image_lookup[name]
        for name in calibration_df["image"]
    ]

    test_images = [
        image_lookup[name]
        for name in test_df["image"]
    ]

    used_split = pd.concat(
        [calibration_df, test_df],
        ignore_index=True
    )

    return (
        calibration_images,
        test_images,
        used_split
    )



# ==========================================
# 4. RS GORUNTU ANALIZI
# ==========================================

def analyze_image(
    image_path,
    method,
    target_bpp,
    true_label,
    split
):

    image = load_grayscale_image(
        image_path
    )

    analysis = analyze_rs(
        image,
        mask=RS_MASK
    )

    row = {
        "image": image_path.name,

        "method": method,

        "target_bpp": target_bpp,

        "split": split,

        "true_label": true_label,

        "image_type": (
            "stego"
            if true_label == 1
            else "cover"
        ),
    }

    row.update(analysis)

    return row


# ==========================================
# 5. KALIBRASYON VERILERI
# ==========================================

def collect_calibration_results(calibration_images):

    results = []

    for image_path in calibration_images:

        for target_bpp in BPP_VALUES:

            stego_path = get_stego_path(
                CALIBRATION_METHOD,
                target_bpp,
                image_path.name
            )

            if not stego_path.exists():

                raise FileNotFoundError(
                    "Calibration stego missing: "
                    f"{stego_path}"
                )

            cover_row = analyze_image(
                image_path,
                CALIBRATION_METHOD,
                target_bpp,
                true_label=0,
                split="calibration"
            )

            stego_row = analyze_image(
                stego_path,
                CALIBRATION_METHOD,
                target_bpp,
                true_label=1,
                split="calibration"
            )

            results.extend([
                cover_row,
                stego_row,
            ])

            print(
                f"Calibration | "
                f"{image_path.name} | "
                f"BPP: {target_bpp} | "
                f"Cover: "
                f"{cover_row['detection_score']:.6f} | "
                f"Stego: "
                f"{stego_row['detection_score']:.6f}",
                flush=True
            )

    return results



# ==========================================
# 6. TEST VERILERI
# ==========================================

def collect_test_results(
    test_images,
    threshold
):

    results = []

    for method in METHODS:

        for target_bpp in BPP_VALUES:

            print(
                f"\nMethod: {method} | "
                f"BPP: {target_bpp}",
                flush=True
            )

            for image_path in test_images:

                stego_path = get_stego_path(
                    method,
                    target_bpp,
                    image_path.name
                )

                # Stego eksikse cover da
                # degerlendirme disinda kalir.
                if not stego_path.exists():

                    print(
                        f"  {image_path.name} | "
                        f"MISSING STEGO",
                        flush=True
                    )

                    continue

                cover_row = analyze_image(
                    image_path,
                    method,
                    target_bpp,
                    true_label=0,
                    split="test"
                )

                stego_row = analyze_image(
                    stego_path,
                    method,
                    target_bpp,
                    true_label=1,
                    split="test"
                )

                for row in (
                    cover_row,
                    stego_row
                ):

                    predicted_label = classify_image(
                        row["detection_score"],
                        threshold
                    )

                    row["threshold"] = threshold

                    row["predicted_label"] = (
                        predicted_label
                    )

                    row["correct_prediction"] = (
                        predicted_label
                        == row["true_label"]
                    )

                    results.append(row)

                print(
                    f"  {image_path.name} | "
                    f"Cover score: "
                    f"{cover_row['detection_score']:.6f} | "
                    f"Stego score: "
                    f"{stego_row['detection_score']:.6f} | "
                    f"Predicted: "
                    f"{cover_row['predicted_label']}/"
                    f"{stego_row['predicted_label']}",
                    flush=True
                )

    return results


# ==========================================
# 7. RS EK ISTATISTIKLERI
# ==========================================

def calculate_rs_statistics(rows):

    cover_rows = [
        row
        for row in rows
        if row["true_label"] == 0
    ]

    stego_rows = [
        row
        for row in rows
        if row["true_label"] == 1
    ]

    output = {}

    for label, selected_rows in [
        ("cover", cover_rows),
        ("stego", stego_rows),
    ]:

        # ==================================
        # REGULAR / SINGULAR / UNUSABLE
        # ==================================

        for metric in [
            "r_m",
            "s_m",
            "u_m",
            "r_minus_m",
            "s_minus_m",
            "u_minus_m",
            "regular_difference",
            "singular_difference",
        ]:

            output[
                f"mean_{label}_{metric}"
            ] = float(
                np.mean([
                    row[metric]
                    for row in selected_rows
                ])
            )

        # ==================================
        # PAYLOAD ESTIMATION
        # ==================================

        all_payloads = [
            row["estimated_payload"]
            for row in selected_rows
        ]

        finite_payloads = [
            payload
            for payload in all_payloads
            if payload is not None
            and np.isfinite(payload)
        ]

        valid_payloads = [
            payload
            for payload in finite_payloads
            if 0 <= payload <= 1
        ]

        out_of_range_count = (
            len(finite_payloads)
            - len(valid_payloads)
        )

        undefined_count = (
            len(all_payloads)
            - len(finite_payloads)
        )

        output[
            f"{label}_payload_finite_count"
        ] = len(finite_payloads)

        output[
            f"{label}_payload_valid_count"
        ] = len(valid_payloads)

        output[
            f"{label}_payload_out_of_range_count"
        ] = out_of_range_count

        output[
            f"{label}_payload_undefined_count"
        ] = undefined_count

        output[
            f"mean_{label}_estimated_payload"
        ] = (
            float(np.mean(finite_payloads))
            if finite_payloads
            else None
        )

        output[
            f"mean_{label}_valid_payload"
        ] = (
            float(np.mean(valid_payloads))
            if valid_payloads
            else None
        )

    return output



# ==========================================
# 8. OZET SONUCLAR
# ==========================================

def create_summary(
    test_results,
    threshold,
    expected_pairs
):

    summary = []

    for method in METHODS:

        for target_bpp in BPP_VALUES:

            selected = [
                row
                for row in test_results
                if row["method"] == method
                and row["target_bpp"] == target_bpp
            ]

            if not selected:

                raise ValueError(
                    f"Test verisi yok: "
                    f"{method}, {target_bpp}"
                )

            classification_metrics = (
                calculate_classification_metrics(
                    selected
                )
            )

            rs_statistics = (
                calculate_rs_statistics(
                    selected
                )
            )

            row = {
                "method": method,

                "target_bpp": target_bpp,

                "threshold": threshold,

                "expected_pairs": expected_pairs,

                "missing_pairs": (
                    expected_pairs
                    - classification_metrics[
                        "stego_count"
                    ]
                ),
            }

            row.update(
                classification_metrics
            )

            row.update(
                rs_statistics
            )

            summary.append(row)

    return summary


# ==========================================
# 9. ANA DENEY
# ==========================================

def main():

    image_files = get_bossbase_images(
        limit=IMAGE_LIMIT
    )

    if len(image_files) != IMAGE_LIMIT:

        raise ValueError(
            "Yeterli cover goruntu bulunamadi."
        )

    (
        calibration_images,
        test_images,
        used_split
    ) = load_dataset_split(
        image_files
    )

    print("=" * 70)
    print("RS STEGANALYSIS")
    print("=" * 70)

    print("Pilot mode:", PILOT_MODE)

    print(
        "Total source images:",
        len(image_files)
    )

    print(
        "Calibration images:",
        len(calibration_images)
    )

    print(
        "Test images:",
        len(test_images)
    )

    print("Methods:", METHODS)

    print("BPP values:", BPP_VALUES)

    print("Positive mask:", RS_MASK)

    print(
        "Negative mask:",
        tuple(-value for value in RS_MASK)
    )

    print(
        "Group size:",
        len(RS_MASK)
    )

    print(
        "Dataset split source:",
        CHI_SQUARE_SPLIT_CSV
    )

    # ======================================
    # DATASET SPLIT KAYDET
    # ======================================

    used_split.to_csv(
        SPLIT_CSV,
        index=False
    )

    # ======================================
    # KALIBRASYON
    # ======================================

    print("\nCalibration started...")

    calibration_results = (
        collect_calibration_results(
            calibration_images
        )
    )

    save_results(
        calibration_results,
        CALIBRATION_CSV
    )

    threshold_result = determine_threshold(
        calibration_results
    )

    threshold = threshold_result[
        "threshold"
    ]

    threshold_result.update({
        "split_seed": int(
            used_split["split_seed"].iloc[0]
        ),

        "calibration_method": CALIBRATION_METHOD,

        "calibration_images": len(
            calibration_images
        ),

        "threshold_method": "Youden J",

        "detection_score_method": "RS symmetry difference",

        "mask": ",".join(
            str(value)
            for value in RS_MASK
        ),

        "group_size": len(RS_MASK),

        "pilot_mode": PILOT_MODE,
    })

    save_results(
        [threshold_result],
        THRESHOLD_CSV
    )

    print("\n" + "=" * 70)
    print("CALIBRATION COMPLETED")
    print("=" * 70)

    print(
        "Selected threshold:",
        f"{threshold:.10e}"
    )

    print(
        "Youden J:",
        threshold_result["youden_j"]
    )

    print(
        "Calibration TPR:",
        threshold_result["calibration_tpr"]
    )

    print(
        "Calibration FPR:",
        threshold_result["calibration_fpr"]
    )

    print(
        "Calibration AUC:",
        threshold_result["calibration_auc"]
    )

    # ======================================
    # TEST
    # ======================================

    test_results = collect_test_results(
        test_images,
        threshold
    )

    save_results(
        test_results,
        METRICS_CSV
    )

    # ======================================
    # OZET SONUCLAR
    # ======================================

    summary = create_summary(
        test_results,
        threshold,
        expected_pairs=len(test_images)
    )

    save_results(
        summary,
        SUMMARY_CSV
    )

    print("\n" + "=" * 70)
    print("RS EXPERIMENT COMPLETED")
    print("=" * 70)

    for row in summary:

        print(
            f"\nMethod: {row['method']}"
            f"\nBPP: {row['target_bpp']}"

            f"\nThreshold: "
            f"{row['threshold']:.10e}"

            f"\nCover count: "
            f"{row['cover_count']}"

            f"\nStego count: "
            f"{row['stego_count']}"

            f"\nTN: {row['tn']}"
            f"\nFP: {row['fp']}"
            f"\nFN: {row['fn']}"
            f"\nTP: {row['tp']}"

            f"\nAccuracy: "
            f"{row['accuracy']:.2%}"

            f"\nPrecision: "
            f"{row['precision']:.2%}"

            f"\nDetection rate: "
            f"{row['detection_rate']:.2%}"

            f"\nFalse positive rate: "
            f"{row['false_positive_rate']:.2%}"

            f"\nF1-Score: "
            f"{row['f1_score']:.6f}"

            f"\nROC-AUC: "
            f"{row['roc_auc']:.6f}"

            f"\nMean cover score: "
            f"{row['mean_cover_score']:.6f}"

            f"\nMean stego score: "
            f"{row['mean_stego_score']:.6f}"

            f"\nMean cover estimated payload: "
            f"{row['mean_cover_estimated_payload']}"

            f"\nMean stego estimated payload: "
            f"{row['mean_stego_estimated_payload']}"

            f"\nCover valid payload count: "
            f"{row['cover_payload_valid_count']}"

            f"\nStego valid payload count: "
            f"{row['stego_payload_valid_count']}"
        )

    print("\nDetailed CSV:", METRICS_CSV)

    print("Summary CSV:", SUMMARY_CSV)

    print(
        "Calibration CSV:",
        CALIBRATION_CSV
    )

    print(
        "Threshold CSV:",
        THRESHOLD_CSV
    )

    print(
        "Dataset split:",
        SPLIT_CSV
    )


if __name__ == "__main__":
    main()
